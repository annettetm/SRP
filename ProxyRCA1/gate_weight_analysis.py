#!/usr/bin/env python3
import argparse
import json
import os
import pickle
from pathlib import Path
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import EvalDataset
from late_fusion.evaluate_beauty_late_fusion import MODES, normalize_scores
from late_fusion.gating import IdContentScoreGate, ThreeWayScoreGate
from models.carca_gated import CarcaGated
from late_fusion.carca_single_model.model import CarcaSingleModelLateFusion
from late_fusion.carca_single_model.solver import _load_aligned_features
from solvers.carca import _load_feature_matrix


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_POPULARITY_BUCKETS = 3
PROJECT_ROOT = Path(__file__).resolve().parent


def find_run_dir() -> str:
    """Return the most likely trained gated run directory."""
    candidates = [
        os.path.join("runs", "gated_threeway", "proxyrca"),
        os.path.join("runs", "gated_ID", "proxyrca"),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "config-lock.json")):
            return candidate

    # Fallback: search for a run with a config-lock and a model checkpoint.
    runs_root = os.path.join(os.getcwd(), "runs")
    if not os.path.isdir(runs_root):
        raise FileNotFoundError("No runs/ directory found in the current project root.")

    for root, _, files in os.walk(runs_root):
        if "config-lock.json" not in files:
            continue
        run_dir = root
        config_path = os.path.join(run_dir, "config-lock.json")
        with open(config_path, "r") as fp:
            config = json.load(fp)
        model_cfg = config.get("model", {})
        feature_mode = model_cfg.get("feature_mode")
        if (
            model_cfg.get("fusion_mode") in {"gated", "gated2"}
            or feature_mode in {"three_way", "fusion", "image", "text"}
        ):
            pth_path = os.path.join(run_dir, "pths", "model.pth")
            if os.path.isfile(pth_path):
                return run_dir

    raise FileNotFoundError(
        "Could not locate a trained gated run. Set RUN_DIR inside this script or create the expected run directory."
    )




def parse_args():
    parser = argparse.ArgumentParser(description="Analyze learned modality gates for gated Carca runs.")
    parser.add_argument(
        "run_dirs",
        nargs="*",
        help="Optional run dirs to analyze, e.g. runs/gated_ID/proxyrca runs/gated_threeway/proxyrca",
    )
    return parser.parse_args()


ARGS = parse_args()
RUN_DIRS = ARGS.run_dirs if ARGS.run_dirs else [find_run_dir()]


def load_config(run_dir):
    with open(os.path.join(run_dir, "config-lock.json"), "r") as fp:
        return json.load(fp)


def build_model(config, num_items, icontext_dim, data_dir, run_dir):
    CM = config["model"]
    feature_mode = CM.get("feature_mode", "fusion")
    num_known_item = CM["num_known_item"]
    if isinstance(num_known_item, float):
        num_known_item = int(num_items * num_known_item)

    if feature_mode == "id":
        ifeatures, ifeature_dim = None, 0
        image_features, text_features = None, None
    elif feature_mode == "three_way":
        ifeatures, ifeature_dim = None, 0
        image_features = _load_feature_matrix(data_dir, "image")
        text_features = _load_feature_matrix(data_dir, "text")
    else:
        ifeatures = _load_feature_matrix(data_dir, feature_mode)
        ifeature_dim = ifeatures.shape[1]
        image_features, text_features = None, None

    model = CarcaGated(
        num_items=num_items,
        ifeatures=ifeatures,
        ifeature_dim=ifeature_dim,
        image_features=image_features,
        text_features=text_features,
        icontext_dim=icontext_dim,
        hidden_dim=CM["hidden_dim"],
        num_known_item=num_known_item,
        num_layers=CM["num_layers"],
        num_heads=CM["num_heads"],
        dropout_prob=0.0,
        random_seed=CM["random_seed"],
        feature_mode=feature_mode,
        id_emb_dim=CM.get("id_emb_dim", 64),
    )

    state_path = os.path.join(run_dir, "pths", "model.pth")
    if not os.path.isfile(state_path):
        raise FileNotFoundError(f"Model checkpoint not found at {state_path}")
    state = torch.load(state_path, map_location="cpu")
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model, feature_mode


@torch.no_grad()
def three_way_gate_weights(model, tokens, icontexts):
    """Return per-modality softmax gate weights: [image, text, id]."""
    assert model.feature_mode == "three_way"

    image_vec = model.image_encoder(tokens, icontexts)
    text_vec = model.text_encoder(tokens, icontexts)

    id_tokens = tokens.clamp(min=0, max=model.num_items)
    id_vec = model.id_proj(model.item_id_emb(id_tokens))

    gate_input = torch.cat([image_vec, text_vec, id_vec], dim=-1)
    weights = torch.softmax(model.three_way_gate_proj(gate_input), dim=-1)
    return weights


@torch.no_grad()
def two_way_gate_weights(model, tokens, icontexts):
    """Return [content, id] gate weights for fused or single-modality content gates."""
    assert model.use_id and model.use_content and model.feature_mode != "three_way"

    content_vec = model.item_encoder(tokens, icontexts)
    id_tokens = tokens.clamp(min=0, max=model.num_items)
    id_vec = model.id_proj(model.item_id_emb(id_tokens))

    gate = torch.sigmoid(model.gate_proj(torch.cat([content_vec, id_vec], dim=-1)))
    content_weight = gate.mean(dim=-1, keepdim=True)
    id_weight = 1.0 - content_weight
    return torch.cat([content_weight, id_weight], dim=-1)


def compute_item_popularity(eval_ds):
    counts = defaultdict(int)
    for _, urows in eval_ds.uindex2urows_train.items():
        for iindex, _, _ in urows:
            counts[iindex] += 1
    return counts


def assign_popularity_buckets(counts, n_buckets=3):
    labels = ["cold", "mid", "popular"] if n_buckets == 3 else [f"bucket_{i}" for i in range(n_buckets)]
    values = np.array(sorted(counts.values()), dtype=np.float64)
    if len(values) == 0:
        return lambda iindex: "unseen"
    if len(values) == 1:
        edges = np.array([0.0, float(values[0]), float(values[0])])
    else:
        edges = np.quantile(values, np.linspace(0, 1, n_buckets + 1))

    def bucket_for(iindex):
        c = counts.get(iindex, 0)
        if c == 0:
            return "unseen"
        idx = np.searchsorted(edges[1:-1], c, side="right")
        idx = min(idx, n_buckets - 1)
        return labels[idx]

    return bucket_for


def plot_weight_heatmap(ax, values, buckets, modalities, title, xlabel):
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        raise RuntimeError("Cannot plot gate weights: no finite bucket values")

    value_min = float(finite_values.min())
    value_max = float(finite_values.max())
    padding = max((value_max - value_min) * 0.1, 0.005)
    color_min = max(0.0, value_min - padding)
    color_max = min(1.0, value_max + padding)
    if color_min == color_max:
        if color_min == 0.0:
            color_max = 0.01
        else:
            color_min = 0.99

    image = ax.imshow(values, cmap="coolwarm", vmin=color_min, vmax=color_max)
    ax.set_xticks(np.arange(len(modalities)))
    ax.set_xticklabels(modalities)
    ax.set_yticks(np.arange(len(buckets)))
    ax.set_yticklabels(buckets)
    for row_index in range(len(buckets)):
        for column_index in range(len(modalities)):
            value = values[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                "NA" if np.isnan(value) else f"{value:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
            )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Popularity bucket")
    colorbar = ax.figure.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        format="%.3f",
    )
    colorbar.set_label("Median gate weight")


def analyze_run(run_dir):
    config = load_config(run_dir)
    if config.get("model", {}).get("fusion_mode") in {"gated", "gated2"}:
        analyze_single_late_fusion_run(run_dir, config)
        return

    data_dir = os.path.join(config["envs"]["DATA_ROOT"], config["dataset"])

    with open(os.path.join(data_dir, "iid2iindex.pkl"), "rb") as fp:
        num_items = len(pickle.load(fp))

    eval_ds = EvalDataset(
        name=config["dataset"],
        target="test",
        sequence_len=config["dataloader"]["sequence_len"],
    )
    # The evaluation set has variable-length negatives per user, so batching must
    # be single-sample to avoid torch.stack() errors on mismatched `extract_tokens`.
    loader = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)

    model, feature_mode = build_model(config, num_items, eval_ds.icontext_dim, data_dir, run_dir)

    if feature_mode == "three_way":
        gate_fn = three_way_gate_weights
        modality_names = ["image", "text", "id"]
    elif feature_mode not in {"id"}:
        gate_fn = two_way_gate_weights
        modality_names = ["content", "id"]
    else:
        raise ValueError(
            f"feature_mode='{feature_mode}' has no gate; this analysis is only for gated architectures."
        )

    print(f"Detected feature_mode='{feature_mode}' -> modalities: {modality_names}")
    print(f"Using trained run: {run_dir}")

    pop_counts = compute_item_popularity(eval_ds)
    bucket_for = assign_popularity_buckets(pop_counts, N_POPULARITY_BUCKETS)

    item_gate_sum = defaultdict(lambda: np.zeros(len(modality_names), dtype=np.float64))
    item_gate_count = defaultdict(int)

    print("Computing item gate weights...")
    for batch in loader:
        tokens = batch["extract_tokens"].to(DEVICE)
        icontexts = batch["extract_icontexts"].to(DEVICE)

        weights = gate_fn(model, tokens, icontexts).cpu().numpy()
        flat_tokens = tokens.cpu().numpy().reshape(-1)
        flat_weights = weights.reshape(-1, len(modality_names))

        for iindex, gate in zip(flat_tokens, flat_weights):
            iindex = int(iindex)
            if iindex <= 0:
                continue
            item_gate_sum[iindex] += gate
            item_gate_count[iindex] += 1

    item_mean_weights = {
        iindex: item_gate_sum[iindex] / item_gate_count[iindex]
        for iindex in item_gate_sum
    }
    print(f"Collected gate weights for {len(item_mean_weights)} unique items.")

    bucket_order = ["unseen", "cold", "mid", "popular"]
    bucket_weights = {b: [] for b in bucket_order}
    for iindex, w in item_mean_weights.items():
        bucket_weights[bucket_for(iindex)].append(w)

    by_bucket_modality = {b: {m: [] for m in modality_names} for b in bucket_order}
    for iindex, w in item_mean_weights.items():
        bucket = bucket_for(iindex)
        for i, modality in enumerate(modality_names):
            by_bucket_modality.setdefault(bucket, {m: [] for m in modality_names})
            by_bucket_modality[bucket][modality].append(float(w[i]))

    present_buckets = []
    for b in bucket_order:
        if any(by_bucket_modality[b][m] for m in modality_names):
            present_buckets.append(b)

    out_csv = os.path.join(run_dir, "gate_weights_by_item.csv")
    with open(out_csv, "w") as fp:
        fp.write("iindex,popularity_bucket," + ",".join(modality_names) + "\n")
        for iindex, w in sorted(item_mean_weights.items()):
            row = ",".join(f"{v:.6f}" for v in w)
            fp.write(f"{iindex},{bucket_for(iindex)},{row}\n")
    print(f"Saved per-item gate weights to {out_csv}")

    heatmap_data = np.array([
        [np.median(by_bucket_modality[b][m]) if by_bucket_modality[b][m] else np.nan for m in modality_names]
        for b in present_buckets
    ])

    fig, ax = plt.subplots(figsize=(max(5, len(modality_names) * 2.2), 3.2 + 0.8 * len(present_buckets)))
    plot_weight_heatmap(
        ax,
        heatmap_data,
        present_buckets,
        modality_names,
        f"Median gate weight by popularity bucket ({feature_mode})",
        "Modality",
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()

    out_png = os.path.join(run_dir, "gate_weight_analysis.png")
    fig.savefig(out_png, dpi=200)
    print(f"Saved plot to {out_png}")


def build_single_late_fusion_model(config, eval_ds, run_dir):
    model_config = config["model"]
    data_root = config["envs"]["DATA_ROOT"]
    data_dir = os.path.join(data_root, config["dataset"])

    with open(os.path.join(data_dir, "iid2iindex.pkl"), "rb") as file:
        shared_iid2iindex = pickle.load(file)
    num_items = len(shared_iid2iindex)

    dataset_prefix, separator, dataset_mode = config["dataset"].rpartition("_")
    if not separator or dataset_mode != "id":
        raise ValueError(
            "The single-model late-fusion analysis expects an '_id' interaction dataset."
        )
    image_features = _load_aligned_features(
        data_root,
        dataset_prefix,
        "image",
        shared_iid2iindex,
    )
    text_features = _load_aligned_features(
        data_root,
        dataset_prefix,
        "text",
        shared_iid2iindex,
    )

    num_known_item = model_config.get("num_known_item")
    if isinstance(num_known_item, float):
        num_known_item = int(num_items * num_known_item)

    model = CarcaSingleModelLateFusion(
        num_items=num_items,
        image_features=image_features,
        text_features=text_features,
        icontext_dim=eval_ds.icontext_dim,
        hidden_dim=model_config["hidden_dim"],
        num_known_item=num_known_item,
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        dropout_prob=0.0,
        random_seed=model_config.get("random_seed"),
        id_emb_dim=model_config.get("id_emb_dim", 64),
        fusion_mode=model_config.get("fusion_mode", "gated"),
    )

    state_path = os.path.join(run_dir, "pths", "model.pth")
    if not os.path.isfile(state_path):
        raise FileNotFoundError(f"Model checkpoint not found at {state_path}")
    model.load_state_dict(torch.load(state_path, map_location="cpu"))
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def analyze_single_late_fusion_run(run_dir, config):
    eval_ds = EvalDataset(
        name=config["dataset"],
        target="test",
        sequence_len=config["dataloader"]["sequence_len"],
    )
    loader = DataLoader(eval_ds, batch_size=1, shuffle=False, num_workers=0)
    model = build_single_late_fusion_model(config, eval_ds, run_dir)

    pop_counts = compute_item_popularity(eval_ds)
    bucket_for = assign_popularity_buckets(pop_counts, N_POPULARITY_BUCKETS)
    modality_names = ["id", "image", "text"]
    item_gate_sum = defaultdict(lambda: np.zeros(len(modality_names), dtype=np.float64))
    item_gate_count = defaultdict(int)
    bucket_ranks = {
        bucket: {name: [] for name in modality_names + ["gated"]}
        for bucket in ["unseen", "cold", "mid", "popular"]
    }

    print(f"Using trained gated late-fusion run: {run_dir}")
    print("Computing score-gate weights and per-modality test ranks...")
    for batch in loader:
        profile_tokens = batch["profile_tokens"].to(DEVICE)
        profile_icontexts = batch["profile_icontexts"].to(DEVICE)
        extract_tokens = batch["extract_tokens"].to(DEVICE)
        extract_icontexts = batch["extract_icontexts"].to(DEVICE)

        modality_scores = model.score_modalities(
            profile_tokens,
            profile_icontexts,
            extract_tokens,
            extract_icontexts,
        )
        if model.fusion_mode == "gated":
            weights = torch.softmax(
                model.score_gate(modality_scores),
                dim=-1,
            )
        else:
            id_weight = torch.sigmoid(
                model.score_gate(modality_scores)
            )
            content_weight = 1 - id_weight
            weights = torch.cat(
                (
                    id_weight,
                    content_weight / 2,
                    content_weight / 2,
                ),
                dim=-1,
            )
        fused_scores = (weights * modality_scores).sum(dim=-1)

        candidate_ids = extract_tokens[0].cpu().numpy()
        candidate_weights = weights[0].cpu().numpy()
        labels = batch["labels"][0].cpu().numpy()
        score_arrays = {
            name: modality_scores[0, :, index].cpu().numpy()
            for index, name in enumerate(modality_names)
        }
        score_arrays["gated"] = fused_scores[0].cpu().numpy()

        for item_id, item_weights in zip(candidate_ids, candidate_weights):
            item_id = int(item_id)
            if item_id <= 0:
                continue
            item_gate_sum[item_id] += item_weights
            item_gate_count[item_id] += 1

        target_position = int(np.flatnonzero(labels == 1)[0])
        target_bucket = bucket_for(int(candidate_ids[target_position]))
        for name, scores in score_arrays.items():
            ranking = np.argsort(-scores, kind="stable")
            rank = int(np.flatnonzero(ranking == target_position)[0])
            bucket_ranks[target_bucket][name].append(rank)

    item_mean_weights = {
        item_id: item_gate_sum[item_id] / item_gate_count[item_id]
        for item_id in item_gate_sum
    }
    bucket_order = ["unseen", "cold", "mid", "popular"]
    by_bucket_modality = {bucket: {name: [] for name in modality_names} for bucket in bucket_order}
    for item_id, weights in item_mean_weights.items():
        bucket = bucket_for(item_id)
        for index, name in enumerate(modality_names):
            by_bucket_modality[bucket][name].append(float(weights[index]))

    present_buckets = [
        bucket
        for bucket in bucket_order
        if any(by_bucket_modality[bucket][name] for name in modality_names)
    ]
    heatmap_data = np.array(
        [
            [
                np.median(by_bucket_modality[bucket][name])
                if by_bucket_modality[bucket][name]
                else np.nan
                for name in modality_names
            ]
            for bucket in present_buckets
        ]
    )

    out_csv = os.path.join(run_dir, "gate_weights_by_item.csv")
    with open(out_csv, "w") as file:
        file.write(
            "iindex,train_interactions,popularity_bucket,"
            + ",".join(modality_names)
            + ",test_contexts\n"
        )
        for item_id, weights in sorted(item_mean_weights.items()):
            row = ",".join(f"{weight:.6f}" for weight in weights)
            file.write(
                f"{item_id},{pop_counts.get(item_id, 0)},"
                f"{bucket_for(item_id)},{row},{item_gate_count[item_id]}\n"
            )
    print(f"Saved per-item gate weights to {out_csv}")

    fig, ax = plt.subplots(figsize=(max(5, len(modality_names) * 2.2), 3.2 + 0.8 * len(present_buckets)))
    plot_weight_heatmap(
        ax,
        heatmap_data,
        present_buckets,
        modality_names,
        "Median score-gate weight by candidate popularity",
        "Modality",
    )
    fig.tight_layout()
    gate_plot_path = os.path.join(run_dir, "gate_weight_analysis.png")
    fig.savefig(gate_plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved gate-weight plot to {gate_plot_path}")

    metric_rows = []
    for bucket in bucket_order:
        ranks_by_modality = bucket_ranks[bucket]
        sample_count = len(ranks_by_modality["gated"])
        if sample_count == 0:
            continue
        row = {"target_popularity_bucket": bucket, "test_targets": sample_count}
        for name, ranks in ranks_by_modality.items():
            row[f"{name}_Recall@10"] = float(np.mean(np.asarray(ranks) < 10))
            row[f"{name}_NDCG@10"] = float(
                np.mean(
                    [
                        1.0 / np.log2(rank + 2)
                        if rank < 10
                        else 0.0
                        for rank in ranks
                    ]
                )
            )
        metric_rows.append(row)

    metrics_path = os.path.join(
        run_dir,
        "modality_metrics_by_target_popularity.csv",
    )
    if metric_rows:
        columns = list(metric_rows[0])
        with open(metrics_path, "w") as file:
            file.write(",".join(columns) + "\n")
            for row in metric_rows:
                file.write(",".join(str(row[column]) for column in columns) + "\n")
        print(f"Saved popularity-bucket metrics to {metrics_path}")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        buckets = [row["target_popularity_bucket"] for row in metric_rows]
        for name in modality_names + ["gated"]:
            ax.plot(
                buckets,
                [row[f"{name}_NDCG@10"] for row in metric_rows],
                marker="o",
                label=name,
            )
        ax.set_title("Test NDCG@10 by target-item popularity")
        ax.set_xlabel("Target item popularity in training")
        ax.set_ylabel("NDCG@10")
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        metric_plot_path = os.path.join(
            run_dir,
            "modality_ndcg_by_popularity.png",
        )
        fig.savefig(metric_plot_path, dpi=200)
        plt.close(fig)
        print(f"Saved per-modality performance plot to {metric_plot_path}")


def analyze_score_gate_result(result_path):
    result_path = Path(result_path)
    with result_path.open("r") as file:
        result = json.load(file)

    gate_name = result_path.stem.split("_", maxsplit=1)[0]
    if gate_name not in {"gated2", "gated3"}:
        raise ValueError(f"Unrecognized score gate in {result_path}")

    score_dir = PROJECT_ROOT / "late_fusion" / "scores"
    scores = {}
    metadata = None
    for mode in MODES:
        score_path = score_dir / f"test_{mode}_{result['run_id']}.npz"
        with np.load(score_path) as data:
            current_metadata = {
                name: data[name].copy()
                for name in ("users", "candidates", "labels")
            }
            if metadata is None:
                metadata = current_metadata
            elif any(
                not np.array_equal(current_metadata[name], metadata[name])
                for name in current_metadata
            ):
                raise RuntimeError(
                    f"{result_path}: test score metadata is misaligned for {mode}"
                )
            scores[mode] = data["scores"].copy()

    normalized_scores = {
        mode: normalize_scores(scores[mode], result["normalization"])
        for mode in MODES
    }
    inputs = np.stack(
        [normalized_scores[mode] for mode in MODES],
        axis=-1,
    ).astype(np.float32, copy=False)
    valid_mask = np.isfinite(inputs).all(axis=-1)
    inputs = np.where(valid_mask[..., None], inputs, 0.0)

    if gate_name == "gated2":
        gate = IdContentScoreGate()
        gate_state = {
            "id_content_gate_proj.weight": torch.as_tensor(
                result["projection_weight"],
                dtype=torch.float32,
            ),
            "id_content_gate_proj.bias": torch.as_tensor(
                result["projection_bias"],
                dtype=torch.float32,
            ),
        }
        weight_names = ("id", "content")
    else:
        gate = ThreeWayScoreGate()
        gate_state = {
            "three_way_gate_proj.weight": torch.as_tensor(
                result["projection_weight"],
                dtype=torch.float32,
            ),
            "three_way_gate_proj.bias": torch.as_tensor(
                result["projection_bias"],
                dtype=torch.float32,
            ),
        }
        weight_names = MODES

    gate.load_state_dict(gate_state)
    gate.eval()
    with torch.no_grad():
        _, weights = gate(torch.from_numpy(inputs))
    weights = weights.numpy()
    if gate_name == "gated2":
        weights = np.stack(
            (weights[..., 0], weights[..., 1] + weights[..., 2]),
            axis=-1,
        )

    data_dir = PROJECT_ROOT / "data" / "beauty1_fusion"
    with (data_dir / "uindex2urows_train.pkl").open("rb") as file:
        train_rows = pickle.load(file)
    popularity_counts = defaultdict(int)
    for user_rows in train_rows.values():
        for item_index, _, _ in user_rows:
            popularity_counts[int(item_index)] += 1
    bucket_for = assign_popularity_buckets(popularity_counts)

    item_weight_sum = defaultdict(
        lambda: np.zeros(len(weight_names), dtype=np.float64)
    )
    item_weight_count = defaultdict(int)
    for candidate_row, weight_row, mask_row in zip(
        metadata["candidates"],
        weights,
        valid_mask,
    ):
        for item_id, item_weights, is_valid in zip(
            candidate_row,
            weight_row,
            mask_row,
        ):
            item_id = int(item_id)
            if item_id <= 0 or not is_valid:
                continue
            item_weight_sum[item_id] += item_weights
            item_weight_count[item_id] += 1

    item_means = {
        item_id: item_weight_sum[item_id] / item_weight_count[item_id]
        for item_id in item_weight_sum
    }
    bucket_order = ("unseen", "cold", "mid", "popular")
    bucket_values = {
        bucket: {name: [] for name in weight_names}
        for bucket in bucket_order
    }
    for item_id, item_weights in item_means.items():
        bucket = bucket_for(item_id)
        for index, name in enumerate(weight_names):
            bucket_values[bucket][name].append(float(item_weights[index]))

    present_buckets = [
        bucket
        for bucket in bucket_order
        if any(bucket_values[bucket][name] for name in weight_names)
    ]
    heatmap = np.array(
        [
            [
                np.median(bucket_values[bucket][name])
                if bucket_values[bucket][name]
                else np.nan
                for name in weight_names
            ]
            for bucket in present_buckets
        ]
    )

    output_stem = result_path.stem
    csv_path = result_path.parent / f"{output_stem}_weights_by_item.csv"
    with csv_path.open("w") as file:
        file.write(
            "item_id,train_interactions,popularity_bucket,"
            + ",".join(weight_names)
            + ",test_contexts\n"
        )
        for item_id, item_weights in sorted(item_means.items()):
            weights_text = ",".join(f"{weight:.6f}" for weight in item_weights)
            file.write(
                f"{item_id},{popularity_counts.get(item_id, 0)},"
                f"{bucket_for(item_id)},{weights_text},"
                f"{item_weight_count[item_id]}\n"
            )

    fig, ax = plt.subplots(
        figsize=(max(5, len(weight_names) * 2.2), 3.2 + 0.8 * len(present_buckets))
    )
    plot_weight_heatmap(
        ax,
        heatmap,
        present_buckets,
        weight_names,
        f"Median {gate_name} gate weight by item popularity",
        "Gate component" if gate_name == "gated2" else "Modality",
    )
    fig.tight_layout()
    plot_path = result_path.parent / f"{output_stem}_weight_by_popularity.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved per-item gate weights to {csv_path}")
    print(f"Saved gate-weight plot to {plot_path}")


def main():
    for source in RUN_DIRS:
        source_path = Path(source)
        if source_path.is_file() and source_path.suffix == ".json":
            analyze_score_gate_result(source_path)
            continue
        if not (source_path / "config-lock.json").is_file():
            candidate = source_path / "proxyrca"
            if (candidate / "config-lock.json").is_file():
                source_path = candidate
        analyze_run(str(source_path))


if __name__ == "__main__":
    main()
