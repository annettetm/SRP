#!/usr/bin/env python3
"""
Popularity analysis for four MicroLens gating methods, seeds S1-S3.

Methods:
  early_gated2   runs/gated_ID/proxyrca_final_s{seed}
  early_gated3   runs/gated_threeway/proxyrca_final_s{seed}
  late_gated2    late_fusion/results_final_s{seed}/gated2_results.json
  late_gated3    late_fusion/results_final_s{seed}/gated3_results.json

Outputs:
  late_fusion/popularity_analysis/per_user_popularity.csv
  late_fusion/popularity_analysis/popularity_summary.csv
  late_fusion/popularity_analysis/gate_weights_by_popularity.png
  late_fusion/popularity_analysis/ndcg_by_popularity.png
  late_fusion/popularity_analysis/recall_by_popularity.png

No training or checkpoint modification is performed.
Run from the project root:
  python late_fusion/micro_popularity_analysis.py
"""

import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("/home/mathew/SRP/ProxyRCAmicro")
EXPECTED_ROOT = Path("/home/mathew/SRP/ProxyRCAmicro")
if PROJECT_ROOT != EXPECTED_ROOT or not PROJECT_ROOT.is_dir():
    raise RuntimeError(f"Safety stop: expected project at {EXPECTED_ROOT}")

sys.path.insert(0, str(PROJECT_ROOT))

from datasets import EvalDataset
from models.carca_gated import CarcaGated
from solvers.carca import _load_feature_matrix
from late_fusion.evaluate_micro_late_fusion import (
    MODES,
    build_loader as build_late_loader,
    build_model as build_late_model,
    build_token_translation,
    load_config as load_late_config,
    normalize_scores,
)
from late_fusion.gating import IdContentScoreGate, ThreeWayScoreGate

SEEDS = (1, 2, 3)
EARLY_METHODS = ("early_gated2", "early_gated3")
LATE_METHODS = ("late_gated2", "late_gated3")
GROUPS = ("unpopular", "medium", "popular")
OUTPUT_DIR = PROJECT_ROOT / "late_fusion" / "popularity_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pickle(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def popularity_by_item_id(dataset_name):
    """Count training interactions per original item ID."""
    data_dir = PROJECT_ROOT / "data" / dataset_name
    iid2iindex = load_pickle(data_dir / "iid2iindex.pkl")
    iindex2iid = {int(index): iid for iid, index in iid2iindex.items()}
    train_rows = load_pickle(data_dir / "uindex2urows_train.pkl")

    counts_by_index = np.zeros(len(iid2iindex) + 1, dtype=np.int64)
    for user_rows in train_rows.values():
        for row in user_rows:
            # Dataset rows are (item_index, timestamp, ...).
            if isinstance(row, dict):
                item_index = row.get("iindex", row.get("item", row.get("item_index")))
            else:
                item_index = row[0]
            if item_index is not None:
                item_index = int(item_index)
                if 0 <= item_index < len(counts_by_index):
                    counts_by_index[item_index] += 1

    return {
        iid: int(counts_by_index[index])
        for index, iid in iindex2iid.items()
    }


def popularity_thresholds(popularity_map):
    values = np.asarray(list(popularity_map.values()), dtype=np.int64)
    return tuple(np.quantile(values, [1 / 3, 2 / 3]).tolist())


def assign_group(count, q1, q2):
    if count <= q1:
        return "unpopular"
    if count <= q2:
        return "medium"
    return "popular"


def make_eval_dataset(dataset_name, sequence_len):
    return EvalDataset(name=dataset_name, target="test", sequence_len=sequence_len)


def load_early_model(method, seed):
    if method == "early_gated2":
        run_dir = PROJECT_ROOT / "runs" / "gated_ID" / f"proxyrca_final_s{seed}"
        dataset_name = "micro_fusion"
    else:
        run_dir = PROJECT_ROOT / "runs" / "gated_threeway" / f"proxyrca_final_s{seed}"
        dataset_name = "micro_text"

    config_path = run_dir / "config-lock.json"
    checkpoint_path = run_dir / "pths" / "model.pth"
    if not config_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing early-gating config/checkpoint: {run_dir}")

    with config_path.open() as f:
        config = json.load(f)

    cm = config["model"]
    data_dir = PROJECT_ROOT / "data" / dataset_name
    iid2iindex = load_pickle(data_dir / "iid2iindex.pkl")
    num_items = len(iid2iindex)
    feature_mode = cm.get("feature_mode", "fusion")

    if feature_mode == "three_way":
        ifeatures = None
        ifeature_dim = 0
        image_features = _load_feature_matrix(str(data_dir), "image")
        text_features = _load_feature_matrix(str(data_dir), "text")
    elif feature_mode == "id":
        ifeatures = None
        ifeature_dim = 0
        image_features = None
        text_features = None
    else:
        ifeatures = _load_feature_matrix(str(data_dir), feature_mode)
        ifeature_dim = ifeatures.shape[1]
        image_features = None
        text_features = None

    num_known_item = cm["num_known_item"]
    if isinstance(num_known_item, float):
        num_known_item = int(num_items * num_known_item)

    dataset = make_eval_dataset(dataset_name, config["dataloader"]["sequence_len"])
    model = CarcaGated(
        num_items=num_items,
        ifeatures=ifeatures,
        ifeature_dim=ifeature_dim,
        image_features=image_features,
        text_features=text_features,
        icontext_dim=dataset.icontext_dim,
        hidden_dim=cm["hidden_dim"],
        num_known_item=num_known_item,
        num_layers=cm["num_layers"],
        num_heads=cm["num_heads"],
        dropout_prob=cm["dropout_prob"],
        random_seed=cm["random_seed"],
        feature_mode=feature_mode,
        id_emb_dim=cm.get("id_emb_dim", 64),
    ).to(DEVICE)

    state = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0,
        pin_memory=(DEVICE.type == "cuda"), drop_last=False
    )
    return model, dataset, loader, dataset_name


def extract_early_target_weights(model, method, batch):
    """Return one target item's weights in the model's actual gate order."""
    tokens = batch["extract_tokens"][:, 0:1].to(DEVICE)
    icontexts = batch["extract_icontexts"][:, 0:1].to(DEVICE)

    if method == "early_gated2":
        # CarcaGated two-way gate: sigmoid over [content, ID].
        content_vec = model.item_encoder(tokens, icontexts)
        id_vec = model.id_proj(model.item_id_emb(tokens.clamp(0, model.num_items)))
        gate = torch.sigmoid(
            model.gate_proj(torch.cat([content_vec, id_vec], dim=-1))
        )
        content_weight = float(gate.mean().item())
        id_weight = 1.0 - content_weight
        return {
            "id": id_weight,
            "image": np.nan,
            "text": np.nan,
            "content": content_weight,
        }

    # Three-way CarcaGated order is [image, text, ID].
    image_vec = model.image_encoder(tokens, icontexts)
    text_vec = model.text_encoder(tokens, icontexts)
    id_vec = model.id_proj(model.item_id_emb(tokens.clamp(0, model.num_items)))
    gate_input = torch.cat([image_vec, text_vec, id_vec], dim=-1)
    weights = torch.softmax(model.three_way_gate_proj(gate_input), dim=-1)
    means = weights.mean(dim=(0, 1)).detach().cpu().numpy()
    return {
        "id": float(means[2]),
        "image": float(means[0]),
        "text": float(means[1]),
        "content": np.nan,
    }


def rank_of_target(scores):
    # EvalDataset's held-out target is candidate index 0.
    order = np.argsort(-np.asarray(scores), kind="stable")
    return int(np.flatnonzero(order == 0)[0]) + 1  # 1-based rank


def run_early_seed(method, seed, popularity_maps, thresholds):
    model, dataset, loader, dataset_name = load_early_model(method, seed)
    pop_map = popularity_maps[dataset_name]
    q1, q2 = thresholds[dataset_name]
    rows = []

    with torch.no_grad():
        for batch in loader:
            profile_tokens = batch["profile_tokens"].to(DEVICE)
            extract_tokens = batch["extract_tokens"].to(DEVICE)
            logits = model(
                profile_tokens,
                batch["profile_icontexts"].to(DEVICE),
                extract_tokens,
                batch["extract_icontexts"].to(DEVICE),
            )
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"{method} S{seed}: non-finite logits")

            target_index = int(batch["extract_tokens"][0, 0].item())
            target_iid = dataset.iindex2iid[target_index]
            popularity = int(pop_map.get(target_iid, 0))
            group = assign_group(popularity, q1, q2)
            weights = extract_early_target_weights(model, method, batch)
            rank = rank_of_target(logits[0].detach().cpu().numpy())

            rows.append({
                "seed": seed,
                "method": method,
                "user_index": int(np.asarray(batch["uindex"]).reshape(-1)[0]),
                "target_item_id": str(target_iid),
                "target_item_index": target_index,
                "train_popularity": popularity,
                "popularity_group": group,
                "rank": rank,
                "recall_at_10": int(rank <= 10),
                "ndcg_at_10": float(1.0 / np.log2(rank + 1)) if rank <= 10 else 0.0,
                "weight_id": weights["id"],
                "weight_image": weights["image"],
                "weight_text": weights["text"],
                "weight_content": weights["content"],
            })

    del model, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Finished {method} S{seed}: {len(rows)} users", flush=True)
    return rows


def load_late_gate(method, seed):
    result_name = "gated2_results.json" if method == "late_gated2" else "gated3_results.json"
    result_path = PROJECT_ROOT / "late_fusion" / f"results_final_s{seed}" / result_name
    if not result_path.is_file():
        raise FileNotFoundError(
            f"Missing {result_path}. Wait for the late-fusion S{seed} job to finish."
        )
    with result_path.open() as f:
        result = json.load(f)

    if method == "late_gated2":
        gate = IdContentScoreGate().to(DEVICE)
        state = {
            "id_content_gate_proj.weight": torch.tensor(
                result["projection_weight"], dtype=torch.float32
            ),
            "id_content_gate_proj.bias": torch.tensor(
                result["projection_bias"], dtype=torch.float32
            ),
        }
    else:
        gate = ThreeWayScoreGate().to(DEVICE)
        state = {
            "three_way_gate_proj.weight": torch.tensor(
                result["projection_weight"], dtype=torch.float32
            ),
            "three_way_gate_proj.bias": torch.tensor(
                result["projection_bias"], dtype=torch.float32
            ),
        }
    gate.load_state_dict(state)
    gate.eval()
    return gate, result["normalization"]


def iter_late_mode(mode, seed):
    run_dir = PROJECT_ROOT / "runs" / f"micro_{mode}" / f"proxyrca_final_s{seed}"
    config = load_late_config(mode, run_dir=run_dir)
    dataset, loader = build_late_loader("test", config)
    model = build_late_model(mode, config, dataset.icontext_dim, DEVICE)
    translation = build_token_translation(dataset, mode)

    with torch.no_grad():
        for batch in loader:
            profile = translation[batch["profile_tokens"]].to(DEVICE)
            candidates_translated = translation[batch["extract_tokens"]].to(DEVICE)
            logits = model(
                profile,
                batch["profile_icontexts"].to(DEVICE),
                candidates_translated,
                batch["extract_icontexts"].to(DEVICE),
            )
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"late S{seed}/{mode}: non-finite logits")
            yield (
                int(np.asarray(batch["uindex"]).reshape(-1)[0]),
                batch["extract_tokens"].numpy()[0],
                batch["labels"].numpy()[0],
                logits.detach().cpu().numpy()[0].astype(np.float32),
                dataset.iindex2iid,
            )

    del model, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_late_seed(method, seed, popularity_map, thresholds):
    gate, normalization = load_late_gate(method, seed)
    q1, q2 = thresholds["micro_id"]
    streams = [iter_late_mode(mode, seed) for mode in MODES]
    sentinel = object()
    rows = []

    import itertools
    for triple in itertools.zip_longest(*streams, fillvalue=sentinel):
        if any(part is sentinel for part in triple):
            raise RuntimeError(f"late S{seed}: modality test streams have different lengths")

        user, candidates, labels, _, iindex2iid = triple[0]
        for part in triple[1:]:
            if part[0] != user or not np.array_equal(part[1], candidates):
                raise RuntimeError(f"late S{seed}: candidate/user alignment mismatch")

        target_index = int(candidates[0])
        target_iid = iindex2iid[target_index]
        popularity = int(popularity_map.get(target_iid, 0))
        group = assign_group(popularity, q1, q2)

        raw = {mode: triple[i][3][None, :] for i, mode in enumerate(MODES)}
        normalized = {
            mode: normalize_scores(raw[mode], normalization)
            for mode in MODES
        }
        # Stack per-candidate scores in [ID, image, text] order.
        modality = np.stack(
            [normalized[mode][0] for mode in MODES], axis=-1
        ).astype(np.float32)
        modality_tensor = torch.from_numpy(modality).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            fused, weights = gate(modality_tensor)
        fused_scores = fused[0].detach().cpu().numpy()
        target_weights = weights[0, 0].detach().cpu().numpy()
        rank = rank_of_target(fused_scores)

        rows.append({
            "seed": seed,
            "method": method,
            "user_index": user,
            "target_item_id": str(target_iid),
            "target_item_index": target_index,
            "train_popularity": popularity,
            "popularity_group": group,
            "rank": rank,
            "recall_at_10": int(rank <= 10),
            "ndcg_at_10": float(1.0 / np.log2(rank + 1)) if rank <= 10 else 0.0,
            "weight_id": float(target_weights[0]),
            "weight_image": float(target_weights[1]),
            "weight_text": float(target_weights[2]),
            "weight_content": np.nan,
        })

    del gate
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Finished {method} S{seed}: {len(rows)} users", flush=True)
    return rows


def build_summary(df):
    result = []
    for (method, seed, group), part in df.groupby(
        ["method", "seed", "popularity_group"], observed=False
    ):
        result.append({
            "method": method,
            "seed": seed,
            "popularity_group": group,
            "users": int(len(part)),
            "mean_train_popularity": float(part["train_popularity"].mean()),
            "recall_at_10": float(part["recall_at_10"].mean()),
            "ndcg_at_10": float(part["ndcg_at_10"].mean()),
            "median_rank": float(part["rank"].median()),
            "mean_weight_id": float(part["weight_id"].mean()),
            "mean_weight_image": float(part["weight_image"].mean()),
            "mean_weight_text": float(part["weight_text"].mean()),
            "mean_weight_content": float(part["weight_content"].mean()),
        })
    return pd.DataFrame(result)


def make_plots(summary):
    # Weight comparison. Early two-way uses ID/content; three-way uses ID/image/text.
    for metric, ylabel, filename in [
        ("ndcg_at_10", "NDCG@10", "ndcg_by_popularity.png"),
        ("recall_at_10", "Recall@10", "recall_by_popularity.png"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6))
        for method in ("early_gated2", "early_gated3", "late_gated2", "late_gated3"):
            part = summary[summary["method"] == method]
            means = part.groupby("popularity_group", observed=False)[metric].mean()
            means = means.reindex(GROUPS)
            ax.plot(GROUPS, means.values, marker="o", label=method)
        ax.set_xlabel("Target-item popularity group")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by target-item popularity")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=180)
        plt.close(fig)

    weight_cols = [
        ("mean_weight_id", "ID"),
        ("mean_weight_image", "Image"),
        ("mean_weight_text", "Text"),
        ("mean_weight_content", "Content"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    methods = ("early_gated2", "early_gated3", "late_gated2", "late_gated3")
    for ax, method in zip(axes.flat, methods):
        part = summary[summary["method"] == method]
        for col, label in weight_cols:
            vals = part.groupby("popularity_group", observed=False)[col].mean().reindex(GROUPS)
            if vals.notna().any():
                ax.plot(GROUPS, vals.values, marker="o", label=label)
        ax.set_title(method)
        ax.set_xlabel("Popularity group")
        ax.set_ylabel("Mean target gate weight")
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.suptitle("Target-item gate weights by popularity group", y=1.02)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "gate_weights_by_popularity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    print(f"Project: {PROJECT_ROOT}")
    print(f"Device: {DEVICE}")
    print(f"Outputs: {OUTPUT_DIR}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Use one canonical training-popularity map and one set of cutoffs for
    # every method, so the three groups are directly comparable.
    canonical_popularity = popularity_by_item_id("micro_id")
    popularity_maps = {
        "micro_fusion": canonical_popularity,
        "micro_text": canonical_popularity,
        "micro_id": canonical_popularity,
    }
    common_cutoffs = popularity_thresholds(canonical_popularity)
    thresholds = {name: common_cutoffs for name in popularity_maps}
    print("Popularity cutoffs (training interactions):")
    for name, (q1, q2) in thresholds.items():
        print(f"  {name}: unpopular <= {q1:.2f}; medium <= {q2:.2f}; popular > {q2:.2f}")

    all_rows = []
    for seed in SEEDS:
        for method in EARLY_METHODS:
            all_rows.extend(run_early_seed(method, seed, popularity_maps, thresholds))
        for method in LATE_METHODS:
            all_rows.extend(
                run_late_seed(
                    method, seed, popularity_maps["micro_id"], thresholds
                )
            )

    per_user = pd.DataFrame(all_rows)
    if per_user.empty:
        raise RuntimeError("No user-level results were produced.")

    # Verify that every method/seed evaluated the same number of test users.
    counts = per_user.groupby(["method", "seed"]).size()
    print("Per-method user counts:")
    print(counts.to_string())
    if counts.nunique() != 1:
        raise RuntimeError("Different methods/seeds produced different user counts.")

    per_user_path = OUTPUT_DIR / "per_user_popularity.csv"
    per_user.to_csv(per_user_path, index=False)

    summary = build_summary(per_user)
    summary_path = OUTPUT_DIR / "popularity_summary.csv"
    summary.to_csv(summary_path, index=False)
    make_plots(summary)

    print("\nSummary (averaged across seeds):")
    across_seeds = (
        summary.groupby(["method", "popularity_group"], observed=False)
        .agg(
            users=("users", "mean"),
            recall_at_10=("recall_at_10", "mean"),
            ndcg_at_10=("ndcg_at_10", "mean"),
            median_rank=("median_rank", "mean"),
            weight_id=("mean_weight_id", "mean"),
            weight_image=("mean_weight_image", "mean"),
            weight_text=("mean_weight_text", "mean"),
            weight_content=("mean_weight_content", "mean"),
        )
        .reset_index()
    )
    print(across_seeds.to_string(index=False))
    across_seeds.to_csv(OUTPUT_DIR / "popularity_summary_across_seeds.csv", index=False)

    print("\nSUCCESS")
    print(f"Per-user CSV: {per_user_path}")
    print(f"Per-seed summary CSV: {summary_path}")
    print(f"Across-seed summary: {OUTPUT_DIR / 'popularity_summary_across_seeds.csv'}")
    print(f"Plots: {OUTPUT_DIR / 'gate_weights_by_popularity.png'}")
    print(f"       {OUTPUT_DIR / 'ndcg_by_popularity.png'}")
    print(f"       {OUTPUT_DIR / 'recall_by_popularity.png'}")


if __name__ == "__main__":
    main()
