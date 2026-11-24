import itertools
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import EvalDataset
from models import Carca
from solvers.carca import _load_feature_matrix


DATA_ROOT = PROJECT_ROOT / "data"
RUNS_ROOT = PROJECT_ROOT / "runs"
MODES = ("fusion", "id")
NORMALIZATIONS = ("raw", "zscore", "minmax", "rank")
TEST_KS = (1, 5, 10, 20, 50, 100)


def load_config(mode):
    run_dir = RUNS_ROOT / f"beauty1_{mode}" / "proxyrca"
    with (run_dir / "config-lock.json").open() as file:
        config = json.load(file)

    if config["model"].get("feature_mode") != mode:
        raise RuntimeError(
            f"Expected feature_mode={mode!r} in {run_dir / 'config-lock.json'}"
        )
    return config


def build_loader(target, config):
    dataloader_config = config["dataloader"]
    kwargs = {
        "name": "beauty1_id",
        "target": target,
        "sequence_len": dataloader_config["sequence_len"],
    }
    if target == "valid":
        kwargs["valid_num_negatives"] = dataloader_config[
            "valid_num_negatives"
        ]
        kwargs["random_seed"] = dataloader_config["random_seed"]

    dataset = EvalDataset(**kwargs)
    loader = DataLoader(
        dataset,
        batch_size=1 if target == "test" else config["train"]["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    return dataset, loader


def build_model(mode, config, icontext_dim, device):
    model_config = config["model"]
    data_dir = DATA_ROOT / f"beauty1_{mode}"
    with (data_dir / "iid2iindex.pkl").open("rb") as file:
        iid2iindex = pickle.load(file)

    if mode == "id":
        item_features = None
        item_feature_dim = 0
    else:
        item_features = _load_feature_matrix(str(data_dir), "fusion")
        item_feature_dim = item_features.shape[1]

    num_known_item = model_config.get("num_known_item")
    if isinstance(num_known_item, float):
        num_known_item = int(len(iid2iindex) * num_known_item)

    model = Carca(
        num_items=len(iid2iindex),
        ifeatures=item_features,
        ifeature_dim=item_feature_dim,
        icontext_dim=icontext_dim,
        hidden_dim=model_config["hidden_dim"],
        num_known_item=num_known_item,
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        dropout_prob=model_config["dropout_prob"],
        random_seed=model_config.get("random_seed"),
        feature_mode=mode,
        id_emb_dim=model_config.get("id_emb_dim", 64),
    ).to(device)

    checkpoint = (
        RUNS_ROOT
        / f"beauty1_{mode}"
        / "proxyrca"
        / "pths"
        / "model.pth"
    )
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def build_token_translation(dataset, mode):
    mode_dir = DATA_ROOT / f"beauty1_{mode}"
    with (mode_dir / "iid2iindex.pkl").open("rb") as file:
        mode_iid2iindex = pickle.load(file)

    shared_iids = set(dataset.iid2iindex)
    if shared_iids != set(mode_iid2iindex):
        raise RuntimeError(
            f"Item IDs in beauty1_{mode} do not match beauty1_id"
        )

    translation = torch.zeros(max(dataset.iindex2iid) + 1, dtype=torch.long)
    for shared_index, iid in dataset.iindex2iid.items():
        translation[shared_index] = mode_iid2iindex[iid]
    return translation


def iter_model_rows(mode, target, device, model_config, eval_config):
    dataset, loader = build_loader(target, eval_config)
    model = build_model(mode, model_config, dataset.icontext_dim, device)
    token_translation = build_token_translation(dataset, mode)

    with torch.no_grad():
        for batch in loader:
            profile_tokens = token_translation[batch["profile_tokens"]].to(device)
            extract_tokens = token_translation[batch["extract_tokens"]].to(device)
            logits = model(
                profile_tokens,
                batch["profile_icontexts"].to(device),
                extract_tokens,
                batch["extract_icontexts"].to(device),
            )
            if not torch.isfinite(logits).all():
                raise RuntimeError(f"{target}/{mode}: non-finite scores")

            for index in range(logits.shape[0]):
                yield {
                    "user": int(batch["uindex"][index]),
                    "candidates": batch["extract_tokens"][index].numpy(),
                    "labels": batch["labels"][index].numpy(),
                    "scores": logits[index].cpu().numpy().astype(np.float32),
                }


def normalize_scores(scores, method):
    if method == "raw":
        return scores
    if method == "zscore":
        return (scores - scores.mean()) / max(float(scores.std()), 1e-8)
    if method == "minmax":
        return (scores - scores.min()) / max(
            float(scores.max() - scores.min()), 1e-8
        )
    if method == "rank":
        order = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(scores.size)
        return 1.0 - ranks.astype(np.float32) / max(scores.size - 1, 1)
    raise ValueError(f"Unknown normalization: {method}")


def positions_of_truth(scores, truth_index):
    return int(np.flatnonzero(np.argsort(-scores, kind="stable") == truth_index)[0])


def metrics_from_positions(positions, ks):
    positions = np.asarray(positions)
    metrics = {}
    for k in ks:
        hits = positions < k
        metrics[f"Recall@{k}"] = float(hits.mean())
        metrics[f"NDCG@{k}"] = float(
            np.where(hits, 1.0 / np.log2(positions + 2), 0.0).mean()
        )
    return metrics


def fuse_scores(scores, weights, normalization):
    return sum(
        weights[mode] * normalize_scores(scores[mode], normalization)
        for mode in MODES
    )


def select_fusion(valid_scores, valid_truth):
    best = None
    for normalization in NORMALIZATIONS:
        normalized = {
            mode: [normalize_scores(row, normalization) for row in valid_scores[mode]]
            for mode in MODES
        }
        for fusion_units in range(21):
            weights = {
                "fusion": fusion_units / 20,
                "id": (20 - fusion_units) / 20,
            }
            positions = [
                positions_of_truth(
                    sum(
                        weights[mode] * normalized[mode][row_index]
                        for mode in MODES
                    ),
                    valid_truth[row_index],
                )
                for row_index in range(len(valid_truth))
            ]
            metrics = metrics_from_positions(positions, [10])
            key = (metrics["NDCG@10"], metrics["Recall@10"], weights["fusion"])
            if best is None or key > best["key"]:
                best = {
                    "key": key,
                    "normalization": normalization,
                    "weights": weights,
                    "metrics": metrics,
                }
    del best["key"]
    return best


def require_aligned_rows(reference, candidate, mode, target):
    for field in ("user", "candidates", "labels"):
        if not np.array_equal(reference[field], candidate[field]):
            raise RuntimeError(f"{target}/{mode}: {field} alignment mismatch")


def collect_validation_scores(configs, device):
    streams = [
        iter_model_rows(mode, "valid", device, configs[mode], configs["fusion"])
        for mode in MODES
    ]
    scores = {mode: [] for mode in MODES}
    truths = []
    end = object()

    for rows in itertools.zip_longest(*streams, fillvalue=end):
        if any(row is end for row in rows):
            raise RuntimeError("Validation streams have different lengths")
        reference = rows[0]
        require_aligned_rows(reference, rows[1], MODES[1], "valid")
        truths.append(int(reference["labels"].argmax()))
        for index, mode in enumerate(MODES):
            scores[mode].append(rows[index]["scores"])

    if not truths:
        raise RuntimeError("Validation split is empty")
    return scores, np.asarray(truths)


def evaluate_test(configs, device, selected):
    streams = [
        iter_model_rows(mode, "test", device, configs[mode], configs["fusion"])
        for mode in MODES
    ]
    single_positions = {mode: [] for mode in MODES}
    fused_positions = []
    end = object()

    for rows in itertools.zip_longest(*streams, fillvalue=end):
        if any(row is end for row in rows):
            raise RuntimeError("Test streams have different lengths")
        reference = rows[0]
        require_aligned_rows(reference, rows[1], MODES[1], "test")
        truth = int(reference["labels"].argmax())
        scores = {mode: rows[index]["scores"] for index, mode in enumerate(MODES)}

        for mode in MODES:
            single_positions[mode].append(
                positions_of_truth(scores[mode], truth)
            )
        fused = fuse_scores(scores, selected["weights"], selected["normalization"])
        fused_positions.append(positions_of_truth(fused, truth))

    if not fused_positions:
        raise RuntimeError("Test split is empty")
    return {
        **{
            f"single_{mode}": metrics_from_positions(
                single_positions[mode], TEST_KS
            )
            for mode in MODES
        },
        "late_fusion": metrics_from_positions(fused_positions, TEST_KS),
    }


def select_device():
    if not torch.cuda.is_available():
        print("CUDA is unavailable; using CPU.")
        return torch.device("cpu")

    capability = torch.cuda.get_device_capability()
    architecture = f"sm_{capability[0]}{capability[1]}"
    supported_architectures = torch.cuda.get_arch_list()
    if architecture not in supported_architectures:
        print(
            f"PyTorch does not support {architecture} "
            f"(supported: {', '.join(supported_architectures)}); using CPU."
        )
        return torch.device("cpu")

    return torch.device("cuda")


def main():
    EvalDataset.data_root = str(DATA_ROOT)
    configs = {mode: load_config(mode) for mode in MODES}
    device = select_device()
    print(f"Using device: {device}")

    valid_scores, valid_truth = collect_validation_scores(configs, device)
    selected = select_fusion(valid_scores, valid_truth)
    test_metrics = evaluate_test(configs, device, selected)

    result = {
        "dataset": "beauty",
        "models": {
            "fusion": "runs/beauty1_fusion/proxyrca/pths/model.pth",
            "id": "runs/beauty1_id/proxyrca/pths/model.pth",
        },
        "selection": {
            **selected,
            "criterion": "validation NDCG@10, then Recall@10",
        },
        "test": test_metrics,
    }

    results_dir = PROJECT_ROOT / "late_fusion" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_id = os.environ.get("SLURM_JOB_ID", "manual")
    result_path = results_dir / f"id_late_fusion_{run_id}.json"
    with result_path.open("w") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))
    print(f"Saved results to {result_path}")


if __name__ == "__main__":
    main()
