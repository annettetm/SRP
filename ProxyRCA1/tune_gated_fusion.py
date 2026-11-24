import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from late_fusion.evaluate_beauty_late_fusion import (
    MODES,
    NORMALIZATIONS,
    calculate_metrics,
    normalize_scores,
)
from late_fusion.gating import (
    IdContentScoreGate,
    ThreeWayScoreGate,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tune CARCA candidate-wise gated late fusion.",
    )
    parser.add_argument("--gate", choices=("gated2", "gated3", "both"), default="both")
    parser.add_argument("--score_dir", type=Path, default=PROJECT_ROOT / "late_fusion" / "scores")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "runs" / "gate_tuning" / "best_gate_params.json")
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=str, default="50,100,200")
    parser.add_argument("--lr", type=str, default="0.003,0.01,0.03")
    parser.add_argument("--weight_decay", type=str, default="0,0.0001,0.001")
    return parser.parse_args()


def csv_float(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def csv_int(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def latest_score_file(score_dir, mode):
    files = list(score_dir.glob(f"valid_{mode}_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No validation score file found for mode={mode} in {score_dir}"
        )
    return max(files, key=lambda path: path.stat().st_mtime)


def load_scores(score_dir):
    scores = {}
    reference_users = None
    reference_candidates = None
    reference_labels = None

    for mode in MODES:
        path = latest_score_file(score_dir, mode)
        data = np.load(path)
        users = data["users"]
        candidates = data["candidates"]
        labels = data["labels"]

        if reference_users is None:
            reference_users = users
            reference_candidates = candidates
            reference_labels = labels
        elif (
            not np.array_equal(users, reference_users)
            or not np.array_equal(candidates, reference_candidates)
            or not np.array_equal(labels, reference_labels)
        ):
            raise RuntimeError(f"Validation score alignment mismatch: {path}")

        scores[mode] = data["scores"]

    return scores, reference_labels


def prepare_inputs(normalized_scores, labels):
    inputs = np.stack(
        [normalized_scores[mode] for mode in MODES],
        axis=-1,
    ).astype(np.float32, copy=False)
    valid_mask = np.isfinite(inputs).all(axis=-1)

    inputs = np.where(valid_mask[..., None], inputs, 0.0)
    targets = labels.argmax(axis=1).astype(np.int64)

    if np.any(~valid_mask[np.arange(len(targets)), targets]):
        raise RuntimeError("A target label points to a padded candidate")
    return inputs, valid_mask, targets


def train_gate(gate, inputs, valid_mask, targets, train_users, epochs, lr, weight_decay, device):
    gate = gate.to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr, weight_decay=weight_decay)
    score_tensor = torch.from_numpy(inputs).to(device)
    mask_tensor = torch.from_numpy(valid_mask).to(device)
    target_tensor = torch.from_numpy(targets).to(device)
    train_tensor = torch.as_tensor(train_users, dtype=torch.long, device=device)

    gate.train()
    for _ in range(epochs):
        fused_scores, _ = gate(score_tensor[train_tensor])
        fused_scores = fused_scores.masked_fill(
            ~mask_tensor[train_tensor],
            -torch.inf,
        )
        loss = F.cross_entropy(fused_scores, target_tensor[train_tensor])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    gate.eval()
    return gate


def evaluate_gate(gate, inputs, valid_mask, labels, holdout_users, device):
    with torch.no_grad():
        fused_scores, mean_weights = gate(
            torch.from_numpy(inputs[holdout_users]).to(device)
        )
        fused_scores = fused_scores.masked_fill(
            ~torch.from_numpy(valid_mask[holdout_users]).to(device),
            -torch.inf,
        )

    mean_weights = mean_weights.cpu().numpy()
    holdout_valid_mask = valid_mask[holdout_users]
    mean_weights = mean_weights[holdout_valid_mask].mean(axis=0)

    return (
        fused_scores.cpu().numpy(),
        mean_weights,
        labels[holdout_users],
    )


def search_gate(gate_name, normalized_scores, labels, args, device):
    inputs, valid_mask, targets = prepare_inputs(normalized_scores, labels)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(inputs))
    holdout_count = max(1, int(len(inputs) * args.holdout))
    holdout_users = order[:holdout_count]
    train_users = order[holdout_count:]

    best = None
    gate_class = IdContentScoreGate if gate_name == "gated2" else ThreeWayScoreGate

    for epochs in args.epochs:
        for lr in args.lr:
            for weight_decay in args.weight_decay:
                torch.manual_seed(args.seed)
                gate = train_gate(
                    gate_class(),
                    inputs,
                    valid_mask,
                    targets,
                    train_users,
                    epochs,
                    lr,
                    weight_decay,
                    device,
                )
                fused, mean_weights, holdout_labels = evaluate_gate(
                    gate,
                    inputs,
                    valid_mask,
                    labels,
                    holdout_users,
                    device,
                )
                metrics = calculate_metrics(fused, holdout_labels, [10])
                key = (metrics["NDCG@10"], metrics["Recall@10"])

                if best is None or key > best["key"]:
                    best = {
                        "key": key,
                        "gate": gate_name,
                        "epochs": epochs,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "holdout_ndcg10": metrics["NDCG@10"],
                        "holdout_recall10": metrics["Recall@10"],
                        "mean_weights": {
                            mode: float(value)
                            for mode, value in zip(MODES, mean_weights)
                        },
                        "gate_state": {
                            name: value.detach().cpu().tolist()
                            for name, value in gate.state_dict().items()
                        },
                    }

    return best


def main():
    args = parse_args()
    args.epochs = csv_int(args.epochs)
    args.lr = csv_float(args.lr)
    args.weight_decay = csv_float(args.weight_decay)

    if not 0.0 < args.holdout < 1.0:
        raise ValueError("--holdout must be between 0 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    scores, labels = load_scores(args.score_dir)
    gate_names = ("gated2", "gated3") if args.gate == "both" else (args.gate,)
    results = {}

    for gate_name in gate_names:
        gate_best = None
        for normalization in NORMALIZATIONS:
            normalized = {
                mode: normalize_scores(scores[mode], normalization)
                for mode in MODES
            }
            candidate = search_gate(
                gate_name,
                normalized,
                labels,
                args,
                device,
            )
            candidate["normalization"] = normalization
            key = (
                candidate["holdout_ndcg10"],
                candidate["holdout_recall10"],
            )
            if gate_best is None or key > gate_best["key"]:
                gate_best = candidate
                gate_best["key"] = key

        gate_best.pop("key", None)
        gate_best.pop("gate_state", None)
        results[gate_name] = gate_best
        print(
            gate_name,
            json.dumps(gate_best, sort_keys=True),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    with temporary.open("w") as file:
        json.dump(
            {
                "selection_rule": "maximize holdout NDCG@10, then holdout Recall@10",
                "seed": args.seed,
                "holdout": args.holdout,
                "gates": results,
            },
            file,
            indent=2,
        )
    temporary.replace(args.output)
    print(f"Tuning result: {args.output}")


if __name__ == "__main__":
    main()
