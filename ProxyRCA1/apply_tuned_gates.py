import argparse
import json
import pickle
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from late_fusion.evaluate_beauty_late_fusion import (
    MODES,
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
        description="Apply tuned hyperparameters to gated CARCA late fusion.",
    )
    parser.add_argument(
        "--params",
        type=Path,
        default=PROJECT_ROOT / "runs" / "gate_tuning" / "best_gate_params.json",
    )
    parser.add_argument(
        "--score_dir",
        type=Path,
        default=PROJECT_ROOT / "late_fusion" / "scores",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "runs" / "gate_tuning" / "applied_gate_results.json",
    )
    parser.add_argument(
        "--gate",
        choices=("gated2", "gated3", "both"),
        default="both",
    )
    return parser.parse_args()


def latest_file(score_dir, target, mode):
    files = list(score_dir.glob(f"{target}_{mode}_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"No {target} score file found for mode={mode} in {score_dir}"
        )
    return max(files, key=lambda path: path.stat().st_mtime)


def load_target_scores(score_dir, target):
    scores = {}
    metadata = None
    for mode in MODES:
        path = latest_file(score_dir, target, mode)
        data = np.load(path)
        current = {
            "users": data["users"],
            "candidates": data["candidates"],
            "labels": data["labels"],
        }
        if metadata is None:
            metadata = current
        elif any(
            not np.array_equal(current[key], metadata[key])
            for key in ("users", "candidates", "labels")
        ):
            raise RuntimeError(
                f"{target}: score alignment mismatch for mode={mode}"
            )
        scores[mode] = data["scores"]
    return scores, metadata


def prepare_inputs(normalized_scores, labels):
    inputs = np.stack(
        [normalized_scores[mode] for mode in MODES],
        axis=-1,
    ).astype(np.float32, copy=False)
    valid_mask = np.isfinite(inputs).all(axis=-1)
    inputs = np.where(valid_mask[..., None], inputs, 0.0)
    targets = labels.argmax(axis=1).astype(np.int64)
    return inputs, valid_mask, targets


def train_gate(gate, normalized_scores, labels, epochs, lr, weight_decay, device):
    inputs, valid_mask, targets = prepare_inputs(normalized_scores, labels)
    gate = gate.to(device)
    optimizer = torch.optim.Adam(
        gate.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scores_tensor = torch.from_numpy(inputs).to(device)
    mask_tensor = torch.from_numpy(valid_mask).to(device)
    targets_tensor = torch.from_numpy(targets).to(device)

    torch.manual_seed(2026)
    gate.train()
    for _ in range(epochs):
        fused_scores, _ = gate(scores_tensor)
        fused_scores = fused_scores.masked_fill(~mask_tensor, -torch.inf)
        loss = F.cross_entropy(fused_scores, targets_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    gate.eval()
    return gate


def apply_gate(gate, normalized_scores, metadata, device):
    inputs, valid_mask, _ = prepare_inputs(
        normalized_scores,
        metadata["labels"],
    )
    with torch.no_grad():
        fused_scores, weights = gate(
            torch.from_numpy(inputs).to(device)
        )
        fused_scores = fused_scores.masked_fill(
            ~torch.from_numpy(valid_mask).to(device),
            -torch.inf,
        )

    weights = weights.cpu().numpy()
    mean_weights = weights[valid_mask].mean(axis=0)
    return fused_scores.cpu().numpy(), mean_weights


def compute_popularity_buckets(test_metadata):
    with open(
        PROJECT_ROOT / "data" / "beauty1_id" / "uindex2urows_train.pkl",
        "rb",
    ) as file:
        uindex2urows_train = pickle.load(file)

    counts = defaultdict(int)
    for urows in uindex2urows_train.values():
        for item_index, _, _ in urows:
            counts[int(item_index)] += 1

    values = np.array(
        [count for count in counts.values()],
        dtype=np.float64,
    )
    if len(values) == 0:
        return counts, lambda item_id: "unseen"

    edges = np.quantile(values, [0.0, 1 / 3, 2 / 3, 1.0])
    labels = ("cold", "mid", "popular")

    def bucket_for(item_id):
        count = counts.get(int(item_id), 0)
        if count == 0:
            return "unseen"
        index = np.searchsorted(edges[1:-1], count, side="right")
        return labels[min(int(index), 2)]

    return counts, bucket_for


def save_popularity_analysis(
    gate_name,
    gate,
    normalized_scores,
    test_metadata,
    device,
    output_dir,
):
    inputs, valid_mask, _ = prepare_inputs(
        normalized_scores,
        test_metadata["labels"],
    )
    with torch.no_grad():
        _, weights = gate(torch.from_numpy(inputs).to(device))

    weights = weights.cpu().numpy()
    counts, bucket_for = compute_popularity_buckets(test_metadata)
    weight_names = (
        ("id", "content")
        if gate_name == "gated2"
        else ("id", "image", "text")
    )
    item_weight_sum = defaultdict(
        lambda: np.zeros(len(weight_names), dtype=np.float64)
    )
    item_weight_count = defaultdict(int)

    for user_index, candidate_ids in enumerate(test_metadata["candidates"]):
        for candidate_index, item_id in enumerate(candidate_ids):
            item_id = int(item_id)
            if item_id <= 0 or not valid_mask[user_index, candidate_index]:
                continue
            candidate_weights = weights[user_index, candidate_index]
            if gate_name == "gated2":
                candidate_weights = np.array(
                    [candidate_weights[0], candidate_weights[1:].sum()]
                )
            item_weight_sum[item_id] += candidate_weights
            item_weight_count[item_id] += 1

    item_rows = []
    for item_id in sorted(item_weight_sum):
        mean = item_weight_sum[item_id] / item_weight_count[item_id]
        row = {
            "item_id": item_id,
            "train_interactions": counts.get(item_id, 0),
            "popularity_bucket": bucket_for(item_id),
        }
        row.update(
            {
                f"{name}_weight": float(value)
                for name, value in zip(weight_names, mean)
            }
        )
        row["test_contexts"] = item_weight_count[item_id]
        item_rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{gate_name}_weights_by_item_popularity.csv"
    columns = [
        "item_id",
        "train_interactions",
        "popularity_bucket",
        *(f"{name}_weight" for name in weight_names),
        "test_contexts",
    ]
    with csv_path.open("w") as file:
        file.write(",".join(columns) + "\n")
        for row in item_rows:
            file.write(
                ",".join(str(row[column]) for column in columns)
                + "\n"
            )

    bucket_order = ("unseen", "cold", "mid", "popular")
    bucket_values = {
        bucket: {name: [] for name in weight_names}
        for bucket in bucket_order
    }
    for row in item_rows:
        bucket = row["popularity_bucket"]
        for name in weight_names:
            bucket_values[bucket][name].append(row[f"{name}_weight"])

    present = [
        bucket
        for bucket in bucket_order
        if any(bucket_values[bucket][name] for name in weight_names)
    ]
    heatmap = np.array([
        [
            np.median(bucket_values[bucket][name])
            if bucket_values[bucket][name]
            else np.nan
            for name in weight_names
        ]
        for bucket in present
    ])

    plotted_values = heatmap[np.isfinite(heatmap)]
    value_min = float(plotted_values.min())
    value_max = float(plotted_values.max())
    padding = max((value_max - value_min) * 0.1, 0.005)
    color_min = max(0.0, value_min - padding)
    color_max = min(1.0, value_max + padding)
    if color_min == color_max:
        if color_min == 0.0:
            color_max = 0.01
        else:
            color_min = 0.99

    fig, ax = plt.subplots(figsize=(7, 4.5))
    image = ax.imshow(
        heatmap,
        cmap="coolwarm",
        vmin=color_min,
        vmax=color_max,
    )
    ax.set_xticks(range(len(weight_names)))
    ax.set_xticklabels(weight_names)
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present)
    for row_index in range(len(present)):
        for column_index in range(3):
            value = heatmap[row_index, column_index]
            ax.text(
                column_index,
                row_index,
                "NA" if np.isnan(value) else f"{value:.3f}",
                ha="center",
                va="center",
                color="black",
                fontsize=10,
            )
    ax.set_title(f"{gate_name} median gate weight by item popularity")
    ax.set_xlabel("Modality" if gate_name == "gated3" else "Gate component")
    ax.set_ylabel("Popularity bucket")
    fig.colorbar(
        image,
        ax=ax,
        label="Median gate weight",
        format="%.3f",
    )
    fig.tight_layout()
    plot_path = output_dir / f"{gate_name}_weight_by_popularity.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    return str(csv_path), str(plot_path)


def main():
    args = parse_args()
    with args.params.open("r") as file:
        tuning = json.load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU is required")

    valid_scores, valid_metadata = load_target_scores(
        args.score_dir,
        "valid",
    )
    test_scores, test_metadata = load_target_scores(
        args.score_dir,
        "test",
    )

    gate_names = (
        ("gated2", "gated3")
        if args.gate == "both"
        else (args.gate,)
    )
    results = {}

    for gate_name in gate_names:
        params = tuning["gates"][gate_name]
        normalization = params["normalization"]
        valid_normalized = {
            mode: normalize_scores(valid_scores[mode], normalization)
            for mode in MODES
        }
        test_normalized = {
            mode: normalize_scores(test_scores[mode], normalization)
            for mode in MODES
        }

        gate_class = (
            IdContentScoreGate
            if gate_name == "gated2"
            else ThreeWayScoreGate
        )
        gate = train_gate(
            gate_class(),
            valid_normalized,
            valid_metadata["labels"],
            params["epochs"],
            params["lr"],
            params["weight_decay"],
            device,
        )

        test_scores_fused, test_mean_weights = apply_gate(
            gate,
            test_normalized,
            test_metadata,
            device,
        )
        test_metrics = calculate_metrics(
            test_scores_fused,
            test_metadata["labels"],
            [1, 5, 10, 20, 50, 100],
        )
        csv_path, plot_path = save_popularity_analysis(
            gate_name,
            gate,
            test_normalized,
            test_metadata,
            device,
            args.output.parent / "popularity_analysis",
        )

        results[gate_name] = {
            "gate": gate_name,
            "tuned_hyperparameters": {
                "normalization": normalization,
                "epochs": params["epochs"],
                "lr": params["lr"],
                "weight_decay": params["weight_decay"],
            },
            "test_mean_weights": {
                mode: float(value)
                for mode, value in zip(MODES, test_mean_weights)
            },
            "test_metrics": test_metrics,
            "popularity_analysis": {
                "csv": csv_path,
                "plot": plot_path,
            },
            "gate_state": {
                name: value.detach().cpu().tolist()
                for name, value in gate.state_dict().items()
            },
        }
        print(
            f"{gate_name}: "
            f"Recall@10={test_metrics['Recall@10']:.6f}, "
            f"NDCG@10={test_metrics['NDCG@10']:.6f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    with temporary.open("w") as file:
        json.dump(
            {
                "source_tuning_params": str(args.params),
                "gates": results,
            },
            file,
            indent=2,
        )
    temporary.replace(args.output)
    print(f"Applied gate results: {args.output}")


if __name__ == "__main__":
    main()
