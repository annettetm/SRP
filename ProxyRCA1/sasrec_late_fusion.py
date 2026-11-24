import argparse
import gc
import itertools
import json
import os
from datetime import datetime

import numpy as np
import torch

import solvers
from late_fusion.gating import (
    IdContentScoreGate,
    ThreeWayScoreGate,
    apply_id_content_score_gate,
    apply_three_way_score_gate,
    fit_id_content_score_gate,
    fit_three_way_score_gate,
)


ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs")
DATASETS = {
    "beauty1": {"prefix": "beauty1", "out": "late_fusion_beauty1_sasrecpp.json"},
    "micro": {"prefix": "micro", "out": "late_fusion_micro_sasrecpp.json"},
}
MODES = ("id", "image", "text")
NORMALIZATIONS = ("raw", "zscore", "minmax", "rank")
KS = [1, 5, 10, 20, 50, 100]
CHUNK_USERS = 64


def run_name_for(dataset, mode):
    return f"{DATASETS[dataset]['prefix']}_sasrecpp_{mode}"


def load_solver(dataset, mode):
    run_name = run_name_for(dataset, mode)
    run_folder = os.path.join(RUNS, run_name)
    with open(os.path.join(run_folder, "config-lock.json")) as file:
        config = json.load(file)

    config["name"] = run_name + "_late_fusion"
    config["run_dir"] = os.path.join(run_folder, "late_fusion_eval")
    os.makedirs(config["run_dir"], exist_ok=True)

    solver = getattr(solvers, config["solver"])(config)
    solver.model.load_state_dict(
        torch.load(
            os.path.join(run_folder, "pths", "model.pth"),
            map_location=solver.device,
        )
    )
    solver.model.eval()
    return solver


def iter_rows(solver, loader):
    with torch.no_grad():
        for batch in loader:
            logits = solver.calculate_forward(batch).cpu().numpy().astype(np.float32)
            labels = batch["labels"].numpy()
            candidates = batch["extract_tokens"].numpy()
            users = np.asarray(batch["uindex"]).reshape(-1)
            for i in range(len(logits)):
                yield int(users[i]), candidates[i], labels[i], logits[i]


def collect(solver, loader):
    return list(iter_rows(solver, loader))


def normalize_scores(scores, method):
    if method == "raw":
        return np.asarray(scores)
    if method == "zscore":
        std = np.maximum(scores.std(axis=-1, keepdims=True), 1e-8)
        return (scores - scores.mean(axis=-1, keepdims=True)) / std
    if method == "minmax":
        low = scores.min(axis=-1, keepdims=True)
        span = np.maximum(scores.max(axis=-1, keepdims=True) - low, 1e-8)
        return (scores - low) / span
    if method == "rank":
        order = np.argsort(-scores, axis=-1, kind="stable")
        ranks = np.argsort(order, axis=-1, kind="stable")
        return 1.0 - ranks / max(scores.shape[-1] - 1, 1)
    raise ValueError(f"unknown normalization: {method}")


def positions_of_truth(scores, truth_index):
    order = np.argsort(-scores, axis=-1, kind="stable")
    return np.argmax(order == truth_index[..., None], axis=-1)


def calculate_metrics(scores, labels, ks):
    truth = np.asarray(labels).argmax(axis=-1)
    positions = positions_of_truth(scores, truth)
    result = {}
    for k in ks:
        hit = positions < k
        result[f"Recall@{k}"] = float(hit.mean())
        result[f"NDCG@{k}"] = float(
            np.where(hit, 1.0 / np.log2(positions + 2), 0.0).mean()
        )
    return result


def metrics_from_positions(positions, ks):
    result = {}
    for k in ks:
        hit = positions < k
        result[f"Recall@{k}"] = float(hit.mean())
        result[f"NDCG@{k}"] = float(
            np.where(hit, 1.0 / np.log2(positions + 2), 0.0).mean()
        )
    return result


def generate_weight_grid(denominator):
    for id_units in range(denominator + 1):
        for image_units in range(denominator - id_units + 1):
            text_units = denominator - id_units - image_units
            yield (
                id_units / denominator,
                image_units / denominator,
                text_units / denominator,
            )


def fuse_scores(normalized_scores, weights):
    valid_mask = np.isfinite(normalized_scores["id"])
    fused = np.full(normalized_scores["id"].shape, -np.inf, dtype=np.float32)
    fused[valid_mask] = 0.0

    for mode, weight in zip(MODES, weights):
        if not np.array_equal(
            np.isfinite(normalized_scores[mode]),
            valid_mask,
        ):
            raise RuntimeError(
                f"{mode}: padded candidate-mask alignment mismatch"
            )
        if weight > 0:
            fused[valid_mask] += (
                weight * normalized_scores[mode][valid_mask]
            )
    return fused


def selection_key(metrics, weights):
    return (
        metrics["NDCG@10"],
        metrics["Recall@10"],
        weights[1],
        weights[2],
        weights[0],
    )


def search_weights(valid_scores, valid_labels):
    best = None

    # Same coarse-to-fine static search as the CARCA implementation.
    for normalization in NORMALIZATIONS:
        normalized = {
            mode: normalize_scores(valid_scores[mode], normalization)
            for mode in MODES
        }
        for weights in generate_weight_grid(20):
            fused = fuse_scores(normalized, weights)
            truth = valid_labels.argmax(axis=-1)
            metrics = metrics_from_positions(
                positions_of_truth(fused, truth),
                [10],
            )
            candidate = {
                "normalization": normalization,
                "weights": weights,
                "metrics": metrics,
            }
            if best is None or selection_key(
                metrics, weights
            ) > selection_key(best["metrics"], best["weights"]):
                best = candidate

    normalized = {
        mode: normalize_scores(valid_scores[mode], best["normalization"])
        for mode in MODES
    }
    coarse_weights = best["weights"]
    truth = valid_labels.argmax(axis=-1)

    for weights in generate_weight_grid(100):
        if any(
            abs(weights[index] - coarse_weights[index]) > 0.051
            for index in range(3)
        ):
            continue
        fused = fuse_scores(normalized, weights)
        metrics = metrics_from_positions(
            positions_of_truth(fused, truth),
            [10],
        )
        if selection_key(metrics, weights) > selection_key(
            best["metrics"], best["weights"]
        ):
            best = {
                "normalization": best["normalization"],
                "weights": weights,
                "metrics": metrics,
            }
    return best


def fit_best_gate(fit_fn, apply_fn, valid_scores, valid_labels, device):
    best = None
    for normalization in NORMALIZATIONS:
        normalized = {
            mode: normalize_scores(
                valid_scores[mode], normalization
            ).astype(np.float32)
            for mode in MODES
        }
        gate = fit_fn(normalized, valid_labels.astype(np.int64), device)
        fused, mean_weights = apply_fn(gate, normalized)
        truth = valid_labels.argmax(axis=-1)
        metrics = metrics_from_positions(
            positions_of_truth(fused, truth),
            [10],
        )
        key = (metrics["NDCG@10"], metrics["Recall@10"])
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "normalization": normalization,
                "gate_state": {
                    name: value.detach().cpu().clone()
                    for name, value in gate.state_dict().items()
                },
                "metrics": metrics,
                "mean_weights": mean_weights,
            }
    return best


class GateStream:
    def __init__(self, chosen, gate_class, apply_fn, device):
        self.normalization = chosen["normalization"]
        self.apply_fn = apply_fn
        self.gate = gate_class().to(device)
        self.gate.load_state_dict(chosen["gate_state"])
        self.rows = {mode: [] for mode in MODES}
        self.truths = []
        self.positions = []
        self.weight_sum = np.zeros(3, dtype=np.float64)
        self.candidates = 0

    def add(self, raw_scores, truth):
        for mode in MODES:
            normalized = normalize_scores(
                raw_scores[mode], self.normalization
            ).astype(np.float32)
            self.rows[mode].append(normalized)
        self.truths.append(truth)
        if len(self.truths) >= CHUNK_USERS:
            self.flush()

    def flush(self):
        if not self.truths:
            return

        width = max(row.shape[0] for row in self.rows["id"])
        padded = {}
        for mode in MODES:
            block = np.full(
                (len(self.truths), width),
                -np.inf,
                dtype=np.float32,
            )
            for i, row in enumerate(self.rows[mode]):
                block[i, : row.shape[0]] = row
            padded[mode] = block

        fused, mean_weights = self.apply_fn(self.gate, padded)
        truth = np.asarray(self.truths, dtype=np.int64)
        self.positions.extend(
            int(position)
            for position in positions_of_truth(fused, truth)
        )

        n_candidates = sum(
            row.shape[0] for row in self.rows["id"]
        )
        self.weight_sum += (
            np.asarray(mean_weights, dtype=np.float64) * n_candidates
        )
        self.candidates += n_candidates

        for mode in MODES:
            self.rows[mode].clear()
        self.truths.clear()

    def finish(self):
        self.flush()
        metrics = metrics_from_positions(
            np.asarray(self.positions),
            KS,
        )
        mean_weights = (
            self.weight_sum / self.candidates
            if self.candidates
            else np.full(3, np.nan)
        )
        return metrics, mean_weights


def align_rows(reference, rows, mode):
    for ref_row, row in zip(reference, rows):
        if ref_row[0] != row[0]:
            raise RuntimeError(f"{mode}: validation user alignment mismatch")
        if not np.array_equal(ref_row[1], row[1]):
            raise RuntimeError(
                f"{mode}: validation candidate alignment mismatch"
            )


def write_json(path, data):
    temporary = path + ".tmp"
    with open(temporary, "w") as file:
        json.dump(data, file, indent=2)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(
        description="SASRec++ late fusion with CARCA-style static and gated methods."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        required=True,
    )
    args = parser.parse_args()
    dataset = args.dataset

    solvers_by_mode = {
        mode: load_solver(dataset, mode)
        for mode in MODES
    }
    device = solvers_by_mode["id"].device

    print(f"Method: SASRec++")
    print(f"Dataset: {DATASETS[dataset]['prefix']}")
    print(f"Device: {device}")

    valid_rows = {
        mode: collect(
            solvers_by_mode[mode],
            solvers_by_mode[mode].valid_dataloader,
        )
        for mode in MODES
    }

    reference = valid_rows["id"]
    for mode in MODES[1:]:
        if len(valid_rows[mode]) != len(reference):
            raise RuntimeError(
                f"{mode}: validation row count does not match id"
            )
        align_rows(reference, valid_rows[mode], mode)

    valid_scores = {
        mode: np.stack([row[3] for row in valid_rows[mode]])
        for mode in MODES
    }
    valid_labels = np.stack(
        [row[2] for row in reference]
    ).astype(np.int64)

    individual_valid_metrics = {}
    for mode in MODES:
        truth = valid_labels.argmax(axis=-1)
        individual_valid_metrics[mode] = metrics_from_positions(
            positions_of_truth(valid_scores[mode], truth),
            [10],
        )
        print(
            f"valid/{mode}: "
            f"Recall@10={individual_valid_metrics[mode]['Recall@10']:.6f}, "
            f"NDCG@10={individual_valid_metrics[mode]['NDCG@10']:.6f}"
        )

    best = search_weights(valid_scores, valid_labels)
    locked_normalization = best["normalization"]
    locked_weights = tuple(best["weights"])
    print(
        "LOCKED FROM VALIDATION: "
        f"normalization={locked_normalization}, "
        f"weights(id,image,text)={locked_weights}, "
        f"NDCG@10={best['metrics']['NDCG@10']:.6f}"
    )

    gated3_best = fit_best_gate(
        fit_three_way_score_gate,
        apply_three_way_score_gate,
        valid_scores,
        valid_labels,
        device,
    )
    print(
        "GATED3 FUSION LOCKED FROM VALIDATION: "
        f"normalization={gated3_best['normalization']}, "
        f"mean_weights(id,image,text)="
        f"{tuple(float(value) for value in gated3_best['mean_weights'])}, "
        f"NDCG@10={gated3_best['metrics']['NDCG@10']:.6f}"
    )

    gated2_best = fit_best_gate(
        fit_id_content_score_gate,
        apply_id_content_score_gate,
        valid_scores,
        valid_labels,
        device,
    )
    print(
        "GATED2 FUSION LOCKED FROM VALIDATION: "
        f"normalization={gated2_best['normalization']}, "
        f"mean_weights(id,image,text)="
        f"{tuple(float(value) for value in gated2_best['mean_weights'])}, "
        f"NDCG@10={gated2_best['metrics']['NDCG@10']:.6f}"
    )

    del valid_rows, valid_scores, valid_labels
    gc.collect()

    gate3_stream = GateStream(
        gated3_best,
        ThreeWayScoreGate,
        apply_three_way_score_gate,
        device,
    )
    gate2_stream = GateStream(
        gated2_best,
        IdContentScoreGate,
        apply_id_content_score_gate,
        device,
    )

    single_positions = {mode: [] for mode in MODES}
    fused_positions = []
    streams = [
        iter_rows(
            solvers_by_mode[mode],
            solvers_by_mode[mode].test_dataloader,
        )
        for mode in MODES
    ]

    end = object()
    for rows in itertools.zip_longest(*streams, fillvalue=end):
        if any(row is end for row in rows):
            raise RuntimeError("test streams have different lengths")

        ref_user, ref_candidates, ref_labels, _ = rows[0]
        for row in rows[1:]:
            if row[0] != ref_user:
                raise RuntimeError("test user alignment mismatch")
            if not np.array_equal(row[1], ref_candidates):
                raise RuntimeError("test candidate alignment mismatch")

        truth = int(np.argmax(ref_labels))
        raw_scores = {
            mode: rows[index][3]
            for index, mode in enumerate(MODES)
        }

        truth_array = np.array([truth])
        for mode in MODES:
            position = positions_of_truth(
                raw_scores[mode][None, :],
                truth_array,
            )[0]
            single_positions[mode].append(position)

        normalized = {
            mode: normalize_scores(
                raw_scores[mode],
                locked_normalization,
            )
            for mode in MODES
        }
        fused = sum(
            locked_weights[index] * normalized[mode]
            for index, mode in enumerate(MODES)
        )
        fused_positions.append(
            positions_of_truth(
                fused[None, :],
                truth_array,
            )[0]
        )

        gate3_stream.add(raw_scores, truth)
        gate2_stream.add(raw_scores, truth)

    individual_test_metrics = {
        mode: metrics_from_positions(
            np.asarray(single_positions[mode]),
            KS,
        )
        for mode in MODES
    }
    late_fusion_test_metrics = metrics_from_positions(
        np.asarray(fused_positions),
        KS,
    )
    gated3_test_metrics, gated3_test_weights = gate3_stream.finish()
    gated2_test_metrics, gated2_test_weights = gate2_stream.finish()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    static_result = {
        "run_id": run_id,
        "project_root": ROOT,
        "method": "sasrecpp",
        "dataset": DATASETS[dataset]["prefix"],
        "selection_rule": "maximize validation NDCG@10",
        "normalization": locked_normalization,
        "weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, locked_weights)
        },
        "validation_metrics": best["metrics"],
        "individual_valid_metrics": individual_valid_metrics,
        "individual_test_metrics": individual_test_metrics,
        "late_fusion_test_metrics": late_fusion_test_metrics,
    }

    gated3_result = {
        "run_id": run_id,
        "project_root": ROOT,
        "method": "sasrecpp",
        "dataset": DATASETS[dataset]["prefix"],
        "gate": "candidate-wise three-way softmax over modality scores",
        "selection_rule": "maximize validation NDCG@10",
        "normalization": gated3_best["normalization"],
        "validation_metrics": gated3_best["metrics"],
        "validation_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated3_best["mean_weights"])
        },
        "test_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated3_test_weights)
        },
        "test_metrics": gated3_test_metrics,
        "projection_weight": gated3_best["gate_state"][
            "three_way_gate_proj.weight"
        ].tolist(),
        "projection_bias": gated3_best["gate_state"][
            "three_way_gate_proj.bias"
        ].tolist(),
    }

    gated2_result = {
        "run_id": run_id,
        "project_root": ROOT,
        "method": "sasrecpp",
        "dataset": DATASETS[dataset]["prefix"],
        "gate": "candidate-wise sigmoid between ID and mean image/text scores",
        "selection_rule": "maximize validation NDCG@10",
        "normalization": gated2_best["normalization"],
        "validation_metrics": gated2_best["metrics"],
        "validation_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated2_best["mean_weights"])
        },
        "test_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated2_test_weights)
        },
        "test_metrics": gated2_test_metrics,
        "projection_weight": gated2_best["gate_state"][
            "id_content_gate_proj.weight"
        ].tolist(),
        "projection_bias": gated2_best["gate_state"][
            "id_content_gate_proj.bias"
        ].tolist(),
    }

    out_path = os.path.join(
        RUNS,
        DATASETS[dataset]["out"],
    )
    base_path = out_path[:-len(".json")]
    gated3_path = f"{base_path}_gated3.json"
    gated2_path = f"{base_path}_gated2.json"

    write_json(out_path, static_result)
    write_json(gated3_path, gated3_result)
    write_json(gated2_path, gated2_result)

    print(
        "SASREC++ LATE FUSION TEST: "
        f"Recall@10={late_fusion_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={late_fusion_test_metrics['NDCG@10']:.6f}"
    )
    print(
        "SASREC++ GATED3 LATE FUSION TEST: "
        f"Recall@10={gated3_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={gated3_test_metrics['NDCG@10']:.6f}"
    )
    print(
        "SASREC++ GATED2 LATE FUSION TEST: "
        f"Recall@10={gated2_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={gated2_test_metrics['NDCG@10']:.6f}"
    )
    print(f"Static result file: {out_path}")
    print(f"Gated3 result file: {gated3_path}")
    print(f"Gated2 result file: {gated2_path}")
    print("SUCCESS: SASRec++ late-fusion evaluation completed.")


if __name__ == "__main__":
    main()
