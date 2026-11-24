import gc
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROOT = Path("/home/mathew/SRP/ProxyRCAmicro")

if PROJECT_ROOT != EXPECTED_ROOT:
    raise RuntimeError(
        f"Safety stop: expected {EXPECTED_ROOT}, got {PROJECT_ROOT}"
    )

os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from late_fusion.evaluate_micro_late_fusion import (
    KS_TEST,
    MODES,
    RESULTS_DIR,
    SCORES_DIR,
    build_loader,
    build_model,
    build_token_translation,
    collect_scores,
    fuse_scores,
    load_config,
    normalize_scores,
    save_score_file,
    search_gated2_fusion,
    search_gated_fusion,
    search_weights,
    validate_baseline,
)
from late_fusion.gating import (
    IdContentScoreGate,
    ThreeWayScoreGate,
    apply_id_content_score_gate,
    apply_three_way_score_gate,
)


def iter_test_rows(mode, device):
    """Yield one test user at a time for one model, without storing the split."""
    config = load_config(mode)
    dataset, loader = build_loader("test", config)
    model = build_model(mode, config, dataset.icontext_dim, device)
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
                raise RuntimeError(f"test/{mode}: non-finite logits detected")

            user = int(np.asarray(batch["uindex"]).reshape(-1)[0])
            candidates = batch["extract_tokens"].numpy()[0]
            labels = batch["labels"].numpy()[0]
            scores = logits.detach().cpu().numpy()[0].astype(np.float32)
            yield user, candidates, labels, scores

    del model, loader, dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def positions_of_truth_1d(scores, truth):
    """Rank (0 = top) of the true candidate for one user."""
    order = np.argsort(-scores, kind="stable")
    return int(np.argmax(order == truth))


def metrics_from_positions(positions, ks):
    result = {}
    for k in ks:
        hit = positions < k
        result[f"Recall@{k}"] = float(hit.mean())
        result[f"NDCG@{k}"] = float(
            np.where(hit, 1.0 / np.log2(positions + 2), 0.0).mean()
        )
    return result


def main():
    if not SCORES_DIR.is_dir() or not RESULTS_DIR.is_dir():
        raise RuntimeError(
            "Safety stop: late_fusion/scores and results must already exist"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Safety stop: CUDA GPU is required")

    run_id = os.environ.get("SLURM_JOB_ID", "manual")
    print(f"Project: {PROJECT_ROOT}")
    print(f"Device: {device}")
    print(f"Run ID: {run_id}")

    # ---------------- validation (unchanged: small split) ----------------
    valid_scores = {}
    valid_metadata = None
    score_files = []

    for mode in MODES:
        scores, metadata = collect_scores(mode, "valid", device, valid_metadata)
        if valid_metadata is None:
            valid_metadata = metadata
        valid_scores[mode] = scores
        score_files.append(save_score_file(run_id, "valid", mode, scores, metadata))

    best = search_weights(valid_scores, valid_metadata["labels"])
    locked_normalization = best["normalization"]
    locked_weights = tuple(best["weights"])
    print(
        "LOCKED FROM VALIDATION: "
        f"normalization={locked_normalization}, "
        f"weights(id,image,text)={locked_weights}, "
        f"NDCG@10={best['metrics']['NDCG@10']:.6f}",
        flush=True,
    )

    gated_best = search_gated_fusion(valid_scores, valid_metadata["labels"], device)
    print(
        "GATED FUSION LOCKED FROM VALIDATION: "
        f"normalization={gated_best['normalization']}, "
        f"NDCG@10={gated_best['metrics']['NDCG@10']:.6f}",
        flush=True,
    )
    gated2_best = search_gated2_fusion(valid_scores, valid_metadata["labels"], device)
    print(
        "GATED2 FUSION LOCKED FROM VALIDATION: "
        f"normalization={gated2_best['normalization']}, "
        f"NDCG@10={gated2_best['metrics']['NDCG@10']:.6f}",
        flush=True,
    )

    del valid_scores, valid_metadata
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- test: one pass, one user at a time ----------------
    gated_model = ThreeWayScoreGate().to(device)
    gated_model.load_state_dict(gated_best["gate_state"])
    gated2_model = IdContentScoreGate().to(device)
    gated2_model.load_state_dict(gated2_best["gate_state"])

    single_positions = {m: [] for m in MODES}
    static_positions = []
    gated_positions = []
    gated2_positions = []
    gated_weight_sum = np.zeros(3, dtype=np.float64)
    gated2_weight_sum = np.zeros(3, dtype=np.float64)
    weight_count = 0

    streams = [iter_test_rows(mode, device) for mode in MODES]
    _END = object()

    for rows in itertools.zip_longest(*streams, fillvalue=_END):
        if any(r is _END for r in rows):
            raise RuntimeError("test streams have different lengths")

        ref_user, ref_candidates, ref_labels, _ = rows[0]
        for row in rows[1:]:
            if row[0] != ref_user or not np.array_equal(row[1], ref_candidates):
                raise RuntimeError("test alignment mismatch between models")

        truth = np.array(int(np.argmax(ref_labels)))
        raw = {mode: rows[i][3][None, :] for i, mode in enumerate(MODES)}
        num_candidates = raw[MODES[0]].shape[1]

        for mode in MODES:
            single_positions[mode].append(
                positions_of_truth_1d(raw[mode][0], truth)
            )

        normalized = {
            mode: normalize_scores(raw[mode], locked_normalization)
            for mode in MODES
        }
        static_fused = fuse_scores(normalized, locked_weights)[0]
        static_positions.append(positions_of_truth_1d(static_fused, truth))

        gated_fused, gated_mean = apply_three_way_score_gate(
            gated_model, raw, normalize_scores, gated_best["normalization"]
        )
        gated_positions.append(positions_of_truth_1d(gated_fused[0], truth))
        gated_weight_sum += gated_mean * num_candidates

        gated2_fused, gated2_mean = apply_id_content_score_gate(
            gated2_model, raw, normalize_scores, gated2_best["normalization"]
        )
        gated2_positions.append(positions_of_truth_1d(gated2_fused[0], truth))
        gated2_weight_sum += gated2_mean * num_candidates

        weight_count += num_candidates

    # ---------------- metrics and baseline checks ----------------
    individual_test_metrics = {}
    baseline_checks = {}
    for mode in MODES:
        metrics = metrics_from_positions(np.array(single_positions[mode]), KS_TEST)
        reference, largest_difference, reference_is_stale = validate_baseline(
            mode, metrics
        )
        baseline_passed = largest_difference <= 1e-4
        individual_test_metrics[mode] = metrics
        baseline_checks[mode] = {
            "reference": reference,
            "largest_absolute_difference": largest_difference,
            "passed": baseline_passed,
            "reference_stale": reference_is_stale,
            "status": (
                "stale_reference_recalculated"
                if reference_is_stale and not baseline_passed
                else "reproduced"
            ),
        }
        print(
            f"test/{mode}: NDCG@10={metrics['NDCG@10']:.6f}, "
            f"max_diff={largest_difference:.8f}",
            flush=True,
        )

    fused_test_metrics = metrics_from_positions(np.array(static_positions), KS_TEST)
    gated_test_metrics = metrics_from_positions(np.array(gated_positions), KS_TEST)
    gated2_test_metrics = metrics_from_positions(np.array(gated2_positions), KS_TEST)
    gated_test_mean_weights = gated_weight_sum / weight_count
    gated2_test_mean_weights = gated2_weight_sum / weight_count

    static_result = {
        "run_id": run_id,
        "project_root": str(PROJECT_ROOT),
        "selection_rule": "maximize validation NDCG@10",
        "normalization": locked_normalization,
        "weights": {
            "id": locked_weights[0],
            "image": locked_weights[1],
            "text": locked_weights[2],
        },
        "validation_metrics": best["metrics"],
        "individual_test_metrics": individual_test_metrics,
        "late_fusion_test_metrics": fused_test_metrics,
        "baseline_checks": baseline_checks,
        "score_files": score_files,
    }

    gated_result = {
        "run_id": run_id,
        "project_root": str(PROJECT_ROOT),
        "gate": "candidate-wise three-way softmax over modality scores",
        "selection_rule": "maximize validation NDCG@10",
        "normalization": gated_best["normalization"],
        "validation_metrics": gated_best["metrics"],
        "validation_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated_best["mean_weights"])
        },
        "test_mean_weights": {
            mode: float(weight)
            for mode, weight in zip(MODES, gated_test_mean_weights)
        },
        "test_metrics": gated_test_metrics,
        "projection_weight": gated_best["gate_state"][
            "three_way_gate_proj.weight"
        ].tolist(),
        "projection_bias": gated_best["gate_state"][
            "three_way_gate_proj.bias"
        ].tolist(),
    }

    gated2_result = {
        "run_id": run_id,
        "project_root": str(PROJECT_ROOT),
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
            for mode, weight in zip(MODES, gated2_test_mean_weights)
        },
        "test_metrics": gated2_test_metrics,
        "projection_weight": gated2_best["gate_state"][
            "id_content_gate_proj.weight"
        ].tolist(),
        "projection_bias": gated2_best["gate_state"][
            "id_content_gate_proj.bias"
        ].tolist(),
    }

    static_result_path = RESULTS_DIR / f"micro_late_fusion_results_{run_id}.json"
    gated_result_path = RESULTS_DIR / "gated3_results.json"
    gated2_result_path = RESULTS_DIR / "gated2_results.json"
    for result_path, result_data in (
        (static_result_path, static_result),
        (gated_result_path, gated_result),
        (gated2_result_path, gated2_result),
    ):
        temporary_path = result_path.with_suffix(".json.tmp")
        with temporary_path.open("x") as file:
            json.dump(result_data, file, indent=2)
        temporary_path.replace(result_path)

    print(
        "MICRO LATE FUSION TEST: "
        f"Recall@10={fused_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={fused_test_metrics['NDCG@10']:.6f}",
        flush=True,
    )
    print(
        "MICRO GATED LATE FUSION TEST: "
        f"Recall@10={gated_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={gated_test_metrics['NDCG@10']:.6f}",
        flush=True,
    )
    print(
        "MICRO GATED2 LATE FUSION TEST: "
        f"Recall@10={gated2_test_metrics['Recall@10']:.6f}, "
        f"NDCG@10={gated2_test_metrics['NDCG@10']:.6f}",
        flush=True,
    )
    print(f"Static result file: {static_result_path}")
    print(f"Gated3 result file: {gated_result_path}")
    print(f"Gated2 result file: {gated2_result_path}")
    print("SUCCESS: late-fusion evaluation completed.")


if __name__ == "__main__":
    main()
