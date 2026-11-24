import numpy as np
import torch


MODES = ("id", "image", "text")
NORMALIZATIONS = ("raw", "zscore", "minmax", "rank")


def normalize_scores(scores, method):
    scores = scores.astype(np.float32, copy=False)
    valid_mask = np.isfinite(scores)

    if method == "raw":
        return scores

    normalized = np.full_like(scores, -np.inf)
    for row_index in range(scores.shape[0]):
        mask = valid_mask[row_index]
        values = scores[row_index, mask]

        if method == "zscore":
            mean = values.mean()
            std = max(values.std(), np.float32(1e-8))
            normalized[row_index, mask] = (values - mean) / std
        elif method == "minmax":
            minimum = values.min()
            value_range = max(values.max() - minimum, np.float32(1e-8))
            normalized[row_index, mask] = (values - minimum) / value_range
        elif method == "rank":
            order = np.argsort(-values, kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(values.size)
            denominator = max(values.size - 1, 1)
            normalized[row_index, mask] = (
                1.0 - ranks.astype(np.float32) / denominator
            )
        else:
            raise ValueError(f"Unknown normalization: {method}")

    return normalized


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
    for mode in MODES[1:]:
        if not np.array_equal(
            np.isfinite(normalized_scores[mode]),
            valid_mask,
        ):
            raise RuntimeError(
                f"{mode}: padded candidate-mask alignment mismatch"
            )

    fused = np.full(valid_mask.shape, -np.inf, dtype=np.float32)
    fused[valid_mask] = 0.0
    for mode, weight in zip(MODES, weights):
        if weight > 0:
            fused[valid_mask] += weight * normalized_scores[mode][valid_mask]
    return fused


def calculate_metrics(scores, labels, ks):
    score_tensor = torch.from_numpy(scores)
    label_tensor = torch.from_numpy(labels).long()
    _, rankings = torch.topk(score_tensor, max(ks), dim=1)

    metrics = {}
    for k in ks:
        hits = label_tensor.gather(1, rankings[:, :k])
        answer_count = label_tensor.sum(dim=1)
        divisor = torch.minimum(
            torch.full_like(answer_count, k),
            answer_count,
        )
        recall = hits.sum(dim=1).float() / divisor.clamp_min(1).float()
        recall[divisor == 0] = 0.0

        discounts = 1.0 / torch.log2(torch.arange(2, k + 2).float())
        dcg = (hits.float() * discounts).sum(dim=1)
        idcg = torch.stack(
            [
                discounts[: min(int(count), k)].sum()
                for count in answer_count
            ]
        )
        ndcg = dcg / idcg.clamp_min(torch.finfo(idcg.dtype).tiny)
        ndcg[idcg == 0] = 0.0

        metrics[f"Recall@{k}"] = float(recall.mean())
        metrics[f"NDCG@{k}"] = float(ndcg.mean())
    return metrics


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

    for normalization in NORMALIZATIONS:
        normalized = {
            mode: normalize_scores(valid_scores[mode], normalization)
            for mode in MODES
        }
        for weights in generate_weight_grid(20):
            fused = fuse_scores(normalized, weights)
            metrics = calculate_metrics(fused, valid_labels, [10])
            candidate = {
                "normalization": normalization,
                "weights": weights,
                "metrics": metrics,
            }
            if best is None or selection_key(
                metrics, weights
            ) > selection_key(best["metrics"], best["weights"]):
                best = candidate

    normalization = best["normalization"]
    coarse_weights = best["weights"]
    normalized = {
        mode: normalize_scores(valid_scores[mode], normalization)
        for mode in MODES
    }

    for weights in generate_weight_grid(100):
        if any(
            abs(weights[index] - coarse_weights[index]) > 0.051
            for index in range(3)
        ):
            continue
        fused = fuse_scores(normalized, weights)
        metrics = calculate_metrics(fused, valid_labels, [10])
        if selection_key(metrics, weights) > selection_key(
            best["metrics"], best["weights"]
        ):
            best = {
                "normalization": normalization,
                "weights": weights,
                "metrics": metrics,
            }

    return best
