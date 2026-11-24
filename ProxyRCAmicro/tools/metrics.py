from typing import (
    List,
    Dict,
)

from torch import (
    min as torch_min,
    arange as torch_arange,
    tensor,
    log2 as torch_log2,
    LongTensor,
)


__all__ = (
    'METRIC_NAMES',
    'calc_batch_rec_metrics_per_k',
)


# METRIC_NAMES = ('HR', 'Recall', 'NDCG')
METRIC_NAMES = ('Recall', 'NDCG')



def calc_batch_rec_metrics_per_k(
    rankers: LongTensor,
    labels: LongTensor,
    ks: List[int],
) -> Dict[str, List[float]]:
    """Calculate Recall and NDCG at each requested k."""
    metric_values: Dict[str, List[float]] = {}

    answer_count = labels.sum(dim=1)
    device = labels.device
    ks = sorted(ks, reverse=True)

    for k in ks:
        rankers_at_k = rankers[:, :k]
        hit_per_rank = labels.gather(1, rankers_at_k)

        divisor = torch_min(
            tensor(k, device=device),
            answer_count,
        )

        recalls = hit_per_rank.sum(dim=1).float() / divisor.float()
        recalls[divisor == 0] = 0.0

        positions = torch_arange(1, k + 1, device=device).float()
        weights = 1.0 / torch_log2(positions + 1)

        dcg = (hit_per_rank.float() * weights).sum(dim=1)

        ideal_lengths = answer_count.clamp(min=0, max=k)
        idcg = (
            (weights.unsqueeze(0) *
             (torch_arange(k, device=device).unsqueeze(0) <
              ideal_lengths.unsqueeze(1))).sum(dim=1)
        )

        ndcgs = dcg / idcg.clamp(min=1e-12)
        ndcgs[idcg == 0] = 0.0

        metric_values[f"Recall@{k}"] = recalls.detach().cpu().tolist()
        metric_values[f"NDCG@{k}"] = ndcgs.detach().cpu().tolist()

    return metric_values

