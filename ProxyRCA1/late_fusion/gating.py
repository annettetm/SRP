import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThreeWayScoreGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.three_way_gate_proj = nn.Linear(3, 3)
        nn.init.zeros_(self.three_way_gate_proj.weight)
        nn.init.zeros_(self.three_way_gate_proj.bias)

    def forward(self, modality_scores):
        weights = torch.softmax(
            self.three_way_gate_proj(modality_scores),
            dim=-1,
        )
        fused_scores = (weights * modality_scores).sum(dim=-1)
        return fused_scores, weights


class IdContentScoreGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.id_content_gate_proj = nn.Linear(3, 1)
        nn.init.zeros_(self.id_content_gate_proj.weight)
        nn.init.zeros_(self.id_content_gate_proj.bias)

    def forward(self, modality_scores):
        id_weight = torch.sigmoid(
            self.id_content_gate_proj(modality_scores)
        )
        content_weight = 1 - id_weight
        fused_scores = (
            id_weight * modality_scores[..., 0:1]
            + content_weight
            * (modality_scores[..., 1:2] + modality_scores[..., 2:3])
            / 2
        ).squeeze(-1)
        weights = torch.cat(
            (
                id_weight,
                content_weight / 2,
                content_weight / 2,
            ),
            dim=-1,
        )
        return fused_scores, weights


def _prepare_inputs(normalized_scores, labels=None):
    inputs = np.stack(
        [
            normalized_scores[mode]
            for mode in ("id", "image", "text")
        ],
        axis=-1,
    )
    valid_mask = np.isfinite(inputs).all(axis=-1)

    if not all(
        np.array_equal(np.isfinite(normalized_scores[mode]), valid_mask)
        for mode in ("id", "image", "text")
    ):
        raise RuntimeError("Modality score candidate masks are not aligned")
    if labels is not None and inputs.shape[:2] != labels.shape:
        raise RuntimeError(
            f"Score/label shape mismatch: {inputs.shape[:2]} vs {labels.shape}"
        )
    if labels is not None and np.any(labels[~valid_mask] != 0):
        raise RuntimeError("Padded candidates must not have positive labels")

    inputs = np.where(valid_mask[..., None], inputs, 0.0).astype(
        np.float32,
        copy=False,
    )
    targets = None
    if labels is not None:
        targets = labels.argmax(axis=1).astype(np.int64, copy=False)
        if np.any(~valid_mask[np.arange(len(targets)), targets]):
            raise RuntimeError("A target label points to a padded candidate")

    return inputs, valid_mask, targets


def _fit_score_gate(
    gate,
    normalized_scores,
    labels,
    device,
    epochs,
):
    inputs, valid_mask, targets = _prepare_inputs(normalized_scores, labels)
    score_tensor = torch.from_numpy(inputs).to(device)
    mask_tensor = torch.from_numpy(valid_mask).to(device)
    target_tensor = torch.from_numpy(targets).to(device)

    gate = gate.to(device)
    optimizer = torch.optim.Adam(
        gate.parameters(),
        lr=0.03,
        weight_decay=0.001,
    )

    gate.train()
    for _ in range(epochs):
        fused_scores, _ = gate(score_tensor)
        fused_scores = fused_scores.masked_fill(~mask_tensor, -torch.inf)
        loss = F.cross_entropy(fused_scores, target_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    gate.eval()
    return gate


def fit_three_way_score_gate(normalized_scores, labels, device, epochs=100):
    return _fit_score_gate(
        ThreeWayScoreGate(),
        normalized_scores,
        labels,
        device,
        epochs,
    )


def fit_id_content_score_gate(normalized_scores, labels, device, epochs=100):
    return _fit_score_gate(
        IdContentScoreGate(),
        normalized_scores,
        labels,
        device,
        epochs,
    )


def _apply_score_gate(gate, normalized_scores, target_indices=None):
    inputs, valid_mask, _ = _prepare_inputs(normalized_scores)
    with torch.no_grad():
        fused_scores, weights = gate(
            torch.from_numpy(inputs).to(next(gate.parameters()).device)
        )
        fused_scores = fused_scores.masked_fill(
            ~torch.from_numpy(valid_mask).to(fused_scores.device),
            -torch.inf,
        )

    weights = weights.cpu().numpy()
    mean_weights = weights[valid_mask].mean(axis=0)
    if target_indices is not None:
        target_indices = np.asarray(target_indices, dtype=np.int64)
        if target_indices.shape != (weights.shape[0],):
            raise ValueError("target_indices must contain one candidate index per user")
        rows = np.arange(weights.shape[0])
        if np.any(target_indices < 0) or np.any(
            target_indices >= weights.shape[1]
        ) or np.any(~valid_mask[rows, target_indices]):
            raise ValueError("target_indices must point to valid candidates")
        return (
            fused_scores.cpu().numpy(),
            mean_weights,
            weights[rows, target_indices],
        )
    return fused_scores.cpu().numpy(), mean_weights


def apply_three_way_score_gate(gate, normalized_scores, target_indices=None):
    return _apply_score_gate(gate, normalized_scores, target_indices)


def apply_id_content_score_gate(gate, normalized_scores, target_indices=None):
    return _apply_score_gate(gate, normalized_scores, target_indices)
