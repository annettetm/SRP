import torch
import torch.nn as nn

from models.encoders import AdvancedItemEncoder
from models.layers import CrossAttention, LayerNorm, Transformer


class CarcaSingleModelLateFusion(nn.Module):
    """CARCA with separate modality encoders and a shared scoring backbone."""

    def __init__(
        self,
        num_items,
        image_features,
        text_features,
        icontext_dim,
        hidden_dim=256,
        num_known_item=None,
        num_layers=1,
        num_heads=4,
        dropout_prob=0.1,
        random_seed=None,
        id_emb_dim=64,
        fusion_mode="simple",
    ):
        super().__init__()

        if fusion_mode not in {"simple", "gated", "gated2"}:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")

        self.num_items = num_items
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode

        self.image_encoder = AdvancedItemEncoder(
            num_items=num_items,
            ifeatures=image_features,
            ifeature_dim=image_features.shape[1],
            icontext_dim=icontext_dim,
            hidden_dim=hidden_dim,
            num_known_item=num_known_item,
            random_seed=random_seed,
        )
        self.text_encoder = AdvancedItemEncoder(
            num_items=num_items,
            ifeatures=text_features,
            ifeature_dim=text_features.shape[1],
            icontext_dim=icontext_dim,
            hidden_dim=hidden_dim,
            num_known_item=num_known_item,
            random_seed=random_seed,
        )

        self.item_id_emb = nn.Embedding(num_items + 1, id_emb_dim)
        self.id_proj = nn.Linear(id_emb_dim, hidden_dim)
        self.id_icontext_proj = nn.Linear(icontext_dim, hidden_dim)
        self.item_layernorm = LayerNorm(hidden_dim)

        self.transformers = nn.ModuleList(
            [
                Transformer(
                    dim_model=hidden_dim,
                    dim_ff=hidden_dim * 4,
                    num_heads=num_heads,
                    dropout_prob=dropout_prob,
                )
                for _ in range(num_layers)
            ]
        )
        self.cross_attention = CrossAttention(
            dim_model=hidden_dim,
            dim_ff=hidden_dim * 4,
            num_heads=num_heads,
            dropout_prob=dropout_prob,
        )
        self.scorize = nn.Linear(hidden_dim, 1)
        gate_output_dim = {
            "gated": 3,
            "gated2": 1,
        }.get(fusion_mode)
        self.score_gate = (
            nn.Linear(3, gate_output_dim)
            if gate_output_dim is not None
            else None
        )
        if self.score_gate is not None:
            nn.init.zeros_(self.score_gate.weight)
            nn.init.zeros_(self.score_gate.bias)

    def _encode_id(self, tokens, icontexts):
        tokens = tokens.clamp(min=0, max=self.num_items)
        item_vectors = self.id_proj(self.item_id_emb(tokens))
        item_vectors = item_vectors + self.id_icontext_proj(icontexts)
        return self.item_layernorm(item_vectors)

    def _encode_image(self, tokens, icontexts):
        return self.item_layernorm(self.image_encoder(tokens, icontexts))

    def _encode_text(self, tokens, icontexts):
        return self.item_layernorm(self.text_encoder(tokens, icontexts))

    def _score_modality(
        self,
        encode_items,
        profile_tokens,
        profile_icontexts,
        extract_tokens,
        extract_icontexts,
    ):
        profile = encode_items(profile_tokens, profile_icontexts)
        candidates = encode_items(extract_tokens, extract_icontexts)

        profile_length = profile_tokens.size(1)
        candidate_count = extract_tokens.size(1)
        profile_mask = ~(
            (profile_tokens > 0)
            .unsqueeze(1)
            .repeat(1, profile_length, 1)
            .unsqueeze(1)
        )
        cross_attention_mask = ~(
            (profile_tokens > 0)
            .unsqueeze(1)
            .repeat(1, candidate_count, 1)
            .unsqueeze(1)
        )

        for transformer in self.transformers:
            profile = transformer(profile, profile_mask)

        candidate_context = self.cross_attention(
            candidates,
            profile,
            cross_attention_mask,
        )
        return self.scorize(candidate_context).squeeze(-1)

    def score_modalities(
        self,
        profile_tokens,
        profile_icontexts,
        extract_tokens,
        extract_icontexts,
    ):
        modality_scores = torch.stack(
            [
                self._score_modality(
                    encoder,
                    profile_tokens,
                    profile_icontexts,
                    extract_tokens,
                    extract_icontexts,
                )
                for encoder in (
                    self._encode_id,
                    self._encode_image,
                    self._encode_text,
                )
            ],
            dim=-1,
        )
        return modality_scores

    def forward(
        self,
        profile_tokens,
        profile_icontexts,
        extract_tokens,
        extract_icontexts,
    ):
        modality_scores = self.score_modalities(
            profile_tokens,
            profile_icontexts,
            extract_tokens,
            extract_icontexts,
        )
        if self.fusion_mode == "gated":
            weights = torch.softmax(self.score_gate(modality_scores), dim=-1)
            return (weights * modality_scores).sum(dim=-1)
        if self.fusion_mode == "gated2":
            id_weight = torch.sigmoid(self.score_gate(modality_scores)).squeeze(-1)
            content_score = modality_scores[..., 1:].mean(dim=-1)
            return (
                id_weight * modality_scores[..., 0]
                + (1 - id_weight) * content_score
            )
        return modality_scores.mean(dim=-1)
