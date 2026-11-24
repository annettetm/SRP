import os
import pickle
from shutil import copyfile

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch import topk as torch_topk

from models.missrec import MISSRec
from .carca import _load_feature_matrix
from .base import BaseLWPContrastiveSolver

__all__ = ('MISSRecSolver',)


class MISSRecSolver(BaseLWPContrastiveSolver):

    def init_model(self) -> None:
        C = self.config
        CM = C['model']
        data_dir = os.path.join(C['envs']['DATA_ROOT'], C['dataset'])
        modal_type = CM['modal_type']

        with open(os.path.join(data_dir, 'iid2iindex.pkl'), 'rb') as fp:
            self.num_items = len(pickle.load(fp))

        text_features = _load_feature_matrix(data_dir, 'text') if 'text' in modal_type else None
        image_features = _load_feature_matrix(data_dir, 'image') if 'img' in modal_type else None

        self.model = MISSRec(
            num_items=self.num_items,
            text_features=text_features,
            image_features=image_features,
            max_seq_length=C['dataloader']['sequence_len'],
            n_layers=CM['n_layers'],
            n_heads=CM['n_heads'],
            hidden_size=CM['hidden_size'],
            inner_size=CM['inner_size'],
            hidden_dropout_prob=CM['hidden_dropout_prob'],
            attn_dropout_prob=CM['attn_dropout_prob'],
            hidden_act=CM['hidden_act'],
            layer_norm_eps=CM['layer_norm_eps'],
            initializer_range=CM['initializer_range'],
            temperature=CM['temperature'],
            lam=CM['lam'],
            gamma=CM['gamma'],
            modal_type=modal_type,
            id_type=CM['id_type'],
            seq_mm_fusion=CM['seq_mm_fusion'],
            item_mm_fusion=CM['item_mm_fusion'],
            interest_ratio=CM['interest_ratio'],
            random_seed=CM['random_seed'],
            fusion=CM.get('fusion', 'none'),
        ).to(self.device)
        self.random_seed = CM['random_seed']
        if modal_type != 'none':
            self._refresh_interest_tokens()

    def _score_candidates(self, batch):
        profile_tokens = batch['profile_tokens'].to(self.device)
        candidate_tokens = batch['extract_tokens'].to(self.device)
        history_len = torch.full(
            (profile_tokens.size(0),), profile_tokens.size(1), dtype=torch.long, device=self.device,
        )
        logits, interest_reg = self.model.full_scores(profile_tokens, history_len)
        return logits.gather(1, candidate_tokens), interest_reg

    def calculate_forward(self, batch):
        candidate_logits, _ = self._score_candidates(batch)
        return candidate_logits

    def calculate_loss(self, batch):
        label = batch['label'].to(self.device)
        candidate_logits, interest_reg = self._score_candidates(batch)
        return self.ce_losser(candidate_logits, label) + self.model.gamma * interest_reg

    def calculate_rankers(self, batch):
        candidate_logits = self.calculate_forward(batch)
        _, rankers = torch_topk(candidate_logits, self.max_top_k, dim=1)
        return rankers

    def solve_train(self, epoch: int) -> None:
        if self.model.modal_type != 'none':
            self._refresh_interest_tokens()
        super().solve_train(epoch)

    @torch.no_grad()
    def _refresh_interest_tokens(self) -> None:
        model = self.model
        model.eval()
        if model.fusion != 'none':
            self._refresh_fused_interest_tokens()
            model.train()
            return
        embeddings = []
        if 'text' in model.modal_type:
            embeddings.append(model.text_adaptor(model.plm_embedding.weight[1:]))
        if 'img' in model.modal_type:
            embeddings.append(model.img_adaptor(model.img_embedding.weight[1:]))
        all_embeddings = torch.cat(embeddings, dim=0).cpu().numpy()

        kmeans = MiniBatchKMeans(n_clusters=model.num_interest, random_state=self.random_seed, n_init=3)
        kmeans.fit(all_embeddings)
        cluster_idx = torch.as_tensor(kmeans.labels_, dtype=torch.long, device=self.device) + 1
        centroids = torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float, device=self.device)

        model.interest_embeddings[1:] = centroids
        read_ptr = 0
        if 'text' in model.modal_type:
            count = model.plm_embedding.num_embeddings - 1
            model.plm_interest_lookup_table[1: 1 + count] = cluster_idx[read_ptr: read_ptr + count]
            read_ptr += count
        if 'img' in model.modal_type:
            count = model.img_embedding.num_embeddings - 1
            model.img_interest_lookup_table[1: 1 + count] = cluster_idx[read_ptr: read_ptr + count]
            read_ptr += count
        model.train()

    def _refresh_fused_interest_tokens(self) -> None:
        model = self.model
        items = torch.arange(1, self.num_items + 1, device=self.device)
        all_embeddings = model.fused_vectors(items).cpu().numpy()

        kmeans = MiniBatchKMeans(n_clusters=model.num_interest, random_state=self.random_seed, n_init=3)
        kmeans.fit(all_embeddings)
        cluster_idx = torch.as_tensor(kmeans.labels_, dtype=torch.long, device=self.device) + 1
        centroids = torch.as_tensor(kmeans.cluster_centers_, dtype=torch.float, device=self.device)

        model.interest_embeddings[1:] = centroids
        model.fused_interest_lookup_table[1:self.num_items + 1] = cluster_idx

    def backup(self):
        copyfile('models/missrec.py', f'{self.data_dir}/model.py')
        copyfile('solvers/missrec.py', f'{self.data_dir}/solver.py')
