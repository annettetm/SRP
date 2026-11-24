import os
import pickle
from shutil import copyfile

from torch import topk as torch_topk

from models.hm4sr import HM4SR
from .carca import _load_feature_matrix
from .base import BaseLWPContrastiveSolver

__all__ = ('HM4SRSolver',)


class HM4SRSolver(BaseLWPContrastiveSolver):

    def init_model(self) -> None:
        C = self.config
        CM = C['model']
        data_dir = os.path.join(C['envs']['DATA_ROOT'], C['dataset'])

        with open(os.path.join(data_dir, 'iid2iindex.pkl'), 'rb') as fp:
            self.num_items = len(pickle.load(fp))

        self.model = HM4SR(
            num_items=self.num_items,
            text_features=_load_feature_matrix(data_dir, 'text'),
            image_features=_load_feature_matrix(data_dir, 'image'),
            hidden_dim=CM['hidden_dim'],
            num_layers=CM['num_layers'],
            num_heads=CM['num_heads'],
            dropout_prob=CM['dropout_prob'],
            max_len=C['dataloader']['sequence_len'],
            random_seed=CM['random_seed'],
            modalities=CM.get('modalities', ('id', 'text', 'image')),
            num_time_buckets=CM.get('num_time_buckets', 32),
            interval_scale=CM.get('interval_scale', 1.0),
        ).to(self.device)

    def calculate_forward(self, batch):
        return self.model(
            batch['profile_tokens'].to(self.device),
            batch['profile_stamps'].to(self.device),
            batch['extract_tokens'].to(self.device),
        )

    def calculate_loss(self, batch):
        label = batch['label'].to(self.device)
        logits = self.calculate_forward(batch)
        return self.ce_losser(logits, label)

    def calculate_rankers(self, batch):
        logits = self.calculate_forward(batch)
        _, rankers = torch_topk(logits, self.max_top_k, dim=1)
        return rankers

    def backup(self):
        copyfile('models/hm4sr.py', f'{self.data_dir}/model.py')
        copyfile('solvers/hm4sr.py', f'{self.data_dir}/solver.py')
