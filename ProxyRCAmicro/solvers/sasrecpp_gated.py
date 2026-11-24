import os
import pickle

from models.sasrecpp_gated import GatedSASRecPP
from .carca import _load_feature_matrix
from .sasrecpp import SASRecPPSolver

__all__ = ('GatedSASRecPPSolver',)


class GatedSASRecPPSolver(SASRecPPSolver):

    def init_model(self) -> None:
        C = self.config
        CM = C['model']
        data_dir = os.path.join(C['envs']['DATA_ROOT'], C['dataset'])

        with open(os.path.join(data_dir, 'iid2iindex.pkl'), 'rb') as fp:
            num_items = len(pickle.load(fp))

        self.model = GatedSASRecPP(
            num_items=num_items,
            text_features=_load_feature_matrix(data_dir, 'text'),
            image_features=_load_feature_matrix(data_dir, 'image'),
            icontext_dim=self.train_dataset.icontext_dim,  # type: ignore
            hidden_dim=CM['hidden_dim'],
            num_layers=CM['num_layers'],
            num_heads=CM['num_heads'],
            dropout_prob=CM['dropout_prob'],
            random_seed=CM['random_seed'],
            fusion=CM['fusion'],
        ).to(self.device)
