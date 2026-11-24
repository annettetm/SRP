import logging
import tempfile
from pathlib import Path

import torch
from torch import nn

from solvers.base import BaseSolver


class DummySolver(BaseSolver):
    def __init__(self):
        pass


def test_load_model_ignores_incompatible_checkpoint_shapes():
    solver = DummySolver.__new__(DummySolver)
    solver.config = {'name': 'dummy'}
    solver.logger = logging.getLogger('dummy-test')
    solver.logger.handlers.clear()
    solver.logger.addHandler(logging.NullHandler())
    solver.model = nn.Embedding(10, 4)
    solver.optimizer = torch.optim.Adam(solver.model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint_path = Path(tmpdir) / 'checkpoint.pth'
        checkpoint = {
            'epoch': 7,
            'best_score': 0.9,
            'patience_counter': 2,
            'model': nn.Embedding(6, 4).state_dict(),
            'optimizer': solver.optimizer.state_dict(),
        }
        torch.save(checkpoint, checkpoint_path)

        solver.check_path = str(checkpoint_path)
        solver.start_epoch = 0
        solver.best_score = None
        solver.patience_counter = 0

        solver.load_model('train')

        assert solver.start_epoch == 1
        assert solver.best_score is None
        assert solver.patience_counter == 0
