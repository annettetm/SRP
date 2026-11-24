import argparse
import json
import os

import numpy as np
import torch

import solvers
from late_fusion_sasrecpp import KS, RUNS, iter_rows, metrics_from_positions, positions_of_truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, help='run folder name, e.g. micro_missrec_paper')
    parser.add_argument('--epoch', type=int, required=True, help='epoch of the saved best checkpoint')
    args = parser.parse_args()

    run_folder = os.path.join(RUNS, args.run)
    with open(os.path.join(run_folder, 'config-lock.json')) as fp:
        config = json.load(fp)
    config['name'] = args.run + '_checkpoint_test'
    config['run_dir'] = os.path.join(run_folder, 'checkpoint_test')
    os.makedirs(config['run_dir'], exist_ok=True)

    solver = getattr(solvers, config['solver'])(config)
    solver.model.load_state_dict(
        torch.load(os.path.join(run_folder, 'pths', 'model.pth'), map_location=solver.device)
    )
    solver.model.eval()

    # full-catalogue test: every candidate is the test item plus all unseen items, as in the other runs
    positions = []
    for _, _, labels, scores in iter_rows(solver, solver.test_dataloader):
        truth = np.array([int(np.argmax(labels))])
        positions.append(positions_of_truth(scores[None, :], truth)[0])

    metrics = metrics_from_positions(np.array(positions), KS)
    results = {
        'run': args.run,
        'checkpoint': 'pths/model.pth',
        'checkpoint_epoch': args.epoch,
        'note': 'run stopped at the 3-day time limit; best validation checkpoint, not a completed run',
        'test': metrics,
    }
    out_path = os.path.join(run_folder, 'checkpoint_test.json')
    with open(out_path, 'w') as fp:
        json.dump(results, fp, indent=2)
    print(json.dumps(results, indent=2))
    print('saved to', out_path)


if __name__ == '__main__':
    main()
