import argparse
import json
import math
import os
import pickle

import numpy as np
import torch

import solvers

ROOT = os.path.dirname(os.path.abspath(__file__))
KS = [10, 20, 50, 100]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name', help='run name, e.g. beauty1_id/proxyrca')
    parser.add_argument('--split', choices=['test', 'train'], default='test')
    args = parser.parse_args()

    run_folder = os.path.join(ROOT, 'runs', args.name)
    with open(os.path.join(run_folder, 'config-lock.json')) as fp:
        config = json.load(fp)
    config['name'] = args.name + '_seen_only'
    config['run_dir'] = os.path.join(run_folder, 'seen_only')
    os.makedirs(config['run_dir'], exist_ok=True)

    solver = getattr(solvers, config['solver'])(config)
    solver.model.load_state_dict(torch.load(os.path.join(run_folder, 'pths', 'model.pth'), map_location=solver.device))
    solver.model.eval()

    data_dir = os.path.join(config['envs']['DATA_ROOT'], config['dataset'])
    sequence_len = config['dataloader']['sequence_len']
    with open(os.path.join(data_dir, 'uindex2urows_train.pkl'), 'rb') as fp:
        train_rows = pickle.load(fp)
    with open(os.path.join(data_dir, 'uindex2urows_valid.pkl'), 'rb') as fp:
        valid_rows = pickle.load(fp)
    with open(os.path.join(data_dir, 'uindex2urows_test.pkl'), 'rb') as fp:
        test_rows = pickle.load(fp)

    seen_train = {iindex for rows in train_rows.values() for iindex, _, _ in rows}
    icontext_dim = len(next(iter(test_rows.values()))[0][2])
    zero_icontext = np.zeros(icontext_dim, dtype=np.float32)

    ranks = []
    for uindex in test_rows if args.split == 'test' else train_rows:
        if args.split == 'test':
            target, _, target_icontext = test_rows[uindex][0]
            known = train_rows.get(uindex, []) + valid_rows.get(uindex, [])
        else:
            rows = train_rows[uindex]
            if len(rows) < 3:
                continue
            target, _, target_icontext = rows[-1]
            known = rows[:-1]
        if target not in seen_train:
            continue
        if not known:
            continue
        known_items = {iindex for iindex, _, _ in known}

        profile = known[-sequence_len:]
        pad = sequence_len - len(profile)
        profile_tokens = [0] * pad + [iindex for iindex, _, _ in profile]
        profile_icontexts = [zero_icontext] * pad + [np.asarray(ic, dtype=np.float32) for _, _, ic in profile]

        negatives = [i for i in seen_train if i not in known_items and i != target]
        candidates = [target] + negatives
        candidate_icontexts = [np.asarray(target_icontext, dtype=np.float32)] * len(candidates)

        batch = {
            'profile_tokens': torch.tensor([profile_tokens], dtype=torch.long),
            'profile_icontexts': torch.tensor(np.array([profile_icontexts]), dtype=torch.float32),
            'extract_tokens': torch.tensor([candidates], dtype=torch.long),
            'extract_icontexts': torch.tensor(np.array([candidate_icontexts]), dtype=torch.float32),
        }
        with torch.no_grad():
            scores = solver.calculate_forward(batch)[0].cpu().numpy()
        rank = int((scores[1:] > scores[0]).sum())
        ranks.append(rank)

    ranks = np.array(ranks)
    print(f'run: {args.name}')
    print(f'users evaluated (warm targets only): {len(ranks)}')
    for k in KS:
        hit = ranks < k
        recall = hit.mean()
        ndcg = np.where(hit, 1.0 / np.log2(ranks + 2), 0.0).mean()
        print(f'Recall@{k}: {recall:.5f}   NDCG@{k}: {ndcg:.5f}')


if __name__ == '__main__':
    main()

