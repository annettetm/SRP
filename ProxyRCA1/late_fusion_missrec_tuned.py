import argparse
import itertools
import json
import os

import numpy as np
import torch

import solvers

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, 'runs')
DATASETS = {
    'beauty': {
        'runs': {
            'id': 'beauty1_missrec_id_tuned',
            'image': 'beauty1_missrec_image_tuned',
            'text': 'beauty1_missrec_text_tuned',
        },
        'out': 'late_fusion_beauty_missrec_tuned.json',
    },
    'micro': {
        'runs': {
            'id': 'micro_missrec_id_tuned_150',
            'image': 'micro_missrec_image_tuned_150',
            'text': 'micro_missrec_text_tuned_150',
        },
        'out': 'late_fusion_micro_missrec_tuned_150.json',
    },
}
MODES = ('id', 'image', 'text')
NORMALIZATIONS = ('raw', 'zscore', 'minmax', 'rank')
KS = [1, 5, 10, 20, 50, 100]
GRID_DENOMINATOR = 20


def load_solver(dataset, mode):
    run_name = DATASETS[dataset]['runs'][mode]
    run_folder = os.path.join(RUNS, run_name)
    if not os.path.isdir(run_folder):
        raise FileNotFoundError(f'run folder not found: {run_folder}')
    with open(os.path.join(run_folder, 'config-lock.json')) as fp:
        config = json.load(fp)
    config['name'] = run_name + '_late_fusion'
    config['run_dir'] = os.path.join(run_folder, 'late_fusion_eval')
    os.makedirs(config['run_dir'], exist_ok=True)
    solver = getattr(solvers, config['solver'])(config)
    solver.model.load_state_dict(
        torch.load(os.path.join(run_folder, 'pths', 'model.pth'), map_location=solver.device)
    )
    solver.model.eval()
    return solver


def iter_rows(solver, loader):
    # yields one (user, candidates, labels, scores) tuple per user, without storing the whole split
    with torch.no_grad():
        for batch in loader:
            logits = solver.calculate_forward(batch).cpu().numpy().astype(np.float32)
            labels = batch['labels'].numpy()
            candidates = batch['extract_tokens'].numpy()
            users = np.asarray(batch['uindex']).reshape(-1)
            for i in range(len(logits)):
                yield int(users[i]), candidates[i], labels[i], logits[i]


def collect(solver, loader):
    return list(iter_rows(solver, loader))


def normalize(scores, method):
    if method == 'raw':
        return scores
    if method == 'zscore':
        std = np.maximum(scores.std(axis=-1, keepdims=True), 1e-8)
        return (scores - scores.mean(axis=-1, keepdims=True)) / std
    if method == 'minmax':
        low = scores.min(axis=-1, keepdims=True)
        span = np.maximum(scores.max(axis=-1, keepdims=True) - low, 1e-8)
        return (scores - low) / span
    order = np.argsort(-scores, axis=-1, kind='stable')
    ranks = np.argsort(order, axis=-1, kind='stable')
    return 1.0 - ranks / max(scores.shape[-1] - 1, 1)


def positions_of_truth(scores, truth_index):
    order = np.argsort(-scores, axis=-1, kind='stable')
    return np.argmax(order == truth_index[..., None], axis=-1)


def metrics_from_positions(positions, ks):
    result = {}
    for k in ks:
        hit = positions < k
        result[f'Recall@{k}'] = float(hit.mean())
        result[f'NDCG@{k}'] = float(np.where(hit, 1.0 / np.log2(positions + 2), 0.0).mean())
    return result


def weight_grid():
    for id_units, image_units in itertools.product(range(GRID_DENOMINATOR + 1), repeat=2):
        text_units = GRID_DENOMINATOR - id_units - image_units
        if text_units < 0:
            continue
        yield {
            'id': id_units / GRID_DENOMINATOR,
            'image': image_units / GRID_DENOMINATOR,
            'text': text_units / GRID_DENOMINATOR,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=sorted(DATASETS), required=True)
    args = parser.parse_args()
    dataset = args.dataset

    solvers_by_mode = {mode: load_solver(dataset, mode) for mode in MODES}

    # validation is small (101 candidates per user), so it is kept in memory
    valid_rows = {mode: collect(solver, solver.valid_dataloader) for mode, solver in solvers_by_mode.items()}

    reference = valid_rows[MODES[0]]
    for mode in MODES:
        for ref_row, row in zip(reference, valid_rows[mode]):
            if ref_row[0] != row[0] or not np.array_equal(ref_row[1], row[1]):
                raise RuntimeError(f'valid alignment mismatch for {mode}')

    valid_scores = {m: np.stack([r[3] for r in valid_rows[m]]) for m in MODES}
    valid_truth = np.array([int(np.argmax(r[2])) for r in valid_rows[MODES[0]]])

    best = None
    for method in NORMALIZATIONS:
        normalized = {m: normalize(valid_scores[m], method) for m in MODES}
        for weights in weight_grid():
            fused = sum(weights[m] * normalized[m] for m in MODES)
            metrics = metrics_from_positions(positions_of_truth(fused, valid_truth), [10])
            key = (metrics['NDCG@10'], metrics['Recall@10'])
            if best is None or key > best['key']:
                best = {'key': key, 'method': method, 'weights': weights, 'valid': metrics}

    results = {'dataset': dataset, 'model': 'missrec',
               'selected': {k: v for k, v in best.items() if k != 'key'}, 'test': {}}

    # test is streamed: the three models are read in step, one user at a time,
    # and only the rank of the true item is kept for each user
    single_positions = {m: [] for m in MODES}
    fused_positions = []
    streams = [iter_rows(solvers_by_mode[m], solvers_by_mode[m].test_dataloader) for m in MODES]
    _END = object()
    for rows in itertools.zip_longest(*streams, fillvalue=_END):
        if any(r is _END for r in rows):
            raise RuntimeError('test streams have different lengths')
        ref_user, ref_candidates, ref_labels, _ = rows[0]
        for row in rows[1:]:
            if row[0] != ref_user or not np.array_equal(row[1], ref_candidates):
                raise RuntimeError('test alignment mismatch between models')
        truth = int(np.argmax(ref_labels))
        truth_arr = np.array([truth])

        per_mode_raw = {m: rows[i][3] for i, m in enumerate(MODES)}
        for m in MODES:
            single_positions[m].append(positions_of_truth(per_mode_raw[m][None, :], truth_arr)[0])

        per_mode_norm = {m: normalize(per_mode_raw[m], best['method']) for m in MODES}
        fused = sum(best['weights'][m] * per_mode_norm[m] for m in MODES)
        fused_positions.append(positions_of_truth(fused[None, :], truth_arr)[0])

    for m in MODES:
        results['test'][f'single_{m}'] = metrics_from_positions(np.array(single_positions[m]), KS)
    results['test']['late_fusion'] = metrics_from_positions(np.array(fused_positions), KS)

    out_path = os.path.join(RUNS, DATASETS[dataset]['out'])
    with open(out_path, 'w') as fp:
        json.dump(results, fp, indent=2)

    print(json.dumps(results, indent=2))
    print('saved to', out_path)


if __name__ == '__main__':
    main()
