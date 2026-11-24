import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn as nn

import solvers
from late_fusion_sasrecpp import KS, MODES, RUNS, metrics_from_positions, positions_of_truth

# MISSRec run names per dataset. 'micro150' is the matched set: all three MicroLens models at 150 epochs.
RUN_NAMES = {
    'beauty': {'id': 'beauty1_missrec_id', 'image': 'beauty1_missrec_image', 'text': 'beauty1_missrec_text'},
    'micro150': {'id': 'micro_missrec_id', 'image': 'micro_missrec_image', 'text': 'micro_missrec_text'},
}

GATES = ('gated2', 'gated3')
EPOCHS = 300
LR = 0.05
HOLDOUT = 0.2
SEED = 2026


def load_solver(dataset, mode):
    run_name = RUN_NAMES[dataset][mode]
    run_folder = os.path.join(RUNS, run_name)
    if not os.path.isdir(run_folder):
        raise FileNotFoundError(f'run folder not found: {run_folder}')
    with open(os.path.join(run_folder, 'config-lock.json')) as fp:
        config = json.load(fp)
    config['name'] = run_name + '_late_gate'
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


def zscore(scores):
    std = np.maximum(scores.std(axis=-1, keepdims=True), 1e-8)
    return (scores - scores.mean(axis=-1, keepdims=True)) / std


def normalise(scores, method):
    # 'raw' keeps the model's own scores, so validation (101 candidates) and test (full catalogue) use the same scale
    if method == 'raw':
        return scores
    return zscore(scores)


class LateGate(nn.Module):
    """Learned late gate over one candidate's three scores, in MODES order (id, image, text).

    gated2: g = sigmoid(w . [id, image, text] + b); content = (image + text) / 2;
            fused = g * id + (1 - g) * content
    gated3: w = softmax(W [id, image, text] + b); fused = sum_j w_j * score_j
    """

    def __init__(self, kind):
        super().__init__()
        assert kind in GATES
        self.kind = kind
        self.gate = nn.Linear(3, 1) if kind == 'gated2' else nn.Linear(3, 3)

    def forward(self, s):  # s: (..., candidates, 3)
        if self.kind == 'gated2':
            g = torch.sigmoid(self.gate(s))
            content = (s[..., 1:2] + s[..., 2:3]) / 2
            return (g * s[..., 0:1] + (1 - g) * content).squeeze(-1)
        w = torch.softmax(self.gate(s), dim=-1)
        return (w * s).sum(dim=-1)


def train_gate(kind, X, y):
    # X: (users, candidates, 3) validation scores; y: index of the true item per user
    rng = np.random.RandomState(SEED)
    order = rng.permutation(len(X))
    cut = int(len(X) * (1 - HOLDOUT))
    tr, ho = order[:cut], order[cut:]

    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    tr_idx = torch.as_tensor(tr, dtype=torch.long)
    ho_idx = torch.as_tensor(ho, dtype=torch.long)

    torch.manual_seed(SEED)
    model = LateGate(kind)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best = {'ndcg10': -1.0, 'epoch': -1, 'state': None}
    loss = None
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(Xt[tr_idx]), yt[tr_idx])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            ho_scores = model(Xt[ho_idx]).numpy()
        ndcg = metrics_from_positions(positions_of_truth(ho_scores, y[ho]), [10])['NDCG@10']
        if ndcg > best['ndcg10']:
            best = {'ndcg10': ndcg, 'epoch': epoch,
                    'state': {k: v.clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best['state'])
    model.eval()
    info = {'best_epoch': best['epoch'], 'holdout_ndcg10': best['ndcg10'], 'final_train_loss': float(loss.item())}
    return model, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=sorted(RUN_NAMES), required=True)
    parser.add_argument('--norm', choices=['raw', 'zscore'], default='raw')
    args = parser.parse_args()
    dataset = args.dataset
    norm = args.norm

    solvers_by_mode = {mode: load_solver(dataset, mode) for mode in MODES}

    # 1. validation scores (101 candidates per user), kept in memory and checked for alignment
    valid_rows = {mode: collect(solver, solver.valid_dataloader) for mode, solver in solvers_by_mode.items()}
    reference = valid_rows[MODES[0]]
    for mode in MODES:
        for ref_row, row in zip(reference, valid_rows[mode]):
            if ref_row[0] != row[0] or not np.array_equal(ref_row[1], row[1]):
                raise RuntimeError(f'valid alignment mismatch for {mode}')

    X = np.stack([
        np.stack([normalise(valid_rows[mode][u][3], norm) for mode in MODES], axis=-1)
        for u in range(len(reference))
    ]).astype(np.float32)
    y = np.array([int(np.argmax(row[2])) for row in reference])

    # 2. train one gate per variant on validation users, pick the best epoch on held-out validation users
    gates, train_info = {}, {}
    for kind in GATES:
        gates[kind], train_info[kind] = train_gate(kind, X, y)
        print(kind, train_info[kind], flush=True)

    # 3. test set, streamed one user at a time; the three models are read in step
    import itertools as _it
    single_positions = {mode: [] for mode in MODES}
    gate_positions = {kind: [] for kind in GATES}
    streams = [iter_rows(solvers_by_mode[m], solvers_by_mode[m].test_dataloader) for m in MODES]
    _END = object()
    for rows in _it.zip_longest(*streams, fillvalue=_END):
        if any(r is _END for r in rows):
            raise RuntimeError('test streams have different lengths')
        ref_user, ref_candidates, ref_labels, _ = rows[0]
        for row in rows[1:]:
            if row[0] != ref_user or not np.array_equal(row[1], ref_candidates):
                raise RuntimeError('test alignment mismatch between models')

        truth = np.array([int(np.argmax(ref_labels))])
        raw = {mode: rows[i][3] for i, mode in enumerate(MODES)}
        for mode in MODES:
            single_positions[mode].append(positions_of_truth(raw[mode][None, :], truth)[0])

        feats = torch.from_numpy(np.stack([normalise(raw[m], norm) for m in MODES], axis=-1).astype(np.float32))
        with torch.no_grad():
            for kind in GATES:
                fused = gates[kind](feats).numpy()
                gate_positions[kind].append(positions_of_truth(fused[None, :], truth)[0])

    # 4. write results
    results = {'dataset': dataset, 'model': 'missrec', 'normalisation': norm, 'gates': {}, 'test': {}}
    for kind in GATES:
        results['gates'][kind] = {
            **train_info[kind],
            'parameters': {k: v.tolist() for k, v in gates[kind].state_dict().items()},
        }
        results['test'][f'late_{kind}'] = metrics_from_positions(np.array(gate_positions[kind]), KS)
    for mode in MODES:
        results['test'][f'single_{mode}'] = metrics_from_positions(np.array(single_positions[mode]), KS)

    out_path = os.path.join(RUNS, f'late_gate_{dataset}_{norm}_missrec.json')
    with open(out_path, 'w') as fp:
        json.dump(results, fp, indent=2)

    print(json.dumps(results, indent=2))
    print('saved to', out_path)


if __name__ == '__main__':
    main()
