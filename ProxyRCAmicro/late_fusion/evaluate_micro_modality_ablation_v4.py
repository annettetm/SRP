"""Frozen CARCA score-branch removal on MicroLens; submit through SLURM.

Default: check only. No original evaluator, checkpoint, result or cache is written.
The test loop streams one user at a time using the successful evaluator's helpers.
"""
import argparse
import ast
import gc
import hashlib
import importlib
import itertools
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path('/home/mathew/SRP/ProxyRCAmicro')
DEST = ROOT / 'late_fusion/ablation_micro_leave_one_modality_out_v1'
MODES = ('id', 'image', 'text')
CONDITIONS = {
    'full_equal': (1 / 3, 1 / 3, 1 / 3),
    'without_id': (0.0, 0.5, 0.5),
    'without_image': (0.5, 0.0, 0.5),
    'without_text': (0.5, 0.5, 0.0),
}
EXPECTED_USERS = 100000
KS = [1, 5, 10, 20, 50, 100]
SOURCE_JOB = '410233'
STREAM_AST_SHA256 = '205cec073d768f3d33b5697c2cb3f5630cf031810e844bcb1b59bbc8fc27d9f2'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_new(path, value):
    with path.open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def ast_sha256(path):
    tree = ast.parse(path.read_text())
    # Python 3.12 added empty type_params fields; ignore only those empty fields.
    for node in ast.walk(tree):
        if hasattr(node, 'type_params') and not node.type_params:
            node._fields = tuple(x for x in node._fields if x != 'type_params')
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def compare(actual, reference, context, tolerance=1e-6):
    require(bool(reference), f'{context}: empty reference')
    for key, value in reference.items():
        require(key in actual and math.isfinite(float(actual[key])),
                f'{context}: missing or invalid metric {key}')
        require(math.isclose(float(actual[key]), float(value), rel_tol=0,
                             abs_tol=tolerance),
                f'{context}: {key} replay {actual[key]} differs from {value}')


def inputs_for(seed):
    run_id = f'{SOURCE_JOB}_final_s{seed}'
    results = ROOT / 'late_fusion' / f'results_final_s{seed}'
    static_path = results / f'micro_late_fusion_results_{run_id}.json'
    equal_path = results / 'equal3_results.json'
    static, equal = read_json(static_path), read_json(equal_path)
    require(static['run_id'] == equal['run_id'] == run_id, 'Source run ID mismatch')
    require(static['project_root'] == str(ROOT), 'Source project mismatch')
    require(equal['num_test_users'] == EXPECTED_USERS, 'Source test count mismatch')
    require(tuple(equal['weights'][m] for m in MODES) == CONDITIONS['full_equal'],
            'Source equal weights differ')
    for mode in MODES:
        check = static['baseline_checks'][mode]
        require(check['passed'] and check['largest_absolute_difference'] <= 1e-4,
                f'Seed {seed}: source baseline check failed for {mode}')
    run_dirs = {m: ROOT / 'runs' / f'micro_{m}' / f'proxyrca_final_s{seed}'
                for m in MODES}
    paths = [static_path, equal_path]
    for mode, directory in run_dirs.items():
        for name in ('config-lock.json', 'pths/model.pth', 'data/results_mean.json'):
            path = directory / name
            require(path.is_file(), f'Missing {path}')
            paths.append(path)
        config = read_json(directory / 'config-lock.json')
        require(config['model']['feature_mode'] == mode, 'Checkpoint modality mismatch')
        require(config["dataloader"]["random_seed"] == seed, "Data-loader seed mismatch")
        require(config["model"]["random_seed"] == 1, "Expected fixed model seed 1")
        compare(static['individual_test_metrics'][mode],
                read_json(directory / 'data/results_mean.json'),
                f'Seed {seed} {mode} original reference', tolerance=1e-4)
        cache = (ROOT / 'late_fusion' / f'scores_final_s{seed}'
                 / f'valid_{mode}_{run_id}.npz')
        require(str(cache) in static['score_files'], 'Validation-cache provenance mismatch')
        require(cache.is_file(), f'Missing {cache}')
        paths.append(cache)
    return dict(seed=seed, run_id=run_id, static=static, equal=equal,
                run_dirs=run_dirs, paths=paths)


def validation_replay(entry, ev, np):
    scores, reference_metadata = {}, None
    for mode in MODES:
        cache = (ROOT / 'late_fusion' / f"scores_final_s{entry['seed']}"
                 / f"valid_{mode}_{entry['run_id']}.npz")
        with np.load(cache, allow_pickle=False) as data:
            scores[mode] = data['scores'].copy()
            metadata = {k: data[k].copy() for k in ('users', 'candidates', 'labels')}
        if reference_metadata is None:
            reference_metadata = metadata
        else:
            require(all(np.array_equal(reference_metadata[k], metadata[k])
                        for k in metadata), 'Validation-cache alignment mismatch')
        require(scores[mode].shape == metadata['labels'].shape,
                'Validation score/label shape mismatch')
    require(len(reference_metadata['users']) > 0, 'Empty validation users')
    for reference, weights in (
            (entry['equal'], CONDITIONS['full_equal']),
            (entry['static'], tuple(entry['static']['weights'][m] for m in MODES))):
        normalized = {m: ev.normalize_scores(scores[m], reference['normalization'])
                      for m in MODES}
        actual = ev.calculate_metrics(ev.fuse_scores(normalized, weights),
                                      reference_metadata['labels'], [10])
        compare(actual, reference['validation_metrics'],
                f"Seed {entry['seed']} cached validation replay")
        del normalized
    del scores, reference_metadata
    gc.collect()


def aligned_rows(rows, np):
    user, candidates, labels, _ = rows[0]
    require(candidates.ndim == labels.ndim == 1, 'Expected one-dimensional test rows')
    require(len(candidates) == len(labels) and len(labels) >= max(KS),
            'Invalid test candidate dimensions')
    require(np.isin(labels, [0, 1]).all() and int(np.count_nonzero(labels)) == 1,
            'Expected exactly one positive per test user')
    for other_user, other_candidates, other_labels, scores in rows:
        require(other_user == user and np.array_equal(candidates, other_candidates)
                and np.array_equal(labels, other_labels),
                'Test user/candidate/label alignment mismatch')
        require(scores.ndim == 1 and len(scores) == len(labels)
                and np.isfinite(scores).all(), 'Invalid test scores')
    return user, candidates, labels, int(np.argmax(labels))


def configure_stream(entry, ev, st):
    # This assignment affects this Python process only; no source file changes.
    st.load_config = lambda mode: ev.load_config(mode, entry['run_dirs'][mode])


def smoke_stream(entry, ev, st, np, torch):
    configure_stream(entry, ev, st)
    streams = [st.iter_test_rows(m, torch.device('cuda')) for m in MODES]
    try:
        for _ in range(3):
            rows = [next(stream) for stream in streams]
            _, _, _, truth = aligned_rows(rows, np)
            raw = {m: rows[i][3][None, :] for i, m in enumerate(MODES)}
            for weights in CONDITIONS.values():
                fused = ev.fuse_scores(raw, weights)[0]
                require(np.isfinite(fused).all(), 'Non-finite fused scores')
                st.positions_of_truth_1d(fused, truth)
    finally:
        for stream in streams:
            stream.close()
        del streams
        gc.collect()
        torch.cuda.empty_cache()


def fingerprint_paths(entry):
    paths = [Path(__file__).resolve(), *entry['paths']]
    for directory in ('late_fusion', 'models', 'solvers', 'datasets', 'tools'):
        base = ROOT / directory
        paths.extend(base.glob('*.py'))
    if (ROOT / 'datasets.py').is_file():
        paths.append(ROOT / 'datasets.py')
    # Prepared inputs only; no original result directory is added to the output path.
    for mode in MODES:
        paths.extend(p for p in (ROOT / 'data' / f'micro_{mode}').rglob('*')
                     if p.is_file() and p.suffix in ('.pkl', '.pickle', '.npy', '.npz', '.json'))
    return sorted(set(paths))


def evaluate(entry, ev, st, np, torch):
    seed = entry['seed']
    directory = DEST / f'seed_{seed}'
    require(not directory.exists(), f'Refusing to overwrite {directory}')
    paths = fingerprint_paths(entry)
    fingerprints = {str(p): sha256(p) for p in paths}
    DEST.mkdir(exist_ok=True)
    directory.mkdir(exist_ok=False)
    write_new(directory / 'protocol.json', {
        'dataset': 'microlens', 'seed': seed, 'source_job': SOURCE_JOB,
        'source_run_id': entry['run_id'], 'job_id': os.environ['SLURM_JOB_ID'],
        'experiment': 'Frozen CARCA score-branch removal under equal raw-score weighting',
        'conditions': CONDITIONS, 'weight_order': MODES, 'normalization': 'raw',
        'expected_test_users': EXPECTED_USERS, 'no_training_or_weight_search': True,
        "seed_definition": "Data-loader seed varies; model seed is fixed at 1",
        'ranking_policy': 'Unchanged streaming evaluator: stable descending score order',
        'input_sha256': fingerprints,
    })
    configure_stream(entry, ev, st)
    positions = {name: [] for name in CONDITIONS}
    single = {m: [] for m in MODES}
    equal_positions, global_positions, users = [], [], []
    seen_users = set()
    alignment_digest = hashlib.sha256()
    streams = [st.iter_test_rows(m, torch.device('cuda')) for m in MODES]
    end = object()
    try:
        for rows in itertools.zip_longest(*streams, fillvalue=end):
            require(not any(row is end for row in rows), 'Test streams differ in length')
            user, candidates, labels, truth = aligned_rows(rows, np)
            require(user not in seen_users, f'Duplicate test user {user}')
            seen_users.add(user)
            users.append(user)
            require(len(users) <= EXPECTED_USERS, 'Too many test users')
            alignment_digest.update(np.asarray([user], dtype='<i8').tobytes())
            alignment_digest.update(np.asarray(candidates, dtype='<i8').tobytes())
            alignment_digest.update(np.asarray(labels, dtype='u1').tobytes())
            raw = {m: rows[i][3][None, :] for i, m in enumerate(MODES)}
            for mode in MODES:
                single[mode].append(st.positions_of_truth_1d(raw[mode][0], truth))
            for name, weights in CONDITIONS.items():
                fused = ev.fuse_scores(raw, weights)[0]
                positions[name].append(st.positions_of_truth_1d(fused, truth))
            normalized = {'raw': raw}
            for reference, weights, output in (
                    (entry['equal'], CONDITIONS['full_equal'], equal_positions),
                    (entry['static'], tuple(entry['static']['weights'][m] for m in MODES),
                     global_positions)):
                normalization = reference['normalization']
                if normalization == 'raw' and weights == CONDITIONS['full_equal']:
                    output.append(positions['full_equal'][-1])
                    continue
                if normalization not in normalized:
                    normalized[normalization] = {
                        m: ev.normalize_scores(raw[m], normalization) for m in MODES}
                fused = ev.fuse_scores(normalized[normalization], weights)[0]
                output.append(st.positions_of_truth_1d(fused, truth))
            if len(users) % 5000 == 0:
                print(f'Seed {seed}: {len(users)}/{EXPECTED_USERS} users', flush=True)
        require(len(users) == EXPECTED_USERS, 'Test user count mismatch')
        for mode in MODES:
            actual = st.metrics_from_positions(np.asarray(single[mode]), KS)
            compare(actual, entry['static']['individual_test_metrics'][mode],
                    f'Seed {seed} {mode} full test replay')
        equal_replay = st.metrics_from_positions(np.asarray(equal_positions), KS)
        global_replay = st.metrics_from_positions(np.asarray(global_positions), KS)
        compare(equal_replay, entry['equal']['test_metrics'], f'Seed {seed} equal test replay')
        compare(global_replay, entry['static']['late_fusion_test_metrics'],
                f'Seed {seed} global test replay')
        results = {name: st.metrics_from_positions(np.asarray(ranks), KS)
                   for name, ranks in positions.items()}
        for path in paths:
            require(sha256(path) == fingerprints[str(path)], f'Input changed: {path}')
        with (directory / 'positions.npz').open('xb') as file:
            np.savez_compressed(file, users=np.asarray(users, dtype=np.int64),
                                **{name: np.asarray(ranks, dtype=np.int32)
                                   for name, ranks in positions.items()})
        write_new(directory / 'result.json', {
            'state': 'COMPLETE', 'dataset': 'microlens', 'seed': seed,
            'source_run_id': entry['run_id'], 'conditions': CONDITIONS,
            'normalization': 'raw', 'test_users': len(users), 'test': results,
            'reference_replays_passed': True, 'equal_reference_replay': equal_replay,
            'global_reference_replay': global_replay,
            'test_alignment_sha256': alignment_digest.hexdigest(),
            'all_input_hashes_unchanged': True,
        })
        print(f'PASS seed {seed}: all branch, equal and global replays; inputs unchanged', flush=True)
        print(json.dumps(results, indent=2), flush=True)
        print(f'SAVED: {directory / "result.json"}', flush=True)
    except Exception as error:
        write_new(directory / 'FAILED.json',
                  {'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        for stream in streams:
            stream.close()


def summarize():
    output = DEST / 'summary.json'
    require(not output.exists(), f'Refusing to overwrite {output}')
    records = [read_json(DEST / f'seed_{seed}' / 'result.json') for seed in (1, 2, 3)]
    for seed, record in zip((1, 2, 3), records):
        require(record['state'] == 'COMPLETE' and record['seed'] == seed
                and record['normalization'] == 'raw'
                and record['source_run_id'] == f'{SOURCE_JOB}_final_s{seed}'
                and record['reference_replays_passed']
                and record['all_input_hashes_unchanged']
                and record['test_users'] == EXPECTED_USERS
                and record['conditions'] == {k: list(v) for k, v in CONDITIONS.items()},
                f'Seed {seed}: incomplete or mismatched ablation')
    summary, paired = {}, {}
    for name in CONDITIONS:
        summary[name] = {}
        for key in ('NDCG@10', 'Recall@10'):
            values = [record['test'][name][key] for record in records]
            summary[name][key] = dict(values=values, mean=statistics.mean(values),
                                      sample_sd=statistics.stdev(values))
        if name != 'full_equal':
            paired[name] = {key: [r['test'][name][key] - r['test']['full_equal'][key]
                                 for r in records] for key in ('NDCG@10', 'Recall@10')}
    write_new(output, dict(state='COMPLETE', seeds=[1, 2, 3], results=summary,
                           paired_removed_minus_full=paired,
                           interpretation='Descriptive means and sample SD across data-loader seeds 1-3, with model seed fixed at 1; no significance claim'))
    print(json.dumps(summary, indent=2), flush=True)
    print(f'SAVED: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(1, 2, 3))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    mode.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    require(Path(__file__).resolve().parent == ROOT / 'late_fusion',
            f'Place this new script in {ROOT / "late_fusion"}')
    require(os.environ.get('SLURM_JOB_ID'), 'Submit through SLURM only')
    if args.summarize:
        summarize()
        return
    require(not args.run or args.seed is not None, '--run requires --seed')
    stream_path = ROOT / 'late_fusion/evaluate_micro_late_fusion_stream.py'
    require(ast_sha256(stream_path) == STREAM_AST_SHA256,
            'Streaming evaluator differs from the reviewed source; stopping')
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    require(torch.cuda.is_available(), 'A SLURM GPU is required')
    torch.set_num_threads(1)
    ev = importlib.import_module('late_fusion.evaluate_micro_late_fusion')
    st = importlib.import_module('late_fusion.evaluate_micro_late_fusion_stream')
    require(tuple(ev.MODES) == MODES and list(st.KS_TEST) == KS, 'Evaluator protocol changed')
    for seed in ((args.seed,) if args.seed is not None else (1, 2, 3)):
        entry = inputs_for(seed)
        require(not (DEST / f'seed_{seed}').exists(), 'Seed output already exists; stopping')
        validation_replay(entry, ev, np)
        smoke_stream(entry, ev, st, np, torch)
        print(f'PASS check seed {seed}: source references, validation replay, model loading and alignment',
              flush=True)
        if args.run:
            evaluate(entry, ev, st, np, torch)
    if not args.run:
        print('CHECK PASSED: no training, weight search, full test evaluation or output directories created.',
              flush=True)


if __name__ == '__main__':
    main()
