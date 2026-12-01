"""Beauty CARCA ablation: equal vs validation-selected global weights, raw scores.

Default: read-only verification of the three cached runs from job 409830.
--evaluate: verify, select weights on validation, evaluate test, create NEW outputs.
Run only through SLURM. No model training, no writes to existing experiment files.
"""
import argparse
import ast
import gc
import hashlib
import json
import math
import os
import statistics
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/mathew/SRP/ProxyRCA1')
MODES = ('id', 'image', 'text')
KS = [1, 5, 10, 20, 50, 100]
EQUAL = (1 / 3, 1 / 3, 1 / 3)
METRIC_AST_SHA256 = 'bf0487157d86e4ae18361b7d0bab2b01f7d19723526765ddd9b5540d3ac85ee2'
DEST = ROOT / 'late_fusion' / 'ablation_global_raw_v2'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_new(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def metric_helper():
    # Compile ONLY the reviewed pure function, never execute a module's imports/main.
    path = ROOT / 'tools' / 'metrics.py'
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef)
             and n.name == 'calc_batch_rec_metrics_per_k']
    require(len(nodes) == 1, 'Expected exactly one metric helper')
    node = nodes[0]
    fingerprint = hashlib.sha256(ast.dump(node, include_attributes=False).replace(", type_params=[]", "").encode()).hexdigest()
    require(fingerprint == METRIC_AST_SHA256, 'Metric implementation differs from reviewed source')
    node.returns = None
    for arg in node.args.args:
        arg.annotation = None
    namespace = {'torch': torch, 'Tensor': torch.Tensor,
                 'torch_min': torch.min, 'torch_arange': torch.arange}
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['calc_batch_rec_metrics_per_k']


def metrics(scores, labels, ks, helper):
    _, ranked = torch.topk(torch.from_numpy(scores), max(ks), dim=1)
    values = helper(ranked, torch.from_numpy(labels).long(), ks)
    result = {k: float(np.mean(v)) for k, v in values.items()}
    require(all(math.isfinite(v) for v in result.values()), 'Non-finite metrics')
    return result


def normalize(scores, method):
    scores = scores.astype(np.float32, copy=False)
    if method == 'raw':
        return scores
    require(method in ('zscore', 'minmax', 'rank'), 'Unknown recorded normalization')
    mask = np.isfinite(scores)
    result = np.full_like(scores, -np.inf)
    for i in range(len(scores)):
        values = scores[i, mask[i]]
        if method == 'zscore':
            normalized = (values - values.mean()) / max(values.std(), np.float32(1e-8))
        elif method == 'minmax':
            normalized = (values - values.min()) / max(values.max() - values.min(), np.float32(1e-8))
        else:
            order = np.argsort(-values, kind='stable')
            ranks = np.empty_like(order)
            ranks[order] = np.arange(values.size)
            normalized = 1.0 - ranks.astype(np.float32) / max(values.size - 1, 1)
        result[i, mask[i]] = normalized
    return result


def fuse(scores, weights):
    require(len(weights) == 3 and all(math.isfinite(w) and w >= 0 for w in weights)
            and math.isclose(sum(weights), 1.0, abs_tol=1e-10), 'Invalid weights')
    mask = np.isfinite(scores['id'])
    for mode in MODES[1:]:
        require(np.array_equal(np.isfinite(scores[mode]), mask), 'Candidate-mask mismatch')
    output = np.full(scores['id'].shape, -np.inf, dtype=np.float32)
    output[mask] = 0.0
    for mode, weight in zip(MODES, weights):
        if weight > 0:
            output[mask] += weight * scores[mode][mask]
    return output


def compare(actual, expected, label):
    require(bool(expected), f'{label}: empty reference metrics')
    for key, value in expected.items():
        require(key in actual and math.isclose(actual[key], value, rel_tol=0, abs_tol=1e-7),
                f'{label}: {key} mismatch: {actual.get(key)} vs {value}')


def selection_key(result):
    w, m = result['weights'], result['validation']
    return (m['NDCG@10'], m['Recall@10'], w[1], w[2], w[0])


def grid(denominator):
    for i in range(denominator + 1):
        for j in range(denominator - i + 1):
            yield (i / denominator, j / denominator, (denominator - i - j) / denominator)


def select_global(scores, labels, helper):
    # Same 0.05 coarse / local 0.01 fine grid and tie-break as the reviewed code.
    best = None
    attempts = 0
    def candidate(w):
        return {'weights': w, 'validation': metrics(fuse(scores, w), labels, [10], helper)}
    for weights in grid(20):
        item = candidate(weights)
        attempts += 1
        if best is None or selection_key(item) > selection_key(best):
            best = item
    coarse = best['weights']
    for weights in grid(100):
        if any(abs(weights[i] - coarse[i]) > 0.051 for i in range(3)):
            continue
        item = candidate(weights)
        attempts += 1
        if selection_key(item) > selection_key(best):
            best = item
    # Explicitly include exact equal weights; 1/3 is absent from both grids.
    equal = candidate(EQUAL)
    if selection_key(equal) > selection_key(best):
        best = equal
    return {**best, 'validation_weight_evaluations': attempts + 1}


def inputs_for(seed):
    run_id = f'409830_final_s{seed}'
    folder = ROOT / 'late_fusion' / f'results_final_s{seed}'
    static_path = folder / f'beauty_late_fusion_results_{run_id}.json'
    equal_path = folder / 'equal3_results.json'
    static, equal = read_json(static_path), read_json(equal_path)
    expected = [ROOT / 'late_fusion' / f'scores_final_s{seed}' / f'{split}_{mode}_{run_id}.npz'
                for split in ('valid', 'test') for mode in MODES]
    for name, result in [('global', static), ('equal', equal)]:
        require(result['run_id'] == run_id and result['project_root'] == str(ROOT),
                f'Seed {seed}: wrong {name} run')
        require(set(result['score_files']) == set(map(str, expected))
                and len(result['score_files']) == 6, f'Seed {seed}: score-path mismatch')
    require(equal['normalization'] == 'raw', f'Seed {seed}: equal baseline is not raw')
    require(all(math.isclose(equal['weights'][m], 1 / 3, abs_tol=1e-12) for m in MODES),
            f'Seed {seed}: equal weights differ')
    references = {}
    paths = [static_path, equal_path, *expected]
    for mode in MODES:
        run = ROOT / 'runs' / f'beauty1_{mode}' / f'proxyrca_final_s{seed}'
        config_path = run / 'config-lock.json'
        config = read_json(config_path)
        require(config['solver'] == 'CarcaSolver'
                and config['dataset'] == f'beauty1_{mode}'
                and config['model']['feature_mode'] == mode
                and config['model']['random_seed'] == seed
                and config['dataloader']['random_seed'] == seed,
                f'Seed {seed}, {mode}: model configuration mismatch')
        reference_path = run / 'data' / 'results_mean.json'
        references[mode] = read_json(reference_path)
        paths += [config_path, reference_path, run / 'pths' / 'model.pth']
    for path in paths:
        require(path.is_file() and path.stat().st_size > 0, f'Missing input: {path}')
    return {'seed': seed, 'run_id': run_id, 'static': static, 'equal': equal,
            'references': references, 'paths': paths}


def load_split(entry, split):
    arrays, reference = {}, None
    for mode in MODES:
        path = ROOT / 'late_fusion' / f"scores_final_s{entry['seed']}" / f"{split}_{mode}_{entry['run_id']}.npz"
        with np.load(path, allow_pickle=False) as data:
            require(set(data.files) == {'scores', 'users', 'candidates', 'labels'},
                    f'{path}: unexpected cache fields')
            scores = data['scores']
            metadata = {k: data[k] for k in ('users', 'candidates', 'labels')}
        require(scores.dtype == np.float32 and scores.ndim == 2 and len(scores) == 1471,
                f'{path}: unexpected score dtype/shape/Beauty user count')
        require(metadata['labels'].shape == scores.shape
                and metadata['candidates'].shape == scores.shape
                and len(metadata['users']) == len(scores), f'{path}: metadata shape mismatch')
        require(not np.isnan(scores).any() and not np.isposinf(scores).any(), f'{path}: invalid scores')
        labels = metadata['labels']
        require(np.isin(labels, [0, 1]).all() and (labels.sum(1) > 0).all()
                and not (labels[~np.isfinite(scores)] != 0).any(), f'{path}: invalid labels')
        require((np.isfinite(scores).sum(1) >= (101 if split == 'valid' else 102)).all(),
                f'{path}: insufficient candidates / unexpected test sampling')
        if reference is None:
            reference = metadata
        else:
            for key in metadata:
                require(np.array_equal(metadata[key], reference[key]), f'{path}: {key} alignment differs')
        arrays[mode] = scores
    return arrays, reference


def replay(entry, helper):
    valid, valid_meta = load_split(entry, 'valid')
    equal_valid = metrics(fuse(valid, EQUAL), valid_meta['labels'], [10], helper)
    compare(equal_valid, entry['equal']['validation_metrics'], 'Equal validation replay')
    old = entry['static']
    weights = tuple(old['weights'][m] for m in MODES)
    normalized = {m: normalize(valid[m], old['normalization']) for m in MODES}
    compare(metrics(fuse(normalized, weights), valid_meta['labels'], [10], helper),
            old['validation_metrics'], 'Original global validation replay')
    del normalized
    return valid, valid_meta, equal_valid


def evaluate(entry, helper, directory, fingerprints):
    valid, valid_meta, equal_valid = replay(entry, helper)
    selected = select_global(valid, valid_meta['labels'], helper)
    require(selected['validation']['NDCG@10'] >= equal_valid['NDCG@10'], 'Global selection lost equal baseline')
    write_new(directory / 'locked_validation_selection.json', {
        'seed': entry['seed'], 'normalization': 'raw', 'equal_validation': equal_valid,
        'global': selected, 'selection': 'validation only; NDCG@10, Recall@10, image/text/ID weight tie-break',
    })
    # Global weights are locked and recorded BEFORE test score arrays are loaded.
    test, test_meta = load_split(entry, 'test')
    require(np.array_equal(valid_meta['users'], test_meta['users']), 'Validation/test user ordering differs')
    for mode in MODES:
        calculated = metrics(test[mode], test_meta['labels'], KS, helper)
        compare(calculated, entry['static']['individual_test_metrics'][mode], f'{mode} cached replay')
        # Match the reviewed baseline tolerance; stop rather than merely warn.
        for key, expected in entry['references'][mode].items():
            require(key in calculated and abs(calculated[key] - expected) <= 1e-4,
                    f'{mode}: original-model reference mismatch at {key}')
    equal_test = metrics(fuse(test, EQUAL), test_meta['labels'], KS, helper)
    compare(equal_test, entry['equal']['test_metrics'], 'Equal test replay')
    old = entry['static']
    old_test = {m: normalize(test[m], old['normalization']) for m in MODES}
    compare(metrics(fuse(old_test, tuple(old['weights'][m] for m in MODES)), test_meta['labels'], KS, helper),
            old['late_fusion_test_metrics'], 'Original global test replay')
    del old_test
    global_test = metrics(fuse(test, selected['weights']), test_meta['labels'], KS, helper)
    result = {'dataset': 'beauty', 'seed': entry['seed'], 'source_run_id': entry['run_id'],
              'normalization': 'raw for both methods', 'equal': {'weights': EQUAL, 'test': equal_test},
              'global': {**selected, 'test': global_test},
              'test_users': len(test_meta['users']),
              'test_candidate_count_min': int(np.isfinite(test['id']).sum(1).min()),
              'metric_policy': 'Unchanged CARCA torch.topk and reviewed tools.metrics helper; no tie-policy change',
              'verification': 'Equal/global validation and test replay; per-modality reference replay',
              'input_sha256': {str(p): fingerprints[str(p)] for p in entry['paths']}}
    write_new(directory / 'result.json', result)
    print(f"PASS seed {entry['seed']}: equal={equal_test['NDCG@10']:.8f}; "
          f"global={global_test['NDCG@10']:.8f}; weights={selected['weights']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate', action='store_true', help='Create new ablation outputs after verification')
    args = parser.parse_args()
    require(os.environ.get('SLURM_JOB_ID'), 'Run through SLURM, including the default check')
    torch.set_num_threads(1)
    require(not DEST.exists(), f'Refusing to overwrite existing output directory: {DEST}')
    helper = metric_helper()
    entries = [inputs_for(seed) for seed in (1, 2, 3)]
    source_paths = [Path(__file__).resolve(), ROOT / 'tools' / 'metrics.py',
                    ROOT / 'late_fusion' / 'evaluate_beauty_late_fusion.py']
    paths = list(dict.fromkeys(source_paths + [p for e in entries for p in e['paths']]))
    fingerprints = {str(p): sha256(p) for p in paths}
    for entry in entries:
        replay(entry, helper)
        gc.collect()
        print(f"PASS inputs and validation replay: seed {entry['seed']}", flush=True)
    if not args.evaluate:
        for p in paths:
            require(sha256(p) == fingerprints[str(p)], f'Input changed during check: {p}')
        print('CHECK PASSED. No training, no search, no test scoring, no output directories created.', flush=True)
        return
    DEST.mkdir(exist_ok=False)
    write_new(DEST / 'protocol.json', {'dataset': 'beauty', 'seeds': [1, 2, 3],
        'normalization': 'raw, fixed for equal and global',
        'search': '0.05 coarse, local 0.01 fine; exact equal weights included as fallback',
        'selection': 'validation only', 'source_job': '409830', 'input_sha256': fingerprints,
        'scope': 'Weight-selection ablation on fixed CARCA branches; no backbone retraining',
        'slurm_job_id': os.environ['SLURM_JOB_ID']})
    try:
        results = []
        for entry in entries:
            directory = DEST / f"seed_{entry['seed']}"
            directory.mkdir(exist_ok=False)
            results.append(evaluate(entry, helper, directory, fingerprints))
            gc.collect()
        summary = {}
        for method in ('equal', 'global'):
            summary[method] = {}
            for key in ('NDCG@10', 'Recall@10'):
                values = [r[method]['test'][key] for r in results]
                summary[method][key] = {'values': values, 'mean': statistics.mean(values),
                                       'sample_sd': statistics.stdev(values)}
        differences = {key: [r['global']['test'][key] - r['equal']['test'][key] for r in results]
                       for key in ('NDCG@10', 'Recall@10')}
        for p in paths:
            require(sha256(p) == fingerprints[str(p)], f'Input changed during evaluation: {p}')
        write_new(DEST / 'summary.json', {'state': 'COMPLETE', 'seeds': [1, 2, 3],
            'results': summary, 'paired_global_minus_equal': differences,
            'all_input_hashes_unchanged': True,
            'interpretation': 'Descriptive mean and sample SD; no significance claim'})
        print(json.dumps(summary, indent=2), flush=True)
        print(f'SAVED: {DEST / "summary.json"}', flush=True)
    except Exception as error:
        write_new(DEST / 'FAILED.json', {'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    main()
