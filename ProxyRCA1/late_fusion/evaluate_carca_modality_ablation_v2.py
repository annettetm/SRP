"""CARCA Beauty score-branch removal. Run through SLURM; no retraining."""
import gc
import hashlib
import json
import os
import runpy
import statistics
from pathlib import Path


def main():
    root = Path('/home/mathew/SRP/ProxyRCA1')
    helper = root / 'late_fusion/evaluate_carca_global_raw_v2.py'
    expected = 'c1016e48cf19ededc849f5c57653b631364acd6b4be5bfd70c86a3483ceacc58'
    if hashlib.sha256(helper.read_bytes()).hexdigest() != expected:
        raise RuntimeError('Verified helper changed; stopping')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run through SLURM only')
    api = runpy.run_path(str(helper), run_name='verified_helper')
    require, write = api['require'], api['write_new']
    api['torch'].set_num_threads(1)
    metric = api['metric_helper']()
    conditions = {
        'full_equal': (1/3, 1/3, 1/3),
        'without_id': (0.0, 0.5, 0.5),
        'without_image': (0.5, 0.0, 0.5),
        'without_text': (0.5, 0.5, 0.0),
    }
    destination = root / 'late_fusion/ablation_leave_one_modality_out_v1'
    require(not destination.exists(), f'Refusing to overwrite {destination}')
    entries = [api['inputs_for'](seed) for seed in (1, 2, 3)]
    paths = list(dict.fromkeys([helper, root / 'tools/metrics.py',
        root / 'late_fusion/evaluate_beauty_late_fusion.py']
        + [p for entry in entries for p in entry['paths']]))
    fingerprints = {str(p): api['sha256'](p) for p in paths}
    destination.mkdir(exist_ok=False)
    write(destination / 'protocol.json', {
        'dataset': 'beauty', 'seeds': [1, 2, 3], 'source_job': '409830',
        'experiment': 'Remove one score branch from fixed equal-weight late fusion',
        'normalization': 'raw for every condition', 'weight_order': ['id', 'image', 'text'],
        'conditions': conditions, 'no_training_or_weight_selection': True,
        'metric_policy': 'Unchanged verified CARCA torch.topk and metric helper',
        'job_id': os.environ['SLURM_JOB_ID'], 'input_sha256': fingerprints,
    })
    try:
        all_results = []
        for entry in entries:
            scores, metadata = api['load_split'](entry, 'test')
            labels = metadata['labels']
            for mode in api['MODES']:
                actual = api['metrics'](scores[mode], labels, api['KS'], metric)
                api['compare'](actual, entry['static']['individual_test_metrics'][mode],
                               f"Seed {entry['seed']} {mode} score replay")
                for key, reference in entry['references'][mode].items():
                    require(key in actual and abs(actual[key] - reference) <= 1e-4,
                            f"Seed {entry['seed']} {mode}: original reference mismatch at {key}")
            results = {name: api['metrics'](api['fuse'](scores, weights), labels, api['KS'], metric)
                       for name, weights in conditions.items()}
            api['compare'](results['full_equal'], entry['equal']['test_metrics'],
                           f"Seed {entry['seed']} original equal-weight replay")
            record = {'seed': entry['seed'], 'source_run_id': entry['run_id'],
                      'test_users': len(metadata['users']), 'test': results}
            write(destination / f"seed_{entry['seed']}.json", record)
            all_results.append(record)
            print(f"PASS seed {entry['seed']}: branch references and full-fusion replay", flush=True)
            del scores, metadata, labels
            gc.collect()
        summary = {}
        for name in conditions:
            summary[name] = {}
            for key in ('NDCG@10', 'Recall@10'):
                values = [record['test'][name][key] for record in all_results]
                summary[name][key] = {'values': values, 'mean': statistics.mean(values),
                                     'sample_sd': statistics.stdev(values)}
        changes = {name: {key: [record['test'][name][key] - record['test']['full_equal'][key]
                                for record in all_results]
                          for key in ('NDCG@10', 'Recall@10')}
                   for name in conditions if name != 'full_equal'}
        for path in paths:
            require(api['sha256'](path) == fingerprints[str(path)], f'Input changed: {path}')
        write(destination / 'summary.json', {'state': 'COMPLETE', 'results': summary,
            'paired_removed_minus_full': changes, 'all_input_hashes_unchanged': True,
            'interpretation': 'Score-branch removal under equal weighting; no significance claim'})
        for name, result in summary.items():
            print(name + ': ' + '; '.join(
                f"{key}={value['mean']:.8f} +/- {value['sample_sd']:.8f}"
                for key, value in result.items()), flush=True)
        print(f'SAVED: {destination / "summary.json"}', flush=True)
    except Exception as error:
        write(destination / 'FAILED.json', {'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == "__main__":
    main()
