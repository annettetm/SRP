import os
import sys
import json
import argparse
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODES = ("id", "image", "text")

IS_MICRO = (PROJECT_ROOT / 'late_fusion' / 'evaluate_micro_late_fusion.py').is_file()
RUN_PREFIX = 'micro' if IS_MICRO else 'beauty1'
EVAL_MODULE = ('late_fusion.evaluate_micro_late_fusion' if IS_MICRO
               else 'late_fusion.evaluate_beauty_late_fusion')


def add_equal_weight_step(ev, tag):
    """If the evaluator has no equal-weight step, add one WITHOUT editing it.
    Same protocol as the Beauty equal3 step: weights fixed at (1/3,1/3,1/3), the normalization
    (raw/zscore/minmax/rank) is chosen on validation, then applied once to test.
    Uses the score matrices the evaluator already holds in memory, so no extra model scoring."""
    import gc
    import numpy as np
    src = Path(ev.__file__).read_text()
    if 'equal3' in src:
        print("evaluator already has an equal-weight step; not adding another")
        return
    W = (1 / 3, 1 / 3, 1 / 3)
    state = {}
    orig_search, orig_fuse_static, orig_calc = ev.search_weights, ev.chunked_static_fusion, ev.calculate_metrics

    def search_weights(valid_scores, valid_labels):
        best = orig_search(valid_scores, valid_labels)
        try:
            eq = None
            for norm in ev.NORMALIZATIONS:
                normalized = {m: ev.normalize_scores(valid_scores[m], norm) for m in ev.MODES}
                metrics = orig_calc(ev.fuse_scores(normalized, W), valid_labels, [10])
                key = (metrics['NDCG@10'], metrics['Recall@10'])
                if eq is None or key > eq['key']:
                    eq = {'key': key, 'normalization': norm, 'metrics': metrics}
                del normalized
                gc.collect()
            state['best'] = eq
            print(f"EQUAL-WEIGHT FUSION LOCKED FROM VALIDATION: normalization={eq['normalization']}, "
                  f"weights(id,image,text)={W}, NDCG@10={eq['metrics']['NDCG@10']:.6f}", flush=True)
        except Exception as exc:  # never kill the main evaluation
            print(f"WARNING: equal-weight validation step failed: {exc!r}", flush=True)
        return best

    def chunked_static_fusion(raw_scores, method, weights, chunk_size=2048):
        out = orig_fuse_static(raw_scores, method, weights, chunk_size)
        if 'best' in state:
            state['raw_test'] = raw_scores      # reference only, no copy
            state['pending'] = True
        return out

    def calculate_metrics(scores, labels, ks):
        result = orig_calc(scores, labels, ks)
        if state.get('pending') and list(ks) == list(ev.KS_TEST):
            state['pending'] = False            # this call is the static-fusion test metrics
            try:
                raw, norm = state['raw_test'], state['best']['normalization']
                total = labels.shape[0]
                acc = {}
                for start in range(0, total, 10000):    # chunked: no extra full-size matrix
                    end = min(start + 10000, total)
                    block = {m: ev.normalize_scores(raw[m][start:end], norm) for m in ev.MODES}
                    part = orig_calc(ev.fuse_scores(block, W), labels[start:end], ks)
                    for k, v in part.items():
                        acc[k] = acc.get(k, 0.0) + v * (end - start)
                    del block
                    gc.collect()
                eq_metrics = {k: v / total for k, v in acc.items()}
                out = {
                    'run_id': os.environ.get('SLURM_JOB_ID', 'manual'),
                    'selection_rule': 'fixed equal weights; normalization chosen by validation NDCG@10',
                    'normalization': norm,
                    'weights': {'id': W[0], 'image': W[1], 'text': W[2]},
                    'validation_metrics': state['best']['metrics'],
                    'test_metrics': eq_metrics,
                }
                path = Path(ev.RESULTS_DIR) / 'equal3_results.json'
                tmp = path.with_suffix('.json.tmp')
                with open(tmp, 'w') as fp:
                    json.dump(out, fp, indent=2)
                tmp.replace(path)
                print(f"EQUAL-WEIGHT LATE FUSION TEST: Recall@10={eq_metrics['Recall@10']:.6f}, "
                      f"NDCG@10={eq_metrics['NDCG@10']:.6f}", flush=True)
                print(f"Equal-weight result file: {path}", flush=True)
            except Exception as exc:
                print(f"WARNING: equal-weight test step failed: {exc!r}", flush=True)
        return result

    ev.search_weights = search_weights
    ev.chunked_static_fusion = chunked_static_fusion
    ev.calculate_metrics = calculate_metrics


def main():
    if IS_MICRO and (PROJECT_ROOT / 'late_fusion' / 'evaluate_micro_late_fusion_stream.py').is_file():
        raise SystemExit("On Microlens use late_fusion/run_late_fusion_stream_seed.py: this wrapper's evaluator "
                         "keeps all test score matrices in memory (about 100k users x 19k items x 3 models) "
                         "and will run out of memory.")
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    args = p.parse_args()
    seed = args.seed
    tag = f"final_s{seed}"

    run_dirs = {m: PROJECT_ROOT / 'runs' / f'{RUN_PREFIX}_{m}' / f'proxyrca_{tag}' for m in MODES}
    for m, d in run_dirs.items():
        for need in ('config-lock.json', 'pths/model.pth', 'data/results_mean.json'):
            if not (d / need).is_file():
                raise SystemExit(f"missing {d / need}: has the {m} final run for seed {seed} finished?")

    ev = importlib.import_module(EVAL_MODULE)

    results_dir = PROJECT_ROOT / 'late_fusion' / f'results_{tag}'
    scores_dir = PROJECT_ROOT / 'late_fusion' / f'scores_{tag}'
    results_dir.mkdir(exist_ok=True)
    scores_dir.mkdir(exist_ok=True)
    ev.RESULTS_DIR = results_dir
    ev.SCORES_DIR = scores_dir

    # 1) models + configs of this seed
    original_load_config = ev.load_config

    def load_config(mode, run_dir=None):
        return original_load_config(mode, run_dir or run_dirs[mode])
    ev.load_config = load_config

    # 2) baseline check against this seed's own results; never abort
    ev.REFERENCE_RESULTS.update({m: run_dirs[m] / 'data' / 'results_mean.json' for m in MODES})

    def validate_baseline(mode, calculated):
        with open(ev.REFERENCE_RESULTS[mode]) as fp:
            reference = json.load(fp)
        largest = max(abs(calculated[k] - reference[k]) for k in reference)
        if largest > ev.BASELINE_TOLERANCE:
            print(f"WARNING [{mode}, seed {seed}]: recalculated test metrics differ from "
                  f"results_mean.json by {largest:.8f}; using the recalculated ones")
        return reference, largest, largest > ev.BASELINE_TOLERANCE
    ev.validate_baseline = validate_baseline

    # 3) distinct run id so the static result file name is unique per seed
    os.environ['SLURM_JOB_ID'] = f"{os.environ.get('SLURM_JOB_ID', 'manual')}_{tag}"

    add_equal_weight_step(ev, tag)
    print(f"late fusion on tuned models, seed {seed}  ({'Microlens' if IS_MICRO else 'Beauty'})")
    for m, d in run_dirs.items():
        print(f"  {m:6} <- {d}")
    ev.main()


if __name__ == '__main__':
    main()