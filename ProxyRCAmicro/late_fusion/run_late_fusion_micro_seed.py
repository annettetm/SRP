"""
Microlens late fusion for ONE seed, with the equal-weight result added, without editing your evaluators.
Put this file in  ProxyRCAmicro/late_fusion/.  It replaces run_late_fusion_stream_seed.py.

  python -u -B late_fusion/run_late_fusion_micro_seed.py --seed 1                  # streaming evaluator (default)
  python -u -B late_fusion/run_late_fusion_micro_seed.py --seed 1 --mode matrix    # matrix evaluator

--mode stream  runs late_fusion/evaluate_micro_late_fusion_stream.py (what your run_late.sh runs; one test user
               at a time, so memory stays small). Equal weights are computed per user inside that loop.
--mode matrix  runs main() of late_fusion/evaluate_micro_late_fusion.py (test score matrices are kept in memory,
               as in that file). Equal weights are computed in chunks of 4096 users from the matrices it
               already holds, so no extra full-size array is created.

Both modes, all in memory (the evaluator files stay untouched):
  * models and configs come from runs/micro_<mode>/proxyrca_final_s<seed>
  * the baseline check compares with that seed's results_mean.json and only warns on a mismatch
  * outputs go to late_fusion/results_final_s<seed>/ and late_fusion/scores_final_s<seed>/, so the fixed-name files
    gated2_results.json / gated3_results.json are not overwritten and earlier results in late_fusion/results stay
  * equal-weight fusion: weights fixed at (1/3, 1/3, 1/3); the normalization (raw/zscore/minmax/rank) is chosen on
    validation like the other methods. Written to equal3_results.json ("test_metrics" holds the metrics).
If an evaluator already contains an equal-weight step, nothing is added. If the equal-weight hook cannot be
installed (a function it needs is missing), a warning is printed and the normal evaluation still runs.
"""
import os
import sys
import json
import gc
import argparse
import importlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODES = ("id", "image", "text")
W = (1 / 3, 1 / 3, 1 / 3)


def write_equal_result(results_dir, norm, val_metrics, test_metrics, extra=None):
    out = {
        'run_id': os.environ.get('SLURM_JOB_ID', 'manual'),
        'selection_rule': 'fixed equal weights; normalization chosen by validation NDCG@10',
        'normalization': norm,
        'weights': {'id': W[0], 'image': W[1], 'text': W[2]},
        'validation_metrics': val_metrics,
        'test_metrics': test_metrics,
    }
    if extra:
        out.update(extra)
    path = Path(results_dir) / 'equal3_results.json'
    tmp = path.with_suffix('.json.tmp')
    with open(tmp, 'w') as fp:
        json.dump(out, fp, indent=2)
    tmp.replace(path)
    print(f"EQUAL-WEIGHT LATE FUSION TEST: Recall@10={test_metrics['Recall@10']:.6f}, "
          f"NDCG@10={test_metrics['NDCG@10']:.6f}", flush=True)
    print(f"Equal-weight result file: {path}", flush=True)


def add_equal_weight_matrix(ev, results_dir):
    """Matrix evaluator: hook search_weights (validation), chunked_static_fusion (test scores in memory) and
    calculate_metrics (right after the static-fusion metrics)."""
    state = {}
    orig_search, orig_fuse_static, orig_calc = ev.search_weights, ev.chunked_static_fusion, ev.calculate_metrics

    def search_weights(valid_scores, valid_labels):
        best = orig_search(valid_scores, valid_labels)
        try:
            eq = None
            for norm in ev.NORMALIZATIONS:
                normalized = {m: ev.normalize_scores(valid_scores[m], norm) for m in MODES}
                metrics = orig_calc(ev.fuse_scores(normalized, W), valid_labels, [10])
                key = (metrics['NDCG@10'], metrics['Recall@10'])
                if eq is None or key > eq['key']:
                    eq = {'key': key, 'normalization': norm, 'metrics': metrics}
                del normalized
                gc.collect()
            state['best'] = eq
            print(f"EQUAL-WEIGHT FUSION LOCKED FROM VALIDATION: normalization={eq['normalization']}, "
                  f"weights(id,image,text)={W}, NDCG@10={eq['metrics']['NDCG@10']:.6f}", flush=True)
        except Exception as exc:
            print(f"WARNING: equal-weight validation step failed: {exc!r}", flush=True)
        return best

    def chunked_static_fusion(raw_scores, method, weights, chunk_size=2048):
        out = orig_fuse_static(raw_scores, method, weights, chunk_size)
        if 'best' in state:
            state['raw_test'] = raw_scores          # reference only, no copy
            state['pending'] = True
        return out

    def calculate_metrics(scores, labels, ks):
        result = orig_calc(scores, labels, ks)
        if state.get('pending') and list(ks) == list(ev.KS_TEST):
            state['pending'] = False                # this call carries the static-fusion test metrics
            try:
                raw, norm = state['raw_test'], state['best']['normalization']
                total, step, acc = labels.shape[0], 4096, {}
                for start in range(0, total, step):
                    end = min(start + step, total)
                    block = {m: ev.normalize_scores(raw[m][start:end], norm) for m in MODES}
                    part = orig_calc(ev.fuse_scores(block, W), labels[start:end], ks)
                    for k, v in part.items():
                        acc[k] = acc.get(k, 0.0) + v * (end - start)
                    del block
                    gc.collect()
                write_equal_result(results_dir, norm, state['best']['metrics'], {k: v / total for k, v in acc.items()})
            except Exception as exc:
                print(f"WARNING: equal-weight test step failed: {exc!r}", flush=True)
        return result

    ev.search_weights = search_weights
    ev.chunked_static_fusion = chunked_static_fusion
    ev.calculate_metrics = calculate_metrics


def add_equal_weight_stream(ev, st):
    """Streaming evaluator: per user the loop calls positions(single x3) -> static fusion -> positions(static) ->
    apply_three_way_score_gate(raw) -> positions(gated3, truth) -> ... We grab `raw` in the gate call and use the
    next positions call (which carries `truth`) to compute the equal-weight position of the positive."""
    state = {'raw': None, 'eq_positions': [], 'best': None, 'failed': False}
    orig_search, orig_positions, orig_gate3 = st.search_weights, st.positions_of_truth_1d, st.apply_three_way_score_gate

    def search_weights(valid_scores, valid_labels):
        best = orig_search(valid_scores, valid_labels)
        try:
            eq = None
            for norm in ev.NORMALIZATIONS:
                normalized = {m: ev.normalize_scores(valid_scores[m], norm) for m in MODES}
                metrics = ev.calculate_metrics(ev.fuse_scores(normalized, W), valid_labels, [10])
                key = (metrics['NDCG@10'], metrics['Recall@10'])
                if eq is None or key > eq['key']:
                    eq = {'key': key, 'normalization': norm, 'metrics': metrics}
                del normalized
            state['best'] = eq
            print(f"EQUAL-WEIGHT FUSION LOCKED FROM VALIDATION: normalization={eq['normalization']}, "
                  f"weights(id,image,text)={W}, NDCG@10={eq['metrics']['NDCG@10']:.6f}", flush=True)
        except Exception as exc:
            state['failed'] = True
            print(f"WARNING: equal-weight validation step failed: {exc!r}", flush=True)
        return best

    def apply_three_way_score_gate(gate, raw, normalize_fn, normalization):
        if state['best'] is not None and not state['failed']:
            state['raw'] = raw
        return orig_gate3(gate, raw, normalize_fn, normalization)

    def positions_of_truth_1d(scores, truth):
        pos = orig_positions(scores, truth)
        if state['raw'] is not None:
            raw, state['raw'] = state['raw'], None
            try:
                norm = state['best']['normalization']
                normalized = {m: st.normalize_scores(raw[m], norm) for m in MODES}
                state['eq_positions'].append(orig_positions(st.fuse_scores(normalized, W)[0], truth))
            except Exception as exc:
                state['failed'] = True
                print(f"WARNING: equal-weight test step failed: {exc!r}", flush=True)
        return pos

    st.search_weights = search_weights
    st.apply_three_way_score_gate = apply_three_way_score_gate
    st.positions_of_truth_1d = positions_of_truth_1d
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--mode', choices=['stream', 'matrix'], default='stream')
    args = p.parse_args()
    seed, mode = args.seed, args.mode
    tag = f"final_s{seed}"

    run_dirs = {m: PROJECT_ROOT / 'runs' / f'micro_{m}' / f'proxyrca_{tag}' for m in MODES}
    for m, d in run_dirs.items():
        for need in ('config-lock.json', 'pths/model.pth', 'data/results_mean.json'):
            if not (d / need).is_file():
                raise SystemExit(f"missing {d / need}: has the {m} final run for seed {seed} finished?")

    ev = importlib.import_module('late_fusion.evaluate_micro_late_fusion')
    st = importlib.import_module('late_fusion.evaluate_micro_late_fusion_stream') if mode == 'stream' else None

    results_dir = PROJECT_ROOT / 'late_fusion' / f'results_{tag}'
    scores_dir = PROJECT_ROOT / 'late_fusion' / f'scores_{tag}'
    results_dir.mkdir(exist_ok=True)
    scores_dir.mkdir(exist_ok=True)
    for mod in (ev, st):
        if mod is not None:
            mod.RESULTS_DIR = results_dir
            mod.SCORES_DIR = scores_dir

    original_load_config = ev.load_config

    def load_config(mode_name, run_dir=None):
        return original_load_config(mode_name, run_dir or run_dirs[mode_name])
    ev.load_config = load_config
    if st is not None:
        st.load_config = load_config

    ev.REFERENCE_RESULTS.update({m: run_dirs[m] / 'data' / 'results_mean.json' for m in MODES})

    def validate_baseline(mode_name, calculated):
        with open(ev.REFERENCE_RESULTS[mode_name]) as fp:
            reference = json.load(fp)
        largest = max(abs(calculated[k] - reference[k]) for k in reference)
        if largest > ev.BASELINE_TOLERANCE:
            print(f"WARNING [{mode_name}, seed {seed}]: recalculated test metrics differ from "
                  f"results_mean.json by {largest:.8f}; using the recalculated ones", flush=True)
        return reference, largest, largest > ev.BASELINE_TOLERANCE
    ev.validate_baseline = validate_baseline
    if st is not None:
        st.validate_baseline = validate_baseline

    os.environ['SLURM_JOB_ID'] = f"{os.environ.get('SLURM_JOB_ID', 'manual')}_{tag}"

    stream_state = None
    target_src = Path((st or ev).__file__).read_text()
    if 'equal3' in target_src:
        print("evaluator already has an equal-weight step; not adding another", flush=True)
    else:
        try:
            if mode == 'matrix':
                add_equal_weight_matrix(ev, results_dir)
            else:
                stream_state = add_equal_weight_stream(ev, st)
        except AttributeError as exc:
            print(f"WARNING: equal-weight hook not installed ({exc!r}); the normal evaluation still runs", flush=True)

    print(f"Microlens late fusion on tuned models, seed {seed}, mode={mode}", flush=True)
    for m, d in run_dirs.items():
        print(f"  {m:6} <- {d}", flush=True)
    (st or ev).main()

    if stream_state is not None:
        if stream_state['best'] is not None and not stream_state['failed'] and stream_state['eq_positions']:
            positions = np.array(stream_state['eq_positions'])
            eq_metrics = st.metrics_from_positions(positions, st.KS_TEST)
            write_equal_result(results_dir, stream_state['best']['normalization'], stream_state['best']['metrics'],
                               eq_metrics, {'num_test_users': int(len(positions))})
        else:
            print("WARNING: equal-weight result was not written (see warnings above)", flush=True)


if __name__ == '__main__':
    main()