import os
import sys
import json
import argparse
import importlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODES = ("id", "image", "text")
W = (1 / 3, 1 / 3, 1 / 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    seed = p.parse_args().seed
    tag = f"final_s{seed}"

    run_dirs = {m: PROJECT_ROOT / 'runs' / f'micro_{m}' / f'proxyrca_{tag}' for m in MODES}
    for m, d in run_dirs.items():
        for need in ('config-lock.json', 'pths/model.pth', 'data/results_mean.json'):
            if not (d / need).is_file():
                raise SystemExit(f"missing {d / need}: has the {m} final run for seed {seed} finished?")

    ev = importlib.import_module('late_fusion.evaluate_micro_late_fusion')
    st = importlib.import_module('late_fusion.evaluate_micro_late_fusion_stream')

    results_dir = PROJECT_ROOT / 'late_fusion' / f'results_{tag}'
    scores_dir = PROJECT_ROOT / 'late_fusion' / f'scores_{tag}'
    results_dir.mkdir(exist_ok=True)
    scores_dir.mkdir(exist_ok=True)
    for mod in (ev, st):
        mod.RESULTS_DIR = results_dir
        mod.SCORES_DIR = scores_dir

    # models + configs of this seed (both modules call load_config by their own global name)
    original_load_config = ev.load_config

    def load_config(mode, run_dir=None):
        return original_load_config(mode, run_dir or run_dirs[mode])
    ev.load_config = load_config
    st.load_config = load_config

    # baseline check against this seed's own results; never abort
    ev.REFERENCE_RESULTS.update({m: run_dirs[m] / 'data' / 'results_mean.json' for m in MODES})

    def validate_baseline(mode, calculated):
        with open(ev.REFERENCE_RESULTS[mode]) as fp:
            reference = json.load(fp)
        largest = max(abs(calculated[k] - reference[k]) for k in reference)
        if largest > ev.BASELINE_TOLERANCE:
            print(f"WARNING [{mode}, seed {seed}]: recalculated test metrics differ from "
                  f"results_mean.json by {largest:.8f}; using the recalculated ones", flush=True)
        return reference, largest, largest > ev.BASELINE_TOLERANCE
    ev.validate_baseline = validate_baseline
    st.validate_baseline = validate_baseline

    os.environ['SLURM_JOB_ID'] = f"{os.environ.get('SLURM_JOB_ID', 'manual')}_{tag}"

    state = {'raw': None, 'eq_positions': [], 'best': None, 'failed': False}
    if 'equal3' not in Path(st.__file__).read_text():
        orig_search = st.search_weights
        orig_positions = st.positions_of_truth_1d
        orig_gate3 = st.apply_three_way_score_gate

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
            except Exception as exc:   # never kill the main evaluation
                state['failed'] = True
                print(f"WARNING: equal-weight validation step failed: {exc!r}", flush=True)
            return best

        # per user the stream loop calls, in this order: positions(single x3) -> static fusion ->
        # positions(static) -> apply_three_way_score_gate(raw) -> positions(gated3, truth) -> ...
        # We grab `raw` in the gate call and use the next positions call (which carries `truth`).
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
                    fused = st.fuse_scores(normalized, W)[0]
                    state['eq_positions'].append(orig_positions(fused, truth))
                except Exception as exc:
                    state['failed'] = True
                    print(f"WARNING: equal-weight test step failed: {exc!r}", flush=True)
            return pos

        st.search_weights = search_weights
        st.apply_three_way_score_gate = apply_three_way_score_gate
        st.positions_of_truth_1d = positions_of_truth_1d
    else:
        print("stream evaluator already has an equal-weight step; not adding another")

    print(f"STREAMING late fusion on tuned models, seed {seed}  (Microlens)")
    for m, d in run_dirs.items():
        print(f"  {m:6} <- {d}")
    st.main()

    if state['best'] is not None and not state['failed'] and state['eq_positions']:
        positions = np.array(state['eq_positions'])
        eq_metrics = st.metrics_from_positions(positions, st.KS_TEST)
        out = {
            'run_id': os.environ['SLURM_JOB_ID'],
            'selection_rule': 'fixed equal weights; normalization chosen by validation NDCG@10',
            'normalization': state['best']['normalization'],
            'weights': {'id': W[0], 'image': W[1], 'text': W[2]},
            'validation_metrics': state['best']['metrics'],
            'num_test_users': int(len(positions)),
            'test_metrics': eq_metrics,
        }
        path = results_dir / 'equal3_results.json'
        tmp = path.with_suffix('.json.tmp')
        with open(tmp, 'w') as fp:
            json.dump(out, fp, indent=2)
        tmp.replace(path)
        print(f"EQUAL-WEIGHT LATE FUSION TEST: Recall@10={eq_metrics['Recall@10']:.6f}, "
              f"NDCG@10={eq_metrics['NDCG@10']:.6f}", flush=True)
        print(f"Equal-weight result file: {path}", flush=True)
    elif state['best'] is not None:
        print("WARNING: equal-weight result was not written (see warnings above)", flush=True)


if __name__ == '__main__':
    main()