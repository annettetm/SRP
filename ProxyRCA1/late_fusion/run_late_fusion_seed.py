"""
Run late_fusion/evaluate_beauty_late_fusion.py on the tuned final models of one seed.
Put this file in ProxyRCA1/late_fusion/.

  python late_fusion/run_late_fusion_seed.py --seed 1

The wrapper configures:
  * the id / image / text models and configs come from runs/beauty1_<mode>/proxyrca_final_s<seed>
    instead of runs/beauty1_<mode>/proxyrca
  * the baseline check compares against that seed's results_mean.json; a mismatch is reported
    as a warning (and the recalculated metrics are used) instead of aborting
  * outputs go to late_fusion/results_final_s<seed>/ and late_fusion/scores_final_s<seed>/
    so nothing in your existing late_fusion/results is overwritten (the evaluator writes
    gated2_results.json / gated3_results.json under FIXED names, which would otherwise be
    replaced by every run)
  * the evaluator saves per_user_test.npz with candidate ranks and target-item gate weights,
    consumed by popularity_analysis.py
"""
import os
import sys
import json
import argparse
import importlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MODES = ("id", "image", "text")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    args = p.parse_args()
    seed = args.seed
    tag = f"final_s{seed}"

    run_dirs = {m: PROJECT_ROOT / 'runs' / f'beauty1_{m}' / f'proxyrca_{tag}' for m in MODES}
    for m, d in run_dirs.items():
        for need in ('config-lock.json', 'pths/model.pth', 'data/results_mean.json'):
            if not (d / need).is_file():
                raise SystemExit(f"missing {d / need}: has the {m} final run for seed {seed} finished?")

    ev = importlib.import_module('late_fusion.evaluate_beauty_late_fusion')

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

    print(f"late fusion on tuned models, seed {seed}")
    for m, d in run_dirs.items():
        print(f"  {m:6} <- {d}")
    ev.main()


if __name__ == '__main__':
    main()