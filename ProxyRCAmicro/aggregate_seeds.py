"""
Average the final seeds of every CARCA variant (and, for Beauty, the late-fusion rows).

usage (inside the project folder, read-only, no GPU needed):
  cd /home/mathew/SRP/ProxyRCA1     && python aggregate_seeds.py beauty
  cd /home/mathew/SRP/ProxyRCAmicro && python aggregate_seeds.py micro
  optional:  --metrics NDCG@10,Recall@10,NDCG@20,Recall@20

Reads
  runs/<base>/proxyrca/data/results_mean.json              (your UNTUNED run)
  runs/<base>/proxyrca_final_s*/data/results_mean.json     (tuned final seeds)
  late_fusion/results_final_s*/...                         (Beauty late-fusion rows, see run_late_fusion_seed.py)
Writes seed_averages_<project>.csv and prints a table.
A seed whose results file is missing is skipped and counted in the "n" column.
"""
import re
import sys
import csv
import json
import glob
import argparse
import statistics
from pathlib import Path

VARIANTS = {
    'beauty': [("Id Only", "beauty1_id"), ("Text Only", "beauty1_text"),
               ("Image Only", "beauty1_image"), ("Early fusion", "beauty1_fusion"),
               ("Gated id", "gated_ID"), ("Gated threeway", "gated_threeway")],
    'micro': [("Id Only", "micro_id"), ("Text Only", "micro_text"),
              ("Image Only", "micro_image"), ("Early fusion", "micro_fusion"),
              ("Gated id", "gated_ID"), ("Gated threeway", "gated_threeway")],
}

# (row label, file pattern inside late_fusion/results_final_s<k>/, key holding the metric dict)
def late_rows(project):
    static = "beauty_late_fusion_results_*.json" if project == 'beauty' else "micro_late_fusion_results_*.json"
    return [
        ("Late fusion", static, "late_fusion_test_metrics"),
        ("Late Gated ID", "gated2_results.json", "test_metrics"),
        ("Late Gated Threeway", "gated3_results.json", "test_metrics"),
        # equal-weight fusion (only if your evaluator writes it); key=None -> auto-detect
        ("Late fusion (equal weights)", "equal3_results.json", None),
    ]


def load(path):
    try:
        with open(path) as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def find_metrics(obj, path=""):
    """Find the test-metrics dict (has NDCG@10 and Recall@10) inside a result file of unknown layout.
    Prefers a location whose path mentions 'test'."""
    found = []

    def walk(o, p):
        if isinstance(o, dict):
            if 'NDCG@10' in o and 'Recall@10' in o:
                found.append((p, o))
            for k, v in o.items():
                walk(v, f"{p}/{k}")
    walk(obj, path)
    for p, o in found:
        if 'test' in p.lower():
            return o
    return found[0][1] if len(found) == 1 else None


def seed_of(path):
    m = re.search(r'_s(\d+)(?:/|$)', str(path))
    return int(m.group(1)) if m else -1


def summarize(values):
    if not values:
        return None, None
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main():
    p = argparse.ArgumentParser()
    p.add_argument('project', choices=['beauty', 'micro'])
    p.add_argument('--metrics', default='NDCG@10,Recall@10')
    args = p.parse_args()
    metrics = args.metrics.split(',')
    root = Path.cwd()

    rows = []  # (label, untuned_dict_or_None, [per-seed metric dicts])
    for label, base in VARIANTS[args.project]:
        untuned = load(root / 'runs' / base / 'proxyrca' / 'data' / 'results_mean.json')
        files = sorted(glob.glob(str(root / 'runs' / base / 'proxyrca_final_s*' / 'data' / 'results_mean.json')),
                       key=seed_of)
        seeds = [d for d in (load(f) for f in files) if d]
        rows.append((label, untuned, seeds))

    if True:
        for label, pattern, key in late_rows(args.project):
            files = glob.glob(str(root / 'late_fusion' / 'results_final_s*' / pattern))
            newest = {}                                    # one file per seed: the most recently written
            for f in files:
                sd = seed_of(f)
                if sd not in newest or Path(f).stat().st_mtime > Path(newest[sd]).stat().st_mtime:
                    newest[sd] = f
            seeds = []
            for sd in sorted(newest):
                d = load(newest[sd])
                if not d:
                    continue
                if key is None:
                    m = find_metrics(d)
                    if m:
                        seeds.append(m)
                elif key in d:
                    seeds.append(d[key])
            rows.append((label, None, seeds))

    # ------- print + csv
    header = ['row', 'n_seeds']
    for m in metrics:
        header += [f'{m} untuned', f'{m} mean', f'{m} std']
    out_rows = []
    for label, untuned, seeds in rows:
        r = [label, len(seeds)]
        for m in metrics:
            vals = [s[m] for s in seeds if m in s]
            mean, std = summarize(vals)
            r += [untuned.get(m) if untuned else None, mean, std]
        out_rows.append(r)

    csv_path = root / f'seed_averages_{args.project}.csv'
    with open(csv_path, 'w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(out_rows)

    def fmt(x):
        return '   -    ' if x is None else f'{x:.5f}'
    print(f"{'row':22}{'n':>3}  " + '  '.join(f'{m + " untuned":>18}{m + " mean":>16}{"std":>9}' for m in metrics))
    for r in out_rows:
        cells = []
        for i, _ in enumerate(metrics):
            u, mean, std = r[2 + 3 * i: 5 + 3 * i]
            cells.append(f'{fmt(u):>18}{fmt(mean):>16}{fmt(std):>9}')
        print(f'{r[0]:22}{r[1]:>3}  ' + '  '.join(cells))
    print(f'\nwrote {csv_path}')
    missing = [r[0] for r in out_rows if r[1] == 0]
    if missing:
        print('rows with NO finished seeds yet:', ', '.join(missing))


if __name__ == '__main__':
    main()