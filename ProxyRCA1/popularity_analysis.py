"""
Popularity analysis for Beauty: which modality, and which late fusion method, works best when the
held-out test item is unpopular, mid-popularity or popular?

Run in ProxyRCA1 AFTER late fusion was re-run with the updated run_late_fusion_seed.py (it saves
late_fusion/results_final_s<k>/per_user_test.npz):

  python popularity_analysis.py                    # Recall@50, buckets = terciles of test-item popularity
  python popularity_analysis.py --k 100 --boot 2000

Definitions
  popularity of an item = number of TRAINING interactions with that item (data/beauty1_id/uindex2urows_train.pkl)
  bucket of a test user = tercile of the popularity of that user's held-out positive item, computed over all test users
                          (unpopular / mid / popular). Items with ties at a tercile edge stay together, so the
                          buckets are only approximately equal in size; sizes and ranges are printed.
  rank = 0-based rank of the positive among all candidates (the whole catalogue minus seen items)

Why more than Recall@k?  Beauty has ~1,470 test users, so a bucket has ~490 users and Recall@10 (~0.025) gives only
~12 hits per bucket per method. Hit counts are printed. Median rank uses every user and is far less noisy, and
Recall@50/@100 have more hits; prefer those on Beauty.

Uncertainty: bootstrap over test USERS (same resampled users for every method and seed, within each bucket);
the shaded dots are the three seeds. This captures user-sampling noise, not variation in model training.

Outputs in ./graphs/popularity/ : popularity_<metric><k>_by_bucket.png, popularity_median_rank.png,
popularity_best_modality_share.png, popularity_gate_weights.png, popularity_summary_<metric><k>.csv
"""
import csv
import pickle
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path.cwd()
BUCKETS = ["Unpopular", "Mid", "Popular"]
METHODS = [("id", "ID only"), ("image", "Image only"), ("text", "Text only"),
           ("static", "Late fusion (tuned static)"), ("equal", "Late equal weights"),
           ("gated2", "Late 2-way gate"), ("gated3", "Late 3-way gate")]
SINGLES = ["id", "image", "text"]
FUSIONS = ["static", "equal", "gated2", "gated3"]
COLORS = {"id": "#2e9e5b", "image": "#e88a2d", "text": "#d1479b", "static": "#264653",
          "equal": "#8d99ae", "gated2": "#457b9d", "gated3": "#9b2226"}
MARKERS = {"id": "o", "image": "s", "text": "^", "static": "D", "equal": "v", "gated2": "P", "gated3": "X"}
NAME = dict(METHODS)


def load_seeds(seeds):
    data = {}
    for s in seeds:
        p = ROOT / "late_fusion" / f"results_final_s{s}" / "per_user_test.npz"
        if p.is_file():
            data[s] = dict(np.load(p))
        else:
            print(f"missing {p}")
    if not data:
        raise SystemExit("no per_user_test.npz found; re-run late fusion with the updated wrapper first")
    first = next(iter(data.values()))
    for s, d in data.items():
        if not (np.array_equal(d["users"], first["users"]) and np.array_equal(d["target_item"], first["target_item"])):
            raise SystemExit(f"seed {s}: users / target items differ from the first seed; cannot pair seeds")
    return data


def item_popularity(num_items_hint):
    p = ROOT / "data" / "beauty1_id" / "uindex2urows_train.pkl"
    with p.open("rb") as fp:
        urows = pickle.load(fp)
    counts = np.zeros(num_items_hint + 1, dtype=np.int64)
    for rows in urows.values():
        for row in rows:
            counts[int(row[0])] += 1
    return counts


def make_buckets(pop):
    q1, q2 = np.quantile(pop, [1 / 3, 2 / 3])
    b = np.where(pop <= q1, 0, np.where(pop <= q2, 1, 2))
    if min(np.bincount(b, minlength=3)) == 0:      # heavy ties: fall back to an order-based split
        print("WARNING: popularity ties collapse a bucket; using an order-based tercile split")
        order = np.argsort(pop, kind="stable")
        b = np.empty(len(pop), dtype=int)
        for i, chunk in enumerate(np.array_split(order, 3)):
            b[chunk] = i
    return b


def per_user_values(rank, k, kind):
    if kind == "recall":
        return (rank < k).astype(np.float64)
    if kind == "ndcg":
        return np.where(rank < k, 1.0 / np.log2(rank + 2.0), 0.0)
    raise ValueError(kind)


def bootstrap_mean(values_by_seed, idx):
    """values_by_seed: (S, n). idx: (B, n) resample -> (B,) mean over seeds of the resampled mean."""
    return np.mean([v[idx].mean(axis=1) for v in values_by_seed], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--k", type=int, default=50, help="cutoff for the Recall/NDCG figure")
    ap.add_argument("--share_k", type=int, default=100, help="cutoff for the best-modality share figure")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--metric", choices=["recall", "ndcg"], default="recall")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",")]
    out_dir = ROOT / "graphs" / "popularity"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    data = load_seeds(seeds)
    seeds = sorted(data)
    first = data[seeds[0]]
    counts = item_popularity(int(first["target_item"].max()) + 1)
    pop = counts[first["target_item"]]
    bucket = make_buckets(pop)
    methods = [m for m, _ in METHODS if all(f"rank_{m}" in data[s] for s in seeds)]

    print(f"\nTest users: {len(pop)}   seeds: {seeds}   methods: {methods}")
    print("Buckets (popularity = training interactions of the held-out item):")
    info = {}
    for b, name in enumerate(BUCKETS):
        sel = bucket == b
        info[b] = (int(sel.sum()), int(pop[sel].min()), int(np.median(pop[sel])), int(pop[sel].max()))
        print(f"  {name:10} users={info[b][0]:5}  popularity min/median/max = {info[b][1]}/{info[b][2]}/{info[b][3]}")

    # ------------------------------------------------------------------ per bucket / method statistics
    rows, stat = [], {}
    boot_idx = {}
    for b in range(3):
        n = int((bucket == b).sum())
        boot_idx[b] = rng.integers(0, n, size=(args.boot, n))
    for b, bname in enumerate(BUCKETS):
        sel = bucket == b
        for m in methods:
            ranks = np.stack([data[s][f"rank_{m}"][sel] for s in seeds])          # (S, n)
            vals = np.stack([per_user_values(r, args.k, args.metric) for r in ranks])
            per_seed = vals.mean(axis=1)
            boots = bootstrap_mean(vals, boot_idx[b])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            med_seed = np.median(ranks, axis=1)
            med_boot = np.mean([np.median(r[boot_idx[b]], axis=1) for r in ranks], axis=0)
            mlo, mhi = np.percentile(med_boot, [2.5, 97.5])
            hits = (ranks < args.k).sum(axis=1).mean()
            stat[(b, m)] = dict(mean=per_seed.mean(), lo=lo, hi=hi, seeds=per_seed, med=med_seed.mean(),
                                mlo=mlo, mhi=mhi, med_seeds=med_seed, hits=hits)
            rows.append([bname, info[b][0], m, f"{args.metric}@{args.k}", f"{per_seed.mean():.5f}", f"{lo:.5f}",
                         f"{hi:.5f}", " ".join(f"{x:.5f}" for x in per_seed), f"{hits:.1f}",
                         f"{med_seed.mean():.1f}", f"{mlo:.1f}", f"{mhi:.1f}"])
    with (out_dir / f"popularity_summary_{args.metric}{args.k}.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["bucket", "n_users", "method", "metric", "mean_over_seeds", "ci95_low", "ci95_high",
                    "per_seed", "hits_per_seed", "median_rank_mean_over_seeds", "median_rank_ci_low", "median_rank_ci_high"])
        w.writerows(rows)

    metric_label = f"{'Recall' if args.metric == 'recall' else 'NDCG'}@{args.k}"
    print(f"\n{metric_label} (mean over seeds) and mean hits per seed:")
    print(f"{'':28}" + "".join(f"{b:>22}" for b in BUCKETS))
    for m in methods:
        print(f"{NAME[m]:28}" + "".join(
            f"{stat[(b, m)]['mean']:>14.4f} ({stat[(b, m)]['hits']:5.1f} hits)" for b in range(3)))
    print("\nMedian rank of the positive (lower is better):")
    for m in methods:
        print(f"{NAME[m]:28}" + "".join(f"{stat[(b, m)]['med']:>22.0f}" for b in range(3)))

    xs = np.arange(3)
    xlabels = [f"{BUCKETS[b]}\n(n={info[b][0]})" for b in range(3)]

    def two_panel(ylabel, key_mean, key_lo, key_hi, key_seeds, fname, title, invert=False):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, group, gtitle in ((axes[0], [m for m in SINGLES if m in methods], "Single modalities"),
                                  (axes[1], [m for m in FUSIONS if m in methods], "Late fusion methods")):
            for j, m in enumerate(group):
                off = (j - (len(group) - 1) / 2) * 0.07
                y = np.array([stat[(b, m)][key_mean] for b in range(3)])
                lo = np.array([stat[(b, m)][key_lo] for b in range(3)])
                hi = np.array([stat[(b, m)][key_hi] for b in range(3)])
                ax.errorbar(xs + off, y, yerr=[y - lo, hi - y], marker=MARKERS[m], color=COLORS[m], capsize=3,
                            linewidth=1.8, markersize=6, label=NAME[m], zorder=3)
                for b in range(3):
                    ax.scatter(np.full(len(seeds), xs[b] + off), stat[(b, m)][key_seeds], s=9,
                               color=COLORS[m], alpha=0.35, zorder=2)
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels)
            ax.set_title(gtitle)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel(ylabel)
        if invert:
            axes[0].invert_yaxis()
        fig.suptitle(title, y=1.0)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)

    two_panel(metric_label, "mean", "lo", "hi", "seeds", f"popularity_{args.metric}{args.k}_by_bucket.png",
              f"Test {metric_label} by popularity of the held-out item (mean of {len(seeds)} seeds, 95% bootstrap CI over users)")
    two_panel("Median rank of the positive (lower is better)", "med", "mlo", "mhi", "med_seeds",
              "popularity_median_rank.png",
              "Median rank of the held-out item by its popularity (uses every user; lower is better)", invert=True)

    # ------------------------------------------------------------------ which single modality ranks the item best
    if all(m in methods for m in SINGLES):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        bottoms = np.zeros(3)
        shares = np.zeros((3, 3))
        used = np.zeros(3, dtype=int)
        for b in range(3):
            sel = bucket == b
            per_seed = []
            for s in seeds:
                r = np.stack([data[s][f"rank_{m}"][sel] for m in SINGLES])          # (3, n)
                ok = r.min(axis=0) < args.share_k
                best = r[:, ok].min(axis=0)
                win = (r[:, ok] == best).astype(float)
                win /= win.sum(axis=0, keepdims=True)                                # ties are split
                per_seed.append(win.mean(axis=1))
                used[b] = int(ok.sum())
            shares[b] = np.mean(per_seed, axis=0)
        for j, m in enumerate(SINGLES):
            ax.bar(xs, shares[:, j], bottom=bottoms, color=COLORS[m], label=NAME[m], edgecolor="white")
            for b in range(3):
                if shares[b, j] > 0.05:
                    ax.text(b, bottoms[b] + shares[b, j] / 2, f"{shares[b, j]:.2f}", ha="center", va="center", fontsize=8)
            bottoms += shares[:, j]
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{BUCKETS[b]}\n(n={info[b][0]}, {used[b]} with a top-{args.share_k} hit)" for b in range(3)],
                           fontsize=8)
        ax.set_ylabel("Share of users where this modality ranks the item best")
        ax.set_title(f"Which single modality ranks the item best? (users with a top-{args.share_k} hit)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
        fig.tight_layout()
        fig.savefig(out_dir / "popularity_best_modality_share.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------ gate weights at the positive item
    gated = [g for g in ("gated2", "gated3") if all(f"weights_{g}" in data[s] for s in seeds)]
    if gated:
        fig, axes = plt.subplots(1, len(gated), figsize=(5.8 * len(gated), 4.4), squeeze=False, sharey=True)
        for ax, g in zip(axes[0], gated):
            mean_w = np.zeros((3, 3))
            for b in range(3):
                sel = bucket == b
                mean_w[b] = np.mean([data[s][f"weights_{g}"][sel].mean(axis=0) for s in seeds], axis=0)
            bottoms = np.zeros(3)
            for j, (mod, label) in enumerate(zip(SINGLES, ("ID", "Image", "Text"))):
                ax.bar(xs, mean_w[:, j], bottom=bottoms, color=COLORS[mod], label=label, edgecolor="white")
                for b in range(3):
                    ax.text(b, bottoms[b] + mean_w[b, j] / 2, f"{mean_w[b, j]:.2f}", ha="center", va="center", fontsize=8)
                bottoms += mean_w[:, j]
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels)
            ax.set_title(NAME[g])
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel("Mean gate weight at the positive item")
        axes[0][-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.suptitle("Modality weights the gates assign to the held-out item, by its popularity", y=1.0)
        fig.tight_layout()
        fig.savefig(out_dir / "popularity_gate_weights.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"\nSaved figures and popularity_summary.csv in {out_dir}")


if __name__ == "__main__":
    main()