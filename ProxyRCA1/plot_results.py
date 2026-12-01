import json
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "graphs"

METHODS = {
    "ID only": ROOT / "runs/beauty1_id/proxyrca/data/results_mean.json",
    "Image only": ROOT / "runs/beauty1_image/proxyrca/data/results_mean.json",
    "Text only": ROOT / "runs/beauty1_text/proxyrca/data/results_mean.json",
    "Fusion": ROOT / "runs/beauty1_fusion/proxyrca/data/results_mean.json",
    "2-way gated fusion": ROOT / "runs/gated_ID/proxyrca/data/results_mean.json",
    "3-way gated fusion": ROOT / "runs/gated_threeway/proxyrca/data/results_mean.json",
}

COLORS = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#8a5a44"]
SEED_COLORS = ["#457b9d", "#e76f51", "#6a994e"]
SEED_MARKERS = ["o", "s", "^"]

SEED_METHODS = {
    "ID only": ("runs/beauty1_id/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Text only": ("runs/beauty1_text/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Image only": ("runs/beauty1_image/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Early fusion": ("runs/beauty1_fusion/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Gated ID": ("runs/gated_ID/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Gated threeway": ("runs/gated_threeway/proxyrca_final_s{seed}/data/results_mean.json", None),
    "Late fusion": (
        "late_fusion/results_final_s{seed}/beauty_late_fusion_results_*_final_s{seed}.json",
        "late_fusion_test_metrics",
    ),
    "Late gated ID": ("late_fusion/results_final_s{seed}/gated2_results.json", "test_metrics"),
    "Late gated threeway": ("late_fusion/results_final_s{seed}/gated3_results.json", "test_metrics"),
    "Late equal weights": ("late_fusion/results_final_s{seed}/equal3_results.json", "test_metrics"),
}


def load_results():
    results = {}
    for method, path in METHODS.items():
        if not path.is_file():
            print(f"Skipping missing result: {path}")
            continue
        with path.open() as file:
            results[method] = json.load(file)
    if not results:
        raise FileNotFoundError("No results_mean.json files were found.")
    return results


def metric_values(results, metric):
    ks = sorted(
        int(key.split("@")[1])
        for key in next(iter(results.values()))
        if key.startswith(f"{metric}@")
    )
    values = {
        method: [data[f"{metric}@{k}"] for k in ks]
        for method, data in results.items()
    }
    return ks, values


def plot_metric_curves(results, metric):
    ks, values = metric_values(results, metric)
    figure, axis = plt.subplots(figsize=(9, 5.5))

    for color, (method, method_values) in zip(COLORS, values.items()):
        axis.plot(ks, method_values, marker="o", linewidth=2.2, label=method, color=color)

    axis.set_title(f"{metric} across recommendation cutoffs")
    axis.set_xlabel("Top-K recommendations")
    axis.set_ylabel(metric)
    axis.set_xticks(ks)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{metric.lower()}_curves.png", dpi=300)
    plt.close(figure)


def plot_at_ten(results):
    metric_names = ["Recall", "NDCG"]
    methods = list(results)
    x = np.arange(len(methods))
    width = 0.36
    figure, axis = plt.subplots(figsize=(11, 5.5))

    for offset, metric, color in [(-width / 2, "Recall", "#264653"),
                                  (width / 2, "NDCG", "#e76f51")]:
        values = [results[method][f"{metric}@10"] for method in methods]
        axis.bar(x + offset, values, width, label=metric, color=color)

    axis.set_title("Method comparison at Top-10")
    axis.set_ylabel("Score")
    axis.set_xticks(x)
    axis.set_xticklabels(methods, rotation=20, ha="right")
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "method_comparison_at_10.png", dpi=300)
    plt.close(figure)


def plot_heatmap(results):
    methods = list(results)
    labels = ["Recall@10", "NDCG@10"]
    matrix = np.array([
        [results[method][label] for label in labels]
        for method in methods
    ])
    figure, axis = plt.subplots(figsize=(7.5, 5.5))
    image = axis.imshow(matrix, cmap="YlGnBu", aspect="auto")

    axis.set_title("Top-10 metric heatmap")
    axis.set_xticks(range(len(labels)), labels)
    axis.set_yticks(range(len(methods)), methods)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix[row, column]:.3f}",
                      ha="center", va="center", color="black")
    figure.colorbar(image, ax=axis, label="Score")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "top10_heatmap.png", dpi=300)
    plt.close(figure)


def find_metrics(obj, preferred_key=None):
    if preferred_key and isinstance(obj.get(preferred_key), dict):
        return obj[preferred_key]

    found = []

    def walk(value, path=""):
        if isinstance(value, dict):
            if any(key.startswith("NDCG@") for key in value):
                found.append((path, value))
            for key, child in value.items():
                walk(child, f"{path}/{key}")

    walk(obj)
    test_metrics = [metrics for path, metrics in found if "test" in path.lower()]
    if test_metrics:
        return test_metrics[0]
    return found[0][1] if len(found) == 1 else None


def load_seed_results():
    results = {}
    for method, (pattern, metrics_key) in SEED_METHODS.items():
        results[method] = {}
        for seed in range(1, 4):
            path_pattern = ROOT / pattern.format(seed=seed)
            matches = sorted(path_pattern.parent.glob(path_pattern.name))
            if not matches:
                continue
            with matches[0].open() as file:
                metrics = find_metrics(json.load(file), metrics_key)
            if metrics:
                results[method][seed] = metrics
        if not results[method]:
            del results[method]
    if not results:
        raise FileNotFoundError("No per-seed result files were found.")
    return results


def plot_seed_ndcg10(results):
    methods = list(results)
    figure, axis = plt.subplots(figsize=(13, 6.5))
    for x, method in enumerate(methods):
        values = [
            (seed, float(metrics["NDCG@10"]))
            for seed, metrics in sorted(results[method].items())
            if "NDCG@10" in metrics
        ]
        if not values:
            continue
        scores = [value for _, value in values]
        mean = statistics.mean(scores)
        std = statistics.stdev(scores) if len(scores) > 1 else 0.0
        axis.errorbar(x, mean, yerr=std, fmt="D", color="black", capsize=4,
                      markersize=5, linewidth=1.5, zorder=3)
        offsets = np.linspace(-0.15, 0.15, len(values))
        for offset, (seed, score) in zip(offsets, values):
            seed_index = seed - 1
            axis.scatter(x + offset, score, color=SEED_COLORS[seed_index],
                         marker=SEED_MARKERS[seed_index], s=48, zorder=4,
                         label=f"Seed {seed}" if x == 0 else None)

    axis.set_title("Test NDCG@10 by method (three seeds)")
    axis.set_ylabel("Test NDCG@10")
    axis.set_xticks(range(len(methods)), methods, rotation=25, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=4, loc="upper left")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "main_result_ndcg10.png", dpi=300)
    plt.close(figure)


def plot_seed_metric_curves(results, metric):
    figure, axis = plt.subplots(figsize=(10, 6))
    plotted = 0
    for color, (method, seed_results) in zip(COLORS + ["#6a4c93", "#1982c4", "#8ac926", "#ff595e"], results.items()):
        by_k = {}
        for seed, values in seed_results.items():
            seed_curve = {
                int(match.group(1)): float(value)
                for key, value in values.items()
                if (match := re.fullmatch(rf"{metric}@(\d+)", key))
                and 1 <= int(match.group(1)) <= 100
            }
            if seed_curve:
                for k, value in seed_curve.items():
                    by_k.setdefault(k, []).append(value)
        if not by_k:
            continue
        ks = sorted(by_k)
        means = [statistics.mean(by_k[k]) for k in ks]
        stds = [statistics.stdev(by_k[k]) if len(by_k[k]) > 1 else 0.0 for k in ks]
        axis.plot(ks, means, linewidth=1.8, label=method, color=color)
        axis.fill_between(ks, np.array(means) - stds, np.array(means) + stds,
                          color=color, alpha=0.12, linewidth=0)
        plotted += 1

    if not plotted:
        plt.close(figure)
        print(f"Skipping {metric} curves: no per-seed {metric}@1..100 metrics found")
        return
    axis.set_title(f"Test {metric}@k across recommendation cutoffs")
    axis.set_xlabel("k")
    axis.set_ylabel(metric)
    axis.set_xlim(1, 100)
    axis.set_ylim(bottom=0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"{metric.lower()}_curves_seeds.png", dpi=300)
    plt.close(figure)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    results = load_results()
    plot_metric_curves(results, "Recall")
    plot_metric_curves(results, "NDCG")
    plot_at_ten(results)
    plot_heatmap(results)
    seed_results = load_seed_results()
    plot_seed_ndcg10(seed_results)
    plot_seed_metric_curves(seed_results, "Recall")
    plot_seed_metric_curves(seed_results, "NDCG")
    print(f"Saved graphs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
