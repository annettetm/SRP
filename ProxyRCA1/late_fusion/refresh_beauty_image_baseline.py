import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from late_fusion.evaluate_beauty_late_fusion import (  # noqa: E402
    calculate_metrics,
    collect_scores,
)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to refresh the image baseline")

    reference_path = (
        PROJECT_ROOT
        / "runs/beauty1_image/proxyrca/data/results_mean.json"
    )
    with reference_path.open() as file:
        old_reference = json.load(file)

    device = torch.device("cuda")
    scores, metadata = collect_scores("image", "test", device)
    metrics = calculate_metrics(
        scores,
        metadata["labels"],
        [1, 5, 10, 20, 50, 100],
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup_path = reference_path.with_name(
        f"{reference_path.name}.backup-{timestamp}"
    )
    temporary_path = reference_path.with_name(
        f"{reference_path.name}.tmp-{timestamp}"
    )
    shutil.copy2(reference_path, backup_path)

    with temporary_path.open("x") as file:
        json.dump(metrics, file, indent=2)
        file.write("\n")
    temporary_path.replace(reference_path)

    print(f"Checkpoint: {PROJECT_ROOT / 'runs/beauty1_image/proxyrca/pths/model.pth'}")
    print(f"Previous reference backup: {backup_path}")
    print(f"Updated reference: {reference_path}")
    for metric, value in metrics.items():
        previous = old_reference.get(metric)
        if previous is None:
            print(f"{metric}: recalculated={value:.8f}, no previous value")
        else:
            print(
                f"{metric}: recalculated={value:.8f}, "
                f"previous={previous:.8f}, "
                f"difference={abs(value - previous):.8f}"
            )


if __name__ == "__main__":
    main()
