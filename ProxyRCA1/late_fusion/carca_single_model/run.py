import argparse
import json
import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from late_fusion.carca_single_model.solver import (  # noqa: E402
    CarcaSingleModelLateFusionSolver,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate one CARCA model with late score fusion."
    )
    parser.add_argument(
        "--template-config",
        required=True,
        help="Existing fusion run config-lock.json to reuse training settings.",
    )
    parser.add_argument(
        "--fusion",
        choices=("simple", "gated", "gated2"),
        default="simple",
        help=(
            "Simple validation-tuned fusion, three-way gating, or ID-vs-content "
            "gating."
        ),
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output directory; defaults to a separate directory per fusion mode.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    template_path = Path(args.template_config).resolve()
    with template_path.open("r") as file:
        config = json.load(file)

    if args.run_dir is None:
        run_dir = Path(f"runs/{args.fusion}_late_fusion/beauty1")
    else:
        run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = PROJECT_ROOT / run_dir

    config["name"] = f"{args.fusion}_late_fusion"
    config["dataset"] = "beauty1_id"
    config["run_dir"] = str(run_dir)
    config["envs"]["RUN_ROOT"] = str(PROJECT_ROOT / "runs")
    config["envs"]["DATA_ROOT"] = str(PROJECT_ROOT / "data")
    config["envs"]["RAW_ROOT"] = str(PROJECT_ROOT / "raw")
    config["envs"]["GPU_COUNT"] = torch.cuda.device_count()
    config["model"]["id_emb_dim"] = config["model"].get("id_emb_dim", 64)
    config["model"]["fusion_mode"] = args.fusion

    os.makedirs(run_dir, exist_ok=True)
    with (run_dir / "config-lock.json").open("w") as file:
        json.dump(config, file, indent=2)

    solver = CarcaSingleModelLateFusionSolver(config)
    solver.solve()


if __name__ == "__main__":
    main()
