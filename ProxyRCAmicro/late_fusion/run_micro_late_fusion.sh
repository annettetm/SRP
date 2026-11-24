#!/bin/bash
#SBATCH --job-name=LATE_MICRO
#SBATCH --output=late_fusion/results/LATE_MICRO_%j.out
#SBATCH --error=late_fusion/results/LATE_MICRO_%j.err
#SBATCH --partition=STUD
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000


set -euo pipefail

cd /home/mathew/SRP/ProxyRCAmicro
source /home/mathew/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

export PYTHONDONTWRITEBYTECODE=1

srun python -B -c 'import ast, pathlib; files = ["tools/metrics.py", "late_fusion/evaluate_micro_late_fusion.py", "late_fusion/evaluate_micro_late_fusion_stream.py"]; [ast.parse(pathlib.Path(f).read_text()) for f in files]; print("Python syntax valid")'
srun python -u -B late_fusion/evaluate_micro_late_fusion_stream.py
