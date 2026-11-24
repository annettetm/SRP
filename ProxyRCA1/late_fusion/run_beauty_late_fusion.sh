#!/bin/bash
#SBATCH --job-name=LATE_BEAUTY
#SBATCH --output=late_fusion/results/LATE_BEAUTY%j.out
#SBATCH --error=late_fusion/results/LATE_BEAUTY%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

set -euo pipefail

cd /home/mathew/SRP/ProxyRCA1
source /home/mathew/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

export PYTHONDONTWRITEBYTECODE=1

srun python -B -c 'import ast, pathlib; path = pathlib.Path("late_fusion/evaluate_beauty_late_fusion.py"); ast.parse(path.read_text()); print("Python syntax valid")'
srun python -B late_fusion/evaluate_beauty_late_fusion.py