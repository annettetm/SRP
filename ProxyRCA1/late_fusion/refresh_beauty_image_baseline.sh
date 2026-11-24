#!/bin/bash
#SBATCH --job-name=image_baseline
#SBATCH --output=late_fusion/results/beauty_image_baseline_%j.out
#SBATCH --error=late_fusion/results/beauty_image_baseline_%j.err
#SBATCH --partition=STUD
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1

set -euo pipefail

cd /home/mathew/SRP/ProxyRCA1
source /home/mathew/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

export PYTHONDONTWRITEBYTECODE=1

srun python -B late_fusion/refresh_beauty_image_baseline.py
