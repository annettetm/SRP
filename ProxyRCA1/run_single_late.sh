#!/bin/bash
#SBATCH --job-name=single_score_fusion
#SBATCH --output=logs/single_score_fusion_%j.log
#SBATCH --error=logs/single_score_fusion_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

set -euo pipefail

echo "Starting late fusion for Beauty CARCA"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion simple

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion gated

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/beauty1_fusion/proxyrca/config-lock.json \
  --fusion gated2
echo "The batch script ends."

