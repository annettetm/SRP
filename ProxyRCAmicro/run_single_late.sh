#!/bin/bash
#SBATCH --job-name=Single_score_fusion
#SBATCH --output=logs/Single_score_fusion_%j.log
#SBATCH --error=logs/Single_score_fusion_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

set -euo pipefail

echo "Starting late fusion for Micro CARCA"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/micro_fusion/proxyrca_final_s1/config-lock.json \
  --fusion simple

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/micro_fusion/proxyrca_final_s1/config-lock.json \
  --fusion gated

srun python late_fusion/carca_single_model/run.py \
  --template-config runs/micro_fusion/proxyrca_final_s1/config-lock.json \
  --fusion gated2
echo "The batch script ends."

