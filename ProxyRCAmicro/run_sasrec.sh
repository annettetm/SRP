#!/bin/bash
#SBATCH --job-name=SASREC_LATE
#SBATCH --output=logs/SASREC_LATE_%j.log
#SBATCH --error=logs/SASREC_LATE_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Starting late fusion for Micro SASRec++"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python sasrec_late_fusion.py --dataset micro
echo "The batch script ends."

