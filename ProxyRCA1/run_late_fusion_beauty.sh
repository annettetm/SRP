#!/bin/bash
#SBATCH --job-name=SASREC_LATE
#SBATCH --output=logs/SASREC_LATE_%j.log
#SBATCH --error=logs/SASREC_LATE_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting late fusion for Beauty SASRec++"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python sasrec_late_fusion.py --dataset beauty1
echo "The batch script ends."

