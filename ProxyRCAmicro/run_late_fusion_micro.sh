#!/bin/bash
#SBATCH --job-name=late_fusion_micro
#SBATCH --output=logs/late_fusion_micro_%j.log
#SBATCH --error=logs/late_fusion_micro_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting late fusion for MicroLens SASRec++"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python late_fusion_sasrecpp.py --dataset micro
echo "The batch script ends."
