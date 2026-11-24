#!/bin/bash
#SBATCH --job-name=late_gate_sasrecpp_micro
#SBATCH --output=logs/late_gate_sasrecpp_micro_%j.log
#SBATCH --error=logs/late_gate_sasrecpp_micro_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting late gate for MicroLens SASRec++"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python late_gate_sasrecpp.py --dataset micro
echo "The batch script ends."
