#!/bin/bash
#SBATCH --job-name=late_gate_sasrecpp_beauty
#SBATCH --output=logs/late_gate_sasrecpp_beauty_%j.log
#SBATCH --error=logs/late_gate_sasrecpp_beauty_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting late gate for Beauty SASRec++"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python late_gate_sasrecpp.py --dataset beauty
echo "The batch script ends."
