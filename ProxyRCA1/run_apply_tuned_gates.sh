#!/bin/bash
#SBATCH --job-name=apply_tuned_gates
#SBATCH --output=logs/apply_tuned_gates%j.log
#SBATCH --error=logs/apply_tuned_gates%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python apply_tuned_gates.py --gate both
