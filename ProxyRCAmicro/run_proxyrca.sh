#!/bin/bash
#SBATCH --job-name=THREEWAY_MICRO
#SBATCH --output=logs/THREEWAY_MICRO_%A_%a.log
#SBATCH --error=logs/THREEWAY_MICRO_%A_%a.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=2,3%2

cd /home/mathew/SRP/ProxyRCAmicro

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

SEED=${SLURM_ARRAY_TASK_ID}

echo "Running THREEWAY experiment, seed ${SEED}"

srun python entry.py gated_threeway/proxyrca_final_s${SEED}

echo "THREEWAY seed ${SEED} finished."
