#!/bin/bash
#SBATCH --job-name=TEXT_MICRO
#SBATCH --output=logs/TEXT_MICRO_%A_%a.log
#SBATCH --error=logs/TEXT_MICRO_%A_%a.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=2,3%1

cd /home/mathew/SRP/ProxyRCAmicro

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

SEED=${SLURM_ARRAY_TASK_ID}

echo "Running TEXT experiment, seed ${SEED}"

srun python entry.py micro_text/proxyrca_final_s${SEED}

echo "Text seed ${SEED} finished."
