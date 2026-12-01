#!/bin/bash
#SBATCH --job-name=FUSION_MICRO
#SBATCH --output=logs/FUSION_MICRO_%A_%a.log
#SBATCH --error=logs/FUSION_MICRO_%A_%a.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=2,3%2

#source activate proxyrca
#srun python entry.py beauty1/proxyrca
cd /home/mathew/SRP/ProxyRCAmicro

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

SEED=${SLURM_ARRAY_TASK_ID}

echo "Running FUSION experiment, seed ${SEED}"

srun python entry.py micro_fusion/proxyrca_final_s${SEED}

echo "Fusion seed ${SEED} finished."
