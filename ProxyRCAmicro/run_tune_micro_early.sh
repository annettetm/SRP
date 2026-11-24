#!/bin/bash
#SBATCH --job-name=micro_tune_early
#SBATCH --output=logs/micro_tune_early_%A_%a.log
#SBATCH --error=logs/micro_tune_early_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=0-9%2

# 10 array tasks, at most 2 running at once on stud-000; each runs 1 trial x 20 epochs (10 trials in total)
echo "MISSRec Optuna tuning task ${SLURM_ARRAY_TASK_ID}: 1 trial x 20 epochs on MicroLens (early fusion)"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
# stagger starts so parallel workers do not create the shared study.db at the same moment
sleep $((SLURM_ARRAY_TASK_ID * 60))
srun python tune_missrec.py micro_missrec_early --n_trials 1 --epochs 20 --trial_timeout 50400
echo "The batch script ends."