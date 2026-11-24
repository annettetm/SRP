#!/bin/bash
#SBATCH --job-name=tune_missrec
#SBATCH --output=logs/tune_missrec_%A_%a.log
#SBATCH --error=logs/tune_missrec_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --array=0-7%1
#SBATCH --nodelist=stud-000

# 10 array tasks run in parallel, each with its own GPU; each runs 2 trials (20 in total)
echo "MISSRec Optuna tuning task ${SLURM_ARRAY_TASK_ID}: 2 trials x 50 epochs on Beauty"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune_missrec.py beauty1_missrec_paper --n_trials 2 --epochs 50 --trial_timeout 14400
echo "The batch script ends."
