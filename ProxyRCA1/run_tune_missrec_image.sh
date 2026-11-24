#!/bin/bash
#SBATCH --job-name=tune_missrec_image
#SBATCH --output=logs/tune_missrec_image_%A_%a.log
#SBATCH --error=logs/tune_missrec_image_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=0-9%2

# 10 array tasks, at most 2 running at once on stud-000; each runs 2 trials (20 in total)
echo "MISSRec Optuna tuning task ${SLURM_ARRAY_TASK_ID}: 2 trials x 50 epochs on Beauty (image only)"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
# stagger starts so parallel workers do not create the shared study.db at the same moment
sleep $((SLURM_ARRAY_TASK_ID * 60))
srun python tune_missrec.py beauty1_missrec_image --n_trials 2 --epochs 50 --trial_timeout 14400
echo "The batch script ends."
