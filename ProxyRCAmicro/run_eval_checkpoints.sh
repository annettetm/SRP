#!/bin/bash
#SBATCH --job-name=micro_ckpt_eval
#SBATCH --output=logs/micro_ckpt_eval_%A_%a.log
#SBATCH --error=logs/micro_ckpt_eval_%A_%a.err
#SBATCH --partition=TEST
#SBATCH --gres=gpu:1

#SBATCH --array=1-2

EPOCHS=(0 100 80)
SEED=${SLURM_ARRAY_TASK_ID}
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python eval_checkpoint_missrec.py --run micro_missrec_paper_s${SEED} --epoch ${EPOCHS[$SEED]}
