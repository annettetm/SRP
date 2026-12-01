#!/bin/bash
#SBATCH --job-name=micro_paper_seed
#SBATCH --output=logs/micro_paper_seed_%A_%a.log
#SBATCH --error=logs/micro_paper_seed_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=1-3%1

# 3 seeds of the paper-style MISSRec on MicroLens (150 epochs).
# Not tuned: uses the untuned base run's settings (tuning_run = none).
SEED=${SLURM_ARRAY_TASK_ID}
RUN=micro_missrec_paper_s${SEED}

echo "Starting MISSRec paper-style untuned MicroLens run, seed ${SEED} (150 epochs)"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
python make_tuned_run.py micro_missrec_paper none ${RUN} 150 ${SEED} || exit 1
srun python entry.py ${RUN}
echo "The batch script ends."