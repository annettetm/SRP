#!/bin/bash
#SBATCH --job-name=missrec_paper_seed
#SBATCH --output=logs/missrec_paper_seed_%A_%a.log
#SBATCH --error=logs/missrec_paper_seed_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000
#SBATCH --array=1-3

# 3 seeds of the tuned paper-style MISSRec on Beauty (200 epochs).
# Seed values are 1, 2, 3 (one per array task); %1 keeps one GPU in use at a time.
SEED=${SLURM_ARRAY_TASK_ID}
RUN=beauty1_missrec_paper_tuned_s${SEED}

echo "Starting MISSRec paper-style tuned Beauty run, seed ${SEED} (200 epochs)"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
python make_tuned_run.py beauty1_missrec_paper beauty1_missrec_paper_tuning ${RUN} 200 ${SEED} || exit 1
srun python entry.py ${RUN}
echo "The batch script ends."