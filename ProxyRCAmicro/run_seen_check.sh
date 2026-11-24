#!/bin/bash
#SBATCH --job-name=seen_check_micro
#SBATCH --output=logs/seen_check_micro%j.log
#SBATCH --error=logs/seen_check_micro%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

echo "Starting seen-only check on MicroLens"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
for r in micro_id/proxyrca micro_sasrecpp_id micro_missrec_id; do
  echo "===== $r  TRAIN"
  srun python check_seen_only.py $r --split train
  echo "===== $r  TEST"
  srun python check_seen_only.py $r
done
echo "The batch script ends."
