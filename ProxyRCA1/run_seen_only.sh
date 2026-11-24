#!/bin/bash
#SBATCH --job-name=seen_fusion
#SBATCH --output=logs/seen_fusion%j.log
#SBATCH --error=logs/seen_fusion%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00

echo "Starting seen-only check for MISSRec Beauty fusion runs"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
for r in early gated2 gated3; do
  echo "===== beauty1_missrec_$r  TRAIN"
  srun python -u check_seen_only.py beauty1_missrec_$r --split train
  echo "===== beauty1_missrec_$r  TEST"
  srun python -u check_seen_only.py beauty1_missrec_$r
done
echo "The batch script ends."
