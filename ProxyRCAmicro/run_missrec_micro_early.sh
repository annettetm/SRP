#!/bin/bash
#SBATCH --job-name=missrec_micro_early
#SBATCH --output=logs/missrec_micro_early%j.log
#SBATCH --error=logs/missrec_micro_early%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00

echo "Starting missrec micro early run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_missrec_early
echo "The batch script ends."
