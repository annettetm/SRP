#!/bin/bash
#SBATCH --job-name=missrec_micro_gated3
#SBATCH --output=logs/missrec_micro_gated3%j.log
#SBATCH --error=logs/missrec_micro_gated3%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00

echo "Starting missrec micro gated3 run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_missrec_gated3
echo "The batch script ends."
