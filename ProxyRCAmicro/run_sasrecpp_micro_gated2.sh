#!/bin/bash
#SBATCH --job-name=sasrecpp_micro_gated2
#SBATCH --output=logs/sasrecpp_micro_gated2%j.log
#SBATCH --error=logs/sasrecpp_micro_gated2%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=3-00:00:00

echo "Starting sasrecpp micro gated2 run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_sasrecpp_gated2
echo "The batch script ends."
