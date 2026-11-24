#!/bin/bash
#SBATCH --job-name=sasrecpp_beauty1_gated2
#SBATCH --output=logs/sasrecpp_beauty1_gated2%j.log
#SBATCH --error=logs/sasrecpp_beauty1_gated2%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=2-12:00:00

echo "Starting SASRec++ beauty gated two-way run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_sasrecpp_gated2
echo "The batch script ends."
