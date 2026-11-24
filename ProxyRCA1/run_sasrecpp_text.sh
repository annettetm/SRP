#!/bin/bash
#SBATCH --job-name=sasrecpp_beauty1_text
#SBATCH --output=logs/sasrecpp_beauty1_text%j.log
#SBATCH --error=logs/sasrecpp_beauty1_text%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting SASRec++ beauty text run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_sasrecpp_text
echo "The batch script ends."
