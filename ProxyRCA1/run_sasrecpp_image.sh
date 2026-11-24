#!/bin/bash
#SBATCH --job-name=sasrecpp_beauty1_image
#SBATCH --output=logs/sasrecpp_beauty1_image%j.log
#SBATCH --error=logs/sasrecpp_beauty1_image%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting SASRec++ beauty image run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_sasrecpp_image
echo "The batch script ends."
