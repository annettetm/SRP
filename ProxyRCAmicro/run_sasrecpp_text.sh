#!/bin/bash
#SBATCH --job-name=sasrecpp_micro_text
#SBATCH --output=logs/sasrecpp_micro_text%j.log
#SBATCH --error=logs/sasrecpp_micro_text%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1


echo "Starting SASRec++ micro text run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_sasrecpp_text
echo "The batch script ends."
