#!/bin/bash
#SBATCH --job-name=sasrecpp_micro_id
#SBATCH --output=logs/sasrecpp_micro_id%j.log
#SBATCH --error=logs/sasrecpp_micro_id%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1


echo "Starting SASRec++ micro ID run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_sasrecpp_id
echo "The batch script ends."
