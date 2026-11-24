#!/bin/bash
#SBATCH --job-name=sasrecpp_micro_image
#SBATCH --output=logs/sasrecpp_micro_image%j.log
#SBATCH --error=logs/sasrecpp_micro_image%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1


echo "Starting SASRec++ micro image run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_sasrecpp_image
echo "The batch script ends."
