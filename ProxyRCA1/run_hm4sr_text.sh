#!/bin/bash
#SBATCH --job-name=hm4sr_beauty1_text
#SBATCH --output=logs/hm4sr_beauty1_text%j.log
#SBATCH --error=logs/hm4sr_beauty1_text%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting HM4SR beauty text run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_hm4sr_text
echo "The batch script ends."
