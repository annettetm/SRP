#!/bin/bash
#SBATCH --job-name=late_fusion_missrec_beauty
#SBATCH --output=logs/late_fusion_missrec_beauty_%j.log
#SBATCH --error=logs/late_fusion_missrec_beauty_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting late fusion for Beauty MISSRec"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python late_fusion_missrec.py --dataset beauty
echo "The batch script ends."
