#!/bin/bash
#SBATCH --job-name=late_micro_missrec
#SBATCH --output=logs/late_micro_missrec_%j.out
#SBATCH --error=logs/late_micro_missrec_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "MISSRec late fusion on MicroLens (tuned single-modality runs, 150 epochs)"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python -u -B late_fusion_missrec.py --dataset micro
echo "The batch script ends."
