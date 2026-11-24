#!/bin/bash
#SBATCH --job-name=late_beauty_missrec
#SBATCH --output=logs/late_beauty_missrec_%j.out
#SBATCH --error=logs/late_beauty_missrec_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "MISSRec late fusion on Beauty (tuned single-modality runs, 200 epochs)"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python -u -B late_fusion_missrec_tuned.py --dataset beauty
echo "The batch script ends."
