#!/bin/bash
#SBATCH --job-name=FUSION_TUNE
#SBATCH --output=logs/FUSION_TUNE%j.log
#SBATCH --error=logs/FUSION_TUNE%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000


echo "This is a test echo"
set -euo pipefail
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
export PYTHONDONTWRITEBYTECODE=1
srun python -B tune.py beauty1_fusion/proxyrca --n_trials 2 --epochs 50