#!/bin/bash
#SBATCH --job-name=GATED_ID_TUNE
#SBATCH --output=logs/GATED_ID_TUNE_%j.log
#SBATCH --error=logs/GATED_ID_TUNE_%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune.py gated_ID/proxyrca --n_trials 2 --epochs 50
echo "The batch script ends."
