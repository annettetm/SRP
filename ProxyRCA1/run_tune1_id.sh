#!/bin/bash
#SBATCH --job-name=ID_TUNE
#SBATCH --output=logs/ID_TUNE%j.log
#SBATCH --error=logs/ID_TUNE%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune.py beauty1_id/proxyrca --n_trials 20 --epochs 100
echo "The batch script ends."