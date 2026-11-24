#!/bin/bash
#SBATCH --job-name=GATED_THREEWAY_TUNE
#SBATCH --output=logs/GATED_THREEWAY_TUNE%j.log
#SBATCH --error=logs/GATED_THREEWAY_TUNE%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune.py gated_threeway/proxyrca --n_trials 2 --epochs 50
echo "The batch script ends."