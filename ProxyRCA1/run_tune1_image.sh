#!/bin/bash
#SBATCH --job-name=image_tune
#SBATCH --output=logs/image_tune%j.log
#SBATCH --error=logs/image_tune%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune.py beauty1_image/proxyrca --n_trials 2 --epochs 50 --trial_timeout 14400
echo "The batch script ends."