#!/bin/bash
#SBATCH --job-name=id_tune
#SBATCH --output=logs/id_tune%j.log
#SBATCH --error=logs/id_tune%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --array=0-7%1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune.py beauty1_id/proxyrca --n_trials 2 --epochs 50 --trial_timeout 14400
echo "The batch script ends."