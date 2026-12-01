#!/bin/bash
#SBATCH --job-name=TUNE_BEAUTY_FUSION
#SBATCH --output=logs/TUNE_BEAUTY_FUSION%j.log
#SBATCH --error=logs/TUNE_BEAUTY_FUSION%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune_carca.py beauty1_fusion/proxyrca --preset beauty
echo "The batch script ends."
