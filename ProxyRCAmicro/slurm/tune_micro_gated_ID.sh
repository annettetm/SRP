#!/bin/bash
#SBATCH --job-name=TUNE_MICRO_GATED_ID
#SBATCH --output=logs/TUNE_MICRO_GATED_ID%j.log
#SBATCH --error=logs/TUNE_MICRO_GATED_ID%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python tune_carca.py gated_ID/proxyrca --preset micro --n_trials 15
echo "The batch script ends."
