#!/bin/bash
#SBATCH --job-name=fmrl_fusion
#SBATCH --output=logs/fmrl_fusion%j.log
#SBATCH --error=logs/fmrl_fusion%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=2-12:00:00

echo "Starting FMRLRec micro run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py fmrlrec_fusion  #  python jobs require the srun command to work
echo "The batch script ends."
