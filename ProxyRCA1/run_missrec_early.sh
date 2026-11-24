#!/bin/bash
#SBATCH --job-name=missrec_beauty1_early
#SBATCH --output=logs/missrec_beauty1_early%j.log
#SBATCH --error=logs/missrec_beauty1_early%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=2-12:00:00

echo "Starting MISSRec beauty early fusion run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_missrec_early
echo "The batch script ends."
