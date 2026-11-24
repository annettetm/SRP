#!/bin/bash
#SBATCH --job-name=missrec_beauty1_gated3
#SBATCH --output=logs/missrec_beauty1_gated3%j.log
#SBATCH --error=logs/missrec_beauty1_gated3%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --time=2-12:00:00

echo "Starting MISSRec beauty gated three-way fusion run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_missrec_gated3
echo "The batch script ends."

