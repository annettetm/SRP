#!/bin/bash
#SBATCH --job-name=missrec_paper_beauty
#SBATCH --output=logs/missrec_paper_beauty_%j.log
#SBATCH --error=logs/missrec_paper_beauty_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting MISSRec paper-style run on Beauty"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_missrec_paper
echo "The batch script ends."
