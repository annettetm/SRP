#!/bin/bash
#SBATCH --job-name=missrec_paper_micro
#SBATCH --output=logs/missrec_paper_micro_%j.log
#SBATCH --error=logs/missrec_paper_micro_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting MISSRec paper-style run on MicroLens"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_missrec_paper
echo "The batch script ends."
