#!/bin/bash
#SBATCH --job-name=missrec_micro_text
#SBATCH --output=logs/missrec_micro_text%j.log
#SBATCH --error=logs/missrec_micro_text%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting MISSRec micro text run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_missrec_text_300ep
echo "The batch script ends."
