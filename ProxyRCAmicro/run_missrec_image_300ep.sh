#!/bin/bash
#SBATCH --job-name=missrec_micro_image
#SBATCH --output=logs/missrec_micro_image%j.log
#SBATCH --error=logs/missrec_micro_image%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting MISSRec micro image run"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py micro_missrec_image_300ep
echo "The batch script ends."