#!/bin/bash
#SBATCH --job-name=TEXT_MICRO
#SBATCH --output=logs/TEXT_MICRO%j.log
#SBATCH --error=logs/TEXT_MICRO%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

#source activate proxyrca
#srun python entry.py beauty1/proxyrca

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py  micro_text/proxyrca  #  python jobs require the srun command to work
echo "The batch script ends."
