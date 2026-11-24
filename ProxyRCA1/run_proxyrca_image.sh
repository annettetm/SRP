#!/bin/bash
#SBATCH --job-name=IMAGE_beauty
#SBATCH --output=logs/IMAGE_beauty%j.log
#SBATCH --error=logs/IMAGE_beauty%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpu-211

#source activate proxyrca
#srun python entry.py beauty1/proxyrca

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
#srun python -m py_compile models/carca.py models/carca_gated.py solvers/carca_gated.py
srun python entry.py beauty1_image/proxyrca  #  python jobs require the srun command to work
echo "The batch script ends."