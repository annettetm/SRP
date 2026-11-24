#!/bin/bash
#SBATCH --job-name=beauty_fusion
#SBATCH --output=logs/beauty_fusion%j.log
#SBATCH --error=logs/beauty_fusion%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

#source activate proxyrca
#srun python entry.py beauty1/proxyrca

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1_copy                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python carca_preprocess1.py    #  python jobs require the srun command to work
echo "The batch script ends."