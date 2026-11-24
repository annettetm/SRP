#!/bin/bash
#SBATCH --job-name=diag_coverage
#SBATCH --output=logs/diag_coverage%j.log
#SBATCH --error=logs/diag_coverage%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python d.py data/micro_image    #  python jobs require the srun command to work
echo "The batch script ends."
