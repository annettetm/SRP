#!/bin/bash
#SBATCH --job-name=THREEWAY_GATED
#SBATCH --output=logs/THREEWAY_GATED%j.log
#SBATCH --error=logs/THREEWAY_GATED%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

#source activate proxyrca
#srun python entry.py beauty1/proxyrca

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
#srun python -m py_compile models/carca.py models/carca_gated.py solvers/carca_gated.py
srun python entry.py gated_threeway/proxyrca  #  python jobs require the srun command to work
echo "The batch script ends."