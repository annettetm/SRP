#!/bin/bash
#SBATCH --job-name=micro_graph
#SBATCH --output=logs/micro_graph%j.log
#SBATCH --error=logs/micro_graph%j.err
#SBATCH --mail-user=lakshmisureshbabu095@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

#source activate proxyrca
#srun python entry.py beauty1/proxyrca

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro                    # navigate to the directory if necessary
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
#srun python -m py_compile models/carca.py models/carca_gated.py solvers/carca_gated.py
srun python gate_weight_analysis.py  runs/gated_threeway/proxyrca #  python jobs require the srun command to work
echo "The batch script ends."