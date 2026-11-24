#!/bin/bash
#SBATCH --job-name=id_reg500
#SBATCH --output=logs/id_reg500%j.log
#SBATCH --error=logs/id_reg500%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1

echo "Starting CARCA ID regularised 500-epoch run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python entry.py beauty1_id_reg500
srun python check_seen_only.py beauty1_id_reg500 --split train
srun python check_seen_only.py beauty1_id_reg500
echo "The batch script ends."
