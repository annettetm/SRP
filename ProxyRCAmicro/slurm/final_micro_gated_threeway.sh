#!/bin/bash
#SBATCH --job-name=FINAL_MICRO_GATED_THREEWAY
#SBATCH --output=logs/FINAL_MICRO_GATED_THREEWAY%j.log
#SBATCH --error=logs/FINAL_MICRO_GATED_THREEWAY%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python make_carca_tuned_run.py gated_threeway/proxyrca --epochs 100 --seeds 1
srun python entry.py gated_threeway/proxyrca_final_s1
echo "The batch script ends."
