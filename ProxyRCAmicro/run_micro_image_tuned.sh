#!/bin/bash
#SBATCH --job-name=micro_image_tuned_150
#SBATCH --output=logs/micro_image_tuned_150_%j.log
#SBATCH --error=logs/micro_image_tuned_150_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Starting MicroLens image-only tuned run (150 epochs)"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
python make_tuned_run.py micro_missrec_image micro_missrec_image_tuning micro_missrec_image_tuned_150 150 || exit 1
srun python entry.py micro_missrec_image_tuned_150
echo "The batch script ends."

