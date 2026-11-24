#!/bin/bash
#SBATCH --job-name=missrec_early_tuned
#SBATCH --output=logs/missrec_early_tuned_%j.log
#SBATCH --error=logs/missrec_early_tuned_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Starting MISSRec early-fusion tuned Beauty run (200 epochs)"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
python make_tuned_run.py beauty1_missrec_early beauty1_missrec_early_tuning beauty1_missrec_early_tuned 200 || exit 1
srun python entry.py beauty1_missrec_early_tuned
echo "The batch script ends."


