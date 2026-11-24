#!/bin/bash
#SBATCH --job-name=missrec_paper_tuned
#SBATCH --output=logs/missrec_paper_tuned_%j.log
#SBATCH --error=logs/missrec_paper_tuned_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Starting MISSRec paper-style tuned Beauty run (200 epochs)"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
python make_tuned_run.py beauty1_missrec_paper beauty1_missrec_paper_tuning beauty1_missrec_paper_tuned 200 || exit 1
srun python entry.py beauty1_missrec_paper_tuned
echo "The batch script ends."
