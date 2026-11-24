#!/bin/bash
#SBATCH --job-name=eval_missrec_paper_micro
#SBATCH --output=logs/eval_missrec_paper_micro_%j.log
#SBATCH --error=logs/eval_missrec_paper_micro_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Evaluating MISSRec paper-style checkpoint (epoch 90) on MicroLens full catalogue"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python eval_checkpoint_missrec.py --run micro_missrec_paper --epoch 90
echo "The batch script ends."
