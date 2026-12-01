#!/bin/bash
#SBATCH --job-name=TIME_MICRO
#SBATCH --output=logs/TIME_MICRO%j.log
#SBATCH --error=logs/TIME_MICRO%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

# usage: cd /home/mathew/SRP/ProxyRCAmicro && mkdir -p logs && sbatch time_micro.sh
# Runs ONE untuned-default trial with the micro preset (20k train users, 30 epochs, no test)
# and prints how long it took. That is the cost of one (unpruned) trial.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

SECONDS=0
srun python tune_carca.py micro_fusion/proxyrca --preset micro --n_trials 1
echo
echo "ELAPSED for 1 trial: $((SECONDS/60)) min  ($SECONDS s)"
echo "25 trials would be at most about $((SECONDS*25/3600)) h per variant (pruning makes it less)"
rm -rf runs/micro_fusion/proxyrca_tuning_fullvalid
echo "The batch script ends."