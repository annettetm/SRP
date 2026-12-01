#!/bin/bash
#SBATCH --job-name=AGG_SEEDS
#SBATCH --output=logs/AGG_SEEDS%j.log
#SBATCH --error=logs/AGG_SEEDS%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=TEST

# usage:  cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch aggregate_seeds.sh          (Beauty)
#         cd /home/mathew/SRP/ProxyRCAmicro && mkdir -p logs && sbatch aggregate_seeds.sh micro (Microlens)
# Then read:  cat logs/AGG_SEEDS<jobid>.log      (also writes new_seed_averages_<project>.csv in the project folder)
# Read-only, no GPU needed. Needs aggregate_seeds_new.py in the same folder.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro || exit 1

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

srun python aggregate_seeds_new.py micro --metrics NDCG@10,Recall@10,NDCG@20,Recall@20
echo "The batch script ends."