#!/bin/bash
#SBATCH --job-name=POP_ANALYSIS
#SBATCH --output=logs/POP_ANALYSIS%j.log
#SBATCH --error=logs/POP_ANALYSIS%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=TEST

# usage: cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch popularity_analysis.sh
# Needs popularity_analysis.py in ProxyRCA1 and late_fusion/results_final_s{1,2,3}/per_user_test.npz
# (created by sbatch run_late_seeds.sh with the UPDATED run_late_fusion_seed.py).
# Read-only analysis, no GPU needed. Figures go to graphs/popularity/.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

ls late_fusion/results_final_s*/per_user_test.npz
srun python -B popularity_analysis.py --k 50 --boot 1000
echo "--- same analysis at k = 100 and NDCG ---"
srun python -B popularity_analysis.py --k 100 --metric ndcg --boot 1000
echo "The batch script ends."