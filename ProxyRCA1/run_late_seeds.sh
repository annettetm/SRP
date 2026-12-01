#!/bin/bash
#SBATCH --job-name=LATE_SEEDS
#SBATCH --output=logs/LATE_SEEDS%j.log
#SBATCH --error=logs/LATE_SEEDS%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

# usage (AFTER the id, image and text final runs for seeds 1-3 have finished):
#   cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch run_late_seeds.sh
# Needs in ProxyRCA1:  late_fusion/run_late_fusion_seed.py  and  aggregate_seeds.py
# Writes per-seed result, score, and per_user_test.npz files under
# late_fusion/results_final_s{1,2,3}/ and late_fusion/scores_final_s{1,2,3}/, then prints the
# averaged table. Existing late_fusion/results and scores are not touched.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
export PYTHONDONTWRITEBYTECODE=1

for s in 1 2 3; do
  echo "=============== late fusion, seed $s ==============="
  srun python -B late_fusion/run_late_fusion_seed.py --seed $s || echo "seed $s FAILED, continuing"
done

echo "=============== averaged table ==============="
srun python -B aggregate_seeds.py beauty
echo "The batch script ends."