#!/bin/bash
#SBATCH --job-name=LATE_MICRO
#SBATCH --output=late_fusion/results/LATE_MICRO_%j.out
#SBATCH --error=late_fusion/results/LATE_MICRO_%j.err
#SBATCH --partition=STUD
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

# Same setup as your run_late.sh (streaming evaluator, 3-day limit, srun python -u -B, syntax check),
# but through the seed wrapper: per-seed output folders and the equal-weight result.
#
#   cd /home/mathew/SRP/ProxyRCAmicro
#   sbatch run_late_micro_seeds.sh                           # seed 1, streaming evaluator
#   SEEDS="1 2 3" sbatch run_late_micro_seeds.sh             # only if micro finals exist for those seeds
#   MODE=matrix sbatch run_late_micro_seeds.sh               # use the matrix evaluator's main() instead
#   Start automatically when the id, image and text finals are done (names from make_slurm_jobs.sh):
#     IDS=$(squeue -u mathew -h -o "%i %j" | grep -E "FINAL_MICRO_(ID|TEXT|IMAGE)$" | awk '{print $1}' | paste -sd: -)
#     SEEDS="1 2 3" sbatch --dependency=afterok:$IDS run_late_micro_seeds.sh
#
# Files needed in ProxyRCAmicro:  late_fusion/run_late_fusion_micro_seed.py   aggregate_seeds.py
# Results: late_fusion/results_final_s<seed>/ (static, gated2, gated3, equal3) and the mean +/- std table at the end of the .out file
# (also written to seed_averages_micro.csv).
# late_fusion/results (your earlier outputs) is not touched.

set -euo pipefail

cd /home/mathew/SRP/ProxyRCAmicro
source /home/mathew/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

export PYTHONDONTWRITEBYTECODE=1

SEEDS="${SEEDS:-1}"
MODE="${MODE:-stream}"

srun python -B -c 'import ast, pathlib; files = ["tools/metrics.py", "late_fusion/evaluate_micro_late_fusion.py", "late_fusion/evaluate_micro_late_fusion_stream.py", "late_fusion/run_late_fusion_micro_seed.py", "aggregate_seeds.py"]; [ast.parse(pathlib.Path(f).read_text()) for f in files]; print("Python syntax valid")'

for seed in $SEEDS; do
  echo "=============== Microlens late fusion, seed $seed, mode $MODE ==============="
  srun python -u -B late_fusion/run_late_fusion_micro_seed.py --seed "$seed" --mode "$MODE" \
    || echo "seed $seed FAILED (see messages above); continuing with the next seed"
done

echo "=============== averaged table ==============="
srun python -B aggregate_seeds.py micro --metrics NDCG@10,Recall@10,NDCG@20,Recall@20
echo "The batch script ends."