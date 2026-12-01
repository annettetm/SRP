#!/bin/bash
#SBATCH --job-name=SMOKE_GATED
#SBATCH --output=logs/SMOKE_GATED%j.log
#SBATCH --error=logs/SMOKE_GATED%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

# usage: cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch smoke_gated.sh
# Checks that the two gated solvers work with tune_carca.py (tuning step + final-config step).
# Cleans up only its own test folders.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

declare -a SUMMARY
for r in gated_ID gated_threeway; do
  echo; echo "=============== $r ==============="
  srun python tune_carca.py $r/proxyrca --preset beauty --n_trials 1 --epochs 2 --every 1 --valid_users 200 \
    && srun python make_carca_tuned_run.py $r/proxyrca --epochs 2 --seeds 1 \
    && srun python entry.py $r/proxyrca_final_s1
  rc=$?
  if [ $rc -eq 0 ]; then SUMMARY+=("PASS  $r"); cat runs/$r/proxyrca_final_s1/data/results_mean.json; echo
  else SUMMARY+=("FAIL  $r (exit $rc)"); fi
  rm -rf runs/$r/proxyrca_tuning_fullvalid runs/$r/proxyrca_final_s1
done

echo; echo "================= SUMMARY ================="
printf '%s\n' "${SUMMARY[@]}"
if printf '%s\n' "${SUMMARY[@]}" | grep -q '^FAIL'; then
  echo "=> FAILED: send me logs/SMOKE_GATED*.err"
else
  echo "=> OK: run  bash make_slurm_jobs.sh beauty && bash slurm/submit_all.sh"
fi