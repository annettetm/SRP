#!/bin/bash
#SBATCH --job-name=SMOKE_TEST
#SBATCH --output=logs/SMOKE_TEST%j.log
#SBATCH --error=logs/SMOKE_TEST%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

# ------------------------------------------------------------------------------------------
# Put these 4 files in /home/mathew/SRP/ProxyRCA1 first (scp / nano):
#     full_catalog_valid.patch  tune_carca.py  make_carca_tuned_run.py  smoke_test.sh
# Then:   cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch smoke_test.sh
# Read the verdict at the end of:  logs/SMOKE_TEST<jobid>.log
# ------------------------------------------------------------------------------------------

BASE=/home/mathew/SRP
B=$BASE/ProxyRCA1
M=$BASE/ProxyRCAmicro
FILES="tune_carca.py make_carca_tuned_run.py"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

declare -a SUMMARY
step() {   # step "<label>" <command...>
  local label="$1"; shift
  echo; echo "=============== $label ==============="
  "$@"; local rc=$?
  if [ $rc -eq 0 ]; then SUMMARY+=("PASS  $label"); else SUMMARY+=("FAIL  $label (exit $rc)"); fi
  return $rc
}

prepare() {  # prepare <project dir>  : copy helper files, apply patch once
  local P="$1"
  cd "$P" || return 1
  for f in $FILES; do
    [ -f "$f" ] || cp "$B/$f" "$P/$f" || return 1
  done
  if grep -q valid_full_ranking datasets.py; then
    echo "patch already applied in $P"
  else
    patch -p1 < "$B/full_catalog_valid.patch" || return 1
  fi
  python -m py_compile datasets.py solvers/base.py tools/utils.py tune_carca.py make_carca_tuned_run.py
}

for f in full_catalog_valid.patch tune_carca.py make_carca_tuned_run.py; do
  if [ ! -f "$B/$f" ]; then echo "MISSING $B/$f  -> upload it first"; exit 1; fi
done

# ----------------------------- BEAUTY: full pipeline --------------------------------------
step "beauty: prepare (copy files + patch)" prepare "$B" && {
  cd "$B"
  step "beauty: tune_carca (1 trial, 2 epochs)" \
      srun python tune_carca.py beauty1_id/proxyrca --preset beauty --n_trials 1 --epochs 2 --every 1 --valid_users 200 && \
  step "beauty: make_carca_tuned_run" \
      srun python make_carca_tuned_run.py beauty1_id/proxyrca --epochs 2 --seeds 1 && \
  step "beauty: final run (entry.py + full-catalog test)" \
      srun python entry.py beauty1_id/proxyrca_final_s1 && {
    echo; echo "--- beauty results_mean.json ---"
    cat runs/beauty1_id/proxyrca_final_s1/data/results_mean.json; echo
  }
  echo "cleaning up beauty smoke-test folders"
  rm -rf runs/beauty1_id/proxyrca_tuning_fullvalid runs/beauty1_id/proxyrca_final_s1
}

# ----------------------------- MICROLENS: tuning step only --------------------------------
# (a final run would do the slow full-catalogue test, so it is skipped here)
step "micro: prepare (copy files + patch)" prepare "$M" && {
  cd "$M"
  step "micro: tune_carca (1 trial, 1 epoch, tiny subsample)" \
      srun python tune_carca.py micro_id/proxyrca --preset micro --n_trials 1 --epochs 1 --every 1 \
          --train_users 500 --valid_users 100 --valid_negatives 100
  echo "cleaning up micro smoke-test folders"
  rm -rf runs/micro_id/proxyrca_tuning_fullvalid
}

# ----------------------------- VERDICT ----------------------------------------------------
echo; echo "================= SMOKE TEST SUMMARY ================="
printf '%s\n' "${SUMMARY[@]}"
if printf '%s\n' "${SUMMARY[@]}" | grep -q '^FAIL'; then
  echo "=> at least one step FAILED: send me the traceback from logs/SMOKE_TEST*.err"
else
  echo "=> all steps passed: you can run  bash make_slurm_jobs.sh <beauty|micro> && bash slurm/submit_all.sh"
fi