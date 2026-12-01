#!/bin/bash
# usage (run inside the project folder, on the cluster, AFTER applying full_catalog_valid.patch
#        and copying tune_carca.py + make_carca_tuned_run.py there):
#   cd /home/mathew/SRP/ProxyRCA1     && bash make_slurm_jobs.sh beauty
#   cd /home/mathew/SRP/ProxyRCAmicro && bash make_slurm_jobs.sh micro [n_trials]
# then:  bash slurm/submit_all.sh
set -euo pipefail
PRESET="$1"
NT="${2:-}"        # optional: number of tuning trials, e.g.  bash make_slurm_jobs.sh micro 15
if [ "$PRESET" = "beauty" ]; then
  PROJECT=ProxyRCA1
  VARIANTS="id:beauty1_id text:beauty1_text image:beauty1_image fusion:beauty1_fusion gated_ID:gated_ID gated_threeway:gated_threeway"
  EPOCHS=200; SEEDS="1,2,3"
else
  PROJECT=ProxyRCAmicro
  VARIANTS="id:micro_id text:micro_text image:micro_image fusion:micro_fusion gated_ID:gated_ID gated_threeway:gated_threeway"
  EPOCHS=100; SEEDS="1"
fi
mkdir -p slurm logs
: > slurm/submit_all.sh
HEADER() { cat <<EOF
#!/bin/bash
#SBATCH --job-name=$1
#SBATCH --output=logs/$1%j.log
#SBATCH --error=logs/$1%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "This is a test echo"
cd /home/mathew/SRP/$PROJECT
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
EOF
}
for v in $VARIANTS; do
  NAME=${v%%:*}; BASE=${v##*:}; RUN="$BASE/proxyrca"; TAG=$(echo "${PRESET}_${NAME}" | tr a-z A-Z)
  { HEADER "TUNE_$TAG"
    echo "srun python tune_carca.py $RUN --preset $PRESET${NT:+ --n_trials $NT}"
    echo 'echo "The batch script ends."'; } > "slurm/tune_${PRESET}_${NAME}.sh"
  { HEADER "FINAL_$TAG"
    echo "srun python make_carca_tuned_run.py $RUN --epochs $EPOCHS --seeds $SEEDS"
    for s in ${SEEDS//,/ }; do echo "srun python entry.py ${RUN}_final_s${s}"; done
    echo 'echo "The batch script ends."'; } > "slurm/final_${PRESET}_${NAME}.sh"
  cat >> slurm/submit_all.sh <<EOF
J=\$(sbatch --parsable slurm/tune_${PRESET}_${NAME}.sh)
sbatch --dependency=afterok:\$J slurm/final_${PRESET}_${NAME}.sh
EOF
done
echo "wrote $(ls slurm | wc -l) files in slurm/ ; submit with: bash slurm/submit_all.sh"