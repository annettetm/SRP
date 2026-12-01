#!/bin/bash
#SBATCH --job-name=CHECK_RUNS
#SBATCH --output=logs/CHECK_RUNS%j.log
#SBATCH --error=logs/CHECK_RUNS%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --nodelist=stud-000

# usage:  cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch check_runs.sh          (Beauty)
#         cd /home/mathew/SRP/ProxyRCAmicro && mkdir -p logs && sbatch check_runs.sh micro (Microlens)
# Then read:  cat logs/CHECK_RUNS<jobid>.log
# Read-only check, no GPU needed (so no --gres line).

echo "This is a test echo"
if [ "${1:-beauty}" = "micro" ]; then
  cd /home/mathew/SRP/ProxyRCAmicro
  RUNS="micro_id micro_text micro_image micro_fusion gated_ID gated_threeway"
else
  cd /home/mathew/SRP/ProxyRCA1
  RUNS="beauty1_id beauty1_text beauty1_image beauty1_fusion gated_ID gated_threeway"
fi
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

for r in $RUNS; do
  echo "=== $r"
  if [ -f "runs/$r/proxyrca/config.json" ]; then echo "  runs/$r/proxyrca/config.json : found"
  else echo "  runs/$r/proxyrca/config.json : MISSING  <-- tell me"; fi
  for f in runs/$r/config.json runs/$r/proxyrca/config.json; do
    [ -f "$f" ] && srun grep -H -E '"(solver|dataset|feature_mode)"' "$f" | sed 's/^/  /'
  done
done
echo "The batch script ends."