#!/bin/bash
#SBATCH --job-name=SHOW_EQUAL3
#SBATCH --output=logs/SHOW_EQUAL3%j.log
#SBATCH --error=logs/SHOW_EQUAL3%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --nodelist=stud-000

# usage: cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch show_equal3.sh
# Read-only: prints the equal-weight result files (small JSON) so the reader can be adapted.
echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
for s in 1 2 3; do
  echo; echo "=== late_fusion/results_final_s$s/equal3_results.json"
  srun head -c 3000 late_fusion/results_final_s$s/equal3_results.json
  echo
done
echo; echo "=== aggregate_seeds.py contains equal3 lines:"
grep -c equal3 aggregate_seeds.py
echo "The batch script ends."