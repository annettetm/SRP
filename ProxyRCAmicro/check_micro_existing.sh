#!/bin/bash
#SBATCH --job-name=CHECK_MICRO
#SBATCH --output=late_fusion/results/CHECK_MICRO_%j.out
#SBATCH --error=late_fusion/results/CHECK_MICRO_%j.err
#SBATCH --partition=TEST


# usage: cd /home/mathew/SRP/ProxyRCAmicro && sbatch check_micro_existing.sh
# Read-only: shows whether an equal-weight step / per-seed results already exist for Microlens.
cd /home/mathew/SRP/ProxyRCAmicro

echo "=== scripts under late_fusion mentioning equal weights (file: count)"
grep -c -i -E "equal3|equal.weight|equal_weight" late_fusion/*.py late_fusion/*.sh 2>/dev/null || true

echo; echo "=== result folders and files in late_fusion"
ls -la late_fusion | grep -i -E "result|score" || true
echo; ls -la late_fusion/results 2>/dev/null | head -40
echo; for d in late_fusion/results_final_s*; do [ -d "$d" ] && { echo "--- $d"; ls "$d"; }; done

echo; echo "=== any equal-weight result anywhere under late_fusion"
find late_fusion -name "equal3_results.json" 2>/dev/null

echo; echo "=== Microlens final runs present"
ls -d runs/micro_*/proxyrca_final_s* 2>/dev/null

echo; echo "=== other files that look like fusion / seed scripts in the project root"
ls *.sh *.py 2>/dev/null | grep -i -E "late|fusion|seed|aggregate|equal" || true