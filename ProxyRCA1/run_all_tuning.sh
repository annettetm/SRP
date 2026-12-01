#!/bin/bash
# usage: bash run_all_tuning.sh beauty     (inside ProxyRCA1)      ~ small, 3 seeds
#        bash run_all_tuning.sh micro      (inside ProxyRCAmicro)  ~ big,   1 seed
# Check the exact run names first:  ls runs
# On a cluster, submit ONE variant per job instead of looping serially.
set -euo pipefail
if [ "$1" = "beauty" ]; then
  RUNS=(beauty1_id/proxyrca beauty1_text/proxyrca beauty1_image/proxyrca beauty1_fusion/proxyrca gated_ID/proxyrca gated_threeway/proxyrca)
  SEEDS="1,2,3"; EPOCHS=200
else
  RUNS=(micro_id/proxyrca micro_text/proxyrca micro_image/proxyrca micro_fusion/proxyrca gated_ID/proxyrca gated_threeway/proxyrca)
  SEEDS="1"; EPOCHS=100
fi
for r in "${RUNS[@]}"; do
  python tune_carca.py "$r" --preset "$1"
  python make_carca_tuned_run.py "$r" --epochs "$EPOCHS" --seeds "$SEEDS"
  for s in ${SEEDS//,/ }; do python entry.py "${r}_final_s${s}"; done
done
