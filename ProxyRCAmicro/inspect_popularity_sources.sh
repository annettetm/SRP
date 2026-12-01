#!/bin/bash
#SBATCH --job-name=CHECK
#SBATCH --output=logs/CHECK%j.log
#SBATCH --error=logs/CHECK%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=TEST

        set -euo pipefail

# Run from /home/mathew/SRP/ProxyRCAmicro
# This gathers the remaining source details needed to write the final
# per-user popularity extraction script safely.

if [[ ! -f "models/carca_gated.py" || ! -f "late_fusion/evaluate_micro_late_fusion.py" ]]; then
    echo "ERROR: Run from /home/mathew/SRP/ProxyRCAmicro"
    exit 1
fi

OUT="popularity_source_details.txt"
: > "$OUT"

{
    echo "=================================================="
    echo "1. CARCA MODEL FORWARD / ITEM ENCODING"
    echo "=================================================="
    grep -n "def forward\\|def _encode_items\\|def calculate_rankers\\|def calculate_forward" \
        models/carca.py models/carca_gated.py solvers/carca.py solvers/base.py || true
    sed -n '1,300p' models/carca.py
    echo
    echo "=================================================="
    echo "2. GATED MODEL COMPLETE"
    echo "=================================================="
    cat models/carca_gated.py
    echo
    echo "=================================================="
    echo "3. GATED SOLVER COMPLETE"
    echo "=================================================="
    cat solvers/carca_gated.pyecho
    echo "=================================================="
    echo "4. GATE WEIGHT ANALYSIS HELPERS"
    echo "=================================================="
    grep -n "def three_way_gate_weights\\|def two_way_gate_weights\\|def load\\|CarcaGated\\|EvalDataset" \
        gate_weight_analysis.py || true
    sed -n '1,300p' gate_weight_analysis.py
    echo
    echo "=================================================="
    echo "5. LATE FUSION EVALUATOR FUNCTION INDEX"
    echo "=================================================="
    grep -n "^def \\|^class \\|^MODES\\|^NORMALIZATIONS" \
        late_fusion/evaluate_micro_late_fusion.py
    echo
    echo "=================================================="
    echo "6. LATE FUSION EVALUATOR REMAINDER"
    echo "=================================================="
    sed -n '220,760p' late_fusion/evaluate_micro_late_fusion.py
    echo
    echo "=================================================="
    echo "7. STREAM EVALUATOR FUNCTION INDEX AND TEST LOOP"
    echo "=================================================="
    grep -n "^def \\|^class \\|iter_test_rows\\|gated2_results\\|gated3_results" \
        late_fusion/evaluate_micro_late_fusion_stream.py || true
    sed -n '1,420p' late_fusion/evaluate_micro_late_fusion_stream.py
    echo
    echo "=================================================="
    echo "8. EXAMPLE SAVED LATE-GATE JSON STRUCTURE"
    echo "=================================================="
    python - <<'PY'
import json
from pathlib import Path

for seed in (1, 2):
    for name in ("gated2_results.json", "gated3_results.json"):
        path = Path(f"late_fusion/results_final_s{seed}") / name
        print(f"\n--- {path} ---")
        if not path.exists():
            print("NOT FOUND")
            continue
        with path.open() as f:
            data = json.load(f)
        print(json.dumps(data, indent=2)[:14000])
PY
    echo
    echo "=================================================="
    echo "9. CONFIG / CHECKPOINT PATHS FOR BASE MODALITY MODELS"
    echo "=================================================="
    for mode in id image text; do
        dir="runs/micro_${mode}/proxyrca_final_s1"
        echo "--- $dir ---"
        [[ -f "$dir/config-lock.json" ]] && echo "config-lock.json: present" || echo "config-lock.json: MISSING"
        [[ -f "$dir/pths/model.pth" ]] && echo "model.pth: present" || echo "model.pth: MISSING"
    done
} 2>&1 | tee "$OUT"

echo
echo "Saved source details to: $OUT"
