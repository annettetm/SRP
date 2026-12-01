#!/bin/bash
#SBATCH --job-name=CHECK
#SBATCH --output=logs/CHECK%j.log
#SBATCH --error=logs/CHECK%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=TEST


set -u
cd /home/mathew/SRP/ProxyRCAmicro || exit 1

echo "=================================================="
echo " CORRECT FOUR GATING EXPERIMENTS"
echo "=================================================="

echo
echo "========== 1. EARLY GATING FINAL CONFIGS =========="

for method in gated_ID gated_threeway; do
    echo
    echo "######## $method ########"

    for seed in 1 2 3; do
        DIR="runs/${method}/proxyrca_final_s${seed}"

        echo
        echo "----- SEED $seed: $DIR -----"

        for file in config.json config-lock.json data/meta.json data/results_mean.json; do
            if [ -f "$DIR/$file" ]; then
                echo
                echo "### $file"
                cat "$DIR/$file"
            fi
        done

        echo
        echo "### CHECKPOINTS"
        find "$DIR/pths" -maxdepth 1 -type f \
            -printf "%f (%s bytes)\n" 2>/dev/null
    done
done

echo
echo "========== 2. LATE FUSION S3 FILES =========="

find late_fusion/results_final_s3 \
     late_fusion/scores_final_s3 \
     -maxdepth 2 -type f -printf "%p (%s bytes)\n" 2>/dev/null | sort

echo
echo "========== 3. LATE FUSION EVALUATION CODE =========="

grep -RInE \
"per_user_test|np\.savez|rank_id|weights_gated|gated2_results|gated3_results|projection_weight|test_metrics" \
--include="*.py" \
--exclude-dir="__pycache__" \
--exclude-dir=".git" \
late_fusion 2>/dev/null | head -300

echo
echo "========== 4. EARLY GATING MODEL AND EVALUATION CODE =========="

grep -RInE \
"gated_ID|gated_threeway|gate|gating|test|evaluate|predict|np\.savez" \
--include="*.py" \
--exclude-dir="__pycache__" \
--exclude-dir=".git" \
models trainers solvers . 2>/dev/null | head -300

echo
echo "========== 5. EARLY GATING SOURCE FILES =========="

find . -maxdepth 4 -type f -name "*.py" \
    ! -path "./.git/*" | sort

echo
echo "=================================================="
echo " INSPECTION COMPLETE"
echo "=================================================="
