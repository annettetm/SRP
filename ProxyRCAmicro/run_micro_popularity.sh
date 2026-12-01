#!/bin/bash
#SBATCH --job-name=MICRO_POP
#SBATCH --output=late_fusion/popularity_analysis/popularity_%j.out
#SBATCH --error=late_fusion/popularity_analysis/popularity_%j.err
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpu-212

set -euo pipefail
cd /home/mathew/SRP/ProxyRCAmicro


PROJECT_ROOT="/home/mathew/SRP/ProxyRCAmicro"

cd "$PROJECT_ROOT"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca

# Create output directory
mkdir -p late_fusion/popularity_analysis

echo "========================================"
echo "MICRO POPULARITY ANALYSIS"
echo "========================================"
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "Project: $PROJECT_ROOT"

# Activate the same environment used for your experiments.
# Uncomment and adjust if you normally use a dedicated conda environment.
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate YOUR_ENVIRONMENT

echo "Starting popularity analysis..."

python -u late_fusion/micro_popularity_analysis.py

echo "========================================"
echo "ANALYSIS COMPLETED"
echo "========================================"
echo "Results: late_fusion/popularity_analysis/"
