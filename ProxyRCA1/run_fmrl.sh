#!/bin/bash
#SBATCH --job-name=GRAPH_BEAUTY
#SBATCH --output=logs/GRAPH_BEAUTY%j.log
#SBATCH --error=logs/GRAPH_BEAUTY%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --gres=gpu:1
#SBATCH --nodelist=stud-000

echo "Starting GRAPH run"
cd /home/mathew/SRP/ProxyRCA1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
srun python gate_weight_analysis.py runs/gated_ID runs/gated_threeway late_fusion/results/gated2_results.json late_fusion/results/gated3_results.json #  python jobs require the srun command to work
echo "The batch script ends."
