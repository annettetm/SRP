#!/bin/bash
#SBATCH --job-name=micro_branch_ablation
#SBATCH --chdir=/home/mathew/SRP/ProxyRCAmicro
#SBATCH --output=/home/mathew/SRP/ProxyRCAmicro/logs/micro_branch_ablation_%A_%a.out
#SBATCH --error=/home/mathew/SRP/ProxyRCAmicro/logs/micro_branch_ablation_%A_%a.err
#SBATCH --partition=STUD
#SBATCH --nodelist=stud-000
#SBATCH --gres=gpu:2070:1
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=20G
#SBATCH --time=24:00:00
#SBATCH --array=1

set -euo pipefail
cd /home/mathew/SRP/ProxyRCAmicro
source /home/mathew/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

script=/home/mathew/SRP/ProxyRCAmicro/late_fusion/evaluate_micro_modality_ablation_v4.py
printf '%s  %s\n' '52d247f127886fe6019a11e058ecc0b5730557f863fc0d163bd7e628e4dcb9e5' "$script" | sha256sum --check
case "${1:---check-only}" in
    --check-only)
        srun --ntasks=1 python -u -B "$script" --check-only
        ;;
    --run)
        seed="${SLURM_ARRAY_TASK_ID:?Array task ID is required}"
        case "$seed" in 1|2|3) ;; *) echo "Invalid seed: $seed" >&2; exit 2 ;; esac
        export PYTHONHASHSEED="$seed"
        srun --ntasks=1 python -u -B "$script" --seed "$seed" --run
        ;;
    --summarize)
        srun --ntasks=1 python -u -B "$script" --summarize
        ;;
    *)
        echo "Expected --check-only, --run or --summarize" >&2
        exit 2
        ;;
esac
