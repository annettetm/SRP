#!/bin/bash
#SBATCH --job-name=LATE_MICRO
#SBATCH --output=logs/LATE_MICRO%j.log
#SBATCH --error=logs/LATE_MICRO%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpu-211

# usage (AFTER the micro_id, micro_image and micro_text final runs have finished):
#   cd /home/mathew/SRP/ProxyRCAmicro && mkdir -p logs && sbatch run_late_micro.sh
# Needs:  late_fusion/run_late_fusion_stream_seed.py  and  aggregate_seeds.py  (newest versions)
# Runs your STREAMING evaluator (memory-safe) on the tuned seed-1 models and adds the equal-weight
# result in the same test pass. Everything goes to late_fusion/results_final_s1 and scores_final_s1;
# your existing late_fusion/results is not touched.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCAmicro
source ~/miniconda3/etc/profile.d/conda.sh
conda activate proxyrca
export PYTHONDONTWRITEBYTECODE=1

echo "--- finals present?"
ls -d runs/micro_id/proxyrca_final_s1 runs/micro_image/proxyrca_final_s1 runs/micro_text/proxyrca_final_s1

srun python -u -B late_fusion/run_late_fusion_stream_seed.py --seed 1

echo "=============== averaged table ==============="
srun python -B aggregate_seeds.py micro --metrics NDCG@10,Recall@10,NDCG@20,Recall@20
echo "The batch script ends."