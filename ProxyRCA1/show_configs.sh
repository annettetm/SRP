#!/bin/bash
#SBATCH --job-name=SHOW_CONFIGS
#SBATCH --output=logs/SHOW_CONFIGS%j.log
#SBATCH --error=logs/SHOW_CONFIGS%j.err
#SBATCH --mail-user=annettemathew2002@gmail.com
#SBATCH --mail-type=ALL
#SBATCH --partition=STUD
#SBATCH --nodelist=gpu-211

# usage: cd /home/mathew/SRP/ProxyRCA1 && mkdir -p logs && sbatch show_configs.sh
# Read-only. Prints (1) what the new tuner decided per variant, (2) the hyperparameters stored in the
# existing runs/<base>/proxyrca/config.json (the folder my table calls "untuned"), (3) the final-run config.

echo "This is a test echo"
cd /home/mathew/SRP/ProxyRCA1
KEYS='"(lr|weight_decay|hidden_dim|num_heads|num_layers|dropout_prob|train_num_negatives|batch_size|epoch|patience|sequence_len|random_seed|id_emb_dim|temperature)"'
for r in beauty1_id beauty1_text beauty1_image beauty1_fusion gated_ID gated_threeway; do
  echo; echo "################ $r"
  echo "--- tuner decision: runs/$r/proxyrca_tuning_fullvalid/best_params.json"
  srun cat runs/$r/proxyrca_tuning_fullvalid/best_params.json 2>&1
  echo "--- existing 'proxyrca' config (hyperparameters only)"
  srun grep -E "$KEYS" runs/$r/proxyrca/config.json 2>&1
  echo "--- final run s1 config (hyperparameters only)"
  srun grep -E "$KEYS" runs/$r/proxyrca_final_s1/config.json 2>&1
done
echo "The batch script ends."