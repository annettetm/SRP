import copy
import json
import os
import sys

from entry import ROOT, RUNS, default_config, update_dict_diff

# usage: python make_tuned_run.py <base_run> <tuning_run> <new_run> <epochs> [seed]
base_run, tuning_run, new_run, epochs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else None

with open(os.path.join(ROOT, RUNS, tuning_run, 'best_params.json')) as fp:
    best = json.load(fp)['best_params']

# full config = entry.py defaults + the base run's overrides (same as tune_missrec.build_config)
config = copy.deepcopy(default_config)
with open(os.path.join(ROOT, RUNS, base_run, 'config.json')) as fp:
    update_dict_diff(config, json.load(fp))

config['name'] = new_run
config['run_dir'] = os.path.join(ROOT, RUNS, new_run)
config['train']['epoch'] = epochs
config['train']['optimizer']['lr'] = best['lr']
config['model']['hidden_dropout_prob'] = best['hidden_dropout_prob']
config['model']['gamma'] = best['gamma']
config['model']['temperature'] = best['temperature']
config['model']['interest_ratio'] = best['interest_ratio']
config['model']['n_layers'] = best['n_layers']
if seed is not None:
    # the seed is read from both sections (see solvers/missrec.py and base.py)
    config['model']['random_seed'] = seed
    config['dataloader']['random_seed'] = seed

os.makedirs(config['run_dir'], exist_ok=True)
with open(os.path.join(config['run_dir'], 'config.json'), 'w') as fp:
    json.dump(config, fp, indent=4)
print('wrote', os.path.join(config['run_dir'], 'config.json'))
print('settings:', best)