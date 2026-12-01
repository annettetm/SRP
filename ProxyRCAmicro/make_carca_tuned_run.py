import os
import copy
import json
import argparse

from entry import ROOT, RUNS, default_config, update_dict_diff

HEAD_OPTIONS = [(128, 2), (256, 2), (256, 4), (512, 4)]

p = argparse.ArgumentParser()
p.add_argument('base_run')
p.add_argument('--epochs', type=int, default=200, help="use ~100 for micro")
p.add_argument('--seeds', type=str, default='1,2,3', help="micro: 1 seed is enough (huge test set)")
args = p.parse_args()

tune_dir = os.path.join(ROOT, RUNS, f"{args.base_run}_tuning_fullvalid")
with open(os.path.join(tune_dir, 'best_params.json')) as fp:
    _bp = json.load(fp)
best = _bp['best_params']
preset = _bp.get('preset', 'beauty')

base = copy.deepcopy(default_config)
parts = args.base_run.split('/')
for i in range(1, len(parts) + 1):
    path = os.path.join(ROOT, RUNS, '/'.join(parts[:i]), 'config.json')
    if os.path.isfile(path):
        with open(path) as fp:
            update_dict_diff(base, json.load(fp))

for seed in [int(s) for s in args.seeds.split(',')]:
    cfg = copy.deepcopy(base)
    name = f"{args.base_run}_final_s{seed}"
    cfg['name'] = name
    cfg['run_dir'] = os.path.join(ROOT, RUNS, name)
    cfg['train']['epoch'] = args.epochs
    cfg['train']['optimizer']['lr'] = best['lr']
    cfg['train']['optimizer']['weight_decay'] = best['weight_decay']
    cfg['train']['batch_size'] = best['batch_size']
    cfg['model']['hidden_dim'], cfg['model']['num_heads'] = HEAD_OPTIONS[best['hidden_dim_num_heads_idx']]
    cfg['model']['num_layers'] = best['num_layers']
    cfg['model']['dropout_prob'] = best['dropout_prob']
    cfg['dataloader']['train_num_negatives'] = best['train_num_negatives']
    cfg['train']['valid_batch_size'] = 16
    if preset == 'micro':
        # same validation protocol as tuning; stop when 4 validations (20 epochs) bring no gain
        cfg['dataloader']['valid_full_ranking'] = False
        cfg['dataloader']['valid_num_negatives'] = 1000
        cfg['dataloader']['valid_max_users'] = 2000
        cfg['train']['every'] = 5
        cfg['train']['patience'] = 4
    else:
        cfg['dataloader']['valid_full_ranking'] = True
        cfg['dataloader']['valid_max_users'] = 5000
        cfg['train']['every'] = 5
        cfg['train']['patience'] = 6
    cfg['dataloader']['random_seed'] = seed
    cfg['model']['random_seed'] = seed
    os.makedirs(cfg['run_dir'], exist_ok=True)
    with open(os.path.join(cfg['run_dir'], 'config.json'), 'w') as fp:
        json.dump(cfg, fp, indent=4)
    print('wrote', os.path.join(cfg['run_dir'], 'config.json'))