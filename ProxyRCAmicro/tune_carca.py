"""
CARCA tuner for ProxyRCA1 (Beauty) and ProxyRCAmicro (Microlens). Apply full_catalog_valid.patch first.

Why this exists (vs tune.py / tune1.py):
  * validation score now predicts the test score (full-catalogue ranking on Beauty; fixed
    1000-negative ranking on Microlens) instead of 100 re-drawn negatives
  * trial 0 is your UNTUNED default config -> tuning can never end up worse than it
  * small search box around the defaults
  * NO test run inside trials (the old solve() ran the full-catalogue test, batch_size=1, at the
    end of every trial)
  * Microlens: train on a fixed user subsample, validate on a fixed user subsample,
    prune clearly-losing trials early (Optuna median pruner)

usage:
  python tune_carca.py beauty1_fusion/proxyrca --preset beauty
  python tune_carca.py micro_fusion/proxyrca   --preset micro
Any preset value can be overridden, e.g.  --preset micro --train_users 10000 --epochs 20
"""
import os
import copy
import json
import random
import signal
import argparse

import optuna

from entry import ROOT, RUNS, default_config, update_dict_diff
from solvers import *  # noqa: F401,F403


HEAD_OPTIONS = [(128, 2), (256, 2), (256, 4), (512, 4)]

PRESETS = {
    'beauty': dict(n_trials=30, epochs=100, every=5, train_users=0,
                   valid_users=5000, valid_full=True, valid_negatives=100,
                   neg_choices=[100, 200, 400], batch_choices=[64, 128], prune=False),
    'micro': dict(n_trials=25, epochs=30, every=5, train_users=20000,
                  valid_users=2000, valid_full=False, valid_negatives=1000,
                  neg_choices=[100, 200], batch_choices=[128], prune=True),
}

DEFAULTS = {
    'lr': 1e-4,
    'weight_decay': 1e-2,
    'hidden_dim_num_heads_idx': 1,        # (256, 2)
    'num_layers': 1,
    'dropout_prob': 0.1,
    'train_num_negatives': 100,
    'batch_size': 128,
}


class TrialTimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TrialTimeoutError("Trial exceeded time limit")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('base_run', type=str, help="e.g. beauty1_fusion/proxyrca, micro_id/proxyrca")
    p.add_argument('--preset', choices=list(PRESETS), required=True)
    p.add_argument('--n_trials', type=int)
    p.add_argument('--epochs', type=int)
    p.add_argument('--every', type=int, help="validate every N epochs")
    p.add_argument('--train_users', type=int, help="train on a fixed random subset of users (0 = all)")
    p.add_argument('--valid_users', type=int, help="validate on a fixed random subset of users")
    p.add_argument('--valid_negatives', type=int, help="fixed negatives per user when not full ranking")
    p.add_argument('--trial_timeout', type=int, default=6 * 3600)
    p.add_argument('--seed', type=int, default=12345)
    args = p.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    return args


def build_config(trial, base_run_name, tune_run_name, args):
    config = copy.deepcopy(default_config)
    parts = base_run_name.split('/')
    for i in range(1, len(parts) + 1):
        path = os.path.join(ROOT, RUNS, '/'.join(parts[:i]), 'config.json')
        if os.path.isfile(path):
            with open(path) as fp:
                update_dict_diff(config, json.load(fp))

    config['train']['epoch'] = args.epochs
    config['train']['every'] = args.every
    config['train']['valid_batch_size'] = 16
    D = config['dataloader']
    D['valid_full_ranking'] = bool(args.valid_full)
    D['valid_num_negatives'] = args.valid_negatives
    D['valid_max_users'] = args.valid_users

    config['train']['optimizer']['lr'] = trial.suggest_float('lr', 5e-5, 5e-4, log=True)
    config['train']['optimizer']['weight_decay'] = trial.suggest_categorical(
        'weight_decay', [1e-3, 1e-2, 5e-2])
    idx = trial.suggest_categorical('hidden_dim_num_heads_idx', list(range(len(HEAD_OPTIONS))))
    config['model']['hidden_dim'], config['model']['num_heads'] = HEAD_OPTIONS[idx]
    config['model']['num_layers'] = trial.suggest_categorical('num_layers', [1, 2])
    config['model']['dropout_prob'] = trial.suggest_float('dropout_prob', 0.05, 0.4)
    D['train_num_negatives'] = trial.suggest_categorical('train_num_negatives', args.neg_choices)
    config['train']['batch_size'] = trial.suggest_categorical('batch_size', args.batch_choices)

    name = f"{tune_run_name}/trial_{trial.number}"
    config['name'] = name
    config['run_dir'] = os.path.join(ROOT, RUNS, name)
    return config


if __name__ == '__main__':
    args = parse_args()
    tune_run_name = f"{args.base_run}_tuning_fullvalid"

    def objective(trial):
        config = build_config(trial, args.base_run, tune_run_name, args)
        solver = globals()[config['solver']](config)

        # fixed training-user subsample (same users in every trial)
        td = solver.train_dataset
        if args.train_users and len(td.uindices) > args.train_users:
            td.uindices = random.Random(0).sample(sorted(td.uindices), args.train_users)

        # never run the (very slow) full-catalogue test inside a trial
        solver.solve_test = lambda: None
        solver.summarize = lambda tdo: None

        # report to Optuna after every validation and prune clear losers
        orig_valid = solver.solve_valid

        def solve_valid(epoch):
            orig_valid(epoch)
            if args.prune and epoch > 0 and solver.best_score is not None:
                trial.report(solver.best_score, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        solver.solve_valid = solve_valid

        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(args.trial_timeout)
        try:
            solver.solve()
        except TrialTimeoutError:
            raise optuna.TrialPruned()
        finally:
            signal.alarm(0)
        return solver.best_score

    pruner = (optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=2 * args.every)
              if args.prune else optuna.pruners.NopPruner())
    study = optuna.create_study(
        direction='maximize', pruner=pruner,
        sampler=optuna.samplers.TPESampler(multivariate=True, seed=args.seed),
    )
    study.enqueue_trial(DEFAULTS)       # trial 0 = untuned baseline (never pruned: runs first)
    study.optimize(objective, n_trials=args.n_trials, catch=(Exception,))

    done = [t for t in study.trials if t.value is not None]
    base = study.trials[0].value
    print("untuned default valid NDCG@10:", base)
    print("best tuned      valid NDCG@10:", study.best_value, study.best_params)
    if study.best_trial.number == 0:
        print("-> nothing beat the defaults on validation: KEEP THE UNTUNED CONFIG for this row.")

    out_dir = os.path.join(ROOT, RUNS, tune_run_name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'best_params.json'), 'w') as fp:
        json.dump({'base_run': args.base_run, 'preset': args.preset,
                   'untuned_valid': base, 'best_valid': study.best_value,
                   'best_trial': study.best_trial.number,
                   'completed_trials': len(done),
                   'best_params': study.best_params}, fp, indent=4)