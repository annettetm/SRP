import os
import json
import copy
import signal
import argparse
import optuna

from entry import ROOT, RUNS, default_config, update_dict_diff
from solvers import *  # noqa: F401,F403


class TrialTimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TrialTimeoutError("Trial exceeded time limit")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('base_run', type=str, help="e.g. beauty1_missrec_paper")
    parser.add_argument('--n_trials', type=int, default=2, help="trials run by this job")
    parser.add_argument('--epochs', type=int, default=50, help="training epochs per trial")
    parser.add_argument('--trial_timeout', type=int, default=4 * 3600,
                        help="max seconds per trial before it's cancelled (default: 4 hours)")
    return parser.parse_args()


def build_config(trial, base_run_name, tune_run_name, epochs):
    config = copy.deepcopy(default_config)

    p = os.path.join(ROOT, RUNS, base_run_name, 'config.json')
    with open(p) as fp:
        update_dict_diff(config, json.load(fp))

    config['train']['epoch'] = epochs

    # optimizer (same range as the CARCA study)
    config['train']['optimizer']['lr'] = trial.suggest_float('lr', 1e-5, 1e-3, log=True)

    # MISSRec model settings
    config['model']['hidden_dropout_prob'] = trial.suggest_categorical('hidden_dropout_prob', [0.1, 0.2, 0.3, 0.4, 0.5])
    config['model']['gamma'] = trial.suggest_float('gamma', 0.01, 1.0, log=True)
    config['model']['temperature'] = trial.suggest_categorical('temperature', [0.05, 0.07, 0.1, 0.2])
    config['model']['interest_ratio'] = trial.suggest_categorical('interest_ratio', [0.25, 0.5, 0.75])
    config['model']['n_layers'] = trial.suggest_categorical('n_layers', [2, 4])

    trial_name = f"{tune_run_name}/trial_{trial.number}"
    config['name'] = trial_name
    config['run_dir'] = os.path.join(ROOT, RUNS, trial_name)

    return config


if __name__ == '__main__':
    args = parse_args()
    base_run_name = args.base_run
    tune_run_name = f"{base_run_name}_tuning"

    out_dir = os.path.join(ROOT, RUNS, tune_run_name)
    os.makedirs(out_dir, exist_ok=True)

    # shared study file, so parallel jobs (one per GPU) take different trial numbers
    storage = f"sqlite:///{os.path.join(out_dir, 'study.db')}"
    study = optuna.create_study(
        study_name=tune_run_name,
        storage=storage,
        direction='maximize',
        load_if_exists=True,
    )

    def objective(trial):
        config = build_config(trial, base_run_name, tune_run_name, args.epochs)
        solver_class = globals()[config['solver']]
        solver = solver_class(config)

        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(args.trial_timeout)
        try:
            solver.solve()
        except TrialTimeoutError:
            print(f"Trial {trial.number} timed out after {args.trial_timeout}s — cancelling and moving on.")
            raise optuna.TrialPruned()
        finally:
            signal.alarm(0)

        return solver.best_score

    study.optimize(objective, n_trials=args.n_trials, catch=(Exception,))

    finished = [t for t in study.trials if t.value is not None]
    print(f"Finished trials so far: {len(finished)} of {len(study.trials)}")
    if finished:
        best = study.best_trial
        print("Best params:", best.params)
        print("Best valid score:", best.value)
        with open(os.path.join(out_dir, 'best_params.json'), 'w') as fp:
            json.dump({
                'base_run': base_run_name,
                'epochs': args.epochs,
                'best_trial': best.number,
                'best_params': best.params,
                'best_value': best.value,
            }, fp, indent=4)
