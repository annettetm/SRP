import argparse
import copy
import gc
import json
import signal
from datetime import datetime
from pathlib import Path

import optuna
import torch

import solvers
from entry import ROOT
from late_fusion import evaluate_beauty_late_fusion as evaluator


HEAD_OPTIONS = [
    (128, 1), (128, 2), (128, 4),
    (256, 1), (256, 2), (256, 4),
    (512, 1), (512, 2), (512, 4),
    (90, 1), (90, 2), (90, 3), (90, 5),
    (450, 1), (450, 2), (450, 3), (450, 5),
]


class TrialTimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TrialTimeoutError("Trial exceeded time limit")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Tune CARCA training hyperparameters for the Beauty ID/image/text "
            "models using late-fusion validation NDCG@10."
        )
    )
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="training epochs for each modality model per trial",
    )
    parser.add_argument(
        "--trial_timeout",
        type=int,
        default=4 * 3600,
        help="maximum seconds for training and evaluating one trial",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(ROOT) / "runs" / "late_fusion_tuning",
    )
    return parser.parse_args()


def suggest_model_params(trial):
    head_idx = trial.suggest_categorical(
        "hidden_dim_num_heads_idx",
        list(range(len(HEAD_OPTIONS))),
    )
    hidden_dim, num_heads = HEAD_OPTIONS[head_idx]
    return {
        "lr": trial.suggest_float("lr", 1e-6, 1e-3, log=True),
        "weight_decay": trial.suggest_categorical(
            "weight_decay",
            [0.0, 1e-5, 1e-4, 1e-3],
        ),
        "hidden_dim": hidden_dim,
        "num_heads": num_heads,
        "num_layers": trial.suggest_categorical(
            "num_layers",
            [1, 2, 3, 4, 5],
        ),
        "dropout_prob": trial.suggest_float("dropout_prob", 0.0, 0.5),
        "num_proxy_item": trial.suggest_categorical(
            "num_proxy_item",
            [64, 128, 256],
        ),
    }


def build_trial_config(base_config, mode, params, epochs, run_dir):
    config = copy.deepcopy(base_config)
    config["train"]["epoch"] = epochs
    config["train"]["optimizer"]["lr"] = params["lr"]
    config["train"]["optimizer"]["weight_decay"] = params["weight_decay"]
    config["model"]["hidden_dim"] = params["hidden_dim"]
    config["model"]["num_heads"] = params["num_heads"]
    config["model"]["num_layers"] = params["num_layers"]
    config["model"]["dropout_prob"] = params["dropout_prob"]
    config["model"]["num_proxy_item"] = params["num_proxy_item"]
    config["model"]["feature_mode"] = mode
    config["name"] = str(run_dir)
    config["run_dir"] = str(run_dir)
    return config


def train_trial_models(base_configs, params, epochs, trial_dir):
    run_dirs = {}
    for mode in evaluator.MODES:
        run_dir = trial_dir / f"beauty1_{mode}"
        run_dir.mkdir(parents=True, exist_ok=True)
        config = build_trial_config(
            base_configs[mode],
            mode,
            params,
            epochs,
            run_dir,
        )
        with (run_dir / "config-lock.json").open("w") as file:
            json.dump(config, file, indent=2)

        solver_class = getattr(solvers, config["solver"])
        solver = solver_class(config)
        solver.solve()
        print(
            f"Trial model {mode}: "
            f"best validation score={solver.best_score}"
        )
        del solver
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        run_dirs[mode] = run_dir
    return run_dirs


def collect_aligned_scores(target, device, run_dirs):
    scores = {}
    metadata = None
    for mode in evaluator.MODES:
        mode_scores, mode_metadata = evaluator.collect_scores(
            mode,
            target,
            device,
            metadata,
            run_dir=run_dirs[mode],
        )
        if metadata is None:
            metadata = mode_metadata
        scores[mode] = mode_scores
    return scores, metadata


def main():
    args = parse_args()
    if args.n_trials < 1:
        raise ValueError("--n_trials must be at least 1")
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.trial_timeout < 1:
        raise ValueError("--trial_timeout must be at least 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Late-fusion model tuning requires a CUDA GPU")

    base_configs = {
        mode: copy.deepcopy(evaluator.load_config(mode))
        for mode in evaluator.MODES
    }
    study_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    trial_artifacts = {}

    def objective(trial):
        params = suggest_model_params(trial)
        trial_dir = (
            args.output_dir
            / "trials"
            / study_id
            / f"trial_{trial.number}"
        )
        run_dirs = train_trial_models(
            base_configs,
            params,
            args.epochs,
            trial_dir,
        )

        valid_scores, valid_metadata = collect_aligned_scores(
            "valid",
            device,
            run_dirs,
        )
        fusion = evaluator.search_weights(
            valid_scores,
            valid_metadata["labels"],
        )
        trial.set_user_attr("fusion_normalization", fusion["normalization"])
        trial.set_user_attr("fusion_weights", list(fusion["weights"]))
        trial.set_user_attr("validation_metrics", fusion["metrics"])
        trial_artifacts[trial.number] = {
            "run_dirs": {
                mode: str(path)
                for mode, path in run_dirs.items()
            },
            "fusion": fusion,
        }
        return fusion["metrics"]["NDCG@10"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=12345),
    )

    def timed_objective(trial):
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(args.trial_timeout)
        try:
            return objective(trial)
        except TrialTimeoutError:
            print(
                f"Trial {trial.number} timed out after "
                f"{args.trial_timeout}s; pruning."
            )
            raise optuna.TrialPruned()
        finally:
            signal.alarm(0)

    study.optimize(timed_objective, n_trials=args.n_trials, catch=(Exception,))
    if not any(trial.value is not None for trial in study.trials):
        raise RuntimeError("No tuning trials completed successfully")

    best_trial = study.best_trial
    best_artifacts = trial_artifacts[best_trial.number]
    best_fusion = best_artifacts["fusion"]
    best_run_dirs = {
        mode: Path(path)
        for mode, path in best_artifacts["run_dirs"].items()
    }

    print("Collecting test scores for the best validation trial...")
    test_scores, test_metadata = collect_aligned_scores(
        "test",
        device,
        best_run_dirs,
    )
    normalized_test_scores = {
        mode: evaluator.normalize_scores(scores, best_fusion["normalization"])
        for mode, scores in test_scores.items()
    }
    fused_test_scores = evaluator.fuse_scores(
        normalized_test_scores,
        best_fusion["weights"],
    )
    test_metrics = evaluator.calculate_metrics(
        fused_test_scores,
        test_metadata["labels"],
        evaluator.KS_TEST,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "study_id": study_id,
        "selection_rule": "maximize late-fusion validation NDCG@10",
        "best_trial": best_trial.number,
        "epochs_per_model": args.epochs,
        "best_params": dict(best_trial.params),
        "decoded_model_params": {
            **dict(best_trial.params),
            "hidden_dim": HEAD_OPTIONS[
                best_trial.params["hidden_dim_num_heads_idx"]
            ][0],
            "num_heads": HEAD_OPTIONS[
                best_trial.params["hidden_dim_num_heads_idx"]
            ][1],
        },
        "model_run_dirs": best_artifacts["run_dirs"],
        "fusion_normalization": best_fusion["normalization"],
        "fusion_weights": {
            mode: float(weight)
            for mode, weight in zip(
                evaluator.MODES,
                best_fusion["weights"],
            )
        },
        "validation_metrics": best_fusion["metrics"],
        "test_metrics": test_metrics,
    }
    result_path = args.output_dir / "best_params.json"
    temporary_path = result_path.with_suffix(".json.tmp")
    with temporary_path.open("w") as file:
        json.dump(result, file, indent=2)
    temporary_path.replace(result_path)

    print(f"Best model params: {result['decoded_model_params']}")
    print(f"Best fusion params: {result['fusion_normalization']}, "
          f"{result['fusion_weights']}")
    print(f"Best validation NDCG@10: {study.best_value:.6f}")
    print(f"Test metrics: {test_metrics}")
    print(f"Saved tuning results: {result_path}")
    print(f"Best trial models: {best_artifacts['run_dirs']}")


if __name__ == "__main__":
    main()
