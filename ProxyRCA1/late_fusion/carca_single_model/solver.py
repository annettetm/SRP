import json
import os
import pickle
import shutil

import numpy as np
import torch
from torch import topk

from solvers.base import BaseLWPContrastiveSolver
from solvers.carca import _load_feature_matrix
from tools.metrics import METRIC_NAMES

from .model import CarcaSingleModelLateFusion
from .simple_fusion import (
    MODES,
    calculate_metrics,
    fuse_scores,
    normalize_scores,
    search_weights,
)


def _load_aligned_features(data_root, dataset_prefix, mode, shared_iid2iindex):
    modality_dataset = f"{dataset_prefix}_{mode}"
    modality_dir = os.path.join(data_root, modality_dataset)

    with open(os.path.join(modality_dir, "iid2iindex.pkl"), "rb") as file:
        modality_iid2iindex = pickle.load(file)

    if set(modality_iid2iindex) != set(shared_iid2iindex):
        raise RuntimeError(
            f"Item IDs in {modality_dataset} do not match the shared ID dataset"
        )

    modality_features = _load_feature_matrix(modality_dir, mode)
    shared_features = np.zeros(
        (len(shared_iid2iindex) + 1, modality_features.shape[1]),
        dtype=modality_features.dtype,
    )
    for iid, shared_index in shared_iid2iindex.items():
        modality_index = modality_iid2iindex[iid]
        shared_features[shared_index] = modality_features[modality_index]

    return shared_features


class CarcaSingleModelLateFusionSolver(BaseLWPContrastiveSolver):
    def init_model(self):
        config = self.config
        model_config = config["model"]
        data_dir = os.path.join(
            config["envs"]["DATA_ROOT"],
            config["dataset"],
        )

        with open(os.path.join(data_dir, "iid2iindex.pkl"), "rb") as file:
            iid2iindex = pickle.load(file)
        num_items = len(iid2iindex)

        dataset_prefix, separator, dataset_mode = config["dataset"].rpartition("_")
        if not separator or dataset_mode != "id":
            raise ValueError(
                "The shared interaction dataset must end in '_id' so image and "
                "text feature datasets can be located."
            )
        data_root = config["envs"]["DATA_ROOT"]
        image_features = _load_aligned_features(
            data_root,
            dataset_prefix,
            "image",
            iid2iindex,
        )
        text_features = _load_aligned_features(
            data_root,
            dataset_prefix,
            "text",
            iid2iindex,
        )

        num_known_item = model_config.get("num_known_item")
        if isinstance(num_known_item, float):
            num_known_item = int(num_items * num_known_item)

        self.model = CarcaSingleModelLateFusion(
            num_items=num_items,
            image_features=image_features,
            text_features=text_features,
            icontext_dim=self.train_dataset.icontext_dim,
            hidden_dim=model_config["hidden_dim"],
            num_known_item=num_known_item,
            num_layers=model_config["num_layers"],
            num_heads=model_config["num_heads"],
            dropout_prob=model_config["dropout_prob"],
            random_seed=model_config.get("random_seed"),
            id_emb_dim=model_config.get("id_emb_dim", 64),
            fusion_mode=model_config.get("fusion_mode", "simple"),
        ).to(self.device)

    def calculate_forward(self, batch):
        return self.model(
            batch["profile_tokens"].to(self.device),
            batch["profile_icontexts"].to(self.device),
            batch["extract_tokens"].to(self.device),
            batch["extract_icontexts"].to(self.device),
        )

    def calculate_modality_scores(self, batch):
        return self.model.score_modalities(
            batch["profile_tokens"].to(self.device),
            batch["profile_icontexts"].to(self.device),
            batch["extract_tokens"].to(self.device),
            batch["extract_icontexts"].to(self.device),
        )

    def calculate_loss(self, batch):
        logits = self.calculate_forward(batch)
        labels = batch["label"].to(self.device)
        return self.ce_losser(logits, labels)

    def calculate_rankers(self, batch):
        logits = self.calculate_forward(batch)
        _, rankers = topk(logits, self.max_top_k, dim=1)
        return rankers

    def evaluate_test(self):
        if self.config["model"].get("fusion_mode", "simple") in {
            "gated",
            "gated2",
        }:
            self.logger.info("<evaluate gated fusion on test>")
            return super().evaluate_test()

        self.logger.info("<select static fusion weights on validation>")
        self.set_model_mode("eval")

        valid_score_parts = {mode: [] for mode in MODES}
        valid_label_parts = []
        with torch.no_grad():
            for batch in self.valid_dataloader:
                scores = self.calculate_modality_scores(batch).cpu().numpy()
                for index, mode in enumerate(MODES):
                    valid_score_parts[mode].append(scores[..., index])
                valid_label_parts.append(batch["labels"].cpu().numpy())

        valid_scores = {
            mode: np.concatenate(parts, axis=0)
            for mode, parts in valid_score_parts.items()
        }
        valid_labels = np.concatenate(valid_label_parts, axis=0)
        selected = search_weights(valid_scores, valid_labels)

        self.logger.info(
            "Selected validation fusion: "
            f"normalization={selected['normalization']}, "
            f"weights(id,image,text)={selected['weights']}, "
            f"NDCG@10={selected['metrics']['NDCG@10']:.6f}"
        )

        test_score_rows = {mode: [] for mode in MODES}
        test_label_rows = []
        with torch.no_grad():
            for batch in self.test_dataloader:
                scores = self.calculate_modality_scores(batch).cpu().numpy()
                labels = batch["labels"].cpu().numpy()
                for row_index in range(scores.shape[0]):
                    for index, mode in enumerate(MODES):
                        test_score_rows[mode].append(scores[row_index, :, index])
                    test_label_rows.append(labels[row_index])

        max_candidates = max(len(row) for row in test_label_rows)
        test_labels = np.zeros(
            (len(test_label_rows), max_candidates),
            dtype=np.int64,
        )
        test_scores = {
            mode: np.full(
                (len(test_label_rows), max_candidates),
                -np.inf,
                dtype=np.float32,
            )
            for mode in MODES
        }
        for row_index, label_row in enumerate(test_label_rows):
            width = len(label_row)
            test_labels[row_index, :width] = label_row
            for mode in MODES:
                test_scores[mode][row_index, :width] = test_score_rows[mode][
                    row_index
                ]

        normalized_test_scores = {
            mode: normalize_scores(scores, selected["normalization"])
            for mode, scores in test_scores.items()
        }
        fused_test_scores = fuse_scores(
            normalized_test_scores,
            selected["weights"],
        )
        ks = sorted(self.config["metric"]["ks_test"])
        test_metrics = calculate_metrics(fused_test_scores, test_labels, ks)

        result = {
            **test_metrics,
            "normalization": selected["normalization"],
            "weights": dict(zip(MODES, selected["weights"])),
            "validation_metrics": selected["metrics"],
        }
        with open(os.path.join(self.data_dir, "results_mean.json"), "w") as file:
            json.dump(test_metrics, file)
        with open(
            os.path.join(self.data_dir, "fusion_selection.json"),
            "w",
        ) as file:
            json.dump(result, file, indent=2)

        reports = ["simple late-fusion test metrics:"]
        reports.append("\t".join(["k"] + list(METRIC_NAMES)))
        for k in ks:
            reports.append(
                "\t".join(
                    [
                        str(k),
                        f"{test_metrics[f'Recall@{k}']:.5f}",
                        f"{test_metrics[f'NDCG@{k}']:.5f}",
                    ]
                )
            )
        self.logger.info("\n".join(reports))
        self.logger.info(
            f"Saved test metrics and fusion selection in {self.data_dir}"
        )

    def backup(self):
        source_dir = os.path.dirname(__file__)
        for filename in ("model.py", "simple_fusion.py", "solver.py", "run.py"):
            shutil.copyfile(
                os.path.join(source_dir, filename),
                os.path.join(self.data_dir, filename),
            )
