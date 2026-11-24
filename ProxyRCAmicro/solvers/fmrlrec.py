
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint

from datasets import EvalDataset
from tools.utils import (
    init_eval_dataloader,
    init_train_dataloader,
)

from solvers.base import BaseSolver
from models.fmrlrec import FMRLRec


# ============================================================
# Feature loading
# ============================================================

def load_item_features(data_root, dataset_name, num_items):
    """
    Load iid2ifeature.pkl and align features using iid2iindex.pkl.

    Expected:
        iid2iindex.pkl: original item ID -> item index
        iid2ifeature.pkl: original item ID -> feature vector

    The returned matrix has:
        row 0: padding
        row 1..N: item indices 1..N
    """

    dataset_dir = os.path.join(data_root, dataset_name)

    index_path = os.path.join(
        dataset_dir,
        "iid2iindex.pkl"
    )

    feature_path = os.path.join(
        dataset_dir,
        "iid2ifeature.pkl"
    )

    if not os.path.isfile(index_path):
        raise FileNotFoundError(index_path)

    if not os.path.isfile(feature_path):
        raise FileNotFoundError(feature_path)

    with open(index_path, "rb") as fp:
        iid2iindex = pickle.load(fp)

    with open(feature_path, "rb") as fp:
        iid2ifeature = pickle.load(fp)

    if len(iid2iindex) != num_items:
        raise ValueError(
            f"{dataset_name}: found {len(iid2iindex)} items "
            f"in iid2iindex.pkl, but expected {num_items}."
        )

    # Case 1: features are stored as a dictionary:
    # original item ID -> feature vector.
    if isinstance(iid2ifeature, dict):

        first_feature = next(iter(iid2ifeature.values()))

        feature_dim = np.asarray(first_feature).size

        feature_matrix = np.zeros(
            (num_items + 1, feature_dim),
            dtype=np.float32
        )

        for iid, iindex in iid2iindex.items():

            if iid not in iid2ifeature:
                raise KeyError(
                    f"Item {iid} is missing from "
                    f"{feature_path}"
                )

            feature = np.asarray(
                iid2ifeature[iid],
                dtype=np.float32
            ).reshape(-1)

            if feature.size != feature_dim:
                raise ValueError(
                    f"Inconsistent feature dimension in "
                    f"{feature_path} for item {iid}."
                )

            feature_matrix[iindex] = feature

    # Case 2: features are already stored as a matrix.
    # In this case, rows must already follow item-index order.
    else:

        feature_array = np.asarray(
            iid2ifeature,
            dtype=np.float32
        )

        if feature_array.ndim != 2:
            raise ValueError(
                f"{feature_path} must contain a dictionary "
                f"or a 2D feature matrix. "
                f"Received shape: {feature_array.shape}"
            )

        if feature_array.shape[0] == num_items:
            feature_matrix = np.zeros(
                (num_items + 1, feature_array.shape[1]),
                dtype=np.float32
            )

            feature_matrix[1:] = feature_array

        elif feature_array.shape[0] == num_items + 1:
            feature_matrix = feature_array.copy()
            feature_matrix[0] = 0.0

        else:
            raise ValueError(
                f"Unexpected number of rows in {feature_path}. "
                f"Expected {num_items} or {num_items + 1}, "
                f"received {feature_array.shape[0]}."
            )

    feature_matrix[0] = 0.0

    return torch.tensor(
        feature_matrix,
        dtype=torch.float32
    )


# ============================================================
# Training dataset
# ============================================================

class FMRLRecTrainDataset(Dataset):
    """
    Creates next-item training sequences.

    Original user sequence:
        [i1, i2, i3, i4, i5]

    Model input:
        [i1, i2, i3, i4]

    Targets:
        [i2, i3, i4, i5]

    Sequences are truncated and left-padded to sequence_len.
    """

    def __init__(
        self,
        data_root,
        dataset_name,
        sequence_len
    ):
        self.sequence_len = sequence_len

        dataset_dir = os.path.join(
            data_root,
            dataset_name
        )

        train_path = os.path.join(
            dataset_dir,
            "uindex2urows_train.pkl"
        )

        with open(train_path, "rb") as fp:
            self.uindex2urows = pickle.load(fp)

        self.samples = []

        for uindex, urows in self.uindex2urows.items():

            if len(urows) < 2:
                continue

            # Keep at most sequence_len + 1 items.
            # One extra item is needed for the next-item target.
            item_indices = [
                int(iindex)
                for iindex, _, _ in urows
            ]

            item_indices = item_indices[
                -(sequence_len + 1):
            ]

            inputs = item_indices[:-1]
            targets = item_indices[1:]

            padding_len = sequence_len - len(inputs)

            inputs = (
                [0] * padding_len + inputs
            )

            targets = (
                [0] * padding_len + targets
            )

            self.samples.append({
                "profile_tokens": torch.tensor(
                    inputs,
                    dtype=torch.long
                ),
                "target_tokens": torch.tensor(
                    targets,
                    dtype=torch.long
                ),
            })

        if not self.samples:
            raise ValueError(
                f"No valid training sequences found in "
                f"{dataset_name}."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


# ============================================================
# fMRLRec Solver
# ============================================================

class FMRLRecSolver(BaseSolver):

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    def init_dataloader(self):

        C = self.config
        CD = C["dataloader"]

        data_root = C["envs"]["DATA_ROOT"]
        dataset_name = C["dataset"]

        self.train_dataset = FMRLRecTrainDataset(
            data_root=data_root,
            dataset_name=dataset_name,
            sequence_len=CD["sequence_len"]
        )

        self.train_dataloader = init_train_dataloader(
            self.train_dataset,
            C
        )

        self.valid_dataset = EvalDataset(
            name=dataset_name,
            target="valid",
            sequence_len=CD["sequence_len"],
            valid_num_negatives=CD["valid_num_negatives"],
            random_seed=CD["random_seed"]
        )

        self.test_dataset = EvalDataset(
            name=dataset_name,
            target="test",
            sequence_len=CD["sequence_len"]
        )

        self.valid_dataloader = init_eval_dataloader(
            self.valid_dataset,
            C
        )

        self.test_dataloader = init_eval_dataloader(
            self.test_dataset,
            C
        )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    def init_model(self):

        C = self.config
        CM = C["model"]

        data_root = C["envs"]["DATA_ROOT"]

        mode = CM["mode"]

        # Use the ID dataset as the reference for item indices.
        id_dataset = CM.get(
            "id_dataset",
            "micro_id"
        )

        image_dataset = CM.get(
            "image_dataset",
            "micro_image"
        )

        text_dataset = CM.get(
            "text_dataset",
            "micro_text"
        )

        fusion_dataset = CM.get(
            "fusion_dataset",
            "micro_fusion"
        )

        num_items = self.train_dataset.samples[0][
            "profile_tokens"
        ].new_tensor(0).item()

        # Obtain the actual number of items from the dataset mapping.
        index_path = os.path.join(
            data_root,
            C["dataset"],
            "iid2iindex.pkl"
        )

        with open(index_path, "rb") as fp:
            iid2iindex = pickle.load(fp)

        num_items = len(iid2iindex)

        # Load only the feature representations required
        # by the selected experiment.
        id_features = None
        image_features = None
        text_features = None
        fusion_features = None

        if mode in {
            "id",
            "fusion_concat",
            "fusion_add",
            "gated",
            "gated_threeway"
        }:
            id_features = load_item_features(
                data_root,
                id_dataset,
                num_items
            )

        if mode in {"image", "gated_threeway"}:
            image_features = load_item_features(
                data_root,
                image_dataset,
                num_items
            )

        if mode in {"text", "gated_threeway"}:
            text_features = load_item_features(
                data_root,
                text_dataset,
                num_items
            )

        if mode in {
            "fusion_concat",
            "fusion_add",
            "gated"
        }:
            fusion_features = load_item_features(
                data_root,
                fusion_dataset,
                num_items
            )

        self.model = FMRLRec(
            num_items=num_items,
            id_features=id_features,
            image_features=image_features,
            text_features=text_features,
            fusion_features=fusion_features,
            mode=mode,
            hidden_size=CM.get(
                "hidden_size",
                256
            ),
            mrl_hidden_sizes=CM.get(
                "mrl_hidden_sizes",
                [64, 128, 256]
            ),
            num_lru_blocks=CM.get(
                "num_lru_blocks",
                2
            ),
            freeze_features=CM.get(
                "freeze_features",
                True
            ),
            lru_dropout=CM.get(
                "dropout_prob",
                0.1
            ),
            lru_attn_dropout=CM.get(
                "attn_dropout_prob",
                0.1
            ),
            lru_use_bias=CM.get(
                "use_bias",
                False
            ),
            lru_r_min=CM.get(
                "r_min",
                0.01
            ),
            lru_r_max=CM.get(
                "r_max",
                0.1
            )
        ).to(self.device)

        self.logger.info(
            f"fMRLRec mode: {mode}"
        )

        self.logger.info(
            f"Number of items: {num_items}"
        )

        self.logger.info(
            f"Training sequences: {len(self.train_dataset)}"
        )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    def init_criterion(self):

        # Ignore padding target 0.
        self.ce_losser = torch.nn.CrossEntropyLoss(
            ignore_index=0
        )

    
    def calculate_loss(self, batch):

        profile_tokens = batch[
            "profile_tokens"
        ].to(self.device)

        target_tokens = batch[
            "target_tokens"
        ].to(self.device)

        # Encode the sequence without creating full score matrices.
        hidden, item_embeddings = self.model.encode(
            profile_tokens
        )

        targets = target_tokens.reshape(-1)

        valid_count = (targets != 0).sum().clamp(min=1)

        losses = []

        # Process each MRL prediction head separately.
        for mrl_size in self.model.mrl_hidden_sizes:

            sequence_repr = hidden[
                ..., :mrl_size
            ].reshape(-1, mrl_size)

            item_repr = item_embeddings[
                :, :mrl_size
            ]

            total_loss = None

            # Calculate scores for only 32 sequence positions
            # at a time. Recompute them during backward.
            chunk_size = 32

            for start in range(
                0, sequence_repr.size(0), chunk_size
            ):

                end = min(
                    start + chunk_size,
                    sequence_repr.size(0)
                )

                sequence_chunk = sequence_repr[
                    start:end
                ]

                target_chunk = targets[
                    start:end
                ]

                def chunk_cross_entropy(
                    seq,
                    items,
                    target
                ):
                    scores = torch.matmul(
                        seq,
                        items.transpose(0, 1)
                    )

                    return F.cross_entropy(
                        scores,
                        target,
                        ignore_index=0,
                        reduction="sum"
                    )

                chunk_loss = checkpoint(
                    chunk_cross_entropy,
                    sequence_chunk,
                    item_repr,
                    target_chunk,
                    preserve_rng_state=False
                )

                if total_loss is None:
                    total_loss = chunk_loss
                else:
                    total_loss = total_loss + chunk_loss

            losses.append(
                total_loss / valid_count
            )

        return torch.stack(losses).mean()


    # --------------------------------------------------------
    # Ranking
    # --------------------------------------------------------

    def calculate_rankers(self, batch):

        profile_tokens = batch["profile_tokens"].to(self.device)
        extract_tokens = batch["extract_tokens"].to(self.device)

        # [B, L, M, N+1]
        scores = self.model(profile_tokens)

        # Use the largest MRL dimension and the final sequence position.
        scores = scores[:, -1, -1, :]

        # Select scores for the evaluation candidates.
        candidate_scores = torch.gather(
            scores,
            dim=1,
            index=extract_tokens.long()
        )

        # Return candidate indices ordered by descending score.
        _, rankers = torch.topk(
            candidate_scores,
            k=self.max_top_k,
            dim=1
        )

        return rankers
