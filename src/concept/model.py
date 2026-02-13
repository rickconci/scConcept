"""Contrastive model for scConcept.

This module contains a **single** ``ContrastiveModel`` (``LightningModule``) that
delegates all architecture-specific logic to a pluggable ``CellEncoder`` built
from the config (see ``encoders.py``).  Switching from Flash-Attention
transformers to an MLP or a hybrid architecture requires only changing the
``encoder_type`` field in the model YAML.

The module also provides the LR schedulers used during training.
"""

from __future__ import annotations

import random
import sys
from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, List, Optional

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
import wandb
from torch import Tensor, nn, optim
from torch.distributed.nn.functional import all_gather
from torchmetrics.classification import BinaryAccuracy

from .encoders import MASK_VALUE, CLS_VALUE, build_encoder
from .modules.hyperbolic_utils import (
    HyperbolicDistanceLayer,
    ToPoincare,
    hyperbolic_logits,
)

# set random seed
random.seed(42)

# Print statement to verify editable install is active
sys.stderr.write(
    "[scConcept model.py] Using EDITABLE INSTALL - Changes to this file are active!\n"
)
sys.stderr.flush()


# ---------------------------------------------------------------------------
# ContrastiveModel — the single LightningModule
# ---------------------------------------------------------------------------


class ContrastiveModel(L.LightningModule):
    """Contrastive learning model for single-cell gene expression data.

    This class owns **all** training / validation / prediction logic.
    Architecture-specific encoding is delegated to ``self.encoder``
    (a ``CellEncoder`` subclass built via ``build_encoder``).

    Args:
        config: Model configuration dict (from Hydra YAML).
        pad_token_id: Token ID used for padding.
        cls_token_id: Token ID used for the CLS special token.
        vocab_size: Total number of gene tokens in the vocabulary.
        precomp_embs_key: Optional key for precomputed embeddings in the batch.
        world_size: Number of distributed training processes.
        val_loader_names: Names of the validation dataloaders.
        debug: Whether to enable verbose debug logging.
    """

    MASK_VALUE = MASK_VALUE
    CLS_VALUE = CLS_VALUE

    def __init__(
        self,
        config: dict,
        pad_token_id: int,
        cls_token_id: int,
        vocab_size: int,
        precomp_embs_key: Optional[str] = None,
        world_size: int = 1,
        val_loader_names: Optional[List[str]] = None,
        debug: bool = False,
    ) -> None:
        super().__init__()
        self.debug = debug
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id
        self.vocab_size = vocab_size
        self.precomp_embs_key = precomp_embs_key
        self.world_size = world_size
        self.val_loader_names: List[str] = val_loader_names or []

        # ---- Training config ----
        self.mlm_loss_weight: float = config["mlm_loss_weight"]
        self.cont_loss_weight: float = config["cont_loss_weight"]
        self.contrastive_loss: str = config["contrastive_loss"]
        self.loss_switch_step: int = config["loss_switch_step"]
        self.per_view_normalization: bool = config.get("per_view_normalization", False)
        self.input_representation: str = config.get("input_representation", "ranked")
        self.logit_scale_init_value: float = config["logit_scale_init_value"]
        self.random_split: bool = config.get("random_split", False)
        self.projection_dim: Optional[int] = config.get("projection_dim", None)
        self.masking_rate: float = config["training"]["masking_rate"]
        self.mask_padding: bool = config.get("mask_padding", False)
        self.lr: float = config["training"]["lr"]
        self.weight_decay: float = config["training"]["weight_decay"]
        self.optimizer_class: str = config["training"]["optimizer_class"]
        self.scheduler_name: Optional[str] = config["training"]["scheduler"]
        self.warmup: int = config["training"]["warmup"]
        self.max_steps: int = config["training"]["max_steps"]
        self.min_lr: float = config["training"]["min_lr"]
        self.decoder_head: bool = config.get("decoder_head", False)
        self.values_only_sanity_check: bool = config.get("values_only_sanity_check", False)
        self.data_loading_speed_sanity_check: bool = config.get(
            "data_loading_speed_sanity_check", False
        )

        assert self.contrastive_loss in ("binary", "multiclass")

        # ---- Hyperbolic config ----
        self.use_hyperbolic: bool = config.get("use_hyperbolic", False)
        self.hyperbolic_c: float = config.get("hyperbolic_c", 1.0)
        self.hyperbolic_train_c: bool = config.get("hyperbolic_train_c", False)
        self.hyperbolic_train_x: bool = config.get("hyperbolic_train_x", False)
        self.hyperbolic_riemannian: bool = config.get("hyperbolic_riemannian", True)

        # ---- Build encoder (Strategy pattern) ----
        self.encoder = build_encoder(
            config=config,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            cls_token_id=cls_token_id,
        )
        output_dim = self.encoder.get_output_dim()

        # ---- Shared components ----
        self.binary_accuracy = BinaryAccuracy()
        self.logit_scale = nn.Parameter(
            torch.tensor(float(self.logit_scale_init_value)), requires_grad=True
        )

        if self.projection_dim:
            self.projection: Optional[nn.Linear] = nn.Linear(
                output_dim, self.projection_dim, bias=False
            )
        else:
            self.projection = None

        # ---- Hyperbolic layers ----
        self.to_poincare: Optional[ToPoincare] = None
        self.hyperbolic_dist: Optional[HyperbolicDistanceLayer] = None
        if self.use_hyperbolic:
            hyp_dim = self.projection_dim if self.projection_dim else output_dim
            self.to_poincare = ToPoincare(
                c=self.hyperbolic_c,
                train_c=self.hyperbolic_train_c,
                train_x=self.hyperbolic_train_x,
                ball_dim=hyp_dim,
                riemannian=self.hyperbolic_riemannian,
            )
            if self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter):
                self.hyperbolic_dist = HyperbolicDistanceLayer(c=self.to_poincare.c)
            else:
                self.hyperbolic_dist = HyperbolicDistanceLayer(c=self.hyperbolic_c)

        # ---- Logging accumulators ----
        self.context_sizes: Dict[str, Any] = {"train": [], "val": defaultdict(list)}

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(self, values: Tensor, epsilon: float = 1e-3) -> Tensor:
        """Normalize expression values per cell.

        ``ranked``: per-cell scale so sum = n_genes, then log1p.
        ``log1p``: Stack-style — no per-cell normalization, only log1p.
        """
        if self.input_representation == "ranked":
            values = (
                values.float()
                / (values.sum(dim=1, keepdim=True) + epsilon)
                * values.shape[1]
            )

        if hasattr(self, "skip_log1p") and self.skip_log1p:
            if not hasattr(self, "_skip_log1p_printed"):
                print(
                    "[scConcept normalize] SKIPPING log1p (data already log-transformed)"
                )
                self._skip_log1p_printed = True
            return values

        values = torch.log1p(values)
        return values

    # ------------------------------------------------------------------
    # Loss functions
    # ------------------------------------------------------------------

    @staticmethod
    def _mlm_loss(
        pred: Optional[Tensor],
        target: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute masked language model loss (MSE)."""
        if pred is None:
            return torch.tensor(0.0)
        if mask is not None:
            if torch.any(mask):
                pred = pred[mask]
                target = target[mask]
            else:
                return torch.tensor(0.0, device=pred.device)
        return F.mse_loss(pred.float(), target.float())

    def _contrastive_binary_loss(self, logits: Tensor):
        """Balanced neg/pos sampling + binary cross entropy."""
        batch_size = len(logits)
        same_cell_pred = F.sigmoid(logits)

        neg_pairs = list(combinations(range(batch_size), 2))
        neg_pairs = random.sample(neg_pairs, batch_size)
        pos_pairs = [(i, i) for i in range(batch_size)]

        cont_target = torch.cat(
            [torch.zeros(len(neg_pairs)), torch.ones(len(pos_pairs))]
        ).to(self.device)
        cont_pred = torch.cat(
            [
                same_cell_pred[list(zip(*neg_pairs))],
                same_cell_pred[list(zip(*pos_pairs))],
            ]
        )
        loss = F.binary_cross_entropy(cont_pred, cont_target)
        acc = self.binary_accuracy(cont_pred, cont_target)
        return loss, acc

    def _clip_loss(self, logits: Tensor):
        """CLIP-style symmetric contrastive loss."""
        loss_1, acc_1, top5_1 = self._contrastive_multiclass_loss(logits)
        loss_2, acc_2, top5_2 = self._contrastive_multiclass_loss(logits.t())
        return (loss_1 + loss_2) / 2.0, (acc_1 + acc_2) / 2.0, (top5_1 + top5_2) / 2.0

    def _contrastive_multiclass_loss(self, logits: Tensor):
        """Multiclass contrastive loss (InfoNCE)."""
        target = torch.arange(len(logits), device=self.device)
        loss = F.cross_entropy(logits, target)
        acc = (logits.argmax(dim=1) == target).float().mean()
        top5 = (
            (logits.topk(5, dim=1)[1] == target.unsqueeze(1)).any(dim=1).float().mean()
            if len(logits) >= 5
            else torch.tensor(0.0, device=self.device)
        )
        return loss, acc, top5

    # ------------------------------------------------------------------
    # kNN metrics
    # ------------------------------------------------------------------

    def _knn_accuracy(
        self,
        logits: Tensor,
        labels_1: Tensor,
        labels_2: Tensor,
        k: int = 5,
        embs_1: Optional[Tensor] = None,
        embs_2: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute k-NN accuracy using logits or hyperbolic distances."""
        if self.use_hyperbolic and embs_1 is not None and embs_2 is not None:
            assert self.to_poincare is not None and self.hyperbolic_dist is not None
            hyp_1 = self.to_poincare(embs_1)
            hyp_2 = self.to_poincare(embs_2)
            c_val = (
                self.to_poincare.c
                if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter))
                else None
            )
            distances = self.hyperbolic_dist(
                hyp_1.unsqueeze(1), hyp_2.unsqueeze(0), c=c_val
            ).squeeze(-1)
            if distances.shape[0] == distances.shape[1]:
                distances = distances + torch.eye(len(distances), device=self.device) * 1e10
            neighbors = distances.topk(k, dim=1, largest=False)[1]
        else:
            logits_diag = logits - torch.eye(len(logits), device=self.device) * self.logit_scale.exp() * 2
            neighbors = logits_diag.topk(k, dim=1)[1]

        neighbor_labels = labels_2[neighbors]
        return (torch.mode(neighbor_labels, dim=1)[0] == labels_1).float().mean()

    def _same_batch_score(self, logits: Tensor, k: int = 1) -> Tensor:
        """Compute same-batch matching score."""
        logits_diag = logits - torch.eye(len(logits), device=self.device) * self.logit_scale.exp() * 2
        half = len(logits) // 2
        labels_1 = torch.cat(
            [torch.zeros(half, device=self.device), torch.ones(half, device=self.device)]
        )
        labels_2 = torch.cat(
            [torch.ones(half, device=self.device), torch.zeros(half, device=self.device)]
        )
        neighbors = logits_diag.topk(k, dim=1)[1]
        neighbor_labels = labels_2[neighbors]
        return (neighbor_labels == labels_1.unsqueeze(1)).float().mean()

    def _validate_panels(self, panel_1: Tensor, panel_2: Tensor) -> None:
        """Validate panel consistency across distributed processes."""
        panel_1 = torch.cat(all_gather(panel_1), dim=0) if self.world_size > 1 else panel_1
        panel_2 = torch.cat(all_gather(panel_2), dim=0) if self.world_size > 1 else panel_2
        assert (panel_1[:, :5] == panel_1[0, :5]).all()
        assert (panel_2[:, :5] == panel_2[0, :5]).all()
        assert (panel_2 == self.pad_token_id).sum() == 0

    # ------------------------------------------------------------------
    # Shared training / validation step
    # ------------------------------------------------------------------

    def _step(
        self,
        batch: Dict[str, Any],
        batch_idx: int,
        stage: str = "train",
    ):
        """Shared training/validation step logic.

        Delegates encoding to ``self.encoder.encode_views``.

        Returns:
            Tuple of (loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont,
            loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch,
            label_acc, same_batch_score, same_batch_score_top_5, context_sizes).
        """
        assert stage in ("train", "val")

        batch_1: Dict[str, Any] = {
            "tokens": batch["tokens_1"],
            "values": batch["values_1"],
            "panel": batch["panel_1"],
        }
        batch_2: Dict[str, Any] = {
            "tokens": batch["tokens_2"],
            "values": batch["values_2"],
            "panel": batch["panel_2"],
        }

        # ---- Sample stats ----
        panel_size_1 = batch_1["panel"].shape[1]
        panel_size_2 = batch_2["panel"].shape[1]
        context_size_1 = len(batch_1["tokens"][0])
        context_size_2 = len(batch_2["tokens"][0])
        nonzero_cnt_1 = (batch_1["tokens"][0] != self.pad_token_id).sum().item()
        nonzero_cnt_2 = (batch_2["tokens"][0] != self.pad_token_id).sum().item()
        try:
            min_1 = batch_1["values"][0].min().item()
            min_2 = batch_2["values"][0].min().item()
            max_1 = batch_1["values"][0].max().item()
            max_2 = batch_2["values"][0].max().item()
        except Exception:
            min_1 = min_2 = max_1 = max_2 = 0
        panel_intersect = len(
            np.intersect1d(
                batch_1["panel"][0].cpu().numpy(), batch_2["panel"][0].cpu().numpy()
            )
        )
        token_intersect = len(
            np.intersect1d(
                batch_1["tokens"][0].cpu().numpy(), batch_2["tokens"][0].cpu().numpy()
            )
        )
        context_sizes = [
            batch.get("panel_name", ""),
            int(panel_size_1), int(panel_size_2),
            int(context_size_1), int(context_size_2),
            nonzero_cnt_1, nonzero_cnt_2,
            min_1, min_2, max_1, max_2,
            panel_intersect, token_intersect,
        ]

        if self.debug and batch_idx < 5 and stage == "train":
            print(context_sizes)
            print("batch_1 values:", batch_1["values"][0])
            print("batch_2 values:", batch_2["values"][0])

        # ---- Preprocessing (shared, architecture-agnostic) ----
        if self.values_only_sanity_check:
            batch_1["values"] = batch_1["values"][:, torch.randperm(batch_1["tokens"].size(1))]
            batch_2["values"] = batch_2["values"][:, torch.randperm(batch_2["tokens"].size(1))]

        if self.per_view_normalization:
            batch_1["values"] = self.normalize(batch_1["values"])
            batch_2["values"] = self.normalize(batch_2["values"])

        # ---- Encode (architecture-specific, delegated to encoder) ----
        pred_1, pred_2, cell_embs_1, cell_embs_2 = self.encoder.encode_views(
            batch_1, batch_2, masking_rate=self.masking_rate
        )

        # ---- MLM loss ----
        values_1_orig = batch_1.get("values_original", batch_1["values"])
        values_2_orig = batch_2.get("values_original", batch_2["values"])
        mask_1 = batch_1.get("masked_positions")
        mask_2 = batch_2.get("masked_positions")

        loss_mlm = torch.tensor(0.0, device=self.device)
        if self.mlm_loss_weight > 0 and pred_1 is not None and pred_2 is not None:
            loss_mlm = self._mlm_loss(pred_1, values_1_orig, mask_1) + self._mlm_loss(
                pred_2, values_2_orig, mask_2
            )

        # ---- Gather embeddings across GPUs ----
        if self.world_size > 1:
            cell_embs_1 = torch.cat(all_gather(cell_embs_1), dim=0)
            cell_embs_2 = torch.cat(all_gather(cell_embs_2), dim=0)

        # ---- Projection ----
        if self.projection is not None:
            cell_embs_1 = self.projection(cell_embs_1)
            cell_embs_2 = self.projection(cell_embs_2)

        # ---- Contrastive logits ----
        if self.precomp_embs_key and self.precomp_embs_key in batch:
            cell_embs_2 = torch.cat(all_gather(batch[self.precomp_embs_key]), dim=0)
            if self.use_hyperbolic:
                c_val = (
                    self.to_poincare.c
                    if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter))
                    else None
                )
                logits = hyperbolic_logits(
                    cell_embs_1, cell_embs_2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val,
                )
                embs_c1 = torch.cat([cell_embs_1, cell_embs_2], dim=0)
                embs_c2 = torch.cat([cell_embs_2, cell_embs_1], dim=0)
                logits_both = hyperbolic_logits(
                    embs_c1, embs_c2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val,
                )
            else:
                logits = (
                    1.0 / (torch.cdist(cell_embs_1, cell_embs_2, p=2) + 1e-4)
                ) * self.logit_scale.exp()
                embs_c1 = torch.cat([cell_embs_1, cell_embs_2], dim=0)
                embs_c2 = torch.cat([cell_embs_2, cell_embs_1], dim=0)
                logits_both = (
                    1.0 / (torch.cdist(embs_c1, embs_c2, p=2) + 1e-4)
                ) * self.logit_scale.exp()
        else:
            if self.use_hyperbolic:
                c_val = (
                    self.to_poincare.c
                    if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter))
                    else None
                )
                logits = hyperbolic_logits(
                    cell_embs_1, cell_embs_2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val,
                )
                embs_c1 = torch.cat([cell_embs_1, cell_embs_2], dim=0)
                embs_c2 = torch.cat([cell_embs_2, cell_embs_1], dim=0)
                logits_both = hyperbolic_logits(
                    embs_c1, embs_c2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val,
                )
            else:
                cell_embs_1 = F.normalize(cell_embs_1, p=2, dim=1)
                cell_embs_2 = F.normalize(cell_embs_2, p=2, dim=1)
                logits = torch.mm(cell_embs_1, cell_embs_2.t()) * self.logit_scale.exp()
                embs_c1 = torch.cat([cell_embs_1, cell_embs_2], dim=0)
                embs_c2 = torch.cat([cell_embs_2, cell_embs_1], dim=0)
                logits_both = (
                    torch.mm(embs_c1, embs_c2.t()) * self.logit_scale.exp()
                )

        logit_size = len(logits_both)
        logits_both *= torch.roll(
            1 - torch.eye(logit_size, device=self.device), logit_size // 2, 1
        )

        # ---- Debug prints ----
        if (
            self.debug
            and self.world_size == 1
            and self.global_rank == 0
            and stage == "train"
            and batch_idx % 1000 == 0
        ):
            print("Argmax:", logits_both.argmax(dim=1))
            print(f'batch_1["tokens"][0]: {batch_1["tokens"][0]}')
            print(f'batch_1["values"][0]: {batch_1["values"][0]}')
            print(f'batch_2["tokens"][0]: {batch_2["tokens"][0]}')
            print(f'batch_2["values"][0]: {batch_2["values"][0]}')
            idx = int(logits_both.argmax(dim=1)[0])
            if idx < logit_size // 2:
                print(f"match in batch_2, {idx} tokens:", batch_2["tokens"][idx])
                print(f"match in batch_2, {idx} values:", batch_2["values"][idx])
            else:
                idx = idx - logit_size // 2
                print(f"match in batch_1, {idx} tokens:", batch_1["tokens"][idx])
                print(f"match in batch_1, {idx} values:", batch_1["values"][idx])

        # ---- Compute contrastive loss ----
        if self.contrastive_loss == "binary":
            loss_cont, acc_cont = self._contrastive_binary_loss(logits)
            top5_acc_cont = torch.tensor(0.0, device=self.device)
            loss_both, acc_both, top5_both = self._contrastive_binary_loss(logits_both)
        elif self.contrastive_loss == "multiclass":
            loss_cont, acc_cont, top5_acc_cont = self._clip_loss(logits)
            loss_both, acc_both, top5_both = self._contrastive_multiclass_loss(logits_both)
        else:
            raise ValueError(f"Unknown contrastive_loss: {self.contrastive_loss}")

        if self.global_step < self.loss_switch_step:
            loss = self.mlm_loss_weight * loss_mlm + self.cont_loss_weight * loss_cont
        else:
            loss = self.mlm_loss_weight * loss_mlm + self.cont_loss_weight * loss_both

        # ---- Label accuracy (val only) ----
        label_acc = torch.tensor(0.0, device=self.device)
        if stage != "train" and "cell_type" in batch:
            labels_1 = batch["cell_type"]
            labels_2 = batch["cell_type"]
            if not isinstance(labels_1, torch.Tensor):
                device = next(self.parameters()).device
                flat_1 = np.asarray(labels_1).ravel().tolist()
                if flat_1 and isinstance(flat_1[0], (str, np.str_, bytes)):
                    unique = sorted(set(flat_1))
                    label_to_idx = {s: i for i, s in enumerate(unique)}
                    labels_1 = torch.tensor(
                        [label_to_idx[s] for s in flat_1], device=device, dtype=torch.long
                    )
                    flat_2 = np.asarray(labels_2).ravel().tolist()
                    labels_2 = torch.tensor(
                        [label_to_idx[s] for s in flat_2], device=device, dtype=torch.long
                    )
                else:
                    labels_1 = torch.tensor(labels_1, device=device, dtype=torch.long)
                    labels_2 = torch.tensor(labels_2, device=device, dtype=torch.long)
            if self.world_size > 1:
                labels_1 = torch.cat(all_gather(labels_1), dim=0)
                labels_2 = torch.cat(all_gather(labels_2), dim=0)
            if self.use_hyperbolic:
                label_acc = 0.5 * (
                    self._knn_accuracy(logits, labels_1, labels_2, embs_1=cell_embs_1, embs_2=cell_embs_2)
                    + self._knn_accuracy(logits.t(), labels_2, labels_1, embs_1=cell_embs_2, embs_2=cell_embs_1)
                )
            else:
                label_acc = 0.5 * (
                    self._knn_accuracy(logits, labels_1, labels_2)
                    + self._knn_accuracy(logits.t(), labels_2, labels_1)
                )

        # ---- Global rank accuracy (train) ----
        if stage == "train" and batch_idx % 100 == 0:
            global_rank = torch.tensor(
                [self.global_rank] * len(batch_1["tokens"]), device=self.device
            )
            if self.world_size > 1:
                global_rank = torch.cat(all_gather(global_rank), dim=0)
            if self.use_hyperbolic:
                global_rank_acc = 0.5 * (
                    self._knn_accuracy(logits, global_rank, global_rank, embs_1=cell_embs_1, embs_2=cell_embs_2)
                    + self._knn_accuracy(logits.t(), global_rank, global_rank, embs_1=cell_embs_2, embs_2=cell_embs_1)
                )
            else:
                global_rank_acc = 0.5 * (
                    self._knn_accuracy(logits, global_rank, global_rank)
                    + self._knn_accuracy(logits.t(), global_rank, global_rank)
                )
            self.log(f"{stage}/global_rank_acc", global_rank_acc, sync_dist=True)

        # ---- Same-batch score (val only) ----
        if stage != "train":
            same_batch_score = self._same_batch_score(logits_both, k=1)
            same_batch_score_5 = self._same_batch_score(logits_both, k=5)
        else:
            same_batch_score = torch.tensor(0.0, device=self.device)
            same_batch_score_5 = torch.tensor(0.0, device=self.device)

        return (
            loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont,
            loss_both, acc_both, top5_both,
            label_acc, same_batch_score, same_batch_score_5, context_sizes,
        )

    # ------------------------------------------------------------------
    # Lightning hooks
    # ------------------------------------------------------------------

    def training_step(self, batch: Dict[str, Any], batch_idx: int) -> Tensor:
        if self.data_loading_speed_sanity_check:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("train/loss", loss, sync_dist=True)
            return loss

        (
            loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont,
            loss_both, acc_both, top5_both,
            label_acc, _sb, _sb5, context_sizes,
        ) = self._step(batch, batch_idx, stage="train")

        self.context_sizes["train"].append(context_sizes)
        self.log("train/label_acc", label_acc, sync_dist=True)
        self.log(f"train/acc_cont_{self.contrastive_loss}", acc_cont, sync_dist=True)
        self.log(f"train/acc_top5_cont_{self.contrastive_loss}", top5_acc_cont, sync_dist=True)
        self.log(f"train/acc_cont_both_batch_{self.contrastive_loss}", acc_both, sync_dist=True)
        self.log(f"train/acc_top5_cont_both_batch_{self.contrastive_loss}", top5_both, sync_dist=True)
        self.log("train/loss_mlm", loss_mlm, sync_dist=True)
        self.log("train/loss_cont", loss_cont, sync_dist=True)
        self.log("train/loss", loss, sync_dist=True)

        if self.use_hyperbolic and self.to_poincare is not None:
            curvature = (
                self.to_poincare.c.item()
                if isinstance(self.to_poincare.c, nn.Parameter)
                else float(self.to_poincare.c)
            )
            self.log("train/curvature", curvature, sync_dist=True)

        if self.debug and "panel_1" in batch and "panel_2" in batch and batch_idx % 100 == 0:
            self._validate_panels(batch["panel_1"], batch["panel_2"])

        return loss

    def validation_step(
        self, batch: Dict[str, Any], batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        if self.data_loading_speed_sanity_check:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("val/loss", loss, sync_dist=True)
            return

        val_name = self.val_loader_names[dataloader_idx]
        self._current_val_name = val_name

        (
            loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont,
            loss_both, acc_both, top5_both,
            label_acc, same_batch_score, same_batch_score_5, context_sizes,
        ) = self._step(batch, batch_idx, stage="val")

        self.context_sizes["val"][val_name].append(context_sizes)
        prefix = f"val/{val_name}" if val_name != "same" else "val"

        self.log(f"{prefix}/label_acc", label_acc, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/same_batch_score", same_batch_score, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/same_batch_score_top_5", same_batch_score_5, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_cont_{self.contrastive_loss}", acc_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_top5_cont_{self.contrastive_loss}", top5_acc_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_cont_both_batch_{self.contrastive_loss}", acc_both, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_top5_cont_both_batch_{self.contrastive_loss}", top5_both, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_mlm", loss_mlm, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_cont", loss_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss", loss, sync_dist=True, add_dataloader_idx=False)

        if self.use_hyperbolic and self.to_poincare is not None:
            curvature = (
                self.to_poincare.c.item()
                if isinstance(self.to_poincare.c, nn.Parameter)
                else float(self.to_poincare.c)
            )
            self.log(f"{prefix}/curvature", curvature, sync_dist=True, add_dataloader_idx=False)

        if self.debug and "panel_1" in batch and "panel_2" in batch and batch_idx % 100 == 0:
            self._validate_panels(batch["panel_1"], batch["panel_2"])

    def predict_step(self, batch: Dict[str, Any], batch_idx: int) -> Dict[str, Any]:
        """Inference: extract cell embeddings."""
        if self.per_view_normalization:
            batch["values"] = self.normalize(batch["values"])

        result = self.encoder.encode_single(batch)

        if self.projection is not None:
            result["cls_cell_emb"] = self.projection(result["cls_cell_emb"])

        return result

    def configure_optimizers(self):
        """Configure optimizer and LR scheduler."""
        if self.optimizer_class == "AdamW":
            optimizer = optim.AdamW(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            optimizer = optim.Adam(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )

        if self.scheduler_name:
            if self.scheduler_name == "warmup":
                lr_scheduler = WarmupScheduler(optimizer, warmup=self.warmup)
            elif self.scheduler_name == "warmup_cosine":
                lr_scheduler = CosineWarmupScheduler(
                    optimizer,
                    warmup=self.warmup,
                    max_steps=self.max_steps,
                    min_lr=self.min_lr,
                )
            else:
                raise ValueError(f"Unknown scheduler: {self.scheduler_name}")
            return [optimizer], [{"scheduler": lr_scheduler, "interval": "step"}]
        return optimizer

    # ------------------------------------------------------------------
    # Epoch-end logging
    # ------------------------------------------------------------------

    def on_train_epoch_end(self) -> None:
        if self.global_rank == 0:
            max_size = 1000
            columns = [
                "panel_name", "panel_size_1", "panel_size_2",
                "context_size_1", "context_size_2",
                "nonzero_size_1", "nonzero_size_2",
                "min_1", "min_2", "max_1", "max_2",
                "panel_intersect", "token_intersect",
            ]
            try:
                table = wandb.Table(
                    columns=columns, data=self.context_sizes["train"][:max_size]
                )
                self.logger.experiment.log({"train/sample_stats": table})
            except Exception:
                pass
        self.context_sizes["train"] = []

    def on_validation_epoch_end(self) -> None:
        for val_name in self.val_loader_names:
            prefix = f"val/{val_name}" if val_name != "same" else "val"
            if self.global_rank == 0:
                max_size = 1000
                columns = [
                    "panel_name", "panel_size_1", "panel_size_2",
                    "context_size_1", "context_size_2",
                    "nonzero_size_1", "nonzero_size_2",
                    "min_1", "min_2", "max_1", "max_2",
                    "panel_intersect", "token_intersect",
                ]
                try:
                    table = wandb.Table(
                        columns=columns,
                        data=self.context_sizes["val"][val_name][:max_size],
                    )
                    self.logger.experiment.log({f"{prefix}/sample_stats": table})
                except Exception:
                    pass
            self.context_sizes["val"][val_name] = []


# ---------------------------------------------------------------------------
# LR Schedulers
# ---------------------------------------------------------------------------


class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    """Cosine annealing with linear warmup."""

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup: int,
        max_steps: int,
        min_lr: float = 0.0,
    ) -> None:
        self.warmup = warmup
        self.max_num_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        factor = self._get_factor(self.last_epoch)
        return [max(self.min_lr, base_lr * factor) for base_lr in self.base_lrs]

    def _get_factor(self, epoch: int) -> float:
        factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_steps))
        if epoch <= self.warmup:
            factor *= epoch / self.warmup if self.warmup > 0 else 1.0
        return factor


class WarmupScheduler(optim.lr_scheduler._LRScheduler):
    """Linear warmup, then constant LR."""

    def __init__(self, optimizer: optim.Optimizer, warmup: int) -> None:
        self.warmup = warmup
        super().__init__(optimizer)

    def get_lr(self):
        factor = self._get_factor(self.last_epoch)
        return [base_lr * factor for base_lr in self.base_lrs]

    def _get_factor(self, epoch: int) -> float:
        if epoch <= self.warmup and self.warmup > 0:
            return epoch / self.warmup
        return 1.0
