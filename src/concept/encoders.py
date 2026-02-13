"""Cell encoder modules for scConcept.

This module implements the **Strategy pattern** for cell encoders: each encoder
is a standalone ``nn.Module`` that converts (tokens, values, panel) batches into
cell embeddings.  The training loop in ``model.py`` delegates all
architecture-specific logic to the encoder via a uniform interface
(``encode_views`` / ``encode_single``).

Available encoders:
    - ``TransformerCellEncoder``: Flash-attention transformer (original scConcept).
    - ``MLPCellEncoder``: Fixed-size dense vector through an MLP.
    - ``HybridCellEncoder``: STACK-style MLP gene-reduction front-end + transformer.
"""

from __future__ import annotations

import abc
import math
import random
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .modules.bert_padding import pad_input, unpad_input
from .modules.flash_attention_layer import FlashTransformerEncoderLayer
from .modules.transformer import TransformerEncoder

# ---------------------------------------------------------------------------
# Small building blocks
# ---------------------------------------------------------------------------


class GeneEncoder(nn.Module):
    """Embed discrete gene token IDs into a continuous vector space."""

    def __init__(
        self,
        n_genes: int,
        emb_dim: int,
        padding_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_genes, emb_dim, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)
        x = self.enc_norm(x)
        return x


class ContinuousValueEncoder(nn.Module):
    """Encode scalar expression values into the model dimension."""

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(1, d_model)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x.float().unsqueeze(-1)
        x = self.activation(self.linear1(x))
        x = self.linear2(x)
        x = self.norm(x)
        return self.dropout(x)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (fixed, non-learnable)."""

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor, seqlens: Optional[List[int]] = None) -> Tensor:
        """Add positional encoding.

        Args:
            x: Input tensor — either ``(B, L, D)`` (padded) or ``(total, D)`` (jagged).
            seqlens: Required when ``x`` is 2-D (jagged). Per-sequence lengths.
        """
        if x.dim() == 3:
            seq_len = x.size(1)
            x = x + self.pe[:, :seq_len, :].to(x.device)
        elif x.dim() == 2:
            assert seqlens is not None, "seqlens required for 2-D (jagged) input."
            arange = partial(torch.arange, device=x.device)
            indices = torch.cat([arange(sl) for sl in seqlens])
            x = x + self.pe[0, indices, :].to(x.device)
        return x


class GeneExpressionDecoder(nn.Module):
    """Predict scalar expression values from per-gene embeddings."""

    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim_model, dim_model),
            nn.LeakyReLU(),
            nn.Linear(dim_model, dim_model),
            nn.LeakyReLU(),
            nn.Linear(dim_model, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x).squeeze(-1)


class BaseMLP(nn.Module):
    """Simple multi-layer perceptron with configurable activation."""

    def __init__(self, layer_dims: List[int], activation: str = "leaky_relu") -> None:
        super().__init__()
        act_fn: nn.Module
        if activation == "leaky_relu":
            act_fn = nn.LeakyReLU()
        elif activation == "relu":
            act_fn = nn.ReLU()
        elif activation == "sigmoid":
            act_fn = nn.Sigmoid()
        elif activation == "tanh":
            act_fn = nn.Tanh()
        elif activation == "gelu":
            act_fn = nn.GELU()
        else:
            act_fn = nn.LeakyReLU()

        layers: list[nn.Module] = []
        for i in range(len(layer_dims) - 1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i + 1]))
            layers.append(act_fn)
        self.fc = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x)


# ---------------------------------------------------------------------------
# Dense-vector helpers (shared by MLP & Hybrid encoders)
# ---------------------------------------------------------------------------


class DenseVectorMixin:
    """Mixin providing gene-ordering and token→dense-vector conversion.

    Must be used with a class that has ``vocab_size``, ``pad_token_id``,
    and calls ``register_buffer``.
    """

    vocab_size: int
    pad_token_id: int
    token_to_position_tensor: Tensor  # registered buffer

    def _create_gene_ordering(
        self,
        gene_ordering: str = "by_token_id",
        gene_order_seed: int = 42,
    ) -> None:
        """Create a fixed mapping from gene tokens to dense-vector positions.

        Args:
            gene_ordering: ``'by_token_id'`` | ``'random'`` | ``'sorted'``.
            gene_order_seed: Seed for the random strategy.
        """
        if gene_ordering in ("by_token_id", "sorted"):
            token_to_pos = {i: i for i in range(self.vocab_size)}
        elif gene_ordering == "random":
            rng = np.random.default_rng(gene_order_seed)
            positions = rng.permutation(self.vocab_size)
            token_to_pos = {int(t): int(p) for t, p in enumerate(positions)}
        else:
            raise ValueError(
                f"Unknown gene_ordering: {gene_ordering}. "
                "Must be 'by_token_id', 'random', or 'sorted'."
            )
        self.register_buffer(  # type: ignore[attr-defined]
            "token_to_position_tensor",
            torch.tensor(
                [token_to_pos.get(i, -1) for i in range(self.vocab_size)],
                dtype=torch.long,
            ),
        )

    def _tokens_to_fixed_vector(
        self,
        tokens: Tensor,
        values: Tensor,
        panel_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Scatter token/value pairs into a fixed-size dense vector.

        Args:
            tokens: ``[B, seq_len]`` gene token IDs.
            values: ``[B, seq_len]`` expression values.
            panel_mask: ``[B, vocab_size]`` binary panel mask (optional).

        Returns:
            ``[B, vocab_size]`` dense expression vector.
        """
        batch_size = tokens.shape[0]
        device = tokens.device
        fixed = torch.zeros(batch_size, self.vocab_size, device=device, dtype=values.dtype)

        valid = (tokens != self.pad_token_id) & (tokens >= 0) & (tokens < self.vocab_size)
        positions = self.token_to_position_tensor[tokens.clamp(min=0, max=self.vocab_size - 1)]
        positions = (positions * valid.long()).clamp(min=0)
        fixed.scatter_(1, positions, values * valid.float())

        if panel_mask is not None:
            fixed = fixed * panel_mask
        return fixed

    def _create_panel_mask(self, panel_tokens: Tensor) -> Tensor:
        """Create a binary mask for panel genes.

        Args:
            panel_tokens: ``[B, panel_size]`` token IDs in the panel.

        Returns:
            ``[B, vocab_size]`` — 1 where gene is in panel, 0 otherwise.
        """
        batch_size = panel_tokens.shape[0]
        device = panel_tokens.device
        mask = torch.zeros(batch_size, self.vocab_size, device=device, dtype=torch.float32)

        valid = (
            (panel_tokens != self.pad_token_id)
            & (panel_tokens >= 0)
            & (panel_tokens < self.vocab_size)
        )
        positions = self.token_to_position_tensor[
            panel_tokens.clamp(min=0, max=self.vocab_size - 1)
        ]
        positions = (positions * valid.long()).clamp(min=0)
        mask.scatter_(1, positions, valid.float())
        return mask


# ---------------------------------------------------------------------------
# Abstract base encoder
# ---------------------------------------------------------------------------

MASK_VALUE = -1
CLS_VALUE = -2


class CellEncoder(nn.Module, abc.ABC):
    """Abstract base for all cell encoders.

    Every encoder must implement three methods:
        - ``encode_views``: encode two contrastive views (training).
        - ``encode_single``: encode a single batch (inference / predict_step).
        - ``get_output_dim``: return the dimensionality of cell embeddings.
    """

    @abc.abstractmethod
    def encode_views(
        self,
        batch_1: Dict[str, Any],
        batch_2: Dict[str, Any],
        masking_rate: float = 0.0,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor, Tensor]:
        """Encode two contrastive views.

        Args:
            batch_1: Dict with ``tokens``, ``values``, ``panel``, etc.
            batch_2: Same structure as *batch_1*.
            masking_rate: Fraction of values to mask for MLM.

        Returns:
            ``(pred_1, pred_2, cell_embs_1, cell_embs_2)``
            *pred* tensors may be ``None`` if no decoder head is used.
        """
        ...

    @abc.abstractmethod
    def encode_single(self, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Encode a single batch for inference.

        Returns:
            Dict with at least ``cls_cell_emb`` and ``mean_cell_emb``.
        """
        ...

    @abc.abstractmethod
    def get_output_dim(self) -> int:
        """Return the dimensionality of the cell embedding vector."""
        ...

    # -- shared helpers --

    @staticmethod
    def _mask_values(
        values: Tensor,
        rate: float,
        ignore_idxs: Optional[List[int]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Randomly mask expression values.

        Args:
            values: Expression values tensor.
            rate: Masking probability per element.
            ignore_idxs: Column indices to never mask (e.g. CLS position).

        Returns:
            ``(masked_values, mask_bool)``
        """
        mask = torch.rand(values.shape, device=values.device) < rate
        if ignore_idxs is not None:
            for idx in ignore_idxs:
                mask[:, idx] = False
        masked = values.clone()
        masked[mask] = MASK_VALUE
        return masked, mask


# ---------------------------------------------------------------------------
# Transformer encoder (original scConcept)
# ---------------------------------------------------------------------------


class TransformerCellEncoder(CellEncoder):
    """Flash-attention transformer encoder (original scConcept architecture).

    Data flow per view::

        tokens → GeneEncoder → gene_embs
        values → ContinuousValueEncoder → value_embs  (or PositionalEncoding)
        gene_embs + value_embs → FlashTransformerEncoder → CLS embedding
    """

    def __init__(
        self,
        config: dict,
        vocab_size: int,
        pad_token_id: int,
        cls_token_id: int,
    ) -> None:
        super().__init__()
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id
        self.vocab_size = vocab_size

        self.dim_model: int = config["dim_model"]
        self.dim_hid: int = config["dim_hid"]
        self.num_head: int = config["num_head"]
        self.nlayers: int = config["nlayers"]
        self.dropout: float = config.get("dropout", 0.2)
        self.input_encoding: str = config.get("input_encoding", "rank_encoding")
        self.mask_padding: bool = config.get("mask_padding", False)
        self.decoder_head: bool = config.get("decoder_head", False)
        self.pe_max_len: int = config.get("pe_max_len", 5000)

        # Sub-modules
        self.gene_token_encoder = GeneEncoder(vocab_size, self.dim_model, padding_idx=None)
        self.value_encoder = ContinuousValueEncoder(self.dim_model, dropout=0.0)
        self.positional_encoder = PositionalEncoding(self.dim_model, max_len=self.pe_max_len)

        encoder_layer = FlashTransformerEncoderLayer(
            self.dim_model, self.num_head, self.dim_hid, self.dropout, batch_first=True,
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, self.nlayers)

        if self.decoder_head:
            self.expression_decoder = GeneExpressionDecoder(self.dim_model)
        else:
            self.expression_decoder = None

    def get_output_dim(self) -> int:
        return self.dim_model

    # -- internal helpers --

    def _add_cls_token(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Prepend a CLS token to tokens and values."""
        if isinstance(batch["tokens"], torch.Tensor):
            batch["tokens"] = torch.cat(
                [
                    torch.full(
                        (batch["tokens"].shape[0], 1),
                        self.cls_token_id,
                        dtype=batch["tokens"].dtype,
                        device=batch["tokens"].device,
                    ),
                    batch["tokens"],
                ],
                dim=1,
            )
            batch["values"] = torch.cat(
                [
                    torch.full(
                        (batch["values"].shape[0], 1),
                        CLS_VALUE,
                        dtype=batch["values"].dtype,
                        device=batch["values"].device,
                    ),
                    batch["values"],
                ],
                dim=1,
            )
        else:
            tokens, values = batch["tokens"], batch["values"]
            cls_tok = torch.tensor(
                [self.cls_token_id], device=tokens[0].device, dtype=tokens[0].dtype
            )
            cls_val = torch.tensor(
                [CLS_VALUE], device=values[0].device, dtype=values[0].dtype
            )
            batch["tokens"] = [torch.cat([cls_tok, t], dim=0) for t in tokens]
            batch["values"] = [torch.cat([cls_val, v], dim=0) for v in values]
        return batch

    def _encode(
        self,
        tokens: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Core flash-attention encode: returns ``(embs_padded, cell_embs)``."""
        batch_size = tokens.size(0)
        tokens_flat, indices, cu_seqlens, max_seqlen, seqlens = unpad_input(
            tokens.unsqueeze(-1), ~src_key_padding_mask
        )
        tokens_flat = tokens_flat.squeeze(-1)
        seqlens = list(seqlens)

        gene_embs = self.gene_token_encoder(tokens_flat)

        if self.input_encoding == "rank_encoding":
            total_embs = self.positional_encoder(gene_embs, seqlens=seqlens)
        elif self.input_encoding == "value_encoding":
            vals_flat, _, _, _, _ = unpad_input(
                values.unsqueeze(-1), ~src_key_padding_mask
            )
            vals_flat = vals_flat.squeeze(-1)
            value_embs = self.value_encoder(vals_flat)
            total_embs = gene_embs + value_embs
        else:
            raise ValueError(f"Unknown input_encoding: {self.input_encoding}")

        embs_jagged = self.transformer_encoder(
            total_embs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
        )
        embs_padded = pad_input(embs_jagged, indices, batch_size, max_seqlen)
        cell_embs = embs_padded[:, 0, :]  # CLS embedding
        return embs_padded, cell_embs

    def _forward_one(
        self, batch: Dict[str, Any], masking_rate: float
    ) -> Tuple[Optional[Tensor], Tensor, Tensor]:
        """Forward pass for a single view.

        Returns:
            ``(pred, embs_padded, cell_embs)`` — *pred* is ``None`` when no decoder head.
        """
        batch = self._add_cls_token(batch)

        if masking_rate > 0:
            batch["values_masked"], batch["masked_positions"] = self._mask_values(
                batch["values"], masking_rate, ignore_idxs=[0]
            )
        else:
            batch["values_masked"] = batch["values"]
            batch["masked_positions"] = None

        padding_mask = (
            (batch["tokens"] == self.pad_token_id)
            if self.mask_padding
            else torch.zeros_like(batch["tokens"], dtype=torch.bool)
        )

        embs_padded, cell_embs = self._encode(
            batch["tokens"], batch["values_masked"], padding_mask
        )
        pred = self.expression_decoder(embs_padded) if self.expression_decoder else None

        # Store originals for MLM loss computation in the training loop
        batch["values_original"] = batch["values"]
        return pred, embs_padded, cell_embs

    # -- public interface --

    def encode_views(
        self,
        batch_1: Dict[str, Any],
        batch_2: Dict[str, Any],
        masking_rate: float = 0.0,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor, Tensor]:
        pred_1, _, cell_embs_1 = self._forward_one(batch_1, masking_rate)
        pred_2, _, cell_embs_2 = self._forward_one(batch_2, masking_rate)
        return pred_1, pred_2, cell_embs_1, cell_embs_2

    def encode_single(self, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        """Inference path: returns CLS and mean-pool embeddings."""
        context_size = batch["tokens"].shape[1]
        nonzero_cnt = (batch["tokens"] != self.pad_token_id).sum(dim=1)

        batch = self._add_cls_token(batch)
        padding_mask = (
            (batch["tokens"] == self.pad_token_id)
            if self.mask_padding
            else torch.zeros_like(batch["tokens"], dtype=torch.bool)
        )
        embs_padded, cell_embs = self._encode(
            batch["tokens"], batch["values"], padding_mask
        )
        pred = self.expression_decoder(embs_padded) if self.expression_decoder else None

        embs_mean = torch.stack(
            [embs_padded[i, ~padding_mask[i]].mean(dim=0) for i in range(len(embs_padded))],
            dim=0,
        )
        return {
            "pred": pred,
            "cls_cell_emb": cell_embs.float(),
            "mean_cell_emb": embs_mean.float(),
            "context_sizes": (
                int(context_size),
                nonzero_cnt[random.randint(0, len(nonzero_cnt) - 1)].item(),
            ),
        }


# ---------------------------------------------------------------------------
# MLP encoder
# ---------------------------------------------------------------------------


class MLPCellEncoder(CellEncoder, DenseVectorMixin):
    """MLP encoder: converts variable-length token/value pairs to a fixed-size
    dense vector (one position per gene), then passes through an MLP.

    Panel selection = masking (zero out non-panel genes in the dense vector).
    """

    def __init__(
        self,
        config: dict,
        vocab_size: int,
        pad_token_id: int,
        cls_token_id: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id

        gene_ordering: str = config.get("gene_ordering", "by_token_id")
        gene_order_seed: int = config.get("gene_order_seed", 42)
        self._create_gene_ordering(gene_ordering, gene_order_seed)

        mlp_hidden_dims: List[int] = config.get("mlp_hidden_dims", [512, 256, 128])
        self.mlp_output_dim: int = config.get("mlp_output_dim", 512)
        self.decoder_head: bool = config.get("decoder_head", False)

        layer_dims = [vocab_size] + mlp_hidden_dims + [self.mlp_output_dim]
        self.mlp = BaseMLP(layer_dims, activation="leaky_relu")

        if self.decoder_head:
            self.expression_decoder: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.mlp_output_dim, self.mlp_output_dim),
                nn.LeakyReLU(),
                nn.Linear(self.mlp_output_dim, vocab_size),
            )
        else:
            self.expression_decoder = None

    def get_output_dim(self) -> int:
        return self.mlp_output_dim

    def encode_views(
        self,
        batch_1: Dict[str, Any],
        batch_2: Dict[str, Any],
        masking_rate: float = 0.0,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor, Tensor]:
        results = []
        for batch in (batch_1, batch_2):
            panel_mask = self._create_panel_mask(batch["panel"])
            fixed = self._tokens_to_fixed_vector(batch["tokens"], batch["values"], panel_mask)

            if masking_rate > 0:
                fixed_masked, mask = self._mask_values(fixed, masking_rate)
                batch["masked_positions"] = mask
            else:
                fixed_masked = fixed
                batch["masked_positions"] = None

            batch["values_original"] = fixed

            cell_embs = self.mlp(fixed_masked)
            pred = self.expression_decoder(cell_embs) if self.expression_decoder else None
            results.append((pred, cell_embs))

        (pred_1, embs_1), (pred_2, embs_2) = results
        return pred_1, pred_2, embs_1, embs_2

    def encode_single(self, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        panel_mask = torch.ones(
            batch["tokens"].shape[0],
            self.vocab_size,
            device=batch["tokens"].device,
            dtype=torch.float32,
        )
        fixed = self._tokens_to_fixed_vector(batch["tokens"], batch["values"], panel_mask)
        cell_embs = self.mlp(fixed)
        return {
            "pred": None,
            "cls_cell_emb": cell_embs.float(),
            "mean_cell_emb": cell_embs.float(),
        }


# ---------------------------------------------------------------------------
# Hybrid encoder (STACK-style MLP + transformer)
# ---------------------------------------------------------------------------


class HybridCellEncoder(CellEncoder, DenseVectorMixin):
    """Hybrid encoder: STACK-style MLP gene-reduction front-end followed by a
    transformer encoder.

    Architecture::

        ALL genes (panel-masked) → gene_reduction MLP →
        [n_reduction_tokens, reduction_token_dim] → project to dim_model →
        Transformer encoder → CLS embedding
    """

    def __init__(
        self,
        config: dict,
        vocab_size: int,
        pad_token_id: int,
        cls_token_id: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id

        gene_ordering: str = config.get("gene_ordering", "by_token_id")
        gene_order_seed: int = config.get("gene_order_seed", 42)
        self._create_gene_ordering(gene_ordering, gene_order_seed)

        # STACK-style gene reduction
        self.n_reduction_tokens: int = config.get("n_reduction_tokens", 100)
        self.reduction_token_dim: int = config.get("reduction_token_dim", 8)
        self.dim_model: int = config["dim_model"]
        self.dropout_rate: float = config.get("dropout", 0.2)
        self.num_head: int = config["num_head"]
        self.dim_hid: int = config["dim_hid"]
        self.nlayers: int = config["nlayers"]

        self.gene_reduction = nn.Sequential(
            nn.Linear(vocab_size, self.n_reduction_tokens * self.reduction_token_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )

        # Learnable positional embedding for synthetic tokens
        self.gene_pos_embedding = nn.Parameter(
            torch.randn(self.n_reduction_tokens, self.reduction_token_dim)
        )

        # Bridge: reduction_token_dim → dim_model
        if self.reduction_token_dim != self.dim_model:
            self.token_projection: nn.Module = nn.Linear(
                self.reduction_token_dim, self.dim_model
            )
        else:
            self.token_projection = nn.Identity()

        # Learnable CLS token
        self.cls_embedding = nn.Parameter(torch.randn(1, 1, self.dim_model))

        # Transformer encoder
        encoder_layer = FlashTransformerEncoderLayer(
            self.dim_model, self.num_head, self.dim_hid,
            self.dropout_rate, batch_first=True,
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, self.nlayers)

    def get_output_dim(self) -> int:
        return self.dim_model

    def _encode_dense(self, dense_vector: Tensor) -> Tensor:
        """Encode a dense gene-expression vector into a cell embedding.

        Pipeline:
            1. Gene reduction MLP → synthetic tokens.
            2. Add learnable positional embedding.
            3. Project to transformer ``dim_model``.
            4. Prepend learnable CLS token.
            5. Transformer encoder (flash-attention).
            6. Return CLS embedding.
        """
        batch_size = dense_vector.size(0)

        reduced = self.gene_reduction(dense_vector)
        tokens = reduced.reshape(batch_size, self.n_reduction_tokens, self.reduction_token_dim)
        tokens = tokens + self.gene_pos_embedding
        tokens = self.token_projection(tokens)

        cls = self.cls_embedding.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        seq_len = tokens.size(1)
        cu_seqlens = torch.arange(
            0, (batch_size + 1) * seq_len, seq_len,
            dtype=torch.int32, device=tokens.device,
        )
        tokens_2d = tokens.reshape(-1, self.dim_model)
        embs_2d = self.transformer_encoder(
            tokens_2d, cu_seqlens=cu_seqlens, max_seqlen=seq_len,
        )
        embs = embs_2d.reshape(batch_size, seq_len, self.dim_model)
        return embs[:, 0, :]  # CLS embedding

    def encode_views(
        self,
        batch_1: Dict[str, Any],
        batch_2: Dict[str, Any],
        masking_rate: float = 0.0,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Tensor, Tensor]:
        results = []
        for batch in (batch_1, batch_2):
            panel_mask = self._create_panel_mask(batch["panel"])
            dense = self._tokens_to_fixed_vector(batch["tokens"], batch["values"], panel_mask)

            if masking_rate > 0:
                dense_masked, mask = self._mask_values(dense, masking_rate)
                batch["masked_positions"] = mask
            else:
                dense_masked = dense
                batch["masked_positions"] = None

            batch["values_original"] = dense
            cell_embs = self._encode_dense(dense_masked)
            results.append(cell_embs)

        embs_1, embs_2 = results
        return None, None, embs_1, embs_2

    def encode_single(self, batch: Dict[str, Any]) -> Dict[str, Tensor]:
        panel_mask = torch.ones(
            batch["tokens"].shape[0],
            self.vocab_size,
            device=batch["tokens"].device,
            dtype=torch.float32,
        )
        dense = self._tokens_to_fixed_vector(batch["tokens"], batch["values"], panel_mask)
        cell_embs = self._encode_dense(dense)
        return {
            "pred": None,
            "cls_cell_emb": cell_embs.float(),
            "mean_cell_emb": cell_embs.float(),
        }


# ---------------------------------------------------------------------------
# Encoder registry
# ---------------------------------------------------------------------------

ENCODER_REGISTRY: Dict[str, type] = {
    "transformer": TransformerCellEncoder,
    "mlp": MLPCellEncoder,
    "hybrid": HybridCellEncoder,
}


def build_encoder(
    config: dict,
    vocab_size: int,
    pad_token_id: int,
    cls_token_id: int,
) -> CellEncoder:
    """Build a cell encoder from the model config.

    The encoder type is determined by ``config['encoder_type']``
    (default: ``'transformer'``).

    Args:
        config: Model configuration dict (Hydra/OmegaConf resolved).
        vocab_size: Total number of gene tokens.
        pad_token_id: Padding token ID.
        cls_token_id: CLS token ID.

    Returns:
        Instantiated ``CellEncoder`` subclass.

    Raises:
        ValueError: If the encoder type is not recognized.
    """
    encoder_type: str = config.get("encoder_type", "transformer")
    encoder_cls = ENCODER_REGISTRY.get(encoder_type)
    if encoder_cls is None:
        raise ValueError(
            f"Unknown encoder_type: {encoder_type!r}. "
            f"Available: {list(ENCODER_REGISTRY)}"
        )
    return encoder_cls(
        config=config,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
        cls_token_id=cls_token_id,
    )
