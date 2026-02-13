import os
import sys
from typing import List, Optional
import wandb
import lightning as L
import torch
import torch.nn.functional as F
from torch import Tensor, nn, optim
from itertools import combinations
import random
from torchmetrics.classification import BinaryAccuracy, MulticlassAccuracy
from torchmetrics.functional.regression import r2_score
import numpy as np
from torch.distributed.nn.functional import all_gather
from collections import defaultdict
from functools import partial
from .modules.bert_padding import unpad_input, pad_input
from .modules.flash_attention_layer import FlashTransformerEncoderLayer
from .modules.transformer import TransformerEncoder
from .modules.hyperbolic_utils import ToPoincare, HyperbolicDistanceLayer, hyperbolic_logits
from typing import List

# set random seed
random.seed(42)

# Print statement to verify editable install is active (use stderr with flush to ensure visibility in logs)
sys.stderr.write("[scConcept model.py] ✅ Using EDITABLE INSTALL - Changes to this file are active!\n")
sys.stderr.flush()

class BaseTransformerModel(L.LightningModule):
    MASK_VALUE = -1
    CLS_VALUE = -2

    def __init__(
        self,
        config,
        pad_token_id: int,
        cls_token_id: int,
        debug: bool = False,
    ):
        # Call LightningModule.__init__() directly instead of super() to avoid
        # issues with multiple inheritance when used in ContrastiveModel.
        # ContrastiveModel explicitly calls both parent __init__ methods.
        L.LightningModule.__init__(self)
        self.debug = debug
        self.flash_attention = config['flash_attention']
        self.dim_model = config['dim_model']
        self.dim_hid = config['dim_hid']
        self.num_head = config['num_head']
        self.nlayers = config['nlayers']
        self.dropout = config['dropout']
        self.decoder_head = config['decoder_head']
        self.mask_padding = config['mask_padding']
        self.input_encoding = config['input_encoding']
        self.PAD_TOKEN_ID = pad_token_id
        self.CLS_TOKEN_ID = cls_token_id
        self.masking_rate = config['training']['masking_rate']
        self.lr = config['training']['lr']
        self.weight_decay = config['training']['weight_decay']
        self.optimizer_class = config['training']['optimizer_class']
        self.scheduler = config['training']['scheduler']
        self.warmup = config['training']['warmup']
        self.max_steps = config['training']['max_steps']
        self.min_lr = config['training']['min_lr']
        self.values_only_sanity_check = config['values_only_sanity_check']
        self.data_loading_speed_sanity_check = config['data_loading_speed_sanity_check']

        encoder_layers = FlashTransformerEncoderLayer(
            self.dim_model, self.num_head, self.dim_hid, self.dropout, batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(encoder_layers, self.nlayers)
        # self.transformer_encoder = torch.compile(self.transformer_encoder) #todo: check compilation

        if self.decoder_head:
            self.expression_decoder = GeneExpressionDecoder(self.dim_model)

    def _encode(
        self,
        tokens: Tensor,
        values: Tensor,
        src_key_padding_mask: Tensor,
    ) -> Tensor:

        batch_size = tokens.size(0)
        tokens, indices, cu_seqlens, max_seqlen, seqlens = unpad_input(tokens.unsqueeze(-1), ~src_key_padding_mask)
        tokens = tokens.squeeze(-1)
        seqlens = list(seqlens)
        
        # seqlens = [len(t) for t in tokens]
        # cu_seqlens = torch.cumsum(torch.tensor([0] + seqlens, device=self.device, dtype=torch.int32), dim=0, dtype=torch.int32)
        # max_seqlen = max([len(t) for t in tokens])
        # tokens = torch.cat(tokens, dim=0)
        
        gene_embs = self._encode_gene_tokens(tokens) # (total_len, dim_model)
        
        if self.input_encoding == 'rank_encoding':
            total_embs = self.positional_encoder(gene_embs, seqlens=seqlens)
        elif self.input_encoding == 'value_encoding':
            values, _, _, _, _ = unpad_input(values.unsqueeze(-1), ~src_key_padding_mask)
            values = values.squeeze(-1)
            value_embs = self._encode_values(values)
            total_embs = gene_embs + value_embs
            # total_embs = torch.cat([gene_embs, value_embs], dim=-1)

        embs_jagged = self.transformer_encoder(total_embs, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        cell_embs_jagged = embs_jagged[cu_seqlens[:-1]]
        embs_padded = pad_input(embs_jagged, indices, batch_size, max_seqlen)
        cell_embs = embs_padded[:, 0, :]
        assert torch.equal(cell_embs_jagged, cell_embs), "cell_embs_jagged and cell_embs are not the same"
    
        
        # output = output.split(seqlens, dim=0)
        # assert [len(o) for o in output] == seqlens
        ############################## 3D ###############
        # gene_embs = self._encode_gene_tokens(tokens) # (batch, seq_len, dim_model)
        # total_embs = self.positional_encoder(gene_embs)
        # output = self.transformer_encoder(
        #     total_embs, key_padding_mask=src_key_padding_mask
        #     # total_embs, 
        # )
        #############################################
        return embs_padded, cell_embs

    def _encode_gene_tokens(self, tokens: Tensor) -> Tensor:
        raise NotImplementedError(
            "Subclasses must implement _encode_gene_tokens method.")

    def _encode_values(self, values: Tensor) -> Tensor:
        raise NotImplementedError(
            "Subclasses must implement _encode_values method.")

    def forward(self, input_tokens, input_values, src_key_padding_mask: Tensor = None):
        
        embs_padded, cell_embs = self._encode(input_tokens, input_values, src_key_padding_mask=src_key_padding_mask)
        pred = self.expression_decoder(embs_padded) if self.decoder_head else None
        
        return pred, embs_padded, cell_embs

    # _step, training_step, validation_step are implemented in BaseContrastiveModel


    # mask_values is implemented in BaseContrastiveModel

    def _mlm_loss(self, pred, target, mask=None):
        if mask is not None:
            if torch.any(mask):
                pred = pred[mask]
                target = target[mask]
            else:
                return torch.tensor(0.0, device=self.device)
        return F.mse_loss(pred.float(), target.float())


class StandardModel(BaseTransformerModel):
    def __init__(
        self,
        vocab_size: int,
        dim_model: int,
        num_head: int,
        dim_hid: int,
        nlayers: int,
        pad_token_id: int,
        cls_token_id: int,
        masking_rate: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        dropout: float = 0.2,
    ):
        super().__init__(dim_model,
                         num_head,
                         dim_hid,
                         nlayers,
                         pad_token_id,
                         cls_token_id,
                         masking_rate,
                         lr,
                         weight_decay,
                         dropout)
        self.vocab_size = vocab_size

        self.gene_token_encoder = GeneEncoder(
            self.vocab_size, self.dim_model, padding_idx=None
        )

        self.value_encoder = ContinuousValueEncoder(
            self.dim_model, dropout=0.0)

    def _step(self, batch):
        input_tokens, input_values = batch['tokens'], batch['values']
        input_values_masked, masked_positions = self.mask_values(input_values, self.masking_rate)
        pred = self(input_tokens, input_values_masked)
        
        loss = self._mlm_loss(pred, input_values, masked_positions)
        return loss

    def _encode_gene_tokens(self, tokens: Tensor) -> Tensor:
        return self.gene_token_encoder(tokens)

    def _encode_values(self, values: Tensor) -> Tensor:
        return self.value_encoder(values)


class GeneEncoder(nn.Module):
    def __init__(
        self,
        n_genes: int,
        emb_dim: int,
        padding_idx: Optional[int] = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            n_genes, emb_dim, padding_idx=padding_idx)
        self.enc_norm = nn.LayerNorm(emb_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.embedding(x)
        x = self.enc_norm(x)
        return x


class ContinuousValueEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0):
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

import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize the Positional Encoding module.
        
        Args:
            d_model (int): Dimensionality of the model (i.e., the embedding size).
            max_len (int): Maximum length of the input sequences.
        """
        super(PositionalEncoding, self).__init__()
        
        # Create a matrix to store the positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # Shape: (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # Shape: (d_model/2,)

        # Sinusoidal function for even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Cosine function for odd indices
        pe[:, 1::2] = torch.cos(position * div_term)

        # Add a batch dimension
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)  # Register as a buffer (non-trainable parameter)

    def forward(self, x: torch.Tensor, seqlens=None) -> torch.Tensor:
        """
        Forward pass for the positional encoding.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_model).
            
        Returns:
            torch.Tensor: Input tensor with positional encodings added.
        """
        if x.dim() == 3:
            seq_len = x.size(1)
            # Add positional encoding to input tensor
            x = x + self.pe[:, :seq_len, :].to(x.device)
        elif x.dim() == 2:
            assert seqlens is not None, "Sequence lengths must be provided for 2D input tensor."
            arange = partial(torch.arange, device=x.device)
            indices = torch.cat([arange(l) for l in seqlens])
            x = x + self.pe[0, indices, :].to(x.device)
            
        return x


class GeneExpressionDecoder(nn.Module):
    def __init__(self, dim_model: int):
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
    def __init__(self, layer_dims: List[int], activation: str = 'leaky_relu'):
        super().__init__()
        if activation == 'leaky_relu':
            activation = nn.LeakyReLU()
        elif activation == 'relu':
            activation = nn.ReLU()
        elif activation == 'sigmoid':
            activation = nn.Sigmoid()
        elif activation == 'tanh':
            activation = nn.Tanh()
        layers = []
        for i in range(len(layer_dims)-1):
            layers.append(nn.Linear(layer_dims[i], layer_dims[i+1]))
            layers.append(nn.LeakyReLU())
        self.fc = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc(x)







class BaseContrastiveModel(L.LightningModule):
    """
    Base class for contrastive models that shares all training/validation logic.
    Subclasses only need to implement architecture-specific forward passes.
    """
    MASK_VALUE = -1
    CLS_VALUE = -2
    
    def __init__(
        self,
        config,
        pad_token_id: int,
        cls_token_id: int,
        vocab_size: int,
        precomp_embs_key: str = None,
        world_size: int = 1,
        val_loader_names = [],
        debug: bool = False,
    ):
        # Only call super().__init__() if not already initialized.
        # This handles multiple inheritance (e.g., ContrastiveModel) where
        # BaseTransformerModel already initialized LightningModule.
        if not hasattr(self, '_modules'):
            super().__init__()
        self.debug = debug
        self.pad_token_id = pad_token_id
        self.cls_token_id = cls_token_id
        self.vocab_size = vocab_size
        self.precomp_embs_key = precomp_embs_key
        self.world_size = world_size
        self.val_loader_names = val_loader_names
        
        # Training config
        self.mlm_loss_weight = config['mlm_loss_weight']
        self.cont_loss_weight = config['cont_loss_weight']
        self.contrastive_loss = config['contrastive_loss']
        self.loss_switch_step = config['loss_switch_step']
        self.per_view_normalization = config['per_view_normalization']
        self.input_representation = config.get('input_representation', 'ranked')
        self.logit_scale_init_value = config['logit_scale_init_value']
        self.random_split = config.get('random_split', False)
        self.projection_dim = config.get('projection_dim', None)
        self.masking_rate = config['training']['masking_rate']
        self.mask_padding = config.get('mask_padding', False)
        self.lr = config['training']['lr']
        self.weight_decay = config['training']['weight_decay']
        self.optimizer_class = config['training']['optimizer_class']
        self.scheduler = config['training']['scheduler']
        self.warmup = config['training']['warmup']
        self.max_steps = config['training']['max_steps']
        self.min_lr = config['training']['min_lr']
        self.decoder_head = config.get('decoder_head', False)
        self.values_only_sanity_check = config.get('values_only_sanity_check', False)
        self.data_loading_speed_sanity_check = config.get('data_loading_speed_sanity_check', False)
        
        # Hyperbolic contrastive learning config
        self.use_hyperbolic = config.get('use_hyperbolic', False)
        self.hyperbolic_c = config.get('hyperbolic_c', 1.0)
        self.hyperbolic_train_c = config.get('hyperbolic_train_c', False)
        self.hyperbolic_train_x = config.get('hyperbolic_train_x', False)
        self.hyperbolic_riemannian = config.get('hyperbolic_riemannian', True)
        
        
        assert self.contrastive_loss in ['binary', 'multiclass']
        
        # Shared components
        self.binarcy_accuracy = BinaryAccuracy()
        self.logit_scale = nn.Parameter(
            torch.tensor(float(self.logit_scale_init_value)), 
            requires_grad=True
        )
        if self.projection_dim:
            self.projection = nn.Linear(self._get_output_dim(), self.projection_dim, bias=False)
        else:
            self.projection = None
        
        # Hyperbolic layers (will be initialized lazily or in subclass __init__)
        self.to_poincare = None
        self.hyperbolic_dist = None
        self._hyperbolic_initialized = False
            
        self.context_sizes = {'train': [], 'val': defaultdict(list)}
        
    
    def _init_hyperbolic_layers(self):
        """
        Initialize hyperbolic layers. Should be called in subclass __init__ after output_dim is known.
        """
        if self.use_hyperbolic and not self._hyperbolic_initialized:
            output_dim = self.projection_dim if self.projection_dim else self._get_output_dim()
            self.to_poincare = ToPoincare(
                c=self.hyperbolic_c,
                train_c=self.hyperbolic_train_c,
                train_x=self.hyperbolic_train_x,
                ball_dim=output_dim,
                riemannian=self.hyperbolic_riemannian
            )
            # Share curvature parameter if learnable, otherwise use same value
            if self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter):
                self.hyperbolic_dist = HyperbolicDistanceLayer(c=self.to_poincare.c)
            else:
                self.hyperbolic_dist = HyperbolicDistanceLayer(c=self.hyperbolic_c)
            self._hyperbolic_initialized = True
    
    def _get_output_dim(self) -> int:
        """Return the output dimension of the model. Must be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_output_dim")
    
    def _forward_pass(self, batch_1: dict, batch_2: dict) -> tuple:
        """
        Architecture-specific forward pass. Must be implemented by subclasses.
        
        Args:
            batch_1: Dictionary with 'tokens', 'values', 'panel', etc.
            batch_2: Dictionary with 'tokens', 'values', 'panel', etc.
        
        Returns:
            (pred_1, pred_2, cell_embs_1, cell_embs_2)
            - pred_1, pred_2: Predictions for MLM (or None)
            - cell_embs_1, cell_embs_2: Cell embeddings [batch_size, output_dim]
        """
        raise NotImplementedError("Subclasses must implement _forward_pass")
    
    def _preprocess_batch(self, batch: dict, stage: str = 'train') -> dict:
        """
        Preprocess batch before forward pass. Can be overridden by subclasses.
        Default implementation handles normalization and masking.
        """
        if self.values_only_sanity_check:
            batch['values'] = batch['values'][:, torch.randperm(batch['tokens'].size(1))]
        
        if self.per_view_normalization:
            batch['values'] = self.normalize(batch['values'])
        
        # Apply masking for MLM
        if self.masking_rate > 0:
            batch['values_masked'], batch['masked_positions'] = self.mask_values(
                batch['values'], self.masking_rate, ignore_idxs=[0] if hasattr(self, 'CLS_TOKEN_ID') else None
            )
        else:
            batch['values_masked'] = batch['values']
            batch['masked_positions'] = None
        
        return batch
    
    def mask_values(self, values: Tensor, rate: float, ignore_idxs=None) -> tuple:
        """Mask expression values for MLM."""
        mask = torch.rand(values.shape, device=values.device) < rate
        if ignore_idxs is not None:
            for idx in ignore_idxs:
                mask[:, idx] = False
        masked_values = values.clone()
        masked_values[mask] = self.MASK_VALUE
        return masked_values, mask
    
    def _mlm_loss(self, pred: Tensor, target: Tensor, mask: Tensor = None) -> Tensor:
        """Compute MLM loss."""
        if mask is not None:
            if torch.any(mask):
                pred = pred[mask]
                target = target[mask]
            else:
                return torch.tensor(0.0, device=self.device)
        return F.mse_loss(pred.float(), target.float())
    
    def normalize(self, values: Tensor, epsilon: float = 1e-3) -> Tensor:
        """
        Normalize expression values per cell.

        Behavior depends on ``input_representation`` (and optionally ``skip_log1p``):
        - ``ranked``: per-cell scale so sum = n_genes, then log1p (default).
        - ``log1p``: Stack-style — no per-cell normalization, only log1p on raw counts.
        When ``skip_log1p`` is set (e.g. data from lamin_dataloader already log-transformed),
        log1p is skipped and the tensor is returned as-is (after any scaling for ``ranked``).

        Args:
            values: Expression values tensor
            epsilon: Small value to avoid division by zero

        Returns:
            Normalized (and optionally log1p-transformed) values
        """
        representation = getattr(self, "input_representation", "ranked")
        if representation == "ranked":
            values = values.float() / (values.sum(dim=1, keepdim=True) + epsilon) * values.shape[1]

        # Check if we should skip log1p transformation (data already log-transformed)
        # This flag is set by extract_embeddings when data is already preprocessed
        if hasattr(self, "skip_log1p") and self.skip_log1p:
            if not hasattr(self, "_skip_log1p_printed"):
                print(
                    "[scConcept normalize] ✅ EDITABLE INSTALL ACTIVE - SKIPPING log1p (data already log-transformed)"
                )
                self._skip_log1p_printed = True
            return values

        values = torch.log1p(values)
        return values
    
    def _contrastive_binary_loss(self, logits):
        """Balanced neg/pos sampling + binary cross entropy."""
        batch_size = len(logits)
        same_cell_pred = F.sigmoid(logits)

        neg_pairs = list(combinations(range(batch_size), 2))
        neg_pairs = random.sample(neg_pairs, batch_size)
        pos_pairs = [(i, i) for i in range(batch_size)]

        cont_target = torch.cat(
            [torch.zeros(len(neg_pairs)), torch.ones(len(pos_pairs))]).to(self.device)
        cont_pred = torch.cat(
            [same_cell_pred[list(zip(*neg_pairs))], same_cell_pred[list(zip(*pos_pairs))]])
        loss_cont = F.binary_cross_entropy(cont_pred, cont_target)
        acc_cont = self.binarcy_accuracy(cont_pred, cont_target)
        return loss_cont, acc_cont

    def _clip_loss(self, logits):
        """CLIP-style symmetric contrastive loss."""
        loss_1, acc_cont_1, top5_acc_cont_1 = self._contrastive_multiclass_loss(logits)
        loss_2, acc_cont_2, top5_acc_cont_2 = self._contrastive_multiclass_loss(logits.t())
        return (loss_1 + loss_2) / 2.0, (acc_cont_1 + acc_cont_2) / 2.0, (top5_acc_cont_1 + top5_acc_cont_2) / 2.0

    def _contrastive_multiclass_loss(self, logits):
        """Multiclass contrastive loss (InfoNCE)."""
        cont_target = torch.arange(len(logits), device=self.device)
        loss_cont = F.cross_entropy(logits, cont_target)
        acc_cont = (logits.argmax(dim=1) == cont_target).float().mean()
        
        if len(logits) >= 5:
            top5_acc_cont = (logits.topk(5, dim=1)[1] == cont_target.unsqueeze(1)).any(dim=1).float().mean()
        else:
            top5_acc_cont = 0.0
        
        return loss_cont, acc_cont, top5_acc_cont
    
    def _knn_accuracy(self, logits, labels_1, labels_2, k=5, embs_1=None, embs_2=None):
        """
        Compute k-NN accuracy for evaluation.
        
        When use_hyperbolic=True, uses hyperbolic distance directly for KNN.
        Otherwise, uses logits (which are based on cosine similarity or Euclidean distance).
        
        Args:
            logits: Similarity/logit matrix [N, M] (used when not hyperbolic)
            labels_1: Labels for first set [N]
            labels_2: Labels for second set [M]
            k: Number of neighbors
            embs_1: Embeddings for first set [N, dim] (required if use_hyperbolic=True)
            embs_2: Embeddings for second set [M, dim] (required if use_hyperbolic=True)
        """
        if self.use_hyperbolic and embs_1 is not None and embs_2 is not None:
            # Use hyperbolic distance directly for KNN
            # Map to Poincaré ball
            hyp_embs_1 = self.to_poincare(embs_1)
            hyp_embs_2 = self.to_poincare(embs_2)
            
            # Get curvature
            c_val = self.to_poincare.c if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter)) else None
            
            # Compute pairwise hyperbolic distances
            # Expand for broadcasting: [N, 1, dim] and [1, M, dim]
            hyp_embs_1_expanded = hyp_embs_1.unsqueeze(1)  # [N, 1, dim]
            hyp_embs_2_expanded = hyp_embs_2.unsqueeze(0)  # [1, M, dim]
            
            # Compute distances: [N, M, 1] -> [N, M]
            distances = self.hyperbolic_dist(hyp_embs_1_expanded, hyp_embs_2_expanded, c=c_val).squeeze(-1)
            
            # Mask self-similarity (set diagonal to large value)
            if distances.shape[0] == distances.shape[1]:
                distances = distances + torch.eye(len(distances), device=self.device) * 1e10
            
            # Find k nearest neighbors (lowest distances)
            neighbors = distances.topk(k, dim=1, largest=False)[1]
        else:
            # Use logits (Euclidean/cosine similarity)
            # Mask diagonal (self-similarity)
            logits_diag = logits - torch.eye(len(logits), device=self.device) * self.logit_scale.exp() * 2
            # Find k nearest neighbors (highest logits = most similar)
            neighbors = logits_diag.topk(k, dim=1)[1]
        
        neighbor_labels = labels_2[neighbors]
        label_acc = (torch.mode(neighbor_labels, dim=1)[0] == labels_1).float().mean()
        return label_acc

    def _same_batch_score(self, logits, k=1):
        """Compute same-batch matching score."""
        logits_diag = logits - torch.eye(len(logits), device=self.device) * self.logit_scale.exp() * 2
        labels_1 = torch.cat([torch.zeros(len(logits)//2, device=self.device), torch.ones(len(logits)//2, device=self.device)], dim=0)
        labels_2 = torch.cat([torch.ones(len(logits)//2, device=self.device), torch.zeros(len(logits)//2, device=self.device)], dim=0)
        neighbors = logits_diag.topk(k, dim=1)[1]
        neighbor_labels = labels_2[neighbors]
        same_batch_score = (neighbor_labels == labels_1.unsqueeze(1)).float().mean()
        return same_batch_score
    
    def _validate_panels(self, panel_1, panel_2):
        """Validate panel consistency."""
        panel_1 = torch.cat(all_gather(panel_1), dim=0) if self.world_size > 1 else panel_1
        panel_2 = torch.cat(all_gather(panel_2), dim=0) if self.world_size > 1 else panel_2
        assert (panel_1[:, :5] == panel_1[0, :5]).all()
        assert (panel_2[:, :5] == panel_2[0, :5]).all()
        assert (panel_2 == self.pad_token_id).sum() == 0
    
    def configure_optimizers(self):
        """Configure optimizer and learning rate scheduler."""
        optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if self.optimizer_class == 'AdamW':
            optimizer = optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        
        if self.scheduler:
            if self.scheduler == 'warmup':
                lr_scheduler = WarmupScheduler(optimizer, warmup=self.warmup)
            elif self.scheduler == 'warmup_cosine':
                lr_scheduler = CosineWarmupScheduler(
                    optimizer,
                    warmup=self.warmup,
                    max_steps=self.max_steps,
                    min_lr=self.min_lr
                )
            return [optimizer], [{'scheduler': lr_scheduler, 'interval': 'step'}]
        else:
            return optimizer
    
    def on_train_epoch_end(self):
        """Log training statistics at end of epoch."""
        if self.global_rank == 0:
            max_size = 1000
            columns = ["panel_name", "panel_size_1", "panel_size_2", "context_size_1", "context_size_2", 
                      "nonzero_size_1", "nonzero_size_2", "min_1", "min_2", "max_1", "max_2", 
                      "panel_intersect", "token_intersect"]
            try:
                table = wandb.Table(columns=columns, data=self.context_sizes['train'][:max_size])
                self.logger.experiment.log({"train/sample_stats": table})
            except:
                pass
        self.context_sizes['train'] = []
    
    def on_validation_epoch_end(self):
        """Log validation statistics at end of epoch."""
        for val_name in self.val_loader_names:
            prefix = f'val/{val_name}' if val_name != 'same' else 'val'
            if self.global_rank == 0:
                max_size = 1000
                columns = ["panel_name", "panel_size_1", "panel_size_2", "context_size_1", "context_size_2", 
                          "nonzero_size_1", "nonzero_size_2", "min_1", "min_2", "max_1", "max_2", 
                          "panel_intersect", "token_intersect"]
                try:
                    table = wandb.Table(columns=columns, data=self.context_sizes['val'][val_name][:max_size])
                    self.logger.experiment.log({f"{prefix}/sample_stats": table})
                except:
                    pass
            self.context_sizes['val'][val_name] = []

    # ------------------------------------------------------------------
    # Shared training / validation step logic
    # Subclasses only need to implement _forward_pass().
    # ------------------------------------------------------------------

    def _step(self, batch, batch_idx, stage='train', random_split=False):
        """Shared training/validation step logic.

        Calls ``self._forward_pass(batch_1, batch_2)`` which is implemented by
        each concrete model subclass (ContrastiveModel, ContrastiveMLPModel,
        ContrastiveHybridModel).
        """
        assert stage in ['train', 'val'], f"Invalid stage: {stage}"
        
        batch_1 = {'tokens': batch['tokens_1'], 'values': batch['values_1'], 'panel': batch['panel_1']}
        batch_2 = {'tokens': batch['tokens_2'], 'values': batch['values_2'], 'panel': batch['panel_2']}

        
        panel_size_1 = batch_1['panel'].shape[1]
        panel_size_2 = batch_2['panel'].shape[1]
        context_size_1 = len(batch_1['tokens'][0])
        context_size_2 = len(batch_2['tokens'][0])
        nonzero_cnt_1 = (batch_1['tokens'][0] != self.pad_token_id).sum().item()
        nonzero_cnt_2 = (batch_2['tokens'][0] != self.pad_token_id).sum().item()
        try:
            min_1, min_2 = batch_1['values'][0].min().item(), batch_2['values'][0].min().item()
            max_1, max_2 = batch_1['values'][0].max().item(), batch_2['values'][0].max().item()
        except:
            min_1, min_2 = 0, 0
            max_1, max_2 = 0, 0
        
        panel_intersect = len(np.intersect1d(batch_1['panel'][0].cpu().numpy(), batch_2['panel'][0].cpu().numpy()))
        token_intersect = len(np.intersect1d(batch_1['tokens'][0].cpu().numpy(), batch_2['tokens'][0].cpu().numpy()))
        
        context_sizes = [
            batch['panel_name'],
            int(panel_size_1),
            int(panel_size_2),
            int(context_size_1),
            int(context_size_2),
            nonzero_cnt_1,
            nonzero_cnt_2,
            min_1, min_2,
            max_1, max_2,
            panel_intersect,
            token_intersect,
            ]
        
        if self.debug and batch_idx < 5 and stage == 'train':
            print(context_sizes)
            print('batch_1 values:', batch_1['values'][0])
            print('batch_2 values:', batch_2['values'][0])
        

        # Architecture-specific forward pass (implemented by subclasses)
        pred_1, pred_2, cell_embs_1, cell_embs_2 = self._forward_pass(batch_1, batch_2)
        
        # Get original values for MLM loss (stored during preprocessing)
        values_1_original = batch_1.get('values_original', batch_1['values'])
        values_2_original = batch_2.get('values_original', batch_2['values'])
        masked_positions_1 = batch_1.get('masked_positions')
        masked_positions_2 = batch_2.get('masked_positions')

        # MLM loss
        loss_mlm = torch.tensor(0.0, device=self.device)
        if self.mlm_loss_weight > 0 and pred_1 is not None and pred_2 is not None:
            loss_mlm = self._mlm_loss(pred_1, values_1_original, masked_positions_1) + \
                       self._mlm_loss(pred_2, values_2_original, masked_positions_2)
            
        
        # Gather embeddings from GPUs and concatenate them
        if self.world_size > 1:
            cell_embs_1 = torch.cat(all_gather(cell_embs_1), dim=0)
            cell_embs_2 = torch.cat(all_gather(cell_embs_2), dim=0)

        # Apply projection if needed
        if self.projection:
            cell_embs_1 = self.projection(cell_embs_1)
            cell_embs_2 = self.projection(cell_embs_2)

        
        # Compute contrastive logits (Euclidean or Hyperbolic)
        if self.precomp_embs_key and self.precomp_embs_key in batch:
            cell_embs_2 = torch.cat(all_gather(batch[self.precomp_embs_key]), dim=0)
            
            if self.use_hyperbolic:
                c_val = self.to_poincare.c if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter)) else None
                logits = hyperbolic_logits(
                    cell_embs_1, cell_embs_2, 
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val
                )
                
                cell_embs_concat_1 = torch.concat([cell_embs_1, cell_embs_2], dim=0)
                cell_embs_concat_2 = torch.concat([cell_embs_2, cell_embs_1], dim=0)
                logits_both_batch = hyperbolic_logits(
                    cell_embs_concat_1, cell_embs_concat_2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val
                )
            else:
                logits = (1.0 / (torch.cdist(cell_embs_1, cell_embs_2, p=2) + 1e-4)) * self.logit_scale.exp()
                
                cell_embs_concat_1 = torch.concat([cell_embs_1, cell_embs_2], dim=0)
                cell_embs_concat_2 = torch.concat([cell_embs_2, cell_embs_1], dim=0)
                logits_both_batch = (1.0 / (torch.cdist(cell_embs_concat_1, cell_embs_concat_2, p=2) + 1e-4)) * self.logit_scale.exp()

        else:
            if self.use_hyperbolic:
                c_val = self.to_poincare.c if (self.hyperbolic_train_c and isinstance(self.to_poincare.c, nn.Parameter)) else None
                logits = hyperbolic_logits(
                    cell_embs_1, cell_embs_2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val
                )
                
                cell_embs_concat_1 = torch.concat([cell_embs_1, cell_embs_2], dim=0)
                cell_embs_concat_2 = torch.concat([cell_embs_2, cell_embs_1], dim=0)
                logits_both_batch = hyperbolic_logits(
                    cell_embs_concat_1, cell_embs_concat_2,
                    self.to_poincare, self.hyperbolic_dist, self.logit_scale, c=c_val
                )
            else:
                cell_embs_1 = F.normalize(cell_embs_1, p=2, dim=1)
                cell_embs_2 = F.normalize(cell_embs_2, p=2, dim=1)
            
                logits = torch.mm(cell_embs_1, cell_embs_2.t()) * self.logit_scale.exp()
                
                cell_embs_concat_1 = torch.concat([cell_embs_1, cell_embs_2], dim=0)
                cell_embs_concat_2 = torch.concat([cell_embs_2, cell_embs_1], dim=0)
                logits_both_batch = torch.mm(cell_embs_concat_1, cell_embs_concat_2.t()) * self.logit_scale.exp()
            
        logit_size = len(logits_both_batch)
        logits_both_batch *= torch.roll(1 - torch.eye(logit_size, device=self.device), logit_size // 2, 1)

        if self.debug and self.world_size == 1 and self.global_rank == 0 and stage == 'train' and batch_idx % 1000 == 0:
            print('Argmax: ', logits_both_batch.argmax(dim=1))
            print(f'batch_1["tokens"][0]: {batch_1["tokens"][0]}')
            print(f'batch_1["values"][0]: {batch_1["values"][0]}')
            print(f'batch_2["tokens"][0]: {batch_2["tokens"][0]}')
            print(f'batch_2["values"][0]: {batch_2["values"][0]}')

            idx = int(logits_both_batch.argmax(dim=1)[0])
            if idx < logit_size //2:
                print(f'match in batch_2, {idx} tokens: ', batch_2['tokens'][idx])
                print(f'match in batch_2, {idx} values: ', batch_2['values'][idx])
            else:
                idx = idx - logit_size //2
                print(f'match in batch_1, {idx} tokens: ', batch_1['tokens'][idx])
                print(f'match in batch_1, {idx} values: ', batch_1['values'][idx])

        if self.contrastive_loss == 'binary':
            loss_cont, acc_cont = self._contrastive_binary_loss(logits)
            top5_acc_cont = 0
            loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch = self._contrastive_binary_loss(logits_both_batch)
        elif self.contrastive_loss == 'multiclass':
            loss_cont, acc_cont, top5_acc_cont = self._clip_loss(logits)
            loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch = self._contrastive_multiclass_loss(logits_both_batch)
        
        if self.global_step < self.loss_switch_step:
            loss = self.mlm_loss_weight * loss_mlm + self.cont_loss_weight * loss_cont
        else:
            loss = self.mlm_loss_weight * loss_mlm + self.cont_loss_weight * loss_cont_both_batch
        
        if stage != 'train' and 'cell_type' in batch:
            labels_1, labels_2 = batch['cell_type'], batch['cell_type']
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
                    self._knn_accuracy(logits, labels_1, labels_2, embs_1=cell_embs_1, embs_2=cell_embs_2) + 
                    self._knn_accuracy(logits.t(), labels_2, labels_1, embs_1=cell_embs_2, embs_2=cell_embs_1)
                )
            else:
                label_acc = 0.5 * (self._knn_accuracy(logits, labels_1, labels_2) + self._knn_accuracy(logits.t(), labels_2, labels_1))
            
        else:
            label_acc = 0.0
        
        if stage == 'train' and batch_idx % 100 == 0:
            global_rank = torch.tensor([self.global_rank]*len(batch_1['tokens']), device=self.device)
            if self.world_size > 1:
                global_rank = torch.cat(all_gather(global_rank), dim=0)
            if self.use_hyperbolic:
                global_rank_acc = 0.5 * (
                    self._knn_accuracy(logits, global_rank, global_rank, embs_1=cell_embs_1, embs_2=cell_embs_2) + 
                    self._knn_accuracy(logits.t(), global_rank, global_rank, embs_1=cell_embs_2, embs_2=cell_embs_1)
                )
            else:
                global_rank_acc = 0.5 * (self._knn_accuracy(logits, global_rank, global_rank) + self._knn_accuracy(logits.t(), global_rank, global_rank))
            self.log(f"{stage}/global_rank_acc", global_rank_acc, sync_dist=True)
        
        if stage != 'train':
            same_batch_score = self._same_batch_score(logits_both_batch, k=1)
            same_batch_score_top_5 = self._same_batch_score(logits_both_batch, k=5)
        else:
            same_batch_score = 0.0
            same_batch_score_top_5 = 0.0
                
        
        return loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont, loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch, label_acc, same_batch_score, same_batch_score_top_5, context_sizes

    def training_step(self, batch, batch_idx):
        if self.data_loading_speed_sanity_check:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("train/loss", loss, sync_dist=True)
            return loss
        
        loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont, loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch, label_acc, same_batch_score, same_batch_score_top_5, context_sizes = self._step(batch, batch_idx, stage='train', random_split=self.random_split)
        self.context_sizes['train'].append(context_sizes)
        self.log(f"train/label_acc", label_acc, sync_dist=True)
        self.log(f"train/acc_cont_{self.contrastive_loss}", acc_cont, sync_dist=True)
        self.log(f"train/acc_top5_cont_{self.contrastive_loss}", top5_acc_cont, sync_dist=True)
        self.log(f"train/acc_cont_both_batch_{self.contrastive_loss}", acc_cont_both_batch, sync_dist=True)
        self.log(f"train/acc_top5_cont_both_batch_{self.contrastive_loss}", top5_acc_cont_both_batch, sync_dist=True)
        self.log("train/loss_mlm", loss_mlm, sync_dist=True)
        self.log("train/loss_cont", loss_cont, sync_dist=True)
        self.log("train/loss", loss, sync_dist=True)
        
        # Log curvature if using hyperbolic contrastive learning
        if self.use_hyperbolic and self.to_poincare is not None:
            if isinstance(self.to_poincare.c, nn.Parameter):
                curvature = self.to_poincare.c.item()
            else:
                curvature = float(self.to_poincare.c)
            self.log("train/curvature", curvature, sync_dist=True)
        
        if self.debug and 'panel_1' in batch and 'panel_2' in batch and batch_idx % 100 == 0:
            self._validate_panels(batch['panel_1'], batch['panel_2'])

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        if self.data_loading_speed_sanity_check:
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("val/loss", loss, sync_dist=True)
            return loss
        val_name = self.val_loader_names[dataloader_idx]
        
        # Store current val_name for label transfer accumulation (used in _step)
        self._current_val_name = val_name
        
        loss, loss_mlm, loss_cont, acc_cont, top5_acc_cont, loss_cont_both_batch, acc_cont_both_batch, top5_acc_cont_both_batch, label_acc, same_batch_score, same_batch_score_top_5, context_sizes = self._step(batch, batch_idx, stage='val', random_split=False)
        self.context_sizes['val'][val_name].append(context_sizes)
        prefix = prefix=f'val/{val_name}' if val_name != 'same' else 'val'
        self.log(f"{prefix}/label_acc", label_acc, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/same_batch_score", same_batch_score, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/same_batch_score_top_5", same_batch_score_top_5, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_cont_{self.contrastive_loss}", acc_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_top5_cont_{self.contrastive_loss}", top5_acc_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_cont_both_batch_{self.contrastive_loss}", acc_cont_both_batch, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/acc_top5_cont_both_batch_{self.contrastive_loss}", top5_acc_cont_both_batch, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_mlm", loss_mlm, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss_cont", loss_cont, sync_dist=True, add_dataloader_idx=False)
        self.log(f"{prefix}/loss", loss, sync_dist=True, add_dataloader_idx=False)
        
        # Log curvature if using hyperbolic contrastive learning
        if self.use_hyperbolic and self.to_poincare is not None:
            if isinstance(self.to_poincare.c, nn.Parameter):
                curvature = self.to_poincare.c.item()
            else:
                curvature = float(self.to_poincare.c)
            self.log(f"{prefix}/curvature", curvature, sync_dist=True, add_dataloader_idx=False)
        
        if self.debug and 'panel_1' in batch and 'panel_2' in batch and batch_idx % 100 == 0:
            self._validate_panels(batch['panel_1'], batch['panel_2'])


class ContrastiveMLPModel(BaseContrastiveModel):
    """
    MLP-based contrastive model where panels mask specific gene positions.
    
    Key features:
    - Fixed gene positions (vocab_size input size)
    - Panel selection = masking (zero out non-panel genes)
    - MLP instead of transformer
    - Gene ordering strategy (random, by_token_id, sorted)
    """
    
    def __init__(
        self,
        config,
        pad_token_id: int,
        cls_token_id: int,
        vocab_size: int,
        precomp_embs_key: str = None,
        world_size: int = 1,
        val_loader_names = [],
        debug: bool = False,
        gene_ordering: str = 'by_token_id',
        gene_order_seed: int = 42,
    ):
        # Initialize base class first
        super().__init__(
            config, pad_token_id, cls_token_id, vocab_size,
            precomp_embs_key, world_size, val_loader_names, debug
        )
        
        self.gene_ordering = gene_ordering
        self.gene_order_seed = gene_order_seed
        
        # MLP architecture configuration
        mlp_hidden_dims = config.get('mlp_hidden_dims', [512, 256, 128])
        self.mlp_output_dim = config.get('mlp_output_dim', 512)
        
        # Create fixed gene ordering
        self._create_gene_ordering()
        
        # Build MLP: input is vocab_size (one position per gene)
        layer_dims = [vocab_size] + mlp_hidden_dims + [self.mlp_output_dim]
        self.mlp = BaseMLP(layer_dims, activation='leaky_relu')
        
        # Override projection if needed (use mlp_output_dim)
        if self.projection_dim:
            self.projection = nn.Linear(self.mlp_output_dim, self.projection_dim, bias=False)
        
        # Decoder for MLM (if needed)
        if self.decoder_head:
            self.expression_decoder = nn.Sequential(
                nn.Linear(self.mlp_output_dim, self.mlp_output_dim),
                nn.LeakyReLU(),
                nn.Linear(self.mlp_output_dim, vocab_size)  # Predict all genes
            )
        else:
            self.expression_decoder = None
        
        # Initialize hyperbolic layers now that we know the output dimension
        if self.use_hyperbolic:
            self._init_hyperbolic_layers()
    
    def _get_output_dim(self) -> int:
        """Return the output dimension of the MLP."""
        return self.mlp_output_dim
    
    def _create_gene_ordering(self):
        """
        Create a fixed mapping from gene tokens to positions in the input vector.
        
        Strategies:
        - 'by_token_id': Position = token_id (simple, deterministic)
        - 'random': Random permutation (fixed by seed)
        - 'sorted': Sorted by token_id (deterministic, same as by_token_id)
        """
        if self.gene_ordering == 'by_token_id':
            # Simple: position i corresponds to token i
            self.token_to_position = {i: i for i in range(self.vocab_size)}
            self.position_to_token = {i: i for i in range(self.vocab_size)}
        
        elif self.gene_ordering == 'random':
            # Random permutation fixed by seed
            rng = np.random.default_rng(self.gene_order_seed)
            tokens = np.arange(self.vocab_size)
            positions = rng.permutation(tokens)
            self.token_to_position = {int(t): int(p) for t, p in zip(tokens, positions)}
            self.position_to_token = {int(p): int(t) for t, p in zip(tokens, positions)}
        
        elif self.gene_ordering == 'sorted':
            # Sorted by token ID (already sorted, but explicit)
            self.token_to_position = {i: i for i in range(self.vocab_size)}
            self.position_to_token = {i: i for i in range(self.vocab_size)}
        
        else:
            raise ValueError(f"Unknown gene_ordering: {self.gene_ordering}. Must be one of: 'by_token_id', 'random', 'sorted'")
        
        # Create tensor for efficient lookup
        self.register_buffer(
            'token_to_position_tensor',
            torch.tensor([self.token_to_position.get(i, -1) for i in range(self.vocab_size)], 
                        dtype=torch.long)
        )
    
    def _tokens_to_fixed_vector(
        self, 
        tokens: Tensor, 
        values: Tensor,
        panel_mask: Tensor = None
    ) -> Tensor:
        """
        Convert variable-length token/value pairs to fixed-size vector.

        Uses vectorized ``torch.scatter_`` for GPU-efficient operation.

        Args:
            tokens: [batch_size, seq_len] - Gene token IDs
            values: [batch_size, seq_len] - Expression values
            panel_mask: [batch_size, vocab_size] - Mask for panel genes (1 if in panel, 0 if not)

        Returns:
            fixed_vector: [batch_size, vocab_size] - Fixed-size gene expression vector
        """
        batch_size = tokens.shape[0]
        device = tokens.device

        fixed_vector = torch.zeros(batch_size, self.vocab_size, device=device, dtype=values.dtype)

        # Vectorized scatter: identify valid tokens, map to positions, scatter values
        valid = (tokens != self.pad_token_id) & (tokens >= 0) & (tokens < self.vocab_size)
        positions = self.token_to_position_tensor[tokens.clamp(min=0, max=self.vocab_size - 1)]
        positions = (positions * valid.long()).clamp(min=0)
        fixed_vector.scatter_(1, positions, values * valid.float())

        if panel_mask is not None:
            fixed_vector = fixed_vector * panel_mask

        return fixed_vector

    def _create_panel_mask(self, panel_tokens: Tensor) -> Tensor:
        """
        Create a binary mask for panel genes.

        Uses vectorized ``torch.scatter_`` for GPU-efficient operation.

        Args:
            panel_tokens: [batch_size, panel_size] - Token IDs in the panel

        Returns:
            mask: [batch_size, vocab_size] - 1 if gene is in panel, 0 otherwise
        """
        batch_size = panel_tokens.shape[0]
        device = panel_tokens.device
        mask = torch.zeros(batch_size, self.vocab_size, device=device, dtype=torch.float32)

        valid = (panel_tokens != self.pad_token_id) & (panel_tokens >= 0) & (panel_tokens < self.vocab_size)
        positions = self.token_to_position_tensor[panel_tokens.clamp(min=0, max=self.vocab_size - 1)]
        positions = (positions * valid.long()).clamp(min=0)
        mask.scatter_(1, positions, valid.float())

        return mask
    
    def _preprocess_batch(self, batch: dict, stage: str = 'train') -> dict:
        """
        Override preprocessing for MLP: we'll handle masking on fixed vectors.
        """
        if self.values_only_sanity_check:
            batch['values'] = batch['values'][:, torch.randperm(batch['tokens'].size(1))]
        
        if self.per_view_normalization:
            batch['values'] = self.normalize(batch['values'])
        
        # For MLP, we don't mask here - we'll mask on fixed vectors in _forward_pass
        # But we still need to store the original values
        batch['values_masked'] = batch['values']  # Will be masked in _forward_pass
        batch['masked_positions'] = None  # Will be set in _forward_pass
        
        return batch
    
    def _forward_pass(self, batch_1: dict, batch_2: dict) -> tuple:
        """
        MLP-specific forward pass.
        
        Args:
            batch_1: Dictionary with 'tokens', 'values', 'panel', etc.
            batch_2: Dictionary with 'tokens', 'values', 'panel', etc.
        
        Returns:
            (pred_1, pred_2, cell_embs_1, cell_embs_2)
        """
        # Preprocess batches (normalization)
        batch_1 = self._preprocess_batch(batch_1)
        batch_2 = self._preprocess_batch(batch_2)
        
        # Create panel masks
        panel_mask_1 = self._create_panel_mask(batch_1['panel'])
        panel_mask_2 = self._create_panel_mask(batch_2['panel'])
        
        # Convert to fixed-size vectors (original values)
        fixed_vector_1_original = self._tokens_to_fixed_vector(
            batch_1['tokens'], 
            batch_1['values'], 
            panel_mask_1
        )
        fixed_vector_2_original = self._tokens_to_fixed_vector(
            batch_2['tokens'], 
            batch_2['values'], 
            panel_mask_2
        )
        
        # Apply MLM masking on fixed vectors if needed
        if self.masking_rate > 0:
            fixed_vector_1_masked, mask_1 = self.mask_values(fixed_vector_1_original, self.masking_rate)
            fixed_vector_2_masked, mask_2 = self.mask_values(fixed_vector_2_original, self.masking_rate)
            batch_1['masked_positions'] = mask_1
            batch_2['masked_positions'] = mask_2
        else:
            fixed_vector_1_masked = fixed_vector_1_original
            fixed_vector_2_masked = fixed_vector_2_original
            batch_1['masked_positions'] = None
            batch_2['masked_positions'] = None
        
        # Store original values for MLM loss
        batch_1['values_original'] = fixed_vector_1_original
        batch_2['values_original'] = fixed_vector_2_original
        
        # Pass through MLP
        cell_embs_1 = self.mlp(fixed_vector_1_masked)  # [batch_size, mlp_output_dim]
        cell_embs_2 = self.mlp(fixed_vector_2_masked)  # [batch_size, mlp_output_dim]
        
        # Optional projection
        if self.projection:
            cell_embs_1 = self.projection(cell_embs_1)
            cell_embs_2 = self.projection(cell_embs_2)
        
        # Decoder prediction (for MLM)
        pred_1 = None
        pred_2 = None
        if self.decoder_head and self.expression_decoder:
            pred_1 = self.expression_decoder(cell_embs_1)  # [batch_size, vocab_size]
            pred_2 = self.expression_decoder(cell_embs_2)  # [batch_size, vocab_size]
        
        return pred_1, pred_2, cell_embs_1, cell_embs_2
    
    def predict_step(self, batch, batch_idx):
        """Predict step for embedding extraction."""
        tokens = batch['tokens']
        values = batch['values']
        
        # Create a mask that includes all genes (no panel restriction for inference)
        panel_mask = torch.ones(
            tokens.shape[0], 
            self.vocab_size, 
            device=tokens.device, 
            dtype=torch.float32
        )
        
        # Convert to fixed vector
        fixed_vector = self._tokens_to_fixed_vector(tokens, values, panel_mask)
        
        # Apply normalization if needed
        if self.per_view_normalization:
            fixed_vector = self.normalize(fixed_vector)
        
        # Pass through MLP
        cell_embs = self.mlp(fixed_vector)
        
        # Apply projection if needed
        if self.projection:
            cell_embs = self.projection(cell_embs)
        
        return {
            'pred': None,
            'cls_cell_emb': cell_embs.float(),
            'mean_cell_emb': cell_embs.float(),  # Same for MLP (no sequence to mean over)
        }


class ContrastiveHybridModel(BaseContrastiveModel):
    """
    Hybrid model combining STACK's MLP gene-reduction front-end with
    scConcept's transformer encoder and contrastive learning framework.

    Architecture:
        ALL genes (log1p, panel-masked) -> gene_reduction MLP ->
        [n_reduction_tokens, reduction_token_dim] -> project to dim_model ->
        Transformer encoder -> CLS embedding -> Contrastive loss

    The MLP compresses the full dense gene-expression vector into a small
    set of *synthetic tokens* (like STACK's ``n_hidden``), which are then
    processed by the same transformer encoder used in ``ContrastiveModel``.
    Panels still create the two contrastive views by zeroing non-panel genes
    in the dense vector.

    Args:
        config: Hydra/OmegaConf model config dict.
        pad_token_id: Token id used for padding.
        cls_token_id: Token id used for CLS (unused directly, kept for API compat).
        vocab_size: Total number of genes in the vocabulary.
        precomp_embs_key: Optional key for precomputed embeddings.
        world_size: Number of distributed processes.
        val_loader_names: List of validation loader names.
        debug: Whether to enable debug logging.
        gene_ordering: Strategy for mapping tokens to dense-vector positions.
        gene_order_seed: Seed for the random gene ordering strategy.
    """

    def __init__(
        self,
        config,
        pad_token_id: int,
        cls_token_id: int,
        vocab_size: int,
        precomp_embs_key: str = None,
        world_size: int = 1,
        val_loader_names: List[str] = [],
        debug: bool = False,
        gene_ordering: str = 'by_token_id',
        gene_order_seed: int = 42,
    ):
        super().__init__(
            config, pad_token_id, cls_token_id, vocab_size,
            precomp_embs_key, world_size, val_loader_names, debug,
        )

        self.gene_ordering = gene_ordering
        self.gene_order_seed = gene_order_seed

        # --- STACK-style gene reduction ---
        self.n_reduction_tokens: int = config.get('n_reduction_tokens', 100)
        self.reduction_token_dim: int = config.get('reduction_token_dim', 8)
        self.dim_model: int = config['dim_model']
        self.dropout_rate: float = config.get('dropout', 0.2)
        self.num_head: int = config['num_head']
        self.dim_hid: int = config['dim_hid']
        self.nlayers: int = config['nlayers']

        self.gene_reduction = nn.Sequential(
            nn.Linear(vocab_size, self.n_reduction_tokens * self.reduction_token_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
        )

        # Learnable positional embedding for synthetic tokens (same shape as STACK)
        self.gene_pos_embedding = nn.Parameter(
            torch.randn(self.n_reduction_tokens, self.reduction_token_dim)
        )

        # Bridge: reduction_token_dim -> dim_model (identity when equal)
        if self.reduction_token_dim != self.dim_model:
            self.token_projection: nn.Module = nn.Linear(
                self.reduction_token_dim, self.dim_model
            )
        else:
            self.token_projection = nn.Identity()

        # Learnable CLS token in transformer dim
        self.cls_embedding = nn.Parameter(torch.randn(1, 1, self.dim_model))

        # scConcept transformer encoder (identical architecture to ContrastiveModel)
        encoder_layer = FlashTransformerEncoderLayer(
            self.dim_model, self.num_head, self.dim_hid,
            self.dropout_rate, batch_first=True,
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, self.nlayers)

        # Gene ordering for _tokens_to_fixed_vector
        self._create_gene_ordering()

        # Override projection if needed
        if self.projection_dim:
            self.projection = nn.Linear(self.dim_model, self.projection_dim, bias=False)

        # Initialize hyperbolic layers now that output dim is known
        if self.use_hyperbolic:
            self._init_hyperbolic_layers()

    # ------------------------------------------------------------------
    # Required overrides from BaseContrastiveModel
    # ------------------------------------------------------------------

    def _get_output_dim(self) -> int:
        """Return the output dimension (transformer dim_model)."""
        return self.dim_model

    # ------------------------------------------------------------------
    # Gene ordering / dense-vector helpers (shared logic with ContrastiveMLPModel)
    # ------------------------------------------------------------------

    def _create_gene_ordering(self) -> None:
        """Create a fixed mapping from gene tokens to positions in the input vector.

        Strategies:
        - ``by_token_id``: Position = token_id (simple, deterministic).
        - ``random``: Random permutation fixed by seed.
        - ``sorted``: Same as ``by_token_id`` (explicit alias).
        """
        if self.gene_ordering == 'by_token_id':
            self.token_to_position = {i: i for i in range(self.vocab_size)}
        elif self.gene_ordering == 'random':
            rng = np.random.default_rng(self.gene_order_seed)
            positions = rng.permutation(self.vocab_size)
            self.token_to_position = {int(t): int(p) for t, p in enumerate(positions)}
        elif self.gene_ordering == 'sorted':
            self.token_to_position = {i: i for i in range(self.vocab_size)}
        else:
            raise ValueError(
                f"Unknown gene_ordering: {self.gene_ordering}. "
                "Must be one of: 'by_token_id', 'random', 'sorted'"
            )
        self.register_buffer(
            'token_to_position_tensor',
            torch.tensor(
                [self.token_to_position.get(i, -1) for i in range(self.vocab_size)],
                dtype=torch.long,
            ),
        )

    def _tokens_to_fixed_vector(
        self,
        tokens: Tensor,
        values: Tensor,
        panel_mask: Tensor = None,
    ) -> Tensor:
        """Scatter token/value pairs into a fixed-size dense vector (vectorized)."""
        batch_size = tokens.shape[0]
        fixed = torch.zeros(batch_size, self.vocab_size, device=tokens.device, dtype=values.dtype)

        valid = (tokens != self.pad_token_id) & (tokens >= 0) & (tokens < self.vocab_size)
        positions = self.token_to_position_tensor[tokens.clamp(min=0, max=self.vocab_size - 1)]
        positions = (positions * valid.long()).clamp(min=0)
        fixed.scatter_(1, positions, values * valid.float())

        if panel_mask is not None:
            fixed = fixed * panel_mask
        return fixed

    def _create_panel_mask(self, panel_tokens: Tensor) -> Tensor:
        """Create a binary mask for panel genes (vectorized)."""
        batch_size = panel_tokens.shape[0]
        mask = torch.zeros(batch_size, self.vocab_size, device=panel_tokens.device, dtype=torch.float32)

        valid = (
            (panel_tokens != self.pad_token_id)
            & (panel_tokens >= 0)
            & (panel_tokens < self.vocab_size)
        )
        positions = self.token_to_position_tensor[panel_tokens.clamp(min=0, max=self.vocab_size - 1)]
        positions = (positions * valid.long()).clamp(min=0)
        mask.scatter_(1, positions, valid.float())
        return mask

    # ------------------------------------------------------------------
    # Preprocessing (same pattern as ContrastiveMLPModel)
    # ------------------------------------------------------------------

    def _preprocess_batch(self, batch: dict, stage: str = 'train') -> dict:
        """Normalize values; masking is deferred to _forward_pass on dense vectors."""
        if self.values_only_sanity_check:
            batch['values'] = batch['values'][:, torch.randperm(batch['tokens'].size(1))]

        if self.per_view_normalization:
            batch['values'] = self.normalize(batch['values'])

        batch['values_masked'] = batch['values']
        batch['masked_positions'] = None
        return batch

    # ------------------------------------------------------------------
    # Core encoding: dense vector -> MLP -> transformer -> CLS embedding
    # ------------------------------------------------------------------

    def _encode_dense(self, dense_vector: Tensor) -> Tensor:
        """Encode a dense gene-expression vector into a cell embedding.

        Pipeline:
            1. STACK gene_reduction MLP: ``[B, vocab_size]`` ->
               ``[B, n_reduction_tokens, reduction_token_dim]``
            2. Add learnable positional embedding.
            3. Project to transformer ``dim_model`` if needed.
            4. Prepend learnable CLS token.
            5. Run through transformer encoder (flash-attention path).
            6. Return CLS embedding ``[B, dim_model]``.
        """
        batch_size = dense_vector.size(0)

        # 1. Gene reduction MLP
        reduced = self.gene_reduction(dense_vector)
        tokens = reduced.reshape(batch_size, self.n_reduction_tokens, self.reduction_token_dim)

        # 2. Positional embedding
        tokens = tokens + self.gene_pos_embedding

        # 3. Project to transformer dim
        tokens = self.token_projection(tokens)  # [B, n_tokens, dim_model]

        # 4. Prepend CLS
        cls = self.cls_embedding.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)  # [B, n_tokens+1, dim_model]

        # 5. Flash-attention transformer (fixed-length, no padding)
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

        # 6. CLS embedding
        return embs[:, 0, :]

    # ------------------------------------------------------------------
    # Forward pass (contrastive: two views)
    # ------------------------------------------------------------------

    def _forward_pass(self, batch_1: dict, batch_2: dict) -> tuple:
        """Hybrid forward pass: dense vector -> MLP -> transformer -> contrastive.

        Returns:
            ``(pred_1, pred_2, cell_embs_1, cell_embs_2)``
            pred_1/pred_2 are ``None`` (no per-gene prediction head in this model).
        """
        batch_1 = self._preprocess_batch(batch_1)
        batch_2 = self._preprocess_batch(batch_2)

        # Panel masks
        panel_mask_1 = self._create_panel_mask(batch_1['panel'])
        panel_mask_2 = self._create_panel_mask(batch_2['panel'])

        # Scatter to dense vectors (panel genes only, rest is 0)
        dense_1 = self._tokens_to_fixed_vector(
            batch_1['tokens'], batch_1['values_masked'], panel_mask_1,
        )
        dense_2 = self._tokens_to_fixed_vector(
            batch_2['tokens'], batch_2['values_masked'], panel_mask_2,
        )

        # Optional MLM masking on the dense vectors
        if self.masking_rate > 0:
            dense_1_masked, mask_1 = self.mask_values(dense_1, self.masking_rate)
            dense_2_masked, mask_2 = self.mask_values(dense_2, self.masking_rate)
            batch_1['masked_positions'] = mask_1
            batch_2['masked_positions'] = mask_2
        else:
            dense_1_masked = dense_1
            dense_2_masked = dense_2

        # Store originals for MLM loss (if needed downstream)
        batch_1['values_original'] = dense_1
        batch_2['values_original'] = dense_2

        # Encode
        cell_embs_1 = self._encode_dense(dense_1_masked)
        cell_embs_2 = self._encode_dense(dense_2_masked)

        return None, None, cell_embs_1, cell_embs_2

    # ------------------------------------------------------------------
    # Predict step (embedding extraction at inference)
    # ------------------------------------------------------------------

    def predict_step(self, batch, batch_idx):
        """Predict step for embedding extraction (no panel restriction)."""
        tokens = batch['tokens']
        values = batch['values']

        # Full mask: include all genes (no panel restriction during inference)
        panel_mask = torch.ones(
            tokens.shape[0], self.vocab_size,
            device=tokens.device, dtype=torch.float32,
        )

        # Normalize
        if self.per_view_normalization:
            values = self.normalize(values)

        # Dense vector -> encode
        dense = self._tokens_to_fixed_vector(tokens, values, panel_mask)
        cell_embs = self._encode_dense(dense)

        # Optional projection
        if self.projection:
            cell_embs = self.projection(cell_embs)

        return {
            'pred': None,
            'cls_cell_emb': cell_embs.float(),
            'mean_cell_emb': cell_embs.float(),
        }


class ContrastiveModel(BaseTransformerModel, BaseContrastiveModel):
    def __init__(
        self,
        config,
        pad_token_id: int,
        cls_token_id: int,
        vocab_size: int,
        precomp_embs_key: str = None,
        world_size: int = 1,
        val_loader_names = [],
        debug: bool = False,
    ):
        
        if config['mlm_loss_weight'] > 0:
            assert config['decoder_head'] == True, "Decoder head must be enabled for MLM loss"
        
        # Initialize transformer base
        BaseTransformerModel.__init__(self, config, pad_token_id, cls_token_id, debug=debug)
        
        # Initialize contrastive base
        BaseContrastiveModel.__init__(
            self, config, pad_token_id, cls_token_id, vocab_size,
            precomp_embs_key, world_size, val_loader_names, debug
        )
        
        # Set pe_max_len from config (default: 5000)
        self.pe_max_len = config.get('pe_max_len', 5000)
        
        # Transformer-specific components
        self.gene_token_encoder = GeneEncoder(self.vocab_size, self.dim_model, padding_idx=None)
        self.value_encoder = ContinuousValueEncoder(self.dim_model, dropout=0.0)
        self.positional_encoder = PositionalEncoding(self.dim_model, max_len=self.pe_max_len)
        
        # Override projection if needed (use dim_model from transformer)
        if self.projection_dim:
            self.projection = nn.Linear(self.dim_model, self.projection_dim, bias=False)
        
        # Initialize hyperbolic layers now that we know the output dimension
        if self.use_hyperbolic:
            self._init_hyperbolic_layers()
    
    def _get_output_dim(self) -> int:
        return self.dim_model
        
    def _encode_gene_tokens(self, tokens: Tensor) -> Tensor:
        return self.gene_token_encoder(tokens)

    def _encode_values(self, values: Tensor) -> Tensor:
        return self.value_encoder(values)
    
    def _forward_pass(self, batch_1: dict, batch_2: dict) -> tuple:
        """Transformer-specific forward pass."""
        # Preprocess batches
        batch_1 = self._preprocess_batch(batch_1)
        batch_2 = self._preprocess_batch(batch_2)
        
        # Add CLS token
        batch_1 = self.add_cls_token(batch_1)
        batch_2 = self.add_cls_token(batch_2)
        
        # Create padding masks
        padding_mask_1 = (batch_1['tokens'] == self.pad_token_id) if self.mask_padding else \
            torch.zeros_like(batch_1['tokens'], dtype=torch.bool, device=self.device)
        padding_mask_2 = (batch_2['tokens'] == self.pad_token_id) if self.mask_padding else \
            torch.zeros_like(batch_2['tokens'], dtype=torch.bool, device=self.device)
        
        # Forward pass
        pred_1, embs_1, cell_embs_1 = self(
            batch_1['tokens'], 
            batch_1['values_masked'], 
            src_key_padding_mask=padding_mask_1
        )
        pred_2, embs_2, cell_embs_2 = self(
            batch_2['tokens'], 
            batch_2['values_masked'], 
            src_key_padding_mask=padding_mask_2
        )
        
        # Store original values for MLM loss
        batch_1['values_original'] = batch_1['values']
        batch_2['values_original'] = batch_2['values']
        
        return pred_1, pred_2, cell_embs_1, cell_embs_2

    # _step, training_step, validation_step are inherited from BaseContrastiveModel

    def predict_step(self, batch, batch_idx):
        if self.per_view_normalization:
            batch['values'] = self.normalize(batch['values'])

        context_size = batch['tokens'].shape[1]
        nonzero_cnt = (batch['tokens'] != self.pad_token_id).sum(dim=1)
        # print(int(context_size), nonzero_cnt[0].item())

        batch = self.add_cls_token(batch)
        if self.debug and batch_idx % 20 == 0:
            print('batch tokens:', batch['tokens'][0])
            print('batch values:', batch['values'][0])
        
        padding_mask = (batch['tokens'] == self.pad_token_id) if self.mask_padding else torch.zeros_like(batch['tokens'], dtype=torch.bool, device=self.device)
        pred, embs, cell_embs = self(batch['tokens'], batch['values'], src_key_padding_mask=padding_mask)
        
        embs_mean = [embs[i, ~padding_mask[i]].mean(dim=0) for i in range(len(embs))]
        embs_mean = torch.stack(embs_mean, dim=0)
        
        if self.projection_dim:
            cell_embs = self.projection(cell_embs)
        
        return {'pred': pred, 
                'cls_cell_emb': cell_embs.float(), 
                'mean_cell_emb': embs_mean.float(),
                'context_sizes': (int(context_size), nonzero_cnt[random.randint(0, len(nonzero_cnt)-1)].item())
                }

    
    def split_inputs(self, batch, random_split=False, min_size=1):
        batch_1 = {}
        batch_2 = {}
        num_genes = batch['tokens'].shape[1]
        if random_split:
            context_size_1 = random.randint(min_size, num_genes - min_size)
            context_size_2 = random.randint(min_size, num_genes - context_size_1)
        else:
            context_size_1 = num_genes//2
            context_size_2 = num_genes//2
        for k, v in batch.items():
            if len(v.shape) > 1:
                batch_1[k], batch_2[k], _ = torch.split(v, [context_size_1, context_size_2, num_genes - context_size_1 - context_size_2], dim=1)
            else:
                batch_1[k], batch_2[k] = v, v
        return batch_1, batch_2
    

    def add_cls_token(self, batch):
        """Add CLS token to batch. Can be overridden by subclasses if not needed."""
        if isinstance(batch['tokens'], torch.Tensor):
            batch['tokens'] = torch.cat([
                torch.full(
                    (batch['tokens'].shape[0], 1),
                    self.cls_token_id,
                    dtype=batch['tokens'].dtype,
                    device=batch['tokens'].device,
                ), batch['tokens']], dim=1)

            batch['values'] = torch.cat([
                torch.full(
                    (batch['values'].shape[0], 1),
                    self.CLS_VALUE,
                    dtype=batch['values'].dtype,
                    device=batch['values'].device,
                ), batch['values']], dim=1)
        else:
            tokens, values = batch['tokens'], batch['values']
            cls_token_id = torch.tensor([self.cls_token_id], device=tokens[0].device, dtype=tokens[0].dtype)
            cls_token_val = torch.tensor([self.CLS_VALUE], device=values[0].device, dtype=values[0].dtype)
            batch['tokens'] = [torch.cat([cls_token_id, t], dim=0) for t in tokens]
            batch['values'] = [torch.cat([cls_token_val, v], dim=0) for v in values]
        return batch

    def _knn_r2(self, logits, labels_1, labels_2, k=5, ignore_self=False):
        """Compute k-NN R² score."""
        if ignore_self:
            logits = logits - torch.eye(len(logits), device=self.device) * self.logit_scale.exp() * 2
        neighbors = logits.topk(k, dim=1)[1]
        neighbor_labels = labels_2[neighbors]
        preds = neighbor_labels.float().mean(dim=1)
        r2 = r2_score(preds, labels_1.float())
        return r2

# Cosine Scheduler for training
class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):

    def __init__(self, optimizer, warmup, max_steps, min_lr=0.0):
        self.warmup = warmup
        self.max_num_steps = max_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [max(self.min_lr, base_lr * lr_factor) for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_steps))
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor
    
class WarmupScheduler(optim.lr_scheduler._LRScheduler):

    def __init__(self, optimizer, warmup):
        self.warmup = warmup
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 1.0
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor