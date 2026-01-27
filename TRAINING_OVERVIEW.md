# scConcept Training Pipeline Overview

This document explains how scConcept trains models from scratch, covering the complete training workflow from data loading to model optimization.

## Table of Contents
1. [Entry Point](#entry-point)
2. [Data Pipeline](#data-pipeline)
3. [Model Architecture](#model-architecture)
4. [Training Loop](#training-loop)
5. [Loss Computation](#loss-computation)
6. [Configuration](#configuration)

---

## Entry Point

**File**: `src/concept/train.py`

The training process starts with the `train()` function, which:
1. Loads configuration using Hydra (`compose()`)
2. Sets up data module (`AnnDataModule`)
3. Initializes PyTorch Lightning trainer
4. Creates model instance (`ContrastiveModel` or `ContrastiveMLPModel`)
5. Starts training with `trainer.fit()`

**Key Components**:
- **Configuration**: Hydra-based YAML configs in `src/concept/conf/`
- **Framework**: PyTorch Lightning for distributed training
- **Logging**: Weights & Biases (wandb) for experiment tracking

---

## Data Pipeline

### 1. Data Module (`AnnDataModule`)

**File**: `src/concept/data/datamodules.py`

The `AnnDataModule` handles:
- **Data Loading**: Uses `lamin-dataloader` to load `.h5ad` files
- **Splits**: Train/validation/test splits defined in config
- **Collections**: 
  - `LaminDiskCollection` for file-based datasets
  - `InMemoryCollection` for in-memory AnnData objects

### 2. Tokenization

**File**: `src/concept/data/datamodules.py` (line 59)

- Uses `GeneIdTokenizer` from `lamin-dataloader`
- Maps gene IDs (e.g., ENSG00000139618) to token IDs
- Handles special tokens: `<pad>`, `<cls>`

### 3. Collate Function (`Collate`)

**File**: `src/concept/data/collate.py`

The collate function performs **contrastive data augmentation**:

1. **Gene Permutation**: Randomly permutes genes in each cell
2. **Panel Splitting**: Splits each cell into two panels (views):
   - Panel 1: Random subset of genes (or predefined panel)
   - Panel 2: Another random subset (can overlap or be disjoint)
3. **Panel Selection Strategies**:
   - `random`: Random gene selection
   - `mixed`: Mix of random and predefined panels
   - `preselected`: Use predefined panels from CSV files
4. **Feature Dropping**: Randomly drops features with configurable rates
5. **Padding**: Pads sequences to `max_tokens` length

**Key Augmentation Parameters**:
- `panel_size_min/max`: Size range for panels (e.g., 400-60000)
- `panel_overlap`: Whether panels can share genes
- `panel_max_drop_rate`: Maximum rate for dropping genes from panels
- `feature_max_drop_rate`: Maximum rate for dropping features

### 4. DataLoader

**File**: `src/concept/data/datamodules.py` (line 197)

- **Sampling**: `WithinGroupSampler` for within-dataset sampling
- **Distributed**: Supports multi-GPU with `DistributedSamplerWrapper`
- **Batch Size**: Configurable, typically 128-256

---

## Model Architecture

### Base Components

**File**: `src/concept/model.py`

1. **Gene Encoder** (`GeneEncoder`):
   - Embedding layer: Maps gene token IDs → embeddings
   - Layer normalization

2. **Value Encoder** (`ContinuousValueEncoder`):
   - Encodes expression values (log1p normalized)
   - MLP: Linear → ReLU → Linear → LayerNorm → Dropout

3. **Positional Encoding** (`PositionalEncoding`):
   - Sinusoidal positional encodings
   - Supports variable-length sequences

4. **Transformer Encoder**:
   - Flash Attention layers (optional)
   - Multi-head self-attention
   - Feed-forward networks
   - Residual connections and layer normalization

5. **Projection Head** (optional):
   - Projects cell embeddings to contrastive space

### Model Variants

1. **ContrastiveModel** (Transformer-based):
   - Uses transformer encoder for sequence modeling
   - Handles variable-length gene sequences

2. **ContrastiveMLPModel** (MLP-based):
   - Replaces transformer with MLP
   - Fixed gene ordering (by token ID or random)

---

## Training Loop

### Forward Pass

**File**: `src/concept/model.py` (line 959, `_step` method)

For each batch:

1. **Input Preparation**:
   ```python
   batch_1 = {'tokens': tokens_1, 'values': values_1, 'panel': panel_1}
   batch_2 = {'tokens': tokens_2, 'values': values_2, 'panel': panel_2}
   ```

2. **Encoding**:
   - Encode gene tokens → embeddings
   - Encode expression values → value embeddings
   - Add positional encodings (or combine with value encodings)
   - Pass through transformer/MLP encoder

3. **Cell Embeddings**:
   - Extract CLS token embedding (or mean pooling)
   - Apply projection head if configured

4. **Output**:
   - `cell_embs_1`: Embeddings from panel 1
   - `cell_embs_2`: Embeddings from panel 2
   - `pred_1`, `pred_2`: Expression predictions (if decoder enabled)

---

## Loss Computation

### Contrastive Loss

**File**: `src/concept/model.py` (line 1047)

The core training objective is **contrastive learning**:

1. **Normalize Embeddings**:
   ```python
   cell_embs_1 = F.normalize(cell_embs_1, p=2, dim=1)
   cell_embs_2 = F.normalize(cell_embs_2, p=2, dim=1)
   ```

2. **Compute Similarity Matrix**:
   ```python
   logits = torch.mm(cell_embs_1, cell_embs_2.t()) * logit_scale
   ```
   - Each row: similarity of panel 1 cell to all panel 2 cells
   - Diagonal = positive pairs (same cell, different panels)
   - Off-diagonal = negative pairs (different cells)

3. **Contrastive Loss Types**:
   - **Multiclass** (CLIP-style): Cross-entropy with temperature scaling
   - **Binary**: Binary classification (positive vs negative)

4. **Both-Batch Loss** (after `loss_switch_step`):
   - Concatenates embeddings from both panels
   - Computes similarity across entire batch
   - Helps with harder negatives

### MLM Loss (Optional)

**File**: `src/concept/model.py` (line 1021)

If `mlm_loss_weight > 0`:
- Masks some expression values
- Predicts masked values using decoder
- MSE loss between predicted and actual values

### Total Loss

```python
loss = mlm_loss_weight * loss_mlm + cont_loss_weight * loss_cont
```

**Typical Configuration**:
- `mlm_loss_weight: 0.0` (disabled)
- `cont_loss_weight: 1.0` (pure contrastive learning)

---

## Configuration

### Main Config

**File**: `src/concept/conf/config.yaml`

Key sections:
- **Model**: Architecture config (`ContrastiveModel.yaml` or `ContrastiveMLPModel.yaml`)
- **Datamodule**: Data loading config (`GeneToken.yaml`)
- **Split**: Train/val/test file lists (`split_v1_large.yaml`)
- **Paths**: Dataset paths, checkpoints, panels
- **Wandb**: Experiment tracking settings

### Model Config Example

**File**: `src/concept/conf/model/ContrastiveModel.yaml`

```yaml
dim_model: 512          # Embedding dimension
num_head: 8            # Attention heads
nlayers: 8             # Transformer layers
dropout: 0.2
contrastive_loss: multiclass
logit_scale_init_value: 3.0
input_encoding: "rank_encoding"  # or "value_encoding"
training:
  lr: 1e-4
  max_steps: 10000000
  warmup: 10000
  scheduler: 'warmup'
```

### Datamodule Config Example

**File**: `src/concept/conf/datamodule/GeneToken.yaml`

```yaml
dataset:
  train:
    max_tokens: 1000
    panel_selection: mixed
    panel_size_min: 400
    panel_size_max: 60000
    panel_overlap: False
dataloader:
  train:
    batch_size: 128
    within_group_sampling: "dataset"
```

---

## Training Execution

### Command Line

```bash
python -m concept.train \
    model=ContrastiveModel \
    PATH.PROJECT_PATH="/path/to/project" \
    PATH.ADATA_PATH="/path/to/h5ads" \
    PATH.gene_mapping_path="/path/to/gene_mapping.pkl" \
    wandb.run_name="my_experiment" \
    wandb.project="scConcept_training"
```

### Distributed Training

- **Multi-GPU**: Set `devices: -1` (all GPUs) or `devices: [0,1,2,3]`
- **Multi-Node**: Set `num_nodes: N` (SLURM auto-detects)
- **Strategy**: DDP (Distributed Data Parallel)
- **Precision**: bf16-mixed (bfloat16)

### Checkpointing

**File**: `src/concept/train.py` (line 81)

Checkpoints saved:
- `min_train_loss`: Best training loss
- `min_val_loss`: Best validation loss
- `epochs/{epoch}`: Every epoch
- `steps/{step}`: Every 10K steps

### Resuming Training

```bash
python -m concept.train \
    initialize.resume=True \
    initialize.run_id="wandb_run_id" \
    initialize.checkpoint="steps/step=50000.ckpt"
```

---

## Key Design Principles

1. **Contrastive Learning**: Learn representations by contrasting different views of the same cell
2. **Panel Augmentation**: Split cells into panels to create positive pairs
3. **Technology Agnostic**: Works across different single-cell technologies via gene tokenization
4. **Scalable**: Supports distributed training on large datasets
5. **Flexible**: Configurable architecture (transformer vs MLP), loss functions, and data augmentation

---

## Data Flow Summary

```
.h5ad files
    ↓
LaminDiskCollection (loads data)
    ↓
TokenizedDataset (tokenizes genes)
    ↓
Collate (splits into panels, augments)
    ↓
DataLoader (batches)
    ↓
Model.forward() (encodes)
    ↓
Contrastive Loss (learns representations)
    ↓
Backpropagation (updates weights)
```

---

## References

- **Main Training Script**: `src/concept/train.py`
- **Model Definition**: `src/concept/model.py`
- **Data Module**: `src/concept/data/datamodules.py`
- **Collate Function**: `src/concept/data/collate.py`
- **Configs**: `src/concept/conf/`
