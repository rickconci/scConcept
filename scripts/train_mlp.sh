#!/bin/bash
# Training script for ContrastiveMLPModel

# Set paths
export PROJECT_PATH="/lotterlab/users/riccardo/ML_BIO/scFM_repos/scConcept"
export DATASET_PATH="/lotterlab/datasets/VCC/DATASETS/SCFM_datasets/cxg_raw_2023-12-15"
export PANELS_PATH="/lotterlab/datasets/VCC/MODEL_CHECKPOINTS/SC_FM_repo_checkpoints/scConcept/Corpus-30M/panels"

# Navigate to scConcept directory
cd "$PROJECT_PATH"

# Run training with MLP model
# Usage: ./scripts/train_mlp.sh [additional_hydra_overrides]
# Example: ./scripts/train_mlp.sh model.gene_ordering=random wandb.run_name=mlp_random_ordering

python -m concept.train \
    model=ContrastiveMLPModel \
    PATH.PROJECT_PATH="${PROJECT_PATH}" \
    PATH.DATASET_PATH="${DATASET_PATH}" \
    PATH.ADATA_PATH="${DATASET_PATH}/h5ads" \
    PATH.gene_mapping_path="${DATASET_PATH}/pc_gene_token_mapping.pkl" \
    PATH.PANELS_PATH="${PANELS_PATH}" \
    wandb.run_name=${WANDB_RUN_NAME:-"mlp_$(date +%Y%m%d_%H%M%S)"} \
    "$@"