#!/bin/bash
# Training script for ContrastiveModel (original transformer)
#
# Configs are automatically loaded from src/concept/conf/ via Hydra:
#   - model: ContrastiveModel (from conf/model/ContrastiveModel.yaml)
#   - datamodule: GeneToken (from conf/datamodule/GeneToken.yaml)
#   - split: split_v1_large (from conf/split/split_v1_large.yaml)
#
# You can override any config via command line arguments:
#   ./scripts/train.sh model.training.max_steps=50000 datamodule.dataset.train.batch_size=256
#   ./scripts/train.sh datamodule.max_datasets.train=10 datamodule.max_datasets.val=5  # Limit to 10 train and 5 val datasets

# Set paths
export PROJECT_PATH="/lotterlab/users/riccardo/ML_BIO/Bio_FMs/RNA/scConcept"
export DATASET_PATH="/lotterlab/datasets/VCC/DATASETS/SCFM_datasets/cxg_raw_2023-12-15"
export PANELS_PATH="/lotterlab/datasets/VCC/MODEL_CHECKPOINTS/SC_FM_repo_checkpoints/scConcept/Corpus-30M/panels"

# Wandb is already logged in as riccardoconci96 (SCFM_VAL)
# The API key is stored in wandb settings, but we can also set it here if needed
# export WANDB_API_KEY="your_key_here"

# Navigate to scConcept directory
cd "$PROJECT_PATH"

# Run training with original ContrastiveModel
# Configs are loaded from src/concept/conf/config.yaml by default
# All PATH.* and wandb.* overrides are passed via command line
python -m concept.train \
    model=ContrastiveModel \
    datamodule=GeneToken \
    split=split_v1_large \
    PATH.PROJECT_PATH="${PROJECT_PATH}" \
    PATH.DATASET_PATH="${DATASET_PATH}" \
    PATH.ADATA_PATH="${DATASET_PATH}/h5ads" \
    PATH.gene_mapping_path="${DATASET_PATH}/pc_gene_token_mapping.pkl" \
    PATH.PANELS_PATH="${PANELS_PATH}" \
    wandb.run_name=${WANDB_RUN_NAME:-"contrastive_$(date +%Y%m%d_%H%M%S)"} \
    wandb.entity=${WANDB_ENTITY:-"SCFM_VAL"} \
    wandb.project=${WANDB_PROJECT:-"scConcept-training"} \
    "$@"

