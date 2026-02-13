#!/bin/bash
# Train hyperbolic scConcept (ContrastiveModel, use_hyperbolic=True).
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1 ./scripts/train_hyperbolic.sh
#   ./scripts/train_hyperbolic.sh 0,1
#   ./scripts/train_hyperbolic.sh 2,3

set -e

if [ -n "$1" ] && [[ "$1" != *=* ]]; then
    export CUDA_VISIBLE_DEVICES="$1"
    shift
fi

# Load path vars from .env (only PROJECT_PATH, DATASET_PATH, PANELS_PATH, CHECKPOINT_ROOT)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    while IFS= read -r line; do
        [[ "$line" =~ ^(PROJECT_PATH|DATASET_PATH|PANELS_PATH|CHECKPOINT_ROOT)= ]] && export "$line"
    done < "$PROJECT_ROOT/.env"
    set +a
fi

cd "$PROJECT_PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u -m concept.train \
    split=split_v1_small \
    model=ContrastiveModel \
    datamodule=GeneToken \
    model.use_hyperbolic=True \
    model.training.max_steps=200000 \
    model.training.devices=-1 \
    datamodule.dataloader.train.batch_size=128 \
    PATH.PROJECT_PATH="${PROJECT_PATH}" \
    PATH.DATASET_PATH="${DATASET_PATH}" \
    PATH.ADATA_PATH="${DATASET_PATH}/h5ads" \
    PATH.gene_mapping_path="${DATASET_PATH}/pc_gene_token_mapping.pkl" \
    PATH.PANELS_PATH="${PANELS_PATH}" \
    PATH.CHECKPOINT_ROOT="${CHECKPOINT_ROOT}" \
    wandb.run_name="${WANDB_RUN_NAME:-scconcept_hyperbolic_$(date +%Y%m%d_%H%M%S)}" \
    wandb.entity="${WANDB_ENTITY:-SCFM_VAL}" \
    wandb.project="${WANDB_PROJECT:-scConcept-training}" \
    "$@"
TRAIN_EXIT=$?

if [ $TRAIN_EXIT -eq 0 ] && [ -f "${CHECKPOINT_ROOT}/.last_run_checkpoint_dir" ]; then
    CKPT_DIR=$(cat "${CHECKPOINT_ROOT}/.last_run_checkpoint_dir")
    if [ -n "$CKPT_DIR" ] && [ -d "$CKPT_DIR" ]; then
        echo "" && echo "==========================================" && echo "Launching AB evaluation." && echo "=========================================="
        python scripts/launch_ab_eval.py "$CKPT_DIR" \
            --gene-mapping "${DATASET_PATH}/pc_gene_token_mapping.pkl" \
            --panels "${PANELS_PATH}" \
            --workers "${AB_EVAL_WORKERS:-4}" \
            ${AB_EVAL_GPUS:+--gpus "$AB_EVAL_GPUS"} \
            ${AB_EVAL_NO_LAUNCH:+--no-launch}
    fi
fi
exit $TRAIN_EXIT
