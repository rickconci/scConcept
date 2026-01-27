import os
import sys
import lightning as L
import pandas as pd
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from omegaconf import DictConfig, OmegaConf
from lightning.pytorch.utilities import rank_zero_only

from lamin_dataloader import GeneIdTokenizer
from concept.data import AnnDataModule
from concept import ContrastiveModel, ContrastiveMLPModel
import wandb
from lightning.pytorch.strategies import DDPStrategy
from hydra import compose, initialize


def train(cfg: DictConfig):
    """
    Train a model using the configuration in cfg.

    Args:
        cfg: Configuration dictionary.
    """
    if 'val' in cfg.datamodule.dataset and cfg.datamodule.dataset.val is not None:
        val_loader_names = sorted(list(cfg.datamodule.dataset.val.keys()))
    else:
        val_loader_names = []
        
    gene_mapping = pd.read_pickle(cfg.PATH.gene_mapping_path).to_dict()
    
    split = {}
    # Get max_datasets limit from config (if available)
    max_datasets = getattr(cfg.datamodule, 'max_datasets', {})
    
    for key, filenames in cfg.PATH.SPLIT.items():
        if filenames is not None:
            # Step 1: Find intersection - files in split config that actually exist
            existing_files = []
            missing_files = []
            
            for file in filenames:
                if not (file and file.strip()):
                    continue
                full_path = os.path.join(cfg.PATH.ADATA_PATH, file)
                if os.path.exists(full_path):
                    existing_files.append(full_path)
                else:
                    missing_files.append(file)
            
            # Report intersection
            print(f"\n[{key.upper()}] Split config: {len(filenames)} files → Found: {len(existing_files)}, Missing: {len(missing_files)}")
            if missing_files and len(missing_files) <= 5:
                print(f"  Missing: {missing_files}")
            
            # Step 2: Apply max_datasets limit to the intersection (if set)
            # max_datasets is always relative to the intersection (existing files), not the original config
            # Always selects the first N files from the intersection
            max_count = max_datasets.get(key, None) if isinstance(max_datasets, dict) else None
            
            if max_count is not None and len(existing_files) > max_count:
                file_paths = existing_files[:max_count]
                print(f"  → Selected first {max_count} from {len(existing_files)} available")
            else:
                file_paths = existing_files
                if max_count is not None and len(existing_files) < max_count:
                    print(f"  → Warning: Only {len(existing_files)} available, but max_datasets.{key}={max_count}")
            
            split[key] = file_paths if file_paths else None
            print(f"  → Final count: {len(file_paths) if file_paths else 0} datasets")

    datamodule_args = {    
        'split': split,
        'panels_path': cfg.PATH.PANELS_PATH,
        'columns': cfg.datamodule.columns,
        'precomp_embs_key': cfg.datamodule.precomp_embs_key,
        'normalization': cfg.datamodule.normalization,
        'gene_sampling_strategy': cfg.datamodule.gene_sampling_strategy,
        'model_speed_sanity_check': cfg.datamodule.model_speed_sanity_check,
        'var_column': getattr(cfg.datamodule, 'var_column', None),
        # make sure to pass a copy to avoid being modified before uploading to wandb:
        'dataset_kwargs': {**OmegaConf.to_container(cfg.datamodule.dataset, resolve=True, throw_on_missing=True)}, 
        'dataloader_kwargs': {**OmegaConf.to_container(cfg.datamodule.dataloader, resolve=True, throw_on_missing=True)},
        'val_loader_names': val_loader_names,
        'tokenizer': GeneIdTokenizer(gene_mapping)
    }
    datamodule = AnnDataModule(**datamodule_args)

    if cfg.wandb.enabled:
        logger = WandbLogger(name=cfg.wandb.run_name, entity=cfg.wandb.entity, project=cfg.wandb.project, save_dir=cfg.PATH.PROJECT_PATH, log_model=False)
    
    CHECKPOINT_PATH = "dummy"
    if rank_zero_only.rank == 0:
        CHECKPOINT_PATH = os.path.join(cfg.PATH.CHECKPOINT_ROOT, logger.experiment.id if cfg.wandb.enabled else 'dummy')
        if cfg.wandb.enabled:
            logger.experiment.config.update(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))

    trainer_kwargs = {
        'max_steps': cfg.model.training.max_steps,
        'accelerator': cfg.model.training.accelerator,
        'devices': cfg.model.training.devices,
        'num_nodes': int(os.environ['SLURM_JOB_NUM_NODES']) if 'SLURM_JOB_NUM_NODES' in os.environ else cfg.model.training.num_nodes,
        'logger': logger if cfg.wandb.enabled else None,
        'val_check_interval': cfg.model.training.val_check_interval,
        'check_val_every_n_epoch': cfg.model.training.check_val_every_n_epoch,
        'limit_train_batches': cfg.model.training.limit_train_batches,
        'callbacks': [
            LearningRateMonitor(logging_interval='step'),
            ModelCheckpoint(dirpath=CHECKPOINT_PATH, filename='min_train_loss', monitor='train/loss', mode='min',
                            every_n_epochs=1, save_top_k=1),
            ModelCheckpoint(dirpath=CHECKPOINT_PATH, filename='min_val_loss', monitor='val/loss', mode='min',
                            every_n_epochs=1, save_top_k=1),
            ModelCheckpoint(dirpath=os.path.join(CHECKPOINT_PATH, 'epochs'), filename='{epoch}', every_n_epochs=1, save_on_train_epoch_end=True, save_top_k=-1, save_last='link'),
            ModelCheckpoint(dirpath=os.path.join(CHECKPOINT_PATH, 'steps'), filename='{step}', every_n_train_steps=10000, monitor='train/loss', save_top_k=-1), # save a checkpoint every 10K steps
        ],
    }
    trainer = L.Trainer(**trainer_kwargs, 
                        strategy=DDPStrategy(find_unused_parameters=True),
                        precision='bf16-mixed', 
                        use_distributed_sampler=False,
                        accumulate_grad_batches=cfg.model.training.accumulate_grad_batches,
                        )


    model_args = {
        'config': cfg.model,
        'pad_token_id': gene_mapping['<pad>'],
        'cls_token_id': gene_mapping['<cls>'],
        'vocab_size': len(gene_mapping),
        'world_size': trainer.world_size, 
        'val_loader_names': val_loader_names, 
        'precomp_embs_key': cfg.datamodule.precomp_embs_key,
    }
    
    # Select model based on config name
    model_name = cfg.model.get('name', 'ContrastiveModel')
    if model_name == 'ContrastiveMLPModel':
        # Add MLP-specific args if present
        mlp_args = {}
        if 'gene_ordering' in cfg.model:
            mlp_args['gene_ordering'] = cfg.model.gene_ordering
        if 'gene_order_seed' in cfg.model:
            mlp_args['gene_order_seed'] = cfg.model.gene_order_seed
        model = ContrastiveMLPModel(**model_args, **mlp_args)
    else:
        model = ContrastiveModel(**model_args)

    if not cfg.initialize.resume and cfg.model.training.validate_before_training:
        trainer.validate(model=model, 
                        datamodule=datamodule,
                        )
    
    if cfg.initialize.resume:
        ckpt_path = os.path.join(cfg.PATH.CHECKPOINT_ROOT, cfg.initialize.run_id, cfg.initialize.checkpoint)
        # Select model class based on config
        if model_name == 'ContrastiveMLPModel':
            mlp_args = {}
            if 'gene_ordering' in cfg.model:
                mlp_args['gene_ordering'] = cfg.model.gene_ordering
            if 'gene_order_seed' in cfg.model:
                mlp_args['gene_order_seed'] = cfg.model.gene_order_seed
            model = ContrastiveMLPModel.load_from_checkpoint(ckpt_path, **model_args, **mlp_args, strict=False)
        else:
            model = ContrastiveModel.load_from_checkpoint(ckpt_path, **model_args, strict=False)
    
    trainer.fit(model=model, 
                datamodule = datamodule)


if __name__ == "__main__":
    bash_cfg = OmegaConf.from_cli()
    resume = bash_cfg.pop("initialize.resume", False)
    if resume:
        run_id = bash_cfg.pop("initialize.run_id")
        checkpoint = bash_cfg.pop("initialize.checkpoint")
        
        wandb.login()
        api = wandb.Api()
        run = api.run(f'{bash_cfg.wandb.entity}/{bash_cfg.wandb.project}/{run_id}')
        print(f"Resuming training for {run.id} ...")
        cfg = DictConfig(run.config)

        cfg = OmegaConf.merge(cfg, bash_cfg) 
        print(OmegaConf.to_yaml(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)))
                
        # cfg.model.training.val_check_interval = float(cfg.model.training.val_check_interval + 0.1) # for a bug in pytorch-lightning
        cfg.model.training.limit_train_batches = float(cfg.model.training.limit_train_batches)
        
        cfg.initialize.resume = True
        cfg.initialize.run_id = run_id
        cfg.initialize.checkpoint = checkpoint
    else:
        print(f"Starting new training ...")
        print('overrides:', sys.argv[1:])
        with initialize(version_base=None, config_path="./conf"):
            cfg = compose(config_name="config", overrides=sys.argv[1:])
            
    train(cfg)
