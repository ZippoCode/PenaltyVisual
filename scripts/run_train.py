import argparse
import warnings
from pathlib import Path

from polars import Config
from pyparsing import C
import torch
from penalty_vision.config.config import Config
from penalty_vision.dataset.dataloaders import create_dataloaders
from penalty_vision.models.losses import get_loss_function
from penalty_vision.models.metrics import MetricsCalculator
from penalty_vision.models.optimizer import get_optimizer, get_scheduler
from penalty_vision.models.two_stream_classifier import PenaltyKickClassifier
from penalty_vision.training.trainer import Trainer
from penalty_vision.utils.logger import logger
from penalty_vision.utils.seed import set_seed
from penalty_vision.utils.wandb_logger import WandBLogger

warnings.filterwarnings("ignore", category=UserWarning, module="pydantic._internal._generate_schema")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, help='Path to config YAML file')
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    device = torch.device(config.device)
    logger.info(f"Using device: {device}")

    set_seed(config.seed)

    train_loader, val_loader, test_loader, dataset_info = create_dataloaders(
        data_dir=str(config.paths.embeddings_dir),
        batch_size=config.data.batch_size,
        train_size=config.data.train_split,
        val_size=config.data.val_split,
        test_size=config.data.test_split,
        num_workers=config.data.num_workers
    )

    wandb_logger = WandBLogger(
        experiment_name=config.experiment_name,
        config={
            "learning_rate": config.training.learning_rate,
            "batch_size": config.data.batch_size,
            "num_epochs": config.training.num_epochs,
            "optimizer": config.training.optimizer,
            "scheduler": config.training.scheduler,
            "hidden_size": config.model.hidden_size,
            "num_layers": config.model.num_layers,
            "dropout": config.model.dropout,
            "gradient_clip_val": config.training.gradient_clip_val,
            "mixed_precision": config.training.mixed_precision,
            "early_stopping_patience": config.training.early_stopping_patience,
            "seed": config.seed,
            "dataset/total_samples": dataset_info['total_samples'],
            "dataset/train_samples": dataset_info['train_samples'],
            "dataset/val_samples": dataset_info['val_samples'],
            "dataset/test_samples": dataset_info['test_samples'],
            "dataset/num_classes": dataset_info['num_classes'],
            "dataset/label_field": config.data.label_field,
            "dataset/label_names": dataset_info['label_names'],
            "dataset/label_distribution": dataset_info['label_distribution']
        }
    )

    model = PenaltyKickClassifier(
        embedding_size=config.model.input_size,
        running_num_clips=config.embedding.running_clips,
        kicking_num_clips=config.embedding.kicking_clips,
        hidden_size=config.model.hidden_size,
        num_classes=config.model.num_classes,
        dropout=config.model.dropout,
        metadata_size=config.model.metadata_size
    )
    model = model.to(device)

    wandb_logger.watch_model(model)

    train_labels = train_loader.dataset.labels
    criterion = get_loss_function(
        num_classes=config.model.num_classes,
        labels=train_labels,
        device=device
    )

    optimizer = get_optimizer(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    scheduler = get_scheduler(
        optimizer=optimizer,
        patience=config.training.scheduler_patience,
        factor=config.training.scheduler_factor
    )

    metrics_calculator = MetricsCalculator(
        num_classes=config.model.num_classes,
        class_names=dataset_info['label_names'],
        device=device
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        metrics_calculator=metrics_calculator,
        device=device,
        checkpoint_dir=str(config.paths.checkpoints_dir),
        gradient_clip_val=config.training.gradient_clip_val,
        mixed_precision=config.training.mixed_precision,
        wandb_logger=wandb_logger
    )

    logger.info("Starting training...")
    logger.info(f"Experiment: {config.experiment_name}")
    logger.info(
        f"Dataset: {dataset_info['total_samples']} samples ({dataset_info['train_samples']} train, {dataset_info['val_samples']} val, {dataset_info['test_samples']} test)")
    logger.info(f"Classes: {dataset_info['num_classes']} - {dataset_info['label_names']}")
    logger.info(f"Label distribution: {dataset_info['label_distribution']}")
    logger.info(f"Batch size: {config.data.batch_size}")
    logger.info(f"Number of epochs: {config.training.num_epochs}")
    logger.info(f"Learning rate: {config.training.learning_rate}")
    logger.info(f"Optimizer: {config.training.optimizer}")
    logger.info(f"Scheduler: {config.training.scheduler}")
    logger.info(f"Gradient clipping: {config.training.gradient_clip_val}")
    logger.info(f"Mixed precision: {config.training.mixed_precision}")
    logger.info(f"Early stopping patience: {config.training.early_stopping_patience}")
    logger.info("-" * 50)

    best_accuracy = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.training.num_epochs,
        early_stopping_patience=config.training.early_stopping_patience
    )

    logger.info(f"Training finished! Best validation accuracy: {best_accuracy:.4f}")

    logger.info("=" * 50)
    logger.info("Evaluating on test set...")
    logger.info("=" * 50)

    checkpoint_path = Path(config.checkpoint_dir) / "best_model.pth"
    if checkpoint_path.exists():
        logger.info(f"Loading best model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        logger.warning("Best checkpoint not found, using current model state")

    test_metrics = trainer.evaluate(test_loader, phase='test')

    logger.info("\n" + "=" * 50)
    logger.info("FINAL TEST RESULTS")
    logger.info("=" * 50)
    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"Test Precision (macro): {test_metrics['precision_macro']:.4f}")
    logger.info(f"Test Precision (weighted): {test_metrics['precision_weighted']:.4f}")
    logger.info(f"Test Recall (macro): {test_metrics['recall_macro']:.4f}")
    logger.info(f"Test Recall (weighted): {test_metrics['recall_weighted']:.4f}")
    logger.info(f"Test F1 (macro): {test_metrics['f1_macro']:.4f}")
    logger.info(f"Test F1 (weighted): {test_metrics['f1_weighted']:.4f}")
    logger.info("=" * 50)

    if wandb_logger:
        wandb_logger.log_summary({
            "final_test_accuracy": test_metrics['accuracy'],
            "final_test_precision_macro": test_metrics['precision_macro'],
            "final_test_recall_macro": test_metrics['recall_macro'],
            "final_test_f1_macro": test_metrics['f1_macro']
        })

    wandb_logger.finish()


if __name__ == '__main__':
    main()
