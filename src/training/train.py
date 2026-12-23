"""Seeded PyTorch training loop with class weights, scheduling, early stopping, CSV and MLflow logging."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import TrainConfig, load_config
from src.data.dataset import EmotionDataset, compute_class_weights
from src.data.transforms import get_eval_transforms, get_train_transforms
from src.evaluation.metrics import compute_classification_metrics, export_metrics_json
from src.models.custom_cnn import CustomEmotionCNN
from src.models.transfer_model import build_transfer_model


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(config: TrainConfig) -> nn.Module:
    """Instantiate either the custom baseline CNN or a transfer backbone."""
    num_classes = len(config.classes)
    if config.model_name.lower() == "custom_cnn":
        return CustomEmotionCNN(
            num_classes=num_classes,
            in_channels=config.in_channels,
            dropout=config.dropout,
        )
    return build_transfer_model(
        backbone_name=config.model_name,
        num_classes=num_classes,
        pretrained=config.pretrained,
        in_channels=config.in_channels,
        dropout=config.dropout,
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Run one training epoch and return (mean_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    if total == 0:
        return 0.0, 0.0
    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, List[int], List[int]]:
    """Evaluate model on a DataLoader and return (mean_loss, y_true, y_pred)."""
    model.eval()
    running_loss = 0.0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        total += batch_size
        preds = logits.argmax(dim=1)

        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    mean_loss = running_loss / total if total > 0 else 0.0
    return mean_loss, y_true, y_pred


def _write_csv_row(csv_path: Path, row: Dict[str, object], write_header: bool) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if write_header else "a"
    with csv_path.open(mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run_training(config: TrainConfig, use_mlflow: bool = True) -> Dict[str, object]:
    """Execute full training with early stopping, checkpointing, and logging."""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = config.resolved_data_dir()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "training_log.csv"
    best_ckpt_path = output_dir / "best_model.pt"
    metrics_path = output_dir / "val_metrics.json"

    train_dataset = EmotionDataset.from_folder(
        data_dir / "train",
        classes=config.classes,
        transform=get_train_transforms(config.img_size, config.in_channels),
        in_channels=config.in_channels,
    )
    val_dataset = EmotionDataset.from_folder(
        data_dir / "validation",
        classes=config.classes,
        transform=get_eval_transforms(config.img_size, config.in_channels),
        in_channels=config.in_channels,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    model = build_model(config).to(device)
    if config.use_class_weights:
        class_weights = compute_class_weights(
            train_dataset.targets,
            num_classes=len(config.classes),
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    mlflow_mod = None
    active_run = None
    if use_mlflow:
        try:
            import mlflow as mlflow_mod

            mlflow_mod.set_experiment("deepfer-facial-emotion-recognition")
            active_run = mlflow_mod.start_run()
            mlflow_mod.log_params(
                {
                    "model_name": config.model_name,
                    "img_size": config.img_size,
                    "batch_size": config.batch_size,
                    "epochs": config.epochs,
                    "lr": config.lr,
                    "weight_decay": config.weight_decay,
                    "seed": config.seed,
                    "patience": config.patience,
                    "use_class_weights": config.use_class_weights,
                    "in_channels": config.in_channels,
                }
            )
        except Exception:
            mlflow_mod = None
            active_run = None

    best_macro_f1 = -1.0
    best_metrics: Dict[str, object] = {}
    epochs_without_improvement = 0

    try:
        for epoch in range(1, config.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            val_loss, y_true, y_pred = evaluate(model, val_loader, criterion, device)
            val_metrics = compute_classification_metrics(
                y_true, y_pred, class_names=config.classes
            )
            val_acc = float(val_metrics["accuracy"])
            val_macro_f1 = float(val_metrics["macro_f1"])
            current_lr = optimizer.param_groups[0]["lr"]

            scheduler.step(val_macro_f1)

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": round(train_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_loss": round(val_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
            }
            _write_csv_row(csv_path, row, write_header=(epoch == 1))

            if mlflow_mod is not None:
                mlflow_mod.log_metrics(
                    {
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                        "val_macro_f1": val_macro_f1,
                        "lr": current_lr,
                    },
                    step=epoch,
                )

            print(
                f"Epoch {epoch:02d}/{config.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"val_macro_f1={val_macro_f1:.4f}"
            )

            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                best_metrics = val_metrics
                epochs_without_improvement = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_name": config.model_name,
                        "state_dict": model.state_dict(),
                        "val_macro_f1": val_macro_f1,
                        "classes": list(config.classes),
                    },
                    best_ckpt_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config.patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        if best_metrics:
            export_metrics_json(best_metrics, metrics_path)
            if mlflow_mod is not None:
                mlflow_mod.log_metric("best_val_macro_f1", best_macro_f1)
                mlflow_mod.log_artifact(str(csv_path))
                mlflow_mod.log_artifact(str(metrics_path))
    finally:
        if mlflow_mod is not None and active_run is not None:
            mlflow_mod.end_run()

    return best_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DeepFER emotion classifier.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/train_config.yaml"),
        help="Path to YAML training configuration.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking for this run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_training(cfg, use_mlflow=not args.no_mlflow)


if __name__ == "__main__":
    main()
