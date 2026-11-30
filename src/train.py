"""Training setup for Oxford-IIIT Pet transfer-learning experiments."""

import argparse
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import get_dataloaders
from src.models import get_model, get_param_groups
from src.utils import (
    count_trainable_params,
    get_device,
    save_checkpoint,
    save_json,
    set_seed,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse training configuration from the command line."""
    parser = argparse.ArgumentParser(description="Train an Oxford-IIIT Pet classifier.")
    parser.add_argument("--model", choices=("resnet18", "efficientnet_b0"), required=True)
    parser.add_argument("--strategy", choices=("freeze", "partial", "full"), required=True)
    parser.add_argument("--aug", choices=("basic", "strong"), required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--backbone_lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args(argv)


def _get_class_names(loader: DataLoader) -> list[str]:
    dataset = loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset

    class_names = getattr(dataset, "classes", None)
    if not isinstance(class_names, list) or not all(
        isinstance(class_name, str) for class_name in class_names
    ):
        raise ValueError("The training dataset must provide class names.")
    return class_names


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.autocast(device_type="cuda", enabled=amp_enabled):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            if optimizer is not None:
                if scaler is None:
                    raise RuntimeError("A GradScaler is required for training.")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_samples = targets.size(0)
        total_loss += loss.item() * batch_samples
        total_correct += (outputs.detach().argmax(dim=1) == targets).sum().item()
        total_samples += batch_samples

    if total_samples == 0:
        raise ValueError("Cannot run an epoch with an empty data loader.")

    return total_loss / total_samples, total_correct / total_samples


def main(argv: list[str] | None = None) -> None:
    """Train a classifier and save its best validation checkpoint and history."""
    args = parse_args(argv)
    set_seed(args.seed)
    print(f"Seed: {args.seed}")

    dataloaders = get_dataloaders(
        root=args.data_root,
        aug=args.aug,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    device = get_device()
    model = get_model(args.model, args.strategy).to(device)
    criterion = nn.CrossEntropyLoss(
        label_smoothing=0.1 if args.aug == "strong" else 0.0
    )
    optimizer = torch.optim.SGD(
        get_param_groups(
            model,
            args.model,
            args.strategy,
            args.head_lr,
            args.backbone_lr,
        ),
        momentum=0.9,
        weight_decay=1e-4,
    )
    scheduler = StepLR(optimizer, step_size=7, gamma=0.1)
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    run_name = f"{args.model}_{args.strategy}_{args.aug}"
    class_names = _get_class_names(dataloaders["train"])
    trainable_params = count_trainable_params(model)
    checkpoint_path = Path("checkpoints") / f"{run_name}.pth"
    history_path = Path("results") / "history" / f"{run_name}_history.json"
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time_s": [],
        "trainable_params": trainable_params,
        "batch_size": args.batch_size,
        "amp": amp_enabled,
    }

    best_val_acc = -1.0
    training_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = _run_epoch(
            model,
            dataloaders["train"],
            criterion,
            device,
            amp_enabled,
            optimizer=optimizer,
            scaler=scaler,
        )
        scheduler.step()
        val_loss, val_acc = _run_epoch(
            model,
            dataloaders["val"],
            criterion,
            device,
            amp_enabled,
        )
        epoch_time = time.perf_counter() - epoch_start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time_s"].append(epoch_time)

        print(
            f"Epoch {epoch}/{args.epochs} "
            f"- train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}, "
            f"time: {epoch_time:.2f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                checkpoint_path,
                model,
                {
                    "class_names": class_names,
                    "model_name": args.model,
                    "strategy": args.strategy,
                    "aug": args.aug,
                    "val_acc": val_acc,
                    "epoch": epoch,
                },
            )

    total_training_time = time.perf_counter() - training_start
    save_json(history, history_path)
    print(f"Total training time: {total_training_time:.2f}s")
    print(f"Trainable parameters: {trainable_params}")
    print(f"Best val_acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
