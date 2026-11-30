"""Oxford-IIIT Pet datasets and data loaders."""

from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import OxfordIIITPet

from src.transforms import get_eval_transform, get_train_transform


def get_datasets(
    root: str | Path = "data",
    aug: str = "basic",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[Subset, Subset, OxfordIIITPet, list[str]]:
    """Create stratified train/validation subsets and an untouched test dataset."""
    train_dataset = OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        transform=get_train_transform(aug),
        download=True,
    )
    eval_trainval_dataset = OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        transform=get_eval_transform(),
        download=True,
    )
    test_dataset = OxfordIIITPet(
        root=root,
        split="test",
        target_types="category",
        transform=get_eval_transform(),
        download=True,
    )

    train_indices, val_indices = train_test_split(
        list(range(len(train_dataset))),
        test_size=val_ratio,
        random_state=seed,
        stratify=train_dataset._labels,
    )

    return (
        Subset(train_dataset, train_indices),
        Subset(eval_trainval_dataset, val_indices),
        test_dataset,
        train_dataset.classes,
    )


def get_dataloaders(
    root: str | Path = "data",
    aug: str = "basic",
    val_ratio: float = 0.2,
    seed: int = 42,
    batch_size: int = 32,
    num_workers: int = 2,
) -> dict[str, DataLoader]:
    """Build train, validation, and test data loaders."""
    train_dataset, val_dataset, test_dataset, _ = get_datasets(
        root=root,
        aug=aug,
        val_ratio=val_ratio,
        seed=seed,
    )
    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        "val": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }
