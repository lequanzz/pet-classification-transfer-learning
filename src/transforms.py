"""Image transforms for Oxford-IIIT Pet training and evaluation."""

import torch
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(aug: str) -> transforms.Compose:
    """Return the configured training augmentation pipeline."""
    if aug == "basic":
        augmentation = []
    elif aug == "strong":
        augmentation = [transforms.TrivialAugmentWide()]
    else:
        raise ValueError(f"Unknown augmentation: {aug!r}. Expected 'basic' or 'strong'.")

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            *augmentation,
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            *([transforms.RandomErasing(p=0.25)] if aug == "strong" else []),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Return deterministic preprocessing for validation, test, and inference."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Reverse ImageNet normalization and clamp values for image display."""
    if tensor.ndim < 3 or tensor.shape[-3] != len(IMAGENET_MEAN):
        raise ValueError("Expected a tensor with 3 image channels in the third-to-last dimension.")

    shape = (1,) * (tensor.ndim - 3) + (len(IMAGENET_MEAN), 1, 1)
    mean = tensor.new_tensor(IMAGENET_MEAN).reshape(shape)
    std = tensor.new_tensor(IMAGENET_STD).reshape(shape)
    return (tensor * std + mean).clamp(0, 1)
