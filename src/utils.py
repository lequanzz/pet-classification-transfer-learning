"""Utility helpers shared across training, evaluation, and inference."""

from pathlib import Path
from typing import Any
import json
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_trainable_params(model: torch.nn.Module) -> int:
    """Count parameters that require gradients."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def save_checkpoint(path: str | Path, model: torch.nn.Module, meta: dict[str, Any]) -> None:
    """Save a model checkpoint with the metadata contract."""
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": model.state_dict(), **meta}
    torch.save(payload, checkpoint_path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load and return a checkpoint dictionary."""
    return torch.load(Path(path), map_location=map_location)


def save_json(obj: Any, path: str | Path) -> None:
    """Write a JSON object."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        json.dump(obj, output, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    """Read a JSON object."""
    with Path(path).open("r", encoding="utf-8") as input_file:
        return json.load(input_file)
