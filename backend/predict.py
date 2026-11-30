"""Checkpoint loading and image prediction for the inference API."""

from pathlib import Path

import torch
from PIL import Image
from torch import nn

from src.models import get_model
from src.transforms import get_eval_transform


_MODELS: dict[str, tuple[nn.Module, list[str]]] = {}
_EVAL_TRANSFORM = get_eval_transform()


def load_models(checkpoint_dir: str | Path) -> dict[str, tuple[nn.Module, list[str]]]:
    """Load every checkpoint in a directory onto CPU and cache the models."""
    global _MODELS

    loaded_models: dict[str, tuple[nn.Module, list[str]]] = {}
    for checkpoint_path in sorted(Path(checkpoint_dir).glob("*.pth")):
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Checkpoint {checkpoint_path.name} must contain a dictionary.")

        class_names = checkpoint.get("class_names")
        model_name = checkpoint.get("model_name")
        strategy = checkpoint.get("strategy")
        state_dict = checkpoint.get("state_dict")
        if (
            not isinstance(class_names, list)
            or not class_names
            or not all(isinstance(name, str) for name in class_names)
        ):
            raise ValueError(f"Checkpoint {checkpoint_path.name} has invalid class_names.")
        if not isinstance(model_name, str) or not isinstance(strategy, str):
            raise ValueError(f"Checkpoint {checkpoint_path.name} has invalid model metadata.")
        if not isinstance(state_dict, dict):
            raise ValueError(f"Checkpoint {checkpoint_path.name} has no valid state_dict.")

        model = get_model(
            name=model_name,
            strategy=strategy,
            num_classes=len(class_names),
            pretrained=False,
        )
        model.load_state_dict(state_dict)
        model.eval()
        loaded_models[checkpoint_path.stem] = (model, class_names)

    _MODELS = loaded_models
    return _MODELS


def predict(image: Image.Image, run_name: str, topk: int = 5) -> list[dict[str, str | float]]:
    """Return the top-k class labels and softmax probabilities for an image."""
    if run_name not in _MODELS:
        raise ValueError(f"Unknown model: {run_name!r}.")
    if topk < 1:
        raise ValueError("topk must be at least 1.")

    model, class_names = _MODELS[run_name]
    input_tensor = _EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0]
        count = min(topk, len(class_names))
        top_probabilities, top_indices = probabilities.topk(count)

    return [
        {"label": class_names[index], "prob": float(probability)}
        for probability, index in zip(top_probabilities.tolist(), top_indices.tolist())
    ]
