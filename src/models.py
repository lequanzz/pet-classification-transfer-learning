"""Pretrained classification models and optimizer parameter groups."""

from typing import Any

from torch import nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights


_MODEL_NAMES = ("resnet18", "efficientnet_b0")
_STRATEGIES = ("freeze", "partial", "full")


def _validate_options(name: str, strategy: str) -> None:
    if name not in _MODEL_NAMES:
        raise ValueError(f"Unknown model: {name!r}. Expected one of {_MODEL_NAMES}.")
    if strategy not in _STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}. Expected one of {_STRATEGIES}.")


def _get_head_module(model: nn.Module, name: str) -> nn.Module:
    if name == "resnet18":
        head = getattr(model, "fc", None)
    elif name == "efficientnet_b0":
        classifier = getattr(model, "classifier", None)
        head = classifier[1] if isinstance(classifier, nn.Sequential) and len(classifier) > 1 else None
    else:
        raise ValueError(f"Unknown model: {name!r}. Expected one of {_MODEL_NAMES}.")

    if not isinstance(head, nn.Module):
        raise ValueError(f"Model does not have the expected classification head for {name!r}.")
    return head


def get_model(
    name: str,
    strategy: str,
    num_classes: int = 37,
    pretrained: bool = True,
) -> nn.Module:
    """Create a pretrained ResNet18 or EfficientNet-B0 with the requested trainable layers."""
    _validate_options(name, strategy)

    if name == "resnet18":
        model = models.resnet18(
            weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = models.efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    model.requires_grad_(False)
    head = _get_head_module(model, name)
    head.requires_grad_(True)

    if strategy == "partial":
        if name == "resnet18":
            model.layer4.requires_grad_(True)
        else:
            for layer in model.features[-2:]:
                layer.requires_grad_(True)
    elif strategy == "full":
        model.requires_grad_(True)

    return model


def get_param_groups(
    model: nn.Module,
    name: str,
    strategy: str,
    head_lr: float,
    backbone_lr: float,
) -> list[dict[str, Any]]:
    """Separate the trainable classification head and backbone parameter groups."""
    _validate_options(name, strategy)
    head = _get_head_module(model, name)
    head_parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
    head_parameter_ids = {id(parameter) for parameter in head.parameters()}

    parameter_groups: list[dict[str, Any]] = []
    if head_parameters:
        parameter_groups.append({"params": head_parameters, "lr": head_lr})

    if strategy != "freeze":
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_parameter_ids
        ]
        if backbone_parameters:
            parameter_groups.append({"params": backbone_parameters, "lr": backbone_lr})

    return parameter_groups
