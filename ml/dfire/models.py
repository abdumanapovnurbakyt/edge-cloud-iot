"""Edge and cloud classifiers: ImageNet-pretrained torchvision backbones with a single output logit."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

ARCHITECTURES = ("mobilenet_v3_small", "convnext_tiny")


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    """Returns a model that maps a normalized (N, 3, 224, 224) batch to (N, 1) logits."""
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    elif arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    else:
        raise ValueError(f"unknown architecture {arch!r}, expected one of {ARCHITECTURES}")
    return model


class ProbabilityModel(nn.Module):
    """Wraps a logit model so that the exported graph returns the threat probability."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
