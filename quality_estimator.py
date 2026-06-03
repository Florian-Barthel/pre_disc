from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


DEFAULT_MAX_QUALITY = 100.0


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(num_groups=max(1, out_channels // 16), num_channels=out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class QualityEstimator(nn.Module):
    def __init__(self, max_quality: float = DEFAULT_MAX_QUALITY) -> None:
        super().__init__()
        self.max_quality = float(max_quality)
        self.features = nn.Sequential(
            ConvBlock(3, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 128, stride=2),
            ConvBlock(128, 256, stride=2),
            ConvBlock(256, 256, stride=2),
            ConvBlock(256, 256, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        pooled = self.pool(features)
        logits = self.head(pooled).squeeze(1)
        return torch.sigmoid(logits) * self.max_quality


def freeze_model(model: nn.Module) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def load_quality_estimator(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[QualityEstimator, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint.get("metadata", {})
    max_quality = metadata.get("max_quality", DEFAULT_MAX_QUALITY)
    model = QualityEstimator(max_quality=max_quality)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    freeze_model(model)
    return model, checkpoint


def compute_stepwise_quality_loss(
    estimator: QualityEstimator,
    images: torch.Tensor,
    step_size: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    predicted_quality = estimator(images)
    target_quality = (predicted_quality.detach() + step_size).clamp(max=estimator.max_quality)
    loss = F.smooth_l1_loss(predicted_quality, target_quality)
    return loss, predicted_quality, target_quality
