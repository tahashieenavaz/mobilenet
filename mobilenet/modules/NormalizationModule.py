import torch
from typing import Literal


class NormalizationModule(torch.nn.Module):
    def __init__(self, strategy: Literal["group", "batch", "layer"], channels: int):
        super().__init__()

        if strategy == "group":
            self.layer = torch.nn.GroupNorm(channels // 16, channels)
        elif strategy == "layer":
            self.layer = torch.nn.GroupNorm(1, channels)
        elif strategy == "batch":
            self.layer = torch.nn.BatchNorm2d(channels)
        else:
            raise ValueError("Strategy must be one of layer, group, batch.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)
