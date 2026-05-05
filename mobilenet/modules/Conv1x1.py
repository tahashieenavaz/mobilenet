import torch
from typing import Literal
from .NormalizationModule import NormalizationModule


class Conv1x1(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        normalization: Literal["group", "layer", "batch"],
        activation: torch.nn.ReLU6,
    ):
        super().__init__()
        self.convolutional = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size=1, padding=0, stride=1, bias=False
        )
        self.normalization = NormalizationModule(normalization, out_channels)
        self.activation = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.convolutional(x)
        x = self.normalization(x)
        x = self.activation(x)
        return x
