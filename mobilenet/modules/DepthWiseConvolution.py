import torch
import inspect
from typing import Literal
from typing import Type
from .NormalizationModule import NormalizationModule


class DepthWiseConvolution(torch.nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        stride: int = 1,
        normalization: Literal["layer", "batch", "group"] = "batch",
        activation: Type[torch.nn.Module] = torch.nn.ReLU6,
    ):
        super().__init__()
        self.convolutional = (
            torch.nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                stride=stride,
                groups=in_channels,
                bias=False,
            ),
        )

        self.normalization = NormalizationModule(normalization, in_channels)

        if "inplace" in inspect.signature(activation).parameters:
            self.activation = self.activation(inplace=True)
        else:
            self.activation = self.activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.convolutional(x)
        x = self.normalization(x)
        x = self.activation(x)
        return x
