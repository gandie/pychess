from gymnasium import spaces
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ResidualBlock(nn.Module):

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(inputs + self.layers(inputs))


class ChessBoardExtractor(BaseFeaturesExtractor):
    """Extract chess features from NHWC board planes with a small ResNet."""

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 256,
    ) -> None:
        super().__init__(observation_space, features_dim)
        channels = 19
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(),
        )
        with torch.no_grad():
            sample = torch.zeros((1, 8, 8, channels))
            encoded = self.cnn(sample.permute(0, 3, 1, 2))
            encoded_size = encoded.numel()
        self.linear = nn.Sequential(
            nn.Flatten(),
            nn.Linear(encoded_size, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        board_planes = observations.permute(0, 3, 1, 2)
        return self.linear(self.cnn(board_planes))


def policy_kwargs(architecture: str) -> dict:
    if architecture == 'small-mlp':
        return {'net_arch': [64, 64]}
    if architecture == 'large-mlp':
        return {'net_arch': [256, 256, 256]}
    if architecture == 'board-cnn':
        return {
            'features_extractor_class': ChessBoardExtractor,
            'features_extractor_kwargs': {'features_dim': 256},
            'net_arch': [256, 128],
        }
    raise ValueError('unknown policy architecture: ' + architecture)
