"""Every classifier in the project."""
import torch.nn as nn

from . import config


def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class SoftmaxRegression(nn.Module):
    """Flatten 784 -> Linear(784, 10). 7,850 parameters. The baseline."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(28 * 28, config.NUM_CLASSES)

    def forward(self, images):
        return self.linear(images.flatten(1))


def _conv_block(in_channels, out_channels, use_batchnorm):
    return [nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True)]


class SmallCNN(nn.Module):
    """Two conv-conv-pool stages (32 then 64 channels) and a 128-unit hidden layer, with dropout 0.3 twice.
    use_batchnorm=False replaces each BatchNorm with nn.Identity (the recipe ablation of piece 1)."""

    def __init__(self, use_batchnorm=True):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(1, 32, use_batchnorm), *_conv_block(32, 32, use_batchnorm), nn.MaxPool2d(2),
            *_conv_block(32, 64, use_batchnorm), *_conv_block(64, 64, use_batchnorm), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, config.NUM_CLASSES))

    def forward(self, images):
        return self.classifier(self.features(images))
