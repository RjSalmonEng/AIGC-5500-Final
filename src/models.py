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
