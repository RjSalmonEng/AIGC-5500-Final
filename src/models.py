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


# ---- Piece 2: adapting ResNet-18 ----

def resnet18_for_fashion(pretrained: bool):
    """torchvision ResNet-18 with ImageNet-1k weights (or random init) and a new 10-class head.
    The checkpoint downloads to ~/.cache/torch/hub/checkpoints/, never into the repository."""
    from torchvision.models import resnet18, ResNet18_Weights
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(512, config.NUM_CLASSES)
    return model


class LoRAConv2d(nn.Module):
    """A frozen Conv2d W plus a trainable low-rank path: forward(x) = W(x) + (alpha / r) * up(down(x)).
    down has W's kernel, stride and padding with r output channels; up is a 1x1 conv initialised to zero,
    so at initialisation the output equals W(x) exactly."""

    def __init__(self, base_conv: nn.Conv2d, rank=8, alpha=16):
        super().__init__()
        self.base = base_conv
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.rank, self.alpha = rank, alpha
        self.scale = alpha / rank
        self.down = nn.Conv2d(base_conv.in_channels, rank, kernel_size=base_conv.kernel_size,
                              stride=base_conv.stride, padding=base_conv.padding, bias=False)
        self.up = nn.Conv2d(rank, base_conv.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))

    def merge(self) -> nn.Conv2d:
        """A plain Conv2d with weight W + scale * (up @ down), so inference costs nothing extra."""
        merged = nn.Conv2d(self.base.in_channels, self.base.out_channels, self.base.kernel_size,
                           stride=self.base.stride, padding=self.base.padding, bias=self.base.bias is not None)
        up_matrix = self.up.weight.detach().flatten(1)                       # (out, r)
        down_matrix = self.down.weight.detach().flatten(1)                   # (r, in*k*k)
        delta = (up_matrix @ down_matrix).view_as(self.base.weight)
        merged.weight.data = self.base.weight.detach() + self.scale * delta
        if self.base.bias is not None:
            merged.bias.data = self.base.bias.detach().clone()
        return merged


def apply_lora(model, rank=8, alpha=16, target_stages=("layer3", "layer4")):
    """Freeze every parameter, wrap each 3x3 conv in the target stages with LoRA, and train the new fc."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    for stage_name in target_stages:
        for block in getattr(model, stage_name):
            for conv_name in ("conv1", "conv2"):
                setattr(block, conv_name, LoRAConv2d(getattr(block, conv_name), rank=rank, alpha=alpha))
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    return model


def merge_lora(model):
    """Replace every LoRAConv2d with its merged Conv2d, in place."""
    for stage_name in ("layer1", "layer2", "layer3", "layer4"):
        for block in getattr(model, stage_name):
            for conv_name in ("conv1", "conv2"):
                layer = getattr(block, conv_name)
                if isinstance(layer, LoRAConv2d):
                    setattr(block, conv_name, layer.merge())
    return model


def layerwise_param_groups(model, head_lr, decay=0.5):
    """fc: head_lr; layer4: head_lr*decay; layer3: *decay^2; layer2: *decay^3; layer1, conv1, bn1: *decay^4."""
    depth_of = {"fc": 0, "layer4": 1, "layer3": 2, "layer2": 3, "layer1": 4, "conv1": 4, "bn1": 4}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        depth = depth_of[name.split(".")[0]]
        groups.setdefault(depth, []).append(parameter)
    param_groups = [{"params": params, "lr": head_lr * decay ** depth} for depth, params in sorted(groups.items())]
    trainable = [p for p in model.parameters() if p.requires_grad]
    grouped = [p for group in param_groups for p in group["params"]]
    assert len(grouped) == len(trainable) and {id(p) for p in grouped} == {id(p) for p in trainable}
    return param_groups


# ---- Piece 5: the distillation student ----

class StudentCNN(nn.Module):
    """SmallCNN's layout with half the channels (16, 16, 32, 32) and a 64-unit hidden layer. No pretrained weights."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *_conv_block(1, 16, True), *_conv_block(16, 16, True), nn.MaxPool2d(2),
            *_conv_block(16, 32, True), *_conv_block(32, 32, True), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(32 * 7 * 7, 64), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(64, config.NUM_CLASSES))

    def forward(self, images):
        return self.classifier(self.features(images))
