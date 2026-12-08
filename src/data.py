"""Loading Fashion-MNIST, the four splits, the low-contrast group, and the input transforms."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .utils import four_way_split, assert_disjoint

SPLIT_NAMES = ("train", "holdout", "val", "test")


def load_pool(root=config.DATA_DIR):
    """Fashion-MNIST train and test concatenated. Returns images uint8 (70000, 28, 28) and labels int64 (70000,)."""
    from torchvision.datasets import FashionMNIST
    official_train = FashionMNIST(root=root, train=True, download=True)
    official_test = FashionMNIST(root=root, train=False, download=True)
    images = np.concatenate([official_train.data.numpy(), official_test.data.numpy()])
    labels = np.concatenate([official_train.targets.numpy(), official_test.targets.numpy()]).astype(np.int64)
    return images, labels


def make_splits(labels, path=os.path.join(config.RESULTS_DIR, "splits.json")):
    """four_way_split with the project's sizes and split seed. Saves the index arrays to results/splits.json
    so every later step and every seed uses exactly these."""
    splits = four_way_split(labels, config.SPLIT_SIZES, seed=config.SPLIT_SEED, train_cap=config.TRAIN_CAP)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({name: splits[name].tolist() for name in SPLIT_NAMES}, f)
    return splits


def load_splits(path=os.path.join(config.RESULTS_DIR, "splits.json")):
    with open(path) as f:
        stored = json.load(f)
    splits = {name: np.asarray(stored[name], dtype=np.int64) for name in SPLIT_NAMES}
    assert_disjoint(splits)
    return splits


def to_float_images(uint8_images):
    """(N, 28, 28) uint8 -> (N, 1, 28, 28) float32 in [0, 1]."""
    return torch.from_numpy(np.asarray(uint8_images)).float().div(255.0).unsqueeze(1)


def split_tensors(images, labels, splits):
    """{split: (images float (N,1,28,28), labels int64 (N,))} for the four splits."""
    return {name: (to_float_images(images[splits[name]]), torch.from_numpy(labels[splits[name]]))
            for name in SPLIT_NAMES}


def pixel_std(images):
    """Per-image standard deviation of pixel values. images float in [0, 1], shape (N, 1, 28, 28) -> (N,) numpy."""
    return images.flatten(1).std(dim=1, unbiased=False).numpy()


def low_contrast_threshold(train_images):
    return float(np.percentile(pixel_std(train_images), config.LOW_CONTRAST_PERCENTILE))


def low_contrast_mask(images, threshold):
    return pixel_std(images) < threshold


def save_groups(threshold, path=os.path.join(config.RESULTS_DIR, "groups.json")):
    with open(path, "w") as f:
        json.dump({"rule": f"pixel std below the {config.LOW_CONTRAST_PERCENTILE}th percentile of the train split",
                   "low_contrast_threshold": threshold}, f, indent=2)


def load_low_contrast_threshold(path=os.path.join(config.RESULTS_DIR, "groups.json")):
    with open(path) as f:
        return float(json.load(f)["low_contrast_threshold"])


def augment_batch(images, generator=None):
    """Random crop with 2-pixel zero padding and horizontal flip with probability 0.5, per image.
    images (B, 1, 28, 28). Same augmentation for every model in the project."""
    batch_size, _, height, width = images.shape
    padded = F.pad(images, (2, 2, 2, 2))
    offsets = torch.randint(0, 5, (batch_size, 2), generator=generator)
    cropped = torch.stack([padded[i, :, offsets[i, 0]:offsets[i, 0] + height, offsets[i, 1]:offsets[i, 1] + width]
                           for i in range(batch_size)])
    flip = torch.rand(batch_size, generator=generator) < 0.5
    cropped[flip] = cropped[flip].flip(-1)
    return cropped


_MEAN = torch.tensor(config.IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(config.IMAGENET_STD).view(1, 3, 1, 1)


def to_resnet_input(batch, size=config.ADAPT_INPUT_SIZE):
    """(B,1,28,28) in [0,1] -> bilinear resize to size -> repeat to 3 channels -> ImageNet mean/std."""
    resized = F.interpolate(batch, size=(size, size), mode="bilinear", align_corners=False)
    return (resized.repeat(1, 3, 1, 1) - _MEAN) / _STD
