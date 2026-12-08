"""My checks for the project code. Run with: python -m pytest tests"""
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import config
from src.data import load_splits, low_contrast_threshold, to_float_images, augment_batch, to_resnet_input
from src.train import assert_no_generated, warmup_cosine, metrics_from_probabilities

RESULTS = config.RESULTS_DIR
HAVE_DATA = os.path.exists(os.path.join(config.DATA_DIR, "FashionMNIST"))


def test_split_sizes_and_disjointness():
    splits = load_splits()
    expected = {"train": 420 * 9 + 150, "holdout": 1500, "val": 2000, "test": 2000}
    for name, size in expected.items():
        assert len(splits[name]) == size
    every_index = np.concatenate(list(splits.values()))
    assert len(every_index) == len(set(every_index.tolist()))


@pytest.mark.skipif(not HAVE_DATA, reason="Fashion-MNIST not downloaded (python run.py data)")
def test_rare_class_count_and_threshold_reproduce():
    from src.data import load_pool
    images, labels = load_pool()
    splits = load_splits()
    assert (labels[splits["train"]] == config.RARE_CLASS).sum() == 150
    for name in ("holdout", "val", "test"):
        assert (labels[splits[name]] == config.RARE_CLASS).sum() == config.SPLIT_SIZES[name]
    with open(os.path.join(RESULTS, "groups.json")) as f:
        stored = json.load(f)["low_contrast_threshold"]
    assert abs(low_contrast_threshold(to_float_images(images[splits["train"]])) - stored) < 1e-9


def test_assert_no_generated_raises_on_flagged_val():
    assert_no_generated("val", np.zeros(5, dtype=bool))
    with pytest.raises(AssertionError):
        assert_no_generated("val", np.array([False, True, False]))


def test_schedule_warms_up_then_decays_to_zero():
    total = 1000
    assert warmup_cosine(0, total) == pytest.approx(1 / 50)
    assert warmup_cosine(49, total) == pytest.approx(1.0)
    assert warmup_cosine(total - 1, total) < 1e-4


def test_augmentation_keeps_shape_and_range():
    images = torch.rand(8, 1, 28, 28)
    augmented = augment_batch(images, generator=torch.Generator().manual_seed(0))
    assert augmented.shape == images.shape
    assert augmented.min() >= 0 and augmented.max() <= 1


def test_resnet_input_shape():
    assert to_resnet_input(torch.rand(2, 1, 28, 28)).shape == (2, 3, config.ADAPT_INPUT_SIZE, config.ADAPT_INPUT_SIZE)


def test_metrics_on_a_hand_made_case():
    labels = np.array([6, 6, 0, 1])
    probabilities = np.eye(10)[[6, 0, 0, 6]]
    low_contrast = np.array([True, False, False, False])
    metrics = metrics_from_probabilities(probabilities, labels, low_contrast)
    assert metrics["accuracy"] == 0.5
    assert metrics["rare_recall"] == 0.5
    assert metrics["rare_precision"] == 0.5
    assert metrics["low_contrast_accuracy"] == 1.0


# ---- Piece 2: LoRA and layer-wise learning rates ----

def test_lora_conv_equals_wrapped_conv_at_init():
    from src.models import LoRAConv2d
    torch.manual_seed(0)
    base = torch.nn.Conv2d(16, 32, 3, padding=1)
    wrapped = LoRAConv2d(base, rank=4, alpha=8)
    x = torch.randn(2, 16, 8, 8)
    assert (wrapped(x) - base(x)).abs().max().item() == 0.0


def test_lora_merge_matches_unmerged_forward():
    from src.models import LoRAConv2d
    torch.manual_seed(0)
    wrapped = LoRAConv2d(torch.nn.Conv2d(16, 32, 3, stride=2, padding=1), rank=4, alpha=8)
    torch.nn.init.normal_(wrapped.up.weight)
    x = torch.randn(2, 16, 8, 8)
    with torch.no_grad():
        assert (wrapped.merge()(x) - wrapped(x)).abs().max().item() < 1e-5


def test_layerwise_groups_cover_every_trainable_parameter_once_and_halve():
    from src.models import resnet18_for_fashion, layerwise_param_groups
    model = resnet18_for_fashion(pretrained=False)
    groups = layerwise_param_groups(model, head_lr=1e-3)
    grouped = [id(p) for g in groups for p in g["params"]]
    assert len(grouped) == len(set(grouped)) == sum(1 for p in model.parameters() if p.requires_grad)
    rates = [g["lr"] for g in groups]
    assert rates == pytest.approx([1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5])


def test_apply_lora_trains_only_lora_paths_and_head():
    from src.models import resnet18_for_fashion, apply_lora, LoRAConv2d
    model = apply_lora(resnet18_for_fashion(pretrained=False), rank=8)
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(".down." in n or ".up." in n or n.startswith("fc.") for n in trainable_names)
    assert sum(isinstance(m, LoRAConv2d) for m in model.modules()) == 8
