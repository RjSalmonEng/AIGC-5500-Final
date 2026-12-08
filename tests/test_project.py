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
