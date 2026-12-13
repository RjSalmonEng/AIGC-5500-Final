"""Unit tests for piece 5 (compression and cost) and piece 6 (trust), by Ankit Yadav.

Adapted at the merge to the functions in src/compress.py and src/trust.py that produced the committed results
(the first version of these tests targeted a parallel implementation that run.py does not call)."""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import config, trust
from src.compress import distillation_loss, quantize, saved_size_mb
from src.models import SmallCNN, StudentCNN, count_parameters


def test_student_cnn_is_compact_and_valid_shape():
    student = StudentCNN()
    assert count_parameters(student) < count_parameters(SmallCNN())
    assert student(torch.randn(4, 1, 28, 28)).shape == (4, config.NUM_CLASSES)


def test_distillation_loss_alpha_zero_equals_cross_entropy():
    torch.manual_seed(0)
    student_logits, teacher_logits = torch.randn(8, 10), torch.randn(8, 10)
    labels = torch.randint(0, 10, (8,))
    loss = distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.0)
    assert torch.isclose(loss, F.cross_entropy(student_logits, labels), atol=1e-6)


def test_int8_storage_is_smaller_than_float(tmp_path):
    model = SmallCNN().eval()
    quantized = quantize(model, "dynamic_int8", None)
    assert saved_size_mb(quantized, str(tmp_path / "q.pt")) < saved_size_mb(model, str(tmp_path / "f.pt"))


def test_dynamic_int8_quantization_runs_forward():
    quantized = quantize(SmallCNN().eval(), "dynamic_int8", None)
    with torch.no_grad():
        assert quantized(torch.randn(2, 1, 28, 28)).shape == (2, config.NUM_CLASSES)


def test_temperature_scaling_improves_overconfident_nll():
    torch.manual_seed(0)
    labels = torch.randint(0, 10, (200,))
    logits = torch.randn(200, 10) * 5.0      # artificially overconfident
    temperature = trust.fit_temperature(logits, labels)
    assert temperature > 1.0
    assert F.cross_entropy(logits / temperature, labels) <= F.cross_entropy(logits, labels) + 1e-4


def test_corruptions_keep_shape_and_unit_range():
    images = torch.rand(6, 1, 28, 28)
    for out in (trust.gaussian_noise(images, 0.2, seed=0), trust.contrast(images, 0.5), trust.gaussian_blur(images, 1.0)):
        assert out.shape == images.shape
        assert out.min().item() >= 0.0 and out.max().item() <= 1.0


def test_grad_cam_and_randomised_copy_run():
    torch.manual_seed(0)
    model = StudentCNN().eval()
    images = torch.rand(3, 1, 28, 28)
    maps = trust.gradcam(model, images, torch.tensor([0, 1, 2]))
    assert maps.shape == (3, 28, 28)
    assert maps.min() >= 0.0 and maps.max() <= 1.0 + 1e-6
    randomised = trust.randomised_copy(model, seed=1)
    rho = trust.spearman_per_image(maps, trust.gradcam(randomised, images, torch.tensor([0, 1, 2])))
    assert rho.shape == (3,)
    assert all(np.isnan(r) or -1.0 <= r <= 1.0 for r in rho)


def test_rare_class_bias_raises_shirt_recall():
    torch.manual_seed(0)
    logits = torch.randn(100, 10)
    logits[:, config.RARE_CLASS] -= 1.5      # an under-predicted rare class
    labels = np.arange(100) % 10
    bias = trust.choose_shirt_bias(logits, labels, temperature=1.0)
    assert bias is not None and bias > 0.0
    shirts = labels == config.RARE_CLASS
    before = (trust.probabilities(logits, 1.0, 0.0).argmax(1)[shirts] == config.RARE_CLASS).mean()
    after = (trust.probabilities(logits, 1.0, bias).argmax(1)[shirts] == config.RARE_CLASS).mean()
    assert after >= trust.MITIGATION_TARGET_RECALL and after >= before
