"""Unit tests for Piece 5 (compression & cost) and Piece 6 (trust audit)."""
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import config
from src.compress import (
    StudentCNN,
    distillation_loss,
    quantize_dynamic_int8,
    save_state_dict_size_mb,
)
from src.models import SmallCNN, count_parameters
from src.trust import (
    apply_rare_class_bias,
    corrupt_box_blur,
    corrupt_gaussian_noise,
    corrupt_low_contrast,
    evaluate_calibration,
    fit_rare_class_bias,
    fit_temperature,
    grad_cam,
    grad_cam_sanity_check,
    slice_audit,
)


def test_student_cnn_is_compact_and_valid_shape():
    student = StudentCNN(width=16)
    small = SmallCNN()
    assert count_parameters(student) < count_parameters(small)
    x = torch.randn(4, 1, 28, 28)
    out = student(x)
    assert out.shape == (4, config.NUM_CLASSES)


def test_distillation_loss_alpha_zero_equals_cross_entropy():
    torch.manual_seed(0)
    s_logits = torch.randn(8, 10)
    t_logits = torch.randn(8, 10)
    labels = torch.randint(0, 10, (8,))
    loss_ctrl = distillation_loss(s_logits, t_logits, labels, temperature=4.0, alpha=0.0)
    loss_ce = F.cross_entropy(s_logits, labels)
    assert torch.isclose(loss_ctrl, loss_ce, atol=1e-6)


def test_fp16_storage_is_smaller_than_fp32():
    student = StudentCNN(width=16)
    mb_fp32 = save_state_dict_size_mb(student, tmp_path="_test_fp32.pt", fp16=False)
    mb_fp16 = save_state_dict_size_mb(student, tmp_path="_test_fp16.pt", fp16=True)
    assert mb_fp16 < mb_fp32


def test_dynamic_int8_quantization_runs_forward():
    model = SmallCNN().eval()
    q_model = quantize_dynamic_int8(model)
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        out = q_model(x)
    assert out.shape == (2, config.NUM_CLASSES)


def test_temperature_scaling_improves_overconfident_nll():
    torch.manual_seed(0)
    labels = torch.randint(0, 10, (200,))
    logits = torch.randn(200, 10) * 5.0  # artificially overconfident
    temp = fit_temperature(logits, labels)
    assert temp > 1.0
    nll_before = F.cross_entropy(logits, labels).item()
    nll_after = F.cross_entropy(logits / temp, labels).item()
    assert nll_after <= nll_before + 1e-4
    cal = evaluate_calibration(logits, labels.numpy(), temperature=temp)
    assert 0.0 <= cal["ece"] <= 1.0


def test_corruptions_keep_shape_and_unit_range():
    imgs = torch.rand(6, 1, 28, 28)
    for out in (
        corrupt_gaussian_noise(imgs, sigma=0.2, seed=0),
        corrupt_low_contrast(imgs, factor=0.5),
        corrupt_box_blur(imgs, kernel_size=3),
    ):
        assert out.shape == imgs.shape
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0


def test_grad_cam_and_sanity_check_run():
    torch.manual_seed(0)
    m1 = StudentCNN(width=8).eval()
    torch.manual_seed(42)
    m2 = StudentCNN(width=8).eval()
    imgs = torch.rand(3, 1, 28, 28)
    cam, cls = grad_cam(m1, imgs[:1], m1.features[8])
    assert cam.shape == (28, 28)
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
    assert 0 <= cls < config.NUM_CLASSES
    res = grad_cam_sanity_check(m1, m2, imgs, lambda m: m.features[8])
    assert res["n_images"] == 3
    assert -1.0 <= res["mean_corr_with_random"] <= 1.0


def test_slice_audit_and_rare_class_bias_mitigation():
    torch.manual_seed(0)
    logits = torch.randn(100, 10)
    logits[:, config.RARE_CLASS] -= 1.5  # simulate under-predicted rare class
    labels = np.arange(100) % 10
    low_contrast = np.zeros(100, dtype=bool)
    low_contrast[:20] = True

    before = slice_audit(F.softmax(logits, dim=1).numpy(), labels, low_contrast)
    bias = fit_rare_class_bias(logits, labels, target_recall=0.60)
    after_probs = apply_rare_class_bias(logits, bias)
    after = slice_audit(after_probs, labels, low_contrast)
    assert bias >= 0.0
    assert after["shirt_recall"] >= before["shirt_recall"]
