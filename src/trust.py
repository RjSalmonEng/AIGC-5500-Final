"""Piece 6: calibration, corruption and shift, Grad-CAM with the model-randomisation check, slice audit, mitigation."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

# ---- Calibration ----


def fit_temperature(logits, labels):
    """Temperature T > 0 minimising the negative log-likelihood of softmax(logits / T), fitted with LBFGS from T = 1.
    Fitted on holdout only."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    log_temperature = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=200)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(log_temperature.exp())


def probabilities(logits, temperature=1.0, shirt_bias=0.0):
    """Softmax of logits / T, with an additive bias on the Shirt logit after scaling (the mitigation)."""
    scaled = torch.as_tensor(logits, dtype=torch.float32) / temperature
    if shirt_bias:
        scaled = scaled.clone()
        scaled[:, config.RARE_CLASS] += shirt_bias
    return torch.softmax(scaled, dim=1).numpy()


# ---- Corruptions and one shift, each seeded by an explicit generator ----

CORRUPTIONS = {"gaussian_noise": (0.1, 0.2, 0.3), "gaussian_blur": (0.5, 1.0, 1.5), "contrast": (0.7, 0.5, 0.3)}


def gaussian_noise(images, std, seed):
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(seed)) * std
    return (images + noise).clamp(0, 1)


def gaussian_blur(images, sigma):
    radius = int(np.ceil(3 * sigma))
    positions = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-positions ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    blurred = F.conv2d(F.pad(images, (radius, radius, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    return F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode="reflect"), kernel.view(1, 1, -1, 1)).clamp(0, 1)


def contrast(images, factor):
    """Pull every pixel toward the image's own mean: factor 1 leaves it, 0 makes it flat."""
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    return (mean + factor * (images - mean)).clamp(0, 1)


def rotate_and_shift(images, seed, max_degrees=15.0, max_pixels=2.0):
    """The shift: a random rotation of up to 15 degrees either way and a translation of up to 2 pixels, per image."""
    generator = torch.Generator().manual_seed(seed)
    count = len(images)
    angles = (torch.rand(count, generator=generator) * 2 - 1) * max_degrees * np.pi / 180
    shifts = (torch.rand(count, 2, generator=generator) * 2 - 1) * max_pixels * 2 / images.shape[-1]
    theta = torch.zeros(count, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = angles.cos(), -angles.sin(), angles.sin(), angles.cos()
    theta[:, :, 2] = shifts
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    return F.grid_sample(images, grid, align_corners=False, padding_mode="zeros")


def corrupted_sets(images, seed=0):
    """name, severity -> images. Severity 1 to 3 for the corruptions; the shift has one setting."""
    sets = {}
    for severity, value in enumerate(CORRUPTIONS["gaussian_noise"], 1):
        sets[("gaussian_noise", severity)] = gaussian_noise(images, value, seed)
    for severity, value in enumerate(CORRUPTIONS["gaussian_blur"], 1):
        sets[("gaussian_blur", severity)] = gaussian_blur(images, value)
    for severity, value in enumerate(CORRUPTIONS["contrast"], 1):
        sets[("contrast", severity)] = contrast(images, value)
    sets[("rotate_15_shift_2", 1)] = rotate_and_shift(images, seed)
    return sets


# ---- Grad-CAM and the model-randomisation check ----

def gradcam_layer(model):
    """The last convolutional block: the last ReLU of `features` for the 28 by 28 CNNs, layer4 for ResNet-18."""
    inner = model.model if hasattr(model, "model") else model
    if hasattr(inner, "layer4"):
        return inner.layer4
    return [module for module in inner.features if isinstance(module, nn.ReLU)][-1]


def gradcam(model, images, target_classes, input_transform=None):
    """Grad-CAM maps (N, 28, 28) in [0, 1] for the given classes: ReLU of the gradient-weighted sum of the last
    block's channels, upsampled to the input size."""
    model.eval()
    layer = gradcam_layer(model)
    stored = {}

    def hook(_module, _inputs, output):
        output = output.clone() if isinstance(output, torch.Tensor) else output
        output.retain_grad()
        stored["activation"] = output
        return output
    handle = layer.register_forward_hook(hook)
    try:
        inputs = images.clone().requires_grad_(False)
        logits = model(input_transform(inputs) if input_transform else inputs)
        selected = logits.gather(1, torch.as_tensor(target_classes).view(-1, 1)).sum()
        model.zero_grad(set_to_none=True)
        selected.backward()
        activation, gradient = stored["activation"], stored["activation"].grad
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        maps = F.relu((weights * activation).sum(1, keepdim=True))
        maps = F.interpolate(maps, size=images.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = maps.flatten(1)
        low, high = flat.min(1, keepdim=True).values, flat.max(1, keepdim=True).values
        return ((flat - low) / (high - low + 1e-12)).view_as(maps).detach()
    finally:
        handle.remove()


def randomised_copy(model, seed=0):
    """Same architecture with every layer's weights re-initialised (reset_parameters) and BatchNorm statistics reset."""
    torch.manual_seed(seed)
    randomised = copy.deepcopy(model)
    for module in randomised.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
        if hasattr(module, "reset_running_stats"):
            module.reset_running_stats()
    return randomised.eval()


def spearman_per_image(maps_a, maps_b):
    """Spearman correlation per image. Where either map is constant (for example all zero after the ReLU) the
    correlation is undefined; those images are returned as NaN and counted separately, never as 0."""
    from scipy.stats import spearmanr
    values = []
    for a, b in zip(maps_a.flatten(1).numpy(), maps_b.flatten(1).numpy()):
        values.append(np.nan if a.std() == 0 or b.std() == 0 else float(spearmanr(a, b).correlation))
    return np.array(values)


RANDOMISATION_PASS_BELOW = 0.5        # written before running: mean Spearman correlation below 0.5 passes

# ---- Mitigation: one additive bias on the Shirt logit ----

SHIRT_BIAS_GRID = np.round(np.arange(0.0, 6.01, 0.05), 2)
MITIGATION_TARGET_RECALL = 0.65       # on holdout, a margin above the brief's 0.60


def choose_shirt_bias(holdout_logits, holdout_labels, temperature):
    """The smallest bias on the grid that brings holdout shirt recall to at least 0.65 (None if none does)."""
    shirts = np.asarray(holdout_labels) == config.RARE_CLASS
    for bias in SHIRT_BIAS_GRID:
        predictions = probabilities(holdout_logits, temperature, bias).argmax(1)
        if (predictions[shirts] == config.RARE_CLASS).mean() >= MITIGATION_TARGET_RECALL:
            return float(bias)
    return None
