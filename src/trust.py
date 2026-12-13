"""Piece 6: Trust audit — calibration, corruption robustness, Grad-CAM + sanity check,
slice audit, and holdout-fitted rare-class mitigation."""
import copy

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .utils import ece, reliability_points


# ---- 1. Calibration (Temperature Scaling fitted on holdout only) ----

def fit_temperature(logits_holdout: torch.Tensor, labels_holdout: torch.Tensor, max_iter: int = 50) -> float:
    """Fit a single scalar temperature T > 0 on the HOLDOUT split by minimizing NLL."""
    logits = logits_holdout.detach().float()
    labels = labels_holdout.detach().long()
    log_temp = torch.zeros(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits / temp, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())


def evaluate_calibration(logits: torch.Tensor, labels: np.ndarray, temperature: float = 1.0, bins: int = 15):
    """Return ECE (15 bins) and reliability diagram points for given logits and temperature."""
    probs = F.softmax(logits.detach().float() / temperature, dim=1).numpy()
    return {
        "temperature": round(float(temperature), 4),
        "ece": round(ece(probs, labels, bins=bins), 4),
        "reliability_points": reliability_points(probs, labels, bins=10),
    }


# ---- 2. Corruptions and Distribution Shift ----

def corrupt_gaussian_noise(images: torch.Tensor, sigma: float = 0.15, seed: int = 0) -> torch.Tensor:
    """Add i.i.d. Gaussian noise to [0, 1] images and clamp back to [0, 1]."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(images.shape, generator=gen, dtype=images.dtype) * sigma
    return (images + noise).clamp(0.0, 1.0)


def corrupt_low_contrast(images: torch.Tensor, factor: float = 0.5) -> torch.Tensor:
    """Compress pixel contrast toward each image's mean by `factor` in (0, 1]."""
    mean = images.mean(dim=(-2, -1), keepdim=True)
    return (mean + factor * (images - mean)).clamp(0.0, 1.0)


def corrupt_box_blur(images: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Apply uniform box blur (simulating out-of-focus seller photos)."""
    pad = kernel_size // 2
    return F.avg_pool2d(images, kernel_size=kernel_size, stride=1, padding=pad).clamp(0.0, 1.0)


# ---- 3. Explanation (Grad-CAM) + Randomization Sanity Check ----

def grad_cam(model: torch.nn.Module, image: torch.Tensor, target_layer: torch.nn.Module, target_class: int = None):
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single image tensor of shape (1, C, H, W)."""
    model.eval()
    activations = {}
    gradients = {}

    def fwd_hook(_, __, output):
        activations["val"] = output.detach()

    def bwd_hook(_, __, grad_out):
        gradients["val"] = grad_out[0].detach()

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        x = image.clone().detach().requires_grad_(True)
        logits = model(x)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        model.zero_grad()
        logits[0, target_class].backward()

        weights = gradients["val"].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations["val"]).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        denom = cam.max() - cam.min()
        if denom > 1e-8:
            cam = (cam - cam.min()) / denom
        else:
            cam = np.zeros_like(cam)
        return cam, target_class
    finally:
        h_fwd.remove()
        h_bwd.remove()


def grad_cam_sanity_check(model: torch.nn.Module, random_model: torch.nn.Module, images: torch.Tensor,
                          layer_getter):
    """Adebayo et al. (2018) model-parameter randomization sanity check.
    Computes mean Pearson correlation between Grad-CAM maps of the trained model vs. a random-init model.
    A genuine explanation should have low correlation with a random model's map."""
    corrs = []
    for i in range(len(images)):
        img = images[i:i + 1]
        cam_trained, cls = grad_cam(model, img, layer_getter(model))
        cam_random, _ = grad_cam(random_model, img, layer_getter(random_model), target_class=cls)
        a, b = cam_trained.ravel(), cam_random.ravel()
        if a.std() < 1e-8 or b.std() < 1e-8:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return {
        "n_images": len(images),
        "mean_corr_with_random": round(float(np.mean(corrs)), 4),
        "max_corr_with_random": round(float(np.max(corrs)), 4),
    }


# ---- 4. Slice Audit & Holdout-Fitted Rare-Class Mitigation ----

def slice_audit(probs: np.ndarray, labels: np.ndarray, low_contrast: np.ndarray):
    """Audit performance on the rare group (Shirt) and the second group (low-contrast vs. normal)."""
    preds = probs.argmax(axis=1)
    correct = (preds == labels)
    shirts = (labels == config.RARE_CLASS)
    lc = np.asarray(low_contrast, dtype=bool)
    non_lc = ~lc

    lc_acc = float(correct[lc].mean()) if lc.any() else float("nan")
    non_lc_acc = float(correct[non_lc].mean()) if non_lc.any() else float("nan")
    shirt_recall = float(correct[shirts].mean()) if shirts.any() else float("nan")
    shirt_prec = float((labels[preds == config.RARE_CLASS] == config.RARE_CLASS).mean()) if (preds == config.RARE_CLASS).any() else 0.0

    return {
        "overall_accuracy": round(float(correct.mean()), 4),
        "shirt_recall": round(shirt_recall, 4),
        "shirt_precision": round(shirt_prec, 4),
        "low_contrast_accuracy": round(lc_acc, 4),
        "normal_contrast_accuracy": round(non_lc_acc, 4),
        "low_contrast_gap": round(non_lc_acc - lc_acc, 4),
    }


def fit_rare_class_bias(logits_holdout: torch.Tensor, labels_holdout: np.ndarray,
                        target_recall: float = 0.60, bias_grid=None):
    """Fit a scalar logit bias for the rare class (Shirt) on the HOLDOUT split only.
    Picks the smallest bias that reaches `target_recall` on holdout (or maximizes Shirt recall if none reaches it)."""
    if bias_grid is None:
        bias_grid = np.linspace(0.0, 3.0, 31)
    logits_np = logits_holdout.detach().float().numpy()
    labels_np = np.asarray(labels_holdout)
    shirts = (labels_np == config.RARE_CLASS)

    best_bias = 0.0
    best_recall = -1.0
    for b in bias_grid:
        shifted = logits_np.copy()
        shifted[:, config.RARE_CLASS] += float(b)
        preds = shifted.argmax(axis=1)
        rec = float((preds[shirts] == config.RARE_CLASS).mean())
        if rec >= target_recall:
            return float(b)
        if rec > best_recall:
            best_recall = rec
            best_bias = float(b)
    return best_bias


def apply_rare_class_bias(logits: torch.Tensor, bias: float) -> np.ndarray:
    """Apply the holdout-fitted rare-class logit bias and return softmax probabilities."""
    shifted = logits.detach().float().clone()
    shifted[:, config.RARE_CLASS] += float(bias)
    return F.softmax(shifted, dim=1).numpy()
