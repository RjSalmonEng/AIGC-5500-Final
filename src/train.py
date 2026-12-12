"""One training loop and one evaluation for every classifier, so optimizer, schedule, budget and augmentation are shared."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import config
from .data import augment_batch, low_contrast_mask
from .utils import set_seed


def assert_no_generated(split_name, generated_flags):
    """Generated examples may only ever be in train. Called for every evaluated split."""
    if generated_flags is not None and np.asarray(generated_flags).any():
        raise AssertionError(f"split '{split_name}' contains {int(np.sum(generated_flags))} generated examples")


def warmup_cosine(step, total_steps, warmup_fraction=config.WARMUP_FRACTION):
    """Learning-rate multiplier: linear warm-up over the first 5% of steps, then cosine to zero."""
    warmup_steps = max(1, int(round(warmup_fraction * total_steps)))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_classifier(model, train_images, train_labels, learning_rate, weight_decay, epochs, seed,
                     input_transform=None, param_groups=None, distill_teacher_logits=None, distill_loss=None,
                     sample_weights=None, train_mode_fn=None, verbose=False, augment=True):
    """Train in place with AdamW, batch 64, 5% warm-up then cosine, crop-and-flip augmentation.
    param_groups: optional list of {"params", "lr"} (layer-wise rates); their lr are scaled by the schedule.
    distill_teacher_logits / distill_loss: for the distillation student of piece 5.
    train_mode_fn: optional function(model) that sets train/eval per submodule (head-only keeps BN in eval).
    augment=False switches off crop-and-flip (the two distillation students, so they see identical inputs).
    Returns (model, history list of per-epoch dicts, wall-clock seconds)."""
    set_seed(seed)
    torch.set_num_threads(config.TRAIN_THREADS)
    batch_generator = torch.Generator().manual_seed(seed)
    if param_groups is None:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": learning_rate}]
    for group in param_groups:
        group["base_lr"] = group["lr"]
    optimizer = torch.optim.AdamW(param_groups, lr=learning_rate, betas=(0.9, 0.999), weight_decay=weight_decay)
    num_examples = len(train_labels)
    steps_per_epoch = math.ceil(num_examples / config.BATCH_SIZE)
    total_steps = steps_per_epoch * epochs
    history, step = [], 0
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        if train_mode_fn is not None:
            train_mode_fn(model)
        order = torch.randperm(num_examples, generator=batch_generator)
        epoch_loss, epoch_correct = 0.0, 0
        for batch_start in range(0, num_examples, config.BATCH_SIZE):
            batch_index = order[batch_start:batch_start + config.BATCH_SIZE]
            batch_images = (augment_batch(train_images[batch_index], generator=batch_generator) if augment
                            else train_images[batch_index])
            batch_labels = train_labels[batch_index]
            model_input = input_transform(batch_images) if input_transform else batch_images
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * warmup_cosine(step, total_steps)
            logits = model(model_input)
            if distill_teacher_logits is not None:
                loss = distill_loss(logits, distill_teacher_logits[batch_index], batch_labels)
            elif sample_weights is not None:
                loss = (F.cross_entropy(logits, batch_labels, reduction="none") * sample_weights[batch_index]).mean()
            else:
                loss = F.cross_entropy(logits, batch_labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            epoch_loss += loss.item() * len(batch_index)
            epoch_correct += (logits.argmax(1) == batch_labels).sum().item()
        history.append({"epoch": epoch + 1, "train_loss": epoch_loss / num_examples,
                        "train_accuracy": epoch_correct / num_examples,
                        "seconds": time.perf_counter() - start})
        if verbose:
            print(f"  epoch {epoch + 1:2d} loss {history[-1]['train_loss']:.4f} acc {history[-1]['train_accuracy']:.4f}")
    return model, history, time.perf_counter() - start


@torch.no_grad()
def predict_logits(model, images, input_transform=None, batch_size=512):
    model.eval()
    outputs = []
    for batch_start in range(0, len(images), batch_size):
        batch = images[batch_start:batch_start + batch_size]
        outputs.append(model(input_transform(batch) if input_transform else batch))
    return torch.cat(outputs)


def metrics_from_probabilities(probabilities, labels, low_contrast):
    labels = np.asarray(labels)
    predictions = probabilities.argmax(1)
    correct = predictions == labels
    rare = labels == config.RARE_CLASS
    predicted_rare = predictions == config.RARE_CLASS
    per_class_recall = [float(correct[labels == c].mean()) for c in range(config.NUM_CLASSES)]
    return {
        "accuracy": float(correct.mean()),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "rare_recall": float(correct[rare].mean()),
        "rare_precision": float((labels[predicted_rare] == config.RARE_CLASS).mean()) if predicted_rare.any() else 0.0,
        "low_contrast_accuracy": float(correct[low_contrast].mean()),
        "other_accuracy": float(correct[~low_contrast].mean()),
        "per_class_recall": per_class_recall,
        "probabilities": probabilities,
        "predictions": predictions,
    }


def evaluate_classifier(model, images, labels, low_contrast_threshold, input_transform=None, batch_size=512,
                        split_name="val", generated_flags=None):
    """accuracy, macro_f1, rare_recall, rare_precision, low_contrast_accuracy, other_accuracy,
    per_class_recall (list of 10), probabilities (N x 10 softmax), predictions (N,)."""
    assert_no_generated(split_name, generated_flags)
    logits = predict_logits(model, images, input_transform, batch_size)
    probabilities = torch.softmax(logits, dim=1).numpy()
    return metrics_from_probabilities(probabilities, labels, low_contrast_mask(images, low_contrast_threshold))


SUMMARY_KEYS = ("accuracy", "macro_f1", "rare_recall", "rare_precision", "low_contrast_accuracy", "other_accuracy")


def summary_row(metrics):
    return {key: round(metrics[key], 4) for key in SUMMARY_KEYS}
