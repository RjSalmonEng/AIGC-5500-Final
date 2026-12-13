"""Piece 5: Compression (knowledge distillation, quantization/pruning) and measured hardware cost."""
import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .data import augment_batch
from .models import count_parameters
from .train import warmup_cosine
from .utils import peak_memory_mb, set_seed, time_model


class StudentCNN(nn.Module):
    """Compact from-scratch CNN for knowledge distillation (~55k parameters, < 0.25 MB on disk).
    Uses no pretrained weights, so distillation vs. label-only control is a fair comparison."""

    def __init__(self, width=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, 3, padding=1),
            nn.BatchNorm2d(width * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width * 2, width * 4, 3, padding=1),
            nn.BatchNorm2d(width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(width * 4, config.NUM_CLASSES),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def distillation_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.5):
    """Standard Hinton et al. (2015) knowledge distillation loss.
    When alpha == 0, reduces to standard cross-entropy on hard labels (the label-only control)."""
    hard_loss = F.cross_entropy(student_logits, labels)
    if alpha == 0.0 or teacher_logits is None:
        return hard_loss
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)
    return (1.0 - alpha) * hard_loss + alpha * soft_loss


def train_student(
    student,
    train_images,
    train_labels,
    learning_rate,
    weight_decay,
    epochs,
    seed,
    teacher=None,
    teacher_transform=None,
    temperature=4.0,
    alpha=0.5,
):
    """Train StudentCNN either with distillation (teacher provided, alpha > 0) or on labels alone (control)."""
    set_seed(seed)
    torch.set_num_threads(config.TRAIN_THREADS)
    student.train()
    if teacher is not None:
        teacher.eval()

    dataset = TensorDataset(train_images, train_labels)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True, generator=generator)

    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, total_steps)
    )

    t0 = time.perf_counter()
    history = []
    for epoch in range(epochs):
        total_loss, total_n = 0.0, 0
        for batch_x, batch_y in loader:
            aug_x = augment_batch(batch_x, generator=generator)
            optimizer.zero_grad()
            student_logits = student(aug_x)
            teacher_logits = None
            if teacher is not None and alpha > 0.0:
                with torch.no_grad():
                    t_in = teacher_transform(aug_x) if teacher_transform is not None else aug_x
                    teacher_logits = teacher(t_in)
            loss = distillation_loss(student_logits, teacher_logits, batch_y, temperature, alpha)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item()) * len(batch_y)
            total_n += len(batch_y)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / total_n})
    seconds = time.perf_counter() - t0
    return student, history, seconds


def quantize_dynamic_int8(model):
    """Post-training dynamic INT8 quantization on Linear layers (runs on CPU)."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(
        model_cpu, {nn.Linear}, dtype=torch.qint8
    )


def save_state_dict_size_mb(model, tmp_path="_tmp_state_dict.pt", fp16=False):
    """Measure the real saved state_dict size on disk in MB."""
    state = model.state_dict()
    if fp16:
        state = {
            k: (v.half() if torch.is_floating_point(v) else v)
            for k, v in state.items()
        }
    torch.save(state, tmp_path)
    try:
        size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return float(size_mb)


def measure_candidate_cost(model, input_shape, name, fp16_storage=False, measure_memory=True):
    """Measure parameters, disk size (MB), 1-thread latency (median & p95 ms), and peak memory (MB)."""
    model_eval = copy.deepcopy(model).cpu().eval()
    x = torch.randn(*input_shape)
    timing = time_model(
        model_eval,
        x,
        n_warm=config.TIMING_WARMUP,
        n_rep=config.TIMING_REPEATS,
        threads=config.TIMING_THREADS,
    )
    size_mb = save_state_dict_size_mb(model_eval, fp16=fp16_storage)
    mem_mb = peak_memory_mb(model_eval, input_shape) if measure_memory else float("nan")
    return {
        "candidate": name,
        "parameters": int(count_parameters(model_eval)),
        "size_mb": round(size_mb, 4),
        "median_ms": round(timing["median_ms"], 3),
        "p95_ms": round(timing["p95_ms"], 3),
        "peak_memory_mb": round(mem_mb, 2) if not np.isnan(mem_mb) else None,
        "threads": timing["threads"],
        "batch": timing["batch"],
    }
