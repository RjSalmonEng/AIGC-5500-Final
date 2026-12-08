"""Piece 3: a class-conditional WGAN-GP for 28 by 28 garments, trained on the train split only, and its checks."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .utils import set_seed

LATENT_SIZE = 64
GENERATOR_STEPS = 4000
CRITIC_STEPS = 5
GRADIENT_PENALTY_WEIGHT = 10.0
GENERATOR_LEARNING_RATE = 1e-4
ADAM_BETAS = (0.0, 0.9)
GENERATOR_SEED = 0


class ConditionalGenerator(nn.Module):
    """z (64) concat one-hot label (10) -> Linear -> (128, 7, 7) -> ConvTranspose 128->64 (14x14) -> BN-ReLU
    -> ConvTranspose 64->1 (28x28) -> sigmoid. Output in [0, 1] like the real images."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(LATENT_SIZE + config.NUM_CLASSES, 128 * 7 * 7),
                                     nn.BatchNorm1d(128 * 7 * 7), nn.ReLU(inplace=True))
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1), nn.Sigmoid())

    def forward(self, latent, labels):
        one_hot = F.one_hot(labels, config.NUM_CLASSES).float()
        return self.upsample(self.project(torch.cat([latent, one_hot], dim=1)).view(-1, 128, 7, 7))


class ConditionalCritic(nn.Module):
    """image (1,28,28) plus a label map (label embedding broadcast to 1x28x28, as a second channel)
    -> Conv 2->64 s2 -> LeakyReLU -> Conv 64->128 s2 -> LeakyReLU -> Flatten -> Linear -> 1 score. No BatchNorm."""

    def __init__(self):
        super().__init__()
        self.label_map = nn.Embedding(config.NUM_CLASSES, 28 * 28)
        self.features = nn.Sequential(
            nn.Conv2d(2, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True), nn.Flatten())
        self.score = nn.Linear(128 * 7 * 7, 1)

    def forward(self, images, labels):
        label_channel = self.label_map(labels).view(-1, 1, 28, 28)
        return self.score(self.features(torch.cat([images, label_channel], dim=1))).squeeze(1)


def gradient_penalty(critic, real, fake, labels):
    """Per-example interpolation; ((||grad||_2 - 1)^2).mean(), before multiplying by lambda."""
    epsilon = torch.rand(real.size(0), 1, 1, 1)
    interpolated = (epsilon * real + (1 - epsilon) * fake).requires_grad_(True)
    gradient = torch.autograd.grad(critic(interpolated, labels).sum(), interpolated, create_graph=True)[0]
    return ((gradient.flatten(1).norm(dim=1) - 1) ** 2).mean()


def train_generator(train_images, train_labels, steps=GENERATOR_STEPS, seed=GENERATOR_SEED, log_every=500):
    """WGAN-GP on the train split only (all 10 classes). Returns (generator, history, seconds)."""
    set_seed(seed)
    torch.set_num_threads(config.TRAIN_THREADS)
    generator, critic = ConditionalGenerator(), ConditionalCritic()
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=GENERATOR_LEARNING_RATE, betas=ADAM_BETAS)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=GENERATOR_LEARNING_RATE, betas=ADAM_BETAS)
    batch_generator = torch.Generator().manual_seed(seed)
    num_examples = len(train_labels)
    history, start = [], time.perf_counter()
    for step in range(steps):
        for _ in range(CRITIC_STEPS):
            index = torch.randint(0, num_examples, (config.BATCH_SIZE,), generator=batch_generator)
            real, labels = train_images[index], train_labels[index]
            with torch.no_grad():
                fake = generator(torch.randn(config.BATCH_SIZE, LATENT_SIZE), labels)
            penalty = gradient_penalty(critic, real, fake, labels)
            wasserstein_estimate = critic(real, labels).mean() - critic(fake, labels).mean()
            critic_loss = -wasserstein_estimate + GRADIENT_PENALTY_WEIGHT * penalty
            critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_optimizer.step()
        labels = torch.randint(0, config.NUM_CLASSES, (config.BATCH_SIZE,), generator=batch_generator)
        generator_loss = -critic(generator(torch.randn(config.BATCH_SIZE, LATENT_SIZE), labels), labels).mean()
        generator_optimizer.zero_grad(set_to_none=True)
        generator_loss.backward()
        generator_optimizer.step()
        if (step + 1) % log_every == 0 or step == 0:
            history.append({"step": step + 1, "wasserstein_estimate": float(wasserstein_estimate),
                            "gradient_penalty": float(penalty), "generator_loss": float(generator_loss),
                            "seconds": time.perf_counter() - start})
            print(f"  step {step + 1}: W {float(wasserstein_estimate):.3f} GP {float(penalty):.3f} "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)
    return generator, history, time.perf_counter() - start


@torch.no_grad()
def sample(generator, class_index, count, seed):
    """count images of one class, (count, 1, 28, 28) in [0, 1], from a fixed seed."""
    generator.eval()
    latent = torch.randn(count, LATENT_SIZE, generator=torch.Generator().manual_seed(seed))
    return generator(latent, torch.full((count,), class_index, dtype=torch.long))


def nearest_distances(queries, references, batch_size=256):
    """Pixel L2 distance from each query image to its nearest reference image, and that reference's index."""
    reference_flat = references.flatten(1)
    distances, indices = [], []
    for batch_start in range(0, len(queries), batch_size):
        pairwise = torch.cdist(queries[batch_start:batch_start + batch_size].flatten(1), reference_flat)
        nearest = pairwise.min(dim=1)
        distances.append(nearest.values)
        indices.append(nearest.indices)
    return torch.cat(distances).numpy(), torch.cat(indices).numpy()


def mean_pairwise_distance(images):
    flat = images.flatten(1)
    pairwise = torch.cdist(flat, flat)
    count = len(flat)
    return float(pairwise.sum() / (count * (count - 1)))


def frechet_distance(features_a, features_b):
    """Fréchet distance between two Gaussians fitted to feature sets (rows are examples)."""
    from scipy import linalg
    mean_a, mean_b = features_a.mean(0), features_b.mean(0)
    covariance_a, covariance_b = np.cov(features_a, rowvar=False), np.cov(features_b, rowvar=False)
    covariance_sqrt, _ = linalg.sqrtm(covariance_a @ covariance_b, disp=False)
    covariance_sqrt = covariance_sqrt.real
    return float(((mean_a - mean_b) ** 2).sum() + np.trace(covariance_a + covariance_b - 2 * covariance_sqrt))
