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


# ---- Piece 3: the generator ----

class _LinearCritic(torch.nn.Module):
    """score = w . x with ||w|| fixed, so the gradient norm is ||w|| everywhere."""

    def __init__(self, norm):
        super().__init__()
        weight = torch.randn(28 * 28)
        self.weight = torch.nn.Parameter(weight / weight.norm() * norm)

    def forward(self, images, labels):
        return images.flatten(1) @ self.weight


@pytest.mark.parametrize("norm, expected", [(1.0, 0.0), (3.0, 4.0)])
def test_gradient_penalty_with_linear_critic(norm, expected):
    from src.generate import gradient_penalty
    torch.manual_seed(0)
    real, fake = torch.rand(8, 1, 28, 28), torch.rand(8, 1, 28, 28)
    penalty = gradient_penalty(_LinearCritic(norm), real, fake, torch.zeros(8, dtype=torch.long))
    assert penalty.item() == pytest.approx(expected, abs=1e-4)


def test_generator_output_shape_and_range():
    from src.generate import ConditionalGenerator, sample
    images = sample(ConditionalGenerator(), class_index=6, count=4, seed=0)
    assert images.shape == (4, 1, 28, 28) and images.min() >= 0 and images.max() <= 1


# ---- Piece 3: the downstream training sets ----

def test_repeat_condition_samples_only_real_shirts_up_to_420():
    import run
    torch.manual_seed(0)
    labels = torch.tensor([0] * 420 + [6] * 150)
    images = torch.rand(len(labels), 1, 28, 28)
    new_images, new_labels, is_generated = run.downstream_train_set("repeat", images, labels, seed=0)
    assert int((new_labels == 6).sum()) == 420 and len(new_labels) == len(labels) + 270
    assert not is_generated.any()
    shirt_images = images[labels == 6].flatten(1)
    extra = new_images[len(labels):].flatten(1)
    assert all((shirt_images == row).all(1).any() for row in extra)    # every extra image is one of the real shirts
    assert torch.equal(run.downstream_train_set("repeat", images, labels, seed=0)[0], new_images)


def test_none_condition_is_the_train_split_unchanged():
    import run
    labels = torch.tensor([0, 6, 6])
    images = torch.rand(3, 1, 28, 28)
    new_images, new_labels, is_generated = run.downstream_train_set("none", images, labels, seed=0)
    assert torch.equal(new_images, images) and torch.equal(new_labels, labels) and not is_generated.any()


# ---- Piece 4: the reward, written before the policy ----

@pytest.mark.parametrize("action, cheap, expensive, label, expected", [
    ("cheap", 2, 0, 2, 1.0), ("cheap", 0, 2, 2, -1.0),             # cheap right / wrong, not a shirt
    ("expensive", 0, 2, 2, 0.85), ("expensive", 2, 0, 2, -1.15),   # expensive right / wrong, minus 0.15
    ("defer", 0, 0, 2, 0.5), ("defer", 0, 0, 6, 0.5),              # defer is 0.5 whatever the label
    ("cheap", 6, 0, 6, 1.0), ("cheap", 0, 6, 6, -2.0),             # a wrong answer on a true Shirt costs -2
    ("expensive", 0, 6, 6, 0.85), ("expensive", 6, 0, 6, -2.15),
    ("cheap", 6, 6, 0, -1.0),                                      # calling a T-shirt a Shirt is an ordinary error
])
def test_reward_table(action, cheap, expensive, label, expected):
    from src.policy import reward
    assert reward(action, cheap, expensive, label) == pytest.approx(expected)


def test_reward_batch_matches_single_calls_and_rejects_unknown_actions():
    from src.policy import reward
    actions, cheap, expensive, labels = ["cheap", "expensive", "defer"], [6, 6, 0], [0, 6, 0], [6, 6, 6]
    assert np.allclose(reward(actions, cheap, expensive, labels),
                       [reward(a, c, e, l) for a, c, e, l in zip(actions, cheap, expensive, labels)])
    with pytest.raises(ValueError):
        reward("guess", 0, 0, 0)


def test_state_features_shape_and_values():
    from src.policy import state_features
    probabilities = np.array([[0.7, 0.2] + [0.0125] * 8, [0.1] * 10])
    images = torch.zeros(2, 1, 28, 28)
    images[0, 0, 10:18, 10:18] = 1.0                                   # high pixel spread; image 1 is blank
    features = state_features(probabilities, images, low_contrast_threshold=0.2)
    assert features.shape == (2, 14)
    assert features[0, 10] == pytest.approx(0.7) and features[0, 11] == pytest.approx(0.5)
    assert features[1, 12] == pytest.approx(np.log(10), abs=1e-5)
    assert features[0, 13] == 0 and features[1, 13] == 1


def test_confidence_rule_oracle_and_summary_on_a_hand_made_case():
    from src.policy import confidence_rule_actions, oracle_actions, reward_table, summarize_actions
    assert list(confidence_rule_actions(np.array([0.95, 0.7, 0.3]), high=0.8, low=0.5)) == [0, 1, 2]
    cheap, expensive, labels = np.array([0, 1, 2]), np.array([0, 6, 6]), np.array([0, 6, 2])
    rewards = reward_table(cheap, expensive, labels)
    assert list(oracle_actions(rewards)) == [0, 1, 0]               # cheap right, expensive right, cheap right
    summary = summarize_actions(np.array([0, 2, 1]), rewards, cheap, expensive, labels, cheap_ms=1.0, expensive_ms=10.0)
    assert summary["shirt_recall_deferred_correct"] == 1.0          # the deferred shirt counts as tagged by a person
    assert summary["answered_accuracy"] == 0.5 and summary["defer_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert summary["expected_ms_per_input"] == pytest.approx(1.0 + 10.0 / 3, abs=1e-3)


# ---- Piece 5: distillation ----

def test_distillation_loss_matches_hand_calculation():
    from src.compress import distillation_loss
    student = torch.tensor([[2.0, 0.0, -1.0], [0.5, 0.5, 0.0]])
    teacher = torch.tensor([[1.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    labels = torch.tensor([0, 1])
    teacher_p = torch.softmax(teacher, 1)
    kl_by_hand = (teacher_p * (teacher_p.log() - torch.log_softmax(student, 1))).sum(1).mean()
    assert distillation_loss(student, teacher, labels, temperature=1.0, alpha=1.0).item() == pytest.approx(kl_by_hand.item(), abs=1e-6)
    cross_entropy = torch.nn.functional.cross_entropy(student, labels)
    assert distillation_loss(student, teacher, labels, temperature=4.0, alpha=0.0).item() == pytest.approx(cross_entropy.item(), abs=1e-6)
    teacher_p4, student_log_p4 = torch.softmax(teacher / 4, 1), torch.log_softmax(student / 4, 1)
    mixed = 0.7 * 16 * (teacher_p4 * (teacher_p4.log() - student_log_p4)).sum(1).mean() + 0.3 * cross_entropy
    assert distillation_loss(student, teacher, labels).item() == pytest.approx(mixed.item(), abs=1e-6)


def test_student_is_about_a_quarter_of_small_cnn():
    from src.models import StudentCNN, SmallCNN, count_parameters
    assert count_parameters(StudentCNN()) == 117626 and count_parameters(SmallCNN()) == 468202


def test_quantized_models_contain_quantized_modules():
    from src.compress import quantize, quantized_module_types, QUANTIZATION_SETTINGS
    from src.models import StudentCNN
    torch.manual_seed(0)
    model, calibration = StudentCNN().eval(), torch.rand(64, 1, 28, 28)
    for setting in QUANTIZATION_SETTINGS:
        quantized = quantize(model, setting, calibration)
        assert any("torch.ao.nn.quantized" in name for name in quantized_module_types(quantized)), setting
        assert quantized(calibration[:2]).shape == (2, 10)


# ---- Piece 6: trust ----

def test_temperature_scaling_keeps_predictions_and_fits_a_known_temperature():
    from src.trust import fit_temperature, probabilities
    torch.manual_seed(0)
    true_logits = torch.randn(4000, 10) * 2
    labels = torch.distributions.Categorical(logits=true_logits).sample()
    temperature = fit_temperature(true_logits * 3, labels)            # over-confident by a factor of 3
    assert temperature == pytest.approx(3.0, rel=0.1)
    assert (probabilities(true_logits * 3, temperature).argmax(1) == (true_logits * 3).argmax(1).numpy()).all()


def test_corruptions_keep_shape_and_range_and_are_seeded():
    from src.trust import corrupted_sets
    images = torch.rand(5, 1, 28, 28)
    sets, again = corrupted_sets(images, seed=0), corrupted_sets(images, seed=0)
    assert len(sets) == 10
    for key, corrupted in sets.items():
        assert corrupted.shape == images.shape and corrupted.min() >= 0 and corrupted.max() <= 1
        assert torch.equal(corrupted, again[key])


def test_shirt_bias_is_the_smallest_reaching_the_target():
    from src.trust import choose_shirt_bias
    logits = torch.zeros(4, 10)
    logits[:, 0] = torch.tensor([1.0, 1.0, 1.0, 3.0])                  # three shirts and one T-shirt, all called T-shirt
    labels = np.array([6, 6, 6, 0])
    assert choose_shirt_bias(logits, labels, temperature=1.0) == pytest.approx(1.05)
