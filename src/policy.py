"""Piece 4: the decision layer. Reward and state features, written and committed before any policy is trained.

Actions for each image: answer with the cheap model (SmallCNN), pay for the expensive model (full-FT ResNet-18),
or defer to a person on the moderation team."""
import numpy as np

from . import config

ACTIONS = ("cheap", "expensive", "defer")
REWARD_CORRECT = 1.0
REWARD_WRONG = -1.0
EXTRA_PENALTY_WRONG_SHIRT = -1.0       # a wrong answer when the true class is Shirt costs -2 in total
COST_EXPENSIVE = 0.15                  # subtracted whenever the expensive model is called, right or wrong
COST_DEFER = 0.50                      # a person looks at it; assumed correct, so deferring always scores 0.5

# How this reward could be gamed (written before training; checked after training in the gaming commit):
# (a) Deferring every input scores 0.5 per input with no work done by the tool. A policy can look good by
#     sending the moderation team everything it is unsure about. Check: defer rate overall, against the
#     always-defer row and the tuned confidence rule.
# (b) With the shirt penalty, the policy can learn to defer every image the cheap model calls T-shirt, Shirt,
#     Pullover or Coat, which "protects" shirt recall by handing the hard classes to people. Check: defer rate
#     per predicted class of the cheap model.
# (c) COST_EXPENSIVE is a guess. A lower value would make "always expensive" the best policy with no judgement
#     at all. Check: the expensive-call rate, and whether the policy beats the tuned confidence rule by more
#     than the spread over its three seeds.
GAMING_CHECKS = ("defer_rate", "defer_rate_per_predicted_class", "expensive_rate", "margin_over_confidence_rule")


def reward(action, cheap_prediction, expensive_prediction, true_label):
    """Reward for one image (scalars) or a batch (numpy arrays of the same length).
    cheap: +1 if right, -1 if wrong, another -1 if wrong on a true Shirt.
    expensive: the same on the expensive model's answer, minus COST_EXPENSIVE.
    defer: COST_DEFER, whatever the label."""
    action = np.asarray(action)
    cheap_prediction, expensive_prediction, true_label = (np.asarray(cheap_prediction),
                                                          np.asarray(expensive_prediction), np.asarray(true_label))

    def answer_reward(prediction):
        correct = prediction == true_label
        wrong_on_shirt = (~correct) & (true_label == config.RARE_CLASS)
        return np.where(correct, REWARD_CORRECT, REWARD_WRONG) + np.where(wrong_on_shirt, EXTRA_PENALTY_WRONG_SHIRT, 0.0)

    action_index = np.vectorize(ACTIONS.index)(action) if action.dtype.kind in "UO" else action
    values = np.select([action_index == 0, action_index == 1, action_index == 2],
                       [answer_reward(cheap_prediction), answer_reward(expensive_prediction) - COST_EXPENSIVE,
                        np.full(np.shape(true_label), COST_DEFER)], default=np.nan)
    if np.isnan(values).any():
        raise ValueError(f"unknown action in {action}")
    return float(values) if values.ndim == 0 else values


def state_features(cheap_probabilities, images, low_contrast_threshold):
    """14 numbers per image: the cheap model's 10 softmax probabilities, its max probability, top-1 minus top-2
    margin, entropy, and the low-contrast flag (0/1). Only the cheap model's outputs are used, because looking
    at the expensive model's output would already pay its cost."""
    from .data import low_contrast_mask
    probabilities = np.asarray(cheap_probabilities, dtype=np.float64)
    top_two = np.sort(probabilities, axis=1)[:, -2:]
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, None))).sum(1)
    low_contrast = np.asarray(low_contrast_mask(images, low_contrast_threshold), dtype=np.float64)
    return np.column_stack([probabilities, top_two[:, 1], top_two[:, 1] - top_two[:, 0], entropy,
                            low_contrast]).astype(np.float32)
