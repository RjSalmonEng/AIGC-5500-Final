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


# ---- Training the policy and the rules it is compared with ----

POLICY_HIDDEN = 32
POLICY_UPDATES = 3000
POLICY_BATCH = 64
POLICY_LEARNING_RATE = 3e-3
ENTROPY_BONUS = 0.01
BASELINE_MOMENTUM = 0.9
CONFIDENCE_HIGH_GRID = (0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
CONFIDENCE_LOW_GRID = (0.0, 0.2, 0.4, 0.6)


def reward_table(cheap_prediction, expensive_prediction, true_label):
    """(N, 3) rewards of the three actions for every image, in the order of ACTIONS."""
    count = len(true_label)
    return np.column_stack([reward(np.full(count, index), cheap_prediction, expensive_prediction, true_label)
                            for index in range(len(ACTIONS))])


def make_policy_network():
    import torch.nn as nn
    return nn.Sequential(nn.Linear(14, POLICY_HIDDEN), nn.ReLU(), nn.Linear(POLICY_HIDDEN, len(ACTIONS)))


def train_policy(features, rewards, seed):
    """REINFORCE as a one-step contextual bandit: sample an action, observe its reward, loss =
    -(reward - baseline) * log pi(action | state) - entropy bonus, baseline a running mean of rewards.
    features (N, 14) and rewards (N, 3) are from holdout. Returns (network, feature mean, feature std, history)."""
    import torch
    from .utils import set_seed
    set_seed(seed)
    torch.set_num_threads(config.TRAIN_THREADS)
    feature_mean, feature_std = features.mean(0), features.std(0) + 1e-6
    inputs = torch.tensor((features - feature_mean) / feature_std, dtype=torch.float32)
    reward_tensor = torch.tensor(rewards, dtype=torch.float32)
    network = make_policy_network()
    optimizer = torch.optim.Adam(network.parameters(), lr=POLICY_LEARNING_RATE)
    batch_generator = torch.Generator().manual_seed(seed)
    baseline, history = 0.0, []
    for update in range(POLICY_UPDATES):
        index = torch.randint(0, len(inputs), (POLICY_BATCH,), generator=batch_generator)
        distribution = torch.distributions.Categorical(logits=network(inputs[index]))
        actions = distribution.sample()
        batch_rewards = reward_tensor[index, actions]
        advantage = batch_rewards - baseline
        loss = -(advantage * distribution.log_prob(actions)).mean() - ENTROPY_BONUS * distribution.entropy().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        baseline = BASELINE_MOMENTUM * baseline + (1 - BASELINE_MOMENTUM) * float(batch_rewards.mean())
        if (update + 1) % 500 == 0:
            history.append({"update": update + 1, "baseline": round(baseline, 4),
                            "entropy": round(float(distribution.entropy().mean()), 4)})
    return network, feature_mean, feature_std, history


def policy_actions(network, feature_mean, feature_std, features):
    """The most probable action for every image (index into ACTIONS)."""
    import torch
    with torch.no_grad():
        logits = network(torch.tensor((features - feature_mean) / feature_std, dtype=torch.float32))
    return logits.argmax(1).numpy()


def confidence_rule_actions(max_probability, high, low):
    """cheap if the cheap model's top probability is above high, defer if below low, otherwise expensive."""
    return np.where(max_probability > high, 0, np.where(max_probability < low, 2, 1))


def tune_confidence_rule(max_probability, rewards):
    """Thresholds with the highest mean reward on the split given (holdout), over the grid with high > low."""
    best = None
    for high in CONFIDENCE_HIGH_GRID:
        for low in CONFIDENCE_LOW_GRID:
            if high <= low:
                continue
            actions = confidence_rule_actions(max_probability, high, low)
            value = float(rewards[np.arange(len(actions)), actions].mean())
            if best is None or value > best[0]:
                best = (value, high, low)
    return {"holdout_mean_reward": round(best[0], 4), "high": best[1], "low": best[2]}


def oracle_actions(rewards):
    """The best action per image given the true label: an upper bound, not a candidate."""
    return rewards.argmax(1)


def summarize_actions(actions, rewards, cheap_prediction, expensive_prediction, true_label, cheap_ms, expensive_ms):
    """Mean reward, accuracy of answered images, shirt recall (a deferred shirt counts as correct, because a person
    tags it), expensive-call rate, defer rate, and expected time per input (cheap always runs)."""
    actions = np.asarray(actions)
    answer = np.where(actions == 1, expensive_prediction, cheap_prediction)
    answered = actions != 2
    correct = answer == true_label
    shirts = true_label == config.RARE_CLASS
    return {"mean_reward": round(float(rewards[np.arange(len(actions)), actions].mean()), 4),
            "answered_accuracy": round(float(correct[answered].mean()), 4) if answered.any() else None,
            "shirt_recall_deferred_correct": round(float((correct | ~answered)[shirts].mean()), 4),
            "cheap_rate": round(float((actions == 0).mean()), 4),
            "expensive_rate": round(float((actions == 1).mean()), 4),
            "defer_rate": round(float((actions == 2).mean()), 4),
            "expected_ms_per_input": round(cheap_ms + float((actions == 1).mean()) * expensive_ms, 4)}
