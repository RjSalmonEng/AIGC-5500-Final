"""Entry point for every piece: python run.py <piece>. Each piece writes its tables to results/ and figures to figures/."""
import sys

import numpy as np

from src import config
from src.data import (load_pool, make_splits, split_tensors, low_contrast_threshold, low_contrast_mask,
                      save_groups, SPLIT_NAMES)
from src.utils import save_table


def run_data():
    images, labels = load_pool()
    splits = make_splits(labels)
    tensors = split_tensors(images, labels, splits)
    threshold = low_contrast_threshold(tensors["train"][0])
    save_groups(threshold)
    print(f"pool {len(labels)} images; low-contrast threshold (pixel std, train 20th percentile) = {threshold:.6f}")
    rows = []
    for name in SPLIT_NAMES:
        split_images, split_labels = tensors[name]
        split_labels = split_labels.numpy()
        low_contrast = low_contrast_mask(split_images, threshold)
        shirts = split_labels == config.RARE_CLASS
        row = {"split": name, "total": int(len(split_labels)), "shirts": int(shirts.sum()),
               "low_contrast": int(low_contrast.sum()),
               "low_contrast_share": round(float(low_contrast.mean()), 4),
               "low_contrast_share_among_shirts": round(float(low_contrast[shirts].mean()), 4)}
        for class_index, class_name in enumerate(config.CLASS_NAMES):
            row[f"count_{class_index}_{class_name}"] = int((split_labels == class_index).sum())
        rows.append(row)
        print(f"{name:8s} total {row['total']:5d}  shirts {row['shirts']:4d}  low-contrast {row['low_contrast']:4d} "
              f"({row['low_contrast_share']:.3f}), among shirts {row['low_contrast_share_among_shirts']:.3f}")
    save_table(rows, "split_summary", folder=config.RESULTS_DIR)
    return rows


def load_project_tensors():
    from src.data import load_splits, load_low_contrast_threshold
    images, labels = load_pool()
    return split_tensors(images, labels, load_splits()), load_low_contrast_threshold()


def merge_rows(name, new_rows, key="model"):
    """Replace the rows of the models in new_rows inside results/<name>.json and save, so each model's
    run can be committed on its own without rerunning the others."""
    import json
    import os
    from src.utils import save_table
    path = os.path.join(config.RESULTS_DIR, f"{name}.json")
    existing = json.load(open(path)) if os.path.exists(path) else []
    replaced = {row[key] for row in new_rows}
    rows = [row for row in existing if row[key] not in replaced] + new_rows
    save_table(rows, name, folder=config.RESULTS_DIR)
    return rows


FOUNDATION_MODELS = {
    "softmax_regression": lambda: __import__("src.models", fromlist=["x"]).SoftmaxRegression(),
    "small_cnn": lambda: __import__("src.models", fromlist=["x"]).SmallCNN(use_batchnorm=True),
    "small_cnn_no_bn": lambda: __import__("src.models", fromlist=["x"]).SmallCNN(use_batchnorm=False),
}


def run_foundation_model(model_name):
    """Tune on seed 0 (4 learning rates x 2 weight decays, validation macro-F1), then train the winner on seeds 0, 1, 2."""
    import os
    import torch
    from src.models import count_parameters
    from src.train import train_classifier, evaluate_classifier, summary_row
    tensors, threshold = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    tuning_rows = []
    for learning_rate in config.LEARNING_RATE_GRIDS[model_name]:
        for weight_decay in config.WEIGHT_DECAY_GRID:
            model, _, seconds = train_classifier(FOUNDATION_MODELS[model_name](), train_images, train_labels,
                                                 learning_rate, weight_decay, config.SCRATCH_EPOCHS, seed=0)
            metrics = evaluate_classifier(model, val_images, val_labels.numpy(), threshold)
            tuning_rows.append({"model": model_name, "learning_rate": learning_rate, "weight_decay": weight_decay,
                                "seed": 0, **summary_row(metrics), "train_seconds": round(seconds, 1)})
            print(f"tune {model_name} lr {learning_rate} wd {weight_decay}: macro-F1 {metrics['macro_f1']:.4f} "
                  f"acc {metrics['accuracy']:.4f} shirt recall {metrics['rare_recall']:.4f} ({seconds:.0f} s)", flush=True)
    best = max(tuning_rows, key=lambda row: row["macro_f1"])
    print(f"chosen for {model_name}: lr {best['learning_rate']} wd {best['weight_decay']}", flush=True)
    merge_rows("foundations_tuning", tuning_rows)
    seed_rows = []
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    for seed in config.SEEDS:
        model = FOUNDATION_MODELS[model_name]()
        model, history, seconds = train_classifier(model, train_images, train_labels, best["learning_rate"],
                                                   best["weight_decay"], config.SCRATCH_EPOCHS, seed=seed)
        metrics = evaluate_classifier(model, val_images, val_labels.numpy(), threshold)
        torch.save(model.state_dict(), os.path.join(config.MODELS_DIR, f"{model_name}_seed{seed}.pt"))
        seed_rows.append({"model": model_name, "seed": seed, "learning_rate": best["learning_rate"],
                          "weight_decay": best["weight_decay"], **summary_row(metrics),
                          "train_seconds": round(seconds, 1), "parameters": count_parameters(model),
                          "final_train_loss": round(history[-1]["train_loss"], 4)})
        print(f"seed {seed} {model_name}: acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f} "
              f"shirt recall {metrics['rare_recall']:.4f} low-contrast {metrics['low_contrast_accuracy']:.4f} "
              f"other {metrics['other_accuracy']:.4f} ({seconds:.0f} s)", flush=True)
    merge_rows("foundations", seed_rows)
    return seed_rows


def plot_foundations():
    import json
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.load(open(os.path.join(config.RESULTS_DIR, "foundations.json")))
    order = [name for name in FOUNDATION_MODELS if any(r["model"] == name for r in rows)]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, title in zip(axes, ["accuracy", "rare_recall"], ["Validation accuracy", "Shirt recall (validation)"]):
        for position, name in enumerate(order):
            values = [r[metric] for r in rows if r["model"] == name]
            axis.bar(position, sum(values) / len(values), color="lightgray", edgecolor="black")
            axis.scatter([position] * len(values), values, color="black", zorder=3, s=18)
        axis.set_xticks(range(len(order)), order, rotation=15)
        axis.set_title(title)
        axis.set_ylim(0, 1)
    figure.tight_layout()
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    figure.savefig(os.path.join(config.FIGURES_DIR, "foundations_per_seed.png"), dpi=150)


PIECES = {"data": run_data,
          "baseline": lambda: run_foundation_model("softmax_regression"),
          "cnn": lambda: run_foundation_model("small_cnn"),
          "ablation": lambda: (run_foundation_model("small_cnn_no_bn"), plot_foundations()),
          "plot_foundations": plot_foundations}

if __name__ == "__main__":
    piece = sys.argv[1] if len(sys.argv) > 1 else "data"
    PIECES[piece]()
