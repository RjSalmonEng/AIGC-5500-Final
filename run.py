"""Entry point for every piece: python run.py <piece>. Each piece writes its tables to results/ and figures to figures/."""
import sys

import numpy as np
import torch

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


ADAPT_VARIANTS = ("resnet18_head_only", "resnet18_lora", "resnet18_full_finetune", "resnet18_random_init")


def build_adaptation_variant(variant, learning_rate):
    """Returns (model, param_groups or None, train_mode_fn or None) for one piece-2 variant."""
    from src.models import resnet18_for_fashion, apply_lora, layerwise_param_groups
    if variant == "resnet18_head_only":
        model = resnet18_for_fashion(pretrained=True)
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True

        def keep_backbone_in_eval(network):
            for name, module in network.named_children():
                if name != "fc":
                    module.eval()
        return model, None, keep_backbone_in_eval
    if variant == "resnet18_lora":
        return apply_lora(resnet18_for_fashion(pretrained=True), rank=8, alpha=16), None, None
    if variant == "resnet18_full_finetune":
        model = resnet18_for_fashion(pretrained=True)
        return model, layerwise_param_groups(model, head_lr=learning_rate), None
    if variant == "resnet18_random_init":
        return resnet18_for_fashion(pretrained=False), None, None
    raise ValueError(variant)


def run_adaptation_variant(variant, learning_rates=None, weight_decays=None, epochs=None, reuse_tuning=False):
    """Same protocol as piece 1: tune on seed 0 (validation macro-F1), then seeds 0, 1, 2 at the winner.
    reuse_tuning=True reads the grid already saved in results/adaptation_tuning.json and trains the seeds only."""
    import os
    import torch
    from src.data import to_resnet_input
    from src.models import count_parameters
    from src.train import train_classifier, evaluate_classifier, summary_row
    tensors, threshold = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    learning_rates = learning_rates or config.LEARNING_RATE_GRIDS[variant]
    weight_decays = weight_decays or config.WEIGHT_DECAY_GRID
    epochs = epochs or config.ADAPT_EPOCHS

    def train_one(learning_rate, weight_decay, seed):
        torch.manual_seed(seed)      # the new head and LoRA paths are initialised from the run's seed
        model, param_groups, train_mode_fn = build_adaptation_variant(variant, learning_rate)
        model, history, seconds = train_classifier(model, train_images, train_labels, learning_rate, weight_decay,
                                                   epochs, seed, input_transform=to_resnet_input,
                                                   param_groups=param_groups, train_mode_fn=train_mode_fn)
        metrics = evaluate_classifier(model, val_images, val_labels.numpy(), threshold, input_transform=to_resnet_input)
        return model, history, seconds, metrics

    tuning_rows = []
    if reuse_tuning:
        import json
        saved = json.load(open(os.path.join(config.RESULTS_DIR, "adaptation_tuning.json")))
        tuning_rows = [row for row in saved if row["model"] == variant]
        assert len(tuning_rows) == len(learning_rates) * len(weight_decays), "the saved grid is incomplete"
    for learning_rate in ([] if reuse_tuning else learning_rates):
        for weight_decay in weight_decays:
            _, _, seconds, metrics = train_one(learning_rate, weight_decay, seed=0)
            tuning_rows.append({"model": variant, "learning_rate": learning_rate, "weight_decay": weight_decay,
                                "seed": 0, "epochs": epochs, **summary_row(metrics), "train_seconds": round(seconds, 1)})
            print(f"tune {variant} lr {learning_rate} wd {weight_decay}: macro-F1 {metrics['macro_f1']:.4f} "
                  f"acc {metrics['accuracy']:.4f} shirt recall {metrics['rare_recall']:.4f} ({seconds:.0f} s)", flush=True)
    if not reuse_tuning:
        merge_rows("adaptation_tuning", tuning_rows)
    best = max(tuning_rows, key=lambda row: row["macro_f1"])
    print(f"chosen for {variant}: lr {best['learning_rate']} wd {best['weight_decay']}", flush=True)
    seed_rows = []
    for seed in config.SEEDS:
        model, history, seconds, metrics = train_one(best["learning_rate"], best["weight_decay"], seed)
        torch.save(model.state_dict(), os.path.join(config.MODELS_DIR, f"{variant}_seed{seed}.pt"))
        seed_rows.append({"model": variant, "seed": seed, "learning_rate": best["learning_rate"],
                          "weight_decay": best["weight_decay"], "epochs": epochs, **summary_row(metrics),
                          "trainable_parameters": count_parameters(model, trainable_only=True),
                          "total_parameters": count_parameters(model), "train_seconds": round(seconds, 1),
                          "seconds_per_epoch": round(seconds / epochs, 1)})
        print(f"seed {seed} {variant}: acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f} "
              f"shirt recall {metrics['rare_recall']:.4f} low-contrast {metrics['low_contrast_accuracy']:.4f} "
              f"trainable {seed_rows[-1]['trainable_parameters']} ({seconds:.0f} s)", flush=True)
    merge_rows("adaptation", seed_rows)
    return seed_rows


def plot_adaptation():
    import json
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = json.load(open(os.path.join(config.RESULTS_DIR, "adaptation.json")))
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for variant, marker in zip(ADAPT_VARIANTS, ["o", "s", "^", "x"]):
        chosen = [r for r in rows if r["model"] == variant]
        if chosen:
            axis.scatter([r["train_seconds"] for r in chosen], [r["accuracy"] for r in chosen], marker=marker,
                         color="black", label=variant.replace("resnet18_", ""))
    axis.set_xlabel("training seconds (8 epochs, CPU, 8 threads)")
    axis.set_ylabel("validation accuracy")
    axis.legend()
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "adaptation_accuracy_vs_cost.png"), dpi=150)


GENERATED_SHIRT_COUNT = 270            # 150 real + 270 generated = 420, the count of every other class
GENERATED_SAMPLE_SEED = 1              # the generator itself is trained with seed 0


def load_classifier(name, seed):
    """A saved classifier from pieces 1 and 2, in eval mode, with the input transform it expects."""
    import os
    import torch
    from src.data import to_resnet_input
    from src.models import SmallCNN, resnet18_for_fashion
    if name.startswith("resnet18"):
        model, transform = resnet18_for_fashion(pretrained=False), to_resnet_input
        if name == "resnet18_lora":
            raise ValueError("load the LoRA variant through apply_lora")
    else:
        model, transform = FOUNDATION_MODELS[name](), None
    model.load_state_dict(torch.load(os.path.join(config.MODELS_DIR, f"{name}_seed{seed}.pt")))
    return model.eval(), transform


def penultimate_features(small_cnn, images):
    """The 128 activations before SmallCNN's last linear layer (dropout is off in eval mode)."""
    import torch
    with torch.no_grad():
        small_cnn.eval()
        return small_cnn.classifier[:-1](small_cnn.features(images)).numpy()


def run_generator():
    """Train the conditional WGAN-GP on the train split, draw 270 shirts, and check that they are recognisable
    (full-FT ResNet-18, seed 0) and how far their features are from real validation shirts (SmallCNN, seed 0)."""
    import json
    import os
    import torch
    from src.generate import train_generator, sample, frechet_distance
    from src.train import predict_logits
    tensors, _ = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    generator, history, seconds = train_generator(train_images, train_labels)
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    torch.save(generator.state_dict(), os.path.join(config.MODELS_DIR, "generator.pt"))
    save_table(history, "generator_training", folder=config.RESULTS_DIR)
    generated_shirts = sample(generator, config.RARE_CLASS, GENERATED_SHIRT_COUNT, seed=GENERATED_SAMPLE_SEED)
    torch.save({"images": generated_shirts, "labels": torch.full((GENERATED_SHIRT_COUNT,), config.RARE_CLASS),
                "is_generated": torch.ones(GENERATED_SHIRT_COUNT, dtype=torch.bool)},
               os.path.join(config.MODELS_DIR, "generated_shirts.pt"))

    judge, judge_transform = load_classifier("resnet18_full_finetune", seed=0)
    judged = predict_logits(judge, generated_shirts, judge_transform).argmax(1).numpy()
    adaptation = json.load(open(os.path.join(config.RESULTS_DIR, "adaptation.json")))
    judge_val_recall = next(r["rare_recall"] for r in adaptation
                            if r["model"] == "resnet18_full_finetune" and r["seed"] == 0)
    rows = [{"check": "recognised_as_shirt", "value": round(float((judged == config.RARE_CLASS).mean()), 4),
             "reference": judge_val_recall,
             "note": f"{int((judged == config.RARE_CLASS).sum())} of {GENERATED_SHIRT_COUNT} generated shirts labelled "
                     f"Shirt by full-FT ResNet-18 seed 0; reference is its recall on the 200 real val shirts"}]
    for class_index, class_name in enumerate(config.CLASS_NAMES):
        if class_index != config.RARE_CLASS and (judged == class_index).any():
            rows.append({"check": f"generated_shirt_labelled_{class_name}",
                         "value": round(float((judged == class_index).mean()), 4), "reference": None,
                         "note": f"{int((judged == class_index).sum())} of {GENERATED_SHIRT_COUNT}"})
    from src.generate import ConditionalGenerator
    torch.manual_seed(0)
    untrained_shirts = sample(ConditionalGenerator(), config.RARE_CLASS, GENERATED_SHIRT_COUNT, seed=GENERATED_SAMPLE_SEED)
    untrained_hits = (predict_logits(judge, untrained_shirts, judge_transform).argmax(1) == config.RARE_CLASS).numpy()
    rows.append({"check": "untrained_generator_labelled_shirt", "value": round(float(untrained_hits.mean()), 4),
                 "reference": None, "note": "floor for the check above: an untrained generator's blobs, same judge; "
                 "a high value means the judge calls shapeless tops Shirt"})
    per_class_hits = []
    for class_index in range(config.NUM_CLASSES):
        class_samples = sample(generator, class_index, 100, seed=100 + class_index)
        per_class_hits.append(float((predict_logits(judge, class_samples, judge_transform).argmax(1) == class_index)
                                    .float().mean()))
    rows.append({"check": "recognised_mean_over_10_classes", "value": round(float(np.mean(per_class_hits)), 4),
                 "reference": None, "note": "100 samples per class; per class " +
                 ", ".join(f"{name} {hit:.2f}" for name, hit in zip(config.CLASS_NAMES, per_class_hits))})

    feature_model, _ = load_classifier("small_cnn", seed=0)
    val_shirts = val_images[val_labels == config.RARE_CLASS]
    train_shirts = train_images[train_labels == config.RARE_CLASS]
    val_features = penultimate_features(feature_model, val_shirts)
    rows.append({"check": "frechet_generated_vs_val_shirts",
                 "value": round(frechet_distance(penultimate_features(feature_model, generated_shirts), val_features), 3),
                 "reference": round(frechet_distance(penultimate_features(feature_model, train_shirts), val_features), 3),
                 "note": "SmallCNN seed 0 penultimate features (128); reference is 150 real train shirts vs 200 val shirts"})
    rows.append({"check": "generator_training_seconds", "value": round(seconds, 1), "reference": None,
                 "note": f"{len(history) and history[-1]['step']} generator steps, 5 critic steps each, 8 threads"})
    save_table(rows, "generator_checks", folder=config.RESULTS_DIR)
    for row in rows:
        print(f"{row['check']}: {row['value']} (reference {row['reference']}) {row['note']}", flush=True)
    plot_generated_samples(generator)
    return rows


def plot_generated_samples(generator):
    """6 generated images per class, one column per class; the Shirt column is named as the rare class."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.generate import sample
    figure, axes = plt.subplots(6, config.NUM_CLASSES, figsize=(12, 7.6))
    for class_index, class_name in enumerate(config.CLASS_NAMES):
        images = sample(generator, class_index, 6, seed=200 + class_index)
        for row in range(6):
            axis = axes[row, class_index]
            axis.imshow(images[row, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            axis.set_xticks([])
            axis.set_yticks([])
        title = f"{class_name}\n(rare, generated)" if class_index == config.RARE_CLASS else class_name
        axes[0, class_index].set_title(title, fontsize=9, fontweight="bold" if class_index == config.RARE_CLASS else None)
    figure.suptitle("Conditional WGAN-GP samples, trained on the train split only (seed 0)")
    figure.tight_layout()
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    figure.savefig(os.path.join(config.FIGURES_DIR, "generated_samples.png"), dpi=150)


def load_generated_shirts():
    import os
    import torch
    return torch.load(os.path.join(config.MODELS_DIR, "generated_shirts.pt"))


def run_generator_memorization():
    """Nearest-train pixel distance of every generated shirt against the same for the 200 val shirts, and
    mean pairwise distance among generated shirts against the 150 real train shirts."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.generate import nearest_distances, mean_pairwise_distance
    tensors, _ = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    generated_shirts = load_generated_shirts()["images"]
    generated_distances, generated_nearest = nearest_distances(generated_shirts, train_images)
    val_distances, _ = nearest_distances(val_images[val_labels == config.RARE_CLASS], train_images)
    first_percentile = float(np.percentile(val_distances, 1))
    flagged = generated_distances < first_percentile
    train_shirts = train_images[train_labels == config.RARE_CLASS]
    nearest_labels = train_labels[generated_nearest].numpy()
    rows = [
        {"check": "memorization_flagged", "value": int(flagged.sum()), "reference": round(first_percentile, 4),
         "note": f"generated shirts closer to a train image than the 1st percentile of val-shirt-to-train "
                 f"distances (reference); {GENERATED_SHIRT_COUNT} generated"},
        {"check": "nearest_train_distance_generated_median", "value": round(float(np.median(generated_distances)), 4),
         "reference": round(float(np.median(val_distances)), 4),
         "note": "median pixel L2 to the nearest of 3,930 train images; reference is the 200 val shirts"},
        {"check": "nearest_train_distance_generated_min", "value": round(float(generated_distances.min()), 4),
         "reference": round(float(val_distances.min()), 4), "note": "minimum; reference is the 200 val shirts"},
        {"check": "nearest_train_image_is_shirt", "value": round(float((nearest_labels == config.RARE_CLASS).mean()), 4),
         "reference": None, "note": "share of generated shirts whose nearest train image is a Shirt; others: " +
         ", ".join(f"{config.CLASS_NAMES[c]} {int((nearest_labels == c).sum())}" for c in range(config.NUM_CLASSES)
                   if c != config.RARE_CLASS and (nearest_labels == c).any())},
        {"check": "diversity_mean_pairwise_distance", "value": round(mean_pairwise_distance(generated_shirts), 4),
         "reference": round(mean_pairwise_distance(train_shirts), 4),
         "note": "pixel L2 among the 270 generated shirts; reference is among the 150 real train shirts"},
    ]
    merge_rows("generator_checks", rows, key="check")
    for row in rows:
        print(f"{row['check']}: {row['value']} (reference {row['reference']}) {row['note']}", flush=True)
    closest = np.argsort(generated_distances)[:8]
    figure, axes = plt.subplots(2, 8, figsize=(12, 3.6))
    for column, index in enumerate(closest):
        axes[0, column].imshow(generated_shirts[index, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, column].set_title(f"d = {generated_distances[index]:.2f}", fontsize=9)
        axes[1, column].imshow(train_images[generated_nearest[index], 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[1, column].set_title(config.CLASS_NAMES[nearest_labels[index]], fontsize=9)
        for axis in axes[:, column]:
            axis.set_xticks([])
            axis.set_yticks([])
    axes[0, 0].set_ylabel("generated")
    axes[1, 0].set_ylabel("nearest train")
    figure.suptitle(f"The 8 generated shirts closest to a train image (val 1st percentile = {first_percentile:.2f})")
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "generated_nearest_train.png"), dpi=150)
    return rows


DOWNSTREAM_CONDITIONS = ("none", "repeat", "generated")


def downstream_train_set(condition, train_images, train_labels, seed):
    """Returns (images, labels, is_generated) for one piece-3 condition. Generated images only ever enter train."""
    import torch
    is_generated = torch.zeros(len(train_labels), dtype=torch.bool)
    if condition == "none":
        return train_images, train_labels, is_generated
    if condition == "repeat":
        shirt_index = torch.nonzero(train_labels == config.RARE_CLASS).squeeze(1)
        extra = shirt_index[torch.randint(0, len(shirt_index), (GENERATED_SHIRT_COUNT,),
                                          generator=torch.Generator().manual_seed(seed))]
        return (torch.cat([train_images, train_images[extra]]), torch.cat([train_labels, train_labels[extra]]),
                torch.cat([is_generated, torch.zeros(GENERATED_SHIRT_COUNT, dtype=torch.bool)]))
    if condition == "generated":
        generated = load_generated_shirts()
        return (torch.cat([train_images, generated["images"]]), torch.cat([train_labels, generated["labels"]]),
                torch.cat([is_generated, generated["is_generated"]]))
    raise ValueError(condition)


def run_generated_data():
    """SmallCNN with piece 1's tuned settings (no re-tuning) on seeds 0, 1, 2 under the three conditions."""
    import json
    import os
    import torch
    from src.train import train_classifier, evaluate_classifier, summary_row
    from src.models import SmallCNN
    tensors, threshold = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    tuned = next(r for r in json.load(open(os.path.join(config.RESULTS_DIR, "foundations.json")))
                 if r["model"] == "small_cnn" and r["seed"] == 0)
    rows = []
    for condition in DOWNSTREAM_CONDITIONS:
        for seed in config.SEEDS:
            images, labels, is_generated = downstream_train_set(condition, train_images, train_labels, seed)
            torch.manual_seed(seed)      # same initial weights for every condition at a given seed
            model, _, seconds = train_classifier(SmallCNN(), images, labels, tuned["learning_rate"],
                                                 tuned["weight_decay"], config.SCRATCH_EPOCHS, seed=seed)
            metrics = evaluate_classifier(model, val_images, val_labels.numpy(), threshold, split_name="val",
                                          generated_flags=np.zeros(len(val_labels), dtype=bool))
            recall = metrics["per_class_recall"]
            rows.append({"condition": condition, "seed": seed, "train_size": len(labels),
                         "generated_in_train": int(is_generated.sum()), **summary_row(metrics),
                         "recall_tshirt": round(recall[0], 4), "recall_pullover": round(recall[2], 4),
                         "recall_coat": round(recall[4], 4), "train_seconds": round(seconds, 1)})
            print(f"{condition} seed {seed}: acc {metrics['accuracy']:.4f} shirt recall {metrics['rare_recall']:.4f} "
                  f"precision {metrics['rare_precision']:.4f} T-shirt {recall[0]:.3f} Pullover {recall[2]:.3f} "
                  f"Coat {recall[4]:.3f} ({seconds:.0f} s)", flush=True)
    save_table(rows, "generated_data", folder=config.RESULTS_DIR)
    return rows


def build_decision_inputs():
    """Cheap (SmallCNN seed 0) and expensive (full-FT ResNet-18 seed 0) predictions on holdout and val, computed
    once and cached in models/decision_inputs.pt, plus each model's median one-thread time at batch 1."""
    import os
    import torch
    from src.train import predict_logits
    from src.utils import time_model
    from src.compress import WithInputTransform
    tensors, threshold = load_project_tensors()
    cheap, cheap_transform = load_classifier("small_cnn", seed=0)
    expensive, expensive_transform = load_classifier("resnet18_full_finetune", seed=0)
    inputs = {"threshold": threshold}
    for split in ("holdout", "val"):
        images, labels = tensors[split]
        inputs[split] = {
            "images": images, "labels": labels.numpy(),
            "cheap_probabilities": torch.softmax(predict_logits(cheap, images, cheap_transform), 1).numpy(),
            "expensive_prediction": predict_logits(expensive, images, expensive_transform).argmax(1).numpy()}
    example = tensors["val"][0][:1]
    inputs["timing"] = {name: time_model(WithInputTransform(model, transform), example, n_warm=30, n_rep=300, threads=1)
                        for name, model, transform in [("cheap", cheap, cheap_transform),
                                                       ("expensive", expensive, expensive_transform)]}
    torch.save(inputs, os.path.join(config.MODELS_DIR, "decision_inputs.pt"))
    return inputs


def run_decision_layer():
    """Train the REINFORCE policy on holdout (seeds 0, 1, 2) and compare it on validation with always-cheap,
    always-expensive, always-defer, the confidence rule tuned on holdout, and the per-input best."""
    import os
    import torch
    from src import policy
    inputs = build_decision_inputs()
    cheap_ms, expensive_ms = inputs["timing"]["cheap"]["median_ms"], inputs["timing"]["expensive"]["median_ms"]
    print(f"one-thread batch-1 median: cheap {cheap_ms:.3f} ms, expensive {expensive_ms:.3f} ms", flush=True)
    split_data = {}
    for split in ("holdout", "val"):
        data = inputs[split]
        cheap_prediction = data["cheap_probabilities"].argmax(1)
        split_data[split] = dict(
            cheap_prediction=cheap_prediction, expensive_prediction=data["expensive_prediction"], labels=data["labels"],
            features=policy.state_features(data["cheap_probabilities"], data["images"], inputs["threshold"]),
            rewards=policy.reward_table(cheap_prediction, data["expensive_prediction"], data["labels"]),
            max_probability=data["cheap_probabilities"].max(1))
    holdout, val = split_data["holdout"], split_data["val"]

    def summarize(actions):
        return policy.summarize_actions(actions, val["rewards"], val["cheap_prediction"], val["expensive_prediction"],
                                        val["labels"], cheap_ms, expensive_ms)

    rule = policy.tune_confidence_rule(holdout["max_probability"], holdout["rewards"])
    print(f"confidence rule chosen on holdout: high {rule['high']}, low {rule['low']} "
          f"(holdout mean reward {rule['holdout_mean_reward']})", flush=True)
    val_actions = {"always_cheap": np.zeros(len(val["labels"]), dtype=int),
                   "always_expensive": np.ones(len(val["labels"]), dtype=int),
                   "always_defer": np.full(len(val["labels"]), 2),
                   "confidence_rule": policy.confidence_rule_actions(val["max_probability"], rule["high"], rule["low"])}
    histories = []
    for seed in config.SEEDS:
        network, mean, std, history = policy.train_policy(holdout["features"], holdout["rewards"], seed)
        val_actions[f"reinforce_seed{seed}"] = policy.policy_actions(network, mean, std, val["features"])
        histories += [{"seed": seed, **row} for row in history]
        holdout_reward = float(holdout["rewards"][np.arange(len(holdout["labels"])),
                                                  policy.policy_actions(network, mean, std, holdout["features"])].mean())
        print(f"policy seed {seed}: holdout mean reward {holdout_reward:.4f}, final baseline {history[-1]['baseline']}",
              flush=True)
    val_actions["oracle"] = policy.oracle_actions(val["rewards"])
    rows = []
    for name, actions in val_actions.items():
        row = {"rule": name, **summarize(actions)}
        if name == "confidence_rule":
            row["note"] = f"high {rule['high']}, low {rule['low']}, chosen on holdout"
        elif name == "oracle":
            row["note"] = "best action given the true label; an upper bound, not a candidate"
        rows.append(row)
        print(f"{name:18s} reward {row['mean_reward']:.4f} answered acc {row['answered_accuracy']} "
              f"shirt recall {row['shirt_recall_deferred_correct']:.4f} expensive {row['expensive_rate']:.3f} "
              f"defer {row['defer_rate']:.3f} ms {row['expected_ms_per_input']:.3f}", flush=True)
    policy_rewards = [row["mean_reward"] for row in rows if row["rule"].startswith("reinforce")]
    rows.append({"rule": "reinforce_mean", "mean_reward": round(float(np.mean(policy_rewards)), 4),
                 "note": f"sd {np.std(policy_rewards, ddof=1):.4f} over seeds 0, 1, 2"})
    save_table(rows, "decision_layer", folder=config.RESULTS_DIR)
    save_table(histories, "decision_layer_training", folder=config.RESULTS_DIR)
    torch.save({"actions": val_actions, "cheap_prediction": val["cheap_prediction"], "labels": val["labels"],
                "rule": rule, "cheap_ms": cheap_ms, "expensive_ms": expensive_ms},
               os.path.join(config.MODELS_DIR, "decision_actions.pt"))
    plot_decision_layer(rows)
    return rows


def plot_decision_layer(rows):
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = [row for row in rows if "cheap_rate" in row]
    names = [row["rule"].replace("_", " ") for row in shown]
    figure, (rates_axis, reward_axis) = plt.subplots(1, 2, figsize=(12, 4.5))
    bottom = np.zeros(len(shown))
    for key, label, shade in [("cheap_rate", "cheap", "white"), ("expensive_rate", "expensive", "gray"),
                              ("defer_rate", "defer", "black")]:
        values = np.array([row[key] for row in shown])
        rates_axis.barh(names, values, left=bottom, color=shade, edgecolor="black", label=label)
        bottom += values
    rates_axis.set_xlabel("share of validation images")
    rates_axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    rates_axis.invert_yaxis()
    reward_axis.barh(names, [row["mean_reward"] for row in shown], color="lightgray", edgecolor="black")
    reward_axis.set_xlabel("mean reward on validation")
    reward_axis.invert_yaxis()
    reward_axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "decision_layer_rates.png"), dpi=150)


def run_decision_gaming():
    """The three checks written with the reward: defer rate overall and per class the cheap model predicted,
    expensive-call rate, and the policy's margin over the confidence rule against its spread over seeds."""
    import json
    import os
    saved = torch.load(os.path.join(config.MODELS_DIR, "decision_actions.pt"))
    cheap_prediction, labels = saved["cheap_prediction"], saved["labels"]
    decision_rows = {row["rule"]: row for row in json.load(open(os.path.join(config.RESULTS_DIR, "decision_layer.json")))}
    rows = []
    for name in ["confidence_rule", "reinforce_seed0", "reinforce_seed1", "reinforce_seed2", "oracle"]:
        actions = saved["actions"][name]
        row = {"rule": name, "defer_rate": round(float((actions == 2).mean()), 4),
               "expensive_rate": round(float((actions == 1).mean()), 4),
               "defer_rate_true_shirt": round(float((actions[labels == config.RARE_CLASS] == 2).mean()), 4),
               "deferred_count": int((actions == 2).sum())}
        for class_index, class_name in enumerate(config.CLASS_NAMES):
            predicted = cheap_prediction == class_index
            row[f"defer_rate_predicted_{class_name}"] = round(float((actions[predicted] == 2).mean()), 4)
        deferred = actions == 2
        row["share_of_deferred_predicted_top_classes"] = round(
            float(np.isin(cheap_prediction[deferred], [0, 2, 4, 6]).mean()), 4) if deferred.any() else None
        row["cheap_accuracy_on_deferred"] = round(float((cheap_prediction[deferred] == labels[deferred]).mean()), 4) \
            if deferred.any() else None
        rows.append(row)
        print(f"{name:16s} defer {row['defer_rate']:.3f} expensive {row['expensive_rate']:.3f} "
              f"of deferred, predicted T-shirt/Pullover/Coat/Shirt {row['share_of_deferred_predicted_top_classes']} "
              f"cheap accuracy on deferred {row['cheap_accuracy_on_deferred']}", flush=True)
        print("   defer rate by cheap prediction: " + ", ".join(
            f"{c} {row[f'defer_rate_predicted_{c}']:.2f}" for c in config.CLASS_NAMES), flush=True)
    policy_rewards = [decision_rows[f"reinforce_seed{seed}"]["mean_reward"] for seed in config.SEEDS]
    margin = float(np.mean(policy_rewards)) - decision_rows["confidence_rule"]["mean_reward"]
    spread = float(max(policy_rewards) - min(policy_rewards))
    rows.append({"rule": "margin_over_confidence_rule", "margin": round(margin, 4), "seed_range": round(spread, 4),
                 "beats_by_more_than_seed_range": bool(margin > spread)})
    print(f"policy mean reward minus confidence rule: {margin:.4f}; range over seeds {spread:.4f}", flush=True)
    save_table(rows, "decision_layer_gaming", folder=config.RESULTS_DIR)
    return rows


STUDENT_VARIANTS = ("student_label_only", "student_distilled")


def run_distillation():
    """The label-only and distilled students, both without augmentation and from the same initial weights at each
    seed, each tuned on the student grid (seed 0, validation macro-F1) and trained on seeds 0, 1, 2.
    Teacher: full-FT ResNet-18 seed 0, its logits on the train images computed once without augmentation."""
    import os
    from src.compress import distillation_loss
    from src.data import to_resnet_input
    from src.models import StudentCNN, count_parameters
    from src.train import train_classifier, evaluate_classifier, summary_row, predict_logits
    tensors, threshold = load_project_tensors()
    train_images, train_labels = tensors["train"]
    val_images, val_labels = tensors["val"]
    teacher, teacher_transform = load_classifier("resnet18_full_finetune", seed=0)
    teacher_logits = predict_logits(teacher, train_images, teacher_transform)
    torch.save(teacher_logits, os.path.join(config.MODELS_DIR, "teacher_train_logits.pt"))
    teacher_val_prediction = predict_logits(teacher, val_images, teacher_transform).argmax(1).numpy()
    print(f"teacher accuracy on its own train images (no augmentation): "
          f"{(teacher_logits.argmax(1) == train_labels).float().mean():.4f}", flush=True)

    def train_one(variant, learning_rate, weight_decay, seed):
        torch.manual_seed(seed)          # both students start from the same weights at a given seed
        model = StudentCNN()
        distilled = variant == "student_distilled"
        model, history, seconds = train_classifier(
            model, train_images, train_labels, learning_rate, weight_decay, config.SCRATCH_EPOCHS, seed=seed,
            distill_teacher_logits=teacher_logits if distilled else None,
            distill_loss=distillation_loss if distilled else None, augment=False)
        return model, history, seconds, evaluate_classifier(model, val_images, val_labels.numpy(), threshold)

    tuning_rows, seed_rows = [], []
    for variant in STUDENT_VARIANTS:
        variant_tuning = []
        for learning_rate in config.LEARNING_RATE_GRIDS["student_cnn"]:
            for weight_decay in config.WEIGHT_DECAY_GRID:
                _, _, seconds, metrics = train_one(variant, learning_rate, weight_decay, seed=0)
                variant_tuning.append({"model": variant, "learning_rate": learning_rate, "weight_decay": weight_decay,
                                       "seed": 0, **summary_row(metrics), "train_seconds": round(seconds, 1)})
                print(f"tune {variant} lr {learning_rate} wd {weight_decay}: macro-F1 {metrics['macro_f1']:.4f} "
                      f"acc {metrics['accuracy']:.4f} shirt recall {metrics['rare_recall']:.4f} ({seconds:.0f} s)",
                      flush=True)
        best = max(variant_tuning, key=lambda row: row["macro_f1"])
        print(f"chosen for {variant}: lr {best['learning_rate']} wd {best['weight_decay']}", flush=True)
        tuning_rows += variant_tuning
        for seed in config.SEEDS:
            model, history, seconds, metrics = train_one(variant, best["learning_rate"], best["weight_decay"], seed)
            path = os.path.join(config.MODELS_DIR, f"{variant}_seed{seed}.pt")
            torch.save(model.state_dict(), path)
            seed_rows.append({"model": variant, "seed": seed, "learning_rate": best["learning_rate"],
                              "weight_decay": best["weight_decay"], **summary_row(metrics),
                              "agreement_with_teacher": round(float((metrics["predictions"] == teacher_val_prediction)
                                                                    .mean()), 4),
                              "final_train_loss": round(history[-1]["train_loss"], 4),
                              "final_train_accuracy": round(history[-1]["train_accuracy"], 4),
                              "train_seconds": round(seconds, 1), "parameters": count_parameters(model),
                              "size_mb": round(os.path.getsize(path) / 1e6, 4)})
            print(f"seed {seed} {variant}: acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f} "
                  f"shirt recall {metrics['rare_recall']:.4f} agreement with teacher "
                  f"{seed_rows[-1]['agreement_with_teacher']:.4f} train acc {history[-1]['train_accuracy']:.4f} "
                  f"({seconds:.0f} s)", flush=True)
    save_table(tuning_rows, "distillation_tuning", folder=config.RESULTS_DIR)
    save_table(seed_rows, "distillation", folder=config.RESULTS_DIR)
    return seed_rows


FLOAT_CANDIDATES = ("softmax_regression", "small_cnn", "small_cnn_no_bn", "resnet18_head_only", "resnet18_lora",
                    "resnet18_full_finetune", "resnet18_random_init", "student_distilled", "student_label_only")


def better_student():
    """The student with the higher mean validation macro-F1 (chosen on validation, as every choice is)."""
    import json
    import os
    rows = json.load(open(os.path.join(config.RESULTS_DIR, "distillation.json")))
    return max(STUDENT_VARIANTS, key=lambda v: np.mean([r["macro_f1"] for r in rows if r["model"] == v]))


def load_any_classifier(name, seed):
    """Any float candidate, in eval mode, with its input transform. LoRA is merged into plain convolutions."""
    import os
    from src.data import to_resnet_input
    from src.models import StudentCNN, resnet18_for_fashion, apply_lora, merge_lora
    path = os.path.join(config.MODELS_DIR, f"{name}_seed{seed}.pt")
    if name == "resnet18_lora":
        model = apply_lora(resnet18_for_fashion(pretrained=False), rank=8, alpha=16)
        model.load_state_dict(torch.load(path))
        return merge_lora(model).eval(), to_resnet_input
    if name.startswith("student"):
        model = StudentCNN()
        model.load_state_dict(torch.load(path))
        return model.eval(), None
    return load_classifier(name, seed)


def quantization_calibration_images():
    tensors, _ = load_project_tensors()
    return tensors["holdout"][0][torch.randperm(1500, generator=torch.Generator().manual_seed(0))[:512]]


def cost_candidates(seed=0):
    """name -> (timed model with its transform inside, float parent's parameter count, input shape)."""
    from src.compress import WithInputTransform, quantize, QUANTIZATION_SETTINGS
    from src.models import count_parameters
    candidates = {}
    for name in FLOAT_CANDIDATES:
        model, transform = load_any_classifier(name, seed)
        candidates[name] = (WithInputTransform(model, transform).eval(), count_parameters(model), (1, 1, 28, 28))
    calibration = quantization_calibration_images()
    for parent in ("small_cnn", better_student()):
        float_model, _ = load_any_classifier(parent, seed)
        for setting in QUANTIZATION_SETTINGS:
            candidates[f"{parent}_{setting}"] = (WithInputTransform(quantize(float_model, setting, calibration)).eval(),
                                                 count_parameters(float_model), (1, 1, 28, 28))
    return candidates


def run_cost_session(session):
    """One timing session: every candidate at batch 1 and batch 32, one thread, 30 warm-up and 300 timed calls.
    Session 2 runs in reverse order on the same weights (SHA-256 of each state dict is recorded)."""
    import json
    import os
    import time
    from src.compress import state_dict_sha256, saved_size_mb, hardware_string, peak_memory_mb_any
    from src.utils import time_model
    tensors, _ = load_project_tensors()
    val_images = tensors["val"][0]
    candidates = cost_candidates()
    names = list(candidates) if session == 1 else list(reversed(candidates))
    record = {"session": session, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hardware_string(),
              "load_average_before": os.getloadavg(), "torch_threads_before": torch.get_num_threads(), "rows": []}
    for name in names:
        model, parameters, input_shape = candidates[name]
        row = {"candidate": name, "sha256": state_dict_sha256(model), "parameters_of_float_model": parameters}
        for batch in (1, 32):
            timing = time_model(model, val_images[:batch], n_warm=config.TIMING_WARMUP, n_rep=config.TIMING_REPEATS,
                                threads=config.TIMING_THREADS)
            row[f"median_ms_batch{batch}"] = round(timing["median_ms"], 4)
            row[f"p95_ms_batch{batch}"] = round(timing["p95_ms"], 4)
        if session == 1:
            row["size_mb"] = round(saved_size_mb(model, os.path.join(config.MODELS_DIR, "_size_probe.pt")), 4)
            peak, method = peak_memory_mb_any(model, input_shape, os.path.join(config.MODELS_DIR, "_peak_probe.pt"))
            row["peak_memory_mb"], row["peak_memory_method"] = round(peak, 1), method
        record["rows"].append(row)
        print(f"session {session} {name:45s} batch 1 median {row['median_ms_batch1']:.3f} ms p95 "
              f"{row['p95_ms_batch1']:.3f} ms; batch 32 median {row['median_ms_batch32']:.2f} ms"
              + (f"; {row['size_mb']} MB, peak {row['peak_memory_mb']} MB" if session == 1 else ""), flush=True)
    record.update({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "load_average_after": os.getloadavg(),
                   "torch_threads_after": torch.get_num_threads()})
    os.makedirs(os.path.join(config.REPO_ROOT, "timing"), exist_ok=True)
    json.dump(record, open(os.path.join(config.REPO_ROOT, "timing", f"session_{session}.json"), "w"), indent=2)
    return record


def run_quantization_accuracy():
    """Validation metrics of every quantized model on seeds 0, 1, 2, next to its float parent."""
    from src.compress import quantize, quantized_module_types, QUANTIZATION_SETTINGS
    from src.train import evaluate_classifier, summary_row
    tensors, threshold = load_project_tensors()
    val_images, val_labels = tensors["val"]
    calibration = quantization_calibration_images()
    rows = []
    for parent in ("small_cnn", better_student()):
        for seed in config.SEEDS:
            float_model, _ = load_any_classifier(parent, seed)
            float_metrics = evaluate_classifier(float_model, val_images, val_labels.numpy(), threshold)
            for setting in ("float32",) + QUANTIZATION_SETTINGS:
                model = float_model if setting == "float32" else quantize(float_model, setting, calibration)
                metrics = float_metrics if setting == "float32" else evaluate_classifier(
                    model, val_images, val_labels.numpy(), threshold)
                agreement = float((metrics["predictions"] == float_metrics["predictions"]).mean())
                types = quantized_module_types(model)
                if setting != "float32":
                    assert types, f"{parent} {setting}: no quantized modules after conversion"
                rows.append({"model": parent, "setting": setting, "seed": seed, **summary_row(metrics),
                             "agreement_with_float": round(agreement, 4),
                             "quantized_module_types": "; ".join(name.split(".")[-1] for name in types)})
                print(f"{parent} {setting} seed {seed}: acc {metrics['accuracy']:.4f} shirt recall "
                      f"{metrics['rare_recall']:.4f} agreement {agreement:.4f} [{rows[-1]['quantized_module_types']}]",
                      flush=True)
    save_table(rows, "quantization", folder=config.RESULTS_DIR)
    return rows


def validation_summary():
    """Mean validation metrics per candidate over seeds 0, 1, 2, from the committed tables."""
    import json
    import os
    summary = {}
    sources = [("foundations", "model", None), ("adaptation", "model", None), ("distillation", "model", None)]
    for table, key, _ in sources:
        for row in json.load(open(os.path.join(config.RESULTS_DIR, f"{table}.json"))):
            summary.setdefault(row[key], []).append(row)
    for row in json.load(open(os.path.join(config.RESULTS_DIR, "quantization.json"))):
        if row["setting"] != "float32":
            summary.setdefault(f"{row['model']}_{row['setting']}", []).append(row)
    return {name: {metric: round(float(np.mean([r[metric] for r in rows])), 4)
                   for metric in ("accuracy", "macro_f1", "rare_recall", "low_contrast_accuracy", "other_accuracy")}
            | {"seeds": len(rows)} for name, rows in summary.items()}


def run_cost_table():
    """results/cost.csv from the two timing sessions and the validation tables, and the accuracy-latency figure."""
    import json
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sessions = [json.load(open(os.path.join(config.REPO_ROOT, "timing", f"session_{n}.json"))) for n in (1, 2)]
    second = {row["candidate"]: row for row in sessions[1]["rows"]}
    accuracy = validation_summary()
    rows = []
    for row in sessions[0]["rows"]:
        other = second[row["candidate"]]
        assert other["sha256"] == row["sha256"], f"{row['candidate']}: weights differ between sessions"
        rows.append({"candidate": row["candidate"], "parameters_of_float_model": row["parameters_of_float_model"],
                     "size_mb": row["size_mb"], "peak_memory_mb": row["peak_memory_mb"],
                     "peak_memory_method": row["peak_memory_method"],
                     "median_ms_batch1_session1": row["median_ms_batch1"], "median_ms_batch1_session2": other["median_ms_batch1"],
                     "p95_ms_batch1_session1": row["p95_ms_batch1"], "p95_ms_batch1_session2": other["p95_ms_batch1"],
                     "median_ms_batch32_session1": row["median_ms_batch32"],
                     "median_ms_batch32_session2": other["median_ms_batch32"],
                     **{f"val_{k}": v for k, v in accuracy[row["candidate"]].items()}})
    save_table(rows, "cost", folder=config.RESULTS_DIR)
    figure, axis = plt.subplots(figsize=(8, 5))
    for row in rows:
        latency = max(row["median_ms_batch1_session1"], row["median_ms_batch1_session2"])
        marker = "s" if "int8" in row["candidate"] else ("^" if row["candidate"].startswith("resnet") else "o")
        axis.scatter(latency, row["val_accuracy"], marker=marker, color="black" if marker != "s" else "gray")
        if "int8" not in row["candidate"]:
            axis.annotate(row["candidate"].replace("resnet18_", "r18 ").replace("student_", "student "),
                          (latency, row["val_accuracy"]), fontsize=7, xytext=(4, -9 if "label" in row["candidate"]
                                                                              else 3), textcoords="offset points")
    from matplotlib.lines import Line2D
    axis.legend(handles=[Line2D([], [], marker=m, color=c, linestyle="", label=l) for m, c, l in
                         [("o", "black", "float, 28 by 28 models"), ("s", "gray", "int8 (SmallCNN and distilled student)"),
                          ("^", "black", "ResNet-18, 64 by 64")]], loc="center left", fontsize=8)
    axis.axvline(2.0, color="gray", linestyle="--")
    axis.text(2.05, axis.get_ylim()[0] + 0.005, "budget: median 2.0 ms", fontsize=8, color="gray")
    axis.set_xscale("log")
    axis.set_xlabel("median ms per input, batch 1, one thread (slower of the two sessions, log scale)")
    axis.set_ylabel("validation accuracy, mean of 3 seeds")
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "accuracy_vs_latency.png"), dpi=150)
    for row in rows:
        print(f"{row['candidate']:45s} {row['size_mb']:8.3f} MB  {row['median_ms_batch1_session1']:7.3f} / "
              f"{row['median_ms_batch1_session2']:7.3f} ms  acc {row['val_accuracy']:.4f} shirt {row['val_rare_recall']:.4f}")
    return rows


def load_candidate(name, seed):
    """Any candidate (float or quantized) in eval mode with its input transform."""
    from src.compress import quantize, QUANTIZATION_SETTINGS
    for setting in QUANTIZATION_SETTINGS:
        if name.endswith("_" + setting):
            parent = name[: -len(setting) - 1]
            float_model, transform = load_any_classifier(parent, seed)
            return quantize(float_model, setting, quantization_calibration_images()), transform
    return load_any_classifier(name, seed)


def candidate_logits(name, seed, images):
    from src.train import predict_logits
    model, transform = load_candidate(name, seed)
    return predict_logits(model, images, transform)


def trust_shortlist():
    """Every candidate that meets the time (median 2.0 ms, p95 5.0 ms at batch 1, slower session) and size (4.0 MB)
    budgets on the measured cost table, plus the full-FT ResNet-18 as the accuracy reference."""
    import json
    import os
    cost_path = os.path.join(config.RESULTS_DIR, "cost.json")
    if os.path.exists(cost_path):
        rows = json.load(open(cost_path))
        passing = [r["candidate"] for r in rows
                   if max(r["median_ms_batch1_session1"], r["median_ms_batch1_session2"]) <= 2.0
                   and max(r["p95_ms_batch1_session1"], r["p95_ms_batch1_session2"]) <= 5.0 and r["size_mb"] <= 4.0]
    else:      # before timing session 2: session 1 alone (checked against both sessions once they exist)
        rows = json.load(open(os.path.join(config.REPO_ROOT, "timing", "session_1.json")))["rows"]
        passing = [r["candidate"] for r in rows
                   if r["median_ms_batch1"] <= 2.0 and r["p95_ms_batch1"] <= 5.0 and r["size_mb"] <= 4.0]
    return passing + ["resnet18_full_finetune"]


def run_calibration_robustness():
    """Temperature on holdout, ECE on validation before and after (every shortlisted candidate and seed); accuracy
    and shirt recall under three corruptions at three severities and one shift (float candidates)."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import trust
    from src.train import metrics_from_probabilities
    from src.utils import ece, reliability_points
    from src.data import low_contrast_mask
    tensors, threshold = load_project_tensors()
    holdout_images, holdout_labels = tensors["holdout"]
    val_images, val_labels = tensors["val"]
    shortlist = trust_shortlist()
    print("shortlist:", shortlist, flush=True)
    calibration_rows, robustness_rows, reliability = [], [], {}
    corrupted = trust.corrupted_sets(val_images, seed=0)
    for name in shortlist:
        for seed in config.SEEDS:
            temperature = trust.fit_temperature(candidate_logits(name, seed, holdout_images), holdout_labels)
            val_logits = candidate_logits(name, seed, val_images)
            before, after = trust.probabilities(val_logits), trust.probabilities(val_logits, temperature)
            nll_before = float(torch.nn.functional.cross_entropy(val_logits, val_labels))
            nll_after = float(torch.nn.functional.cross_entropy(val_logits / temperature, val_labels))
            calibration_rows.append({"candidate": name, "seed": seed, "temperature": round(temperature, 4),
                                     "ece_before": round(ece(before, val_labels.numpy()), 4),
                                     "ece_after": round(ece(after, val_labels.numpy()), 4),
                                     "nll_before": round(nll_before, 4), "nll_after": round(nll_after, 4),
                                     "accuracy": round(float((before.argmax(1) == val_labels.numpy()).mean()), 4)})
            print(f"{name} seed {seed}: T {temperature:.3f} ECE {calibration_rows[-1]['ece_before']:.4f} -> "
                  f"{calibration_rows[-1]['ece_after']:.4f}", flush=True)
            if seed == 0:
                reliability[name] = (reliability_points(before, val_labels.numpy()),
                                     reliability_points(after, val_labels.numpy()))
            if "int8" in name:
                continue
            model, transform = load_candidate(name, seed)
            from src.train import predict_logits
            for (corruption, severity), images in [(("clean", 0), val_images)] + list(corrupted.items()):
                probs = torch.softmax(predict_logits(model, images, transform), 1).numpy()
                metrics = metrics_from_probabilities(probs, val_labels.numpy(), low_contrast_mask(val_images, threshold))
                robustness_rows.append({"candidate": name, "seed": seed, "corruption": corruption, "severity": severity,
                                        "accuracy": round(metrics["accuracy"], 4),
                                        "shirt_recall": round(metrics["rare_recall"], 4)})
    save_table(calibration_rows, "calibration", folder=config.RESULTS_DIR)
    save_table(robustness_rows, "robustness", folder=config.RESULTS_DIR)

    shown = [n for n in reliability if "int8" not in n]
    figure, axes = plt.subplots(1, len(shown), figsize=(3.2 * len(shown), 3.4), sharey=True)
    for axis, name in zip(np.atleast_1d(axes), shown):
        for points, style, label in [(reliability[name][0], "o--", "before"), (reliability[name][1], "s-", "after T")]:
            if points:
                axis.plot(*zip(*points), style, color="black" if label == "after T" else "gray", label=label, markersize=4)
        axis.plot([0, 1], [0, 1], ":", color="lightgray")
        axis.set_title(name.replace("resnet18_", "r18 "), fontsize=9)
        axis.set_xlabel("confidence")
    np.atleast_1d(axes)[0].set_ylabel("accuracy (validation, seed 0)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "reliability.png"), dpi=150)

    figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, corruption in zip(axes, trust.CORRUPTIONS):
        for name, marker in zip([n for n in shortlist if "int8" not in n], "osv^xD*"):
            means = []
            for severity in (0, 1, 2, 3):
                key = "clean" if severity == 0 else corruption
                means.append(np.mean([r["accuracy"] for r in robustness_rows if r["candidate"] == name
                                      and r["corruption"] == key and r["severity"] == severity]))
            axis.plot([0, 1, 2, 3], means, marker=marker, color="black", label=name.replace("resnet18_", "r18 "))
        axis.set_title(corruption.replace("_", " "))
        axis.set_xticks([0, 1, 2, 3])
        axis.set_xlabel("severity (0 = clean)")
    axes[0].set_ylabel("validation accuracy, mean of 3 seeds")
    axes[-1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "robustness.png"), dpi=150)
    return calibration_rows, robustness_rows


GRADCAM_IMAGES = 100


def run_explanation_slices():
    """Grad-CAM with the model-randomisation check for every float shortlisted candidate (seed 0), and the slice audit."""
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src import trust
    from src.data import low_contrast_mask
    from src.train import predict_logits
    tensors, threshold = load_project_tensors()
    val_images, val_labels = tensors["val"]
    chosen = torch.randperm(len(val_labels), generator=torch.Generator().manual_seed(0))[:GRADCAM_IMAGES]
    images = val_images[chosen]
    shortlist = trust_shortlist()
    explanation_rows, examples = [], {}
    for name in [n for n in shortlist if "int8" not in n and n != "softmax_regression"]:
        model, transform = load_candidate(name, 0)
        targets = predict_logits(model, images, transform).argmax(1)
        trained_maps = trust.gradcam(model, images, targets, transform)
        randomised_maps = trust.gradcam(trust.randomised_copy(model), images, targets, transform)
        rho = trust.spearman_per_image(trained_maps, randomised_maps)
        defined = ~np.isnan(rho)
        explanation_rows.append({"candidate": name, "seed": 0, "images": GRADCAM_IMAGES,
                                 "images_with_a_constant_map": int((~defined).sum()),
                                 "mean_spearman_trained_vs_randomised": round(float(rho[defined].mean()), 4),
                                 "median_spearman": round(float(np.median(rho[defined])), 4),
                                 "pass_below": trust.RANDOMISATION_PASS_BELOW,
                                 "passes": bool(rho[defined].mean() < trust.RANDOMISATION_PASS_BELOW)})
        rho = rho[defined]
        examples[name] = (trained_maps, randomised_maps)
        print(f"{name}: {int((~defined).sum())} constant maps; mean Spearman trained vs randomised {rho.mean():.4f} -> "
              f"{'pass' if rho.mean() < 0.5 else 'FAIL'}", flush=True)
    save_table(explanation_rows, "explanation_check", folder=config.RESULTS_DIR)

    rows_shown = list(examples)
    figure, axes = plt.subplots(len(rows_shown), 9, figsize=(13, 1.6 * len(rows_shown) + 0.6))
    for row_index, name in enumerate(rows_shown):
        trained_maps, randomised_maps = examples[name]
        for column, image_index in enumerate(range(3)):
            base = axes[row_index, column * 3]
            base.imshow(images[image_index, 0], cmap="gray")
            axes[row_index, column * 3 + 1].imshow(trained_maps[image_index], cmap="inferno", vmin=0, vmax=1)
            axes[row_index, column * 3 + 2].imshow(randomised_maps[image_index], cmap="inferno", vmin=0, vmax=1)
            if row_index == 0:
                base.set_title("input", fontsize=8)
                axes[0, column * 3 + 1].set_title("trained", fontsize=8)
                axes[0, column * 3 + 2].set_title("randomised", fontsize=8)
        axes[row_index, 0].set_ylabel(name.replace("resnet18_", "r18 ").replace("student_", "st "), fontsize=7)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(os.path.join(config.FIGURES_DIR, "gradcam_sanity.png"), dpi=150)

    low_contrast = low_contrast_mask(val_images, threshold)
    labels = val_labels.numpy()
    shirts = labels == config.RARE_CLASS
    slice_rows = []
    for name in shortlist:
        for seed in config.SEEDS:
            predictions = candidate_logits(name, seed, val_images).argmax(1).numpy()
            correct = predictions == labels
            row = {"candidate": name, "seed": seed,
                   "shirt_recall": round(float(correct[shirts].mean()), 4),
                   "shirt_precision": round(float((labels[predictions == config.RARE_CLASS] == config.RARE_CLASS).mean()), 4),
                   "shirts": int(shirts.sum()), "predicted_shirt": int((predictions == config.RARE_CLASS).sum()),
                   "low_contrast_accuracy": round(float(correct[low_contrast].mean()), 4),
                   "low_contrast_count": int(low_contrast.sum()),
                   "other_accuracy": round(float(correct[~low_contrast].mean()), 4),
                   "other_count": int((~low_contrast).sum()),
                   "low_contrast_gap_points": round(100 * float(correct[~low_contrast].mean() - correct[low_contrast].mean()), 2),
                   "low_contrast_shirt_recall": round(float(correct[shirts & low_contrast].mean()), 4),
                   "low_contrast_shirts": int((shirts & low_contrast).sum())}
            for class_index, class_name in enumerate(config.CLASS_NAMES):
                row[f"shirts_predicted_{class_name}"] = int((predictions[shirts] == class_index).sum())
            slice_rows.append(row)
    save_table(slice_rows, "slice_audit", folder=config.RESULTS_DIR)
    for row in slice_rows:
        print(f"{row['candidate']} seed {row['seed']}: shirt recall {row['shirt_recall']} precision {row['shirt_precision']}"
              f" gap {row['low_contrast_gap_points']} pts; shirts to T-shirt {row['shirts_predicted_T-shirt/top']}, "
              f"Pullover {row['shirts_predicted_Pullover']}, Coat {row['shirts_predicted_Coat']}", flush=True)
    return explanation_rows, slice_rows


def run_mitigation():
    """A Shirt logit bias, the smallest that brings holdout shirt recall to 0.65, on top of the holdout temperature.
    What it fixed and what it cost, on validation, for every shortlisted candidate and seed."""
    from src import trust
    from src.utils import ece
    tensors, threshold = load_project_tensors()
    holdout_images, holdout_labels = tensors["holdout"]
    val_images, val_labels = tensors["val"]
    from src.data import low_contrast_mask
    low_contrast = low_contrast_mask(val_images, threshold)
    labels = val_labels.numpy()
    rows = []
    for name in trust_shortlist():
        for seed in config.SEEDS:
            holdout_logits = candidate_logits(name, seed, holdout_images)
            temperature = trust.fit_temperature(holdout_logits, holdout_labels)
            bias = trust.choose_shirt_bias(holdout_logits, holdout_labels.numpy(), temperature)
            val_logits = candidate_logits(name, seed, val_images)
            row = {"candidate": name, "seed": seed, "temperature": round(temperature, 4), "shirt_bias": bias}
            for label, applied_bias in [("before", 0.0), ("after", bias or 0.0)]:
                probs = trust.probabilities(val_logits, temperature, applied_bias)
                predictions = probs.argmax(1)
                correct = predictions == labels
                recall = [float(correct[labels == c].mean()) for c in range(config.NUM_CLASSES)]
                predicted_shirt = predictions == config.RARE_CLASS
                row.update({f"{label}_accuracy": round(float(correct.mean()), 4),
                            f"{label}_shirt_recall": round(recall[config.RARE_CLASS], 4),
                            f"{label}_shirt_precision": round(float((labels[predicted_shirt] == config.RARE_CLASS).mean()), 4),
                            f"{label}_recall_tshirt": round(recall[0], 4), f"{label}_recall_pullover": round(recall[2], 4),
                            f"{label}_recall_coat": round(recall[4], 4),
                            f"{label}_ece": round(ece(probs, labels), 4),
                            f"{label}_low_contrast_gap_points": round(
                                100 * float(correct[~low_contrast].mean() - correct[low_contrast].mean()), 2)})
            rows.append(row)
            print(f"{name} seed {seed}: T {temperature:.3f} bias {bias}: shirt recall {row['before_shirt_recall']} -> "
                  f"{row['after_shirt_recall']}, precision {row['before_shirt_precision']} -> {row['after_shirt_precision']}, "
                  f"acc {row['before_accuracy']} -> {row['after_accuracy']}, ECE {row['before_ece']} -> {row['after_ece']}",
                  flush=True)
    save_table(rows, "mitigation", folder=config.RESULTS_DIR)
    return rows


BUDGET = {"median_ms": 2.0, "p95_ms": 5.0, "size_mb": 4.0, "shirt_recall": 0.60, "ece": 0.05, "low_contrast_gap_points": 5.0}


def run_candidates_vs_budget():
    """Every candidate against the five budget lines on validation, every seed, with its final settings (temperature
    and Shirt bias from holdout where it was shortlisted). A line passes only if every seed passes it."""
    import json
    import os
    cost = {row["candidate"]: row for row in json.load(open(os.path.join(config.RESULTS_DIR, "cost.json")))}
    mitigation = json.load(open(os.path.join(config.RESULTS_DIR, "mitigation.json")))
    seeds_of = {}
    for row in mitigation:
        seeds_of.setdefault(row["candidate"], []).append(row)
    rows = []
    for name, cost_row in cost.items():
        median = max(cost_row["median_ms_batch1_session1"], cost_row["median_ms_batch1_session2"])
        p95 = max(cost_row["p95_ms_batch1_session1"], cost_row["p95_ms_batch1_session2"])
        row = {"candidate": name, "median_ms": median, "p95_ms": p95, "size_mb": cost_row["size_mb"]}
        if name in seeds_of:
            per_seed = sorted(seeds_of[name], key=lambda r: r["seed"])
            row.update({"settings": "temperature and Shirt bias fitted on holdout",
                        "shirt_recall_per_seed": [r["after_shirt_recall"] for r in per_seed],
                        "ece_per_seed": [r["after_ece"] for r in per_seed],
                        "low_contrast_gap_per_seed": [r["after_low_contrast_gap_points"] for r in per_seed],
                        "accuracy_per_seed": [r["after_accuracy"] for r in per_seed],
                        "shirt_precision_per_seed": [r["after_shirt_precision"] for r in per_seed],
                        "shirt_bias_per_seed": [r["shirt_bias"] for r in per_seed]})
        else:
            summary = validation_summary()[name]
            row.update({"settings": "as trained; not shortlisted (fails time and size), so no temperature or bias",
                        "shirt_recall_per_seed": [summary["rare_recall"]], "ece_per_seed": [None],
                        "low_contrast_gap_per_seed": [round(100 * (summary["other_accuracy"] - summary["low_contrast_accuracy"]), 2)],
                        "accuracy_per_seed": [summary["accuracy"]], "shirt_precision_per_seed": [None],
                        "shirt_bias_per_seed": [None]})
        row["pass_time"] = median <= BUDGET["median_ms"] and p95 <= BUDGET["p95_ms"]
        row["pass_size"] = row["size_mb"] <= BUDGET["size_mb"]
        row["pass_shirt_recall"] = all(v >= BUDGET["shirt_recall"] for v in row["shirt_recall_per_seed"])
        row["pass_ece"] = all(v is not None and v <= BUDGET["ece"] for v in row["ece_per_seed"])
        row["pass_low_contrast_gap"] = all(v <= BUDGET["low_contrast_gap_points"] for v in row["low_contrast_gap_per_seed"])
        row["passes_all"] = all(row[k] for k in ("pass_time", "pass_size", "pass_shirt_recall", "pass_ece",
                                                 "pass_low_contrast_gap"))
        row["mean_accuracy"] = round(float(np.mean(row["accuracy_per_seed"])), 4)
        row["min_shirt_recall"] = min(row["shirt_recall_per_seed"])
        rows.append(row)
        print(f"{name:45s} time {'ok' if row['pass_time'] else '--'} size {'ok' if row['pass_size'] else '--'} "
              f"shirt {'ok' if row['pass_shirt_recall'] else '--'} {row['shirt_recall_per_seed']} "
              f"ECE {'ok' if row['pass_ece'] else '--'} gap {'ok' if row['pass_low_contrast_gap'] else '--'} "
              f"{row['low_contrast_gap_per_seed']} acc {row['mean_accuracy']} -> {'PASSES' if row['passes_all'] else 'fails'}",
              flush=True)
    table = [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()} for row in rows]
    save_table(table, "candidates_vs_budget", folder=config.RESULTS_DIR)
    return rows


RECOMMENDED = ("student_distilled", 0)      # named in the README before the test split was opened


def run_test_once():
    """The test split, used once: every shortlisted candidate and seed with the temperature and Shirt bias already
    fitted on holdout (read from results/mitigation.json, not refitted), against the four budget lines measured on
    data. Refuses to run a second time, so the committed results/test_once.* are the only look at test."""
    import json
    import os
    from src import trust
    from src.data import low_contrast_mask
    from src.utils import ece
    out_path = os.path.join(config.RESULTS_DIR, "test_once.json")
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} exists: the test split has been used. Read the saved results instead.")
    settings = {(r["candidate"], r["seed"]): r for r in json.load(open(os.path.join(config.RESULTS_DIR, "mitigation.json")))}
    tensors, threshold = load_project_tensors()
    test_images, test_labels = tensors["test"]
    labels = test_labels.numpy()
    low_contrast = low_contrast_mask(test_images, threshold)
    rows = []
    for name in trust_shortlist():
        for seed in config.SEEDS:
            setting = settings[(name, seed)]
            probs = trust.probabilities(candidate_logits(name, seed, test_images), setting["temperature"],
                                        setting["shirt_bias"] or 0.0)
            predictions = probs.argmax(1)
            correct = predictions == labels
            predicted_shirt = predictions == config.RARE_CLASS
            row = {"candidate": name, "seed": seed, "recommended": (name, seed) == RECOMMENDED,
                   "temperature": setting["temperature"], "shirt_bias": setting["shirt_bias"],
                   "accuracy": round(float(correct.mean()), 4),
                   "shirt_recall": round(float(correct[labels == config.RARE_CLASS].mean()), 4),
                   "shirt_precision": round(float((labels[predicted_shirt] == config.RARE_CLASS).mean()), 4),
                   "ece": round(ece(probs, labels), 4),
                   "low_contrast_images": int(low_contrast.sum()),
                   "low_contrast_accuracy": round(float(correct[low_contrast].mean()), 4),
                   "other_accuracy": round(float(correct[~low_contrast].mean()), 4)}
            row["low_contrast_gap_points"] = round(100 * (row["other_accuracy"] - row["low_contrast_accuracy"]), 2)
            row["passes_data_lines"] = (row["shirt_recall"] >= BUDGET["shirt_recall"] and row["ece"] <= BUDGET["ece"]
                                        and row["low_contrast_gap_points"] <= BUDGET["low_contrast_gap_points"])
            rows.append(row)
            print(f"{name:45s} seed {seed}: acc {row['accuracy']} shirt recall {row['shirt_recall']} precision "
                  f"{row['shirt_precision']} ECE {row['ece']} gap {row['low_contrast_gap_points']} "
                  f"{'pass' if row['passes_data_lines'] else 'FAIL'}{'  <- recommended' if row['recommended'] else ''}",
                  flush=True)
    save_table(rows, "test_once", folder=config.RESULTS_DIR)
    return rows


PIECES = {"data": run_data,
          "test_once": run_test_once,
          "candidates_vs_budget": run_candidates_vs_budget,
          "calibration_robustness": run_calibration_robustness,
          "explanation_slices": run_explanation_slices,
          "mitigation": run_mitigation,
          "quantization_accuracy": run_quantization_accuracy,
          "cost_session_1": lambda: run_cost_session(1),
          "cost_session_2": lambda: run_cost_session(2),
          "cost_table": run_cost_table,
          "distill": run_distillation,
          "decide": run_decision_layer,
          "decide_gaming": run_decision_gaming,
          "generator": run_generator,
          "generator_memorization": run_generator_memorization,
          "generated_data": run_generated_data,
          "adapt_head_only": lambda: run_adaptation_variant("resnet18_head_only"),
          "adapt_lora": lambda: run_adaptation_variant("resnet18_lora"),
          "adapt_full_finetune": lambda: run_adaptation_variant("resnet18_full_finetune"),
          "adapt_random_init": lambda: (run_adaptation_variant("resnet18_random_init"), plot_adaptation()),
          "retime_random_init": lambda: (run_adaptation_variant("resnet18_random_init", reuse_tuning=True),
                                         plot_adaptation()),
          "plot_adaptation": plot_adaptation,
          "baseline": lambda: run_foundation_model("softmax_regression"),
          "cnn": lambda: run_foundation_model("small_cnn"),
          "ablation": lambda: (run_foundation_model("small_cnn_no_bn"), plot_foundations()),
          "plot_foundations": plot_foundations}

if __name__ == "__main__":
    piece = sys.argv[1] if len(sys.argv) > 1 else "data"
    PIECES[piece]()
