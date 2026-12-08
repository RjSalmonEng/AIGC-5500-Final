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


PIECES = {"data": run_data}

if __name__ == "__main__":
    piece = sys.argv[1] if len(sys.argv) > 1 else "data"
    PIECES[piece]()
