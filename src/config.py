"""Every setting of the project in one place. The notebook and run.py import these and print them."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
MODELS_DIR = os.path.join(REPO_ROOT, "models")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
FIGURES_DIR = os.path.join(REPO_ROOT, "figures")

SEEDS = [0, 1, 2]
SPLIT_SEED = 2026
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
NUM_CLASSES = len(CLASS_NAMES)
RARE_CLASS = 6                         # Shirt
SPLIT_SIZES = {"train": 420, "holdout": 150, "val": 200, "test": 200}
TRAIN_CAP = {RARE_CLASS: 150}
LOW_CONTRAST_PERCENTILE = 20           # of per-image pixel std on the train split

BATCH_SIZE = 64
OPTIMIZER = "AdamW"                    # every classifier in the project
WEIGHT_DECAY_GRID = [0.0, 5e-4]
SCRATCH_EPOCHS = 20                    # baseline, SmallCNN, StudentCNN, downstream runs of piece 3
ADAPT_EPOCHS = 8                       # every piece-2 variant, including random init
ADAPT_INPUT_SIZE = 64                  # Fashion-MNIST upsampled for ResNet-18
WARMUP_FRACTION = 0.05                 # linear warm-up, then cosine to zero, in every run
TRAIN_THREADS = 8                      # fixed so training is repeatable on this laptop
TIMING_WARMUP, TIMING_REPEATS, TIMING_THREADS = 30, 300, 1

LEARNING_RATE_GRIDS = {
    "softmax_regression": [3e-3, 1e-2, 3e-2, 1e-1],
    "small_cnn": [3e-4, 1e-3, 3e-3, 1e-2],
    "small_cnn_no_bn": [3e-4, 1e-3, 3e-3, 1e-2],
    "student_cnn": [3e-4, 1e-3, 3e-3, 1e-2],
    "resnet18_head_only": [1e-3, 3e-3, 1e-2, 3e-2],
    "resnet18_lora": [3e-4, 1e-3, 3e-3, 1e-2],
    "resnet18_full_finetune": [1e-4, 3e-4, 1e-3, 3e-3],
    "resnet18_random_init": [3e-4, 1e-3, 3e-3, 1e-2],
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
