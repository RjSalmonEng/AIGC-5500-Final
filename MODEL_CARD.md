# Model card: Fashion-MNIST Garment Tagger (Candidate Summary)

> **Note:** Fill in the `[PENDING: ...]` fields once Pieces 5 (compression) and 6 (trust audit + single test-set evaluation) are executed on the final shortlisted candidate.

## Intended use

- **Users:** Sellers listing second-hand garments on a resale marketplace, and the marketplace's moderation team.
- **Task:** Automatic 10-class garment tagging (`T-shirt/top`, `Trouser`, `Pullover`, `Dress`, `Coat`, `Sandal`, `Shirt`, `Sneaker`, `Bag`, `Ankle boot`) from 28×28 grayscale product photos.
- **Deployment hardware:** Seller's ordinary laptop CPU (1-thread inference, batch size 1, browser-side app), subject to the fixed client budget: median latency ≤ 2.0 ms, p95 latency ≤ 5.0 ms, saved `state_dict` size ≤ 4.0 MB, Shirt recall ≥ 0.60, ECE ≤ 0.05, and low-contrast accuracy gap ≤ 5.0 percentage points.
- **Human-in-the-loop:** Listings deferred by the decision layer are routed to a human moderator.

## Not intended for

- **High-resolution color photography or fine-grained apparel attributes** (brand, fabric, condition, size) — Fashion-MNIST contains only 28×28 grayscale silhouettes with no color or texture detail.
- **Autonomous publishing without seller review** when Shirt recall or calibration falls below the client brief's thresholds, because misclassifying a Shirt as a T-shirt/Pullover reduces seller visibility.
- **Any demographic or personal-attribute inference** — the dataset contains no personal data and no attributes of individuals.

## Data

- **Source:** Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017, MIT licence), 70,000 pooled grayscale 28×28 images.
- **Four disjoint splits (split seed 2026):**
  - `train`: 3,930 images (420 per class, except `Shirt` capped at 150 = 3.8%)
  - `holdout`: 1,500 images (150 per class) — used exclusively for temperature scaling, decision-layer training, threshold tuning, and rare-class logit bias fitting
  - `val`: 2,000 images (200 per class) — used for all model and hyperparameter selection
  - `test`: 2,000 images (200 per class) — reserved for a single final evaluation of the shortlisted candidate(s)
- **Rare group:** Class 6 (`Shirt`), 150 examples in `train` (3.8%), visually confusable with `T-shirt/top`, `Pullover`, and `Coat`.
- **Second group:** Low-contrast images, defined as per-image pixel standard deviation below the 20th percentile of `train` (`0.248092`), yielding 412 low-contrast images in `val` (20.6%) including 52 shirts (26.0% of validation shirts).

## Model

- **Recommended / Best Candidate:** `[PENDING: e.g., Distilled StudentCNN / SmallCNN + holdout-fitted Shirt bias]`
- **Training / Adaptation recipe:** AdamW optimizer, linear warm-up (5% of steps) + cosine decay to zero, 3 seeds (`0, 1, 2`), trained strictly on the `train` split with no generated images in `holdout`, `val`, or `test`.
- **Parameters & Disk Size:** `[PENDING: parameter count and saved state_dict MB from Piece 5]`

## Performance

- **Validation (3 seeds, mean ± SD):**
  - Overall accuracy: `[PENDING]`
  - Macro-F1: `[PENDING]`
  - Rare group (`Shirt`) recall: `[PENDING]` (budget ≥ 0.60)
  - Low-contrast accuracy & gap: `[PENDING]` (budget gap ≤ 5.0 pp)
- **Test split (evaluated once at the end):**
  - Overall accuracy / Shirt recall / Low-contrast gap: `[PENDING]`

## Cost

- **Measured hardware:** `[PENDING: CPU model, RAM, OS, Python & PyTorch versions]`
- **Latency (1 thread, batch 1, 30 warm-up, 300 timed calls):** median `[PENDING]` ms (budget ≤ 2.0 ms), p95 `[PENDING]` ms (budget ≤ 5.0 ms).
- **Peak memory (fresh process RSS growth):** `[PENDING]` MB.

## Calibration, robustness and explanation

- **Calibration (15-bin ECE):** Before temperature scaling `[PENDING]`; after holdout-fitted temperature scaling (`T = [PENDING]`) `[PENDING]` (budget ≤ 0.05).
- **Corruptions on validation:** Accuracy under Gaussian noise (`sigma=0.15`), contrast reduction (`factor=0.5`), and 3×3 box blur: `[PENDING]`.
- **Explanation & sanity check:** Grad-CAM on the final convolutional block, verified with the Adebayo et al. (2018) model-parameter randomization check (mean Pearson correlation with random-init model `[PENDING]`).

## Known problems and what we did about them

- **Rare-class (`Shirt`) under-recall:** Because `Shirt` is only 3.8% of `train` and shares visual features with `T-shirt/top`, `Pullover`, and `Coat`, unmitigated models under-predict `Shirt` (SmallCNN: 0.215–0.310 recall; generated WGAN-GP shirts reached 0.345–0.375 vs. 0.545–0.595 for repeating real shirts).
- **Decision-layer reward gaming:** The REINFORCE policy trained on holdout achieved higher reward (0.8070–0.8143) than the confidence rule (0.7561) by deferring 29–31% of all listings (100% of predicted Shirts) and almost never calling ResNet-18 (0–1.7%).
- **Mitigation tried:** Holdout-fitted rare-class logit bias (`src/trust.py`). What it fixed: `[PENDING: Shirt recall gain]`. What it cost: `[PENDING: overall accuracy / Shirt precision change]`.

## What we do not know

- **Real-world seller photos:** Fashion-MNIST is centered, background-free 28×28 grayscale; real resale photos have cluttered backgrounds, varied lighting, and color.
- **Seed count:** Three seeds capture basic variance but cannot rule out tail failures on rare lighting or garment styles.
- **Hardware variance:** CPU latency varies substantially under background load (observed up to 1.7× variation on training time) and across different seller laptops.
