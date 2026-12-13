# Client brief and scope sign-off

Submit this file (one page) for approval before you build. After approval it does not change, except that you add
the results table at the end.

## Task and data

- Task: tag a garment's clothing category (10 classes) from a 28 by 28 grayscale photo, for a resale marketplace's photo-intake tool that runs on the seller's laptop.
- Dataset and source: Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017, arXiv:1708.07747), MIT licence, downloaded with `torchvision.datasets.FashionMNIST`. I pool the official 60,000 training and 10,000 test images into one pool of 70,000 and draw my own four splits from it with `four_way_split` (split seed 2026). The official test split is not used as such.
- Split sizes (train / holdout / val / test): 3,930 / 1,500 / 2,000 / 2,000. Per class: 420 / 150 / 200 / 200, except Shirt in train.
- Rare group: class 6, Shirt, capped at 150 of 3,930 training images (3.8%). It keeps its natural share in holdout, val and test (150, 200 and 200). It is the class most often confused with T-shirt/top, Pullover and Coat.
- Second group: low-contrast images. For each image I take the standard deviation of its pixels (scaled to [0, 1]). An image is low-contrast if that value is below the 20th percentile of the training split. The threshold is computed once on train by this rule; the number and the count of low-contrast validation images are added below when the split is drawn, and the rule itself does not change.
  - Computed by the rule above on December 7, when the splits were drawn: threshold 0.248092; 412 of the 2,000 validation images (20.6%) are low-contrast, 52 of them shirts (26.0% of the 200 validation shirts).
- Which split decides what. Train: model weights only, including the generator and the distillation student. Holdout: everything fitted on top of a trained model (temperature, decision-layer policy, confidence-rule thresholds, the mitigation's class bias, quantization calibration). Val: every choice between models, settings and candidates. Test: used once, at the end, on the shortlisted candidates only, after the recommendation is written down.

## Who the model serves

Sellers listing second-hand clothes, and the marketplace's moderation team. A Shirt tagged as a T-shirt or Pullover lands in the wrong search results, so its seller gets fewer views and sales; Shirts are the class most at risk because they are rare in training and look like three other classes. When the tool defers, the listing goes to a person on the moderation team, whose queue grows. The tool runs in the seller's browser-side app on an ordinary laptop, which is where the time and size limits below come from.

## Budget (fixed now, before any results)

| Constraint | Limit | Where it is measured |
|---|---|---|
| Time per input | median at most 2.0 ms and 95th percentile at most 5.0 ms | Intel Core i9-9980HK laptop CPU, one thread, batch of 1, 30 warm-up calls then 300 timed calls (`time_model`) |
| Model size | at most 4.0 MB | the saved `state_dict` file on disk, in whatever precision it is stored |
| Recall on the rare group (Shirt) | at least 0.60 | validation split (200 shirts) |
| Calibration | expected calibration error at most 0.05 (15 bins) | validation split, after any temperature fitted on holdout |
| Low-contrast gap | accuracy on low-contrast images no more than 5 points below the other images | validation split |

## Planned components

- Pretrained checkpoint: torchvision ResNet-18 with `ResNet18_Weights.IMAGENET1K_V1` (ImageNet-1k, 11.7 M parameters; He et al., 2016), adapted three ways: head only, LoRA on the convolutions, and full fine-tuning with learning rates that shrink with depth, plus the same network from random initialisation.
- Generative model: a class-conditional WGAN-GP trained on the training split only. It suits 28 by 28 grayscale images, trains on a CPU in minutes, and the Shirt class can borrow structure from T-shirt, Pullover and Coat. Generated shirts never enter holdout, val or test.
- Decision layer: three actions, `cheap` (the small model's answer), `expensive` (ResNet-18's answer) and `defer` (send to a person). First idea for the reward: +1 for a correct answer, -1 for a wrong one, worse for a wrong Shirt, a small cost for `expensive` and a larger fixed cost for `defer`. Trained with REINFORCE as a one-step contextual bandit on holdout. The reward is written down before the policy is trained, with how it could be gamed.

## What counts as done, and who owns what

| Piece | Done when | Owner |
|---|---|---|
| 1. Baseline, from-scratch model, ablation | Tuned softmax regression and a from-scratch CNN on three seeds each, and one recipe ablation (BatchNorm removed) on three seeds, compared on validation | Ranjay Salmon |
| 2. Adaptation | Head only, LoRA, full fine-tuning and random init, three seeds each, with trainable parameters and training time | Ranjay Salmon |
| 3. Generated data | Nothing added, real shirts repeated, and generated shirts, three seeds each, with quality and memorization checks | Ranjay Salmon |
| 4. Decision layer | The policy against always-cheap, always-expensive, always-defer, a tuned confidence rule and the best choice per input, three seeds | Ranjay Salmon |
| 5. Compression and cost | Distilled student and its label-only control, quantization at three settings, every candidate measured for size, time and peak memory | Ranjay Salmon |
| 6. Trust | Calibration, three corruptions, Grad-CAM with a randomisation check, a slice audit and one mitigation | Ranjay Salmon |
| 7. Decision | Every candidate against this budget on validation, the recommendation written, then the test split once | Ranjay Salmon |

## The two risks most likely to stop us

1. ResNet-18 fine-tuning is too slow on the laptop CPU at 64 by 64 inputs. Instead: 48 by 48 inputs and fewer epochs for all four adaptation variants alike, or one Colab T4 session for piece 2 only, with the device recorded for each run.
2. The conditional WGAN-GP does not produce recognisable shirts within 10 minutes of training. Instead: a conditional VAE with the same downstream comparison. A generator that does not help is still a result I report.

## Results against the budget (added at the end)

Measured on December 13. Time from the slower of two timing sessions on the laptop above (one thread, batch 1); data lines with the temperature and Shirt bias fitted on holdout; a line passes only if all three seeds pass it on validation. Full tables in `results/candidates_vs_budget.csv` and `results/test_once.csv`.

| Candidate | Median / p95 ms | Size MB | Shirt recall, val (3 seeds) | ECE, val (max) | Low-contrast gap, val (points) | Passes on val |
|---|---|---|---|---|---|---|
| Softmax regression | 0.017 / 0.025 | 0.03 | 0.635 to 0.69 | 0.041 | 16.7 to 17.5 | no |
| SmallCNN | 1.32 / 1.59 | 1.89 | 0.66 to 0.715 | 0.037 | 0.5 to 1.8 | yes |
| SmallCNN without BatchNorm | 1.03 / 1.39 | 1.88 | 0.66 to 0.685 | 0.053 | 2.9 to 4.7 | no |
| ResNet-18 head only, LoRA, random init | 8.52 to 9.35 / 9.15 to 11.04 | 44.8 | 0.29 to 0.47 | not fitted | 0.5 to 1.4 | no |
| ResNet-18 full fine-tuning | 9.51 / 10.61 | 44.8 | 0.695 to 0.725 | 0.016 | -1.6 to 0.1 | no |
| Distilled student (recommended) | 0.62 / 0.79 | 0.48 | 0.645 to 0.705 | 0.027 | 0.5 to 1.3 | yes |
| Label-only student | 0.63 / 0.78 | 0.48 | 0.595 to 0.665 | 0.026 | -1.0 to 0.8 | no |
| SmallCNN int8, three settings | 0.89 to 1.40 / 1.05 to 1.60 | 0.48 to 0.68 | 0.66 to 0.73 | 0.039 | 0.2 to 2.0 | yes |
| Distilled student int8, three settings | 0.66 to 0.75 / 0.78 to 1.16 | 0.13 to 0.18 | 0.64 to 0.705 | 0.026 | 0.1 to 1.3 | yes |

Recommended: the distilled student, seed 0, float32, temperature 1.54 and Shirt bias 1.5 from holdout. On test, used once: accuracy 0.890, shirt recall 0.675, shirt precision 0.614, ECE 0.025, low-contrast gap 1.1 points.
