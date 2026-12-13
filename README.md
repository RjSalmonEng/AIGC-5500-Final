# AIGC 5500 Final Project: Deployable Fashion-MNIST Garment Tagger

A deployable 10-class garment classifier for a resale marketplace's laptop photo-intake tool, evaluated end-to-end against a fixed latency, size, rare-class recall, calibration, and slice-fairness budget.

## The question and the recommendation

The client needs a garment classifier that runs on an ordinary laptop CPU (≤ 2.0 ms median, ≤ 5.0 ms p95, ≤ 4.0 MB on disk) while achieving ≥ 0.60 recall on the rare `Shirt` class, ≤ 0.05 ECE, and ≤ 5-point low-contrast accuracy gap. I recommend the **distilled student CNN** (117,626 parameters, 0.48 MB, 0.62 ms median per input on one thread) with a temperature and a Shirt logit bias fitted on holdout. It is one of eight candidates that pass all five budget lines on validation, the most accurate of them (0.892), and it passed every line again on the test split, used once (accuracy 0.890, shirt recall 0.675, ECE 0.025, low-contrast gap 1.1 points). What decides it is the Shirt bias: without it no small model finds more than 0.39 of shirts, and with it about one in three items tagged Shirt is something else, so a seller should confirm every tag.

## Data

- **Dataset:** Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017, MIT licence), automatically downloaded via `torchvision.datasets.FashionMNIST` when running `python run.py data` (data files are excluded from git via `.gitignore`).
- **Four disjoint splits (split seed 2026):** `train` (3,930; 420/class except `Shirt` capped at 150 = 3.8%), `holdout` (1,500; 150/class), `val` (2,000; 200/class), `test` (2,000; 200/class). The official Fashion-MNIST train/test division is not used as such: the 70,000 images are pooled and the four splits drawn from the pool with `four_way_split`.
- **Rare group:** Class 6 (`Shirt`, 3.8% of `train`).
- **Second group:** Low-contrast images (per-image pixel std < `0.248092`, the 20th percentile of `train`; 412/2,000 images in `val`).

## How to run

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests
jupyter nbconvert --to notebook --execute notebooks/final_project.ipynb --output executed.ipynb
```

Every piece can also be run on its own, in this order, and writes its tables to `results/` and its figures to `figures/`:

```
python run.py data                     # download Fashion-MNIST, draw the four splits, compute the low-contrast threshold
python run.py baseline; python run.py cnn; python run.py ablation
python run.py adapt_head_only; python run.py adapt_lora; python run.py adapt_full_finetune; python run.py adapt_random_init
python run.py generator; python run.py generator_memorization; python run.py generated_data
python run.py decide; python run.py decide_gaming
python run.py distill; python run.py quantization_accuracy
python run.py cost_session_1           # then wait at least 10 minutes with nothing else running
python run.py cost_session_2; python run.py cost_table
python run.py calibration_robustness; python run.py explanation_slices; python run.py mitigation
python run.py candidates_vs_budget
python run.py test_once                # refuses to run if results/test_once.json exists: the test split is used once
```

Run one training piece at a time: training uses 8 threads, and two jobs at once would make the reported training times meaningless. A full run takes about 5 hours on the laptop below, most of it the ResNet-18 tuning grids (1.5 to 3 hours) and the generator (55 minutes). The notebook calls the same functions; its `RUN_TIMING` switch is off by default so that rerunning it does not overwrite the committed timing files, and the test cell reads `results/test_once.json` instead of opening the test split again.

## Hardware and versions

- Intel Core i9-9980HK (8 cores, 2.4 GHz), 16 GB RAM, macOS 26.7.3, Python 3.12.13, torch 2.2.2 and torchvision 0.17.2 on the CPU. No GPU was used for anything. Versions of every package are pinned in `requirements.txt` (`pip freeze`).
- Training: 8 threads (`config.TRAIN_THREADS`). Training times on this laptop are not stable: the same random-init ResNet-18 run took 257, 443 and 386 seconds on three occasions (up to 1.7 times), so training seconds are comparable only to within that factor.
- Timing: one thread, batch 1 and batch 32, 30 warm-up calls then 300 timed calls, the ResNet resize and normalisation inside the timed call. Two sessions on December 13 (14:30 to 14:35 and 14:46 to 14:51), the second in reverse order on the same weights (SHA-256 checked), with nothing else running. The one-minute load average was 6.0 at the start of session 1 (just after other jobs had been stopped) and 2.2 at its end, and 3.1 and 3.0 for session 2. Session 2 was slower for most candidates, so the budget is checked against the slower session.
- Peak memory: growth in resident memory of a fresh process that loads the model and runs it. Models quantized with FX graph mode cannot be unpickled in torch 2.2, so for those the fresh process loads a TorchScript trace of the same model.

## What was tuned

The same effort for every model family: 4 learning rates by 2 weight decays (0 and 5e-4) = 8 runs on seed 0, scored on validation macro-F1; the winner is then trained on seeds 0, 1 and 2. AdamW, batch 64, 5% linear warm-up then cosine decay to zero. 20 epochs for the 28 by 28 models, 8 for every ResNet-18 variant (64 by 64 input). Full tables: `results/foundations_tuning.csv`, `results/adaptation_tuning.csv`, `results/distillation_tuning.csv`.

| Model | Learning-rate grid | Chosen learning rate, weight decay |
|---|---|---|
| Softmax regression | 3e-3, 1e-2, 3e-2, 1e-1 | 1e-1, 0 |
| SmallCNN | 3e-4, 1e-3, 3e-3, 1e-2 | 1e-3, 5e-4 |
| SmallCNN without BatchNorm | 3e-4, 1e-3, 3e-3, 1e-2 | 1e-2, 5e-4 |
| ResNet-18 head only | 1e-3, 3e-3, 1e-2, 3e-2 | 3e-2, 5e-4 |
| ResNet-18 LoRA (rank 8) | 3e-4, 1e-3, 3e-3, 1e-2 | 3e-3, 5e-4 |
| ResNet-18 full fine-tuning (head rate; lower layers scaled down) | 1e-4, 3e-4, 1e-3, 3e-3 | 3e-3, 5e-4 |
| ResNet-18 random init | 3e-4, 1e-3, 3e-3, 1e-2 | 1e-3, 0 |
| Label-only student | 3e-4, 1e-3, 3e-3, 1e-2 | 3e-3, 0 |
| Distilled student | 3e-4, 1e-3, 3e-3, 1e-2 | 1e-2, 0 |

Three choices sit at the top of their grid (softmax regression, head only, distilled student), so a wider grid might have helped those three. Not tuned: the distillation temperature (4) and weight (0.7), the LoRA rank, the generator, and the decision-layer reward, all fixed before their runs.

One known gap in piece 1: the initial weights of the softmax regression, SmallCNN and the no-BatchNorm ablation depended on what had run earlier in the same process (the model was built before its seed was set). The runs were not repeated; pieces 3 onward set the seed before building each model.

## Prediction (written before running piece 2)

What I knew when I wrote this: on validation the from-scratch SmallCNN scored 0.8700, 0.8785 and 0.8750 accuracy with shirt recall 0.215, 0.31 and 0.275; softmax regression scored 0.7435, 0.7575 and 0.7465; removing BatchNorm cost about 3.6 points. I had timed one 8-thread epoch of each ResNet-18 variant at 64 by 64 to check the CPU budget (full fine-tuning 31.2 s, head only 5.8 s, LoRA 10.9 s) and printed LoRA's trainable count (223,242 of 11,399,754). I had not measured the accuracy of any ResNet-18 variant.

**Ranking on validation accuracy:** full fine-tuning first, then LoRA, then random init, then head only.
- **Full fine-tuning** with layer-wise rates: 0.88 to 0.91, so level with or 1 to 3 points above SmallCNN. ImageNet features help with edges and textures, but these are 28 by 28 grayscale images blown up to 64 by 64, which look nothing like ImageNet photos, so I don't expect a large gain over a CNN built for this input.
- **LoRA (rank 8 on layer3 and layer4, plus the head):** 0.86 to 0.89, 1 to 2 points under full fine-tuning, because layer1 and layer2 stay frozen at ImageNet values that were not made for this input, and it trains only 2% of the network.
- **Random init**, same architecture and budget: 0.83 to 0.87. Eight epochs over 3,930 images is very little for 11 M parameters, so I expect pretraining to win by 2 to 5 points.
- **Head only:** 0.78 to 0.84, the lowest. The frozen ImageNet features of an upsampled grayscale garment separate Trouser, Bag and the shoes easily, but not the four upper-body classes.

**Shirt recall:** low for every variant, because the 150 training shirts sit next to 420 each of T-shirt, Pullover and Coat. I expect full fine-tuning highest at 0.30 to 0.45 and head only lowest at 0.10 to 0.25. No variant reaches the brief's 0.60.

**Training time:** per epoch I measured 5.8, 10.9 and 31.2 seconds, and random init should cost the same as full fine-tuning. Over 8 epochs I expect about 50, 90, 250 and 250 seconds, so head only about 5 times cheaper than full fine-tuning and LoRA about 3 times cheaper.

**Against piece 1:** the best ResNet-18 costs about 3.5 times SmallCNN's training time (250 s against 70 s) and has 24 times its parameters, for at most a few points. If full fine-tuning beats SmallCNN by less than the seed spread (about 1 point), I will say the pretrained network did not pay for itself here.

### How it turned out

| Variant | Predicted accuracy | Validation accuracy (3 seeds) | Shirt recall | Training seconds |
|---|---|---|---|---|
| Full fine-tuning | 0.88 to 0.91 | 0.8950 to 0.9025 | 0.57 to 0.605 | 263 to 294 |
| LoRA | 0.86 to 0.89 | 0.8795 to 0.8825 | 0.435 to 0.505 | 103 to 104 |
| Random init | 0.83 to 0.87 | 0.8560 to 0.8630 | 0.26 to 0.325 | 311 to 386 |
| Head only | 0.78 to 0.84 | 0.8370 to 0.8405 | 0.34 to 0.365 | 71 to 80 |

The ranking and every accuracy range were right, and pretraining beat random init by 4.0 points. Shirt recall was wrong: I expected 0.30 to 0.45 for full fine-tuning and no variant at 0.60, and full fine-tuning found 0.57 to 0.605, with one seed over the brief's line. Even head only (0.34 to 0.365) found more shirts than SmallCNN (0.215 to 0.31). Pretrained features help most on exactly the class with the least data. Full fine-tuning beat SmallCNN by 2.4 points, more than the seed spread, so by my own rule it paid for itself on accuracy, at about 3.8 times SmallCNN's training time (273 against 71 seconds) and, as piece 5 showed, about 7 times its inference time.

## Prediction (written before training the generator)

What I knew when I wrote this: SmallCNN (the model the downstream comparison retrains) has validation shirt recall 0.215, 0.31 and 0.275 with nothing added, while every other class sits much higher. Full fine-tuning of ResNet-18 reaches shirt recall 0.57 to 0.605, so better features alone move it a lot. I had written the conditional WGAN-GP and its gradient-penalty checks but had not trained it or sampled from it.

**Will the shirts be recognisable?** I expect the full-fine-tuned ResNet-18 (seed 0) to label 40% to 70% of the 270 generated shirts as Shirt, against its 0.57 recall on real validation shirts. The generator learns Shirt from only 150 examples, but it shares its layers with T-shirt, Pullover and Coat, so I expect shirt-shaped tops that often lack the collar and button line that separate a shirt from a pullover, and some will be labelled as those classes. Below 30% I switch to the conditional VAE, as the brief's risk 2 says.

**Memorization:** with 150 training shirts and 4,000 generator steps I expect few or no generated shirts closer to a training image than the 1st percentile of the validation-to-train distances, at most 3 of 270 (about 1%). I expect generated shirts to be less diverse than the real ones (mean pairwise distance 10% to 25% lower), because WGAN-GP at this size tends to smooth out rare details.

**Downstream shirt recall (SmallCNN, three seeds):**
- `none`: as in piece 1, about 0.21 to 0.31.
- `repeat` (the 150 real shirts sampled up to 420): 0.35 to 0.50. Seeing shirts as often as the other classes shifts the decision boundary towards Shirt, at the cost of 2 to 6 points of recall on T-shirt, Pullover and Coat.
- `generated` (270 generated shirts added): 0.30 to 0.50, about the same as `repeat`. The gain comes mostly from the class balance, which both conditions fix, not from new information. If generated shirts look like pullovers, they could even teach the classifier the wrong boundary and do worse than `repeat`.

So I expect generated shirts **not** to beat repeating the real ones by more than the seed spread (about 5 points of shirt recall at 200 validation shirts), and validation accuracy to move by less than 1 point in either condition.

### How it turned out

- **Recognisable:** the full-fine-tuned ResNet-18 labelled 179 of 270 generated shirts (66%) Shirt, inside my 40% to 70%, and 85 of them (31%) Coat. But the same judge labels 99% of an untrained generator's shapeless blobs Shirt, so this check says little: the judge calls anything vague and top-shaped a shirt.
- **Memorization:** no generated shirt was closer to a training image than the 1st percentile of the validation-to-train distances (0 of 270), as predicted. Their nearest training image is a Shirt for only 24% of them, and a Pullover for 40%.
- **Diversity:** wrong. Generated shirts are slightly more spread out than the real ones (mean pairwise distance 9.53 against 9.18), not 10% to 25% less.
- **Downstream (SmallCNN):** shirt recall 0.25 to 0.315 with nothing added, 0.345 to 0.375 with generated shirts, and 0.545 to 0.595 with the real shirts repeated. I was right that generated shirts would not beat repeating the real ones, but the gap is far larger than I expected (about 21 points, against a seed spread of about 5): repeating gained 28 points, more than my 0.35 to 0.50, and raised accuracy by 1.7 points, against my "less than 1 point". The generator added variety but not the right information: its shirts teach the classifier something between a shirt and a coat.

## Decision-layer reward (written before training the policy)

For each image the tool picks one of three actions: answer with the cheap model (SmallCNN, seed 0), pay for the expensive model (full-fine-tuned ResNet-18, seed 0), or defer to a person on the moderation team. The policy sees only the cheap model's output, because looking at the expensive model's answer already pays its cost. The reward, in `src/policy.py`:

| Action | Right answer | Wrong answer | Wrong answer on a true Shirt |
|---|---|---|---|
| cheap | +1 | -1 | -2 |
| expensive | +1 - 0.15 = 0.85 | -1.15 | -2.15 |
| defer | 0.5 | 0.5 | 0.5 |

Why these numbers: a wrong tag costs a seller views, and a missed Shirt is the error the client named, so it costs twice as much. Deferring is treated as correct but costs half a right answer, because someone on the moderation team has to look at it. The 0.15 for the expensive model is a guess at its time cost against the cheap one, fixed now and not tuned on any result.

State: the cheap model's 10 softmax probabilities, its top probability, the top-1 minus top-2 margin, the entropy, and the low-contrast flag, 14 numbers. The policy is trained on holdout and compared on validation.

**How it could be gamed**, and the check I will run after training:

1. Deferring everything scores 0.5 per image with no work done by the tool. A policy can look good by sending the moderation team everything it is unsure about. Check: the defer rate overall, next to always-defer and the tuned confidence rule.
2. Because of the shirt penalty, the policy can learn to defer every image the cheap model calls T-shirt, Shirt, Pullover or Coat. That "protects" shirt recall by giving the four hard classes to people. Check: the defer rate per class the cheap model predicted.
3. The 0.15 is a guess. A lower cost would make "always expensive" the best policy with no judgement at all. Check: the expensive-call rate, and whether the policy beats the tuned confidence rule by more than the spread over its three seeds. If it does not, I will say the policy learned nothing the two-threshold rule does not already do.

### How it turned out (checked after training)

On validation the policy's mean reward was 0.8143, 0.8070 and 0.8109 (seeds 0, 1, 2), against 0.7561 for the confidence rule tuned on holdout (answer cheap above 0.8, defer below 0.6, otherwise expensive), 0.6615 for always-cheap, 0.5970 for always-expensive, 0.5000 for always-defer and 0.9564 for the per-input best. It beats the rule by 0.055, more than its range over seeds (0.007). On the reward it was given, the policy is better. On the checks written before training, it won mostly through the second way of gaming:

- It defers 29% to 31% of validation images (the rule defers 9%, the per-input best 7%).
- It defers every image the cheap model calls Shirt (100% on all three seeds), 69% to 81% of those it calls Coat, and 51% to 61% of those it calls T-shirt or Pullover; 84% to 88% of what it defers is one of those four classes. The cheap model was right on 61% to 63% of the images the policy deferred, so many of them did not need a person.
- It almost never calls the expensive model (0% to 1.7% of images, the rule 11%). Deferring scores 0.5 for sure, while an expensive answer on an image the cheap model finds hard scores 0.85 or -1.15 to -2.15, so with this reward deferring is the safer bet. The shirt recall of 0.925 to 0.945 is mostly people tagging shirts, not the tool.

What I take from this: the policy learned the reward, not the job. The 0.5 for deferring is too generous for a moderation team that would see about 600 of every 2,000 listings. A client would have to put a price on a person's time before this policy could be trusted, and I did not change the reward after seeing the result. The time cost of the policy is low (1.07 to 1.23 ms expected per input against 2.14 ms for the rule) only because it hands the hard images to people instead of to the expensive model.

## Prediction (written before training the students)

What I knew when I wrote this: the teacher, full-fine-tuned ResNet-18 seed 0, has validation accuracy 0.8950 and shirt recall 0.57. SmallCNN (468,202 parameters, 1.88 MB saved) has 0.8700 to 0.8785 and shirt recall 0.215 to 0.31, trained with crop-and-flip augmentation. In piece 4 I timed both on one thread at batch 1: SmallCNN 1.07 ms median, ResNet-18 9.67 ms. I had written the student (SmallCNN's layout with half the channels, 117,626 parameters, 0.48 MB saved in float32) and the loss (T = 4, alpha = 0.7, neither tuned) and had not trained either student. Both students are trained without augmentation so they see identical inputs, start from the same weights at each seed, and get the same tuning effort as every other model (8 runs on seed 0, chosen on validation macro-F1).

- **Label-only student:** 0.83 to 0.86 validation accuracy, 1 to 4 points under SmallCNN, because it has a quarter of the parameters and no augmentation, so it will overfit 3,930 images. Shirt recall 0.10 to 0.30.
- **Distilled student:** 1 to 2 points above the label-only student (0.85 to 0.87), still under SmallCNN and well under the teacher. The teacher's soft targets say how much a shirt looks like a pullover or a T-shirt, which a hard label cannot, so I expect the largest gain on shirts: shirt recall 0.25 to 0.45. Not 0.60, so the student will not meet the brief on shirts by itself.
- **If the gain is smaller than the spread over the three seeds** (about 1 point of accuracy, about 5 points of shirt recall at 200 shirts), I will say distillation did not pay for itself here.
- **Size:** 0.48 MB for both, a quarter of SmallCNN and a hundredth of ResNet-18 (45 MB), well inside the 4 MB budget.
- **Time:** 0.4 to 0.7 ms per input on one thread, faster than SmallCNN's 1.07 ms but not four times faster, because at batch 1 the fixed cost of each layer call is a large part of the time.

### How it turned out

| | Predicted | Validation (3 seeds) |
|---|---|---|
| Label-only student accuracy | 0.83 to 0.86 | 0.8745, 0.8790, 0.8780 |
| Distilled student accuracy | 1 to 2 points above label-only | 0.8835, 0.8810, 0.8780 |
| Label-only shirt recall | 0.10 to 0.30 | 0.35, 0.385, 0.37 |
| Distilled shirt recall | 0.25 to 0.45, the largest gain | 0.32, 0.325, 0.32 |
| Size | 0.48 MB | 0.48 MB |
| Time per input, batch 1 | 0.4 to 0.7 ms | 0.49 to 0.63 ms |

I underestimated the small model: the label-only student is level with SmallCNN (0.8745) with a quarter of its parameters. Distillation gained 0 to 0.9 points of accuracy, within the seed spread, so by the rule I wrote it did not pay for itself on accuracy. On shirts it did the opposite of what I predicted: the distilled student finds fewer shirts (0.32 against 0.35 to 0.385). The teacher's soft targets spread a shirt's probability over T-shirt, Pullover and Coat, which teaches the student that shirts are ambiguous, not how to find them. After the holdout bias the two swap places: the distilled student reaches the shirt line on every seed (0.645 to 0.705) and is 0.5 points more accurate, while the label-only student's bias stops at 0.85 to 0.95 and its seed 2 misses the line (0.595), though it keeps higher shirt precision (0.65 to 0.71 against 0.62 to 0.65). That is why the distilled one is recommended.

## Recommendation (written on December 13 before the test split was used)

Every candidate against the five budget lines on validation, times from the slower of the two timing sessions, with the settings it would ship with (the temperature and the Shirt bias, both fitted on holdout, for the twelve shortlisted candidates; the four ResNet-18 variants other than full fine-tuning were not shortlisted, because they fail time and size, so they appear as trained). A line passes only if all three seeds pass it. Full table: `results/candidates_vs_budget.csv`.

| Candidate | Median / p95 ms, batch 1 | Size MB | Shirt recall (3 seeds) | ECE max | Low-contrast gap, points | Accuracy | Passes |
|---|---|---|---|---|---|---|---|
| softmax regression | 0.017 / 0.025 | 0.03 | 0.635, 0.68, 0.69 | 0.041 | 16.7 to 17.5 | 0.707 | no (gap) |
| SmallCNN | 1.32 / 1.59 | 1.89 | 0.66, 0.665, 0.715 | 0.037 | 0.5 to 1.8 | 0.880 | yes |
| SmallCNN without BatchNorm | 1.03 / 1.39 | 1.88 | 0.68, 0.685, 0.66 | 0.053 | 2.9 to 4.7 | 0.853 | no (ECE) |
| ResNet-18 head only, LoRA, random init | 8.52 to 9.35 / 9.15 to 11.04 | 44.8 | 0.29 to 0.47 (mean, no bias) | not fitted | 0.5 to 1.4 | 0.839 to 0.881 | no (time, size, shirts) |
| ResNet-18 full fine-tuning | 9.51 / 10.61 | 44.8 | 0.725, 0.705, 0.695 | 0.016 | -1.6 to 0.1 | 0.901 | no (time, size) |
| **Distilled student** | **0.62 / 0.79** | **0.48** | **0.705, 0.645, 0.68** | **0.027** | **0.5 to 1.3** | **0.892** | **yes** |
| Label-only student | 0.63 / 0.78 | 0.48 | 0.625, 0.665, 0.595 | 0.026 | -1.0 to 0.8 | 0.887 | no (shirts, seed 2) |
| SmallCNN int8, three settings | 0.89 to 1.40 / 1.05 to 1.60 | 0.48 to 0.68 | 0.66 to 0.73 | 0.039 | 0.2 to 2.0 | 0.877 to 0.880 | yes |
| Distilled student int8, three settings | 0.66 to 0.75 / 0.78 to 1.16 | 0.13 to 0.18 | 0.64 to 0.705 | 0.026 | 0.1 to 1.3 | 0.889 to 0.891 | yes |

Eight candidates pass all five lines. I recommend the **distilled student in float32, with temperature 1.51 to 1.54 and a Shirt bias of 1.25 to 1.5 (both from holdout)**. Among the eight it has the highest validation accuracy (0.892, against 0.877 to 0.891), it is the second smallest family (0.48 MB) and the fastest of the eight (0.62 ms median in the slower timing session, under a third of the budget), and its lowest shirt recall over the seeds, 0.645, is the same as or above the int8 versions of itself (0.64 to 0.655). Int8 would cut the file to 0.13 MB but saves no time here and the 4 MB budget gives no reason to take the extra conversion step. The weights I would ship are seed 0, named here before the test split is opened; the test reports all three seeds.

What the recommendation costs, which the client has to accept: the Shirt bias is what gets shirts over the line. Without it the student finds 0.32 of shirts. With it the student finds 0.645 to 0.705, but shirt precision falls from 0.88 to 0.62 to 0.65, so about one in three listings it tags Shirt is something else, and recall on T-shirt falls from 0.94 to 0.97 to 0.78 to 0.83 (Pullover and Coat lose 2 to 5 points). The margin on shirts is small: seed 1 is 4.5 points over the line on 200 validation shirts, about one standard error. The student also loses more than ResNet-18 when contrast is cut hard (0.36 accuracy at contrast 0.3 against 0.81), which matters because low-contrast photos are the second group: the gap on ordinary low-contrast validation images is under 1.5 points, but darker or washed-out photos than the ones in Fashion-MNIST would hurt it.

What would change it: a larger time or size budget (ResNet-18 full fine-tuning is the most accurate model, 0.901, and finds shirts without much bias, but is 4.8 times over the time budget and 11 times over the size budget), or a client who puts a lower value on shirt recall than on shirt precision, in which case the bias should be smaller and no candidate would meet 0.60.

## Results summary

The test split was used once, on December 13, after the recommendation above was committed (`results/test_once.csv`), for every shortlisted candidate and seed with the temperature and Shirt bias already fitted on holdout. Time and size do not depend on the split and are as in the table above.

| On test (2,000 images, 200 shirts, 20% low-contrast) | Accuracy | Shirt recall | Shirt precision | ECE | Low-contrast gap, points |
|---|---|---|---|---|---|
| **Distilled student, seed 0 (the recommendation)** | **0.890** | **0.675** | **0.614** | **0.025** | **1.1** |
| Distilled student, seeds 1 and 2 | 0.896, 0.893 | 0.650, 0.645 | 0.684, 0.645 | 0.021, 0.025 | -0.8, 1.2 |
| Distilled student int8, three settings, three seeds | 0.890 to 0.896 | 0.645 to 0.680 | 0.614 to 0.684 | 0.021 to 0.028 | -0.9 to 1.5 |
| SmallCNN and its int8 versions | 0.870 to 0.882 | 0.655 to 0.715 | 0.549 to 0.611 | 0.028 to 0.044 | 0.2 to 2.6 |
| Label-only student | 0.882 to 0.888 | 0.605 to 0.670 | 0.623 to 0.680 | 0.021 to 0.024 | -0.7 to 0.4 |
| ResNet-18 full fine-tuning (fails time and size) | 0.903 to 0.906 | 0.700 to 0.705 | 0.722 to 0.766 | 0.012 to 0.018 | -1.7 to -0.5 |

The recommended model passes every line on test as it did on validation, and for every candidate and seed test is within 2 points of validation on accuracy and within 5.5 points on shirt recall (11 shirts of 200). Two things changed from validation. The label-only student, which failed on validation because seed 2 found 0.595 of shirts, finds 0.605 to 0.670 on test; on 200 shirts one shirt is half a point, so that line sits inside the noise for it. And the SmallCNN without BatchNorm, which failed on validation on ECE (0.053), passes ECE on two of three test seeds and fails on seed 2 (0.050). Neither changes the recommendation, which was fixed before test was opened.

## Video presentation

TBD(video link): Humber OneDrive. Presenter: Ranjay Salmon. Length: TBD(mm:ss). Slides: `slides/AIGC5500_Final_Project_Slides.pdf`.

## Contributions

| Piece | Owner | Account |
|---|---|---|
| 1. Data, baseline and training foundations | Ranjay Salmon | `SalmonRanjay` |
| 2. Adaptation of a pretrained model | Ranjay Salmon | `SalmonRanjay` |
| 3. Generated data | Ranjay Salmon | `SalmonRanjay` |
| 4. Decision layer | Ranjay Salmon | `SalmonRanjay` |
| 5. Compression and cost | Ranjay Salmon (implementation and results); Ankit Yadav (first attempt, reviewed) | `SalmonRanjay`, `Yadavank02` |
| 6. Trust and the decision | Ranjay Salmon (implementation and results); Ankit Yadav (first attempt, reviewed) | `SalmonRanjay`, `Yadavank02` |

Ankit Yadav wrote a first implementation of pieces 5 and 6 (a smaller student, dynamic int8 quantization, temperature scaling, three corruptions, a Grad-CAM randomisation check and a Shirt bias) with unit tests, merged on December 13. On review it did not match the experiments already run: its student was a different network (24,170 parameters) from the one trained, its randomisation check counted empty maps as zero correlation, which pulls the mean toward a pass, and its Shirt bias ignored the temperature. The committed results come from the implementation in `src/compress.py` and `src/trust.py`; his tests were kept and rewritten against it (`tests/test_compress_and_trust.py`).

## References and things we did not write

- Xiao, H., Rasul, K. and Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747. The dataset (MIT licence), downloaded with `torchvision.datasets.FashionMNIST`.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. CVPR. ResNet-18, used through `torchvision.models.resnet18` with the `ResNet18_Weights.IMAGENET1K_V1` checkpoint (torchvision, BSD licence).
- Hu, E. J. et al. (2021). LoRA: low-rank adaptation of large language models. arXiv:2106.09685. The low-rank update in `src/models.py`, applied here to convolutions.
- Gulrajani, I. et al. (2017). Improved training of Wasserstein GANs. NeurIPS. The gradient-penalty critic loss in `src/generate.py`.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8. REINFORCE, for the decision layer in `src/policy.py`.
- Hinton, G., Vinyals, O. and Dean, J. (2015). Distilling the knowledge in a neural network. arXiv:1503.02531. The distillation loss in `src/compress.py`.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML. Temperature scaling in `src/trust.py`.
- Selvaraju, R. R. et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. ICCV. Grad-CAM in `src/trust.py`.
- Adebayo, J. et al. (2018). Sanity checks for saliency maps. NeurIPS. The model-randomisation check.
- PyTorch quantization (`torch.ao.quantization`, dynamic and FX graph mode static) from the PyTorch 2.2 documentation.
- The AIGC 5500 final-project starter: `src/utils.py` (timing, peak memory, ECE, splits, `save_table`), `tests/test_utils.py`, and the templates of `BRIEF.md`, `MODEL_CARD.md` and the notebook. `src/utils.py` is unchanged; `src/compress.py` reuses its peak-memory script with `torch.jit.load` for FX-quantized models.
- Ankit Yadav's first implementation of pieces 5 and 6 and its tests (see Contributions).
