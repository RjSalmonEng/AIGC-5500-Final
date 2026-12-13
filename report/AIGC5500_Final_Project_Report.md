# A garment tagger for a laptop: is there a model that meets the client's budget?

AIGC 5500 Advanced Deep Learning, final project. Ranjay Salmon (N10039663), with Ankit Yadav. December 13, 2026. Repository: `github.com/RjSalmonEng/AIGC-5500-Final`. Every number below is copied from a file in `results/`.

## 10 Brief and data

**The client.** A second-hand clothing marketplace wants its photo-intake tool, which runs on the seller's own laptop, to suggest one of ten clothing categories for each photo. The budget was fixed in `BRIEF.md` on December 7 (commit `a7a22ca`), before any model was trained:

| Constraint | Limit | Measured on |
|---|---|---|
| Time per input | median at most 2.0 ms, 95th percentile at most 5.0 ms | Intel i9-9980HK, one thread, batch 1 |
| Model size | at most 4.0 MB | saved `state_dict` on disk |
| Shirt recall (rare group) | at least 0.60 | validation, 200 shirts |
| Calibration | ECE at most 0.05 (15 bins) | validation, after a temperature fitted on holdout |
| Low-contrast gap | at most 5 points below the other images | validation |

**Data.** Fashion-MNIST (Xiao et al., 2017): 70,000 grayscale 28 by 28 images of ten garment classes, MIT licence. I pooled the official train and test files and drew four splits with seed 2026: train 3,930, holdout 1,500, validation 2,000, test 2,000. To make Shirt the rare group, it is capped at 150 of the 3,930 training images (3.8%); every other class has 420. Shirt is the class most often confused with T-shirt, Pullover and Coat, and in this business a shirt tagged as a T-shirt lands in the wrong search results. The second group is low-contrast photos: images whose pixel standard deviation is below 0.248092, the 20th percentile of train. That is 412 of 2,000 validation images, 52 of them shirts.

**Which split decides what.** Train fits weights. Holdout fits everything placed on top of a trained model (temperature, decision policy, thresholds, the Shirt bias, quantization calibration). Validation chooses between models. Test was used once, on December 13, after the recommendation had been committed (`1be3e5e` before `990ca0e`).

**Protocol.** Every model family got the same tuning: 4 learning rates by 2 weight decays on seed 0, scored on validation macro-F1, and then the winner was trained on seeds 0, 1 and 2. Every number is reported for all three seeds. All training ran on the laptop CPU with 8 threads. Training times on this laptop varied by up to 1.7 times between identical runs, so they are rough.

## 11 Baseline and training foundations

The baseline is softmax regression on the pixels (7,850 parameters). The from-scratch model is SmallCNN: four 3 by 3 convolutions (32, 32, 64, 64 channels) with BatchNorm and ReLU, two max-pools, and a 128-unit hidden layer (468,202 parameters, 1.89 MB). The recipe was AdamW with 5% linear warm-up and cosine decay to zero; BatchNorm after every convolution; dropout 0.3 twice plus weight decay and crop-and-flip augmentation, because 3,930 images is small for half a million parameters; and 20 epochs at batch 64. The ablation removes BatchNorm and re-tunes the learning rate on the same grid, since removing BatchNorm changes the stable range.

| Model | Validation accuracy (seeds 0, 1, 2) | Shirt recall | Low-contrast / other accuracy (seed 0) |
|---|---|---|---|
| Softmax regression | 0.7435, 0.7575, 0.7465 | 0.200, 0.245, 0.150 | 0.675 / 0.761 |
| SmallCNN | 0.8700, 0.8785, 0.8750 | 0.215, 0.310, 0.275 | 0.869 / 0.870 |
| SmallCNN without BatchNorm | 0.8445, 0.8345, 0.8395 | 0.125, 0.020, 0.055 | 0.835 / 0.847 |

SmallCNN beats the baseline by 12.5 points. Removing BatchNorm costs 3.5 points of accuracy, and most of the shirts: without BatchNorm the network almost never predicts the rare class. Even SmallCNN finds under a third of the shirts, so from the first piece Shirt is the problem. One flaw I did not rerun: in this piece the models were built before their seed was set, so their initial weights depended on what ran before them in the same process. From piece 3 onward each model is built after its seed.

## 12 Adaptation

ResNet-18 pretrained on ImageNet (He et al., 2016), with inputs resized to 64 by 64 and repeated to three channels, was adapted three ways and compared with the same network from random initialisation. Each variant had 8 epochs and the same tuning grid size.

| Variant | Trainable parameters | Validation accuracy (3 seeds) | Shirt recall | Training seconds |
|---|---|---|---|---|
| Head only | 5,130 | 0.8370 to 0.8405 | 0.34 to 0.365 | 71 to 80 |
| LoRA, rank 8 on layer3 and layer4 (Hu et al., 2021) | 223,242 | 0.8795 to 0.8825 | 0.435 to 0.505 | 103 to 104 |
| Full fine-tuning, learning rates shrinking with depth | 11.2 M | 0.8950 to 0.9025 | 0.57 to 0.605 | 263 to 294 |
| Random init, full training | 11.2 M | 0.8560 to 0.8630 | 0.26 to 0.325 | 311 to 386 |

I wrote a prediction before running this piece. The ranking and all four accuracy ranges came out as predicted, and pretraining beat random init by 4.0 points. I was wrong about shirts. I expected at most 0.45 and no variant at 0.60. Full fine-tuning found 0.57 to 0.605, and even the frozen features (head only) found more shirts than SmallCNN. Pretrained features help most on the class with the least data. Full fine-tuning beat SmallCNN by 2.4 points, more than the seed spread, for about 3.8 times the training time. It is also, as piece 5 shows, 7 times slower at inference and 24 times larger, which is what rules it out.

![Validation accuracy against training seconds for the four variants, one marker per seed.](../figures/adaptation_accuracy_vs_cost.png)

## 13 Generated data

A class-conditional WGAN-GP (Gulrajani et al., 2017) was trained on the training split only: 4,000 generator steps with 5 critic steps each, 55 minutes on the CPU. It generated 270 shirts, enough to bring Shirt up to 420. The generated shirts never enter holdout, validation or test. The checks:

- **Recognisable:** the full-fine-tuned ResNet-18 labels 179 of 270 (66%) Shirt and 85 (31%) Coat. This check is weak: the same judge labels 99% of an untrained generator's blobs Shirt.
- **Memorization:** none of the 270 is closer to a training image than the 1st percentile of validation-shirt-to-train distances. The nearest training image is a Shirt for only 24% of them, and a Pullover for 40%.
- **Diversity:** mean pairwise pixel distance 9.53, against 9.18 among the 150 real training shirts.
- **Quality:** Fréchet distance in SmallCNN features to the validation shirts is 30.4, against 213.9 for the real training shirts. With 150 and 200 images this distance is dominated by noise, so I do not read much into it.

Downstream, SmallCNN was retrained three ways on three seeds:

| Training set | Validation accuracy | Shirt recall | T-shirt recall (mean) |
|---|---|---|---|
| Nothing added (150 shirts) | 0.8695 to 0.877 | 0.25 to 0.315 | 0.937 |
| Real shirts repeated up to 420 | 0.885 to 0.896 | 0.545 to 0.595 | 0.870 |
| 270 generated shirts added | 0.877 to 0.880 | 0.345 to 0.375 | 0.915 |

Generated shirts helped (+7 points of shirt recall) but repeating the 150 real shirts helped four times as much (+28 points, and +1.7 points of accuracy, for 7 points of T-shirt recall). I had predicted that generated shirts would not beat repetition. I had not predicted that they would be this much worse. The generator learned something between a shirt and a coat, and the classifier learned that boundary from it. **This is a negative result: generated data is not worth its 55 minutes here, and the fix for the rare class is balance, not new images.** No later piece uses generated data.

![Generated samples, six per class; the Shirt column is the rare class.](../figures/generated_samples.png)

## 14 Decision layer

For each photo a policy chooses among three actions: the cheap model's answer (SmallCNN), the expensive model's answer (full-fine-tuned ResNet-18), or defer to a person on the moderation team. The reward was written and committed before training (`e42fc95`): +1 for a right answer, -1 for a wrong one, -2 for a wrong one on a true Shirt, 0.15 off for the expensive model, and a flat 0.5 for deferring. The policy is a small network on 14 features of the cheap model's output, trained with REINFORCE (Williams, 1992) as a one-step bandit on holdout, three seeds.

| Rule, on validation | Mean reward | Defer rate | Expensive rate | Expected ms per input |
|---|---|---|---|---|
| Always cheap | 0.6615 | 0 | 0 | 1.07 |
| Always expensive | 0.5970 | 0 | 1 | 10.73 |
| Always defer | 0.5000 | 1 | 0 | 1.07 |
| Confidence rule, thresholds tuned on holdout | 0.7561 | 0.09 | 0.11 | 2.14 |
| REINFORCE policy (seeds 0, 1, 2) | 0.8143, 0.8070, 0.8109 | 0.29 to 0.31 | 0 to 0.017 | 1.07 to 1.23 |
| Best action per input (upper bound) | 0.9564 | 0.07 | 0.06 | 1.66 |

The policy beats the tuned rule by 0.055, more than its spread over seeds. But the gaming checks I wrote down before training show how. It defers 29% to 31% of all listings and every image the cheap model calls Shirt, and 84% to 88% of what it defers is one of the four upper-body classes. It almost never calls the expensive model, because a sure 0.5 beats a gamble on a hard image. The cheap model was already right on 61% to 63% of the deferred images. **The policy learned the reward, not the job**: a moderation team would see about 600 of every 2,000 listings. The reward was not changed after seeing this, and the decision layer is not part of the recommendation.

## 15 Compression and cost

**Distillation.** The student is SmallCNN's layout with half the channels (117,626 parameters, 0.48 MB). It was trained two ways with the same tuning, seeds and no augmentation. One is distilled from the full-fine-tuned ResNet-18 (Hinton et al., 2015; T = 4, weight 0.7 on the soft targets, neither tuned). The other, the control, is trained on labels only. Validation accuracy was 0.8835, 0.8810 and 0.8780 distilled, against 0.8745, 0.8790 and 0.8780 label-only. That is within the seed spread, so by my own rule distillation did not pay for itself on accuracy. On shirts it went the other way from my prediction: 0.32 to 0.325 distilled against 0.35 to 0.385 label-only. The teacher's soft targets spread a shirt's probability over its three look-alikes.

**Quantization** (PyTorch 2.2, x86 engine) was applied at three settings to SmallCNN and to the distilled student: dynamic int8 on the linear layers, and static int8 with per-tensor or per-channel weights, calibrated on 512 holdout images. Every converted model was checked to contain quantized modules. Accuracy moved by at most 0.7 points (SmallCNN static) and by under 0.2 points for the student.

**Cost.** Every candidate was timed in two sessions on December 13, the second at least 10 minutes after the first, in reverse order, on the same weights (SHA-256 checked). The budget uses the slower session.

| Candidate | Size MB | Median ms (session 1 / 2) | p95 ms (slower) | Peak MB | Accuracy |
|---|---|---|---|---|---|
| Softmax regression | 0.03 | 0.016 / 0.017 | 0.025 | 1.7 | 0.749 |
| SmallCNN | 1.89 | 1.03 / 1.32 | 1.59 | 6.4 | 0.875 |
| ResNet-18 (four variants) | 44.8 | 7.1 to 7.2 / 8.5 to 9.5 | 9.1 to 11.0 | 107 | 0.839 to 0.899 |
| Distilled student | 0.48 | 0.50 / 0.62 | 0.79 | 2.8 | 0.881 |
| Label-only student | 0.48 | 0.49 / 0.63 | 0.78 | 3.2 | 0.877 |
| SmallCNN int8 (3 settings) | 0.48 to 0.68 | 0.74 to 1.12 / 0.89 to 1.40 | 1.05 to 1.60 | 5.6 to 10.2 | 0.868 to 0.874 |
| Student int8 (3 settings) | 0.13 to 0.18 | 0.53 to 0.58 / 0.66 to 0.75 | 0.78 to 1.16 | 4.0 to 9.1 | 0.879 to 0.881 |

Every ResNet-18 misses the time budget by 4 to 5 times and the size budget by 11 times. Everything else fits. Int8 shrinks the student to 0.13 MB but saves no time at batch 1, where each layer's fixed call cost dominates. Static-quantized models also use more peak memory, because they load through TorchScript.

![Validation accuracy against median time per input (slower session), with the 2.0 ms budget.](../figures/accuracy_vs_latency.png)

## 16 Trust

The shortlist, named before this step, was every candidate inside the time and size budgets (eleven), plus full-fine-tuned ResNet-18 as the accuracy reference.

**Calibration.** A temperature fitted on holdout (Guo et al., 2017) brought validation ECE from 0.031 to 0.116 down to 0.010 to 0.045 for every candidate and seed. The temperature was 1.3 for SmallCNN, 1.5 for the distilled student and ResNet-18, 1.8 for the label-only student and 2.1 for softmax regression.

**Corruption and shift**, as validation accuracy, mean of three seeds, at the strongest setting:

| Candidate | Clean | Noise, std 0.3 | Blur, sigma 1.5 | Contrast cut to 30% | Rotate 15 degrees, shift 2 px |
|---|---|---|---|---|---|
| SmallCNN | 0.874 | 0.259 | 0.486 | 0.210 | 0.820 |
| Distilled student | 0.881 | 0.297 | 0.590 | 0.355 | 0.798 |
| Label-only student | 0.877 | 0.288 | 0.661 | 0.600 | 0.769 |
| ResNet-18 full fine-tuning | 0.899 | 0.281 | 0.713 | 0.813 | 0.867 |

Contrast loss is where the models differ most, and it bears directly on the second group. The small models lose half their accuracy or more when contrast is cut to 30%, while ResNet-18 loses 9 points. Strong noise breaks every model, and it makes ResNet-18 call nearly everything Shirt (shirt recall 0.99).

![Accuracy under each corruption and severity.](../figures/robustness.png)

**Explanation.** Grad-CAM (Selvaraju et al., 2017) on the last convolutional block was computed for 100 validation images. It was then computed again after re-initialising every layer (Adebayo et al., 2018). The pass condition, written before the run: mean Spearman correlation between trained and randomised maps below 0.5. Every model passed (-0.13 to 0.01). For 13 to 38 of the 100 images one map was empty after the ReLU; those images were left out of the mean rather than counted as zero, which would have pulled the mean toward a pass. The check shows the maps depend on the learned weights. It does not show they point at what a person would look at, so I use no Grad-CAM figure as an argument.

**Slice audit.** On validation, shirt recall without any fix is 0.02 to 0.39 for every small model and 0.57 to 0.61 for ResNet-18. The missed shirts go to Coat, T-shirt and Pullover in roughly equal parts. The low-contrast gap is under 2 points for every model except softmax regression (8 to 10 points) and the no-BatchNorm CNN (up to 5.1 points).

**Mitigation.** I added a bias to the Shirt logit after the temperature. It is the smallest value on a 0.05 grid that brings holdout shirt recall to 0.65, a margin above the 0.60 line. For the distilled student it was 1.25 to 1.5. On validation it fixed shirt recall: 0.32 became 0.645 to 0.705. What it cost: shirt precision fell from 0.88 to 0.62 to 0.65, T-shirt recall from 0.94 to 0.97 to 0.78 to 0.83, Pullover and Coat recall by 2 to 5 points, and ECE rose by about 0.01 (to 0.023 to 0.027). Accuracy rose by about a point, because more shirts are won back than other items lost.

## 17 The decision

On validation, with each candidate's final settings and time from the slower session, I required all three seeds to pass each line. Eight candidates pass all five: SmallCNN and its three int8 versions, and the distilled student and its three int8 versions.

- Softmax regression fails on the low-contrast gap (17 points).
- The no-BatchNorm CNN fails on ECE (0.053).
- The label-only student fails on shirts, with seed 2 at 0.595.
- Every ResNet-18 fails on time and size.

**Recommendation, committed before test was opened:** the distilled student in float32, seed 0, with a temperature of 1.54 and a Shirt bias of 1.5, both from holdout. Among the eight it is the most accurate (0.892) and the fastest (0.62 ms median), at 0.48 MB. Its weakest seed's shirt recall (0.645) is at least as high as its int8 versions'. Int8 would save file size the budget does not need.

**Test, used once**, for every shortlisted candidate and seed with settings from holdout (`results/test_once.csv`):

| On test | Accuracy | Shirt recall | Shirt precision | ECE | Low-contrast gap |
|---|---|---|---|---|---|
| Distilled student, seed 0 (recommended) | 0.890 | 0.675 | 0.614 | 0.025 | 1.1 |
| Distilled student, seeds 1 and 2 | 0.896, 0.893 | 0.650, 0.645 | 0.684, 0.645 | 0.021, 0.025 | -0.8, 1.2 |
| ResNet-18 full fine-tuning (fails time and size) | 0.903 to 0.906 | 0.700 to 0.705 | 0.722 to 0.766 | 0.012 to 0.018 | -1.7 to -0.5 |

The recommendation holds on test. For every candidate and seed, test was within 2 points of validation on accuracy and within 5.5 points (11 shirts) on shirt recall. The label-only student, which failed on validation by half a point of shirt recall, passes on test: on 200 shirts that line sits inside the noise.

## 18 Limitations

- **The data is not the product's data.** Fashion-MNIST is centred grayscale garments on black. Nothing here says how the model does on a seller's phone photo, and the contrast results suggest darker or washed-out photos would hurt it badly.
- **The shirt line is met by a bias, with little margin.** Seed 1's 0.645 on validation is about one standard error above 0.60. About one in three Shirt tags is wrong, at the expense of T-shirt recall. The client has not priced that trade, and a seller must confirm every tag.
- **Three seeds and 200 shirts per split** cannot rule out a worse seed or a worse sample of shirts.
- **Timing is from one laptop and one day.** The two sessions differed by up to 30% for some models, and training times varied by 1.7 times. The 3.2 times headroom on the median should cover ordinary laptops, but that was not measured.
- **Choices fixed before results** (distillation settings, the reward, the 0.65 bias target) were not tuned. Three learning rates sat at the edge of their grids.
- **The decision layer was gamed**, and I report it as built rather than fixing the reward after seeing the result.
- **Piece 1's initial weights** depended on process history, as noted in section 11.

## 19 Contributions and references

**Contributions.** Ranjay Salmon owned pieces 1 to 4. Ranjay also wrote the implementation behind every result of pieces 5 and 6, the decision, the README, the model card and this report. Ankit Yadav wrote a first implementation of pieces 5 and 6 with unit tests. It was reviewed at the merge on December 13 and did not match the experiments already run: its student was a different network, and its randomisation check counted empty maps as zero. So the results come from the other implementation, and his tests were kept and rewritten against it.

**References.**

- Xiao, Rasul and Vollgraf (2017). Fashion-MNIST. arXiv:1708.07747.
- He, Zhang, Ren and Sun (2016). Deep residual learning for image recognition. CVPR. The ResNet-18 ImageNet weights come from torchvision.
- Hu et al. (2021). LoRA: low-rank adaptation of large language models. arXiv:2106.09685.
- Gulrajani et al. (2017). Improved training of Wasserstein GANs. NeurIPS.
- Williams (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8.
- Hinton, Vinyals and Dean (2015). Distilling the knowledge in a neural network. arXiv:1503.02531.
- Guo, Pleiss, Sun and Weinberger (2017). On calibration of modern neural networks. ICML.
- Selvaraju et al. (2017). Grad-CAM. ICCV.
- Adebayo et al. (2018). Sanity checks for saliency maps. NeurIPS.
- PyTorch 2.2 quantization documentation.
- The AIGC 5500 final-project starter (`src/utils.py`, `tests/test_utils.py` and the templates).
