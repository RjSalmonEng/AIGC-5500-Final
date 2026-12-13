# Model card: distilled student CNN for garment tagging (seed 0, float32, temperature and Shirt bias)

Ranjay Salmon, AIGC-5500 final project, December 2026. Every number below is from `results/` in this repository.

## Intended use

The photo-intake tool of a second-hand clothing marketplace. A seller uploads a photo of one garment, and the model suggests one of the ten Fashion-MNIST categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). The seller sees the suggestion and can change it before the listing is published. The model runs on the seller's own laptop CPU, one photo at a time. The predicted probabilities are calibrated (see below), so the tool can show the suggestion with its confidence or ask the seller to choose when the top probability is low.

## Not intended for

- **Choosing a category without a person.** About one in three items this model tags Shirt is something else (shirt precision 0.61 on test), mostly T-shirts, pullovers and coats. That cost was accepted to find two thirds of the shirts. A listing pipeline with no seller check would put those items in the wrong search results.
- **Real photos of clothes.** The model was trained and tested only on Fashion-MNIST: 28 by 28 grayscale images, one garment, centred, on a black background. A phone photo of a shirt on a bed is a different kind of input, and nothing here measures how the model does on one.
- **Anything about the people selling or wearing the clothes.** The data has no personal attributes, and the model must not be used to infer any.
- **Very dark, washed-out or noisy photos.** Accuracy falls from 0.88 to 0.36 when contrast is cut to 30%, and to 0.30 with strong noise (below).

## Data

Fashion-MNIST (Xiao, Rasul and Vollgraf, 2017; MIT licence), downloaded with `torchvision`. I pooled the official 70,000 images and drew four splits with seed 2026: train 3,930, holdout 1,500, validation 2,000, test 2,000. Every class has 420 training images except Shirt, which is capped at 150 (3.8% of train) to make it the rare group. Shirt keeps its natural share in the other splits (200 in validation and in test).

The second group is low-contrast images: those whose pixel standard deviation is below 0.248092, the 20th percentile of the training split. That gives 412 of the 2,000 validation images, 52 of them shirts.

Train fits the weights only. Holdout fits the temperature and the Shirt bias. Validation chose between every model and setting. Test was used once, after the recommendation was committed.

The data does not cover colour, backgrounds, several garments in one photo, people wearing the clothes, or anything outside the ten classes. A photo of a scarf would still get one of the ten labels.

## Model

A small CNN: four 3 by 3 convolutions (16, 16, 32 and 32 channels, each with BatchNorm and ReLU) with max pooling after the second and fourth, then a 64-unit hidden layer and the 10-way output, with dropout 0.3. It is SmallCNN's layout with half the channels: 117,626 parameters, a 0.48 MB `state_dict` in float32.

The student was trained from scratch on the training split by knowledge distillation from a teacher, ResNet-18 pretrained on ImageNet and fully fine-tuned on this training split (seed 0). The loss is 0.7 times the KL divergence to the teacher's softened outputs (T = 4, multiplied by T squared), plus 0.3 times cross-entropy on the labels; neither number was tuned. Learning rate 0.01 and weight decay 0 were chosen on validation macro-F1 from 8 settings on seed 0. Training used no augmentation and took 30 seconds on the laptop.

After training, the logits are divided by a temperature of 1.538, fitted on holdout. Then 1.5 is added to the Shirt logit: the smallest value on a 0.05 grid that brings holdout shirt recall to at least 0.65.

## Performance

Three seeds, each trained from the same teacher. Seed 0 is the model I recommend, named before test was opened.

| | Validation, seed 0 | Validation, seeds 0 to 2 | Test, seed 0 | Test, seeds 0 to 2 |
|---|---|---|---|---|
| Accuracy | 0.894 | 0.890 to 0.894 | 0.890 | 0.890 to 0.896 |
| Shirt recall (rare group) | 0.705 | 0.645 to 0.705 | 0.675 | 0.645 to 0.675 |
| Shirt precision | 0.616 | 0.616 to 0.645 | 0.614 | 0.614 to 0.684 |
| Low-contrast accuracy minus the rest, points | 1.3 | 0.5 to 1.3 | 1.1 | -0.8 to 1.2 |

Without the Shirt bias (temperature only), the same model on validation has accuracy 0.878 to 0.884, shirt recall 0.32 to 0.325 and shirt precision 0.88 to 0.89.

## Cost

All timings are on an Intel Core i9-9980HK (2.4 GHz, 8 cores), 16 GB RAM, macOS 26.7, Python 3.12.13 and torch 2.2.2 on the CPU, with one thread. Each measurement is 30 warm-up calls and then 300 timed calls, in two sessions 10 minutes apart on the same weights (SHA-256 checked). Nothing else was running.

| | Session 1 | Session 2 |
|---|---|---|
| Median ms per input, batch 1 | 0.505 | 0.620 |
| 95th percentile ms, batch 1 | 0.792 | 0.743 |
| Median ms per batch of 32 | 7.8 | 10.0 |

A fresh process that loads the model and runs it on one input grows its resident memory by 2.8 MB at peak above a process that has only started torch (weights included). The temperature and the bias add two arithmetic operations.

## Calibration, robustness and explanation

**Calibration.** Before the temperature, validation ECE (15 bins) was 0.046 to 0.049. After it, ECE was 0.016. Adding the Shirt bias raises ECE to 0.023 to 0.027 on validation and 0.025 on test, inside the 0.05 budget.

**Robustness.** Validation accuracy, mean of the three seeds, temperature only:

| Corruption | Mild | Medium | Strong |
|---|---|---|---|
| None | 0.881 | | |
| Gaussian noise (std 0.1, 0.2, 0.3) | 0.806 | 0.505 | 0.297 |
| Gaussian blur (sigma 0.5, 1.0, 1.5) | 0.869 | 0.760 | 0.590 |
| Contrast cut to 70%, 50%, 30% | 0.804 | 0.607 | 0.355 |

A shift (rotation up to 15 degrees plus up to 2 pixels of translation) gives 0.798. The full-fine-tuned ResNet-18 holds up much better under contrast cuts (0.81 at 30%), the label-only student somewhat better (0.60), and the student is no worse than the others under noise. Blur takes shirt recall to almost zero at sigma 1.5, so blurred shirts are called something else.

**Explanation.** Grad-CAM on the last convolutional block, for 100 validation images, passed the model-randomisation check (Adebayo et al., 2018). The mean Spearman correlation between the maps from the trained model and from a re-initialised copy was -0.13, against a pass line of 0.5 written before the run. So the maps do depend on what the model learned. For 37 of the 100 images one of the two maps was all zero after the ReLU; those images were left out of the mean. That is more than the 13 to 18 for SmallCNN and ResNet-18, so the student's maps are often empty. The check says the maps are not just edge detectors. It does not say they show what a person would look at.

## Known problems and what we did about them

- **Shirts.** As trained, the student finds 0.32 of validation shirts. They go to Coat (51), T-shirt (50) and Pullover (26) out of 200. Distillation did not help here: the label-only student found 0.35 to 0.385.
  - **Mitigation:** the Shirt logit bias, fitted on holdout.
  - **What it fixed:** shirt recall reached 0.645 to 0.705 on validation and 0.645 to 0.675 on test.
  - **What it cost:** shirt precision fell from 0.88 to 0.61 to 0.65. T-shirt recall fell from 0.94 to 0.97 to 0.78 to 0.83, and Pullover and Coat lost 2 to 5 points. ECE rose by about 0.01.
  - Accuracy rose by about a point, because there are more shirts to win back than other items to lose.
- **Low contrast.** The gap on ordinary low-contrast images is small (0.5 to 1.5 points), but shirt recall on low-contrast shirts before the bias is higher than on the rest (0.46 to 0.48 against 0.32 overall). The real weakness is stronger contrast loss than Fashion-MNIST contains (above). I did not try to fix it. Contrast augmentation in training is the obvious next step.
- **The decision layer is not part of this model.** The REINFORCE policy of piece 4 earned more reward than a confidence rule (0.807 to 0.814 against 0.756) by deferring 29 to 31% of all listings, every predicted Shirt among them, and almost never calling ResNet-18. It learned the reward, not the job, so it is not recommended with this model.
- **Margin.** Seed 1's 0.645 shirt recall on validation is 4.5 points above the line, about one standard error on 200 shirts. The line could be missed on a new sample of shirts.

## What we do not know

- How the model does on real seller photos, or on any image unlike Fashion-MNIST.
- Whether a seller corrects a wrong Shirt tag, and what a wrong tag costs a seller in views or sales. The bias trades T-shirt, Pullover and Coat accuracy for Shirt recall, and the client has not priced that trade.
- Time on the client's laptops. These timings are from one laptop, and the laptop also showed training times that varied up to 1.7 times between identical runs. The slower session's median is 3.2 times under the 2.0 ms budget, which should cover ordinary laptops, but that is not measured.
- Whether the shirt numbers hold with more than 200 test shirts, and with more than three seeds.
- Whether the Grad-CAM maps match what a person uses to tell a shirt from a T-shirt. Only the randomisation check was run.
