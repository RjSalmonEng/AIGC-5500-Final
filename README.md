# <Project title>

<One sentence: the task, and the question the client asked.>

## The question and the recommendation

<Two or three sentences: what the client needs, what you recommend (a named model, or "do not ship"), and the one reason that most decides it. Fill this in last.>

## Data

<Dataset, source, how to obtain it (a command or a link, because the data is not committed), the four split sizes, the rare group, the second group.>

## How to run

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests
jupyter nbconvert --to notebook --execute notebooks/final_project.ipynb --output executed.ipynb
```

<Add anything else needed to reproduce the results, and how long a full run takes on which hardware.>

## Hardware and versions

<CPU, RAM, operating system, Python and torch versions, whether a GPU was used for training, and what else was running during timing.>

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

## Results summary

<A short table of the candidates against the budget from BRIEF.md. The full tables are in results/.>

## Video presentation

<Link to the video on Humber OneDrive. Presenter: name. Length: mm:ss.>

## Contributions

| Piece | Owner | Account |
|---|---|---|
| 1. Data, baseline and training foundations | <name> | <GitHub username> |
| 2. Adaptation of a pretrained model | <name> | <GitHub username> |
| 3. Generated data | <name> | <GitHub username> |
| 4. Decision layer | <name> | <GitHub username> |
| 5. Compression and cost | <name> | <GitHub username> |
| 6. Trust and the decision | <name> | <GitHub username> |

## References and things we did not write

<Every tutorial, repository, paper, checkpoint and AI assistant whose code or text you used, with what you used it for.>
