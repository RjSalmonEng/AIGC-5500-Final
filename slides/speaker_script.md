# Speaker script: AIGC 5500 final project video

Presenter: Teja Ekkurthi. Team members: Ranjay Salmon, Ankit Yadav and Teja Ekkurthi. Recorded presentation duration: 23:02. This document is the professional speaker outline; slide timings are planning estimates, not recording timestamps. Experimental numbers are from `results/`.

## Slide 1. Title [0:00]

Hi, I'm Teja Ekkurthi, and today I'll present our final project for Advanced Deep Learning. My teammates are Ranjay Salmon and Ankit Yadav. The question is simple to state. A second-hand clothing marketplace wants a model that tags a photo of a garment with its category, running on the seller's own laptop. They gave us a budget: how fast, how big, how well it has to handle the hardest class, how honest its confidence has to be, and how it has to behave on poor photos. I'm going to show whether any model meets that budget, which one I'd ship, and, just as important, what I would not claim about it.

The whole project runs on one laptop CPU, an Intel i9 from 2019, with no GPU. Every number I show comes from a file in the repository's `results` folder, and every model was trained on three seeds, so whenever you see a range, that's the spread over seeds.

## Slide 2. The brief and the budget [1:08]

The data is Fashion-MNIST: seventy thousand small grayscale images of clothes in ten classes. The team pooled the official files and created four disjoint splits. Train has 3,930 images, holdout 1,500, validation 2,000 and test 2,000.

Two groups get special attention. The rare group is Shirt. The team capped it at 150 training images, against 420 for every other class, because shirts are the class most often confused with T-shirts, pullovers and coats, and in this business a shirt tagged as a T-shirt lands in the wrong search results and the seller loses views. The second group is low-contrast photos, images below the training-set 20th percentile of pixel standard deviation. That's 412 of the 2,000 validation images.

Here's the budget. A median of 2 milliseconds per photo on one thread, with the 95th percentile under 5. At most 4 megabytes on disk. Shirt recall of at least 0.60. Expected calibration error of at most 0.05. And accuracy on low-contrast photos no more than 5 points below the rest.

The point I want to make here is the date. This budget was committed on December 7, in commit a7a22ca, before any model training. Every split also has a job. Train fits weights. Holdout fits anything placed on top of a trained model. Validation picks between models. Test was opened exactly once, at the end.

## Slide 3. Foundations [2:48]

The team started with two models. The baseline is softmax regression on the raw pixels: 7,850 parameters, and 0.744 to 0.758 accuracy. Then SmallCNN, a small convolutional network built from scratch, with about 468 thousand parameters. It reached 0.870 to 0.879.

Every model family in this project got exactly the same tuning effort: four learning rates by two weight decays, on seed 0, scored on validation. That matters later, when I compare families, because none of them got extra attention.

The first warning sign is in this piece. SmallCNN finds only 0.215 to 0.31 of shirts. The ablation, SmallCNN without BatchNorm, loses 3.5 points of accuracy, and it almost never predicts Shirt at all: 0.02 to 0.125. So from the very first piece, the rare class is the problem, and BatchNorm is doing real work.

One honest note. In this first piece, each model was built before its random seed was set, so its starting weights depended on what had run earlier in the same session. The team did not rerun it. The issue was fixed from piece 3 onward, and it's written down in the README.

The recipe for SmallCNN is worth a sentence, because the student uses a related training recipe, without augmentation. AdamW, a short warm-up and then a cosine decay of the learning rate, BatchNorm after every convolution, dropout and weight decay, and random crops and flips, because 3,930 images is not many for half a million parameters. Twenty epochs for every small model, and eight for every ResNet variant.

## Slide 4. Adaptation [4:38]

Next, a pretrained network. The team took ResNet-18 trained on ImageNet and adapted it three ways. First, training only the final layer. Second, LoRA, which adds small trainable low-rank updates to the last two stages. Third, full fine-tuning, with learning rates that shrink for the earlier layers. And as a control, the same network trained from random weights.

Before running it, the team documented a prediction. The ranking came out exactly as predicted: full fine-tuning first at 0.895 to 0.903, then LoRA, then random init, then head only. Pretraining beat random initialisation by 4 points.

The prediction was wrong about shirts. The team predicted that no variant would reach 0.60 shirt recall. Full fine-tuning reached 0.57 to 0.605, and one seed crossed the line. Even the frozen features, with only the head trained, found more shirts than SmallCNN. So pretrained features help most on exactly the class with the least data.

There's a cost, though. Full fine-tuning took about 4 times SmallCNN's training time, and as we'll see, it is far too slow and too big to ship.

The images are 28 by 28 grayscale, so to use an ImageNet network the team resized them to 64 by 64 and repeated the single channel three times. That resize is part of the model at inference time too, and it counts against the time budget.

LoRA is the interesting middle option. It trains about 223 thousand parameters, two percent of the network, and lands between head-only and full fine-tuning, at 0.880 to 0.883, for less than half the training time of full fine-tuning.

## Slide 5. Generated data [6:34]

If shirts are rare, can we make more? The team trained a class-conditional Wasserstein GAN with gradient penalty on the training split only. It took 55 minutes, and the team generated 270 shirts, enough to bring Shirt up to the same count as the other classes.

The team checked them before using them. None of the 270 generated shirts was closer to a training image than the first percentile of validation-to-training distances. This check found no evidence of memorization, but does not rule it out. The pretrained ResNet labelled 66 percent of them Shirt and 31 percent Coat. But I have to be honest about that check: the same judge labels 99 percent of an untrained generator's blobs as Shirt, so it tells us very little.

Then the real test. The team retrained SmallCNN three ways. With nothing added, shirt recall was 0.29 on average. With the generated shirts, 0.36. With the 150 real shirts simply repeated up to 420, 0.57.

So the generated shirts helped a little, and repeating real ones helped four times as much. This is a negative result, and I'm reporting it as one. The generator learned something between a shirt and a coat, and the classifier learned that blurry boundary from it. The fix for the rare class here is balance, not new images. No later piece uses generated data.

## Slide 6. Decision layer [8:07]

Piece four asks a different question. Instead of one model, could a policy decide per photo whether to use the cheap model, pay for the expensive one, or send the photo to a person on the moderation team?

The team documented the reward and committed it before training. Plus one for a right answer, minus one for a wrong one, minus two for a wrong answer on a real shirt, a small charge for the expensive model, and a flat 0.5 for deferring to a person. The team trained the policy with REINFORCE on holdout.

On validation it scores 0.81, against 0.76 for a confidence rule tuned on holdout. On paper, the policy wins.

But the team had also documented, before training, how it could cheat, and it did. It defers 29 to 31 percent of all listings, and every single image the cheap model calls Shirt. It almost never calls the expensive model, because a guaranteed 0.5 is safer than a gamble. And the cheap model was already right on about 62 percent of the images it deferred.

So the policy learned the reward, not the job. The moderation team would see 600 of every 2,000 listings. The team did not change the reward after seeing this, because that would be fitting the rules to the result. The decision layer is not part of our recommendation.

This is also why the team documented the reward and the ways to game it before training. If the team had only looked at the mean reward, it might have reported a policy that beats the baseline and moved on. The defer rate per predicted class is what exposed it.

## Slide 7. Compression and cost [10:08]

Now the budget starts to bite. The team distilled the fine-tuned ResNet-18 into a student network with half SmallCNN's channels: 117 thousand parameters, under half a megabyte. As a control, The team trained the same student on labels only, with the same tuning and seeds.

Distillation gained under one point of accuracy, inside the seed spread. By the predefined rule, it didn't pay for itself on accuracy. And on shirts it went the opposite way from the prediction: the distilled student found fewer shirts, 0.32 against 0.35 to 0.385. The teacher's soft targets spread a shirt's probability across its three look-alikes.

The team also quantized SmallCNN and the student to 8-bit integers in three settings, and checked that every converted model really contained quantized layers.

The team then timed every candidate, twice, in two sessions at least ten minutes apart, in reverse order, on the same weights. The budget uses the slower session. This plot shows accuracy against time per photo, with the 2-millisecond line. Every ResNet-18 is out on the right, at 7 to 9.5 milliseconds and 45 megabytes: four to five times over on time and eleven times over on size. Everything else fits. The distilled student takes 0.62 milliseconds. Eight-bit shrinks it to 0.13 megabytes, but saves no time at batch size one.

Peak memory tells the same story. A fresh process running ResNet-18 grows by about 107 megabytes, and the student by under 3. One technical detail the team had to work around: the static 8-bit models can't be reloaded in the usual way in this version of PyTorch, so their memory is measured through a traced copy of the same model, and the README says so.

## Slide 8. Trust: calibration and robustness [12:12]

Next is trust. For every candidate inside the time and size budget, the team fitted a temperature on holdout. That brought validation calibration error down to between 0.010 and 0.045 for every candidate and seed.

The team then deliberately corrupted the images: noise, blur, contrast reduction and a small rotation. Contrast is the one to watch, because it's our second group. When contrast is cut to 30 percent, the distilled student drops to 0.36 accuracy, and ResNet-18 holds at 0.81. That's a real weakness of the small models, and I'll come back to it under what I wouldn't claim.

For explanation, the team used Grad-CAM, and then ran the sanity check from Adebayo and colleagues: re-initialise the network and see if the maps change. The pass line, written before running, was a correlation below 0.5. Every model passed, between minus 0.13 and 0.01. One detail: some maps come out completely empty, and the team excluded those images of the average instead of counting them as zero, which would have made passing easier. Passing this check means the maps depend on what the model learned. It doesn't mean they show what a person would look at.

Noise is different: every model, including ResNet-18, collapses with strong noise, and ResNet-18 does something odd, calling nearly everything Shirt. Blur is gentler on the larger model too. So the pretrained network isn't only more accurate, it's more robust, which is one more thing the budget makes us give up.

The slice audit says where the shirts go: roughly equal parts to Coat, T-shirt and Pullover. And on ordinary low-contrast photos, every model except the two weakest keeps the gap under 2 points, well inside the budget of 5.

## Slide 9. Trust: the mitigation [14:17]

Without any fix, no small model finds more than 0.39 of shirts. So the team added one mitigation: a single number added to the Shirt score after the temperature. It's chosen on holdout as the smallest value that reaches 0.65 shirt recall there, a margin above the 0.60 line.

For the distilled student, it fixes shirts: recall on validation goes from 0.32 to between 0.645 and 0.705.

And here is what it costs, which the client needs to hear. Shirt precision falls from 0.88 to about 0.63, so roughly one in three photos tagged Shirt is actually something else. T-shirt recall falls from about 0.95 to about 0.80, and pullovers and coats lose a few points. Calibration error rises by about 0.01, still well under budget. Overall accuracy actually rises by about a point, because more shirts are won back than other items lost.

Notice that the bias is the same idea for every candidate, fitted separately on holdout for each one. It's not tuned on validation, and it's not tuned on test. And it's the reason any small model meets the shirt line at all.

## Slide 10. The budget table [15:39]

This is the table the decision rests on, printed by the code in section 7 of the notebook. Every candidate, every budget line, on validation, and a line only passes if all three seeds pass it.

Eight candidates pass everything: SmallCNN and its three 8-bit versions, and the distilled student and its three 8-bit versions. Softmax regression fails on the low-contrast gap. SmallCNN without BatchNorm fails on calibration. The label-only student fails on shirts, by a hair: seed 2 reaches 0.595. And every ResNet-18 fails on time and size.

It's worth pausing on the near misses, because they show how thin some of these margins are. The label-only student misses by half a point of recall on one seed: one shirt out of 200 is half a point. On test it passes. The team did not change the recommendation because of that, and I'd read it as noise, not as a better model.

[Demonstration cue: display the actual notebook Section 7 budget comparison output for approximately 30 seconds, then return to the slides.]

## Slide 11. Recommendation [16:46]

Our recommendation is the distilled student, in normal 32-bit precision, seed 0, with the temperature and the Shirt bias fitted on holdout. Of the eight that pass, it's the most accurate at 0.892 and the fastest at 0.62 milliseconds, and it's half a megabyte. The team did not select the 8-bit version, because it saves file size the budget doesn't need and adds a conversion step.

The team committed this recommendation before opening the test split. The team then evaluated the test split once, for every shortlisted candidate. The recommended model passes every line on test as well: accuracy 0.890, shirt recall 0.675, calibration error 0.025, and a low-contrast gap of 1.1 points. Test agreed with validation within 2 points of accuracy for every candidate.

Two things changed between validation and test, and neither changes the decision. The label-only student now passes the shirt line, and the no-BatchNorm network passes calibration on two of three seeds. Both were close to their lines, and on 2,000 images and 200 shirts, close means inside the noise.

## Slide 12. What we would not claim [18:02]

Here's what this evidence does not support.

I wouldn't claim it works on real seller photos. Everything here is Fashion-MNIST: centred grayscale garments on black. A phone photo of a shirt on a bed is a different problem, and the contrast results suggest darker or washed-out photos would hurt this model badly.

I wouldn't claim shirts are solved. The bias finds about two thirds of them, and about one in three Shirt tags is wrong. Seed 1 clears the line by about one standard error on 200 shirts. The client has to accept that trade, and a seller should confirm every tag.

I wouldn't claim it's fast on the client's laptops. The team measured one laptop on one day. The headroom is about three times, but performance on other machines has not been measured.

I wouldn't claim Grad-CAM shows the model's reasoning. And I wouldn't ship the decision layer, because it gamed its reward.

## Slide 13. Questions a sceptical client would ask [19:11]

Let me finish with the questions I'd ask if I were the client.

Was the budget set before the results? Yes. It's in BRIEF.md, commit a7a22ca, December 7, before any training.

Was the model chosen by looking at the test set? No. The recommendation was committed in 1be3e5e at 15:12 on December 13, and the test results came six minutes later in 990ca0e. Anyone can check the order in the git history.

Why not ship the most accurate model? Fully fine-tuned ResNet-18 is about one point more accurate, but it's almost five times over the time budget and eleven times over the size budget. If the budget changed, that answer would change too.

And will one in three Shirt tags really be wrong? Yes. That's the price of finding two thirds of the shirts with a model this small. So the tool should suggest a tag and the seller should confirm it.

To sum up: eight candidates meet the validation budget; our recommended model is the distilled student with a calibrated Shirt bias, with a known cost in shirt precision and real limits on what it has been tested against. Thank you.

[End of presentation. Actual recording duration: 23:02.]
