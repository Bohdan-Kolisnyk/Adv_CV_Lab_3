# Hypotheses log

Every block of experiments gets its hypothesis and predicted outcome here before the first run. The result and the explanation are added after the block.

## Block 1: alignment of the baseline and our connector (Part 2)

Setup (identical for both versions): frozen SigLIP 2 B/16-512 encoder, frozen SmolLM2-360M-Instruct, only the connector is trained, Flickr30k Karpathy train split, same number of steps, same batch size, same learning-rate schedule, same seed. Loss on the answer tokens only.

- Baseline: pixel shuffle k=4 + linear layer, 64 image tokens.
- Ours: pixel shuffle k=2 + 2-layer MLP, 256 image tokens.

### H1.1 Caption quality
Hypothesis: our connector is not clearly better than the baseline on captions.
Predicted outcome: val caption loss lower by 0.01 to 0.04 for ours, BLEU-4 higher by 0 to 0.02, both inside the noise of a single seed.
Why: in the Lecture 1 experiment with a linear connector, k=2 versus k=4 gave test loss 2.228 versus 2.246 and BLEU-4 0.274 versus 0.269. Captions mostly depend on what is in the image, not on where it is, so extra tokens and an MLP should add little.

### H1.2 Visual gaps
Hypothesis: both versions use the image content but ignore token order.
Predicted outcome: swap gap (another image) clearly positive for both, around 1.0 to 1.3 nats; permuted-token gap close to 0 for both (below 0.05); zeros gap positive.
Why: in Lecture 1 and Lecture 2 the permuted-token gap was about 0 for projection connectors. A caption loss does not need layout. This is also the reason to expect that captioning quality will not predict how well the model finds objects.

### H1.3 Text-only behaviour
Hypothesis: the language model keeps its text-only behaviour exactly.
Predicted outcome: text KL against the original SmolLM2 is 0 up to numerical noise for both versions.
Why: the language model is frozen and there are no LoRA weights, so a prompt without image tokens runs through identical weights.

### H1.4 Cost
Hypothesis: our version is slower per training step.
Predicted outcome: 1.5x to 2x step time compared with the baseline, same encoder cost.
Why: the sequence through the language model grows from about 90 to about 290 tokens, while the encoder still processes 1024 patches in both versions.

### Result
Run: 2000 steps, batch 16, Tesla T4, fp16 autocast, one seed. Validation is the Flickr30k Karpathy val split (1014 images).

| | baseline (k=4, linear) | ours (k=2, MLP) |
|---|---|---|
| image tokens | 64 | 256 |
| trainable parameters | 11,796,480 | 3,871,680 |
| train time, s | 1555 | 2577 |
| peak memory, GB | 4.87 | 7.84 |
| val loss | 2.4126 | 2.3914 |
| BLEU-4 | 0.2659 | 0.2654 |
| gap zeros | 1.245 | 1.644 |
| gap noise | 1.912 | 1.944 |
| gap swap | 1.132 | 1.123 |
| gap permuted | 0.002 | 0.009 |
| gap no image | 1.181 | 1.201 |
| image/text norm ratio | 257.7 | 91.3 |

Paired bootstrap over images (200 resamples), BLEU-4 ours minus baseline: 95% CI [-0.0113, 0.0123].

**H1.1: partly confirmed.** Val loss is lower for ours by 0.021, inside the predicted 0.01 to 0.04. BLEU-4 is lower by 0.0005, not higher by 0 to 0.02 as predicted, and the confidence interval of the difference contains 0. So there is no measurable caption-quality difference. The validation curves show that the baseline learns faster (ours is behind until about step 1250) and ours ends slightly lower only in the last 500 steps. With one seed we do not claim that ours is better; the selection rule (lower val loss) picks ours.

**H1.2: confirmed.** Swap gap is 1.13 and 1.12, permuted gap is 0.002 and 0.009, zeros gap is positive for both. Both models use the content of the image and ignore the order of the image tokens. The two connectors behave the same on swap, permuted, noise and no-image gaps; only the zeros gap differs (1.64 versus 1.24), which we read as a larger reaction to an out-of-distribution input, not as more use of the image.

**H1.3: not measured in this block.** The language model is frozen and there are no LoRA weights, so a prompt without image tokens runs through identical weights and the KL is 0 by construction. The measurement is deferred to the fine-tuning block, where the language model weights change.

**H1.4: confirmed.** Training time is 1.66x the baseline, inside the predicted 1.5x to 2x. Peak memory is 1.6x. Ours has three times fewer trainable parameters, because the baseline linear layer maps 12,288 inputs to 960 outputs while ours maps 3,072 to 960 and adds a 960 to 960 layer.

**Not predicted: image token norm.** The mean norm of image tokens is 258 times (baseline) and 91 times (ours) the mean norm of text embeddings. The connector output is far larger than anything the language model saw in pretraining, and it is smaller for ours. We did not use the output norm layer of the connector; if fine-tuning is unstable, this is the first thing to check.

## Block 2: the ready model on Flickr30k (Part 3)

Setup: nanoVLM-460M-8k loaded into the same architecture (SigLIP 2 + pixel shuffle k=4 + linear + SmolLM2-360M), one 512 x 512 image, no image splitting, the same prompt "Describe the image.". Baseline, ours and the ready model are all evaluated on the Flickr30k Karpathy test split (1000 images) with the Part 2 metrics. No training.

### H2.1 Loss and visual use
Hypothesis: the ready model uses the image much more than both of our connectors.
Predicted outcome: caption loss lower than the baseline by 0.2 to 0.5 nats; swap gap above 1.5 nats (ours and baseline are about 1.1).
Why: same encoder and LM, but the ready model saw millions of image-text pairs and trained the LM too, so the LM has learned to rely on the image tokens.

### H2.2 BLEU-4
Hypothesis: the ready model does not win on BLEU-4.
Predicted outcome: BLEU-4 of the ready model within -0.10 to +0.02 of the baseline.
Why: it was trained on chat-style answers, so with "Describe the image." it writes longer descriptions than the one-sentence Flickr30k style, and BLEU-4 punishes the style mismatch even when the content is right.

### H2.3 Architecture versus data
Hypothesis: almost the whole gap to the ready model comes from data.
Predicted outcome: |ours - baseline| below 0.03 nats in loss (as in Part 2), while |ready - baseline| is at least 5 times larger.
Why: the two connectors differ in a single design choice with the same 32k examples; the ready model differs in data size by orders of magnitude.

### H2.4 Token order
Hypothesis: the ready model is slightly more sensitive to token order than ours.
Predicted outcome: permuted-token gap 0.02 to 0.3 nats, versus below 0.01 for ours and the baseline.
Why: its training data includes grounding and OCR-like tasks where layout matters, but captioning still mostly needs content.

## Block 3: fine-tuning for finding and describing objects (Part 4)

Setup (identical for all three runs): connector + LoRA r=8, alpha=16 on q/k/v/o projections of every LM layer, 3000 steps, batch 16 (48,000 examples), AdamW, peak lr 2e-4 with warmup and cosine decay, fp16 autocast, one seed. Boxes are written as integers on a 0-999 grid as text. Train data: RefCOCO train phrases (find, describe the object) and COCO captions of RefCOCO train images (describe the scene). Runs: ours_all (our Part 2 model, three tasks), ready_all (ready model, three tasks), ours_find (our model, find only).

### H3.1 Ours versus ready on finding
Hypothesis: the ready model finds objects clearly better.
Predicted outcome: val Acc@0.5 of ready_all 0.45 to 0.65, ours_all 0.20 to 0.40; McNemar p below 0.001.
Why: our connector was aligned on 32k captions only and ignores token order (Part 2 permuted gap about 0), so it has to learn spatial reading from scratch within 3000 steps.

### H3.2 Do the tasks help each other
Hypothesis: with a fixed budget, the extra tasks do not help finding.
Predicted outcome: ours_find is equal to or better than ours_all on val Acc@0.5 by 0 to 5 points.
Why: ours_find sees about 2.7 times more find examples in the same 3000 steps; describing the object shares the box-phrase mapping in the other direction, which helps a bit but not as much as the extra find examples.

### H3.3 Box format and parsing
Hypothesis: the model learns the format quickly.
Predicted outcome: parse failures below 2% for all three runs; swapped corners below 1%.
Why: the format is a fixed template with 4 numbers, and every training answer follows it exactly.

### H3.4 Forgetting
Hypothesis: fine-tuning hurts Flickr30k captioning a little, ours_find the most.
Predicted outcome: Flickr30k BLEU-4 drops by 0.01 to 0.05 for the three-task runs and by more for ours_find; text KL between 0.01 and 0.2 nats.
Why: the scene-caption task keeps the captioning skill alive in the three-task runs; LoRA changes the LM, so text-only answers change slightly.

## Block 4: does the model look at the image (Part 5)

Setup: the fine-tuned models of Block 3. Visual gaps and the flip test are computed on a fixed random subset of 300 val images (seed fixed) to fit the GPU budget; val Acc@0.5 and the test splits use all phrases.

### H4.1 Visual gaps
Hypothesis: the models use the image, and the token order matters for finding.
Predicted outcome: another image and zeros drop Acc@0.5 to within 5 points of the constant box (about 10%); permuted image tokens drop Acc@0.5 to less than half of the true-image value.
Why: unlike a caption, a box cannot be guessed from the content alone; once the model learns to find objects, it must rely on the position of image tokens.

### H4.2 Flip test
Hypothesis: the model is mostly consistent under a label-preserving flip, and fails on spatial phrases under a label-changing flip.
Predicted outcome: flip consistency 50% to 75%; with the photo mirrored but the phrase unchanged, Acc@0.5 on phrases with "left" or "right" drops by at least 20 points, while other phrases change by less than 5 points.
Why: the model reads "left" from the image layout, so mirroring only the photo sends it to the wrong object.

### H4.3 Test splits and intervals
Hypothesis: testA (people) is easier than testB (other objects), and the image bootstrap interval is wider than the binomial one.
Predicted outcome: testA Acc@0.5 higher than testB by 5 to 15 points for every run; bootstrap interval 1.2 to 1.6 times wider than the binomial interval.
Why: people are large and frequent in training; phrases of one image are correlated, so the effective sample size is smaller than the number of phrases.

### H4.4 Where our model loses
Hypothesis: our model loses to the ready one mostly on small objects and on images with several objects of the same category.
Predicted outcome: the largest gap (ready minus ours) in the small-box third and in images with 3 or more objects of the same category.
Why: these cases need fine spatial detail and relations between objects, which the ready model learned from far more grounding data.

## Block 5: GRPO with an IoU reward (optional part)

Setup: start from ours_find (the best fine-tuned model on val Acc@0.5), train only the LoRA weights, connector frozen. Each step takes 4 train phrases of the same prompt length and samples 4 answers per phrase at temperature 1.0 (16 samples). Reward is the IoU of the parsed box with the true box (0 if the answer cannot be parsed). Advantage is (r - group mean) / group std; groups with equal rewards are skipped. One on-policy update per batch, so the probability ratio is 1 and no clipping or KL term is needed. 300 steps, lr 2e-5. The val curve is measured on 512 fixed val phrases every 50 steps; before/after is measured on the 300 fixed val images of Block 4.

### H5.1 Accuracy
Hypothesis: GRPO gives a small gain.
Predicted outcome: val Acc@0.5 up by 1 to 4 points, mean IoU up by 0.01 to 0.04; McNemar before/after p below 0.05 only if the gain is at least 2 points.
Why: the reward is the evaluation metric itself, but 300 steps x 16 samples is about 5,000 samples, a tenth of the supervised budget.

### H5.2 Learning signal
Hypothesis: almost all groups carry a signal.
Predicted outcome: at least 80% of groups kept (not all rewards equal).
Why: the IoU reward is continuous, so equal rewards need four identical boxes or four complete misses; at temperature 1.0 the digit tokens vary.

### H5.3 Reward hacks
Hypothesis: no reward hacking within 300 steps.
Predicted outcome: parse failures stay at 0%, extra-text cases stay at 0%, the median ratio of predicted to true box area stays within 0.85 to 1.15.
Why: IoU punishes both too large and too small boxes and an unparseable answer gets 0, so the cheap hacks of a validity bonus are not available here; the model can only gain by placing boxes better.
