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

### Result
First attempt (bug 1): the ready model got SigLIP-normalized pixels in [-1, 1], while the nanoVLM checkpoint was trained on pixels in [0, 1]. It gave BLEU-4 0.016 and a no-image gap of -0.04: the image was noise for the model. Fixed by loading it with `load_nanovlm` of the lecture code and mapping the inputs back to [0, 1].

Flickr30k test (1000 images), same prompt:

| | baseline | ours | ready |
|---|---|---|---|
| caption loss | 2.375 | 2.349 | 3.163 |
| BLEU-4 | 0.266 | 0.268 | 0.051 |
| swap gap | 1.17 | 1.16 | 0.87 |
| permuted gap | 0.006 | 0.004 | 0.000 |
| no-image gap | 1.24 | 1.27 | 0.55 |

**H2.1: wrong.** The caption loss of the ready model is higher, not lower (3.16 against 2.35-2.38), and its swap gap is 0.87, not above 1.5. Zero-shot, the ready model answers "Describe the image." with long chat-style descriptions, so a short Flickr30k caption is unlikely under it: the loss is dominated by style, not by the image. After the same fine-tuning as ours it becomes the best captioner (Flickr30k BLEU-4 0.275, swap gap 1.26, Block 3).

**H2.2: confirmed in direction, wrong in size.** BLEU-4 is 0.21 below the baseline, more than the predicted -0.10. The style mismatch is larger than expected.

**H2.3: confirmed.** The connector choice changes the test caption loss by 0.026 and BLEU-4 by 0.003 (val BLEU-4 difference CI [-0.014, 0.010]). Data changes everything: with the same fine-tuning recipe the ready model finds 64.0% of the val objects against 30.1% (ours, find only) and 20.4% (ours, three tasks). A zero-shot caption comparison alone would have said the opposite, because of the style mismatch.

**H2.4: wrong.** The permuted-token gap of the ready model is 0.000, like ours. Captioning does not need token order for either model.

Training data of the ready model: nanoVLM-460M-8k was most likely trained on FineVision (24M samples from about 200 public sources; the FineVision paper trains a 460M nanoVLM with 8k packing). FineVision includes COCO-derived subsets. All RefCOCO val/testA/testB images are COCO train2014 images, so the ready model has probably seen our test photos with other annotations (captions, questions), though not our boxes and phrases; RefCOCO itself was not found in the source list we checked, and Flickr30k membership is not confirmed. Its advantage on our test photos may partly come from having seen them.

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

### Result
| run | val Acc@0.5 | mean IoU | parse failures | GPU min | trainable |
|---|---|---|---|---|---|
| ours_all | 0.204 | 0.297 | 0% | 70 | 5.51M |
| ready_all | 0.640 | 0.554 | 0% | 38 | 13.43M |
| ours_find | 0.301 | 0.348 | 0% | 71 | 5.51M |

Bug 2 found while resuming the runs: the lecture LM gives the 66 new VLM tokens random rows N(0, 0.02) that are never trained or saved, and `<|global_image|>` is in every prompt. A model rebuilt without the training seed got a different global-image vector: the rebuilt ours_find repeated only 2% of its own val answers (Acc 0.281 -> 0.148 on the same phrases). Fixed by seeding before every rebuild; after the fix the rebuilt models repeat 97% (ours_all), 90% (ready_all) and 95% (ours_find) of their saved answers with the same accuracy, the rest is fp16 noise in greedy decoding. All numbers below come from the fixed run.

**H3.1: confirmed.** ready_all 0.640 (predicted 0.45-0.65), ours_all 0.204 (predicted 0.20-0.40, at the bottom); McNemar on both test splits p < 1e-10.

**H3.2: confirmed in direction, wrong in size.** ours_find beats ours_all by 9.7 points on val and by 7.3 / 10.6 points on testA / testB (McNemar p < 1e-10 on both), not by 0-5. With 3000 steps ours_all sees about 17.7k find examples against 48k: at a fixed budget the other tasks mostly take examples away from finding.

**H3.3: confirmed.** 0% parse failures for all three runs, and the parser never needed to recover extra text, missing numbers or swapped corners: every answer is exactly "[x1, y1, x2, y2]".

**H3.4: partly confirmed.** Flickr30k test before -> after:

| | loss | BLEU-4 | swap gap | text KL |
|---|---|---|---|---|
| ours_all | 2.349 -> 2.502 | 0.268 -> 0.237 | 1.16 -> 1.08 | 0.131 |
| ready_all | 3.163 -> 2.245 | 0.051 -> 0.275 | 0.87 -> 1.26 | 0.583 |
| ours_find | 2.349 -> 4.043 | 0.268 -> 0.000 | 1.16 -> 0.57 | 0.036 |

ours_all forgets a little, as predicted. ready_all improves instead of forgetting, because fine-tuning teaches it our answer style; its text KL 0.583 is above the predicted 0.2. ours_find forgets captioning completely: it answers every prompt, including "Describe the image.", with a box. Its text KL is the smallest (0.036): the text-only behaviour of the LM barely changed, so the forgetting sits in the connector, whose image tokens now mean "find mode".

Describe the object (judge: ours_find, the best of our finders on val): the judge finds the right object from 16.4% of the phrases of ours_all and 25.7% of the phrases of ready_all (30.1% from human phrases); BLEU-4 0.059 / 0.079. Describe the scene on 300 val images: BLEU-4 0.324 / 0.377, CIDEr 1.04 / 1.25.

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

### Result
Val subset (300 images, 2,114 phrases), Acc@0.5:

| | ours_all | ready_all | ours_find |
|---|---|---|---|
| true image | 0.200 | 0.652 | 0.286 |
| another image | 0.089 | 0.078 | 0.085 |
| permuted tokens | 0.189 | 0.549 | 0.223 |
| zeros | 0.134 | 0.135 | 0.111 |
| constant box | 0.091 | 0.091 | 0.091 |
| flip + swap words, consistent | 0.392 | 0.747 | 0.470 |
| mirror only, left/right phrases | 0.004 (true 0.243) | 0.038 (0.692) | 0.004 (0.372) |
| mirror only, other phrases | 0.183 (true 0.161) | 0.595 (0.616) | 0.234 (0.208) |

**H4.1: partly confirmed.** Another image and zeros fall to within 5 points of the constant box, so all models use the image. Permuted tokens do not halve the accuracy (-1 to -10 points). SigLIP adds absolute position embeddings to the patches before its 12 blocks, so every image token already carries its position; the order of the tokens in the LM sequence is redundant.

**H4.2: confirmed.** Mirroring only the photo drops phrases with "left"/"right" to 0.4-3.8% while other phrases change by less than 3 points. Consistency under the label-preserving flip is 39-75% (ours_all is below the predicted 50%).

**H4.3: mostly confirmed.** Test Acc@0.5 with 95% image bootstrap intervals:

| | testA | testB |
|---|---|---|
| ours_all | 0.237 [0.222, 0.254] | 0.171 [0.154, 0.188] |
| ready_all | 0.714 [0.694, 0.733] | 0.590 [0.566, 0.615] |
| ours_find | 0.311 [0.294, 0.328] | 0.278 [0.259, 0.300] |

testA (people) is easier for every model: +12.4 points for ready_all, +6.6 for ours_all, +3.3 for ours_find (below the predicted 5-15). The image bootstrap interval is 1.4-1.8 times wider than the binomial one. McNemar on test: ready_all beats our best model, ours_find (testA 2,512 against 229 discordant phrases, testB 1,852 against 259, p < 1e-10), and ours_find beats ours_all (testA 808 against 394, testB 810 against 268, p < 1e-10).

**H4.4: wrong.** Our model does not lose mostly on small objects or crowded images: the gap to the ready model is about the same in every size third (-0.37 / -0.47 / -0.47) and every same-category count (-0.45 / -0.48 / -0.38). It loses everywhere, because it does not recognize objects as well; small objects are hard for both models.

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

### Result
300 steps took 53 GPU minutes; 98.3% of groups had different rewards. Val subset (300 images, 2,114 phrases), before -> after:

| | before | after |
|---|---|---|
| Acc@0.5 | 0.286 | 0.293 |
| mean IoU | 0.344 | 0.370 |
| parse failures | 0.0% | 0.05% |
| extra text | 0.0% | 0.0% |
| median predicted / true box area | 1.17 | 1.79 |

McNemar after vs before: 226 phrases fixed, 210 broken, p = 0.47. The val curve on 512 phrases stays between 0.268 and 0.299 over the 300 steps.

**H5.1: confirmed at the bottom of the range.** Mean IoU grows by 0.026 (predicted 0.01-0.04), Acc@0.5 by 0.8 points (predicted 1-4), and, as predicted for a gain below 2 points, McNemar is not significant. A first run that started from the mis-restored ours_find (bug 2) showed +7 points; that gain was the policy adapting to the wrong global-image vector, not the effect of the reward.

**H5.2: confirmed.** 98.3% of groups were kept: the IoU reward is continuous, so equal rewards are rare.

**H5.3: wrong.** No parse or extra-text hacks, but the median box grew from 1.17 to 1.79 times the true box. A larger box keeps some IoU with an uncertain target, so the reward pushes towards box inflation: mean IoU rises while Acc@0.5 barely moves. A fix would be a penalty on box area beyond the IoU, or a reward on Acc@0.5 itself.
