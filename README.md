# AI401 Assignment #3: our own VLM, from a text-only LM to finding and describing objects

Everything is in one Kaggle notebook, `adv-cv-ass3.ipynb` (Tesla T4), committed with the outputs of the final run. Hypotheses and per-block results are in `HYPOTHESES.md`; the numbers here are copied from it.

## How to run
1. Kaggle inputs: COCO train2014 images, Flickr30k images, the lecture code dataset (`vlm.py`, `language_model.py`, `lecture_utils.py`, ...); set `LECTURE_DIR` to its path. Internet on (RefCOCO, COCO captions and model weights are downloaded).
2. Run all cells. Every run writes `runs/<name>/summary.json` and per-example `predictions.jsonl`, plus CSV tables in `runs/`.
3. Resume: if the output of a previous version is attached as an input, every block reuses what it finds there (`read_previous`) and recomputes only the names in `RECOMPUTE`; rebuilt models are checked to repeat their saved answers (`RESTORE_CHECK`). Configs: `VARIANTS` (Part 2), `FT_RUNS` (Part 4) and the constants at the top of each section.

## The model
| part | ours | baseline (connector of the ready model) |
|---|---|---|
| image encoder | SigLIP 2 B/16-512, frozen, 32 x 32 = 1024 patches of 768 | same |
| connector | pixel shuffle k=2 + Linear 3072->960 + GELU + Linear 960->960, 3.87M params, random init | pixel shuffle k=4 + Linear 12288->960, 11.80M params |
| image tokens | 256 (+1 global-image token) | 64 (+1) |
| LM | SmolLM2-360M-Instruct, frozen in Part 2; LoRA r=8, alpha=16 on q/k/v/o of all 32 layers (1.64M params) in Part 4 | same |
| total | 452M parameters | 460M |
| precision | fp32 weights, fp16 autocast with GradScaler (T4 has no bf16) | same |

Ready model: `lusxvr/nanoVLM-460M-8k` loaded with the lecture `load_nanovlm` (same encoder, LM and k=4 connector), one 512 x 512 image, no image splitting, pixels in [0, 1] as it was trained.

## Part 1: metrics and baselines
- Find the object: Acc@0.5 (IoU >= 0.5; an unparseable answer is a miss), mean IoU, parse-failure rate. 0.5 is the PASCAL/RefCOCO convention: the predicted box must overlap the object more than it overlaps anything else, which roughly means "the right object". The threshold is harsh for small objects: a 10-pixel shift keeps IoU 0.82 for a 100 x 50 box but drops it to 0.33 for a 20 x 20 box (Appendix 2, exercise 2). Val accuracy by size third: small 0.05-0.42, large 0.38-0.85.
- Describe the object: the generated phrase is given to our best finder (ours_find, fixed) and counts as correct if it finds the same object; BLEU-4 against the phrases of that object.
- Describe the scene: BLEU-4 and CIDEr against the 5 COCO captions.
- Blind baselines: the best constant box fitted on train, [0.047, 0.196, 0.653, 0.970] of the image, val Acc@0.5 **0.103**; and every fine-tuned model with zero images (Part 5).
- Intervals: bootstrap over images (1000 resamples) against the binomial interval over phrases; the bootstrap interval is 1.4-1.8 times wider because phrases of one image are correlated. Paired comparisons: McNemar's exact test.
- Unit tests: perfect box, shifted box, swapped corners, extra text, missing numbers, unparseable answer.

## Part 2: alignment on Flickr30k
Same data and budget for both versions: 2000 steps x batch 16 = 32,000 examples, AdamW lr 1e-3 (100 warmup steps, cosine to 10%), only the connector trained, loss on the answer tokens.

| | baseline k=4 linear | ours k=2 MLP |
|---|---|---|
| GPU minutes (T4) | 26 | 43 |
| val loss | 2.413 | 2.396 |
| val BLEU-4 | 0.266 | 0.263 |
| gap another image / permuted / no image | 1.13 / 0.002 / 1.18 | 1.10 / 0.007 / 1.20 |

BLEU-4 difference (ours - baseline): 95% paired bootstrap CI [-0.014, 0.010]. Chosen on val loss: ours. Text KL is 0 by construction (frozen LM, no LoRA).

## Part 3: the ready model
Flickr30k test, same prompt:

| | baseline | ours | ready |
|---|---|---|---|
| caption loss | 2.375 | 2.349 | 3.163 |
| BLEU-4 | 0.266 | 0.268 | 0.051 |
| gap another image / no image | 1.17 / 1.24 | 1.16 / 1.27 | 0.87 / 0.55 |

Zero-shot the ready model writes long chat-style descriptions, so its caption loss and BLEU-4 are worse than ours although it clearly uses the image.

Architecture vs data: the connector choice changes nothing measurable (test loss -0.026, BLEU-4 +0.003, within noise). With the same fine-tuning recipe the ready model finds 64.0% of val objects against 30.1% for our best model and becomes the best captioner (Flickr30k BLEU-4 0.275 against 0.237). The gap is data.

Training data of the ready model: most likely FineVision (about 200 public sources including COCO-derived subsets). RefCOCO val/test images are COCO train2014 images, so the ready model has probably seen our test photos with other annotations, though not our phrases and boxes. Its advantage on these photos may be partly memorized content.

## Part 4: fine-tuning for three tasks
Prompts: find `Find the box of: <phrase>` -> `[x1, y1, x2, y2]`; describe the object `Describe the object at [x1, y1, x2, y2].` -> phrase; describe the scene `Describe the image.` -> caption. Box format: integers on a 0-999 grid as text. No new parameters, it works with the frozen embedding table and every digit is an ordinary token; the cost is about 20 tokens per box and a near miss is not cheaper in the loss than a far one. The parser handles extra text, missing numbers and swapped corners; after fine-tuning none of these cases occurred (0% parse failures).

Same recipe for the three runs: connector + LoRA, 3000 steps x batch 16 = 48,000 examples, lr 2e-4; train data RefCOCO train phrases + COCO captions of the RefCOCO train images.

| run | val Acc@0.5 | mean IoU | testA | testB | describe: judge finds / BLEU-4 | scene BLEU-4 / CIDEr |
|---|---|---|---|---|---|---|
| ours_all | 0.204 | 0.297 | 0.237 [0.222, 0.254] | 0.171 [0.154, 0.188] | 0.164 / 0.059 | 0.324 / 1.04 |
| ready_all | **0.640** | **0.554** | **0.714** [0.694, 0.733] | **0.590** [0.566, 0.615] | **0.257 / 0.079** | **0.377 / 1.25** |
| ours_find | 0.301 | 0.348 | 0.311 [0.294, 0.328] | 0.278 [0.259, 0.300] | - | - |

Forgetting (Flickr30k test BLEU-4 before -> after, text KL): ours_all 0.268 -> 0.237, 0.13; ready_all 0.051 -> 0.275 (it learns our answer style), 0.58; ours_find 0.268 -> 0.000 with a text KL of only 0.04: it answers every prompt with a box, and the forgetting sits in the connector, not in the LM. The tasks do not help each other at a fixed budget: ours_find beats ours_all by 7-11 points on every split (McNemar p < 1e-10) because it sees 2.7 times more find examples.

## Part 5: does the model look at the image
On 300 fixed val images: another image and zero images bring every model down to about the constant box (0.08-0.13); permuting the image tokens costs only 1-10 points, because SigLIP's absolute position embeddings are already inside every token. Flip test: mirroring the photo and swapping left/right keeps 39-75% of the answers consistent; mirroring only the photo drops phrases with "left"/"right" to 0.4-3.8% while other phrases stay within 3 points. Error analysis: our model loses to the ready one by about the same margin for every box size, for people and other objects, with and without spatial words and for any number of same-category objects: it is a recognition gap, not a spatial one. McNemar on test: ready_all beats ours_find on testA and testB (p < 1e-10); testA (people) is easier than testB for every model.

## Optional: GRPO
From ours_find, LoRA only, 300 steps of 4 phrases x 4 samples (temperature 1.0), reward = IoU, groups with equal rewards skipped (1.7%), one on-policy update per batch; 53 GPU minutes. Val subset before -> after: Acc@0.5 0.286 -> 0.293 (McNemar p = 0.47, not significant), mean IoU 0.344 -> 0.370, parse failures 0%. Reward hack: the median predicted/true box area grew 1.17 -> 1.79, because a larger box keeps some IoU with an uncertain target; mean IoU rises while Acc@0.5 barely moves.

## Bugs found (kept in the history)
1. The ready model got SigLIP-normalized pixels in [-1, 1] while it was trained on [0, 1]: zero-shot BLEU-4 0.016 and a no-image gap of -0.04, the image was noise. Fixed with `load_nanovlm` and an input mapping to [0, 1].
2. The lecture LM gives the 66 new VLM tokens random rows that are never trained or saved, and `<|global_image|>` is in every prompt. Rebuilding a trained model without the training seed changed that vector: the rebuilt ours_find repeated only 2% of its own answers. Fixed by seeding before every rebuild; rebuilt models now repeat 90-97% of their saved answers with the same accuracy. A GRPO run from the broken model showed a spurious +7 points.

## Hyperparameters and how they were chosen
Part 2 recipe from the lecture; the connector version chosen on val loss. Fine-tuning and GRPO hyperparameters were fixed in advance from the GPU budget (one T4 session) and not tuned; the last checkpoint is used. Test splits were not used for any choice; they were evaluated more than once only because of the bug fixes above.

## Conclusions
- The Part 2 choice did not matter for fine-tuning: the two connectors had equal caption quality, and the best captioner was not the best starting point; the amount of pretraining data was.
- The training data of the ready model gives object recognition that our 32k-caption alignment cannot replace.
- Building a small VLM yourself is worth it for understanding and for full control over the data; for a task like grounding, fine-tuning a ready model is far better per GPU-minute (38 minutes for 64% against 71 minutes for 30%).
- Wrong hypotheses: the ready model's zero-shot caption loss (style, not vision), the permuted-token gap (position is inside the tokens), where our model loses (everywhere, not on small objects), and the absence of reward hacking in GRPO (boxes inflate).

## Use of AI tools
Claude Code (Anthropic) was used in this project: reading the assignment and the existing notebook, discussing design decisions (scope, LoRA, box format, budget), writing the code of sections 11-20 from these decisions, debugging from Kaggle tracebacks, drafting the hypotheses of blocks 2-5, their results and this README. The full transcript is to be attached as `AI_TRANSCRIPT.md`.
