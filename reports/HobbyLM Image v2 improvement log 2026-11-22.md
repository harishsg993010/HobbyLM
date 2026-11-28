# HobbyLM-Image v2: improvement log, 22 November 2026

One day of work on the 333M flow-matching DiT (CLIP-L + FLAN-T5-Large text conditioning, DC-AE f32c32 latents, Euler 50 steps, CFG 4.5). All training and evaluation ran on Modal.

## Summary

| Checkpoint | What it is | GenEval | GenEval 2 GM | GenEval 2 AM |
|---|---|---|---|---|
| `model_v2_512` | 512px base (start of day) | 0.780 | 11.30 | 51.77 |
| `model_v2_1024` | 1024px polish, 20k steps | 0.766 | 8.32 | 45.70 |
| `model_v2_512c` | compositional finetune, 10k steps | 0.831 | 14.07 | 57.46 |
| `model_v2_768` at 512px | 768px stage, 8k steps | not run | 15.08 | 57.39 |
| `model_v2_768` at 768px | same checkpoint, native resolution | not run | **15.99** | **59.55** |

- Best checkpoint: `model_v2_768`, sampled at 768px with timestep shift 1.5.
- GenEval 2 is Soft-TIFA over 800 prompts with the Qwen3-VL-8B judge (official GenEval2 code at commit `a6e82d2`). GM is the prompt-level geometric mean, AM the atom-level mean.
- Three things moved the numbers: compositional training data, a correctly configured higher-resolution stage, and nothing at the sampler level.
- Total Modal spend across 21–22 November: about $189.

## 1. Baseline and the failed 1024px polish

The day started from `model_v2_512` (GenEval 0.780). A 20k-step mixed-resolution polish to 1024px produced `model_v2_1024`, which was worse on both benchmarks and showed smeared, blended objects.

GenEval 2 per-skill scores (atom-level AM):

| Skill | `v2_512` | `v2_1024` | `v2_512c` | `v2_768` at 768px |
|---|---|---|---|---|
| Object | 71.7 | 62.7 | 78.4 | 81.2 |
| Attribute | 54.9 | 52.8 | 59.5 | 60.2 |
| Count | 33.0 | 26.6 | 38.8 | 41.5 |
| Position | 30.8 | 26.5 | 32.8 | 33.5 |
| Verb | 3.9 | 1.9 | 11.0 | 11.6 |

The 1024px run used no timestep shift and a learning rate of 1e-4. The later 768px stage fixed both and did not smear, so those two settings are the likely cause. That is an inference; the 1024px run was not repeated with the fix.

## 2. Sampler sweep: no gain

A 16-variant sweep on a 240-prompt paired subset tested timestep shift, CFG scale, guidance interval, APG, CFG-Zero*, Heun, autoguidance, and raw versus EMA weights, on both the 512px and 1024px checkpoints.

- No variant gave a significant gain. Differences under about 2 GM are noise at this subset size.
- No variant removed the 1024px smear, so the smear is in the weights.
- Harness: `training/modal_sampler_sweep.py`; sheets in `eval/geneval2_results/sweep_s1_*`.

## 3. Compositional finetune (`model_v2_512c`)

A 10k-step finetune from `model_v2_512`, with about 30% of the mix from Echo-4o-Image (instruction-following and surreal-fantasy subsets) and ShareGPT-4o-Image.

| Metric | Before | After |
|---|---|---|
| GenEval overall | 0.780 | 0.831 |
| GenEval position | 53.5% | 81.0% |
| GenEval colour attribution | 64.0% | 68.3% |
| GenEval counting | 70.9% | 68.4% |
| GenEval two-object | 91.9% | 89.4% |
| GenEval 2 GM / AM | 11.30 / 51.77 | 14.07 / 57.46 |
| GenEval 2 verb | 3.9 | 11.0 |

**Disclosure:** Echo-4o instruction-following prompts and the BLIP3o-60k data are GenEval-style, so the original GenEval score is not zero-shot. GenEval 2 is the fairer number.

## 4. Human generation: diagnosis

Close-up portraits were good; anyone at mid distance had a blank or smeared face. Measurements with `training/modal_human_fix.py` (outputs in `eval/human_fix/`):

**The autoencoder alone destroys small faces.** DC-AE round trip of a portrait pasted at different sizes into a 512px image:

| Face size (px) | 512 | 256 | 160 | 112 | 80 | 56 |
|---|---|---|---|---|---|---|
| PSNR (dB) | 34.6 | 27.4 | 24.9 | 23.2 | 21.9 | 19.8 |

Faces are fine at about 128px, degraded at 80px, distorted at 56px and gone below 40px. At 32x compression, small faces need more pixels, not more data.

**Training data has people, mostly large.** Share of images containing a person: FLUX-Reason 35%, text-to-image-2M 31%, COCO 56%, BLIP3o 70%, Midjourney 52%. Two-person images are only 4–7% of the two largest sources.

**Close-up hands are bad too,** so a hand detailer cannot work the way the face detailer does.

## 5. No-training fixes for humans

- **Face detailer:** detect heads with keypoint R-CNN, regenerate each as a close-up (SDEdit), paste back with a feathered mask. On `model_v2_512c` it turned blank faces into crude ones. Restricted to subject people (body at least 40% of image height) after it invented faces on background figures.
- **Best-of-4 by person count:** fixed three of four two-person prompts; "three children" never produced three in four seeds.

## 6. The 768px stage (`model_v2_768`)

An 8k-step finetune from `model_v2_512c`:

- Mixed resolution: 60% of batches at 768px, the rest at 512px.
- Timestep shift 1.5 on 768px batches (SD3-style, sqrt of the token-count ratio), also applied at sampling.
- Learning rate 2e-5, warmup 300, EMA 0.9995.
- 768px pool of 343k images, native high resolution only (no upscaled sources): FLUX-Reason 159k, BLIP3o 46k, ShareGPT-4o 43k, Echo-4o 65k, Midjourney 30k.
- Training took 0.97 hours on a B200.

**Result on the human grid, same prompts and seeds:**

| Prompt | `model_v2_512c` at 512px | `model_v2_768` at 768px |
|---|---|---|
| Chef in kitchen | no face, body turned away | clear face, hat, hands on pan |
| Man in suit on street | blank smeared head | sharp face and suit |
| Two friends at bonfire | one faceless figure | two laughing faces, teeth overdone |
| Farmer in wheat field | head cut off | full figure with face, still rough |
| Surfer | tiny silhouette | well-formed figure |
| Basketball player | faceless | plausible pose, face hidden by arms |

Composition was retained: GenEval 2 rose from 14.07 to 15.99 GM, which is within about one noise width of the earlier sweep, so read it as "not worse, probably slightly better". Cars at 768px are clean, with none of the 1024px smear.

The face detailer on top of `model_v2_768` now helps only a little (farmer, small child); strength 0.45 is the safe setting, 0.65 changes identity.

## 7. What is still wrong

- Mid-distance faces are recognisable but not clean; teeth are overdone.
- Hands, and limbs in motion.
- Counts above three, three-person prompts, and verbs (11.6 on GenEval 2).
- Position on GenEval 2 has barely moved all day (30.8 to 33.5).

## 8. Next steps

1. **People-focused 768px finetune:** add a few hundred thousand high-resolution images with people at half-body and full-body distance, plus two-person scenes; 8–10k steps from `model_v2_768`. Estimated $20–30, most of it latent caching.
2. Run the original GenEval on `model_v2_768`.
3. Baselines on GenEval 2 (v1 model, SANA) for context.
4. Before any public release: FLUX-Reason-6M is FLUX.1-dev output, whose licence restricts training competing models. Check and disclose.

## Lessons

- A higher-resolution stage needs the timestep shift and a low learning rate; without them the 1024px run lost composition.
- Sampler changes cannot repair what is in the weights.
- Latent caching at 768px on an A10G runs at about 8 images/s per container; 343k images cost about $15.6 against a $4 estimate.
- Never use the GenEval 2 judge as a data filter or reward.

## Files

- Training: `training/modal_image_v2.py`; sampler and text fusion: `hobby_image/v2.py`.
- Evaluation: `training/modal_geneval.py`, `training/modal_geneval2.py`, `training/modal_sampler_sweep.py`; results in `eval/geneval_results/` and `eval/geneval2_results/`.
- Humans: `training/modal_human_fix.py`; outputs in `eval/human_fix/`.
- Grids: `assets/humans_v2_512c.jpg`, `assets/humans_v2_768.jpg`, `assets/humans_v2_768_at512.jpg`, `assets/cars_v2_768.jpg`, `assets/sample_scenes_v2_768.png`.
- Background research: `reports/HobbyLM Image GenEval 2 improvements.md`, `reports/HobbyLM Image human generation fixes.md`.
