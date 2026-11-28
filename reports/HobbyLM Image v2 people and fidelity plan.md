# HobbyLM-Image v2: people, fidelity, editing and text training plan

Written 23 November 2026. Nothing in this plan has been launched. Each step needs an explicit go before any Modal job starts.

## Goal

Better humans and better general image clarity from `model_v2_768`, judged by looking at images. GenEval 2 is run once at the end, only to confirm composition was not lost.

**Starting point**
- Checkpoint: `model_v2_768` (333M DiT, sampled at 768px with timestep shift 1.5).
- Mid-distance faces are recognisable but rough; teeth are overdone; hands are bad; three-person prompts fail.
- Spend so far: about $189.

**Budget for this plan:** about $65–80 for steps 0–3, plus $45–80 for editing (step 4), plus $26–41 for text rendering (step 5), plus $10–20 for each optional step.

## Why these steps

- Almost all current training images are synthetic (FLUX, Midjourney, GPT-4o outputs). Published results suggest realism on people is capped by how real the training photos are, so the main lever is real photographs of people.
- Faces below about 55px are destroyed by the autoencoder. A face that is 7% of image width is 54px at 768px and 72px at 1024px, so a 1024px stage is the only fix for small faces.
- Training is cheap (8,000 steps cost about $6). Caching images is the main cost, so the plan is several short stages, each checked before the next.
- More steps on the existing data is not in the plan; published curves show almost no return from it.

## Step 0: fix the measuring stick (about $3, 20 minutes)

Before training, generate the reference images every later step is compared against, from `model_v2_768`, fixed seeds:

1. Existing grids: humans, cars, scenes (already in `assets/`).
2. A new mid-distance and group grid, 20 prompts: full-body and half-body single people, two people, three people, people holding objects, people in motion.
3. A zoomed face-crop sheet for each people grid.
4. A human-preference score (HPSv2 or PickScore) on about 500 prompts, as a regression check the grids can miss.

Small code task (free): add the 20 prompts and the preference scorer to the grid script.

## Step 1: find the caching bottleneck (about $1, 15 minutes)

The Pexels source `pexp` is already written in `training/modal_image_v2.py`. A test encoded only 5 images/s at 768px on an A10G, which would make 260k images cost about $20.

- Run the same 3-minute test on an H100 and read the images/s.
- If the H100 is much faster, the GPU was the limit: cache on H100 (expected under $10).
- If it is still slow, the stream or JPEG decoding is the limit: download the tar files to local disk first and raise the decode threads.
- **Go/no-go:** proceed to step 2 only when 250k images can be cached for $12 or less.

```
modal run training/modal_image_v2.py --action cache --only pexp --res 768 --scale 0.02 --max-minutes 3 --gpu H100 --cdir /cache/v2_smoke2
```

## Step 2: people finetune on real photos (about $20–25)

**Data**
- `data-archetype/pexels_aesth_2_1024`: 549,583 real Pexels photos, captioned, 1024px buckets, no access gate.
- `pexp` keeps every caption that mentions a person plus one in five of the rest, about 250k images. Portrait photos are cropped high so heads stay in frame.
- Optional small additions if step 1 shows caching is cheap: the hands set `webshart/terminusresearch-photo-anatomy` (15k photos of people holding objects) and the two- and three-person photos selected from `data-archetype/pexels_layout_115k_1024` using its person boxes.

**Caching:** about 250k images at 768px.

```
modal run training/modal_image_v2.py --action cache --only pexp --res 768
```

**Training:** from `model_v2_768`, 8,000 steps, same recipe that worked (learning rate 2e-5, warmup 300, EMA 0.9995, 60% of batches at 768px, shift 1.5). The existing mix is kept as replay so composition is not forgotten; Pexels takes about 40% of the 768px batches.

```
modal run --detach training/modal_image_v2.py --action train --out model_v2_768p --init model_v2_768 --steps 8000 --lr 2e-5 --warmup 300 --ema-decay 0.9995 --save-min 20 --max-hours 1.9 --wait 0 --mix "flux6m:0.28,t2i2m:0.24,coco:0.10,blip3o:0.03,mj:0.05,echo_if:0.14,echo_sf:0.08,sgpt:0.08" --hi-frac 0.6 --hi-res 768 --hi-batch 224 --hi-mix "pexp:0.40,flux6m:0.25,mj:0.05,blip3o:0.03,echo_if:0.09,echo_sf:0.06,sgpt:0.12" --shift 1.5 --grid-res 768
```

**Expected (estimate):** cleaner mid-distance faces, more natural skin and teeth, better two-person scenes, more photographic look in general. Hands a little better at most.

**Go/no-go for step 3:** faces in the step 0 grids are visibly better and cars and scenes are not worse. If people improve but objects degrade, lower the Pexels share to 25% and rerun (about $6).

## Step 3: 1024px stage (about $30–40)

Run only if step 2 passes.

- Cache about 150–200k images at 1024px: Pexels (already 1024px native) plus the native-high-resolution part of the existing pool.
- Train 5,000–8,000 steps from the step 2 checkpoint, mixed 1024/768/512, learning rate 2e-5.
- **Timestep shift:** published recipes use 3–4 at 1024px (SANA 4.0, SD3 3.0); ours was 1.5 at 768px. Use 3.0 for 1024px batches. The failed 1024px run used no shift and a learning rate of 1e-4.
- Small code task (free): the training script takes one high resolution and one shift today; it needs a second high-resolution pool or a per-resolution shift.

**Expected (estimate):** faces at 5–8% of image width become usable, finer texture overall. Cost per step is about 1.8 times the 768px cost.

**Go/no-go:** keep the 1024px checkpoint only if the 1024px grids beat the 768px grids on faces without smearing objects.

## Step 4: instruction editing (about $45–80)

Run after steps 2 and 3, since a better generator makes a better editor. Goal: basic instruction edits ("make the car red", "add a hat", "remove the person", "turn it into winter") without losing text-to-image quality.

**The architecture already supports it.** Checked in `hobby_image/dit.py`:
- The DiT accepts a two-panel canvas, `[target | source]`, with a learned left/right panel embedding; the loss is taken on the target half. Version 2 runs the same weights single-panel for text-to-image.
- There are 3 task embeddings (text-to-image uses task 0) and 2 spare mask input channels.
- So no new layers are needed. The v2 weights have not seen a source panel since v1, so the two-panel path must be retrained, not just switched on.

**Data (to verify before caching; only the first was confirmed to exist in today's research)**
- `UCSC-VLAA/GPT-Image-Edit-1.5M` (licence tag `other`): GPT-4o-quality edit pairs. Use a 200–300k subset.
- OmniEdit and UltraEdit: recalled from before, availability and licences not re-checked.
- ShareGPT-4o-Image and Echo-4o also ship edit or multi-reference subsets; check whether they are usable as pairs.
- Free extra pairs from our own cache: masked-region tasks (source = image with a region blanked, target = original) teach "keep everything else unchanged".

**Code tasks (free, before any spend)**
1. A pair source and cache format: source latent, target latent, instruction tokens.
2. Training: batches of two-panel samples (task 1 = edit) mixed with normal single-panel text-to-image batches (task 0).
3. Sampler: two-panel sampling with the clean source latent held fixed in the right panel, plus two guidance scales (image and text), as InstructPix2Pix does.
4. Optional paste-back: composite unchanged regions from the original image so untouched areas stay pixel-identical.

**Training**
- Start at 512px: a two-panel sample has twice the tokens, so a 512px edit batch costs about the same as a 768px text-to-image batch.
- 20,000–30,000 steps from the best checkpoint, learning rate 2e-5 to 5e-5, about 50% edit batches and 50% the normal text-to-image mix so generation is not forgotten.
- Cost estimate: caching 200–300k pairs (two images each) $20–40 depending on the step 1 caching result; training $20–35; evaluation about $5.

**How to judge it**
- A fixed sheet of about 30 edits across types: colour and material, add, remove, replace, background, style, lighting or season, and face-preserving edits.
- For each: did the edit happen, and did the rest of the image stay the same.
- Re-run the step 0 text-to-image grids to confirm generation did not regress.

**Expected (estimate)**
- Likely decent: global changes (style, lighting, season, background), colour and material changes, adding or removing one clear object.
- Likely weak: precise local edits, text, complex multi-part instructions (CLIP and T5-Large understand "what to draw" better than "what to change"), and keeping faces identical. The 32x autoencoder cannot reproduce fine detail, so untouched regions drift unless pasted back.

**Go/no-go:** after the first 5,000 steps, check the edit sheet. If the source image is not being preserved at all, stop and fix the conditioning path before spending the rest.

## Step 5: text rendering with glyph conditioning (about $1 to diagnose, then $25–40)

Decided 23 November 2026: glyph conditioning is the chosen route. Goal: short, large text that is spelled correctly (a word or two on a sign, poster, label or T-shirt). Small text and paragraphs are out of reach for this model.

**Why text is bad today (reasons, not yet measured)**
- The 32x autoencoder loses fine strokes; the model code's own notes say this latent is worse on fine text than a lower-compression one.
- T5 and CLIP read text as word pieces, not letters, so the model never sees the spelling.
- The training mix has little text-bearing imagery with the text quoted in the caption.

**5a. Diagnose first (about $1).** Same test as the face-size one: render words at several heights, pass them through the autoencoder alone, and find the smallest letter height that survives at 512, 768 and 1024px. This sets the minimum text size to train and promise.

**5b. Glyph conditioning (about $25–40, needs the step 4 two-panel code).**

*How it works:* the wanted text is rendered as a plain black-on-white image at its intended position and placed in the source panel. A third task ("draw this text in the scene", task id 2, currently unused) teaches the model to copy the letter shapes into the generated image instead of guessing the spelling.

*Data*
- Images with clear, large text plus the text string and its box. Candidates to verify: `data-archetype/hands_and_typography_1024`, AnyWord-3M, MARIO-10M, TextAtlas, and the text-heavy part of ShareGPT-4o-Image that is currently filtered out.
- Where a set has no boxes, run an open OCR model once at caching time to get strings and boxes, and drop images whose text is below the 5a size limit.
- Target 100–200k images. Caption keeps the text in quotes.

*Code tasks (free, before any spend)*
1. Glyph renderer: text strings and boxes to a black-on-white image at the training resolution, a few plain fonts.
2. Cache format: glyph latent, target latent, caption tokens (reuses the pair format from step 4).
3. Training: task 2 batches mixed with edit (task 1) and text-to-image (task 0) batches.
4. Inference helper: pull quoted strings from the prompt, place them with a default layout (centred, or a user-given box), render the glyph panel, sample two-panel.

*Training:* 10,000–15,000 steps from the step 4 checkpoint, at the highest resolution available, roughly 30% glyph, 20% edit and 50% text-to-image batches.

*Judging:* a fixed sheet of about 30 prompts with 1–3 word texts at different sizes and positions; exact-match legibility by eye, with an OCR model as a helper. Re-run the step 0 grids and the step 4 edit sheet to catch regressions.

*Expected (estimate):* much better spelling for short text at large sizes; text follows the given position. Style of lettering is limited to what the scene data shows.

*Go/no-go:* after 3,000 steps, check that generated text follows the glyph panel at all. If not, stop and fix the conditioning before spending the rest.

**Fallback, data only:** if step 4 is skipped, adding the same text-bearing images without the glyph panel ($20–30) makes big single words legible more often, but spelling stays unreliable.

**Will not fix:** small print, long sentences, dense layouts such as documents or menus. Text not quoted in the prompt gets no glyph and stays as weak as today.

## Optional steps (about $10–20 each, only if the above went well)

- **Face and hand loss weighting.** Weight the training loss higher inside person, face and hand boxes. One paper measured small, consistent gains. Needs boxes at caching time; the Pexels layout set ships them.
- **Latent perceptual loss.** The only loss change with evidence during finetuning; sharper detail, about 40% slower training, untested on this autoencoder.
- **Realism reward tuning as a removable LoRA.** Large human-rated gains reported on a 12B model only; similar methods made images worse, so treat as an experiment.

## Final check (about $5)

- All step 0 grids and the preference score on the final checkpoint, side by side with `model_v2_768`.
- GenEval 2 once, at the final resolution. Pass if GM is within about 2 points of 16.0.
- Update the improvement log and project memory.

## What this plan will not fix

- Hands and fine anatomy: plain finetuning leaves most hands implausible; the large gains in the literature need pose conditioning.
- Faces under about 50px at any resolution: an autoencoder limit.
- Counting above 4–5 and verbs: bound by model size and text encoder.

## Before any public release

- Pexels photos stay under the Pexels licence; the dataset card's licence tag covers the packaging only.
- FLUX-Reason-6M is FLUX.1-dev output, whose licence restricts training competing models.
- GenEval-style training data (Echo-4o, BLIP3o-60k) must be disclosed with any benchmark number.

## Order for tomorrow

| # | Step | Cost | Time | Needs |
|---|---|---|---|---|
| 0 | Reference grids and preference score | ~$3 | 20 min | go |
| 1 | Caching speed test on H100 | ~$1 | 15 min | go |
| 2a | Cache ~250k Pexels images at 768px | $8–20 | 1–2 h | step 1 result |
| 2b | People finetune, 8,000 steps | ~$7 | 1 h | 2a |
| 2c | Grids, compare with step 0 | ~$1 | 15 min | 2b |
| 3 | 1024px stage | $30–40 | 3–4 h | step 2 passes |
| 4 | Instruction editing (two-panel training) | $45–80 | 1 day incl. code | steps 2–3 done, data verified |
| 5 | Text rendering: autoencoder test, then glyph conditioning | $26–41 | 1 day incl. code | step 4 code |
| — | Final check | ~$5 | 45 min | last checkpoint |

Leftover test files on the Modal volume (`/cache/v2_smoke/`, `/cache/v2_smoke2/`) can be deleted at any time.
