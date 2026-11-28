# Scaling curves and saturation of small text-to-image diffusion / flow transformers

Notes on method: numbers below were read from arXiv HTML/PDF text, official blogs and model cards (fetched Nov 2026). Most papers publish metric-vs-steps curves only as figures, so step-resolved numbers are scarce; where a number comes from a figure-only source I say so. "Derived" marks my own arithmetic. GenEval is reported on both 0-1 and 0-100 scales depending on the paper.

## 1. What published training curves / budget tables exist for small T2I models?

### Takeaway
Published evidence consistently shows (a) alignment metrics rise as a very shallow power law in compute once a model is past its early phase (TIFA ~ C^0.02), (b) from-scratch small models (0.3-1.2B) trained on 25-50M images land at GenEval 0.46-0.70 depending mostly on recipe/data rather than steps, and (c) the largest late gains come from short, targeted post-training stages (3-15K steps), not from extending pretraining.

### Cited Findings

**Scaling-law style studies**
- Li et al. (Amazon, CVPR 2024) fit TIFA score S to compute, model size and data: S = 0.47·C^0.02 (C in GFLOPs), S = 0.77·N^0.11 (N in M params), S = 0.64·D^0.03 (D in M image-noun pairs), valid "in a range given sufficient training". Larger models are more sample-efficient, smaller models more compute-efficient. — [Li et al. 2404.02883](https://arxiv.org/html/2404.02883v1)
- Same paper, steps to a given alignment: SDXL UNet (2.4B) reaches 0.82 TIFA within 150K steps (batch 2048, 256px), ~6x faster than SD2 UNet (0.87B), which reaches only 0.80 TIFA / 0.2 ImageReward at 250K steps; SDXL's best is 0.84. A 0.9B PixArt-alpha variant gets 0.78 TIFA at 250K steps. Fixed-step comparisons use 600K steps. — [Li et al. 2404.02883](https://arxiv.org/html/2404.02883v1)
- Same paper, saturation at the top: scaling both channels and transformer depth beyond SDXL gives only slight TIFA gain, which the authors read as "a performance limit" under TIFA-like metrics. — [Li et al. 2404.02883](https://arxiv.org/html/2404.02883v1)
- "Efficient Scaling of Diffusion Transformers for T2I" (Amazon, 2412.12391): DiT variants 0.3B-8B trained at 256px, batch 2048, up to 600K steps on up to 600M images. A 1.7B LargeDiT is on par with SD2 UNet at 0.80 TIFA; 4.4B is near SDXL at 600K steps, and "further enlarging the model does not improve the performance" (7.6B ~ 4.4B). At 0.6B, U-ViT "converges slower but still results in competitive or better results at later stage". Their plotted TIFA curves span 50K-250K steps. — [2412.12391](https://arxiv.org/pdf/2412.12391)
- Abra (Aug 2026), flow-matching transformers from 60M to 2B params on DataComp-1B, 512px base, 10^19-10^22 FLOPs: training is compute-optimal at ~200 image tokens per parameter (TPP), 10x the LLM Chinchilla value; D and N should both scale as C^1/2. — [Abra 2608.17286](https://arxiv.org/abs/2608.17286)
- Abra: "diffusion models suffer almost no loss penalty when 2x overtrained (less than 0.5%)", whereas "undertraining diffusion models is catastrophic"; rule given: "far safer to err on the side of overtraining a small model than risk undertraining a large one". — [Abra 2608.17286](https://arxiv.org/pdf/2608.17286)
- Abra: FID, KID, CLIPScore, CMMD each follow a power law in compute with an irreducible offset, M(C) = A·C^-alpha + F_M. Per-metric compute-optimal TPP: KDD 121, DMMD 133, CLIPScore 153, FID 182, KID 257, CMMD 294. Optimal CFG decreases with both model size and training steps. — [Abra 2608.17286](https://arxiv.org/pdf/2608.17286)
- Abra, images processed at the final 400-TPP checkpoint: Abra-60M 23.4M images, 120M 46.1M, 250M 102.4M, 500M 194.6M, 1B 391.2M, 2B 770.1M (so 200 TPP is half of each). Over 10,000 steps the batch-to-batch loss noise on Abra-250M is 4-7x larger than the reducible-loss improvement in that window. — [Abra 2608.17286](https://arxiv.org/pdf/2608.17286)
- Abra, resolution: compute-optimal TPP rises with resolution, 165 / 202 / 235 / 247 at 256 / 384 / 512 / 768 px (fit with largest model 500M); "high-resolution training is compute bound, not data bound", fewer images per parameter are needed at higher resolution. — [Abra 2608.17286](https://arxiv.org/pdf/2608.17286)

**Budget tables of small/efficient models (end-point numbers)**

| Model | Denoiser params | Data | Training compute | GenEval | DPG | FID (COCO) | Source |
|---|---|---|---|---|---|---|---|
| PixArt-alpha | 0.61B | 25M | 753 A100 GPU-days (1,656 V100), $28.4K | 0.48 | 71.6 | 7.32 | [PixArt-alpha](https://arxiv.org/html/2310.00426), [SANA](https://arxiv.org/html/2410.10629) |
| PixArt-Sigma | 0.61B | 33M | 155 V100 GPU-days on top of alpha (derived sum of its Table 5) | 0.52 (512) / 0.54 (1024) | 79.5 / 80.5 | 6.34 / 6.15 | [PixArt-Sigma](https://arxiv.org/html/2403.04692), [SANA](https://arxiv.org/html/2410.10629) |
| SANA-0.6B | 0.59B | 50M | not stated | 0.64 | 84.3 (512) / 83.6 (1024) | 5.67 / 5.81 | [SANA](https://arxiv.org/html/2410.10629) |
| SANA-1.6B | 1.6B | 50M | not stated | 0.66 | 85.5 / 84.8 | 5.16 / 5.76 | [SANA](https://arxiv.org/html/2410.10629) |
| MicroDiT | 1.16B | 37M | 2.6 days on 8xH100, $1,890 | 0.46 | 72.9 (per E-MMDiT table) | 12.66 | [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811), [E-MMDiT](https://arxiv.org/html/2510.27135v1) |
| Nitro-T 0.6B (512px) | 0.61B | 35M | 440 MI300X GPU-hours | 0.48 | n/a | n/a | [AMD Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) |
| Nitro-T 1.2B (1024px) | 1.26B | 35M | 522 MI300X GPU-hours | 0.47 | n/a | n/a | [AMD Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) |
| E-MMDiT / Nitro-E 512 | 304M | 25M | 1.5 days on 8x MI300X | 0.66 (0.72 after GRPO) | 81.60 (82.04) | n/a | [E-MMDiT](https://arxiv.org/html/2510.27135v1) |
| E-MMDiT 1024 | 304M | 14M (stage 2) | n/a | 0.66 (0.71 after GRPO) | 82.35 (82.39) | n/a | [E-MMDiT](https://arxiv.org/html/2510.27135v1) |
| DiT-Air/B (256px ablation) | 321M | ~1.5B in-house pairs | 1M steps, batch 4096 | 70.4 | n/a | 16.0 | [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618) |
| DiT-Air/B-lite (attention shared) | 230M | same | same | 66.9 | n/a | 17.4 | [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618) |
| DiT-Air/B-lite (fully shared) | 49M | same | same | 58.4 | n/a | 14.8 | [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618) |
| DiT-Air/L-Lite | 0.7B trainable | in-house | 500K@256 + 100K@512 + SFT + reward FT | 78.4 (77.6 in appendix) | n/a | 23.1 | [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618) |
| HDM XUT-base (anime) | 343M | 7.6-8.5M Danbooru | 385 h on 4x RTX 5090, ~$535-620 | none reported | none | none | [HDM 2509.06068](https://arxiv.org/html/2509.06068v1) |
| AuroraIMG2-100M (256px) | 100.6M | 5.6M (FLUX-Reason-6M), ~21 epochs | 235K steps, batch 512, ~80 GPU-h on 1x RTX PRO 6000 | not reported | not reported | not reported | [AuroraIMG2-100M card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M) |

**Step-resolved numbers that are actually in text/tables**
- SANA (1.0) Complex-Human-Instruction ablation gives two points on a GenEval-vs-steps curve for the same model: 45.5 at 52K steps and 52.8 at 140K steps (user prompt only); with CHI 47.7 at 52K and 54.8 at 140K (+5K fine-tune). I.e. +7.3 GenEval for 2.7x more steps in mid-training. — [SANA 2410.10629](https://arxiv.org/html/2410.10629)
- SANA-1.5 Table 4: pre-training (">>200K" steps) then ~10K-step SFT: 0.6B 0.64 -> 0.68; 1.6B 0.66 -> 0.69; 4.8B (">>100K") 0.69 -> 0.72. — [SANA-1.5 2501.18427v4](https://arxiv.org/html/2501.18427v4)
- SANA-1.5: growing 1.6B -> 4.8B from the small model's weights reaches 0.70 GenEval with 60% fewer steps than from scratch. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- Lumina-Image 2.0 (2.6B) stage ablation (steps in K, DPG, GenEval): low-res stage 15K: 84.5 / 0.63; high-res stage 38K: 85.7 / 0.67; HQ tuning 1K: 86.6 / 0.71; HQ tuning 5K: 87.2 / 0.73; HQ tuning 11K: 87.6 / 0.72. — [Lumina-Image 2.0 2503.21758](https://arxiv.org/html/2503.21758)
- DiT-Air/XXL stage table (GenEval): pretrain 256px 71.1 -> pretrain 512px 74.2 -> supervised fine-tune (2.5K steps, batch 64, 1,033 curated pairs) 79.0 -> reward fine-tune (4.8K steps, batch 64, 2,000 lowest-scoring prompts, HPSv2) 82.9. FID moves the other way: 12.0 -> 13.0 -> 22.5 -> 32.2. — [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)
- PixArt-Sigma resolution adaptation: starting from a 256px checkpoint (FID 16.56, CLIP 0.270 at 20K steps), 256->512 finetune gives FID 9.75 / CLIP 0.272 after 1K steps and FID 8.91 / CLIP 0.276 after 100K steps. — [PixArt-Sigma](https://arxiv.org/html/2403.04692)
- MicroDiT: small-scale MoE ablation showed no gain in a 60K-step schedule (FID 6.92 -> 6.98), attributed to the short schedule; at large scale MoE improved FID-30K 13.7 -> 12.7. No step ablation for the large-scale runs. — [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811)

### Inferences
- With TIFA ~ C^0.02, doubling total training compute for an already-converged small model predicts about a 1.4% relative alignment gain (2^0.02 = 1.014, derived). That is the "just keep training on the same data" baseline and it is tiny compared with the +3 to +9 GenEval jumps reported for short targeted stages.
- Derived throughput yardstick: E-MMDiT (304M, DC-AE-class latents, 512px) ran 150K iterations at batch 2048 (= 307M samples) in ~1.5 days on 8 MI300X, i.e. roughly 300 samples/s per top-end GPU. At that rate 20-25 single-GPU hours is ~21-27M samples at 512px, about 7-9% of E-MMDiT's whole schedule, and about 14-18 passes over a 1.5M-image set. This assumes cached latents/text features and similar efficiency; the hobby model's own throughput should be substituted.
- Abra's image counts imply a ~333M model is compute-optimal at very roughly 65-70M image-samples seen at 512px (interpolating its 250M and 500M rows at 200 TPP) and loses <0.5% loss when trained to 2x that. If the hobby model has seen fewer than ~60M samples in total, it is on the under-trained side where more steps still pay in loss; whether its 1.5M unique images (vs DataComp-1B) support that is not answered by Abra (see Gaps).
- FID and compositional scores can move in opposite directions under post-training (DiT-Air: GenEval +8.7 while FID nearly tripled), so "quality" and "compositional" returns must be tracked separately.

### Gaps
- No paper found publishes a numeric GenEval/DPG-vs-steps table for a sub-600M model over a full run; SANA, PixArt, Li et al., DiT-Air and Abra give curves as figures only. The step-resolved numbers above are the only ones I could extract from text.
- SANA's per-stage step counts, batch size and GPU-days are not in the paper HTML I read. SANA-Sprint, KOALA, Würstchen-internal curves, SnapGen training curves and "Scaling laws for diffusion transformers" (Liang et al. 2024) were not fetched; Abra says Liang et al. recommend scaling model size faster than data, which Abra disputes — [Abra](https://arxiv.org/pdf/2608.17286).
- Abra's tokenizer/patching (tokens per 512px image) was not extracted, so converting 200 TPP into DC-AE f32 tokens is not possible from my notes; only its image counts are usable.
- Nitro-T blog internal inconsistency: text says SD1.5 used "roughly 9.5x" more GPU resources, table implies ~120-142x. — [AMD Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html)

## 2. Steps vs data vs captions at fixed small size; is there a parameter ceiling for compositional skills at 300-600M?

### Takeaway
At fixed small size, data/caption quality and targeted post-training move compositional scores far more than extra steps; a 300-600M denoiser has reached GenEval 0.64-0.72 zero-shot-ish and ~0.70 at 321M in the best-resourced study, while 0.78-0.83 has only been shown at 0.7B+ with SFT/reward tuning. There is evidence of a soft capacity effect (N^0.11; 49M -> 230M -> 321M = 58.4 -> 66.9 -> 70.4) but no hard ceiling at 300M has been demonstrated, and counting/position remain the weakest skills at every size.

### Cited Findings

**Data and captions**
- Synthetic captions at fixed model and steps (SD2 UNet 0.87B, 250K steps): LensArt 0.810 TIFA / 0.345 ImageReward / FID 17.9; + top-5 synthetic captions 0.835 / 0.524 / 18.9. — [Li et al.](https://arxiv.org/html/2404.02883v1)
- Li et al.: data scaling "noticeably" helps smaller models, combined LensArt+SSTK (610M) trains faster and reaches a higher ceiling than either alone; SDXL on the combined set hits 0.82+ TIFA in 100K steps, 2.5x faster than on LensArt alone; TIFA correlates linearly with image-noun pair count; quality/diversity matter more than raw size. — [Li et al.](https://arxiv.org/html/2404.02883v1)
- 0.6B U-ViT trained on LensArt with 50/50 original+long synthetic captions beats both original captions and the SSTK set ("T2I models scale better with long captions"); scaling 250M -> 600M images improves TIFA and ImageReward "regardless of the choice of architecture". — [2412.12391](https://arxiv.org/pdf/2412.12391)
- MicroDiT: adding ~40% synthetic images (JourneyDB, DiffusionDB) to real data left FID (12.72 -> 12.66) and GenEval (0.46 -> 0.46) unchanged, raised CLIP 26.67 -> 28.14 and GPT-4o preference (63% vs 21% on PartiPrompts). — [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811)
- SANA: prompt-side changes (Complex Human Instruction) are worth about +2 GenEval at both 52K and 140K steps; caption sampling by CLIP score changes CLIP 27.10 -> 27.26 at 65K iterations (FID flat). — [SANA](https://arxiv.org/html/2410.10629)
- SANA-1.5's GenEval-style SFT set: 144,291 images from 18,240 prompts (avg 7.91 verified-correct images per prompt, cap 10); the HQ fine-tune set is 3M of the 50M pretraining samples with CLIP score > 25. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- E-MMDiT: stage 2 is 50K iterations on synthetic data only (after 100K on all 25M), and 2K iterations of GRPO with a GenEval + HPSv2.1 reward lifts GenEval 0.66 -> 0.72 at 512px (DPG 81.60 -> 82.04, IR/HPS unchanged). — [E-MMDiT](https://arxiv.org/html/2510.27135v1)

**Model size**
- TIFA ~ N^0.11: a 2x parameter increase predicts ~8% relative alignment gain (derived from the fit), vs ~1.4% for 2x compute and ~2% for 2x data. — [Li et al.](https://arxiv.org/html/2404.02883v1)
- DiT-Air size ladder under identical data/steps (1M steps, 256px): 49M 58.4, 230M 66.9, 321M 70.4 GenEval; a 631M/902M MMDiT/B gets 69.8 (both). Text encoder choice at 321M moves GenEval 65.3 (T5-XXL) / 70.4 (CLIP) / 72.6 (LLM). — [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)
- SANA 0.6B vs 1.6B: 0.64 vs 0.66 GenEval, 84.3 vs 85.5 DPG (512px); after ~10K-step SFT 0.68 vs 0.69; 4.8B gets 0.72 pre / 0.81 after post-training. — [SANA](https://arxiv.org/html/2410.10629), [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- SANA-1.5 depth pruning: 4.8B 0.693 -> pruned 1.6B 0.571 -> 0.672 after 100 fine-tuning steps on one GPU (vs 0.664 for native SANA-1.0 1.6B). — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- AuroraIMG2 hobby ladder on GenEval 2: 50.4M -> 100.6M params raised Soft-TIFA GM 6.00 -> 10.80, AM 36.03 -> 48.62, count 17.52 -> 33.26, position 18.16 -> 35.11 (self-reported; versions also differ in training). — [AuroraIMG2-100M card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

**Per-skill profile (where the ceiling shows)**
- GenEval per category, small/cheap models: MicroDiT 1.16B: single 0.97, two 0.47, counting 0.33, colors 0.78, position 0.09, color-attr 0.20; PixArt-alpha 0.6B: 0.98 / 0.50 / 0.44 / 0.80 / 0.08 / 0.07. — [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811)
- SANA-0.6B: two-object 0.76, counting 0.64, color-attr 0.39 (overall 0.64); SANA-1.6B 0.77 / 0.62 / 0.47. — [Lumina-Image 2.0 table](https://arxiv.org/html/2503.21758)
- SANA-1.5 4.8B before vs after post-training: counting 0.77 -> 0.86, position 0.34 -> 0.59, color-attr 0.54 -> 0.65, colors 0.87 -> 0.84, overall 0.72 -> 0.81. Best-of-2048 with a VLM judge then reaches 0.96 (position 0.96); the text says 1.6B with inference scaling beats 4.8B without. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- SnapGen (0.38B, distilled from SD3.5-Large): GenEval reported as 0.66 with KD vs 0.61 without, DPG 81.1 (search-snippet level; a supplementary table shows different-looking numbers and I did not verify against the PDF). — [SnapGen 2412.09619](https://arxiv.org/abs/2412.09619v1)

**Best scores at this size (summary)**
- GenEval, ~300-600M denoisers: SANA-0.6B 0.64 (0.68 with SFT), E-MMDiT 304M 0.66 (0.72 GRPO), DiT-Air/B 321M 70.4 (256px, 1.5B-pair data), SnapGen 0.38B ~0.66 (unverified). DPG: SANA-0.6B 84.3, E-MMDiT 81.6-82.4, PixArt-Sigma 80.5. — [SANA](https://arxiv.org/html/2410.10629), [SANA-1.5](https://arxiv.org/html/2501.18427v4), [E-MMDiT](https://arxiv.org/html/2510.27135v1), [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)
- Nearest larger reference: DiT-Air/L-Lite (0.7B trainable) 78.4 after SFT + reward tuning; DiT-Air/XXL (2.8B trainable) 82.9. — [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)

### Inferences
- The hobby model's GenEval ~0.83 (not zero-shot) is above every published sub-600M number I found and equals DiT-Air/XXL's post-reward-tuning score; published analogues show such scores are obtained through GenEval-shaped SFT/reward data rather than capacity. Its original-GenEval headroom is therefore small and partly benchmark-fitted; GenEval 2 is the more informative yardstick.
- Published 300M-class models get most of the way to their 0.6-1.6B siblings on GenEval/DPG (SANA 0.6B vs 1.6B differ by 0.02 GenEval, 1.2 DPG; DiT-Air 321M vs 631-902M MMDiT are within 1 point). A capacity ceiling is more visible in hard multi-atom prompts (see Q3) than in original GenEval.
- Ranking of levers at fixed small size, by reported effect: targeted SFT/reward/RL stage (+3 to +9 GenEval for 2-10K steps) > caption quality/length (+2.5 TIFA points at fixed steps) ~ text encoder choice (up to 7 GenEval at 321M) > 2x data > 2x steps.

### Gaps
- No controlled study isolates counting/spatial/binding ceilings versus parameters below 1B with everything else fixed; DiT-Air's size ladder reports only overall GenEval in text.
- No DPG-Bench or GenEval 2 numbers found for E-MMDiT-class models beyond those listed; DPG for Nitro-T not reported.
- SnapGen numbers need verification against the paper PDF; KOALA, Würstchen, SANA-Sprint, Lumina-Next internals not checked.

## 3. GenEval 2 (Soft-TIFA): reference scores and small-model results

### Takeaway
On GenEval 2, even frontier models are far from saturated (Gemini 2.5 Flash Image Soft-TIFA GM 44.6, Qwen-Image 33.8, SD3/FLUX ~21-23), and the hobby model's GM 16.0 / AM 59.6 sits between SDXL (9.1 / 50.1) and SD3-medium (21.3 / 66.3). The only other small-model entries found are self-reported ~100M hobby models at GM 6-11.

### Cited Findings
- GenEval 2 (Kamath et al., Meta FAIR, arXiv 2512.16853, Dec 2025): 800 prompts, 100 per atom count 3-10; Soft-TIFA uses Qwen3-VL-8B; AUROC vs humans 94.5 (GM) / 93.0 (AM) vs VQAScore 92.4 and TIFA 91.6. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Soft-TIFA scores (AM / GM, %), with human atom-level / prompt-level in brackets: SD 2.1 40.8 / 5.2 [33.7 / 2.5]; SDXL 50.1 / 9.1 [45.3 / 4.3]; SD3-medium 66.3 / 21.3 [64.5 / 14.0]; SD3.5-large 69.7 / 22.8 [67.8 / 14.3]; Flux.1-dev 67.1 / 21.1 [67.0 / 15.3]; Bagel+CoT 70.9 / 23.1 [71.7 / 16.0]; Qwen-Image 80.8 / 33.8 [82.0 / 26.8]; Gemini 2.5 Flash Image 82.8 / 44.6 [84.4 / 31.0]. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Human per-skill accuracy (object / attribute / count / position / verb): SD2.1 55.1 / 30.4 / 22.3 / 11.7 / 17.8; SDXL 74.1 / 42.4 / 28.7 / 16.0 / 28.9; SD3 87.0 / 65.5 / 49.9 / 41.0 / 46.7; SD3.5-L 91.6 / 70.3 / 52.2 / 39.5 / 55.6; Flux 88.4 / 68.3 / 55.6 / 37.0 / 44.4; Qwen 99.1 / 85.6 / 70.3 / 60.2 / 71.1; Gemini 99.0 / 91.4 / 70.1 / 70.2 / 86.7. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Human prompt-level accuracy by atom count (3,4,5,6,7,8,9,10): SDXL 24, 8, 2, 0, 0, 0, 0, 0; SD3 52, 30, 16, 8, 0, 4, 2, 0; Flux 48, 28, 16, 26, 4, 0, 0, 0; Qwen 58, 46, 40, 34, 10, 20, 4, 2; Gemini 58, 58, 42, 36, 18, 20, 12, 4. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Prompt rewriting helps prompt-level human score mainly for big models: Flux 15.3 -> 29.5, Qwen 26.8 -> 35.8, SD3.5-L 14.3 -> 19.0, SD3-medium 14.0 -> 15.8. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Original GenEval is saturated and drifts: reported vs human scores diverge by up to 17.7 points (Gemini 75.4 reported vs 93.1 human); SD 2.1 44.8, SDXL 53.5, SD3-medium 69.8, Qwen-Image 81.4 reported. — [GenEval 2](https://arxiv.org/html/2512.16853v1)
- Small-model GenEval 2 entries (self-reported on a model card; settings differ across rows): AuroraIMG2-100M (100.6M, 256px) GM 10.80 / AM 48.62; Surjo-Image-Preview (108.3M) 8.07 / 42.30; Supra2-IMG (104.1M) 6.80 / 36.38; AuroraIMG2-50M-Preview 6.00 / 36.03. AuroraIMG2-100M per-skill AM: object 68.21, attribute 56.34, position 35.11, count 33.26, verb 3.18; GM by atom count 3..10: 12.59, 20.71, 19.10, 12.23, 7.01, 6.35, 6.02, 2.38. — [AuroraIMG2-100M card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

### Inferences
- The hobby model (333M, GM 16.0 / AM 59.6) is at roughly 75% of SD3-medium's GM (2B) and well above SDXL (2.6B); the gap to the 2B-12B open models is ~5-7 GM points, i.e. about two more "+2-3 GM" finetune jumps of the kind already observed, if they keep coming.
- Because GM is a geometric mean over atoms, it is dominated by the weakest skill per prompt (count, position, verb for all models). AM 59.6 -> SD3's 66.3 is the relevant atom-level gap; closing GM likely requires lifting count/position/verb rather than more general training.
- A 100M model trained for 80 GPU-hours reaching GM 10.8 (above SDXL) on a reasoning-caption dataset suggests GenEval 2 at this level is driven more by caption/data design than by parameters.

### Gaps
- No GenEval 2 numbers found for SANA, PixArt-alpha/Sigma, Lumina, E-MMDiT, SnapGen or any 300-600M published model; the paper evaluates only the eight models above and I found no public leaderboard listing more.
- Soft-TIFA per-skill and per-atom numbers for the reference models are in figures only; the per-skill table above is human-rated, not Soft-TIFA.
- The small-model entries are unverified self-reports with differing sampling settings.

## 4. Multi-stage resolution schedules and how long the high-res stage needs

### Takeaway
In published recipes the high-resolution stage is short in steps (3-20% of low-res steps) but not cheap (often 20-45% of compute), and high-res adaptation saturates within a few thousand steps: most of the benefit arrives in 1-5K steps, with small or even negative further change by 10-100K.

### Cited Findings
- PixArt-alpha stages (steps, V100 GPU-days): 256px ImageNet 300K / 88; 256px SAM 10M 150K / 672; 256px HQ 14M 90K / 416; 512px HQ 100K / 320; 1024px HQ 16K / 160. Total 1,656 V100 = 753 A100 GPU-days. — [PixArt-alpha](https://arxiv.org/html/2310.00426)
- PixArt-Sigma (weak-to-strong from alpha): VAE adaptation 8K steps (converges "at 2K training steps"); 256px alignment 80K; 512px 10K (30 V100 days); 1024px 5K (50 V100 days); 2K-res 4K steps on 300K images; 4K-res 2K steps on 100K images; "visually pleasing" outputs within 100 iterations after PE interpolation. — [PixArt-Sigma](https://arxiv.org/html/2403.04692)
- PixArt-Sigma 256->512: 1K steps FID 9.75 / CLIP 0.272; 100K steps FID 8.91 / CLIP 0.276. — [PixArt-Sigma](https://arxiv.org/html/2403.04692)
- MicroDiT: 256px 250K masked + 30K unmasked steps; 512px 50K masked + 5K unmasked; phase 1 = 56% of the $1,890, phase 2 = 44%. — [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811)
- Nitro-T 1.2B: 512px 100K steps, then 1024px 20K steps (both 50% masking, batch 2048). — [AMD Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html)
- E-MMDiT: 100K iterations at 512px on all data, then 50K iterations on synthetic data at 512 or 1024px; the 1024 model scores the same GenEval (0.66) with DPG 82.35 vs 81.60 and HPS 30.16 vs 29.82. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- Lumina-Image 2.0 (2.6B): 256px 144K steps on 100M images (191 A100 days); 1024px 40K steps on 10M (176 days); HQ tuning 1024px 15K steps on 1M (224 days). Stage ablation: HQ tuning at 1K / 5K / 11K steps gives GenEval 0.71 / 0.73 / 0.72 and DPG 86.6 / 87.2 / 87.6. — [Lumina-Image 2.0](https://arxiv.org/html/2503.21758)
- DiT-Air: 500K steps at 256px (batch 4096) then 100K at 512px (batch 2048); 256 -> 512 pretraining moved GenEval 71.1 -> 74.2 (XXL). — [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)
- HDM (343M, 4x RTX 5090): 256px 20 epochs / 152.5M samples / 174 h; 512px 5 epochs / 42.3M / 120 h; 768px 1 epoch / 8.47M / 42 h; 1024px 1 epoch / 3.65M / 49 h. — [HDM](https://arxiv.org/html/2509.06068v1)
- SANA: 2K/4K positional-encoding fine-tuning is about 10K iterations; SANA-0.6B scores GenEval 0.64 at both 512 and 1024, DPG 84.3 vs 83.6. — [SANA](https://arxiv.org/html/2410.10629)
- Li et al.: models keep their relative ranking when moved from 256 to 512 training, so low-res metrics predict high-res ordering. — [Li et al.](https://arxiv.org/html/2404.02883v1)
- Abra: high-res training is "compute bound, not data bound". — [Abra](https://arxiv.org/pdf/2608.17286)

### Inferences
- High-res steps as a fraction of the preceding lower-res steps (derived): PixArt-alpha 1024 = 16% of 512 steps and 3% of all 256 steps; Nitro-T 20%; MicroDiT 20%; Lumina 2.0 38% (incl. HQ tuning); HDM samples seen at 768+1024 = 6% of samples at 256+512. The hobby model's 8K mixed 768/512 steps on 343K images is in the same regime as PixArt-Sigma's 5K-step 1024 stage and Lumina's 5K-step HQ optimum.
- Resolution stages mostly buy fidelity/detail and a few points of DPG/GenEval (+3 at most in DiT-Air and Lumina), and compositional scores are flat across resolution for SANA and E-MMDiT. Extending the 768px stage well beyond ~10K steps is unlikely to add much on GenEval 2; Lumina's GenEval already dipped between 5K and 11K HQ steps.
- Cost per step roughly scales with tokens, so on DC-AE f32 a 768px step costs ~2.25x a 512px step and a 1024px step ~4x; a 20-25 GPU-hour budget spent at high res buys proportionally fewer samples.

### Gaps
- SANA's own 512->1024 step allocation was not found in the paper text.
- No source gives a fine-grained metric-vs-steps curve for a high-res finetune of a sub-600M model beyond the PixArt-Sigma 1K-vs-100K pair.
- I found no published confirmation of the user's observed failure of a 1024px polish stage; nothing here explains it specifically.

## 5. Are finetuning returns step-like (new data source / bottleneck = new jump) rather than smoothly diminishing?

### Takeaway
Yes, the published stage tables look step-like: each new stage (resolution, HQ data, compositional SFT, reward/RL tuning, inference scaling) adds a discrete +2 to +9 GenEval that saturates in 1-10K steps, while continuing any one stage flattens or regresses. No paper frames it as a law, and several jumps trade off FID or other skills.

### Cited Findings
- DiT-Air/XXL stacked stages: +3.1 (512px pretrain), +4.8 (2.5K-step SFT on 1,033 pairs), +3.9 (4.8K-step reward fine-tune on 2,000 hard prompts) GenEval; T2I-CompBench 50.7 -> 51.7 -> 55.3 -> 59.5; FID 12.0 -> 13.0 -> 22.5 -> 32.2. — [DiT-Air](https://ar5iv.labs.arxiv.org/html/2503.10618)
- Lumina-Image 2.0: low-res 0.63 -> high-res 0.67 -> HQ tuning 0.71 after only 1K steps -> 0.73 at 5K -> 0.72 at 11K (DPG keeps creeping 86.6 -> 87.2 -> 87.6). — [Lumina-Image 2.0](https://arxiv.org/html/2503.21758)
- SANA-1.5: ~10K-step SFT gives a nearly size-independent +3-4 GenEval (0.6B +4, 1.6B +3, 4.8B +3); the released 4.8B goes 0.72 -> 0.81 with the post-training data, with position 0.34 -> 0.59 and counting 0.77 -> 0.86 but colors 0.87 -> 0.84, FID 5.42 -> 5.99, DPG 85.0 -> 84.7. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- E-MMDiT: 2K iterations of GRPO give +0.06 (512) / +0.05 (1024) GenEval with DPG nearly flat (+0.44 / +0.04). — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- SANA-1.5 inference scaling is another discrete lever independent of training: 0.81 -> 0.96 GenEval with best-of-2048 and VILA-Judge; an "SD1.5 + inference scaling" row shows 0.42 -> 0.87 (row attribution is ambiguous in the paper table). — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- Fast saturation of adaptation-type stages: pruned SANA 1.6B recovers 0.571 -> 0.672 in 100 steps; PixArt-Sigma VAE swap converges at 2K steps; PixArt-alpha notes the aesthetics stage "converges significantly faster" due to earlier stages. — [SANA-1.5](https://arxiv.org/html/2501.18427v4), [PixArt-Sigma](https://arxiv.org/html/2403.04692), [PixArt-alpha](https://arxiv.org/html/2310.00426)
- Counter-example where a new data source gave no compositional jump: MicroDiT's added synthetic data left GenEval at 0.46. — [MicroDiT](https://ar5iv.labs.arxiv.org/html/2407.15811)
- Smooth-regime contrast: within a single stage, alignment follows a shallow power law in compute (TIFA ~ C^0.02) and loss/FID follow C^-alpha plus an irreducible floor. — [Li et al.](https://arxiv.org/html/2404.02883v1), [Abra](https://arxiv.org/pdf/2608.17286)

### Inferences
- The user's own observation (+2-3 GenEval 2 GM per ~$20 targeted finetune) matches the literature pattern: gains are per-bottleneck steps, each saturating in under ~10K steps. The implication for ~$150 is that it buys several distinct interventions (each a few GPU-hours) rather than one long run; a single 20-25 hour continuation of the current recipe would be expected to sit on the flat C^0.02 part of the curve.
- Levers with published precedent that the model has not necessarily used: reward/RL tuning against a compositional metric (E-MMDiT GRPO, DiT-Air reward FT: +4 to +6 GenEval in 2-5K small-batch steps), verified-correct synthetic SFT sets targeted at count/position (SANA-1.5), a better/LLM text encoder (DiT-Air: up to +7 GenEval at 321M, requires retraining), distillation from a large teacher (SnapGen: ~+5 GenEval, unverified), and best-of-N with a VLM judge at inference.
- Stacked jumps are not free: every published stack shows a side cost (FID up, colors or DPG slightly down), and benchmark-shaped SFT/reward data makes original GenEval non-zero-shot. Expect GenEval 2 gains to be smaller than GenEval gains for the same intervention; none of the papers above report GenEval 2 before/after.
- Run-to-run noise matters at this scale: with 800 prompts and GM in the mid-teens, a +2-3 GM step should be confirmed with multiple seeds before attributing it to an intervention (no source quantifies Soft-TIFA seed variance; this is a caution, not a cited fact).

### Gaps
- No source measures how many successive targeted finetunes can be stacked on a ~300M model before gains stop, or reports GenEval 2 deltas for any post-training method.
- No published seed-variance / confidence-interval figures for Soft-TIFA GM were found.
- Blog-style low-budget write-ups with before/after numbers across stages are scarce: HDM reports no metrics at all, and AuroraIMG2 reports only final scores.
