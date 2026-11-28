# Small / budget T2I model recipes and the GenEval 2 landscape (research notes, 2026-11-22)

Conventions used throughout:
- "Fetched" = I read the primary page. "Snippet" = the number came from a search-result summary and was not checked against the primary page. "Aggregator" = third-party leaderboard (sota2.com), not checked against the source paper.
- GenEval 2 scores are Soft-TIFA in percent. AM = atom-level arithmetic mean, GM = prompt-level geometric mean.
- Reference model for these notes: HobbyLM-Image v2, 333M, DC-AE f32c32, CLIP-L + FLAN-T5-Large, GenEval 0.78 (not zero-shot), GenEval 2 GM 11.3 / AM 51.8 at 512px.

---

## 1. Model-by-model comparison: architecture, data, compute, benchmark numbers. Which reach GenEval >= 0.7 and with what?

### Takeaway
Among sub-500M models, zero-shot-style GenEval tops out at about 0.66-0.72 (SnapGen 0.66, E-MMDiT 0.66, SnapGen++-small 0.70, DreamLite 0.72), and every one that reaches 0.70 or more used either a large-teacher distillation stage, an RL stage, or both; the only budget recipes under about $2,000 with published scores (MicroDiT, Nitro-T) sit at 0.46-0.48. No sub-1B research model has a published GenEval 2 score; the only sub-1B GenEval 2 numbers are from hobby model cards (best: AuroraIMG2-100M, GM 10.80 / AM 48.62), which HobbyLM-Image v2 (GM 11.3 / AM 51.8) already exceeds.

### Cited Findings

**Summary table (overall scores; per-category GenEval follows below)**

| Model | Denoiser params | Autoencoder | Text encoder | Data | Compute / cost | Res. | GenEval | DPG | Other | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| SANA-0.6B | 590M | DC-AE f32c32 | Gemma-2-2B + CHI | not stated in paper (Nitro-T blog lists 50M for Sana-1.6B) | not stated | 512 / 1024 | 0.64 / 0.64 | 84.3 / 83.6 | FID 5.67 / 5.81 | [SANA](https://arxiv.org/html/2410.10629) |
| SANA-1.6B | 1,604M | DC-AE f32c32 | Gemma-2-2B | same | not stated | 512 / 1024 | 0.66 / 0.66 | 85.5 / 84.8 | FID 5.16 / 5.76 | [SANA](https://arxiv.org/html/2410.10629) |
| SANA-1.5 4.8B (pre-train) | 4.8B | DC-AE f32c32 | Gemma-2-2B | ~50M pre-train | 64 A100, >100K steps | 1024 | 0.72 | 85.0 | FID 5.42 | [SANA-1.5](https://arxiv.org/html/2501.18427v4) |
| SANA-1.5 4.8B (final) | 4.8B | same | same | + ~3M SFT + 144,291 GenEval-style Flux-Schnell images | + ~10K SFT steps | 1024 | 0.81 (not zero-shot) | 84.7 | FID 5.99 | [SANA-1.5](https://arxiv.org/html/2501.18427v4) |
| SANA-1.5 1.6B (pruned from 4.8B, fine-tuned) | 1.6B | same | same | same | ~100 fine-tune steps on 1 GPU | 1024 | 0.672 (vs 0.664 from scratch) | n/a | | [SANA-1.5](https://arxiv.org/html/2501.18427v4) |
| SANA-Sprint 0.6B (snippet) | 0.6B | DC-AE f32c32 | Gemma-2-2B | distilled from SANA | n/a | 1024 | 0.72 (1 step), 0.76 (4 steps) | n/a | FID 7.04 / 6.48 | [SANA-Sprint project page](https://nvlabs.github.io/Sana/Sprint/), [paper](https://arxiv.org/html/2503.09641v4) |
| SANA-Sprint 1.6B (snippet) | 1.6B | same | same | same | n/a | 1024 | 0.74 (1 step), 0.77 (4 steps) | n/a | FID 7.59 (1 step) | [paper](https://arxiv.org/html/2503.09641v4) |
| PixArt-alpha | 0.61B | SD VAE f8c4 | T5-XXL | 25M | 753 A100 GPU-days, $28,400 (v1; later versions say $26,000) | 512 / 1024 | 0.48 / 0.47-0.48 | 71.6 / 71.1 | FID-30K 7.32 | [PixArt-alpha](https://arxiv.org/pdf/2310.00426), [SnapGen tables](https://arxiv.org/html/2412.09619v1), [MicroDiT tables](https://arxiv.org/html/2407.15811) |
| PixArt-sigma | 0.61B | SDXL VAE f8c4 | T5-XXL | 33M (>1K res, 2.3M ~4K) | fine-tune from alpha at ~9% of alpha's GPU-days (snippet) | 512 / 1024 | 0.52 / 0.53-0.54 | 79.5-80.5 / 80.5 | | [PixArt-sigma](https://arxiv.org/html/2403.04692v2), [SANA](https://arxiv.org/html/2410.10629) |
| Lumina-Next | 2.0B | SDXL VAE | Gemma-2B | n/a | n/a | 1024 | 0.46 | 74.6 | | [SANA](https://arxiv.org/html/2410.10629) |
| Lumina-Image 2.0 | 2.6B | FLUX VAE | Gemma (variant unverified) | multi-stage; size not confirmed | not found | 1024 | 0.73 | 87.2 | | [Lumina-Image 2.0](https://arxiv.org/pdf/2503.21758), [E-MMDiT table](https://arxiv.org/html/2510.27135v1) |
| SnapGen | 379M UNet | SD3 VAE encoder f8c16 + 1.38M tiny decoder | CLIP-L + CLIP-G + Gemma-2-2b | size not stated | 64 A100 (8x8); steps not reported | 256 -> 512 -> 1024 | 0.66 (0.61 w/o KD); 0.63 at 8 steps, 0.61 at 4 steps | 81.1 (76.3 w/o KD) | ImageNet FID 2.06 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| SnapGen++ tiny / small / full | 0.3B / 0.4B / 1.6B DiT | Qwen-Image VAE | TinyCLIP + Gemma3-4b-it | not stated | not stated | 256 -> 1024 | 0.69 / 0.70 / 0.76 | 84.6 / 85.2 / 87.2 | T2I-CompBench 0.502 / 0.506 / 0.536 | [SnapGen++](https://arxiv.org/html/2601.08303) |
| E-MMDiT (Nitro-E) | 304M | DC-AE f32 + extra 2x/4x token compression | Llama 3.2-1B | 25M (SA1B 11.1M real, JourneyDB 4.4M, FLUX-generated 9.5M) | 8 MI300X, ~1.5 days (12 GPU-days); batch 2048; 100k + 50k steps | 512 / 1024 | 0.66 / 0.66; with GRPO 0.72 / 0.71 | 81.60 / 82.35 | HPS 29.82 | [E-MMDiT](https://arxiv.org/html/2510.27135v1) |
| DreamLite | 0.39B UNet (pruned SnapGen design) | TAESD-style TinyVAE f8c4 | Qwen3-VL-2B | ~20M T2I + 1.74M edit + 0.5M SFT | not reported; batch 576 | 256 -> 512 -> 1024 | 0.72 (0.70 after 4-step DMD) | 85.8 | ImgEdit 4.11 | [DreamLite](https://arxiv.org/html/2603.28713v1) |
| MicroDiT | 1.16B sparse DiT (MoE) | SDXL VAE f8c4 (16-ch variant worse) | DFN-5B CLIP | 37M (22M real + 15M synthetic) | 2.6 days on 8xH100 (6.6 days 8xA100), $1,890 | 256 -> 512 | 0.46 (0.40 with 16-ch VAE) | 72.9 (via E-MMDiT table) | FID-30K 12.66 | [MicroDiT](https://arxiv.org/html/2407.15811) |
| Nitro-T 0.6B | 0.61B DiT | DC-AE f32 | Llama 3.2-1B | ~35M (SA1B 10M, CC12M 7M, DiffusionDB 14M, JourneyDB 4M) | 440 MI300X GPU-hours (~18 GPU-days) | 512 | 0.48 | n/a | HPS 29.6 | [Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) |
| Nitro-T 1.2B | 1.26B MMDiT | DC-AE f32 | Llama 3.2-1B | ~35M | 522 MI300X GPU-hours | 1024 | 0.47 | n/a | HPS 28.65 | [Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) |
| HDM XUT-base | 343M | SDXL VAE + EQ-VAE fine-tune | Qwen3-0.6B | Danbooru2023 7.6M (anime) | 4x RTX 5090, ~385 h, $535-620 rented | 256 -> 512 -> 768 -> 1024 | none reported | none | no quantitative eval at all | [HDM](https://arxiv.org/html/2509.06068v1) |
| Wuerstchen | 0.99B | 42x compression cascade | CLIP | 1,420M | 128.1 8xA100-days | 1024 | 0.45 | n/a | FID-30K 23.60 | [MicroDiT tables](https://arxiv.org/html/2407.15811), [Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) |
| Hunyuan-DiT | 1.5B | SDXL VAE | CLIP + T5 | n/a | n/a | 1024 | 0.63 | 78.9 | | [SANA](https://arxiv.org/html/2410.10629) |
| Meissonic (masked) | 1B | VQ | CLIP | n/a | not found | 1024 | 0.54 | 65.3 | | [DreamLite tables](https://arxiv.org/html/2603.28713v1) |
| Playground v2.5 | 2.6B | SDXL VAE | CLIP x2 | n/a | n/a | 1024 | 0.56 | 75.5 | | [SANA](https://arxiv.org/html/2410.10629) |
| SDXL | 2.6B | f8c4 | CLIP-L + OpenCLIP-G | n/a | n/a | 1024 | 0.55 | 74.7 | GenEval 2 GM 9.1 / AM 50.1 | [SANA](https://arxiv.org/html/2410.10629), [GenEval 2](https://arxiv.org/html/2512.16853v1) |
| SD3-medium | 2.0B | f8c16 | CLIP x2 + T5-XXL | ~1B | n/a | 1024 | 0.62-0.698 depending on source | 84.1 | GenEval 2 GM 21.3 / AM 66.3 | [SANA](https://arxiv.org/html/2410.10629), [GenEval 2](https://arxiv.org/html/2512.16853v1) |
| Z-Image / Z-Image-Turbo | 6.15B | FLUX VAE | Qwen3-4B | size not stated | 314K H800 GPU-hours, ~$628K | 1024 | 0.84 | 88.1 | GenEval 2 GM ~30-34 (see section 2) | [Z-Image](https://arxiv.org/html/2511.22699v2), [DreamLite tables](https://arxiv.org/html/2603.28713v1) |
| FLUX.2 klein 4B | ~4B DiT (distilled) | FLUX.2 VAE | Qwen3 ~4B | n/a | n/a | 1024 | not found | 83.2 (via Cross-Space) | GenEval 2 GM 34.16 / AM 79.06 for the 9B variant | [NVIDIA model card](https://build.nvidia.com/black-forest-labs/flux_2-klein-4b/modelcard), [Cross-Space Distillation](https://arxiv.org/html/2606.32020), [EPIC](https://arxiv.org/html/2605.11722) |
| Lens | 3.8B | FLUX.2 VAE | GPT-OSS 20B | 800M | 192K A100 GPU-hours | 512-1024 | 0.843 no rewriter, 0.930 with GPT-5.5 rewriter | n/a | | [Lens](https://arxiv.org/html/2605.21573) |
| i1 | 3B MMDiT | FLUX.2 VAE | T5Gemma-2B | 168M public images, Qwen3-VL captions | 2M steps @256 + 0.5M @512 + 0.3M @1024; 700K+ TPU-hours for all experiments | 1024 | 0.84 (with prompt rewrite) | 86.73 | | [i1](https://arxiv.org/html/2606.11289) |
| AuroraIMG2-100M (hobby) | 100.6M DiT + 44.9M text encoder trained from scratch | FLUX.2 VAE (128x16x16 latent) | own 12-layer transformer | FLUX-Reason-6M latents, ~5.6M images | 1x RTX PRO 6000, ~80 GPU-hours; 235k steps, batch 512 | 256 | not reported | not reported | GenEval 2 GM 10.80 / AM 48.62 | [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M) |
| Supra2-IMG (hobby) | 104.1M | n/a | Flan-T5 (128 tokens) | n/a | 1x H100, 10 hours | 256 | not reported | n/a | GenEval 2 GM 6.80 / AM 36.38 (as quoted on Aurora card) | [news write-up](https://comfyui-wiki.com/en/news/2026-09-21-supra2-img), [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M) |

**Per-category GenEval (1024px unless noted)**

| Model | Overall | Single | Two | Count | Colors | Position | Color attr. | Source |
|---|---|---|---|---|---|---|---|---|
| SnapGen w/o KD (0.38B) | 0.61 | 0.98 | 0.77 | 0.43 | 0.89 | 0.18 | 0.38 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| SnapGen (0.38B) | 0.66 | 1.00 | 0.84 | 0.60 | 0.88 | 0.18 | 0.45 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| Nitro-E-GRPO (0.3B) | 0.70 | 1.00 | 0.88 | 0.63 | 0.86 | 0.32 | 0.48 | [DreamLite](https://arxiv.org/html/2603.28713v1) |
| DreamLite (0.39B) | 0.72 | 0.98 | 0.88 | 0.65 | 0.90 | 0.35 | 0.52 | [DreamLite](https://arxiv.org/html/2603.28713v1) |
| SANA-0.6B | 0.64 | 0.99 | 0.76 | 0.64 | 0.88 | 0.18 | 0.39 | [SANA](https://arxiv.org/html/2410.10629) |
| SANA-1.6B | 0.66 | 0.99 | 0.77 | 0.62 | 0.88 | 0.21 | 0.47 | [SANA](https://arxiv.org/html/2410.10629) |
| SANA-1.5 4.8B pre-train | 0.72 | 0.99 | 0.85 | 0.77 | 0.87 | 0.34 | 0.54 | [SANA-1.5](https://arxiv.org/html/2501.18427v4) |
| SANA-1.5 4.8B + GenEval-style SFT | 0.81 | 0.99 | 0.93 | 0.86 | 0.84 | 0.59 | 0.65 | [SANA-1.5](https://arxiv.org/html/2501.18427v4) |
| MicroDiT (1.16B, 512px) | 0.46 | 0.97 | 0.47 | 0.33 | 0.78 | 0.09 | 0.20 | [MicroDiT](https://arxiv.org/html/2407.15811) |
| PixArt-alpha | 0.48 | 0.98 | 0.50 | 0.44 | 0.80 | 0.08 | 0.07 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| PixArt-sigma | 0.53 | 0.99 | 0.65 | 0.46 | 0.82 | 0.12 | 0.12 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| SDXL | 0.55 | 0.98 | 0.74 | 0.39 | 0.85 | 0.15 | 0.23 | [SnapGen](https://arxiv.org/html/2412.09619v1) |
| SD3 (as reported by MicroDiT) | 0.68 | 0.98 | 0.84 | 0.66 | 0.74 | 0.40 | 0.43 | [MicroDiT](https://arxiv.org/html/2407.15811) |
| FLUX.1-dev | 0.67 | 0.99 | 0.81 | 0.79 | 0.74 | 0.20 | 0.47 | [SANA](https://arxiv.org/html/2410.10629) |
| Meissonic (1B) | 0.54 | 0.99 | 0.66 | 0.42 | 0.86 | 0.10 | 0.22 | [DreamLite](https://arxiv.org/html/2603.28713v1) |

**Which sub-1B models reach GenEval >= 0.7, and with what**
- DreamLite 0.39B: 0.72. T2I pre-training alone gives 0.70; the full pipeline (in-context joint T2I/edit training, SFT, ReFL with HPSv3 reward) gives 0.72; 4-step DMD distillation drops it back to 0.70. Qwen3-VL-2B text encoder, ~20M pre-training pairs including a 2.4M "specialized" subset covering object relations and text rendering. — [DreamLite](https://arxiv.org/html/2603.28713v1)
- E-MMDiT 304M: 0.66 base; 0.72 (512px) / 0.71 (1024px) only after 2k iterations of GRPO whose reward combines GenEval and HPSv2.1, so the 0.72 is benchmark-optimised. DPG moved only 81.60 -> 82.04. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- SnapGen++ small 0.4B: 0.70 (tiny 0.3B: 0.69), with output + feature distillation from Qwen-Image and sub-network training inside a 1.6B supernetwork. — [SnapGen++](https://arxiv.org/html/2601.08303)
- SANA-Sprint 0.6B: 0.72 at 1 step and 0.76 at 4 steps (snippet; project page and paper not fetched in full). — [SANA-Sprint](https://nvlabs.github.io/Sana/Sprint/)
- Conflicting figures: the DreamLite paper lists SnapGen at 0.70 and SnapGen++ 0.4B at 0.66, which is the reverse of what those two papers report for themselves (0.66 and 0.70). — [DreamLite](https://arxiv.org/html/2603.28713v1); contradicted by [SnapGen](https://arxiv.org/html/2412.09619v1) and [SnapGen++](https://arxiv.org/html/2601.08303)
- SD3-medium's GenEval is reported as 0.62 (SANA), 0.63 (E-MMDiT), 0.68 (SnapGen++, MicroDiT, Nitro-T) and 69.8 (GenEval 2 paper), so cross-paper GenEval comparisons carry several points of protocol noise. — [SANA](https://arxiv.org/html/2410.10629), [E-MMDiT](https://arxiv.org/html/2510.27135v1), [SnapGen++](https://arxiv.org/html/2601.08303), [GenEval 2](https://arxiv.org/html/2512.16853v1)

**Budget / "one GPU" projects**
- MicroDiT phase costs: 256px masked 250K steps $800; 256px unmasked 30K steps $271; 512px masked 50K steps $630; 512px unmasked 5K steps $189; priced at $30/hour for an 8xH100 node. — [MicroDiT](https://arxiv.org/html/2407.15811)
- Nitro-T reaches GenEval 0.48 with 440 GPU-hours, against PixArt-alpha's 7,530 MI300X-normalised GPU-hours for the same 0.48. — [Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html)
- HDM states its "primary constraint ... is the lack of comprehensive quantitative evaluation", so it gives cost realism ($535-620 for 385 hours on 4x RTX 5090) but no compositional numbers. — [HDM](https://arxiv.org/html/2509.06068v1)
- Hobby-scale GenEval 2 table from the AuroraIMG2 card (800 prompts, Qwen3-VL-8B judge): AuroraIMG2-100M GM 10.80 / AM 48.62; Surjo-Image-Preview (108.3M) 8.07 / 42.30; Supra2-IMG (104.1M) 6.80 / 36.38; AuroraIMG2-50M-Preview 6.00 / 36.03. The card notes the Supra2 and Surjo numbers were copied from the Surjo card and not re-run. — [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- AuroraIMG2-100M per-skill AM: object 68.21, attribute 56.34, position 35.11, count 33.26, verb 3.18. Per-atomicity GM: 12.59, 20.71, 19.10, 12.23, 7.01, 6.35, 6.02, 2.38 for 3 to 10 atoms. — [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Other from-scratch efforts that surfaced without usable compositional scores at this scale: AMD Instella-T2I 1B (GenEval 0.64, ~200 MI300X GPU-days, snippet); Halcyon autoregressive 1.6B (GenEval 53.48, DPG 77.90, snippet); SeFi-Image 1B/2B (GenEval 0.87, snippet). — [Instella-T2I blog](https://rocm.blogs.amd.com/artificial-intelligence/instella-t2i/README.html), [Halcyon blog](https://www.radicalnumerics.ai/blog/halcyon), [SeFi-Image](https://arxiv.org/html/2606.22568v4)

### Inferences
- HobbyLM-Image v2's GenEval 2 result (GM 11.3 / AM 51.8) is the highest sub-1B GenEval 2 number I found anywhere, and it is the highest for any model trained for under about $100. That is a statement about how few small models report the benchmark, not about it beating SnapGen-class models, none of which have been evaluated on it.
- For roughly $75 of training, HobbyLM-Image v2 is far below the cost of the cheapest published academic recipes (MicroDiT $1,890; Nitro-T ~440 GPU-hours; E-MMDiT ~290 GPU-hours on MI300X), all of which used 25-37M images versus 1.3M.
- The budget recipes that skip distillation and LLM-grade captions/encoders (MicroDiT, Nitro-T) land at GenEval 0.46-0.48 despite 35-37M images; cheap compute alone does not buy composition.

### Gaps
- TinyFusion (ImageNet DiT pruning only, FID 2.86), MobileDiffusion (520M), KOALA, BK-SDM, Segmind SSD-1B/Vega, Kandinsky, Stable Cascade: I found no GenEval/DPG/GenEval 2 numbers in their own sources in the time available; they predate GenEval as a standard metric. Their recipes are summarised in section 4 only where confirmed.
- Hunyuan small variants and FLUX.2 klein GenEval/DPG tables: not found in a primary source.
- SANA-0.6B training data size and GPU-days are not stated in the paper text I could read.
- Surjo-Image-Preview's own model card could not be located by search; its numbers are second-hand.
- Lumina-Image 2.0 data size and compute, Meissonic compute, and PixArt-sigma compute were not confirmed from primary pages.

---

## 2. GenEval 2 adoption: every reported number, evaluation settings, criticism and reproducibility notes

### Takeaway
By November 2026 GenEval 2 is used mostly by papers on large models, RL/post-training, prompt enhancement and agentic generation; the same base model's GM varies by 3-4 points between papers (FLUX.1-dev 17.1 to 21.2, Qwen-Image 30.7 to 34.8), and one paper measures a seed standard deviation of about 1.9 GM on a 240-prompt subset. The benchmark's own authors report that the Qwen3-VL judge is much stricter than humans on verbs (31.4 vs 65.0), which depresses GM for every model.

### Cited Findings

**Benchmark definition and official settings**
- 800 prompts, 100 at each atomicity from 3 to 10; 40 objects, 18 attributes, 9 relations (6 spatial prepositions, 3 transitive verbs: chasing, playing with, jumping over), counts two to seven. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Judge is Qwen3-VL-8B; each atom's score is the probability the VQA model gives the correct answer; AM averages atoms within a prompt, GM takes the geometric mean, both averaged over prompts. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1), [GenEval2 repo](https://github.com/facebookresearch/GenEval2)
- The repo's input is a JSON mapping each prompt to a single image path (one image per prompt); it pins transformers==4.57.0; the README does not name the VQA model; licence CC BY-NC 4.0. — [GenEval2 repo](https://github.com/facebookresearch/GenEval2)
- The paper does not state images per prompt, resolution or sampler settings for its own model runs. Rewriting used GPT-4o with a 110-word cap; rewritten prompts are used for generation only, scoring is always against the original prompt. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

**Official results (no rewriting)**

| Model | Human atom | Soft-TIFA AM | Human prompt | Soft-TIFA GM |
|---|---|---|---|---|
| SD 2.1 | 33.7 | 40.8 | 2.5 | 5.2 |
| SDXL | 45.3 | 50.1 | 4.3 | 9.1 |
| SD3-medium | 64.5 | 66.3 | 14.0 | 21.3 |
| SD3.5-large | 67.8 | 69.7 | 14.3 | 22.8 |
| FLUX.1-dev | 67.0 | 67.1 | 15.3 | 21.1 |
| Bagel + CoT | 71.7 | 70.9 | 16.0 | 23.1 |
| Qwen-Image | 82.0 | 80.8 | 26.8 | 33.8 |
| Gemini 2.5 Flash Image | 84.4 | 82.8 | 31.0 | 44.6 |

Source: [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

- Human accuracy by skill (object / attribute / count / position / verb): SD2.1 55.1 / 30.4 / 22.3 / 11.7 / 17.8; SDXL 74.1 / 42.4 / 28.7 / 16.0 / 28.9; SD3 87.0 / 65.5 / 49.9 / 41.0 / 46.7; SD3.5-L 91.6 / 70.3 / 52.2 / 39.5 / 55.6; Flux 88.4 / 68.3 / 55.6 / 37.0 / 44.4; Qwen 99.1 / 85.6 / 70.3 / 60.2 / 71.1; Gemini 99.0 / 91.4 / 70.1 / 70.2 / 86.7. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Human prompt-level accuracy by atomicity (3 to 10 atoms): SDXL 24, 8, 2, 0, 0, 0, 0, 0; SD3 52, 30, 16, 8, 0, 4, 2, 0; Qwen 58, 46, 40, 34, 10, 20, 4, 2. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- With GPT-4o rewriting, human prompt-level accuracy rises: SD3 14.0 -> 15.8, SD3.5-L 14.3 -> 19.0, Flux 15.3 -> 29.5, Bagel 16.0 -> 22.3, Qwen 26.8 -> 35.8. SD3, SD3.5-L and Flux truncate rewritten prompts at CLIP's 77 tokens. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Original GenEval under-reports modern models versus humans: net deviation (human minus automatic, no rewriting) SD2.1 -2.4, SDXL +3.1, SD3 +5.4, SD3.5-L +7.4, Flux +10.1, Bagel +8.9, Qwen +11.0, Gemini +17.7. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

**Third-party GenEval 2 numbers (fetched from the papers)**

| Source | Model / setting | GM | AM | Settings stated |
|---|---|---|---|---|
| [PE-OPSD](https://arxiv.org/html/2609.36638) | SD3.5-L | 21.3 | 66.0 | 512x512, raw prompts, 800 prompts, official protocol; judge not named |
| same | FLUX.1-dev | 17.9 | 64.3 | same |
| same | SD3.5-M (2.5B) base | 17.6 | 63.3 | 40 steps, CFG 4.5 |
| same | SD3.5-M + prompt enhancer at inference | 22.0 | 68.0 | GPT-5.6 Sol rewriter |
| same | SD3.5-M + PE-OPSD (raw prompts at inference) | 22.6 | 68.2 | 1,000 LoRA steps, 3.1 h on 8xA100 |
| same | SD3.5-M + SFT on enhanced-prompt pseudo-images | 20.7 | 65.6 | 0.4 h training + 6.6 h image generation |
| same | Z-Image (6B) base | 30.6 | 76.1 | 50 steps, CFG 4.0 |
| same | Z-Image + prompt enhancer | 40.4 | 82.7 | |
| same | Z-Image-Turbo base | 34.1 | 78.3 | 8 steps, CFG 1.0 |
| same | Z-Image-Turbo + prompt enhancer (GPT / PE-7B / PE-32B) | 47.9 / 38.3 / 49.2 | 84.3 / 80.2 / 84.9 | |
| same | Z-Image-Turbo + PE-OPSD | 50.1 | 84.4 | |
| [EvoGen-Harness](https://arxiv.org/html/2610.00383) | FLUX.1-dev | 21.15 | per-skill: obj 87.54, attr 67.34, count 53.11, pos 39.28, verb 21.50 | "official protocol", 800 prompts; judge and images/prompt not stated |
| same | Janus-Pro | 18.78 | obj 91.02, attr 72.13, count 48.34, pos 52.17, verb 20.56 | |
| same | Flow-GRPO | 21.98 | obj 91.75, attr 74.38, count 60.32, pos 52.33, verb 25.41 | |
| same | Qwen-Image | 34.83 | obj 97.30, attr 84.12, count 68.57, pos 60.83, verb 37.52 | |
| same | Z-Image | 30.34 | obj 97.55, attr 78.51, count 62.32, pos 60.41, verb 24.19 | |
| same | Nano Banana | 44.56 | obj 97.22, attr 89.81, count 68.30, pos 70.44, verb 45.32 | |
| same | EvoGen-Harness on FLUX.1-dev / Qwen-Image / Janus-Pro (agentic) | 70.89 / 75.94 / 70.02 | | 1.4 generator calls per prompt |
| [EPIC](https://arxiv.org/html/2605.11722) | FLUX.2-klein-9B single pass | 34.16 | 79.06 | 1024x1024, 4 steps, guidance 1.0, seed 42 |
| same | Best-of-32 + NVILA / T2I-Copilot / RAISE / EPIC on klein-9B | 41.60 / 36.56 / 52.23 / 71.46 | 82.38 / 81.19 / 86.28 / 90.25 | up to 32 generator executions |
| same | Qwen-Image direct, 240-prompt subset | 31.29 | 77.30 | |
| [Context Unrolling in Omni Models](https://arxiv.org/html/2604.21921v1) | Qwen-Image / Z-Image / "Flux" / O!mni | 30.67 / 41.83 / 34.59 / 54.12 | n/a | judge, images per prompt and rewriting not specified |
| [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M) | AuroraIMG2-100M (256px) | 10.80 | 48.62 | 800 prompts, Qwen3-VL-8B; 50 Euler steps, CFG 4.0 recommended |

**Third-party numbers seen only on the SOTA2 aggregator (not checked against the source papers)**
- CMO 34 / 80; Qwen-Image 31.4 / 80; LatentUMVis-Gen 31.3 / 72.9; Bagel (CoT) 23.1 / 70.9; PrefGRPO 23 / 70.3; FlowGRPO 21.8 / 70.9; LatentUMBase 21.4 / 68.1; FLUX.1-dev 17.1 / 64.1; HermesFlow 16.1 / 63.5; Show-o 16 / 63.4; SD3.5-M 15.8 / 63.7; Janus Pro 14.5 / 58.3; BLIP3o 8B 13.3 / 59.4; Janus 11 / 52.9; SDXL 9.1 / 50.1; IterComp 8.5 / 53; SD 2.1 5.2 / 40.8 (GM / AM). — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- BiDPO on an SDXL backbone: AM 56.7, GM 10.9, against SDXL 50.1 / 9.1. — [SOTA2 GenEval 2 (test) leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2-test)
- ELDiff (fine-tuned Qwen-Image): object 99.58, attribute 85.41, count 70.67, position 61.97, verb 39.4, AM 83.13, GM 37.94; Qwen-Image baseline in the same table: 99.3 / 84.11 / 67.98 / 60.82 / 37.5, AM 81.58, GM 34.57. — [SOTA2 component leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2-component-accuracy-and-soft-tifa-scores)
- "GenEval2 Overall" rows with unspecified metric: FLUX.2 4B 22.07 (24.03 at NFE 4; 27.55 with RTDMD), FLUX.2 9B 35.57 (35.7 at NFE 4), Z-Image 6B 30.12, Z-Image 6B with TDM-R1 40.73, Z-Image-Turbo 6B 35.3; ComfyClaw agent with Z-Image-Turbo 62.01 vs its base 41.88. — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- The same page lists RL methods (Flow-GRPO, Flow-DPPO, Flow-CPS, GRPO-Guard) on FLUX.1-dev / FLUX.2-9B / SD3.5 with "Soft TIFA GM" of 55-93 under "Single" and "Multi" training labels, and a second block of "Overall" values (SDXL 45.3, FLUX.1-dev 67, SD-3.5-Large 67.8) that coincide with the GenEval 2 paper's human atom-level accuracies. These rows look mislabelled or come from reward-on-benchmark training and should not be compared with zero-shot numbers. — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)

**Reproducibility, variance and criticism**
- Verb strictness: the paper reports that on the verb skill the VQA model is stricter than human annotators (31.4 vs 65.0). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Third-party verb AMs are low for every model: FLUX.1-dev 21.5, Z-Image 24.2, Qwen-Image 37.5, Nano Banana 45.3 (EvoGen-Harness); AuroraIMG2-100M 3.18. — [EvoGen-Harness](https://arxiv.org/html/2610.00383), [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Seed variance: on a 240-prompt stratified subset with 5 paired seeds, single-pass FLUX.2-klein-9B scores GM 35.69 +/- 1.89 (sample SD). — [EPIC](https://arxiv.org/html/2605.11722)
- Judge sensitivity: Soft-TIFA GM's AUROC against humans is 94.5 with Qwen3-VL, 93.0 with Qwen2.5-VL, 93.0 with Qwen2-VL and 90.6 with GPT-4o; VQAScore ranges 87.0-92.4. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- The authors say avoiding drift is "far from guaranteed" and that Soft-TIFA is only as good as its VQA model; the GenEval 2 human study used one annotator per image on 50% of the benchmark (pilot: 91% unanimous). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Cross-paper spread for the same checkpoint: FLUX.1-dev GM 21.1 (official), 21.15 (EvoGen), 17.9 (PE-OPSD, 512px), 17.1 (aggregator). Qwen-Image GM 33.8 (official), 34.83 (EvoGen), 34.57 (aggregator/ELDiff), 31.4 (aggregator/CMO), 31.29 (EPIC, 240 prompts), 30.67 (Context Unrolling). Z-Image GM 30.34 (EvoGen), 30.6 (PE-OPSD), 41.83 (Context Unrolling). SD3.5-L GM 22.8 (official) vs 21.3 (PE-OPSD at 512px). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1), [EvoGen-Harness](https://arxiv.org/html/2610.00383), [PE-OPSD](https://arxiv.org/html/2609.36638), [EPIC](https://arxiv.org/html/2605.11722), [Context Unrolling](https://arxiv.org/html/2604.21921v1)
- EPIC's audit of its own parser found complete requirement coverage for 781/800 prompts, and its verifier recall was 36.7% on action / semantic-role predicates, another sign that verbs are the hardest thing to check automatically. — [EPIC](https://arxiv.org/html/2605.11722)
- General critique of the approach: DynEval argues Soft-TIFA-style methods still depend on externally generated questions; a Medium analysis notes Soft-TIFA works cleanly on GenEval 2 because prompts are templated and atoms are predefined (snippets only). — [DynEval](https://arxiv.org/html/2607.11199), [Medium analysis](https://medium.com/@shujuanhuang/the-trinity-of-atomic-faithfulness-dsg-psg-and-soft-tifa-3c4557b12c5b)

### Inferences
- If the EPIC seed SD (1.89 on 240 prompts) scales with the square root of the prompt count, a single 800-prompt run has a seed SD of roughly 1.0 GM for a klein-class model. A 3-point GM gap between two checkpoints (for example HobbyLM's 11.3 at 512px vs 8.3 after the 1024px finetune) is therefore probably real, while 1-point differences are within noise. This scaling is my estimate, not a measured figure.
- Resolution and sampler settings matter: PE-OPSD's 512px numbers for FLUX.1-dev and SD3.5-L are 1.5-3 GM below the official ones. Reporting resolution, steps, CFG, seed and judge version with any GenEval 2 number is necessary for it to be comparable.
- Because GM multiplies atom probabilities and the judge scores verbs at about half the human rate, a model's GM is capped by verb prompts regardless of quality. Reporting per-skill AM and per-atomicity GM (as the AuroraIMG2 card does) is more informative than the two headline numbers.
- HobbyLM-Image v2 (GM 11.3 / AM 51.8) sits between SDXL (9.1 / 50.1) and Janus-Pro (14.5 / 58.3, aggregator), about level with BiDPO-SDXL on GM (10.9) but below it on AM (56.7), and about 6 GM / 12 AM below SD3.5-M (17.6 / 63.3).

### Gaps
- No GenEval 2 number was found for SANA (any size), SANA-Sprint, PixArt, SnapGen/SnapGen++, E-MMDiT/Nitro-E, DreamLite, Lumina-Image 2.0 or any other sub-2B research model. Running the open ones (SANA-0.6B, Nitro-E, PixArt-sigma) locally is the only way to get a same-protocol comparison.
- No published study of GenEval 2 sensitivity to the Qwen3-VL size (8B vs others), quantisation, or transformers version was found.
- I did not find the open GitHub issue content on the GenEval2 repo, nor an official leaderboard.
- The Context Unrolling outliers (Z-Image 41.83, "Flux" 34.59) are unexplained; the paper does not give its settings, and "Flux" may be a FLUX.2 model.
- PE-OPSD's FLUX.2-klein and QwenImage-2512 GenEval 2 numbers are in a figure/appendix I could not read.

---

## 3. What high GenEval-per-parameter models have in common, with ablation numbers

### Takeaway
The sub-500M models at GenEval 0.66-0.72 share four things: an LLM-class text encoder (Gemma-2-2B, Llama 3.2-1B, Qwen3-VL-2B) instead of CLIP/T5-Large, 20-25M+ images with VLM re-captions and a large share of teacher-generated images, a teacher (feature/output distillation or teacher-generated data), and a short post-training stage (RL or SFT). The measured contributions are roughly +0.05 GenEval / +4.8 DPG for multi-level distillation, +0.06 for GenEval-rewarded RL, +0.09 for GenEval-style synthetic SFT, and +0.02 for prompt-instruction tricks; high-compression autoencoders buy throughput rather than composition.

### Cited Findings

**Text encoder**
- SANA's encoder comparison: T5-XXL CLIP score 27.1, T5-Large 26.2, Gemma2-2B 26.9, Gemma-2B-IT 26.8 at near-identical FID (5.9-6.1). T5-Large is the clear outlier on text alignment. — [SANA](https://arxiv.org/html/2410.10629)
- SANA's complex human instruction (CHI) adds +2.2 GenEval at 52K steps (45.5 -> 47.7) and +2.0 at 140K steps (52.8 -> 54.8). — [SANA](https://arxiv.org/html/2410.10629)
- Encoders used by the best small models: E-MMDiT and Nitro-T use Llama 3.2-1B; DreamLite uses Qwen3-VL-2B; SnapGen uses CLIP-L + CLIP-G + Gemma-2-2b; SnapGen++ uses TinyCLIP + Gemma3-4b-it; HDM uses Qwen3-0.6B. — [E-MMDiT](https://arxiv.org/html/2510.27135v1), [DreamLite](https://arxiv.org/html/2603.28713v1), [SnapGen](https://arxiv.org/html/2412.09619v1), [SnapGen++](https://arxiv.org/html/2601.08303), [HDM](https://arxiv.org/html/2509.06068v1)
- i1's controlled study (300+ runs): T5Gemma-2B was the strongest single encoder; replacing the MLP text adapter with a two-block transformer adapter raised a cross-attention model from DPG 84.66 / PRISM 56.4 / LongText 0.211 to 86.33 / 58.7 / 0.414; much of the gain from combining multiple encoders disappeared once the larger adapter was used. — [i1](https://arxiv.org/html/2606.11289)
- i1 backbone comparison at matched setup: cross-attention DPG 84.66, single-stream 85.89, dual-stream MMDiT 86.82. — [i1](https://arxiv.org/html/2606.11289)
- MicroDiT and PixArt-alpha use CLIP or T5-XXL and score 0.46-0.48 on GenEval; MicroDiT chose DFN-5B CLIP over T5-XXL for cost reasons. — [MicroDiT](https://arxiv.org/html/2407.15811)

**Captions and prompt style**
- i1: a model trained on long VLM captions scored 0.17 on the original short GenEval prompts but 0.73 with rewritten prompts. — [i1](https://arxiv.org/html/2606.11289)
- SANA labels each image with four VLMs and samples captions by CLIP score: single caption FID 6.13 / CLIP 27.10, multi-random 6.15 / 27.13, multi-clipscore 6.12 / 27.26. — [SANA](https://arxiv.org/html/2410.10629)
- Lens: GenEval 0.843 without a rewriter, 0.930 with GPT-5.5, 0.874 with GPT-OSS-20B, 0.871 with Qwen3-4B, 0.820 with Qwen3-0.6B (a weak rewriter hurts). — [Lens](https://arxiv.org/html/2605.21573)
- On GenEval 2, inference-time prompt enhancement adds +4.4 GM to SD3.5-M (17.6 -> 22.0), +9.8 to Z-Image, and +13.8 to Z-Image-Turbo. — [PE-OPSD](https://arxiv.org/html/2609.36638)

**Synthetic and compositional data**
- SANA-1.5: adding 144,291 Flux-Schnell images from 18,240 GenEval-style prompts (filtered with the GenEval toolkit, max 10 correct images per prompt, eval-set prompts excluded) raised GenEval 0.72 -> 0.81, with position 0.34 -> 0.59, two-object 0.85 -> 0.93, counting 0.77 -> 0.86; DPG went 85.0 -> 84.7 and FID 5.42 -> 5.99. Fine-tuning on a high-CLIP-score subset alone added about 3 points. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- MicroDiT: adding 15M aesthetic synthetic images (JourneyDB, DiffusionDB) left GenEval unchanged at 0.46 while CLIP score rose 26.67 -> 28.14. — [MicroDiT](https://arxiv.org/html/2407.15811)
- E-MMDiT trains on 25M pairs of which 9.5M are FLUX.1-generated from DataComp-1B / DiffusionDB prompts and 4.4M are JourneyDB; its second stage (50k steps) uses synthetic data only. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- AuroraIMG2-100M trains only on FLUX-Reason-6M (FLUX-generated, ~5.6M images) and reaches AM 48.62 at 100M parameters and 256px. — [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- i1: subsampling to 0.4M images per dataset (4.4M unique images in total) caused "only slight degradation"; equal dataset weighting was the best default. — [i1](https://arxiv.org/html/2606.11289)

**Distillation from a large teacher**
- SnapGen ablation (GenEval / ImageReward): task loss only 0.61 / 1.20; + output KD 0.62 / 1.23; + feature KD 0.64 / 1.26; + timestep-aware scaling 0.66 / 1.32. DPG 76.3 -> 81.1 overall. Counting 0.43 -> 0.60, two-object 0.77 -> 0.84, color attribution 0.38 -> 0.45, position unchanged at 0.18. — [SnapGen](https://arxiv.org/html/2412.09619v1)
- Step distillation costs composition: SnapGen 0.66 at 28 steps, 0.63 at 8 steps, 0.61 at 4 steps; DreamLite 0.72 -> 0.70 after 4-step DMD. E-MMDiT's adversarial 1-4 step distillation held 0.66 -> 0.67. — [SnapGen](https://arxiv.org/html/2412.09619v1), [DreamLite](https://arxiv.org/html/2603.28713v1), [E-MMDiT](https://arxiv.org/html/2510.27135v1)

**RL / reward post-training**
- E-MMDiT GRPO (2k iterations, reward = GenEval + HPSv2.1): 0.66 -> 0.72 at 512px, 0.66 -> 0.71 at 1024px; DPG +0.44 and +0.04. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- DreamLite ReFL with HPSv3 reward: 0.71 -> 0.72 GenEval. — [DreamLite](https://arxiv.org/html/2603.28713v1)
- Lens RL prompt-set size: 1/4 set 0.916, 1/2 set 0.920, full 8K set 0.930 (RL ran 180 steps on 64 A100s). — [Lens](https://arxiv.org/html/2605.21573)
- On GenEval 2, RL-tuned models gain little at the prompt level: Flow-GRPO GM 21.98 vs FLUX.1-dev 21.15 (EvoGen-Harness); FlowGRPO 21.8 / 70.9 and PrefGRPO 23 / 70.3 vs SD3.5-M 15.8 / 63.7 (aggregator). — [EvoGen-Harness](https://arxiv.org/html/2610.00383), [SOTA2](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)

**Autoencoder**
- DC-AE f32c32 reconstruction: rFID 0.34, PSNR 29.29 versus SDXL f8c4 rFID 0.31, PSNR 31.41; SANA attributes its speed, not its GenEval, to the AE. — [SANA](https://arxiv.org/html/2410.10629)
- SANA-0.6B (DC-AE, Gemma) scores 0.64 where PixArt-sigma (f8, T5-XXL, same 0.6B size) scores 0.52-0.54, but the two differ in encoder, captions and objective as well. — [SANA](https://arxiv.org/html/2410.10629)
- MicroDiT at fixed budget: 16-channel VAE gives GenEval 0.40 vs 0.46 for 4-channel, CLIP score 25.63 vs 28.14. — [MicroDiT](https://arxiv.org/html/2407.15811)
- SnapGen and SnapGen++ keep an f8 16-channel latent (SD3 / Qwen-Image VAE) specifically to share the teacher's latent space and shrink only the decoder. — [SnapGen](https://arxiv.org/html/2412.09619v1), [SnapGen++](https://arxiv.org/html/2601.08303)

**Objective, auxiliary losses, resolution schedule**
- SANA: flow matching vs DDPM at 256px, 120K iterations: FID 16.9 vs 19.5, CLIP 25.7 vs 24.6. — [SANA](https://arxiv.org/html/2410.10629)
- E-MMDiT and Nitro-T both use REPA with DINOv2 targets in stage 1; neither reports a T2I ablation number for it. — [E-MMDiT](https://arxiv.org/html/2510.27135v1), [Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html)
- Resolution ladders: SANA 512 -> 1024 (skips 256); E-MMDiT 512 then 512 or 1024; SnapGen and DreamLite 256 -> 512 -> 1024; HDM 256 -> 512 -> 768 -> 1024; i1 2M steps at 256 then 0.5M at 512 then 0.3M at 1024. — [SANA](https://arxiv.org/html/2410.10629), [E-MMDiT](https://arxiv.org/html/2510.27135v1), [SnapGen](https://arxiv.org/html/2412.09619v1), [HDM](https://arxiv.org/html/2509.06068v1), [i1](https://arxiv.org/html/2606.11289)
- E-MMDiT's GenEval is identical at 512 and 1024 (0.66); i1 found 512px training mainly improves text rendering (LongText 0.75 -> 0.92) and 1024 has a smaller effect. — [E-MMDiT](https://arxiv.org/html/2510.27135v1), [i1](https://arxiv.org/html/2606.11289)
- Schedule lengths: E-MMDiT 150k steps at batch 2048 (~307M samples); AuroraIMG2 235k steps at batch 512 (~120M samples); MicroDiT 335k steps; i1 2.8M steps. — [E-MMDiT](https://arxiv.org/html/2510.27135v1), [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M), [MicroDiT](https://arxiv.org/html/2407.15811), [i1](https://arxiv.org/html/2606.11289)

### Inferences
- HobbyLM-Image v2 saw about 49M samples (96k x 512), versus ~120M for AuroraIMG2-100M and ~307M for E-MMDiT. It is under-trained by 2.5-6x in samples seen relative to the nearest comparators, and its 1.3M unique images are 3-4x fewer than the 4.4M at which i1 saw only slight degradation.
- FLAN-T5-Large is close to the T5-Large configuration that SANA measured as the weakest encoder on CLIP score (26.2 vs 26.9-27.1). Every sub-500M model at GenEval >= 0.66 uses a 1-4B decoder LLM or VLM as encoder. Swapping or adding a small LLM encoder (Llama 3.2-1B, Qwen3-0.6B/VL-2B, Gemma-2-2B) is the ingredient most consistently shared and is cheap at inference-embedding-cache time. The size of the gain for a 333M model is not measured anywhere.
- Per-category data show where each ingredient acts: distillation mostly fixes counting and two-object binding (SnapGen), GenEval-style synthetic data mostly fixes position (SANA-1.5), and neither is shown to fix verbs/relations. GenEval 2's position and verb atoms are exactly where SDXL-class models are weakest (16.0 and 28.9 human accuracy).
- High-compression AE and aesthetic synthetic data are efficiency ingredients, not composition ingredients; MicroDiT's flat 0.46 with and without 15M synthetic images is the cleanest evidence.
- A 1024px stage does not improve composition in any ablation found, which is consistent with HobbyLM's GM dropping from 11.3 to 8.3 after its 1024px finetune.

### Gaps
- No paper isolates the text-encoder effect on GenEval (only CLIP score / DPG) for a sub-500M model.
- No T2I ablation number for REPA in E-MMDiT or Nitro-T; no ablation of DC-AE vs f8 VAE on GenEval at matched everything else.
- No ablation anywhere of training-sample count vs GenEval for a ~300M model.
- SnapGen, SnapGen++ and DreamLite do not release training data sizes/compute in full, so cost per GenEval point cannot be computed for them.

---

## 4. Knowledge distillation into small T2I students, and feasibility with a different latent space (DC-AE f32c32)

### Takeaway
The published velocity/feature distillation recipes (SnapGen from SD3.5-Large, SnapGen++ from Qwen-Image) all put the student in the teacher's latent space, and the one paper that bridges different latent spaces (Cross-Space Distillation) covers only one-step DMD students at a cost of about 28 hours on 8xH100. For a DC-AE student the two options with published support are data-level distillation (train on teacher-generated images, as E-MMDiT, SANA-1.5 and PE-OPSD's SFT baseline do) and using a SANA-family teacher that already lives in DC-AE f32c32.

### Cited Findings
- SnapGen: teacher SD3.5-Large (8.1B); output distillation is MSE between teacher and student velocities; feature distillation is at the last layer through a two-conv projector (DiT teacher, UNet student); losses are balanced by timestep-aware scaling S(L_task, L_kd) = E_t[ lambda(t) L_task + (1 - lambda(t)) (|L_task| / |L_kd|) L_kd ] with lambda(t) the logit-normal density. KD runs at 1024px with per-GPU batch 32 on 64 A100s. — [SnapGen](https://arxiv.org/html/2412.09619v1)
- SnapGen's student uses the SD3 AE latent space (f8, 16 channels), which the paper says aligns it with the SD3.5 teacher. — [SnapGen](https://arxiv.org/html/2412.09619v1)
- SnapGen step distillation: LADD-style adversarial training with the discriminator built on frozen SD3.5-Large-Turbo features plus the same distillation term; 4 and 8 steps. — [SnapGen](https://arxiv.org/html/2412.09619v1)
- SnapGen++: teacher Qwen-Image; student uses the Qwen-Image VAE "to align latent space"; output + feature KD with timestep-aware scaling; then K-DMD, which adds KD from the few-step Qwen-Image-Lightning teacher to DMD. DMD vs K-DMD is compared only qualitatively. — [SnapGen++](https://arxiv.org/html/2601.08303)
- DreamLite: no named large-teacher KD stage; its DMD/DMD2 step distillation uses "a multi-step diffusion teacher" with an added GAN loss, 4 steps without CFG. — [DreamLite](https://arxiv.org/html/2603.28713v1)
- E-MMDiT: no velocity or feature distillation in base training; teacher knowledge enters through 9.5M FLUX.1-generated images; few-step distillation follows AMD Nitro-1 with 1M teacher-generated samples and adversarial training. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- KOALA: compresses the SDXL UNet to 1B and 700M (54% and 69% smaller) and finds self-attention features are the most important distillation target; trained on LAION-POP with SDXL-Turbo and SDXL-Lightning teachers at 512 and 1024px; reports outperforming BK-SDM's KD (snippet). — [KOALA](https://arxiv.org/html/2312.04005v3)
- TinyFusion: learnable depth pruning of DiT-XL, 2x speed-up at FID 2.86 for under 7% of pre-training cost; class-conditional ImageNet only (snippet). — [TinyFusion](https://arxiv.org/html/2412.01199v1)
- SANA-1.5 depth pruning: 4.8B -> 1.6B pruned model gets GenEval 0.571 without and 0.672 with fine-tuning, vs 0.664 for the from-scratch 1.6B. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- Cross-Space Distillation: a "Bridge" (frozen first block of the student VAE decoder + ~5M-parameter SwinIR projector, trained with L1 latent loss plus an attention-fidelity loss) maps student latents into the teacher's latent space; used with DMD2. SD1.5 one-step student: HPSv3 5.37 -> 9.42 and DPG 59.85 -> 65.75 with an SD3.5-Medium teacher. Cost: 8 h Bridge training on 8xH100 with ~2M synthetic images, plus 20 h distillation on 8xH100. Only one-step students; joint Bridge/student fine-tuning was unstable; text-encoder differences are not modelled. — [Cross-Space Distillation](https://arxiv.org/html/2606.32020)
- PE-OPSD's SFT baseline (fine-tune on images the model itself generates from enhanced prompts) gives SD3.5-M +3.1 GM (17.6 -> 20.7) and Z-Image +9.7 GM; the on-policy self-distillation variant gives SD3.5-M +5.0 GM (22.6) in 1,000 LoRA steps (rank 64, batch 64, 3.1 h on 8xA100). — [PE-OPSD](https://arxiv.org/html/2609.36638)
- SANA 0.6B, 1.6B and SANA-1.5 4.8B all use the DC-AE f32c32 autoencoder. — [SANA](https://arxiv.org/html/2410.10629), [SANA-1.5](https://arxiv.org/html/2501.18427v4)

### Inferences
- Direct velocity matching against SD3.5 / FLUX / Qwen-Image is not possible for a DC-AE f32c32 student without either a latent bridge or decoding to pixels and re-encoding inside the training loop. No paper demonstrates this for multi-step students; the Cross-Space result is one-step only and its 224 H100-hours (roughly $450-700 at $2-3 per H100-hour, my estimate) exceed the stated budget.
- A SANA-family teacher avoids the mismatch: if the student's "DC-AE f32c32 (SANA-1.1)" latents are the same space the released SANA checkpoints were trained in, SnapGen-style output distillation from SANA-1.6B or SANA-1.5 4.8B can run entirely on cached latents, with the teacher using its own Gemma embeddings. The ceiling is the teacher: SANA-1.6B is GenEval 0.66 and has no published GenEval 2 score, so the expected gain is toward SANA level, not SD3 level. Whether each released SANA checkpoint uses the 1.0 or 1.1 DC-AE weights needs checking before relying on this.
- Feature distillation needs only a projector and works across architectures (SnapGen's DiT -> UNet), so it does not depend on latent space as long as teacher and student see the same noised image; but with different latents the two networks are not looking at the same noised input, so in practice feature KD has the same constraint as output KD.
- Data-level distillation is latent-agnostic and is the cheapest route: generate compositional images with a strong open teacher (FLUX.2 klein, Z-Image-Turbo at GM ~34, or Qwen-Image), encode with DC-AE, and fine-tune. At 4-8 steps for the turbo teachers, 100-200k images are within tens of dollars of GPU time; SANA-1.5 used 144k such images and E-MMDiT used 9.5M.
- SnapGen's ablation suggests the bulk of the KD gain (+0.04 of +0.05) comes from feature KD plus timestep-aware weighting rather than plain output MSE, so a plain output-only distillation from SANA should be expected to give about +0.01 GenEval by that evidence.

### Gaps
- BK-SDM and Segmind SSD-1B/Vega recipes and compute were not confirmed from primary sources in this pass (the "13 A100 days" BK-SDM figure was not found).
- No published experiment distils a large f8-latent teacher into a DC-AE multi-step student, and none reports GenEval/DPG gains for cross-latent distillation; the Cross-Space paper's appendix comparing against DC-AE approaches was truncated.
- No GenEval 2 numbers exist for any distilled small student, so the KD gain on GenEval 2 is unmeasured.
- MobileDiffusion's distillation details and scores were not retrieved.

---

## 5. Realistic GenEval 2 targets for a well-executed sub-500M model, and what SD3 level would take

### Takeaway
There is no reported GenEval 2 number for any sub-500M research model, so every target here is extrapolation: mapping the published GenEval-to-GenEval-2 relationship onto zero-shot GenEval 0.66-0.72 suggests a best-in-class sub-500M model would land around AM 60-66 and GM 14-20, while the only measured sub-500M points are GM 6-11 / AM 36-52. Reaching SD3 level (AM ~66, GM ~21) means roughly doubling position and counting accuracy over SDXL level, which in the literature has only come with a stronger text encoder plus teacher supervision or targeted compositional data.

### Cited Findings
- Paired official numbers (original GenEval automatic score without rewriting -> GenEval 2 AM / GM): SD2.1 44.8 -> 40.8 / 5.2; SDXL 53.5 -> 50.1 / 9.1; SD3-medium 69.8 -> 66.3 / 21.3; SD3.5-large 69.6 -> 69.7 / 22.8; FLUX.1-dev 62.9 -> 67.1 / 21.1; Qwen-Image 81.4 -> 80.8 / 33.8. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Skill gap between SDXL and SD3 (human accuracy): object 74.1 vs 87.0; attribute 42.4 vs 65.5; count 28.7 vs 49.9; position 16.0 vs 41.0; verb 28.9 vs 46.7. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- At SD3 level, prompt-level human accuracy is still only 52 / 30 / 16 / 8 % at 3 / 4 / 5 / 6 atoms and about zero beyond 7 atoms. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Measured sub-500M GenEval 2 points: AuroraIMG2-100M 10.80 / 48.62 (GM / AM); Surjo 108M 8.07 / 42.30; Supra2-IMG 104M 6.80 / 36.38; AuroraIMG2-50M 6.00 / 36.03. — [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Model-size is not the binding constraint at SD3 level on the original benchmark: SnapGen++ tiny (0.3B) reports GenEval 0.69 / DPG 84.6 / T2I-CompBench 0.502 against SD3-medium's 0.68 / 84.1 / 0.522 in the same table. — [SnapGen++](https://arxiv.org/html/2601.08303)
- SD3.5-M (2.5B) is GM 17.6 / AM 63.3 at 512px and Janus-Pro 7B is GM 18.78 (EvoGen) or 14.5 / 58.3 (aggregator). — [PE-OPSD](https://arxiv.org/html/2609.36638), [EvoGen-Harness](https://arxiv.org/html/2610.00383), [SOTA2](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- Cheap levers with measured GenEval 2 effect on larger models: inference-time prompt enhancement +4.4 GM on SD3.5-M; internalised prompt enhancement (PE-OPSD) +5.0 GM in 3.1 h on 8xA100; SFT on self-generated enhanced-prompt images +3.1 GM; region-aware preference optimisation on SDXL (BiDPO) +1.8 GM / +6.6 AM (aggregator). — [PE-OPSD](https://arxiv.org/html/2609.36638), [SOTA2 test leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2-test)
- Inference-time search gives far larger gains than any training change, at a multiple of the generation cost: best-of-32 with an NVILA verifier +7.4 GM on FLUX.2-klein-9B; EPIC +37.3 GM with 13.6 executions per prompt; SANA-1.5 best-of-2048 with VILA-Judge 0.81 -> 0.96 on the original GenEval. — [EPIC](https://arxiv.org/html/2605.11722), [SANA-1.5](https://arxiv.org/html/2501.18427v4)

### Inferences (all extrapolation, not reported fact)
- Interpolating the official pairs, a model with genuinely zero-shot GenEval 0.64-0.66 (SANA-0.6B, E-MMDiT base, SnapGen) would be expected near AM 60-65 and GM 14-19; one at 0.70-0.72 (SnapGen++ small, DreamLite) near AM 64-68 and GM 18-22. FLUX.1-dev shows the mapping is loose (GenEval 62.9 but AM 67.1), so the uncertainty is at least +/- 4 AM and +/- 4 GM.
- HobbyLM-Image v2's GenEval 2 score (AM 51.8, GM 11.3) corresponds on that mapping to a zero-shot GenEval of roughly 0.54-0.58, about 0.2 below its reported 0.78. That gap is consistent with the 5% BLIP3o-60k GenEval-style data inflating the original GenEval far more than it improved general composition (see section 6). GenEval 2 is the more honest reading of where the model stands: SDXL level.
- Plausible staged targets for the stated budget (tens to low hundreds of dollars), in my judgement:
  - Near-term, low-risk (longer 512px training to 150-300M samples, more unique and compositional data, an LLM text encoder added or swapped): AM 55-60, GM 13-16. This would be about Janus-Pro / SD3.5-M-minus level. No source measures this for a 333M model.
  - Stretch (the above plus teacher-generated compositional data targeting position, counting and verbs, and/or SANA-teacher distillation): AM 60-65, GM 16-20, i.e. approaching SD3.5-M (63.3 / 17.6) and SD3 (66.3 / 21.3). This matches what SnapGen-class models are inferred to reach, and they used 20M+ images and 64-GPU clusters, so hitting it on a hobby budget would be an unusually strong result.
  - Above GM ~22 without inference-time search is not supported by any model under 2.5B parameters in the data collected.
- Because GM is a per-prompt geometric mean, improving the weakest skill moves GM most. For an SDXL-level model those are position (16% human accuracy at SDXL level) and counting (29%); verbs are scored harshly by the judge for everyone, so verb-targeted data has the least certain pay-off on the automatic metric.
- GenEval-2-style templated training prompts would raise the score in the same way BLIP3o-60k raises GenEval; any such data must be disclosed and should avoid the benchmark's 40-object / 18-attribute / 9-relation vocabulary combinations if the result is to be called zero-shot.
- A reported best-of-N or rewriter-assisted number should be labelled as such; a best-of-4 with a small VLM verifier is the cheapest way to add several GM points but is a system result, not a model result.

### Gaps
- No direct measurement of any SANA / PixArt / Nitro-E / SnapGen-class model on GenEval 2; evaluating SANA-0.6B (same latent space, 590M) and Nitro-E (304M, DC-AE, open weights) with the same harness would replace the extrapolation above with data for about the cost of 1,600 generations plus judging.
- No evidence on how much GenEval 2 improves with training length or text-encoder change for a ~300M model.
- No per-skill Soft-TIFA numbers for SDXL or SD3 are given in text form (only human per-skill accuracy), so per-skill targets are stated in human-accuracy terms.

---

## 6. How the original GenEval score is inflated by GenEval-style synthetic data, how papers disclose it, and relevance to honest reporting

### Takeaway
Training on GenEval-template data is documented to add about 4 points (the 7,000 near-duplicate template pairs in BLIP3o-60k) to 9 points (SANA-1.5's 144k Flux-Schnell GenEval-style images) of original-GenEval score with no gain, or a small loss, on DPG and FID, and GenEval-rewarded RL adds about 6. Careful papers now separate or caveat such results, and at least one recent large-scale paper reports GenEval "only for completeness" for this reason.

### Cited Findings
- RecA: BLIP3o-60k (distilled from GPT-4o-Image) "contains 7,000 text-image pairs that nearly duplicate" GenEval templates, termed "GenEval Template Leakage". SFT on the full set gives GenEval 84.95 / DPG 85.19; without the leaked pairs 80.88 / 85.24 (-4.07 GenEval, +0.05 DPG). The paper says the leaked pairs "only boost GenEval-specific performance" and that BLIP3o-60k reflects "benchmark-targeted instruction tuning rather than a universal solution". — [RecA](https://arxiv.org/html/2509.07295v3)
- RecA also states GPT-4o distillation data can boost GenEval and DPG-Bench by roughly 5-7% on average, excludes such data from its main experiments, and groups Ovis-U1, OmniGen2, BLIP3-o and its own GPT-4o-data variant (GenEval 0.90) under a separate table heading "Models Trained with GPT-4o Data". — [RecA](https://arxiv.org/html/2509.07295v3)
- i1 (June 2026): many current models fine-tune on BLIP3o-60K, which can inflate GenEval; "we report GenEval results only for completeness and note that they may not accurately reflect model capability." In its table the BLIP3o-style fully open models score GenEval 0.86-0.90 but DPG 79.8-82.0 and PRISM 56.8-57.5, while i1 scores GenEval 0.84, DPG 86.73, PRISM 70.1. — [i1](https://arxiv.org/html/2606.11289)
- SANA-1.5 discloses its GenEval-style set in detail (144,291 images, 18,240 prompts, Flux-Schnell, filtered with the GenEval toolkit, eval prompts excluded) and reports the before/after: GenEval 0.72 -> 0.81, DPG 85.0 -> 84.7, FID 5.42 -> 5.99. — [SANA-1.5](https://arxiv.org/html/2501.18427v4)
- E-MMDiT reports base and GRPO models as separate rows (0.66 vs 0.72) and states the GRPO reward combines GenEval and HPSv2.1; DPG is essentially unchanged (81.60 vs 82.04). Later papers cite the 0.70-0.72 "Nitro-E-GRPO" row as the model's GenEval. — [E-MMDiT](https://arxiv.org/html/2510.27135v1), [DreamLite](https://arxiv.org/html/2603.28713v1)
- Echo-4o fine-tunes Bagel on 180K GPT-4o-generated images and reports GenEval 0.89, and introduces a harder GenEval++ with a GPT-4.1 judge (snippet; I could not confirm how it labels the result as non-zero-shot). — [Echo-4o](https://arxiv.org/abs/2508.09987v1)
- Prompt rewriting is a second, independent inflator of the original GenEval: SD3-medium 69.8 -> 79.2, SD3.5-L 69.6 -> 82.5, Flux 62.9 -> 79.6 (automatic scores); Lens 0.843 -> 0.930 with a GPT-5.5 rewriter. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1), [Lens](https://arxiv.org/html/2605.21573)
- The original GenEval is saturated and misaligned for strong models (up to 17.7 points below human judgement), which is the stated motivation for GenEval 2. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Hobby model cards that report GenEval 2 state the judge (Qwen3-VL-8B), prompt count (800), sampler settings and which comparison rows were copied rather than re-run. — [AuroraIMG2 card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

### Inferences
- HobbyLM-Image v2's 0.78 should be presented as "GenEval 0.78, trained with 5% BLIP3o-60k GenEval-style data, not zero-shot", ideally next to an ablation without those pairs (or without the ~7k template pairs), because the documented pattern is that this data moves GenEval and nothing else. The GenEval 2 score (GM 11.3 / AM 51.8), which places the model at SDXL level rather than above SD3, supports that reading.
- The disclosure practices worth copying are: a separate table section or marker for models trained on benchmark-style or GPT-4o-distilled data (RecA); before/after rows for the benchmark-targeted stage with a second benchmark alongside (SANA-1.5, E-MMDiT); and stating that GenEval is reported "for completeness" (i1).
- A small model is likely to gain more from template data than the ~4 points RecA measured on a 1.5B unified model, since its zero-shot baseline is lower; the roughly 0.2 gap between HobbyLM's GenEval and its GenEval-2-implied level is in line with that, but this is an inference from one model.
- For GenEval 2, the equivalent honesty checklist is: no training prompts built from the benchmark's templates and vocabulary; raw prompts with no rewriter (or both numbers); one image per prompt with a fixed seed, ideally 3+ seeds with mean and SD; resolution, steps and CFG stated; Qwen3-VL-8B and the repo's pinned transformers version stated; per-skill AM and per-atomicity GM included.

### Gaps
- No paper quantifies BLIP3o-60k's effect on GenEval 2, so whether the template data helps, hurts or does nothing there is unmeasured.
- I could not confirm from primary text how Echo-4o, BLIP3-o, Ovis-U1 or OmniGen2 themselves label their GenEval results.
- No ablation exists for a sub-500M model with and without GenEval-template data.
- Whether BLIP3o-60k overlaps GenEval 2's prompt templates (GenEval 2 shares 20 COCO objects with the original) was not addressed in any source found.
