# Autoencoder-, resolution- and post-processing-level causes and fixes for small faces / hands / limbs (333M flow-matching DiT on DC-AE f32c32, 512px, 16x16 latents)

Reading conventions used throughout:
- "Measured on X" = number reported by a paper/benchmark for model X. Nothing below was measured on the 333M hobby model itself.
- "Extrapolation" = my arithmetic or reasoning applied to the hobby model; it sits under Inferences, never under Cited Findings.
- Geometry of the hobby setup (arithmetic, not a citation): 512px / f32 = 16x16 latent tokens, each token covers a 32x32 px block. A face of 1/4 image height (128 px) spans about 4x4 tokens; a 64 px face spans 2x2 tokens; a 32 px face is one token. At 1024px (32x32 tokens) the same compositions get 4x the tokens.

---

## 1. What DC-AE / DC-AE 1.5 / DC-AE-Lite / SANA report on reconstruction, and how f8 / f16 autoencoders compare on small faces and text

### Takeaway
The single most decision-relevant source is TokBench (small-face / small-text reconstruction benchmark): at 512px, DC-AE 32x keeps face identity similarity of only 0.16 / 0.29 / 0.71 for small / medium / large faces versus 0.71 / 0.89 / 0.98 for the FLUX f8 16-channel VAE, and the medium/large boundary (face = 20% of image side) matches almost exactly the "under a quarter of image height" threshold where the hobby model's faces collapse. The DC-AE authors' own headline metrics (rFID 0.2-0.7, PSNR 24-31) and their qualitative "small text and human face" claim are measured on aggregate statistics and on close-up faces, so they do not contradict this.

### Cited Findings

**DC-AE paper (ICLR 2025) - aggregate reconstruction, measured on DC-AE vs SD-VAE retrained at the same compression**
- ImageNet 256x256, f32c32 (8x8x32 latent): DC-AE rFID 0.69, PSNR 23.85, SSIM 0.66, LPIPS 0.082; SD-VAE at the same shape rFID 2.64, PSNR 22.13, SSIM 0.59, LPIPS 0.117 - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- ImageNet 256x256, f64c128 (4x4x128): DC-AE rFID 0.81, PSNR 23.60, SSIM 0.65, LPIPS 0.087; SD-VAE 26.65 / 18.07 / 0.41 / 0.283 - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- ImageNet 512x512, f64c128 (8x8x128): DC-AE rFID 0.22, PSNR 26.15, SSIM 0.71, LPIPS 0.080. f128c512 (4x4x512): rFID 0.23, PSNR 25.73, SSIM 0.70, LPIPS 0.084 - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- FFHQ 1024x1024 (aligned, face-filling portraits), f64c128 (16x16x128): DC-AE rFID 0.23, PSNR 31.04, SSIM 0.83, LPIPS 0.061; f128c512: rFID 0.41, PSNR 31.18 - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- MapillaryVistas 2048x2048, f64c128: rFID 0.36, PSNR 29.57, SSIM 0.84, LPIPS 0.075 - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- Low-compression control, ImageNet 256 f8c4: DC-AE rFID 0.46, PSNR 25.46, SSIM 0.73, LPIPS 0.057 vs SD-VAE 0.63 / 24.99 / 0.71 / 0.063 - [DC-AE ICLR supplemental, Table 5](https://proceedings.iclr.cc/paper_files/paper/2025/file/f062da1973ac9ac61fc6d44dd7fa309f-Supplemental-Conference.pdf)
- The authors' only statement on faces/text: "for the f64 and f128 autoencoders, DC-AE still maintains a good visual quality for small text and the human face." - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7). The supplemental figures backing it (Fig. 13-14) show faces that fill most of the frame and banner-sized text, cropped "for better visualization of details like human faces and small texts"; no small/distant face is shown - [DC-AE ICLR supplemental](https://proceedings.iclr.cc/paper_files/paper/2025/file/f062da1973ac9ac61fc6d44dd7fa309f-Supplemental-Conference.pdf)
- Training data of the released autoencoders: mixture of ImageNet, SAM, MapillaryVistas and FFHQ - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7)
- Training recipe (relevant to decoder finetuning, section 5): phase 1 full training with L1 + LPIPS at lr 6.4e-5; phase 2 high-resolution latent adaptation tuning only middle layers at lr 1.6e-5; phase 3 "we only tune the head layers of the decoder while freezing all the other layers", adding PatchGAN loss, lr 5.4e-5, AdamW betas (0.5, 0.9) - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7); [supplemental](https://proceedings.iclr.cc/paper_files/paper/2025/file/f062da1973ac9ac61fc6d44dd7fa309f-Supplemental-Conference.pdf)

**SANA paper - measured on MJHQ-30K**
- Reconstruction on MJHQ-30K: SDXL F8C4 rFID 0.31, PSNR 31.41, SSIM 0.88, LPIPS 0.04; an F32C64 baseline rFID 0.82, PSNR 27.17, SSIM 0.79, LPIPS 0.09; SANA's DC-AE F32C32 rFID 0.34, PSNR 29.29, SSIM 0.84, LPIPS 0.05 - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)
- Token-count-matched ablation (all 32x32 tokens at 1024px): reconstruction ranks F8C16 best, then F16C32, then F32C32, but generation FID ranks F32C32P1 best, then F16C32P2, then F8C16P4 (no numbers given) - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)
- Channel ablation in the F32 family (C=16/32/64): fewer channels converge faster but reconstruct worse; C=64 reconstructs best but slows DiT convergence; C=32 chosen - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)
- The AE-F32C32 was fine-tuned on 1024x1024 images - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)

**DC-AE 1.5 (ICCV 2025)**
- ImageNet 256 rFID: DC-AE-f32c32 0.69; DC-AE-f32c128 0.26; DC-AE-1.5-f32c128 0.26. A channel sweep goes from rFID 1.60 at c16 to 0.26 at c128 - [DC-AE 1.5 arXiv 2508.00413](https://arxiv.org/html/2508.00413v1)
- "using a large latent channel number significantly slows the diffusion model's convergence, leading to worse gFID"; with more channels "the image details remain good" but "the object structures suffer from significant distortion" in generation. The structured latent space is the proposed remedy - [DC-AE 1.5 arXiv 2508.00413](https://arxiv.org/html/2508.00413v1)
- On ImageNet 512, DC-AE-1.5-f64c128 gives better generation quality than DC-AE-f32c32 while being 4x faster - [DC-AE 1.5 arXiv 2508.00413](https://arxiv.org/html/2508.00413v1)
- The paper reports rFID only and does not discuss faces or text - [DC-AE 1.5 arXiv 2508.00413](https://arxiv.org/html/2508.00413v1)

**DC-AE-Lite**
- A community model card (Nitro-E 512 repackaged with `dc-ai/dc-ae-lite-f32c32-diffusers`) states about 1.8x faster decoding with "similar" reconstruction quality; no rFID/PSNR given - [blanchon/nitro_e_512_lite model card](https://huggingface.co/blanchon/nitro_e_512_lite/blob/main/README.md)

**TokBench - the only benchmark found that isolates small faces and small text (measured on a DC-AE 32x / 32-channel checkpoint and on SDXL, SD3.5, FLUX.1-dev VAEs, VA-VAE f16)**
- Method: face similarity (F-Sim) is the similarity of insightface recognition features between original and reconstructed face regions on 17,700 faces from WFLW-derived images; text accuracy (T-ACC) uses the PARSeq recogniser on 76,126 text instances. Evaluation "needs just 2GB memory and 4 minutes" - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142); [TokBench project page](https://wjf5203.github.io/TokBench/home_page.html)
- Face scale = longer side of face box / image dimension. Buckets at 512px: small 0.05-0.10, medium 0.10-0.20, large 0.20-1.00. At 1024px: small 0.02-0.05, medium 0.05-0.10, large 0.10-1.00. At 256px: 0.10-0.20 / 0.20-0.30 / 0.30-1.00. Rationale: 25 px is taken as the minimum recognisable face size - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142)
- F-Sim, small / medium / large faces - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142):

| Resolution | DC-AE 32x | VA-VAE 16x | SDXL 8x (4ch) | SD3.5 8x (16ch) | FLUX.1 8x (16ch) |
|---|---|---|---|---|---|
| 256 | 0.10 / 0.21 / 0.45 | 0.22 / 0.48 / 0.76 | 0.18 / 0.40 / 0.69 | 0.43 / 0.76 / 0.92 | 0.52 / 0.83 / 0.95 |
| 512 | 0.16 / 0.29 / 0.71 | 0.31 / 0.54 / 0.87 | 0.29 / 0.51 / 0.87 | 0.61 / 0.84 / 0.98 | 0.71 / 0.89 / 0.98 |
| 1024 | 0.27 / 0.45 / 0.78 | 0.49 / 0.68 / 0.89 | 0.50 / 0.69 / 0.91 | 0.86 / 0.94 / 0.99 | 0.92 / 0.97 / 0.99 |

- Text accuracy T-ACC (%), small / medium / large - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142):

| Resolution | DC-AE 32x | VA-VAE 16x | SDXL 8x | SD3.5 8x | FLUX.1 8x |
|---|---|---|---|---|---|
| 512 | 5.31 / 30.10 / 79.33 | 12.72 / 58.73 / 88.43 | 16.53 / 62.87 / 91.20 | 56.55 / 91.64 / 97.33 | 70.29 / 94.62 / 98.02 |
| 1024 | 15.32 / 48.36 / 92.72 | 25.14 / 69.54 / 93.84 | 31.41 / 75.83 / 96.29 | 74.88 / 95.76 / 98.50 | 83.71 / 96.83 / 98.72 |

- Aggregate metrics on the same face set hide the gap: at 512px DC-AE has rFID 2.81 / LPIPS 0.11 / PSNR 25.08 vs FLUX 0.71 / 0.02 / 31.06; at 1024px DC-AE 1.44 / 0.05 / 29.48 vs FLUX 0.24 / 0.01 / 33.61 - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142)
- Mean scores (T-ACC / T-NED / F-Sim) at 512: DC-AE 38.25 / 56.22 / 0.39; VA-VAE 53.30 / 69.65 / 0.57; SDXL 56.86 / 72.55 / 0.55; SD3.5 81.84 / 90.30 / 0.81; FLUX.1-dev 87.64 / 93.86 / 0.86; plain resize baseline 96.52 / 98.38 / 0.98 - [TokBench project page](https://wjf5203.github.io/TokBench/home_page.html)
- Conclusions quoted: "modern visual tokenizers still struggle to preserve fine-grained features, especially at smaller scales"; traditional metrics "fail to accurately reflect reconstruction performance for faces and text"; "most tokenizers achieve progressively better performance with increasing resolution"; "facial features require higher resolutions to maintain quality" - [TokBench project page](https://wjf5203.github.io/TokBench/home_page.html); [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142)

**Effect of latent channels at fixed f8 (SD3 paper, measured on SD3's own autoencoders)**
- 4 / 8 / 16 channels: reconstruction FID 2.41 / 1.56 / 1.06; perceptual similarity 0.85 / 0.68 / 0.45; SSIM 0.75 / 0.79 / 0.86; PSNR 25.12 / 26.40 / 28.62. The autoencoder's reconstruction quality "provides an upper bound on the achievable image quality" - [SD3 arXiv 2403.03206](https://arxiv.org/html/2403.03206)
- ImageNet 256 f8 16-channel PSNR: FLUX VAE 32.80 vs SD3 VAE 31.29 (as reported in a third-party tokenizer paper, per search summary; not opened in full) - [LoopVAE arXiv 2609.11516](https://arxiv.org/pdf/2609.11516)

**Model-card admission**
- SANA 1.6B 512px card lists as a limitation: "The autoencoding part of the model is lossy." - [Sana_1600M_512px_diffusers model card](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px_diffusers)

### Inferences
- Mapping TokBench to the hobby model (extrapolation): the 512px "large" bucket starts at 20% of the image side (about 102 px) and DC-AE F-Sim falls from 0.71 above it to 0.29 for 51-102 px faces and 0.16 for 26-51 px faces. The observed failure threshold ("under roughly a quarter of image height") coincides with this cliff. TokBench's face box is tighter than a whole head, so a head at 25% of image height has a face box around 15-20%, i.e. right on the boundary. This is strong circumstantial evidence that the AE imposes a hard ceiling in exactly the regime that fails, even for real photos.
- The ceiling is not the whole story: a round-tripped real face at F-Sim 0.29 is usually still a face-shaped object with eyes and a mouth, not a "blank mask". Blank masks and smears indicate the denoiser adds its own error on top (section 2), or that training images had degraded faces (see SA-1B note in section 3).
- Doubling resolution moves the same composition up one or two TokBench buckets: a face at 10-20% of the image side is "medium at 512" (0.29) but inside "large at 1024" (bucket mean 0.78). Even the same pixel-size band (51-102 px) scores 0.45 at 1024 vs 0.29 at 512, consistent with the SANA DC-AE having been fine-tuned on 1024px images. So 1024px raises the AE ceiling a lot, but still leaves DC-AE below where an f8 16-channel VAE sits at 512px (0.89 medium).
- An f8 16-channel VAE at 512px gives 64x64 latents; with patch 2 that is 1024 tokens, the same token count as DC-AE at 1024px patch 1. TokBench medium-face F-Sim would be 0.89 (FLUX f8 @512) vs 0.45-0.78 (DC-AE @1024). On AE ceiling alone, f8c16+p2 at 512 beats DC-AE at 1024 for the same sequence length. SANA's ablation says the opposite ordering holds for generation FID, so this is a real trade-off and would require retraining the DiT from near scratch (not in budget).
- The rFID / PSNR numbers DC-AE advertises are dominated by global structure and texture; they are nearly uninformative about small faces. Do not use them to argue the AE is fine.

### Gaps
- No rFID/PSNR/LPIPS for DC-AE f32c32 on ImageNet 512 specifically was found in the main reconstruction table (it lists f64 and f128 at 512); the 256px figure (0.69 / 23.85 / 0.082) and SANA's MJHQ figure (0.34 / 29.29 / 0.05) are the available f32c32 numbers.
- Which exact DC-AE checkpoint TokBench used (mix-1.0, in-1.0, sana-1.0, sana-1.1) was not identified; the paper only says 32x downsampling with 32 latent dimensions. The sana-1.1 variant used by the hobby model may differ somewhat.
- The dc-ae-f32c32-sana-1.1 model card could not be fetched (connection reset), so what changed from sana-1.0 to 1.1 is unverified.
- No reconstruction numbers at all were found for DC-AE-Lite, for DC-AE 1.5 f64c128 rFID, or for the SANA-Sprint paper (not reached). SANA 1.5's paper does not describe autoencoder changes.
- No GitHub issue or Reddit thread specifically reporting SANA / DC-AE small-face failure was surfaced by search; absence in search results is not evidence that none exists (the NVlabs/Sana and mit-han-lab/efficientvit issue trackers were not searched directly).
- TokBench gives no F-Sim threshold for "recognisably a face"; F-Sim measures identity preservation, not whether the face is anatomically plausible.

---

## 2. Is the failure reproducible as a pure autoencoder round trip, and which diagnostics separate AE ceiling from denoiser error?

### Takeaway
Yes, a measurable part of it is: published round-trip numbers on real photos show DC-AE 32x at 512px loses most identity information for faces under 20% of image side. No source separates AE ceiling from denoiser error for a DC-AE-based generator, so the split for the hobby model has to be measured; the tooling to do it is cheap (TokBench-style evaluation runs in minutes).

### Cited Findings
- TokBench is explicitly a round-trip (encode-decode) benchmark on real images, framed as measuring the "upper bound" of generation quality before generation is run; it runs with about 2 GB memory in about 4 minutes - [TokBench project page](https://wjf5203.github.io/TokBench/home_page.html)
- Round-trip result on real photos, DC-AE 32x at 512px: F-Sim 0.16 (faces 5-10% of image side), 0.29 (10-20%), 0.71 (over 20%); plain bilinear resize baseline mean F-Sim 0.98 - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142); [TokBench project page](https://wjf5203.github.io/TokBench/home_page.html)
- F-Sim is computed by extracting insightface recognition features from the same keypoint-defined face region in original and reconstruction; faces smaller than 5% of the image side were excluded, and 25 px is treated as the minimum recognisable face - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142)
- SD3 states the principle: AE reconstruction quality "provides an upper bound on the achievable image quality" after latent diffusion training - [SD3 arXiv 2403.03206](https://arxiv.org/html/2403.03206)
- SANA 1.5 reports that adding denoising steps gives little gain, quality plateaus around 20 steps, and extra steps cannot self-correct errors (measured on SANA 1.5) - [SANA 1.5 arXiv 2501.18427](https://arxiv.org/html/2501.18427v4)

### Inferences
Proposed diagnostic ladder (all extrapolation / experimental design, each is under about $1 of GPU, most run on CPU or a laptop GPU):
1. **AE round trip by face size.** Take 200-500 real photos with full-body people (or the TokBench face set), resize so faces land at 32, 48, 64, 96, 128, 192 px in a 512 frame, encode-decode with the exact dc-ae-f32c32-sana-1.1 weights, and record (a) face-detector recall on the reconstruction, (b) insightface cosine similarity to the original, (c) a visual grid. This gives the AE ceiling curve for the actual checkpoint. If detector recall is already low at 64 px, no amount of DiT training at 512 will fix those faces.
2. **Same photos at 1024 then downscaled to 512.** Encode-decode at 1024 (32x32 latents), downsample to 512, repeat the metrics. The gap between (1) and (2) is the maximum benefit a perfect 1024px model could deliver.
3. **Generated vs round-tripped at matched face size.** Generate full-body prompts, measure face-detector recall and a no-reference face quality score per face-size bin, and compare with curve (1). Where generated quality is far below the round-trip ceiling (for example 128 px faces that round-trip fine but generate as masks), the denoiser or data is the bottleneck.
4. **Low-strength SDEdit probe.** Encode a real photo with small faces, noise to t = 0.2 / 0.4 / 0.6, denoise with the hobby model, decode. If faces survive the AE round trip (t = 0) but are wiped at t = 0.2-0.4, the model has not learned the high-frequency latent statistics of small faces; if they survive to t = 0.4, the fault is in early (layout) steps.
5. **Per-region training loss.** On a held-out set with face boxes, compute the flow-matching loss separately on latent tokens covering faces/hands vs background, per timestep bin. A much larger relative loss on face tokens at low noise points to capacity/data limits in the denoiser rather than the AE.
6. **Training-data audit.** Measure the face-size distribution of the training set and inspect whether small faces are sharp. If part of the data is SA-1B, faces are deliberately blurred at source (see section 3), which would produce exactly "blank mask" faces independent of AE or model size.
- Expected outcome based on the published numbers: both causes are present. The AE alone degrades faces under about 100 px at 512; the denoiser then has to place a plausible face with 1-9 tokens of 32 channels, where one wrong token is the whole face. Hands (often 20-60 px at 512) are entirely inside the regime where even text of similar size gets 5-30% OCR accuracy after a DC-AE round trip.

### Gaps
- No published experiment was found that decomposes small-face error into AE vs denoiser components for SANA or any DC-AE-based text-to-image model.
- No public hand-specific or limb-specific reconstruction benchmark for autoencoders was found; TokBench covers faces and text only. Fused limbs in action poses are a structure-level error and are unlikely to be an AE artifact (DC-AE 1.5 notes that structure distortion comes from the diffusion side when latents are hard to model), but that attribution is not directly evidenced for limbs.

---

## 3. How SANA, SANA 1.5, PixArt-Sigma, Nitro-E / E-MMDiT and similar small models handle humans, and what their authors admit

### Takeaway
Every model in this family lists faces, hands or "human details" as an open limitation, including the 1.6B-4.8B SANA models at 1024px, so a 333M model at 512px should not be expected to solve it through training alone. None of the papers quantifies human quality at 512 vs 1024. Nitro-E discloses that SA-1B's blurred faces forced a synthetic-only second stage, which is a directly relevant data-side cause.

### Cited Findings
- SANA paper limitations: "challenges remain in certain complex cases, such as text rendering and the generation of faces and hands." - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)
- SANA 1.6B 512px model card limitations: "The model does not achieve perfect photorealism", "The model cannot render complex legible text", "fingers, .etc in general may not be generated properly.", "The autoencoding part of the model is lossy." Example settings on the card: 20 steps, guidance 4.5 (or 18-20 steps, guidance 5.0, PAG scale 2.0) - [Sana_1600M_512px_diffusers model card](https://huggingface.co/Efficient-Large-Model/Sana_1600M_512px_diffusers)
- SANA 1.5 (1.6B to 4.8B, 1024px): "challenges remain in complex generation tasks, particularly text rendering and human details." Pruning the model "impairs high-frequency information" while layout and semantics are preserved - [SANA 1.5 arXiv 2501.18427](https://arxiv.org/html/2501.18427v4)
- SANA 1.5 training scale for context: lr 1e-4, more than 100K steps, global batch 1024-4096, 64 A100s; supervised fine-tune at lr 2e-5 for about 10K steps on 144,291 curated images - [SANA 1.5 arXiv 2501.18427](https://arxiv.org/html/2501.18427v4)
- SANA 1.5 inference-time scaling: sample N images and pick with a VLM judge; GenEval rises from 0.81 to 0.96 with 2048 samples; the 1.6B model with scaling can beat the 4.8B model without it. Cost is N generations plus judge calls - [SANA 1.5 arXiv 2501.18427](https://arxiv.org/html/2501.18427v4)
- PixArt-Sigma (600M, SDXL f8 VAE, up to 4K): the model "still lacks the ability to generate some specific scenes and objects, especially text generation and hand generation" and "face generation may have flaws" - [PixArt-Sigma arXiv 2403.04692](https://arxiv.org/html/2403.04692)
- Nitro-E / E-MMDiT (304M, DC-AE 32x, Llama 3.2 1B text encoder): trained on about 25M pairs (SA-1B 11.1M, JourneyDB 4.4M, FLUX-generated 9.5M). Stage 1: 100k iterations at 512px, lr 3e-4, REPA loss with DINOv2 features. Stage 2: 50k iterations on synthetic data only "because SA1B contains intentionally blurred or mosaicked regions", EMA on, REPA off, at 512 or 1024px. Batch 2048 on 8 AMD MI300X, about 1.5 days for the 512px model - [E-MMDiT arXiv 2510.27135](https://arxiv.org/html/2510.27135v1)
- Nitro-E 512 results: GenEval 0.66, ImageReward 0.97, HPS 29.82, DPG 81.60; optional GRPO post-training for 2k iterations with GenEval + HPSv2.1 reward lifts GenEval to 0.72. The paper states no face/hand limitations and reports no human-specific metric - [E-MMDiT arXiv 2510.27135](https://arxiv.org/html/2510.27135v1)
- DC-AE's 32x latent is what makes starting pretraining directly at 512px practical (no 256px stage) - [AMD Nitro-T blog](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html)

### Inferences
- The closest published analogue to the hobby model is Nitro-E (304M, DC-AE f32, 512px). Its authors needed about 288 GPU-hours of MI300X (8 GPUs x 1.5 days) and still make no claim about small faces; the hobby budget (about 25 H100-hours at $100) is roughly an order of magnitude smaller. Expecting a training-only fix for small faces within budget is not supported by any of these papers.
- If the hobby model's training set contains SA-1B (common for PixArt/SANA-style recipes, and the main source of real photos with many small people), blurred faces are being taught as ground truth. Nitro-E's remedy was a final stage on synthetic (FLUX-generated) images only. A cheap analogue is a short final finetune on a few tens of thousands of images with sharp small/medium faces (synthetic from a strong teacher, or a face-preserving photo set), which also interacts with the existing "compositional finetune" history.
- SANA 1.5's best-of-N with a judge is a no-training lever that transfers directly: generate N=4-8 candidates and keep the one with the highest face-detector confidence / hand-detector plausibility. At 333M and 16x16 tokens, N=8 is cheap. This is selection, not repair, so it helps medium faces more than tiny ones (which fail every time).

### Gaps
- No quantitative 512-vs-1024 comparison of human quality for SANA, SANA 1.5, PixArt-Sigma or Nitro-E was found; all report only aggregate metrics (FID, GenEval, DPG, HPS).
- Lumina-Image 2.0 and SANA-Sprint statements on faces/hands were not retrieved (not reached within the search budget).
- SANA 600M 1024px model card fetch failed (connection reset); a search summary indicated it carries the same "fingers ... may not be generated properly" limitation, but this was not verified on the page itself.
- Whether the hobby model's dataset includes SA-1B or other face-blurred sources is unknown to me.

---

## 4. Moving a 512px DiT to 1024px without forgetting; evidence that resolution fixes small faces

### Takeaway
Published recipes agree on four ingredients: start from the lower-resolution weights, interpolate or rescale positional embeddings so that positions map to the same image-relative locations, increase the timestep shift toward higher noise as token count grows (SD3: factor sqrt(m/n), value 3.0 at 1024), and use a low learning rate (1e-5 to 2e-5) on images that are natively high resolution. The evidence that resolution helps small faces is at the autoencoder level (TokBench), not from a generation study; and the published 512-to-1024 stages cost tens of GPU-days, so a hobby-budget version is necessarily a much shorter adaptation.

### Cited Findings
- SD3 resolution-dependent shift: t_m = sqrt(m/n) * t_n / (1 + (sqrt(m/n) - 1) * t_n), equivalent to shifting log-SNR by log(n/m); derived from the observation that higher resolution needs more noise to destroy the same signal. Chosen empirically by human preference study: raters strongly preferred shifts above 1.5, and 3.0 was used for both training and sampling at 1024x1024 (measured on SD3, f8 16ch, patch 2) - [SD3 arXiv 2403.03206](https://arxiv.org/html/2403.03206)
- SD3 high-res fine-tuning: pretrain at 256, then fine-tune at higher resolution with mixed aspect ratios; positional grids are extended/interpolated so that a center crop of a larger 2D grid is used (plain ViT-style interpolation "doesn't reflect side lengths correctly"); bucketed sampling with one size per batch and H*W about S^2; QK-normalisation (RMSNorm on Q and K) is needed for stable mixed-precision training at high resolution, otherwise attention logits grow and entropy collapses - [SD3 arXiv 2403.03206](https://arxiv.org/html/2403.03206)
- SANA: pretrains at 512px, then fine-tunes to 1024, 2K and 4K; uses a timestep shift "to achieve a lower signal-noise ratio, following SD3". For 4K, the 2K model is fine-tuned with PixArt-Sigma's positional-embedding interpolation; with positional encoding handled, training "converges remarkably quickly, typically within just 10K iterations" - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)
- PixArt-Sigma weak-to-strong schedule (600M model, measured): 512px stage 10K steps, batch 32x32, lr 2e-5, 30 V100-days, 18M images; 1024px stage 5K steps, batch 12x32, lr 1e-5, 50 V100-days; 2K stage 4K steps, batch 4x8, lr 2e-5, 20 A800-days; 4K stage 2K steps on 100K images. CAME optimiser, weight decay 0, constant lr. Training data (Internal-Sigma) is 33M images all above 1K resolution, about 2.3M near 4K - [PixArt-Sigma arXiv 2403.04692](https://arxiv.org/html/2403.04692)
- PixArt-Sigma PE interpolation: initialising high-res positional embeddings by interpolating the low-res ones gives "visually pleasing images even within only 100 training iterations" and converges around 1K steps; 256-to-512 FID 9.75 after 1K steps and 8.91 after 100K steps, vs 16.56 for the 256px base - [PixArt-Sigma arXiv 2403.04692](https://arxiv.org/html/2403.04692)
- PixArt-Sigma VAE swap (SDXL VAE replacing the earlier one, same f8c4 latent shape): adapts in 2K steps per the text, 8K steps at 256px batch 1024 lr 2e-5 per the table, 5 V100-days - [PixArt-Sigma arXiv 2403.04692](https://arxiv.org/html/2403.04692)
- Nitro-E: the 1024px model is produced by the 50k-iteration stage 2 from the 512px stage-1 weights, with EMA enabled, on synthetic data - [E-MMDiT arXiv 2510.27135](https://arxiv.org/html/2510.27135v1)
- Resolution and faces, AE-level evidence: DC-AE round-trip F-Sim for faces 10-20% of image side is 0.29 at 512px; at 1024px the 5-10% bucket is 0.45 and the over-10% bucket 0.78; "most tokenizers achieve progressively better performance with increasing resolution" and "facial features require higher resolutions to maintain quality" - [TokBench arXiv 2505.18142](https://arxiv.org/html/2505.18142)
- The SANA DC-AE F32C32 itself was fine-tuned on 1024x1024 images - [SANA arXiv 2410.10629](https://arxiv.org/html/2410.10629)

### Inferences
- Likely causes of the earlier failed 1024px finetune (smearing, lost composition), in order of prior probability, all extrapolation:
  1. **No change of timestep shift.** Keeping the 512px shift at 1024px means training and sampling spend too little time at high noise for 4x more tokens; layout is decided in a regime the model barely trains on, which shows up as lost composition. By the SD3 formula the shift should be multiplied by sqrt(4) = 2 relative to whatever was used at 512 (for example 1.5 to 3.0, or 3.0 to 6.0), in both training timestep sampling and the sampler.
  2. **Positional embedding mismatch.** If absolute/sinusoidal or RoPE positions were simply extended from 16 to 32 (new positions out of distribution) instead of rescaled so the 32x32 grid spans the same coordinate range as the 16x16 grid, the model must relearn global layout. Interpolating/rescaling is what PixArt-Sigma and SANA do.
  3. **Upscaled or low-resolution training images.** PixArt-Sigma's data are all natively over 1K. Training at 1024 on images upscaled from about 512 teaches smooth textures, i.e. smearing.
  4. **Learning rate / batch too aggressive, no EMA.** Published 1024 stages use 1e-5 at batch 384 with EMA; a small batch at 1e-4 forgets composition quickly.
  5. **Capacity.** 333M parameters with 1024 tokens and full attention may simply be short of what published 1024px models use (600M-1.6B); this is the part a recipe cannot fix.
- Forgetting mitigations that fit the budget (extrapolation): mixed-resolution training (for example 50% 512 batches / 50% 1024 batches, with per-resolution shift) so that composition learned at 512 is rehearsed; start from the EMA weights; lr 1e-5 to 2e-5; freeze the text-conditioning path or apply LoRA / train only attention blocks for the first few thousand steps; keep evaluating GenEval at both resolutions every 1-2K steps and stop when 512 compositional score drops.
- An intermediate target of 768px (24x24 = 576 tokens, 2.25x cost instead of 4x) raises a 128 px face at 512 to 192 px, i.e. from 4x4 to 6x6 tokens, and is a smaller distribution shift (shift factor 1.5). This is a plausible budget compromise but has no published precedent for DC-AE that I found.
- Budget arithmetic (extrapolation): PixArt-Sigma's 1024 stage is 5K steps x 384 = 1.9M samples; SANA quotes convergence "within 10K iterations" after PE handling. At $4/h, $60 buys 15 H100-hours. Whether 15 hours covers 1-2M samples at 1024 tokens depends on the hobby model's measured throughput at 1024px (expected roughly 4-5x lower than at 512); with pre-encoded latents this is plausible for a 333M model but must be checked with a 10-minute timing run before committing.
- Higher resolution fixes the AE ceiling only partially: at 1024, DC-AE medium-face F-Sim (0.45) is still below SDXL-VAE at 512 (0.51). So even a perfect 1024 finetune leaves faces under about 100 px (10% of the 1024 frame) unreliable; a crop-regenerate detailer (section 6) is still needed for crowd or distant-figure shots.

### Gaps
- No controlled generation-level study was found showing that a 512-to-1024 finetune of a DC-AE-based model improves small-face quality by a measured amount; the claim rests on AE round-trip numbers plus general practice.
- SANA's exact flow-shift values per resolution, learning rate, and step counts for its 512-to-1024 stage were not in the paper text retrieved; the commonly cited value of 3.0 for SANA 1024 sampling was not verified in this session.
- No source gives data-size minima for resolution adaptation of a model this small; PixArt-Sigma's 100K images for the 4K stage is the smallest published figure found, and it is for a 600M model.
- What the earlier 1024 finetune actually did (shift, PE handling, data resolution, lr, steps) is not known to me, so the ranking of causes above is a prior, not a diagnosis.

---

## 5. Decoder-only finetuning or swapping a better decoder onto the fixed latent space

### Takeaway
Decoder-only refinement is architecturally supported (DC-AE's own phase 3 trains only decoder head layers with a GAN loss) and does not require retraining the DiT, but no published or community face-specialised DC-AE decoder was found, and a decoder cannot restore information the 16x16x32 latent never contained; it can only hallucinate more plausible faces. The one widely known "better decoder" precedent (OpenAI's consistency decoder for SD 1.x) is latent-space-specific, slow, and had mixed results on faces.

### Cited Findings
- DC-AE phase 3 ("low-resolution local refinement"): only the decoder head layers are tuned, all else frozen, with L1 + LPIPS + PatchGAN loss, lr 5.4e-5, AdamW betas (0.5, 0.9). Phase 2 tunes only the encoder head / decoder input layers, cutting memory from 153.98 GB to 67.81 GB at 1024px batch 12. Total GPU-hours are not reported - [DC-AE arXiv 2410.10733v7](https://arxiv.org/html/2410.10733v7); [DC-AE ICLR supplemental](https://proceedings.iclr.cc/paper_files/paper/2025/file/f062da1973ac9ac61fc6d44dd7fa309f-Supplemental-Conference.pdf)
- DC-AE-Lite is an existing drop-in alternative decoder path for the same f32c32 latent space (about 1.8x faster decode, "similar" quality per a community card), showing the latent space can host different decoders; it targets speed, not fidelity - [blanchon/nitro_e_512_lite model card](https://huggingface.co/blanchon/nitro_e_512_lite/blob/main/README.md)
- OpenAI consistency decoder: released as an improved decoder for Stable Diffusion VAE latents (the DALL-E 3 decoder), usable as a one-line VAE swap in diffusers - [openai/consistency-decoder model card](https://huggingface.co/openai/consistency-decoder); [diffusers ConsistencyDecoderVAE docs](https://huggingface.co/docs/diffusers/main/en/api/models/consistency_decoder_vae)
- Community reports on the consistency decoder (secondary sources): works only with SD 1.x/2.x latents (SDXL latents decode to garbage); weights about 2.49 GB; decoding around 20 s where the stock VAE took 1 s in one report; text and straight lines improve but faces are contested, with some users finding them worse than the standard ft-MSE decoder - [ComfyUI consistency decoder node page](https://comfy.icu/node/VAEDecodeConsistencyDecoder)
- PixArt-Sigma shows a DiT adapts to a different VAE with the same latent shape in 2K-8K steps (5 V100-days at 256px), which bounds the cost of the alternative approach of changing the latent space itself - [PixArt-Sigma arXiv 2403.04692](https://arxiv.org/html/2403.04692)
- More latent channels improve reconstruction (f32c32 rFID 0.69 vs f32c128 0.26 at ImageNet 256) but slow diffusion convergence and distort object structure unless the latent is structured (DC-AE 1.5) - [DC-AE 1.5 arXiv 2508.00413](https://arxiv.org/html/2508.00413v1)

### Inferences
- Information bound (arithmetic): a 512x512 RGB image is 786,432 values; the latent is 16x16x32 = 8,192 values (96x reduction). A 64 px face owns about 2x2 tokens = 128 floats. A finetuned decoder can turn those 128 floats into a sharper, more face-like patch (GAN prior), but it cannot make eye position, gaze or expression correct if the latent does not encode them. Expect "plausible generic face" rather than "correct face", and expect gains mainly in the 64-128 px band; under about 48 px there is too little signal.
- A decoder finetune on real-image latents optimises reconstruction of encoder outputs, whereas the failure appears on DiT-generated latents, which are slightly off-distribution. A decoder made sharper with a stronger GAN loss may render off-distribution latents as crisper artifacts. A more targeted variant is to train the decoder on DiT-denoised latents (SDEdit of real images at low strength as input, real image as target), which teaches it to be robust to the denoiser's errors; this is my proposal, not a published recipe for DC-AE.
- Feasibility/cost (extrapolation): decoder-only training at 512px with frozen encoder needs no DiT forward pass; a few H100-hours ($10-30) on 50-200K face-rich images (FFHQ-style crops pasted at small scales, plus full-body photos) with L1 + LPIPS + PatchGAN + optionally a face-identity (ArcFace) loss on detected face boxes is within budget. The risk is GAN-training instability and regressions on non-face content; mitigate by tuning only the decoder head layers as in DC-AE phase 3 and checking rFID/PSNR on a general set before and after.
- A diffusion/consistency-style decoder for DC-AE latents would have to be trained from scratch (the OpenAI one is tied to SD 1.x latents); at 2.49 GB-class model size this is not a tens-of-dollars project.
- Switching to a higher-fidelity latent (f32c128, DC-AE 1.5 f64c128, or an f8/f16 VAE) changes input/output dimensionality or token count and effectively restarts DiT training; not feasible at $100 except as a from-scratch redesign.
- Ranking for the budget: decoder finetune is a moderate-risk, moderate-gain option; it should come after the diagnostics in section 2 show that real small faces round-trip visibly worse than the generated latents' "intent", and after the cheaper detailer pass (section 6) which sidesteps the AE ceiling entirely.

### Gaps
- No published or community example of a face/hand-focused decoder finetune for DC-AE f32c32 (or any measurement of how much decoder-only finetuning improves small-face F-Sim at fixed latents) was found.
- DC-AE decoder parameter count, decode-time memory and realistic decoder-only training throughput on an H100 were not sourced.
- No evidence was found on whether the SANA 1.1 / DC-AE-Lite decoders differ from the 1.0 decoder in fine-detail fidelity.

---

## 6. Inference-time fixes requiring no retraining, and which work with a flow-matching DiT without an inpainting head

### Takeaway
Detect-crop-upscale-regenerate ("ADetailer" / FaceDetailer) is the best-matched fix: it needs only image-to-image (SDEdit) capability, not an inpainting head, it exploits exactly what the hobby model already does well (close-up portraits), and because the refined crop is pasted back in pixel space the final small face is a downscaled close-up that never passes through the 16x16 bottleneck at small scale. GAN face restorers (GFPGAN, CodeFormer) are cheaper still but carry non-commercial licence terms, a generic/smoothed look, and need a detectable face to start from.

### Cited Findings

**Detailer pipelines (measured/documented on Stable Diffusion-family UIs)**
- ADetailer automates manual face inpainting: a detection model finds the face and builds the mask; the face is regenerated at a much higher resolution and then scaled back down into the original; the main control is inpaint denoising strength (code default 0.4); "inpaint only masked" with padding (default 32 px in one implementation) is on by default; mask blur default 4 - [stable-diffusion-art ADetailer guide](https://stable-diffusion-art.com/adetailer/); [ADetailer args.py mirror](https://huggingface.co/ddoc/adt/blob/main/adetailer/args.py); [stable-diffusion.cpp adetailer doc](https://raw.githubusercontent.com/leejet/stable-diffusion.cpp/master/docs/adetailer.md)
- ComfyUI Impact Pack FaceDetailer steps: bbox detector with confidence threshold and `drop_size`; optional SAM/segm mask; crop region = bbox x `bbox_crop_factor`; crop is enlarged so its shorter side reaches `guide_size` (capped by `max_size`), rounded to the VAE's multiple; crop is re-sampled with a `denoise` value; pasted back through a feathered mask. If nothing is detected the image is returned unchanged - [Impact Pack detailers tutorial](https://raw.githubusercontent.com/ltdrdata/ComfyUI-extension-tutorials/Main/ComfyUI-Impact-Pack/tutorial/detailers.md)
- Documented values: `guide_size` 384 for a first pass and 512 for a second; `denoise` 0.5 first pass, 0.3 second pass ("changes faces less"), 0.75 in a MaskDetailer example; `cycle` repeats sampling so structure is set first and then refined; noise mask generally recommended on; tiled VAE 512 px tiles with 64 px overlap - [Impact Pack detailers tutorial](https://raw.githubusercontent.com/ltdrdata/ComfyUI-extension-tutorials/Main/ComfyUI-Impact-Pack/tutorial/detailers.md)
- Why it works, per a ComfyUI node write-up: a face of 80x80 px in a 1024-wide image "gets almost no latent budget"; detect-and-reinpaint and face-restoration models are the two standard fixes - [ComfyUI Face Restore node page](https://comfy.icu/node/JN_FaceRestoreWithModel)

**Training-free masked regeneration for models without an inpainting head**
- Differential Diffusion: per-pixel/per-region strength by modifying different regions at different timesteps during inference; "does not require any optimization process such as fine-tuning or training"; integrates into existing diffusion models (tested on SDXL, DeepFloyd IF, Kandinsky); its soft-inpainting mode blends better than conventional mask blending - [Differential Diffusion arXiv 2306.00950](https://arxiv.org/abs/2306.00950v2); [project page](https://differential-diffusion.github.io)
- RePaint-style known-region replacement has been adapted to rectified-flow models (SplatFlow uses inversion of known latents to refine unknown latents at each sampling step, dropping guidance during inpainting); latent blending is used for training-free editing with FLUX (ReFlex); SONIC is a training-free inpainting method for off-the-shelf text-to-image models that optimises the initial noise so unmasked regions match - [SplatFlow arXiv 2411.16443](https://arxiv.org/pdf/2411.16443); [ReFlex arXiv 2507.01496](https://arxiv.org/pdf/2507.01496); [SONIC arXiv 2511.19985](https://arxiv.org/html/2511.19985)

**Face restoration networks**
- CodeFormer: licensed under NTU S-Lab License 1.0 (non-commercial; commercial use needs separate permission). Fidelity weight w in [0, 1]: smaller w gives higher quality, larger w higher fidelity to the input; default example w = 0.5 - [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer)
- GFPGAN: code under Apache-2.0 "except for the third-party components", which include code under the non-commercial S-Lab licence; v1.4 weights were trained on FFHQ (dataset under CC BY-NC-SA), leaving commercial status of the weights unsettled per third-party notes - [TencentARC/GFPGAN](https://github.com/tencentarc/gfpgan); [GFPGAN licence file](https://huggingface.co/TencentARC/GFPGANv1/blame/main/License_GFPGAN.txt); [mlx-community GFPGANv1.4 card](https://huggingface.co/mlx-community/GFPGANv1.4-fp32)
- Failure modes: GFPGAN's README warns v1.3 is not always better than v1.2 and can slightly change identity; both restorers tend toward "a smoothed, slightly generic look" at strength 1.0, with 0.3-0.5 blending suggested; guidance is GFPGAN to keep likeness, CodeFormer when the face is badly damaged - [Replicate GFPGAN vs CodeFormer guide](https://replicate.com/guides/upscaling-images/gfpgan-and-codeformer); [ComfyUI Face Restore node page](https://comfy.icu/node/JN_FaceRestoreWithModel)
- The CodeFormer++ authors describe original CodeFormer as having a suboptimal balance between identity preservation and generative detail - [CodeFormer++ arXiv 2510.04410](https://arxiv.org/html/2510.04410v1)

**Sampling-side levers**
- Best-of-N selection with an automatic judge improves outcomes without retraining (measured on SANA 1.5: GenEval 0.81 to 0.96 at N=2048), whereas adding denoising steps does not fix errors beyond about 20 steps - [SANA 1.5 arXiv 2501.18427](https://arxiv.org/html/2501.18427v4)

### Inferences
Applicability to a flow-matching DiT with no inpainting head (all extrapolation from the sources above plus the standard rectified-flow forward process x_t = (1 - t) x_0 + t * noise):

1. **Face/hand detailer via whole-crop SDEdit + pixel-space paste (recommended first).**
   - Pipeline: generate at 512; detect faces (and optionally hands/persons); for each box take a square crop of about 2-3x the box; upscale the crop to 512 (bicubic or a small SR model); encode with DC-AE; set x_t = (1 - s) z + s * noise at strength s; integrate the flow ODE from t = s to 0 with a crop prompt (for example "close-up portrait of {subject phrase from the original prompt}"); decode; downscale to the original crop size; alpha-blend into the original image with a feathered elliptical mask.
   - No inpainting head is needed because the whole crop is regenerated and the mask is applied only at paste time in pixel space. Latent-space masking (RePaint/Differential Diffusion) is a poor fit here anyway: with f32 each latent token is a 32 px block, so latent masks are extremely coarse.
   - The pasted face is a 4-8x downscaled close-up, so its detail is limited by the hobby model's close-up quality (reported good), not by the AE at small scale. The final image is never re-encoded.
   - Strength guidance from SD practice: 0.3-0.5 when the face is roughly right; 0.6-0.8 (or two cycles, 0.7 then 0.35) when the face is a blank mask, since there is no structure worth preserving. The strength scale is not identical between DDPM-style samplers and a shifted flow schedule, so calibrate s by eye on a 20-image grid; with a shifted schedule, pick the start step by index (for example start at step 8 of 20) rather than by raw t.
   - Known failure modes to plan for: (a) detectors miss faces that have collapsed into masks, so fall back to a person detector and take the top 15-20% of the person box, or a pose estimator's head keypoints; (b) seams/lighting mismatch at the crop border, mitigated by larger crop factor, feathering, and lower strength at the border (Differential-Diffusion-style spatially varying strength is implementable in latent space only coarsely, so do it at paste time); (c) the crop prompt drifts in age/gender/ethnicity/expression or head pose from the body, mitigated by reusing subject words from the original prompt and keeping s below about 0.6 when any structure exists; (d) over-detailed "sticker" faces relative to a soft background, mitigated by slight blur or matching noise/grain after downscale; (e) hands: the model's hands are stubs even in close-up, so a hand detailer only helps if a close-up prompt of a hand generates well, which should be tested before building it.
   - Cost: zero training dollars; per image roughly one extra encode + about (s x steps) DiT evaluations + decode per face. Engineering is a few hundred lines plus a detector dependency.
2. **Hires-fix two-pass (generate at 512, upscale to 1024, SDEdit at 1024).** Requires the model to denoise competently at 1024px, which the earlier failed finetune shows it currently cannot. Becomes viable only after a successful section-4 adaptation; in that case only the low-noise end of the 1024 schedule needs to work, which is an easier training target than full 1024 generation (train only on t below about 0.5 at 1024).
3. **Tiled / MultiDiffusion refinement (upscale to 1024 or 2048, SDEdit each 512 tile with the 512 model, blend overlaps).** Works with any img2img-capable model and stays at the resolution the model knows. Each 512 tile of a 2x upscale sees a face at twice the token budget. Risks: tiles are denoised with a global prompt that does not describe the tile, causing duplicated subjects at strength above about 0.4; DC-AE's 32 px block size makes latent-space overlap blending coarse, so blend in pixel space. Less targeted than the detailer; useful for general texture, weaker for faces.
4. **GAN face restoration (GFPGAN / CodeFormer / RestoreFormer).** Fast and trivial to bolt on, but: trained on aligned real-photo faces around 512 px, so they need a detector hit and a face-like input; a blank mask gives them nothing to restore, and a 30-60 px smear is restored into a generic average face; output is photoreal-biased, so stylised/illustration outputs get mismatched faces; licences are non-commercial in whole (CodeFormer) or in part (GFPGAN components and FFHQ-trained weights). Best used as an optional light blend (0.3-0.5) after the detailer, not as the primary fix. For generated images there is no true identity to preserve, so "identity drift" matters only as consistency with prompt attributes.
5. **Super-resolution upscalers (Real-ESRGAN-class).** They sharpen what exists and cannot create a face from a mask; useful only as the upscale step inside options 1-3 or for final presentation.
6. **Best-of-N with a face/hand detector as judge.** Generate 4-8 seeds, score each by detected-face count vs expected and detector confidence, keep the best, then run the detailer on it. Multiplies generation cost by N but the model is small.
- Suggested ordering for the budget: section-2 diagnostics (about $1) -> detailer (no GPU training cost) -> if still unsatisfactory for medium faces, decoder head finetune ($10-30) and/or a 768/1024 mixed-resolution adaptation with corrected shift and PE ($30-60), keeping the detailer for distant figures.

### Gaps
- No published evaluation was found of an ADetailer-style pass on SANA or any DC-AE f32 model, nor any quantified comparison of detailer vs GFPGAN/CodeFormer on generated small faces; the recommendation rests on mechanism and on SD-ecosystem practice.
- Detector choice and licences (for example Ultralytics YOLO face models used by ADetailer, MediaPipe, insightface/RetinaFace models) were not verified in this session; some widely used detectors and recognition models carry AGPL or non-commercial terms and should be checked before release in a public Gradio Space.
- RestoreFormer licence and behaviour, and newer diffusion-based face restorers, were not researched.
- MultiDiffusion / tiled-diffusion primary sources were not fetched; the tiled description above is from general knowledge of the method.
- SDEdit strength-to-timestep mapping for shifted flow-matching schedules has no authoritative reference that I found; calibration must be empirical.
- No evidence was found on hand-specific detailers working for models whose close-up hands are also poor; whether the hobby model can draw a convincing isolated hand at 512 is untested.
