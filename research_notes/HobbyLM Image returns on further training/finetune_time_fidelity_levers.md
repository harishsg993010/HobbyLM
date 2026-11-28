# Finetune-time fidelity and efficiency levers for an existing 333M latent flow-matching DiT (DC-AE f32c32)

Reading notes for the report writer:

- Every bullet under "Cited Findings" was read from the linked page in this session unless it is tagged **(snippet only)**, meaning it came from a search-result summary and the paper itself was not opened.
- Nothing here was run or measured by me. All numbers are as reported by the paper, repo or model card.
- Fetches that failed: the `mit-han-lab/dc-ae-f32c32-sana-1.1` model card (connection reset) and the DRaFT paper PDF (too large). Claims that depended on them are listed under Gaps.
- Almost all published evidence is for from-scratch training or for models of 0.6B to 12B parameters. Applying it to a 333M model that is already trained is an extrapolation, and the Inferences sections mark it as such.

## 1. Autoencoder side: can the DC-AE decoder be finetuned or replaced cheaply without changing the latent space?

### Takeaway
I found no drop-in decoder for the dc-ae-f32c32-sana-1.x latent space that improves detail; the only alternative decoder (DC-AE-Lite) is a speed release with "similar" quality. Decoder-only finetuning with the encoder frozen is an established, latent-preserving technique (SD's ft-MSE VAE, DC-AE's own phase 3), but nobody reports face-region metrics for it and the published runs used far more compute than this budget.

### Cited Findings

Decoders available for this latent space:
- The Sana changelog says "DCAE-1.1 is released, better reconstruction quality" (2025/1/24), with repos `mit-han-lab/dc-ae-f32c32-sana-1.1` and `mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers`. It does not say what changed. — [NVlabs/Sana README](https://github.com/NVlabs/Sana)
- The same changelog lists DC-AE-Lite (2025/8/20) "for faster inference and smaller memory" at `mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers`, and separately lists `dc-ai/dc-ae-lite-f32c32-diffusers`. — [NVlabs/Sana README](https://github.com/NVlabs/Sana)
- `mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers` exists on Hugging Face (0.4B params, F32 tensors). Its card gives no reconstruction metrics and no explicit latent-space statement. — [HF repo](https://huggingface.co/mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers)
- The `dc-ai` card says DC-AE-Lite "has the same encoder of DC-AE-f32c32-SANA-1.0 while having a much smaller decoder", that "without training, it can be applied to diffusion model trained with DC-AE-f32c32-SANA-1.0", and that it "achieves 1.8x faster decoding than DC-AE with similar reconstruction quality". It has no rFID/PSNR table. — [dc-ai/dc-ae-lite-f32c32-diffusers](https://huggingface.co/dc-ai/dc-ae-lite-f32c32-diffusers)
- The two Lite repos disagree on naming: the dc-ai card names SANA-1.0 as the compatible encoder, while the mit-han-lab repo is named sana-1.1. Neither page resolves this. — [dc-ai card](https://huggingface.co/dc-ai/dc-ae-lite-f32c32-diffusers); [mit-han-lab repo](https://huggingface.co/mit-han-lab/dc-ae-lite-f32c32-sana-1.1-diffusers)
- DC-AE 1.5 is a different latent space (for example f64c128) built for faster diffusion convergence. It reports rFID falling from 1.60 to 0.26 going from c16 to c128, and DC-AE-1.5-f64c128 beating DC-AE-f32c32 on ImageNet 512 generation while being 4x faster. **(snippet only)** — [DC-AE 1.5](https://arxiv.org/html/2508.00413v1)

Baseline reconstruction quality of f32c32:
- On MJHQ-30K the SANA paper reports F32C32 at rFID 0.34, PSNR 29.29, SSIM 0.84, LPIPS 0.05, against the SDXL F8C4 VAE at 0.31 / 31.41 / 0.88 / 0.04 and an F32C64 baseline at 0.82 / 27.17 / 0.79 / 0.09. — [SANA paper](https://arxiv.org/html/2410.10629v3)
- The SANA paper says the authors "finetune our AE-F32C32 on 1024x1024 images to achieve better reconstruction results on high-resolution data". — [SANA paper](https://arxiv.org/html/2410.10629v3)
- On ImageNet 256 the DC-AE paper reports f32c32 at rFID 0.69, PSNR 23.85, SSIM 0.66, LPIPS 0.082, against SD-VAE at f32 with 2.64 / 22.13 / 0.59 / 0.117. — [DC-AE paper](https://arxiv.org/html/2410.10733v8)

Decoder-only finetuning precedents:
- DC-AE's own phase 3 tunes only the decoder's head layers with the rest frozen, using L1 + LPIPS + PatchGAN at lr 5.4e-5 with AdamW betas (0.5, 0.9). — [DC-AE paper](https://arxiv.org/html/2410.10733v8)
- Stability's sd-vae-ft checkpoints finetuned "only the decoder part" so they stay drop-in. Data was a 1:1 mix of LAION-Aesthetics and LAION-Humans, added to improve face reconstruction. ft-EMA ran 313,198 steps with L1 + LPIPS; ft-MSE ran a further 280k steps with MSE + 0.1 x LPIPS. Batch size was 192 on 16 A100s. — [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse)
- Reported gains for those checkpoints (original / ft-EMA / ft-MSE). The card gives no face-specific metric and notes ft-MSE outputs are "smoother". — [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse)

| Dataset (256px) | rFID | PSNR | SSIM |
|---|---|---|---|
| COCO 2017 val | 4.99 / 4.42 / 4.70 | 23.4 / 23.8 / 24.5 | 0.69 / 0.69 / 0.71 |
| LAION-Aesthetics 5+ | 2.61 / 1.77 / 1.88 | 26.0 / 26.7 / 27.3 | 0.81 / 0.82 / 0.83 |

- MAETok freezes the encoder "thus preserving the latent representations" and finetunes only the pixel decoder for a few extra epochs. **(snippet only)** — [MAETok](https://arxiv.org/pdf/2502.03444)
- Residual Decoder Adapter keeps the tokenizer frozen and trains a light residual decoder that adds pixel detail to the original decoder's output; it raises LlamaGen-VQ text accuracy on AnyText-Benchmark from 21.26% to 36.79%. It is a regression decoder for a VQ tokenizer, and faces are not reported. **(snippet only)** — [RDA](https://arxiv.org/pdf/2606.01911)

### Inferences
- A decoder-only finetune is compatible with the existing DiT by construction, because the latents the DiT was trained on do not change. It can be trained from cached (latent, image) pairs, so the encoder never runs during training.
- The user's measurement (faces under about 55px are destroyed in the round trip) is an information limit as much as a decoder weakness: a 55px face covers under 2x2 latent positions at f32. A finetuned decoder with LPIPS/GAN losses can make such faces look plausible, but it cannot recover the original identity. For generation, plausibility is what matters, so this is still worth testing, but reconstruction PSNR on faces will understate or overstate the visible effect. Judge it with face-crop comparisons.
- The published gains are modest (sd-vae-ft: rFID 2.61 to 1.77 on LAION-Aesthetics, PSNR +0.7 to +1.3 dB) and cost hundreds of thousands of steps on 16 A100s. A few-hour run on one GPU is untested territory. Following DC-AE phase 3 (head layers only, GAN on) is the cheapest variant and the one closest to how the checkpoint was made.
- Check first whether the checkpoint in use is already the 1.1 weights. The Sana configs load `mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers`, the same repo the user names, so there is probably no free upgrade left on this axis.
- DC-AE-Lite is a cost lever for inference only. It does not address small faces.
- DC-AE 1.5, DC-Gen "better F32/F64 VAEs", REPA-E-tuned VAEs and diffusion decoders trained jointly with their encoder all change the latent space and would require retraining the DiT, so they are out of scope.

### Gaps
- The `dc-ae-f32c32-sana-1.1` model card could not be fetched, so what changed between 1.0 and 1.1 (decoder-only or whole AE, and whether 1.0 latents remain valid) is unconfirmed.
- No source reports face-region metrics for DC-AE f32c32 or for any decoder finetune of it. I found no community-finetuned decoder for this latent space on Hugging Face, but the search was not exhaustive.
- I did not find numbers for a post-hoc diffusion or flow decoder (consistency decoder, DiTo, epsilon-VAE, "Diffusion autoencoders are scalable image tokenizers") trained on a frozen f32c32 latent. Those papers were not opened; from the search results none targets this latent space.
- LiteVAE and DC-AE-Gen were not researched.
- What the `dc-ai-projects/DC-Gen` "better F32/F64 VAEs" entry contains, and whether any of it is latent-compatible with sana-1.1, was not checked.

## 2. Going to 1024px with this autoencoder: published recipes, and is it worth it for a 333M model?

### Takeaway
Published recipes use a much larger timestep shift than the user's 1.5 (SANA configs: 3.0 at 512 and 4.0 at 1024; SD3: 3.0 at 1024), which fits the failed unshifted 1024px run. SANA's own 0.6B model shows no benchmark gain from 512 to 1024 (FID 5.67 vs 5.81, GenEval 0.64 vs 0.64) at a quarter of the throughput, so the case for 1024 rests on small faces getting more pixels, not on measured quality.

### Cited Findings

Timestep shift and sampling:
- SANA's 600M training configs set `flow_shift: 3.0` at 512 and `flow_shift: 4.0` at 1024, both with `weighting_scheme: logit_normal`, `logit_mean: 0.0`, `logit_std: 1.0`. — [512 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/512ms/Sana_600M_img512.yaml); [1024 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/1024ms/Sana_600M_img1024.yaml)
- SD3's resolution shift is t_m = a*t_n / (1 + (a - 1)*t_n) with a = sqrt(m/n). At 1024 the authors use a = 3.0 for both training and sampling, chosen by a human preference study in which raters strongly preferred shifts above 1.5, with small differences among higher values. — [SD3 paper](https://arxiv.org/html/2403.03206)
- SD3's most consistently strong timestep density was logit-normal(0.0, 1.0). — [SD3 paper](https://arxiv.org/html/2403.03206)
- FLUX-style code interpolates the shift linearly in token count between 256 and 4096 tokens. This is from community scheduler code, not a paper. **(snippet only)** — [scheduler code](https://huggingface.co/spaces/ford442/LTX-Video/blob/main/xora/schedulers/rf.py)

Optimizer and learning rate:
- SANA configs at both resolutions use CAME at lr 1e-4, constant schedule, 2000 warmup steps, gradient clip 0.1, fp16 with fp32 attention, class dropout 0.1, multi-scale aspect-ratio buckets (`ASPECT_RATIO_1024`). Batch size per GPU is 128 at 512 and 64 at 1024. — [512 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/512ms/Sana_600M_img512.yaml); [1024 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/1024ms/Sana_600M_img1024.yaml)
- SANA-Sprint finetunes its SANA teacher at lr 2e-5 for 5,000 iterations at global batch 1,024. — [SANA-Sprint](https://arxiv.org/html/2503.09641v4)
- PixArt-Sigma's supplement lists lr 2e-5 for a 2K finetune. **(snippet only; the table columns were not verified)** — [PixArt-Sigma supplement](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04633-supp.pdf)

Resolution staging and positional embeddings:
- SANA pretrains at 512 and then finetunes to 1024, 2K and 4K, skipping 256. The paper gives no steps or lr per stage. — [SANA paper](https://arxiv.org/html/2410.10629v3)
- SANA's base model uses no positional embedding (`use_pe: false`); position comes from the 3x3 depthwise conv in Mix-FFN. PE is reintroduced for the 2K finetune, converging "within just 10K iterations", and 4K uses PixArt-Sigma's PE interpolation. — [SANA paper](https://arxiv.org/html/2410.10629v3); [1024 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/1024ms/Sana_600M_img1024.yaml)
- SD3 pretrains at 256 and finetunes at higher resolution with aspect-ratio buckets (one HxW per batch). It does not interpolate position embeddings: it builds an extended grid scaled by 256/S and center-crops it. — [SD3 paper](https://arxiv.org/html/2403.03206)
- SD3 reports that bf16 mixed-precision training diverged at high resolution. Adding RMSNorm on Q and K fixed it, and the authors say it also works when added to a pretrained model, while cautioning that it is not a universal recipe. — [SD3 paper](https://arxiv.org/html/2403.03206)
- PixArt-Sigma's weak-to-strong path (better VAE, then higher resolution, then KV token compression) reached a 1K model with 9% of PixArt-alpha's GPU days. KV compression cut the 1024 finetune from 50 to 20 V100 GPU days and reduces high-res train and inference time by about 34%. **(snippet only)** — [PixArt-Sigma](https://arxiv.org/html/2403.04692v2)
- NoiseShift reports that models finetuned at high resolution often lose low-resolution quality. **(snippet only)** — [NoiseShift](https://arxiv.org/abs/2510.02307)

Is 1024 worth it:
- SANA-0.6B, 512 vs 1024: FID 5.67 vs 5.81, CLIP 27.92 vs 28.36, GenEval 0.64 vs 0.64, DPG 84.3 vs 83.6, throughput 6.7 vs 1.7 samples/s. — [SANA paper](https://arxiv.org/html/2410.10629v3)
- SD3's DPO-finetuned model scores GenEval 0.74 at 1024 against 0.71 at 512. — [SD3 paper](https://arxiv.org/html/2403.03206)

### Inferences
- The failed 1024 run (no shift, lr 1e-4) broke two things the references do: every published 1024 recipe uses shift 3 to 4, and the finetunes that start from a converged model use 2e-5 (SANA-Sprint teacher, PixArt-Sigma). SANA's 1e-4 is with CAME and a 0.1 gradient clip, which is not comparable to AdamW at 1e-4.
- The user's working shift of 1.5 at 768/512 is low relative to these references. With a 32-channel f32 latent, SANA uses 3.0 already at 512. A shift of 3 to 4 at 1024 is the reference point. Sampler-side shift was already swept without gain, but the training-time shift was not, and the two should match.
- A mixed 1024/768/512 bucket schedule, as already used for 768/512, also addresses the NoiseShift observation that single-resolution high-res finetunes degrade low-res output.
- On benchmarks, 1024 buys nothing for a 0.6B model, and a 333M model has less capacity to spend. The specific argument for 1024 here is geometric: a face 7% of the image width is 54px at 768 (below the measured 55px round-trip floor) and 72px at 1024 (above it). If small faces are the main complaint, 1024 attacks the cause, where a decoder finetune can only disguise it.
- Cost: 1024 tokens against 576 at 768 is 1.78x per step for a standard-attention DiT, and SANA's own throughput drops 4x from 512 to 1024. A mixed schedule with a minority of 1024 batches caps the cost.

### Gaps
- No source gives step counts for a 512-to-1024 finetune of a sub-1B model. SANA and SD3 omit them.
- SANA 1.5's high-res recipe and Lumina-Image 2.0's were not retrieved.
- Whether the user's DiT uses learned, sinusoidal or rotary position embeddings determines which PE recipe applies; that is a codebase question I did not check.
- No published comparison of 768 against 1024 at fixed compute exists for a model this small.

## 3. Loss and objective tweaks usable during finetuning

### Takeaway
The latent perceptual loss (LPL) is the only objective change I found with direct evidence in the finetuning regime and under flow matching (ImageNet-512 FID 4.54 to 3.61), at about 42% lower throughput. REPA-style alignment looks wrong for an already-trained model: its gradient turns against the denoising gradient late in training, and switching it off beats leaving it on.

### Cited Findings

Latent perceptual loss (Berrada et al., ICLR 2025):
- Method: decode both the clean latent and the model's predicted clean latent through the frozen AE decoder, take intermediate decoder features from several layers, standardize per channel, mask outlier activations, and add a squared-L2 feature loss weighted by depth. Best weight is about 3.0, roughly a fifth of the total loss. It is applied only at low-noise timesteps. Using only the RGB output without internal features degraded results. — [LPL paper](https://arxiv.org/html/2411.04873v2)
- Gains (FID without / with): ImageNet 256 2.98 / 2.72; ImageNet 512 4.88 / 3.79; CC12M 256 7.81 / 6.22; CC12M 512 8.79 / 7.27; S320M 512 8.81 / 8.30. The paper's text and table disagree on the ImageNet-512 delta (0.91 vs 1.09). — [LPL paper](https://arxiv.org/html/2411.04873v2)
- It works with flow matching: ImageNet 512 FID 4.54 to 3.61. — [LPL paper](https://arxiv.org/html/2411.04873v2)
- It was applied as a second phase to pretrained models (600k iterations without LPL, then 200k at 256 or 120k at 512 with it). Adding it after 0, 50k or 400k baseline iterations all helped, with larger gains for longer-trained models, and a finetune with LPL beat the baseline within about 20k iterations on ImageNet 256. — [LPL paper](https://arxiv.org/html/2411.04873v2)
- Cost: throughput falls from 16.6 to 9.6 images/s, memory per GPU rises from 42.5% to 74.3%. At equal wall-clock the LPL model still wins (FID 3.84 vs 4.62). Tested autoencoders were an asymmetric f8-style AE and the SDXL VAE, not DC-AE. — [LPL paper](https://arxiv.org/html/2411.04873v2)

REPA on an already-trained model:
- HASTE reports that REPA accelerates early training but plateaus or degrades later. Removing the alignment loss at 400K iterations improves FID over always-on, while removing it at 100K hurts. — [HASTE](https://arxiv.org/html/2505.16792v1)
- Termination sweep on SiT-XL/2 (FID at 500K): no termination 8.1, stop at 250K 5.3, stop at 400K 7.4. Recommended stop is 100K for SiT-B/2 and 250K for SiT-L and XL. — [HASTE](https://arxiv.org/html/2505.16792v1)
- Cosine similarity between REPA and denoising gradients (block 8, low t) drifts from slightly positive at 100K-200K to negative, reaching -0.21 to -0.49 at 4M iterations. — [HASTE](https://arxiv.org/html/2505.16792v1)
- On text-to-image (MM-DiT, MS-COCO, 150K iterations, ODE with CFG) FID is 6.35 baseline, 4.95 with REPA, 4.55 with HASTE; this is from scratch. The paper has no experiment adding alignment to a pretrained model. — [HASTE](https://arxiv.org/html/2505.16792v1)
- REPA-E works by tuning the VAE jointly with the diffusion model through the REPA loss, which changes the latent space. **(snippet only)** — [REPA-E](https://arxiv.org/html/2504.10483v3)

Other objectives:
- Contrastive Flow Matching reports up to 8.9 FID-50K points on ImageNet, about 5 on CC3M text-to-image, and SiT-XL/2 going from 20.01 to 16.32, all against from-scratch baselines. No finetuning result was found. **(snippet only)** — [Contrastive Flow Matching](https://arxiv.org/pdf/2506.05350)
- VeCoR, a related contrastive velocity regularizer, reports 22% and 35% relative FID reductions on SiT-XL/2 and REPA-SiT-XL/2. **(snippet only)** — [VeCoR](https://arxiv.org/pdf/2511.18942)
- Model guidance ("Diffusion Models without Classifier-free Guidance") trains the model to predict a guided target and reports ImageNet FID 1.34; the search result did not say whether it was applied by finetuning. **(snippet only)** — [Model guidance](https://arxiv.org/html/2502.12154v1)

### Inferences
- LPL fits this case unusually well: it is a finetune-phase method, it targets high-frequency detail at low-noise timesteps, and it uses the frozen decoder the user already has. The risks are specific to DC-AE: the decoder is large (so the throughput hit may exceed 42% at 768px), and the paper's outlier-masking step exists because some open-source decoders have pathological activations, which would need checking on DC-AE. Cost can be bounded by computing LPL only on the low-noise fraction of each batch.
- Because LPL already backpropagates through the decoder, a face-crop-weighted variant (upweight decoder features inside detected face boxes) is a small extension. It is untested in any source.
- Do not add REPA to the trained model. HASTE's evidence is from-scratch ImageNet, but the mechanism (alignment gradients opposing denoising gradients once the model is past the early phase) points the same way for a converged model. This is an inference; no paper tests it directly.
- Contrastive flow matching is nearly free to implement (one extra loss term against a shuffled-batch target) but has no finetuning evidence, so it is a cheap gamble, not a planned win.
- If an HASTE-style change is wanted anyway, the paper's finding supports a short, early-terminated alignment phase at most.

### Gaps
- Not researched in this session, so no claim is made: min-SNR or other loss weighting for flow matching, Immiscible Diffusion, E-LatentLPIPS, masked or region-weighted losses, pixel-space losses on face crops, and post-hoc EMA / EMA length for short finetunes.
- Whether model guidance or guidance-free training has been shown as a finetune of a pretrained text-to-image model was not confirmed.
- LPL has not been reported on DC-AE or any f32 autoencoder, nor on a text-to-image model below about 1B parameters as far as I found.

## 4. Few-step distillation as a cost or quality lever

### Takeaway
Distillation does not reliably improve fidelity over the teacher: SANA-Sprint's FID is worse than its teacher's (6.48 at 4 steps vs 5.81), and DMD2's SDXL student roughly ties its teacher on COCO FID while beating it on image quality in a human study on only 24% of samples. The published training costs (32 to 64 A100s) are far outside a $150 budget, although nobody reports the cost for a 333M model.

### Cited Findings
- SANA-Sprint 0.6B vs teacher SANA 0.6B at 20 steps (MJHQ-30K FID / CLIP / GenEval): teacher 5.81 / 28.36 / 0.64; 4 steps 6.48 / 28.45 / 0.76; 2 steps 6.54 / 28.40 / 0.76; 1 step 7.04 / 28.04 / 0.72. The abstract's 7.59 one-step FID matches neither table row. — [SANA-Sprint](https://arxiv.org/html/2503.09641v4)
- SANA-Sprint training: 32 A100s; teacher finetune (dense time embedding, QK norm) 5,000 iterations at lr 2e-5, batch 1,024; distillation 20,000 iterations at lr 2e-6, batch 512. Wall-clock is not stated. — [SANA-Sprint](https://arxiv.org/html/2503.09641v4)
- SANA-Sprint loss is sCM + 0.5 x LADD. Ablation (FID / CLIP): sCM only 8.93 / 27.51, LADD only 12.20 / 27.00, both 8.11 / 28.02. No human preference numbers are reported. — [SANA-Sprint](https://arxiv.org/html/2503.09641v4)
- DMD2 training: SDXL on 64 A100s for about 60 hours (20K iterations for 4-step, 25K for 1-step, batch 128, lr 5e-7); SD1.5 on 64 A100s for about 26 hours at batch 2048. — [DMD2](https://arxiv.org/html/2405.14867v2)
- DMD2 SDXL on COCO 2014 (FID / patch FID / CLIP): 4-step 19.32 / 20.86 / 0.332; 1-step 19.01 / 26.98 / 0.336; teacher at cfg 6 19.36 / 21.38 / 0.332. — [DMD2](https://arxiv.org/html/2405.14867v2)
- In DMD2's human study (128 PartiPrompts, five raters), the 4-step SDXL student beats the teacher on image quality for 24% of samples with comparable prompt alignment. Full percentages are only in a figure. — [DMD2](https://arxiv.org/html/2405.14867v2)
- DMD2 attributes exceeding the teacher to the GAN loss on real images. Removing it raises SDXL FID from 19.32 to 26.90 and yields oversaturated, oversmoothed images. Stated limitations include reduced diversity (LPIPS diversity 0.61 vs 0.64) and a fixed guidance scale. — [DMD2](https://arxiv.org/html/2405.14867v2)

### Inferences
- The GenEval jump in SANA-Sprint (0.64 to 0.76) should not be read as distillation improving the model. The teacher was finetuned first, and the page summary also mentions a teacher pruned from SANA-1.5 4.8B, so the listed "SANA 0.6B" row may not be the actual teacher. Treat the comparison as not like-for-like.
- Where students match or beat teachers, the gain comes from an adversarial term trained on real images. That is a GAN finetune in effect, with the usual diversity loss, and it is the same ingredient as the decoder finetune in section 1 at a much higher cost.
- For this project distillation is a serving-cost lever, not a fidelity lever. Its only budget relevance would be cheaper evaluation sampling, which does not justify the spend.
- Scaling SANA-Sprint's sample count (about 10M distillation samples plus 5M for the teacher) to a 333M model on one GPU is plausible in principle, but it would consume most of the budget for a result that the evidence says is slightly worse in FID.

### Gaps
- No source reports distillation cost or quality for a model near 333M parameters.
- LADD / SD3-Turbo, MeanFlow, shortcut models and consistency-model finetunes were not retrieved, so their teacher-vs-student numbers are missing.
- SANA-Sprint reports no human preference data, and DMD2's exact preference percentages were not extractable from the text.

## 5. Reward and preference finetuning for fidelity

### Takeaway
Reward finetuning is the lever with the largest reported human-rated gain per GPU-hour: SRPO lifts FLUX's "excellent" realism rate from 8.2% to 38.9% in 5.3 GPU-hours. All of that evidence is on a 12B model, the same table shows older reward methods lowering human-rated realism, and every reward model has a documented color or smoothness bias.

### Cited Findings
- SRPO compute: about 10 minutes on 32 H20 GPUs, listed as 5.3 GPU-hours. Others on FLUX: Direct-Align 16, ReFL 16, DRaFT-LV 24, DanceGRPO 480 GPU-hours. Batch size, lr and step count are not stated. — [SRPO](https://arxiv.org/html/2509.06942v3)
- SRPO results on FLUX.1-dev (HPDv2 prompts; "Real" and "Aesth" are human "excellent" rates). The HPS column is HPSv2.1. — [SRPO](https://arxiv.org/html/2509.06942v3)

| Method | Aesthetic | PickScore | ImageReward | HPSv2.1 | GenEval | Real % | Aesth % |
|---|---|---|---|---|---|---|---|
| FLUX | 5.867 | 22.671 | 1.115 | 0.289 | 0.678 | 8.2 | 9.8 |
| ReFL | 5.903 | 22.975 | 1.195 | 0.298 | 0.656 | 5.5 | 6.6 |
| DRaFT-LV | 5.729 | 22.932 | 1.178 | 0.296 | 0.636 | 8.3 | 9.7 |
| DanceGRPO | 6.022 | 22.803 | 1.218 | 0.297 | 0.585 | 5.3 | 8.5 |
| Direct-Align | 6.032 | 23.030 | 1.223 | 0.294 | 0.668 | 5.9 | 8.7 |
| SRPO | 6.194 | 23.040 | 1.118 | 0.289 | 0.665 | 38.9 | 40.5 |

- SRPO's reward is relative: score the same image under a positive prefix (for example "Realistic photo") and a negative one ("CG Render") and optimize the difference, using HPSv2.1 as the main reward; PickScore, CLIP ViT-H/14 and ImageReward were also tested. — [SRPO](https://arxiv.org/html/2509.06942v3)
- Failure modes stated by SRPO: optimizing only late timesteps causes reward hacking; HPSv2 favors reddish tones, PickScore favors purple, ImageReward favors overexposure; reward models prefer smooth, low-detail images; DanceGRPO adds glossiness and edge highlights. — [SRPO](https://arxiv.org/html/2509.06942v3)
- The SRPO repo notes that direct propagation needs significant GPU memory and that VAE gradient checkpointing before the reward reduces it greatly. **(snippet only)** — [SRPO repo mirror](https://github.com/spooknik/SRPO)
- HPSv3 uses a Qwen2-VL-7B backbone trained on HPDv3 (1.08M text-image pairs, 1.17M pairwise comparisons). Its reward-finetuning evidence is qualitative only (DanceGRPO, policy-gradient use), with a claim of less reward hacking than HPSv2. — [HPSv3](https://arxiv.org/html/2508.03789v2)
- Diffusion-DPO: the official SD1.5 launcher runs 2000 steps and its comment says about 24 hours per 2000 steps; the paper used effective batch 2048 on Pick-a-Pic (851K pairs). A later paper says full SDXL DPO takes thousands of GPU-hours, and others report matching the released checkpoints in 12 (SDXL) and 3.5 (SD1.5) GPU-hours with different methods. **(snippet only)** — [Diffusion-DPO repo](https://github.com/SalesforceAIResearch/DiffusionDPO); [filtering paper](https://arxiv.org/html/2410.10166v1)
- SD3 was aligned with DPO after its 1024 finetune. — [SD3 paper](https://arxiv.org/html/2403.03206)
- Small-model evidence: a 2026 paper reports ReFL on SD1.5 with HPSv2 reward at 31.08 on DrawBench, and DRaFT-LV is described as about 2x more efficient than ReFL. **(snippet only)** — [Reward sharpness-aware finetuning](https://arxiv.org/pdf/2603.21175)
- ReFL applied to face restoration is reported to produce more detailed faces where base models give smooth ones; this is restoration, not generation. **(snippet only)** — [DiffusionReward](https://arxiv.org/pdf/2505.17910)

### Inferences
- The SRPO table is a warning as much as an endorsement. ReFL, DanceGRPO and Direct-Align all raise the automatic scores while lowering human-rated realism below the FLUX baseline. Automatic preference scores cannot be the acceptance test for this lever; side-by-side inspection is required.
- Cost should scale down steeply for a 333M model: the 5.3 to 24 GPU-hour figures are for a 12B transformer on H20s, which are slower than an H100. A few H100-hours is a reasonable expectation, but nobody reports it.
- Reward finetuning needs gradients through the DC-AE decoder at image resolution. That decoder is the memory bottleneck, so gradient checkpointing and 512px reward rendering are the practical settings. HPSv2.1 and PickScore are CLIP-H-sized and cheap to backpropagate; HPSv3's 7B VLM is not practical as a differentiable reward on this budget.
- None of these rewards measures hands or small faces specifically. A reward model can improve overall "realism" texture and still leave 40px faces broken, because the decoder floor in section 1 is unchanged.
- A small model has less slack to absorb a reward objective without losing prompt alignment (GenEval drops in every row of the table, and by 0.09 for DanceGRPO). Training a LoRA and keeping the base weights makes the change reversible and tunable in strength.

### Gaps
- The DRaFT paper could not be fetched, so its model size, LoRA rank, step counts and failure-mode description are not cited here.
- SRPO does not state lr, batch size or steps, and does not say how gradients pass through the VAE.
- No source applies any reward method to a sub-1B flow-matching model or to a DC-AE latent model, and none reports face or hand metrics.
- Diffusion-KTO, flow-GRPO and ImageReward's own ReFL numbers were not retrieved. Diffusion-DPO's own PickScore/HPS tables were not read.

## 6. Training throughput tricks that stretch a fixed budget

### Takeaway
The documented wins are architectural or precision changes made at finetune time: QK-norm to make bf16 stable at high resolution, and token reduction (PixArt-Sigma KV compression, about 34% time saved; MicroDiT 75% masking followed by a short unmasked finetune). I found no published numbers for DC-AE encode throughput or for compile and optimizer settings on H100/B200, so those need to be measured locally.

### Cited Findings
- SD3: mixed-precision training diverged at high resolution; full precision cost about 2x. RMSNorm on Q and K restored bf16 training and can be added to a pretrained model. — [SD3 paper](https://arxiv.org/html/2403.03206)
- SANA trains in fp16 with fp32 attention, gradient checkpointing on, and gradient clip 0.1. — [1024 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/1024ms/Sana_600M_img1024.yaml)
- SANA-Sprint adds QK normalization and a dense time embedding to its pretrained teacher in a 5,000-iteration finetune at lr 2e-5. — [SANA-Sprint](https://arxiv.org/html/2503.09641v4)
- PixArt-Sigma KV token compression (stride-2 group conv on keys and values, with an initialization that lets a pretrained uncompressed model adapt) cuts 1024 finetune cost from 50 to 20 V100 GPU days and saves about 34% of high-res train and inference time. **(snippet only)** — [PixArt-Sigma](https://arxiv.org/html/2403.04692v2)
- MicroDiT masks 75% of patches after a patch-mixer, then finetunes unmasked: 250K masked + 30K unmasked steps at 256, then 50K masked + 5K unmasked at 512. Total cost was $1,890 (2.6 days on 8 H100s, costed at $30/hour) for a 1.16B model reaching 12.7 zero-shot COCO FID. **(snippet only)** — [MicroDiT supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Sehwag_Stretching_Each_Dollar_CVPR_2025_supplemental.pdf); [MicroDiT paper](https://ar5iv.labs.arxiv.org/html/2407.15811)
- TREAD routes tokens past intermediate layers during training only, with no extra parameters or losses and no inference change, and claims large from-scratch convergence speedups (14x at 400K iterations vs DiT). **(snippet only)** — [TREAD](https://arxiv.org/html/2501.04765v2)
- A later comparison paper reports MicroDiT underperforming its own sparse-dense method despite extra overhead. **(snippet only)** — [SPRINT](https://arxiv.org/pdf/2510.21986)
- DC-AE-Lite decodes 1.8x faster than DC-AE at "similar" quality, which matters wherever decoding is in the loop. — [dc-ai/dc-ae-lite-f32c32-diffusers](https://huggingface.co/dc-ai/dc-ae-lite-f32c32-diffusers)
- Aspect-ratio bucketing with one HxW per batch is the standard mixed-resolution scheme in SD3 and SANA. — [SD3 paper](https://arxiv.org/html/2403.03206); [1024 config](https://raw.githubusercontent.com/NVlabs/Sana/main/configs/sana_config/1024ms/Sana_600M_img1024.yaml)

### Inferences
- Token masking and routing are from-scratch methods that need an architectural hook (MicroDiT's patch-mixer) or a schedule the model was trained with. Bolting them onto a converged 333M model for an 8k-step finetune risks spending the finetune re-adapting to the mask. I would not use them here.
- If bf16 has been unstable at 768 or 1024, adding QK RMSNorm is the one architectural change with direct evidence of working on a pretrained model. It needs a short adaptation phase.
- Any method that puts the decoder in the training loop (LPL, reward finetuning) is where decoder speed starts to matter. DC-AE-Lite could serve as the differentiable decoder there, if its latent compatibility with the 1.1 weights is confirmed.
- Latent caching is a one-off cost that the decoder finetune, LPL and the 1024 finetune all share, so caching 1024 latents once serves three experiments.

#### Ranking by expected gain per dollar (my synthesis, not from any single source)

Budget assumed: about $150, 20 to 25 GPU-hours on one H100/B200. Costs are my estimates, not reported figures.

| Rank | Lever | Evidence strength for this case | Est. cost | Main risk |
|---|---|---|---|---|
| 1 | Mixed-bucket finetune that adds 1024 with training shift 3 to 4, lr 2e-5 | Recipes consistent across SANA and SD3; explains the earlier failure; lifts small faces above the 55px floor | 6-10 h | No benchmark gain at 0.6B in SANA; capacity of 333M |
| 2 | LPL added to that same finetune at low-noise timesteps | Only objective with finetune-phase and flow-matching numbers (FID 4.54 to 3.61) | +40-70% step time on the steps that use it | Untested on DC-AE; decoder memory |
| 3 | Reward LoRA with a relative (SRPO-style) HPSv2.1 reward | Largest human-rated gain per GPU-hour, but only on FLUX | 2-5 h | Color and smoothness bias; GenEval loss; does not fix small faces |
| 4 | Decoder-only finetune (head layers, L1 + LPIPS + GAN) on cached latents | Technique is established; gains at this compute are unreported | 3-6 h | May only hallucinate; GAN instability |
| 5 | Contrastive flow matching term | From-scratch evidence only | About free | May do nothing |
| Skip | Late REPA, few-step distillation, token masking, DPO at scale | Evidence points against, or cost exceeds budget | n/a | n/a |

Levers 1 and 2 share one run, and 1, 2 and 4 share one latent cache, which is why they sit above the reward LoRA despite its larger headline number.

### Gaps
- No source gives DC-AE f32c32 encode throughput, or measured gains from torch.compile, channels-last, bf16 or fused AdamW on H100/B200 for a model like this. These were not found and should be benchmarked locally.
- Batch-size and lr scaling rules specific to short diffusion finetunes were not researched.
- TREAD and MicroDiT have no reported results as finetune-only additions to a pretrained model.
- The cost column in the ranking table is an estimate. The relative order of ranks 3 and 4 depends on whether the user's priority is overall realism or small faces specifically.
