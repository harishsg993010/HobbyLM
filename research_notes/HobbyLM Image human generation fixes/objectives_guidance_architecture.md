# Training objectives, architecture and guidance techniques for human anatomy in a small flow-matching DiT

Reader note. Target system: 333M flow-matching DiT, cross-attention text conditioning, DC-AE f32c32 latents, 16x16 latent grid at 512px. "Measured" below always refers to the cited paper's own model; nothing in the literature I found measures any of these techniques on a ~300M f32-latent DiT with a human-anatomy metric. Every transfer statement to the target model is therefore extrapolated unless stated otherwise. Budget arithmetic uses the brief's rate (10k steps at batch 512 = about $8, i.e. about 5.1M samples per $8).

## 1. Region-weighted / region-aware losses (HcP, MoLE, HandRefiner, HADM-guided finetune, face-weighted losses). Do they help at a 16x16 latent grid?

### Takeaway
The published human-centric finetunes all run on f8 latents (64x64 grid at 512px) and report modest, mostly preference-score or user-study gains; the best-evidenced lever inside them is simply finetuning on human-centric data plus face/hand close-ups, not the region loss itself. No source tests a region-weighted loss at an f32 / 16x16 grid, and all of these papers explicitly list multi-person scenes as an unsolved limitation.

### Cited Findings

**HcP ("Towards Effective Usage of Human-Centric Priors", CVPR 2024)**
- Measured on SD v1.5 (also shown on SDXL-base). Adds a plug-in "HcP layer" (three 1024-d MLP blocks) producing an extra human-centric key for cross-attention; original cross-attention parameters are frozen and only the HcP layer is trained — [HcP paper](https://arxiv.org/html/2403.05239v1)
- The human-centric alignment loss is a cosine distance between cross-attention maps of human-related tokens and ResNet-50 features of a key-pose image, added to the denoising loss with weight 0.1; attention map scales used are 64², 32², 16², 8² — [HcP paper](https://arxiv.org/html/2403.05239v1)
- Timestep finding: applying the loss only at early (high-noise) timesteps has little effect, while mid or late timesteps help — [HcP paper](https://arxiv.org/html/2403.05239v1)
- Data/compute: Human-Art real-human subset + LAION-Human (about 1M pairs), 10 epochs, batch 8 per GPU, 8x A100; total steps and GPU-hours not reported — [HcP paper](https://arxiv.org/html/2403.05239v1)
- Gains on Human-Art validation: FID 33.31 (SD) / 29.22 (+LoRA) / 28.71 (+HcP); CLIP-Score 31.85 / 31.91 / 32.72. Human-rated anatomy quality (1-5): acrobatics 1.6 -> 2.7, dance 2.0 -> 3.5, drama 2.0 -> 3.2, cosplay 3.5 -> 3.8, movie 3.0 -> 3.1 (plain LoRA on the same data moved these by only 0-0.2) — [HcP paper](https://arxiv.org/html/2403.05239v1)
- Stated limitation: multi-person complex scenes remain hard, with facial features and limbs less accurate ("three people doing a break dance pose" failure case); hands are not discussed — [HcP paper](https://arxiv.org/html/2403.05239v1)

**MoLE (Mixture of Low-rank Experts, NeurIPS 2024)**
- Measured on SD v1.5 (also SD v2.1, SDXL, PixArt-alpha). Three stages: (1) finetune UNet + text encoder on about 1M human-in-the-scene images (batch 64, LR 2e-6, Min-SNR weighting, 300k steps); (2) rank-256 LoRA experts trained on close-ups — face expert on about 6.4k Celeb-HQ/FFHQ images for 30k steps, hand expert on about 7k hand images for 60k steps; (3) train only soft gating layers for 50k steps. Trainable on a single A100 80G — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- Gains (HPS / ImageReward, COCO human prompts): SD v1.5 19.91 / 28.34 -> MoLE 20.27 / 33.75; SDXL 20.84 / 73.34 -> 21.36 / 98.52; PixArt-alpha HPS 21.33 -> 21.79. FID 69.82 -> 64.37 (SD v1.5) — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- Ablation: Stage 1 (plain human-data finetune) alone gives HPS 19.91 -> 20.16 and IR 28.34 -> 31.01; adding the experts without gating lowers results to 19.94 / 25.66; gating recovers to 20.27 / 33.75. A single expert trained on all close-ups reaches 20.19 vs 20.27 for two experts — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- User study: 58% preferred MoLE over HyperHuman on hand quality; 48% vs 52% against HanDiffuser — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- Stated limitations: "Our method struggles with scenarios involving multiple individuals," attributed to a dataset that is mostly single-person; only about 25% of outputs for a given prompt are high quality (vs about 10% for SDXL) — [MoLE paper](https://arxiv.org/html/2410.23332v1)

**HandRefiner (post-hoc, not a loss)**
- Measured on SD v1.5 inpainting model (frozen) + depth ControlNet finetuned for only 2,307 steps (batch 16) on synthetic hand data; hands are located with MediaPipe, mesh fitted with Mesh Graphormer, rendered to depth, and the hand region is regenerated — [HandRefiner paper](https://arxiv.org/html/2311.17957)
- Gains: HAGRID FID 77.60 -> 74.12, hand detection confidence 0.934 -> 0.944; FreiHAND hand-level FID 158.34 -> 147.52; in a 50-person user study 70 of 100 rectified images won the majority vote — [HandRefiner paper](https://arxiv.org/html/2311.17957)
- Explicitly excludes "cases with extremely small hand regions"; authors suggest super-resolution or SDXL for those — [HandRefiner paper](https://arxiv.org/html/2311.17957)

**HADM-guided finetune (artifact-tagged negative training)**
- HADM detectors (ViTDet + EVA-02 backbone, Cascade R-CNN) trained on 37,554 generated images with 84,852 labelled artifact instances (SDXL, DALLE-2/3, Midjourney); HADM-L localises artifacts in face, torso, arm, hand, leg, feet; HADM-G flags missing/extra body parts — [HADM paper](https://arxiv.org/html/2411.13842)
- Finetune recipe: SDXL LoRA rank 32, 80,000 iterations, on images with detected artifacts whose prompts are prefixed with identifiers such as "weird hand"; the identifiers are then used as negative prompts at inference — [HADM paper](https://arxiv.org/html/2411.13842)
- Gain is user-preference only (15 raters, 200 pairs): finetuned model preferred in 55.0% of pairs (29.00% significantly + 26.00% slightly), original SDXL preferred in 38.7% (21.57% + 17.13%), tie 6.3%. No numeric artifact-count reduction is given in the text — [HADM paper](https://arxiv.org/html/2411.13842)
- HADM was evaluated out-of-domain on SD 1.4, PixArt-Sigma, FLUX.1-dev and Sana; average AP50 is 43.3 (local) and 23.9 (global) — [HADM paper](https://arxiv.org/html/2411.13842)

**Face-weighted / masked losses**
- A community repository ("Improving Latent Diffusion with Perceptual Mask-Aware Loss") adds a face-crop loss term to the LDM objective and reports that, because faces occupy a small share of the image, a larger weight on the face term gave better faces; this is not a peer-reviewed result — [Masked_LDM GitHub](https://github.com/AbhinavGupta121/Masked_LDM)
- Masked reconstruction losses (noise error multiplied elementwise by a region mask) are standard in face personalisation work such as Face2Diffusion and FaceChain-FACT, but those papers target identity preservation, not small-face fidelity in a base model — [Face2Diffusion](https://arxiv.org/html/2403.05094); [FaceChain-FACT](https://arxiv.org/pdf/2410.12312)

**Autoencoder ceiling (relevant to whether any latent-space loss can help)**
- The DC-AE paper claims its f64 and f128 autoencoders still maintain "good visual quality for small text and the human face" — [DC-AE paper](https://arxiv.org/pdf/2410.10733)
- A 2026 paper's comparison table lists SANA 1.5's DC-AE (f32, 32 channels) at PSNR 25.36, below the HunyuanImage-2.1 f32 VAE at 29.46 (whole-image metric, reported via search summary; not face-specific) — [UltraDiff](https://arxiv.org/pdf/2610.21202)
- For reference, SD3 reports that raising latent channels at f8 from 4 to 8 to 16 improves reconstruction PSNR 25.12 / 26.40 / 28.62 and FID 2.41 / 1.56 / 1.06 — [SD3 paper](https://arxiv.org/html/2403.03206)
- Nitro-E (304M, same DC-AE f32) notes that SA-1B contains faces intentionally blurred/mosaicked for privacy and for that reason runs its second training stage on synthetic data only — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)

### Inferences
- Grid arithmetic (not from a source): at f32, a 64px face covers about 2x2 latent tokens and a 32px hand about 1 token, versus 8x8 and 4x4 at f8. A detector mask downsampled to 16x16 therefore upweights 1-4 tokens per face. The loss can still be reweighted (weight per token = fraction of the token covered by face/hand boxes), but the "region" is close to a per-token scalar, and all sub-token structure lives in the 32 channels. Whether weighting helps here is untested in any source found.
- HcP's attention-alignment loss transfers architecturally (the target DiT has cross-attention), but HcP relied on attention maps up to 64x64; at 16x16 the pose prior would carry only coarse limb layout. HcP's biggest gains were on whole-body pose categories (acrobatics, dance), which matches the "limbs fuse in action poses" symptom better than the small-face symptom.
- MoLE's ablation suggests that roughly two-thirds of its HPS gain comes from plain human-centric finetuning (19.91 -> 20.16 of a total 19.91 -> 20.27). MoLE Stage 1 is 300k x 64 = 19.2M samples, about 37.5k steps at batch 512, or about $30 at the brief's rate; this is the cheapest evidence-backed item in this section, but the gain was measured on SD v1.5 with preference scorers, not anatomy metrics.
- A decoded-pixel loss on face crops (decode the one-step x0 estimate through the DC-AE decoder, crop detected faces, apply LPIPS/identity loss) would put supervision where a 2x2-token latent loss cannot, but it requires backprop through the decoder and only makes sense at low-noise timesteps. No source found measures this for a base T2I model.
- A zero-cost diagnostic precedes all of this: encode and decode real photos containing mid-distance faces and hands through the DC-AE at 512px. If reconstructions already show mask-like faces, no DiT-side loss can fix it at 512px and the lever is resolution (more tokens per face) or post-hoc refinement. If reconstructions are fine, the DiT is the bottleneck.
- The Nitro-E note about SA-1B is a data check worth making: if the training set contains SA-1B (or any face-blurred source), blank mid-distance faces are the expected learned behaviour, and no objective change will fix it without removing or down-weighting that data.
- HADM is usable in two ways within budget: as an automatic anatomy metric (artifact count/score per image) for before/after comparisons, and as a tagger for the "artifact identifier as negative prompt" finetune. Its accuracy on a small f32 model's failure style (blank faces, stub hands) is unmeasured; it was trained mostly on SDXL-style artifacts.

### Gaps
- No source found applies face/hand-weighted diffusion loss to an f32 or coarser latent, or reports whether such a loss helps small faces specifically.
- HanDiffuser was only seen as a comparison point in MoLE; its own numbers were not retrieved. From memory (unverified) it conditions on SMPL/MANO hand parameters and needs an added conditioning pathway, so it is not a cheap finetune.
- No retrieved source documents "face-aware loss" recipes used by SDXL community finetunes with before/after evidence.
- HcP does not report total training steps or GPU-hours.
- DC-AE f32c32 face-crop reconstruction quality at 512px was not found in any source; needs the local diagnostic above.

## 2. Representation alignment (REPA, REPA-E, iREPA, HASTE, VideoREPA, SoftREPA): structural gains, cost, and adding it mid-training

### Takeaway
REPA's measured benefit is convergence speed and FID in from-scratch ImageNet training; no source measures anatomy, and the one direct test of adding plain REPA to a pretrained model (CogVideoX in VideoREPA) found it degraded quality, while a relational variant (token-relation distillation) improved physical plausibility. If tried on a pretrained DiT, the relational form with a spatially structured target is the evidence-backed variant, not vanilla REPA.

### Cited Findings
- REPA (from scratch, ImageNet 256, SiT/DiT): SiT-B/2 FID 33.0 -> 24.4 at 400K iterations; SiT-L/2 18.8 -> 9.7; SiT-XL/2 reaches 7.9 at 400K vs 8.3 for the vanilla 7M-step model ("over 17.5x" speedup); DiT-XL/2 19.5 -> 12.3 at 400K — [REPA paper](https://arxiv.org/html/2410.06940)
- REPA design ablations: DINOv2-B/L/g give FID 9.7/10.0/9.8 (encoder size "marginal"), MAE-L is worse at 12.5; aligning at layer 8 (10.0) beats layer 12 (11.2) and 16 (12.1); loss weight saturates after 0.5 — [REPA paper](https://arxiv.org/html/2410.06940)
- REPA reports that the speedup grows with model size; the small SiT-B/2 still improves — [REPA paper](https://arxiv.org/html/2410.06940)
- HASTE: REPA "dramatically accelerates the early epochs but plateaus or even degrades performance later"; fix is to distil both attention maps and features early, then switch alignment off at a fixed iteration. Reaches vanilla SiT-XL/2 FID in 50 epochs — [HASTE paper](https://arxiv.org/html/2505.16792v1)
- iREPA: across 27 vision encoders, the spatial structure of the target representation, not its linear-probe accuracy, predicts generation quality; replacing REPA's MLP projector with a conv layer and adding spatial normalisation to the target improves convergence across encoders and model sizes, including REPA-E, MeanFlow and JiT variants — [iREPA paper](https://arxiv.org/html/2512.10794v1)
- Nitro-E (304M, DC-AE f32, the closest published analogue to the target model) uses REPA with DINOv2 only in Stage 1 (100k iterations, batch 2048) and drops it in Stage 2 (50k iterations, synthetic data, EMA) — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)
- VideoREPA: finetuning pretrained CogVideoX with standard REPA caused significant degradation in semantic quality and coherence; replacing hard feature alignment with a Token Relation Distillation loss (matching pairwise token similarities to a video SSL model) raised the VideoPhy Physical Commonsense score to 40.1, a 24.1% improvement over the CogVideoX baseline. The authors describe it as the first representation-alignment method designed for finetuning to inject knowledge rather than accelerate training — [VideoREPA paper](https://arxiv.org/html/2505.23656v1)
- SoftREPA is a finetuning method for pretrained T2I (SD3) that adds under 1M learnable soft-text-token parameters and reports GenEval gains over RankDPO; it targets text-image alignment, not structure — [SoftREPA paper](https://arxiv.org/html/2503.08250)
- Community trainer SimpleTuner ships an experimental image-REPA option for FLUX/SD3 finetuning (default DINOv2 ViT-g/14, alignment at block 8); this is third-party guidance with no measured structure result — [SimpleTuner REPA doc](https://github.com/bghira/SimpleTuner/blob/main/documentation/experimental/IMAGE_REPA.md)
- A later follow-up (sREPA) argues iREPA still aligns pointwise features and proposes distilling relational token topology from vision foundation models instead — [sREPA](https://arxiv.org/pdf/2605.16949)

### Inferences
- The evidence for "REPA improves anatomy" is absent; the evidence for "REPA mid-training on a pretrained model" is one negative result (video) plus HASTE's observation that late alignment restricts the model. Expected value of vanilla REPA as a late add-on to the 333M model is low.
- The relational variant (VideoREPA's TRD, sREPA) is the form with positive finetuning evidence. The measured benefit there is physical plausibility in video; transfer to still-image limb structure is extrapolated but mechanistically close (it regularises token-to-token affinity, which is what separates two arms or two people).
- Practical fit: DINOv2 ViT-B/14 at 224px yields a 16x16 patch grid, which matches the 16x16 latent grid one-to-one with no interpolation. Features can be pre-extracted once per training image, so the per-step cost is one projector plus a 256x256 similarity matrix per sample, i.e. near-zero overhead on the $8 per 10k-step figure. This is my arithmetic, not a sourced claim.
- A human-specific alignment target (Sapiens, pose or human-parsing encoders) follows from iREPA's finding that spatial structure of the target matters most, but no retrieved source tests it.

### Gaps
- No source found measuring REPA or variants on hands/faces/limbs or on any human-anatomy metric.
- No source found for REPA-E, VA-VAE/LightningDiT, U-REPA or SARA results relevant to anatomy; REPA-E and VA-VAE change the tokenizer and so require retraining, which is out of budget (from memory, unverified here).
- No source found using Sapiens or pose encoders as REPA targets.
- REPA's own text-to-image appendix (MMDiT on MS-COCO) numbers were not retrievable from the fetched portion.

## 3. Timestep sampling and loss weighting: structure versus detail

### Takeaway
Sources establish which timestep distributions give the best aggregate T2I metrics and that higher shift is preferred at higher resolution, but none isolates an effect on limbs or anatomy. The only anatomy-adjacent datum is HcP's ablation that a structure prior applied only at high-noise timesteps had little effect.

### Cited Findings
- SD3 ablation (global rank, lower is better): rf/lognorm(0.00, 1.00) 1.54 (best), rf/lognorm(1.00, 0.60) 2.08, rf/lognorm(0.50, 0.60) 2.71, rf/mode(1.29) 2.75, eps/linear 2.88, rf/cosmap 4.13, uniform rf 5.67 — [SD3 paper](https://arxiv.org/html/2403.03206)
- SD3 resolution shift: more pixels need more noise to destroy signal; human preference study found "a strong preference for samples with shifts greater than 1.5" with smaller differences among higher values; shift 3.0 chosen for 1024px — [SD3 paper](https://arxiv.org/html/2403.03206)
- SnapGen (379M) trains with logit-normal sampling and time shift 3, and its distillation uses timestep-aware loss scaling that applies more teacher supervision at the extreme timesteps; adding that scaling moved GenEval 0.64 -> 0.66 — [SnapGen paper](https://arxiv.org/html/2412.09619)
- MoLE's human-centric finetune used Min-SNR weighting (no ablation of it reported) — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- HcP: applying its human-structure alignment loss only at early (high-noise) timesteps had little effect; mid and late timesteps helped — [HcP paper](https://arxiv.org/html/2403.05239v1)
- FLUX.1 Kontext appendix (via search summary): a timestep shift alpha equals a logit-normal with mean log(alpha) at sigma 1, so shift 3.0 corresponds to mean about 1.10 — [FLUX.1 Kontext paper](https://arxiv.org/pdf/2506.15742)

### Inferences
- The brief's prior sweep already varied the sampling-time shift with no gain. Training-time shift is a different lever (it changes where capacity is spent), but with only 256 tokens the SD3 argument for raising shift (more pixels need more noise) points the other way: a 16x16 grid of 32-channel tokens is a low-token-count regime. No source measures this for f32c32 latents, where the high channel count per token also changes the effective SNR.
- A finetune phase biased toward mid/low noise (where face and hand detail is resolved) is cheap to test (about $8 per 10k steps) and consistent with the HcP ablation, but the claim that it helps small faces is extrapolated. Person-count and limb-topology errors are decided at high noise, so the two symptom groups (blank faces vs missing second person) plausibly want opposite emphasis.

### Gaps
- No source found that measures anatomy, hand or face metrics as a function of timestep sampling or loss weighting.
- Search surfaced a 2026 two-phase curriculum (middle-biased logit-normal then uniform) with a reported 16% FID gain over uniform, but I could not attribute it to a specific paper with confidence, so it is not cited.

## 4. Reward / preference finetuning for anatomy

### Takeaway
Reward finetuning is cheap and demonstrably moves compositional scores on a near-identical model (Nitro-E 304M: GenEval 0.66 -> 0.72 in 2k GRPO iterations), but no retrieved source shows it fixing hands or faces, and direct HPS/PickScore optimisation is documented to overfit and reduce diversity and photorealism.

### Cited Findings
- Nitro-E / E-MMDiT (304M, DC-AE f32, 512px): GRPO post-training for 2k iterations with a combined GenEval + HPSv2.1 reward moved GenEval 0.66 -> 0.72 and DPG 81.60 -> 82.04, while ImageReward (0.97) and HPS (29.82) were unchanged at 512px; at 1024px GenEval 0.66 -> 0.71, HPS 30.16 -> 30.23 — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)
- DRaFT: DRaFT-1 slightly outperforms ReFL and is simpler; DRaFT-LV is substantially more efficient; models tuned on HPSv2 or PickScore "are overfit to the reward functions, which decreases diversity and photorealism" — [DRaFT paper](https://arxiv.org/pdf/2309.17400)
- ReFL applies the reward to one-step denoised latents, whereas DRaFT evaluates rewards on final generations by backpropagating through the sampling chain — [Reward Sharpness-Aware Fine-Tuning](https://arxiv.org/html/2603.21175)
- HPSv3 was trained with more advanced generators and real images to counter reward bias toward low-detail images (as described by a 2025 follow-up) — [Direct-Align / SRPO paper](https://arxiv.org/html/2509.06942v1)
- HADM provides localised (face, torso, arm, hand, leg, feet) and global (missing/extra parts) artifact detections with AP50 43.3 / 23.9 on average across domains including Sana and PixArt-Sigma — [HADM paper](https://arxiv.org/html/2411.13842)
- Self-Guidance's evaluation shows usable automatic human metrics: Hand-Conf (MediaPipe hand detection confidence averaged over 5,000 HandCaption-58k prompts), hand-prompt FID, and FaceScore (a face-quality reward model) — [Self-Guidance paper](https://arxiv.org/html/2412.05827v4)

### Inferences
- GRPO-style (non-differentiable, sample-and-score) finetuning can use any detector as reward, including HADM artifact counts, MediaPipe hand confidence, face-detector confidence/size, or person count from a detector. Nitro-E shows the mechanism works at 304M/f32 for a detector-based reward (GenEval is detector-based) in 2k iterations. Using it for anatomy is extrapolated: a reward can only reweight toward samples the model can already produce, so it should help "two friends -> one person" (the model sometimes produces two) more than "blank mid-distance faces" (if the model never produces a good one).
- A person-count reward via an off-the-shelf person detector is the most direct analogue of what Nitro-E measured (GenEval's counting sub-score), and is the reward-finetuning item with the best measured-to-target similarity.
- HPS-family rewards were flat for Nitro-E at 512px and are known to drift toward saturated, low-diversity outputs; they are a poor proxy for anatomy.

### Gaps
- No retrieved source reports hand/face/limb metrics before and after reward finetuning, or uses HADM, RichHF-18K heatmaps or BodyMetric as a training reward.
- RichHF-18K, BodyMetric, PickScore, ImageReward, MPS and DDPO primary sources were not fetched in this pass; nothing about them is asserted here.
- Nitro-E does not report GRPO compute cost in the fetched text beyond "2k iterations".

## 5. Negative / unconditional and perturbation guidance (PAG, SAG, SEG, SLG, Self-Guidance)

### Takeaway
Perturbation guidance has real aggregate FID gains and is trivially applicable to a cross-attention DiT's self-attention, but the only hand/face-specific measurement found (Self-Guidance on FLUX) shows near-noise-level gains, and the SD3.5 skip-layer-guidance anatomy claim rests on a model-card recommendation with no published numbers. Given the earlier null sampler sweep, these are low-cost, low-expectation checks.

### Cited Findings
- PAG: replaces the self-attention map with identity in an extra forward pass and guides away from it; SD v1.5 text-to-image FID 25.20 (no guidance) / 15.00 (CFG) / 10.08 (PAG) / 8.73 (CFG+PAG); ADM ImageNet unconditional FID 26.21 -> 16.23 (SAG: 20.08). Cost is one extra forward pass, batchable. Qualitatively adds a missing eye and removes extra legs; high scales cause smoother textures and saturation. Hands not evaluated — [PAG paper](https://arxiv.org/html/2403.17377v1)
- PAG is "highly sensitive to the selection of perturbed attention layers" (as characterised by a later paper) — [Self-Guidance paper](https://arxiv.org/html/2412.05827v4)
- DiTs lack localised blocks responsible for global semantics, distributing that function across layers, which makes layer choice harder; HeadHunter/SoftPAG selects individual attention heads and was validated on SD3 and FLUX.1 — [Where and How to Perturb](https://arxiv.org/html/2506.10978v4)
- SEG weakens the prediction by Gaussian-blurring attention weights (smoothing the attention energy) — [Where and How to Perturb](https://arxiv.org/html/2506.10978v4)
- Skip-layer guidance: copies of the SD3.5 Medium model card recommend sampling with SLG "for better structure and anatomy coherency"; the official repo contains an SLG example workflow added by community pull request (merged 29 Oct 2024) — [SD3.5 Medium HF repo](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium); [workflow discussion](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/discussions/2)
- ComfyUI's SkipLayerGuidanceSD3 node defaults: layers 7, 8, 9; scale 3.0; active from 0.01 to 0.15 of sampling; described as inspired by PAG — [ComfyUI docs](https://docs.comfy.org/built-in-nodes/SkipLayerGuidanceSD3)
- Community settings vary (for example layers 6-9 at scale 5.6 vs 7-9 at 2.8), and the hand-improvement claims trace to a marketing blog without a study — [SD3.5 reading notes](https://mad-sg.github.io/generative-ai-start-to-surrender/book/chapter11_hybrid_sota_models/sota_open_models/stable_diffusion_3_5_reading); [Apatero blog](https://www.apatero.com/blog/skip-layer-guidance-slg-sd35-complete-guide-2025)
- Self-Guidance: s_SG = s(x_t, t) + w [ s(x_t, t) - s(x_t, t + delta) ], i.e. guide away from the same model evaluated at a noisier timestep; SG-prev reuses the previous step's output at zero extra cost. FLUX.1 FID under CFG 29.74 -> 28.59 (SG) -> 25.54 (SG-prev); SD3.5 CFG 23.86 -> 20.74 (CFG+SG-prev) — [Self-Guidance paper](https://arxiv.org/html/2412.05827v4)
- Self-Guidance human-specific numbers on FLUX.1: Hand-Conf 0.9580 -> 0.9616; hand FID 67.02 -> 66.44; face FID 34.20 -> 34.06; FaceScore 4.5448 -> 4.6634. Limb claims are qualitative only — [Self-Guidance paper](https://arxiv.org/html/2412.05827v4)
- HADM's finetune creates learned "negative" concepts: artifact-tagged training captions whose tags are used as negative prompts at inference, preferred over base SDXL in 55.0% vs 38.7% of pairs — [HADM paper](https://arxiv.org/html/2411.13842)

### Inferences
- All of PAG, SEG, SLG and Self-Guidance apply to the target model without retraining: it has self-attention blocks (PAG/SEG), stackable layers (SLG) and a timestep input (SG). None needs joint-attention MMDiT structure. Applicability is architectural inference; no source tests them on a 16x16-token cross-attention DiT.
- SLG's layers 7-9 are specific to SD3.5 Medium's 24-block MMDiT; the target model needs its own layer sweep, restricted to the early part of sampling as in the ComfyUI defaults.
- These methods amplify the gap between the model and a degraded version of itself. Autoguidance and APG, already tried without gain, belong to the same family, so the prior for PAG/SLG/SG is low; the measured hand gain for SG on a 12B model is under 0.4 points of detection confidence. SG-prev is free and takes minutes to test, which is the only reason to keep it on the list.
- The HADM-style learned negative (train on the model's own failures with a tag, use the tag as the negative prompt) is the one item in this family that changes what the unconditional branch knows about anatomy errors. It needs a finetune (80k LoRA iterations on SDXL in the paper) but fits the budget at this model size; transfer is extrapolated.

### Gaps
- No controlled study found of SLG's effect on anatomy (no metric, sample size or comparison); the official SD3.5 Medium card text was only seen through mirrors.
- No head-to-head of PAG vs SEG vs SLG on hands or faces was found, and nothing on PixArt-style cross-attention DiTs specifically.
- No source retrieved on learned negative embeddings (textual-inversion style) with measured anatomy gains.

## 6. Multi-person generation: why the second person is dropped and fixes without new architecture

### Takeaway
Wrong person count is a base-model failure that persists even in 8-12B models (Flux-Dev averages 63.9% count accuracy for 1-5 people) and scales with model quality; the only intervention with large measured gains is spatial priors (pose/box), and both human-centric finetuning papers attribute multi-person failure to single-person-dominated training data.

### Cited Findings
- MultiHuman-Testbench (1,800 samples, 5,550 identities, 1-5 people per caption) text-to-image count accuracy, average over 1-5 people: SD-1.5 26.6, RealisticVision-1.5 43.5, SDXL 43.3, SD3.5 56.1, OmniGen 53.8, Flux-Dev 63.9. For 3 / 4 / 5 people: SD-1.5 25.0 / 12.8 / 7.4; SDXL 44.0 / 30.7 / 23.5; SD3.5 61.0 / 45.6 / 28.8; Flux-Dev 66.9 / 57.0 / 46.4 — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- The same paper: "most methods without regional priors struggle in generating the correct number of people", and the base model is the bottleneck for count; methods "fail often for more than three people" — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- Pose priors raise average count accuracy by +16.7 to +52.3 points (for example OmniGen 60.5 -> 77.2, RectifID 37.8 -> 90.1, MIP-Adapter 39.2 -> 81.5), at the cost of requiring a pose image — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- Regional isolation of attention alone does not fix count (OmniGen 60.5 -> 60.3); it helps identity blending instead — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- RealisticVision (a community finetune of SD-1.5 on curated photographic data) reaches 43.5 average count accuracy vs 26.6 for base SD-1.5 with the same architecture — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- MoLE attributes its multi-person failure to a training set that is mostly single-person — [MoLE paper](https://arxiv.org/html/2410.23332v1)
- HcP lists multi-person complex scenes as a remaining failure even on SDXL — [HcP paper](https://arxiv.org/html/2403.05239v1)
- Text-encoder side: "Teaching CLIP to Count to Ten" finetunes a CLIP text encoder with a counting contrastive loss on counterfactual captions and reports that conditioning Imagen on it yields more accurate object counts — [Teaching CLIP to Count](https://teaching-clip-to-count.github.io/)
- YOLO-Count adds a differentiable counting loss for count-controlled T2I generation — [YOLO-Count](https://arxiv.org/pdf/2508.00728)
- Nitro-E's GRPO finetune with a GenEval-based reward (which includes a counting category) lifted overall GenEval 0.66 -> 0.72 on a 304M f32 model in 2k iterations — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)

### Inferences
- The RealisticVision vs SD-1.5 gap (+16.9 points average count accuracy, same 860M UNet) is the cleanest evidence that data curation alone moves person count substantially without architectural change. It is a community finetune of unknown cost, so the size of the effect achievable in $20-100 is extrapolated.
- A count-balanced finetune subset (captions verified by a person detector to contain exactly two or three people, with explicit count words, oversampled) is the lowest-complexity fix consistent with the MoLE diagnosis. Detector-verified captions matter because, per the counting literature surfaced in search, prompt-specified counts in synthetic data frequently disagree with image content.
- With a 16x16 grid, two full-body people at mid distance each occupy a column only a few tokens wide; the high-noise steps decide count. A detector-count reward (section 4) and count-balanced data act on the same decision and can be combined.
- "Two friends" does not contain an explicit numeral subject for CLIP-L/T5 to bind; evaluating "two people" / "a man and a woman" variants separates a text-binding failure from a layout failure before spending compute.

### Gaps
- MultiHuman-Testbench reports no 1- or 2-person breakdown for text-to-image models, so the exact two-person failure rate of reference models is not available from the fetched text.
- No source retrieved with measured person-count gains from Attend-and-Excite, regional prompting or box-guided attention on a cross-attention DiT; these remain unverified options (from memory they apply to any cross-attention model at the cost of per-step latent optimisation).
- No source found that quantifies count accuracy as a function of the single- vs multi-person ratio in training data.

## 7. Capacity limits: what small models show about human quality

### Takeaway
Published sub-400M models (Nitro-E 304M, SnapGen 379M) report only aggregate metrics (GenEval, DPG, HPS, ImageReward) and contain no face, hand or anatomy evaluation, so there is no published evidence either way that a ~300M model renders mid-distance faces well at 512px. The techniques they credit for quality are large-teacher distillation, synthetic-data second stages, and adversarial step distillation.

### Cited Findings
- Nitro-E / E-MMDiT: 304M parameters, MMDiT-based with Llama 3.2-1B text encoder, DC-AE f32, token compression; 25M images (SA-1B 11.1M, JourneyDB 4.4M, FLUX-generated 9.5M); 512px model trained in 1.5 days on 8 AMD MI300X GPUs; GenEval 0.66, ImageReward 0.97, HPSv2.1 29.82, DPG 81.60. No discussion of human, face or hand quality and no limitations section — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)
- Nitro-E Stage 2 trains on synthetic (FLUX-generated) data only because SA-1B images contain blurred/mosaicked regions — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)
- Nitro-E few-step distillation (1M synthetic samples, 1-4 steps): HPS 29.82 -> 30.18 at 512px and 30.16 -> 31.18 at 1024px, GenEval about flat, DPG drops 81.60 -> 78.77 — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)
- SnapGen: 379M UNet on SD3's f8, 16-channel latent (a 64x64 grid at 512px, 128x128 at 1024px); GenEval 0.66, DPG 81.1, ImageReward 1.32; beats SDXL (2.6B) on alignment, aesthetics and realism in a human study — [SnapGen paper](https://arxiv.org/html/2412.09619)
- SnapGen's quality recipe: output + last-layer feature distillation from SD3.5-Large (8.1B) with timestep-aware loss scaling; ablation GenEval 0.61 (base) -> 0.62 (+output KD) -> 0.64 (+feature KD) -> 0.66 (+timestep scaling), ImageReward 1.20 -> 1.32 — [SnapGen paper](https://arxiv.org/html/2412.09619)
- SnapGen remarks that competing models' humans "often result in smoothened-out faces, leading to the loss of details", but offers no face/hand/anatomy metric of its own — [SnapGen paper](https://arxiv.org/html/2412.09619)
- Count accuracy rises with model scale and quality in MultiHuman-Testbench (SD-1.5 26.6 -> SDXL 43.3 -> SD3.5 56.1 -> Flux-Dev 63.9 average) — [MultiHuman-Testbench](https://arxiv.org/html/2506.20879v3)
- MoLE reports only about 25% of its SD-v1.5-based outputs are high quality for a fixed prompt, vs about 10% for SDXL — [MoLE paper](https://arxiv.org/html/2410.23332v1)

### Inferences
- The two small models differ on the axis that matters for small faces: SnapGen keeps an f8 latent (16x more tokens per face than f32) and reports photorealistic humans qualitatively; Nitro-E shares the target's f32 DC-AE and is silent on humans. Nothing published shows a ~300M f32 model producing good mid-distance faces at 512px, so absence of evidence is the current state, not a demonstrated impossibility.
- At fixed f32, resolution is the direct lever on tokens per face (1024px gives a 32x32 grid). The brief notes a failed 1024px polish; if that failure was a training-budget issue rather than a ceiling, it remains the most mechanistic fix for small faces, but it is outside this note's evidence.
- Both small-model papers lean on a large teacher: Nitro-E through FLUX-generated training data, SnapGen through direct velocity/feature distillation. For the target model, synthetic human data from a strong teacher (verified by face/hand/person detectors) is the form that fits a $20-100 budget, since data generation can be amortised and the finetune itself is about $8 per 10k steps.
- Direct output distillation needs a teacher in the same latent space. SANA models use a DC-AE f32c32 latent; if the target's DC-AE checkpoint is the same one, a SANA 1.6B teacher's velocity could in principle supervise the student SnapGen-style. This depends on an unverified checkpoint match and matching noise-schedule conventions; it is speculation until checked.

### Gaps
- PixArt-alpha, SANA 0.6B, MicroDiT and tiny-SD papers were not fetched; no claims about their human quality are made here. No human-anatomy benchmark covering sub-1B models was found.
- No source found reporting face/hand detection metrics (Hand-Conf, FaceScore, HADM counts) for any model below 1B parameters, other than HADM being evaluated on Sana as a detection domain.

## 8. Adversarial / distribution-matching finetunes (ADD/LADD, DMD2, SANA-Sprint) as a fidelity lever

### Takeaway
Adversarial and distribution-matching distillation raise preference scores on small models (Nitro-E distilled HPS 29.82 -> 30.18) but are evaluated as step-reduction methods, not as face/anatomy fixes; reference costs at SDXL scale are thousands of A100-hours, and no source isolates a face-fidelity gain or gives a cost at 300M scale.

### Cited Findings
- DMD2 on SDXL: 20K iterations on 64 GPUs for about 60 hours, i.e. about 3,840 A100-hours (160 A100-days), as tabulated by later papers; a competing adversarial method reports 480 GPU-hours in the same comparison — [ADM supplemental (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Lu_Adversarial_Distribution_Matching_ICCV_2025_supplemental.pdf); [DMD2 paper](https://arxiv.org/abs/2405.14867)
- Flash-DMD claims to match DMD2 at under 3% of its training cost (2.1% in its best stage) — [Flash-DMD](https://arxiv.org/pdf/2511.20549v1)
- SANA-Sprint combines continuous-time consistency distillation with LADD; reported ablation (via secondary summary): sCM alone 8.93 FID, LADD alone unstable at 12.20 FID, combined 8.11 FID; 1-step result 7.59 FID / 0.74 GenEval at 1024px. Training the 1.6B SANA-Sprint uses less GPU memory than distilling SDXL with DMD2 — [SANA-Sprint paper](https://arxiv.org/html/2503.09641v4)
- SnapGen step distillation: LADD-style diffusion-GAN with the discriminator initialised from SD3.5-Large-Turbo; GenEval 0.63 at 8 steps and 0.61 at 4 steps vs 0.66 for the multi-step model — [SnapGen paper](https://arxiv.org/html/2412.09619)
- Nitro-E distillation (following Nitro-1, 1M synthetic samples): HPS up (29.82 -> 30.18 at 512px), GenEval flat (0.66 -> 0.67), DPG down (81.60 -> 78.77) — [Nitro-E / E-MMDiT paper](https://arxiv.org/html/2510.27135)

### Inferences
- The consistent pattern across SnapGen and Nitro-E is that adversarial/few-step distillation trades prompt adherence (GenEval/DPG flat or down) for perceptual sharpness (HPS up). That is the right direction for "blank mask" faces if the blankness is regression-to-the-mean blur, but it will not add a missing second person or fix fused limbs, and no source measures the face effect directly.
- Cost scaling is extrapolated: DMD2's 3,840 A100-hours is for a 2.6B UNet at 1024px with a 128x128 latent. A 333M model on 256 tokens is one to two orders of magnitude cheaper per iteration, and Flash-DMD-style schedules claim a further ~30-50x reduction, so a GAN-loss finetune plausibly fits $50-100, but there is no measured figure at this scale. LADD alone was unstable in SANA-Sprint's ablation, so a pure latent-GAN finetune carries real failure risk on a small budget.
- A latent discriminator on 16x16 tokens sees a face as 1-4 tokens, the same resolution problem as section 1. A discriminator operating on decoded pixels (or on face crops of decoded pixels) addresses the right scale but requires decoding through DC-AE each step; this design is untested in the sources found.
- Self-distillation with a GAN loss cannot exceed what the real data shows the discriminator; if real training faces at mid distance are blurred or degraded (see the SA-1B note), the discriminator will reward blur.

### Gaps
- No source found that measures face or hand fidelity before/after ADD, LADD or DMD2 as a multi-step quality finetune (rather than step distillation).
- LADD and SANA-Sprint training compute (GPU-hours) were not found; the SANA-Sprint ablation numbers come from a secondary summary and should be checked against the paper.
- No cost data for any adversarial or DMD finetune on a model under 500M parameters.
