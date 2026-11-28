# Data sources and finetune-time methods for counting, position, verbs and multi-object prompt following (small T2I model, $30-60 finetune)

Research date: 2026-11-22. Conventions used below:
- "Verified (HF API)" means I queried `https://huggingface.co/api/datasets/<id>` or `/api/models/<id>` in this session and got a record back (licence and size bucket come from the card metadata, not from reading the licence text).
- "Not checked / not found" means the lookup failed or the id was my guess; it is NOT evidence that the dataset does not exist.
- Anything marked "recalled, unverified" comes from my prior knowledge and was not re-confirmed against a source in this session. The report writer should treat those as leads, not facts.

## 1. Which downloadable datasets specifically target counting, spatial relations and actions/interactions with accurate captions?

### Takeaway
The verified, permissively licensed additions not already in the mix are few: SPRIGHT (6M spatial recaptions), LAION-SG (scene-graph annotations), OpenGPT-4o-Image and GPT-Image-Edit-1.5M (GPT-4o-generated), plus dense-caption sets (DOCCI, DenseFusion-1M, PixelProse) that are not skill-targeted. I found no downloadable, T2I-ready dataset that specifically targets counting 4-7 or transitive verbs: the two counting datasets from the literature (GrayCount250, NaturalCount6) have no stated release, and the HOI datasets (HICO-DET, V-COCO, SWiG-HOI) could not be verified on Hugging Face in this session.

### Cited Findings

Datasets verified to exist on Hugging Face (id, licence tag, size bucket from card metadata):

| Dataset | HF id | Licence tag | Size bucket | Skill relevance |
|---|---|---|---|---|
| SPRIGHT | `SPRIGHT-T2I/spright` | `other` | 1M-10M | spatial relations (recaptions) |
| SPRIGHT COCO subset | `SPRIGHT-T2I/spright_coco` | `other` | 1M-10M (as tagged) | spatial relations |
| Echo-4o-Image (already used in part) | `Yejy53/Echo-4o-Image` | `mit` | 100K-1M | count/position/colour templates, surreal |
| ShareGPT-4o-Image (already used) | `FreedomIntelligence/ShareGPT-4o-Image` | `apache-2.0` | 10K-100K | general GPT-4o images |
| OpenGPT-4o-Image | `WINDop/OpenGPT-4o-Image` | `apache-2.0` | 10K-100K | GPT-4o images, generation + editing |
| GPT-Image-Edit-1.5M | `UCSC-VLAA/GPT-Image-Edit-1.5M` | `other` | 1M-10M | editing triples (target images usable as T2I data) |
| BLIP3o long-caption pretrain | `BLIP3o/BLIP3o-Pretrain-Long-Caption` | `apache-2.0` | not tagged | dense captions |
| DOCCI | `google/docci` | `cc-by-4.0` | 10K-100K | human-written dense captions |
| DenseFusion-1M | `BAAI/DenseFusion-1M` | `cc-by-4.0` | 1M-10M | dense captions |
| PixelProse | `tomg-group-umd/pixelprose` | `cc-by-4.0` | 10M-100M | dense captions |
| LAION-SG | `mengcy/LAION-SG` | `mit` | not tagged | scene graphs (objects, attributes, relations) |
| text-to-image-2M (already used) | `jackyhate/text-to-image-2M` | `mit` | 1M-10M | general |
| GRIT | `zzliang/GRIT` | `ms-pl` | 100M-1B | grounded captions with boxes |
| Rich Human Feedback | `Rapidata/text-2-image-Rich-Human-Feedback` | `apache-2.0` | 1M-10M | human alignment labels on generated images |

- Sources for the rows above: [SPRIGHT](https://huggingface.co/datasets/SPRIGHT-T2I/spright), [spright_coco](https://huggingface.co/datasets/SPRIGHT-T2I/spright_coco), [Echo-4o-Image](https://huggingface.co/datasets/Yejy53/Echo-4o-Image), [ShareGPT-4o-Image](https://huggingface.co/datasets/FreedomIntelligence/ShareGPT-4o-Image), [OpenGPT-4o-Image](https://huggingface.co/datasets/WINDop/OpenGPT-4o-Image), [GPT-Image-Edit-1.5M](https://huggingface.co/datasets/UCSC-VLAA/GPT-Image-Edit-1.5M), [BLIP3o-Pretrain-Long-Caption](https://huggingface.co/datasets/BLIP3o/BLIP3o-Pretrain-Long-Caption), [DOCCI](https://huggingface.co/datasets/google/docci), [DenseFusion-1M](https://huggingface.co/datasets/BAAI/DenseFusion-1M), [PixelProse](https://huggingface.co/datasets/tomg-group-umd/pixelprose), [LAION-SG](https://huggingface.co/datasets/mengcy/LAION-SG), [text-to-image-2M](https://huggingface.co/datasets/jackyhate/text-to-image-2M), [GRIT](https://huggingface.co/datasets/zzliang/GRIT), [Rich Human Feedback](https://huggingface.co/datasets/Rapidata/text-2-image-Rich-Human-Feedback)
- SPRIGHT recaptions about 6M images: CC-12M 2.3M (filtered to at least 768x768), Segment Anything 3.5M, COCO validation about 40k, LAION-Aesthetics 50k; captioner is LLaVA-1.5-13B prompted for two sentences on spatial relationships; average caption length 81.43 CLIP tokens versus 14.95 for the original captions. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Echo-4o-Image composition: 38K surreal fantasy, 73K multi-reference, 68K complex instruction-following samples (about 179K; abstract says 180K). Instruction-following prompts are template-driven and vary colour, position, count and size (example: "an orange television, a green bow, and a yellow screwdriver"). Resolution is not stated in the paper. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)
- Echo-4o authors rewrite the text of mismatched samples instead of discarding them ("There are no invalid images, only invalid text") and credit GPT-4o data with clean backgrounds and controlled long-tail attribute combinations such as counts and colours. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)
- BLIP3o-60k exists at `BLIP3o/BLIP3o-60k` (appeared in search results; the API lookup returned an empty response so licence/size were not confirmed). It is described as a GPT-4o-distilled instruction-tuning set built from prompts spanning scenes, objects and human gestures. — [BLIP3o-60k card](https://huggingface.co/datasets/BLIP3o/BLIP3o-60k); [BLIP3-o paper](https://arxiv.org/html/2505.09568v1)
- BLIP3o-NEXT has no new skill-targeted T2I successor dataset that I could identify: it lists BLIP3o-Pretrain, BLIP3o-60K, and a roughly 10M-sample editing mix (BLIP3-o, OmniGen2, ShareGPT4V, Awesome-Nano-Banana), and promises to release "pretrained and post-trained model weights, datasets" without giving HF ids. — [BLIP3o-NEXT paper](https://arxiv.org/html/2510.15857v1)
- GrayCount250 (line-art object layers composited on 512x512 canvases, counts 1-50, subsets 1K to 500K) and NaturalCount6 (counts 2-6, 24 object categories, 17,509 training images generated by an SD-XL / SD-3.5 / FLUX cascade and filtered by the CountGD counter for exact counts) are described in a 2025 paper, which does not state a release location or HF id. — [Demystifying Numerosity in Diffusion Models](https://arxiv.org/html/2510.11117v1)
- Generate Any Scene builds captions by sampling scene graphs of controllable complexity from a taxonomy of objects, attributes and relations; it is a caption/prompt generator plus scene-graph-based reward, not an image dataset. — [Generate Any Scene](https://arxiv.org/html/2412.08221v3)
- For verbs/actions, the generation-side resources found are benchmarks and methods, not training sets: VerbDiff (text-only diffusion method evaluated on HICO-DET), RoleBench/ReBind (reversed action relations), AcT2I (action depiction benchmark). SynHOI is a diffusion-generated HOI dataset but built for detection. — [VerbDiff](https://arxiv.org/html/2503.16406v1); [Role Bias / ReBind](https://arxiv.org/html/2503.10037v3); [AcT2I](https://arxiv.org/html/2509.16141v1); [MP-HOI / SynHOI](https://arxiv.org/pdf/2406.07221)
- HICO-DET has an extreme long tail: top relation categories exceed 15,000 images while some tail categories have as few as one image. — [VerbDiff](https://arxiv.org/html/2503.16406v1)

### Inferences
- The only verified, ready-made "accurate caption + targeted skill" set not yet in the mix is SPRIGHT, and its licence tag is `other` (source images are CC12M / SA-1B / LAION / COCO, so image licences are inherited); the 444-image and COCO subsets are the practical entry points.
- The Echo-4o-Image instruction-following subset (68K) is the closest thing to a count/position-targeted set and is already in use; the 73K multi-reference subset is not directly usable for T2I without treating targets as plain text-image pairs.
- LAION-SG is the only verified scene-graph resource; its value would be in converting graphs into relation-explicit captions (subject-predicate-object), which is the one route found to real-photo verb supervision with structured labels. No measured T2I finetune gain for it was retrieved in this session.
- For counting 4-7 and transitive verbs there is no off-the-shelf download; the literature builds this data synthetically (teacher generation + counter/detector verification, as NaturalCount6 did). That points to a self-built set (section 3) rather than a dataset download.

### Gaps
- Not checked / not found on HF under the ids I tried: T2I-CompBench training data, HICO-DET, V-COCO, SWiG-HOI, Visual Genome (script-based repo returned no JSON), FLUX-Reason-6M (`LucasFang/FLUX-Reason-6M` returned an empty response), GenEval++ data, CompGen, MuLAn, FineCount, Open Images relationships, Kinetics/ActivityNet frame recaptions. Ids were guesses; existence is unresolved either way.
- Licence text was not read for any dataset; `other` tags (SPRIGHT, GPT-Image-Edit-1.5M) need the card read before use. OpenAI-generated image sets carry MIT/Apache tags on HF, but whether OpenAI terms restrict training on outputs was not researched.
- Resolution of Echo-4o-Image, OpenGPT-4o-Image and LAION-SG images was not confirmed.
- No source found for a "CountGen"/"Make It Count" training dataset (the search returned nothing; I recall it as an inference-time layout method, unverified).
- No Kinetics/ActivityNet-derived T2I caption set was found.

## 2. What do papers report as the gain from each on GenEval / GenEval 2 / DPG / T2I-CompBench?

### Takeaway
Supervised data additions give modest, skill-specific gains (SPRIGHT: T2I-CompBench spatial 0.151 to 0.213 but GenEval overall only 0.50 to 0.51; counting-verified data on FLUX: 72.5% to 74.8%), whereas detector-reward RL gives by far the largest reported jumps (Flow-GRPO on SD3.5-M: GenEval 0.63 to 0.95, counting 0.50 to 0.95, position 0.24 to 0.99) at a compute cost far above $60 as published and with only partial transfer to other benchmarks. No paper found reports finetune gains on GenEval 2 specifically.

### Cited Findings

SPRIGHT (SD 2.1 base, 866M UNet class model):
- Finetuning on 444 images (chosen for having more than 18 objects each) raised T2I-CompBench spatial from 0.1507 to 0.2133; the larger 13.5k-image finetune reached only 0.1840. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- On GenEval the same <500-image model moved overall 0.50 to 0.51, position 0.07 to 0.11, counting 0.44 to 0.49, two objects 0.51 to 0.59, attribute binding 0.17 to 0.15. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Setup: lr 5e-6 AdamW, global batch 128, 15,000 UNet steps for the main model (step count for the 444-image run not stated separately), CLIP text encoder trained (frozen for the first 10k steps in the main model). — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Spatial-caption ratio ablation (T2I-CompBench spatial): 25% 0.154, 50% 0.178 (best), 75% 0.161, 100% 0.140. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- The project page reports a 22% improvement in T2I-CompBench spatial score from about 0.25% of the dataset, plus FID/CMMD improvements of about 31% and 30%. — [SPRIGHT project page](https://spright-t2i.github.io)

Counting-specific data (Demystifying Numerosity, 2025):
- LoRA rank 16, batch 64, 512px, up to 10K steps on SD-3.5-M (2.5B), SD-3.5-L (8B), FLUX.1-dev (12B). On NaturalCount6 (17.5k counter-verified images, counts 2-6), exact-count accuracy for FLUX.1-dev went from 72.47% untuned to 74.83% finetuned; adding count-aware noise priors at inference reached 85.00-86.33%. — [Demystifying Numerosity](https://arxiv.org/html/2510.11117v1)
- On GrayCount250 (counts 1-50), exact accuracy stayed below 23% for every data size from 1K to 500K; data beyond about 5K samples degraded performance; larger models gave no consistent gain. The authors conclude scaling data/model does not fix counting because layout is determined mainly by the initial noise, with the text count a weak signal. — [Demystifying Numerosity](https://arxiv.org/html/2510.11117v1)
- A separate benchmark paper (T2ICountBench) reports that common refinement approaches generally do not improve counting. — [T2ICountBench](https://arxiv.org/abs/2503.06884v2)

GPT-4o synthetic data (Echo-4o):
- Bagel finetuned on Echo-4o-Image for 24,000 steps at lr 2e-5 (all components but the VAE): GenEval overall 0.82 to 0.89, counting 0.81 to 0.83, position 0.64 to 0.86, colour attribution 0.63 to 0.77. DPG-Bench 85.07 to 86.07. GenEval++ 0.371 to 0.679. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)
- Transfer to OmniGen2 and BLIP3-o is claimed as "consistent improvements" but only in a figure; no numbers in the text. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)

Reward / RL finetuning with a detector reward:
- Flow-GRPO on SD3.5-M: GenEval overall 0.63 to 0.95; counting 0.50 to 0.95; position 0.24 to 0.99; attribute binding 0.52 to 0.86; two objects 0.78 to 0.99. — [Flow-GRPO](https://arxiv.org/html/2505.05470v5)
- Transfer of that same model to T2I-CompBench++: 2D-spatial 0.2850 to 0.5447, 3D-spatial 0.3739 to 0.4471, numeracy 0.5927 to 0.6752, colour 0.7994 to 0.8379, texture 0.7338 to 0.7236, non-spatial 0.3146 to 0.3195. — [Flow-GRPO](https://arxiv.org/html/2505.05470v5)
- Setup: 24 NVIDIA A800 GPUs, LoRA rank 32, 512px, 10 denoising steps in training (40 at eval), group size 24, KL weight 0.04. Training prompt mix Position:Counting:AttrBinding:Colours:TwoObj:Single = 7:5:3:1:1:0. Counting reward r = 1 - |N_gen - N_ref| / N_ref. GPU-hours and step counts are not in the main text. — [Flow-GRPO](https://arxiv.org/html/2505.05470v5)
- Without the KL term, quality collapses (DrawBench DeQA 4.07 to 2.77, ImageReward 0.87 to 0.44); with KL it is preserved (DeQA 4.01, ImageReward 1.03, aesthetic 5.39 to 5.25). Reward hacking still occasionally occurs. — [Flow-GRPO](https://arxiv.org/html/2505.05470v5)
- BLIP3o-NEXT-GRPO-GenEval (3B, RL on the autoregressive part only, diffusion decoder frozen, GenEval evaluator as reward, prompts taken from Flow-GRPO): GenEval 0.91 overall, counting 0.88, position 0.92. No pre-RL baseline is given. — [BLIP3o-NEXT paper](https://arxiv.org/html/2510.15857v1)
- PromptRL reports GenEval 0.97 versus 0.92 for Flow-GRPO and 0.88 for DiffusionNFT in its table, with 0.99 on position and counting when prompt expansion is used; multi-reward training dropped it to 0.93. (Search-snippet level; note its 0.92 for Flow-GRPO differs from the 0.95 in the Flow-GRPO paper.) — [PromptRL](https://arxiv.org/pdf/2602.01382)
- RubricRL reports Qwen-Image moving from 0.8406 to 0.8969 on DPG-Bench with counting and position also improving (search-snippet level). — [RubricRL](https://arxiv.org/pdf/2511.20651)
- Flow-CPS also uses the GenEval reward and reports that omitting KL degraded GenEval performance. — [Coefficients-Preserving Sampling](https://arxiv.org/pdf/2509.05952)

Self-generated / synthetic-caption loops:
- DreamSync (generate several candidates per prompt, keep those selected by a VQA model for alignment and a second model for aesthetics, LoRA finetune, iterate): TIFA +1.77%, DSG1K +2.8%, VILA aesthetic +3.76% on SDXL-class models. No GenEval or counting numbers found. — [DreamSync](https://arxiv.org/abs/2311.17946)
- Generate Any Scene: a self-improving loop on SDv1.5 gives an average 4% improvement over baselines and beats finetuning on CC3M; distilling DALL-E 3 into SDv1.5 with fewer than 800 synthetic captions gives a 10% TIFA increase on compositional and hard-concept generation. — [Generate Any Scene](https://arxiv.org/html/2412.08221v3)
- GORS (T2I-CompBench's reward-weighted finetune on self-generated images) on SD v2 scores 0.3572 on 3D-spatial and 0.4830 on numeracy in the T2I-CompBench++ tables, versus 0.3866 / 0.6185 for FLUX.1. The SD v2 baseline row was not retrieved, so the delta is unknown. — [T2I-CompBench++](https://arxiv.org/html/2307.06350v3)
- T2I-CompBench++ reference points from a later paper: SDXL 0.341 3D-spatial / 0.504 numeracy; PixArt-alpha 0.350 / 0.506. — [arXiv 2512.11542](https://arxiv.org/html/2512.11542v2)
- CoMat reports gains on all six original T2I-CompBench categories over SDXL and SD1.5 (numbers not retrieved; original benchmark has no numeracy category). — [CoMat](https://arxiv.org/pdf/2404.03653)

Verbs / actions:
- ReBind finetunes on "intermediate" compositions to fix reversed-role actions (for example "mouse chasing cat"); the authors attribute failures mainly to training-distribution bias rather than a hard model limit. Numbers not retrieved. — [Role Bias / ReBind](https://arxiv.org/html/2503.10037v3)

### Inferences
- Ranking by measured effect size on the targeted skills: detector-reward RL (tens of points on GenEval counting/position, +0.26 on CompBench 2D-spatial) >> GPT-4o-style templated synthetic data (position +0.22 on a 7B-class unified model; consistent with the user's own +5 GenEval / +2.8 GM result) > spatial recaptions on real images (SPRIGHT: +0.06 CompBench spatial, +0.04 GenEval position) > more counter-verified counting images (+2.4 points on FLUX).
- The SPRIGHT result suggests diminishing or negative returns from more spatial data and from a 100% spatial-caption diet; a small, object-dense subset at about 50% mixing is the tested recipe. Its absolute GenEval position gain (+0.04) is small, so expect little from SPRIGHT alone on a model already at GenEval 0.83.
- The numerosity paper implies that adding more count-labelled images is a weak lever for exact counting in large models already near 72%. The user's model sits much lower (count 41 on GenEval 2 Soft-TIFA) and gained 33 to 38.8 from Echo-4o data, so it is probably still data-limited, but the paper warns of an early plateau (around 5K samples in their setting).
- The Flow-GRPO transfer numbers show reward finetuning on GenEval templates is not pure benchmark overfitting (CompBench 2D-spatial nearly doubles) but the transfer is much smaller than the in-distribution gain, and non-spatial/texture do not move. No evidence was found on whether it transfers to GenEval 2 verb/count atoms.
- Flow-GRPO as published (24 A800s, group size 24) is out of budget; whether a 333M model at 512px makes it fit in $30-60 is an open engineering question, not something the literature answers. (Recalled, unverified: DiffusionNFT claims markedly better sample efficiency than Flow-GRPO for the same GenEval reward; worth checking before committing.)

### Gaps
- No paper found reporting before/after finetune numbers on GenEval 2 / Soft-TIFA.
- GORS and CoMat baseline-versus-method deltas were not retrieved (recalled, unverified: T2I-CompBench spatial for SD v2 about 0.13 rising to about 0.18 with GORS).
- No measured T2I finetune gains found for LAION-SG, DOCCI, DenseFusion, PixelProse, GRIT or any HOI dataset on the four target benchmarks.
- Flow-GRPO GPU-hours/steps and DiffusionNFT details were not retrieved.
- DreamSync sample sizes per round and number of rounds were not retrieved.

## 3. Self-training loop feasibility (self or open-teacher generation, open verifier, finetune)

### Takeaway
The generate-verify-finetune pattern is established (DreamSync, GORS, NaturalCount6, Generate Any Scene) and open teachers with Apache-2.0/MIT weights exist (FLUX.1-schnell, Qwen-Image, Qwen-Image-Lightning, SANA-Sprint, SANA-1.5, HiDream-I1, FLUX.2-klein-4B), but reported gains from pure filtering loops are single-digit percentages and effective sample sizes are small (hundreds to about 17k images). Teacher generation is cheap enough to fit the budget only with few-step teachers.

### Cited Findings
- Teacher licences (model card metadata, verified via HF API): FLUX.1-schnell `apache-2.0` (gated download, auto-approve); Qwen-Image `apache-2.0`; Qwen-Image-Lightning `apache-2.0`; SANA-Sprint 1.6B `apache-2.0`; SANA-1.5 4.8B `apache-2.0`; HiDream-I1-Full `mit`; FLUX.2-klein-4B `apache-2.0`. — [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell); [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image); [Qwen-Image-Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning); [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers); [SANA-1.5](https://huggingface.co/Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers); [HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full); [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- SANA-Sprint: 0.1 s per 1024x1024 image on an H100 (T2I), 1-4 steps; reported FID 7.59 / GenEval 0.74 versus FLUX-schnell 7.94 / 0.71, "10x faster". — [SANA-Sprint paper](https://arxiv.org/html/2503.09641v4)
- SANA-Sprint project page throughput table: 7.22 samples/s (0.21 s latency) for the 0.6B one-step model versus 0.5 samples/s (2.10 s latency) for FLUX-schnell; GPU for this table not confirmed in the snippet. — [SANA-Sprint project page](https://nvlabs.github.io/Sana/Sprint/)
- FLUX on H100 with torch.compile: about 700 ms per image end-to-end in Modal's own test (vendor figure). — [Modal FLUX example](https://frontend.modal.com/docs/examples/flux)
- Teacher skill ceilings on GenEval 2 (human per-skill scores): Qwen-Image object 99.1 / attribute 85.6 / count 70.3 / position 60.2 / verb 71.1; FLUX.1-dev 88.4 / 68.3 / 55.6 / 37.0 / 44.4. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- NaturalCount6 is a worked example of the loop for counting: GPT-4o prompts, a cascade of SD-XL / SD-3.5 / FLUX generators, exact-count filtering with CountGD, 17,509 kept images across counts 2-6 and 16 training categories. — [Demystifying Numerosity](https://arxiv.org/html/2510.11117v1)
- DreamSync uses two VLM selectors (VQA alignment + aesthetics) on multiple candidates per prompt, then LoRA, iterated; gains TIFA +1.77%, DSG1K +2.8%. — [DreamSync](https://arxiv.org/abs/2311.17946)
- Generate Any Scene: fewer than 800 scene-graph captions rendered by DALL-E 3 gave SDv1.5 a 10% TIFA gain on compositional/hard concepts; the self-improving (own-generation) loop gave about 4% on average. — [Generate Any Scene](https://arxiv.org/html/2412.08221v3)
- sDMD distilled FLUX.1 using 8,000 teacher images generated from 1,000 GenEval-set prompts (an example of GenEval prompts being used directly as distillation data). — [sDMD](https://arxiv.org/pdf/2610.39889)
- A Qwen-Image-Flash paper reports T2I distillation is highly sensitive to data composition (search-snippet level). — [arXiv 2606.03746](https://arxiv.org/html/2606.03746v1)
- GenEval's own evaluator is a COCO-trained detector that now mislabels correct modern outputs (example: toothbrush labelled as bird), and GenEval deviates from human scores by up to 17.7 points. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

### Inferences
- Teacher choice: Qwen-Image is the strongest verified-open teacher on exactly the weak skills (human-rated count 70, position 60, verb 71), well above FLUX.1-dev (56 / 37 / 44). FLUX.1-schnell's GenEval of 0.71 (SANA-Sprint paper) is below the user's own 0.83, so FLUX-schnell and SANA-Sprint (0.74) are poor teachers for prompt following unless heavily filtered; their yield of verified-correct images for count 4-7 / position prompts will be low. Qwen-Image-Lightning (Apache-2.0) is the natural few-step option but its speed and its retention of Qwen-Image's compositional accuracy were not verified here.
- Rough cost arithmetic (my estimate, not sourced): at about 0.7 s/image an H100 yields about 5k images/hour; at about 0.1 s/image about 36k/hour. With H100 rental in the low single-digit dollars per hour (price not verified in this session), 20k-50k teacher images cost roughly $5-40 with FLUX-schnell-class speed and a few dollars with SANA-Sprint-class speed, before verifier cost and before discarding failures. Self-generation with the 333M model is cheaper still. A 20-step Qwen-Image (20B) teacher at 1024px would be far slower and probably does not fit unless the Lightning LoRA and lower resolution are used.
- Sample sizes in the literature are small (444 for SPRIGHT, <800 for Generate Any Scene, 17.5k for NaturalCount6, plateau near 5K in GrayCount250), so a verified set of roughly 5k-20k images per weak skill is consistent with what papers used; there is no evidence that 100k+ is needed.
- Self-generation (student as its own teacher) can only raise the rate of things the student already sometimes gets right; with verb at 12 and count 4-7 low, yield after filtering will be small and biased toward easy cases. A stronger teacher is the better fit for verbs; self-generation plus filtering is more plausible for position and low counts.
- Verifier independence: using an open counter (CountGD, as in NaturalCount6) or an open-vocabulary detector for count/position, and a VLM other than Qwen3-VL-8B for verbs, keeps the GenEval 2 judge out of the loop. Using the GenEval COCO detector as verifier would optimise toward a judge the GenEval 2 authors show is unreliable on modern images, and would raise GenEval (v1) by construction.
- Echo-4o's "rewrite the caption rather than discard the image" idea applies directly: when the verifier counts 5 where 6 was asked, relabel the caption to 5 and keep the image, which removes most of the yield problem for counting.

### Gaps
- No source found measuring a full teacher-distillation loop (Qwen-Image or FLUX teacher, verifier filter, small student) on GenEval/GenEval 2 with before/after numbers.
- Images/s on an H100 for Qwen-Image-Lightning, FLUX.2-klein, HiDream and Z-Image were not found; Z-Image-Turbo licence lookup failed (empty API response).
- H100 hourly price was not verified in this session.
- Licence of teacher outputs: only the weight licences were verified (Apache-2.0 / MIT tags). I did not read licence texts for output-specific clauses; FLUX.1-dev (non-commercial) was not checked and should be assumed unsuitable until read.
- No data on verifier precision (CountGD or open-vocabulary detectors) for counts 4-7 on generated images, nor on any open verifier's accuracy for transitive verbs.

## 4. Caption-side methods at finetune time

### Takeaway
The only quantified caption-side evidence found is from SPRIGHT: long relation-explicit captions beat short ones, a 50:50 mix of spatial and general captions beats both 25% and 100%, and relabelling captions to match the image (Echo-4o) is preferred over discarding. Typical spatial captions (about 81 CLIP tokens) fit inside a 96-token T5 window, so the context limit should not bind for count/position/verb captions; no source directly tests a 96-token T5-Large limit.

### Cited Findings
- SPRIGHT long vs short spatial captions (T2I-CompBench spatial): SD 1.5 without CLIP finetuning 0.0910 vs 0.0708; SD 2.1 without CLIP finetuning 0.1605 vs 0.1420; SD 2.1 with CLIP finetuning 0.1777 vs 0.1230. Long captions won in every setup. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Finetuning the text encoder helped with long captions and hurt with short ones. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Mixing ratio of spatial captions: 25% 0.154, 50% 0.178, 75% 0.161, 100% 0.140; captions are chosen randomly per image between the spatial and the original general caption. — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- SPRIGHT captions average 81.43 CLIP tokens (original captions 14.95). — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Images with many objects (more than 18) were the most data-efficient training examples: 444 such images beat a 13.5k-image generic selection on spatial score (0.2133 vs 0.1840). — [SPRIGHT paper v2](https://arxiv.org/html/2404.01197v2)
- Echo-4o rewrites the text of mismatched generated samples so the caption matches what the image actually shows, rather than discarding them. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)
- BLIP3o-NEXT applies prompt rewriting "to enrich prompt details and improve instruction following abilities". — [BLIP3o-NEXT paper](https://arxiv.org/html/2510.15857v1)
- Instance-wise (per-object enumerated) prompts raised exact-count accuracy on GrayCount250 for FLUX only from 20.0% to 25.8%, far less than layout/noise-prior conditioning (81-85%). — [Demystifying Numerosity](https://arxiv.org/html/2510.11117v1)
- Generate Any Scene derives captions programmatically from scene graphs, giving exact control over object count, attributes and relations per caption. — [Generate Any Scene](https://arxiv.org/html/2412.08221v3)

### Inferences
- A 96-token T5 window is enough for a GenEval-2-style prompt even at atomicity 10 and for SPRIGHT-length captions (about 81 CLIP tokens; T5 SentencePiece counts will differ somewhat). It does truncate DOCCI / DenseFusion / PixelProse style paragraph captions, so those datasets would need summarising to a relation-dense caption under the limit; their extra length is mostly unusable here.
- The SPRIGHT long-vs-short result and the count-enumeration result point the same way: making relations explicit in the caption helps spatial binding, but enumerating objects in text does little for exact counts. Count-explicit captions are necessary for supervision but should not be expected to fix counting by themselves.
- Since the text encoders are frozen in the user's setup and SPRIGHT found text-encoder finetuning hurt on short captions, leaving them frozen costs little for benchmark-style short prompts.
- Per-image random choice between a short template-style caption and a longer relation-explicit caption (SPRIGHT's 50:50 scheme) is the only mixing scheme with an ablation behind it.

### Gaps
- No source found that ablates caption dropout rates, short+long caption mixing, or structured (JSON/scene-graph) captions on GenEval / GenEval 2 / DPG for a finetune.
- No source found on T5-Large specifically or on the effect of a 96-token cap versus longer contexts.
- No measured evidence for caption-side methods on verbs.

## 5. Why are verbs so low on GenEval 2, and what do strong models score per skill?

### Takeaway
Much of the low verb number is the judge, not the generator: the GenEval 2 paper reports the Soft-TIFA verb score at 31.4 where humans gave 65.0, so Soft-TIFA verb numbers sit at roughly half of human-judged correctness. Human-rated ceilings for the best models are about 70 for count, 60-70 for position and 71-87 for verbs; SD3/FLUX-class models score about 50-56 count, 37-41 position, 44-56 verb.

### Cited Findings
- GenEval 2 design: 800 prompts, 100 at each atomicity N = 3 to 10; adds 40 objects and 18 attributes over GenEval; judge is Qwen3-VL-8B answering one templated question per atom, scoring the probability of "Yes"; Soft-TIFA AM is the mean over atoms, GM the geometric mean (prompt-level). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Soft-TIFA (no rewriting), AM / GM: SD 2.1 40.8 / 5.2; SDXL 50.1 / 9.1; SD3-medium 66.3 / 21.3; SD3.5-large 69.7 / 22.8; FLUX.1-dev 67.1 / 21.1; Bagel+CoT 70.9 / 23.1; Qwen-Image 80.8 / 33.8; Gemini 2.5 Flash Image 82.8 / 44.6. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Human per-skill scores (object / attribute / count / position / verb): SD2.1 55.1 / 30.4 / 22.3 / 11.7 / 17.8; SDXL 74.1 / 42.4 / 28.7 / 16.0 / 28.9; SD3 87.0 / 65.5 / 49.9 / 41.0 / 46.7; SD3.5-large 91.6 / 70.3 / 52.2 / 39.5 / 55.6; FLUX.1-dev 88.4 / 68.3 / 55.6 / 37.0 / 44.4; Bagel+CoT 92.9 / 75.9 / 55.6 / 50.6 / 57.8; Qwen-Image 99.1 / 85.6 / 70.3 / 60.2 / 71.1; Gemini 99.0 / 91.4 / 70.1 / 70.2 / 86.7. (The paper's text gives slightly different figures in places, for example Qwen-Image 61.1 on both position and verb.) — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- For the verb skill, Soft-TIFA scores 31.4 against a human score of 65.0; per-skill Soft-TIFA values for other skills appear only in a figure. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Human prompt-level accuracy by atomicity collapses quickly: FLUX.1-dev 48 / 28 / 16 / 26 / 4 / 0 / 0 / 0 for N = 3..10; Qwen-Image 58 / 46 / 40 / 34 / 10 / 20 / 4 / 2; Gemini 58 / 58 / 42 / 36 / 18 / 20 / 12 / 4. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- The paper names spatial relations, transitive verbs and counting as the hardest skills, consistent with earlier work, and gives no detailed causal analysis. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- A secondary summary gives Soft-TIFA-style per-skill averages of about 99% objects, 90% attributes, 68% counts, 65% spatial, 63% verbs (secondhand, unclear which model). — [Emergent Mind summary](https://www.emergentmind.com/topics/geneval-2)
- Independent work on action relations finds models default to the frequent role assignment ("cat chasing mouse" when asked for the reverse), attributes this mainly to training-distribution bias, and shows finetuning on intermediate compositions helps. — [Role Bias / ReBind](https://arxiv.org/html/2503.10037v3)
- HOI data is extremely long-tailed over verbs (some relation classes have one image), and CLIP-based metrics have an object bias that under-rewards correct interactions. — [VerbDiff](https://arxiv.org/html/2503.16406v1)
- No GenEval 2 scores for newer models (FLUX.2, Z-Image) or a public leaderboard were found. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

### Inferences
- The user's per-skill numbers (object 81, attribute 60, count 41, position 34, verb 12) are Soft-TIFA scores and are not directly comparable with the human per-skill table. On the comparable metric, the user's GM of 14.1 sits between SDXL (9.1) and SD3-medium / FLUX.1-dev (about 21); Qwen-Image at 20B reaches only 33.8.
- Given the 31.4-versus-65.0 gap, a Soft-TIFA verb score of 12 likely corresponds to a noticeably higher human-judged verb accuracy, and the practical Soft-TIFA verb ceiling for any current model is probably in the 30s-40s rather than near 70-87. A realistic target for a 333M model is to approach the SD3/FLUX-class Soft-TIFA level, not the human-table numbers.
- The human verb scores in the table are all multiples of about 2.2 points (17.8, 28.9, 44.4, 46.7, 55.6, 57.8, 71.1, 86.7), which suggests only about 45 verb atoms were human-rated per model; the verb column is therefore noisy, and verb atoms are a small share of the benchmark, so verb gains move GM mainly through the prompts that contain one.
- Because GM is a geometric mean over atoms and prompts have up to 10 atoms, per-atom accuracy on the commonest atom types (objects, attributes, counts) dominates GM; raising object recall in 3+-object prompts from 81 probably buys more GM than a similar absolute gain on verbs.
- Likely causes of low verb scores, combining the sources: (a) the judge under-credits verbs, (b) verb/role supervision is long-tailed and stereotyped in training data, (c) templated synthetic sets (Echo-4o, BLIP3o-60k) emphasise colour/count/position and contain few interactions between two specified objects. The user's own jump from 3.9 to 11.0 after adding GPT-4o-generated data is consistent with (b) and (c) being data-fixable.

### Gaps
- Per-skill Soft-TIFA numbers for the reference models are only in a figure; exact values were not obtained, so no like-for-like per-skill ceiling can be stated.
- The exact wording of GenEval 2 verb and count questions, the verb vocabulary and the share of prompts containing a verb atom were not retrieved.
- No published analysis of why Qwen3-VL-8B under-scores verbs was found.
- No GenEval 2 results for models under 1B parameters were found.

## 6. Contamination and fairness: how do papers disclose GenEval-style training data?

### Takeaway
There is no settled standard. The clearest disclosure practice found is Flow-GRPO's: state that training prompts come from the benchmark's own templates, deduplicate against the test set (treating object-order permutations as identical), name the reward as the benchmark's evaluator, and report transfer to a second benchmark. Several widely cited results (Echo-4o, BLIP3o-NEXT) train on GenEval-like templates or optimise the GenEval evaluator without a contamination statement, and the GenEval 2 paper itself does not discuss training-data contamination.

### Cited Findings
- Flow-GRPO builds training prompts with the official GenEval scripts (templates + random combinations), removes test-set prompts including variants that differ only in object order, uses the GenEval detection pipeline as reward, and reports T2I-CompBench++ and DrawBench quality as out-of-distribution checks. — [Flow-GRPO](https://arxiv.org/html/2505.05470v5)
- BLIP3o-NEXT names its GenEval result "BLIP3o-NEXT-GRPO-GenEval", uses the GenEval evaluator as reward with prompts from Flow-GRPO, gives no pre-RL baseline and does not state whether training prompts overlap the test prompts. — [BLIP3o-NEXT paper](https://arxiv.org/html/2510.15857v1)
- The BLIP3o-NEXT project page states the GRPO reward is the same as the official GenEval metric implementation and lists a finetuning stage on BLIP3o-60k + ShareGPT-4o. — [BLIP3o-NEXT project page](https://jiuhaichen.github.io/BLIP3o-NEXT.github.io)
- Echo-4o describes template-driven instruction-following prompts varying colour, position, count and size, reports GenEval gains, and includes no contamination disclosure; it also introduces GenEval++ as a harder benchmark. — [Echo-4o paper](https://arxiv.org/html/2508.09987v1)
- Result tables commonly mark prompt-rewritten GenEval results with a dagger. — [BLIP3o-NEXT paper](https://arxiv.org/html/2510.15857v1)
- sDMD uses 1,000 prompts from the GenEval prompt set to generate its 8,000 distillation images (stated in the paper). — [sDMD](https://arxiv.org/pdf/2610.39889)
- The GenEval 2 paper argues GenEval is saturated and has drifted up to 17.7 points from human judgment, keeps a templated design, and does not discuss contamination from models trained on GenEval-style data. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- NumBench notes most counting work relies on a single detector with a fixed threshold, so GenEval gains may not reflect exact-count accuracy (search-snippet level; arXiv id not independently verified). — [NumBench](https://arxiv.org/pdf/2608.28206)

### Inferences
- De facto accepted practice, judging by what is published without objection: training on template-generated prompts in the benchmark's style is tolerated if disclosed; exact test-prompt overlap is the line Flow-GRPO explicitly avoids. Optimising directly against the benchmark's own evaluator is done openly but is labelled (model name suffix) and paired with a transfer benchmark.
- For the user's paper the defensible package is: (1) list BLIP3o-60k / Echo-4o / any self-built template data as GenEval-style in the data section; (2) deduplicate self-built prompts against GenEval and GenEval 2 test prompts, including order permutations and, for GenEval 2, exact object-attribute-count-relation tuples; (3) never use Qwen3-VL-8B or the GenEval MaskFormer pipeline as a training-time filter or reward for the headline numbers; (4) report at least one benchmark with no template overlap (DPG-Bench or T2I-CompBench++) before and after; (5) report results with and without the targeted data.
- Because GenEval 2 is also templated, a template-over-skills data generator risks matching its distribution closely even without prompt overlap; holding out a set of objects/verbs from the synthetic generator (as NaturalCount6 holds out 8 of 24 categories) allows a clean generalisation claim.

### Gaps
- No paper or position piece was found that explicitly criticises GenEval-style training data or proposes a disclosure standard; the searches returned only LLM contamination literature.
- Whether BLIP3o-60k prompts overlap GenEval test prompts was not determined.
- Whether GenEval 2 publishes guidance on acceptable training data (repo README, leaderboard rules) was not checked.
