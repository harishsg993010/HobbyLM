# GenEval 2 scores for small, efficient, distilled and community/hobby T2I models

Research date: 2026-11-22/23. All numbers below are explicitly labelled GenEval 2 / Soft-TIFA at their source. Scores are percentages. "Self-reported" means the number comes from the model author's own card and has not been independently reproduced. Reference model to place: 333M params, Soft-TIFA AM 59.6 / GM 16.0 (768px, 50 Euler steps, CFG 4.5, 1 image/prompt, official code, Qwen3-VL-8B).

Headline: very little exists. I found GenEval 2 numbers for only FIVE models under 1.5B parameters anywhere: SD 2.1 (from the benchmark paper) and four hobby models on Hugging Face (AuroraIMG-6M, AuroraIMG2-50M-Preview, AuroraIMG2-100M, Surjo-Image-Preview, plus Supra2-IMG as evaluated by a third party = five hobby rows). I found NO GenEval 2 numbers for PixArt-alpha/Sigma, SANA-0.6B / SANA-Sprint, Nitro-T/E, E-MMDiT, HDM, SnapGen, Lumina small variants, SD 1.5, SD-Turbo, SSD-1B, Segmind Vega, KOALA, Wuerstchen/Stable Cascade, Playground, TinySD, aMUSEd, Meissonic, DiT-Air or MicroDiT-style reproductions.

## Self-reported GenEval 2 results for small/hobby models

### Takeaway
The only sub-1.5B GenEval 2 numbers found are SD 2.1 (paper: AM 40.8 / GM 5.2) and a small cluster of ~6M-108M hobby models on Hugging Face, the best of which is AuroraIMG2-100M at AM 48.62 / GM 10.80 (self-reported, 256px). A 333M model at AM 59.6 / GM 16.0 is above every one of them on both metrics, and above SDXL (50.1 / 9.1) from the paper.

### Cited Findings

Consolidated table (all GenEval 2, Soft-TIFA, percent):

| Model | Params (as stated) | GM | AM | Object | Attribute | Position | Count | Verb | Settings | Source type |
|---|---|---|---|---|---|---|---|---|---|---|
| AuroraIMG2-100M | 100.6M denoiser + 44.9M text encoder (trained from scratch) + frozen FLUX.2 small decoder 27.9M | 10.80 | 48.62 | 68.21 | 56.34 | 35.11 | 33.26 | 3.18 | 256x256, 50 Euler steps, CFG 4.0, time-grid shift 1.5, EMA 0.999, 1 image/prompt fixed seeds, official code, Qwen3-VL-8B | Self-reported |
| Surjo-Image-Preview | 108.3M denoiser; frozen LiquidAI LFM2.5-Encoder-230M text encoder; FLUX.2 small-decoder VAE | 8.07 | 42.30 | 61.03 | 45.80 | 28.91 | 22.30 | 2.03 | 256px, 50 steps, CFG 3.0, seed 42, 1 image/prompt, Qwen3-VL-8B-Instruct | Self-reported |
| Supra2-IMG | 104.1M denoiser | 6.80 | 36.38 | 46.77 | 43.56 | 31.07 | 22.14 | 1.51 | 256px, 50 steps, CFG 3.0, seed 42, 1 image/prompt (run by SurjoLabs, not by Supra2's authors) | Third-party (competitor card) |
| AuroraIMG2-50M-Preview | 50.4M denoiser + 12.6M text encoder (63.0M trained) + frozen FLUX.2 small decoder 27.9M | 6.00 | 36.03 | 47.99 | 49.03 | 18.16 | 17.52 | 0.22 | 256x256, 50 Euler steps, CFG 3.0, 1 image/prompt, official code, Qwen3-VL-8B | Self-reported |
| AuroraIMG-6M | 6.82M total (1.32M text enc + 4.42M denoiser + 1.08M VAE) | 2.21 | 21.84 | 29.64 | 26.01 | 15.33 | 11.90 | 0.29 | 64x64 native, Euler 50 steps, CFG 6.0, 4 samples/prompt; judge and seeds not stated on card | Self-reported |
| Stable Diffusion 2.1 | 0.87B U-Net | 5.2 | 40.8 | n/a | n/a | n/a | n/a | n/a | Not stated in paper | GenEval 2 paper, Table 4 |
| (reference, >1.5B) SDXL | 2.6B U-Net | 9.1 | 50.1 | n/a | n/a | n/a | n/a | n/a | Not stated in paper | GenEval 2 paper, Table 4 |

Per-model details:

- AuroraIMG2-100M: "scores 10.80 Soft-TIFA GM and 48.62 Soft-TIFA AM on GenEval 2"; trained ~80 GPU-hours on 1x NVIDIA RTX PRO 6000, 235,000 steps at batch 512 (~120M samples); data is QLNI/FLUX-Reason-6M-flux2-latents (precomputed FLUX.2 latents of 256px center crops of the 5.6M FLUX-Reason-6M images), captions sampled 80% longest / 20% shorter. Per-atomicity GM (100 prompts per level): 3 atoms 12.59, 4: 20.71, 5: 19.10, 6: 12.23, 7: 7.01, 8: 6.35, 9: 6.02, 10: 2.38. No release date on the card (citation year 2026). Self-reported. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- The AuroraIMG2-100M card itself notes it has higher GM than SDXL (10.80 vs 9.1) but lower AM (48.62 vs 50.1), and that its Supra2/Surjo comparison rows "come from the Surjo model card and were not re-run" so settings/seeds/image counts may differ. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- AuroraIMG2-50M-Preview: GM 6.00 / AM 36.03; 10 hours on one NVIDIA RTX PRO 6000, 247,805 steps, batch 256, ~63.4M samples; same FLUX-Reason-6M latent dataset. Card notes verb scores are very low for all small models and that the GenEval 2 authors describe the VQA judge as stricter than humans on that skill. Self-reported. — [AuroraIMG2-50M-Preview model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview)
- Surjo-Image-Preview: GM 8.07 / AM 42.30; trained 57,510 steps at global batch 1024 on ~5.89M rows of QLNI/FLUX-Reason-6M-flux2-latents (10 epochs, 58.9M samples); GPU type and hours not given; card does not say whether official eval code was used. Self-reported. — [Surjo-Image-Preview model card](https://huggingface.co/SurjoLabs/Surjo-Image-Preview)
- Supra2-IMG: its own card reports only FID 27.9 and CLIP 29.4, NOT GenEval 2; the GenEval 2 numbers (GM 6.80 / AM 36.38) were produced by SurjoLabs. Supra2's card says it was trained "from scratch on high-quality synthetic data" (LucasFang/FLUX-Reason-6M, 5.6M images, 10 epochs) on a single H100 for 9 hours including data prep. — [Supra2-IMG model card](https://huggingface.co/SupraLabs/Supra2-IMG); GenEval 2 numbers from [Surjo-Image-Preview model card](https://huggingface.co/SurjoLabs/Surjo-Image-Preview)
- AuroraIMG-6M: GM 2.21 / AM 21.84 at 64x64, trained on CC12M (~9.88M pairs), 300k flow-matching steps at batch 2048; no GPU-hours stated. Its card also carries an ORIGINAL GenEval score (0.1387) which must not be mixed with the GenEval 2 numbers. Self-reported. — [AuroraIMG-6M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG-6M)
- GenEval 2 paper Table 4 (Soft-TIFA AM / GM): SD 2.1 40.8 / 5.2; SDXL 50.1 / 9.1; SD3 66.3 / 21.3; SD3.5-large 69.7 / 22.8; Flux.1-dev 67.1 / 21.1; Bagel+CoT 70.9 / 23.1; Qwen-Image 80.8 / 33.8; Gemini 2.5 Flash Image 82.8 / 44.6. Only eight models were evaluated; SD 2.1 is the only one under 1.5B. — [GenEval 2 paper (arXiv 2512.16853)](https://arxiv.org/html/2512.16853v1)
- Human per-skill scores from the paper (not Soft-TIFA; Soft-TIFA per-skill appears only as figures): SD 2.1 Object 55.1 / Attribute 30.4 / Count 22.3 / Position 11.7 / Verb 17.8; SDXL 74.1 / 42.4 / 28.7 / 16.0 / 28.9. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- A Hugging Face full-text search for "Soft-TIFA" over model repos returned exactly four repos: AuroraIMG2-100M, AuroraIMG2-50M-Preview, Surjo-Image-Preview, AuroraIMG-6M. No Space or dataset hits. — [HF full-text search API](https://huggingface.co/api/search/full-text?q=%22Soft-TIFA%22&type=model&limit=50)
- Papers checked that turned out NOT to report GenEval 2 per-model scores for small models: Lens (3.8B, no GenEval 2 mention in abstract) — [arXiv 2605.21573](https://arxiv.org/abs/2605.21573); "Revisiting Classifier-Free Guidance Methods" (uses original GenEval on SD3.5-M and FLUX.2 klein 4B only) — [arXiv 2608.16786](https://arxiv.org/html/2608.16786); DynEval (uses GenEval 2 only as an evaluator baseline, reporting judge-human correlation, no per-model AM/GM in the first 100k chars read) — [arXiv 2607.11199](https://arxiv.org/html/2607.11199)

### Inferences
- Placement of the 333M model (AM 59.6 / GM 16.0): it exceeds every sub-1.5B GenEval 2 number found (best peer: AuroraIMG2-100M 48.62 / 10.80; SD 2.1 40.8 / 5.2) and exceeds SDXL's paper numbers (50.1 / 9.1), while sitting below SD3-medium (66.3 / 21.3). This is a cross-source comparison with different resolutions (768px vs 256px vs unknown), so treat margins of a few points as soft.
- Parameter counts are not like-for-like: Aurora and Surjo cards quote denoiser-only for competitors, SD figures are U-Net-only, AuroraIMG-6M is total. Whether "333M" includes the text encoder and VAE should be stated when placing it.
- Compositional/synthetic training data: all four ~50M-108M hobby models train on FLUX-Reason-6M (described as synthetic on the Supra2 card; FLUX-generated images with reasoning-oriented captions). None of the cards states that GenEval-style or GenEval-2-style templated prompts were added to training. So peers use synthetic but not explicitly benchmark-style data; a model fine-tuned on compositional synthetic data aimed at these skills should disclose that, because it is a material difference.
- All hobby models are near-zero on the Verb skill (0.2-3.2 AM), and Count stays at 17-33; these are the natural axes on which to show a per-skill comparison.
- The hobby models all evaluate at 256px (one at 64px). Resolution fed to the judge likely matters for small-object/attribute/count questions, so a 768px model has a structural advantage that is independent of parameter count.

### Gaps
- No GenEval 2 number found for: SD 1.5, SD-Turbo, PixArt-alpha, PixArt-Sigma, SANA-0.6B, SANA-Sprint 0.6B, Nitro-T, Nitro-E, E-MMDiT, HDM, SnapGen, Lumina small variants, SSD-1B, Segmind Vega, KOALA, Wuerstchen, Stable Cascade, Playground, TinySD, aMUSEd, Meissonic, DiT-Air, MicroDiT reproductions. Searches of web, HF full-text and arXiv-indexed results returned nothing explicitly on GenEval 2 for these. Absence of evidence, not proof of absence: Reddit, X and Discord are poorly indexed by the search tool used, and I could not search them directly.
- FLUX.2-klein-4B and Z-Image-Turbo (both >1.5B): only appear on the third-party SOTA2 aggregator under a different-looking metric ("GenEval2 Overall Score", Z-Image variants ~30-42, FLUX.2 9B ~35.6) or inside agent pipelines; I could not tie these to a primary source or to Soft-TIFA AM/GM. Unverified; see next section.
- No release dates on any hobby model card (all cite year 2026).
- No Reddit/X/Discord thread with GenEval 2 numbers for a small model was found.
- Three arXiv hits flagged by search as GenEval 2 users were not read in full (PDF too large or unparsed): ComfyClaw [arXiv 2607.01709](https://arxiv.org/pdf/2607.01709), "Look Back to Move Forward" [arXiv 2610.16224](https://arxiv.org/pdf/2610.16224), "Scalable Question-Centric T2I Evaluation" [arXiv 2608.24112](https://arxiv.org/pdf/2608.24112). They concern agentic pipelines / evaluators over large backbones and are unlikely to contain sub-1.5B rows, but this is unconfirmed.

## Community leaderboards, issue threads, Spaces or spreadsheets collecting GenEval 2 submissions

### Takeaway
There is no official GenEval 2 leaderboard and no submission thread. The only aggregations are (a) the comparison tables hobbyists copy between each other's Hugging Face model cards and (b) a third-party aggregator page (SOTA2) with ~80 rows, dominated by large backbones, RL-fine-tuned and agentic systems, whose smallest row is SDXL.

### Cited Findings
- The official repo README contains no leaderboard or results table; it has 94 stars, 1 fork, 3 commits, CC BY-NC 4.0 licence. — [facebookresearch/GenEval2](https://github.com/facebookresearch/GenEval2)
- The repo has exactly one issue, "#1 Script for generating new prompts?" (opened 2026-04-03), unrelated to score submission or reproduction. — [GenEval2 issues](https://github.com/facebookresearch/GenEval2/issues?q=is%3Aissue)
- The GenEval 2 paper does not mention a leaderboard. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- De facto hobby "leaderboard": the AuroraIMG2-100M card tabulates AuroraIMG2-100M, SDXL, Surjo-Image-Preview, Supra2-IMG, AuroraIMG2-50M-Preview and SD 2.1 by GM/AM, pulling SD rows from the paper's Table 4 and Surjo/Supra2 rows from the Surjo card. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- SOTA2 "Text-to-Image Generation on GenEval 2" lists ~80 rows dated 2026.03-2026.07 with columns Soft TIFA GM, Soft TIFA AM and "GenEval2 Overall Score"; some rows are marked "Evaluation Source=locally evaluated"; page marked "Updated 4mo ago". Rows as summarised (GM / AM): CMO 34 / 80; Qwen-Image 31.4 / 80; LatentUMVis-Gen 31.3 / 72.9; Bagel (CoT) 23.1 / 70.9; PrefGRPO 23 / 70.3; FlowGRPO 21.8 / 70.9; FLUX.1-dev 17.1 / 64.1; HermesFlow 16.1 / 63.5; Show-o 16 / 63.4; SD3.5-M 15.8 / 63.7; Janus Pro 14.5 / 58.3; SDXL 9.1 / 50.1 (lowest listed). No sub-1.5B generator has a row. — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- The same SOTA2 page shows "Soft TIFA GM" values of 87-92.6 for RL-fine-tuned FLUX entries (Flow-DPPO + CPS, Flow-GRPO, GRPO-Guard) and 16-62 for agentic ComfyClaw rows (e.g. ComfyClaw + claude-sonnet-4.5 + z-image-turbo 62.01). — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)

### Inferences
- The SOTA2 values in the 87-92.6 range cannot be the same quantity as the paper's prompt-level GM (where Gemini 2.5 Flash Image scores 44.6); they are most likely a different aggregation or models trained with a GenEval-2-derived reward. Treat the whole SOTA2 page as a secondary, unverified aggregator: I read it through an automated summary, could not open its methodology page, and did not trace rows to primary papers.
- On SOTA2's own table, a model at AM 59.6 / GM 16.0 would sit next to Show-o (16 / 63.4), HermesFlow (16.1 / 63.5), SD3.5-M (15.8 / 63.7) and Janus Pro (14.5 / 58.3) on GM, i.e. GM-comparable to multi-billion-parameter systems while lower on AM. This is suggestive only, given the provenance caveats.

### Gaps
- No Hugging Face Space, spreadsheet, or GitHub discussion collecting GenEval 2 submissions was found. HF full-text search returned model repos only.
- Could not verify SOTA2 row provenance or its "How rankings work" methodology.
- Reddit / X / Discord could not be searched directly; nothing surfaced via web search.

## Run-to-run / seed variance and pitfalls that make self-reported numbers non-comparable

### Takeaway
Nobody has published a seed-variance study for GenEval 2: neither the paper, the repo, nor any model card reports a standard deviation or confidence interval. The best available evidence of spread is indirect, namely that the same models appear with GM differing by 2-4 points across sources, and protocol details (resolution, CFG, images per prompt, judge identifier) vary freely between self-reports.

### Cited Findings
- The paper reports no variance, standard deviation or confidence intervals for Soft-TIFA scores, and does not state generation settings (resolution, steps, CFG, seeds/images per prompt) for its eight models. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Benchmark size is 800 prompts, 100 at each atomicity 3-10; human labels cover about half the benchmark with one annotator per image. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- The README does not name the VQA judge model, does not specify image format or resolution, pins `transformers==4.57.0`, and exposes `--method` values `vqascore`, `tifa`, `soft_tifa` (the example command uses `soft_tifa_gm`); AM is the arithmetic mean and GM the geometric mean of per-atom soft scores per prompt, each then averaged over prompts. Per-skill/per-atomicity breakdowns need a second script, `soft_tifa_analysis.py`. — [facebookresearch/GenEval2 README](https://github.com/facebookresearch/GenEval2)
- Self-reported protocols differ: AuroraIMG2-100M uses CFG 4.0 with time-shift 1.5 and "fixed seeds"; AuroraIMG2-50M uses CFG 3.0 (seed not stated); Surjo/Supra2 use CFG 3.0, seed 42; AuroraIMG-6M uses CFG 6.0 and 4 samples per prompt at 64x64 with the judge not stated. — [AuroraIMG2-100M](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M); [AuroraIMG2-50M-Preview](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview); [Surjo-Image-Preview](https://huggingface.co/SurjoLabs/Surjo-Image-Preview); [AuroraIMG-6M](https://huggingface.co/AuroraAI-Research/AuroraIMG-6M)
- The AuroraIMG2-50M card explicitly warns that sampling settings, seeds and image counts differ between sources "so small gaps shouldn't be over-interpreted". — [AuroraIMG2-50M-Preview model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview)
- Judge naming differs: Aurora cards say "Qwen3-VL-8B"; the Surjo card says "Qwen3-VL-8B-Instruct"; the paper also ran comparisons with Qwen2-VL, Qwen2.5-VL and GPT-4o as the VQA model. — [Surjo-Image-Preview](https://huggingface.co/SurjoLabs/Surjo-Image-Preview); [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- Cross-source disagreement on the same model: paper Flux.1-dev 67.1 AM / 21.1 GM vs SOTA2 row FLUX.1-dev 64.1 / 17.1; paper Qwen-Image 80.8 / 33.8 vs SOTA2 80 / 31.4; paper SD3.5-large 69.7 / 22.8 (SOTA2 lists SD3.5-M 63.7 / 15.8, a different model). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1); [SOTA2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- Per-atomicity GM is non-monotonic for AuroraIMG2-100M (3 atoms: 12.59, 4 atoms: 20.71, 5 atoms: 19.10), with only 100 prompts per level. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

### Inferences
- GM is intrinsically the noisier metric: it is a per-prompt geometric mean over 3-10 atom probabilities, so one near-zero atom collapses a prompt, and the benchmark has only 800 prompts with one image each in most self-reports. The 2.4-4.0 GM-point gaps between paper and SOTA2 rows for FLUX.1-dev and Qwen-Image suggest that differences under ~2-4 GM points across independent runs should not be treated as meaningful. This is an inference from two unverified aggregator rows, not a measured variance.
- Checklist of non-comparability sources worth disclosing alongside any self-reported number: (1) judge checkpoint exactly (Qwen3-VL-8B-Instruct) and transformers version (README pins 4.57.0); (2) image resolution passed to the judge and any upscaling of 256px/64px outputs (nobody states this); (3) images per prompt (1 vs 4) and whether scores are averaged or best-of; (4) seed(s); (5) CFG, steps, sampler and timestep shift, since cards tune CFG between 3.0 and 6.0; (6) EMA vs raw weights; (7) prompt rewriting, which the paper shows raises scores substantially (e.g. Flux.1-dev human atom 67.0 to 80.4 with rewriting) and must be off for comparability; (8) confirming all 800 prompts were scored and which `--method` was used; (9) whether CFG/sampler were tuned on the benchmark itself.
- Because hobby cards tune sampling settings on the 800 prompts themselves with no held-out split, small reported gains between hobby models are within plausible selection noise.

### Gaps
- No measured seed-to-seed standard deviation for GenEval 2 AM or GM was found anywhere. The cheapest way to close this gap is to run 3-5 seeds on the 333M model and report mean and spread; that would be the first such number in public.
- No documented report of judge-version sensitivity (e.g. different transformers versions or quantised Qwen3-VL) was found; the single GitHub issue is unrelated.
- Whether the paper's SD 2.1 / SDXL images were generated at native 768/1024px and with what CFG is not stated in the paper.

## Do independent re-runs of SD 1.5 / SD 2.1 / SDXL match the paper?

### Takeaway
No independent re-run of SD 1.5, SD 2.1 or SDXL on GenEval 2 was found. Every SD 2.1 / SDXL number in circulation is copied from the paper's Table 4, and SD 1.5 has no GenEval 2 number at all.

### Cited Findings
- Paper values: SD 2.1 AM 40.8 / GM 5.2; SDXL AM 50.1 / GM 9.1 (human-judged: SD 2.1 atom 33.7 / prompt 2.5; SDXL 45.3 / 4.3). — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)
- The Aurora cards state their SDXL and SD 2.1 figures "come from Table 4 of the GenEval 2 paper", i.e. copied, not re-run. — [AuroraIMG2-50M-Preview model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview)
- SOTA2 lists SDXL at 9.1 / 50.1, identical to the paper, consistent with a copied value. — [SOTA2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)
- The only SD 1.5 figure on any of these cards is an ORIGINAL GenEval overall score of 0.43 (AuroraIMG-6M card), which is not GenEval 2. — [AuroraIMG-6M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG-6M)

### Inferences
- The SD 2.1 / SDXL anchors that hobbyists compare against have never been publicly reproduced, and their generation settings are unknown. A local re-run of SD 2.1 (and ideally SDXL) through the identical pipeline used for the 333M model would both validate the harness and provide the only calibrated baseline; if a local SD 2.1 run lands near 40.8 / 5.2 the cross-source comparison becomes much more defensible.
- Soft-TIFA overestimates weak models relative to humans in the paper's own table (SD 2.1 GM 5.2 vs human prompt 2.5; SDXL 9.1 vs 4.3), so low-end Soft-TIFA GM values probably flatter small models somewhat.

### Gaps
- No independent SD 1.5 / SD 2.1 / SDXL re-run exists in anything I could find, so the match question cannot be answered.

## Best GenEval 2 score reported anywhere among models under 1B parameters

### Takeaway
Before the 333M model, the best sub-1B GenEval 2 result found is AuroraIMG2-100M: Soft-TIFA GM 10.80 / AM 48.62 (self-reported, 256px, ~80 GPU-hours). A 333M model at GM 16.0 / AM 59.6 would be the highest sub-1B (and sub-1.5B) GenEval 2 score located in this search, by about 5 GM and 11 AM points.

### Cited Findings
- AuroraIMG2-100M GM 10.80 / AM 48.62, 100.6M denoiser (145.5M with its 44.9M text encoder, plus a frozen 27.9M VAE decoder). Self-reported. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Next best sub-1B: Surjo-Image-Preview 8.07 / 42.30 (108.3M denoiser, self-reported) — [Surjo-Image-Preview model card](https://huggingface.co/SurjoLabs/Surjo-Image-Preview); Supra2-IMG 6.80 / 36.38 (third-party run) — same source; AuroraIMG2-50M-Preview 6.00 / 36.03 — [model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview); SD 2.1 (0.87B U-Net) 5.2 / 40.8 — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1); AuroraIMG-6M 2.21 / 21.84 — [model card](https://huggingface.co/AuroraAI-Research/AuroraIMG-6M)
- Nearest larger reference points: SDXL (2.6B U-Net) 9.1 / 50.1; SD3-medium 21.3 / 66.3. — [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)

### Inferences
- Ranking of sub-1.5B models by GM with the 333M model inserted: 333M model 16.0 > AuroraIMG2-100M 10.80 > Surjo-Image-Preview 8.07 > Supra2-IMG 6.80 > AuroraIMG2-50M-Preview 6.00 > SD 2.1 5.2 > AuroraIMG-6M 2.21. By AM: 59.6 > 48.62 > 42.30 > 40.8 (SD 2.1) > 36.38 > 36.03 > 21.84.
- The claim "best reported GenEval 2 score under 1B parameters" is defensible only with the qualifier "among publicly reported results found as of November 2026", because the comparison set is five hobby/legacy models, no established efficient model (PixArt, SANA-0.6B, etc.) has been scored, resolutions differ (768px vs 256px), and no variance estimates exist. Established 0.6B models such as SANA-0.6B or PixArt-Sigma would plausibly score higher than SD 2.1 if anyone ran them, so the safest strengthening is to run one or two of them locally through the same harness.
- If the 333M model was fine-tuned on compositional synthetic data, the fair framing is that its peers trained on FLUX-Reason-6M (synthetic, reasoning-oriented) without benchmark-targeted data, per their cards.

### Gaps
- No GenEval 2 result exists for the obvious strong sub-1B candidates (SANA-0.6B, PixArt-alpha/Sigma 0.6B, SD 1.5, Nitro-E 304M, E-MMDiT 304M, SnapGen 0.38B, HDM), so "best under 1B" is a statement about what has been measured, not about what the models could score.
- Total-parameter (denoiser + text encoder + VAE) accounting is inconsistent across sources and could not be normalised from the cards alone for Surjo (text encoder count not given beyond the "230M" in its name).
