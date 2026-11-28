# Third-party-reported GenEval 2 (Soft-TIFA) scores, Dec 2025 - Nov 2026

Scope notes for the report writer:
- All numbers below are explicitly labelled GenEval 2 / GenEval2 / Soft-TIFA in the source. Original-GenEval numbers are excluded.
- "Self-reported" = the source's authors ran it for their own model. "Baseline" = a row for someone else's model in that source's table (re-run or copied; stated where known). Nothing found here is an independent reproduction of another party's claim.
- Scales differ by paper (0-100 vs 0-1). Values are copied as printed.
- arXiv HTML pages show the date of the latest version; the arXiv ID prefix (e.g. 2606 = June 2026) gives the original submission month.
- Research method: web search plus reading arXiv HTML pages via an extraction tool. Most pages were longer than the tool's 100k-character window, so appendices were often not read. Semantic Scholar's citation API returned HTTP 429, so there is NO systematic "cited by" sweep behind this list; it is what search surfaced.
- Reference values from the benchmark's own paper (given in the assignment, not re-verified here): SDXL 50.1 AM / 9.1 GM, SD3-medium 66.3 / 21.3, FLUX.1-dev 67.1 / 21.1, Qwen-Image 80.8 / 33.8, Gemini 2.5 Flash Image 82.8 / 44.6.

## Which papers cite arXiv 2512.16853 and report GenEval 2 numbers for their own or baseline models?

### Takeaway
About 13 third-party sources with GenEval 2 numbers were found (11 arXiv papers, 1 GitHub README mirroring a paper, 1 Hugging Face model card), almost all from academic or lab-research groups working on RL fine-tuning, agentic/inference-time harnesses, and unified models. Protocols are inconsistent: several papers do not say whether their "GenEval2" column is Soft-TIFA AM or GM, and several do not name the judge.

### Cited Findings

#### A. Sources using the standard metric with a stated Qwen3-VL-8B judge

**ELDiff (arXiv 2606.20924, submitted 18 Jun 2026; Pan, Ye, Dou, Ji, Li).** Fine-tuning method on Qwen-Image. Judge: Qwen3-VL-8B ("used as the VLM evaluator"). Resolution not stated; not stated whether baselines were re-run. Table 7: — [ELDiff arXiv HTML](https://arxiv.org/html/2606.20924)

| Model | Attribute | Count | Object | Position | Verb | Soft-TIFA AM | Soft-TIFA GM |
|---|---|---|---|---|---|---|---|
| Qwen-Image | 84.11 | 67.98 | 99.30 | 60.82 | 37.50 | 81.58 | 34.57 |
| ft. w. L_LDM | 84.33 | 68.47 | 99.46 | 60.93 | 38.07 | 81.90 | 35.11 |
| ft. w. TokenCom | 84.42 | 68.55 | 99.40 | 61.54 | 37.88 | 81.79 | 35.83 |
| ft. w. ELDiff (self-reported) | 85.41 | 70.67 | 99.58 | 61.97 | 39.40 | 83.13 | 37.94 |

**ComfyClaw (arXiv 2607.01709, 2 Jul 2026; Li, Liu et al., Univ. of Maryland / UPenn / Nvidia / Lehigh).** Agentic ComfyUI-workflow harness. Metric: Soft-TIFA GM, judge Qwen3-VL-8B-Instruct (Table 1 caption), 0-100 scale. An LLM agent writes/edits the workflow, so even "Base" rows are agent-dependent (prompt rewriting / workflow authoring is in the loop). Resolution not stated. — [ComfyClaw arXiv HTML](https://arxiv.org/html/2607.01709)

| Agent LLM | Image model | Base GM | ComfyClaw GM |
|---|---|---|---|
| claude-sonnet-4.5 | LongCat-Image | 31.31 | 54.76 |
| claude-sonnet-4.5 | Z-Image-Turbo | 41.88 | 62.01 |
| Qwen-3.6-35B-A3B | LongCat-Image | 30.40 | 47.08 |
| Qwen-3.6-35B-A3B | Z-Image-Turbo | 36.53 | 58.24 |
| Gemma-4-E4B-it | LongCat-Image | 16.41 | 21.94 |
| Gemma-4-E4B-it | Z-Image-Turbo | 32.76 | 36.21 |

**AuroraIMG2-100M model card (Hugging Face, AuroraAI-Research; card undated, citation year 2026).** Tiny models. 800 prompts, official evaluation code, Qwen3-VL-8B judge, 256x256, 50 Euler steps, CFG 4.0, one image per prompt, fixed seeds. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

| Model | Params | GM | AM | Status |
|---|---|---|---|---|
| AuroraIMG2-100M | 100.6M denoiser (+44.9M text encoder) | 10.80 | 48.62 | self-reported |
| AuroraIMG2-50M-Preview | 50M class | 6.00 | 36.03 | self-reported |
| Surjo-Image-Preview | 108.3M | 8.07 | 42.30 | copied from the Surjo model card, not re-run |
| Supra2-IMG | 104.1M | 6.80 | 36.38 | copied from the Surjo model card, not re-run |
| Stable Diffusion XL | 2.6B | 9.1 | 50.1 | matches original-paper values |
| Stable Diffusion 2.1 | 0.87B | 5.2 | 40.8 | reference row |
| Qwen-Image | - | 33.8 | 80.8 | cited from the GenEval 2 paper |

- AuroraIMG2-100M per-skill AM: Object 68.21, Attribute 56.34, Position 35.11, Count 33.26, Verb 3.18. Per-atomicity GM (3 to 10 atoms): 12.59, 20.71, 19.10, 12.23, 7.01, 6.35, 6.02, 2.38. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Per-skill AM for the other small models (50M-Preview / Supra2-IMG / Surjo-Image-Preview): Object 47.99 / 46.77 / 61.03; Attribute 49.03 / 43.56 / 45.80; Position 18.16 / 31.07 / 28.91; Count 17.52 / 22.14 / 22.30; Verb 0.22 / 1.51 / 2.03. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)

#### B. Sources reporting Soft-TIFA AM/GM, judge not confirmed in the text read

**CMO, "Correlation-Weighted Multi-Reward Optimization for Compositional Generation" (arXiv 2603.18528, submitted 19 Mar 2026; Wi, Kim, Kim, Korea University).** RL-style fine-tuning. Protocol: 10 images per prompt with different seeds across all benchmarks; judge for GenEval 2 not stated in the text read (Qwen3-VL-8B is named for ConceptMix). Paper does not say which rows were copied vs re-run. Table 3: — [CMO arXiv HTML](https://arxiv.org/html/2603.18528)

| Model | Soft-TIFA AM | Soft-TIFA GM |
|---|---|---|
| Janus | 52.9 | 11.0 |
| Show-o | 63.4 | 16.0 |
| HermesFlow | 63.5 | 16.1 |
| SD 2.1 | 40.8 | 5.2 |
| SDXL | 50.1 | 9.1 |
| SD3.5-M | 63.7 | 15.8 |
| FLUX.1-dev | 64.1 | 17.1 |
| IterComp | 53.0 | 8.5 |
| FlowGRPO | 70.9 | 21.8 |
| PrefGRPO | 70.3 | 23.0 |
| Qwen-Image | 80.0 | 31.4 |
| CMO (self-reported) | 80.0 | 34.0 |

**LatentUM (arXiv 2604.02097, submitted 2 Apr 2026; Jin, Zhou, Yang, Zhang, Liu, Zhu, Deng; SJTU / Tsinghua / UCSD; listed as NeurIPS 2026).** Unified model; columns labelled "TIFA_GM / TIFA_AM"; judge and resolution not stated; copied-vs-re-run not stated. LatentUM-Base is initialised from InternVL3.5-4B. Table 3: — [LatentUM arXiv HTML](https://arxiv.org/html/2604.02097)

| Model | GM | AM |
|---|---|---|
| Bagel + CoT | 23.1 | 70.9 |
| Janus Pro | 14.5 | 58.3 |
| BLIP3o 8B | 13.3 | 59.4 |
| LatentUM-Base (self-reported) | 21.4 | 68.1 |
| LatentUM Vis-Gen (self-reported; trained with self-reward) | 31.3 | 72.9 |

**EPIC (arXiv 2605.11722; Mun, Cho, Ok, POSTECH; v2 dated 4 Nov 2026).** Training-free inference-time control on FLUX.2-Klein-9B, 1024x1024, 4 steps, guidance 1.0, cap of 32 image-model executions. The in-loop agent MLLM is Qwen3-VL-32B; the judge used for the final Soft-TIFA scoring is not stated in the text read. Table 1: — [EPIC arXiv HTML](https://arxiv.org/html/2605.11722)

| Method | GM (%) | AM (%) | Image executions |
|---|---|---|---|
| FLUX.2-Klein-9B single-pass | 34.16 | 79.06 | 1.0 |
| Best-of-N + NVILA | 41.60 | 82.38 | 32.0 |
| T2I-Copilot | 36.56 | 81.19 | 1.24 |
| RAISE | 52.23 | 86.28 | 19.8 |
| EPIC (self-reported) | 71.46 | 90.25 | 13.6 |

- EPIC's parser audit found complete coverage for 781 of 800 GenEval2 prompts. — [EPIC arXiv HTML](https://arxiv.org/html/2605.11722)

**EvoGen-Harness (arXiv 2610.00383, 30 Sep 2026).** Agentic harness over frozen FLUX.1-dev. 0-1 scale; skill columns are Soft-TIFA AM, Overall is Soft-TIFA GM; official 800 prompts and "official Soft-TIFA aggregation protocol"; judge not named; resolution not stated. Table 1: — [EvoGen-Harness arXiv HTML](https://arxiv.org/html/2610.00383)

| Type | Method | Object | Attribute | Count | Position | Verb | Overall (GM) |
|---|---|---|---|---|---|---|---|
| T2I | FLUX.1-dev | 0.8754 | 0.6734 | 0.5311 | 0.3928 | 0.2150 | 0.2115 |
| T2I | Janus-Pro | 0.9102 | 0.7213 | 0.4834 | 0.5217 | 0.2056 | 0.1878 |
| T2I | Flow-GRPO | 0.9175 | 0.7438 | 0.6032 | 0.5233 | 0.2541 | 0.2198 |
| T2I | Qwen-Image | 0.9730 | 0.8412 | 0.6857 | 0.6083 | 0.3752 | 0.3483 |
| T2I | Z-Image | 0.9755 | 0.7851 | 0.6232 | 0.6041 | 0.2419 | 0.3034 |
| T2I | Nano Banana | 0.9722 | 0.8981 | 0.6830 | 0.7044 | 0.4532 | 0.4456 |
| Prompt opt. | NeuroPrompts | 0.8433 | 0.6421 | 0.5008 | 0.3712 | 0.2045 | 0.1976 |
| Prompt opt. | Promptist | 0.8533 | 0.6510 | 0.5122 | 0.3819 | 0.2134 | 0.2056 |
| Prompt opt. | BeautifulPrompt | 0.5713 | 0.4406 | 0.3567 | 0.2523 | 0.1432 | 0.1134 |
| Prompt opt. | VisualPrompter | 0.9321 | 0.7223 | 0.5614 | 0.4350 | 0.2412 | 0.2552 |
| Agentic | Idea2Img | 0.7114 | 0.4016 | 0.2450 | 0.1967 | 0.0145 | 0.0586 |
| Agentic | GenArtist | 0.6598 | 0.3813 | 0.2535 | 0.2516 | 0.0945 | 0.0556 |
| Agentic | ChatGen | 0.5274 | 0.3045 | 0.2011 | 0.1569 | 0.0269 | 0.0388 |
| Agentic | OctoT2I | 0.9429 | 0.7602 | 0.5381 | 0.5506 | 0.2099 | 0.2895 |
| Ours | EvoGen-Harness | 0.9799 | 0.9469 | 0.9053 | 0.6418 | 0.3851 | 0.7089 |

**Flow-DPPO (arXiv 2606.11025, June 2026; Ping, Zhou, Qi, Luo, Bo, Pang; Xi'an Jiaotong / Tencent Hunyuan / NUS; listed as NeurIPS 2026).** RL fine-tuning in which GenEval2 itself is the training reward. Score is Soft-TIFA GM on the official 800 prompts; training uses 20k synthetic prompts; judge not named in the text read; training at 512x512, 10 steps (SD3.5) / 14 steps (FLUX2-9B); main FLUX2-9B results without CFG. — [Flow-DPPO arXiv HTML](https://arxiv.org/html/2606.11025)

Pretrained baselines (GenEval2 GM): SD3.5-medium 12.4; FLUX2-klein-base-9B 25.4; FLUX.1-dev 23.3. — [Flow-DPPO arXiv HTML](https://arxiv.org/html/2606.11025)

Single-reward (GenEval2 only) results, Table 4 / Appendix G.4: — [Flow-DPPO arXiv HTML](https://arxiv.org/html/2606.11025)

| Method | SD3.5-medium | FLUX2-klein-base-9B | FLUX.1-dev |
|---|---|---|---|
| Flow-GRPO | 56.6 | 84.5 | 87.8 |
| Flow-CPS | 74.8 | 82.7 | 91.2 |
| GRPO-Guard | 85.8 | 82.8 | 87.6 |
| Diffusion-NFT | 64.5 | - | - |
| Flow-DPPO | 78.9 | 85.1 | 90.7 |
| Flow-DPPO + CPS | 84.1 | 92.6 | 91.6 |

Multi-reward results, Table 1: — [Flow-DPPO arXiv HTML](https://arxiv.org/html/2606.11025)

| Method | SD3.5-medium | FLUX2-klein-base-9B |
|---|---|---|
| Flow-GRPO | 39.9 | 46.8 |
| Flow-CPS | 44.6 | 47.1 |
| GRPO-Guard | 47.8 | 49.0 |
| Diffusion-NFT | 42.5 | 47.3 |
| Flow-DPPO | 48.1 | 57.7 |
| Flow-DPPO + CPS | 51.6 | 55.2 |

- With CFG 4.0 on FLUX2-9B, an aggregator lists Flow-DPPO+CPS 91.0, Flow-CPS 89.0, Flow-DPPO 87.4, GRPO-Guard 78.8, Flow-GRPO 54.6 (GM). These "+CFG" rows were not checked against the paper. — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)

**Context Unrolling in Omni Models (arXiv 2604.21921, 23 Apr 2026; Yang, Lin, ... Shi, Fan).** Metric called "Soft TIFA_GM"; judge not specified. Table 6: Qwen-Image 30.67; Z-Image 41.83; Flux 34.59; Omni (3B active, MoE; self-reported) 54.12. The "Flux" reference is listed as FLUX.2-klein-9B in the bibliography but the paper is ambiguous about which Flux was evaluated. Omni ablations in Table 2 range from 29.25 (baseline) up to 57.21 with oracle contexts; which context setting produced 54.12 is not stated. — [Context Unrolling arXiv HTML](https://arxiv.org/html/2604.21921)

**UniEvo-VL (arXiv 2609.38721; Wu, Xing, Wang, Hong, Li, Leskovec, Choi et al.; v2 dated 20 Nov 2026).** Self-distillation recipe; reports "Native Soft-TIFA GM" and "Atomic %"; judge for the GenEval2 metric not specified in the text read. — [UniEvo-VL arXiv HTML](https://arxiv.org/html/2609.38721)

| Model / setting | Native (GM) | Atomic (%) |
|---|---|---|
| Qwen-Image-2512 base | 32.58 | 81.69 |
| UniEvo-VL (Qwen critic) | 32.37 | 82.24 |
| UniEvo-VL (GPT5.6-Luna critic) | 35.53 | 83.18 |
| UniEvo-VL (verification) | 35.07 | 82.75 |
| Base, direct | 31.92 | 81.47 |
| Base + one reflection | 42.52 | 84.45 |
| UniEvo-VL, direct | 35.07 | 82.75 |
| UniEvo-VL + one reflection | 46.23 | 86.12 |

- Same paper, model labelled "Qwen-Image-2.1" (official GenEval2, 800 images, 6,012 checks, seeds 42/43/44): direct generation 13.30 ± 1.04 rising to 40.37 ± 0.89 after 150 updates; with one reflection 50.27 ± 1.43. — [UniEvo-VL arXiv HTML](https://arxiv.org/html/2609.38721)
- The base value differs across the paper's own tables and text (32.58, 31.92, 32.86, 32.97) without explanation. — [UniEvo-VL arXiv HTML](https://arxiv.org/html/2609.38721)

#### C. Sources with a "GenEval2" column whose metric is unspecified or non-standard

**RTDMD, "Reinforcing Few-step Generators via Reward-Tilted Distribution Matching" (arXiv 2605.26108; Huang, Zhou, Wang, Zhang, Zhang, Pang; Tencent Hunyuan / HKUST / Westlake).** Paper says "official setting"; the README says "Qwen3-VL Soft-TIFA"; neither says GM vs AM, and resolution for GenEval2 is not given (default 512). GenEval2 is evaluation-only here, not a training reward. 0-1 scale. — [RTDMD arXiv HTML](https://arxiv.org/html/2605.26108); [RTDMD GitHub README](https://github.com/Harahan/RTDMD)

| Model | Params | NFE | GenEval2 |
|---|---|---|---|
| FLUX.2 4B (teacher) | 4B | 50 | 0.2207 |
| FLUX.2 9B (teacher) | 9B | 50 | 0.3557 |
| Z-Image | 6B | 50 per README; "100-NFE" elsewhere | 0.3012 |
| Z-Image-Turbo | 6B | 4 | 0.3530 |
| FLUX.2 4B | 4B | 4 | 0.2403 |
| FLUX.2 9B | 9B | 4 | 0.3570 |
| Z-Image w/ TDM-R1 | 6B | 4 | 0.4073 |
| FLUX.2 4B w/ RTDMD (self-reported) | 4B | 4 | 0.2755 |

- The TDM-R1 paper itself (arXiv 2603.07700) reports only original GenEval, not GenEval 2; the 0.4073 figure is RTDMD's evaluation of the TDM-R1 Z-Image checkpoint. — [TDM-R1 arXiv HTML](https://arxiv.org/html/2603.07700)

**UNO, "Steering Visual Generation in Unified Multimodal Models with Understanding Supervision" (arXiv 2605.05781; Liu, Ni, Yue, Da, Yang, Zhang, Gai, Huang; Tsinghua / Kling AI Research).** Single "GenEval2" column; paper does not say whether it is AM, GM or something else; judge not stated. Asterisk = evaluated locally by the UNO authors; dagger = self-CoT. Table 2: — [UNO arXiv HTML](https://arxiv.org/html/2605.05781)

| Model | GenEval2 |
|---|---|
| SDXL | 45.3 |
| SD-3.5-Medium | 64.8* |
| SD-3.5-Large | 67.8 |
| FLUX.1-dev | 67.0 |
| Infinity | 61.2* |
| OmniGen2 | 67.4* |
| Janus | 53.7* |
| Janus-Pro-7B | 54.5* |
| Emu3-8B | 41.2* |
| OneCAT-3B | 60.7* |
| Janus-Flow | 42.7* |
| BLIP3-o-8B | 59.8* |
| UniWorld-V1 | 70.0* |
| BAGEL (self-CoT) | 71.7 |
| BAGEL + UNO (self-CoT; self-reported) | 75.1 |

- Table 8 of the same paper: Show-o 58.57, Show-o + UNO 61.26 on GenEval2. — [UNO arXiv HTML](https://arxiv.org/html/2605.05781)

**OmniHarness (arXiv 2609.16057; Beihang / CUHK / NUS; v2 dated 20 Nov 2026).** Agentic/symbolic-policy harness. Table 3, 0-100 scale; AM/GM not stated, judge not stated, backbone generator not stated in the text read. — [OmniHarness arXiv HTML](https://arxiv.org/html/2609.16057)

| Method | Object | Attribute | Count | Position | Verb | Overall |
|---|---|---|---|---|---|---|
| SDXL | 74.1 | 42.4 | 28.7 | 16.0 | 28.9 | 38.02 |
| SD3 | 87.0 | 65.5 | 49.9 | 41.0 | 46.7 | 58.02 |
| SD3.5-Large | 91.6 | 70.3 | 52.2 | 39.5 | 55.6 | 61.84 |
| FLUX.1-dev | 88.4 | 68.3 | 55.6 | 37.0 | 44.4 | 58.74 |
| Bagel + CoT | 92.9 | 75.9 | 55.6 | 50.6 | 57.8 | 66.56 |
| Qwen-Image | 99.1 | 85.6 | 70.3 | 60.2 | 71.1 | 77.26 |
| Gemini 2.5 Flash Image | 99.0 | 91.4 | 70.1 | 70.2 | 86.7 | 83.48 |
| SymbOmni | 95.0 | 83.6 | 74.8 | 68.8 | 64.5 | 77.34 |
| OmniHarness (self-reported) | 95.0 | 94.0 | 94.0 | 76.9 | 89.0 | 89.78 |

**PSP-DiT, "Panoptic Scene Program Diffusion Transformer" (arXiv 2609.31780; single author, C. Maduabuchi, William & Mary; v2 dated 5 Nov 2026).** "GE2 (x100)" reported on a "Rewritten prompt set", scored as single-sample prompt-level correctness with 4 images per prompt over 4 fixed seeds; metric and judge not identified. FLUX.1-dev 29.5; SD3.5-Large 19.0; SG-Adapter + SD3.5-Large 24.7; Ours-FlatText 32.8; PSP-DiT 38.2. Scaling runs: 0.5B @512: 28.9 (FlatText) / 33.6 (PSP-DiT); 1.0B @512: 32.8 / 38.2; 3.0B @1024: 34.7 / 41.5. The paper's parameter counts are internally inconsistent (12.8B / 13.4B in one table vs "1B trainable backbones" in another). — [PSP-DiT arXiv HTML](https://arxiv.org/html/2609.31780)

#### D. Aggregator
- A third-party leaderboard site (SOTA2) aggregates 89 GenEval 2 entries from the papers above (Flow-DPPO, CMO, LatentUM, ComfyClaw, UNO, RTDMD, Context Unrolling) and a second 4-row board from ELDiff. It mixes GM, AM and unspecified "Overall" columns on one page; every spot-checked value matched the primary paper. — [SOTA2 GenEval 2 leaderboard](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2); [SOTA2 component-accuracy board](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2-component-accuracy-and-soft-tifa-scores)
- The official GenEval2 GitHub repository has no leaderboard or results table and showed no model additions after release (3 commits, one open issue at time of reading). — [facebookresearch/GenEval2](https://github.com/facebookresearch/GenEval2)

#### E. Papers that cite GenEval 2 but report no GenEval 2 scores (checked)
- Qwen-Image-Flash (arXiv 2606.03746): no GenEval 2 or Soft-TIFA anywhere; uses T2I-Bench, Editing-Bench, Qwen-Image-Bench. — [Qwen-Image-Flash arXiv HTML](https://arxiv.org/html/2606.03746)
- Progressive Seed Pruning (arXiv 2607.21591, Caltech): cites GenEval 2 in references only; reports original GenEval. — [arXiv 2607.21591](https://arxiv.org/html/2607.21591)
- Scalable Question-Centric T2I Evaluation (arXiv 2608.24112, China Unicom): one descriptive line about GenEval 2, no scores. — [arXiv 2608.24112](https://arxiv.org/html/2608.24112)
- WeGenBench (arXiv 2606.20100): no mention of GenEval 2 in the portion read. — [WeGenBench arXiv HTML](https://arxiv.org/html/2606.20100)

### Inferences
- Parameter counts are rarely given in these tables; the only explicit ones are the Aurora-family models (50M-108M), FLUX.2 4B/9B, Z-Image 6B, Omni (3B active), BLIP3o 8B, Janus-Pro-7B, Emu3-8B, OneCAT-3B and PSP-DiT's scaling runs.
- UNO's unlabeled "GenEval2" column is probably Soft-TIFA AM: its FLUX.1-dev 67.0 is essentially the original paper's AM (67.1) and its BAGEL 71.7 is close to LatentUM's Bagel+CoT AM of 70.9. This is an inference, not stated in the paper; its SDXL value (45.3) does not match the original AM (50.1).
- RTDMD's unlabeled column is probably Soft-TIFA GM, since its FLUX.2 9B value (0.3557-0.3570) is close to EPIC's FLUX.2-Klein-9B GM (34.16) and Context Unrolling's "Flux" GM (34.59). Not stated in the paper.
- OmniHarness's "Overall" is neither AM nor GM: it equals the unweighted mean of the five skill columns (e.g. SDXL (74.1+42.4+28.7+16.0+28.9)/5 = 38.02; FLUX.1-dev = 58.74). Its numbers are therefore not comparable to Soft-TIFA AM/GM from other papers.
- The three sources with a confirmed Qwen3-VL-8B judge (ELDiff, ComfyClaw, Aurora card) are the only rows that can be treated as protocol-matched to the original benchmark, and even these do not state resolution (except Aurora).

### Gaps
- No systematic citation-graph sweep was possible (Semantic Scholar 429; Google Scholar not queried). There are likely more citing papers than the ones found.
- Appendices beyond the first ~100k characters of most arXiv HTML pages were not read; judge model and resolution details may exist there for CMO, LatentUM, EPIC, EvoGen-Harness, Flow-DPPO, UNO and OmniHarness.
- The Surjo-Image-Preview / Supra2-IMG model cards (the original source of those rows) could not be located by search.
- Per-atomicity breakdowns were found only for AuroraIMG2-100M; EPIC has them only as a figure.

## Do 2026 releases of the named major models report GenEval 2 numbers?

### Takeaway
No official release, model card, technical report or lab blog from a major image-model vendor was found reporting GenEval 2; every GenEval 2 number for FLUX.2, Z-Image, Qwen-Image and LongCat-Image comes from third-party papers using them as baselines or backbones. For most of the named models no GenEval 2 number was found at all.

### Cited Findings
Models from the checklist that DO have third-party GenEval 2 numbers:

| Model | Reported value(s) | Source |
|---|---|---|
| FLUX.2 klein 9B | GM 34.16 / AM 79.06 (1024px, 4 steps, guidance 1.0) | [EPIC](https://arxiv.org/html/2605.11722) |
| FLUX.2 9B | 0.3557 (50 NFE), 0.3570 (4 NFE), metric unlabeled | [RTDMD](https://arxiv.org/html/2605.26108) |
| FLUX2-klein-base-9B | GM 25.4 (RL-training setup, no CFG, 512px training res) | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| "Flux" (bibliography entry is FLUX.2-klein-9B; ambiguous) | GM 34.59 | [Context Unrolling](https://arxiv.org/html/2604.21921) |
| FLUX.2 4B | 0.2207 (50 NFE), 0.2403 (4 NFE), metric unlabeled | [RTDMD](https://arxiv.org/html/2605.26108) |
| Z-Image (6B) | 0.3012 (unlabeled); GM 0.3034; GM 41.83 | [RTDMD](https://arxiv.org/html/2605.26108); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [Context Unrolling](https://arxiv.org/html/2604.21921) |
| Z-Image-Turbo (6B, 4 NFE) | 0.3530 (unlabeled); GM 41.88 / 36.53 / 32.76 depending on the agent LLM writing the workflow | [RTDMD](https://arxiv.org/html/2605.26108); [ComfyClaw](https://arxiv.org/html/2607.01709) |
| LongCat-Image | GM 31.31 / 30.40 / 16.41 depending on agent LLM | [ComfyClaw](https://arxiv.org/html/2607.01709) |
| Qwen-Image (original) | AM 81.58 / GM 34.57; AM 80.0 / GM 31.4; GM 0.3483; GM 30.67 | [ELDiff](https://arxiv.org/html/2606.20924); [CMO](https://arxiv.org/html/2603.18528); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [Context Unrolling](https://arxiv.org/html/2604.21921) |
| Qwen-Image-2512 | GM 32.58 / atomic 81.69 (base) | [UniEvo-VL](https://arxiv.org/html/2609.38721) |
| "Qwen-Image-2.1" (name as printed) | GM 13.30 ± 1.04 direct, before training | [UniEvo-VL](https://arxiv.org/html/2609.38721) |
| Janus-Pro | AM 58.3 / GM 14.5; GM 0.1878; 54.5 (unlabeled, 7B) | [LatentUM](https://arxiv.org/html/2604.02097); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [UNO](https://arxiv.org/html/2605.05781) |
| BAGEL (+CoT) | AM 70.9 / GM 23.1; 71.7 (unlabeled, self-CoT) | [LatentUM](https://arxiv.org/html/2604.02097); [UNO](https://arxiv.org/html/2605.05781) |
| BLIP3-o 8B | AM 59.4 / GM 13.3; 59.8 (unlabeled) | [LatentUM](https://arxiv.org/html/2604.02097); [UNO](https://arxiv.org/html/2605.05781) |
| Show-o | AM 63.4 / GM 16.0; 58.57 (unlabeled) | [CMO](https://arxiv.org/html/2603.18528); [UNO](https://arxiv.org/html/2605.05781) |
| OmniGen2, Infinity, UniWorld-V1, Emu3-8B, OneCAT-3B, Janus, Janus-Flow | 67.4, 61.2, 70.0, 41.2, 60.7, 53.7, 42.7 (all unlabeled metric, locally evaluated by UNO authors) | [UNO](https://arxiv.org/html/2605.05781) |
| Nano Banana (Gemini 2.5 Flash Image) | GM 0.4456 with per-skill AM; Overall 83.48 (non-standard mean) | [EvoGen-Harness](https://arxiv.org/html/2610.00383); [OmniHarness](https://arxiv.org/html/2609.16057) |

- The Qwen team's own 2026 distillation paper (Qwen-Image-Flash) does not use GenEval 2 at all. — [Qwen-Image-Flash arXiv HTML](https://arxiv.org/html/2606.03746)
- The TDM-R1 paper, which scales to Z-Image, reports only original GenEval. — [TDM-R1 arXiv HTML](https://arxiv.org/html/2603.07700)

### Inferences
- GenEval 2 uptake through November 2026 is concentrated in academic method papers (RL fine-tuning, agentic harnesses, unified models); vendors appear not to have adopted it as a headline metric. This rests on absence of search hits, not on an exhaustive read of every vendor's release notes.
- Because agentic papers let an LLM write the prompt or workflow, their "base" rows for Z-Image-Turbo and LongCat-Image are not clean single-pass model scores.

### Gaps
- No GenEval 2 number was found for: FLUX.2 dev (the 32B model), Qwen-Image 2.0 / Lightning / Edit, HunyuanImage 3.0, Seedream 4 / 4.5 / 5, GPT-Image-1.5 / GPT-Image-2, Gemini 3 image / Nano Banana Pro, Imagen 4, Ideogram, HiDream, Lumina-DiMOO / Lumina-Image, SANA-1.5 / SANA-Sprint / SANA 2, PixArt, Show-o2, BLIP3o-NEXT, Emu3.5, MMaDA, NextStep-1, GLM-Image, Ovis-Image, Kandinsky 5, Chroma. Individual model cards and GitHub READMEs for these were NOT opened one by one; the claim is "no search hit", not "verified absent".
- Whether "Qwen-Image-2.1" in UniEvo-VL is an official release name or a typo could not be determined.

## Do different papers' numbers for the same baseline agree with the original paper?

### Takeaway
Agreement is good only where numbers were evidently copied; re-run baselines scatter widely. FLUX.1-dev's GM ranges from 17.1 to 29.5 (original 21.1) and Z-Image's GM from about 30 to 41.8 across papers, so cross-paper comparison of GM values within a few points is not meaningful.

### Cited Findings

| Baseline | Original paper (AM / GM) | Third-party values | Sources |
|---|---|---|---|
| SDXL | 50.1 / 9.1 | 50.1 / 9.1 (CMO; Aurora card) — exact match; 45.3 unlabeled (UNO); "Overall" 38.02 non-standard (OmniHarness) | [CMO](https://arxiv.org/html/2603.18528); [Aurora card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M); [UNO](https://arxiv.org/html/2605.05781); [OmniHarness](https://arxiv.org/html/2609.16057) |
| SD3 / SD3.5 medium | 66.3 / 21.3 (SD3-medium) | SD3.5-M 63.7 / 15.8 (CMO); SD3.5-medium GM 12.4 (Flow-DPPO); SD-3.5-Medium 64.8 unlabeled (UNO); "SD3" Overall 58.02 non-standard (OmniHarness) | [CMO](https://arxiv.org/html/2603.18528); [Flow-DPPO](https://arxiv.org/html/2606.11025); [UNO](https://arxiv.org/html/2605.05781); [OmniHarness](https://arxiv.org/html/2609.16057) |
| FLUX.1-dev | 67.1 / 21.1 | 64.1 / 17.1 (CMO); GM 0.2115 (EvoGen-Harness); GM 23.3 (Flow-DPPO); 67.0 unlabeled (UNO); 29.5 on rewritten prompts (PSP-DiT); Overall 58.74 non-standard (OmniHarness) | [CMO](https://arxiv.org/html/2603.18528); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [Flow-DPPO](https://arxiv.org/html/2606.11025); [UNO](https://arxiv.org/html/2605.05781); [PSP-DiT](https://arxiv.org/html/2609.31780); [OmniHarness](https://arxiv.org/html/2609.16057) |
| Qwen-Image | 80.8 / 33.8 | 81.58 / 34.57 (ELDiff, Qwen3-VL-8B); 80.0 / 31.4 (CMO); GM 0.3483 (EvoGen-Harness); GM 30.67 (Context Unrolling); 80.8 / 33.8 copied (Aurora card); Overall 77.26 non-standard (OmniHarness) | [ELDiff](https://arxiv.org/html/2606.20924); [CMO](https://arxiv.org/html/2603.18528); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [Context Unrolling](https://arxiv.org/html/2604.21921); [Aurora card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M); [OmniHarness](https://arxiv.org/html/2609.16057) |
| Gemini 2.5 Flash Image | 82.8 / 44.6 | "Nano Banana" GM 0.4456 (EvoGen-Harness); Overall 83.48 non-standard (OmniHarness) | [EvoGen-Harness](https://arxiv.org/html/2610.00383); [OmniHarness](https://arxiv.org/html/2609.16057) |

Baselines not in the original list but reported by several third parties:
- Z-Image: 0.3012 (RTDMD, unlabeled), GM 0.3034 (EvoGen-Harness), GM 41.83 (Context Unrolling) — an 11-point spread. — [RTDMD](https://arxiv.org/html/2605.26108); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [Context Unrolling](https://arxiv.org/html/2604.21921)
- FLUX.2 klein 9B: GM 34.16 (EPIC, 1024px/4 steps), 0.3557-0.3570 (RTDMD), GM 34.59 (Context Unrolling "Flux"), but GM 25.4 for FLUX2-klein-base-9B in Flow-DPPO's no-CFG RL setup. — [EPIC](https://arxiv.org/html/2605.11722); [RTDMD](https://arxiv.org/html/2605.26108); [Context Unrolling](https://arxiv.org/html/2604.21921); [Flow-DPPO](https://arxiv.org/html/2606.11025)
- Janus-Pro: GM 14.5 (LatentUM) vs GM 0.1878 (EvoGen-Harness). — [LatentUM](https://arxiv.org/html/2604.02097); [EvoGen-Harness](https://arxiv.org/html/2610.00383)
- Flow-GRPO (a fine-tune, base differs by paper): 70.9 / 21.8 (CMO) vs GM 0.2198 (EvoGen-Harness). — [CMO](https://arxiv.org/html/2603.18528); [EvoGen-Harness](https://arxiv.org/html/2610.00383)
- Qwen-Image "Verb" skill: 37.50 (ELDiff) and 0.3752 (EvoGen-Harness) agree with each other, while OmniHarness prints 71.1 for the same model and skill. — [ELDiff](https://arxiv.org/html/2606.20924); [EvoGen-Harness](https://arxiv.org/html/2610.00383); [OmniHarness](https://arxiv.org/html/2609.16057)
- A search snippet of the original paper says Qwen-Image achieves "61.1% accuracy on each" of spatial and transitive-verb relations (not re-verified against the paper's tables). — [GenEval 2 paper](https://arxiv.org/pdf/2512.16853)

### Inferences
- Exact matches (SDXL 50.1/9.1 in CMO and Aurora; FLUX.1-dev 0.2115 and Nano Banana 0.4456 in EvoGen-Harness) are almost certainly copied from the original paper rather than re-run; none of the papers says so explicitly.
- Likely causes of the discrepancies, none confirmed by the papers themselves: (1) images per prompt and seeds (CMO uses 10 images per prompt; the official repo's input format implies one); (2) resolution and step count (Flow-DPPO trains/evaluates around 512px with 10-14 steps and no CFG, EPIC uses 1024px/4 steps); (3) CFG on or off; (4) GM is a geometric mean over atoms and so is very sensitive to a single low-probability atom, amplifying seed and sampler noise far more than AM; (5) possibly different judge checkpoints or quantisation where the judge is not named; (6) prompt rewriting (PSP-DiT explicitly uses a rewritten prompt set; ComfyClaw's base rows go through an LLM agent).
- AM values are much more stable than GM across papers (Qwen-Image AM 80.0-81.58 vs GM 30.67-34.57), so AM is the safer number for cross-paper comparison.
- OmniHarness's per-skill "Verb" numbers are roughly double the Soft-TIFA verb scores in ELDiff and EvoGen-Harness; they may be human-eval or hard-accuracy figures taken from the original paper rather than Soft-TIFA, but the paper does not say.

### Gaps
- No third-party source was found that re-runs SD3-medium (as opposed to SD3.5-M) or Gemini 2.5 Flash Image under a stated protocol.
- The original paper's per-skill table was not re-read here, so it could not be confirmed which third-party per-skill rows are copies.
- No paper found performs an explicit reproducibility study of GenEval 2 baselines (variance across seeds, resolution or judge quantisation), apart from UniEvo-VL's ± values over three seeds.

## What are the highest scores reported anywhere, and by what method?

### Takeaway
The highest number found is 92.6 Soft-TIFA GM for FLUX2-klein-base-9B fine-tuned with Flow-DPPO + CPS, but that model was trained with the GenEval2 score itself as the RL reward. Without reward training, the best results come from inference-time/agentic systems (about 71 GM); the best single-pass, non-reward-trained model scores are in the 42-54 GM range.

### Cited Findings
Ranked by Soft-TIFA GM (only rows where the metric is stated as GM):

| Rank | System | GM | Method class | Source |
|---|---|---|---|---|
| 1 | Flow-DPPO + CPS on FLUX2-klein-base-9B | 92.6 | RL fine-tune, GenEval2 as sole training reward; evaluated on official 800 prompts, trained on 20k synthetic prompts | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| 2 | Flow-DPPO + CPS on FLUX.1-dev | 91.6 | same | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| 3 | Flow-CPS on FLUX.1-dev | 91.2 | same | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| - | GRPO-Guard on SD3.5-medium | 85.8 | same (2.5B-class model, from a 12.4 base) | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| - | EPIC on FLUX.2-Klein-9B | 71.46 (AM 90.25) | training-free inference-time control, avg 13.6 image executions, Qwen3-VL-32B in the loop | [EPIC](https://arxiv.org/html/2605.11722) |
| - | EvoGen-Harness on FLUX.1-dev | 0.7089 | evolved agentic harness (GPT-4.1 for edits, OWLv2 + NVILA verifier) | [EvoGen-Harness](https://arxiv.org/html/2610.00383) |
| - | ComfyClaw, claude-sonnet-4.5 + Z-Image-Turbo | 62.01 | agentic workflow evolution | [ComfyClaw](https://arxiv.org/html/2607.01709) |
| - | Flow-DPPO on FLUX2-klein-base-9B, multi-reward | 57.7 | RL with GenEval2 as one of several rewards | [Flow-DPPO](https://arxiv.org/html/2606.11025) |
| - | Omni (3B active MoE) | 54.12 | unified model; context setting unclear | [Context Unrolling](https://arxiv.org/html/2604.21921) |
| - | RAISE on FLUX.2-Klein-9B | 52.23 | inference-time agent baseline | [EPIC](https://arxiv.org/html/2605.11722) |
| - | "Qwen-Image-2.1" + UniEvo-VL + one reflection | 50.27 ± 1.43 | self-distillation plus reflection step | [UniEvo-VL](https://arxiv.org/html/2609.38721) |
| - | Nano Banana (Gemini 2.5 Flash Image) | 0.4456 | single-pass commercial model (value matches original paper) | [EvoGen-Harness](https://arxiv.org/html/2610.00383) |
| - | Z-Image-Turbo "base" via claude-sonnet-4.5 agent | 41.88 | single generation, agent-authored workflow | [ComfyClaw](https://arxiv.org/html/2607.01709) |
| - | Z-Image | 41.83 | single-pass open model | [Context Unrolling](https://arxiv.org/html/2604.21921) |

- Highest Soft-TIFA AM found: 90.25 (EPIC); highest for a fine-tuned single-pass model without GenEval2 reward: 83.13 (ELDiff on Qwen-Image). — [EPIC](https://arxiv.org/html/2605.11722); [ELDiff](https://arxiv.org/html/2606.20924)
- OmniHarness reports an "Overall" of 89.78, but that is a mean of five skill scores, not AM or GM. — [OmniHarness](https://arxiv.org/html/2609.16057)
- Best-of-32 sampling with an NVILA selector lifts FLUX.2-Klein-9B only from 34.16 to 41.60 GM, versus 71.46 for EPIC with fewer executions. — [EPIC](https://arxiv.org/html/2605.11722)
- A single reflection step adds about 10.6-11.2 GM points on Qwen-Image-2512 (31.92 to 42.52; 35.07 to 46.23). — [UniEvo-VL](https://arxiv.org/html/2609.38721)

### Inferences
- Method class dominates base-model quality on this benchmark: reward-trained (85-93) > agentic / inference-time search (55-71) > single-pass frontier models (31-45) > mid-size open models (15-25) > sub-200M models (6-11).
- A 2.5B-class SD3.5-medium reaching 85.8 GM after RL against the metric, versus 44.6 for Gemini 2.5 Flash Image, indicates the top of the table measures optimisation against the Soft-TIFA judge and template distribution more than general compositional ability. Flow-DPPO's own out-of-domain columns (e.g. GRPO-Guard on FLUX2-9B dropping OOD PickScore to 18.45, which the authors treat as forgetting) support reading these as in-domain numbers.
- For a small or mid-size model, the realistic single-pass comparison band from third-party data is: SDXL 9.1, SD3.5-M 12.4-15.8, FLUX.1-dev 17.1-23.3, FLUX.2 4B about 22-24, FLUX.2 9B about 25-36, Z-Image about 30-42, Qwen-Image about 31-35 GM.

### Gaps
- Whether the judge used to score Flow-DPPO's 92.6 is the same checkpoint used as the training reward is not stated in the text read (it very likely is, but unconfirmed).
- No third-party GenEval 2 numbers were found for the strongest 2026 closed models (GPT-Image-2, Nano Banana Pro, Seedream 5), so the true single-pass ceiling is unknown.
- No human-evaluation check of any of the above-70 GM systems was found.

## Any criticism or analyses of GenEval 2 (judge bias, contamination, saturation)?

### Takeaway
No paper dedicated to criticising or auditing GenEval 2 was found; citing papers treat it as the harder, drift-resistant replacement for GenEval. The available critical signal is indirect: a known judge strictness on verbs, heavy protocol under-specification in citing papers, and the demonstration that the metric can be driven above 90 GM by training on it.

### Cited Findings
- The AuroraIMG2 model card relays that the GenEval 2 authors themselves note the VQA judge is stricter than human annotators on "verb" prompts; verb AM is 0.22-3.18 for the four sub-110M models listed there. — [AuroraIMG2-100M model card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)
- Verb is the lowest skill for every model in EvoGen-Harness's table, including Nano Banana (0.4532) and Qwen-Image (0.3752). — [EvoGen-Harness](https://arxiv.org/html/2610.00383)
- Flow-DPPO uses GenEval2 Soft-TIFA GM as an RL reward and reaches 84-93 GM on the official prompts across three backbones, from 12.4-25.4 bases. — [Flow-DPPO](https://arxiv.org/html/2606.11025)
- A secondary summary of the original paper states Soft-TIFA mitigates "though not eliminat[es]" benchmark drift. — [Emergent Mind topic page](https://www.emergentmind.com/topics/geneval-2)
- A blog comparison of DSG, PSG-Score and Soft-TIFA notes Soft-TIFA works cleanly on GenEval 2 because atoms are predefined, prompts templated and question generation deterministic, and that question-answering metrics in general depend on the VLM answering questions about the image. This is a general observation, not a GenEval 2-specific audit. — [Medium post](https://medium.com/@shujuanhuang/the-trinity-of-atomic-faithfulness-dsg-psg-and-soft-tifa-3c4557b12c5b)
- UniEvo-VL frames GenEval2 positively: introduced to address saturation and evaluator drift on GenEval, and using it reduces reliance on the heavily reused GenEval benchmark and possible contamination. — [UniEvo-VL](https://arxiv.org/html/2609.38721)
- ComfyClaw says GenEval 2 is "scored with the atom-level Soft-TIFA VQA judge to avoid saturation in the original GenEval". — [ComfyClaw](https://arxiv.org/html/2607.01709)
- EPIC notes the metrics are estimates aggregating per-requirement correct-answer probabilities rather than direct pass/fail counts, and that its own parser fully covered only 781 of 800 prompts. — [EPIC](https://arxiv.org/html/2605.11722)
- The official repository has no leaderboard and no documented limitations section. — [facebookresearch/GenEval2](https://github.com/facebookresearch/GenEval2)

### Inferences
- The most concrete practical weakness visible from third-party use is reproducibility: of roughly a dozen citing papers, only three name the Qwen3-VL-8B judge, several do not say AM vs GM, and re-run baselines disagree by up to about 10 GM points. The benchmark has no canonical leaderboard to anchor these.
- Reward-trained results above 90 GM suggest the benchmark is already "saturable" by optimisation against its judge and templates, even though single-pass frontier models remain below 50 GM. Whether those gains transfer to human-judged compositional quality is untested in the sources found.
- Verb scores near zero for small models combined with the stated judge strictness mean GM for weak models is dominated by verb atoms; GM comparisons among small models partly reflect how many prompts contain verbs they fail outright.
- Templated prompts with a fixed vocabulary make it easy to synthesise in-distribution training prompts (as Flow-DPPO's 20k synthetic prompts show), which is a contamination-by-construction risk distinct from test-set leakage.

### Gaps
- No independent study was found of Qwen3-VL-8B judge bias (e.g. style, resolution or small-object sensitivity), of judge agreement with humans on post-2025 models, or of drift when swapping the judge for a newer VLM.
- No source was found discussing test-prompt contamination of GenEval 2 in model training data.
- The original paper's own limitations section was not re-read for this note; the verb-strictness remark is second-hand via a model card.
- Reddit, X and OpenReview discussion threads were not searched.
