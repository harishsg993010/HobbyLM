# HobbyLM lands between SDXL and SD3

HobbyLM-Image v2 (333M DiT, Soft-TIFA AM 59.55 / GM 15.99 at 768px) ranks about **26th of 38 single-pass entries** with a stated GenEval 2 GM, and first among models under 1.5B parameters whose size the sources state. It sits above SDXL (50.1 / 9.1) and below SD3-medium (66.3 / 21.3) in the benchmark authors' own table, and is level on GM with three multi-billion-parameter systems measured by third parties: Show-o (16.0), HermesFlow (16.1) and SD3.5-medium (15.8). On AM it trails those three by about 4 points, so the GM tie is the flattering half of the picture. The benchmark authors have published scores for only eight models and have added none since December 2025; every other number comes from about a dozen third-party papers and five hobby model cards, most of which do not confirm the judge, the settings, or even whether the column is AM or GM. Re-run baselines disagree by up to 11 GM points for the same model, and the only published seed spread is about ±1 GM, so HobbyLM's position is firm to within a band (GM 14-18), not to a rank. Everything above GM 55 is either trained with the benchmark as its reward or uses inference-time search, and should not be read as the same kind of number. One caveat is specific to HobbyLM: its training mix contains compositional synthetic data with benchmark-style prompts, which none of its small-model peers report using.

## Eight official scores, over a hundred third-party ones, no leaderboard

The benchmark paper exists only as arXiv v1 of 18 December 2025, and its Table 4 is the sole author-published list of Soft-TIFA scores: SD 2.1, SDXL, SD3-medium, SD3.5-large, FLUX.1-dev, Bagel with chain-of-thought, Qwen-Image and Gemini 2.5 Flash Image, all without prompt rewriting ([GenEval 2 paper](https://arxiv.org/html/2512.16853v1)). The official repository has three commits, the last on 8 January 2026, and holds no results table, leaderboard or submission process ([GenEval2 repo](https://github.com/facebookresearch/GenEval2)). **Every score for FLUX.2, Z-Image, LongCat-Image, Janus, Show-o, BLIP3-o and all small models is therefore third-party or self-reported.** No vendor release, model card or lab blog for a 2026 flagship model was found reporting GenEval 2.

The protocol that defines a "matched" number is narrow. The official script scores one image per prompt on all 800 prompts, asks Qwen3-VL-8B-Instruct one question per atom, takes the probability of the correct first token, and averages per prompt arithmetically (AM) or geometrically (GM) before averaging over prompts; the README pins `transformers==4.57.0` ([evaluation.py at a6e82d2](https://github.com/facebookresearch/GenEval2/blob/a6e82d2/evaluation.py)). The authors name no single headline metric, but GM has the highest agreement with human prompt-level labels (AUROC 94.5 against 93.0 for AM) and is the README's example, which is why the table below sorts on it ([GenEval 2 paper](https://arxiv.org/html/2512.16853v1)). The paper gives no resolution, step count, CFG, seed or model size for any of its eight models, and reports no seed variance or confidence interval.

HobbyLM's own numbers follow that protocol exactly: official code at commit `a6e82d2`, 800 prompts, one image per prompt, 50 Euler steps, CFG 4.5, no prompt rewriting (project improvement log, 22 November 2026). They are self-run and have not been reproduced by anyone else.

## The combined table: every reported score, sorted by GM

The flag column uses five codes. **P** is protocol-matched single-pass: one generation per prompt and a stated Qwen3-VL-8B judge, or the official paper itself. **U** is single-pass with the judge or settings unconfirmed in the text that was read. **S** is inference-time search, agentic control, reflection or prompt rewriting. **R** is trained with GenEval 2 as a reward. **N** is a non-standard or unlabelled metric. Values printed on a 0-1 scale at source are multiplied by 100. A model with several sources appears once, at the official value where one exists and otherwise at the highest value that names it unambiguously, with the range in the same cell. Reward-trained rows from one paper are grouped by backbone with every individual score listed. Rows without a stated GM follow in a second block. A dagger marks a commonly published model size that no GenEval 2 source states and that this research did not verify.

| Model or system | Params | AM | GM | Source | Flag and notes |
|---|---|---|---|---|---|
| FLUX2-klein-base-9B, RL-tuned, GenEval 2 as sole reward | 9B | n/a | **82.7-92.6** | Third-party paper ([Flow-DPPO](https://arxiv.org/html/2606.11025)) | R. Flow-DPPO + CPS 92.6, Flow-DPPO 85.1, Flow-GRPO 84.5, GRPO-Guard 82.8, Flow-CPS 82.7. Base model 25.4. Judge not named |
| FLUX.1-dev, RL-tuned, GenEval 2 as sole reward | 12B | n/a | **87.6-91.6** | Third-party paper ([Flow-DPPO](https://arxiv.org/html/2606.11025)) | R. Flow-DPPO + CPS 91.6, Flow-CPS 91.2, Flow-DPPO 90.7, Flow-GRPO 87.8, GRPO-Guard 87.6. Base 23.3 |
| SD3.5-medium, RL-tuned, GenEval 2 as sole reward | 2.5B-class | n/a | **56.6-85.8** | Third-party paper ([Flow-DPPO](https://arxiv.org/html/2606.11025)) | R. GRPO-Guard 85.8, Flow-DPPO + CPS 84.1, Flow-DPPO 78.9, Flow-CPS 74.8, Diffusion-NFT 64.5, Flow-GRPO 56.6. Base 12.4 |
| EPIC on FLUX.2-Klein-9B | 9B | 90.25 | 71.46 | Third-party paper ([EPIC](https://arxiv.org/html/2605.11722)) | S. Average 13.6 image executions, Qwen3-VL-32B in the loop; final judge not stated |
| EvoGen-Harness on FLUX.1-dev | 12B | n/a | 70.89 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Evolved agentic harness; judge not named |
| ComfyClaw, claude-sonnet-4.5 + Z-Image-Turbo | 6B | n/a | 62.01 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S. Qwen3-VL-8B-Instruct judge |
| ComfyClaw, Qwen-3.6-35B-A3B + Z-Image-Turbo | 6B | n/a | 58.24 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S |
| FLUX2-klein-base-9B, RL-tuned, GenEval 2 as one of several rewards | 9B | n/a | **46.8-57.7** | Third-party paper ([Flow-DPPO](https://arxiv.org/html/2606.11025)) | R. Flow-DPPO 57.7, Flow-DPPO + CPS 55.2, GRPO-Guard 49.0, Diffusion-NFT 47.3, Flow-CPS 47.1, Flow-GRPO 46.8 |
| ComfyClaw, claude-sonnet-4.5 + LongCat-Image | not stated | n/a | 54.76 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S |
| Omni (unified MoE model) | 3B active | n/a | 54.12 | Third-party paper, self-reported ([Context Unrolling](https://arxiv.org/html/2604.21921)) | U. Judge not specified; ablations run 29.25 to 57.21 and the context setting behind 54.12 is not stated |
| RAISE on FLUX.2-Klein-9B | 9B | 86.28 | 52.23 | Third-party paper ([EPIC](https://arxiv.org/html/2605.11722)) | S. 19.8 image executions |
| SD3.5-medium, RL-tuned, GenEval 2 as one of several rewards | 2.5B-class | n/a | **39.9-51.6** | Third-party paper ([Flow-DPPO](https://arxiv.org/html/2606.11025)) | R. Flow-DPPO + CPS 51.6, Flow-DPPO 48.1, GRPO-Guard 47.8, Flow-CPS 44.6, Diffusion-NFT 42.5, Flow-GRPO 39.9 |
| "Qwen-Image-2.1" + UniEvo-VL + one reflection | not stated | n/a | 50.27 ± 1.43 | Third-party paper ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | S. Three seeds; model name as printed, not confirmed as an official release |
| ComfyClaw, Qwen-3.6-35B-A3B + LongCat-Image | not stated | n/a | 47.08 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S |
| UniEvo-VL on Qwen-Image-2512 + one reflection | not stated | 86.12 | 46.23 | Third-party paper ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | S. Judge not specified |
| **Gemini 2.5 Flash Image** ("Nano Banana") | not disclosed | 82.8 | 44.6 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P. EvoGen-Harness prints 44.56, evidently the same figure |
| Qwen-Image-2512 base + one reflection | not stated | 84.45 | 42.52 | Third-party paper ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | S |
| Z-Image-Turbo (4 steps) | 6B | n/a | 41.88 (range 32.76-41.88) | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | U. "Base" rows still pass through an LLM agent that writes the workflow: 41.88, 36.53 and 32.76 for three agent LLMs. RTDMD prints 35.30, metric unlabelled |
| Z-Image | 6B | n/a | 41.83 (range 30.34-41.83) | Third-party papers ([Context Unrolling](https://arxiv.org/html/2604.21921), [EvoGen-Harness](https://arxiv.org/html/2610.00383)) | U. 41.83 vs 30.34 in two papers, neither naming the judge; RTDMD prints 30.12, metric unlabelled |
| Best-of-32 + NVILA selector on FLUX.2-Klein-9B | 9B | 82.38 | 41.60 | Third-party paper ([EPIC](https://arxiv.org/html/2605.11722)) | S. 32 image executions |
| "Qwen-Image-2.1" after 150 UniEvo-VL updates, direct | not stated | n/a | 40.37 ± 0.89 | Third-party paper, self-reported ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | U. Self-distillation with a VLM critic; judge not specified |
| Qwen-Image + ELDiff fine-tune | not stated | 83.13 | 37.94 | Third-party paper, self-reported ([ELDiff](https://arxiv.org/html/2606.20924)) | P. Qwen3-VL-8B judge stated; resolution not stated. Highest AM for a single-pass model without benchmark reward |
| T2I-Copilot on FLUX.2-Klein-9B | 9B | 81.19 | 36.56 | Third-party paper ([EPIC](https://arxiv.org/html/2605.11722)) | S. 1.24 image executions |
| ComfyClaw, Gemma-4-E4B-it + Z-Image-Turbo | 6B | n/a | 36.21 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S |
| Qwen-Image + TokenCom fine-tune | not stated | 81.79 | 35.83 | Third-party paper ([ELDiff](https://arxiv.org/html/2606.20924)) | P |
| UniEvo-VL on Qwen-Image-2512, direct | not stated | 82.24-83.18 | 32.37-35.53 | Third-party paper, self-reported ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | U. Three critic settings: 35.53, 35.07, 32.37 |
| Qwen-Image + L_LDM fine-tune | not stated | 81.90 | 35.11 | Third-party paper ([ELDiff](https://arxiv.org/html/2606.20924)) | P |
| FLUX.2 klein 9B, single pass | 9B | 79.06 | 34.16 (range 25.4-34.59) | Third-party papers ([EPIC](https://arxiv.org/html/2605.11722), [Flow-DPPO](https://arxiv.org/html/2606.11025), [Context Unrolling](https://arxiv.org/html/2604.21921)) | U. 34.16 at 1024px, 4 steps; 34.59 for an ambiguously named "Flux"; 25.4 for the base variant without CFG in an RL setup. RTDMD prints 35.57 and 35.70, metric unlabelled |
| CMO (multi-reward fine-tune of Qwen-Image) | not stated | 80.0 | 34.0 | Third-party paper, self-reported ([CMO](https://arxiv.org/html/2603.18528)) | U. 10 images per prompt; GenEval 2 judge not stated; whether GenEval 2 is among its rewards is not stated in the text read |
| **Qwen-Image** | 20B† | 80.8 (range 80.0-81.58) | 33.8 (range 30.67-34.83) | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P for the official value. Re-runs: 34.57 ([ELDiff](https://arxiv.org/html/2606.20924)), 34.83 ([EvoGen-Harness](https://arxiv.org/html/2610.00383)), 31.4 ([CMO](https://arxiv.org/html/2603.18528)), 30.67 ([Context Unrolling](https://arxiv.org/html/2604.21921)) |
| Qwen-Image-2512 base | not stated | 81.69 | 32.58 (range 31.92-32.97) | Third-party paper ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | U. The base value varies across the paper's own tables without explanation |
| LongCat-Image | not stated | n/a | 31.31 (range 16.41-31.31) | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | U. Agent-authored workflow: 31.31, 30.40 and 16.41 for three agent LLMs |
| LatentUM Vis-Gen | not stated | 72.9 | 31.3 | Third-party paper, self-reported ([LatentUM](https://arxiv.org/html/2604.02097)) | U. Trained with self-reward; judge and resolution not stated |
| OctoT2I | not stated | n/a | 28.95 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Agentic baseline; base generator not stated in the text read |
| VisualPrompter | not stated | n/a | 25.52 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Prompt optimiser |
| **Bagel + CoT** | not stated | 70.9 | 23.1 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P. Thinking enabled, as the authors ran it. LatentUM repeats the same figures |
| PrefGRPO | not stated | 70.3 | 23.0 | Third-party paper ([CMO](https://arxiv.org/html/2603.18528)) | U. Reward fine-tune, not on GenEval 2 as far as the source states |
| **SD3.5-large** | 8B† | 69.7 | 22.8 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P |
| ComfyClaw, Gemma-4-E4B-it + LongCat-Image | not stated | n/a | 21.94 | Third-party paper ([ComfyClaw](https://arxiv.org/html/2607.01709)) | S |
| Flow-GRPO (as a published checkpoint) | not stated | 70.9 | 21.8-21.98 | Third-party papers ([CMO](https://arxiv.org/html/2603.18528), [EvoGen-Harness](https://arxiv.org/html/2610.00383)) | U. Reward fine-tune whose base differs by paper |
| LatentUM-Base | 4B-class (initialised from InternVL3.5-4B) | 68.1 | 21.4 | Third-party paper, self-reported ([LatentUM](https://arxiv.org/html/2604.02097)) | U |
| **SD3-medium** | 2B | 66.3 | 21.3 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P |
| **FLUX.1-dev** | 12B | 67.1 (range 64.1-67.1) | 21.1 (range 17.1-23.3) | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P for the official value. Re-runs: 23.3 ([Flow-DPPO](https://arxiv.org/html/2606.11025)), 64.1 / 17.1 ([CMO](https://arxiv.org/html/2603.18528)); EvoGen-Harness prints 21.15, evidently copied |
| Promptist | not stated | n/a | 20.56 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Prompt optimiser |
| NeuroPrompts | not stated | n/a | 19.76 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Prompt optimiser |
| Janus-Pro | 7B | 58.3 | 18.78 (range 14.5-18.78) | Third-party papers ([EvoGen-Harness](https://arxiv.org/html/2610.00383), [LatentUM](https://arxiv.org/html/2604.02097)) | U. 18.78 vs 58.3 / 14.5 in two papers |
| HermesFlow | not stated | 63.5 | 16.1 | Third-party paper ([CMO](https://arxiv.org/html/2603.18528)) | U. 10 images per prompt |
| Show-o | 1.3B† | 63.4 | 16.0 | Third-party paper ([CMO](https://arxiv.org/html/2603.18528)) | U. 10 images per prompt; judge not stated |
| **HobbyLM-Image v2, `model_v2_768` at 768px** | **333M DiT** | **59.55** | **15.99** | **Self-run (project log, 22 Nov 2026)** | **P. Official code a6e82d2, 800 prompts, 1 image per prompt, 50 Euler steps, CFG 4.5. Training mix includes benchmark-style compositional synthetic data; not independently reproduced** |
| SD3.5-medium | 2.5B-class | 63.7 | 15.8 (range 12.4-15.8) | Third-party papers ([CMO](https://arxiv.org/html/2603.18528), [Flow-DPPO](https://arxiv.org/html/2606.11025)) | U. 12.4 in a 512px, 10-step RL setup |
| HobbyLM-Image v2, `model_v2_768` sampled at 512px | 333M DiT | 57.39 | 15.08 | Self-run (project log) | P |
| HobbyLM-Image v2, `model_v2_512c` (compositional finetune) | 333M DiT | 57.46 | 14.07 | Self-run (project log) | P |
| BLIP3o 8B | 8B | 59.4 | 13.3 | Third-party paper ([LatentUM](https://arxiv.org/html/2604.02097)) | U |
| "Qwen-Image-2.1" direct, before UniEvo-VL training | not stated | n/a | 13.30 ± 1.04 | Third-party paper ([UniEvo-VL](https://arxiv.org/html/2609.38721)) | U. Far below every other Qwen-Image figure; model identity unconfirmed |
| BeautifulPrompt | not stated | n/a | 11.34 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Prompt optimiser |
| HobbyLM-Image v2, `model_v2_512` (base) | 333M DiT | 51.77 | 11.30 | Self-run (project log) | P |
| Janus | 1.3B† | 52.9 | 11.0 | Third-party paper ([CMO](https://arxiv.org/html/2603.18528)) | U |
| AuroraIMG2-100M | 100.6M denoiser + 44.9M text encoder | 48.62 | 10.80 | Self-reported card ([AuroraIMG2-100M](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)) | P. 256px, 50 Euler steps, CFG 4.0, official code |
| **SDXL** | 2.6B U-Net | 50.1 | 9.1 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P. Never independently re-run; every other appearance is a copy |
| IterComp | not stated | 53.0 | 8.5 | Third-party paper ([CMO](https://arxiv.org/html/2603.18528)) | U |
| Surjo-Image-Preview | 108.3M denoiser + frozen 230M-class text encoder | 42.30 | 8.07 | Self-reported card ([Surjo-Image-Preview](https://huggingface.co/SurjoLabs/Surjo-Image-Preview)) | P. 256px, CFG 3.0, seed 42; use of official code not stated |
| Supra2-IMG | 104.1M denoiser | 36.38 | 6.80 | Third-party card ([Surjo-Image-Preview](https://huggingface.co/SurjoLabs/Surjo-Image-Preview)) | P. Run by a competitor, not by Supra2's authors |
| AuroraIMG2-50M-Preview | 50.4M denoiser + 12.6M text encoder | 36.03 | 6.00 | Self-reported card ([AuroraIMG2-50M-Preview](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview)) | P. 256px, CFG 3.0 |
| Idea2Img | not stated | n/a | 5.86 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Agentic baseline |
| GenArtist | not stated | n/a | 5.56 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Agentic baseline |
| **SD 2.1** | 0.87B U-Net | 40.8 | 5.2 | Official paper ([GenEval 2](https://arxiv.org/html/2512.16853v1)) | P. Never independently re-run |
| ChatGen | not stated | n/a | 3.88 | Third-party paper ([EvoGen-Harness](https://arxiv.org/html/2610.00383)) | S. Agentic baseline |
| AuroraIMG-6M | 6.82M total | 21.84 | 2.21 | Self-reported card ([AuroraIMG-6M](https://huggingface.co/AuroraAI-Research/AuroraIMG-6M)) | U. 64px, 4 samples per prompt, judge and seeds not stated |
| *Rows below have no stated GM and are not ranked against the rows above* | | | | | |
| Z-Image + TDM-R1 (4 steps) | 6B | n/a | (40.73, unlabelled) | Third-party paper ([RTDMD](https://arxiv.org/html/2605.26108)) | N. "Qwen3-VL Soft-TIFA", AM or GM not said; values sit where GM would |
| FLUX.2 9B, 4 steps / 50 steps | 9B | n/a | (35.70 / 35.57, unlabelled) | Third-party paper ([RTDMD](https://arxiv.org/html/2605.26108)) | N |
| Z-Image-Turbo / Z-Image | 6B | n/a | (35.30 / 30.12, unlabelled) | Third-party paper ([RTDMD](https://arxiv.org/html/2605.26108)) | N |
| FLUX.2 4B + RTDMD (4 steps) | 4B | n/a | (27.55, unlabelled) | Third-party paper, self-reported ([RTDMD](https://arxiv.org/html/2605.26108)) | N |
| FLUX.2 4B, 4 steps / 50 steps | 4B | n/a | (24.03 / 22.07, unlabelled) | Third-party paper ([RTDMD](https://arxiv.org/html/2605.26108)) | N. The only FLUX.2 4B figures found |
| BAGEL + UNO (self-CoT) | not stated | (75.1, unlabelled) | n/a | Third-party paper, self-reported ([UNO](https://arxiv.org/html/2605.05781)) | N. Single "GenEval2" column, metric and judge not stated |
| UniWorld-V1 | not stated | (70.0, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated by UNO's authors |
| OmniGen2 | not stated | (67.4, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| SD3.5-medium | 2.5B-class | (64.8, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| Show-o + UNO / Show-o | 1.3B† | (61.26 / 58.57, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N |
| Infinity | not stated | (61.2, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| OneCAT-3B | 3B | (60.7, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| BLIP3-o-8B | 8B | (59.8, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| Janus-Pro-7B | 7B | (54.5, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| Janus | 1.3B† | (53.7, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| Janus-Flow | 1.3B† | (42.7, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| Emu3-8B | 8B | (41.2, unlabelled) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. Locally evaluated |
| SDXL, SD3.5-large, FLUX.1-dev, BAGEL in UNO's table | as above | (45.3, 67.8, 67.0, 71.7) | n/a | Third-party paper ([UNO](https://arxiv.org/html/2605.05781)) | N. These four equal the official paper's human atom-level scores, not Soft-TIFA |
| OmniHarness | not stated | (skill mean 89.78) | n/a | Third-party paper, self-reported ([OmniHarness](https://arxiv.org/html/2609.16057)) | N, S. "Overall" is the unweighted mean of five skill scores |
| SymbOmni | not stated | (skill mean 77.34) | n/a | Third-party paper ([OmniHarness](https://arxiv.org/html/2609.16057)) | N, S |
| PSP-DiT 3.0B at 1024px / 1.0B at 512px / 0.5B at 512px | 0.5B-3.0B (paper inconsistent) | n/a | (prompt-level 41.5 / 38.2 / 33.6) | Third-party paper, self-reported ([PSP-DiT](https://arxiv.org/html/2609.31780)) | N. Rewritten prompts, 4 images per prompt, metric and judge not identified. Its FlatText ablations score 34.7 / 32.8 / 28.9 and SG-Adapter + SD3.5-large 24.7 |

HobbyLM's failed 1024px checkpoint (45.70 / 8.32) is omitted from the table because it was superseded; it would sit between IterComp and Surjo-Image-Preview.

### Why the same model carries several numbers

Agreement is exact only where a number was copied. SDXL appears as 50.1 / 9.1 in CMO and on the Aurora card because both took it from Table 4, and no independent re-run of SD 2.1 or SDXL exists anywhere ([AuroraIMG2-50M-Preview card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-50M-Preview)). Genuine re-runs scatter: **FLUX.1-dev's GM runs 17.1 to 23.3 around an official 21.1, Qwen-Image's 30.67 to 34.83 around 33.8, Z-Image's 30.3 to 41.8 with no official anchor, and FLUX.2 klein 9B's 25.4 to 34.6.** The sources that explain themselves point to protocol, not to the models: CMO generates 10 images per prompt where the official script takes one ([CMO](https://arxiv.org/html/2603.18528)); Flow-DPPO evaluates near 512px with 10 to 14 steps and no CFG ([Flow-DPPO](https://arxiv.org/html/2606.11025)); EPIC runs 1024px at 4 steps ([EPIC](https://arxiv.org/html/2605.11722)); ComfyClaw's "base" rows vary by 15 GM points with the LLM that writes the workflow ([ComfyClaw](https://arxiv.org/html/2607.01709)). AM is far steadier than GM across papers (Qwen-Image AM spans 1.6 points, its GM 4.2), because one low-probability atom collapses a prompt's geometric mean. AM is the safer number for cross-paper comparison and GM the more informative one within a single harness.

Three "discrepancies" in circulation are not re-runs at all, and this is this report's own cross-check of the third-party tables against the official ones. UNO's unmarked rows (SDXL 45.3, SD3.5-large 67.8, FLUX.1-dev 67.0, BAGEL 71.7) equal the official paper's **human** atom-level scores to the decimal, so UNO's column mixes human scores for copied rows with an unstated automatic metric for its locally evaluated rows ([UNO](https://arxiv.org/html/2605.05781), [GenEval 2 paper](https://arxiv.org/html/2512.16853v1)). OmniHarness's baseline skill columns equal the official paper's human per-skill table, and its "Overall" is their unweighted mean, which is why it prints Qwen-Image's verb score as 71.1 where two Soft-TIFA sources print 37.5 ([OmniHarness](https://arxiv.org/html/2609.16057)). PSP-DiT's FLUX.1-dev 29.5 and SD3.5-large 19.0 equal the official human prompt-level scores with rewriting ([PSP-DiT](https://arxiv.org/html/2609.31780)). None of these belongs beside a Soft-TIFA number, and FLUX.1-dev's GM range does not stretch to 29.5.

## Single-pass ranking: HobbyLM is 26th of 38, level with three multi-billion-parameter models

Removing reward-trained and search-based rows and keeping only entries with a stated GM leaves 38. Fine-tunes of a listed base are kept as separate entries because their authors report them as models.

| Rank | Model | GM | AM | Flag |
|---|---|---|---|---|
| 1 | Omni (3B active) | 54.12 | n/a | U |
| 2 | Gemini 2.5 Flash Image | 44.6 | 82.8 | P, official |
| 3 | Z-Image-Turbo | 41.88 (32.76-41.88) | n/a | U, agent-authored workflow |
| 4 | Z-Image | 41.83 (30.34-41.83) | n/a | U |
| 5 | "Qwen-Image-2.1" + UniEvo-VL | 40.37 ± 0.89 | n/a | U |
| 6 | Qwen-Image + ELDiff | 37.94 | 83.13 | P |
| 7 | Qwen-Image + TokenCom | 35.83 | 81.79 | P |
| 8 | UniEvo-VL on Qwen-Image-2512 | 32.37-35.53 | 82.24-83.18 | U |
| 9 | Qwen-Image + L_LDM | 35.11 | 81.90 | P |
| 10 | FLUX.2 klein 9B | 34.16 (25.4-34.59) | 79.06 | U |
| 11 | CMO | 34.0 | 80.0 | U |
| 12 | Qwen-Image | 33.8 (30.67-34.83) | 80.8 | P, official |
| 13 | Qwen-Image-2512 | 32.58 | 81.69 | U |
| 14 | LongCat-Image | 31.31 (16.41-31.31) | n/a | U, agent-authored workflow |
| 15 | LatentUM Vis-Gen | 31.3 | 72.9 | U |
| 16 | Bagel + CoT | 23.1 | 70.9 | P, official |
| 17 | PrefGRPO | 23.0 | 70.3 | U |
| 18 | SD3.5-large | 22.8 | 69.7 | P, official |
| 19 | Flow-GRPO | 21.8-21.98 | 70.9 | U |
| 20 | LatentUM-Base | 21.4 | 68.1 | U |
| 21 | SD3-medium | 21.3 | 66.3 | P, official |
| 22 | FLUX.1-dev | 21.1 (17.1-23.3) | 67.1 | P, official |
| 23 | Janus-Pro | 14.5-18.78 | 58.3 | U |
| 24 | HermesFlow | 16.1 | 63.5 | U |
| 25 | Show-o | 16.0 | 63.4 | U |
| **26** | **HobbyLM-Image v2 (768px)** | **15.99** | **59.55** | **P, self-run** |
| 27 | SD3.5-medium | 12.4-15.8 | 63.7 | U |
| 28 | BLIP3o 8B | 13.3 | 59.4 | U |
| 29 | "Qwen-Image-2.1", untrained | 13.30 ± 1.04 | n/a | U |
| 30 | Janus | 11.0 | 52.9 | U |
| 31 | AuroraIMG2-100M | 10.80 | 48.62 | P, self-reported |
| 32 | SDXL | 9.1 | 50.1 | P, official |
| 33 | IterComp | 8.5 | 53.0 | U |
| 34 | Surjo-Image-Preview | 8.07 | 42.30 | P, self-reported |
| 35 | Supra2-IMG | 6.80 | 36.38 | P, third-party card |
| 36 | AuroraIMG2-50M-Preview | 6.00 | 36.03 | P, self-reported |
| 37 | SD 2.1 | 5.2 | 40.8 | P, official |
| 38 | AuroraIMG-6M | 2.21 | 21.84 | U |

The table has three tiers with clear gaps between them: a frontier at GM 31-45, a mid tier at GM 21-23 that holds SD3-medium, SD3.5-large, FLUX.1-dev and Bagel, and a lower tier at GM 11-19. **HobbyLM leads the lower tier's protocol-matched entries and sits 5 GM and 7 AM points short of the mid tier.** Its rank within the lower tier is not resolved. Ranks 23 to 27 span about 2 GM points, the only published seed spread is ±0.9 to ±1.4 GM over three seeds on a different model ([UniEvo-VL](https://arxiv.org/html/2609.38721)), and HobbyLM's own sampler sweep found differences under about 2 GM to be noise on a 240-prompt subset (project log). The honest statement is "tied with Show-o, HermesFlow and SD3.5-medium on GM", and those three were scored with 10 images per prompt and an unnamed judge, so even the tie is across protocols.

AM tells a less generous story. HobbyLM's 59.55 matches BLIP3o 8B (59.4) and Janus-Pro (58.3) and is about 4 points under Show-o, HermesFlow and SD3.5-medium. A model that ties on GM while trailing on AM gets more whole prompts nearly right but fewer atoms right overall. Restricting further to rows flagged P, the only fully like-for-like set, HobbyLM is 10th of 16: below six of the eight official models and the three Qwen-Image fine-tunes, above SDXL, SD 2.1 and the four hobby models.

Resolution matters to this placement. At 512px the same checkpoint scores 57.39 / 15.08, which would rank 27th, and the gain to 15.99 comes from rendering at 768px (project log). The hobby peers all evaluate at 256px, and the official paper does not say what resolution its models used.

## Under 1.5B parameters: first of seven, with two unverified challengers

Only seven models with a source-stated size under 1.5B have any GenEval 2 score: SD 2.1 from the official paper, five hobby models from Hugging Face cards, and HobbyLM. A full-text search of Hugging Face for "Soft-TIFA" returned exactly four model repositories ([HF search](https://huggingface.co/api/search/full-text?q=%22Soft-TIFA%22&type=model&limit=50)).

| Rank | Model | Params as stated | GM | AM | Resolution | Source |
|---|---|---|---|---|---|---|
| **1** | **HobbyLM-Image v2** | **333M DiT** | **15.99** | **59.55** | **768px** | **Self-run** |
| 2 | AuroraIMG2-100M | 100.6M denoiser | 10.80 | 48.62 | 256px | Self-reported card |
| 3 | Surjo-Image-Preview | 108.3M denoiser | 8.07 | 42.30 | 256px | Self-reported card |
| 4 | Supra2-IMG | 104.1M denoiser | 6.80 | 36.38 | 256px | Third-party card |
| 5 | AuroraIMG2-50M-Preview | 50.4M denoiser | 6.00 | 36.03 | 256px | Self-reported card |
| 6 | SD 2.1 | 0.87B U-Net | 5.2 | 40.8 | not stated | Official paper |
| 7 | AuroraIMG-6M | 6.82M total | 2.21 | 21.84 | 64px | Self-reported card |

HobbyLM leads by **5.2 GM and 10.9 AM points** over the next entry, a margin well outside any plausible noise. Its earlier checkpoints would also rank first: 14.07 and even the 512px base at 11.30 exceed AuroraIMG2-100M's 10.80 ([AuroraIMG2-100M card](https://huggingface.co/AuroraAI-Research/AuroraIMG2-100M)).

Three qualifications keep this from being a clean title. First, Show-o, Janus and Janus-Flow are commonly described as 1.3B-parameter models. That figure is this writer's background knowledge; no GenEval 2 source states it and this research did not verify it. If it holds, Show-o (63.4 / 16.0 in CMO's table) ties HobbyLM on GM and beats it on AM, Janus (52.9 / 11.0) sits just under HobbyLM's 512px base, and the claim becomes "level with the best reported under 1.5B, at a quarter of the parameters". Second, the field is thin: no GenEval 2 score was found for SD 1.5, PixArt-alpha or Sigma, SANA-0.6B, SANA-Sprint, Nitro-E, E-MMDiT, SnapGen, HDM or any other established efficient model, so "best under 1.5B" describes what has been measured, not what those models would score. Third, parameter accounting is not uniform: the hobby cards quote denoiser-only figures, the SD figures are U-Net-only, and HobbyLM's 333M is the DiT, used with CLIP-L and FLAN-T5-Large text encoders and a DC-AE autoencoder (project log). PSP-DiT reports 0.5B and 1.0B runs at 33.6 and 38.2, but on rewritten prompts with an unidentified metric and with parameter counts that contradict each other inside the paper, so those rows cannot enter this ranking ([PSP-DiT](https://arxiv.org/html/2609.31780)).

The training-data difference is the one a reader will ask about. Four of the five hobby models train on FLUX-Reason-6M, as HobbyLM partly does, and none of their cards mentions adding benchmark-style templated prompts ([Supra2-IMG card](https://huggingface.co/SupraLabs/Supra2-IMG)). HobbyLM's mix adds Echo-4o-Image and BLIP3o-60k, whose prompts are GenEval-style, and that data produced its largest single gain, 11.30 to 14.07 GM (project log). The judge was never used as a filter or reward, so HobbyLM does not belong under flag R, but its lead over the hobby peers is partly a data-design lead and should be disclosed as such. The project log records no deduplication of the training captions against the 800 GenEval 2 prompts.

## What cannot be compared, and what is unverified

**Reward-trained scores are a different quantity.** Flow-DPPO uses Soft-TIFA GM itself as the RL reward on 20k synthetic prompts and lifts a 2.5B-class SD3.5-medium from 12.4 to 85.8, almost double Gemini 2.5 Flash Image's 44.6 ([Flow-DPPO](https://arxiv.org/html/2606.11025)). These numbers measure optimisation against one judge and one template family; the paper's own out-of-domain columns show forgetting, and no human evaluation of any system above GM 70 was found. Whether the scoring judge is the same checkpoint as the reward is not stated in the text read.

**Search and agentic scores buy accuracy with compute.** EPIC averages 13.6 image generations per prompt with a 32B vision-language model in the loop, and best-of-32 selection alone lifts FLUX.2 klein 9B from 34.16 to 41.60 ([EPIC](https://arxiv.org/html/2605.11722)). A single reflection step adds about 11 GM points to Qwen-Image-2512 ([UniEvo-VL](https://arxiv.org/html/2609.38721)). These are fair results for systems and unfair comparisons for a one-pass 333M model.

**Unlabelled and non-standard columns** cover UNO, RTDMD, OmniHarness and PSP-DiT, as detailed above. RTDMD's values sit where GM would for the models that have GM elsewhere, and UNO's locally evaluated rows sit where AM would, but neither paper says so, and both readings are inference.

**The aggregator.** A third-party site, SOTA2, presents itself as a GenEval 2 leaderboard with 80 to 89 rows ([SOTA2](https://www.sota2.com/research/sota/text-to-image-generation-on-geneval-2)). It is not affiliated with the benchmark authors. Two research passes reached different conclusions about it: one, reading it through an automated summary, could not tie its rows or its "GenEval2 Overall Score" column to primary sources or open its methodology page; the other spot-checked rows against Flow-DPPO, CMO, LatentUM, ComfyClaw, UNO, RTDMD and Context Unrolling and found every checked value matched. The page mixes GM, AM and unlabelled columns, and places reward-trained 87-92.6 values beside single-pass ones without distinction. This report therefore takes every number from the primary papers and uses SOTA2 for nothing. Five rows exist only there and remain unverified: Flow-DPPO results on FLUX2-9B "with CFG 4.0" (91.0, 89.0, 87.4, 78.8, 54.6), which were not checked against the paper.

**Unverified or unknown throughout.** Appendices beyond roughly the first 100k characters of most third-party papers were not read, so a judge named only in an appendix would move a row from U to P. No systematic citation sweep was possible, so more citing papers likely exist; Reddit, X, Discord and OpenReview were not searched. The paper never states whether Table 4 used all 800 prompts or the 400-prompt human-annotated half. No GenEval 2 score was found for FLUX.2 dev, GPT-Image-1.5 or 2, Nano Banana Pro, Imagen 4, Seedream, HunyuanImage 3.0, Ideogram, HiDream, SANA or PixArt, on the strength of search results and not of opening each model card, so the single-pass ceiling among 2026 flagships is unknown. The "Qwen-Image-2.1" name in UniEvo-VL, with a base score of 13.3 far below every other Qwen-Image figure, could not be matched to a release. The Soft-TIFA judge is known to be stricter than humans on verbs (31.4 against 65.0, averaged over four models) and more generous than humans to weak models, with SDXL at GM 9.1 against a human prompt-level score of 4.3 ([GenEval 2 paper](https://arxiv.org/html/2512.16853v1)); low-tier GM values, HobbyLM's included, probably overstate the share of prompts a person would call fully correct.

## Conclusion

The defensible public claim is narrow but real: among single-pass results scored with the official protocol, HobbyLM-Image v2 is the highest-scoring model under 1B parameters yet reported on GenEval 2, above SDXL on both metrics and about three quarters of the way to SD3-medium on GM, with the disclosure that its training mix includes benchmark-style compositional data. The wider claim, "matches Show-o and SD3.5-medium", rests on one third-party table with a different image count and an unnamed judge, and reverses on AM.

Two cheap runs would convert most of the uncertainty in this report into measurement. Scoring SD 2.1 and SDXL through the project's own harness would be the first independent reproduction of the official anchors and would calibrate every cross-source comparison HobbyLM makes; adding SANA-0.6B or PixArt-Sigma and Show-o would test the sub-1.5B claim against the models most likely to overturn it. Three seeds on `model_v2_768` would give the benchmark its first seed spread for a small model. Because the benchmark has no leaderboard and its authors have gone quiet, a seed-controlled table of small models produced under one stated protocol would be more citable than any single score in it.
