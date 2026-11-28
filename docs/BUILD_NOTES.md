# Building HobbyLM — Step-by-Step Build Notes (research → final)

Detailed chronological notes for an article on building **HobbyLM**: a from-scratch ~500M sparse
Mixture-of-Experts language-model *family* (base, chat, computer-use, multimodal omni, text-diffusion,
and a separate image model), a from-scratch Rust CPU inference engine, a desktop app, a public Gradio
demo, and an SAE for interpretability — all on a hobby budget (FineWeb + a handful of Modal H100/B200
hours, no cluster, no borrowed weights).

Each phase below lists *what was done, why, the result, and what was learned*. Numbers are real
(measured on Modal / the author's 15 W laptop).

---

## Phase 0 — Research & architecture design

**Goal:** build an *efficient*, ablation-validated MoE architecture and train it at three scales
(≈140M, 500M, 1B total params; far fewer active per token due to sparsity).

**Inputs / references studied:**
- `modded-nanogpt` (Keller Jordan's speedrun repo) — for the optimized training stack and clean
  historical records.
- Sebastian Raschka's "Big LLM Architecture Comparison" (2025) — the modern small-MoE recipe:
  many fine-grained experts + a shared expert (DeepSeek-V3 style), GQA/MLA attention, pre-norm
  RMSNorm + QK-norm, RoPE, first few layers dense for stability.
- The Ultra-Scale Playbook — for single-node memory tricks (grad accumulation, activation recompute,
  mixed precision, ZeRO/FSDP) and Expert Parallelism (not needed below 1B — fits one GPU).

**Design decisions — "bake in" (consensus across sources):** decoder-only, pre-norm RMSNorm,
**QK-norm**, **GQA (not MLA below 1B)**, RoPE, SwiGLU experts, tied embeddings, deep-thin shape,
fine-grained MoE (≈8–36 experts), first 1 layer dense, dropless routing (sort + `torch._grouped_mm`),
**fp32 router** (0.1× init), token-choice top-k, **Muon** on the 2-D + per-expert matrices + AdamW on
router/embeds/head/norms, final z-loss.

**The ablation study (the key empirical step).** 130M model, 3000 steps, baseline val loss 3.6688:
- **QK-norm is critical** — removing it costs +0.80 val loss (catastrophic divergence). This was the
  single most important finding and is baked in everywhere afterward.
- Router z-loss helps (+0.041 without it).
- **Aux-loss-free balancing** (DeepSeek-V3 gradient-free per-expert bias on the *selection* scores
  only) beats classic aux-loss (+0.036).
- ≥32 experts helps (fewer = +0.048); higher top-k helps (top-8 = −0.025 vs top-4).
- **Surprise:** `norm_topk_prob=False` (don't renormalize the top-k gate weights, OLMoE-style) *beats*
  renorm by −0.015 → flipped the default.
- Neutral: sigmoid ≈ softmax gating; shared expert ≈ neutral at 32 experts. Dropped: embedding scaling.

**Final core architecture (the 500M):** decoder-only, d_model 768, 16 layers (first FFN dense, rest
MoE), **36 routed experts, top-6 + 1 always-on shared expert**, GQA (12 query / 3 KV heads, decoupled
head-dim 128), per-head QK-norm before RoPE, sigmoid gating + aux-loss-free balancing, GPT-2 byte-level
BPE (50,304 vocab, sentinel-padded).

**Learned:** at this scale, *which* tricks you pick matters less than getting QK-norm and the routing
math exactly right; an ablation suite up front pays for itself.

---

## Phase 1 — Codebase & infrastructure

- No local GPU (Windows laptop). **Everything trains on Modal** (serverless GPU: T4…H100/H200/B200).
  Run pattern `python -m modal run <script>.py`; must set `PYTHONUTF8=1` + `PYTHONIOENCODING=utf-8` or
  the Windows console crashes on Modal's `✓` unicode.
- Clean modular code: `config.py` (presets 130M/500M/1B), `moe.py`, `model.py`, `optim.py` (Muon +
  AdamW), `data.py` (FineWeb `.bin` loader, modded-nanogpt format), `train.py`, plus the Modal harness.
- Param targets hit exactly: 140M / 500.8M / 1.037B.
- Validated on Modal H100: CPU smoke, GPU smoke (grouped_mm + Muon + autocast + compile), a 60-step
  real-data run (loss 11.2→7.45). FineWeb-10B downloaded to a Modal volume.
- Mixed precision: fp32 master weights + bf16 autocast; **router forced fp32**; grouped_mm inputs bf16.

**Modal gotcha (learned the hard way):** `modal run` launches an *ephemeral* app tethered to the local
client; on long runs the client↔worker heartbeat dies and the job hangs. **Diagnose via the volume, not
the logs** (`modal volume ls` is ground truth); save frequent checkpoints; use `--detach` for long runs.

---

## Phase 2 — Training the base models

- **130M flagship:** `130M_10B` = 9,537 steps × 1.05M tokens ≈ **10B tokens**, 8×H100, ~2h wall-clock.
  Final **val loss 3.3016** (vs 3.669 ablation baseline). Fluent, correct simple facts (Paris), with
  the expected repetition/hallucination of a 130M model.
- **500M flagship:** `500M_40B` = 38,147 steps × 1.05M ≈ **40B unique tokens** (FineWeb-100B),
  8×H100, **~13h**. Final **val loss 3.0281**.
- **Throughput optimizations** (ported from modded-nanogpt, flag-gated). Winner = **`fused_ce`**
  (chunked, checkpointed cross-entropy that never materializes the (T, vocab) fp32 logits): on a 1B
  probe, +6% step time but **−21% peak memory** → fits a 2× larger batch → ~2× effective throughput;
  bit-identical loss. **FP8 head was dropped** (no speedup, +51M params, zero-grad backward). Polar
  Express = a wash at this scale.
- **Evaluation — lm-eval harness.** Custom `MoELMWrapper` ports EleutherAI's lm-evaluation-harness to
  the MoE + GPT-2 tokenizer; reference models are run through the *same* harness for apples-to-apples.
  500M (40B tokens) scores **44.05** on a 7-task 0-shot suite; 130M (10B tokens) **42.97**. Per-task
  500M: HellaSwag 41.5, LAMBADA 40.0, SciQ 70.3, PIQA 69.6, ARC-easy 42.7.
- **Sub-1B leaderboard (same harness):** SmolLM2-360M 56.29, Qwen3-0.6B 54.78, gemma-3-270m 48.09,
  pythia-410m 45.34, **HobbyLM-500M 44.05**, opt-350m 43.61, **HobbyLM-130M 42.97**, MicroLlama-300M
  42.23, gpt2 40.62, pythia-160m 38.60.

**Key insight:** the ranking tracks **pretraining tokens, not parameters** — the top models see 50–900×
more data. *In the ≤300B-token regime HobbyLM leads per token* (130M @ 10B beats MicroLlama-300M @ 50B,
opt-350m @ 180B, pythia-160m @ 300B). Token budget is the gap, not architecture.

---

## Phase 3 — 1B scaling analysis (measured, decision made)

Investigated how to pretrain the 1B on 100B tokens fast/cheap. **Finding: the trainer is already
near-SOTA** (FP8 dense GEMM, grouped-GEMM MoE, flash SDPA, torch.compile, Muon, fused CE) — **batch
size is the lever, not a new kernel.** At micro=8 it's latency-bound; bumping micro 8→20–24 + fused_ce
~halves wall-clock for *free*. The experts (ffn=224) are tiny memory-bound GEMMs → a hand kernel is
high-effort/low-return.

**GPU choice (measured tokens/$):** H100 57.1M tok/$, H200 77.1M, **B200 90.3M** (≈58% cheaper/token
than H100, and Blackwell runs every kernel). **Plan: 8×B200, single-node, all_safe, micro 48–64 →
full 100B in ~22–24h, ~$1,150.** (The 1B/100B run was scoped + costed but is a future task.)

---

## Phase 4 — Multimodal (the omni model)

Made the 500M multimodal TinyLLaVA-style, then far beyond. Built incrementally:

1. **Context extension** (critical path): continued-pretrained the base 1024→2048 (val *improved* to
   2.999 @ 2048), later 2048→**8k** (RoPE θ 1e4→1e6, val 2.94 @ 8192) so high-res image tokens fit.
2. **Plumbing:** `model.forward(inputs_embeds=)` (bit-identical to the id path), `MoEVLM` wrapper +
   `Projector` (2-layer GELU MLP), modality sentinel tokens in free vocab slots (50257–50262).
3. **Vision:** frozen `SigLIP2-so400m` (later patch16-512 = 1024 tokens). Stage-1 align projector on
   LAION-CC-SBU-558K, Stage-2 SFT on LLaVA-Instruct-150K. Captioning works ("white Hyundai car").
4. **Audio (CLAP), Speech (Whisper), Video** (sampled frames → same vision encoder). Each is a frozen
   encoder + a small projector; activations are **cached** so training never runs the big ViT.
5. **Joint omni training:** a single co-training cycle over all paths so no modality drifts. Grew from
   `joint5` (text+image+video+audio+speech) → `joint12` (18 paths: + tools, OCR, mobile actions, UI
   grounding). One 500M model does **text + image + video + audio + speech + OCR + UI-grounding +
   tool-calling**.
6. **VLM eval** (lmms-eval): VQAv2 47.0, GQA 39.2, POPE 50.0/F1 66.7 (object-presence hallucination is
   the quantified small-VLM weakness). **Eval lesson:** for verbose/chat VLMs, single-word exact-match
   under-scores badly — switched to *containment* scoring (+18–19 pts on GQA/VQAv2).

**Recurring infra pain:** every 8×H100 joint run hung ~step 2000–4080 (NCCL/dataloader stall) — the
working mitigation was *resume-from-best-checkpoint* (each resume cleared the random stall and added
~2000 steps).

---

## Phase 5 — Tool use & computer use

- **Function calling:** SFT on Nemotron/BitAgent + a *self-generated* English synthetic set (the
  cactus-compute/needle generator: 324 tools, grounded+validated). Continue-SFT iterations (v2, v3)
  on BFCL improved avg ~18.1 → 24.0% (+33% rel); **relevance/abstention 77.8 beats the needle
  reference's 61.1**; parallel multi-call is the 500M ceiling. **Definitive finding:** the tool "gap"
  is eval *difficulty/distribution*, not capability — the same model swings 59→37→5% by dataset
  hardness (clean single-tool vs multi-tool vs multi-call).
- **Computer use (text-only GUI agent):** SFT on a synthetic **accessibility-tree** dataset
  (Gemini-generated, strictly tree-validated, name+control_type grounding, 12-action vocab). v3/v4 add
  real-app trees + planning trajectories. Held-out: json-parse ~96–100%, name-F1 ~90–95%, exact ~72–83%,
  **0% param-hallucination**. v4 plans *and* grounds locally (no cloud). **Lesson:** a 2048-ctx model
  can't ingest a 100-element raw UI tree (58% overflowed) → must cap to ~45 interactive-first elements
  at train *and* inference.

---

## Phase 6 — Chat SFT

- Data: **SmolTalk** (smol-smoltalk + the conversational smoltalk2 *no-think* subsets), ~1.5M chat
  trajectories, loss on assistant turns only.
- Recipe = **SmolLM2's**: longer SFT (28k steps, loss→1.50) → **UltraFeedback DPO** (β=0.1, preference
  accuracy 0.50→0.64) → repetition-penalty decoding (eliminates the "endless possibilities and endless
  possibilities" loops).
- Result: fluent, helpful chat; lm-eval avg 42.5% (a small, expected alignment tax vs base 44.0). The
  500M ceiling remains (factual hallucination, weak strict-format following).

---

## Phase 7 — Inference engines

1. **llama.cpp first (free CPU/GPU/quant).** Realized our arch is a *structural twin* of llama.cpp's
   **bailingmoe2** (Ling 2.0): GQA + per-head QK-norm + sigmoid-gated MoE + aux-free bias + shared
   expert + leading dense. `to_gguf.py` converts to a `bailingmoe2` GGUF; **one 1-line patch** (decoupled
   head_dim 128) makes it run. Verified token-for-token vs PyTorch ("…Paris…Eiffel Tower…Louvre"),
   ~13 tok/s F32. Vision via **mtmd** (SigLIP = `PROJECTOR_TYPE_PHI4`); speech via VOXTRAL (runs, but a
   `n_merge=2` double-downsample left a fidelity gap). **Q4_K_M:** 2.16GB→362MB, 13→43 tok/s.
2. **From-scratch Rust engine (`hobby-rs`, llm.c spirit).** Reads the F32 GGUF, native sparse MoE (only
   the ~7 active experts/token computed), GPT-2 BPE from embedded vocab, hand-written matmul. **Verified
   token-for-token identical to llama.cpp.** Q8_0 (3.6× smaller, near-lossless) and int8×int8 (39.9
   tok/s), K-quant reading. **Multimodal via external `inputs_embeds`** (image/speech `.bin` → prefill):
   cats photo → accurate caption; jfk.wav → correct JFK content.
3. **Speed optimization** (i7-1250U, 15 W laptop): `target-cpu=native` (was building SSE2-only!), AVX2
   SIMD `dot` with 4 accumulators, a ggml-style int8 maddubs Q8 kernel inlined into the rayon row loop.
   **~28 → ~52 tok/s (1.85×).** **100 tok/s is a thermal/power ceiling of the 15 W chip, not the code** —
   a desktop/server CPU (+AVX-512) would hit 100–200.

---

## Phase 8 — Text diffusion (AR → masked-diffusion conversion)

Converted the AR 500M into a **pure masked-diffusion LM** (LLaDA/MDLM style: full bidirectional
attention, mask-each-token-iid objective, no AR loss). Init from AR weights (transfer). 5B de-risk
($50) validated the conversion; 20B scale-up (8×B200, ~$155) → **val 3.52**.

- **Decode matters more than capacity:** a sweep flipped the verdict — greedy-strong (temp 0, more
  steps, rep-penalty 1.4–1.5, remasking) gives coherent multi-sentence prose; the original temp-0.7/
  64-step default was near the *worst* config.
- **The compute-bound vs memory-bound finding (the headline):** ported the cached semi-AR denoiser into
  `hobby-rs`. On the *laptop* (compute-bound) diffusion *loses* (~6 vs ~52 tok/s AR). On *H100*
  (memory-bound) batching the whole canvas is nearly free → **diffusion 117.7 tok/s = ~2.7× faster than
  AR** (reproduces Fast-dLLM's 2–3× GPU range from a from-scratch impl). Same code + model, opposite
  conclusions — the axis is the hardware's bottleneck, not "CPU vs GPU."

---

## Phase 9 — Image generation (DreamLite-style DC-AE DiT)

A separate 333M text-to-image model on a **$300-class** budget, by working in a heavily compressed
latent instead of pixels.

- **Architecture:** in-context flow-matching **DiT** over the **DC-AE f32c32 (Sana-1.1)** latent (32×
  spatial compression → 32×32×32 at 1024px), conditioned on **CLIP-L** text features, two-panel
  (target|source) canvas for unified gen+edit, classifier-free guidance.
- **Cost reality:** the naive "$500" estimate was wrong; the DC-AE-DiT path (512 latent tokens vs the
  conv-U-Net's 8192) hit ~887 img/s on B200 → ~$217 for 100M views.
- **The bug that mattered:** the DiT diverged repeatedly until adding **QK-normalization** on Q,K (the
  same lever as the LLM) — unbounded attention logits were the cause; lower LR only delayed it.
- **Data lessons:** CC3M/CC12M baked in **watermarks** (stock photos) → continued-pretrain on clean
  ImageNet + watermark-free Midjourney removed them; Midjourney-only made objects *artsy/melted* →
  **FLUX-Reason-6M** (literal, accurate) fixed object accuracy; a 150k human-content boost fixed people.
- Lineage: `model_512` → 20×-scaled → cont (clean) → cont2 (gen+edit) → 1024 (sharpness) → 1024flux →
  flux2 → flux3 → **`model_1024flux4`** (final, loss **0.76**, still falling). Total session ~$445.

---

## Phase 10 — Rebrand to HobbyLM + HuggingFace release

- Renamed `moe-rs`→`hobby-rs`, `moe-rs-cli`→`hobby-rs-cli`, `moe-chat`→`hobby-chat` (dirs + crate names +
  Tauri identity + env vars); removed all Ling/Bailing references. GGUF arch hard-renamed
  `bailingmoe2`→**`hobbylm`** in `to_gguf.py`; `hobby-rs/src/config.rs` reads `general.architecture`
  dynamically so it loads `hobbylm` GGUFs unchanged (stock llama.cpp needs the arch registered).
- **Decision:** brand = HobbyLM, but architecture = MoE (the technical term stays).
- Published to HuggingFace `rootxhacker/HobbyLM-*` (Base, Chat, Computer-Use, Omni, Diffusion, Image,
  and a combined gguf repo), each with safetensors + config + README.
- Committed + pushed the code to **github.com/harishsg993010/HobbyLM** with a clean human-rewritten
  README and `.gitignore`.

---

## Phase 11 — Productionization (this session)

### 11a. Image generation, fully from scratch in Rust (`hobby-rs`)
Ported the *entire* 1024px text-to-image pipeline to dependency-light Rust CPU: a minimal **safetensors
reader**, image **kernels** (grouped conv2d, pixel-shuffle, channel RMSNorm, SIMD-vectorized axpy
conv), the **CLIP ViT-L/14 text encoder + its BPE tokenizer**, the **HobbyImageDiT** + flow-matching
CFG sampler, the **DC-AE f32c32 decoder** (Sana ResBlocks + EfficientViT linear-attention + GLU-MBConv,
ported from the diffusers source), and a **from-scratch PNG writer** (stored-zlib, CRC32/Adler32). A
staged verifier (`imgverify`) confirms each stage against a PyTorch reference: **CLIP max-diff 1.7e-5,
DiT velocity ~1e-5** (exact). CPU decode is minutes (the accepted from-scratch trade-off).

### 11b. HF release with real benchmarks + runnable examples
Rewrote every model card in a human voice with **real benchmark tables** (sourced from our own eval
runs, methodology stated, reference models through the same harness), a runnable **PyTorch inference
example** per model (custom arch → load the reference impl, not `AutoModel`; diffusion gets the
iterative-denoise sampler), honest limitations, and a sample image on the Image card. Added
`make-public` / readme-only Modal actions; flipped all repos public.

### 11c. The Gradio Space (`rootxhacker/HobbyLM-Playground`, ZeroGPU)
A 5-tab demo: **Chat** (all variants), **Ask about an image** (Omni), **Generate an image** (1024px
DiT+DC-AE), **🔬 How it works** (live MoE expert-routing heatmaps — each token's top-6 of 36 experts +
load balancing), **🧠 What it represents** (SAE features per token). The build was a gauntlet of
framework issues, each instructive: `audioop` removed in Py 3.13 → `audioop-lts`; `HfFolder` gone in
huggingface_hub 1.0 → pin `<1.0`; a `gradio_client` boolean-schema bug ("No API found") → monkeypatch
`get_type`; fp16→**black images** (overflow → NaN) → bf16; and the deep one — a **ZeroGPU worker crash**
that turned out to be `AutoProcessor` loading a broken SigLIP2 tokenizer (fixed with
`AutoImageProcessor`, since we only need image preprocessing).

### 11d. Diffusion chat SFT
Added a **LLaDA-style SFT objective** to the harness (`--diffusion`: mask only the assistant tokens,
denoise conditioned on the clean prompt). SFT'd the diffusion base on SmolTalk (8×H100, 8000 steps,
loss ~1.5→1.0). Honest result: it adopts the chat register and Q→A shape but **hallucinates** — the
500M pure-diffusion ceiling, not the recipe. Uploaded (overwriting `HobbyLM-Diffusion`) with a candid
card.

### 11e. SAE for mechanistic interpretability
Built a **top-k Sparse Autoencoder** (`hobbylm/sae.py`: exactly-k sparsity, auxk dead-feature
resurrection, decoder unit-norm) + a `capture_layer` residual-stream hook + an online training harness
(stream FineWeb → frozen model → SAE, no 150GB activation cache). Trained on HobbyLM-Base's layer-8
residual (50M tokens, ~5 min): **97.5–98.4% variance explained at L0=32, ~20/12,288 dead features** —
textbook-healthy. **The features are genuinely interpretable:** concept directions ("music", "data",
"device", "Western", "ideal"), **synonym clusters** ("ignored/overlooked/neglected"), syntax ("% off",
"Table N", "the same"), and token patterns ("/", "||", sentence-final period). Auto-labeled
12,257/12,288 features by their top-activating tokens; published to `rootxhacker/HobbyLM-SAE` and wired
into the Space. (Bugs fixed en route: missing dep, a CUDA OOM from materializing the (N, 12288)
transpose, and an **autograd leak** — the encode ran outside `no_grad` and accumulated 77 GB of graph.)

---

## Cross-cutting lessons (good article through-lines)

1. **Get the routing/normalization math exactly right.** QK-norm was the single biggest lever for both
   the LLM *and* the image DiT; aux-loss-free balancing and "don't renorm top-k" each mattered.
2. **Token budget, not parameters, is the wall.** Per-token, HobbyLM leads its weight class; it loses to
   models trained on 50–900× more data. Everything downstream (chat, multimodal, diffusion) inherits the
   500M-at-low-token ceiling: fluent, but hallucination-prone.
3. **Decoding is half the model.** The diffusion model went from "unusable" to "coherent" purely by
   fixing the sampler; chat needed a repetition penalty; image needed CFG + the right CFG scale.
4. **Hardware bottleneck flips conclusions.** Diffusion loses on a compute-bound laptop and wins ~2.7×
   on a memory-bound H100 — same code. FP8 helps dense GEMMs, not tiny memory-bound experts.
5. **Find the structural twin.** Reusing llama.cpp's bailingmoe2 (LLM), phi4 (vision), and voxtral
   (speech) projector types got CPU/GPU/quant inference almost for free.
6. **Evaluation is a minefield for small/chat models.** Verbose answers break word-extraction (use
   containment), abstention policy hides tool-call ability (force a call to measure it), strict-EM hides
   buried answers. Always inspect raw outputs, not just aggregates.
7. **Diagnose from ground truth.** On Modal, the volume (checkpoints) is truth, not the flaky log tail.
   On the Space, the container log exposed the real error after rounds of guessing.
8. **Cost intuition is often wrong by an order of magnitude** — re-measure (the image VAE caching was
   ~25× cheaper than assumed; "$500" image budget was real at ~$217 for the de-risk).

---

## Artifacts (final)

- **Models (HF, public):** `rootxhacker/HobbyLM-{Base, Chat, Computer-Use, Omni, Diffusion, Image,
  SAE, gguf}`.
- **Demo:** `huggingface.co/spaces/rootxhacker/HobbyLM-Playground` (ZeroGPU, 5 tabs).
- **Code:** `github.com/harishsg993010/HobbyLM` — the training stack (`hobbylm/`, `training/`), the
  from-scratch Rust engine (`hobby-rs/`), the desktop app (`hobby-chat/`), the image model
  (`hobby_image/`), and the SAE.
