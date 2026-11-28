# hobby-det — deterministic integer-only inference for HobbyLM

A second CPU engine for the HobbyLM 500M sparse-MoE model, alongside
[`hobby-rs`](../hobby-rs). Same model, same tokenizer, same GGUF — but between
the input token ids and the i32 logits there is **not one floating-point
operation**. Every matmul, RMSNorm, SiLU/SwiGLU, softmax, rotary embedding,
router sigmoid, top-k selection and residual add is exact integer arithmetic on
dyadic (`m / 2^k`) scales.

The point is **determinism, not compression**. The same artifact produces
bit-identical logits regardless of thread count, SIMD kernel, how the prompt is
chunked, prefill vs. token-by-token decode, or which CPU it runs on. It is also
**5.3× faster than the f32 engine** and **3.8× faster than its Q8_0 path**, so
this is not a tradeoff.

```
$ hobby-det demo --model hobbylm-chat.det --gguf chat-bailingmoe2.gguf -n 64

artifact sha256: ab9fd056d4feacff…
hardware: 12 cores, avx2=true, 64 tokens generated per row

configuration                             logits hash    tokens hash   time
all cores, simd, one-shot prefill        ded2d0ffab92   f1b1359257c6   1.0s
1 thread,   simd, one-shot prefill       ded2d0ffab92   f1b1359257c6   1.4s
all cores, SCALAR kernel                 ded2d0ffab92   f1b1359257c6   3.2s
1 thread,   SCALAR kernel                ded2d0ffab92   f1b1359257c6   7.9s
all cores, prefill in chunks of 7        ded2d0ffab92   f1b1359257c6   1.2s
all cores, prefill token-by-token        ded2d0ffab92   f1b1359257c6   2.1s

6 configurations, 1 unique logits hash — bit-identical throughout.
```

Those six rows share no execution path worth speaking of: a 12-way parallel
AVX2 run and a single-threaded scalar run, a prompt swallowed whole and the same
prompt fed one token at a time. They agree on all 64 steps, not to a tolerance —
on every bit of every one of the 50,304 logits.

## Why float inference can't promise this

**Floating-point addition is not associative**: `(a+b)+c ≠ a+(b+c)`, because each
addition rounds. A dot product's value therefore depends on the order it is
summed in — and that order is chosen by the kernel, not by the model. The SIMD
width, the number of accumulators, how rayon splits the rows, whether the prompt
went through a batched matmul or a matvec: all of them change the order, and
none of them are part of the model you trained.

Integer addition *is* associative and commutative. Once the whole forward pass
is integer, reduction order stops being a thing you have to control and becomes
a thing that cannot matter. `hobby-det` makes that checkable rather than
asserted: `--kernel scalar|simd`, `--threads`, and `--chunk` are all knobs that
provably change the execution and provably cannot change the answer.

### Mixture-of-Experts makes this sharper

In a dense model, float nondeterminism is *analog*: a logit moves in its last
bits, and the damage is bounded by how close the argmax was. In an MoE it is
*digital*. The router scores 36 experts, sorts them, and keeps the top 6. Two
scores a hair apart can land on either side of that cut — and when they do, the
token is not computed slightly differently, it goes through a **different
feed-forward network entirely**.

`hobby-det demo` measures this on the real model rather than asserting it. It
runs the actual float forward and, at every MoE layer of every token, re-scores
the router three ways that are algebraically identical and differ only in
summation order (serial, 8 interleaved accumulators, reversed):

```
--- float routing under a changed summation order ---
  8970 routing decisions (real activations, every MoE layer x 598 tokens), summed 3 ways
  summation-order noise in the scores: up to 3.05e-5
  margin at the top-k cut: min 3.81e-6, p1 7.63e-6, median 1.46e-3
  decisions whose margin was inside that noise: 134 (1.494%)
  expert set actually changed: 1 (0.011%)
```

**1.5% of routing decisions have a margin narrower than the noise from
summation order alone** — their outcome is decided by the kernel, not the model.
One in ~9000 actually flipped here. At 15 routing decisions per token that is
roughly one flipped expert per 600 tokens of ordinary prose, each one a fork in
the generation.

The float engine's own routing code shows the shape of the problem:

```rust
order.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());   // hobby-rs
```

Equal scores are ordered by whatever the sort implementation does that day, and
`partial_cmp` on a NaN would panic outright. In `hobby-det` the score is an
exact integer, so "equal" is a fact rather than an accident, and the tie-break is
a stated rule: **lowest expert id wins**.

## Results

Measured on a 12-core x86-64 laptop (AVX2), HobbyLM-Chat 500M, artifact
calibrated on 2048 tokens.

### Accuracy

Perplexity, integer engine vs. the f32 engine on the same text and the same
tokenizer. Float appears only in the analysis (a log-softmax over the i32
logits); the model itself never sees one.

| eval text | f32 | int8 deterministic | ratio |
|---|---|---|---|
| `docs/MULTIMODAL_PLAN.md`, 384 tok | 151.44 | **151.56** | **1.0008** |
| `README.md`, 384 tok (256-token calibration) | 70.98 | 71.82 | 1.0118 |

The usual W8A8 acceptance bar is ≤ 1.05×; this lands at 1.0008 with a
2048-token calibration. Absolute perplexities are high because the eval texts
are markdown-heavy — the ratio is the number that matters.

### Speed

Decode throughput, same prompt, 64 tokens, batch 1:

| engine | weights | tok/s | vs f32 |
|---|---|---|---|
| `hobby-rs` f32 | 2.00 GB | 14.0 | 1.0× |
| `hobby-rs` Q8_0 | 0.56 GB | 19.4 | 1.4× |
| **`hobby-det` int8 (deterministic)** | **0.52 GB** | **73.6** | **5.3×** |
| `hobby-det`, 1 thread | 0.52 GB | 53.4 | 3.8× |

Determinism is not being paid for here. A Q8_0 engine dequantizes every block
back to f32 to accumulate; this one accumulates i8×i8 products in i32 and never
leaves the integers, so the inner loop is `maddubs`/`madd` with no rescale at
all. (That 1-thread number is only 27% off the 12-thread one — at 0.5 GB of
weights per token this is memory-bound, not compute-bound.)

### Determinism suite

`cargo test` — 62 tests, all exact (`assert_eq` on i32 logits, no tolerances):

| check | status |
|---|---|
| run-to-run, repeated | **pass** |
| 1 / 2 / 3 / 8 rayon threads | **pass** |
| AVX2 kernel vs. scalar kernel | **pass** |
| prefill chunked 1 / 2 / 3 / 7 / 16 / 39 / 40 | **pass** |
| one-shot prefill vs. token-by-token, logits at *every* position | **pass** |
| K/V caches byte-identical between those two paths | **pass** |
| continuation independent of where the prompt was split | **pass** |
| causality: appending tokens cannot change an earlier position's logits | **pass** |
| all MoE shapes (top-k 1/6, shared on/off, GQA 1/2/4, all-dense, all-MoE) | **pass** |
| negative control: different weights *do* produce different logits | **pass** |

The suite runs against a synthetic artifact, so it needs no checkpoint and
finishes in ~1.5 s. The properties are properties of the arithmetic, not of any
particular weights — `hobby-det demo` then confirms them on the real model.

## Usage

```bash
cargo build --release

# one-time: float -> integer artifact (the only stage that touches floats)
hobby-det prepare --gguf chat-bailingmoe2.gguf --out hobbylm-chat.det \
                  --calib mytext.txt --calib-tokens 2048

hobby-det gen  --model hobbylm-chat.det --gguf chat-bailingmoe2.gguf \
               --prompt "The capital of France is" -n 64

hobby-det demo --model hobbylm-chat.det --gguf chat-bailingmoe2.gguf
hobby-det ppl  --model hobbylm-chat.det --gguf chat-bailingmoe2.gguf \
               --text eval.txt --float
hobby-det verify        # invariance checks on a synthetic model, no checkpoint
```

The GGUF is still needed at run time **only for the tokenizer**; all model
numerics come from the `.det` artifact.

### Cross-machine comparison

Ship the **artifact**, never re-run `prepare` and expect the same hashes —
preparation is the float stage and is not required to be bit-reproducible. The
demo prints `sha256(artifact)` so two machines' results are provably
comparable; if the sha matches, the logits hash must match too.

## How it works

A simplification of [I-LLM](https://arxiv.org/abs/2405.17849) (arXiv:2405.17849)
— dyadic-scale arithmetic and shift-based integer non-linear operators — with
analytic, training-free smoothing, extended to cover MoE routing, which that
literature does not address.

```
src/
  intmath.rs   canonical integer primitives; the rounding rules are frozen here
  dyadic.rs    (data, m, k) quant/requant machinery, residual stream, expert sums
  gemm.rs      exact i8xi8 -> i32 GEMM: scalar + AVX2, provably identical
  ops.rs       DI-Exp, DI-Sigmoid, DI-Softmax, DI-RMSNorm, DI-SwiGLU, integer RoPE
  router.rs    integer MoE routing: sigmoid, aux-free bias, deterministic top-k
  model.rs     the runtime (loads only the artifact)
  prepare.rs   offline float -> int (calibration, smoothing, quantization)
  artifact.rs  the container format; it has no float dtype to decode into
  synth.rs     synthetic artifacts for the test suite
```

### The load-bearing design decisions

**Everything is per row.** A token's quantization scales, its norm, its routing
decision and its residual exponent are functions of that token alone. Nothing is
shared across rows, so nothing changes when rows are grouped differently. That
one property is what "prefill in one shot == prefill in chunks == token-by-token
decode" reduces to, and it is also what would give batch invariance in a batched
engine.

**Every reduction is an integer sum or max.** GEMM accumulation, softmax sums,
norm sums, expert-output accumulation — associative and commutative, so the
thread count, the vector width and the kernel cannot appear in the result.

**K and V are quantized once**, on a static calibrated scale, at the moment they
are produced, and then only read. The cache is byte-identical whether its rows
arrived in one prefill or one at a time — the test asserts exactly that.

**Expert outputs are summed on a common grid.** The top-k expert contributions
are brought to one power-of-two grid and added in i64, then applied to the
residual once. The order the experts finished in — or were scheduled in — is
invisible. In float MoE this is where `index_add_` atomics inject
nondeterminism; here it is a plain integer sum.

**Masked slots contribute exact zeros**, so what a slot holds cannot leak into a
query that is not allowed to see it.

### Deviations from the paper, and why

1. **The sigmoid is the stable two-branch form**, not Algorithm 3's shared
   row-max frame. With un-smoothed gates (|x| ≳ 8) *both* exponentials underflow
   DI-Exp's output resolution and σ collapses to 0 exactly where the true value
   is ~0.9. `σ(x) = tpos/(tpos+E)` for `x ≥ 0`, `E/(tpos+E)` otherwise, with
   `E = DI-Exp(-|x|)`: elementwise, same machinery, no underflow where σ has
   curvature.
2. **No softmax clipping** (I-LLM Eq. 10). That constant exists to bound the
   range of an 8-bit-quantized softmax input; DI-Exp here runs on the
   full-precision i32 scores, where anything below ≈ −21 underflows to zero on
   its own — which is what `e^x → 0` should do anyway.
3. **15-bit attention probabilities**, not the paper's 8-bit. At 8 bits the
   probability grid becomes the dominant error once the scores are accurate.
   Nothing about determinism depends on the width.
4. **Static per-head K/V cache scales**, not per-token. A per-token K scale sits
   on the row-compare dimension of the softmax and a per-token V scale sits on
   the reduction dimension of probs·V; neither factors out. Static scales also
   make "quantized once, never re-quantized" trivially true. Q stays dynamic
   per-token — its scale is on the row dimension and cancels.
5. **RMSNorm γ folds offline into the next linear's columns** (exact, and it
   removes a runtime multiply). QK-norm γ cannot: RoPE sits in between and mixes
   channel pairs `(j, j+hd/2)` that carry different γ. So that one stays a
   runtime per-channel integer multiply.
6. **RMSNorm ε is dropped** in favour of clamping `rms ≥ 1`. After the input
   scale cancels, an integer ε is zero anyway.
7. **The router gets more precision than the expert GEMMs.** It reads the
   un-quantized i32 normalized activation and i16 weights, accumulating in i64,
   because routing is a discrete decision where a small error is not a small
   error. It costs `n_experts × d_model` per token — nothing next to the expert
   FFNs it selects. Its score grid is 24 fractional bits, deliberately finer than
   the sigmoid's own accuracy: a coarse grid manufactures ties that did not
   exist, and the tie-break would then bias routing toward low expert ids —
   perfectly deterministic and perfectly wrong.
8. **Weight mantissas are 20 bits, not 16.** All channels of a matrix share one
   shift, so the spread of per-channel scales has to fit inside the mantissa.
   See below.

### Two things found in the checkpoint

**~43% of HobbyLM's FFN units are dead.** In `blk.0.ffn_gate` 987 of 2304 output
channels have `max|w| ≈ 4e-43` — subnormal, i.e. decayed to nothing — and it is
the *same* units in the up projection and the corresponding columns of the down
projection. Roughly 6300 of 11520 expert gate rows likewise. The units were
zeroed coherently across all three matrices during training, so the model really
is running at about half its nominal FFN width.

That exposed a real bug in the quantizer, which is worth stating because it
would have been silent: a dead channel's own tiny values still quantize to ±127,
and if its mantissa is clamped up to 1 instead of rounding to 0, the
reconstruction *inflates a dead channel into a live one* — by ~37 orders of
magnitude in this case. The fix is to emit an exact zero for any channel below
the shared grid's smallest representable step (`prepare.rs`). Widening mantissas
to 20 bits reduces how often that arises at all.

### Ablations

| configuration | PPL (`MULTIMODAL_PLAN.md`, 384 tok) | ratio vs f32 |
|---|---|---|
| f32 baseline | 151.44 | 1.000 |
| **final** (QK smoothing α=0.3, activation smoothing α=0.5, 2048-token calibration) | **151.56** | **1.0008** |
| `--no-smooth` (no analytic smoothing at all) | 152.32 | 1.0058 |
| 256-token calibration instead of 2048 | 152.48 | 1.0068 |

Smoothing is worth about 0.5% of perplexity here, and calibration size about the
same. Both are smaller effects than the equivalent work on Qwen3-0.6B, where
dropping QK smoothing roughly doubled perplexity — HobbyLM's post-QK-norm key
channels are simply better conditioned, so int8 has an easier time with them.
The machinery is kept because it is free at run time (both are offline folds)
and because a checkpoint that needs it should not have to discover that the hard
way.

## Scope

- **Autoregressive only.** The diffusion (bidirectional) HobbyLM variant is
  rejected at load with a clear message.
- **Single sequence.** This engine, like `hobby-rs`, decodes one sequence at a
  time, so it does not exercise multi-sequence *batch* invariance — the
  per-token property that would give it is in place and tested through prefill
  chunking, but batching itself is not implemented.
- **Greedy decoding.** Sampling would need an integer PRNG path to stay
  deterministic; the primitive here is exact greedy generation of N tokens.
- **CPU.** No GPU backend; `gemm.rs` is the one file a CUDA/Metal port would
  need to add to, and its contract is exactness rather than any particular
  kernel.
