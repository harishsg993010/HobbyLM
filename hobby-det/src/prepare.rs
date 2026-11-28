//! Offline preparation: HobbyLM F32 GGUF -> integer artifact.
//!
//! This is the ONLY place in the crate where floating point touches model
//! values, and it runs once, offline. Nothing here has to be reproducible
//! across machines — the artifact it emits is the thing that gets copied, and
//! everything downstream of it is exact. (Which is also the rule for
//! cross-machine comparisons: ship the artifact, never re-run `prepare` and
//! expect the same hashes.)
//!
//! Three jobs:
//!
//! 1. **Calibrate.** Run a float reference forward over calibration text and
//!    record per-channel activation ranges at every quantization site.
//! 2. **Smooth.** Compute analytic (training-free) SmoothQuant-style
//!    per-channel factors, and QK smoothing factors for the attention scores.
//!    Both are folds: the runtime multiplies the activation by `1/s` and the
//!    matching `s` is baked into the consumer weights, so the product is
//!    algebraically unchanged and only the quantization grid moves.
//! 3. **Quantize.** Per-output-channel symmetric int8 weights with dyadic
//!    mantissas, per-row int8 embeddings, static int8 K/V scales, int16 rotary
//!    tables and router matrix.

use anyhow::{bail, Context, Result};
use std::path::Path;

use hobby_rs::config::Config as GgufConfig;
use hobby_rs::gguf::Gguf;

use crate::artifact::Writer;
use crate::ops::{build_rope_tables, ROPE_FRAC_BITS};
use crate::router::SCORE_FRAC;

/// Knobs for the offline stage. The defaults are the configuration measured to
/// meet the accuracy bar; see README.
#[derive(Clone, Debug)]
pub struct PrepareOpts {
    /// How many calibration tokens to run (more is better, linearly slower).
    pub calib_tokens: usize,
    pub seq_len: usize,
    /// Head-room on the calibrated static K/V ranges.
    pub kv_margin: f64,
    /// SmoothQuant exponent for activation smoothing.
    pub act_alpha: f64,
    /// Exponent for QK smoothing.
    pub qk_alpha: f64,
    pub smooth: bool,
    pub verbose: bool,
}

impl Default for PrepareOpts {
    fn default() -> Self {
        PrepareOpts {
            calib_tokens: 8192,
            seq_len: 512,
            kv_margin: 1.05,
            act_alpha: 0.5,
            qk_alpha: 0.3,
            smooth: true,
            verbose: true,
        }
    }
}

/// Width of the largest per-channel weight mantissa.
///
/// All channels of a matrix share one shift `k` (so the requant epilogue keeps
/// a scalar exponent and the row stays on a single scale), which means the
/// spread of per-channel scales has to fit inside the mantissa. Sizing the
/// LARGEST channel to 16 bits leaves a channel 2^16x weaker with a mantissa of
/// 1 — a 50% scale error — and real checkpoints do contain near-dead channels.
/// Sizing the largest to 20 bits instead costs nothing (mantissas are i64 and
/// every product involving them is checked below) and gives 4 more bits of
/// headroom to the weak end.
const WEIGHT_MANTISSA_BITS: u32 = 20;
/// Scales for a single row/vector (embeddings, static K/V, smoothing): no
/// cross-channel spread to absorb, so the classic 16 bits is right.
const SCALAR_MANTISSA_BITS: u32 = 16;
const GAMMA_BITS: u32 = 14;
const SMOOTH_BITS: u32 = 14;

// ---------------------------------------------------------------------------
// Float -> dyadic fitting (offline only)
// ---------------------------------------------------------------------------

/// Fit `m / 2^k ~= s` with `m` in `[2^(bits-1), 2^bits)`.
fn fit_dyadic(s: f64, bits: u32) -> (i64, i32) {
    assert!(s > 0.0 && s.is_finite(), "cannot fit scale {s}");
    let mut k = (bits as i32 - 1) - s.log2().floor() as i32;
    let mut m = (s * (2f64).powi(k)).round() as i64;
    if m >= 1 << bits {
        k -= 1;
        m = (s * (2f64).powi(k)).round() as i64;
    }
    if m < 1 << (bits - 1) {
        k += 1;
        m = (s * (2f64).powi(k)).round() as i64;
    }
    (m.clamp(1, (1 << bits) - 1), k)
}

/// Per-output-channel symmetric int8 quantization of an (out, in) matrix.
/// Mantissas share one shift per matrix so the requant epilogue keeps a scalar.
/// Returns (q, m, k, min_mantissa) — the last is a quality readout: the
/// worst-conditioned channel's relative scale error is 0.5 / m.
fn quant_matrix(w: &[f64], out: usize, in_: usize) -> (Vec<i8>, Vec<i64>, i32, i64) {
    assert_eq!(w.len(), out * in_);
    let mut scales = vec![0f64; out];
    let mut smax = 0f64;
    for c in 0..out {
        let amax = w[c * in_..(c + 1) * in_]
            .iter()
            .fold(0f64, |m, &v| m.max(v.abs()));
        scales[c] = amax / 127.0;
        smax = smax.max(scales[c]);
    }
    if smax <= 0.0 {
        // an all-zero matrix: any scale is exact
        return (vec![0i8; out * in_], vec![1i64; out], 0, 1);
    }
    let (_, k) = fit_dyadic(smax, WEIGHT_MANTISSA_BITS);
    let mut q = vec![0i8; out * in_];
    let mut m = vec![1i64; out];
    let mut min_m = i64::MAX;
    for c in 0..out {
        let mc = (scales[c] * (2f64).powi(k)).round() as i64;
        if mc < 1 {
            // This channel's scale is below the shared grid's smallest
            // representable step, so there is no honest mantissa for it.
            // Clamping to 1 would be actively wrong: the row's own values
            // still quantize to +-127, and reconstructing them at 1/2^k
            // INFLATES a dead channel into a live one. HobbyLM has a lot of
            // these — roughly 43% of its FFN units decayed to subnormals
            // during training, gate row / up row / down column together — so
            // this is the difference between reproducing the model and adding
            // noise to half the feed-forward width. Emit an exact zero.
            m[c] = 1;
            continue;
        }
        let inv = 1.0 / scales[c];
        for j in 0..in_ {
            q[c * in_ + j] = (w[c * in_ + j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
        m[c] = mc;
        min_m = min_m.min(mc);
    }
    (q, m, k, if min_m == i64::MAX { 1 } else { min_m })
}

/// Signed per-channel constant (an RMSNorm gamma) as mantissas over one shift.
fn quant_gamma(g: &[f32]) -> (Vec<i64>, i32) {
    let amax = g.iter().fold(0f64, |m, &v| m.max(v.abs() as f64)).max(1e-30);
    let k = (GAMMA_BITS as i32 - 1) - amax.log2().floor() as i32;
    let m: Vec<i64> = g.iter().map(|&v| (v as f64 * (2f64).powi(k)).round() as i64).collect();
    (m, k)
}

/// A smoothing factor vector as a dyadic `1/s` (what the runtime multiplies by),
/// plus the exactly-matching `s` (what the offline weights are multiplied by).
/// They are exact inverses of each other by construction, so the fold is lossless.
fn quant_smooth(inv: &[f64]) -> (Vec<i64>, i32, Vec<f64>) {
    let amax = inv.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1e-30);
    let k = (SMOOTH_BITS as i32 - 1) - amax.log2().floor() as i32;
    let m: Vec<i64> = inv
        .iter()
        .map(|&v| ((v * (2f64).powi(k)).round() as i64).max(1))
        .collect();
    let used: Vec<f64> = m.iter().map(|&mm| 1.0 / (mm as f64 * (2f64).powi(-k))).collect();
    (m, k, used)
}

/// SmoothQuant-style analytic factors for one linear-input site.
/// `s_j = max|x_j|^a / max|W_:,j|^(1-a)`, median-normalized and clamped.
fn smooth_factors(act_max: &[f64], w_col_max: &[f64], alpha: f64) -> Vec<f64> {
    let n = act_max.len();
    let mut s: Vec<f64> = (0..n)
        .map(|j| act_max[j].max(1e-5).powf(alpha) / w_col_max[j].max(1e-5).powf(1.0 - alpha))
        .collect();
    let mut sorted = s.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = sorted[n / 2].max(1e-12);
    for v in s.iter_mut() {
        *v = (*v / med).clamp(1.0 / 64.0, 64.0);
    }
    s
}

fn col_max(w: &[f64], out: usize, in_: usize) -> Vec<f64> {
    let mut m = vec![0f64; in_];
    for c in 0..out {
        for j in 0..in_ {
            let v = w[c * in_ + j].abs();
            if v > m[j] {
                m[j] = v;
            }
        }
    }
    m
}

// ---------------------------------------------------------------------------
// Calibration: a float reference forward that records activation ranges
// ---------------------------------------------------------------------------

/// Per-channel maxima at every site the runtime quantizes.
struct Stats {
    attn_in: Vec<Vec<f64>>,  // [layer][d]      x/rms(x), gamma removed
    ffn_in: Vec<Vec<f64>>,   // [layer][d]
    o_in: Vec<Vec<f64>>,     // [layer][q_dim]  merged attention output
    down_in: Vec<Vec<f64>>,  // [layer][groups*ffn]  silu(g)*u, per expert
    sh_down_in: Vec<Vec<f64>>, // [layer][n_shared*ffn]
    k_chan: Vec<Vec<f64>>,   // [layer][kv*hd]  post QK-norm + RoPE
    q_chan: Vec<Vec<f64>>,   // [layer][kv*hd]  max over the GQA group
    v_head: Vec<Vec<f64>>,   // [layer][kv]
    tokens: usize,
}

fn upd(dst: &mut [f64], src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let a = s.abs();
        if a > *d {
            *d = a;
        }
    }
}

fn rms_of(x: &[f32], eps: f32) -> f32 {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    (ss + eps).sqrt()
}

/// f32 matvec: `w` (out, in) row-major times `x` (in) -> `y` (out).
/// Uses the float engine's own kernel, so the oracle we calibrate against is
/// literally the engine we are replacing.
fn mv(w: &[f32], x: &[f32], y: &mut [f32]) {
    hobby_rs::ops::matvec(w, x, y);
}

struct Weights<'a> {
    qkv: &'a [f32],
    o: &'a [f32],
    attn_norm: &'a [f32],
    ffn_norm: &'a [f32],
    q_norm: &'a [f32],
    k_norm: &'a [f32],
    // dense
    gate: Option<&'a [f32]>,
    up: Option<&'a [f32]>,
    down: Option<&'a [f32]>,
    // moe
    router: Option<&'a [f32]>,
    bias: Option<&'a [f32]>,
    eg: Option<&'a [f32]>,
    eu: Option<&'a [f32]>,
    ed: Option<&'a [f32]>,
    sg: Option<&'a [f32]>,
    su: Option<&'a [f32]>,
    sd: Option<&'a [f32]>,
}

fn layer_weights<'a>(g: &'a Gguf, cfg: &GgufConfig, i: usize) -> Result<Weights<'a>> {
    let f = |s: &str| g.f32(&format!("blk.{i}.{s}"));
    let moe = cfg.is_moe(i);
    Ok(Weights {
        qkv: f("attn_qkv.weight")?,
        o: f("attn_output.weight")?,
        attn_norm: f("attn_norm.weight")?,
        ffn_norm: f("ffn_norm.weight")?,
        q_norm: f("attn_q_norm.weight")?,
        k_norm: f("attn_k_norm.weight")?,
        gate: if moe { None } else { Some(f("ffn_gate.weight")?) },
        up: if moe { None } else { Some(f("ffn_up.weight")?) },
        down: if moe { None } else { Some(f("ffn_down.weight")?) },
        router: if moe { Some(f("ffn_gate_inp.weight")?) } else { None },
        bias: if moe { Some(f("exp_probs_b.bias")?) } else { None },
        eg: if moe { Some(f("ffn_gate_exps.weight")?) } else { None },
        eu: if moe { Some(f("ffn_up_exps.weight")?) } else { None },
        ed: if moe { Some(f("ffn_down_exps.weight")?) } else { None },
        sg: if moe && cfg.n_shared > 0 { Some(f("ffn_gate_shexp.weight")?) } else { None },
        su: if moe && cfg.n_shared > 0 { Some(f("ffn_up_shexp.weight")?) } else { None },
        sd: if moe && cfg.n_shared > 0 { Some(f("ffn_down_shexp.weight")?) } else { None },
    })
}

/// Measured exposure of float MoE routing to summation order.
///
/// At every MoE layer, for every token, the router logits are computed three
/// ways that are algebraically identical and differ only in the order the
/// products are added: serially, in 8 interleaved accumulators (what a SIMD
/// kernel does), and in reverse. Each ordering is a legitimate implementation;
/// which one you get depends on the kernel, the vector width, the thread split
/// and the library version.
#[derive(Default, Debug, Clone)]
pub struct RouterProbe {
    /// Routing decisions examined (tokens x MoE layers).
    pub decisions: usize,
    /// Decisions where a different summation order chose a different expert set.
    pub flips: usize,
    /// Largest score disagreement between orderings seen anywhere.
    pub max_noise: f64,
    /// Smallest gap seen between the last kept expert and the first dropped one.
    pub min_gap: f64,
    /// Decisions whose gap was smaller than the observed order-noise, i.e. ones
    /// whose outcome was decided by the summation order rather than the model.
    pub at_risk: usize,
    /// Gap distribution, for context.
    pub gaps: Vec<f64>,
}

fn dot_serial(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for i in 0..a.len() {
        acc[i % 8] += a[i] * b[i];
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

fn dot_rev(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0f32;
    for i in (0..a.len()).rev() {
        s += a[i] * b[i];
    }
    s
}

/// Score and select with one summation order. Returns (sorted expert set, gap
/// between the kth and (k+1)th score).
fn select(rt: &[f32], bias: &[f32], x: &[f32], n_exp: usize, k: usize,
          dot: &dyn Fn(&[f32], &[f32]) -> f32) -> (Vec<usize>, f64) {
    let d = x.len();
    let mut sel: Vec<(usize, f32)> = (0..n_exp)
        .map(|e| {
            let l = dot(&rt[e * d..(e + 1) * d], x);
            (e, 1.0 / (1.0 + (-l).exp()) + bias[e])
        })
        .collect();
    // an explicit tie-break, so this measures float noise and not sort stability
    sel.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let gap = (sel[k - 1].1 - sel[k].1) as f64;
    let mut top: Vec<usize> = sel[..k].iter().map(|s| s.0).collect();
    top.sort_unstable();
    (top, gap)
}

fn probe_layer(probe: &mut RouterProbe, rt: &[f32], bias: &[f32], x: &[f32], n_exp: usize, k: usize) {
    let d = x.len();
    let (a, gap) = select(rt, bias, x, n_exp, k, &dot_serial);
    let (b, _) = select(rt, bias, x, n_exp, k, &dot_lanes);
    let (c, _) = select(rt, bias, x, n_exp, k, &dot_rev);
    let mut noise = 0f64;
    for e in 0..n_exp {
        let w = &rt[e * d..(e + 1) * d];
        let s = dot_serial(w, x);
        noise = noise
            .max((dot_lanes(w, x) - s).abs() as f64)
            .max((dot_rev(w, x) - s).abs() as f64);
    }
    probe.decisions += 1;
    if a != b || a != c {
        probe.flips += 1;
    }
    probe.max_noise = probe.max_noise.max(noise);
    if probe.min_gap == 0.0 || gap < probe.min_gap {
        probe.min_gap = gap;
    }
    if gap < noise {
        probe.at_risk += 1;
    }
    probe.gaps.push(gap);
}

/// Run the float forward purely to measure routing's exposure to summation
/// order. Same code path as calibration, different observer.
pub fn probe_router(gguf_path: &Path, tokens: &[u32], opts: &PrepareOpts) -> Result<RouterProbe> {
    let g = Gguf::open(gguf_path)?;
    let cfg = GgufConfig::from_gguf(&g)?;
    let mut probe = RouterProbe::default();
    calibrate_inner(&g, &cfg, tokens, opts, Some(&mut probe))?;
    Ok(probe)
}

/// The float model, run only to observe it. Token-at-a-time with a growing
/// cache: slower than a batched prefill, but this runs once and the code stays
/// short enough to audit against the training implementation.
fn calibrate(g: &Gguf, cfg: &GgufConfig, tokens: &[u32], opts: &PrepareOpts) -> Result<Stats> {
    calibrate_inner(g, cfg, tokens, opts, None)
}

fn calibrate_inner(
    g: &Gguf,
    cfg: &GgufConfig,
    tokens: &[u32],
    opts: &PrepareOpts,
    mut probe: Option<&mut RouterProbe>,
) -> Result<Stats> {
    let d = cfg.d_model;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let nl = cfg.n_layers;
    let f = cfg.expert_ffn;
    let rep = cfg.n_heads / cfg.n_kv_heads;
    let eps = cfg.rms_eps;
    let scale = 1.0 / (hd as f32).sqrt();

    let mut st = Stats {
        attn_in: vec![vec![0.0; d]; nl],
        ffn_in: vec![vec![0.0; d]; nl],
        o_in: vec![vec![0.0; qd]; nl],
        down_in: vec![vec![0.0; cfg.n_experts * f]; nl],
        sh_down_in: vec![vec![0.0; cfg.n_shared.max(1) * f]; nl],
        k_chan: vec![vec![0.0; kvd]; nl],
        q_chan: vec![vec![0.0; kvd]; nl],
        v_head: vec![vec![0.0; cfg.n_kv_heads]; nl],
        tokens: 0,
    };

    let embd = g.f32("token_embd.weight")?;
    let rope = hobby_rs::ops::Rope::new(hd, cfg.context_length.max(opts.seq_len), cfg.rope_theta);
    let lw: Vec<Weights> = (0..nl)
        .map(|i| layer_weights(g, cfg, i))
        .collect::<Result<_>>()?;

    let n_seq = tokens.len().div_ceil(opts.seq_len);
    for si in 0..n_seq {
        let seq = &tokens[si * opts.seq_len..(tokens.len()).min((si + 1) * opts.seq_len)];
        if seq.len() < 2 {
            continue;
        }
        let mut kc: Vec<Vec<f32>> = vec![Vec::new(); nl];
        let mut vc: Vec<Vec<f32>> = vec![Vec::new(); nl];
        for (pos, &tok) in seq.iter().enumerate() {
            let mut x = embd[tok as usize * d..(tok as usize + 1) * d].to_vec();
            for li in 0..nl {
                let w = &lw[li];
                // ---- attention ----
                let r = rms_of(&x, eps);
                let nrm: Vec<f32> = x.iter().map(|&v| v / r).collect(); // gamma-free
                upd(&mut st.attn_in[li], &nrm.iter().map(|&v| v as f64).collect::<Vec<_>>());
                let xn: Vec<f32> = nrm.iter().zip(w.attn_norm.iter()).map(|(&a, &b)| a * b).collect();
                let mut qkv = vec![0f32; qd + 2 * kvd];
                mv(w.qkv, &xn, &mut qkv);
                for h in 0..cfg.n_heads {
                    let s = h * hd;
                    let seg = &mut qkv[s..s + hd];
                    let rr = rms_of(seg, eps);
                    for (v, &gm) in seg.iter_mut().zip(w.q_norm.iter()) {
                        *v = *v / rr * gm;
                    }
                    rope.apply(seg, pos);
                    let kvh = h / rep;
                    for i in 0..hd {
                        let a = qkv[s + i].abs() as f64;
                        if a > st.q_chan[li][kvh * hd + i] {
                            st.q_chan[li][kvh * hd + i] = a;
                        }
                    }
                }
                for h in 0..cfg.n_kv_heads {
                    let s = qd + h * hd;
                    let seg = &mut qkv[s..s + hd];
                    let rr = rms_of(seg, eps);
                    for (v, &gm) in seg.iter_mut().zip(w.k_norm.iter()) {
                        *v = *v / rr * gm;
                    }
                    rope.apply(seg, pos);
                    for i in 0..hd {
                        let a = qkv[s + i].abs() as f64;
                        if a > st.k_chan[li][h * hd + i] {
                            st.k_chan[li][h * hd + i] = a;
                        }
                    }
                }
                for h in 0..cfg.n_kv_heads {
                    let s = qd + kvd + h * hd;
                    let a = qkv[s..s + hd].iter().fold(0f32, |m, &v| m.max(v.abs())) as f64;
                    if a > st.v_head[li][h] {
                        st.v_head[li][h] = a;
                    }
                }
                kc[li].extend_from_slice(&qkv[qd..qd + kvd]);
                vc[li].extend_from_slice(&qkv[qd + kvd..]);

                let n = pos + 1;
                let mut attn = vec![0f32; qd];
                let mut sc = vec![0f32; n];
                for h in 0..cfg.n_heads {
                    let kvh = h / rep;
                    let qh = &qkv[h * hd..h * hd + hd];
                    for (j, s) in sc.iter_mut().enumerate() {
                        let b = j * kvd + kvh * hd;
                        *s = hobby_rs::ops::dot(qh, &kc[li][b..b + hd]) * scale;
                    }
                    hobby_rs::ops::softmax(&mut sc);
                    for (j, &p) in sc.iter().enumerate() {
                        let b = j * kvd + kvh * hd;
                        for i in 0..hd {
                            attn[h * hd + i] += p * vc[li][b + i];
                        }
                    }
                }
                upd(&mut st.o_in[li], &attn.iter().map(|&v| v as f64).collect::<Vec<_>>());
                let mut proj = vec![0f32; d];
                mv(w.o, &attn, &mut proj);
                for (a, b) in x.iter_mut().zip(proj.iter()) {
                    *a += *b;
                }

                // ---- feed-forward ----
                let r = rms_of(&x, eps);
                let nrm: Vec<f32> = x.iter().map(|&v| v / r).collect();
                upd(&mut st.ffn_in[li], &nrm.iter().map(|&v| v as f64).collect::<Vec<_>>());
                let xn: Vec<f32> = nrm.iter().zip(w.ffn_norm.iter()).map(|(&a, &b)| a * b).collect();
                let mut out = vec![0f32; d];
                if let (Some(gt), Some(up), Some(dn)) = (w.gate, w.up, w.down) {
                    let df = cfg.dense_ffn;
                    let mut gv = vec![0f32; df];
                    let mut uv = vec![0f32; df];
                    mv(gt, &xn, &mut gv);
                    mv(up, &xn, &mut uv);
                    for i in 0..df {
                        gv[i] = hobby_rs::ops::silu(gv[i]) * uv[i];
                    }
                    upd(
                        &mut st.down_in[li][..df],
                        &gv.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    );
                    mv(dn, &gv, &mut out);
                } else {
                    let (rt, bias) = (w.router.unwrap(), w.bias.unwrap());
                    if let Some(pr) = probe.as_deref_mut() {
                        probe_layer(pr, rt, bias, &xn, cfg.n_experts, cfg.top_k);
                    }
                    let mut lg = vec![0f32; cfg.n_experts];
                    mv(rt, &xn, &mut lg);
                    let scores: Vec<f32> = if cfg.gating_sigmoid {
                        lg.iter().map(|&v| hobby_rs::ops::sigmoid(v)).collect()
                    } else {
                        let mut s = lg.clone();
                        hobby_rs::ops::softmax(&mut s);
                        s
                    };
                    let mut order: Vec<(usize, f32)> =
                        (0..cfg.n_experts).map(|e| (e, scores[e] + bias[e])).collect();
                    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                    let (eg, eu, ed) = (w.eg.unwrap(), w.eu.unwrap(), w.ed.unwrap());
                    for &(e, _) in order.iter().take(cfg.top_k) {
                        let mut gv = vec![0f32; f];
                        let mut uv = vec![0f32; f];
                        mv(&eg[e * f * d..(e + 1) * f * d], &xn, &mut gv);
                        mv(&eu[e * f * d..(e + 1) * f * d], &xn, &mut uv);
                        for i in 0..f {
                            gv[i] = hobby_rs::ops::silu(gv[i]) * uv[i];
                        }
                        upd(
                            &mut st.down_in[li][e * f..(e + 1) * f],
                            &gv.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                        );
                        let mut ye = vec![0f32; d];
                        mv(&ed[e * d * f..(e + 1) * d * f], &gv, &mut ye);
                        let gw = scores[e] * cfg.expert_weights_scale;
                        for (o, &y) in out.iter_mut().zip(ye.iter()) {
                            *o += gw * y;
                        }
                    }
                    if let (Some(sg), Some(su), Some(sd)) = (w.sg, w.su, w.sd) {
                        for e in 0..cfg.n_shared {
                            let mut gv = vec![0f32; f];
                            let mut uv = vec![0f32; f];
                            mv(&sg[e * f * d..(e + 1) * f * d], &xn, &mut gv);
                            mv(&su[e * f * d..(e + 1) * f * d], &xn, &mut uv);
                            for i in 0..f {
                                gv[i] = hobby_rs::ops::silu(gv[i]) * uv[i];
                            }
                            upd(
                                &mut st.sh_down_in[li][e * f..(e + 1) * f],
                                &gv.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                            );
                            let mut ye = vec![0f32; d];
                            mv(&sd[e * d * f..(e + 1) * d * f], &gv, &mut ye);
                            for (o, &y) in out.iter_mut().zip(ye.iter()) {
                                *o += y;
                            }
                        }
                    }
                }
                for (a, b) in x.iter_mut().zip(out.iter()) {
                    *a += *b;
                }
            }
            st.tokens += 1;
        }
        if opts.verbose {
            eprintln!(
                "  calibrated {}/{} sequences ({} tokens)",
                si + 1,
                n_seq,
                st.tokens
            );
        }
    }
    Ok(st)
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------

pub fn prepare(gguf_path: &Path, out_path: &Path, calib: &[u32], opts: &PrepareOpts) -> Result<()> {
    let g = Gguf::open(gguf_path).with_context(|| format!("open {}", gguf_path.display()))?;
    let cfg = GgufConfig::from_gguf(&g)?;
    if cfg.diffusion {
        bail!("this artifact is a diffusion (bidirectional) model; hobby-det v1 is autoregressive only");
    }
    let d = cfg.d_model;
    let hd = cfg.head_dim;
    let qd = cfg.q_dim();
    let kvd = cfg.kv_dim();
    let f = cfg.expert_ffn;

    if opts.verbose {
        eprintln!(
            "model: {} | d={} layers={} ({} dense) heads={}/{} hd={} \
             experts={}x top{} shared={} ffn={}/{} vocab={}",
            cfg.arch, d, cfg.n_layers, cfg.n_dense, cfg.n_heads, cfg.n_kv_heads, hd,
            cfg.n_experts, cfg.top_k, cfg.n_shared, cfg.dense_ffn, f, cfg.vocab_size
        );
        eprintln!("calibrating on {} tokens...", calib.len());
    }
    let st = calibrate(&g, &cfg, calib, opts)?;
    if st.tokens == 0 {
        bail!("calibration produced no tokens; pass more text via --calib");
    }

    let mut w = Writer::new();
    w.meta("d_model", d as i64);
    w.meta("n_layers", cfg.n_layers as i64);
    w.meta("n_dense", cfg.n_dense as i64);
    w.meta("n_heads", cfg.n_heads as i64);
    w.meta("n_kv_heads", cfg.n_kv_heads as i64);
    w.meta("head_dim", hd as i64);
    w.meta("dense_ffn", cfg.dense_ffn as i64);
    w.meta("expert_ffn", f as i64);
    w.meta("n_experts", cfg.n_experts as i64);
    w.meta("top_k", cfg.top_k as i64);
    w.meta("n_shared", cfg.n_shared as i64);
    w.meta("vocab", cfg.vocab_size as i64);
    w.meta("gating_sigmoid", cfg.gating_sigmoid as i64);
    w.meta("norm_topk", cfg.expert_weights_norm as i64);
    w.meta("calib_tokens", st.tokens as i64);
    let (ws_m, ws_k) = fit_dyadic(cfg.expert_weights_scale.max(1e-6) as f64, 16);
    w.meta("wscale_m", ws_m);
    w.meta("wscale_k", ws_k as i64);

    // ---- embedding: per-row int8 (a row IS a token after lookup, so this is
    // ---- per-token quantization) with per-row mantissa AND shift ----
    let emb = g.f32("token_embd.weight")?;
    let vocab = cfg.vocab_size;
    let mut eq = vec![0i8; vocab * d];
    let mut em = vec![0i64; vocab];
    let mut ek = vec![0i64; vocab];
    for t in 0..vocab {
        let row = &emb[t * d..(t + 1) * d];
        let amax = row.iter().fold(0f64, |m, &v| m.max(v.abs() as f64));
        let s = (amax / 127.0).max(1e-30);
        let (m, k) = fit_dyadic(s, SCALAR_MANTISSA_BITS);
        em[t] = m;
        ek[t] = k as i64;
        let inv = 1.0 / s;
        for j in 0..d {
            eq[t * d + j] = (row[j] as f64 * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    w.add_i8("embed.q", vec![vocab as u64, d as u64], eq);
    w.add_i64("embed.m", vec![vocab as u64], em);
    w.add_i64("embed.k", vec![vocab as u64], ek);

    // ---- LM head: output.weight with the final norm's gamma folded into its
    // ---- input columns (exact; the runtime's final norm is gamma-free) ----
    let head = g.f32("output.weight")?;
    let fin = g.f32("output_norm.weight")?;
    let hw: Vec<f64> = (0..vocab * d)
        .map(|i| head[i] as f64 * fin[i % d] as f64)
        .collect();
    let (hq, hm, hk, hmin) = quant_matrix(&hw, vocab, d);
    w.add_i8("head.q", vec![vocab as u64, d as u64], hq);
    w.add_i64("head.m", vec![vocab as u64], hm);
    w.add_i64("head.k", vec![1], vec![hk as i64]);

    // ---- rotary tables ----
    let max_pos = cfg.context_length;
    let (cos, sin) = build_rope_tables(hd, max_pos, cfg.rope_theta as f64);
    w.meta("max_pos", max_pos as i64);
    w.add_i16("rope.cos", vec![cos.len() as u64], cos);
    w.add_i16("rope.sin", vec![sin.len() as u64], sin);

    let mut worst_mantissa = hmin;
    let mut worst_name = "head".to_string();
    let note = |min_m: i64, name: &str, worst: &mut i64, wname: &mut String| {
        if min_m < *worst {
            *worst = min_m;
            *wname = name.to_string();
        }
    };

    for li in 0..cfg.n_layers {
        let lw = layer_weights(&g, &cfg, li)?;
        let p = format!("b{li}");

        // ---- attention input site: fold attn_norm gamma into qkv columns,
        // ---- then compute the smoothing pair ----
        let g_attn = lw.attn_norm;
        let qkv_g: Vec<f64> = (0..(qd + 2 * kvd) * d)
            .map(|i| lw.qkv[i] as f64 * g_attn[i % d] as f64)
            .collect();
        let (as_m, as_k, s_attn) = if opts.smooth {
            let cm = col_max(&qkv_g, qd + 2 * kvd, d);
            let s = smooth_factors(&st.attn_in[li], &cm, opts.act_alpha);
            let inv: Vec<f64> = s.iter().map(|v| 1.0 / v).collect();
            quant_smooth(&inv)
        } else {
            (vec![1i64; d], 0, vec![1.0; d])
        };
        let qkv_s: Vec<f64> = (0..(qd + 2 * kvd) * d)
            .map(|i| qkv_g[i] * s_attn[i % d])
            .collect();
        let (q8, qm, qk, minm) = quant_matrix(&qkv_s, qd + 2 * kvd, d);
        note(minm, &format!("{p}.qkv"), &mut worst_mantissa, &mut worst_name);
        w.add_i8(&format!("{p}.qkv.q"), vec![(qd + 2 * kvd) as u64, d as u64], q8);
        w.add_i64(&format!("{p}.qkv.m"), vec![(qd + 2 * kvd) as u64], qm);
        w.add_i64(&format!("{p}.qkv.k"), vec![1], vec![qk as i64]);
        w.add_i64(&format!("{p}.as.m"), vec![d as u64], as_m);
        w.add_i64(&format!("{p}.as.k"), vec![1], vec![as_k as i64]);

        // ---- QK-norm gammas ----
        let (qn_m, qn_k) = quant_gamma(lw.q_norm);
        let (kn_m, kn_k) = quant_gamma(lw.k_norm);
        w.add_i64(&format!("{p}.qn.m"), vec![hd as u64], qn_m);
        w.add_i64(&format!("{p}.qn.k"), vec![1], vec![qn_k as i64]);
        w.add_i64(&format!("{p}.kn.m"), vec![hd as u64], kn_m);
        w.add_i64(&format!("{p}.kn.k"), vec![1], vec![kn_k as i64]);

        // ---- QK smoothing + static K/V scales ----
        // Post-QK-norm K channels span a huge dynamic range; without this the
        // median channel gets a couple of int8 levels and the scores are
        // destroyed. c_j cancels exactly in the dot product (Q is multiplied by
        // it, K's scale carries it), so this is free accuracy.
        let mut c = vec![1f64; kvd];
        if opts.smooth {
            for j in 0..kvd {
                let kc = st.k_chan[li][j].max(1e-6);
                let qc = st.q_chan[li][j].max(1e-6);
                c[j] = (kc.powf(opts.qk_alpha) / qc.powf(1.0 - opts.qk_alpha))
                    .clamp(1.0 / 64.0, 64.0);
            }
        }
        let (qs_m, qs_k, _) = {
            // Q is multiplied by c itself (not 1/c), so quantize c directly
            let amax = c.iter().cloned().fold(0f64, f64::max).max(1e-30);
            let k = (SMOOTH_BITS as i32 - 1) - amax.log2().floor() as i32;
            let m: Vec<i64> = c.iter().map(|&v| ((v * (2f64).powi(k)).round() as i64).max(1)).collect();
            let used: Vec<f64> = m.iter().map(|&mm| mm as f64 * (2f64).powi(-k)).collect();
            (m, k, used)
        };
        let c_used: Vec<f64> = qs_m.iter().map(|&mm| mm as f64 * (2f64).powi(-qs_k)).collect();
        w.add_i64(&format!("{p}.qs.m"), vec![kvd as u64], qs_m);
        w.add_i64(&format!("{p}.qs.k"), vec![1], vec![qs_k as i64]);

        let mut kq_m = vec![0i64; kvd];
        let mut kq_k = vec![0i64; kvd];
        let mut ks_m = vec![0i64; cfg.n_kv_heads];
        let mut ks_k = vec![0i64; cfg.n_kv_heads];
        let mut vq_m = vec![0i64; cfg.n_kv_heads];
        let mut vq_k = vec![0i64; cfg.n_kv_heads];
        let sqrt_d = (hd as f64).sqrt();
        for h in 0..cfg.n_kv_heads {
            // after smoothing, K/c is well-balanced across channels, so one
            // per-head base scale captures every channel
            let smoothed = (0..hd)
                .map(|i| st.k_chan[li][h * hd + i] / c_used[h * hd + i])
                .fold(0f64, f64::max)
                .max(1e-12);
            let s_kh = smoothed * opts.kv_margin / 127.0;
            for i in 0..hd {
                let (m, k) = fit_dyadic(c_used[h * hd + i] * s_kh, SCALAR_MANTISSA_BITS);
                kq_m[h * hd + i] = m;
                kq_k[h * hd + i] = k as i64;
            }
            // score scale, with 1/sqrt(head_dim) folded in (exact for any dim)
            let (m, k) = fit_dyadic(s_kh / sqrt_d, SCALAR_MANTISSA_BITS);
            ks_m[h] = m;
            ks_k[h] = k as i64;
            let (m, k) = fit_dyadic(
                (st.v_head[li][h].max(1e-12) * opts.kv_margin / 127.0).max(1e-30),
                SCALAR_MANTISSA_BITS,
            );
            vq_m[h] = m;
            vq_k[h] = k as i64;
        }
        w.add_i64(&format!("{p}.kq.m"), vec![kvd as u64], kq_m);
        w.add_i64(&format!("{p}.kq.k"), vec![kvd as u64], kq_k);
        w.add_i64(&format!("{p}.ks.m"), vec![cfg.n_kv_heads as u64], ks_m);
        w.add_i64(&format!("{p}.ks.k"), vec![cfg.n_kv_heads as u64], ks_k);
        w.add_i64(&format!("{p}.vq.m"), vec![cfg.n_kv_heads as u64], vq_m);
        w.add_i64(&format!("{p}.vq.k"), vec![cfg.n_kv_heads as u64], vq_k);

        // ---- attention output projection ----
        let o_f: Vec<f64> = lw.o.iter().map(|&v| v as f64).collect();
        let (os_m, os_k, s_o) = if opts.smooth {
            let cm = col_max(&o_f, d, qd);
            let s = smooth_factors(&st.o_in[li], &cm, opts.act_alpha);
            quant_smooth(&s.iter().map(|v| 1.0 / v).collect::<Vec<_>>())
        } else {
            (vec![1i64; qd], 0, vec![1.0; qd])
        };
        let o_s: Vec<f64> = (0..d * qd).map(|i| o_f[i] * s_o[i % qd]).collect();
        let (oq, om, ok, minm) = quant_matrix(&o_s, d, qd);
        note(minm, &format!("{p}.o"), &mut worst_mantissa, &mut worst_name);
        w.add_i8(&format!("{p}.o.q"), vec![d as u64, qd as u64], oq);
        w.add_i64(&format!("{p}.o.m"), vec![d as u64], om);
        w.add_i64(&format!("{p}.o.k"), vec![1], vec![ok as i64]);
        w.add_i64(&format!("{p}.os.m"), vec![qd as u64], os_m);
        w.add_i64(&format!("{p}.os.k"), vec![1], vec![os_k as i64]);

        // ---- feed-forward ----
        let g_ffn = lw.ffn_norm;
        // gamma folds into every consumer of the ffn norm, the router included
        // (the runtime routes from the bare normalized activation).
        let fold = |m: &[f32], out: usize| -> Vec<f64> {
            (0..out * d).map(|i| m[i] as f64 * g_ffn[i % d] as f64).collect()
        };

        if cfg.is_moe(li) {
            let df = f;
            let eg = fold_stack(lw.eg.unwrap(), cfg.n_experts, df, d, g_ffn);
            let eu = fold_stack(lw.eu.unwrap(), cfg.n_experts, df, d, g_ffn);
            let rt = fold(lw.router.unwrap(), cfg.n_experts);
            // input smoothing shared by every expert (they all consume the same
            // normalized row); the router does NOT get it, so its weights keep
            // only the gamma fold
            let (ms_m, ms_k, s_mlp) = if opts.smooth {
                let mut cm = vec![0f64; d];
                for e in 0..cfg.n_experts {
                    for (a, b) in cm.iter_mut().zip(col_max(&eg[e], df, d).iter()) {
                        *a = a.max(*b);
                    }
                    for (a, b) in cm.iter_mut().zip(col_max(&eu[e], df, d).iter()) {
                        *a = a.max(*b);
                    }
                }
                let s = smooth_factors(&st.ffn_in[li], &cm, opts.act_alpha);
                quant_smooth(&s.iter().map(|v| 1.0 / v).collect::<Vec<_>>())
            } else {
                (vec![1i64; d], 0, vec![1.0; d])
            };
            w.add_i64(&format!("{p}.ms.m"), vec![d as u64], ms_m);
            w.add_i64(&format!("{p}.ms.k"), vec![1], vec![ms_k as i64]);

            // router: int16, one scale for the matrix (it is tiny and its
            // weights are initialized small and stay well-conditioned)
            let rmax = rt.iter().fold(0f64, |m, &v| m.max(v.abs())).max(1e-30);
            let rk = (32767.0 / rmax).log2().floor() as i32;
            let rw: Vec<i16> = rt
                .iter()
                .map(|&v| (v * (2f64).powi(rk)).round().clamp(-32767.0, 32767.0) as i16)
                .collect();
            w.add_i16(&format!("{p}.rw"), vec![(cfg.n_experts * d) as u64], rw);
            w.add_i64(&format!("{p}.rw.k"), vec![1], vec![rk as i64]);
            let bias = lw.bias.unwrap();
            let rb: Vec<i64> = bias
                .iter()
                .map(|&v| (v as f64 * (1i64 << SCORE_FRAC) as f64).round() as i64)
                .collect();
            w.add_i64(&format!("{p}.rb"), vec![cfg.n_experts as u64], rb);

            write_experts(
                &mut w,
                &format!("{p}.e"),
                &eg,
                &eu,
                lw.ed.unwrap(),
                cfg.n_experts,
                df,
                d,
                &s_mlp,
                &st.down_in[li],
                opts,
                &mut worst_mantissa,
                &mut worst_name,
            );
            if cfg.n_shared > 0 {
                let sg = fold_stack(lw.sg.unwrap(), cfg.n_shared, df, d, g_ffn);
                let su = fold_stack(lw.su.unwrap(), cfg.n_shared, df, d, g_ffn);
                write_experts(
                    &mut w,
                    &format!("{p}.s"),
                    &sg,
                    &su,
                    lw.sd.unwrap(),
                    cfg.n_shared,
                    df,
                    d,
                    &s_mlp,
                    &st.sh_down_in[li],
                    opts,
                    &mut worst_mantissa,
                    &mut worst_name,
                );
            }
        } else {
            let df = cfg.dense_ffn;
            let gt = fold(lw.gate.unwrap(), df);
            let up = fold(lw.up.unwrap(), df);
            let (ms_m, ms_k, s_mlp) = if opts.smooth {
                let mut cm = col_max(&gt, df, d);
                for (a, b) in cm.iter_mut().zip(col_max(&up, df, d).iter()) {
                    *a = a.max(*b);
                }
                let s = smooth_factors(&st.ffn_in[li], &cm, opts.act_alpha);
                quant_smooth(&s.iter().map(|v| 1.0 / v).collect::<Vec<_>>())
            } else {
                (vec![1i64; d], 0, vec![1.0; d])
            };
            w.add_i64(&format!("{p}.ms.m"), vec![d as u64], ms_m);
            w.add_i64(&format!("{p}.ms.k"), vec![1], vec![ms_k as i64]);
            for (name, mat) in [("gate", &gt), ("up", &up)] {
                let sm: Vec<f64> = (0..df * d).map(|i| mat[i] * s_mlp[i % d]).collect();
                let (q, m, k, minm) = quant_matrix(&sm, df, d);
                note(minm, &format!("{p}.{name}"), &mut worst_mantissa, &mut worst_name);
                w.add_i8(&format!("{p}.{name}.q"), vec![df as u64, d as u64], q);
                w.add_i64(&format!("{p}.{name}.m"), vec![df as u64], m);
                w.add_i64(&format!("{p}.{name}.k"), vec![1], vec![k as i64]);
            }
            let dn: Vec<f64> = lw.down.unwrap().iter().map(|&v| v as f64).collect();
            let (ds_m, ds_k, s_dn) = if opts.smooth {
                let cm = col_max(&dn, d, df);
                let s = smooth_factors(&st.down_in[li][..df], &cm, opts.act_alpha);
                quant_smooth(&s.iter().map(|v| 1.0 / v).collect::<Vec<_>>())
            } else {
                (vec![1i64; df], 0, vec![1.0; df])
            };
            let dn_s: Vec<f64> = (0..d * df).map(|i| dn[i] * s_dn[i % df]).collect();
            let (q, m, k, minm) = quant_matrix(&dn_s, d, df);
            note(minm, &format!("{p}.down"), &mut worst_mantissa, &mut worst_name);
            w.add_i8(&format!("{p}.down.q"), vec![d as u64, df as u64], q);
            w.add_i64(&format!("{p}.down.m"), vec![d as u64], m);
            w.add_i64(&format!("{p}.down.k"), vec![1], vec![k as i64]);
            w.add_i64(&format!("{p}.ds.m"), vec![df as u64], ds_m);
            w.add_i64(&format!("{p}.ds.k"), vec![1], vec![ds_k as i64]);
        }
        if opts.verbose {
            eprintln!("  quantized layer {}/{}", li + 1, cfg.n_layers);
        }
    }

    w.meta("rope_frac_bits", ROPE_FRAC_BITS as i64);
    w.write(out_path)?;
    if opts.verbose {
        eprintln!(
            "wrote {} | worst weight mantissa {} ({}) -> <= {:.2}% scale error",
            out_path.display(),
            worst_mantissa,
            worst_name,
            50.0 / worst_mantissa as f64
        );
    }
    Ok(())
}

/// Fold an RMSNorm gamma into the input columns of a stack of expert matrices.
fn fold_stack(w: &[f32], n: usize, out: usize, in_: usize, gamma: &[f32]) -> Vec<Vec<f64>> {
    (0..n)
        .map(|e| {
            let base = e * out * in_;
            (0..out * in_)
                .map(|i| w[base + i] as f64 * gamma[i % in_] as f64)
                .collect()
        })
        .collect()
}

/// Quantize one stack of experts (gate/up/down + the down-input smoothing).
#[allow(clippy::too_many_arguments)]
fn write_experts(
    w: &mut Writer,
    prefix: &str,
    eg: &[Vec<f64>],
    eu: &[Vec<f64>],
    ed_raw: &[f32],
    n: usize,
    f: usize,
    d: usize,
    s_mlp: &[f64],
    down_in: &[f64],
    opts: &PrepareOpts,
    worst: &mut i64,
    wname: &mut String,
) {
    let mut gq = Vec::with_capacity(n * f * d);
    let mut gm = Vec::with_capacity(n * f);
    let mut gk = Vec::with_capacity(n);
    let mut uq = Vec::with_capacity(n * f * d);
    let mut um = Vec::with_capacity(n * f);
    let mut uk = Vec::with_capacity(n);
    let mut dq = Vec::with_capacity(n * d * f);
    let mut dm = Vec::with_capacity(n * d);
    let mut dk = Vec::with_capacity(n);
    let mut dsm = Vec::with_capacity(n * f);
    let mut dsk = Vec::with_capacity(n);

    for e in 0..n {
        for (src, q, m, k) in [
            (&eg[e], &mut gq, &mut gm, &mut gk),
            (&eu[e], &mut uq, &mut um, &mut uk),
        ] {
            let sm: Vec<f64> = (0..f * d).map(|i| src[i] * s_mlp[i % d]).collect();
            let (qq, mm, kk, minm) = quant_matrix(&sm, f, d);
            if minm < *worst {
                *worst = minm;
                *wname = format!("{prefix}[{e}]");
            }
            q.extend_from_slice(&qq);
            m.extend_from_slice(&mm);
            k.push(kk as i64);
        }
        let dn: Vec<f64> = ed_raw[e * d * f..(e + 1) * d * f]
            .iter()
            .map(|&v| v as f64)
            .collect();
        let (sm_m, sm_k, s_dn) = if opts.smooth {
            let cm = col_max(&dn, d, f);
            let s = smooth_factors(&down_in[e * f..(e + 1) * f], &cm, opts.act_alpha);
            quant_smooth(&s.iter().map(|v| 1.0 / v).collect::<Vec<_>>())
        } else {
            (vec![1i64; f], 0, vec![1.0; f])
        };
        let dn_s: Vec<f64> = (0..d * f).map(|i| dn[i] * s_dn[i % f]).collect();
        let (qq, mm, kk, minm) = quant_matrix(&dn_s, d, f);
        if minm < *worst {
            *worst = minm;
            *wname = format!("{prefix}d[{e}]");
        }
        dq.extend_from_slice(&qq);
        dm.extend_from_slice(&mm);
        dk.push(kk as i64);
        dsm.extend_from_slice(&sm_m);
        dsk.push(sm_k as i64);
    }
    let (n64, f64_, d64) = (n as u64, f as u64, d as u64);
    w.add_i8(&format!("{prefix}g.q"), vec![n64, f64_, d64], gq);
    w.add_i64(&format!("{prefix}g.m"), vec![n64 * f64_], gm);
    w.add_i64(&format!("{prefix}g.k"), vec![n64], gk);
    w.add_i8(&format!("{prefix}u.q"), vec![n64, f64_, d64], uq);
    w.add_i64(&format!("{prefix}u.m"), vec![n64 * f64_], um);
    w.add_i64(&format!("{prefix}u.k"), vec![n64], uk);
    w.add_i8(&format!("{prefix}d.q"), vec![n64, d64, f64_], dq);
    w.add_i64(&format!("{prefix}d.m"), vec![n64 * d64], dm);
    w.add_i64(&format!("{prefix}d.k"), vec![n64], dk);
    w.add_i64(&format!("{prefix}ds.m"), vec![n64 * f64_], dsm);
    w.add_i64(&format!("{prefix}ds.k"), vec![n64], dsk);
}
