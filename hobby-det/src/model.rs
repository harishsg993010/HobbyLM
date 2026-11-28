//! The integer-only HobbyLM runtime.
//!
//! Loads nothing but the integer artifact, and every value between the token id
//! and the i32 logits is an integer. The structure that makes the determinism
//! claims true rather than merely observed:
//!
//! * **Everything is per row.** A token's quantization scales, its norm, its
//!   routing decision and its residual exponent are functions of that token
//!   alone. Nothing is shared across rows, so nothing changes when rows are
//!   grouped differently — which is what "prefill in one shot == prefill in
//!   chunks == token-by-token decode" reduces to.
//! * **Every reduction is an integer sum or max.** GEMM accumulation, softmax
//!   sums, norm sums, expert-output accumulation: all associative and
//!   commutative, so thread count, SIMD width and kernel choice cannot show up
//!   in the result.
//! * **K and V are quantized once**, on a static calibrated scale, at the
//!   moment they are produced. The cache is therefore byte-identical whether
//!   its rows arrived in one prefill or one at a time.
//! * **Masked slots contribute exact zeros**, so what a slot holds cannot leak
//!   into a query that is not allowed to see it.

use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;

use crate::artifact::Artifact;
use crate::dyadic::{self, Dyad, Grid};
use crate::gemm::{matmul_i8, Kernel};
use crate::intmath::*;
use crate::ops::{self, NORM_FRAC_BITS, PROB_FRAC_BITS};
use crate::router::{self, Route, RouterWeights, SCORE_FRAC};

/// Fractional bits of the SwiGLU sigmoid (values in [0, 128]).
const SWIGLU_SIG_FRAC: u32 = 7;
/// Requant widths: how much magnitude each intermediate keeps before the next op.
const GATE_BITS: u32 = 14;
const DELTA_BITS: u32 = 20;

/// A quantized weight matrix: `groups` stacked (out, in) matrices, each with
/// per-output-channel mantissas and one shared shift.
pub struct QMat {
    pub q: Vec<i8>,
    pub m: Vec<i64>,
    pub k: Vec<i64>,
    pub out: usize,
    pub in_: usize,
    pub groups: usize,
}

impl QMat {
    fn load(a: &Artifact, prefix: &str) -> Result<QMat> {
        let dims = a.dims(&format!("{prefix}.q"))?.to_vec();
        let (groups, out, in_) = match dims.len() {
            2 => (1usize, dims[0] as usize, dims[1] as usize),
            3 => (dims[0] as usize, dims[1] as usize, dims[2] as usize),
            n => bail!("{prefix}.q: expected 2 or 3 dims, got {n}"),
        };
        let q = a.i8(&format!("{prefix}.q"))?.to_vec();
        let m = a.i64v(&format!("{prefix}.m"))?;
        let k = a.i64v(&format!("{prefix}.k"))?;
        if q.len() != groups * out * in_ || m.len() != groups * out || k.len() != groups {
            bail!("{prefix}: inconsistent shapes");
        }
        Ok(QMat { q, m, k, out, in_, groups })
    }

    #[inline]
    fn w(&self, g: usize) -> &[i8] {
        let n = self.out * self.in_;
        &self.q[g * n..(g + 1) * n]
    }
    #[inline]
    fn cm(&self, g: usize) -> &[i64] {
        &self.m[g * self.out..(g + 1) * self.out]
    }
    #[inline]
    fn ck(&self, g: usize) -> i32 {
        self.k[g] as i32
    }
    fn bytes(&self) -> usize {
        self.q.len() + self.m.len() * 8 + self.k.len() * 8
    }
}

/// A per-channel dyadic multiplier applied to an activation before it is
/// quantized (SmoothQuant-style); the matching factor is folded into the
/// consumer's weights offline, so the product is unchanged.
struct Smooth {
    m: Vec<i64>,
    k: i32,
}

impl Smooth {
    fn load(a: &Artifact, prefix: &str) -> Result<Smooth> {
        Ok(Smooth {
            m: a.i64v(&format!("{prefix}.m"))?,
            k: a.i64_at(&format!("{prefix}.k"), 0)? as i32,
        })
    }
    /// `out = x * m`, returning the new exponent.
    fn apply(&self, x: &[i32], k: i32, out: &mut Vec<i64>) -> i32 {
        out.clear();
        out.extend(x.iter().zip(self.m.iter()).map(|(&v, &s)| v as i64 * s));
        k + self.k
    }
}

struct ExpertSet {
    gate: QMat,
    up: QMat,
    down: QMat,
    ds_m: Vec<i64>, // per-expert down-input smoothing, [groups * ffn]
    ds_k: Vec<i64>, // [groups]
}

impl ExpertSet {
    fn load(a: &Artifact, prefix: &str) -> Result<ExpertSet> {
        Ok(ExpertSet {
            gate: QMat::load(a, &format!("{prefix}g"))?,
            up: QMat::load(a, &format!("{prefix}u"))?,
            down: QMat::load(a, &format!("{prefix}d"))?,
            ds_m: a.i64v(&format!("{prefix}ds.m"))?,
            ds_k: a.i64v(&format!("{prefix}ds.k"))?,
        })
    }
    fn n(&self) -> usize {
        self.gate.groups
    }
    fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

enum Ffn {
    Dense {
        gate: QMat,
        up: QMat,
        down: QMat,
        ds: Smooth,
    },
    Moe {
        rw: Vec<i16>,
        rw_k: i32,
        rb: Vec<i64>,
        routed: ExpertSet,
        shared: Option<ExpertSet>,
    },
}

struct Layer {
    qkv: QMat,
    o: QMat,
    qn_m: Vec<i64>,
    qn_k: i32,
    kn_m: Vec<i64>,
    kn_k: i32,
    attn_in: Smooth,
    o_in: Smooth,
    ffn_in: Smooth,
    qs_m: Vec<i64>, // QK smoothing, per (kv head, channel)
    qs_k: i32,
    kq: Vec<Dyad>, // static K cache scale, per (kv head, channel)
    ks: Vec<Dyad>, // score scale (per kv head), with 1/sqrt(head_dim) folded in
    vq: Vec<Dyad>, // static V cache scale, per kv head
    v_align: Vec<i64>, // per attention-output channel: V mantissa aligned to v_k
    v_k: i32,
    ffn: Ffn,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub d_model: usize,
    pub n_layers: usize,
    pub n_dense: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dense_ffn: usize,
    pub expert_ffn: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub n_shared: usize,
    pub vocab: usize,
    pub max_pos: usize,
    pub gating_sigmoid: bool,
    pub norm_topk: bool,
}

impl Config {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    pub fn group(&self) -> usize {
        self.n_heads / self.n_kv_heads
    }
    pub fn is_moe(&self, l: usize) -> bool {
        l >= self.n_dense
    }
}

/// One position's logits: `value[v] = data[v] * row.m * head_m[v] / 2^(row.k + head_k)`.
/// The i32 data is the thing that must be bit-identical across runs; converting
/// it to floats is analysis, and lives outside the model.
#[derive(Clone, Debug)]
pub struct Logits {
    pub data: Vec<i32>,
    pub row: Dyad,
}

/// Preallocated int8 K/V cache. Slot index == absolute position; a slot is
/// written exactly once, when its token is processed, and never rewritten.
///
/// Cloneable, because scoring several continuations of one context is a real
/// workload (every multiple-choice benchmark) and re-running the shared prefix
/// four times is waste. Since a slot's bytes are fixed at the moment it is
/// written, a cloned cache is indistinguishable from one built by replaying the
/// prefix — which the test suite asserts rather than assumes.
#[derive(Clone)]
pub struct KvCache {
    pub k: Vec<Vec<i8>>,
    pub v: Vec<Vec<i8>>,
    pub len: usize,
}

impl KvCache {
    pub fn new(cfg: &Config) -> KvCache {
        KvCache {
            k: (0..cfg.n_layers).map(|_| Vec::new()).collect(),
            v: (0..cfg.n_layers).map(|_| Vec::new()).collect(),
            len: 0,
        }
    }
    pub fn clear(&mut self) {
        for b in self.k.iter_mut().chain(self.v.iter_mut()) {
            b.clear();
        }
        self.len = 0;
    }
}

pub struct DetModel {
    pub cfg: Config,
    pub kernel: Kernel,
    pub artifact_sha: String,
    embed_q: Vec<i8>,
    embed_m: Vec<i64>,
    embed_k: Vec<i64>,
    head: QMat,
    head_m: Vec<i64>,
    rope_cos: Vec<i16>,
    rope_sin: Vec<i16>,
    layers: Vec<Layer>,
    wscale: Dyad,
}

/// Per-row working state: the residual stream on its own power-of-two exponent.
struct Row {
    h: Vec<i64>,
    k: i32,
}

impl DetModel {
    pub fn load(path: &Path, kernel: Kernel) -> Result<DetModel> {
        let a = Artifact::open(path)?;
        let g = |k: &str| a.meta_usize(k);
        let cfg = Config {
            d_model: g("d_model")?,
            n_layers: g("n_layers")?,
            n_dense: g("n_dense")?,
            n_heads: g("n_heads")?,
            n_kv_heads: g("n_kv_heads")?,
            head_dim: g("head_dim")?,
            dense_ffn: g("dense_ffn")?,
            expert_ffn: g("expert_ffn")?,
            n_experts: g("n_experts")?,
            top_k: g("top_k")?,
            n_shared: g("n_shared")?,
            vocab: g("vocab")?,
            max_pos: g("max_pos")?,
            gating_sigmoid: a.meta_i64("gating_sigmoid")? != 0,
            norm_topk: a.meta_i64("norm_topk")? != 0,
        };
        // Overflow budget, asserted from the config rather than assumed: every
        // i8 GEMM accumulates in i32, so K * 127^2 must stay under 2^31.
        for kdim in [cfg.d_model, cfg.q_dim(), cfg.dense_ffn, cfg.expert_ffn, cfg.head_dim] {
            if (kdim as i64) * 127 * 127 >= (1i64 << 31) {
                bail!("reduction dim {kdim} would overflow an i32 accumulator");
            }
        }

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("b{i}");
            let vq: Vec<Dyad> = {
                let m = a.i64v(&format!("{p}.vq.m"))?;
                let k = a.i64v(&format!("{p}.vq.k"))?;
                m.iter().zip(k.iter()).map(|(&m, &k)| Dyad::new(m, k as i32)).collect()
            };
            // The attention output concatenates heads whose V scales differ.
            // Align them once, at load, to the coarsest exponent so the merged
            // row carries a single scale: exact, and it turns a per-head
            // correction into a per-channel constant.
            let v_k = vq.iter().map(|d| d.k).max().unwrap();
            let mut v_align = vec![0i64; cfg.q_dim()];
            for hq in 0..cfg.n_heads {
                let kvh = hq / cfg.group();
                let s = lshift(vq[kvh].m, (v_k - vq[kvh].k) as u32);
                for d in 0..cfg.head_dim {
                    v_align[hq * cfg.head_dim + d] = s;
                }
            }
            let kq: Vec<Dyad> = {
                let m = a.i64v(&format!("{p}.kq.m"))?;
                let k = a.i64v(&format!("{p}.kq.k"))?;
                m.iter().zip(k.iter()).map(|(&m, &k)| Dyad::new(m, k as i32)).collect()
            };
            let ks: Vec<Dyad> = {
                let m = a.i64v(&format!("{p}.ks.m"))?;
                let k = a.i64v(&format!("{p}.ks.k"))?;
                m.iter().zip(k.iter()).map(|(&m, &k)| Dyad::new(m, k as i32)).collect()
            };
            let ffn = if cfg.is_moe(i) {
                Ffn::Moe {
                    rw: a.i16v(&format!("{p}.rw"))?,
                    rw_k: a.i64_at(&format!("{p}.rw.k"), 0)? as i32,
                    rb: a.i64v(&format!("{p}.rb"))?,
                    routed: ExpertSet::load(&a, &format!("{p}.e"))?,
                    shared: if cfg.n_shared > 0 {
                        Some(ExpertSet::load(&a, &format!("{p}.s"))?)
                    } else {
                        None
                    },
                }
            } else {
                Ffn::Dense {
                    gate: QMat::load(&a, &format!("{p}.gate"))?,
                    up: QMat::load(&a, &format!("{p}.up"))?,
                    down: QMat::load(&a, &format!("{p}.down"))?,
                    ds: Smooth::load(&a, &format!("{p}.ds"))?,
                }
            };
            layers.push(Layer {
                qkv: QMat::load(&a, &format!("{p}.qkv"))?,
                o: QMat::load(&a, &format!("{p}.o"))?,
                qn_m: a.i64v(&format!("{p}.qn.m"))?,
                qn_k: a.i64_at(&format!("{p}.qn.k"), 0)? as i32,
                kn_m: a.i64v(&format!("{p}.kn.m"))?,
                kn_k: a.i64_at(&format!("{p}.kn.k"), 0)? as i32,
                attn_in: Smooth::load(&a, &format!("{p}.as"))?,
                o_in: Smooth::load(&a, &format!("{p}.os"))?,
                ffn_in: Smooth::load(&a, &format!("{p}.ms"))?,
                qs_m: a.i64v(&format!("{p}.qs.m"))?,
                qs_k: a.i64_at(&format!("{p}.qs.k"), 0)? as i32,
                kq,
                ks,
                vq,
                v_align,
                v_k,
                ffn,
            });
        }

        let model = DetModel {
            embed_q: a.i8("embed.q")?.to_vec(),
            embed_m: a.i64v("embed.m")?,
            embed_k: a.i64v("embed.k")?,
            head: QMat::load(&a, "head")?,
            head_m: a.i64v("head.m")?,
            rope_cos: a.i16v("rope.cos")?,
            rope_sin: a.i16v("rope.sin")?,
            wscale: Dyad::new(a.meta_i64("wscale_m")?, a.meta_i64("wscale_k")? as i32),
            artifact_sha: String::new(),
            layers,
            kernel,
            cfg,
        };
        Ok(model)
    }

    /// Compute and remember the artifact fingerprint (slow: hashes the file).
    pub fn with_sha(mut self, path: &Path) -> Result<DetModel> {
        let a = Artifact::open(path)?;
        self.artifact_sha = a.sha256_hex();
        Ok(self)
    }

    pub fn weight_bytes(&self) -> usize {
        let mut b = self.embed_q.len() + self.head.bytes();
        for l in &self.layers {
            b += l.qkv.bytes() + l.o.bytes();
            b += match &l.ffn {
                Ffn::Dense { gate, up, down, .. } => gate.bytes() + up.bytes() + down.bytes(),
                Ffn::Moe { routed, shared, .. } => {
                    routed.bytes() + shared.as_ref().map_or(0, |s| s.bytes())
                }
            };
        }
        b
    }

    // -- helpers ----------------------------------------------------------

    /// Embedding lookup: pure indexing, no arithmetic. The table is quantized
    /// per row, and after a lookup a row *is* the token, so that is exactly
    /// per-token quantization.
    fn embed_row(&self, tok: u32) -> Row {
        let d = self.cfg.d_model;
        let t = tok as usize;
        let q = &self.embed_q[t * d..(t + 1) * d];
        let data: Vec<i64> = q.iter().map(|&v| v as i64 * self.embed_m[t]).collect();
        let mut h = data;
        let k = dyadic::residual_renorm(&mut h, self.embed_k[t] as i32);
        Row { h, k }
    }

    /// RMSNorm the residual, apply a per-channel smoothing multiplier, and
    /// quantize to int8. Returns the normalized i32 (pre-smoothing, for the
    /// router) alongside the quantized row.
    fn norm_quant(&self, row: &Row, sm: &Smooth, x8: &mut [i8]) -> (Vec<i32>, Dyad) {
        let d = row.h.len();
        let mut nrm = vec![0i32; d];
        ops::di_rmsnorm(&row.h, &mut nrm);
        let mut buf = Vec::with_capacity(d);
        let k = sm.apply(&nrm, NORM_FRAC_BITS, &mut buf);
        let s = dyadic::quant_i8_row(&buf, Dyad::pow2(k), x8);
        (nrm, s)
    }

    /// Q/K head pipeline: fold the per-column weight mantissas into the data
    /// (so the head is on ONE scale), QK-norm with its per-channel gamma, then
    /// rotary embedding. Returns the head vector on scale `(1, k)`.
    fn qk_head(&self, p: &[i32], cm: &[i64], gamma_m: &[i64], gamma_k: i32, pos: usize) -> (Vec<i64>, i32) {
        let folded: Vec<i64> = p.iter().zip(cm.iter()).map(|(&v, &c)| v as i64 * c).collect();
        let mut out = vec![0i64; p.len()];
        let k = ops::di_rmsnorm_gamma(&folded, gamma_m, gamma_k, &mut out);
        ops::apply_rope(&mut out, &self.rope_cos, &self.rope_sin, pos);
        (out, k)
    }

    // -- forward ----------------------------------------------------------

    /// Run `tokens` at `positions` (which must continue the cache), returning
    /// the logits of the last position, or of every position when `all_logits`.
    pub fn forward(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut KvCache,
        all_logits: bool,
    ) -> Vec<Logits> {
        let want: Vec<usize> = if all_logits {
            (0..tokens.len()).collect()
        } else {
            vec![tokens.len() - 1]
        };
        self.forward_want(tokens, positions, cache, &want)
    }

    /// As [`DetModel::forward`], but only computes the LM head for the rows in
    /// `want` (which must be sorted). The head is a 50k-wide GEMM, so skipping
    /// the rows nobody reads is most of the cost of scoring a continuation.
    pub fn forward_want(
        &self,
        tokens: &[u32],
        positions: &[usize],
        cache: &mut KvCache,
        want: &[usize],
    ) -> Vec<Logits> {
        let c = &self.cfg;
        let tn = tokens.len();
        assert_eq!(tn, positions.len());
        assert_eq!(positions[0], cache.len, "positions must continue the cache");
        let d = c.d_model;
        let hd = c.head_dim;
        let qd = c.q_dim();
        let kvd = c.kv_dim();

        let mut rows: Vec<Row> = tokens.iter().map(|&t| self.embed_row(t)).collect();

        for (li, layer) in self.layers.iter().enumerate() {
            // ---- attention input: norm -> smooth -> int8 ----
            let mut x8 = vec![0i8; tn * d];
            let mut xs: Vec<Dyad> = vec![Dyad::ONE; tn];
            x8.par_chunks_mut(d)
                .zip(xs.par_iter_mut())
                .zip(rows.par_iter())
                .for_each(|((xq, s), row)| {
                    let (_, sc) = self.norm_quant(row, &layer.attn_in, xq);
                    *s = sc;
                });

            let qkv_w = layer.qkv.w(0);
            let qkv_n = qd + 2 * kvd;
            let mut p = vec![0i32; tn * qkv_n];
            matmul_i8(qkv_w, &x8, &mut p, tn, d, qkv_n, self.kernel);

            // ---- per row: Q/K/V heads, then write K/V into the cache ----
            let ck = layer.qkv.ck(0);
            let cm = layer.qkv.cm(0);
            struct Qrow {
                q8: Vec<i8>,
                qs: Vec<Dyad>,
                k8: Vec<i8>,
                v8: Vec<i8>,
            }
            let qrows: Vec<Qrow> = (0..tn)
                .into_par_iter()
                .map(|t| {
                    let pos = positions[t];
                    let prow = &p[t * qkv_n..(t + 1) * qkv_n];
                    let row_scale = Dyad::new(xs[t].m, xs[t].k + ck);
                    let mut q8 = vec![0i8; qd];
                    let mut qs = vec![Dyad::ONE; c.n_heads];
                    for hq in 0..c.n_heads {
                        let kvh = hq / c.group();
                        let sl = hq * hd..(hq + 1) * hd;
                        let (mut v, mut k) = self.qk_head(
                            &prow[sl.clone()],
                            &cm[sl],
                            &layer.qn_m,
                            layer.qn_k,
                            pos,
                        );
                        // QK smoothing: Q is multiplied by the per-channel
                        // factor c, and K's static scale carries 1/c, so the
                        // pair cancels EXACTLY inside the dot product.
                        let qsm = &layer.qs_m[kvh * hd..(kvh + 1) * hd];
                        for (vi, &s) in v.iter_mut().zip(qsm.iter()) {
                            *vi *= s;
                        }
                        k += layer.qs_k;
                        qs[hq] = dyadic::quant_i8_row(&v, Dyad::pow2(k), &mut q8[hq * hd..(hq + 1) * hd]);
                    }
                    let mut k8 = vec![0i8; kvd];
                    for kvh in 0..c.n_kv_heads {
                        let sl = qd + kvh * hd..qd + (kvh + 1) * hd;
                        let (v, k) = self.qk_head(
                            &prow[sl.clone()],
                            &cm[sl],
                            &layer.kn_m,
                            layer.kn_k,
                            pos,
                        );
                        let src = Dyad::pow2(k);
                        for (i, &vi) in v.iter().enumerate() {
                            k8[kvh * hd + i] =
                                dyadic::requant_i8_static(vi, src, layer.kq[kvh * hd + i]);
                        }
                    }
                    let mut v8 = vec![0i8; kvd];
                    for kvh in 0..c.n_kv_heads {
                        for i in 0..hd {
                            let idx = qd + kvd + kvh * hd + i;
                            let folded = prow[idx] as i64 * cm[idx];
                            v8[kvh * hd + i] =
                                dyadic::requant_i8_static(folded, row_scale, layer.vq[kvh]);
                        }
                    }
                    Qrow { q8, qs, k8, v8 }
                })
                .collect();

            for qr in &qrows {
                cache.k[li].extend_from_slice(&qr.k8);
                cache.v[li].extend_from_slice(&qr.v8);
            }
            let kc = &cache.k[li];
            let vc = &cache.v[li];

            // ---- attention ----
            let mut a8 = vec![0i8; tn * qd];
            let mut as_scale: Vec<Dyad> = vec![Dyad::ONE; tn];
            a8.par_chunks_mut(qd)
                .zip(as_scale.par_iter_mut())
                .enumerate()
                .for_each(|(t, (arow, ascale))| {
                    let pos = positions[t];
                    let n = pos + 1; // causal: slots 0..=pos are visible
                    let qr = &qrows[t];
                    let mut acc = vec![0i64; qd];
                    let mut scores = vec![0i32; n];
                    let mut probs = vec![0i32; n];
                    let valid = vec![true; n]; // slot j <= pos by construction
                    for hq in 0..c.n_heads {
                        let kvh = hq / c.group();
                        let qh = &qr.q8[hq * hd..(hq + 1) * hd];
                        for (j, sc) in scores.iter_mut().enumerate() {
                            let base = j * kvd + kvh * hd;
                            *sc = crate::gemm::dot_i8(qh, &kc[base..base + hd], self.kernel);
                        }
                        let sm = layer.ks[kvh];
                        let sscale = dyadic::norm_scale(
                            Dyad::new(qr.qs[hq].m * sm.m, qr.qs[hq].k + sm.k),
                            16,
                        );
                        ops::di_softmax(&scores, sscale, &valid, &mut probs);
                        let oh = &mut acc[hq * hd..(hq + 1) * hd];
                        for (j, &pv) in probs.iter().enumerate() {
                            if pv == 0 {
                                continue;
                            }
                            let base = j * kvd + kvh * hd;
                            let vrow = &vc[base..base + hd];
                            for (o, &vv) in oh.iter_mut().zip(vrow.iter()) {
                                *o += pv as i64 * vv as i64;
                            }
                        }
                    }
                    // merge heads onto one scale, smooth, quantize
                    for (a, &va) in acc.iter_mut().zip(layer.v_align.iter()) {
                        *a *= va;
                    }
                    let k0 = PROB_FRAC_BITS as i32 + layer.v_k;
                    let k1 = dyadic::residual_renorm(&mut acc, k0);
                    for (a, &s) in acc.iter_mut().zip(layer.o_in.m.iter()) {
                        *a *= s;
                    }
                    *ascale = dyadic::quant_i8_row(&acc, Dyad::pow2(k1 + layer.o_in.k), arow);
                });

            let mut po = vec![0i32; tn * d];
            matmul_i8(layer.o.w(0), &a8, &mut po, tn, qd, d, self.kernel);
            let ock = layer.o.ck(0);
            let ocm = layer.o.cm(0);
            rows.par_iter_mut().enumerate().for_each(|(t, row)| {
                let mut delta = vec![0i32; d];
                let s = dyadic::requant_i32_row(
                    &po[t * d..(t + 1) * d],
                    as_scale[t],
                    ocm,
                    ock,
                    DELTA_BITS,
                    &mut delta,
                );
                let g = dyadic::to_grid(&delta.iter().map(|&v| v as i64).collect::<Vec<_>>(), s);
                row.k = dyadic::residual_add(&mut row.h, row.k, &g.data, g.k);
            });

            // ---- feed-forward ----
            self.ffn_chunk(layer, &mut rows, tn);
        }

        cache.len = positions[positions.len() - 1] + 1;

        // ---- final norm + LM head ----
        let mut x8 = vec![0i8; want.len() * d];
        let mut scales = vec![Dyad::ONE; want.len()];
        for (i, &t) in want.iter().enumerate() {
            let mut nrm = vec![0i32; d];
            ops::di_rmsnorm(&rows[t].h, &mut nrm);
            let n64: Vec<i64> = nrm.iter().map(|&v| v as i64).collect();
            scales[i] = dyadic::quant_i8_row(
                &n64,
                Dyad::pow2(NORM_FRAC_BITS),
                &mut x8[i * d..(i + 1) * d],
            );
        }
        let mut out = Vec::with_capacity(want.len());
        let mut logits = vec![0i32; want.len() * c.vocab];
        matmul_i8(self.head.w(0), &x8, &mut logits, want.len(), d, c.vocab, self.kernel);
        for i in 0..want.len() {
            out.push(Logits {
                data: logits[i * c.vocab..(i + 1) * c.vocab].to_vec(),
                row: Dyad::new(scales[i].m, scales[i].k + self.head.ck(0)),
            });
        }
        out
    }

    /// Feed-forward for a chunk of rows: dense SwiGLU or sparse MoE.
    fn ffn_chunk(&self, layer: &Layer, rows: &mut [Row], tn: usize) {
        let c = &self.cfg;
        let d = c.d_model;
        match &layer.ffn {
            Ffn::Dense { gate, up, down, ds } => {
                let f = gate.out;
                let mut x8 = vec![0i8; tn * d];
                let mut xs = vec![Dyad::ONE; tn];
                x8.par_chunks_mut(d)
                    .zip(xs.par_iter_mut())
                    .zip(rows.par_iter())
                    .for_each(|((xq, s), row)| {
                        let (_, sc) = self.norm_quant(row, &layer.ffn_in, xq);
                        *s = sc;
                    });
                let mut pg = vec![0i32; tn * f];
                let mut pu = vec![0i32; tn * f];
                matmul_i8(gate.w(0), &x8, &mut pg, tn, d, f, self.kernel);
                matmul_i8(up.w(0), &x8, &mut pu, tn, d, f, self.kernel);

                let mut y8 = vec![0i8; tn * f];
                let mut ys = vec![Dyad::ONE; tn];
                y8.par_chunks_mut(f)
                    .zip(ys.par_iter_mut())
                    .enumerate()
                    .for_each(|(t, (yq, s))| {
                        *s = self.swiglu_row(
                            &pg[t * f..(t + 1) * f],
                            &pu[t * f..(t + 1) * f],
                            xs[t],
                            gate,
                            up,
                            0,
                            &ds.m,
                            ds.k,
                            yq,
                        );
                    });
                let mut pd = vec![0i32; tn * d];
                matmul_i8(down.w(0), &y8, &mut pd, tn, f, d, self.kernel);
                let dck = down.ck(0);
                let dcm = down.cm(0);
                rows.par_iter_mut().enumerate().for_each(|(t, row)| {
                    let mut delta = vec![0i32; d];
                    let s = dyadic::requant_i32_row(
                        &pd[t * d..(t + 1) * d],
                        ys[t],
                        dcm,
                        dck,
                        DELTA_BITS,
                        &mut delta,
                    );
                    let g = dyadic::to_grid(
                        &delta.iter().map(|&v| v as i64).collect::<Vec<_>>(),
                        s,
                    );
                    row.k = dyadic::residual_add(&mut row.h, row.k, &g.data, g.k);
                });
            }
            Ffn::Moe { rw, rw_k, rb, routed, shared } => {
                let f = routed.gate.out;
                let mut x8 = vec![0i8; tn * d];
                let mut xs = vec![Dyad::ONE; tn];
                let mut routes: Vec<Route> = vec![Route::default(); tn];
                let rwts = RouterWeights {
                    w: rw,
                    w_k: *rw_k,
                    bias: rb,
                    n_experts: c.n_experts,
                    top_k: c.top_k,
                    norm_topk: c.norm_topk,
                    wscale: self.wscale,
                    sigmoid: c.gating_sigmoid,
                };
                x8.par_chunks_mut(d)
                    .zip(xs.par_iter_mut())
                    .zip(routes.par_iter_mut())
                    .zip(rows.par_iter())
                    .for_each(|(((xq, s), rt), row)| {
                        // route from the un-quantized normalized activation;
                        // the int8 copy is what the expert GEMMs consume.
                        let (nrm, sc) = self.norm_quant(row, &layer.ffn_in, xq);
                        *s = sc;
                        router::route(&nrm, NORM_FRAC_BITS, &rwts, rt);
                    });

                // Group rows by expert. Grouping is a memory-layout decision
                // only: each row's arithmetic is identical whether it is
                // computed alone or alongside others, so which rows share a
                // batch cannot change any result.
                let mut assign: Vec<Vec<(usize, usize)>> = vec![Vec::new(); c.n_experts];
                for (t, rt) in routes.iter().enumerate() {
                    for (rank, &e) in rt.experts.iter().enumerate() {
                        assign[e as usize].push((t, rank));
                    }
                }

                let mut parts: Vec<Vec<Grid>> = (0..tn).map(|_| Vec::new()).collect();
                let expert_out: Vec<Vec<(usize, Grid)>> = assign
                    .par_iter()
                    .enumerate()
                    .map(|(e, list)| {
                        if list.is_empty() {
                            return Vec::new();
                        }
                        self.run_expert(routed, e, list, &x8, &xs, &routes, d, f)
                    })
                    .collect();
                for chunk in expert_out {
                    for (t, g) in chunk {
                        parts[t].push(g);
                    }
                }

                if let Some(sh) = shared {
                    for e in 0..sh.n() {
                        let list: Vec<(usize, usize)> = (0..tn).map(|t| (t, usize::MAX)).collect();
                        for (t, g) in self.run_expert(sh, e, &list, &x8, &xs, &routes, d, f) {
                            parts[t].push(g);
                        }
                    }
                }

                rows.par_iter_mut().zip(parts.par_iter()).for_each(|(row, ps)| {
                    if ps.is_empty() {
                        return;
                    }
                    // one exact sum on a common grid, then one residual add:
                    // the order the experts finished in is invisible.
                    let g = dyadic::sum_on_common_grid(ps);
                    row.k = dyadic::residual_add(&mut row.h, row.k, &g.data, g.k);
                });
            }
        }
    }

    /// Run one expert over the rows assigned to it. `rank == usize::MAX` marks
    /// a shared expert (gate weight 1).
    #[allow(clippy::too_many_arguments)]
    fn run_expert(
        &self,
        set: &ExpertSet,
        e: usize,
        list: &[(usize, usize)],
        x8: &[i8],
        xs: &[Dyad],
        routes: &[Route],
        d: usize,
        f: usize,
    ) -> Vec<(usize, Grid)> {
        let m = list.len();
        let mut xe = vec![0i8; m * d];
        for (i, &(t, _)) in list.iter().enumerate() {
            xe[i * d..(i + 1) * d].copy_from_slice(&x8[t * d..(t + 1) * d]);
        }
        let mut pg = vec![0i32; m * f];
        let mut pu = vec![0i32; m * f];
        matmul_i8(set.gate.w(e), &xe, &mut pg, m, d, f, self.kernel);
        matmul_i8(set.up.w(e), &xe, &mut pu, m, d, f, self.kernel);

        let dsm = &set.ds_m[e * f..(e + 1) * f];
        let dsk = set.ds_k[e] as i32;
        let mut y8 = vec![0i8; m * f];
        let mut ys = vec![Dyad::ONE; m];
        for i in 0..m {
            let t = list[i].0;
            ys[i] = self.swiglu_row(
                &pg[i * f..(i + 1) * f],
                &pu[i * f..(i + 1) * f],
                xs[t],
                &set.gate,
                &set.up,
                e,
                dsm,
                dsk,
                &mut y8[i * f..(i + 1) * f],
            );
        }
        let mut pd = vec![0i32; m * d];
        matmul_i8(set.down.w(e), &y8, &mut pd, m, f, d, self.kernel);
        let dck = set.down.ck(e);
        let dcm = set.down.cm(e);

        let mut out = Vec::with_capacity(m);
        for (i, &(t, rank)) in list.iter().enumerate() {
            let mut delta = vec![0i32; d];
            let s = dyadic::requant_i32_row(
                &pd[i * d..(i + 1) * d],
                ys[i],
                dcm,
                dck,
                DELTA_BITS,
                &mut delta,
            );
            // gate weight (and the checkpoint's expert_weights_scale) fold into
            // the dyadic scale — no extra rounding of the data itself
            let s = if rank == usize::MAX {
                s
            } else {
                let w = routes[t].weights[rank];
                dyadic::norm_scale(
                    Dyad::new(s.m * w.max(1) * self.wscale.m, s.k + SCORE_FRAC as i32 + self.wscale.k),
                    16,
                )
            };
            let g = dyadic::to_grid(&delta.iter().map(|&v| v as i64).collect::<Vec<_>>(), s);
            out.push((t, g));
        }
        out
    }

    /// gate/up requant -> DI-SwiGLU -> down-input smoothing -> int8.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_row(
        &self,
        pg: &[i32],
        pu: &[i32],
        xs: Dyad,
        gate: &QMat,
        up: &QMat,
        g_idx: usize,
        ds_m: &[i64],
        ds_k: i32,
        y8: &mut [i8],
    ) -> Dyad {
        let f = pg.len();
        let mut gv = vec![0i32; f];
        let mut uv = vec![0i32; f];
        let gs = dyadic::requant_i32_row(pg, xs, gate.cm(g_idx), gate.ck(g_idx), GATE_BITS, &mut gv);
        let us = dyadic::requant_i32_row(pu, xs, up.cm(g_idx), up.ck(g_idx), GATE_BITS, &mut uv);
        let mut y = vec![0i64; f];
        let ys = ops::di_swiglu(&gv, gs, &uv, us, SWIGLU_SIG_FRAC, &mut y);
        for (v, &s) in y.iter_mut().zip(ds_m.iter()) {
            *v *= s;
        }
        dyadic::quant_i8_row(&y, Dyad::new(ys.m, ys.k + ds_k), y8)
    }

    // -- decoding ---------------------------------------------------------

    /// Integer argmax over the logits, ties broken by lowest token id.
    ///
    /// The per-row scale is positive and common to the row, so it cannot change
    /// the ordering; the per-vocab mantissas can, so they are applied.
    pub fn argmax(&self, l: &Logits) -> u32 {
        let mut best = 0usize;
        let mut best_v = i64::MIN;
        for (v, &x) in l.data.iter().enumerate() {
            let s = x as i64 * self.head_m[v];
            if s > best_v {
                best_v = s;
                best = v;
            }
        }
        best as u32
    }

    /// Logits as f32. ANALYSIS ONLY — perplexity, sampling experiments,
    /// comparisons with the float engine. Never feeds back into the model.
    pub fn logits_f32(&self, l: &Logits) -> Vec<f32> {
        let rs = l.row.as_f64();
        l.data
            .iter()
            .enumerate()
            .map(|(v, &x)| (x as f64 * rs * self.head_m[v] as f64) as f32)
            .collect()
    }

    /// Greedy generation. `chunk` controls how many prompt tokens are prefilled
    /// per forward call — a pure scheduling knob that must not change a bit of
    /// the output (see the prefill-chunking test).
    pub fn generate(
        &self,
        prompt: &[u32],
        max_new: usize,
        chunk: usize,
        cache: &mut KvCache,
    ) -> (Vec<u32>, Vec<Logits>) {
        assert!(!prompt.is_empty());
        let chunk = chunk.max(1);
        let mut last: Option<Logits> = None;
        let mut pos = cache.len;
        for part in prompt.chunks(chunk) {
            let positions: Vec<usize> = (pos..pos + part.len()).collect();
            let out = self.forward(part, &positions, cache, false);
            pos += part.len();
            last = out.into_iter().next_back();
        }
        let mut toks = Vec::with_capacity(max_new);
        let mut steps = Vec::with_capacity(max_new);
        let mut cur = last.expect("prompt produced no logits");
        for _ in 0..max_new {
            let t = self.argmax(&cur);
            toks.push(t);
            steps.push(cur);
            let out = self.forward(&[t], &[pos], cache, false);
            pos += 1;
            cur = out.into_iter().next_back().unwrap();
        }
        (toks, steps)
    }
}
