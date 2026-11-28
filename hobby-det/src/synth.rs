//! A synthetic integer artifact, built from a deterministic PRNG.
//!
//! The determinism properties this crate exists to guarantee are properties of
//! the *arithmetic*, not of any particular weights — so they can be tested
//! exhaustively on a tiny random model in milliseconds, with no 2 GB checkpoint
//! and no calibration run. `hobby-det verify` and the integration tests both
//! use this; a real artifact then only has to confirm what the small one
//! already proved.

use crate::artifact::Writer;
use crate::ops::build_rope_tables;
use crate::router::SCORE_FRAC;
use anyhow::Result;
use std::path::Path;

/// Shape of a synthetic model. Small by default, but every structural feature
/// of HobbyLM is present: GQA, QK-norm, a leading dense layer, routed experts
/// with an aux-free bias, and a shared expert.
#[derive(Clone, Debug)]
pub struct SynthCfg {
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
}

impl Default for SynthCfg {
    fn default() -> Self {
        SynthCfg {
            d_model: 64,
            n_layers: 3,
            n_dense: 1,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            dense_ffn: 96,
            expert_ffn: 64,
            n_experts: 6,
            top_k: 2,
            n_shared: 1,
            vocab: 256,
            max_pos: 512,
        }
    }
}

/// xorshift64* — a PRNG pinned here so synthetic artifacts are byte-identical
/// on every machine (a random model is no use for determinism testing if it is
/// a different random model each time).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [-lim, lim].
    pub fn i(&mut self, lim: i64) -> i64 {
        (self.next_u64() >> 1) as i64 % (2 * lim + 1) - lim
    }
    /// Uniform in [lo, hi].
    pub fn r(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next_u64() >> 1) as i64 % (hi - lo + 1)
    }
}

fn i8s(rng: &mut Rng, n: usize) -> Vec<i8> {
    (0..n).map(|_| rng.i(127) as i8).collect()
}

/// Mantissas in the normalized band, so the synthetic model exercises the same
/// scale bookkeeping a prepared one does.
fn mant(rng: &mut Rng, n: usize) -> Vec<i64> {
    (0..n).map(|_| rng.r(1 << 15, (1 << 16) - 1)).collect()
}

fn add_mat(w: &mut Writer, rng: &mut Rng, name: &str, groups: usize, out: usize, in_: usize, k: i64) {
    let dims = if groups == 1 {
        vec![out as u64, in_ as u64]
    } else {
        vec![groups as u64, out as u64, in_ as u64]
    };
    w.add_i8(&format!("{name}.q"), dims, i8s(rng, groups * out * in_));
    w.add_i64(&format!("{name}.m"), vec![(groups * out) as u64], mant(rng, groups * out));
    w.add_i64(&format!("{name}.k"), vec![groups as u64], vec![k; groups]);
}

fn add_smooth(w: &mut Writer, rng: &mut Rng, name: &str, n: usize) {
    // multipliers near 1.0 on a 2^-13 grid
    let m: Vec<i64> = (0..n).map(|_| rng.r(1 << 12, 1 << 14)).collect();
    w.add_i64(&format!("{name}.m"), vec![n as u64], m);
    w.add_i64(&format!("{name}.k"), vec![1], vec![13]);
}

/// Write a synthetic artifact to `path`.
pub fn write_synth(path: &Path, cfg: &SynthCfg, seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let d = cfg.d_model;
    let hd = cfg.head_dim;
    let qd = cfg.n_heads * hd;
    let kvd = cfg.n_kv_heads * hd;
    let f = cfg.expert_ffn;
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
    w.meta("vocab", cfg.vocab as i64);
    w.meta("max_pos", cfg.max_pos as i64);
    w.meta("gating_sigmoid", 1);
    w.meta("norm_topk", 0);
    w.meta("wscale_m", 1 << 15);
    w.meta("wscale_k", 15);

    w.add_i8("embed.q", vec![cfg.vocab as u64, d as u64], i8s(&mut rng, cfg.vocab * d));
    w.add_i64("embed.m", vec![cfg.vocab as u64], mant(&mut rng, cfg.vocab));
    w.add_i64(
        "embed.k",
        vec![cfg.vocab as u64],
        (0..cfg.vocab).map(|_| rng.r(20, 24)).collect(),
    );
    add_mat(&mut w, &mut rng, "head", 1, cfg.vocab, d, 22);

    let (cos, sin) = build_rope_tables(hd, cfg.max_pos, 10000.0);
    w.add_i16("rope.cos", vec![cos.len() as u64], cos);
    w.add_i16("rope.sin", vec![sin.len() as u64], sin);

    for li in 0..cfg.n_layers {
        let p = format!("b{li}");
        add_mat(&mut w, &mut rng, &format!("{p}.qkv"), 1, qd + 2 * kvd, d, 21);
        add_mat(&mut w, &mut rng, &format!("{p}.o"), 1, d, qd, 21);
        for nm in ["qn", "kn"] {
            let m: Vec<i64> = (0..hd).map(|_| rng.r(1 << 12, 1 << 14)).collect();
            w.add_i64(&format!("{p}.{nm}.m"), vec![hd as u64], m);
            w.add_i64(&format!("{p}.{nm}.k"), vec![1], vec![13]);
        }
        add_smooth(&mut w, &mut rng, &format!("{p}.as"), d);
        add_smooth(&mut w, &mut rng, &format!("{p}.os"), qd);
        add_smooth(&mut w, &mut rng, &format!("{p}.ms"), d);
        add_smooth(&mut w, &mut rng, &format!("{p}.qs"), kvd);
        w.add_i64(&format!("{p}.kq.m"), vec![kvd as u64], mant(&mut rng, kvd));
        w.add_i64(
            &format!("{p}.kq.k"),
            vec![kvd as u64],
            (0..kvd).map(|_| rng.r(38, 42)).collect(),
        );
        w.add_i64(&format!("{p}.ks.m"), vec![cfg.n_kv_heads as u64], mant(&mut rng, cfg.n_kv_heads));
        w.add_i64(
            &format!("{p}.ks.k"),
            vec![cfg.n_kv_heads as u64],
            (0..cfg.n_kv_heads).map(|_| rng.r(24, 26)).collect(),
        );
        w.add_i64(&format!("{p}.vq.m"), vec![cfg.n_kv_heads as u64], mant(&mut rng, cfg.n_kv_heads));
        w.add_i64(
            &format!("{p}.vq.k"),
            vec![cfg.n_kv_heads as u64],
            (0..cfg.n_kv_heads).map(|_| rng.r(20, 23)).collect(),
        );

        if li < cfg.n_dense {
            let df = cfg.dense_ffn;
            add_mat(&mut w, &mut rng, &format!("{p}.gate"), 1, df, d, 21);
            add_mat(&mut w, &mut rng, &format!("{p}.up"), 1, df, d, 21);
            add_mat(&mut w, &mut rng, &format!("{p}.down"), 1, d, df, 21);
            add_smooth(&mut w, &mut rng, &format!("{p}.ds"), df);
        } else {
            let rw: Vec<i16> = (0..cfg.n_experts * d).map(|_| rng.i(20000) as i16).collect();
            w.add_i16(&format!("{p}.rw"), vec![(cfg.n_experts * d) as u64], rw);
            w.add_i64(&format!("{p}.rw.k"), vec![1], vec![18]);
            // a small aux-free bias, on the score grid
            let rb: Vec<i64> = (0..cfg.n_experts)
                .map(|_| rng.i(1i64 << (SCORE_FRAC - 4)))
                .collect();
            w.add_i64(&format!("{p}.rb"), vec![cfg.n_experts as u64], rb);
            for (pref, n) in [("e", cfg.n_experts), ("s", cfg.n_shared)] {
                if n == 0 {
                    continue;
                }
                add_mat(&mut w, &mut rng, &format!("{p}.{pref}g"), n, f, d, 21);
                add_mat(&mut w, &mut rng, &format!("{p}.{pref}u"), n, f, d, 21);
                add_mat(&mut w, &mut rng, &format!("{p}.{pref}d"), n, d, f, 21);
                let dsm: Vec<i64> = (0..n * f).map(|_| rng.r(1 << 12, 1 << 14)).collect();
                w.add_i64(&format!("{p}.{pref}ds.m"), vec![(n * f) as u64], dsm);
                w.add_i64(&format!("{p}.{pref}ds.k"), vec![n as u64], vec![13; n]);
            }
        }
    }
    w.write(path)
}
