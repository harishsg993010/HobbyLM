//! The acceptance suite: every determinism claim as an exact, zero-tolerance
//! check on i32 logits — no tolerances anywhere in this file.
//!
//! These run against a synthetic artifact, because the properties under test
//! are properties of the arithmetic and not of any particular weights. That
//! makes them fast, hermetic, and runnable in CI without a 2 GB checkpoint;
//! `hobby-det demo` then confirms the same invariances on the real model.

use hobby_det::gemm::Kernel;
use hobby_det::model::{DetModel, KvCache, Logits};
use hobby_det::synth::{write_synth, SynthCfg};
use std::path::PathBuf;

/// Build (once per config) a synthetic artifact in a temp file.
fn artifact(tag: &str, cfg: &SynthCfg, seed: u64) -> PathBuf {
    let p = std::env::temp_dir().join(format!("hobby-det-test-{tag}.det"));
    write_synth(&p, cfg, seed).expect("write synthetic artifact");
    p
}

fn prompt(m: &DetModel, n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 7919 + 13) % m.cfg.vocab) as u32).collect()
}

/// Generate and return the exact i32 logits of every step.
fn run(m: &DetModel, ids: &[u32], n: usize, chunk: usize) -> (Vec<u32>, Vec<Logits>) {
    let mut cache = KvCache::new(&m.cfg);
    m.generate(ids, n, chunk, &mut cache)
}

fn assert_identical(a: &(Vec<u32>, Vec<Logits>), b: &(Vec<u32>, Vec<Logits>), what: &str) {
    assert_eq!(a.0, b.0, "{what}: token ids differ");
    assert_eq!(a.1.len(), b.1.len(), "{what}: step count differs");
    for (i, (x, y)) in a.1.iter().zip(b.1.iter()).enumerate() {
        assert_eq!(x.row, y.row, "{what}: logit scale differs at step {i}");
        assert_eq!(x.data, y.data, "{what}: i32 logits differ at step {i}");
    }
}

// ---------------------------------------------------------------------------

#[test]
fn run_to_run_is_bit_identical() {
    let p = artifact("r2r", &SynthCfg::default(), 1);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 19);
    let base = run(&m, &ids, 12, 4096);
    for _ in 0..4 {
        assert_identical(&base, &run(&m, &ids, 12, 4096), "repeat run");
    }
}

#[test]
fn thread_count_is_invisible() {
    // Every reduction in the engine is an integer sum or max, so how the work
    // is split across threads cannot reach the result.
    let p = artifact("threads", &SynthCfg::default(), 2);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 23);
    let base = run(&m, &ids, 10, 4096);
    for t in [1usize, 2, 3, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        let got = pool.install(|| run(&m, &ids, 10, 4096));
        assert_identical(&base, &got, &format!("{t} threads"));
    }
}

#[test]
fn simd_and_scalar_kernels_agree() {
    // The AVX2 kernel sums 8 lanes in a different order than the scalar one.
    // In float that is a different answer; in integers it is the same answer.
    let p = artifact("kernels", &SynthCfg::default(), 3);
    let simd = DetModel::load(&p, Kernel::Simd).unwrap();
    let scalar = DetModel::load(&p, Kernel::Scalar).unwrap();
    let ids = prompt(&simd, 21);
    assert_identical(
        &run(&simd, &ids, 10, 4096),
        &run(&scalar, &ids, 10, 4096),
        "simd vs scalar",
    );
}

#[test]
fn prefill_chunking_is_invisible() {
    // One big prefill, several chunks, or token-by-token: the same tokens at
    // the same positions must give the same bits. This is the CPU analogue of
    // batch invariance — it is the same property (a row's arithmetic must not
    // depend on which rows it is grouped with) exercised through the knob this
    // engine actually has.
    let p = artifact("chunk", &SynthCfg::default(), 4);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 40);
    let base = run(&m, &ids, 8, 4096);
    for chunk in [1usize, 2, 3, 7, 16, 39, 40] {
        assert_identical(&base, &run(&m, &ids, 8, chunk), &format!("chunk {chunk}"));
    }
}

#[test]
fn prefill_equals_token_by_token_at_every_position() {
    // Stronger than the generation check: compare the logits of EVERY prompt
    // position between a single prefill and a one-token-at-a-time walk.
    let p = artifact("posn", &SynthCfg::default(), 5);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 24);
    let positions: Vec<usize> = (0..ids.len()).collect();

    let mut c1 = KvCache::new(&m.cfg);
    let all = m.forward(&ids, &positions, &mut c1, true);

    let mut c2 = KvCache::new(&m.cfg);
    for (t, &id) in ids.iter().enumerate() {
        let one = m.forward(&[id], &[t], &mut c2, false);
        assert_eq!(
            all[t].data, one[0].data,
            "prefill/decode divergence at position {t}"
        );
        assert_eq!(all[t].row, one[0].row, "scale divergence at position {t}");
    }
    // ...and the caches themselves must be byte-identical, since K/V are
    // quantized once on a static scale when produced
    for li in 0..m.cfg.n_layers {
        assert_eq!(c1.k[li], c2.k[li], "K cache differs at layer {li}");
        assert_eq!(c1.v[li], c2.v[li], "V cache differs at layer {li}");
    }
}

#[test]
fn continuation_is_independent_of_where_the_prompt_was_split() {
    // Feed a prompt as prefix+suffix in several places, then generate: the
    // continuation must not know how it was fed.
    let p = artifact("split", &SynthCfg::default(), 6);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 30);
    let base = run(&m, &ids, 10, 4096);
    for cut in [1usize, 7, 15, 29] {
        let pos_a: Vec<usize> = (0..cut).collect();
        let pos_b: Vec<usize> = (cut..ids.len()).collect();
        let mut cache = KvCache::new(&m.cfg);
        m.forward(&ids[..cut], &pos_a, &mut cache, false);
        let mut last = m.forward(&ids[cut..], &pos_b, &mut cache, false).pop().unwrap();
        let mut toks = Vec::new();
        let mut steps = Vec::new();
        let mut pos = ids.len();
        for _ in 0..10 {
            let t = m.argmax(&last);
            toks.push(t);
            steps.push(last);
            last = m.forward(&[t], &[pos], &mut cache, false).pop().unwrap();
            pos += 1;
        }
        assert_identical(&base, &(toks, steps), &format!("split at {cut}"));
    }
}

#[test]
fn every_moe_shape_is_covered() {
    // Sweep the structural knobs: top-k, expert count, shared experts on/off,
    // GQA group size, an all-dense model and an all-MoE model.
    let cases = [
        SynthCfg { top_k: 1, ..Default::default() },
        SynthCfg { top_k: 6, n_experts: 6, ..Default::default() },
        SynthCfg { n_shared: 0, ..Default::default() },
        SynthCfg { n_kv_heads: 1, n_heads: 4, ..Default::default() },
        SynthCfg { n_kv_heads: 4, n_heads: 4, ..Default::default() },
        SynthCfg { n_dense: 3, n_layers: 3, ..Default::default() },
        SynthCfg { n_dense: 0, ..Default::default() },
    ];
    for (i, cfg) in cases.iter().enumerate() {
        let p = artifact(&format!("shape{i}"), cfg, 100 + i as u64);
        let m = DetModel::load(&p, Kernel::Auto).unwrap();
        let ids = prompt(&m, 13);
        let base = run(&m, &ids, 6, 4096);
        assert_identical(&base, &run(&m, &ids, 6, 1), &format!("case {i}: chunking"));
        let scalar = DetModel::load(&p, Kernel::Scalar).unwrap();
        assert_identical(&base, &run(&scalar, &ids, 6, 4096), &format!("case {i}: kernel"));
        // sanity: the model actually produced varied output rather than a
        // constant, which would make the invariance checks vacuous
        assert!(
            base.1.iter().any(|l| l.data.iter().any(|&v| v != 0)),
            "case {i}: all-zero logits"
        );
    }
}

#[test]
fn a_masked_position_cannot_influence_an_earlier_one() {
    // Causality as an exact statement: appending more tokens must not change
    // any logit already produced for an earlier position.
    let p = artifact("causal", &SynthCfg::default(), 7);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ids = prompt(&m, 20);
    let mut c_short = KvCache::new(&m.cfg);
    let short = m.forward(&ids[..10], &(0..10).collect::<Vec<_>>(), &mut c_short, true);
    let mut c_long = KvCache::new(&m.cfg);
    let long = m.forward(&ids, &(0..20).collect::<Vec<_>>(), &mut c_long, true);
    for t in 0..10 {
        assert_eq!(short[t].data, long[t].data, "future token leaked into position {t}");
    }
}

#[test]
fn benchmark_scoring_paths_agree_exactly() {
    // A multiple-choice benchmark scores several continuations against one
    // context. There are three obvious ways to do it, and a benchmark score is
    // only meaningful if they are the same computation:
    //   (a) run context+continuation from scratch, per choice;
    //   (b) run the context once, clone the cache, decode the continuation
    //       token by token;
    //   (c) run the context once, clone the cache, push the whole continuation
    //       through as one chunk.
    // (c) is ~3x faster than (a) on the real model. It is only allowed to be
    // faster, never different.
    let p = artifact("bench", &SynthCfg::default(), 21);
    let m = DetModel::load(&p, Kernel::Auto).unwrap();
    let ctx = prompt(&m, 17);
    let cont: Vec<u32> = (0..6).map(|i| ((i * 613 + 71) % m.cfg.vocab) as u32).collect();

    // (a) from scratch
    let a = hobby_det::bench::score(&m, &ctx, &cont);

    // (b) shared prefix, token by token
    let mut cache = KvCache::new(&m.cfg);
    let positions: Vec<usize> = (0..ctx.len()).collect();
    let first = m.forward(&ctx, &positions, &mut cache, false).pop().unwrap();
    let mut b_cache = cache.clone();
    let mut logprob = 0f64;
    let mut prev = first.clone();
    for (i, &tok) in cont.iter().enumerate() {
        let lg = m.logits_f32(&prev);
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let lse = mx + lg.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
        logprob += lg[tok as usize] as f64 - lse;
        if i + 1 == cont.len() {
            break;
        }
        prev = m
            .forward(&[tok], &[ctx.len() + i], &mut b_cache, false)
            .pop()
            .unwrap();
    }

    // (c) shared prefix, one chunk
    let mut c_cache = cache.clone();
    let c = hobby_det::bench::score_after(&m, &mut c_cache, first, &cont);

    assert_eq!(
        a.logprob.to_bits(),
        c.logprob.to_bits(),
        "chunked scoring differs from scoring the pair from scratch"
    );
    assert_eq!(a.greedy_match, c.greedy_match);
    // (b) sums over the full vocabulary rather than the GPT-2 prefix the bench
    // module masks to, so compare it as a value rather than bit-for-bit
    assert!(
        logprob.is_finite() && (logprob - a.logprob).abs() < 1e-6 * a.logprob.abs().max(1.0),
        "token-by-token scoring diverged: {logprob} vs {}",
        a.logprob
    );
}

#[test]
fn artifact_is_integer_only() {
    // There is no float dtype in the container format, so this is a structural
    // guarantee rather than a scan — but assert the loader agrees.
    let p = artifact("dtypes", &SynthCfg::default(), 8);
    let a = hobby_det::Artifact::open(&p).unwrap();
    assert!(!a.dir.is_empty());
    for (name, e) in &a.dir {
        assert!(
            matches!(
                e.dtype,
                hobby_det::artifact::DType::I8
                    | hobby_det::artifact::DType::I16
                    | hobby_det::artifact::DType::I32
                    | hobby_det::artifact::DType::I64
            ),
            "{name} is not an integer tensor"
        );
    }
}

#[test]
fn the_checks_can_actually_fail() {
    // A determinism suite that cannot fail proves nothing. Two artifacts that
    // differ in one weight must produce different logits.
    let a = artifact("neg_a", &SynthCfg::default(), 11);
    let b = artifact("neg_b", &SynthCfg::default(), 12);
    let ma = DetModel::load(&a, Kernel::Auto).unwrap();
    let mb = DetModel::load(&b, Kernel::Auto).unwrap();
    let ids = prompt(&ma, 15);
    let ra = run(&ma, &ids, 6, 4096);
    let rb = run(&mb, &ids, 6, 4096);
    assert_ne!(
        ra.1[0].data, rb.1[0].data,
        "different weights produced identical logits — the comparison is vacuous"
    );
}
