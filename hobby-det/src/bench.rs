//! Standard benchmark scoring (HellaSwag, LAMBADA, segmented perplexity).
//!
//! Why this lives in the engine: a benchmark score is a *discrete aggregate* of
//! many decisions, and that is exactly the kind of number that quietly moves
//! when nothing about the model changed. Here it cannot. The model emits exact
//! i32 logits, and the metric on top is a pure function of those integers
//! evaluated in a fixed order — so a score is reproducible in the same sense a
//! hash is, and `--decisions` prints a fingerprint of the per-item choices so
//! two runs can be compared item by item rather than only in aggregate.
//!
//! The float arithmetic here (log-sum-exp, length normalization) is metric
//! computation, not model computation. It reads the integer logits and never
//! feeds anything back.

use crate::model::{DetModel, KvCache};
use crate::sha256::HashChain;
use anyhow::{bail, Result};

/// Real GPT-2 vocabulary; ids at or above this are padding and never scored.
const GPT2_VALID: usize = 50257;

/// Un-escape the `\\`, `\n`, `\t` encoding used by the prepared TSV files.
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// log(sum(exp(x))) over the real vocabulary, in a fixed order.
fn logsumexp(logits: &[f32]) -> f64 {
    let v = &logits[..GPT2_VALID.min(logits.len())];
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut s = 0f64;
    for &x in v {
        s += (x as f64 - mx).exp();
    }
    mx + s.ln()
}

/// Total log P(continuation | context), plus whether greedy decoding would have
/// produced the continuation exactly (lm-eval's `acc` for LAMBADA).
pub struct Score {
    pub logprob: f64,
    pub greedy_match: bool,
    pub n_tokens: usize,
}

/// Score one (context, continuation) pair with a single forward pass.
pub fn score(m: &DetModel, ctx: &[u32], cont: &[u32]) -> Score {
    assert!(!ctx.is_empty() && !cont.is_empty());
    let mut cache = KvCache::new(&m.cfg);
    // the context's last row predicts the first continuation token
    let positions: Vec<usize> = (0..ctx.len()).collect();
    let first = m.forward(ctx, &positions, &mut cache, false).pop().unwrap();
    score_after(m, &mut cache, first, cont)
}

/// Score a continuation against a context already in `cache`, given the logits
/// the context's last row produced.
///
/// Multiple-choice benchmarks score several endings against one context, so the
/// prefix is computed once and the cache cloned per ending. The cloned cache is
/// byte-identical to a replayed one — K/V are quantized on a static scale when
/// written and never touched again — so this is a pure speedup and not a
/// different computation.
pub fn score_after(m: &DetModel, cache: &mut KvCache, first: crate::model::Logits, cont: &[u32]) -> Score {
    let base = cache.len;
    // The whole continuation is known up front, so it goes through as ONE chunk
    // rather than as N decode steps — same arithmetic, one pass over the weights
    // instead of N. (That this is free is exactly the prefill/decode invariance
    // the engine is built on; the decisions hash is unchanged either way.)
    let mut all = vec![first];
    if cont.len() > 1 {
        let positions: Vec<usize> = (base..base + cont.len() - 1).collect();
        let want: Vec<usize> = (0..cont.len() - 1).collect();
        all.extend(m.forward_want(&cont[..cont.len() - 1], &positions, cache, &want));
    }

    let mut logprob = 0f64;
    let mut greedy_match = true;
    for (i, &tok) in cont.iter().enumerate() {
        let lg = m.logits_f32(&all[i]);
        logprob += lg[tok as usize] as f64 - logsumexp(&lg);
        if m.argmax(&all[i]) != tok {
            greedy_match = false;
        }
    }
    Score {
        logprob,
        greedy_match,
        n_tokens: cont.len(),
    }
}

/// Given each choice's (total logprob, character length), return the pick under
/// `acc` and under `acc_norm`. Shared by the integer and float paths so the
/// metric cannot drift between them.
fn pick(scored: &[(f64, usize)]) -> (usize, usize) {
    let mut best = (f64::NEG_INFINITY, 0usize);
    let mut best_norm = (f64::NEG_INFINITY, 0usize);
    for (c, &(lp, chars)) in scored.iter().enumerate() {
        if lp > best.0 {
            best = (lp, c);
        }
        let n = lp / chars.max(1) as f64;
        if n > best_norm.0 {
            best_norm = (n, c);
        }
    }
    (best.1, best_norm.1)
}

pub struct BenchResult {
    pub n: usize,
    pub acc: f64,
    pub acc_norm: f64,
    /// sha256 chain over every per-item decision — two runs that agree here
    /// agreed on every individual item, not merely on the total.
    pub decisions: String,
    pub extra: String,
}

/// HellaSwag: 4-way multiple choice, scored by total continuation log-likelihood
/// (`acc`) and by log-likelihood per character of the ending (`acc_norm`), which
/// is the headline metric in the literature.
///
/// Input format (one item per line, tab separated, `\n`/`\t`/`\\` escaped):
/// `label \t query \t ending0 \t ending1 \t ending2 \t ending3`
pub fn hellaswag(m: &DetModel, tok: &hobby_rs::Tokenizer, data: &str, limit: usize) -> Result<BenchResult> {
    let mut chain = HashChain::new("hobby-det-hellaswag-v1");
    let (mut hits, mut hits_norm, mut n) = (0usize, 0usize, 0usize);
    for line in data.lines().take(limit) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 6 {
            bail!("hellaswag: expected 6 tab-separated fields, got {}", f.len());
        }
        let gold: usize = f[0].parse()?;
        let ctx = tok.encode(&unescape(f[1]));
        if ctx.is_empty() {
            continue;
        }
        // run the shared context once, then branch per ending
        let mut base_cache = KvCache::new(&m.cfg);
        let positions: Vec<usize> = (0..ctx.len()).collect();
        let ctx_logits = m
            .forward(&ctx, &positions, &mut base_cache, false)
            .pop()
            .expect("context logits");

        let mut scored: Vec<(f64, usize)> = Vec::with_capacity(4);
        for raw in &f[2..6] {
            let ending = unescape(raw);
            // continuations are scored with the leading space attached, as the
            // harness does — tokenization of " word" differs from "word"
            let cont = tok.encode(&format!(" {ending}"));
            if cont.is_empty() {
                scored.push((f64::NEG_INFINITY, 1));
                continue;
            }
            let mut c_cache = base_cache.clone();
            let s = score_after(m, &mut c_cache, ctx_logits.clone(), &cont);
            scored.push((s.logprob, ending.len() + 1));
        }
        let (b, bn) = pick(&scored);
        chain.update(&[b as u8, bn as u8, gold as u8]);
        hits += (b == gold) as usize;
        hits_norm += (bn == gold) as usize;
        n += 1;
    }
    if n == 0 {
        bail!("no hellaswag items scored");
    }
    Ok(BenchResult {
        n,
        acc: hits as f64 / n as f64,
        acc_norm: hits_norm as f64 / n as f64,
        decisions: chain.hex12(),
        extra: String::new(),
    })
}

/// LAMBADA (OpenAI variant): predict the final word of a passage.
/// `acc` is exact greedy match of every token of that word; `ppl` is the
/// perplexity of the target tokens.
///
/// Input format: `context \t final_word`, same escaping.
pub fn lambada(m: &DetModel, tok: &hobby_rs::Tokenizer, data: &str, limit: usize) -> Result<BenchResult> {
    let mut chain = HashChain::new("hobby-det-lambada-v1");
    let (mut hits, mut n) = (0usize, 0usize);
    let mut nll = 0f64;
    let mut ntok = 0usize;
    for line in data.lines().take(limit) {
        let (c, w) = match line.split_once('\t') {
            Some(v) => v,
            None => continue,
        };
        let ctx = tok.encode(&unescape(c));
        let cont = tok.encode(&format!(" {}", unescape(w)));
        if ctx.is_empty() || cont.is_empty() {
            continue;
        }
        let s = score(m, &ctx, &cont);
        chain.update(&[s.greedy_match as u8]);
        chain.update(&s.logprob.to_bits().to_le_bytes());
        hits += s.greedy_match as usize;
        nll -= s.logprob;
        ntok += s.n_tokens;
        n += 1;
    }
    if n == 0 {
        bail!("no lambada items scored");
    }
    Ok(BenchResult {
        n,
        acc: hits as f64 / n as f64,
        acc_norm: hits as f64 / n as f64,
        decisions: chain.hex12(),
        extra: format!("target ppl {:.4}", (nll / ntok as f64).exp()),
    })
}

/// Perplexity over non-overlapping segments — the standard protocol used by the
/// quantization literature. Returns (ppl, nll, tokens scored, logits hash).
pub fn perplexity(m: &DetModel, ids: &[u32], seqlen: usize, segments: usize) -> (f64, f64, usize, String) {
    let mut chain = HashChain::new("hobby-det-ppl-v1");
    let mut nll = 0f64;
    let mut count = 0usize;
    for seg in ids.chunks(seqlen).take(segments) {
        if seg.len() < 2 {
            continue;
        }
        let positions: Vec<usize> = (0..seg.len()).collect();
        let mut cache = KvCache::new(&m.cfg);
        let logits = m.forward(seg, &positions, &mut cache, true);
        for t in 0..seg.len() - 1 {
            let bytes: Vec<u8> = logits[t].data.iter().flat_map(|v| v.to_le_bytes()).collect();
            chain.update(&bytes);
            let lg = m.logits_f32(&logits[t]);
            nll += logsumexp(&lg) - lg[seg[t + 1] as usize] as f64;
            count += 1;
        }
    }
    let mean = nll / count.max(1) as f64;
    (mean.exp(), mean, count, chain.hex12())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescape_roundtrip() {
        assert_eq!(unescape(r"a\nb\tc\\d"), "a\nb\tc\\d");
        assert_eq!(unescape("plain"), "plain");
        assert_eq!(unescape(r"trailing\"), "trailing\\");
    }

    #[test]
    fn logsumexp_is_stable_and_ignores_padding_vocab() {
        let mut v = vec![0f32; 50304];
        v[10] = 100.0;
        v[50300] = 1e9; // padding column must not be counted
        let l = logsumexp(&v);
        assert!((l - 100.0).abs() < 1e-3, "got {l}");
    }
}
