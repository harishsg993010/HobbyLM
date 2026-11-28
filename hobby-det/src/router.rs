//! Integer MoE routing — the part of this architecture that float inference
//! cannot make reproducible even in principle.
//!
//! Everywhere else, nondeterminism is *analog*: a different reduction order
//! shifts a logit in the last bits, and the damage is bounded by how close the
//! argmax was. Routing is *digital*. The router computes a score per expert,
//! sorts them, and keeps the top k. Two scores that differ by one ulp — which
//! is exactly what a different GEMM tiling, thread count or vendor library
//! produces — can land on either side of the cut. When they do, the token is
//! processed by a different feed-forward network entirely, and the output is
//! not slightly different, it is unrelated. A 36-expert, top-6 layer offers
//! that coin flip on every token of every MoE layer.
//!
//! The float engine's own routing code shows the shape of the problem: it does
//! `sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap())`, so equal scores
//! are ordered by whatever the sort implementation happens to do, and
//! `partial_cmp` on NaN would panic outright.
//!
//! Here the score is an exact integer, so "equal" is a fact rather than an
//! accident, and the tie-break is a stated rule (lowest expert id wins). The
//! same weights and the same token select the same experts on every machine.

use crate::dyadic::Dyad;
use crate::gemm::matvec_i32xi16;
use crate::intmath::*;
use crate::ops::di_sigmoid;

/// Fractional bits of the router score grid: scores and the aux-free expert
/// bias both live on `2^-SCORE_FRAC`.
///
/// This is deliberately generous. Selection compares experts against each
/// other, and a coarse grid manufactures ties that did not exist in the float
/// model — which the tie-break would then resolve toward low expert ids,
/// biasing routing in a way that is perfectly deterministic and perfectly
/// wrong. At 24 bits the grid resolves to 6e-8, far below the sigmoid's own
/// accuracy, so ties mean the scores really were equal.
pub const SCORE_FRAC: u32 = 24;
pub const SCORE_ONE: i64 = 1 << SCORE_FRAC;

/// Cap on the router logits' fixed-point exponent, so `score << SCORE_FRAC`
/// stays inside i64 regardless of how the weight/activation scales came out.
const LOGIT_MAX_K: i32 = 30;

/// One token's routing decision.
#[derive(Clone, Debug, Default)]
pub struct Route {
    /// Selected expert ids, in selection order (rank 0 = highest score).
    pub experts: Vec<u32>,
    /// Gate weight per selected expert, on the `2^-SCORE_FRAC` grid.
    pub weights: Vec<i64>,
}

/// Everything the router needs that comes from the artifact.
pub struct RouterWeights<'a> {
    /// (n_experts, d_model) i16 router matrix, scale `2^-w_k`.
    pub w: &'a [i16],
    pub w_k: i32,
    /// Aux-free per-expert selection bias, already on the score grid.
    pub bias: &'a [i64],
    pub n_experts: usize,
    pub top_k: usize,
    /// DeepSeek-style renormalization of the kept gate weights.
    pub norm_topk: bool,
    /// `expert_weights_scale` from the checkpoint, as a dyadic factor.
    pub wscale: Dyad,
    /// Sigmoid gating (HobbyLM's default) vs softmax gating.
    pub sigmoid: bool,
}

/// Route one token.
///
/// `x` is the *un-quantized* normalized activation (i32 on scale
/// `2^-x_k`) rather than the int8 version the expert GEMMs consume. Routing is
/// a discrete decision, so it is worth the extra precision: the router matmul
/// is `n_experts x d_model`, which is nothing next to the expert FFNs it
/// selects.
pub fn route(x: &[i32], x_k: i32, rw: &RouterWeights, out: &mut Route) {
    debug_assert_eq!(rw.w.len(), rw.n_experts * x.len());
    let n = rw.n_experts;
    let k = rw.top_k.min(n);

    let mut logits = vec![0i64; n];
    matvec_i32xi16(rw.w, x, &mut logits);
    let lk = crate::ops::rescale_row(&mut logits, x_k + rw.w_k, LOGIT_MAX_K);
    let logit_scale = Dyad::pow2(lk);

    // ---- scores ----
    let mut scores = vec![0i64; n];
    if rw.sigmoid {
        di_sigmoid(&logits, logit_scale, SCORE_FRAC, &mut scores);
    } else {
        softmax_scores(&logits, logit_scale, &mut scores);
    }

    // ---- selection: top-k of (score + aux-free bias), lowest id wins ties ----
    // A k-pass max scan rather than a sort: with an explicit tie-break there is
    // no comparator subtlety left to get wrong, and k is single digits.
    out.experts.clear();
    out.weights.clear();
    let mut taken = vec![false; n];
    for _ in 0..k {
        let mut best = usize::MAX;
        let mut best_v = i64::MIN;
        for e in 0..n {
            if taken[e] {
                continue;
            }
            let v = scores[e] + rw.bias[e];
            if v > best_v {
                best_v = v;
                best = e;
            }
            // `>` and not `>=`: on an exact tie the lower id keeps the slot.
        }
        taken[best] = true;
        out.experts.push(best as u32);
        // gate weights come from the RAW scores, not the biased selection
        // scores — the aux-free bias steers routing without touching the
        // gradient path, and inference must reproduce that split exactly.
        out.weights.push(scores[best]);
    }

    if rw.norm_topk {
        let sum: i64 = out.weights.iter().sum::<i64>().max(1);
        for w in out.weights.iter_mut() {
            *w = round_half_away(lshift(*w, SCORE_FRAC), sum);
        }
    }
}

/// Softmax gating over the router logits, onto the score grid.
fn softmax_scores(logits: &[i64], s: Dyad, out: &mut [i64]) {
    let mx = logits.iter().copied().max().unwrap_or(0);
    let xd: Vec<i64> = logits.iter().map(|&v| v - mx).collect();
    let mut e = vec![0i64; logits.len()];
    crate::ops::di_exp(&xd, s, &mut e);
    let denom: i64 = e.iter().sum::<i64>().max(1);
    for (o, &ev) in out.iter_mut().zip(e.iter()) {
        *o = round_half_away(lshift(ev, SCORE_FRAC), denom);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_the_highest_scores() {
        let (n, d) = (8usize, 32usize);
        // expert e gets weight row e+1 on channel 0 -> logits are ordered
        let mut w = vec![0i16; n * d];
        for e in 0..n {
            w[e * d] = (e as i16 + 1) * 3000;
        }
        let mut x = vec![0i32; d];
        x[0] = 1 << 20;
        let bias = vec![0i64; n];
        let rw = RouterWeights {
            w: &w,
            w_k: 14,
            bias: &bias,
            n_experts: n,
            top_k: 3,
            norm_topk: false,
            wscale: Dyad::ONE,
            sigmoid: true,
        };
        let mut r = Route::default();
        route(&x, 20, &rw, &mut r);
        assert_eq!(r.experts, vec![7, 6, 5]);
        // sigmoid of a large positive logit saturates toward 1.0
        assert!(r.weights[0] >= r.weights[1] && r.weights[1] >= r.weights[2]);
        assert!(r.weights[0] <= SCORE_ONE);
    }

    #[test]
    fn exact_ties_go_to_the_lowest_expert_id() {
        let (n, d) = (6usize, 16usize);
        // every expert has the identical row -> every score is bit-identical
        let mut w = vec![0i16; n * d];
        for e in 0..n {
            w[e * d + 1] = 512;
        }
        let x = {
            let mut v = vec![0i32; d];
            v[1] = 1 << 18;
            v
        };
        let bias = vec![0i64; n];
        let rw = RouterWeights {
            w: &w,
            w_k: 14,
            bias: &bias,
            n_experts: n,
            top_k: 3,
            norm_topk: false,
            wscale: Dyad::ONE,
            sigmoid: true,
        };
        let mut r = Route::default();
        route(&x, 20, &rw, &mut r);
        assert_eq!(r.experts, vec![0, 1, 2], "tie-break must be lowest id");
    }

    #[test]
    fn aux_free_bias_steers_selection_but_not_gate_weights() {
        let (n, d) = (4usize, 8usize);
        let mut w = vec![0i16; n * d];
        for e in 0..n {
            w[e * d] = (e as i16 + 1) * 200; // expert 3 has the top score
        }
        let mut x = vec![0i32; d];
        x[0] = 1 << 14;
        let mut bias = vec![0i64; n];
        bias[0] = SCORE_ONE; // push the weakest expert to the front
        let rw = RouterWeights {
            w: &w,
            w_k: 14,
            bias: &bias,
            n_experts: n,
            top_k: 2,
            norm_topk: false,
            wscale: Dyad::ONE,
            sigmoid: true,
        };
        let mut r = Route::default();
        route(&x, 20, &rw, &mut r);
        assert_eq!(r.experts[0], 0, "bias must win the selection");
        // ...but the gate weight is the raw score, so it stays the SMALLEST
        assert!(
            r.weights[0] < r.weights[1],
            "bias leaked into the gate weight: {:?}",
            r.weights
        );
    }

    #[test]
    fn norm_topk_renormalizes_onto_the_score_grid() {
        let (n, d) = (5usize, 8usize);
        let mut w = vec![0i16; n * d];
        for e in 0..n {
            w[e * d] = (e as i16 + 1) * 50;
        }
        let mut x = vec![0i32; d];
        x[0] = 1 << 13;
        let bias = vec![0i64; n];
        let rw = RouterWeights {
            w: &w,
            w_k: 14,
            bias: &bias,
            n_experts: n,
            top_k: 3,
            norm_topk: true,
            wscale: Dyad::ONE,
            sigmoid: true,
        };
        let mut r = Route::default();
        route(&x, 20, &rw, &mut r);
        let total: i64 = r.weights.iter().sum();
        assert!(
            (total - SCORE_ONE).abs() <= r.weights.len() as i64,
            "renormalized gates must sum to 1.0: {total}"
        );
    }

    #[test]
    fn routing_is_a_pure_function_of_the_token() {
        let (n, d) = (36usize, 128usize);
        let mut w = vec![0i16; n * d];
        for i in 0..n * d {
            w[i] = ((i * 7919) % 2001) as i16 - 1000;
        }
        let x: Vec<i32> = (0..d).map(|i| ((i * 104_729) % 65_537) as i32 - 32_768).collect();
        let bias: Vec<i64> = (0..n).map(|e| ((e * 37) % 41) as i64 - 20).collect();
        let rw = RouterWeights {
            w: &w,
            w_k: 15,
            bias: &bias,
            n_experts: n,
            top_k: 6,
            norm_topk: false,
            wscale: Dyad::ONE,
            sigmoid: true,
        };
        let mut a = Route::default();
        let mut b = Route::default();
        route(&x, 20, &rw, &mut a);
        route(&x, 20, &rw, &mut b);
        assert_eq!(a.experts, b.experts);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.experts.len(), 6);
    }

    #[test]
    fn softmax_gating_sums_to_one() {
        let (n, d) = (8usize, 16usize);
        let mut w = vec![0i16; n * d];
        for i in 0..n * d {
            w[i] = ((i * 31) % 601) as i16 - 300;
        }
        let x: Vec<i32> = (0..d).map(|i| ((i * 977) % 2003) as i32 - 1000).collect();
        let bias = vec![0i64; n];
        let rw = RouterWeights {
            w: &w,
            w_k: 14,
            bias: &bias,
            n_experts: n,
            top_k: n,
            norm_topk: false,
            wscale: Dyad::ONE,
            sigmoid: false,
        };
        let mut r = Route::default();
        route(&x, 20, &rw, &mut r);
        let total: i64 = r.weights.iter().sum();
        assert!((total - SCORE_ONE).abs() <= n as i64, "softmax gates sum {total}");
    }
}
