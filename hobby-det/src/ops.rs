//! The integer non-linear operators: exp, sigmoid, softmax, RMSNorm, SwiGLU
//! and rotary embeddings, all built from shifts and integer division.
//!
//! These are the ops that "int8 inference" stacks normally leave in float —
//! quantize the GEMM inputs, then dequantize and run softmax/norm/SiLU in fp32
//! before requantizing. That is enough for compression but useless for
//! determinism: every surviving float op hands the result back to
//! platform-dependent rounding. Here they are integer end to end, following
//! I-LLM (arXiv:2405.17849) Algorithms 1-4, with two deliberate changes noted
//! at [`di_sigmoid`] and [`di_rmsnorm`].
//!
//! Every operator works on ONE row (one token) and reads nothing outside it.

use crate::dyadic::Dyad;
use crate::intmath::*;

/// Fractional bits of the RMSNorm output: the norm returns `x/rms(x)` on the
/// fixed scale `(m = 1, k = 20)`. |y| <= sqrt(n) * 2^20 <= 2^25 for n <= 4096.
pub const NORM_FRAC_BITS: i32 = 20;
/// Rows are pre-shifted so `max|x'|` has its MSB here: then `sum(x'^2)` is at
/// most `n * 2^52`, which stays inside i64 for any n <= 2^10.
const NORM_TARGET_HI: i32 = 25;

/// Fractional bits of the RoPE tables (int16 cos/sin in [-2^14, 2^14]).
pub const ROPE_FRAC_BITS: u32 = 14;

/// Attention probabilities are 15-bit: p in [0, 2^14] with scale (1, 14).
/// I-LLM's Algorithm 2 uses 8-bit probabilities; at 8 bits the probability
/// grid itself becomes the dominant error once the scores are accurate, so we
/// spend the extra byte. Nothing about determinism depends on the width.
pub const PROB_FRAC_BITS: u32 = 14;
pub const PROB_ONE: i64 = 1 << PROB_FRAC_BITS;

/// DI-Exp (I-LLM Algorithm 1): `e^(x * m / 2^k)` for x <= 0, in integers.
///
/// Returns the shared implicit scale `tpos`, with results in `[0, tpos]`; the
/// value is `out[j] / tpos`. That scale is deliberately NOT dyadic: it is
/// always consumed by a ratio (a softmax denominator or a sigmoid), where it
/// cancels exactly, so it never has to be represented.
///
/// `m_f = m + (m>>1) - (m>>4)` is the paper's shift-only approximation of
/// `m * log2(e)` (1.4375 vs 1.442695, i.e. 0.36% low); kept verbatim.
/// The mantissa is renormalized to 16 bits first: `m_f` is a shift-based
/// approximation of `m * log2(e)`, and it is only accurate when `m` has bits to
/// shift (with m = 1 it would degrade to 1.0, a 44% error in the exponent).
pub fn di_exp(x: &[i64], s: Dyad, out: &mut [i64]) -> i64 {
    debug_assert_eq!(x.len(), out.len());
    let s = crate::dyadic::norm_scale(s, 16);
    // Upper bound: the implicit output scale is tpos ~ 2^(k-15)/1.4375, and
    // consumers left-shift results by up to PROB_FRAC/SCORE_FRAC bits. Callers
    // whose scale can grow past this must rescale first (see `rescale_row`).
    debug_assert!(
        s.k >= 0 && s.k <= 58,
        "di_exp needs 0 <= k <= 58 after normalization, got {}; rescale the row first",
        s.k
    );
    let m = s.m;
    let m_f = m + ashr(m, 1) - ashr(m, 4);
    let tpos = round_half_away(1i64 << s.k, m_f).max(1);
    let t = -tpos;
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        debug_assert!(v <= 0, "di_exp expects max-subtracted input, got {v}");
        let q = floor_div(v, t); // >= 0 because v <= 0 and t < 0
        let r = v - q * t; // in (t, 0]
        let unshifted = ashr(r, 1) - t; // in (tpos/2, tpos]
        *o = ashr(unshifted, q.min(62) as u32);
    }
    tpos
}

/// Largest normalized exponent DI-Exp may be handed when its result will be
/// left-shifted by `frac` bits (the softmax/sigmoid normalization step).
/// `tpos < 2^(k-15)`, so `tpos << frac` fits in i64 while `k <= 77 - frac`;
/// the 58 also leaves room to sum thousands of exp values.
#[inline]
pub fn exp_headroom(frac: u32) -> i32 {
    58.min(77 - frac as i32)
}

/// Bring a row onto a coarser fixed-point exponent, so that downstream
/// left-shifts stay inside i64. Pure function of the row and the target — no
/// order dependence, and it rounds exactly once.
pub fn rescale_row(x: &mut [i64], k: i32, max_k: i32) -> i32 {
    if k <= max_k {
        return k;
    }
    let sh = (k - max_k) as u32;
    for v in x.iter_mut() {
        *v = rshift_round(*v, sh);
    }
    max_k
}

/// Integer sigmoid with `frac` fractional bits: returns `sigma(x) * 2^frac`
/// in `[0, 2^frac]`.
///
/// Monotone non-decreasing in `x` by construction (DI-Exp is monotone, and both
/// branches are monotone in it), which is what lets the router order experts by
/// this value without ever inverting the float model's ordering.
///
/// Deviation from I-LLM Algorithm 3, which computes sigma inside the softmax's
/// shared row-max frame: with un-smoothed gates (|x| ~ 8+) BOTH exponentials
/// underflow DI-Exp's output resolution and sigma collapses to 0 exactly where
/// the true value is ~0.9. The numerically stable two-branch form
///
/// ```text
///   sigma(x) = tpos / (tpos + E)   if x >= 0        E = DI-Exp(-|x|)
///   sigma(x) = E    / (tpos + E)   if x <  0
/// ```
///
/// is elementwise (no row coupling at all), reuses the same DI-Exp, and its
/// argument `-|x|` never underflows where sigma has curvature.
pub fn di_sigmoid(x: &[i64], s: Dyad, frac: u32, out: &mut [i64]) {
    debug_assert_eq!(x.len(), out.len());
    let s = crate::dyadic::norm_scale(s, 16);
    let mut neg: Vec<i64> = x.iter().map(|&v| -v.abs()).collect();
    let k = rescale_row(&mut neg, s.k, exp_headroom(frac));
    let mut e = vec![0i64; x.len()];
    let tpos = di_exp(&neg, Dyad::new(s.m, k), &mut e);
    for ((o, &xv), &ev) in out.iter_mut().zip(x.iter()).zip(e.iter()) {
        let den = (tpos + ev).max(1);
        let num = if xv >= 0 { tpos } else { ev };
        *o = round_half_away(lshift(num, frac), den);
    }
}

/// DI-Softmax (I-LLM Algorithm 2) over one row, with integer masking.
///
/// Masked positions are excluded from the row max and the sum by integer
/// sentinel, never by a float -inf, and they contribute an exact zero to the
/// probability vector. That exactness is what makes a masked slot's *content*
/// irrelevant to the result — the property batch invariance is built on.
///
/// I-LLM's Eq. 10 score clipping is deliberately absent: it exists to bound
/// the range of an 8-bit-quantized softmax input, and we run DI-Exp directly
/// on the full-precision i32 scores, where anything below ~ -21 underflows to
/// zero on its own (which is what `e^x -> 0` should do anyway).
pub fn di_softmax(scores: &[i32], s: Dyad, valid: &[bool], out: &mut [i32]) {
    debug_assert_eq!(scores.len(), out.len());
    debug_assert_eq!(scores.len(), valid.len());
    let mut row_max = i64::MIN;
    let mut any = false;
    for (&sc, &v) in scores.iter().zip(valid.iter()) {
        if v {
            any = true;
            if (sc as i64) > row_max {
                row_max = sc as i64;
            }
        }
    }
    if !any {
        out.iter_mut().for_each(|o| *o = 0);
        return;
    }
    let mut xd: Vec<i64> = scores
        .iter()
        .zip(valid.iter())
        .map(|(&sc, &v)| if v { sc as i64 - row_max } else { 0 })
        .collect();
    let s = crate::dyadic::norm_scale(s, 16);
    let k = rescale_row(&mut xd, s.k, exp_headroom(PROB_FRAC_BITS));
    let mut e = vec![0i64; scores.len()];
    di_exp(&xd, Dyad::new(s.m, k), &mut e);
    let mut denom: i64 = 0;
    for (ev, &v) in e.iter_mut().zip(valid.iter()) {
        if !v {
            *ev = 0;
        }
        denom += *ev;
    }
    let denom = denom.max(1);
    for ((o, &ev), &v) in out.iter_mut().zip(e.iter()).zip(valid.iter()) {
        *o = if v {
            clamp_i32(round_half_away(lshift(ev, PROB_FRAC_BITS), denom))
        } else {
            0
        };
    }
}

/// DI-RMSNorm (I-LLM Algorithm 4) over one row: `y = x / rms(x)` on the fixed
/// output scale `(1, NORM_FRAC_BITS)`.
///
/// The input's own scale cancels in `x / rms(x)`, so the core is scale-free —
/// which also means the norm is exactly invariant to how the residual happens
/// to be scaled at that moment. `gamma` is not applied here: it is a
/// per-channel constant folded offline into the columns of the *next* linear,
/// which is exact and saves a runtime multiply (the exception is QK-norm, see
/// [`di_rmsnorm_gamma`]). Epsilon is dropped in favour of clamping `rms >= 1`;
/// after scale cancellation an integer epsilon is zero anyway, and it only
/// ever mattered for near-zero rows.
pub fn di_rmsnorm(x: &[i64], out: &mut [i32]) {
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as i64;
    let g = absmax(x);
    if g == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        return;
    }
    let sh = NORM_TARGET_HI - ilog2_floor(g) as i32; // >0: exact up-shift
    let xp: Vec<i64> = x.iter().map(|&v| shift_round(v, -sh)).collect();
    let ssum: i64 = xp.iter().map(|&v| v * v).sum();
    let mean = round_half_away(ssum, n);
    let rms = isqrt(mean).max(1);
    for (o, &v) in out.iter_mut().zip(xp.iter()) {
        *o = clamp_i32(round_half_away(lshift(v, NORM_FRAC_BITS as u32), rms));
    }
}

/// QK-norm variant: `(x / rms(x)) * gamma` with gamma as signed per-channel
/// mantissas over a shared shift. Returns the value on scale
/// `(1, NORM_FRAC_BITS + gamma_k)`.
///
/// Unlike the hidden-dim norms, this gamma cannot be folded into the next
/// weight: RoPE sits in between and mixes channel pairs `(j, j + hd/2)` that
/// carry different gammas. So it stays a runtime per-channel integer multiply.
pub fn di_rmsnorm_gamma(x: &[i64], gamma_m: &[i64], gamma_k: i32, out: &mut [i64]) -> i32 {
    debug_assert_eq!(x.len(), gamma_m.len());
    let mut norm = vec![0i32; x.len()];
    di_rmsnorm(x, &mut norm);
    for ((o, &nv), &gm) in out.iter_mut().zip(norm.iter()).zip(gamma_m.iter()) {
        *o = nv as i64 * gm;
    }
    NORM_FRAC_BITS + gamma_k
}

/// DI-SwiGLU (I-LLM Algorithm 3, without the paper's FSBR smoothing):
/// `y = gate * sigma(gate) * up`.
///
/// `gate` and `up` carry their own row scales; the output scale is
/// `m_g*m_u / 2^(k_g + k_u + frac)`. Returns that scale.
pub fn di_swiglu(
    gate: &[i32],
    gs: Dyad,
    up: &[i32],
    us: Dyad,
    frac: u32,
    out: &mut [i64],
) -> Dyad {
    debug_assert_eq!(gate.len(), up.len());
    let g64: Vec<i64> = gate.iter().map(|&v| v as i64).collect();
    let mut sig = vec![0i64; gate.len()];
    di_sigmoid(&g64, gs, frac, &mut sig);
    for ((o, &gv), (&sv, &uv)) in out
        .iter_mut()
        .zip(g64.iter())
        .zip(sig.iter().zip(up.iter()))
    {
        *o = gv * sv * uv as i64;
    }
    Dyad::new(gs.m * us.m, gs.k + us.k + frac as i32)
}

/// Integer rotary embeddings.
///
/// Tables are int16 cos/sin at `2^-ROPE_FRAC_BITS`, built offline for every
/// position. At runtime this is a pure elementwise multiply-add with ONE
/// rounding after the add, and it leaves the input's dyadic scale untouched
/// (|cos|, |sin| <= 1). Layout matches the training code's rotate-half:
/// pairs are `(j, j + hd/2)` and the tables have length `hd/2` per position.
pub fn apply_rope(v: &mut [i64], cos: &[i16], sin: &[i16], pos: usize) {
    let hd = v.len();
    let half = hd / 2;
    let base = pos * half;
    for i in 0..half {
        let c = cos[base + i] as i64;
        let s = sin[base + i] as i64;
        let x1 = v[i];
        let x2 = v[half + i];
        v[i] = rshift_round(x1 * c - x2 * s, ROPE_FRAC_BITS);
        v[half + i] = rshift_round(x2 * c + x1 * s, ROPE_FRAC_BITS);
    }
}

/// Build the int16 RoPE tables. FLOAT — offline preparation only.
pub fn build_rope_tables(head_dim: usize, max_pos: usize, theta: f64) -> (Vec<i16>, Vec<i16>) {
    let half = head_dim / 2;
    let mut cos = vec![0i16; max_pos * half];
    let mut sin = vec![0i16; max_pos * half];
    let scale = (1u32 << ROPE_FRAC_BITS) as f64;
    for p in 0..max_pos {
        for i in 0..half {
            let inv = theta.powf(-(2.0 * i as f64) / head_dim as f64);
            let ang = p as f64 * inv;
            cos[p * half + i] = (ang.cos() * scale).round() as i16;
            sin[p * half + i] = (ang.sin() * scale).round() as i16;
        }
    }
    (cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- golden bounds, established empirically then FROZEN. A change that
    // ---- worsens any of these is a numerics regression, not a refactor.

    #[test]
    fn di_exp_matches_float_exp() {
        let k = 24;
        let m = 52429i64; // ~1.6
        let s = Dyad::new(m, k);
        let step = (2f64.powi(k) / m as f64) as i64;
        let x: Vec<i64> = (0..3000).map(|i| -(i as i64) * step / 140).collect();
        let mut out = vec![0i64; x.len()];
        let tpos = di_exp(&x, s, &mut out);
        let mut worst_rel: f64 = 0.0;
        let mut worst_abs: f64 = 0.0;
        for (&xi, &oi) in x.iter().zip(out.iter()) {
            let want = (xi as f64 * s.as_f64()).exp();
            let got = oi as f64 / tpos as f64;
            worst_abs = worst_abs.max((got - want).abs());
            if want > 0.05 {
                worst_rel = worst_rel.max((got - want).abs() / want);
            }
        }
        assert!(worst_rel < 0.11, "relative error {worst_rel}");
        assert!(worst_abs < 0.05, "absolute error {worst_abs}");
    }

    #[test]
    fn di_exp_zero_is_one_and_tail_underflows() {
        let s = Dyad::new(1 << 15, 15);
        let mut out = vec![0i64; 3];
        let x = vec![0i64, -(50 << 15), -(100 << 15)];
        let tpos = di_exp(&x, s, &mut out);
        assert_eq!(out[0], tpos, "e^0 must be exactly 1.0 in this encoding");
        assert_eq!(out[1], 0);
        assert_eq!(out[2], 0);
    }

    #[test]
    fn di_sigmoid_matches_float() {
        let k = 24;
        let s = Dyad::new(1 << 15, k);
        let unit = 1i64 << (k - 15);
        let x: Vec<i64> = (-120..=120).map(|i| i as i64 * unit / 10).collect();
        let frac = 14;
        let mut out = vec![0i64; x.len()];
        di_sigmoid(&x, s, frac, &mut out);
        let mut worst: f64 = 0.0;
        for (&xi, &oi) in x.iter().zip(out.iter()) {
            let xv = xi as f64 * s.as_f64();
            let want = 1.0 / (1.0 + (-xv).exp());
            let got = oi as f64 / (1i64 << frac) as f64;
            worst = worst.max((got - want).abs());
        }
        // FROZEN (measured 0.0147). The floor here is DI-Exp's linear
        // interpolation of 2^-u, which is up to ~6% high mid-octave; that
        // propagates to sigma as ~0.06 * sigma * (1 - sigma) <= 0.015.
        assert!(worst < 0.02, "sigmoid abs error {worst}");
    }

    #[test]
    fn di_sigmoid_is_monotone() {
        // Ordering is what routing depends on: sigma must never invert two
        // logits, whatever its absolute error is.
        let k = 28;
        let s = Dyad::new(1 << 15, k);
        let unit = 1i64 << (k - 15);
        let x: Vec<i64> = (-4000..=4000).map(|i| i as i64 * unit / 500).collect();
        let mut out = vec![0i64; x.len()];
        di_sigmoid(&x, s, 24, &mut out);
        for w in out.windows(2) {
            assert!(w[1] >= w[0], "sigmoid inverted: {} then {}", w[0], w[1]);
        }
        // endpoints are sigma(-+8) ~ 3.4e-4 / 0.99966
        let one = 1i64 << 24;
        assert!(out[0] > 0 && out[0] < one / 1000, "sigma(-8) = {}", out[0]);
        let last = *out.last().unwrap();
        assert!(last > one * 999 / 1000 && last <= one, "sigma(8) = {last}");
    }

    #[test]
    fn di_sigmoid_saturates_correctly() {
        let s = Dyad::new(1 << 15, 20);
        let big = 40i64 << 5; // +-40 in value
        let mut out = vec![0i64; 2];
        di_sigmoid(&[big, -big], s, 14, &mut out);
        assert_eq!(out[0], 1 << 14, "sigma(+40) should be 1.0");
        assert_eq!(out[1], 0, "sigma(-40) should be 0.0");
    }

    #[test]
    fn di_softmax_matches_float_and_sums_to_one() {
        let k = 20;
        let s = Dyad::new(1 << 15, k);
        let unit = (1i64 << k) / (1 << 15);
        let scores: Vec<i32> = (0..64)
            .map(|i| (((i * 37) % 61) as i64 - 30) * unit / 4)
            .map(|v| v as i32)
            .collect();
        let valid = vec![true; 64];
        let mut p = vec![0i32; 64];
        di_softmax(&scores, s, &valid, &mut p);
        let want: Vec<f64> = {
            let vals: Vec<f64> = scores.iter().map(|&v| v as f64 * s.as_f64()).collect();
            let mx = vals.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = vals.iter().map(|v| (v - mx).exp()).collect();
            let sum: f64 = ex.iter().sum();
            ex.iter().map(|v| v / sum).collect()
        };
        let mut worst: f64 = 0.0;
        for (i, &pi) in p.iter().enumerate() {
            worst = worst.max((pi as f64 / PROB_ONE as f64 - want[i]).abs());
        }
        // FROZEN (measured 0.0173): DI-Exp's interpolation error again, damped
        // by the normalization (it is largely common-mode across the row).
        assert!(worst < 0.03, "softmax abs error {worst}");
        let total: i64 = p.iter().map(|&v| v as i64).sum();
        assert!(
            (total - PROB_ONE).abs() <= p.len() as i64,
            "rows must sum to 1.0 up to half an ulp each: {total}"
        );
    }

    #[test]
    fn di_softmax_ignores_masked_content_exactly() {
        let s = Dyad::new(1 << 15, 20);
        let scores: Vec<i32> = (0..32).map(|i| (i * 991 % 4001) - 2000).collect();
        let mut valid = vec![true; 32];
        for v in valid.iter_mut().skip(16) {
            *v = false;
        }
        let mut a = vec![0i32; 32];
        di_softmax(&scores, s, &valid, &mut a);
        assert!(a[16..].iter().all(|&v| v == 0), "masked slots must be 0");
        // garbage in the masked slots must not move a single bit of the rest
        let mut noisy = scores.clone();
        for v in noisy.iter_mut().skip(16) {
            *v = 1_000_000;
        }
        let mut b = vec![0i32; 32];
        di_softmax(&noisy, s, &valid, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn di_softmax_all_masked_is_zero() {
        let s = Dyad::new(1 << 15, 20);
        let mut out = vec![0i32; 8];
        di_softmax(&[1, 2, 3, 4, 5, 6, 7, 8], s, &[false; 8], &mut out);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn di_rmsnorm_matches_float() {
        for n in [128usize, 768, 2304] {
            let x: Vec<i64> = (0..n).map(|i| ((i * 7919) % 262_143) as i64 - 131_071).collect();
            let mut out = vec![0i32; n];
            di_rmsnorm(&x, &mut out);
            let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
            let rms = ss.sqrt();
            let mut worst: f64 = 0.0;
            for (i, &o) in out.iter().enumerate() {
                let got = o as f64 / (1i64 << NORM_FRAC_BITS) as f64;
                worst = worst.max((got - x[i] as f64 / rms).abs());
            }
            assert!(worst < 1e-3, "n={n}: rmsnorm error {worst}");
        }
    }

    #[test]
    fn di_rmsnorm_is_exactly_scale_invariant() {
        let x: Vec<i64> = (0..768).map(|i| ((i * 31) % 4001) as i64 - 2000).collect();
        let up: Vec<i64> = x.iter().map(|&v| v << 9).collect();
        let mut a = vec![0i32; 768];
        let mut b = vec![0i32; 768];
        di_rmsnorm(&x, &mut a);
        di_rmsnorm(&up, &mut b);
        assert_eq!(a, b, "the residual's exponent must not reach the norm output");
    }

    #[test]
    fn di_rmsnorm_zero_row() {
        let mut out = vec![7i32; 16];
        di_rmsnorm(&vec![0i64; 16], &mut out);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn di_swiglu_matches_float() {
        let n = 512;
        let gs = Dyad::new(1 << 15, 24);
        let us = Dyad::new(1 << 15, 24);
        let gate: Vec<i32> = (0..n).map(|i| ((i * 1237) % 4097) as i32 - 2048).collect();
        let up: Vec<i32> = (0..n).map(|i| ((i * 733) % 4097) as i32 - 2048).collect();
        let mut out = vec![0i64; n];
        let os = di_swiglu(&gate, gs, &up, us, 7, &mut out);
        let mut worst: f64 = 0.0;
        let mut scale: f64 = 0.0;
        for i in 0..n {
            let gv = gate[i] as f64 * gs.as_f64();
            let uv = up[i] as f64 * us.as_f64();
            let want = gv / (1.0 + (-gv).exp()) * uv;
            let got = out[i] as f64 * os.as_f64();
            worst = worst.max((got - want).abs());
            scale = scale.max(want.abs());
        }
        assert!(worst / scale < 0.02, "swiglu rel error {}", worst / scale);
    }

    #[test]
    fn rope_matches_float_rope() {
        let hd = 128;
        let (cos, sin) = build_rope_tables(hd, 4096, 10000.0);
        for &pos in &[0usize, 1, 37, 1023, 4095] {
            let x: Vec<i64> = (0..hd).map(|i| ((i * 8191) % 1_048_575) as i64 - 524_287).collect();
            let mut v = x.clone();
            apply_rope(&mut v, &cos, &sin, pos);
            let half = hd / 2;
            let mut worst: f64 = 0.0;
            let mag = absmax(&x) as f64;
            for i in 0..half {
                let inv = (10000.0f64).powf(-(2.0 * i as f64) / hd as f64);
                let ang = pos as f64 * inv;
                let (c, s) = (ang.cos(), ang.sin());
                let (x1, x2) = (x[i] as f64, x[half + i] as f64);
                worst = worst.max((v[i] as f64 - (x1 * c - x2 * s)).abs());
                worst = worst.max((v[half + i] as f64 - (x2 * c + x1 * s)).abs());
            }
            assert!(worst / mag < 2f64.powi(-13), "pos {pos}: rel error {}", worst / mag);
        }
    }

    #[test]
    fn rope_preserves_pair_norms() {
        let hd = 128;
        let (cos, sin) = build_rope_tables(hd, 8192, 10000.0);
        let x = vec![1i64 << 16; hd];
        let mut v = x.clone();
        apply_rope(&mut v, &cos, &sin, 7777);
        let n_in: f64 = x.iter().map(|&a| (a as f64).powi(2)).sum();
        let n_out: f64 = v.iter().map(|&a| (a as f64).powi(2)).sum();
        assert!((n_out / n_in - 1.0).abs() < 1e-3);
    }

    #[test]
    fn rope_long_positions_do_not_degrade() {
        let hd = 128;
        let (cos, sin) = build_rope_tables(hd, 8192, 10000.0);
        let x: Vec<i64> = (0..hd).map(|i| ((i * 4099) % 1_048_575) as i64 - 524_287).collect();
        let mag = absmax(&x) as f64;
        for &pos in &[8000usize, 8191] {
            let mut v = x.clone();
            apply_rope(&mut v, &cos, &sin, pos);
            let half = hd / 2;
            let mut worst: f64 = 0.0;
            for i in 0..half {
                let inv = (10000.0f64).powf(-(2.0 * i as f64) / hd as f64);
                let ang = pos as f64 * inv;
                let (c, s) = (ang.cos(), ang.sin());
                let (x1, x2) = (x[i] as f64, x[half + i] as f64);
                worst = worst.max((v[i] as f64 - (x1 * c - x2 * s)).abs());
                worst = worst.max((v[half + i] as f64 - (x2 * c + x1 * s)).abs());
            }
            assert!(worst / mag < 2f64.powi(-13), "pos {pos}");
        }
    }
}
