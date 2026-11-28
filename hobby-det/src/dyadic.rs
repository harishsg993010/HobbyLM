//! Dyadic-scale bookkeeping: a quantized row is `(data, Dyad{m, k})` with
//! value == `data * m / 2^k`, m and k integers.
//!
//! Everything here is per-ROW (per token). That is the load-bearing design
//! decision behind every invariance claim in this crate: a token's scale is a
//! function of that token's own values and nothing else, so it cannot change
//! when the token is processed alongside different neighbours, in a different
//! chunk size, or on a different thread. Weights carry per-output-channel
//! mantissas with a single shared shift per tensor.

use crate::intmath::*;

/// A dyadic scale factor `m / 2^k`. `k` may be negative (scales > 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dyad {
    pub m: i64,
    pub k: i32,
}

impl Dyad {
    pub const ONE: Dyad = Dyad { m: 1, k: 0 };

    #[inline]
    pub fn new(m: i64, k: i32) -> Self {
        Dyad { m, k }
    }

    /// Power-of-two scale `1 / 2^k`.
    #[inline]
    pub fn pow2(k: i32) -> Self {
        Dyad { m: 1, k }
    }

    /// The float value of this scale. FLOAT — analysis and offline prep only,
    /// never called on the numerical path.
    #[inline]
    pub fn as_f64(&self) -> f64 {
        self.m as f64 * (2.0f64).powi(-self.k)
    }
}

/// `round(num * 2^e / den)` with a signed exponent, one rounding.
#[inline]
fn scaled_round_div(num: i64, den: i64, e: i32) -> i64 {
    if e >= 0 {
        round_half_away(lshift(num, e as u32), den)
    } else {
        round_half_away(num, lshift(den, (-e) as u32))
    }
}

/// Approximate `num / den` by `m / 2^e` with `m` in `[2^(bits-1), 2^bits)`.
/// `num`, `den` must be >= 1. Worst-case relative error `2^-bits`.
pub fn fit_ratio(num: i64, den: i64, bits: u32) -> Dyad {
    debug_assert!(num >= 1 && den >= 1);
    let l = ilog2_floor(num) as i32 - ilog2_floor(den) as i32;
    let mut e = (bits as i32 - 1) - l;
    let mut m = scaled_round_div(num, den, e);
    // the log2 estimate can be off by one in either direction; correct once
    if m >= 1 << bits {
        e -= 1;
        m = scaled_round_div(num, den, e);
    } else if m < 1 << (bits - 1) {
        e += 1;
        m = scaled_round_div(num, den, e);
    }
    if m >= 1 << bits {
        // rounding pushed it over the top of the band
        m = rshift_round(m, 1);
        e -= 1;
    }
    Dyad { m, k: e }
}

/// Renormalize a scale so its mantissa lands in `[2^(bits-1), 2^bits)`,
/// keeping `k` drift bounded across long operator chains. Growing the mantissa
/// is an exact left shift; shrinking rounds.
pub fn norm_scale(s: Dyad, bits: u32) -> Dyad {
    debug_assert!(s.m >= 1);
    let sh = (bits as i32 - 1) - ilog2_floor(s.m) as i32;
    let mut m = shift_round(s.m, -sh);
    let mut k = s.k + sh;
    if m >= 1 << bits {
        m = rshift_round(m, 1);
        k -= 1;
    }
    Dyad { m, k }
}

/// Symmetric per-row int8 quantization of an integer activation row.
///
/// `x` carries scale `s`; writes `out` (int8) and returns the output scale, so
/// that `out[j] * ret.m / 2^ret.k` approximates `x[j] * s.m / 2^s.k`.
pub fn quant_i8_row(x: &[i64], s: Dyad, out: &mut [i8]) -> Dyad {
    debug_assert_eq!(x.len(), out.len());
    let s = norm_scale(s, 16);
    let mut a = absmax(x);
    if a == 0 {
        out.iter_mut().for_each(|o| *o = 0);
        // an all-zero row has no scale of its own; any positive scale is exact
        return Dyad { m: s.m, k: s.k };
    }
    // headroom: keep x*127 and a*m inside i64 (a pre-shift cancels in the ratio,
    // only the k bookkeeping moves)
    let hi = ilog2_floor(a) as i32;
    let pre = (hi - 45).max(0) as u32;
    if pre > 0 {
        let mut tmp: Vec<i64> = x.iter().map(|&v| rshift_round(v, pre)).collect();
        a = absmax(&tmp).max(1);
        for (o, v) in out.iter_mut().zip(tmp.drain(..)) {
            *o = clamp_i8_sym(round_half_away(v * 127, a));
        }
        let d = fit_ratio(a * s.m, 127, 16);
        return Dyad {
            m: d.m,
            k: s.k + d.k - pre as i32,
        };
    }
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = clamp_i8_sym(round_half_away(v * 127, a));
    }
    let d = fit_ratio(a * s.m, 127, 16);
    Dyad {
        m: d.m,
        k: s.k + d.k,
    }
}

/// Requantize one GEMM output row (i32 accumulators, per-row scale `row` times
/// per-column mantissas `col_m / 2^col_k`) down to ~`target_bits` of magnitude,
/// as i32 on a single common row scale. Shift-only: exactly one rounding.
pub fn requant_i32_row(
    p: &[i32],
    row: Dyad,
    col_m: &[i64],
    col_k: i32,
    target_bits: u32,
    out: &mut [i32],
) -> Dyad {
    debug_assert_eq!(p.len(), col_m.len());
    debug_assert_eq!(p.len(), out.len());
    let mut a: i64 = 0;
    for (&pv, &cm) in p.iter().zip(col_m.iter()) {
        let v = (pv as i64 * cm).unsigned_abs() as i64;
        if v > a {
            a = v;
        }
    }
    let a = a.max(1);
    let sh = (ilog2_floor(a) as i32 - (target_bits as i32 - 1)).max(0) as u32;
    for ((o, &pv), &cm) in out.iter_mut().zip(p.iter()).zip(col_m.iter()) {
        *o = clamp_i32(rshift_round(pv as i64 * cm, sh));
    }
    Dyad {
        m: row.m,
        k: row.k + col_k - sh as i32,
    }
}

/// Requantize one GEMM output row straight to symmetric int8 (division-based,
/// so the full +-127 range is used).
pub fn requant_i8_row(
    p: &[i32],
    row: Dyad,
    col_m: &[i64],
    col_k: i32,
    out: &mut [i8],
) -> Dyad {
    debug_assert_eq!(p.len(), col_m.len());
    let scaled: Vec<i64> = p
        .iter()
        .zip(col_m.iter())
        .map(|(&pv, &cm)| pv as i64 * cm)
        .collect();
    let s = quant_i8_row(&scaled, Dyad::new(row.m, row.k + col_k), out);
    s
}

/// Requantize a value with scale `src` to int8 on a STATIC target scale
/// `tgt` (per channel). Used for K/V heading into the cache: quantized once,
/// when produced, never re-quantized — which is what makes prefill and
/// incremental decode see literally the same cache bytes.
///
/// Computed in i128. This is not a hot path (a few hundred values per token),
/// and the operands are a product of three independently-sized scales — the
/// kind of place where a headroom argument is easy to get subtly wrong after a
/// later change to any one of them. i128 removes the argument entirely, and is
/// just as deterministic.
#[inline]
pub fn requant_i8_static(v: i64, src: Dyad, tgt: Dyad) -> i8 {
    let e = src.k - tgt.k;
    // value / tgt = v * src.m / (2^(src.k - tgt.k) * tgt.m)
    let (num, den) = if e >= 0 {
        (v as i128 * src.m as i128, (tgt.m as i128) << e as u32)
    } else {
        ((v as i128 * src.m as i128) << (-e) as u32, tgt.m as i128)
    };
    clamp_i8_sym(round_half_away_i128(num, den))
}

/// `round_half_away` in i128, for the one site whose operands are a triple
/// product of scales.
#[inline]
pub fn round_half_away_i128(a: i128, b: i128) -> i64 {
    debug_assert!(b > 0);
    let r = if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    };
    r.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

// ---------------------------------------------------------------------------
// Residual stream: i32 data on a per-token power-of-two scale (m = 1, k_res).
// ---------------------------------------------------------------------------

/// Keep `max|h|` inside `[2^RES_MIN_BITS, 2^RES_MAX_BITS)`.
pub const RES_MAX_BITS: u32 = 30;
pub const RES_MIN_BITS: u32 = 24;

/// Bring a row into residual-grid range, adjusting its power-of-two exponent.
/// Left shifts are exact; right shifts round. Returns the new `k_res`.
pub fn residual_renorm(h: &mut Vec<i64>, k_res: i32) -> i32 {
    let g = absmax(h);
    if g == 0 {
        return k_res;
    }
    let lg = ilog2_floor(g) as i32;
    let down = (lg - (RES_MAX_BITS as i32 - 1)).max(0);
    let up = if down > 0 {
        0
    } else {
        ((RES_MIN_BITS as i32 + 2) - lg).max(0)
    };
    if down > 0 {
        for v in h.iter_mut() {
            *v = rshift_round(*v, down as u32);
        }
    } else if up > 0 {
        for v in h.iter_mut() {
            *v = lshift(*v, up as u32);
        }
    }
    k_res - down + up
}

/// A delta on a common power-of-two grid: `data[j] / 2^k`.
pub struct Grid {
    pub data: Vec<i64>,
    pub k: i32,
}

/// Fold a dyadic mantissa into the data and renormalize the magnitude, giving a
/// pure power-of-two grid. Exact except for the renormalizing shift.
pub fn to_grid(data: &[i64], s: Dyad) -> Grid {
    let mut v: Vec<i64> = data.iter().map(|&d| d * s.m).collect();
    let k = residual_renorm(&mut v, s.k);
    Grid { data: v, k }
}

/// Sum several deltas EXACTLY on one common grid.
///
/// The grid is the finest (largest) `k` present, capped so that the alignment
/// shifts cannot overflow i64. Every part is then a pure function of itself and
/// that grid, and the additions are plain integer adds — so the result does not
/// depend on the order the parts were produced or summed in. That is what lets
/// MoE expert contributions be accumulated in any order (or in parallel)
/// without changing a single bit, which the float version cannot promise.
pub fn sum_on_common_grid(parts: &[Grid]) -> Grid {
    assert!(!parts.is_empty());
    let n = parts[0].data.len();
    let k_max = parts.iter().map(|p| p.k).max().unwrap();
    let k_min = parts.iter().map(|p| p.k).min().unwrap();
    // parts more than 2^28 below the coarsest are below its rounding floor
    // anyway; capping keeps every shifted magnitude under 2^58.
    let k = k_max.min(k_min + 28);
    let mut acc = vec![0i64; n];
    for p in parts {
        debug_assert_eq!(p.data.len(), n);
        let rel = k - p.k; // > 0: shift this part UP (exact)
        if rel >= 0 {
            let up = rel as u32;
            for (a, &d) in acc.iter_mut().zip(p.data.iter()) {
                *a += lshift(d, up);
            }
        } else {
            let down = (-rel) as u32;
            for (a, &d) in acc.iter_mut().zip(p.data.iter()) {
                *a += rshift_round(d, down);
            }
        }
    }
    Grid { data: acc, k }
}

/// `h += delta` where `h` is the residual row (scale `2^-k_res`) and `delta`
/// lives on grid `2^-dk`. Alignment rule (fixed once, here): shift the finer
/// operand down with `rshift_round`, shifting up is exact; then renormalize.
pub fn residual_add(h: &mut Vec<i64>, k_res: i32, delta: &[i64], dk: i32) -> i32 {
    debug_assert_eq!(h.len(), delta.len());
    let rel = dk - k_res; // > 0: delta is finer -> bring it down to h
    if rel >= 0 {
        let down = rel as u32;
        for (hv, &d) in h.iter_mut().zip(delta.iter()) {
            *hv += rshift_round(d, down);
        }
        residual_renorm(h, k_res)
    } else {
        // h is finer: bringing h down would lose bits it already earned, so
        // move the delta UP instead (exact) and keep h's exponent.
        let up = (-rel) as u32;
        for (hv, &d) in h.iter_mut().zip(delta.iter()) {
            *hv += lshift(d, up);
        }
        residual_renorm(h, k_res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1e-12),
            "{what}: got {got}, want {want}"
        );
    }

    #[test]
    fn fit_ratio_band_and_error() {
        let mut worst = 0.0f64;
        for num in [1i64, 3, 127, 1000, 65535, 1 << 20, (1 << 40) + 7] {
            for den in [1i64, 2, 127, 4096, 999983] {
                let d = fit_ratio(num, den, 16);
                assert!(
                    d.m >= 1 << 15 && d.m < 1 << 16,
                    "mantissa out of band: {d:?} for {num}/{den}"
                );
                let rel = (d.as_f64() - num as f64 / den as f64).abs() / (num as f64 / den as f64);
                worst = worst.max(rel);
            }
        }
        assert!(worst < 2.0f64.powi(-15), "worst relative fit error {worst}");
    }

    #[test]
    fn fit_ratio_exact_on_powers_of_two() {
        let d = fit_ratio(1 << 20, 1 << 4, 16);
        assert_eq!(d.as_f64(), 65536.0);
        assert_eq!(d.m, 1 << 15);
    }

    #[test]
    fn norm_scale_preserves_value() {
        for m in [1i64, 5, 12345, 1 << 30] {
            let s = Dyad::new(m, 3);
            let n = norm_scale(s, 16);
            assert!(n.m >= 1 << 15 && n.m < 1 << 16);
            approx(n.as_f64(), s.as_f64(), 2.0f64.powi(-15), "norm_scale");
        }
    }

    #[test]
    fn quant_i8_row_roundtrip() {
        let x: Vec<i64> = (0..64).map(|i| (i * 977 % 2001) - 1000).collect();
        let s = Dyad::new(1 << 15, 20);
        let mut q = vec![0i8; x.len()];
        let out = quant_i8_row(&x, s, &mut q);
        // the extreme entry saturates the int8 range
        assert_eq!(q.iter().map(|v| v.abs()).max().unwrap() as i32, 127);
        let step = absmax(&x) as f64 * s.as_f64() / 127.0;
        for (i, (&xi, &qi)) in x.iter().zip(q.iter()).enumerate() {
            let got = qi as f64 * out.as_f64();
            let want = xi as f64 * s.as_f64();
            assert!(
                (got - want).abs() <= 0.51 * step,
                "idx {i}: {got} vs {want} (step {step})"
            );
        }
    }

    #[test]
    fn quant_i8_row_zero_row() {
        let x = vec![0i64; 16];
        let mut q = vec![0i8; 16];
        let _ = quant_i8_row(&x, Dyad::new(1 << 15, 10), &mut q);
        assert!(q.iter().all(|&v| v == 0));
    }

    #[test]
    fn quant_i8_row_is_scale_invariant() {
        // the same direction at a different magnitude must quantize identically
        let x: Vec<i64> = (0..48).map(|i| (i * 37 % 511) - 255).collect();
        let up: Vec<i64> = x.iter().map(|&v| v << 7).collect();
        let mut a = vec![0i8; 48];
        let mut b = vec![0i8; 48];
        let sa = quant_i8_row(&x, Dyad::new(1 << 15, 20), &mut a);
        let sb = quant_i8_row(&up, Dyad::new(1 << 15, 27), &mut b);
        assert_eq!(a, b);
        approx(sa.as_f64(), sb.as_f64(), 1e-9, "scale");
    }

    #[test]
    fn requant_i32_row_matches_float() {
        let p: Vec<i32> = (0..32).map(|i| (i * 1237 % 4001) - 2000).collect();
        let col_m: Vec<i64> = (0..32).map(|i| 40000 + i * 37).collect();
        let row = Dyad::new(50000, 30);
        let mut out = vec![0i32; 32];
        let s = requant_i32_row(&p, row, &col_m, 18, 12, &mut out);
        let peak = out.iter().map(|v| v.abs()).max().unwrap();
        assert!(peak < (1 << 12) && peak >= (1 << 11), "target width missed: {peak}");
        // a shift-only requant is exact to half an output ulp — relative error
        // is not the right yardstick for the small entries, which legitimately
        // land on only a few levels
        for i in 0..32 {
            let got = out[i] as f64 * s.as_f64();
            let want = p[i] as f64 * row.as_f64() * col_m[i] as f64 * 2f64.powi(-18);
            assert!(
                (got - want).abs() <= 0.51 * s.as_f64(),
                "idx {i}: {got} vs {want}, ulp {}",
                s.as_f64()
            );
        }
    }

    #[test]
    fn requant_i8_static_hits_target_grid() {
        let tgt = Dyad::new(45000, 34); // some calibrated static scale
        let src = Dyad::pow2(20);
        for v in [-(1 << 22), -1000i64, 0, 7, 1 << 21] {
            let q = requant_i8_static(v, src, tgt);
            let got = q as f64 * tgt.as_f64();
            let want = v as f64 * src.as_f64();
            let clamped = want.abs() > 127.0 * tgt.as_f64();
            if !clamped {
                assert!((got - want).abs() <= 0.51 * tgt.as_f64(), "{got} vs {want}");
            }
        }
    }

    #[test]
    fn sum_on_common_grid_is_order_independent() {
        let mk = |seed: i64, k: i32| Grid {
            data: (0..24).map(|i| (i * seed % 9973) - 5000).collect(),
            k,
        };
        let parts = vec![mk(31, 20), mk(97, 24), mk(7, 18), mk(211, 22)];
        let a = sum_on_common_grid(&parts);
        let mut rev: Vec<Grid> = parts
            .iter()
            .rev()
            .map(|p| Grid {
                data: p.data.clone(),
                k: p.k,
            })
            .collect();
        let b = sum_on_common_grid(&rev);
        assert_eq!(a.k, b.k);
        assert_eq!(a.data, b.data, "expert-sum order changed the bits");
        rev.swap(0, 2);
        let c = sum_on_common_grid(&rev);
        assert_eq!(a.data, c.data);
    }

    #[test]
    fn sum_on_common_grid_matches_float() {
        let parts = vec![
            Grid {
                data: vec![1 << 20, -(1 << 19), 3],
                k: 20,
            },
            Grid {
                data: vec![1 << 24, 1 << 23, -7],
                k: 24,
            },
        ];
        let s = sum_on_common_grid(&parts);
        for j in 0..3 {
            let want = parts[0].data[j] as f64 * 2f64.powi(-20)
                + parts[1].data[j] as f64 * 2f64.powi(-24);
            let got = s.data[j] as f64 * 2f64.powi(-s.k);
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
    }

    #[test]
    fn residual_add_accumulates() {
        let mut h: Vec<i64> = vec![1 << 26, -(1 << 25), 0, 12345];
        let k_res = 20;
        let delta = vec![1 << 20, 1 << 20, 1 << 20, 0];
        let want: Vec<f64> = h
            .iter()
            .zip(delta.iter())
            .map(|(&a, &b)| a as f64 * 2f64.powi(-20) + b as f64 * 2f64.powi(-24))
            .collect();
        let k2 = residual_add(&mut h, k_res, &delta, 24);
        for (i, w) in want.iter().enumerate() {
            let got = h[i] as f64 * 2f64.powi(-k2);
            assert!((got - w).abs() <= 1e-4 * w.abs().max(1e-6), "{got} vs {w}");
        }
    }

    #[test]
    fn residual_renorm_bounds_magnitude() {
        for shift in 0..40u32 {
            let mut h: Vec<i64> = vec![1 << shift, -(1 << shift) / 3, 1];
            let k = residual_renorm(&mut h, 0);
            let g = absmax(&h);
            assert!(
                g < (1 << RES_MAX_BITS) && (g >= (1 << RES_MIN_BITS) || g == 0),
                "shift {shift}: magnitude {g} out of band (k={k})"
            );
        }
    }
}
