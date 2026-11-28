//! Canonical integer primitives — THE single arithmetic semantics for the whole
//! numerical path. Every operator uses these; no bare `/`, `>>`, `%` or float
//! rounding appears anywhere else between input ids and i32 logits.
//!
//! Rounding policy (frozen — changing any of these changes every hash)
//! -------------------------------------------------------------------
//! * [`floor_div`]         — floor division (rounds toward -inf), NOT Rust's
//!                           truncating `/`. Documented and tested for a < 0.
//! * [`round_half_away`]   — round-to-nearest, ties away from zero. The global
//!                           rule wherever a non-power-of-two divisor appears.
//! * [`rshift_round`]      — `(a + (1 << (k-1))) >> k`: round-to-nearest with
//!                           ties toward +inf. The rule for every power-of-two
//!                           rescale (the common path). Differs from
//!                           `round_half_away` only on negative exact halves;
//!                           both are total and deterministic.
//! * [`ashr`]              — arithmetic right shift == floor(a / 2^k).
//!
//! Why any of this matters: integer `+` and `*` are exactly associative and
//! commutative, so a sum computed in ANY order — SIMD lanes, rayon threads, a
//! different ISA — yields identical bits. The only way to lose that is to let a
//! rounding decision depend on evaluation order, which is precisely what these
//! primitives make impossible: every rounding site is a pure function of values
//! that are themselves order-independent.

/// Floor division: rounds toward -infinity (Rust's `/` truncates toward zero).
///
/// `floor_div(-7, 2) == -4`, `floor_div(7, 2) == 3`, `floor_div(-8, 2) == -4`.
/// Defined for any nonzero `b`, including negative divisors — DI-Exp divides by
/// a negative step.
#[inline]
pub fn floor_div(a: i64, b: i64) -> i64 {
    debug_assert!(b != 0, "floor_div by zero");
    let q = a / b;
    if a % b != 0 && (a < 0) != (b < 0) {
        q - 1
    } else {
        q
    }
}

/// Round-to-nearest division, ties away from zero. Requires `b > 0`.
///
/// `round_half_away(3, 2) == 2`, `round_half_away(-3, 2) == -2`,
/// `round_half_away(5, 4) == 1`, `round_half_away(-5, 4) == -1`.
#[inline]
pub fn round_half_away(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0, "round_half_away requires b > 0, got {b}");
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// Arithmetic right shift by `k >= 0` == `floor(a / 2^k)`.
///
/// `ashr(-7, 1) == -4` (floors toward -inf), `ashr(7, 1) == 3`.
#[inline]
pub fn ashr(a: i64, k: u32) -> i64 {
    debug_assert!(k < 64, "shift {k} out of range");
    a >> k
}

/// Left shift by `k >= 0`. The caller owns the overflow headroom.
#[inline]
pub fn lshift(a: i64, k: u32) -> i64 {
    debug_assert!(k < 64, "shift {k} out of range");
    a << k
}

/// Right shift with round-to-nearest, ties toward +inf: `(a + (1 << (k-1))) >> k`.
/// `k == 0` returns `a` unchanged.
#[inline]
pub fn rshift_round(a: i64, k: u32) -> i64 {
    if k == 0 {
        return a;
    }
    debug_assert!(k < 63, "shift {k} out of range");
    ashr(a + (1i64 << (k - 1)), k)
}

/// Rescale by a signed power of two: returns `round(a / 2^e)`.
/// `e > 0` rounds (via [`rshift_round`]); `e <= 0` is an exact left shift.
#[inline]
pub fn shift_round(a: i64, e: i32) -> i64 {
    if e >= 0 {
        rshift_round(a, e as u32)
    } else {
        lshift(a, (-e) as u32)
    }
}

/// Saturating cast to i8: clamp to [-128, 127].
#[inline]
pub fn clamp_i8(a: i64) -> i8 {
    a.clamp(-128, 127) as i8
}

/// Saturating cast to the symmetric int8 range [-127, 127] (used for weights and
/// activations so that negating a tensor is exactly representable).
#[inline]
pub fn clamp_i8_sym(a: i64) -> i8 {
    a.clamp(-127, 127) as i8
}

/// Saturating cast to i32.
#[inline]
pub fn clamp_i32(a: i64) -> i32 {
    a.clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// `floor(log2(a))` for `a >= 1` (position of the most significant set bit).
/// `ilog2_floor(1) == 0`.
#[inline]
pub fn ilog2_floor(a: i64) -> u32 {
    debug_assert!(a >= 1, "ilog2_floor requires a >= 1, got {a}");
    63 - a.leading_zeros()
}

/// Integer square root `floor(sqrt(a))` for `a >= 0`, by the bitwise
/// check method (I-LLM Algorithm 4's I-SQRT). Valid over the whole
/// non-negative i64 range; hand-rolled rather than `u64::isqrt` so the
/// algorithm — and therefore every bit downstream — is pinned by this file
/// and not by the toolchain version.
pub fn isqrt(a: i64) -> i64 {
    debug_assert!(a >= 0, "isqrt requires a >= 0, got {a}");
    let mut x = a;
    let mut c: i64 = 0;
    let mut d: i64 = 1 << 62;
    while d > x {
        d >>= 2;
    }
    while d != 0 {
        if x >= c + d {
            x -= c + d;
            c = (c >> 1) + d;
        } else {
            c >>= 1;
        }
        d >>= 2;
    }
    c
}

/// Exact max of |v| over a slice, as i64 (order-independent by nature).
#[inline]
pub fn absmax(v: &[i64]) -> i64 {
    v.iter().fold(0i64, |m, &x| {
        let a = x.unsigned_abs() as i64;
        if a > m {
            a
        } else {
            m
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_div_rounds_toward_neg_inf() {
        assert_eq!(floor_div(7, 2), 3);
        assert_eq!(floor_div(-7, 2), -4);
        assert_eq!(floor_div(-8, 2), -4);
        assert_eq!(floor_div(8, 2), 4);
        assert_eq!(floor_div(-1, 4), -1);
        assert_eq!(floor_div(0, 4), 0);
        // matches the mathematical definition on a sweep, both signs of b
        for a in -200i64..200 {
            for b in -17i64..17 {
                if b == 0 {
                    continue;
                }
                let want = (a as f64 / b as f64).floor() as i64;
                assert_eq!(floor_div(a, b), want, "floor_div({a},{b})");
            }
        }
    }

    #[test]
    fn floor_div_negative_divisor_is_exact_for_di_exp() {
        // DI-Exp's `q = floor(x / t)` with x <= 0 and t < 0: the quotient is
        // non-negative, and the remainder `x - q*t` must land in (t, 0].
        for x in -1000i64..=0 {
            for t in [-1i64, -7, -64, -997] {
                let q = floor_div(x, t);
                let r = x - q * t;
                assert!(q >= 0, "x={x} t={t} q={q}");
                assert!(r > t && r <= 0, "x={x} t={t} r={r}");
            }
        }
    }

    #[test]
    fn round_half_away_ties_away_from_zero() {
        assert_eq!(round_half_away(3, 2), 2);
        assert_eq!(round_half_away(-3, 2), -2);
        assert_eq!(round_half_away(1, 2), 1);
        assert_eq!(round_half_away(-1, 2), -1);
        assert_eq!(round_half_away(5, 4), 1);
        assert_eq!(round_half_away(-5, 4), -1);
        assert_eq!(round_half_away(6, 4), 2); // 1.5 -> 2
        assert_eq!(round_half_away(-6, 4), -2);
        // antisymmetry is the defining property (ties away from zero)
        for a in -500i64..500 {
            for b in 1i64..13 {
                assert_eq!(round_half_away(-a, b), -round_half_away(a, b));
            }
        }
    }

    #[test]
    fn ashr_floors() {
        assert_eq!(ashr(7, 1), 3);
        assert_eq!(ashr(-7, 1), -4);
        assert_eq!(ashr(-1, 3), -1);
        for a in -300i64..300 {
            for k in 0u32..6 {
                assert_eq!(ashr(a, k), floor_div(a, 1 << k));
            }
        }
    }

    #[test]
    fn rshift_round_formula_and_identity() {
        assert_eq!(rshift_round(5, 0), 5);
        assert_eq!(rshift_round(5, 1), 3); // 2.5 -> ties toward +inf
        assert_eq!(rshift_round(-5, 1), -2); // -2.5 -> ties toward +inf
        assert_eq!(rshift_round(6, 2), 2); // 1.5 -> 2
        for a in -300i64..300 {
            for k in 1u32..6 {
                assert_eq!(rshift_round(a, k), (a + (1 << (k - 1))) >> k);
            }
        }
    }

    #[test]
    fn shift_round_signed_exponent() {
        assert_eq!(shift_round(5, -3), 40);
        assert_eq!(shift_round(40, 3), 5);
        assert_eq!(shift_round(5, 0), 5);
    }

    #[test]
    fn clamps_saturate() {
        assert_eq!(clamp_i8(1000), 127);
        assert_eq!(clamp_i8(-1000), -128);
        assert_eq!(clamp_i8(-128), -128);
        assert_eq!(clamp_i8_sym(-1000), -127);
        assert_eq!(clamp_i8_sym(200), 127);
        assert_eq!(clamp_i32(i64::MAX), i32::MAX);
        assert_eq!(clamp_i32(i64::MIN), i32::MIN);
    }

    #[test]
    fn ilog2_floor_is_msb_position() {
        assert_eq!(ilog2_floor(1), 0);
        assert_eq!(ilog2_floor(2), 1);
        assert_eq!(ilog2_floor(3), 1);
        assert_eq!(ilog2_floor(4), 2);
        for a in 1i64..5000 {
            assert_eq!(ilog2_floor(a), (a as f64).log2().floor() as u32, "a={a}");
        }
        assert_eq!(ilog2_floor(i64::MAX), 62);
        assert_eq!(ilog2_floor(1 << 62), 62);
    }

    #[test]
    fn isqrt_exhaustive_and_boundaries() {
        for a in 0i64..20_000 {
            let r = isqrt(a);
            assert!(r * r <= a && (r + 1) * (r + 1) > a, "isqrt({a}) = {r}");
        }
        for &a in &[
            0i64,
            1,
            2,
            3,
            (1 << 31) - 1,
            1 << 31,
            (1 << 62) - 1,
            1 << 62,
            i64::MAX,
        ] {
            let r = isqrt(a);
            assert!(r.checked_mul(r).unwrap() <= a);
            assert!((r + 1).checked_mul(r + 1).map_or(true, |v| v > a));
        }
        // perfect squares are exact
        for r in 0i64..3000 {
            assert_eq!(isqrt(r * r), r);
            if r > 0 {
                assert_eq!(isqrt(r * r - 1), r - 1);
            }
        }
    }

    #[test]
    fn absmax_ignores_order() {
        let v = vec![3i64, -9, 7, -2];
        assert_eq!(absmax(&v), 9);
        let mut r = v.clone();
        r.reverse();
        assert_eq!(absmax(&r), 9);
        assert_eq!(absmax(&[]), 0);
    }
}
