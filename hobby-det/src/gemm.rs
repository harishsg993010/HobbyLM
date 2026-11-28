//! Exact integer GEMM — the only place a "kernel" exists, and the only place
//! where two machines could conceivably disagree.
//!
//! They cannot. Every kernel here computes `sum_i a_i * b_i` over i8 operands
//! with i32 accumulation. Integer `+` is associative and commutative, so the
//! SIMD kernel (which sums 8 lanes in a different order), the scalar kernel
//! (4 interleaved accumulators), and a rayon split across any number of threads
//! all produce the same i32 — not "within tolerance", the same bits. That is
//! the whole reason this engine can promise cross-machine reproducibility,
//! and `--kernel scalar|simd` plus `RAYON_NUM_THREADS` make it checkable.
//!
//! Operand range invariant: every i8 on the numerical path lives in
//! `[-127, 127]` (see `intmath::clamp_i8_sym`). The AVX2 path depends on it —
//! `maddubs` sums two products into an i16, and 2*127*127 = 32258 < 32767, so
//! nothing saturates. A single -128 would silently break that, which is why no
//! producer in this crate ever emits one.

use rayon::prelude::*;

/// Which dot-product kernel to use. `Auto` picks the widest available at
/// runtime; the others are for the determinism demo and for tests that pin the
/// comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Auto,
    Scalar,
    Simd,
}

impl Kernel {
    pub fn parse(s: &str) -> Option<Kernel> {
        match s {
            "auto" => Some(Kernel::Auto),
            "scalar" => Some(Kernel::Scalar),
            "simd" => Some(Kernel::Simd),
            _ => None,
        }
    }

    /// The kernel actually used (resolves `Auto`, and degrades `Simd` to
    /// `Scalar` where the CPU cannot run it).
    pub fn resolve(self) -> Kernel {
        match self {
            Kernel::Scalar => Kernel::Scalar,
            _ => {
                if simd_available() {
                    Kernel::Simd
                } else {
                    Kernel::Scalar
                }
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self.resolve() {
            Kernel::Simd => "simd(avx2)",
            _ => "scalar",
        }
    }
}

#[inline]
pub fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Scalar i8xi8 -> i32 dot with four independent accumulators (breaks the
/// serial dependency chain without changing the value: integer addition is
/// associative, so any grouping is the same number).
#[inline]
pub fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let (mut s0, mut s1, mut s2, mut s3) = (0i32, 0i32, 0i32, 0i32);
    let main = n - n % 4;
    let mut i = 0;
    while i < main {
        s0 += a[i] as i32 * b[i] as i32;
        s1 += a[i + 1] as i32 * b[i + 1] as i32;
        s2 += a[i + 2] as i32 * b[i + 2] as i32;
        s3 += a[i + 3] as i32 * b[i + 3] as i32;
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] as i32 * b[i] as i32;
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    let mut i = 0;
    while i + 32 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        // signed*signed via maddubs: |a| (unsigned) x (b * sign(a)) (signed)
        let abs_a = _mm256_sign_epi8(va, va);
        let sb = _mm256_sign_epi8(vb, va);
        let p16 = _mm256_maddubs_epi16(abs_a, sb); // exact: |products| <= 2*127^2
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
        i += 32;
    }
    // horizontal sum of 8 i32 lanes (exact in any order)
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256(acc, 1);
    let s128 = _mm_add_epi32(lo, hi);
    let s64 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0b01_00_11_10));
    let s32 = _mm_add_epi32(s64, _mm_shuffle_epi32(s64, 0b00_00_00_01));
    let mut s = _mm_cvtsi128_si32(s32);
    while i < n {
        s += a[i] as i32 * b[i] as i32;
        i += 1;
    }
    s
}

/// Exact i8xi8 -> i32 dot product.
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8], kern: Kernel) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if kern != Kernel::Scalar && simd_available() {
            return unsafe { dot_i8_avx2(a, b) };
        }
    }
    let _ = kern;
    dot_i8_scalar(a, b)
}

/// `out[o] = sum_i w[o*in + i] * x[i]`, w is (out, in) row-major.
///
/// Parallel over output rows: rows are independent, so the thread count is
/// invisible in the result by construction (not merely "in practice").
pub fn matvec_i8(w: &[i8], x: &[i8], out: &mut [i32], kern: Kernel) {
    let in_ = x.len();
    assert_eq!(w.len(), out.len() * in_, "weight is not ({}, {in_})", out.len());
    if out.len() >= 32 {
        out.par_iter_mut().enumerate().for_each(|(o, y)| {
            *y = dot_i8(&w[o * in_..o * in_ + in_], x, kern);
        });
    } else {
        for (o, y) in out.iter_mut().enumerate() {
            *y = dot_i8(&w[o * in_..o * in_ + in_], x, kern);
        }
    }
}

/// Batched: `x` is (tn, in) row-major, `out` is (tn, out_n) row-major.
///
/// Computed column-major internally so each weight row is read from RAM once
/// and reused across all `tn` activation rows. Purely a memory-traffic
/// decision — the arithmetic per output element is identical to `matvec_i8`,
/// which is exactly why prefilling `tn` tokens at once and decoding them one
/// at a time give the same bits.
pub fn matmul_i8(w: &[i8], x: &[i8], out: &mut [i32], tn: usize, in_: usize, out_n: usize, kern: Kernel) {
    // real asserts, not debug_asserts: a transposed shape here is the single
    // easiest way to silently compute the wrong thing, and the check costs one
    // comparison per GEMM call
    assert_eq!(w.len(), out_n * in_, "weight is not ({out_n}, {in_})");
    assert_eq!(x.len(), tn * in_, "input is not ({tn}, {in_})");
    assert_eq!(out.len(), tn * out_n, "output is not ({tn}, {out_n})");
    if tn == 1 {
        matvec_i8(w, x, out, kern);
        return;
    }
    let mut yt = vec![0i32; out_n * tn]; // (out_n, tn)
    yt.par_chunks_mut(tn).enumerate().for_each(|(o, row)| {
        let wr = &w[o * in_..o * in_ + in_];
        for (t, y) in row.iter_mut().enumerate() {
            *y = dot_i8(wr, &x[t * in_..t * in_ + in_], kern);
        }
    });
    for o in 0..out_n {
        let row = &yt[o * tn..o * tn + tn];
        for (t, &v) in row.iter().enumerate() {
            out[t * out_n + o] = v;
        }
    }
}

/// Exact i32 x i16 -> i64 matvec, used only for the MoE router.
///
/// The router decides WHICH experts run, so a one-ulp wobble there is not a
/// small error — it swaps an entire feed-forward network. It gets the
/// un-quantized (i32, fixed-point) normalized activation and 16-bit weights,
/// and accumulates in i64. Cost is negligible (n_experts x d_model) and it
/// keeps integer routing as close to the float router's decisions as possible.
pub fn matvec_i32xi16(w: &[i16], x: &[i32], out: &mut [i64]) {
    let in_ = x.len();
    debug_assert_eq!(w.len(), out.len() * in_);
    for (o, y) in out.iter_mut().enumerate() {
        let wr = &w[o * in_..o * in_ + in_];
        let mut s: i64 = 0;
        for (&wv, &xv) in wr.iter().zip(x.iter()) {
            s += wv as i64 * xv as i64;
        }
        *y = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> i64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as i64) - (1 << 30)
    }

    fn rand_i8(n: usize, seed: u64) -> Vec<i8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                let v = lcg(&mut s).rem_euclid(255) - 127;
                v.clamp(-127, 127) as i8
            })
            .collect()
    }

    #[test]
    fn scalar_dot_matches_naive() {
        for n in [0usize, 1, 3, 7, 32, 33, 128, 320, 768] {
            let a = rand_i8(n, 1 + n as u64);
            let b = rand_i8(n, 99 + n as u64);
            let want: i32 = a.iter().zip(b.iter()).map(|(&x, &y)| x as i32 * y as i32).sum();
            assert_eq!(dot_i8_scalar(&a, &b), want, "n={n}");
        }
    }

    #[test]
    fn simd_dot_is_bit_identical_to_scalar() {
        if !simd_available() {
            eprintln!("no avx2 on this host; scalar path only");
            return;
        }
        for n in [1usize, 31, 32, 33, 64, 96, 128, 320, 767, 768, 2304] {
            for seed in [1u64, 7, 12345] {
                let a = rand_i8(n, seed);
                let b = rand_i8(n, seed * 31 + 5);
                let s = dot_i8_scalar(&a, &b);
                let v = dot_i8(&a, &b, Kernel::Simd);
                assert_eq!(s, v, "n={n} seed={seed}: simd != scalar");
            }
        }
    }

    #[test]
    fn simd_extremes_do_not_saturate() {
        // the worst case for the maddubs trick: every operand at the range end
        let n = 2304;
        let a = vec![127i8; n];
        let b = vec![-127i8; n];
        assert_eq!(dot_i8(&a, &b, Kernel::Simd), -(127 * 127 * n as i32));
        assert_eq!(dot_i8_scalar(&a, &b), -(127 * 127 * n as i32));
        let c: Vec<i8> = (0..n).map(|i| if i % 2 == 0 { 127 } else { -127 }).collect();
        assert_eq!(dot_i8(&c, &c, Kernel::Simd), dot_i8_scalar(&c, &c));
    }

    #[test]
    fn matvec_matches_matmul_rowwise() {
        let (out_n, in_, tn) = (64usize, 128usize, 5usize);
        let w = rand_i8(out_n * in_, 3);
        let x = rand_i8(tn * in_, 17);
        let mut batched = vec![0i32; tn * out_n];
        matmul_i8(&w, &x, &mut batched, tn, in_, out_n, Kernel::Auto);
        for t in 0..tn {
            let mut one = vec![0i32; out_n];
            matvec_i8(&w, &x[t * in_..t * in_ + in_], &mut one, Kernel::Auto);
            assert_eq!(&batched[t * out_n..t * out_n + out_n], &one[..], "row {t}");
        }
    }

    #[test]
    fn kernels_agree_on_a_whole_matmul() {
        let (out_n, in_, tn) = (96usize, 320usize, 7usize);
        let w = rand_i8(out_n * in_, 11);
        let x = rand_i8(tn * in_, 23);
        let mut a = vec![0i32; tn * out_n];
        let mut b = vec![0i32; tn * out_n];
        matmul_i8(&w, &x, &mut a, tn, in_, out_n, Kernel::Scalar);
        matmul_i8(&w, &x, &mut b, tn, in_, out_n, Kernel::Simd);
        assert_eq!(a, b);
    }

    #[test]
    fn router_matvec_exact() {
        let (e, d) = (36usize, 768usize);
        let mut s = 5u64;
        let w: Vec<i16> = (0..e * d).map(|_| (lcg(&mut s) % 30000) as i16).collect();
        let x: Vec<i32> = (0..d).map(|_| (lcg(&mut s) % 1_000_000) as i32).collect();
        let mut out = vec![0i64; e];
        matvec_i32xi16(&w, &x, &mut out);
        for o in 0..e {
            let want: i64 = (0..d).map(|i| w[o * d + i] as i64 * x[i] as i64).sum();
            assert_eq!(out[o], want);
        }
    }
}
