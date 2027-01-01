//! Deterministic transcendental functions: 8-lane AVX2+FMA forms and scalar twins that are
//! bit-identical to them, built only from exactly specified operations (`mul`, `fma`, `div`,
//! integer ops), never from the vendor-specific `rcp`/`rsqrt` estimates.
//!
//! The 8-lane forms exist when the build enables AVX2 and FMA.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
use core::arch::x86_64::*;

/// Integer seed for `rsqrt256_nr` / `rsqrt_scalar_nr` (`magic - (bits >> 1)`).
/// Constant from Chris Lomont (2003), "Fast Inverse Square Root".
const RSQRT_MAGIC: i32 = 0x5f37_5a86;

/// `e^x` per lane, for `x` clamped to `-87.0..=87.0`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
pub fn exp256(mut x: __m256) -> __m256 {
    // Stephen L. Moshier's Cephes `expf` constants (via Julien Pommier's `sse_mathfun.h`, Zlib License),
    // written as the shortest literals with the same f32 bits as the
    // original (e.g. 0.693359375 -> 0.6933594, 5.0000001201e-1 -> 0.5, LOG2_E).
    // SAFETY: the enclosing `#[cfg]` guarantees AVX2+FMA are enabled at compile time;
    // these are register-only intrinsics with no memory access.
    unsafe {
        x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(87.0));
        let fx = _mm256_round_ps(
            _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.6933594), x);
        x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.1219444e-4), x);
        let mut y = _mm256_set1_ps(1.9875691e-4);
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999e-3));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.333452e-3));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665796e-2));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666666e-1));
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(0.5));
        y = _mm256_add_ps(
            _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x),
            _mm256_set1_ps(1.0),
        );
        let e = _mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)),
            23,
        );
        _mm256_mul_ps(y, _mm256_castsi256_ps(e))
    }
}

/// `1 / (1 + e^-x)` per lane, for `x` clamped to `-30.0..=30.0`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
pub fn sigmoid256(mut x: __m256) -> __m256 {
    // SAFETY: the enclosing `#[cfg]` guarantees AVX2+FMA are enabled at compile time;
    // these are register-only intrinsics with no memory access.
    unsafe {
        let one = _mm256_set1_ps(1.0);
        x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-30.0)), _mm256_set1_ps(30.0));
        let d = _mm256_add_ps(one, exp256(_mm256_sub_ps(_mm256_setzero_ps(), x)));
        // Exact IEEE division (identical to `sigmoid_scalar`). `_mm256_rcp_ps` is an
        // approximation whose bits differ between Intel and AMD, which would break
        // cross-machine determinism.
        _mm256_div_ps(one, d)
    }
}

/// `1 / sqrt(v)` per lane, within 2 ulp for normal `v > 0`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
pub fn rsqrt256_nr(v: __m256) -> __m256 {
    // SAFETY: the enclosing `#[cfg]` guarantees AVX2+FMA are enabled at compile time;
    // these are register-only intrinsics with no memory access.
    unsafe {
        // Integer magic seed plus three Newton-Raphson steps, using only integer ops, `mul`
        // and `fma`, which are exactly specified and so bit-identical on every x86-64-v3 CPU.
        // `_mm256_rsqrt_ps` is an approximation whose bits differ between Intel and AMD, and
        // exact `vsqrtps` + `vdivps` cost about 4x more per vector in the Adam kernels.
        // Accuracy is within 2 ulp of `1 / sqrt(v)` for normal `v > 0`.
        let h = _mm256_mul_ps(v, _mm256_set1_ps(0.5));
        let three_halves = _mm256_set1_ps(1.5);
        let seed = _mm256_sub_epi32(
            _mm256_set1_epi32(RSQRT_MAGIC),
            _mm256_srli_epi32::<1>(_mm256_castps_si256(v)),
        );
        let mut y = _mm256_castsi256_ps(seed);
        y = _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(h, y), y, three_halves));
        y = _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(h, y), y, three_halves));
        _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(h, y), y, three_halves))
    }
}

/// Scalar counterpart of `rsqrt256_nr` using the identical integer seed and three FMA
/// Newton-Raphson steps, so scalar fallback and AVX2+FMA produce bit-identical Adam updates.
#[inline(always)]
pub fn rsqrt_scalar_nr(v: f32) -> f32 {
    let h = v * 0.5;
    let mut y = f32::from_bits(RSQRT_MAGIC.wrapping_sub((v.to_bits() >> 1) as i32) as u32);
    y *= (-(h * y)).mul_add(y, 1.5);
    y *= (-(h * y)).mul_add(y, 1.5);
    y * (-(h * y)).mul_add(y, 1.5)
}

/// `tanh(x)` per lane, as `2 * sigmoid(2x) - 1`.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
pub fn tanh256(x: __m256) -> __m256 {
    // SAFETY: the enclosing `#[cfg]` guarantees AVX2+FMA are enabled at compile time;
    // these are register-only intrinsics with no memory access.
    unsafe {
        _mm256_fmsub_ps(
            _mm256_set1_ps(2.0),
            sigmoid256(_mm256_add_ps(x, x)),
            _mm256_set1_ps(1.0),
        )
    }
}

/// `e^x` for `x` clamped to `-87.0..=87.0`: one lane of `exp256`.
#[inline(always)]
pub fn exp_scalar(x: f32) -> f32 {
    let mut x = x.clamp(-87.0, 87.0);
    // Same f32 constants (bit for bit) as `exp256`.
    let fx = (x * std::f32::consts::LOG2_E).round_ties_even();
    x = (-fx).mul_add(0.6933594, x);
    x = (-fx).mul_add(-2.1219444e-4, x);
    let mut y = 1.9875691e-4f32;
    y = y.mul_add(x, 1.3981999e-3);
    y = y.mul_add(x, 8.333452e-3);
    y = y.mul_add(x, 4.1665796e-2);
    y = y.mul_add(x, 1.6666666e-1);
    y = y.mul_add(x, 0.5);
    y = y.mul_add(x * x, x) + 1.0;
    let e = ((fx as i32) + 127) << 23;
    y * f32::from_bits(e as u32)
}

/// `1 / (1 + e^-x)` for `x` clamped to `-30.0..=30.0`: one lane of `sigmoid256`.
#[inline(always)]
pub fn sigmoid_scalar(x: f32) -> f32 {
    let x = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + exp_scalar(-x))
}

/// `tanh(x)`: one lane of `tanh256`.
#[inline(always)]
pub fn tanh_scalar(x: f32) -> f32 {
    2.0f32.mul_add(sigmoid_scalar(x + x), -1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    use crate::simd::testutil::Rng;

    #[test]
    fn scalar_functions_are_accurate() {
        let mut x = -20.0f32;
        while x < 20.0 {
            let e = f64::from(x).exp();
            assert!((f64::from(exp_scalar(x)) / e - 1.0).abs() < 1e-6, "exp({x})");
            let s = 1.0 / (1.0 + (-f64::from(x)).exp());
            assert!((f64::from(sigmoid_scalar(x)) - s).abs() < 1e-6, "sigmoid({x})");
            assert!((f64::from(tanh_scalar(x)) - f64::from(x).tanh()).abs() < 1e-6, "tanh({x})");
            x += 0.037;
        }
        let mut v = 1e-12f32;
        while v < 1e9 {
            let ulps = rsqrt_scalar_nr(v).to_bits().abs_diff((1.0 / v.sqrt()).to_bits());
            assert!(ulps <= 2, "rsqrt({v}) is {ulps} ulp off");
            v *= 1.01;
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    fn apply(f: fn(__m256) -> __m256, xs: &[f32; 8]) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        // SAFETY: both arrays hold exactly one 256-bit register.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), f(_mm256_loadu_ps(xs.as_ptr()))) };
        out
    }

    /// Every 8-lane form must match its scalar twin bit for bit, including saturated inputs.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn vector_forms_match_scalar_bit_for_bit() {
        type Pair = (&'static str, fn(__m256) -> __m256, fn(f32) -> f32, bool);
        let pairs: [Pair; 4] = [
            ("exp", exp256, exp_scalar, false),
            ("sigmoid", sigmoid256, sigmoid_scalar, false),
            ("tanh", tanh256, tanh_scalar, false),
            ("rsqrt", rsqrt256_nr, rsqrt_scalar_nr, true),
        ];
        let mut rng = Rng(0x5eed_0002);
        for round in 0..20_000 {
            for (name, vector, scalar, positive) in pairs {
                let scale = [1e-3, 1.0, 40.0, 200.0][round % 4];
                let mut xs: [f32; 8] = std::array::from_fn(|_| rng.f32(scale));
                if round % 97 == 0 {
                    xs = [-87.0, 87.0, -30.0, 30.0, 0.0, -0.0, 1e-30, -1e30];
                }
                if positive {
                    xs = xs.map(|x| x.abs().clamp(1e-12, 1e9));
                }
                for (got, x) in apply(vector, &xs).iter().zip(xs) {
                    assert_eq!(got.to_bits(), scalar(x).to_bits(), "{name}({x})");
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    #[test]
    fn no_approximate_reciprocal_intrinsics() {
        // Every file that holds predictor vector code; a new one belongs in this list.
        let sources = [
            include_str!("mod.rs"),
            include_str!("math.rs"),
            include_str!("reduce.rs"),
            include_str!("dense.rs"),
            include_str!("packed.rs"),
            include_str!("int.rs"),
            include_str!("../../../uz-models/src/cm/lstm.rs"),
        ];
        // The needles are assembled at run time so this test does not match itself.
        for op in ["rcp", "rsqrt"] {
            for needle in [format!("_mm256_{op}_ps("), format!("_mm_{op}_ps(")] {
                let uses: usize = sources.iter().map(|src| src.matches(needle.as_str()).count()).sum();
                assert_eq!(uses, 0, "`{needle}` is not deterministic");
            }
        }
    }
}
