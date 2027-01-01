//! Deterministic Q16 fixed-point math, and `exp`, `ln` and `log2` on `f32` without `libm`.
//!
//! The Q16 functions use integer operations only (`i32`/`i64`/`u32`/`u64`/`u128`), guaranteeing
//! bit-exact results across platforms, compilers, and CPU ISAs without `libm` or FMA drift.

/// Fractional bit shift for Q16 fixed-point values (`1.0 == 1 << 16`).
pub const FP_SHIFT: u32 = 16;
/// Unit constant `1.0` in Q16 fixed-point representation.
pub const FP_ONE: i32 = 1 << FP_SHIFT;
const FP_ONE_I64: i64 = 1i64 << FP_SHIFT;

// Degree-4 Horner coefficients for 2^(-r / 65536) * 2^30 on r in [0, 65535].
const EXP2_NEG_COEFFS_Q30: [i64; 5] = [
    1_073_741_824,
    -744_172_642,
    257_129_627,
    -57_175_765,
    7_347_868,
];

// Degree-4 Horner coefficients for log2(1 + t / 65536) * 2^24 on t in [0, 65535].
const LOG2_COEFFS_Q24: [i64; 5] = [24_188_388, -11_874_413, 6_917_988, -3_193_023, 738_276];

// Odd degree-5 Horner coefficients for sin((pi/2) * t / 65536) * 2^24 on t in [0, 65536].
const SIN_Q1_COEFFS_Q24: [i64; 3] = [26_345_880, -10_772_769, 1_204_105];

// Carry-free multiplier packing byte-equality bits {0, 8, 16, 24, 32, 40} into bits 40..45.
#[cfg(test)]
const SWAR_PACK_MULT: u64 = 0x0000_0102_0408_1020;

/// Exact integer square root `floor(sqrt(n))` via deterministic Newton iteration.
#[inline]
pub fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let shift = (64 - n.leading_zeros() + 1) >> 1;
    let mut x = 1u64 << shift;
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Computes `round(2^(x_q16 / 65536) * 2^30)` for `x_q16 <= 0` (max error `< 3e-6`).
///
/// Values `x_q16 >= 0` clamp to `1 << 30`, and values below `-30 * 65536` underflow to `0`.
#[inline(always)]
pub fn exp2_neg_q16_to_q30(x_q16: i32) -> u32 {
    if x_q16 >= 0 {
        return 1u32 << 30;
    }
    let u = (-i64::from(x_q16)) as u64;
    if u > (30u64 << 16) {
        return 0;
    }
    let k = (u >> 16) as u32;
    let r = (u & 0xFFFF) as i64;

    let mut p = EXP2_NEG_COEFFS_Q30[4];
    p = EXP2_NEG_COEFFS_Q30[3] + ((p * r) >> 16);
    p = EXP2_NEG_COEFFS_Q30[2] + ((p * r) >> 16);
    p = EXP2_NEG_COEFFS_Q30[1] + ((p * r) >> 16);
    p = EXP2_NEG_COEFFS_Q30[0] + ((p * r) >> 16);
    (p.max(0) as u32) >> k
}

/// Computes `round(2^(x_q16 / 65536) * 65536)` for `x_q16 >= 0`, saturating to `u64::MAX`.
#[cfg(test)]
#[inline]
pub fn exp2_pos_q16_to_q16(x_q16: u32) -> u64 {
    let k = x_q16 >> 16;
    if k >= 48 {
        return u64::MAX;
    }
    let rem = (x_q16 & 0xFFFF) as i32;
    if rem == 0 {
        return 1u64 << (16 + k);
    }
    // Evaluate in u128 because `k` in 33..=47 shifts past 64 bits before dividing by 2^14.
    let neg_q30 = u128::from(exp2_neg_q16_to_q30(rem - FP_ONE));
    (((neg_q30 << (k + 1)) + (1u128 << 13)) >> 14).min(u128::from(u64::MAX)) as u64
}

/// Computes `log2(v)` in Q16 fixed-point for `v > 0` (error `< 5e-5` bit).
///
/// Returns `i32::MIN` when `v == 0`.
#[inline(always)]
pub fn log2_u128_q16(v: u128) -> i32 {
    if v == 0 {
        return i32::MIN;
    }
    let b = 127 - v.leading_zeros();
    let t = if b >= 16 {
        ((v >> (b - 16)) as i64) & 0xFFFF
    } else {
        ((v << (16 - b)) as i64) & 0xFFFF
    };

    let mut p = LOG2_COEFFS_Q24[4];
    p = LOG2_COEFFS_Q24[3] + ((p * t) >> 16);
    p = LOG2_COEFFS_Q24[2] + ((p * t) >> 16);
    p = LOG2_COEFFS_Q24[1] + ((p * t) >> 16);
    p = (LOG2_COEFFS_Q24[0] + ((p * t) >> 16)) * t;
    let frac_q16 = ((p + (1 << 23)) >> 24) as i32;
    ((b as i32) << 16) + frac_q16
}

/// Computes `log2(v)` in Q16 fixed-point for 64-bit integers (`i32::MIN` when `v == 0`).
#[cfg(test)]
#[inline(always)]
pub fn log2_u64_q16(v: u64) -> i32 {
    log2_u128_q16(u128::from(v))
}

/// Deterministic Q16 `(sin, cos)` where `phase_q16` encodes `angle / (pi / 2)` in Q16.
#[inline]
pub fn sin_cos_quadrant_q16(phase_q16: u32) -> (i32, i32) {
    #[inline(always)]
    fn sin_q1(t: i64) -> i32 {
        let t2 = (t * t) >> 16;
        let mut p = SIN_Q1_COEFFS_Q24[1] + ((SIN_Q1_COEFFS_Q24[2] * t2) >> 16);
        p = SIN_Q1_COEFFS_Q24[0] + ((p * t2) >> 16);
        (((p * t) + (1 << 23)) >> 24) as i32
    }

    let quad = (phase_q16 >> 16) & 3;
    let u = i64::from(phase_q16 & 0xFFFF);
    let s_u = sin_q1(u);
    let c_u = sin_q1(FP_ONE_I64 - u);
    match quad {
        0 => (s_u, c_u),
        1 => (c_u, -s_u),
        2 => (-s_u, -c_u),
        _ => (-c_u, s_u),
    }
}

/// Deterministic pure-Rust `exp(x)` for `f32` without `libm` (`expf`, `rintf`, or `fmaf`).
/// Uses minimax Cody-Waite/polynomial constants from Stephen L. Moshier's Cephes `expf` via
/// Julien Pommier's `sse_mathfun.h` (Zlib License).
#[inline(always)]
pub fn exp_f32_det(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() {
            x
        } else if x > 0.0 {
            f32::INFINITY
        } else {
            0.0
        };
    }
    let x = x.clamp(-87.0, 87.0);
    let z = x * core::f32::consts::LOG2_E;
    let ki = (z + if z >= 0.0 { 0.5 } else { -0.5 }) as i32;
    let fx = ki as f32;
    let r = (x - fx * 0.6933594) + fx * 2.1219444e-4;
    let mut y = 1.9875691e-4f32;
    y = y * r + 1.3981999e-3;
    y = y * r + 8.333452e-3;
    y = y * r + 4.1665796e-2;
    y = y * r + 1.6666666e-1;
    y = y * r + 0.5;
    y = y * (r * r) + r + 1.0;
    let e = ((ki + 127) << 23) as u32;
    y * f32::from_bits(e)
}

#[inline(always)]
fn decompose_log_f32(mut x: f32) -> (i32, f32) {
    let mut e_adj = 0i32;
    if x < f32::from_bits(0x0080_0000) {
        x *= f32::from_bits(0x4B80_0000);
        e_adj = -24;
    }
    let bits = x.to_bits();
    let mut e = (((bits >> 23) & 0xFF) as i32) - 127 + e_adj;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000);
    if m >= core::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0)))));
    (e, poly)
}

/// Deterministic pure-Rust `ln(x)` for `f32` without `libm` (`logf`).
#[inline(always)]
pub fn ln_f32_det(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (e, poly) = decompose_log_f32(x);
    (e as f32) * core::f32::consts::LN_2 + poly
}

/// Deterministic pure-Rust `log2(x)` for `f32` without `libm` (`log2f`).
#[inline(always)]
pub fn log2_f32_det(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (e, poly) = decompose_log_f32(x);
    (e as f32) + poly * core::f32::consts::LOG2_E
}

/// Carry-free 6-byte SWAR equality test returning a 6-bit mask masked by `valid_mask`.
///
/// Bit `d` (`0 <= d < 6`) is set iff byte `d` of `a_le` equals byte `d` of `b_le` and bit `d`
/// is enabled in `valid_mask`.
#[cfg(test)]
#[inline(always)]
pub fn swar_eq6_mask(a_le: u64, b_le: u64, valid_mask: u32) -> usize {
    let diff = a_le ^ b_le;
    let non_zero_msb =
        (((diff & 0x7F7F_7F7F_7F7F_7F7F).wrapping_add(0x7F7F_7F7F_7F7F_7F7F)) | diff)
            & 0x8080_8080_8080_8080;
    let z = ((!non_zero_msb) >> 7) & 0x0001_0101_0101_0101;
    (((z.wrapping_mul(SWAR_PACK_MULT) >> 40) as u32) & valid_mask & 0x3F) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp2_neg_q16_boundaries_and_accuracy() {
        assert_eq!(exp2_neg_q16_to_q30(0), 1u32 << 30);
        assert_eq!(exp2_neg_q16_to_q30(100), 1u32 << 30);
        assert_eq!(exp2_neg_q16_to_q30(i32::MIN), 0);
        assert_eq!(exp2_neg_q16_to_q30(-(30 << 16)), 1);
        assert_eq!(exp2_neg_q16_to_q30(-(30 << 16) - 1), 0);

        let mut max_err = 0.0_f64;
        for step in 0..=4096i64 {
            let x_q16 = -(((step * (20 << 16)) / 4096) as i32);
            let got = f64::from(exp2_neg_q16_to_q30(x_q16)) / f64::from(1u32 << 30);
            let expected = (f64::from(x_q16) / f64::from(FP_ONE)).exp2();
            max_err = max_err.max((got - expected).abs());
        }
        assert!(max_err < 3.5e-6, "exp2_neg max error {max_err}");
    }

    #[test]
    fn exp2_pos_q16_no_overflow_for_k_ge_33() {
        for k in [0u32, 1, 16, 32, 33, 34, 40, 47] {
            for rem in [0u32, 1, 0x8000, 0xFFFF] {
                let x_q16 = (k << 16) | rem;
                let got = exp2_pos_q16_to_q16(x_q16);
                let expected = ((f64::from(x_q16) / f64::from(FP_ONE)).exp2()) * 65536.0;
                let rel_err = ((got as f64) - expected).abs() / expected;
                assert!(
                    rel_err < 1e-5,
                    "k={k} rem={rem}: got={got} expected={expected} rel_err={rel_err}"
                );
            }
        }
        for sat_k in [48u32, 60, 100, u32::MAX >> 16] {
            assert_eq!(exp2_pos_q16_to_q16(sat_k << 16), u64::MAX);
        }
        assert_eq!(exp2_pos_q16_to_q16(u32::MAX), u64::MAX);
    }

    #[test]
    fn log2_u128_handles_zero_and_full_range() {
        assert_eq!(log2_u128_q16(0), i32::MIN);
        assert_eq!(log2_u64_q16(0), i32::MIN);

        for b in 0..128u32 {
            assert_eq!(log2_u128_q16(1u128 << b), (b as i32) << 16);
        }

        let mut max_err = 0.0_f64;
        for b in 0..120u32 {
            for frac in [0u128, 1, 17, 32_768, 65_535] {
                let v = (1u128 << b).saturating_add(if b >= 16 { frac << (b - 16) } else { frac >> (16 - b) });
                if v == 0 {
                    continue;
                }
                let got = f64::from(log2_u128_q16(v)) / f64::from(FP_ONE);
                let expected = (v as f64).log2();
                max_err = max_err.max((got - expected).abs());
            }
        }
        assert!(max_err < 5e-5, "log2 max error {max_err}");
    }

    #[test]
    fn sin_cos_quadrant_accuracy_and_exact_axes() {
        assert_eq!(sin_cos_quadrant_q16(0), (0, FP_ONE));
        assert_eq!(sin_cos_quadrant_q16(1 << 16), (FP_ONE, 0));
        assert_eq!(sin_cos_quadrant_q16(2 << 16), (0, -FP_ONE));
        assert_eq!(sin_cos_quadrant_q16(3 << 16), (-FP_ONE, 0));

        let mut max_err = 0.0_f64;
        for step in 0..1024u32 {
            let phase_q16 = step << 8;
            let (s, c) = sin_cos_quadrant_q16(phase_q16);
            let angle = (f64::from(phase_q16) / f64::from(FP_ONE)) * std::f64::consts::FRAC_PI_2;
            let s_err = (f64::from(s) / f64::from(FP_ONE) - angle.sin()).abs();
            let c_err = (f64::from(c) / f64::from(FP_ONE) - angle.cos()).abs();
            max_err = max_err.max(s_err).max(c_err);
        }
        assert!(max_err < 2e-4, "sin/cos max error {max_err}");
    }

    #[test]
    fn isqrt_u64_and_swar_eq6_parity() {
        assert_eq!(isqrt_u64(0), 0);
        assert_eq!(isqrt_u64(1), 1);
        assert_eq!(isqrt_u64(2), 1);
        assert_eq!(isqrt_u64(3), 1);
        assert_eq!(isqrt_u64(4), 2);
        assert_eq!(isqrt_u64(u64::MAX), u64::from(u32::MAX));
        for base in [10u64, 1_000_000, u64::from(u32::MAX) - 1] {
            let sq = base * base;
            assert_eq!(isqrt_u64(sq - 1), base - 1);
            assert_eq!(isqrt_u64(sq), base);
            assert_eq!(isqrt_u64(sq + 1), base);
        }

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..512 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let a = rng.to_le_bytes();
            let mut b = a;
            for (idx, byte) in b.iter_mut().enumerate() {
                if ((rng >> (idx * 5)) & 3) == 0 {
                    *byte ^= ((rng >> (idx * 7)) as u8) | 1;
                }
            }
            let valid = ((rng >> 16) as u32) & 0x3F;
            let got = swar_eq6_mask(u64::from_le_bytes(a), u64::from_le_bytes(b), valid);
            let mut expected = 0usize;
            for d in 0..6 {
                if ((valid >> d) & 1) != 0 && a[d] == b[d] {
                    expected |= 1usize << d;
                }
            }
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn det_f32_exp_ln_log2_accuracy_and_edges() {
        assert_eq!(exp_f32_det(0.0), 1.0);
        assert!(exp_f32_det(f32::NAN).is_nan());
        assert_eq!(exp_f32_det(f32::INFINITY), f32::INFINITY);
        assert_eq!(exp_f32_det(f32::NEG_INFINITY), 0.0);

        let mut max_exp_rel = 0.0_f64;
        for step in -800..=800 {
            let x = (step as f32) * 0.1;
            let got = f64::from(exp_f32_det(x));
            let expected = f64::from(x).exp();
            let rel = (got - expected).abs() / expected;
            max_exp_rel = max_exp_rel.max(rel);
        }
        assert!(max_exp_rel < 2e-6, "exp_f32_det max rel err {max_exp_rel}");

        assert!(ln_f32_det(f32::NAN).is_nan());
        assert_eq!(ln_f32_det(0.0), f32::NEG_INFINITY);
        assert_eq!(ln_f32_det(-1.0), f32::NEG_INFINITY);
        assert_eq!(ln_f32_det(f32::INFINITY), f32::INFINITY);
        assert_eq!(ln_f32_det(1.0), 0.0);
        assert_eq!(log2_f32_det(1.0), 0.0);

        // Construct exact IEEE-754 2^p directly: libgcc __powisf2(2.0f, p) computes 1.0 / 2^|p|
        // and underflows to 0.0 for subnormal exponents p <= -128 on Linux.
        let pow2_f32 = |p: i32| -> f32 {
            debug_assert!((-149..=127).contains(&p));
            if p >= -126 {
                f32::from_bits(((p + 127) as u32) << 23)
            } else {
                f32::from_bits(1u32 << (p + 149))
            }
        };
        assert_eq!(pow2_f32(-149).to_bits(), 1);
        assert_eq!(pow2_f32(-126), f32::MIN_POSITIVE);
        assert_eq!(pow2_f32(0), 1.0);

        for p in -149..=127 {
            let v = pow2_f32(p);
            assert_eq!(log2_f32_det(v), p as f32, "exact power of two p={p}");
        }

        let mut max_ln_err = 0.0_f64;
        let mut max_log2_err = 0.0_f64;
        for exp in [-140i32, -80, -24, -10, -1, 0, 1, 10, 40, 100] {
            for k in 0..64 {
                let x = pow2_f32(exp) * (1.0 + (k as f32) / 64.0);
                let ln_got = f64::from(ln_f32_det(x));
                let ln_exp = f64::from(x).ln();
                max_ln_err = max_ln_err.max((ln_got - ln_exp).abs() / ln_exp.abs().max(1.0));

                let l2_got = f64::from(log2_f32_det(x));
                let l2_exp = f64::from(x).log2();
                max_log2_err = max_log2_err.max((l2_got - l2_exp).abs() / l2_exp.abs().max(1.0));
            }
        }
        assert!(max_ln_err < 2e-6, "ln_f32_det max err {max_ln_err}");
        assert!(max_log2_err < 2e-6, "log2_f32_det max err {max_log2_err}");
    }
}
