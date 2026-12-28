//! Horizontal reductions of AVX2 registers.
//!
//! The `f32` reductions fix their summation order; scalar code that must stay bit-identical to
//! the SIMD kernels has to add the lanes in the order given in each function's documentation.

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

/// Sum of 8 `f32` lanes as `((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7))`.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum_f32x8(v: __m256) -> f32 {
    let mut s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// Wrapping sum of 8 `i32` lanes.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum_i32x8(v: __m256i) -> i32 {
    let mut s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
    _mm_cvtsi128_si32(s)
}

// The multi-register reductions transpose with unpacks instead of `vphaddd`, which is
// microcoded into the same shuffles plus overhead.

/// Wrapping sums of all lanes of `a` and of `b`.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum2_i32x8(a: __m256i, b: __m256i) -> (i32, i32) {
    let u = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let s = _mm_add_epi32(_mm256_castsi256_si128(u), _mm256_extracti128_si256(u, 1));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
    let both = _mm_cvtsi128_si64(s) as u64;
    (both as i32, (both >> 32) as i32)
}

/// Wrapping sums of all lanes of `a`, of `b` and of `c`.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum3_i32x8(a: __m256i, b: __m256i, c: __m256i) -> (i32, i32, i32) {
    let ab = _mm256_add_epi32(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b));
    let cc = _mm256_add_epi32(c, _mm256_shuffle_epi32::<0xB1>(c));
    let s = _mm256_add_epi32(_mm256_unpacklo_epi64(ab, cc), _mm256_unpackhi_epi64(ab, cc));
    let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    let both = _mm_cvtsi128_si64(s) as u64;
    (both as i32, (both >> 32) as i32, _mm_extract_epi32::<2>(s))
}

/// Lane `j` of the result is the wrapping sum of all lanes of the `j`-th argument.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum4_i32x8(s0: __m256i, s1: __m256i, s2: __m256i, s3: __m256i) -> __m128i {
    let u01 = _mm256_add_epi32(_mm256_unpacklo_epi32(s0, s1), _mm256_unpackhi_epi32(s0, s1));
    let u23 = _mm256_add_epi32(_mm256_unpacklo_epi32(s2, s3), _mm256_unpackhi_epi32(s2, s3));
    let s = _mm256_add_epi32(_mm256_unpacklo_epi64(u01, u23), _mm256_unpackhi_epi64(u01, u23));
    _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1))
}

/// The four lanes of `v`, in order.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn i32x4_lanes(v: __m128i) -> (i32, i32, i32, i32) {
    let lo = _mm_cvtsi128_si64(v) as u64;
    let hi = _mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v)) as u64;
    (lo as i32, (lo >> 32) as i32, hi as i32, (hi >> 32) as i32)
}

/// Wrapping sums of the low and of the high four lanes.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub fn hsum_i32x8_halves(v: __m256i) -> (i32, i32) {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let u = _mm_add_epi32(_mm_unpacklo_epi32(lo, hi), _mm_unpackhi_epi32(lo, hi));
    let s = _mm_add_epi32(u, _mm_unpackhi_epi64(u, u));
    let both = _mm_cvtsi128_si64(s) as u64;
    (both as i32, (both >> 32) as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::testutil::Rng;

    #[target_feature(enable = "avx2")]
    fn check_all(rng: &mut Rng) {
        for _ in 0..200 {
            let f: [f32; 8] = std::array::from_fn(|_| rng.f32(1e3));
            let i: [[i32; 8]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| rng.next() as i32));
            // SAFETY: each array holds exactly one 256-bit register.
            let (fv, iv): (__m256, [__m256i; 4]) = unsafe {
                (
                    _mm256_loadu_ps(f.as_ptr()),
                    std::array::from_fn(|k| _mm256_loadu_si256(i[k].as_ptr().cast())),
                )
            };
            let want = ((f[0] + f[4]) + (f[2] + f[6])) + ((f[1] + f[5]) + (f[3] + f[7]));
            assert_eq!(hsum_f32x8(fv).to_bits(), want.to_bits());

            let sum = |a: &[i32]| a.iter().fold(0i32, |s, &x| s.wrapping_add(x));
            assert_eq!(hsum_i32x8(iv[0]), sum(&i[0]));
            assert_eq!(hsum_i32x8_halves(iv[0]), (sum(&i[0][..4]), sum(&i[0][4..])));

            let mut four = [0i32; 4];
            // SAFETY: `four` holds one 128-bit register.
            unsafe { _mm_storeu_si128(four.as_mut_ptr().cast(), hsum4_i32x8(iv[0], iv[1], iv[2], iv[3])) };
            assert_eq!(four, std::array::from_fn(|k| sum(&i[k])));
            assert_eq!(<[i32; 4]>::from(i32x4_lanes(hsum4_i32x8(iv[0], iv[1], iv[2], iv[3]))), four);
            assert_eq!(hsum2_i32x8(iv[0], iv[1]), (four[0], four[1]));
            assert_eq!(hsum3_i32x8(iv[0], iv[1], iv[2]), (four[0], four[1], four[2]));
        }
    }

    #[test]
    fn reductions_match_scalar() {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was just detected.
            unsafe { check_all(&mut Rng(0x5eed_0001)) };
        }
    }
}
