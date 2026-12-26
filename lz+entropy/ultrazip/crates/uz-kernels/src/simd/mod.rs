//! Shared SIMD kernels, bit-exact between their AVX2 and scalar forms on finite inputs.
//! NaN, infinities and, for the quantizers, scaled values outside the `i32` range are outside
//! that contract: `cvtps2dq` and a Rust cast saturate them differently.
//!
//! - [`math`]: deterministic `exp`, `sigmoid`, `tanh`, `rsqrt` (8 lanes and scalar).
//! - [`reduce`]: horizontal sums.
//! - [`dense`]: `f32` dot products and `axpy` families.
//! - [`packed`]: block-packed matrix-vector products, their weight layouts and quantizers.
//! - [`int`]: `i16`/`i8` dot products.
//!
//! `dense`, `packed` and `int` expose safe slice functions and, in a `raw` submodule, the
//! same kernels on pointers for hot loops. They select AVX2+FMA at compile time
//! (`-C target-cpu=x86-64-v3`); the dispatch table below selects at run time instead.

pub mod dense;
pub mod int;
pub mod math;
pub mod packed;
pub mod reduce;

#[cfg(target_arch = "x86_64")]
use reduce::hsum_i32x8;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    _mm_loadu_si128, _mm256_add_epi32, _mm256_cvtepi8_epi16, _mm256_cvtepu8_epi16,
    _mm256_dpbusd_avx_epi32, _mm256_dpwssd_avx_epi32, _mm256_loadu_si256, _mm256_madd_epi16,
    _mm256_setzero_si256,
};

/// Active SIMD dispatch tier detected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdLevel {
    Scalar = 0,
    Avx2 = 1,
    AvxVnni = 2,
}

/// Runtime CPU feature snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub level: SimdLevel,
    pub has_pclmulqdq: bool,
    pub has_fma: bool,
}

impl CpuFeatures {
    /// Probes runtime hardware and OS instruction support.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let avxvnni = std::arch::is_x86_feature_detected!("avxvnni");
            let level = if avx2 && avxvnni {
                SimdLevel::AvxVnni
            } else if avx2 {
                SimdLevel::Avx2
            } else {
                SimdLevel::Scalar
            };
            Self {
                level,
                has_pclmulqdq: std::arch::is_x86_feature_detected!("pclmulqdq"),
                has_fma: std::arch::is_x86_feature_detected!("fma"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                level: SimdLevel::Scalar,
                has_pclmulqdq: false,
                has_fma: false,
            }
        }
    }
}

type DotI16 = unsafe fn(&[i16], &[i16]) -> i32;
type DotI8U8 = unsafe fn(&[i8], &[u8]) -> i32;

/// Dispatch table binding runtime-selected SIMD kernels that guarantee bit-exact outputs.
#[derive(Debug, Clone, Copy)]
pub struct CpuKernelTable {
    pub features: CpuFeatures,
    dot_i16_fn: DotI16,
    dot_i8_u8_fn: DotI8U8,
}

impl CpuKernelTable {
    pub fn detect() -> Self {
        Self::from_detected(CpuFeatures::detect())
    }

    /// Requests a feature level, using the best supported level up to that request.
    pub fn for_level(features: CpuFeatures) -> Self {
        let detected = CpuFeatures::detect();
        Self::from_detected(CpuFeatures {
            level: features.level.min(detected.level),
            has_pclmulqdq: features.has_pclmulqdq && detected.has_pclmulqdq,
            has_fma: features.has_fma && detected.has_fma,
        })
    }

    fn from_detected(features: CpuFeatures) -> Self {
        let (dot_i16_fn, dot_i8_u8_fn): (DotI16, DotI8U8) = match features.level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::AvxVnni => (dot_i16_vnni, dot_i8_u8_vnni),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => (dot_i16_avx2, dot_i8_u8_avx2),
            _ => (dot_i16_scalar, dot_i8_u8_scalar),
        };
        Self {
            features,
            dot_i16_fn,
            dot_i8_u8_fn,
        }
    }

    /// Computes a wrapping `i16 * i16 -> i32` dot product.
    ///
    /// # Panics
    ///
    /// Panics if the input lengths differ.
    #[inline]
    pub fn dot_i16(&self, a: &[i16], b: &[i16]) -> i32 {
        // SAFETY: Construction binds the private pointer only to supported instructions.
        unsafe { (self.dot_i16_fn)(a, b) }
    }

    /// Computes a wrapping signed-byte by unsigned-byte dot product.
    ///
    /// # Panics
    ///
    /// Panics if the input lengths differ.
    #[inline]
    pub fn dot_i8_u8(&self, a: &[i8], b: &[u8]) -> i32 {
        // SAFETY: Construction binds the private pointer only to supported instructions.
        unsafe { (self.dot_i8_u8_fn)(a, b) }
    }
}

/// Pure scalar reference dot product with wrapping accumulation.
///
/// # Panics
///
/// Panics if the input lengths differ.
pub fn dot_i16_scalar(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i16 slice length mismatch");
    a.iter().zip(b).fold(0i32, |acc, (&x, &y)| {
        acc.wrapping_add(i32::from(x) * i32::from(y))
    })
}

/// Pure scalar signed-byte by unsigned-byte dot product with wrapping accumulation.
///
/// # Panics
///
/// Panics if the input lengths differ.
pub fn dot_i8_u8_scalar(a: &[i8], b: &[u8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_u8 slice length mismatch");
    a.iter().zip(b).fold(0i32, |acc, (&x, &y)| {
        acc.wrapping_add(i32::from(x) * i32::from(y))
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_i16_avx2(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i16 slice length mismatch");
    let (a_blocks, a_tail) = a.as_chunks::<16>();
    let (b_blocks, b_tail) = b.as_chunks::<16>();
    let mut sum = _mm256_setzero_si256();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        // SAFETY: Each block contains 32 readable bytes and unaligned loads are allowed.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            )
        };
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
    }
    hsum_i32x8(sum).wrapping_add(dot_i16_scalar(a_tail, b_tail))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
fn dot_i16_vnni(a: &[i16], b: &[i16]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i16 slice length mismatch");
    let (a_blocks, a_tail) = a.as_chunks::<16>();
    let (b_blocks, b_tail) = b.as_chunks::<16>();
    let mut sum = _mm256_setzero_si256();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        // SAFETY: Each block contains 32 readable bytes and unaligned loads are allowed.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            )
        };
        sum = _mm256_dpwssd_avx_epi32(sum, a, b);
    }
    hsum_i32x8(sum).wrapping_add(dot_i16_scalar(a_tail, b_tail))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_i8_u8_avx2(a: &[i8], b: &[u8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_u8 slice length mismatch");
    let (a_blocks, a_tail) = a.as_chunks::<16>();
    let (b_blocks, b_tail) = b.as_chunks::<16>();
    let mut sum = _mm256_setzero_si256();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        // SAFETY: Each block contains 16 readable bytes and unaligned loads are allowed.
        let (a, b) = unsafe {
            (
                _mm_loadu_si128(a.as_ptr().cast()),
                _mm_loadu_si128(b.as_ptr().cast()),
            )
        };
        // Widen first because vpmaddubsw saturates adjacent products at i16 limits.
        let a = _mm256_cvtepi8_epi16(a);
        let b = _mm256_cvtepu8_epi16(b);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
    }
    hsum_i32x8(sum).wrapping_add(dot_i8_u8_scalar(a_tail, b_tail))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
fn dot_i8_u8_vnni(a: &[i8], b: &[u8]) -> i32 {
    assert_eq!(a.len(), b.len(), "dot_i8_u8 slice length mismatch");
    let (a_blocks, a_tail) = a.as_chunks::<32>();
    let (b_blocks, b_tail) = b.as_chunks::<32>();
    let mut sum = _mm256_setzero_si256();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        // SAFETY: Each block contains 32 readable bytes and unaligned loads are allowed.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            )
        };
        sum = _mm256_dpbusd_avx_epi32(sum, b, a);
    }
    hsum_i32x8(sum).wrapping_add(dot_i8_u8_avx2(a_tail, b_tail))
}

/// Deterministic inputs for the kernel tests.
#[cfg(test)]
pub(crate) mod testutil {
    pub(crate) struct Rng(pub u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Uniform in `(-scale, scale)`, with all 24 mantissa bits exercised.
        pub(crate) fn f32(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        }

        pub(crate) fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32(scale)).collect()
        }

        pub(crate) fn vec_i16(&mut self, n: usize) -> Vec<i16> {
            (0..n).map(|_| self.next() as i16).collect()
        }
    }

    pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_caps_untrusted_features() {
        let detected = CpuFeatures::detect();
        let requested = CpuFeatures {
            level: SimdLevel::AvxVnni,
            has_pclmulqdq: true,
            has_fma: true,
        };
        assert_eq!(CpuKernelTable::for_level(requested).features, detected);
    }

    #[test]
    fn scalar_and_supported_simd_kernels_match_including_wrapping() {
        let detected = CpuFeatures::detect();
        let words = [i16::MIN, i16::MIN, i16::MAX, -42, 0, 1, 1234].repeat(20);
        let signed = [i8::MIN, i8::MIN, i8::MAX, i8::MAX, -42, 0, 1].repeat(20);
        let unsigned = [255u8, 255, 255, 255, 0, 1, 127].repeat(20);
        let overflow_words = [i16::MIN; 33];
        let overflow_signed = vec![i8::MIN; 600_001];
        let overflow_unsigned = vec![u8::MAX; overflow_signed.len()];

        for level in [SimdLevel::Scalar, SimdLevel::Avx2, SimdLevel::AvxVnni] {
            if level > detected.level {
                continue;
            }

            let table = CpuKernelTable::for_level(CpuFeatures { level, ..detected });
            eprintln!("Testing {level:?} dot products");
            assert_eq!(table.features.level, level);
            for len in 0..=96 {
                let a = &words[1..1 + len];
                let b = &words[2..2 + len];
                assert_eq!(
                    table.dot_i16(a, b),
                    dot_i16_scalar(a, b),
                    "{level:?}, len={len}"
                );
                let a = &signed[3..3 + len];
                let b = &unsigned[1..1 + len];
                assert_eq!(
                    table.dot_i8_u8(a, b),
                    dot_i8_u8_scalar(a, b),
                    "{level:?}, len={len}"
                );
            }
            assert_eq!(
                table.dot_i16(&overflow_words[..32], &overflow_words[..32]),
                0
            );
            assert_eq!(table.dot_i16(&overflow_words, &overflow_words), 1 << 30);
            let expected = (-128i64 * 255 * overflow_signed.len() as i64) as i32;
            assert_eq!(
                table.dot_i8_u8(&overflow_signed, &overflow_unsigned),
                expected
            );
        }
    }
}
