//! Integer dot products (`i16` and `i8`). All sums are exact in wrapping `i32` arithmetic, so
//! they do not depend on summation order or instruction set.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::reduce::hsum4_i32x8;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// `acc + madd(a, b)`: one `vpdpwssd` on AVX-VNNI builds, `vpmaddwd` + `vpaddd` otherwise. Both
/// wrap identically.
///
/// # Safety
///
/// Safe to call from AVX2 code; elsewhere the caller must know the CPU has AVX2.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
pub fn madd_i16_acc(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    // SAFETY: AVX-VNNI is enabled for this build; no memory access.
    unsafe {
        _mm256_dpwssd_avx_epi32(acc, a, b)
    }
    #[cfg(not(target_feature = "avxvnni"))]
    _mm256_add_epi32(acc, _mm256_madd_epi16(a, b))
}

/// Pointer forms of the kernels, for hot loops.
pub mod raw {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use super::*;
    use crate::simd::dense::raw::dot;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    use super::madd_i16_acc;

    /// Generic INT16 AVX-VNNI / AVX2 `W * x + e + f16` for any `k` multiple of 16 (used by WordNet).
    ///
    /// # Safety
    ///
    /// `g` must be a multiple of 8 and `k` a multiple of 16. `w_q` must be valid for reads of
    /// `g * k` `i16`s, `x_q` for `k` `i16`s, `e` for `g` `f32`s, `f16_row` must be null or valid
    /// for reads of `g` `u16`s, and `a` must be valid for writes of `g` `f32`s without overlapping
    /// the inputs (no alignment requirement).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dot8_q16_f16(
        a: *mut f32,
        e: *const f32,
        w_q: *const i16,
        x_q: *const i16,
        f16_row: *const u16,
        g: usize,
        k: usize,
        inv_scale: f32,
    ) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within the
        // ranges listed there); the SIMD intrinsics are only compiled when AVX2+FMA are enabled.
        unsafe {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let inv8 = _mm256_set1_ps(inv_scale);
                let f16_scale = _mm256_set1_ps(1.0 / 8192.0);
                let has_f16 = !f16_row.is_null();
                let mut r = 0usize;
                while r < g {
                    let w0 = w_q.add(r * k);
                    let w1 = w0.add(k);
                    let w2 = w1.add(k);
                    let w3 = w2.add(k);
                    let w4 = w3.add(k);
                    let w5 = w4.add(k);
                    let w6 = w5.add(k);
                    let w7 = w6.add(k);
                    let mut s0 = _mm256_setzero_si256();
                    let mut s1 = s0;
                    let mut s2 = s0;
                    let mut s3 = s0;
                    let mut s4 = s0;
                    let mut s5 = s0;
                    let mut s6 = s0;
                    let mut s7 = s0;
                    let mut i = 0usize;
                    while i + 16 <= k {
                        let xv = _mm256_loadu_si256(x_q.add(i) as *const __m256i);
                        s0 = madd_i16_acc(s0, _mm256_loadu_si256(w0.add(i) as *const __m256i), xv);
                        s1 = madd_i16_acc(s1, _mm256_loadu_si256(w1.add(i) as *const __m256i), xv);
                        s2 = madd_i16_acc(s2, _mm256_loadu_si256(w2.add(i) as *const __m256i), xv);
                        s3 = madd_i16_acc(s3, _mm256_loadu_si256(w3.add(i) as *const __m256i), xv);
                        s4 = madd_i16_acc(s4, _mm256_loadu_si256(w4.add(i) as *const __m256i), xv);
                        s5 = madd_i16_acc(s5, _mm256_loadu_si256(w5.add(i) as *const __m256i), xv);
                        s6 = madd_i16_acc(s6, _mm256_loadu_si256(w6.add(i) as *const __m256i), xv);
                        s7 = madd_i16_acc(s7, _mm256_loadu_si256(w7.add(i) as *const __m256i), xv);
                        i += 16;
                    }
                    let r01 = _mm256_cvtepi32_ps(_mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(hsum4_i32x8(s0, s1, s2, s3)),
                        hsum4_i32x8(s4, s5, s6, s7),
                    ));
                    let mut av = _mm256_fmadd_ps(r01, inv8, _mm256_loadu_ps(e.add(r)));
                    if has_f16 {
                        let fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                            f16_row.add(r) as *const __m128i,
                        )));
                        av = _mm256_fmadd_ps(fv, f16_scale, av);
                    }
                    _mm256_storeu_ps(a.add(r), av);
                    r += 8;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                let has_f16 = !f16_row.is_null();
                for r in 0..g {
                    let wr = w_q.add(r * k);
                    let mut sum = 0i32;
                    for i in 0..k {
                        sum = sum.wrapping_add((*wr.add(i) as i32) * (*x_q.add(i) as i32));
                    }
                    let mut v = (sum as f32).mul_add(inv_scale, *e.add(r));
                    if has_f16 {
                        v += ((*f16_row.add(r) as i16) as f32) * (1.0 / 8192.0);
                    }
                    *a.add(r) = v;
                }
            }
        }
    }

    /// Quantize a `dim`-element vector (multiple of 32) to unit-normalized `i8` (scaled by `scale`,
    /// clamped `±127`) plus optional `+128` shifted `u8` copy for `vpdpbusd`, returning `128 * sum(i8)`.
    ///
    /// # Safety
    ///
    /// `dim` must be a multiple of 8 (callers use multiples of 32). `src` must be valid for reads
    /// of `dim` `f32`s, `dst_i8` for writes of `dim` `i8`s, and `dst_u8` must be null or valid for
    /// writes of `dim` `u8`s; the outputs must not overlap `src` (no alignment requirement).
    #[inline(always)]
    pub unsafe fn quant_unit_i8(
        src: *const f32,
        dst_i8: *mut i8,
        dst_u8: *mut u8,
        dim: usize,
        scale: f32,
    ) -> i32 {
        // SAFETY: the caller upholds the `# Safety` contract (which also covers `dot`'s); every
        // access stays within the ranges listed there; the SIMD intrinsics are only compiled when
        // AVX2 is enabled.
        unsafe {
            let n2 = dot(src, src, dim);
            let inv = scale / (n2.sqrt() + 1e-6);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let inv_v = _mm256_set1_ps(inv);
                let hi = _mm256_set1_epi32(127);
                let lo = _mm256_set1_epi32(-127);
                let flip = _mm256_set1_epi8(-128i8);
                let mut s_acc = _mm256_setzero_si256();
                let mut i = 0usize;
                while i + 32 <= dim {
                    let q0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(i)), inv_v)), lo), hi);
                    let q1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(i + 8)), inv_v)), lo), hi);
                    let q2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(i + 16)), inv_v)), lo), hi);
                    let q3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src.add(i + 24)), inv_v)), lo), hi);
                    s_acc = _mm256_add_epi32(s_acc, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
                    let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
                    let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
                    let b_i8 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi16(p01, p23));
                    _mm256_storeu_si256(dst_i8.add(i) as *mut __m256i, b_i8);
                    if !dst_u8.is_null() {
                        _mm256_storeu_si256(dst_u8.add(i) as *mut __m256i, _mm256_xor_si256(b_i8, flip));
                    }
                    i += 32;
                }
                let mut s4 = _mm_add_epi32(_mm256_castsi256_si128(s_acc), _mm256_extracti128_si256(s_acc, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0xB1>(s4));
                let mut sum = _mm_cvtsi128_si32(s4);
                while i < dim {
                    let v = (*src.add(i) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                    *dst_i8.add(i) = v as i8;
                    if !dst_u8.is_null() {
                        *dst_u8.add(i) = (v + 128) as u8;
                    }
                    sum += v;
                    i += 1;
                }
                sum << 7
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                let mut sum = 0i32;
                for i in 0..dim {
                    let v = (*src.add(i) * inv).round_ties_even().clamp(-127.0, 127.0) as i32;
                    *dst_i8.add(i) = v as i8;
                    if !dst_u8.is_null() {
                        *dst_u8.add(i) = (v + 128) as u8;
                    }
                    sum += v;
                }
                sum << 7
            }
        }
    }

    /// Exact `i8 x i8 -> i32` 4-row dot product (`dim` multiple of 32):
    /// AVX-VNNI uses `_mm256_dpbusd_avx_epi32(q_u8, k_i8) - ksum`; AVX2 uses
    /// `_mm256_maddubs_epi16(|q|, sign(k, q))` then `_mm256_madd_epi16(.., 1)`; scalar computes
    /// exact `i32` sum. Bit-identical across all 3 ISAs provided no `k` byte is `-128`: then
    /// `|q| * sign(k, q) == q * k` for every `q` (`|-128|` reads as the unsigned 128) and each
    /// `maddubs` pair sum is at most `2 * 128 * 127 = 32512 < 32767`, so it never saturates.
    /// Every caller's keys come from [`quant_unit_i8`] (clamped to `±127`) or zeroed buffers.
    ///
    /// # Safety
    ///
    /// `dim` must be a multiple of 32. `k` must be valid for reads of `4 * dim` `i8`s (4
    /// contiguous rows), `ksum` for reads of 4 `i32`s, `q_u8` and `q_i8` for reads of `dim`
    /// bytes each (which ones are read depends on the ISA, so all must be valid), and `out` for
    /// writes of 4 `i32`s (no alignment requirement).
    #[inline(always)]
    pub unsafe fn dot4_i8(
        out: *mut i32,
        k: *const i8,
        ksum: *const i32,
        q_u8: *const u8,
        q_i8: *const i8,
        dim: usize,
    ) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within the
        // ranges listed there); the SIMD intrinsics are only compiled when the ISA named in each
        // branch's `#[cfg]` is enabled.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "avxvnni"))]
            {
                let _ = q_i8;
                let k1 = k.add(dim);
                let k2 = k1.add(dim);
                let k3 = k2.add(dim);
                let mut s0 = _mm256_setzero_si256();
                let mut s1 = s0;
                let mut s2 = s0;
                let mut s3 = s0;
                let mut i = 0usize;
                while i + 32 <= dim {
                    let qv = _mm256_loadu_si256(q_u8.add(i) as *const __m256i);
                    s0 = _mm256_dpbusd_avx_epi32(s0, qv, _mm256_loadu_si256(k.add(i) as *const __m256i));
                    s1 = _mm256_dpbusd_avx_epi32(s1, qv, _mm256_loadu_si256(k1.add(i) as *const __m256i));
                    s2 = _mm256_dpbusd_avx_epi32(s2, qv, _mm256_loadu_si256(k2.add(i) as *const __m256i));
                    s3 = _mm256_dpbusd_avx_epi32(s3, qv, _mm256_loadu_si256(k3.add(i) as *const __m256i));
                    i += 32;
                }
                let sums = _mm_sub_epi32(hsum4_i32x8(s0, s1, s2, s3), _mm_loadu_si128(ksum as *const __m128i));
                _mm_storeu_si128(out as *mut __m128i, sums);
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avxvnni")))]
            {
                let _ = (ksum, q_u8);
                let k1 = k.add(dim);
                let k2 = k1.add(dim);
                let k3 = k2.add(dim);
                let mut s0 = _mm256_setzero_si256();
                let mut s1 = s0;
                let mut s2 = s0;
                let mut s3 = s0;
                let mut i = 0usize;
                let ones = _mm256_set1_epi16(1);
                while i + 32 <= dim {
                    let qv = _mm256_loadu_si256(q_i8.add(i) as *const __m256i);
                    let qa = _mm256_abs_epi8(qv);
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256(k.add(i) as *const __m256i), qv)), ones));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256(k1.add(i) as *const __m256i), qv)), ones));
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256(k2.add(i) as *const __m256i), qv)), ones));
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(qa, _mm256_sign_epi8(_mm256_loadu_si256(k3.add(i) as *const __m256i), qv)), ones));
                    i += 32;
                }
                // Only reached if `dim % 32 == 16`, which the contract rules out.
                while i + 16 <= dim {
                    let qv = _mm256_cvtepi8_epi16(_mm_loadu_si128(q_i8.add(i) as *const __m128i));
                    s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(qv, _mm256_cvtepi8_epi16(_mm_loadu_si128(k.add(i) as *const __m128i))));
                    s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(qv, _mm256_cvtepi8_epi16(_mm_loadu_si128(k1.add(i) as *const __m128i))));
                    s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(qv, _mm256_cvtepi8_epi16(_mm_loadu_si128(k2.add(i) as *const __m128i))));
                    s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(qv, _mm256_cvtepi8_epi16(_mm_loadu_si128(k3.add(i) as *const __m128i))));
                    i += 16;
                }
                _mm_storeu_si128(out as *mut __m128i, hsum4_i32x8(s0, s1, s2, s3));
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                let _ = (ksum, q_u8);
                for j in 0..4 {
                    let kr = k.add(j * dim);
                    let mut s = 0i32;
                    for i in 0..dim {
                        s += (*kr.add(i) as i32) * (*q_i8.add(i) as i32);
                    }
                    *out.add(j) = s;
                }
            }
        }
    }
}

/// True when `len` is `rows * cols`. The functions that ask are safe to call, so a product that
/// wraps must not pass for the length of a short slice: the kernel would read far beyond it.
#[inline]
pub(super) fn is_matrix(len: usize, rows: usize, cols: usize) -> bool {
    rows.checked_mul(cols) == Some(len)
}

/// `out[r] = (w[r] . x) * inv_scale + e[r] [+ q13[r] / 8192]` over `g = e.len()` rows of
/// `k = x.len()` `i16` weights.
///
/// # Panics
///
/// Panics unless `g` is a multiple of 8, `k` of 16, and the other slices match.
pub fn dot_i16_rows8(out: &mut [f32], e: &[f32], w: &[i16], x: &[i16], q13: Option<&[u16]>, inv_scale: f32) {
    let (g, k) = (e.len(), x.len());
    assert!(g.is_multiple_of(8) && k.is_multiple_of(16), "dot_i16_rows8: bad shape");
    let fits = out.len() == g && is_matrix(w.len(), g, k) && q13.is_none_or(|q| q.len() == g);
    assert!(fits, "dot_i16_rows8: bad lengths");
    let q13 = q13.map_or(core::ptr::null(), <[u16]>::as_ptr);
    // SAFETY: lengths checked.
    unsafe { raw::dot8_q16_f16(out.as_mut_ptr(), e.as_ptr(), w.as_ptr(), x.as_ptr(), q13, g, k, inv_scale) }
}

/// Quantizes `src` to unit norm in `i8` (times `scale`, clamped to `±127`), writing the same
/// values biased by 128 into `dst_u8` when given. Returns `128 * sum(dst_i8)`.
///
/// # Panics
///
/// Panics unless all lengths match and are a multiple of 8.
pub fn quant_unit_i8(src: &[f32], dst_i8: &mut [i8], dst_u8: Option<&mut [u8]>, scale: f32) -> i32 {
    let dim = src.len();
    assert!(dim.is_multiple_of(8) && dst_i8.len() == dim, "quant_unit_i8: bad lengths");
    let dst_u8 = dst_u8.map_or(core::ptr::null_mut(), |d| {
        assert_eq!(d.len(), dim, "quant_unit_i8: bad lengths");
        d.as_mut_ptr()
    });
    // SAFETY: lengths checked.
    unsafe { raw::quant_unit_i8(src.as_ptr(), dst_i8.as_mut_ptr(), dst_u8, dim, scale) }
}

/// Dot products of the query `q` with 4 contiguous key rows. Keys must not contain `-128`
/// (see [`raw::dot4_i8`]); `ksum[j]` is `128 * sum(row j)` and `q_u8` is `q + 128`.
///
/// # Panics
///
/// Panics unless `q_i8.len()` is a multiple of 32, the lengths match and no key is `-128`.
pub fn dot4_i8(keys: &[i8], ksum: &[i32; 4], q_u8: &[u8], q_i8: &[i8]) -> [i32; 4] {
    let dim = q_i8.len();
    assert!(dim.is_multiple_of(32) && q_u8.len() == dim && is_matrix(keys.len(), 4, dim), "dot4_i8: bad lengths");
    assert!(!keys.contains(&i8::MIN), "dot4_i8: keys must not contain -128");
    let mut out = [0i32; 4];
    // SAFETY: lengths checked.
    unsafe { raw::dot4_i8(out.as_mut_ptr(), keys.as_ptr(), ksum.as_ptr(), q_u8.as_ptr(), q_i8.as_ptr(), dim) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::testutil::{Rng, bits};

    /// Slices with a product that wraps need 2^32 elements, so the check is tested on lengths alone.
    #[test]
    fn matrix_length_refuses_a_product_that_wraps() {
        assert!(is_matrix(0, 0, 8) && is_matrix(24 * 64, 24, 64));
        assert!(!is_matrix(24 * 64 - 1, 24, 64) && !is_matrix(24 * 64 + 1, 24, 64));
        let root = 1usize << (usize::BITS / 2);
        let quarter = 1usize << (usize::BITS - 2);
        for (len, rows, cols) in [(0, root, root), (0, 4, quarter), (64, 8, quarter / 2 + 8)] {
            assert_eq!(rows.wrapping_mul(cols), len, "the case must wrap to the length");
            assert!(!is_matrix(len, rows, cols), "{rows} x {cols}");
        }
    }

    #[test]
    #[should_panic(expected = "dot_i16_rows8: bad lengths")]
    fn i16_rows_refuse_a_short_matrix() {
        dot_i16_rows8(&mut [0.0; 8], &[0.0; 8], &[0; 8 * 16 - 1], &[0; 16], None, 1.0);
    }

    #[test]
    #[should_panic(expected = "dot4_i8: bad lengths")]
    fn i8_rows_refuse_short_keys() {
        dot4_i8(&[0; 4 * 32 - 1], &[0; 4], &[128; 32], &[0; 32]);
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn madd_matches_wrapping_scalar() {
        let mut rng = Rng(0x5eed_0030);
        for round in 0..500 {
            let acc: [i32; 8] = std::array::from_fn(|_| rng.next() as i32);
            let mut a = rng.vec_i16(16);
            let mut b = rng.vec_i16(16);
            if round == 0 {
                (a, b) = (vec![i16::MIN; 16], vec![i16::MIN; 16]);
            }
            let mut got = [0i32; 8];
            // SAFETY: AVX2 is enabled for this build and every array is one register wide.
            unsafe {
                let sum = madd_i16_acc(
                    _mm256_loadu_si256(acc.as_ptr().cast()),
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                );
                _mm256_storeu_si256(got.as_mut_ptr().cast(), sum);
            }
            let product = |i: usize| i32::from(a[i]) * i32::from(b[i]);
            let want: [i32; 8] = std::array::from_fn(|j| acc[j].wrapping_add(product(2 * j)).wrapping_add(product(2 * j + 1)));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn i16_rows_match_scalar() {
        let mut rng = Rng(0x5eed_0031);
        for (g, k) in [(8, 16), (24, 64), (192, 272)] {
            let (w, x) = (rng.vec_i16(g * k), rng.vec_i16(k));
            let e = rng.vec_f32(g, 3.0);
            let q13: Vec<u16> = rng.vec_i16(g).iter().map(|&v| v as u16).collect();
            for q13 in [None, Some(&q13[..])] {
                let mut got = vec![0.0f32; g];
                dot_i16_rows8(&mut got, &e, &w, &x, q13, 1e-6);
                let want: Vec<f32> = (0..g)
                    .map(|r| {
                        let sum = (0..k).fold(0i32, |s, i| s.wrapping_add(i32::from(w[r * k + i]) * i32::from(x[i])));
                        let v = (sum as f32).mul_add(1e-6, e[r]);
                        q13.map_or(v, |q| f32::from(q[r] as i16).mul_add(1.0 / 8192.0, v))
                    })
                    .collect();
                assert_eq!(bits(&got), bits(&want), "g={g} k={k}");
            }
        }
    }

    #[test]
    fn unit_quantizer_matches_scalar() {
        let mut rng = Rng(0x5eed_0032);
        for dim in [8usize, 32, 64, 72, 256] {
            for scale in [127.0f32, 400.0] {
                let src = rng.vec_f32(dim, 2.0);
                let (mut i8s, mut u8s) = (vec![0i8; dim], vec![0u8; dim]);
                let ksum = quant_unit_i8(&src, &mut i8s, Some(&mut u8s), scale);
                let inv = scale / (crate::simd::dense::dot(&src, &src).sqrt() + 1e-6);
                let want: Vec<i8> = src.iter().map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8).collect();
                assert_eq!(i8s, want, "dim={dim}");
                assert!(u8s.iter().zip(&want).all(|(&u, &s)| i32::from(u) == i32::from(s) + 128));
                assert_eq!(ksum, 128 * want.iter().map(|&v| i32::from(v)).sum::<i32>());
            }
        }
    }

    /// Every combination of the extreme key and query bytes, where the pair sums are largest.
    #[test]
    fn i8_rows_are_exact_at_the_extremes() {
        let dim = 256;
        let check = |keys: &[i8], q: &[i8]| {
            let q_u8: Vec<u8> = q.iter().map(|&v| (v as u8) ^ 0x80).collect();
            let ksum: [i32; 4] = std::array::from_fn(|j| 128 * keys[j * dim..][..dim].iter().map(|&v| i32::from(v)).sum::<i32>());
            let want: [i32; 4] = std::array::from_fn(|j| (0..dim).map(|i| i32::from(keys[j * dim + i]) * i32::from(q[i])).sum());
            assert_eq!(dot4_i8(keys, &ksum, &q_u8, q), want);
        };
        for key in [-127i8, 0, 127] {
            for query in [i8::MIN, -127, 0, 127] {
                check(&vec![key; 4 * dim], &vec![query; dim]);
            }
        }
        let keys: Vec<i8> = (0..4 * dim).map(|i| if i % 2 == 0 { 127 } else { -127 }).collect();
        let q: Vec<i8> = (0..dim).map(|i| if i % 2 == 0 { i8::MIN } else { 127 }).collect();
        check(&keys, &q);
    }

    /// The precondition of `dot4_i8`: the quantizer never emits `-128`, whatever the input.
    #[test]
    fn unit_quantizer_never_emits_minus_128() {
        let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, -1e30, 1e30, -0.0, -1.0];
        let mut rng = Rng(0x5eed_0034);
        for case in 0..2_000 {
            let dim = 32 * (1 + case % 8);
            let mut src = rng.vec_f32(dim, 5_000.0);
            for v in &mut src {
                let r = rng.next();
                if r.is_multiple_of(4) {
                    *v = specials[(r >> 8) as usize % specials.len()];
                }
            }
            for scale in [192.0f32, 256.0, 1e9] {
                let mut q = vec![0i8; dim];
                quant_unit_i8(&src, &mut q, None, scale);
                assert!(!q.contains(&i8::MIN), "case {case}, scale {scale}");
            }
        }
        // A one-hot negative vector maps to exactly the clamp.
        let mut src = [0.0f32; 32];
        src[3] = -5.0;
        let mut q = [0i8; 32];
        quant_unit_i8(&src, &mut q, None, 256.0);
        assert_eq!(q[3], -127);
    }

    #[test]
    fn i8_rows_match_scalar_over_the_full_query_range() {
        let mut rng = Rng(0x5eed_0033);
        for dim in [32usize, 64, 256] {
            for round in 0..40 {
                let keys: Vec<i8> = (0..4 * dim).map(|_| (rng.next() % 255) as u8 as i8).map(|v| if v == i8::MIN { 127 } else { v }).collect();
                let mut q: Vec<i8> = (0..dim).map(|_| rng.next() as i8).collect();
                if round == 0 {
                    q.fill(i8::MIN);
                }
                let q_u8: Vec<u8> = q.iter().map(|&v| (v as u8) ^ 0x80).collect();
                let ksum: [i32; 4] = std::array::from_fn(|j| 128 * keys[j * dim..][..dim].iter().map(|&v| i32::from(v)).sum::<i32>());
                let want: [i32; 4] = std::array::from_fn(|j| (0..dim).map(|i| i32::from(keys[j * dim + i]) * i32::from(q[i])).sum());
                assert_eq!(dot4_i8(&keys, &ksum, &q_u8, &q), want, "dim={dim}");
            }
        }
    }
}
