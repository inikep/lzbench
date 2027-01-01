//! Block-packed matrix-vector products with their weight layouts and quantizers.
//!
//! Rows are grouped in blocks of 8 so that one 256-bit register carries one value of 8 rows and
//! no horizontal reduction is needed. This register blocking is what makes a small dense
//! matrix fast; asymptotically faster algorithms (Strassen and beyond) never apply to a
//! matrix-vector product.
//!
//! - `f32` blocks: `w[b][c][j]` is row `8b + j`, column `c` ([`raw::pack_f32_rows8`]).
//! - `i16` blocks: `w[b][p][j][q]` is row `8b + j`, column `2p + q`
//!   ([`raw::quant_pack_i16_rows8`], [`i16_pair_index`]).

use super::int::is_matrix;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use super::int::madd_i16_acc;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;

/// Eight `i32` sums: a 256-bit register on AVX2 builds, an array otherwise.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub type I32x8 = core::arch::x86_64::__m256i;
/// Eight `i32` sums: a 256-bit register on AVX2 builds, an array otherwise.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
pub type I32x8 = [i32; 8];

/// Index, in `i16` units, of the pair holding columns `col & !1` and `col | 1` of `row` in a
/// packed matrix with `cols` columns.
#[inline(always)]
pub const fn i16_pair_index(cols: usize, row: usize, col: usize) -> usize {
    (row / 8) * 8 * cols + (col / 2) * 16 + (row % 8) * 2
}

/// Scalar quantizer: `round_ties_even(v * scale)` clamped to `[-limit, limit]`.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn quant_one(v: f32, scale: f32, limit: i16) -> i16 {
    (v * scale).round_ties_even().clamp(-f32::from(limit), f32::from(limit)) as i16
}

/// Pointer forms of the kernels, for hot loops.
pub mod raw {
    use super::*;

    /// Packs 8 row-major FP32 rows (`8 x n`) into a column-major `[n, 8]` block for `gemv_f32_packed`.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `src` must be valid for reads of `8 * n` `f32`s and `dst` for
    /// writes of `8 * n` `f32`s, and the two ranges must not overlap.
    #[inline(always)]
    pub unsafe fn pack_f32_rows8(dst: *mut f32, src: *const f32, n: usize) {
        // SAFETY: the caller upholds the `# Safety` contract; every 8-wide load/store stays within
        // `[0, 8 * n)`.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let r1 = src.add(n);
                let r2 = r1.add(n);
                let r3 = r2.add(n);
                let r4 = r3.add(n);
                let r5 = r4.add(n);
                let r6 = r5.add(n);
                let r7 = r6.add(n);
                let mut c = 0usize;
                while c < n {
                    let v0 = _mm256_loadu_ps(src.add(c));
                    let v1 = _mm256_loadu_ps(r1.add(c));
                    let v2 = _mm256_loadu_ps(r2.add(c));
                    let v3 = _mm256_loadu_ps(r3.add(c));
                    let v4 = _mm256_loadu_ps(r4.add(c));
                    let v5 = _mm256_loadu_ps(r5.add(c));
                    let v6 = _mm256_loadu_ps(r6.add(c));
                    let v7 = _mm256_loadu_ps(r7.add(c));

                    let t0 = _mm256_unpacklo_ps(v0, v1);
                    let t1 = _mm256_unpackhi_ps(v0, v1);
                    let t2 = _mm256_unpacklo_ps(v2, v3);
                    let t3 = _mm256_unpackhi_ps(v2, v3);
                    let t4 = _mm256_unpacklo_ps(v4, v5);
                    let t5 = _mm256_unpackhi_ps(v4, v5);
                    let t6 = _mm256_unpacklo_ps(v6, v7);
                    let t7 = _mm256_unpackhi_ps(v6, v7);

                    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

                    let d = dst.add(c * 8);
                    _mm256_storeu_ps(d, _mm256_permute2f128_ps::<0x20>(s0, s4));
                    _mm256_storeu_ps(d.add(8), _mm256_permute2f128_ps::<0x20>(s1, s5));
                    _mm256_storeu_ps(d.add(16), _mm256_permute2f128_ps::<0x20>(s2, s6));
                    _mm256_storeu_ps(d.add(24), _mm256_permute2f128_ps::<0x20>(s3, s7));
                    _mm256_storeu_ps(d.add(32), _mm256_permute2f128_ps::<0x31>(s0, s4));
                    _mm256_storeu_ps(d.add(40), _mm256_permute2f128_ps::<0x31>(s1, s5));
                    _mm256_storeu_ps(d.add(48), _mm256_permute2f128_ps::<0x31>(s2, s6));
                    _mm256_storeu_ps(d.add(56), _mm256_permute2f128_ps::<0x31>(s3, s7));
                    c += 8;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                for c in 0..n {
                    for j in 0..8 {
                        *dst.add(c * 8 + j) = *src.add(j * n + c);
                    }
                }
            }
        }
    }

    /// FP32 `out = W_h * x (+ base) (+ f16_row / 8192)` using `[g/8, n, 8]` packed `wh_pack`.
    /// Eliminates all `vhaddps` horizontal reductions; even/odd FMA chains match scalar bit-for-bit.
    ///
    /// # Safety
    ///
    /// `g` and `n` must be multiples of 8. `wh_pack` must be valid for reads of `g * n` `f32`s,
    /// `x` for `n` `f32`s, `base` must be null or valid for reads of `g` `f32`s, `f16_row` must
    /// be null or valid for reads of `g` `u16`s, and `out` must be valid for writes of `g` `f32`s
    /// without overlapping the inputs.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemv_f32_packed(
        out: *mut f32,
        base: *const f32,
        f16_row: *const u16,
        wh_pack: *const f32,
        x: *const f32,
        g: usize,
        n: usize,
    ) {
        // SAFETY: the caller upholds the `# Safety` contract; every block `rb < g/8` accesses
        // `[rb * 8 * n .. (rb + 1) * 8 * n)` of `wh_pack` and `[rb * 8 .. rb * 8 + 8)` of
        // `out`/`base`/`f16_row`.
        unsafe {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let has_base = !base.is_null();
                let has_f16 = !f16_row.is_null();
                let f16_scale = _mm256_set1_ps(1.0 / 8192.0);
                let n_blocks = g >> 3;
                let bstride = n * 8;
                let mut rb = 0usize;
                while rb + 8 <= n_blocks {
                    let p0 = wh_pack.add(rb * bstride);
                    let p1 = p0.add(bstride);
                    let p2 = p1.add(bstride);
                    let p3 = p2.add(bstride);
                    let p4 = p3.add(bstride);
                    let p5 = p4.add(bstride);
                    let p6 = p5.add(bstride);
                    let p7 = p6.add(bstride);
                    let mut s0 = _mm256_setzero_ps();
                    let mut s1 = s0;
                    let mut s2 = s0;
                    let mut s3 = s0;
                    let mut s4 = s0;
                    let mut s5 = s0;
                    let mut s6 = s0;
                    let mut s7 = s0;
                    for c in 0..n {
                        let xc = _mm256_broadcast_ss(&*x.add(c));
                        let o = c * 8;
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(o)), xc, s0);
                        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(o)), xc, s1);
                        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(o)), xc, s2);
                        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(o)), xc, s3);
                        s4 = _mm256_fmadd_ps(_mm256_loadu_ps(p4.add(o)), xc, s4);
                        s5 = _mm256_fmadd_ps(_mm256_loadu_ps(p5.add(o)), xc, s5);
                        s6 = _mm256_fmadd_ps(_mm256_loadu_ps(p6.add(o)), xc, s6);
                        s7 = _mm256_fmadd_ps(_mm256_loadu_ps(p7.add(o)), xc, s7);
                    }
                    let sums = [s0, s1, s2, s3, s4, s5, s6, s7];
                    let rbase = rb * 8;
                    for (j, &sum_v) in sums.iter().enumerate() {
                        let r = rbase + j * 8;
                        let mut v = sum_v;
                        if has_base {
                            v = _mm256_add_ps(v, _mm256_loadu_ps(base.add(r)));
                        }
                        if has_f16 {
                            let fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                                f16_row.add(r) as *const __m128i,
                            )));
                            v = _mm256_fmadd_ps(fv, f16_scale, v);
                        }
                        _mm256_storeu_ps(out.add(r), v);
                    }
                    rb += 8;
                }
                while rb < n_blocks {
                    let p0 = wh_pack.add(rb * bstride);
                    let mut s0 = _mm256_setzero_ps();
                    for c in 0..n {
                        let xc = _mm256_broadcast_ss(&*x.add(c));
                        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(c * 8)), xc, s0);
                    }
                    let r = rb * 8;
                    let mut v = s0;
                    if has_base {
                        v = _mm256_add_ps(v, _mm256_loadu_ps(base.add(r)));
                    }
                    if has_f16 {
                        let fv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(
                            f16_row.add(r) as *const __m128i,
                        )));
                        v = _mm256_fmadd_ps(fv, f16_scale, v);
                    }
                    _mm256_storeu_ps(out.add(r), v);
                    rb += 1;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                let has_base = !base.is_null();
                let has_f16 = !f16_row.is_null();
                let n_blocks = g >> 3;
                let bstride = n * 8;
                for rb in 0..n_blocks {
                    let p0 = wh_pack.add(rb * bstride);
                    for j in 0..8 {
                        let mut v = 0.0f32;
                        for c in 0..n {
                            v = (*p0.add(c * 8 + j)).mul_add(*x.add(c), v);
                        }
                        let r = rb * 8 + j;
                        if has_base {
                            v += *base.add(r);
                        }
                        if has_f16 {
                            v = ((*f16_row.add(r) as i16) as f32).mul_add(1.0 / 8192.0, v);
                        }
                        *out.add(r) = v;
                    }
                }
            }
        }
    }

    /// Quantizes columns `col0..col0 + tc` of 8 rows (row `j` at `src.add(j * src_stride)`) by
    /// `scale` with saturation to `±32767` into the packed `i16` block `dst_block`.
    ///
    /// # Safety
    ///
    /// `col0` and `tc` must be multiples of 8; `src` must be valid for reads of the 8 rows up to
    /// column `col0 + tc` and `dst_block` for writes of `8 * (col0 + tc)` `i16`s, not overlapping.
    #[inline(always)]
    pub unsafe fn quant_pack_i16_rows8(
        dst_block: *mut i16,
        src: *const f32,
        src_stride: usize,
        col0: usize,
        tc: usize,
        scale: f32,
    ) {
        // SAFETY: the caller upholds the `# Safety` contract; columns `c..c + 16` map to
        // `8 * 16 = 128` `i16`s starting at `dst_block + (c >> 1) * 16`.
        unsafe {
            let src0 = src;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let sv = _mm256_set1_ps(scale);
                let hi = _mm256_set1_epi32(32767);
                let lo = _mm256_set1_epi32(-32767);
                let q16 = |p: *const f32| -> __m256i {
                    let q0 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), sv)), lo),
                        hi,
                    );
                    let q1 = _mm256_min_epi32(
                        _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8)), sv)), lo),
                        hi,
                    );
                    _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1))
                };
                let s1 = src0.add(src_stride);
                let s2 = s1.add(src_stride);
                let s3 = s2.add(src_stride);
                let s4 = s3.add(src_stride);
                let s5 = s4.add(src_stride);
                let s6 = s5.add(src_stride);
                let s7 = s6.add(src_stride);
                let mut c = col0;
                let c_end = col0 + tc;
                while c + 16 <= c_end {
                    let v0 = q16(src0.add(c));
                    let v1 = q16(s1.add(c));
                    let v2 = q16(s2.add(c));
                    let v3 = q16(s3.add(c));
                    let v4 = q16(s4.add(c));
                    let v5 = q16(s5.add(c));
                    let v6 = q16(s6.add(c));
                    let v7 = q16(s7.add(c));

                    let t0 = _mm256_unpacklo_epi32(v0, v1);
                    let t1 = _mm256_unpackhi_epi32(v0, v1);
                    let t2 = _mm256_unpacklo_epi32(v2, v3);
                    let t3 = _mm256_unpackhi_epi32(v2, v3);
                    let t4 = _mm256_unpacklo_epi32(v4, v5);
                    let t5 = _mm256_unpackhi_epi32(v4, v5);
                    let t6 = _mm256_unpacklo_epi32(v6, v7);
                    let t7 = _mm256_unpackhi_epi32(v6, v7);

                    let u0 = _mm256_unpacklo_epi64(t0, t2);
                    let u1 = _mm256_unpackhi_epi64(t0, t2);
                    let u2 = _mm256_unpacklo_epi64(t1, t3);
                    let u3 = _mm256_unpackhi_epi64(t1, t3);
                    let u4 = _mm256_unpacklo_epi64(t4, t6);
                    let u5 = _mm256_unpackhi_epi64(t4, t6);
                    let u6 = _mm256_unpacklo_epi64(t5, t7);
                    let u7 = _mm256_unpackhi_epi64(t5, t7);

                    let d = dst_block.add((c >> 1) * 16);
                    _mm256_storeu_si256(d as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u0, u4));
                    _mm256_storeu_si256(d.add(16) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u1, u5));
                    _mm256_storeu_si256(d.add(32) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u2, u6));
                    _mm256_storeu_si256(d.add(48) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u3, u7));
                    _mm256_storeu_si256(d.add(64) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u0, u4));
                    _mm256_storeu_si256(d.add(80) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u1, u5));
                    _mm256_storeu_si256(d.add(96) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u2, u6));
                    _mm256_storeu_si256(d.add(112) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u3, u7));
                    c += 16;
                }
                while c < c_end {
                    for j in 0..8 {
                        let sp = src0.add(j * src_stride + c);
                        let qi = _mm256_min_epi32(
                            _mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(sp), sv)), lo),
                            hi,
                        );
                        let p8 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256(qi, 1));
                        let lane = (dst_block.add((c >> 1) * 16) as *mut i32).add(j);
                        *lane = _mm_cvtsi128_si32(p8);
                        *lane.add(8) = _mm_extract_epi32::<1>(p8);
                        *lane.add(16) = _mm_extract_epi32::<2>(p8);
                        *lane.add(24) = _mm_extract_epi32::<3>(p8);
                    }
                    c += 8;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                let p_start = col0 >> 1;
                let p_end = (col0 + tc) >> 1;
                for p in p_start..p_end {
                    let c = p * 2;
                    let d = dst_block.add(p * 16);
                    for j in 0..8 {
                        let q0 = quant_one(*src0.add(j * src_stride + c), scale, i16::MAX);
                        let q1 = quant_one(*src0.add(j * src_stride + c + 1), scale, i16::MAX);
                        *d.add(j * 2) = q0;
                        *d.add(j * 2 + 1) = q1;
                    }
                }
            }
        }
    }

    /// `dst[i] = clamp(round_ties_even(src[i] * scale), -32767, 32767)` for `i < n`.
    ///
    /// # Safety
    ///
    /// Same as [`quant_f32_to_i16_clamped`].
    #[inline(always)]
    pub unsafe fn quant_f32_to_i16(dst: *mut i16, src: *const f32, n: usize, scale: f32) {
        // SAFETY: forwards this function's contract.
        unsafe { quant_f32_to_i16_clamped(dst, src, n, scale, i16::MAX) }
    }

    /// `dst[i] = clamp(round_ties_even(src[i] * scale), -limit, limit)` for `i < n`, for inputs
    /// whose scaled magnitude stays below `2^31`.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `src` must be valid for reads of `n` `f32`s and `dst` for
    /// writes of `n` `i16`s, and the two ranges must not overlap (no alignment requirement).
    #[inline(always)]
    pub unsafe fn quant_f32_to_i16_clamped(dst: *mut i16, src: *const f32, n: usize, scale: f32, limit: i16) {
        // SAFETY: the caller upholds the `# Safety` contract.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let sv = _mm256_set1_ps(scale);
                let hi = _mm256_set1_epi32(i32::from(limit));
                let lo = _mm256_set1_epi32(-i32::from(limit));
                let q8 = |p: *const f32| {
                    _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p), sv)), lo), hi)
                };
                let mut i = 0usize;
                while i + 16 <= n {
                    let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q8(src.add(i)), q8(src.add(i + 8))));
                    _mm256_storeu_si256(dst.add(i).cast(), p);
                    i += 16;
                }
                if i < n {
                    let q = q8(src.add(i));
                    _mm_storeu_si128(
                        dst.add(i).cast(),
                        _mm_packs_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1)),
                    );
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for i in 0..n {
                *dst.add(i) = quant_one(*src.add(i), scale, limit);
            }
        }
    }

    /// Sums of one packed block: lane `j` is the wrapping sum over pairs `p0..p1` of
    /// `w[p][j][0] * x[2p] + w[p][j][1] * x[2p + 1]`.
    ///
    /// # Safety
    ///
    /// `w` must be valid for reads of `16 * p1` `i16`s and `x` for `2 * p1` (no alignment
    /// requirement), with `p0 <= p1`.
    #[inline(always)]
    pub unsafe fn dot_i16_block(w: *const i16, x: *const i16, p0: usize, p1: usize) -> I32x8 {
        // SAFETY: the caller upholds the `# Safety` contract.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let x32 = x.cast::<i32>();
                let mut s0 = _mm256_setzero_si256();
                let mut s1 = s0;
                let mut p = p0;
                while p + 2 <= p1 {
                    let x0 = _mm256_set1_epi32(x32.add(p).read_unaligned());
                    let x1 = _mm256_set1_epi32(x32.add(p + 1).read_unaligned());
                    s0 = madd_i16_acc(s0, x0, _mm256_loadu_si256(w.add(p * 16).cast()));
                    s1 = madd_i16_acc(s1, x1, _mm256_loadu_si256(w.add(p * 16 + 16).cast()));
                    p += 2;
                }
                if p < p1 {
                    let x0 = _mm256_set1_epi32(x32.add(p).read_unaligned());
                    s0 = madd_i16_acc(s0, x0, _mm256_loadu_si256(w.add(p * 16).cast()));
                }
                _mm256_add_epi32(s0, s1)
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                std::array::from_fn(|j| {
                    (p0..p1).fold(0i32, |s, p| {
                        let q = |c: usize| i32::from(*w.add(p * 16 + j * 2 + c)) * i32::from(*x.add(2 * p + c));
                        s.wrapping_add(q(0)).wrapping_add(q(1))
                    })
                })
            }
        }
    }

    /// Packed `i16` matrix-vector product: calls `emit(b, sums)` for every block `b < blocks`
    /// in order, where `sums` is [`dot_i16_block`] over all `pairs` column pairs. Eight blocks
    /// share each load of `x`.
    ///
    /// # Safety
    ///
    /// Block `b` starts at `w.add(b * stride)` and must be valid for reads of `16 * pairs`
    /// `i16`s; `x` must be valid for reads of `2 * pairs` `i16`s.
    #[inline(always)]
    pub unsafe fn gemv_i16_blocks(
        w: *const i16,
        stride: usize,
        x: *const i16,
        pairs: usize,
        blocks: usize,
        mut emit: impl FnMut(usize, I32x8),
    ) {
        // SAFETY: the caller upholds the `# Safety` contract.
        unsafe {
            let mut b = 0usize;
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                let x32 = x.cast::<i32>();
                while b + 8 <= blocks {
                    let mut s = [_mm256_setzero_si256(); 8];
                    for p in 0..pairs {
                        let xp = _mm256_set1_epi32(x32.add(p).read_unaligned());
                        for (j, acc) in s.iter_mut().enumerate() {
                            *acc = madd_i16_acc(*acc, xp, _mm256_loadu_si256(w.add((b + j) * stride + p * 16).cast()));
                        }
                    }
                    for (j, sums) in s.into_iter().enumerate() {
                        emit(b + j, sums);
                    }
                    b += 8;
                }
            }
            while b < blocks {
                emit(b, dot_i16_block(w.add(b * stride), x, 0, pairs));
                b += 1;
            }
        }
    }
}

/// Packs an `8 x n` row-major block into the column-major `f32` block layout.
///
/// # Panics
///
/// Panics unless `n` is a multiple of 8 and both slices hold `8 * n` values.
#[inline]
pub fn pack_f32_rows8(dst: &mut [f32], src: &[f32], n: usize) {
    let fits = n.checked_mul(8).is_some_and(|len| dst.len() == len && src.len() == len);
    assert!(n.is_multiple_of(8) && fits, "pack_f32_rows8: bad lengths");
    // SAFETY: lengths checked; `&mut` rules out overlap.
    unsafe { raw::pack_f32_rows8(dst.as_mut_ptr(), src.as_ptr(), n) }
}

/// `out = W x [+ base] [+ q13 / 8192]` for a matrix packed by [`pack_f32_rows8`] in blocks of
/// 8 rows, each row summed in column order.
///
/// # Panics
///
/// Panics unless `out.len()` and `x.len()` are multiples of 8, `packed` holds
/// `out.len() * x.len()` values and `base`/`q13`, when given, match `out`.
pub fn gemv_f32_packed(out: &mut [f32], base: Option<&[f32]>, q13: Option<&[u16]>, packed: &[f32], x: &[f32]) {
    let (g, n) = (out.len(), x.len());
    let fits = g.is_multiple_of(8) && n.is_multiple_of(8) && is_matrix(packed.len(), g, n);
    assert!(fits, "gemv_f32_packed: bad lengths");
    assert!(base.is_none_or(|b| b.len() == g) && q13.is_none_or(|q| q.len() == g), "gemv_f32_packed: bad bias");
    let base = base.map_or(core::ptr::null(), <[f32]>::as_ptr);
    let q13 = q13.map_or(core::ptr::null(), <[u16]>::as_ptr);
    // SAFETY: lengths checked.
    unsafe { raw::gemv_f32_packed(out.as_mut_ptr(), base, q13, packed.as_ptr(), x.as_ptr(), g, n) }
}

/// `dst[i] = clamp(round_ties_even(src[i] * scale), -limit, limit)`.
///
/// # Panics
///
/// Panics unless both slices have the same length, a multiple of 8.
#[inline]
pub fn quantize_i16(dst: &mut [i16], src: &[f32], scale: f32, limit: i16) {
    assert!(dst.len() == src.len() && src.len().is_multiple_of(8), "quantize_i16: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::quant_f32_to_i16_clamped(dst.as_mut_ptr(), src.as_ptr(), src.len(), scale, limit) }
}

/// Quantizes columns `col0..col0 + cols` of 8 consecutive rows (`src` row `j` starts at
/// `j * src_stride`) with [`quantize_i16`] at limit 32767 into the packed block `dst`.
///
/// # Panics
///
/// Panics unless `col0` and `cols` are multiples of 8 and both slices cover the range.
#[inline]
pub fn quant_pack_i16_rows8(dst: &mut [i16], src: &[f32], src_stride: usize, col0: usize, cols: usize, scale: f32) {
    let end = col0.checked_add(cols);
    assert!(col0.is_multiple_of(8) && cols.is_multiple_of(8), "quant_pack_i16_rows8: bad columns");
    let fits = end.is_some_and(|end| {
        let last_row = src_stride.checked_mul(7).and_then(|start| start.checked_add(end));
        end.checked_mul(8).is_some_and(|len| dst.len() >= len) && last_row.is_some_and(|len| src.len() >= len)
    });
    assert!(fits, "quant_pack_i16_rows8: bad lengths");
    // SAFETY: the range checks cover every access of the block.
    unsafe { raw::quant_pack_i16_rows8(dst.as_mut_ptr(), src.as_ptr(), src_stride, col0, cols, scale) }
}

/// Packed `i16` matrix-vector product: `out[8b + j]` is the wrapping dot product of row `j` of
/// block `b` with `x`.
///
/// # Panics
///
/// Panics unless `x.len()` is even, `out.len()` a multiple of 8 and `packed` holds
/// `out.len() * x.len()` values.
pub fn gemv_i16_packed(out: &mut [i32], packed: &[i16], x: &[i16]) {
    let (g, n) = (out.len(), x.len());
    let fits = g.is_multiple_of(8) && n.is_multiple_of(2) && is_matrix(packed.len(), g, n);
    assert!(fits, "gemv_i16_packed: bad lengths");
    let dst = out.as_mut_ptr();
    // SAFETY: lengths checked; `emit` writes block `b`, i.e. `out[8b..8b + 8]`.
    unsafe {
        raw::gemv_i16_blocks(packed.as_ptr(), 8 * n, x.as_ptr(), n / 2, g / 8, |b, sums| {
            dst.add(8 * b).cast::<I32x8>().write_unaligned(sums);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::testutil::{Rng, bits};

    // These functions are safe to call, so a size whose product wraps (release builds do not
    // check overflow) must be refused by the length assert, never reach the raw kernel.
    #[test]
    #[should_panic(expected = "pack_f32_rows8: bad lengths")]
    fn pack_f32_refuses_a_size_that_wraps() {
        pack_f32_rows8(&mut [], &[], 1 << (usize::BITS - 3));
    }

    #[test]
    #[should_panic(expected = "quant_pack_i16_rows8: bad lengths")]
    fn quant_pack_refuses_columns_that_wrap() {
        quant_pack_i16_rows8(&mut [0; 64], &[0.0; 64], 8, usize::MAX - 7, 16, 1.0);
    }

    #[test]
    #[should_panic(expected = "quant_pack_i16_rows8: bad lengths")]
    fn quant_pack_refuses_a_stride_that_wraps() {
        quant_pack_i16_rows8(&mut [0; 64], &[0.0; 8], usize::MAX / 7 + 1, 0, 8, 1.0);
    }

    #[test]
    #[should_panic(expected = "gemv_f32_packed: bad lengths")]
    fn f32_gemv_refuses_a_short_matrix() {
        gemv_f32_packed(&mut [0.0; 8], None, None, &[0.0; 63], &[0.0; 8]);
    }

    #[test]
    #[should_panic(expected = "gemv_i16_packed: bad lengths")]
    fn i16_gemv_refuses_a_short_matrix() {
        gemv_i16_packed(&mut [0; 8], &[0; 63], &[0; 8]);
    }

    #[test]
    fn f32_pack_and_gemv_match_scalar() {
        let mut rng = Rng(0x5eed_0020);
        for (g, n) in [(8, 8), (24, 64), (64, 64), (72, 16), (192, 64)] {
            let w = rng.vec_f32(g * n, 2.0);
            let mut packed = vec![0.0f32; g * n];
            for (dst, src) in packed.chunks_mut(8 * n).zip(w.chunks(8 * n)) {
                pack_f32_rows8(dst, src, n);
            }
            for (r, c) in (0..g).flat_map(|r| (0..n).map(move |c| (r, c))) {
                assert_eq!(packed[r / 8 * 8 * n + c * 8 + r % 8], w[r * n + c], "layout r={r} c={c}");
            }
            let x = rng.vec_f32(n, 1.0);
            let base = rng.vec_f32(g, 1.0);
            let q13: Vec<u16> = rng.vec_i16(g).iter().map(|&v| v as u16).collect();
            for (base, q13) in [(None, None), (Some(&base[..]), None), (Some(&base[..]), Some(&q13[..]))] {
                let mut got = vec![0.0f32; g];
                gemv_f32_packed(&mut got, base, q13, &packed, &x);
                let want: Vec<f32> = (0..g)
                    .map(|r| {
                        let mut v = (0..n).fold(0.0f32, |v, c| w[r * n + c].mul_add(x[c], v));
                        v += base.map_or(0.0, |b| b[r]);
                        q13.map_or(v, |q| f32::from(q[r] as i16).mul_add(1.0 / 8192.0, v))
                    })
                    .collect();
                assert_eq!(bits(&got), bits(&want), "g={g} n={n}");
            }
        }
    }

    #[test]
    fn quantizer_rounds_ties_even_and_clamps() {
        let mut rng = Rng(0x5eed_0021);
        let specials = [0.5, 1.5, 2.5, -0.5, -1.5, 32766.5, 32767.5, -32768.5, 1e8, -1e8, 0.0, -0.0];
        for n in [8usize, 16, 24, 40, 256] {
            for limit in [i16::MAX, 8192, 127] {
                for scale in [1.0f32, 4096.0] {
                    let mut src = rng.vec_f32(n, 12.0);
                    for (v, s) in src.iter_mut().zip(specials) {
                        *v = s / scale;
                    }
                    let mut got = vec![0i16; n];
                    quantize_i16(&mut got, &src, scale, limit);
                    let want: Vec<i16> = src.iter().map(|&v| quant_one(v, scale, limit)).collect();
                    assert_eq!(got, want, "n={n} limit={limit} scale={scale}");
                }
            }
        }
    }

    #[test]
    fn quant_pack_places_every_column() {
        let mut rng = Rng(0x5eed_0022);
        for (cols, stride) in [(64usize, 64usize), (128, 128), (272, 272), (784, 800)] {
            let src = rng.vec_f32(8 * stride, 20.0);
            let mut packed = vec![0i16; 8 * cols];
            // Fill in two column ranges, as the tiled output-layer update does.
            let split = cols / 16 * 8;
            quant_pack_i16_rows8(&mut packed, &src, stride, 0, split, 2048.0);
            quant_pack_i16_rows8(&mut packed, &src, stride, split, cols - split, 2048.0);
            for (j, c) in (0..8).flat_map(|j| (0..cols).map(move |c| (j, c))) {
                let at = i16_pair_index(cols, j, c) + c % 2;
                assert_eq!(packed[at], quant_one(src[j * stride + c], 2048.0, i16::MAX), "cols={cols} j={j} c={c}");
            }
        }
    }

    #[test]
    fn i16_gemv_matches_wrapping_scalar() {
        let mut rng = Rng(0x5eed_0023);
        for blocks in [1usize, 7, 8, 9, 24, 32] {
            for cols in [2usize, 4, 6, 64, 128, 784] {
                let g = blocks * 8;
                let mut w = rng.vec_i16(g * cols);
                let mut x = rng.vec_i16(cols);
                // The one pair for which a `madd` lane wraps: the sum must wrap the same way.
                (w[0], w[1], x[0], x[1]) = (i16::MIN, i16::MIN, i16::MIN, i16::MIN);
                let mut got = vec![0i32; g];
                gemv_i16_packed(&mut got, &w, &x);
                let want: Vec<i32> = (0..g)
                    .map(|r| {
                        (0..cols).fold(0i32, |s, c| {
                            let v = w[i16_pair_index(cols, r, c) + c % 2];
                            s.wrapping_add(i32::from(v) * i32::from(x[c]))
                        })
                    })
                    .collect();
                assert_eq!(got, want, "blocks={blocks} cols={cols}");
            }
        }
    }

    /// Splitting the column range (the multi-thread output layer) must not change the sums.
    #[test]
    fn block_column_ranges_add_up() {
        let mut rng = Rng(0x5eed_0024);
        let (w, x) = (rng.vec_i16(16 * 40), rng.vec_i16(80));
        let sums = |p0: usize, p1: usize| {
            let mut out = [0i32; 8];
            // SAFETY: `w` holds `16 * 40` values, `x` `2 * 40`, and `out` one register.
            unsafe { out.as_mut_ptr().cast::<I32x8>().write_unaligned(raw::dot_i16_block(w.as_ptr(), x.as_ptr(), p0, p1)) };
            out
        };
        let full = sums(0, 40);
        for split in [0usize, 1, 2, 17, 40] {
            let (a, b) = (sums(0, split), sums(split, 40));
            assert_eq!(std::array::from_fn(|j| a[j].wrapping_add(b[j])), full, "split={split}");
        }
    }
}
