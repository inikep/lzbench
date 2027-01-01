//! Dense `f32` kernels: dot products over contiguous rows and the `axpy` families.
//!
//! Every kernel has a fixed summation order, identical in its AVX2 and scalar forms, so a
//! change of order is a change of output.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
use super::reduce::hsum_f32x8;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
use core::arch::x86_64::*;

/// Scalar form of [`dot`]: four groups of 8 lanes, filled 32 elements at a time (the tail goes
/// to the first group), combined as `(g0+g1)+(g2+g3)` and then reduced like `hsum_f32x8`.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))))]
fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [[0.0f32; 8]; 4];
    let blocks = a.len() / 32 * 32;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let group = if i < blocks { i / 8 % 4 } else { 0 };
        acc[group][i % 8] = x.mul_add(y, acc[group][i % 8]);
    }
    let l: [f32; 8] = std::array::from_fn(|k| (acc[0][k] + acc[1][k]) + (acc[2][k] + acc[3][k]));
    ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
}

/// Scalar form of one row of [`dot_rows`]: 8 lanes, reduced pairwise as the `hadd` cascade does.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))))]
fn dot_row_lanes(w: &[f32], x: &[f32]) -> f32 {
    let mut l = [0.0f32; 8];
    for (i, (&a, &b)) in w.iter().zip(x).enumerate() {
        l[i % 8] = a.mul_add(b, l[i % 8]);
    }
    ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]))
}

/// Pointer forms of the kernels, for hot loops.
pub mod raw {
    use super::*;

    /// `out[j] = [base[j] +] dot(w[j*n..], x)` for the `R` contiguous rows `j < R`; one
    /// accumulator register per row, all sharing each load of `x`.
    ///
    /// # Safety
    ///
    /// `R` must be a multiple of 4 and `n` of 8; `w` must be valid for reads of `R * n`
    /// `f32`s, `x` for `n`, `base` must be null or valid for reads of `R`, and `out` for
    /// writes of `R` (no alignment requirement).
    #[inline(always)]
    pub unsafe fn dot_rows<const R: usize>(out: *mut f32, base: *const f32, w: *const f32, x: *const f32, n: usize) {
        const { assert!(R.is_multiple_of(4)) };
        // SAFETY: the caller upholds the `# Safety` contract; every access stays within the
        // ranges listed there.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            {
                let mut s = [_mm256_setzero_ps(); R];
                let mut i = 0usize;
                while i < n {
                    let xv = _mm256_loadu_ps(x.add(i));
                    for (j, acc) in s.iter_mut().enumerate() {
                        *acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(j * n + i)), xv, *acc);
                    }
                    i += 8;
                }
                for q in 0..R / 4 {
                    let t = _mm256_hadd_ps(
                        _mm256_hadd_ps(s[4 * q], s[4 * q + 1]),
                        _mm256_hadd_ps(s[4 * q + 2], s[4 * q + 3]),
                    );
                    let mut r = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
                    if !base.is_null() {
                        r = _mm_add_ps(r, _mm_loadu_ps(base.add(4 * q)));
                    }
                    _mm_storeu_ps(out.add(4 * q), r);
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
            {
                let x = core::slice::from_raw_parts(x, n);
                for j in 0..R {
                    let mut v = dot_row_lanes(core::slice::from_raw_parts(w.add(j * n), n), x);
                    if !base.is_null() {
                        v += *base.add(j);
                    }
                    *out.add(j) = v;
                }
            }
        }
    }

    /// [`dot_rows`] for 4 rows plus `base`.
    ///
    /// # Safety
    ///
    /// Same as [`dot_rows`] with `R = 4` and a non-null `base`.
    #[inline(always)]
    pub unsafe fn dot4(out: *mut f32, base: *const f32, w: *const f32, x: *const f32, n: usize) {
        // SAFETY: forwards this function's contract.
        unsafe { dot_rows::<4>(out, base, w, x, n) }
    }

    /// [`dot_rows`] for 8 rows plus `base`.
    ///
    /// # Safety
    ///
    /// Same as [`dot_rows`] with `R = 8` and a non-null `base`.
    #[inline(always)]
    pub unsafe fn dot8(out: *mut f32, base: *const f32, w: *const f32, x: *const f32, n: usize) {
        // SAFETY: forwards this function's contract.
        unsafe { dot_rows::<8>(out, base, w, x, n) }
    }

    /// [`dot_rows`] for 8 rows without a base.
    ///
    /// # Safety
    ///
    /// Same as [`dot_rows`] with `R = 8`.
    #[inline(always)]
    pub unsafe fn dot8_sums(out: *mut f32, w: *const f32, x: *const f32, n: usize) {
        // SAFETY: forwards this function's contract.
        unsafe { dot_rows::<8>(out, core::ptr::null(), w, x, n) }
    }

    /// `sum(a[i] * b[i])` for `i < n`.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8 (the SIMD path consumes whole 8-lane chunks), and `a` and `b`
    /// must be valid for reads of `n` `f32`s (no alignment requirement).
    #[inline(always)]
    pub unsafe fn dot(a: *const f32, b: *const f32, n: usize) -> f32 {
        // SAFETY: the caller upholds the `# Safety` contract (all loads stay within `a[..n]` /
        // `b[..n]`); the SIMD intrinsics are only compiled when AVX2+FMA are enabled.
        unsafe {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = s0;
                let mut s2 = s0;
                let mut s3 = s0;
                let mut i = 0usize;
                while i + 32 <= n {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
                    s1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.add(i + 8)),
                        _mm256_loadu_ps(b.add(i + 8)),
                        s1,
                    );
                    s2 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.add(i + 16)),
                        _mm256_loadu_ps(b.add(i + 16)),
                        s2,
                    );
                    s3 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(a.add(i + 24)),
                        _mm256_loadu_ps(b.add(i + 24)),
                        s3,
                    );
                    i += 32;
                }
                while i < n {
                    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), s0);
                    i += 8;
                }
                hsum_f32x8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                dot_lanes(core::slice::from_raw_parts(a, n), core::slice::from_raw_parts(b, n))
            }
        }
    }

    /// `y[i] += x[i]` for `i < n`.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `y` must be valid for reads and writes of `n` `f32`s and `x`
    /// for reads of `n` `f32`s, and `y` must not overlap `x` (no alignment requirement).
    #[inline(always)]
    pub unsafe fn add_to(y: *mut f32, x: *const f32, n: usize) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within `y[..n]`
        // / `x[..n]`); the SIMD intrinsics are only compiled when AVX2 and FMA are enabled.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            {
                let mut i = 0usize;
                while i < n {
                    _mm256_storeu_ps(
                        y.add(i),
                        _mm256_add_ps(_mm256_loadu_ps(y.add(i)), _mm256_loadu_ps(x.add(i))),
                    );
                    i += 8;
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
            {
                for i in 0..n {
                    *y.add(i) += *x.add(i);
                }
            }
        }
    }

    /// `y[i] += (x[i] as i16) / 8192` for `i < n` (Q2.13 fixed-point rows).
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `y` must be valid for reads and writes of `n` `f32`s and `x`
    /// for reads of `n` `u16`s, and the two ranges must not overlap (no alignment requirement).
    #[inline(always)]
    pub unsafe fn add_to_f16(y: *mut f32, x: *const u16, n: usize) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within `y[..n]`
        // / `x[..n]`); the SIMD intrinsics are only compiled when AVX2+FMA are enabled.
        unsafe {
            // Format 26: Q2.13 signed i16 fixed-point weights (1/8192 step everywhere, eliminates f16 Adam rounding stall)
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let scale = _mm256_set1_ps(1.0 / 8192.0);
                let mut i = 0usize;
                while i < n {
                    let qv = _mm256_cvtepi16_epi32(_mm_loadu_si128(x.add(i) as *const __m128i));
                    let yv = _mm256_loadu_ps(y.add(i));
                    _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(_mm256_cvtepi32_ps(qv), scale, yv));
                    i += 8;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                for i in 0..n {
                    *y.add(i) += ((*x.add(i) as i16) as f32) * (1.0 / 8192.0);
                }
            }
        }
    }

    /// `y[i] = fma(a, w[i], y[i])` for `i < n` (4x unrolled).
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `w` must be valid for reads of `n` `f32`s and `y` for reads
    /// and writes of `n` `f32`s without overlapping `w` (no alignment requirement).
    #[inline(always)]
    pub unsafe fn axpy1(y: *mut f32, w: *const f32, a: f32, n: usize) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within `y[..n]`
        // / `w[..n]`); the SIMD intrinsics are only compiled when AVX2+FMA are enabled.
        unsafe {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let av = _mm256_set1_ps(a);
                let mut i = 0usize;
                while i + 32 <= n {
                    _mm256_storeu_ps(
                        y.add(i),
                        _mm256_fmadd_ps(av, _mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(y.add(i))),
                    );
                    _mm256_storeu_ps(
                        y.add(i + 8),
                        _mm256_fmadd_ps(
                            av,
                            _mm256_loadu_ps(w.add(i + 8)),
                            _mm256_loadu_ps(y.add(i + 8)),
                        ),
                    );
                    _mm256_storeu_ps(
                        y.add(i + 16),
                        _mm256_fmadd_ps(
                            av,
                            _mm256_loadu_ps(w.add(i + 16)),
                            _mm256_loadu_ps(y.add(i + 16)),
                        ),
                    );
                    _mm256_storeu_ps(
                        y.add(i + 24),
                        _mm256_fmadd_ps(
                            av,
                            _mm256_loadu_ps(w.add(i + 24)),
                            _mm256_loadu_ps(y.add(i + 24)),
                        ),
                    );
                    i += 32;
                }
                while i < n {
                    _mm256_storeu_ps(
                        y.add(i),
                        _mm256_fmadd_ps(av, _mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(y.add(i))),
                    );
                    i += 8;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                for i in 0..n {
                    *y.add(i) = a.mul_add(*w.add(i), *y.add(i));
                }
            }
        }
    }

    /// Same result as [`axpy4`] (`y += a[0]*w0 + .. + a[3]*w3`, sequential FMAs), 4x unrolled.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `a` must be valid for reads of 4 `f32`s, each `wj` for reads
    /// of `n` `f32`s, and `y` for reads and writes of `n` `f32`s without overlapping any input
    /// (no alignment requirement).
    #[inline(always)]
    pub unsafe fn axpy4(
        y: *mut f32,
        a: *const f32,
        w0: *const f32,
        w1: *const f32,
        w2: *const f32,
        w3: *const f32,
        n: usize,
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
                let a0 = _mm256_set1_ps(*a);
                let a1 = _mm256_set1_ps(*a.add(1));
                let a2 = _mm256_set1_ps(*a.add(2));
                let a3 = _mm256_set1_ps(*a.add(3));
                let mut i = 0usize;
                while i + 32 <= n {
                    let mut v0 = _mm256_loadu_ps(y.add(i));
                    let mut v1 = _mm256_loadu_ps(y.add(i + 8));
                    let mut v2 = _mm256_loadu_ps(y.add(i + 16));
                    let mut v3 = _mm256_loadu_ps(y.add(i + 24));
                    v0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 24)), v3);
                    _mm256_storeu_ps(y.add(i), v0);
                    _mm256_storeu_ps(y.add(i + 8), v1);
                    _mm256_storeu_ps(y.add(i + 16), v2);
                    _mm256_storeu_ps(y.add(i + 24), v3);
                    i += 32;
                }
                while i < n {
                    let mut v = _mm256_loadu_ps(y.add(i));
                    v = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(i)), v);
                    v = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i)), v);
                    v = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i)), v);
                    v = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i)), v);
                    _mm256_storeu_ps(y.add(i), v);
                    i += 8;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                let (a0, a1, a2, a3) = (*a, *a.add(1), *a.add(2), *a.add(3));
                for i in 0..n {
                    let mut v = *y.add(i);
                    v = a0.mul_add(*w0.add(i), v);
                    v = a1.mul_add(*w1.add(i), v);
                    v = a2.mul_add(*w2.add(i), v);
                    v = a3.mul_add(*w3.add(i), v);
                    *y.add(i) = v;
                }
            }
        }
    }

    /// `y[i] += sum_{j<8} a[j] * w[j*n + i]` (sequential FMAs in `j` order), `i < n`.
    ///
    /// # Safety
    ///
    /// `n` must be a multiple of 8; `a` must be valid for reads of 8 `f32`s, `w` for reads of
    /// `8 * n` `f32`s (8 contiguous rows), and `y` for reads and writes of `n` `f32`s without
    /// overlapping any input (no alignment requirement).
    #[inline(always)]
    pub unsafe fn axpy_rows8(y: *mut f32, a: *const f32, w: *const f32, n: usize) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within the
        // ranges listed there); the SIMD intrinsics are only compiled when AVX2+FMA are enabled.
        unsafe {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            ))]
            {
                let a0 = _mm256_set1_ps(*a);
                let a1 = _mm256_set1_ps(*a.add(1));
                let a2 = _mm256_set1_ps(*a.add(2));
                let a3 = _mm256_set1_ps(*a.add(3));
                let a4 = _mm256_set1_ps(*a.add(4));
                let a5 = _mm256_set1_ps(*a.add(5));
                let a6 = _mm256_set1_ps(*a.add(6));
                let a7 = _mm256_set1_ps(*a.add(7));
                let w1 = w.add(n);
                let w2 = w1.add(n);
                let w3 = w2.add(n);
                let w4 = w3.add(n);
                let w5 = w4.add(n);
                let w6 = w5.add(n);
                let w7 = w6.add(n);
                let mut i = 0usize;
                while i + 32 <= n {
                    let mut v0 = _mm256_loadu_ps(y.add(i));
                    let mut v1 = _mm256_loadu_ps(y.add(i + 8));
                    let mut v2 = _mm256_loadu_ps(y.add(i + 16));
                    let mut v3 = _mm256_loadu_ps(y.add(i + 24));
                    v0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a4, _mm256_loadu_ps(w4.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a4, _mm256_loadu_ps(w4.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a4, _mm256_loadu_ps(w4.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a4, _mm256_loadu_ps(w4.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a5, _mm256_loadu_ps(w5.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a5, _mm256_loadu_ps(w5.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a5, _mm256_loadu_ps(w5.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a5, _mm256_loadu_ps(w5.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a6, _mm256_loadu_ps(w6.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a6, _mm256_loadu_ps(w6.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a6, _mm256_loadu_ps(w6.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a6, _mm256_loadu_ps(w6.add(i + 24)), v3);
                    v0 = _mm256_fmadd_ps(a7, _mm256_loadu_ps(w7.add(i)), v0);
                    v1 = _mm256_fmadd_ps(a7, _mm256_loadu_ps(w7.add(i + 8)), v1);
                    v2 = _mm256_fmadd_ps(a7, _mm256_loadu_ps(w7.add(i + 16)), v2);
                    v3 = _mm256_fmadd_ps(a7, _mm256_loadu_ps(w7.add(i + 24)), v3);
                    _mm256_storeu_ps(y.add(i), v0);
                    _mm256_storeu_ps(y.add(i + 8), v1);
                    _mm256_storeu_ps(y.add(i + 16), v2);
                    _mm256_storeu_ps(y.add(i + 24), v3);
                    i += 32;
                }
                while i < n {
                    let mut v = _mm256_loadu_ps(y.add(i));
                    v = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w.add(i)), v);
                    v = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(i)), v);
                    v = _mm256_fmadd_ps(a2, _mm256_loadu_ps(w2.add(i)), v);
                    v = _mm256_fmadd_ps(a3, _mm256_loadu_ps(w3.add(i)), v);
                    v = _mm256_fmadd_ps(a4, _mm256_loadu_ps(w4.add(i)), v);
                    v = _mm256_fmadd_ps(a5, _mm256_loadu_ps(w5.add(i)), v);
                    v = _mm256_fmadd_ps(a6, _mm256_loadu_ps(w6.add(i)), v);
                    v = _mm256_fmadd_ps(a7, _mm256_loadu_ps(w7.add(i)), v);
                    _mm256_storeu_ps(y.add(i), v);
                    i += 8;
                }
            }
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "fma"
            )))]
            {
                axpy4(y, a, w, w.add(n), w.add(2 * n), w.add(3 * n), n);
                axpy4(
                    y,
                    a.add(4),
                    w.add(4 * n),
                    w.add(5 * n),
                    w.add(6 * n),
                    w.add(7 * n),
                    n,
                );
            }
        }
    }

    /// Register-resident `y[0..64] = sum_{r=0..g} a[r] * w[r*64..r*64+64]`.
    /// Keeps all 8 YMM accumulators in registers across `0..g` (zero intermediate loads/stores)
    /// in exact sequential FMA order, so results are bit-exact with `axpy_rows8`.
    ///
    /// # Safety
    ///
    /// `a` must be valid for reads of `g` `f32`s, `w` for reads of `g * 64` `f32`s, and `y` for
    /// writes of 64 `f32`s without overlapping the inputs (no alignment requirement).
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    pub unsafe fn axpy_cols64(y: *mut f32, a: *const f32, w: *const f32, g: usize) {
        // SAFETY: the caller upholds the `# Safety` contract (every access stays within the
        // ranges listed there); AVX2+FMA are enabled by the enclosing `#[cfg]`.
        unsafe {
            let mut v0 = _mm256_setzero_ps();
            let mut v1 = v0;
            let mut v2 = v0;
            let mut v3 = v0;
            let mut v4 = v0;
            let mut v5 = v0;
            let mut v6 = v0;
            let mut v7 = v0;
            let mut r = 0usize;
            while r + 2 <= g {
                let a0 = _mm256_set1_ps(*a.add(r));
                let w0 = w.add(r * 64);
                v0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0), v0);
                v1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(8)), v1);
                v2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(16)), v2);
                v3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(24)), v3);
                v4 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(32)), v4);
                v5 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(40)), v5);
                v6 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(48)), v6);
                v7 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(56)), v7);

                let a1 = _mm256_set1_ps(*a.add(r + 1));
                let w1 = w0.add(64);
                v0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1), v0);
                v1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(8)), v1);
                v2 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(16)), v2);
                v3 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(24)), v3);
                v4 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(32)), v4);
                v5 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(40)), v5);
                v6 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(48)), v6);
                v7 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(w1.add(56)), v7);
                r += 2;
            }
            while r < g {
                let a0 = _mm256_set1_ps(*a.add(r));
                let w0 = w.add(r * 64);
                v0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0), v0);
                v1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(8)), v1);
                v2 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(16)), v2);
                v3 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(24)), v3);
                v4 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(32)), v4);
                v5 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(40)), v5);
                v6 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(48)), v6);
                v7 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(w0.add(56)), v7);
                r += 1;
            }
            _mm256_storeu_ps(y, v0);
            _mm256_storeu_ps(y.add(8), v1);
            _mm256_storeu_ps(y.add(16), v2);
            _mm256_storeu_ps(y.add(24), v3);
            _mm256_storeu_ps(y.add(32), v4);
            _mm256_storeu_ps(y.add(40), v5);
            _mm256_storeu_ps(y.add(48), v6);
            _mm256_storeu_ps(y.add(56), v7);
        }
    }

    /// Four-timestep fused counterpart of [`axpy_cols64`] over 16-column L1D strips (`4 * 64` outputs),
    /// reading each `W_x` weight row once per 4 timesteps in bit-identical `r = 0..g` FMA order.
    ///
    /// # Safety
    ///
    /// `a` must be valid for reads of `4 * g` `f32`s (`4` consecutive steps of stride `g`), `w` for
    /// reads of `g * 64` `f32`s, and `y` for writes of `4 * 64` `f32`s without overlapping inputs.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    #[inline(always)]
    pub unsafe fn axpy_cols64_x4(y: *mut f32, a: *const f32, w: *const f32, g: usize) {
        // SAFETY: the caller upholds the `# Safety` contract; each 16-column pass reads
        // `w[r*64 + col .. +16]` (`col` in `{0,16,32,48}`) and `a[t*g + r]` (`t < 4, r < g`),
        // writing `y[t*64 + col .. +16]`.
        unsafe {
            let a0p = a;
            let a1p = a.add(g);
            let a2p = a1p.add(g);
            let a3p = a2p.add(g);
            let mut col = 0usize;
            while col < 64 {
                let mut v0a = _mm256_setzero_ps();
                let mut v0b = v0a;
                let mut v1a = v0a;
                let mut v1b = v0a;
                let mut v2a = v0a;
                let mut v2b = v0a;
                let mut v3a = v0a;
                let mut v3b = v0a;
                let mut wp = w.add(col);
                for r in 0..g {
                    let wa = _mm256_loadu_ps(wp);
                    let wb = _mm256_loadu_ps(wp.add(8));
                    let s0 = _mm256_broadcast_ss(&*a0p.add(r));
                    v0a = _mm256_fmadd_ps(s0, wa, v0a);
                    v0b = _mm256_fmadd_ps(s0, wb, v0b);
                    let s1 = _mm256_broadcast_ss(&*a1p.add(r));
                    v1a = _mm256_fmadd_ps(s1, wa, v1a);
                    v1b = _mm256_fmadd_ps(s1, wb, v1b);
                    let s2 = _mm256_broadcast_ss(&*a2p.add(r));
                    v2a = _mm256_fmadd_ps(s2, wa, v2a);
                    v2b = _mm256_fmadd_ps(s2, wb, v2b);
                    let s3 = _mm256_broadcast_ss(&*a3p.add(r));
                    v3a = _mm256_fmadd_ps(s3, wa, v3a);
                    v3b = _mm256_fmadd_ps(s3, wb, v3b);
                    wp = wp.add(64);
                }
                _mm256_storeu_ps(y.add(col), v0a);
                _mm256_storeu_ps(y.add(col + 8), v0b);
                _mm256_storeu_ps(y.add(64 + col), v1a);
                _mm256_storeu_ps(y.add(64 + col + 8), v1b);
                _mm256_storeu_ps(y.add(128 + col), v2a);
                _mm256_storeu_ps(y.add(128 + col + 8), v2b);
                _mm256_storeu_ps(y.add(192 + col), v3a);
                _mm256_storeu_ps(y.add(192 + col + 8), v3b);
                col += 16;
            }
        }
    }

    /// Scalar form of [`axpy_cols64`] for builds without AVX2 and FMA.
    ///
    /// # Safety
    ///
    /// `a` must be valid for reads of `g` `f32`s, `w` for reads of `g * 64` `f32`s, and `y` for
    /// writes of 64 `f32`s without overlapping the inputs.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    pub unsafe fn axpy_cols64(y: *mut f32, a: *const f32, w: *const f32, g: usize) {
        // SAFETY: the caller upholds the `# Safety` contract.
        unsafe {
            for j in 0..64 {
                *y.add(j) = (0..g).fold(0.0f32, |v, r| (*a.add(r)).mul_add(*w.add(r * 64 + j), v));
            }
        }
    }

    /// Scalar form of [`axpy_cols64_x4`] for builds without AVX2 and FMA.
    ///
    /// # Safety
    ///
    /// `a` must be valid for reads of `4 * g` `f32`s (`4` consecutive steps of stride `g`), `w` for
    /// reads of `g * 64` `f32`s, and `y` for writes of `4 * 64` `f32`s without overlapping inputs.
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    pub unsafe fn axpy_cols64_x4(y: *mut f32, a: *const f32, w: *const f32, g: usize) {
        // SAFETY: the caller upholds the `# Safety` contract.
        unsafe {
            for t in 0..4 {
                axpy_cols64(y.add(t * 64), a.add(t * g), w, g);
            }
        }
    }
}

/// `sum(a[i] * b[i])`.
///
/// # Panics
///
/// Panics unless both slices have the same length, a multiple of 8.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.len() == b.len() && a.len().is_multiple_of(8), "dot: bad lengths");
    // SAFETY: both slices hold `a.len()` elements, a multiple of 8.
    unsafe { raw::dot(a.as_ptr(), b.as_ptr(), a.len()) }
}

/// `out[j] = [base[j] +] dot(w[j * x.len()..], x)` for each of the `R` rows of `w`.
///
/// # Panics
///
/// Panics unless `R` is a multiple of 4, `x.len()` of 8 and `w.len() == R * x.len()`.
#[inline]
pub fn dot_rows<const R: usize>(out: &mut [f32; R], base: Option<&[f32; R]>, w: &[f32], x: &[f32]) {
    assert!(x.len().is_multiple_of(8) && w.len() == R * x.len(), "dot_rows: bad lengths");
    let base = base.map_or(core::ptr::null(), |b| b.as_ptr());
    // SAFETY: the lengths were checked above and `out`/`base` hold `R` elements.
    unsafe { raw::dot_rows::<R>(out.as_mut_ptr(), base, w.as_ptr(), x.as_ptr(), x.len()) }
}

/// `y[i] += x[i]`.
///
/// # Panics
///
/// Panics unless both slices have the same length, a multiple of 8.
#[inline]
pub fn add_assign(y: &mut [f32], x: &[f32]) {
    assert!(y.len() == x.len() && y.len().is_multiple_of(8), "add_assign: bad lengths");
    // SAFETY: lengths checked; `&mut` rules out overlap.
    unsafe { raw::add_to(y.as_mut_ptr(), x.as_ptr(), y.len()) }
}

/// `y[i] += x[i] / 8192`, where `x` holds Q13 `i16` values stored as `u16`.
///
/// # Panics
///
/// Panics unless both slices have the same length, a multiple of 8.
#[inline]
pub fn add_assign_q13(y: &mut [f32], x: &[u16]) {
    assert!(y.len() == x.len() && y.len().is_multiple_of(8), "add_assign_q13: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::add_to_f16(y.as_mut_ptr(), x.as_ptr(), y.len()) }
}

/// `y[i] = a * w[i] + y[i]`.
///
/// # Panics
///
/// Panics unless both slices have the same length, a multiple of 8.
#[inline]
pub fn axpy(y: &mut [f32], a: f32, w: &[f32]) {
    assert!(y.len() == w.len() && y.len().is_multiple_of(8), "axpy: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::axpy1(y.as_mut_ptr(), w.as_ptr(), a, y.len()) }
}

/// `y += a[0]*w[0] + a[1]*w[1] + a[2]*w[2] + a[3]*w[3]`, fused in that order.
///
/// # Panics
///
/// Panics unless all slices have the same length, a multiple of 8.
#[inline]
pub fn axpy4(y: &mut [f32], a: &[f32; 4], w: [&[f32]; 4]) {
    let n = y.len();
    assert!(n.is_multiple_of(8) && w.iter().all(|w| w.len() == n), "axpy4: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::axpy4(y.as_mut_ptr(), a.as_ptr(), w[0].as_ptr(), w[1].as_ptr(), w[2].as_ptr(), w[3].as_ptr(), n) }
}

/// `y += sum_r a[r] * w[r * y.len()..]` over 8 contiguous rows, fused in row order.
///
/// # Panics
///
/// Panics unless `y.len()` is a multiple of 8 and `w.len() == 8 * y.len()`.
#[inline]
pub fn axpy_rows8(y: &mut [f32], a: &[f32; 8], w: &[f32]) {
    assert!(y.len().is_multiple_of(8) && w.len() == 8 * y.len(), "axpy_rows8: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::axpy_rows8(y.as_mut_ptr(), a.as_ptr(), w.as_ptr(), y.len()) }
}

/// Transposed matrix-vector product with 64 columns: `y = sum_r a[r] * w[r*64..][..64]`, all 64
/// outputs held in registers across the rows.
///
/// # Panics
///
/// Panics unless `w.len() == a.len() * 64`.
#[inline]
pub fn axpy_cols64(y: &mut [f32; 64], a: &[f32], w: &[f32]) {
    assert_eq!(w.len(), a.len() * 64, "axpy_cols64: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::axpy_cols64(y.as_mut_ptr(), a.as_ptr(), w.as_ptr(), a.len()) }
}

/// [`axpy_cols64`] for four coefficient vectors at once (`a` holds them back to back), reading
/// each weight row once.
///
/// # Panics
///
/// Panics unless `a.len()` is a multiple of 4 and `w.len() == a.len() / 4 * 64`.
#[inline]
pub fn axpy_cols64_x4(y: &mut [f32; 256], a: &[f32], w: &[f32]) {
    let g = a.len() / 4;
    assert!(a.len().is_multiple_of(4) && w.len() == g * 64, "axpy_cols64_x4: bad lengths");
    // SAFETY: lengths checked.
    unsafe { raw::axpy_cols64_x4(y.as_mut_ptr(), a.as_ptr(), w.as_ptr(), g) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::testutil::{Rng, bits};

    /// Lengths covering the 32-element unrolled body, the 8-element tail and both together.
    const LENGTHS: [usize; 9] = [8, 16, 24, 32, 40, 64, 72, 256, 784];

    #[test]
    fn dot_matches_scalar_lane_order() {
        let mut rng = Rng(0x5eed_0010);
        for n in LENGTHS {
            for _ in 0..50 {
                let (a, b) = (rng.vec_f32(n, 3.0), rng.vec_f32(n, 3.0));
                assert_eq!(dot(&a, &b).to_bits(), dot_lanes(&a, &b).to_bits(), "n={n}");
                let exact: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
                assert!((f64::from(dot(&a, &b)) - exact).abs() < 1e-2, "n={n}");
            }
        }
    }

    fn check_dot_rows<const R: usize>(rng: &mut Rng) {
        for n in LENGTHS {
            let (w, x) = (rng.vec_f32(R * n, 2.0), rng.vec_f32(n, 2.0));
            let base: [f32; R] = std::array::from_fn(|_| rng.f32(5.0));
            for base in [None, Some(&base)] {
                let mut got = [0.0f32; R];
                dot_rows(&mut got, base, &w, &x);
                let want: [f32; R] = std::array::from_fn(|j| {
                    let v = dot_row_lanes(&w[j * n..][..n], &x);
                    base.map_or(v, |b| v + b[j])
                });
                assert_eq!(bits(&got), bits(&want), "R={R} n={n} base={}", base.is_some());
            }
        }
    }

    #[test]
    fn dot_rows_matches_scalar_lane_order() {
        let mut rng = Rng(0x5eed_0011);
        check_dot_rows::<4>(&mut rng);
        check_dot_rows::<8>(&mut rng);
    }

    #[test]
    fn elementwise_kernels_match_scalar() {
        let mut rng = Rng(0x5eed_0012);
        for n in LENGTHS {
            let y0 = rng.vec_f32(n, 4.0);
            let x = rng.vec_f32(n, 4.0);
            let q: Vec<u16> = rng.vec_i16(n).iter().map(|&v| v as u16).collect();
            let a: [f32; 8] = std::array::from_fn(|_| rng.f32(2.0));
            let w = rng.vec_f32(8 * n, 2.0);
            let row = |r: usize| &w[r * n..][..n];

            let mut y = y0.clone();
            add_assign(&mut y, &x);
            let want: Vec<f32> = (0..n).map(|i| y0[i] + x[i]).collect();
            assert_eq!(bits(&y), bits(&want), "add n={n}");

            let mut y = y0.clone();
            add_assign_q13(&mut y, &q);
            let want: Vec<f32> = (0..n).map(|i| f32::from(q[i] as i16).mul_add(1.0 / 8192.0, y0[i])).collect();
            assert_eq!(bits(&y), bits(&want), "add_q13 n={n}");

            let mut y = y0.clone();
            axpy(&mut y, a[0], &x);
            let want: Vec<f32> = (0..n).map(|i| a[0].mul_add(x[i], y0[i])).collect();
            assert_eq!(bits(&y), bits(&want), "axpy n={n}");

            let mut y = y0.clone();
            axpy4(&mut y, &[a[0], a[1], a[2], a[3]], [row(0), row(1), row(2), row(3)]);
            let want: Vec<f32> = (0..n).map(|i| (0..4).fold(y0[i], |v, r| a[r].mul_add(row(r)[i], v))).collect();
            assert_eq!(bits(&y), bits(&want), "axpy4 n={n}");

            let mut y = y0.clone();
            axpy_rows8(&mut y, &a, &w);
            let want: Vec<f32> = (0..n).map(|i| (0..8).fold(y0[i], |v, r| a[r].mul_add(row(r)[i], v))).collect();
            assert_eq!(bits(&y), bits(&want), "axpy_rows8 n={n}");
        }
    }

    #[test]
    fn cols64_kernels_match_scalar() {
        let mut rng = Rng(0x5eed_0013);
        for g in [1usize, 2, 3, 24, 192, 193] {
            let w = rng.vec_f32(g * 64, 2.0);
            let a = rng.vec_f32(4 * g, 2.0);
            let column = |t: usize, j: usize| (0..g).fold(0.0f32, |v, r| a[t * g + r].mul_add(w[r * 64 + j], v));

            let mut y = [1.0f32; 64];
            axpy_cols64(&mut y, &a[..g], &w);
            assert_eq!(bits(&y), bits(&(0..64).map(|j| column(0, j)).collect::<Vec<_>>()), "g={g}");

            let mut y = [1.0f32; 256];
            axpy_cols64_x4(&mut y, &a, &w);
            let want: Vec<f32> = (0..256).map(|i| column(i / 64, i % 64)).collect();
            assert_eq!(bits(&y), bits(&want), "x4 g={g}");
        }
    }

    #[test]
    #[should_panic(expected = "dot: bad lengths")]
    fn safe_wrappers_check_lengths() {
        dot(&[0.0; 8], &[0.0; 16]);
    }
}
