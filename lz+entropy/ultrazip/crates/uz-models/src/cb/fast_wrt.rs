// Ultra-fast reversible Word + Capital Transform (Fast-WRT) for BWT text compression.
// Inspired by Przemysław Skibiński's WRT/XWRT, FNV-1a (Fowler, Noll & Vo 1991), and
// distributional word clustering (Martin, Liermann & Ney 1998; Brown et al. 1992).
// Auto-detects ASCII text, builds a frequency-top dictionary of 1-, 2-, and 3-byte codes
// (64 x 1-byte, 56*128 = 7,168 x 2-byte, 8*128*128 = 131,072 x 3-byte, all bytes >= 128),
// and encodes in two fast linear passes. 100% lossless and deterministic.

use std::sync::OnceLock;

#[inline(always)]
fn is_alpha(c: u8) -> bool {
    (c | 32).wrapping_sub(b'a') < 26
}

#[inline(always)]
fn to_lower(c: u8) -> u8 {
    c | 32
}

// Returns 0 = lower, 1 = Capitalized, 2 = UPPER (len>=2), -1 = mixed
#[inline(always)]
fn word_form(p: &[u8]) -> i32 {
    let mut up = 0usize;
    for &b in p {
        up += usize::from(b < b'a');
    }
    if up == 0 {
        0
    } else if up == 1 && p[0] < b'a' {
        1
    } else if up == p.len() && p.len() >= 2 {
        2
    } else {
        -1
    }
}

#[inline(always)]
fn fnv1a_lower(p: &[u8]) -> u32 {
    let mut h = 2_166_136_261u32;
    for &b in p {
        h ^= (b | 32) as u32;
        h = h.wrapping_mul(16_777_619);
    }
    if h != 0 { h } else { 1 }
}

#[inline(always)]
fn eq_lower(a: &[u8], b_lower: &[u8]) -> bool {
    if a.len() != b_lower.len() {
        return false;
    }
    for (&x, &y) in a.iter().zip(b_lower.iter()) {
        if (x | 32) != y {
            return false;
        }
    }
    true
}

// ---- Deterministic Integer MDL Hierarchical Binary-Tree Word Clusterer ----
struct Map32 {
    key: Vec<u32>,
    val: Vec<u32>,
    mask: usize,
    used: usize,
}

impl Map32 {
    const EMPTY: u32 = u32::MAX;

    fn new() -> Self {
        Self {
            key: vec![Self::EMPTY; 1 << 12],
            val: vec![0u32; 1 << 12],
            mask: (1 << 12) - 1,
            used: 0,
        }
    }

    /// Inspired by Chris Wellons (`skeeto`, 2018) `lowbias32` (`0x7FEB_352D`, Unlicense).
    #[inline(always)]
    fn slot_of(mut k: u32) -> usize {
        k ^= k >> 16;
        k = k.wrapping_mul(0x7FEB_352D);
        k ^= k >> 15;
        k as usize
    }

    #[inline(always)]
    fn inc(&mut self, k: u32) {
        if self.used * 2 > self.mask {
            let new_mask = self.mask * 2 + 1;
            let mut nk = vec![Self::EMPTY; new_mask + 1];
            let mut nv = vec![0u32; new_mask + 1];
            for (&ok, &ov) in self.key.iter().zip(self.val.iter()) {
                if ok != Self::EMPTY {
                    let mut i = Self::slot_of(ok) & new_mask;
                    while nk[i] != Self::EMPTY {
                        i = (i + 1) & new_mask;
                    }
                    nk[i] = ok;
                    nv[i] = ov;
                }
            }
            self.key = nk;
            self.val = nv;
            self.mask = new_mask;
        }
        // Invariant: `key.len() == val.len() == mask + 1`, so every `i & mask` probe is in bounds.
        let mut i = Self::slot_of(k) & self.mask;
        loop {
            // SAFETY: `i <= mask < key.len()` (Map32 invariant).
            let ki = unsafe { *self.key.get_unchecked(i) };
            if ki == k {
                // SAFETY: `i <= mask < val.len()` (Map32 invariant).
                unsafe { *self.val.get_unchecked_mut(i) += 1 };
                return;
            }
            if ki == Self::EMPTY {
                // SAFETY: `i <= mask < key.len() == val.len()` (Map32 invariant).
                unsafe {
                    *self.key.get_unchecked_mut(i) = k;
                    *self.val.get_unchecked_mut(i) = 1;
                }
                self.used += 1;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

struct Log2Table {
    t: [u32; 257],
}

fn log2_table() -> &'static Log2Table {
    static LG: OnceLock<Log2Table> = OnceLock::new();
    LG.get_or_init(|| {
        let mut t = [0u32; 257];
        for j in 0..256u32 {
            let mut y = ((256 + j) as u64) << 23;
            let mut r = 0u32;
            for _ in 0..16 {
                y = (y * y) >> 31;
                r <<= 1;
                if (y >> 32) != 0 {
                    r |= 1;
                    y >>= 1;
                }
            }
            t[j as usize] = r;
        }
        t[256] = 65536;
        Log2Table { t }
    })
}

#[inline(always)]
fn lg_eval(lg: &Log2Table, x: u64) -> i64 {
    let n = if x == 0 { 0 } else { 63 - x.leading_zeros() as usize };
    let m = if n >= 24 { x >> (n - 24) } else { x << (24 - n) };
    let j = ((m >> 16) as usize) & 255;
    let f = m & 0xFFFF;
    // SAFETY: `j <= 255` and `t` has 257 entries. Kept unchecked: safe indexing here measured
    // ~10% slower in `semantic_cluster_mdl` (lg_eval is called per observation in `do_move`).
    let (tj, tj1) = unsafe { (*lg.t.get_unchecked(j), *lg.t.get_unchecked(j + 1)) };
    (n as i64) * 65536 + (tj as i64) + ((((tj1 - tj) as u64 * f) >> 16) as i64)
}

/// AVX2 dot products of one word's feature counts against all 32 group columns.
///
/// # Safety
///
/// Every `ft = key & 0xFFFF` in `obs_k` must satisfy `(ft + 1) * 32 <= ln_cnt.len()`
/// (guaranteed by the feature-index invariant of `semantic_cluster_mdl`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accum_dots_32_avx2(
    obs_k: &[(u32, u32)],
    ln_cnt: &[i32],
    fa: u32,
    fb: u32,
    dot: &mut [i64; 32],
    cp: &mut [i64; 3],
) {
    use core::arch::x86_64::*;
    let mut a0e = _mm256_setzero_si256();
    let mut a0o = _mm256_setzero_si256();
    let mut a1e = _mm256_setzero_si256();
    let mut a1o = _mm256_setzero_si256();
    let mut a2e = _mm256_setzero_si256();
    let mut a2o = _mm256_setzero_si256();
    let mut a3e = _mm256_setzero_si256();
    let mut a3o = _mm256_setzero_si256();
    let mut cp0 = 0i64;
    let mut cp1 = 0i64;
    let mut cp2 = 0i64;
    let fa_fb = fa + fb;
    let lnp = ln_cnt.as_ptr();

    for &(key, c) in obs_k {
        let ft = key & 0xFFFF;
        let c64 = c as i64;
        if ft < fa {
            cp0 += c64;
        } else if ft < fa_fb {
            cp1 += c64;
        } else {
            cp2 += c64;
        }
        let vc = _mm256_set1_epi32(c as i32);
        // SAFETY: per the fn contract `ln_cnt[ft * 32..ft * 32 + 32]` is in bounds, which covers
        // the four unaligned 8 x i32 loads at offsets 0, 8, 16 and 24.
        unsafe {
            let row = lnp.add((ft as usize) * 32);
            let v0 = _mm256_loadu_si256(row as *const __m256i);
            a0e = _mm256_add_epi64(a0e, _mm256_mul_epi32(v0, vc));
            a0o = _mm256_add_epi64(a0o, _mm256_mul_epi32(_mm256_srli_epi64(v0, 32), vc));

            let v1 = _mm256_loadu_si256(row.add(8) as *const __m256i);
            a1e = _mm256_add_epi64(a1e, _mm256_mul_epi32(v1, vc));
            a1o = _mm256_add_epi64(a1o, _mm256_mul_epi32(_mm256_srli_epi64(v1, 32), vc));

            let v2 = _mm256_loadu_si256(row.add(16) as *const __m256i);
            a2e = _mm256_add_epi64(a2e, _mm256_mul_epi32(v2, vc));
            a2o = _mm256_add_epi64(a2o, _mm256_mul_epi32(_mm256_srli_epi64(v2, 32), vc));

            let v3 = _mm256_loadu_si256(row.add(24) as *const __m256i);
            a3e = _mm256_add_epi64(a3e, _mm256_mul_epi32(v3, vc));
            a3o = _mm256_add_epi64(a3o, _mm256_mul_epi32(_mm256_srli_epi64(v3, 32), vc));
        }
    }

    cp[0] = cp0;
    cp[1] = cp1;
    cp[2] = cp2;

    #[inline(always)]
    fn unpack8(e: __m256i, o: __m256i, dst: &mut [i64]) {
        let mut te = [0i64; 4];
        let mut to = [0i64; 4];
        // SAFETY: `te` and `to` hold 4 `i64`s (32 bytes).
        unsafe {
            _mm256_storeu_si256(te.as_mut_ptr() as *mut __m256i, e);
            _mm256_storeu_si256(to.as_mut_ptr() as *mut __m256i, o);
        }
        dst[0] = te[0];
        dst[1] = to[0];
        dst[2] = te[1];
        dst[3] = to[1];
        dst[4] = te[2];
        dst[5] = to[2];
        dst[6] = te[3];
        dst[7] = to[3];
    }
    unpack8(a0e, a0o, &mut dot[0..8]);
    unpack8(a1e, a1o, &mut dot[8..16]);
    unpack8(a2e, a2o, &mut dot[16..24]);
    unpack8(a3e, a3o, &mut dot[24..32]);
}

/// AVX2 dot products of one word's feature counts against `k_us` group columns.
///
/// # Safety
///
/// `dot.len() >= k_us`, and every `ft = key & 0xFFFF` in `obs_k` must satisfy
/// `(ft + 1) * k_us <= ln_cnt.len()` (feature-index invariant of `semantic_cluster_mdl`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn accum_dots_gen_avx2(
    obs_k: &[(u32, u32)],
    ln_cnt: &[i32],
    k_us: usize,
    fa: u32,
    fb: u32,
    dot: &mut [i64],
    cp: &mut [i64; 3],
) {
    use core::arch::x86_64::*;
    dot[..k_us].fill(0);
    let mut cp0 = 0i64;
    let mut cp1 = 0i64;
    let mut cp2 = 0i64;
    let fa_fb = fa + fb;
    let lnp = ln_cnt.as_ptr();

    for &(key, c) in obs_k {
        let ft = key & 0xFFFF;
        let c64 = c as i64;
        if ft < fa {
            cp0 += c64;
        } else if ft < fa_fb {
            cp1 += c64;
        } else {
            cp2 += c64;
        }
        let vc = _mm256_set1_epi32(c as i32);
        // SAFETY: `ft * k_us + k_us <= ln_cnt.len()` per the fn contract, so the row start is in bounds.
        let row = unsafe { lnp.add((ft as usize) * k_us) };
        let mut g = 0usize;
        while g + 8 <= k_us {
            // SAFETY: `g + 8 <= k_us` keeps the 8 x i32 load inside `row[..k_us]` and the writes
            // inside `dot[..k_us]`; `te`/`to` are 32-byte stack buffers for the unaligned stores.
            unsafe {
                let v = _mm256_loadu_si256(row.add(g) as *const __m256i);
                let pe = _mm256_mul_epi32(v, vc);
                let po = _mm256_mul_epi32(_mm256_srli_epi64(v, 32), vc);
                let mut te = [0i64; 4];
                let mut to = [0i64; 4];
                _mm256_storeu_si256(te.as_mut_ptr() as *mut __m256i, pe);
                _mm256_storeu_si256(to.as_mut_ptr() as *mut __m256i, po);
                *dot.get_unchecked_mut(g) += te[0];
                *dot.get_unchecked_mut(g + 1) += to[0];
                *dot.get_unchecked_mut(g + 2) += te[1];
                *dot.get_unchecked_mut(g + 3) += to[1];
                *dot.get_unchecked_mut(g + 4) += te[2];
                *dot.get_unchecked_mut(g + 5) += to[2];
                *dot.get_unchecked_mut(g + 6) += te[3];
                *dot.get_unchecked_mut(g + 7) += to[3];
            }
            g += 8;
        }
        while g < k_us {
            // SAFETY: `g < k_us` is within `row[..k_us]` and `dot[..k_us]` (fn contract).
            unsafe {
                *dot.get_unchecked_mut(g) += c64 * (*row.add(g) as i64);
            }
            g += 1;
        }
    }
    cp[0] = cp0;
    cp[1] = cp1;
    cp[2] = cp2;
}

fn semantic_cluster_mdl<F>(
    p: &[u8],
    nw: usize,
    mut find_rank: F,
    groups: u32,
    gflat: u32,
) -> Vec<u16>
where
    F: FnMut(&[u8]) -> (i32, i32),
{
    let mut grp_out = vec![0u16; nw];
    if nw < 64 {
        return grp_out;
    }
    const R: u32 = 256;
    const FB: u32 = 3;
    const NONE: u32 = u32::MAX;
    const MAX_SCAN: usize = 32 << 20;
    const MAX_ROUNDS: i32 = 18;

    let mut kall = groups.clamp(2, 16384);
    let mut k_flat = gflat.clamp(2, 512);
    while (kall & (kall - 1)) != 0 {
        kall += 1;
    }
    while (k_flat & (k_flat - 1)) != 0 {
        k_flat += 1;
    }
    if k_flat > kall {
        k_flat = kall;
    }

    // Feature-index invariant: `collect` only emits feature ids `ft < nf` (word features are
    // `< fa`, form features `fa..fa + FB`, right-context features `fa + FB..nf`), and group ids
    // are always `< k_us`. Hence `ft * k_us + g < nf * k_us == n_cnt.len() == ln_cnt.len()`.
    let fa = 256 + R + 2 + k_flat;
    let nf = (2 * fa + FB) as usize;
    let fsize = [fa as u64, FB as u64, fa as u64];
    let part = |ft: u32| -> usize {
        if ft < fa {
            0
        } else if ft < fa + FB {
            1
        } else {
            2
        }
    };
    let fold = |b: u8| -> u32 {
        if b >= 128 {
            127
        } else if b.is_ascii_digit() {
            b'0' as u32
        } else {
            b as u32
        }
    };

    let lim = p.len().min(MAX_SCAN);
    let mut obs: Vec<(u32, u32)> = Vec::new();
    let mut first = vec![0u32; nw + 1];

    let mut collect = |bygroup: bool, grp: &[u16], obs: &mut Vec<(u32, u32)>, first: &mut Vec<u32>| {
        let wordfeat = |k: u32| -> u32 {
            256 + if k == NONE {
                R + 1
            } else if k < R {
                k
            } else if bygroup {
                R + 2 + grp[k as usize] as u32
            } else {
                R
            }
        };
        let mut seen = Map32::new();
        let mut prev = NONE;
        let mut prevend = usize::MAX;
        let mut waiting = false;
        let mut i = 0usize;
        while i < lim {
            if !is_alpha(p[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < lim && is_alpha(p[j]) {
                j += 1;
            }
            let len = j - i;
            let (rk, form) = if (2..=24).contains(&len) {
                find_rank(&p[i..j])
            } else {
                (-1, -1)
            };
            let k = if rk >= 0 && (rk as usize) < nw {
                rk as u32
            } else {
                NONE
            };
            if waiting {
                seen.inc((prev << 16) | (fa + FB + wordfeat(k)));
            }
            waiting = false;
            if k != NONE {
                let feat = if i > 0 && p[i - 1] != b' ' {
                    fold(p[i - 1])
                } else if i > 0 && prevend == i - 1 {
                    wordfeat(prev)
                } else if i >= 2 {
                    128 + fold(p[i - 2])
                } else {
                    b'\n' as u32
                };
                seen.inc((k << 16) | feat);
                let fidx = if (0..3).contains(&form) { form as u32 } else { 0 };
                seen.inc((k << 16) | (fa + fidx));
                let mut feat2 = b'\n' as u32;
                if j < lim && p[j] != b' ' {
                    feat2 = fold(p[j]);
                } else if j + 1 < lim && is_alpha(p[j + 1]) {
                    waiting = true;
                } else if j + 1 < lim {
                    feat2 = 128 + fold(p[j + 1]);
                }
                if !waiting {
                    seen.inc((k << 16) | (fa + FB + feat2));
                }
            }
            prev = k;
            prevend = j;
            i = j;
        }
        obs.clear();
        obs.reserve(seen.used);
        for idx in 0..=seen.mask {
            if seen.key[idx] != Map32::EMPTY {
                obs.push((seen.key[idx], seen.val[idx]));
            }
        }
        obs.sort_unstable();
        first.fill(0);
        for &(key, _) in obs.iter() {
            first[(key >> 16) as usize + 1] += 1;
        }
        for k in 0..nw {
            first[k + 1] += first[k];
        }
    };

    let lg = log2_table();
    let k_us = k_flat as usize;
    // Transposed feature-major layout `[ft * k_us + g]` of `i32` for contiguous AVX2 dot products.
    let mut n_cnt = vec![0u32; nf * k_us];
    let mut ln_cnt = vec![0i32; nf * k_us];
    let mut t_cnt = vec![0u64; k_us * 3];
    // Partition-major `[p_idx * k_us + g]` for contiguous group lookup.
    let mut lt_cnt = vec![0i64; 3 * k_us];

    let do_move = |k: usize,
                   g: usize,
                   in_flag: bool,
                   obs: &[(u32, u32)],
                   first: &[u32],
                   n_cnt: &mut [u32],
                   ln_cnt: &mut [i32],
                   t_cnt: &mut [u64],
                   lt_cnt: &mut [i64]| {
        let base_t = g * 3;
        let o0 = first[k] as usize;
        let o1 = first[k + 1] as usize;
        for &(key, c) in &obs[o0..o1] {
            let ft = key & 0xFFFF;
            let p_idx = part(ft);
            let slot = (ft as usize) * k_us + g;
            // SAFETY: feature-index invariant gives `slot < nf * k_us`; `g < k_us` and
            // `p_idx < 3` give `base_t + p_idx < 3 * k_us == t_cnt.len()`.
            unsafe {
                let x = n_cnt.get_unchecked_mut(slot);
                let t = t_cnt.get_unchecked_mut(base_t + p_idx);
                if in_flag {
                    *x += c;
                    *t += c as u64;
                } else {
                    *x -= c;
                    *t -= c as u64;
                }
                *ln_cnt.get_unchecked_mut(slot) = lg_eval(lg, (*x as u64) + 1) as i32;
            }
        }
        for s in 0..3 {
            lt_cnt[s * k_us + g] = lg_eval(lg, t_cnt[base_t + s] + fsize[s]);
        }
    };

    let settle = |pairs: bool,
                  grp_out: &mut [u16],
                  obs: &[(u32, u32)],
                  first: &[u32],
                  n_cnt: &mut [u32],
                  ln_cnt: &mut [i32],
                  t_cnt: &mut [u64],
                  lt_cnt: &mut [i64]| {
        n_cnt.fill(0);
        ln_cnt.fill(0);
        t_cnt.fill(0);
        for s in 0..3 {
            let v = lg_eval(lg, fsize[s]);
            for g in 0..k_us {
                lt_cnt[s * k_us + g] = v;
            }
        }
        for (k, &g) in grp_out.iter().enumerate() {
            do_move(k, g as usize, true, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
        }
        let mut dot_buf = vec![0i64; k_us];
        for _ in 0..MAX_ROUNDS {
            let mut moved = 0usize;
            for k in 0..nw {
                let cur = grp_out[k] as usize;
                do_move(k, cur, false, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
                let o0 = first[k] as usize;
                let o1 = first[k + 1] as usize;
                let obs_k = &obs[o0..o1];

                let best = if pairs {
                    let lo = cur & !1;
                    let mut c0 = 0i64;
                    let mut c1 = 0i64;
                    let mut cp = [0i64; 3];
                    for &(key, c) in obs_k {
                        let ft = key & 0xFFFF;
                        let c64 = c as i64;
                        cp[part(ft)] += c64;
                        let slot = (ft as usize) * k_us + lo;
                        // SAFETY: `lo + 1 < k_us` (`lo` is even, `k_us` a power of two >= 2), so
                        // `slot + 1 < nf * k_us` by the feature-index invariant.
                        unsafe {
                            c0 += c64 * (*ln_cnt.get_unchecked(slot) as i64);
                            c1 += c64 * (*ln_cnt.get_unchecked(slot + 1) as i64);
                        }
                    }
                    let cost0 = cp[0] * lt_cnt[lo]
                        + cp[1] * lt_cnt[k_us + lo]
                        + cp[2] * lt_cnt[2 * k_us + lo]
                        - c0;
                    let cost1 = cp[0] * lt_cnt[lo + 1]
                        + cp[1] * lt_cnt[k_us + lo + 1]
                        + cp[2] * lt_cnt[2 * k_us + lo + 1]
                        - c1;
                    if cost0 == cost1 {
                        cur
                    } else if cost1 < cost0 {
                        lo + 1
                    } else {
                        lo
                    }
                } else {
                    let mut cp = [0i64; 3];
                    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                    {
                        if k_us == 32 {
                            let mut d32 = [0i64; 32];
                            // SAFETY: AVX2 is statically enabled; `ln_cnt.len() == nf * 32` and
                            // all `ft < nf` (feature-index invariant).
                            unsafe {
                                accum_dots_32_avx2(obs_k, ln_cnt, fa, FB, &mut d32, &mut cp);
                            }
                            dot_buf[..32].copy_from_slice(&d32);
                        } else {
                            // SAFETY: AVX2 is statically enabled; `dot_buf.len() == k_us`,
                            // `ln_cnt.len() == nf * k_us` and all `ft < nf` (feature-index invariant).
                            unsafe {
                                accum_dots_gen_avx2(obs_k, ln_cnt, k_us, fa, FB, &mut dot_buf, &mut cp);
                            }
                        }
                    }
                    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                    {
                        dot_buf[..k_us].fill(0);
                        for &(key, c) in obs_k {
                            let ft = key & 0xFFFF;
                            let c64 = c as i64;
                            cp[part(ft)] += c64;
                            let row = (ft as usize) * k_us;
                            for g in 0..k_us {
                                // SAFETY: `g < k_us == dot_buf.len()`; `row + g < nf * k_us` by the
                                // feature-index invariant.
                                unsafe {
                                    *dot_buf.get_unchecked_mut(g) +=
                                        c64 * (*ln_cnt.get_unchecked(row + g) as i64);
                                }
                            }
                        }
                    }
                    let cp0 = cp[0];
                    let cp1 = cp[1];
                    let cp2 = cp[2];
                    let mut best_g = cur;
                    let mut bestcost = 0i64;
                    for g in 0..k_us {
                        // SAFETY: `g < k_us`; `lt_cnt.len() == 3 * k_us`, `dot_buf.len() == k_us`.
                        let cost = unsafe {
                            cp0 * *lt_cnt.get_unchecked(g)
                                + cp1 * *lt_cnt.get_unchecked(k_us + g)
                                + cp2 * *lt_cnt.get_unchecked(2 * k_us + g)
                                - *dot_buf.get_unchecked(g)
                        };
                        if g == 0 || cost < bestcost || (cost == bestcost && g == cur) {
                            best_g = g;
                            bestcost = cost;
                        }
                    }
                    best_g
                };

                do_move(k, best, true, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
                grp_out[k] = best as u16;
                if best != cur {
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
    };

    collect(false, &grp_out, &mut obs, &mut first);
    let mut half = vec![0u32; k_us];
    let mut g_step = 1u32;
    while g_step < k_flat {
        for x in grp_out.iter_mut() {
            let h = half[*x as usize];
            half[*x as usize] = h + 1;
            *x = (2 * (*x as u32) + (h & 1)) as u16;
        }
        half.fill(0);
        settle(
            true,
            &mut grp_out,
            &obs,
            &first,
            &mut n_cnt,
            &mut ln_cnt,
            &mut t_cnt,
            &mut lt_cnt,
        );
        g_step *= 2;
    }
    settle(
        false,
        &mut grp_out,
        &obs,
        &first,
        &mut n_cnt,
        &mut ln_cnt,
        &mut t_cnt,
        &mut lt_cnt,
    );
    collect(true, &grp_out, &mut obs, &mut first);
    settle(
        false,
        &mut grp_out,
        &obs,
        &first,
        &mut n_cnt,
        &mut ln_cnt,
        &mut t_cnt,
        &mut lt_cnt,
    );

    let mut depth = 0u32;
    while (k_flat << depth) < kall {
        depth += 1;
    }
    if depth == 0 {
        return grp_out;
    }

    let mut byg: Vec<u32> = (0..nw as u32).collect();
    byg.sort_by_key(|&a| grp_out[a as usize]);

    let mut todo: Vec<(usize, usize, u32)> = Vec::new();
    let mut lo = 0usize;
    while lo < nw {
        let mut hi = lo + 1;
        let g0 = grp_out[byg[lo] as usize];
        while hi < nw && grp_out[byg[hi] as usize] == g0 {
            hi += 1;
        }
        todo.push((lo, hi, 0));
        lo = hi;
    }

    let mut path = vec![0u16; nw];
    let mut side = vec![0u8; nw];
    let mut part_tmp: Vec<u32> = Vec::new();
    for ft in 0..nf {
        let base = ft * k_us;
        n_cnt[base] = 0;
        n_cnt[base + 1] = 0;
        ln_cnt[base] = 0;
        ln_cnt[base + 1] = 0;
    }

    while let Some((r_lo, r_hi, r_level)) = todo.pop() {
        if r_level == depth {
            continue;
        }
        if r_hi - r_lo < 2 {
            let sh = depth - r_level;
            for &k in &byg[r_lo..r_hi] {
                path[k as usize] <<= sh;
            }
            continue;
        }
        for s in 0..3 {
            let v = lg_eval(lg, fsize[s]);
            t_cnt[s] = 0;
            t_cnt[3 + s] = 0;
            lt_cnt[s * k_us] = v;
            lt_cnt[s * k_us + 1] = v;
        }
        for (off, &k) in byg[r_lo..r_hi].iter().enumerate() {
            let k = k as usize;
            let s = (off & 1) as u8;
            side[k] = s;
            do_move(k, s as usize, true, &obs, &first, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt);
        }
        for _ in 0..MAX_ROUNDS {
            let mut moved = 0usize;
            for &k in &byg[r_lo..r_hi] {
                let k = k as usize;
                let cur = side[k] as usize;
                do_move(k, cur, false, &obs, &first, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt);
                let mut d0 = 0i64;
                let mut d1 = 0i64;
                let mut cp = [0i64; 3];
                let o0 = first[k] as usize;
                let o1 = first[k + 1] as usize;
                for &(key, c) in &obs[o0..o1] {
                    let ft = key & 0xFFFF;
                    let c64 = c as i64;
                    cp[part(ft)] += c64;
                    let slot = (ft as usize) * k_us;
                    // SAFETY: `k_us >= 2`, so `slot + 1 < nf * k_us` by the feature-index invariant.
                    unsafe {
                        d0 += c64 * (*ln_cnt.get_unchecked(slot) as i64);
                        d1 += c64 * (*ln_cnt.get_unchecked(slot + 1) as i64);
                    }
                }
                let cost0 = cp[0] * lt_cnt[0] + cp[1] * lt_cnt[k_us] + cp[2] * lt_cnt[2 * k_us] - d0;
                let cost1 = cp[0] * lt_cnt[1]
                    + cp[1] * lt_cnt[k_us + 1]
                    + cp[2] * lt_cnt[2 * k_us + 1]
                    - d1;
                let best = if cost0 == cost1 {
                    cur
                } else if cost1 < cost0 {
                    1
                } else {
                    0
                };
                do_move(k, best, true, &obs, &first, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt);
                side[k] = best as u8;
                if best != cur {
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
        for &k in &byg[r_lo..r_hi] {
            let k = k as usize;
            let o0 = first[k] as usize;
            let o1 = first[k + 1] as usize;
            for &(key, _) in &obs[o0..o1] {
                let base = (key & 0xFFFF) as usize * k_us;
                n_cnt[base] = 0;
                n_cnt[base + 1] = 0;
                ln_cnt[base] = 0;
                ln_cnt[base + 1] = 0;
            }
            path[k] = (2 * (path[k] as u32) + side[k] as u32) as u16;
        }
        // stable_partition byg[r_lo..r_hi] by side[k] == 0
        part_tmp.clear();
        let mut mid = r_lo;
        for idx in r_lo..r_hi {
            let k = byg[idx];
            if side[k as usize] == 0 {
                byg[mid] = k;
                mid += 1;
            } else {
                part_tmp.push(k);
            }
        }
        byg[mid..r_hi].copy_from_slice(&part_tmp);
        todo.push((mid, r_hi, r_level + 1));
        todo.push((r_lo, mid, r_level + 1));
    }

    for k in 0..nw {
        grp_out[k] = ((grp_out[k] << depth) | path[k]) as u16;
    }
    grp_out
}

// ---- Fast-WRT text detector & encoder/decoder ----
fn fast_wrt_detect_at(p: &[u8], off: usize) -> bool {
    let lim = (p.len() - off).min(65536);
    let sp = &p[off..off + lim];
    let mut printable = 0usize;
    let mut alpha = 0usize;
    for &c in sp {
        if (32..127).contains(&c) || c == b'\n' || c == b'\r' || c == b'\t' {
            printable += 1;
            if is_alpha(c) {
                alpha += 1;
            }
        }
    }
    printable * 100 >= lim * 75 && alpha * 100 >= lim * 35
}

pub fn fast_wrt_detect(p: &[u8]) -> bool {
    let n = p.len();
    if n < 16384 {
        return false;
    }
    if fast_wrt_detect_at(p, 0) {
        return true;
    }
    n > 131_072 && fast_wrt_detect_at(p, n / 4) && fast_wrt_detect_at(p, (n * 3) / 4)
}

#[derive(Clone, Copy, Default)]
struct Slot {
    hash: u32,
    off: u32,
    freq: u32,
    len: u8,
}

#[derive(Clone, Copy)]
struct WordEntry {
    off: u32,
    score: u32,
    len: u8,
}

#[derive(Clone, Copy, Default)]
struct Slot2 {
    hash: u32,
    off: u32,
    id: u16,
    len: u8,
}

pub fn fast_wrt_encode(p: &[u8], sort_mode: i32) -> Option<Vec<u8>> {
    fast_wrt_encode_with_groups(p, sort_mode, 1024, 32)
}

pub fn fast_wrt_encode_with_groups(
    p: &[u8],
    sort_mode: i32,
    mdl_groups: u32,
    mdl_gflat: u32,
) -> Option<Vec<u8>> {
    if !fast_wrt_detect(p) {
        return None;
    }
    let n = p.len();

    // Pick 3 rarest control bytes (excluding \t, \n, \r)
    let mut ctl_freq = [0u32; 32];
    for &b in p {
        if b < 32 {
            ctl_freq[b as usize] += 1;
        }
    }
    let mut cands = [0u8; 29];
    let mut nc = 0usize;
    for c in 1u8..32 {
        if c == 9 || c == 10 || c == 13 {
            continue;
        }
        cands[nc] = c;
        nc += 1;
    }
    cands[nc] = 0;
    cands.sort_by_key(|&c| ctl_freq[c as usize]);
    let (esc, f_cap, f_upp) = (cands[0], cands[1], cands[2]);

    // Pass 1: count lowercase word frequencies (len 2..24) in open-addressing hash table
    const HT_SIZE: usize = 1 << 19;
    const HT_MASK: usize = HT_SIZE - 1;
    let mut ht = vec![Slot::default(); HT_SIZE];
    let mut arena: Vec<u8> = Vec::with_capacity(1 << 21);
    let mut unique_words = 0u32;

    let mut i = 0usize;
    while i < n {
        if !is_alpha(p[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && is_alpha(p[j]) {
            j += 1;
        }
        let len = j - i;
        if (2..=24).contains(&len) {
            let word = &p[i..j];
            if word_form(word) >= 0 {
                let h = fnv1a_lower(word);
                let mut pos = (h as usize) & HT_MASK;
                for _ in 0..32 {
                    let s = &mut ht[pos];
                    if s.hash == 0 {
                        if unique_words < 350_000 {
                            s.hash = h;
                            s.off = arena.len() as u32;
                            s.len = len as u8;
                            s.freq = 1;
                            for &b in word {
                                arena.push(to_lower(b));
                            }
                            unique_words += 1;
                        }
                        break;
                    }
                    if s.hash == h
                        && s.len as usize == len
                        && eq_lower(word, &arena[s.off as usize..s.off as usize + len])
                    {
                        s.freq += 1;
                        break;
                    }
                    pos = (pos + 1) & HT_MASK;
                }
            }
        }
        i = j;
    }

    let mut words: Vec<WordEntry> = Vec::with_capacity((unique_words as usize).min(65536));
    for s in &ht {
        if s.hash == 0 {
            continue;
        }
        // Same scoring as the C++ reference: raw frequency for sort_mode 3 and for 2-byte words.
        let sc = if sort_mode == 3 || s.len == 2 {
            s.freq
        } else if s.len == 3 {
            s.freq * 2
        } else {
            s.freq * (s.len as u32 - 2)
        };
        if (s.len == 2 && s.freq >= 200)
            || (s.len == 3 && s.freq >= 8 && s.freq > (s.len as u32 + 6))
            || (s.len >= 4 && s.freq >= 6 && s.freq * (s.len as u32 - 3) > (s.len as u32 + 4))
        {
            words.push(WordEntry {
                off: s.off,
                score: sc,
                len: s.len,
            });
        }
    }
    // Release 8 MB Pass-1 hash table before sorting and MDL clustering.
    drop(ht);
    if words.len() < 64 {
        return None;
    }

    const N1: usize = 64;
    const N2: usize = 56;
    const MAX_2B: usize = N1 + N2 * 128; // 7,232
    const CAP_WORDS: usize = 60_000;

    // Deterministic canonical tie-breaking (C++ std::sort breaks equal-score ties arbitrarily).
    // For sort_mode == 3 (score = freq), preferring longer words packs more savings into 2-byte codes.
    if sort_mode == 3 {
        words.sort_unstable_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| b.len.cmp(&a.len))
                .then_with(|| a.off.cmp(&b.off))
        });
    } else {
        words.sort_unstable_by(|a, b| b.score.cmp(&a.score).then_with(|| a.off.cmp(&b.off)));
    }
    if words.len() > CAP_WORDS {
        words.truncate(CAP_WORDS);
    }

    // Drop len==2 words past N1, and len==3 words past MAX_2B
    if words.len() > N1 {
        let mut dst = N1;
        for k in N1..words.len() {
            if words[k].len == 2 {
                continue;
            }
            if dst >= MAX_2B && words[k].len == 3 {
                continue;
            }
            words[dst] = words[k];
            dst += 1;
        }
        words.truncate(dst);
    }

    let num_words = words.len();
    let n1 = num_words.min(N1);
    let n2_end = num_words.min(MAX_2B);

    let cmp_rev = |a: &WordEntry, b: &WordEntry| -> core::cmp::Ordering {
        let pa = &arena[a.off as usize..a.off as usize + a.len as usize];
        let pb = &arena[b.off as usize..b.off as usize + b.len as usize];
        let ml = (a.len as usize).min(b.len as usize);
        for k in 1..=ml {
            let ca = pa[a.len as usize - k];
            let cb = pb[b.len as usize - k];
            if ca != cb {
                return ca.cmp(&cb);
            }
        }
        a.len.cmp(&b.len)
    };

    let mut ht2: Vec<Slot2> = Vec::new();
    let mut ht2_mask = 0usize;

    if sort_mode == 1 {
        let cmp_alpha = |a: &WordEntry, b: &WordEntry| -> core::cmp::Ordering {
            let pa = &arena[a.off as usize..a.off as usize + a.len as usize];
            let pb = &arena[b.off as usize..b.off as usize + b.len as usize];
            pa.cmp(pb)
        };
        if n2_end > n1 {
            words[n1..n2_end].sort_unstable_by(cmp_alpha);
        }
        if num_words > n2_end {
            words[n2_end..].sort_unstable_by(cmp_alpha);
        }
    } else if sort_mode == 2 || sort_mode == 3 {
        if sort_mode == 3 && n2_end > n1 + 256 {
            let mut th_sz = 16384usize;
            while th_sz < num_words * 3 {
                th_sz <<= 1;
            }
            let th_mask = th_sz - 1;
            let mut th = vec![Slot2::default(); th_sz];
            for (id, w) in words.iter().enumerate() {
                let h = fnv1a_lower(&arena[w.off as usize..w.off as usize + w.len as usize]);
                let mut pos = (h as usize) & th_mask;
                while th[pos].hash != 0 {
                    pos = (pos + 1) & th_mask;
                }
                th[pos] = Slot2 {
                    hash: h,
                    off: w.off,
                    id: id as u16,
                    len: w.len,
                };
            }
            let grp = semantic_cluster_mdl(
                p,
                num_words,
                |w| {
                    let form = word_form(w);
                    if form < 0 {
                        return (-1, form);
                    }
                    let h = fnv1a_lower(w);
                    let mut pos = (h as usize) & th_mask;
                    while th[pos].hash != 0 {
                        let s = &th[pos];
                        if s.hash == h
                            && s.len as usize == w.len()
                            && eq_lower(w, &arena[s.off as usize..s.off as usize + w.len()])
                        {
                            return (s.id as i32, form);
                        }
                        pos = (pos + 1) & th_mask;
                    }
                    (-1, form)
                },
                mdl_groups,
                mdl_gflat,
            );
            let mut ord: Vec<usize> = (0..num_words).collect();
            ord[..n1].sort_unstable_by(|&a, &b| grp[a].cmp(&grp[b]).then_with(|| a.cmp(&b)));
            if n2_end > n1 {
                ord[n1..n2_end].sort_unstable_by(|&a, &b| {
                    grp[a].cmp(&grp[b]).then_with(|| cmp_rev(&words[a], &words[b]))
                });
            }
            if num_words > n2_end {
                ord[n2_end..].sort_unstable_by(|&a, &b| {
                    grp[a].cmp(&grp[b]).then_with(|| cmp_rev(&words[a], &words[b]))
                });
            }
            let mut inv_ord = vec![0u16; num_words];
            for (new_id, &old_id) in ord.iter().enumerate() {
                inv_ord[old_id] = new_id as u16;
            }
            // Update `th[pos].id` in-place and reuse directly as Pass-2 lookup table `ht2`.
            for s in &mut th {
                if s.hash != 0 {
                    s.id = inv_ord[s.id as usize];
                }
            }
            let reord: Vec<WordEntry> = ord.iter().map(|&k| words[k]).collect();
            words = reord;
            ht2 = th;
            ht2_mask = th_mask;
        } else {
            if n2_end > n1 {
                words[n1..n2_end].sort_unstable_by(cmp_rev);
            }
            if num_words > n2_end {
                words[n2_end..].sort_unstable_by(cmp_rev);
            }
        }
    }

    // Build compact lookup hash table for Pass 2 if not already built and remapped in-place.
    if ht2.is_empty() {
        let mut ht2_size = 16384usize;
        while ht2_size < num_words * 3 {
            ht2_size <<= 1;
        }
        ht2_mask = ht2_size - 1;
        ht2 = vec![Slot2::default(); ht2_size];
        for (id, w) in words.iter().enumerate() {
            let h = fnv1a_lower(&arena[w.off as usize..w.off as usize + w.len as usize]);
            let mut pos = (h as usize) & ht2_mask;
            while ht2[pos].hash != 0 {
                pos = (pos + 1) & ht2_mask;
            }
            ht2[pos] = Slot2 {
                hash: h,
                off: w.off,
                id: id as u16,
                len: w.len,
            };
        }
    }

    // Write header (7 bytes) + dictionary (words separated by '\n')
    let mut out = Vec::with_capacity(n * 3 / 4 + 131_072);
    out.push(esc);
    out.push(f_cap);
    out.push(f_upp);
    out.push(n1 as u8);
    out.push(N2 as u8);
    out.push((num_words & 0xFF) as u8);
    out.push((num_words >> 8) as u8);
    for w in &words {
        out.extend_from_slice(&arena[w.off as usize..w.off as usize + w.len as usize]);
        out.push(b'\n');
    }

    // Pass 2: encode body
    let mut i = 0usize;
    while i < n {
        let c = p[i];
        if is_alpha(c) {
            let mut j = i + 1;
            while j < n && is_alpha(p[j]) {
                j += 1;
            }
            let len = j - i;
            let mut encoded = false;
            if (2..=24).contains(&len) {
                let word = &p[i..j];
                let form = word_form(word);
                if form >= 0 {
                    let h = fnv1a_lower(word);
                    let mut pos = (h as usize) & ht2_mask;
                    while ht2[pos].hash != 0 {
                        let s = &ht2[pos];
                        if s.hash == h
                            && s.len as usize == len
                            && eq_lower(word, &arena[s.off as usize..s.off as usize + len])
                        {
                            if form == 1 {
                                out.push(f_cap);
                            } else if form == 2 {
                                out.push(f_upp);
                            }
                            let id = s.id as usize;
                            if id < n1 {
                                out.push((128 + id) as u8);
                            } else if id < MAX_2B {
                                let idx = id - n1;
                                out.push((128 + n1 + (idx >> 7)) as u8);
                                out.push((128 + (idx & 127)) as u8);
                            } else {
                                let idx = id - MAX_2B;
                                out.push((128 + n1 + N2 + (idx >> 14)) as u8);
                                out.push((128 + ((idx >> 7) & 127)) as u8);
                                out.push((128 + (idx & 127)) as u8);
                            }
                            encoded = true;
                            break;
                        }
                        pos = (pos + 1) & ht2_mask;
                    }
                }
            }
            if !encoded {
                out.extend_from_slice(&p[i..j]);
            }
            i = j;
            continue;
        }

        if c >= 128 || c == esc || c == f_cap || c == f_upp {
            out.push(esc);
        }
        out.push(c);
        i += 1;
    }

    if out.len() + (n / 20) < n {
        Some(out)
    } else {
        None
    }
}

pub fn fast_wrt_decode(inp: &[u8], out: &mut [u8]) -> bool {
    let in_size = inp.len();
    let orig_size = out.len();
    if in_size < 7 {
        return false;
    }
    let esc = inp[0];
    let f_cap = inp[1];
    let f_upp = inp[2];
    let n1 = inp[3] as usize;
    let n2 = inp[4] as usize;
    let num_words = (inp[5] as usize) | ((inp[6] as usize) << 8);
    if n1 + n2 > 128 || num_words > 65535 {
        return false;
    }
    let max_2b = n1 + n2 * 128;

    let mut dict: Vec<(u32, u8)> = Vec::with_capacity(num_words);
    let mut ip = 7usize;
    for _ in 0..num_words {
        let start = ip;
        while ip < in_size && inp[ip] != b'\n' {
            ip += 1;
        }
        if ip >= in_size || ip == start || ip - start > 64 {
            return false;
        }
        dict.push((start as u32, (ip - start) as u8));
        ip += 1;
    }

    let mut op = 0usize;
    let mut pending_form = 0u8;
    while ip < in_size {
        let c = inp[ip];
        ip += 1;
        if c >= 128 {
            let lead = (c - 128) as usize;
            let id = if lead < n1 {
                lead
            } else if lead < n1 + n2 {
                if ip >= in_size {
                    return false;
                }
                let c2 = inp[ip];
                ip += 1;
                if c2 < 128 {
                    return false;
                }
                n1 + ((lead - n1) << 7) + (c2 - 128) as usize
            } else {
                if ip + 1 >= in_size {
                    return false;
                }
                let c2 = inp[ip];
                let c3 = inp[ip + 1];
                ip += 2;
                if c2 < 128 || c3 < 128 {
                    return false;
                }
                max_2b
                    + ((lead - n1 - n2) << 14)
                    + (((c2 - 128) as usize) << 7)
                    + (c3 - 128) as usize
            };
            if id >= num_words {
                return false;
            }
            let (woff, wlen) = dict[id];
            let wlen = wlen as usize;
            if op + wlen > orig_size {
                return false;
            }
            let wp = &inp[woff as usize..woff as usize + wlen];
            if pending_form == 0 {
                out[op..op + wlen].copy_from_slice(wp);
            } else if pending_form == 1 {
                out[op] = wp[0] & !32;
                if wlen > 1 {
                    out[op + 1..op + wlen].copy_from_slice(&wp[1..]);
                }
            } else {
                for k in 0..wlen {
                    out[op + k] = wp[k] & !32;
                }
            }
            op += wlen;
            pending_form = 0;
        } else if c == f_cap {
            pending_form = 1;
        } else if c == f_upp {
            pending_form = 2;
        } else if c == esc {
            if ip >= in_size || op >= orig_size {
                return false;
            }
            out[op] = inp[ip];
            ip += 1;
            op += 1;
        } else {
            if op >= orig_size {
                return false;
            }
            out[op] = c;
            op += 1;
        }
    }
    op == orig_size && pending_form == 0
}
