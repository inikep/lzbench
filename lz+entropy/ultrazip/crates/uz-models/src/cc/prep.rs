// Fast lossless preprocessing for cc (fcm):
//   PREP_NONE = 0 : raw bytes
//   PREP_WRT  = 1 : 1-pass frequency-sorted word dictionary (1B top-64 + 2B 7808 words)
//                   with deterministic integer MDL hierarchical binary-tree clustering (L5-L9)
//   PREP_EXE  = 2 : bijective 24-bit x86 E8/E9 CALL/JMP relative->absolute filter
use std::sync::OnceLock;
use uz_transforms::repr::biject_v2::bcj_x86_forward_inplace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrepKind {
    None = 0,
    Wrt = 1,
    Exe = 2,
}

impl PrepKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Wrt),
            2 => Some(Self::Exe),
            _ => None,
        }
    }
}

#[inline(always)]
fn is_lower(c: u8) -> bool {
    c.is_ascii_lowercase()
}

#[inline(always)]
fn is_upper(c: u8) -> bool {
    c.is_ascii_uppercase()
}

#[inline(always)]
fn is_alpha(c: u8) -> bool {
    is_lower(c) || is_upper(c)
}

fn detect_prep_at(p: &[u8], off: usize) -> PrepKind {
    let sample = (p.len() - off).min(65536);
    let sp = &p[off..off + sample];
    let mut ascii_print = 0usize;
    let mut letters = 0usize;
    let mut spaces = 0usize;
    let mut high_bytes = 0usize;
    let mut e89_total = 0usize;
    let mut e89_near = 0usize;
    for i in 0..sample {
        let c = sp[i];
        if (32..=126).contains(&c) || c == b'\n' || c == b'\r' || c == b'\t' {
            ascii_print += 1;
        }
        if is_alpha(c) {
            letters += 1;
        }
        if c == b' ' {
            spaces += 1;
        }
        if c >= 128 {
            high_bytes += 1;
        }
        if (c == 0xE8 || c == 0xE9) && i + 4 < sample {
            e89_total += 1;
            let b4 = sp[i + 4];
            if b4 == 0x00 || b4 == 0xFF {
                e89_near += 1;
            }
        }
    }
    if ascii_print * 100 >= sample * 85
        && letters * 100 >= sample * 40
        && spaces * 100 >= sample * 4
        && high_bytes * 100 <= sample * 8
    {
        return PrepKind::Wrt;
    }
    if p.len() >= 16384 && e89_near >= 64 && e89_near * 100 >= e89_total * 20 {
        return PrepKind::Exe;
    }
    PrepKind::None
}

pub fn detect_prep(p: &[u8]) -> PrepKind {
    if p.len() < 4096 {
        return PrepKind::None;
    }
    let k0 = detect_prep_at(p, 0);
    if k0 != PrepKind::None {
        return k0;
    }
    if p.len() > 131072 {
        return detect_prep_at(p, p.len() / 4);
    }
    PrepKind::None
}

// ---- Bijective 24-bit x86 E8/E9 filter --------------------------------------
// The same transform as the `biject_v2` representation, so the code is shared.
pub use uz_transforms::repr::biject_v2::bcj_x86_inverse_inplace as exe_decode_inplace;

pub fn exe_encode(p: &[u8]) -> Vec<u8> {
    let mut out = p.to_vec();
    bcj_x86_forward_inplace(&mut out);
    out
}

// ---- Deterministic Integer MDL Hierarchical Binary-Tree Word Clusterer ------
struct Map64 {
    key: Vec<u64>,
    val: Vec<u32>,
    mask: usize,
    used: usize,
}

impl Map64 {
    const EMPTY: u64 = !0u64;

    fn new() -> Self {
        let cap = 1usize << 12;
        Self {
            key: vec![Self::EMPTY; cap],
            val: vec![0u32; cap],
            mask: cap - 1,
            used: 0,
        }
    }

    #[inline(always)]
    fn slot_of(k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize
    }

    #[inline]
    fn inc(&mut self, k: u64) {
        if self.used * 2 > self.mask {
            let ok = std::mem::take(&mut self.key);
            let ov = std::mem::take(&mut self.val);
            self.mask = self.mask * 2 + 1;
            self.key = vec![Self::EMPTY; self.mask + 1];
            self.val = vec![0u32; self.mask + 1];
            for j in 0..ok.len() {
                if ok[j] != Self::EMPTY {
                    let mut i = Self::slot_of(ok[j]) & self.mask;
                    while self.key[i] != Self::EMPTY {
                        i = (i + 1) & self.mask;
                    }
                    self.key[i] = ok[j];
                    self.val[i] = ov[j];
                }
            }
        }
        // Invariant: `key.len() == val.len() == mask + 1`, so every `i & mask` is in bounds.
        let mut i = Self::slot_of(k) & self.mask;
        loop {
            // SAFETY: `i <= mask < key.len()` (invariant above).
            let ki = unsafe { *self.key.get_unchecked(i) };
            if ki == k {
                // SAFETY: `i <= mask < val.len()`.
                unsafe { *self.val.get_unchecked_mut(i) += 1 };
                return;
            }
            if ki == Self::EMPTY {
                // SAFETY: `i <= mask < key.len() == val.len()`.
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

impl Log2Table {
    fn get() -> &'static Self {
        static TBL: OnceLock<Log2Table> = OnceLock::new();
        TBL.get_or_init(|| {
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
    fn eval(&self, x: u64) -> i64 {
        let n = if x == 0 { 0 } else { 63 - x.leading_zeros() as usize };
        let m = if n >= 24 { x >> (n - 24) } else { x << (24 - n) };
        let j = ((m >> 16) & 255) as usize;
        let f = m & 0xffff;
        let tj = self.t[j] as u64;
        let tj1 = self.t[j + 1] as u64;
        (n as i64) * 65536 + tj as i64 + (((tj1 - tj) * f) >> 16) as i64
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
fn accumulate_neg_row(neg: &mut [u64], row: &[u32], c: u32) {
    use core::arch::x86_64::*;
    let k = neg.len();
    debug_assert_eq!(row.len(), k);
    let vc = _mm256_set1_epi64x(c as i64);
    let mut g = 0usize;
    let nptr = neg.as_mut_ptr();
    let rptr = row.as_ptr();
    while g + 8 <= k {
        // SAFETY: `g + 8 <= k == neg.len() == row.len()`.
        unsafe {
            let r0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(rptr.add(g) as *const __m128i));
            let r1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(rptr.add(g + 4) as *const __m128i));
            let a0 = _mm256_loadu_si256(nptr.add(g) as *const __m256i);
            let a1 = _mm256_loadu_si256(nptr.add(g + 4) as *const __m256i);
            let p0 = _mm256_mul_epu32(vc, r0);
            let p1 = _mm256_mul_epu32(vc, r1);
            _mm256_storeu_si256(nptr.add(g) as *mut __m256i, _mm256_add_epi64(a0, p0));
            _mm256_storeu_si256(nptr.add(g + 4) as *mut __m256i, _mm256_add_epi64(a1, p1));
        }
        g += 8;
    }
    while g + 4 <= k {
        // SAFETY: `g + 4 <= k == neg.len() == row.len()`.
        unsafe {
            let r0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(rptr.add(g) as *const __m128i));
            let a0 = _mm256_loadu_si256(nptr.add(g) as *const __m256i);
            let p0 = _mm256_mul_epu32(vc, r0);
            _mm256_storeu_si256(nptr.add(g) as *mut __m256i, _mm256_add_epi64(a0, p0));
        }
        g += 4;
    }
    let cu = c as u64;
    while g < k {
        neg[g] += cu * (row[g] as u64);
        g += 1;
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn accumulate_neg_row(neg: &mut [u64], row: &[u32], c: u32) {
    let cu = c as u64;
    for (acc, &r) in neg.iter_mut().zip(row.iter()) {
        *acc += cu * (r as u64);
    }
}

fn semantic_cluster_mdl<F>(
    p: &[u8],
    nw: usize,
    mut find_rank: F,
    groups: i32,
    gflat: i32,
) -> Vec<u16>
where
    F: FnMut(&[u8]) -> (i32, i32), // returns (rank, form)
{
    let mut grp_out = vec![0u16; nw];
    if nw < 64 {
        return grp_out;
    }
    const R: u32 = 256;
    const FB: u32 = 3;
    const NONE: u32 = 0xffff_ffff;
    const MAX_SCAN: usize = 32 << 20;
    const MAX_ROUNDS: i32 = 18;

    let mut kall = groups.clamp(2, 16384) as u32;
    let mut k_flat = gflat.clamp(2, 512) as u32;
    while (kall & (kall - 1)) != 0 {
        kall += 1;
    }
    while (k_flat & (k_flat - 1)) != 0 {
        k_flat += 1;
    }
    if k_flat > kall {
        k_flat = kall;
    }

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
    let is_a = |c: u8| -> bool { ((c | 32).wrapping_sub(b'a')) < 26 };

    let lim = p.len().min(MAX_SCAN);
    let mut obs: Vec<(u64, u32)> = Vec::new();
    let mut first: Vec<u32> = Vec::new();

    let mut collect = |bygroup: bool, grp: &[u16], obs: &mut Vec<(u64, u32)>, first: &mut Vec<u32>| {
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
        let mut seen = Map64::new();
        let mut prev = NONE;
        let mut prevend = usize::MAX;
        let mut waiting = false;
        let mut i = 0usize;
        while i < lim {
            if !is_a(p[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < lim && is_a(p[j]) {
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
                seen.inc(((prev as u64) << 16) | ((fa + FB + wordfeat(k)) as u64));
            }
            waiting = false;
            if k != NONE {
                let mut feat = b'\n' as u32;
                if i > 0 && p[i - 1] != b' ' {
                    feat = fold(p[i - 1]);
                } else if i > 0 && prevend == i - 1 {
                    feat = wordfeat(prev);
                } else if i >= 2 {
                    feat = 128 + fold(p[i - 2]);
                }
                seen.inc(((k as u64) << 16) | (feat as u64));
                let f_idx = if (0..3).contains(&form) { form as u32 } else { 0 };
                seen.inc(((k as u64) << 16) | ((fa + f_idx) as u64));
                feat = b'\n' as u32;
                if j < lim && p[j] != b' ' {
                    feat = fold(p[j]);
                } else if j + 1 < lim && is_a(p[j + 1]) {
                    waiting = true;
                } else if j + 1 < lim {
                    feat = 128 + fold(p[j + 1]);
                }
                if !waiting {
                    seen.inc(((k as u64) << 16) | ((fa + FB + feat) as u64));
                }
            }
            prev = k;
            prevend = j;
            i = j;
        }
        obs.clear();
        obs.reserve(seen.used);
        for idx in 0..=seen.mask {
            if seen.key[idx] != Map64::EMPTY {
                obs.push((seen.key[idx], seen.val[idx]));
            }
        }
        obs.sort_unstable();
        first.clear();
        first.resize(nw + 1, 0);
        for &(key, _) in obs.iter() {
            first[((key >> 16) as usize) + 1] += 1;
        }
        for k in 0..nw {
            first[k + 1] += first[k];
        }
    };

    let lg = Log2Table::get();
    let k_usize = k_flat as usize;
    // Transposed [ft][g] layout: each feature row has `k_usize` contiguous groups for AVX2 accumulation.
    let mut n_cnt = vec![0u32; nf * k_usize];
    let mut ln_cnt = vec![0u32; nf * k_usize];
    let mut t_cnt = vec![0u64; k_usize * 3];
    let mut lt_cnt = vec![0i64; k_usize * 3];

    let move_word = |k: usize,
                     g: usize,
                     in_: bool,
                     obs: &[(u64, u32)],
                     first: &[u32],
                     n_cnt: &mut [u32],
                     ln_cnt: &mut [u32],
                     t_cnt: &mut [u64],
                     lt_cnt: &mut [i64]| {
        let lo = first[k] as usize;
        let hi = first[k + 1] as usize;
        let gt = g * 3;
        for &(key, c) in &obs[lo..hi] {
            let ft = (key & 0xffff) as u32;
            let idx = (ft as usize) * k_usize + g;
            let p_idx = part(ft);
            // SAFETY: feature ids are `< nf` by construction (max `2 * fa + FB - 1`) and
            // `g < k_usize`, so `idx < nf * k_usize == n_cnt.len() == ln_cnt.len()`;
            // `p_idx < 3` so `gt + p_idx < k_usize * 3 == t_cnt.len()`.
            unsafe {
                let x = n_cnt.get_unchecked_mut(idx);
                let t = t_cnt.get_unchecked_mut(gt + p_idx);
                if in_ {
                    *x += c;
                    *t += c as u64;
                } else {
                    *x -= c;
                    *t -= c as u64;
                }
                *ln_cnt.get_unchecked_mut(idx) = lg.eval(*x as u64 + 1) as u32;
            }
        }
        for s in 0..3 {
            lt_cnt[gt + s] = lg.eval(t_cnt[gt + s] + fsize[s]);
        }
    };

    let settle = |pairs: bool,
                  grp_out: &mut [u16],
                  obs: &[(u64, u32)],
                  first: &[u32],
                  n_cnt: &mut [u32],
                  ln_cnt: &mut [u32],
                  t_cnt: &mut [u64],
                  lt_cnt: &mut [i64]| {
        n_cnt.fill(0);
        ln_cnt.fill(0);
        t_cnt.fill(0);
        for row in lt_cnt.as_chunks_mut::<3>().0 {
            for (slot, &fs) in row.iter_mut().zip(&fsize) {
                *slot = lg.eval(fs);
            }
        }
        for (k, &g) in grp_out[..nw].iter().enumerate() {
            move_word(k, g as usize, true, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
        }
        #[repr(C, align(32))]
        struct AlignNeg([u64; 512]);
        let mut neg_buf = AlignNeg([0u64; 512]);
        for _ in 0..MAX_ROUNDS {
            let mut moved = 0usize;
            for k in 0..nw {
                let cur = grp_out[k] as usize;
                move_word(k, cur, false, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
                let o_lo = first[k] as usize;
                let o_hi = first[k + 1] as usize;
                let best = if pairs {
                    let lo = cur & !1;
                    let mut sum_c = [0i64; 3];
                    let mut neg0 = 0u64;
                    let mut neg1 = 0u64;
                    for &(key, c) in &obs[o_lo..o_hi] {
                        let ft = (key & 0xffff) as u32;
                        sum_c[part(ft)] += c as i64;
                        let base = (ft as usize) * k_usize + lo;
                        let cu = c as u64;
                        // SAFETY: `ft < nf`, and `lo` is even with `lo < k_usize` (a power of
                        // two >= 2), so `base + 1 < nf * k_usize == ln_cnt.len()`.
                        unsafe {
                            neg0 += cu * (*ln_cnt.get_unchecked(base) as u64);
                            neg1 += cu * (*ln_cnt.get_unchecked(base + 1) as u64);
                        }
                    }
                    let gt0 = lo * 3;
                    let gt1 = (lo + 1) * 3;
                    let cost0 = sum_c[0] * lt_cnt[gt0]
                        + sum_c[1] * lt_cnt[gt0 + 1]
                        + sum_c[2] * lt_cnt[gt0 + 2]
                        - neg0 as i64;
                    let cost1 = sum_c[0] * lt_cnt[gt1]
                        + sum_c[1] * lt_cnt[gt1 + 1]
                        + sum_c[2] * lt_cnt[gt1 + 2]
                        - neg1 as i64;
                    if cost0 == cost1 {
                        cur
                    } else if cost1 < cost0 {
                        lo + 1
                    } else {
                        lo
                    }
                } else {
                    let neg = &mut neg_buf.0[..k_usize];
                    neg.fill(0);
                    let mut sum_c = [0i64; 3];
                    for &(key, c) in &obs[o_lo..o_hi] {
                        let ft = (key & 0xffff) as u32;
                        sum_c[part(ft)] += c as i64;
                        let row_off = (ft as usize) * k_usize;
                        // SAFETY: `ft < nf`, so `row_off + k_usize <= nf * k_usize == ln_cnt.len()`.
                        let row = unsafe { ln_cnt.get_unchecked(row_off..row_off + k_usize) };
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        // SAFETY: AVX2 is statically enabled via `cfg(target_feature = "avx2")`.
                        unsafe {
                            accumulate_neg_row(neg, row, c);
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                        accumulate_neg_row(neg, row, c);
                    }
                    let mut best = cur;
                    let mut bestcost = 0i64;
                    for (g, &ng) in neg.iter().enumerate() {
                        let gt = g * 3;
                        let cost = sum_c[0] * lt_cnt[gt]
                            + sum_c[1] * lt_cnt[gt + 1]
                            + sum_c[2] * lt_cnt[gt + 2]
                            - ng as i64;
                        if g == 0 || cost < bestcost || (cost == bestcost && g == cur) {
                            best = g;
                            bestcost = cost;
                        }
                    }
                    best
                };
                move_word(k, best, true, obs, first, n_cnt, ln_cnt, t_cnt, lt_cnt);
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
    let mut half = vec![0u32; k_usize];
    let mut g_step = 1u32;
    while g_step < k_flat {
        for x in grp_out.iter_mut() {
            let idx = *x as usize;
            let h = half[idx];
            half[idx] = h + 1;
            *x = 2 * (*x) + (h & 1) as u16;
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

    let mut byg: Vec<usize> = (0..nw).collect();
    byg.sort_by_key(|&k| grp_out[k]);
    let mut todo: Vec<(usize, usize, u32)> = Vec::new();
    let mut lo = 0usize;
    while lo < nw {
        let mut hi = lo + 1;
        while hi < nw && grp_out[byg[hi]] == grp_out[byg[lo]] {
            hi += 1;
        }
        todo.push((lo, hi, 0));
        lo = hi;
    }

    let mut path = vec![0u16; nw];
    let mut side = vec![0u8; nw];
    n_cnt.fill(0);
    ln_cnt.fill(0);
    let mut left: Vec<usize> = Vec::new();
    let mut right: Vec<usize> = Vec::new();

    while let Some((r_lo, r_hi, r_level)) = todo.pop() {
        if r_level == depth {
            continue;
        }
        if r_hi - r_lo < 2 {
            for &k in &byg[r_lo..r_hi] {
                path[k] <<= depth - r_level;
            }
            continue;
        }
        for s in 0..6 {
            t_cnt[s] = 0;
            lt_cnt[s] = lg.eval(fsize[s % 3]);
        }
        for (off, &k) in byg[r_lo..r_hi].iter().enumerate() {
            side[k] = (off & 1) as u8;
            move_word(
                k,
                side[k] as usize,
                true,
                &obs,
                &first,
                &mut n_cnt,
                &mut ln_cnt,
                &mut t_cnt,
                &mut lt_cnt,
            );
        }
        for _ in 0..MAX_ROUNDS {
            let mut moved = 0usize;
            for &k in &byg[r_lo..r_hi] {
                let cur = side[k] as usize;
                move_word(
                    k,
                    cur,
                    false,
                    &obs,
                    &first,
                    &mut n_cnt,
                    &mut ln_cnt,
                    &mut t_cnt,
                    &mut lt_cnt,
                );
                let mut sum_c = [0i64; 3];
                let mut neg0 = 0u64;
                let mut neg1 = 0u64;
                let o_lo = first[k] as usize;
                let o_hi = first[k + 1] as usize;
                for &(key, c) in &obs[o_lo..o_hi] {
                    let ft = (key & 0xffff) as u32;
                    sum_c[part(ft)] += c as i64;
                    let base = (ft as usize) * k_usize;
                    let cu = c as u64;
                    // SAFETY: `ft < nf` and `k_usize >= 2`, so `base + 1 < nf * k_usize == ln_cnt.len()`.
                    unsafe {
                        neg0 += cu * (*ln_cnt.get_unchecked(base) as u64);
                        neg1 += cu * (*ln_cnt.get_unchecked(base + 1) as u64);
                    }
                }
                let cost0 = sum_c[0] * lt_cnt[0] + sum_c[1] * lt_cnt[1] + sum_c[2] * lt_cnt[2]
                    - neg0 as i64;
                let cost1 = sum_c[0] * lt_cnt[3] + sum_c[1] * lt_cnt[4] + sum_c[2] * lt_cnt[5]
                    - neg1 as i64;
                let best = if cost0 == cost1 {
                    cur
                } else if cost1 < cost0 {
                    1
                } else {
                    0
                };
                move_word(
                    k,
                    best,
                    true,
                    &obs,
                    &first,
                    &mut n_cnt,
                    &mut ln_cnt,
                    &mut t_cnt,
                    &mut lt_cnt,
                );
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
            let o_lo = first[k] as usize;
            let o_hi = first[k + 1] as usize;
            for &(key, _) in &obs[o_lo..o_hi] {
                let base = ((key & 0xffff) as usize) * k_usize;
                // SAFETY: feature id `< nf` and `k_usize >= 2`, so `base + 1` is in bounds of
                // `n_cnt` and `ln_cnt` (both `nf * k_usize` long).
                unsafe {
                    *n_cnt.get_unchecked_mut(base) = 0;
                    *n_cnt.get_unchecked_mut(base + 1) = 0;
                    *ln_cnt.get_unchecked_mut(base) = 0;
                    *ln_cnt.get_unchecked_mut(base + 1) = 0;
                }
            }
            path[k] = 2 * path[k] + side[k] as u16;
        }
        // Stable partition byg[r_lo..r_hi] by side[k] == 0
        left.clear();
        right.clear();
        for &k in &byg[r_lo..r_hi] {
            if side[k] == 0 {
                left.push(k);
            } else {
                right.push(k);
            }
        }
        let mid = r_lo + left.len();
        byg[r_lo..mid].copy_from_slice(&left);
        byg[mid..r_hi].copy_from_slice(&right);
        todo.push((mid, r_hi, r_level + 1));
        todo.push((r_lo, mid, r_level + 1));
    }
    for k in 0..nw {
        grp_out[k] = (grp_out[k] << depth) | path[k];
    }
    grp_out
}

// ---- Fast 1-pass Word Dictionary (WRT) --------------------------------------
struct WrtWord {
    key64: u64,
    off: u32,
    count: u32,
    code: i32,
    len: u8,
}

// Fused case classification + lowercase copy + FNV-1a hash + inline 8-byte key.
// Returns (class: 0=lower, 1=Cap, 2=UPPER, -1=mixed, hash, key64).
#[inline(always)]
fn classify_and_fnv1a(w: &[u8], lower_out: &mut [u8; 32]) -> (i32, u64, u64) {
    let len = w.len();
    let c0 = w[0];
    let first_up = is_upper(c0);
    let l0 = if first_up { c0 + 32 } else { c0 };
    lower_out[0] = l0;
    let mut h = (0xcbf2_9ce4_8422_2325u64 ^ (l0 as u64)).wrapping_mul(0x0100_0000_01b3);
    let mut key64 = l0 as u64;
    let mut any_up = false;
    let mut any_lo = false;
    for i in 1..len {
        let c = w[i];
        let lc = if is_upper(c) {
            any_up = true;
            c + 32
        } else {
            any_lo = true;
            c
        };
        lower_out[i] = lc;
        h = (h ^ (lc as u64)).wrapping_mul(0x0100_0000_01b3);
        if i < 8 {
            key64 |= (lc as u64) << (i * 8);
        }
    }
    let cls = if !first_up {
        if any_up { -1 } else { 0 }
    } else if !any_up {
        1
    } else if !any_lo {
        2
    } else {
        -1
    };
    if h == 0 {
        h = 1;
    }
    (cls, h, key64)
}

struct WrtTable {
    ht: Vec<i32>,
    pool: Vec<u8>,
    words: Vec<WrtWord>,
}

impl WrtTable {
    const HT_BITS: usize = 17;
    const HT_MASK: usize = (1 << Self::HT_BITS) - 1;
    const MAX_UNIQUE: usize = 65536;

    fn new() -> Self {
        Self {
            ht: vec![-1i32; 1 << Self::HT_BITS],
            pool: Vec::with_capacity(1 << 19),
            words: Vec::with_capacity(16384),
        }
    }

    #[inline]
    fn find_or_insert_hashed(&mut self, lw: &[u8], h: u64, key64: u64) -> i32 {
        let len = lw.len();
        let mut slot = ((h ^ (h >> 32)) as usize) & Self::HT_MASK;
        loop {
            // SAFETY: `slot <= HT_MASK < ht.len() == 1 << HT_BITS`.
            let id = unsafe { *self.ht.get_unchecked(slot) };
            if id < 0 {
                if self.words.len() >= Self::MAX_UNIQUE {
                    return -1;
                }
                let new_id = self.words.len() as i32;
                let off = self.pool.len() as u32;
                self.pool.extend_from_slice(lw);
                self.words.push(WrtWord {
                    key64,
                    off,
                    count: 1,
                    code: -1,
                    len: len as u8,
                });
                // SAFETY: `slot <= HT_MASK < ht.len()`.
                unsafe { *self.ht.get_unchecked_mut(slot) = new_id };
                return new_id;
            }
            // SAFETY: `ht` only stores ids `0..words.len()` (pushed just before insertion).
            let w = unsafe { self.words.get_unchecked_mut(id as usize) };
            if w.len as usize == len
                && w.key64 == key64
                && (len <= 8 || {
                    let start = w.off as usize;
                    self.pool[start + 8..start + len] == lw[8..]
                })
            {
                w.count += 1;
                return id;
            }
            slot = (slot + 1) & Self::HT_MASK;
        }
    }

    #[inline]
    fn find_hashed(&self, lw: &[u8], h: u64, key64: u64) -> i32 {
        let len = lw.len();
        let mut slot = ((h ^ (h >> 32)) as usize) & Self::HT_MASK;
        loop {
            // SAFETY: `slot <= HT_MASK < ht.len() == 1 << HT_BITS`.
            let id = unsafe { *self.ht.get_unchecked(slot) };
            if id < 0 {
                return -1;
            }
            // SAFETY: `ht` only stores ids `0..words.len()`.
            let w = unsafe { self.words.get_unchecked(id as usize) };
            if w.len as usize == len
                && w.key64 == key64
                && (len <= 8 || {
                    let start = w.off as usize;
                    self.pool[start + 8..start + len] == lw[8..]
                })
            {
                return id;
            }
            slot = (slot + 1) & Self::HT_MASK;
        }
    }
}

pub fn wrt_encode(
    p: &[u8],
    semantic: bool,
    mdl_groups: i32,
    mdl_gflat: i32,
) -> Option<Vec<u8>> {
    const MAX_WORDS: usize = 64 + 61 * 128; // 7872
    let n = p.len();
    let mut tab = WrtTable::new();

    // Pass 1: count word frequencies
    let mut lw = [0u8; 32];
    let mut i = 0usize;
    while i < n {
        if is_alpha(p[i]) {
            let mut j = i + 1;
            while j < n && is_alpha(p[j]) {
                j += 1;
            }
            let len = j - i;
            if (2..=24).contains(&len) {
                let (cls, h, key64) = classify_and_fnv1a(&p[i..j], &mut lw);
                if cls >= 0 {
                    tab.find_or_insert_hashed(&lw[..len], h, key64);
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }

    let mut order: Vec<i32> = Vec::with_capacity(tab.words.len());
    for (idx, w) in tab.words.iter().enumerate() {
        if w.count >= 4 && (w.len >= 3 || w.count >= 64) {
            order.push(idx as i32);
        }
    }
    if order.len() < 32 {
        return None;
    }

    order.sort_unstable_by(|&a, &b| {
        let wa = &tab.words[a as usize];
        let wb = &tab.words[b as usize];
        let sa = if semantic {
            wa.count as u64
        } else {
            wa.count as u64 * (wa.len as u64 - 1)
        };
        let sb = if semantic {
            wb.count as u64
        } else {
            wb.count as u64 * (wb.len as u64 - 1)
        };
        sb.cmp(&sa).then_with(|| a.cmp(&b))
    });

    let mut dict: Vec<i32> = Vec::with_capacity(MAX_WORDS);
    let mut idx = 0usize;
    while idx < order.len() && dict.len() < 64 {
        let w = &tab.words[order[idx] as usize];
        if (w.count as u64) * (w.len as u64 - 1) > (w.len as u64 + 4) {
            dict.push(order[idx]);
        }
        idx += 1;
    }
    let n1 = dict.len();
    while idx < order.len() && dict.len() < MAX_WORDS {
        let w = &tab.words[order[idx] as usize];
        if w.len >= 3 && (w.count as u64) * (w.len as u64 - 2) > (w.len as u64 + 4) {
            dict.push(order[idx]);
        }
        idx += 1;
    }
    if dict.len() < 32 {
        return None;
    }

    if dict.len() > n1 {
        if semantic && dict.len() - n1 >= 256 {
            for (rank, &wid) in dict.iter().enumerate() {
                tab.words[wid as usize].code = rank as i32;
            }
            let grp = semantic_cluster_mdl(
                p,
                dict.len(),
                |w| {
                    let mut tmp = [0u8; 32];
                    let (form, h, key64) = classify_and_fnv1a(w, &mut tmp);
                    if form < 0 {
                        return (-1, form);
                    }
                    let wid = tab.find_hashed(&tmp[..w.len()], h, key64);
                    let rk = if wid >= 0 {
                        tab.words[wid as usize].code
                    } else {
                        -1
                    };
                    (rk, form)
                },
                mdl_groups,
                mdl_gflat,
            );
            let mut p1: Vec<usize> = (0..n1).collect();
            p1.sort_unstable_by(|&a, &b| grp[a].cmp(&grp[b]).then_with(|| a.cmp(&b)));
            let mut p2: Vec<usize> = (n1..dict.len()).collect();
            p2.sort_unstable_by(|&a, &b| {
                grp[a].cmp(&grp[b]).then_with(|| {
                    let wa = &tab.words[dict[a] as usize];
                    let wb = &tab.words[dict[b] as usize];
                    let sa = &tab.pool[wa.off as usize..wa.off as usize + wa.len as usize];
                    let sb = &tab.pool[wb.off as usize..wb.off as usize + wb.len as usize];
                    sa.cmp(sb)
                })
            });
            let mut new_dict = Vec::with_capacity(dict.len());
            for k in p1 {
                new_dict.push(dict[k]);
            }
            for k in p2 {
                new_dict.push(dict[k]);
            }
            dict = new_dict;
        } else {
            dict[n1..].sort_unstable_by(|&a, &b| {
                let wa = &tab.words[a as usize];
                let wb = &tab.words[b as usize];
                let sa = &tab.pool[wa.off as usize..wa.off as usize + wa.len as usize];
                let sb = &tab.pool[wb.off as usize..wb.off as usize + wb.len as usize];
                sa.cmp(sb)
            });
        }
    }

    for (rank, &wid) in dict.iter().enumerate() {
        tab.words[wid as usize].code = rank as i32;
    }

    // Serialize dictionary header + Pass 2 encode
    let mut out = Vec::with_capacity((n / 100) * 88 + ((n % 100) * 88) / 100 + 4096);
    let nw = dict.len() as u16;
    out.push((nw & 255) as u8);
    out.push((nw >> 8) as u8);
    for &wid in &dict {
        let w = &tab.words[wid as usize];
        out.extend_from_slice(&tab.pool[w.off as usize..w.off as usize + w.len as usize]);
        out.push(b'\n');
    }

    let mut i = 0usize;
    while i < n {
        let c = p[i];
        if is_alpha(c) {
            let mut j = i + 1;
            while j < n && is_alpha(p[j]) {
                j += 1;
            }
            let len = j - i;
            let mut cls = -1;
            let mut id = -1;
            if (2..=24).contains(&len) {
                let (c_cls, h, key64) = classify_and_fnv1a(&p[i..j], &mut lw);
                cls = c_cls;
                if cls >= 0 {
                    id = tab.find_hashed(&lw[..len], h, key64);
                }
            }
            if id >= 0 && tab.words[id as usize].code >= 0 {
                if cls == 1 {
                    out.push(0xFE);
                } else if cls == 2 {
                    out.push(0xFD);
                }
                let code = tab.words[id as usize].code;
                if code < 64 {
                    out.push((0x80 + code) as u8);
                } else {
                    let c2 = code - 64;
                    out.push((0xC0 + (c2 >> 7)) as u8);
                    out.push((0x80 + (c2 & 127)) as u8);
                }
            } else {
                out.extend_from_slice(&p[i..j]);
            }
            i = j;
        } else if c >= 0x80 {
            out.push(0xFF);
            out.push(c);
            i += 1;
        } else {
            out.push(c);
            i += 1;
        }
    }

    if out.len() * 100 < n * 88 {
        Some(out)
    } else {
        None
    }
}

pub fn wrt_decode(p: &[u8], dst: &mut [u8]) -> bool {
    let n = p.len();
    let orig_n = dst.len();
    if n < 2 {
        return false;
    }
    let nw = u16::from_le_bytes([p[0], p[1]]) as usize;
    if nw > 64 + 61 * 128 {
        return false;
    }

    let mut woff = vec![0usize; nw];
    let mut wlen = vec![0u8; nw];
    let mut pos = 2usize;
    for i in 0..nw {
        let start = pos;
        while pos < n && p[pos] != b'\n' {
            pos += 1;
        }
        if pos >= n || pos == start || pos - start > 24 {
            return false;
        }
        woff[i] = start;
        wlen[i] = (pos - start) as u8;
        pos += 1;
    }

    let mut out_pos = 0usize;
    let mut cap = 0u8;
    while pos < n {
        let b = p[pos];
        pos += 1;
        if b < 0x80 {
            if out_pos >= orig_n {
                return false;
            }
            dst[out_pos] = b;
            out_pos += 1;
            cap = 0;
        } else if b == 0xFF {
            if pos >= n || out_pos >= orig_n {
                return false;
            }
            dst[out_pos] = p[pos];
            pos += 1;
            out_pos += 1;
            cap = 0;
        } else if b == 0xFE {
            cap = 1;
        } else if b == 0xFD {
            cap = 2;
        } else {
            let code = if b < 0xC0 {
                (b - 0x80) as usize
            } else {
                if pos >= n {
                    return false;
                }
                let b2 = p[pos];
                pos += 1;
                if b2 < 0x80 {
                    return false;
                }
                64 + (((b - 0xC0) as usize) << 7) + (b2 - 0x80) as usize
            };
            if code >= nw {
                return false;
            }
            let len = wlen[code] as usize;
            if out_pos + len > orig_n {
                return false;
            }
            let w = &p[woff[code]..woff[code] + len];
            if cap == 0 {
                dst[out_pos..out_pos + len].copy_from_slice(w);
            } else if cap == 1 {
                dst[out_pos] = w[0].wrapping_sub(32);
                if len > 1 {
                    dst[out_pos + 1..out_pos + len].copy_from_slice(&w[1..]);
                }
            } else {
                for k in 0..len {
                    dst[out_pos + k] = w[k].wrapping_sub(32);
                }
            }
            out_pos += len;
            cap = 0;
        }
    }
    out_pos == orig_n
}
