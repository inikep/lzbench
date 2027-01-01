// Exact port of src/wrt.h: reversible word dictionary transform (Format 5).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;

const FORMAT: u8 = 5;
const HDR: usize = 17;
const MAXLEN: usize = 48;
const NCTL: usize = 29;
const NONE: u32 = 0xFFFF_FFFF;
const MINSIZE: usize = 1 << 12;

const CTL: [u8; NCTL] = [
    6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 5,
    4, 3, 2, 1,
];

#[inline(always)]
fn is_letter(c: u8) -> bool {
    (c | 32).wrapping_sub(b'a') < 26
}

#[inline(always)]
fn is_control(c: u8) -> bool {
    c < 32 && c != 9 && c != 10 && c != 13
}

#[inline(always)]
fn form_of(p: &[u8]) -> i32 {
    let mut up = 0usize;
    for &b in p {
        if b < b'a' {
            up += 1;
        }
    }
    if up == 0 {
        0
    } else if up == 1 && p[0] < b'a' {
        1
    } else if up == p.len() {
        2
    } else {
        -1
    }
}

struct Layout {
    cnt: [u32; 6],
    base: [u32; 7],
    cls: [u8; 128],
    esc: u8,
    f1: u8,
    f2: u8,
}

impl Layout {
    const NW: usize = 3;
    const NC: usize = 6;

    fn new() -> Self {
        Self {
            cnt: [0; 6],
            base: [0; 7],
            cls: [0; 128],
            esc: 1,
            f1: 2,
            f2: 3,
        }
    }

    #[inline(always)]
    fn reserved(&self, c: u8) -> bool {
        c == self.esc || c == self.f1 || c == self.f2
    }

    fn pick_controls(&mut self, inp: &[u8]) {
        let mut seen = [0usize; 32];
        for &b in inp {
            if b < 32 {
                seen[b as usize] += 1;
            }
        }
        let mut c = CTL;
        c.sort_by_key(|&x| seen[x as usize]);
        self.esc = c[0];
        self.f1 = c[1];
        self.f2 = c[2];
    }

    fn set_controls(&mut self, e: u8, a: u8, b: u8) -> bool {
        self.esc = e;
        self.f1 = a;
        self.f2 = b;
        is_control(e) && is_control(a) && is_control(b) && e != a && e != b && a != b
    }

    #[inline(always)]
    fn clen(c: usize) -> u32 {
        (c % 3) as u32 + 1
    }

    fn set(&mut self, v: &[i32; 5]) -> bool {
        let mut sum = 0u32;
        for c in 0..5 {
            if v[c] < 0 || v[c] > 128 {
                return false;
            }
            self.cnt[c] = v[c] as u32;
            sum += self.cnt[c];
        }
        if sum > 128 {
            return false;
        }
        self.cnt[5] = 128 - sum;
        self.base[0] = 0;
        for c in 0..Self::NC {
            self.base[c + 1] = self.base[c] + self.cnt[c];
            for k in self.base[c]..self.base[c + 1] {
                self.cls[k as usize] = c as u8;
            }
        }
        true
    }

    #[inline(always)]
    fn cap(&self, c: usize) -> usize {
        (self.cnt[c] as usize) << (7 * (Self::clen(c) - 1))
    }
}

#[inline(always)]
fn put_code(out: &mut Vec<u8>, l: &Layout, c: usize, idx: u32) {
    let len = Layout::clen(c);
    out.push((128 + l.base[c] + (idx >> (7 * (len - 1)))) as u8);
    let mut k = len - 1;
    while k > 0 {
        k -= 1;
        out.push((128 | ((idx >> (7 * k)) & 127)) as u8);
    }
}

#[inline(always)]
fn get_code(p: &[u8], i: usize, l: &Layout) -> Option<(usize, u32, usize)> {
    let c = l.cls[(p[i] - 128) as usize] as usize;
    let len = Layout::clen(c) as usize;
    if len > p.len() - i {
        return None;
    }
    let mut idx = (p[i] as u32) - 128 - l.base[c];
    for k in 1..len {
        if p[i + k] < 128 {
            return None;
        }
        idx = (idx << 7) | (p[i + k] as u32 & 127);
    }
    Some((c, idx, len))
}

struct Map32 {
    slots: Vec<(u32, u32)>,
    mask: usize,
    shift: u32,
    used: usize,
}

impl Map32 {
    const EMPTY: u32 = !0u32;

    fn with_capacity(cap: usize) -> Self {
        let len = cap.max(1 << 12).next_power_of_two();
        Self {
            slots: vec![(Self::EMPTY, 0); len],
            mask: len - 1,
            shift: 32 - len.trailing_zeros(),
            used: 0,
        }
    }

    #[inline(always)]
    fn slot_of(k: u32, shift: u32) -> usize {
        (k.wrapping_mul(0x9E37_79B1) >> shift) as usize
    }

    #[inline(always)]
    fn inc(&mut self, k: u32) {
        if self.used * 2 > self.mask {
            let new_len = (self.mask + 1) * 2;
            let new_mask = new_len - 1;
            let new_shift = 32 - new_len.trailing_zeros();
            let mut ns = vec![(Self::EMPTY, 0u32); new_len];
            for &(ok, ov) in &self.slots {
                if ok != Self::EMPTY {
                    let mut i = Self::slot_of(ok, new_shift);
                    while ns[i].0 != Self::EMPTY {
                        i = (i + 1) & new_mask;
                    }
                    ns[i] = (ok, ov);
                }
            }
            self.slots = ns;
            self.mask = new_mask;
            self.shift = new_shift;
        }
        let mut i = Self::slot_of(k, self.shift);
        loop {
            // SAFETY: `i` starts `< 1 << (32 - shift) == slots.len()` and is masked by `mask`
            // on each step; `slots.len() == mask + 1` is maintained by constructor and rehash.
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            if slot.0 == k {
                slot.1 += 1;
                return;
            }
            if slot.0 == Self::EMPTY {
                slot.0 = k;
                slot.1 = 1;
                self.used += 1;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy)]
struct Obs {
    c: u32,
    ft: u16,
    p: u8,
}

const fn build_log2_tbl() -> [u32; 257] {
    let mut t = [0u32; 257];
    let mut j = 0u32;
    while j < 256 {
        let mut y = ((256 + j) as u64) << 23;
        let mut r = 0u32;
        let mut k = 0;
        while k < 16 {
            y = (y * y) >> 31;
            r <<= 1;
            if (y >> 32) != 0 {
                r |= 1;
                y >>= 1;
            }
            k += 1;
        }
        t[j as usize] = r;
        j += 1;
    }
    t[256] = 65536;
    t
}

static LOG2_TBL: [u32; 257] = build_log2_tbl();

#[inline(always)]
fn lg(x: u64) -> i64 {
    let n = (63 - x.leading_zeros()) as i32;
    let m = if n >= 24 {
        x >> (n - 24)
    } else {
        x << (24 - n)
    };
    let j = ((m >> 16) & 255) as usize;
    let f = m & 0xFFFF;
    // `j <= 255`, so both indexes are provably < 257 and need no runtime check.
    let tj = LOG2_TBL[j] as i64;
    let tj1 = LOG2_TBL[j + 1] as i64;
    (n as i64) * 65536 + tj + ((((tj1 - tj) as u64) * f) >> 16) as i64
}

#[inline(always)]
fn lg_plus1(x: u32) -> u32 {
    lg(x as u64 + 1) as u32
}

struct Entry {
    off: u32,
    cnt: u32,
    code: u32,
    rank: u32,
    grp: u16,
    len: u8,
    cls: u8,
}

struct Words {
    text: Vec<u8>,
    e: Vec<Entry>,
    slot: Vec<u32>,
    mask: u32,
}

impl Words {
    fn new() -> Self {
        Self {
            text: Vec::new(),
            e: Vec::new(),
            slot: vec![0u32; 1 << 16],
            mask: (1 << 16) - 1,
        }
    }

    #[inline(always)]
    fn hash(p: &[u8]) -> u32 {
        let mut h = 2166136261u32;
        for &b in p {
            h = (h ^ (b | 32) as u32).wrapping_mul(16777619);
        }
        h ^ (h >> 15)
    }

    #[inline(always)]
    fn same(&self, x: &Entry, p: &[u8]) -> bool {
        if x.len as usize != p.len() {
            return false;
        }
        let q = &self.text[x.off as usize..x.off as usize + p.len()];
        for (&qb, &pb) in q.iter().zip(p.iter()) {
            if qb != (pb | 32) {
                return false;
            }
        }
        true
    }

    fn grow(&mut self) {
        self.mask = self.mask * 2 + 1;
        self.slot = vec![0u32; self.mask as usize + 1];
        for (k, ent) in self.e.iter().enumerate() {
            let s = &self.text[ent.off as usize..ent.off as usize + ent.len as usize];
            let mut i = Self::hash(s) & self.mask;
            while self.slot[i as usize] != 0 {
                i = (i + 1) & self.mask;
            }
            self.slot[i as usize] = (k + 1) as u32;
        }
    }

    fn rebuild_for_selected(&mut self, sel: &[u32]) {
        let len = (sel.len().saturating_mul(2) + 1).max(64).next_power_of_two();
        self.mask = (len - 1) as u32;
        self.slot = vec![0u32; len];
        for &k in sel {
            let ent = &self.e[k as usize];
            let s = &self.text[ent.off as usize..ent.off as usize + ent.len as usize];
            let mut i = Self::hash(s) & self.mask;
            while self.slot[i as usize] != 0 {
                i = (i + 1) & self.mask;
            }
            self.slot[i as usize] = k + 1;
        }
    }

    #[inline(always)]
    fn find_existing(&self, p: &[u8], h: u32) -> u32 {
        let mut i = h & self.mask;
        loop {
            // SAFETY: `i` is masked by `self.mask` and `self.slot.len() == self.mask as usize + 1`.
            let s = unsafe { *self.slot.get_unchecked(i as usize) };
            if s == 0 {
                return NONE;
            }
            let idx = (s - 1) as usize;
            // SAFETY: non-zero `slot` values store `entry_index + 1`, so `idx < self.e.len()`.
            if self.same(unsafe { self.e.get_unchecked(idx) }, p) {
                return idx as u32;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn find_or_add(&mut self, p: &[u8], h: u32) -> u32 {
        let mut i = h & self.mask;
        loop {
            // SAFETY: `i` is masked by `self.mask` and `self.slot.len() == self.mask as usize + 1`.
            let s = unsafe { *self.slot.get_unchecked(i as usize) };
            if s == 0 {
                break;
            }
            let idx = (s - 1) as usize;
            // SAFETY: non-zero `slot` values store `entry_index + 1`, so `idx < self.e.len()`.
            if self.same(unsafe { self.e.get_unchecked(idx) }, p) {
                return idx as u32;
            }
            i = (i + 1) & self.mask;
        }
        let off = self.text.len() as u32;
        for &b in p {
            self.text.push(b | 32);
        }
        self.e.push(Entry {
            off,
            cnt: 0,
            code: 0,
            rank: 0,
            grp: 0,
            len: p.len() as u8,
            cls: Layout::NW as u8,
        });
        let id = self.e.len() as u32;
        self.slot[i as usize] = id;
        if self.e.len() * 2 > self.mask as usize {
            self.grow();
        }
        id - 1
    }
}

#[inline(always)]
fn form_and_hash(p: &[u8]) -> (i32, u32) {
    let mut up = 0usize;
    let mut h = 2166136261u32;
    for &b in p {
        if b < b'a' {
            up += 1;
        }
        h = (h ^ (b | 32) as u32).wrapping_mul(16777619);
    }
    let f = if up == 0 {
        0
    } else if up == 1 && p[0] < b'a' {
        1
    } else if up == p.len() {
        2
    } else {
        -1
    };
    (f, h ^ (h >> 15))
}

#[inline(always)]
fn codable(inp: &[u8], i: usize, j: usize) -> bool {
    j - i >= 2 && j - i <= MAXLEN && !(i > 0 && inp[i - 1] >= 128)
}

#[inline(always)]
fn coded_word(inp: &[u8], i: usize, j: usize, w: &Words) -> (u32, i32) {
    if !codable(inp, i, j) {
        return (NONE, -1);
    }
    let p = &inp[i..j];
    let (f, h) = form_and_hash(p);
    if f < 0 {
        return (NONE, f);
    }
    let k = w.find_existing(p, h);
    if k != NONE && (w.e[k as usize].cls as usize) < Layout::NW {
        (k, f)
    } else {
        (NONE, f)
    }
}

/// Maximum sum of observation counts accumulated in 32-bit unsigned lanes before widening to i64.
///
/// Proof: every `n_cnt` entry is a `u32`, so `x = n_cnt + 1 <= 2^32`. In `lg(x)`:
/// - for `x == 2^32`, `n = 32, j = 0, f = 0`, so `lg(2^32) = 32 * 65536 = 2^21`;
/// - for `1 <= x < 2^32`, `n <= 31` and the fractional term is `<= 65535`, so `lg(x) < 2^21`.
/// Hence `0 <= ln_cnt[idx] <= 2^21` for every entry. For any block of observations with
/// `sum(c) <= 2047`, every product `c * ln <= 2047 * 2^21 < 2^32` (exact in `_mm256_mullo_epi32`)
/// and the block sum `sum(c * ln) <= 2047 * 2^21 = 4_292_870_144 <= u32::MAX` (exact in
/// `_mm256_add_epi32`), so zero-extending to `i64` reproduces the exact 64-bit sum.
const MAX_C32: u32 = 2047;

/// Costs of one word in every flat group.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_flat_avx2(
    word_obs: &[Obs],
    c1_len: usize,
    sm_len: usize,
    cp: [i64; 3],
    lt_cnt: &[i64],
    ln_cnt: &[u32],
    costs: &mut [i64],
    k_flat: usize,
    k_shift: u32,
) {
    let cp0 = cp[0];
    let cp1 = cp[1];
    let cp2 = cp[2];
    let lt0 = lt_cnt.as_ptr();
    let dst = costs.as_mut_ptr();
    let lnp = ln_cnt.as_ptr();

    // SAFETY: Caller guarantees `k_flat` is a power of 2 (`1 << k_shift`), `lt_cnt.len() == 3 * k_flat`,
    // `costs.len() == k_flat`, `c1_len <= sm_len <= word_obs.len()`, and every
    // `o.ft as usize` satisfies `((o.ft as usize) << k_shift) + k_flat <= ln_cnt.len()`.
    // All AVX2 loads/stores are unaligned and stay within `0..k_flat`, and AVX2 is enabled by cfg.
    unsafe {
        let lt1 = lt0.add(k_flat);
        let lt2 = lt1.add(k_flat);

        if k_flat >= 64 && cp0 + cp1 + cp2 <= MAX_C32 as i64 {
            // Single-block fast path: total count `sum(c) == cp0 + cp1 + cp2 <= MAX_C32`, so all
            // observations fit in one 32-bit register-tiled pass (64 groups = 8 YMMs, zero acc
            // loads/stores inside the observation loops).
            let obs_c1 = &word_obs[..c1_len];
            let obs_gt1 = &word_obs[c1_len..];
            let mut g = 0usize;
            while g < k_flat {
                let mut a0 = _mm256_setzero_si256();
                let mut a1 = _mm256_setzero_si256();
                let mut a2 = _mm256_setzero_si256();
                let mut a3 = _mm256_setzero_si256();
                let mut a4 = _mm256_setzero_si256();
                let mut a5 = _mm256_setzero_si256();
                let mut a6 = _mm256_setzero_si256();
                let mut a7 = _mm256_setzero_si256();
                for o in obs_c1 {
                    let row = lnp.add(((o.ft as usize) << k_shift) + g);
                    a0 = _mm256_add_epi32(a0, _mm256_loadu_si256(row as *const __m256i));
                    a1 = _mm256_add_epi32(a1, _mm256_loadu_si256(row.add(8) as *const __m256i));
                    a2 = _mm256_add_epi32(a2, _mm256_loadu_si256(row.add(16) as *const __m256i));
                    a3 = _mm256_add_epi32(a3, _mm256_loadu_si256(row.add(24) as *const __m256i));
                    a4 = _mm256_add_epi32(a4, _mm256_loadu_si256(row.add(32) as *const __m256i));
                    a5 = _mm256_add_epi32(a5, _mm256_loadu_si256(row.add(40) as *const __m256i));
                    a6 = _mm256_add_epi32(a6, _mm256_loadu_si256(row.add(48) as *const __m256i));
                    a7 = _mm256_add_epi32(a7, _mm256_loadu_si256(row.add(56) as *const __m256i));
                }
                for o in obs_gt1 {
                    let cv = _mm256_set1_epi32(o.c as i32);
                    let row = lnp.add(((o.ft as usize) << k_shift) + g);
                    a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row as *const __m256i)));
                    a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(8) as *const __m256i)));
                    a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(16) as *const __m256i)));
                    a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(24) as *const __m256i)));
                    a4 = _mm256_add_epi32(a4, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(32) as *const __m256i)));
                    a5 = _mm256_add_epi32(a5, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(40) as *const __m256i)));
                    a6 = _mm256_add_epi32(a6, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(48) as *const __m256i)));
                    a7 = _mm256_add_epi32(a7, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(56) as *const __m256i)));
                }
                // `0 <= cp_s <= 2047 <= u32::MAX` and `0 <= lt_cnt[..] < 2^22 <= u32::MAX`, so
                // `_mm256_mul_epu32` computes the exact 64-bit `cp_s * lt_s` product.
                let vcp0 = _mm256_set1_epi64x(cp0);
                let vcp1 = _mm256_set1_epi64x(cp1);
                let vcp2 = _mm256_set1_epi64x(cp2);
                let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
                for (j, &acc) in accs.iter().enumerate() {
                    let off = g + j * 8;
                    let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc));
                    let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc));
                    let b0 = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(vcp0, _mm256_loadu_si256(lt0.add(off) as *const __m256i)),
                            _mm256_mul_epu32(vcp1, _mm256_loadu_si256(lt1.add(off) as *const __m256i)),
                        ),
                        _mm256_mul_epu32(vcp2, _mm256_loadu_si256(lt2.add(off) as *const __m256i)),
                    );
                    let b1 = _mm256_add_epi64(
                        _mm256_add_epi64(
                            _mm256_mul_epu32(vcp0, _mm256_loadu_si256(lt0.add(off + 4) as *const __m256i)),
                            _mm256_mul_epu32(vcp1, _mm256_loadu_si256(lt1.add(off + 4) as *const __m256i)),
                        ),
                        _mm256_mul_epu32(vcp2, _mm256_loadu_si256(lt2.add(off + 4) as *const __m256i)),
                    );
                    _mm256_storeu_si256(dst.add(off) as *mut __m256i, _mm256_sub_epi64(b0, lo));
                    _mm256_storeu_si256(dst.add(off + 4) as *mut __m256i, _mm256_sub_epi64(b1, hi));
                }
                g += 64;
            }
        } else {
            for g in 0..k_flat {
                *dst.add(g) = cp0 * *lt0.add(g) + cp1 * *lt1.add(g) + cp2 * *lt2.add(g);
            }
            if k_flat >= 64 {
                // Flush `c == 1` observations in blocks of at most MAX_C32.
                let mut bi = 0usize;
                while bi < c1_len {
                    let bj = (bi + MAX_C32 as usize).min(c1_len);
                    let blk = &word_obs[bi..bj];
                    let mut g = 0usize;
                    while g < k_flat {
                        let mut a0 = _mm256_setzero_si256();
                        let mut a1 = _mm256_setzero_si256();
                        let mut a2 = _mm256_setzero_si256();
                        let mut a3 = _mm256_setzero_si256();
                        let mut a4 = _mm256_setzero_si256();
                        let mut a5 = _mm256_setzero_si256();
                        let mut a6 = _mm256_setzero_si256();
                        let mut a7 = _mm256_setzero_si256();
                        for o in blk {
                            let row = lnp.add(((o.ft as usize) << k_shift) + g);
                            a0 = _mm256_add_epi32(a0, _mm256_loadu_si256(row as *const __m256i));
                            a1 = _mm256_add_epi32(a1, _mm256_loadu_si256(row.add(8) as *const __m256i));
                            a2 = _mm256_add_epi32(a2, _mm256_loadu_si256(row.add(16) as *const __m256i));
                            a3 = _mm256_add_epi32(a3, _mm256_loadu_si256(row.add(24) as *const __m256i));
                            a4 = _mm256_add_epi32(a4, _mm256_loadu_si256(row.add(32) as *const __m256i));
                            a5 = _mm256_add_epi32(a5, _mm256_loadu_si256(row.add(40) as *const __m256i));
                            a6 = _mm256_add_epi32(a6, _mm256_loadu_si256(row.add(48) as *const __m256i));
                            a7 = _mm256_add_epi32(a7, _mm256_loadu_si256(row.add(56) as *const __m256i));
                        }
                        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
                        for (j, &acc) in accs.iter().enumerate() {
                            let off = g + j * 8;
                            let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc));
                            let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc));
                            let c0 = _mm256_loadu_si256(dst.add(off) as *const __m256i);
                            let c1 = _mm256_loadu_si256(dst.add(off + 4) as *const __m256i);
                            _mm256_storeu_si256(dst.add(off) as *mut __m256i, _mm256_sub_epi64(c0, lo));
                            _mm256_storeu_si256(dst.add(off + 4) as *mut __m256i, _mm256_sub_epi64(c1, hi));
                        }
                        g += 64;
                    }
                    bi = bj;
                }
                // Flush `2 <= c <= MAX_C32` observations in blocks with `sum(c) <= MAX_C32`.
                let mut bi = c1_len;
                while bi < sm_len {
                    let mut acc_c = 0u32;
                    let mut bj = bi;
                    while bj < sm_len {
                        let c = word_obs.get_unchecked(bj).c;
                        if acc_c + c > MAX_C32 {
                            break;
                        }
                        acc_c += c;
                        bj += 1;
                    }
                    let blk = &word_obs[bi..bj];
                    let mut g = 0usize;
                    while g < k_flat {
                        let mut a0 = _mm256_setzero_si256();
                        let mut a1 = _mm256_setzero_si256();
                        let mut a2 = _mm256_setzero_si256();
                        let mut a3 = _mm256_setzero_si256();
                        let mut a4 = _mm256_setzero_si256();
                        let mut a5 = _mm256_setzero_si256();
                        let mut a6 = _mm256_setzero_si256();
                        let mut a7 = _mm256_setzero_si256();
                        for o in blk {
                            let cv = _mm256_set1_epi32(o.c as i32);
                            let row = lnp.add(((o.ft as usize) << k_shift) + g);
                            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row as *const __m256i)));
                            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(8) as *const __m256i)));
                            a2 = _mm256_add_epi32(a2, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(16) as *const __m256i)));
                            a3 = _mm256_add_epi32(a3, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(24) as *const __m256i)));
                            a4 = _mm256_add_epi32(a4, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(32) as *const __m256i)));
                            a5 = _mm256_add_epi32(a5, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(40) as *const __m256i)));
                            a6 = _mm256_add_epi32(a6, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(48) as *const __m256i)));
                            a7 = _mm256_add_epi32(a7, _mm256_mullo_epi32(cv, _mm256_loadu_si256(row.add(56) as *const __m256i)));
                        }
                        let accs = [a0, a1, a2, a3, a4, a5, a6, a7];
                        for (j, &acc) in accs.iter().enumerate() {
                            let off = g + j * 8;
                            let lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(acc));
                            let hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256::<1>(acc));
                            let c0 = _mm256_loadu_si256(dst.add(off) as *const __m256i);
                            let c1 = _mm256_loadu_si256(dst.add(off + 4) as *const __m256i);
                            _mm256_storeu_si256(dst.add(off) as *mut __m256i, _mm256_sub_epi64(c0, lo));
                            _mm256_storeu_si256(dst.add(off + 4) as *mut __m256i, _mm256_sub_epi64(c1, hi));
                        }
                        g += 64;
                    }
                    bi = bj;
                }
                // 64-bit fallback for observations whose single count exceeds MAX_C32.
                for o in &word_obs[sm_len..] {
                    let row = lnp.add((o.ft as usize) << k_shift);
                    let cv = _mm256_set1_epi64x(o.c as i64);
                    let mut g = 0usize;
                    while g < k_flat {
                        let lv0 = _mm256_cvtepu32_epi64(_mm_loadu_si128(row.add(g) as *const __m128i));
                        let lv1 = _mm256_cvtepu32_epi64(_mm_loadu_si128(row.add(g + 4) as *const __m128i));
                        let c0 = _mm256_loadu_si256(dst.add(g) as *const __m256i);
                        let c1 = _mm256_loadu_si256(dst.add(g + 4) as *const __m256i);
                        _mm256_storeu_si256(dst.add(g) as *mut __m256i, _mm256_sub_epi64(c0, _mm256_mul_epu32(cv, lv0)));
                        _mm256_storeu_si256(dst.add(g + 4) as *mut __m256i, _mm256_sub_epi64(c1, _mm256_mul_epu32(cv, lv1)));
                        g += 8;
                    }
                }
            } else {
                for o in word_obs {
                    let row = lnp.add((o.ft as usize) << k_shift);
                    let ci = o.c as i64;
                    for g in 0..k_flat {
                        *dst.add(g) -= ci * (*row.add(g) as i64);
                    }
                }
            }
        }
    }
}

/// Cost of a group that is not a candidate.
const NO_COST: i64 = i64::MAX;

const NPARTS: usize = 3;

/// Most passes over the words in one settling step.
const ROUNDS: usize = 24;

/// Read-only observations of the words being grouped, indexed by word rank.
struct WordObs<'a> {
    obs: &'a [Obs],
    /// `obs[first[r]..first[r + 1]]` belongs to rank `r`; every feature appears once.
    first: &'a [u32],
    /// Sum of the counts of a word in each feature part.
    c_part: &'a [[i64; NPARTS]],
    /// `(c1_len, sm_len)`: counts of 1 come first, then those up to `MAX_C32`, then the rest.
    splits: &'a [(u32, u32)],
    /// Number of features; every `ft < nf`.
    nf: usize,
    /// Number of features of each part (the additive smoothing of the totals).
    fsize: [u64; NPARTS],
}

impl WordObs<'_> {
    #[inline(always)]
    fn of(&self, r: usize) -> &[Obs] {
        &self.obs[self.first[r] as usize..self.first[r + 1] as usize]
    }
}

#[inline(always)]
fn min_cost(costs: &[i64]) -> i64 {
    costs.iter().fold(NO_COST, |m, &c| m.min(c))
}

/// Splits every range `(lo, hi, level)` of `byg` (ranks, ascending inside a range) in two,
/// `depth - level` times over, and returns the path bits of each rank.
///
/// One split starts from alternating sides, then moves a word to the other side when that is
/// strictly cheaper, in rank order, for at most `ROUNDS` passes. The two halves never interact
/// again, so each range settles alone on tables of two columns that stay in the L1/L2 cache.
fn split_ranges(
    s: &WordObs,
    byg: &mut [u32],
    mut todo: Vec<(usize, usize, u32)>,
    depth: u32,
) -> Vec<u16> {
    let mut path = vec![0u16; byg.len()];
    let mut side = vec![0u8; byg.len()];
    let mut cnt = vec![[0u32; 2]; s.nf];
    // `[lg(n0 + 1), lg(n1 + 1), lg(n0), lg(n1)]`: the last two are the logs a word with count 1
    // needs for its own side once it is taken out. They are only read when `n >= 1`.
    let mut logs = vec![[0u32; 4]; s.nf];
    let mut touched: Vec<u16> = Vec::with_capacity(s.nf);
    let mut right: Vec<u32> = Vec::new();
    let lg_or_0 = |n: u32| if n == 0 { 0 } else { lg(n as u64) as u32 };

    while let Some((lo, hi, level)) = todo.pop() {
        if level == depth {
            continue;
        }
        let len = hi - lo;
        if len < 2 {
            for &r in &byg[lo..hi] {
                path[r as usize] <<= depth - level;
            }
            continue;
        }
        let mut tot = [[0u64; 2]; NPARTS];
        for (i, &r) in byg[lo..hi].iter().enumerate() {
            let r = r as usize;
            let sd = i & 1;
            side[r] = sd as u8;
            for o in s.of(r) {
                let n = &mut cnt[o.ft as usize];
                if n[0] | n[1] == 0 {
                    touched.push(o.ft);
                }
                n[sd] += o.c;
            }
            for (t, &c) in tot.iter_mut().zip(&s.c_part[r]) {
                t[sd] += c as u64;
            }
        }
        for &ft in &touched {
            let [a, b] = cnt[ft as usize];
            logs[ft as usize] = [lg_plus1(a), lg_plus1(b), lg_or_0(a), lg_or_0(b)];
        }
        let mut lt = [[0i64; 2]; NPARTS];
        for p in 0..NPARTS {
            lt[p] = [lg(tot[p][0] + s.fsize[p]), lg(tot[p][1] + s.fsize[p])];
        }

        // Visits since the last move, that move included. After `len` of them every word has
        // been compared on the current tables, so no later visit can move anything.
        let mut still = 0usize;
        'settle: for _round in 0..ROUNDS {
            for &r in &byg[lo..hi] {
                if still == len {
                    break 'settle;
                }
                let r = r as usize;
                let cur = side[r] as usize & 1;
                let other = cur ^ 1;
                let cp = s.c_part[r];
                let (ones, more) = s.of(r).split_at(s.splits[r].0 as usize);
                let mut got_cur = 0i64;
                let mut got_other = 0i64;
                // At most `MAX_C32` logs of at most 2^21 fit in 32 bits (see `MAX_C32`).
                for blk in ones.chunks(MAX_C32 as usize) {
                    let mut acc = [0u32; 4];
                    for o in blk {
                        // SAFETY: `o.ft < nf == logs.len()`.
                        let v = unsafe { logs.get_unchecked(o.ft as usize) };
                        for (a, &l) in acc.iter_mut().zip(v) {
                            *a = a.wrapping_add(l);
                        }
                    }
                    got_cur += acc[2 + cur] as i64;
                    got_other += acc[other] as i64;
                }
                for o in more {
                    let ft = o.ft as usize;
                    // SAFETY: `o.ft < nf == cnt.len() == logs.len()`.
                    let (n, v) = unsafe { (cnt.get_unchecked(ft), logs.get_unchecked(ft)) };
                    got_cur += o.c as i64 * lg_plus1(n[cur] - o.c) as i64;
                    got_other += o.c as i64 * v[other] as i64;
                }
                let mut cost_cur = -got_cur;
                let mut cost_other = -got_other;
                for p in 0..NPARTS {
                    cost_cur += cp[p] * lg(tot[p][cur] - cp[p] as u64 + s.fsize[p]);
                    cost_other += cp[p] * lt[p][other];
                }
                if cost_other >= cost_cur {
                    still += 1;
                    continue;
                }
                still = 1;
                side[r] = other as u8;
                for o in ones {
                    let n = &mut cnt[o.ft as usize];
                    let v = &mut logs[o.ft as usize];
                    n[cur] -= 1;
                    n[other] += 1;
                    v[cur] = v[2 + cur];
                    v[2 + cur] = lg_or_0(n[cur]);
                    v[2 + other] = v[other];
                    v[other] = lg_plus1(n[other]);
                }
                for o in more {
                    let n = &mut cnt[o.ft as usize];
                    n[cur] -= o.c;
                    n[other] += o.c;
                    let [a, b] = *n;
                    logs[o.ft as usize] = [lg_plus1(a), lg_plus1(b), lg_or_0(a), lg_or_0(b)];
                }
                for p in 0..NPARTS {
                    tot[p][cur] -= cp[p] as u64;
                    tot[p][other] += cp[p] as u64;
                    lt[p] = [lg(tot[p][0] + s.fsize[p]), lg(tot[p][1] + s.fsize[p])];
                }
            }
        }

        for ft in touched.drain(..) {
            cnt[ft as usize] = [0; 2];
        }
        // Stable partition of the range by side.
        right.clear();
        let mut mid = lo;
        for i in lo..hi {
            let r = byg[i];
            let sd = side[r as usize];
            path[r as usize] = 2 * path[r as usize] + sd as u16;
            if sd == 0 {
                byg[mid] = r;
                mid += 1;
            } else {
                right.push(r);
            }
        }
        byg[mid..hi].copy_from_slice(&right);
        todo.push((mid, hi, level + 1));
        todo.push((lo, mid, level + 1));
    }
    path
}

/// Most groups `FlatTables` keeps in its compact copy.
const HOT: usize = 64;
const NO_SLOT: u8 = u8::MAX;

/// Counts and logs of the flat groups, with a compact copy of the groups that changed lately.
struct FlatTables {
    k_flat: usize,
    k_shift: u32,
    nf: usize,
    /// `n_cnt[g * nf + ft]`: all features of one group are contiguous.
    n_cnt: Vec<u32>,
    /// `ln_cnt[(ft << k_shift) + g] = lg(n_cnt + 1)`: all groups of one feature are contiguous.
    ln_cnt: Vec<u32>,
    /// `t_cnt[(p << k_shift) + g]`: total count of a part in a group.
    t_cnt: Vec<u64>,
    /// `lt_cnt[(p << k_shift) + g] = lg(t_cnt + fsize[p])`.
    lt_cnt: Vec<i64>,
    /// `hot_ln[ft * HOT + slot]`: column `hot_id[slot]` of `ln_cnt`.
    hot_ln: Vec<u32>,
    /// `hot_lt[p][slot]`: column `hot_id[slot]` of `lt_cnt`.
    hot_lt: [[i64; HOT]; NPARTS],
    hot_id: [u16; HOT],
    hot_len: usize,
    /// Slot of each group, or `NO_SLOT`.
    slot: Vec<u8>,
}

impl FlatTables {
    fn new(nf: usize, k_flat: usize) -> Self {
        Self {
            k_flat,
            k_shift: k_flat.trailing_zeros(),
            nf,
            n_cnt: vec![0; nf * k_flat],
            ln_cnt: vec![0; nf * k_flat],
            t_cnt: vec![0; NPARTS * k_flat],
            lt_cnt: vec![0; NPARTS * k_flat],
            hot_ln: vec![0; nf * HOT],
            hot_lt: [[0; HOT]; NPARTS],
            hot_id: [0; HOT],
            hot_len: 0,
            slot: vec![NO_SLOT; k_flat],
        }
    }

    /// Rebuilds the tables for the assignment `grp`.
    fn load(&mut self, s: &WordObs, grp: &[u16]) {
        self.n_cnt.fill(0);
        self.ln_cnt.fill(0);
        self.t_cnt.fill(0);
        self.hot_len = 0;
        self.slot.fill(NO_SLOT);
        for (r, &g) in grp.iter().enumerate() {
            let col = &mut self.n_cnt[g as usize * self.nf..][..self.nf];
            for o in s.of(r) {
                col[o.ft as usize] += o.c;
            }
            for (p, &c) in s.c_part[r].iter().enumerate() {
                self.t_cnt[(p << self.k_shift) + g as usize] += c as u64;
            }
        }
        for (g, col) in self.n_cnt.chunks_exact(self.nf).enumerate() {
            for (ft, &n) in col.iter().enumerate() {
                if n != 0 {
                    self.ln_cnt[(ft << self.k_shift) + g] = lg_plus1(n);
                }
            }
        }
        for (i, (lt, &t)) in self.lt_cnt.iter_mut().zip(&self.t_cnt).enumerate() {
            *lt = lg(t + s.fsize[i >> self.k_shift]);
        }
    }

    /// Gives group `g` a slot; false when all are taken.
    fn add_hot(&mut self, g: usize) -> bool {
        let sl = self.hot_len;
        if sl == HOT {
            return false;
        }
        for (hot, all) in self
            .hot_ln
            .chunks_exact_mut(HOT)
            .zip(self.ln_cnt.chunks_exact(self.k_flat))
        {
            hot[sl] = all[g];
        }
        for (p, hot) in self.hot_lt.iter_mut().enumerate() {
            hot[sl] = self.lt_cnt[(p << self.k_shift) + g];
        }
        self.hot_id[sl] = g as u16;
        self.slot[g] = sl as u8;
        self.hot_len += 1;
        true
    }

    /// Frees slot `sl`; the last slot takes its place.
    fn drop_hot(&mut self, sl: usize) {
        self.slot[self.hot_id[sl] as usize] = NO_SLOT;
        self.hot_len -= 1;
        let last = self.hot_len;
        if sl != last {
            for hot in self.hot_ln.chunks_exact_mut(HOT) {
                hot[sl] = hot[last];
            }
            for hot in &mut self.hot_lt {
                hot[sl] = hot[last];
            }
            self.hot_id[sl] = self.hot_id[last];
            self.slot[self.hot_id[sl] as usize] = sl as u8;
        }
    }

    /// Cost of word `r` in its group `cur`, the word itself taken out.
    #[inline(always)]
    fn cost_out(&self, s: &WordObs, r: usize, cur: usize) -> i64 {
        let cp = s.c_part[r];
        let mut cost = 0i64;
        for p in 0..NPARTS {
            cost += cp[p] * lg(self.t_cnt[(p << self.k_shift) + cur] - cp[p] as u64 + s.fsize[p]);
        }
        let col = &self.n_cnt[cur * self.nf..][..self.nf];
        for o in s.of(r) {
            // SAFETY: `o.ft < nf == col.len()`.
            let n = unsafe { *col.get_unchecked(o.ft as usize) } - o.c;
            cost -= o.c as i64 * lg_plus1(n) as i64;
        }
        cost
    }

    /// Moves word `r` from group `a` to group `b`, in the compact copy too.
    fn move_word(&mut self, s: &WordObs, r: usize, a: usize, b: usize) {
        let (sa, sb) = (self.slot[a], self.slot[b]);
        for o in s.of(r) {
            let ft = o.ft as usize;
            let na = &mut self.n_cnt[a * self.nf + ft];
            *na -= o.c;
            let la = lg_plus1(*na);
            let nb = &mut self.n_cnt[b * self.nf + ft];
            *nb += o.c;
            let lb = lg_plus1(*nb);
            self.ln_cnt[(ft << self.k_shift) + a] = la;
            self.ln_cnt[(ft << self.k_shift) + b] = lb;
            if sa != NO_SLOT {
                self.hot_ln[ft * HOT + sa as usize] = la;
            }
            if sb != NO_SLOT {
                self.hot_ln[ft * HOT + sb as usize] = lb;
            }
        }
        for (p, &c) in s.c_part[r].iter().enumerate() {
            let base = p << self.k_shift;
            self.t_cnt[base + a] -= c as u64;
            self.t_cnt[base + b] += c as u64;
            for (g, sl) in [(a, sa), (b, sb)] {
                let v = lg(self.t_cnt[base + g] + s.fsize[p]);
                self.lt_cnt[base + g] = v;
                if sl != NO_SLOT {
                    self.hot_lt[p][sl as usize] = v;
                }
            }
        }
    }

    /// Costs of word `r` in every group; the entry of its own group is meaningless.
    fn costs_all(&self, s: &WordObs, r: usize, costs: &mut [i64]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let (c1_len, sm_len) = s.splits[r];
            eval_flat_avx2(
                s.of(r),
                c1_len as usize,
                sm_len as usize,
                s.c_part[r],
                &self.lt_cnt,
                &self.ln_cnt,
                costs,
                self.k_flat,
                self.k_shift,
            );
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let [cp0, cp1, cp2] = s.c_part[r];
            let (lt0, rest) = self.lt_cnt.split_at(self.k_flat);
            let (lt1, lt2) = rest.split_at(self.k_flat);
            for (g, cost) in costs.iter_mut().enumerate() {
                *cost = cp0 * lt0[g] + cp1 * lt1[g] + cp2 * lt2[g];
            }
            for o in s.of(r) {
                let row = &self.ln_cnt[(o.ft as usize) << self.k_shift..][..self.k_flat];
                for (cost, &l) in costs.iter_mut().zip(row) {
                    *cost -= o.c as i64 * l as i64;
                }
            }
        }
    }

    /// Costs of word `r` in the groups of the compact copy, by slot. Unused slots get `NO_COST`.
    #[inline(always)]
    fn costs_hot(&self, s: &WordObs, r: usize, costs: &mut [i64; HOT]) {
        let cp = s.c_part[r];
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if cp[0] + cp[1] + cp[2] <= MAX_C32 as i64 {
            let wobs = s.of(r);
            let c1 = s.splits[r].0 as usize;
            match self.hot_len.div_ceil(8) {
                0 => {}
                1 => self.costs_hot_avx2::<1>(wobs, c1, cp, costs),
                2 => self.costs_hot_avx2::<2>(wobs, c1, cp, costs),
                3 => self.costs_hot_avx2::<3>(wobs, c1, cp, costs),
                4 => self.costs_hot_avx2::<4>(wobs, c1, cp, costs),
                5 => self.costs_hot_avx2::<5>(wobs, c1, cp, costs),
                6 => self.costs_hot_avx2::<6>(wobs, c1, cp, costs),
                7 => self.costs_hot_avx2::<7>(wobs, c1, cp, costs),
                _ => self.costs_hot_avx2::<8>(wobs, c1, cp, costs),
            }
            costs[self.hot_len..].fill(NO_COST);
            return;
        }
        let used = self.hot_len.next_multiple_of(8);
        let mut got = [0u64; HOT];
        for o in s.of(r) {
            let row = &self.hot_ln[o.ft as usize * HOT..][..used];
            for (g, &l) in got[..used].iter_mut().zip(row) {
                *g += o.c as u64 * l as u64;
            }
        }
        for (j, cost) in costs[..self.hot_len].iter_mut().enumerate() {
            let [lt0, lt1, lt2] = [self.hot_lt[0][j], self.hot_lt[1][j], self.hot_lt[2][j]];
            *cost = cp[0] * lt0 + cp[1] * lt1 + cp[2] * lt2 - got[j] as i64;
        }
        costs[self.hot_len..].fill(NO_COST);
    }

    /// `costs_hot` for the first `8 * B` slots of a word with at most `MAX_C32` counts.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    fn costs_hot_avx2<const B: usize>(
        &self,
        wobs: &[Obs],
        c1_len: usize,
        cp: [i64; NPARTS],
        costs: &mut [i64; HOT],
    ) {
        const { assert!(B * 8 <= HOT) };
        let (ones, more) = wobs.split_at(c1_len);
        let hot = self.hot_ln.as_ptr();
        // SAFETY: AVX2 is enabled by cfg. `o.ft < nf` and `8 * B <= HOT`, so every load of a row
        // stays inside `hot_ln` (`nf * HOT` entries); the loads of `hot_lt[p]` and the stores to
        // `costs` stay inside `HOT` entries. The 32-bit sums are exact because the counts of the
        // word add up to at most `MAX_C32`, and `_mm256_mul_epu32` is exact because both factors
        // (`cp <= MAX_C32`, logs of at most 2^22) fit in 32 bits.
        unsafe {
            let mut acc = [_mm256_setzero_si256(); B];
            for o in ones {
                let row = hot.add(o.ft as usize * HOT);
                for (b, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_epi32(*a, _mm256_loadu_si256(row.add(8 * b).cast()));
                }
            }
            for o in more {
                let row = hot.add(o.ft as usize * HOT);
                let c = _mm256_set1_epi32(o.c as i32);
                for (b, a) in acc.iter_mut().enumerate() {
                    let l = _mm256_loadu_si256(row.add(8 * b).cast());
                    *a = _mm256_add_epi32(*a, _mm256_mullo_epi32(c, l));
                }
            }
            let c = cp.map(|c| _mm256_set1_epi64x(c));
            let lt = |p: usize, j: usize| _mm256_loadu_si256(self.hot_lt[p].as_ptr().add(j).cast());
            for (b, &a) in acc.iter().enumerate() {
                let halves = [_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a)];
                for (h, &half) in halves.iter().enumerate() {
                    let j = 8 * b + 4 * h;
                    let base = _mm256_add_epi64(
                        _mm256_add_epi64(_mm256_mul_epu32(c[0], lt(0, j)), _mm256_mul_epu32(c[1], lt(1, j))),
                        _mm256_mul_epu32(c[2], lt(2, j)),
                    );
                    let cost = _mm256_sub_epi64(base, _mm256_cvtepu32_epi64(half));
                    _mm256_storeu_si256(costs.as_mut_ptr().add(j).cast(), cost);
                }
            }
        }
    }
}

/// Moves each word, in rank order, to the group where it is strictly cheapest (the lowest group
/// on a tie), for at most `ROUNDS` passes.
///
/// A visit only compares the groups that changed since the previous visit of the same word. The
/// others cost what they did then, that is at least `bound[r]`, so they cannot win while the
/// word's own group costs no more than that.
fn settle_flat(s: &WordObs, tb: &mut FlatTables, grp: &mut [u16]) {
    let nsel = grp.len();
    tb.load(s, grp);
    let mut costs = vec![0i64; tb.k_flat];
    let mut hot_costs = [NO_COST; HOT];
    // Cost of each word in its group, the word taken out, at its last visit.
    let mut own = vec![0i64; nsel];
    // No other group cost less than this at the last visit.
    let mut bound = vec![NO_COST; nsel];
    // Number of the visit that last changed each group. Visits count from `nsel`, so that a
    // group which never changed is older than any visit.
    let mut stamp = vec![0usize; tb.k_flat];
    let mut now = nsel;
    // Whether every group that changed since the previous visit of the current word has a slot.
    let mut hot = false;
    // How often the slots are matched to the groups that changed during the last `nsel` visits.
    let refresh = nsel.div_ceil(8);
    // Visits since the last move, that move included: see `split_ranges`.
    let mut still = 0usize;

    for round in 0..ROUNDS {
        for r in 0..nsel {
            if still == nsel {
                return;
            }
            let last = now - nsel;
            if round > 0 && r % refresh == 0 {
                let mut sl = 0;
                while sl < tb.hot_len {
                    if stamp[tb.hot_id[sl] as usize] <= last {
                        tb.drop_hot(sl);
                    } else {
                        sl += 1;
                    }
                }
                if !hot && stamp.iter().filter(|&&st| st > last).count() <= HOT {
                    hot = true;
                    for g in 0..tb.k_flat {
                        if stamp[g] > last && tb.slot[g] == NO_SLOT {
                            hot &= tb.add_hot(g);
                        }
                    }
                }
            }

            let cur = grp[r] as usize;
            let cost_cur = if round > 0 && stamp[cur] <= last {
                own[r]
            } else {
                tb.cost_out(s, r, cur)
            };
            let mut best = cur;
            let mut best_cost = cost_cur;
            let mut low;
            if hot && cost_cur <= bound[r] {
                tb.costs_hot(s, r, &mut hot_costs);
                let used = &mut hot_costs[..tb.hot_len.next_multiple_of(8)];
                if tb.slot[cur] != NO_SLOT {
                    used[tb.slot[cur] as usize] = NO_COST;
                }
                low = min_cost(used);
                if low < cost_cur {
                    let mut at = 0;
                    best = usize::MAX;
                    for (sl, &c) in used.iter().enumerate() {
                        if c == low && (tb.hot_id[sl] as usize) < best {
                            best = tb.hot_id[sl] as usize;
                            at = sl;
                        }
                    }
                    best_cost = low;
                    used[at] = NO_COST;
                    low = min_cost(used).min(cost_cur);
                }
                low = low.min(bound[r]);
            } else {
                tb.costs_all(s, r, &mut costs);
                costs[cur] = NO_COST;
                low = min_cost(&costs);
                if low < cost_cur {
                    best = costs.iter().position(|&c| c == low).unwrap_or(cur);
                    best_cost = low;
                    costs[best] = NO_COST;
                    low = min_cost(&costs).min(cost_cur);
                }
            }
            own[r] = best_cost;
            bound[r] = low;
            if best == cur {
                still += 1;
            } else {
                still = 1;
                tb.move_word(s, r, cur, best);
                grp[r] = best as u16;
                for g in [cur, best] {
                    stamp[g] = now;
                    if hot && tb.slot[g] == NO_SLOT {
                        hot = tb.add_hot(g);
                    }
                }
            }
            now += 1;
        }
    }
}

fn group_words(inp: &[u8], w: &mut Words, sel: &[u32], groups: usize, flat: usize) {
    const R: usize = 256;
    const FB: usize = 3;

    let n = inp.len();
    let mut kall = groups.clamp(2, 16384);
    let mut k_flat = flat.clamp(2, 1024);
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
    let nf = 2 * fa + FB;
    let fsize: [u64; 3] = [fa as u64, FB as u64, fa as u64];
    let part = |ft: usize| -> usize {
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

    let nsel = sel.len();
    // The `(rank << 12) | ft` keys of `Map32` need both bounds. `wrt_encode` uses the fixed
    // layout `[96, 24, 8, 0, 0]`, so `sel` holds at most 96 + 24 * 2^7 + 8 * 2^14 = 134_240
    // words, and `nf <= 2 * (514 + 1024) + 3 = 3079`; a key never reaches `Map32::EMPTY`.
    assert!(nsel < (1 << 20) && nf < (1 << 12));
    for (r, &k) in sel.iter().enumerate() {
        w.e[k as usize].rank = r as u32;
    }

    let mut obs: Vec<Obs> = Vec::new();
    let mut first: Vec<u32> = Vec::new();
    let mut adj: Vec<(u32, u32)> = Vec::new();

    // Phase 1 collect: single scan of `inp` into a compact 32-bit keyed map `(rank << 12) | ft`,
    // then O(M) bucket-scatter by word rank. Also records adjacent coded-word pairs `(prev_rank,
    // k_rank)` where at least one endpoint has `rank >= R`, so Phase 2 reconstructs its exact
    // observation list without rescanning `inp` or hashing again.
    {
        let mut seen = Map32::with_capacity(nsel.saturating_mul(40));
        let mut prev_r = NONE;
        let mut prevend = usize::MAX;
        let mut waiting = false;
        let mut i = 0usize;
        while i < n {
            if !is_letter(inp[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < n && is_letter(inp[j]) {
                j += 1;
            }
            let (k, f) = coded_word(inp, i, j, w);
            let kr = if k == NONE { NONE } else { w.e[k as usize].rank };
            let wf_k = 256u32
                + if kr == NONE {
                    (R + 1) as u32
                } else if (kr as usize) < R {
                    kr
                } else {
                    R as u32
                };
            if waiting {
                seen.inc((prev_r << 12) | ((fa + FB) as u32 + wf_k));
                if kr != NONE && ((prev_r as usize) >= R || (kr as usize) >= R) {
                    adj.push((prev_r, kr));
                }
            }
            waiting = false;
            if kr != NONE {
                let mut feat = b'\n' as u32;
                if i > 0 && inp[i - 1] != b' ' {
                    feat = fold(inp[i - 1]);
                } else if i > 0 && prevend == i - 1 {
                    feat = 256u32
                        + if prev_r == NONE {
                            (R + 1) as u32
                        } else if (prev_r as usize) < R {
                            prev_r
                        } else {
                            R as u32
                        };
                } else if i >= 2 {
                    feat = 128 + fold(inp[i - 2]);
                }
                seen.inc((kr << 12) | feat);
                seen.inc((kr << 12) | (fa as u32 + f as u32));

                feat = b'\n' as u32;
                if j < n && inp[j] != b' ' {
                    feat = fold(inp[j]);
                } else if j + 1 < n && is_letter(inp[j + 1]) {
                    waiting = true;
                } else if j + 1 < n {
                    feat = 128 + fold(inp[j + 1]);
                }
                if !waiting {
                    seen.inc((kr << 12) | ((fa + FB) as u32 + feat));
                }
            }
            prev_r = kr;
            prevend = j;
            i = j;
        }
        first.resize(nsel + 1, 0);
        for &(key, _) in &seen.slots {
            if key != Map32::EMPTY {
                first[(key >> 12) as usize + 1] += 1;
            }
        }
        for r in 0..nsel {
            first[r + 1] += first[r];
        }
        obs.resize(seen.used, Obs { c: 0, ft: 0, p: 0 });
        let mut cursor = first[..nsel].to_vec();
        for &(key, val) in &seen.slots {
            if key != Map32::EMPTY {
                let r = (key >> 12) as usize;
                let ft = (key & 0xFFF) as usize;
                let pos = cursor[r] as usize;
                cursor[r] = (pos + 1) as u32;
                // SAFETY: `pos < first[r + 1] <= obs.len()` because `first` counted exact bucket sizes.
                unsafe {
                    *obs.get_unchecked_mut(pos) = Obs {
                        c: val,
                        ft: ft as u16,
                        p: part(ft) as u8,
                    };
                }
            }
        }
    }

    let mut word_c_part = vec![[0i64; NPARTS]; nsel];
    let mut word_splits = vec![(0u32, 0u32); nsel];

    let build_c_part = |obs: &mut [Obs],
                        first: &[u32],
                        word_c_part: &mut [[i64; NPARTS]],
                        word_splits: &mut [(u32, u32)]| {
        let mut s_mid: Vec<Obs> = Vec::new();
        let mut s_hi: Vec<Obs> = Vec::new();
        for r in 0..nsel {
            let o0 = first[r] as usize;
            let o1 = first[r + 1] as usize;
            obs[o0..o1].sort_unstable_by_key(|o| o.ft);
            let mut cp = [0i64; NPARTS];
            s_mid.clear();
            s_hi.clear();
            let mut wpos = o0;
            for rpos in o0..o1 {
                let item = obs[rpos];
                cp[item.p as usize] += item.c as i64;
                if item.c == 1 {
                    obs[wpos] = item;
                    wpos += 1;
                } else if item.c <= MAX_C32 {
                    s_mid.push(item);
                } else {
                    s_hi.push(item);
                }
            }
            let c1_len = wpos - o0;
            obs[wpos..wpos + s_mid.len()].copy_from_slice(&s_mid);
            wpos += s_mid.len();
            let sm_len = wpos - o0;
            obs[wpos..wpos + s_hi.len()].copy_from_slice(&s_hi);
            word_c_part[r] = cp;
            word_splits[r] = (c1_len as u32, sm_len as u32);
        }
    };

    build_c_part(&mut obs, &first, &mut word_c_part, &mut word_splits);

    // Halves the words into `k_flat` groups, then lets every word pick any group.
    let words = WordObs {
        obs: &obs,
        first: &first,
        c_part: &word_c_part,
        splits: &word_splits,
        nf,
        fsize,
    };
    let mut byg: Vec<u32> = (0..nsel as u32).collect();
    let mut grp = split_ranges(&words, &mut byg, vec![(0, nsel, 0)], k_flat.trailing_zeros());
    let mut tables = FlatTables::new(nf, k_flat);
    settle_flat(&words, &mut tables, &mut grp);

    // Phase 2 collect: reuse static observations from Phase 1 (dropping only `256 + R` and
    // `fa + FB + 256 + R`) and expand recorded `adj` edges into per-group counts per word.
    {
        let mut dl_off = vec![0u32; nsel + 1];
        let mut dr_off = vec![0u32; nsel + 1];
        for &(pr, kr) in &adj {
            if (pr as usize) >= R {
                dl_off[kr as usize + 1] += 1;
            }
            if (kr as usize) >= R {
                dr_off[pr as usize + 1] += 1;
            }
        }
        for r in 0..nsel {
            dl_off[r + 1] += dl_off[r];
            dr_off[r + 1] += dr_off[r];
        }
        let mut dl_grp = vec![0u16; dl_off[nsel] as usize];
        let mut dr_grp = vec![0u16; dr_off[nsel] as usize];
        let mut dl_cur = dl_off[..nsel].to_vec();
        let mut dr_cur = dr_off[..nsel].to_vec();
        for &(pr, kr) in &adj {
            let pru = pr as usize;
            let kru = kr as usize;
            if pru >= R {
                let pos = dl_cur[kru] as usize;
                dl_cur[kru] = (pos + 1) as u32;
                dl_grp[pos] = grp[pru];
            }
            if kru >= R {
                let pos = dr_cur[pru] as usize;
                dr_cur[pru] = (pos + 1) as u32;
                dr_grp[pos] = grp[kru];
            }
        }
        drop(adj);
        let dyn_l = (256 + R) as u16;
        let dyn_r = (fa + FB + 256 + R) as u16;
        let base_l = (256 + R + 2) as u16;
        let base_r = (fa + FB + 256 + R + 2) as u16;
        let mut obs2: Vec<Obs> = Vec::with_capacity(obs.len() + obs.len() / 2);
        let mut first2 = vec![0u32; nsel + 1];
        let mut gcnt = [0u32; 1024];
        let mut touched: Vec<u16> = Vec::with_capacity(k_flat);
        for r in 0..nsel {
            first2[r] = obs2.len() as u32;
            for &o in &obs[first[r] as usize..first[r + 1] as usize] {
                if o.ft != dyn_l && o.ft != dyn_r {
                    obs2.push(o);
                }
            }
            touched.clear();
            for &grp in &dl_grp[dl_off[r] as usize..dl_off[r + 1] as usize] {
                let gu = grp as usize;
                if gcnt[gu] == 0 {
                    touched.push(grp);
                }
                gcnt[gu] += 1;
            }
            for &grp in &touched {
                let c = gcnt[grp as usize];
                gcnt[grp as usize] = 0;
                obs2.push(Obs { c, ft: base_l + grp, p: 0 });
            }
            touched.clear();
            for &grp in &dr_grp[dr_off[r] as usize..dr_off[r + 1] as usize] {
                let gu = grp as usize;
                if gcnt[gu] == 0 {
                    touched.push(grp);
                }
                gcnt[gu] += 1;
            }
            for &grp in &touched {
                let c = gcnt[grp as usize];
                gcnt[grp as usize] = 0;
                obs2.push(Obs { c, ft: base_r + grp, p: 2 });
            }
        }
        first2[nsel] = obs2.len() as u32;
        obs = obs2;
        first = first2;
    }
    build_c_part(&mut obs, &first, &mut word_c_part, &mut word_splits);
    let words = WordObs {
        obs: &obs,
        first: &first,
        c_part: &word_c_part,
        splits: &word_splits,
        nf,
        fsize,
    };
    settle_flat(&words, &mut tables, &mut grp);
    drop(tables);

    // Halves each group again until there are `kall` of them.
    let depth = (kall / k_flat).trailing_zeros();
    byg.sort_unstable_by_key(|&r| (grp[r as usize], r));
    let mut todo: Vec<(usize, usize, u32)> = Vec::new();
    let mut lo = 0usize;
    for same in byg.chunk_by(|&a, &b| grp[a as usize] == grp[b as usize]) {
        todo.push((lo, lo + same.len(), 0));
        lo += same.len();
    }
    let path = split_ranges(&words, &mut byg, todo, depth);
    for (r, &k) in sel.iter().enumerate() {
        w.e[k as usize].grp = (grp[r] << depth) | path[r];
    }
}

fn encode_words(inp: &[u8], l: &Layout, out: &mut Vec<u8>) -> bool {
    const MINFREQ: u32 = 6;
    const GROUPS: usize = 4096;
    const GFLAT: usize = 256;

    let n = inp.len();
    let mut w = Words::new();
    let mut g: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];

    if l.base[Layout::NW] != 0 {
        let mut i = 0usize;
        while i < n {
            if !is_letter(inp[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < n && is_letter(inp[j]) {
                j += 1;
            }
            if codable(inp, i, j) {
                let p = &inp[i..j];
                let (fm, h) = form_and_hash(p);
                if fm >= 0 {
                    let id = w.find_or_add(p, h) as usize;
                    w.e[id].cnt = w.e[id].cnt.saturating_add(1);
                }
            }
            i = j;
        }

        let mut cand: Vec<u32> = Vec::new();
        for (k, ent) in w.e.iter().enumerate() {
            if ent.cnt >= MINFREQ {
                cand.push(k as u32);
            }
        }
        cand.sort_unstable_by(|&a, &b| {
            let x = &w.e[a as usize];
            let y = &w.e[b as usize];
            y.cnt.cmp(&x.cnt).then_with(|| {
                let sx = &w.text[x.off as usize..x.off as usize + x.len as usize];
                let sy = &w.text[y.off as usize..y.off as usize + y.len as usize];
                sx.cmp(sy)
            })
        });

        let mut sel: Vec<u32> = Vec::new();
        for &k in &cand {
            let ku = k as usize;
            let len = w.e[ku].len as u32;
            for (c, gc) in g.iter().enumerate().take(Layout::NW) {
                if w.e[ku].cls == Layout::NW as u8 && gc.len() < l.cap(c) && len > Layout::clen(c) {
                    w.e[ku].cls = c as u8;
                    break;
                }
            }
            if (w.e[ku].cls as usize) < Layout::NW {
                g[w.e[ku].cls as usize].push(k);
                sel.push(k);
            }
        }

        let mut gain = 0u64;
        let mut cost = 0u64;
        for &k in &sel {
            let ent = &w.e[k as usize];
            gain += (ent.cnt as u64) * ((ent.len as u32 - Layout::clen(ent.cls as usize)) as u64);
            cost += ent.len as u64 + 1;
        }
        let left = if gain > cost { n as u64 - (gain - cost) } else { n as u64 };
        if left + left / 8 >= n as u64 {
            return false;
        }

        if !sel.is_empty() {
            w.rebuild_for_selected(&sel);
            group_words(inp, &mut w, &sel, GROUPS, GFLAT);
        }
        g[0].sort_unstable_by(|&a, &b| {
            let x = &w.e[a as usize];
            let y = &w.e[b as usize];
            x.grp.cmp(&y.grp).then_with(|| x.rank.cmp(&y.rank))
        });
        for gc in g.iter_mut().take(Layout::NW).skip(1) {
            gc.sort_unstable_by(|&a, &b| {
                let x = &w.e[a as usize];
                let y = &w.e[b as usize];
                x.grp.cmp(&y.grp).then_with(|| {
                    let sx = &w.text[x.off as usize..x.off as usize + x.len as usize];
                    let sy = &w.text[y.off as usize..y.off as usize + y.len as usize];
                    sx.cmp(sy)
                })
            });
        }
    }

    out.reserve(n / 2 + n / 8 + 64);
    for gc in g.iter().take(Layout::NW) {
        for (next, &k) in gc.iter().enumerate() {
            let ku = k as usize;
            w.e[ku].code = next as u32;
            let off = w.e[ku].off as usize;
            let len = w.e[ku].len as usize;
            out.extend_from_slice(&w.text[off..off + len]);
            out.push(b'\n');
        }
        out.push(b'\n');
    }
    out.extend_from_slice(&[0u8; 4]);

    let mut i = 0usize;
    while i < n {
        let c = inp[i];
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(inp[j]) {
                j += 1;
            }
            let tag = i > 0 && (inp[i - 1] == b'<' || (inp[i - 1] == b'/' && i > 1 && inp[i - 2] == b'<'));
            let (k, f) = if tag {
                (NONE, -1)
            } else {
                coded_word(inp, i, j, &w)
            };
            if k != NONE {
                if f != 0 {
                    out.push(if f == 1 { l.f1 } else { l.f2 });
                }
                let ent = &w.e[k as usize];
                put_code(out, l, ent.cls as usize, ent.code);
            } else {
                out.extend_from_slice(&inp[i..j]);
            }
            i = j;
        } else if c >= 128 {
            out.push(l.esc);
            while i < n && inp[i] >= 128 {
                out.push(inp[i]);
                i += 1;
            }
        } else {
            if l.reserved(c) {
                out.push(l.esc);
            }
            out.push(c);
            i += 1;
        }
    }
    true
}

trait WrtSink {
    /// Most bytes this sink takes in total.
    fn limit(&self) -> usize;
    fn reserve_hint(&mut self, cap: usize);
    fn written(&self) -> u64;
    fn push(&mut self, b: u8) -> bool;
}

struct WrtVecSink<'a> {
    out: &'a mut Vec<u8>,
    max: usize,
}

impl WrtSink for WrtVecSink<'_> {
    #[inline(always)]
    fn limit(&self) -> usize {
        self.max
    }
    #[inline(always)]
    fn reserve_hint(&mut self, cap: usize) {
        self.out.reserve(cap);
    }
    #[inline(always)]
    fn written(&self) -> u64 {
        self.out.len() as u64
    }
    #[inline(always)]
    fn push(&mut self, b: u8) -> bool {
        if self.out.len() >= self.max {
            return false;
        }
        self.out.push(b);
        true
    }
}

struct WrtVerifySink<'a> {
    expected: &'a [u8],
    pos: usize,
}

impl WrtSink for WrtVerifySink<'_> {
    #[inline(always)]
    fn limit(&self) -> usize {
        self.expected.len()
    }
    #[inline(always)]
    fn reserve_hint(&mut self, _cap: usize) {}
    #[inline(always)]
    fn written(&self) -> u64 {
        self.pos as u64
    }
    #[inline(always)]
    fn push(&mut self, b: u8) -> bool {
        if self.expected.get(self.pos) != Some(&b) {
            return false;
        }
        self.pos += 1;
        true
    }
}

fn decode_words_sink<S: WrtSink>(
    p: &[u8],
    l: &Layout,
    dict: &[Vec<(u32, u32)>; 3],
    text: &[u8],
    orig: u64,
    out: &mut S,
    dcase: Option<&[Vec<u8>; 3]>,
) -> bool {
    let n = p.len();
    let mut i = 0usize;
    while i < n {
        let c = p[i];
        if c < 128 && !l.reserved(c) {
            if !out.push(c) {
                return false;
            }
            i += 1;
            continue;
        }
        if c == l.esc {
            i += 1;
            if i >= n {
                return false;
            }
            if p[i] < 128 {
                if !out.push(p[i]) {
                    return false;
                }
                i += 1;
            } else {
                while i < n && p[i] >= 128 {
                    if !out.push(p[i]) {
                        return false;
                    }
                    i += 1;
                }
            }
            continue;
        }
        let mut f = 0i32;
        if c < 128 {
            f = if c == l.f1 { 1 } else { 2 };
            i += 1;
            if i >= n || p[i] < 128 {
                return false;
            }
        }
        let Some((t, idx, len)) = get_code(p, i, l) else {
            return false;
        };
        if t >= Layout::NW || (idx as usize) >= dict[t].len() || out.written() > orig {
            return false;
        }
        i += len;
        let (off, wlen) = dict[t][idx as usize];
        let w = &text[off as usize..(off + wlen) as usize];
        let eff = if let Some(dc_tab) = dcase {
            let dc = dc_tab[t][idx as usize] as i32;
            if f == 0 {
                dc
            } else if dc == 0 {
                f
            } else if dc == 1 {
                if f == 1 { 0 } else { 2 }
            } else if f == 1 {
                1
            } else {
                0
            }
        } else {
            f
        };
        for (s, &ch) in w.iter().enumerate() {
            if !out.push(if eff == 2 || (eff == 1 && s == 0) {
                ch - 32
            } else {
                ch
            }) {
                return false;
            }
        }
    }
    true
}

#[cfg(feature = "encode")]
pub fn wrt_encode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    let n = inp.len();
    let mut l = Layout::new();
    let sizes = [96, 24, 8, 0, 0];
    if !l.set(&sizes) || n < MINSIZE {
        return false;
    }
    l.pick_controls(inp);
    out.push(FORMAT);
    for &cnt in &l.cnt[..5] {
        out.push(cnt as u8);
    }
    out.push(l.esc);
    out.push(l.f1);
    out.push(l.f2);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    if !encode_words(inp, &l, out) {
        out.clear();
        return false;
    }
    out.len() + out.len() / 8 < n
}

fn wrt_decode_sink<S: WrtSink>(inp: &[u8], out: &mut S) -> bool {
    let n = inp.len();
    if n < HDR + Layout::NW + 4 || (inp[0] != FORMAT && inp[0] != 6) {
        return false;
    }
    let is_v6 = inp[0] == 6;
    let mut l = Layout::new();
    let mut sizes = [0i32; 5];
    for c in 0..5 {
        sizes[c] = inp[1 + c] as i32;
    }
    if !l.set(&sizes) || !l.set_controls(inp[6], inp[7], inp[8]) {
        return false;
    }
    // `n >= HDR + NW + 4 > 17` was checked above, so this is always `Some`.
    let Some(&orig_bytes) = inp[9..].first_chunk::<8>() else {
        return false;
    };
    let orig = u64::from_le_bytes(orig_bytes);
    if orig > out.limit() as u64 {
        return false;
    }

    let mut dict: [Vec<(u32, u32)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut dcase: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut text = Vec::new();
    let mut i = HDR;
    let mut c = 0usize;
    while c < Layout::NW {
        let mut j = i;
        while j < n && ((inp[j] >= b'a' && inp[j] <= b'z') || (is_v6 && inp[j] >= b'A' && inp[j] <= b'Z')) {
            j += 1;
        }
        if j >= n || inp[j] != b'\n' || j - i > MAXLEN {
            return false;
        }
        if j == i {
            c += 1;
        } else {
            if dict[c].len() >= l.cap(c) {
                return false;
            }
            let dc = if is_v6 {
                let f = form_of(&inp[i..j]);
                if f < 0 {
                    return false;
                }
                f as u8
            } else {
                0
            };
            dcase[c].push(dc);
            dict[c].push((text.len() as u32, (j - i) as u32));
            for &b in &inp[i..j] {
                text.push(b | 32);
            }
        }
        i = j + 1;
    }

    let mut toks: [Vec<(u32, u32)>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let tcap = [NCTL, l.cap(3), l.cap(4), l.cap(5)];
    let mut low = [NONE; 32];
    let mut any = false;
    let mut tc = 0usize;
    while tc < 4 {
        if i >= n {
            return false;
        }
        let len = inp[i] as usize;
        i += 1;
        if len == 0 {
            tc += 1;
            continue;
        }
        if tc == 0 {
            if i >= n || !is_control(inp[i]) || l.reserved(inp[i]) || low[inp[i] as usize] != NONE {
                return false;
            }
            low[inp[i] as usize] = toks[0].len() as u32;
            i += 1;
        }
        if len > n - i || toks[tc].len() >= tcap[tc] {
            return false;
        }
        toks[tc].push((i as u32, len as u32));
        any = true;
        i += len;
    }

    let room = ((n - i) as u64).saturating_mul(8);
    out.reserve_hint(orig.min(room) as usize);
    let dcase_opt = if is_v6 { Some(&dcase) } else { None };
    if !any {
        return decode_words_sink(&inp[i..], &l, &dict, &text, orig, out, dcase_opt)
            && out.written() == orig;
    }

    let mut body = Vec::with_capacity(orig.min(room) as usize);
    let limit = orig.saturating_mul(2).saturating_add(16);
    while i < n {
        let ch = inp[i];
        let mut tok: Option<(u32, u32)> = None;
        if ch >= 128 {
            let Some((cl, idx, len)) = get_code(inp, i, &l) else {
                return false;
            };
            if cl < Layout::NW {
                body.extend_from_slice(&inp[i..i + len]);
            } else if (idx as usize) >= toks[cl - Layout::NW + 1].len() {
                return false;
            } else {
                tok = Some(toks[cl - Layout::NW + 1][idx as usize]);
            }
            i += len;
        } else if ch == l.esc {
            let mut j = i + 1;
            if j < n && inp[j] >= 128 {
                while j < n && inp[j] >= 128 {
                    j += 1;
                }
            } else if j < n {
                j += 1;
            }
            body.extend_from_slice(&inp[i..j]);
            i = j;
        } else if ch < 32 && low[ch as usize] != NONE {
            tok = Some(toks[0][low[ch as usize] as usize]);
            i += 1;
        } else {
            body.push(ch);
            i += 1;
        }
        if let Some((off, len)) = tok {
            if body.len() as u64 > limit {
                return false;
            }
            body.extend_from_slice(&inp[off as usize..(off + len) as usize]);
        }
    }
    decode_words_sink(&body, &l, &dict, &text, orig, out, dcase_opt) && out.written() == orig
}

pub fn wrt_decode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    wrt_decode_bounded(inp, out, usize::MAX)
}

/// [`wrt_decode`] for at most `max_out` bytes: a stream that announces more is refused.
pub fn wrt_decode_bounded(inp: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    out.clear();
    let mut sink = WrtVecSink { out, max: max_out };
    wrt_decode_sink(inp, &mut sink)
}

#[cfg(feature = "encode")]
pub fn wrt_decodes_to(inp: &[u8], expected: &[u8]) -> bool {
    let mut sink = WrtVerifySink { expected, pos: 0 };
    wrt_decode_sink(inp, &mut sink) && sink.pos == expected.len()
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    /// Unmodified scalar reference oracle for `group_words` (no pair-skipping, no SIMD).
    /// Used to verify that optimized `group_words` / `wrt_encode` produces byte-identical output.
    fn group_words_oracle(inp: &[u8], w: &mut Words, sel: &[u32], groups: usize, flat: usize) {
        const ROUNDS: usize = 24;
        const R: usize = 256;
        const FB: usize = 3;
        const NPARTS: usize = 3;

        let n = inp.len();
        let mut kall = groups.clamp(2, 16384);
        let mut k_flat = flat.clamp(2, 1024);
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
        let nf = 2 * fa + FB;
        let fsize: [u64; 3] = [fa as u64, FB as u64, fa as u64];
        let part = |ft: usize| -> usize {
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

        let nsel = sel.len();
        for (r, &k) in sel.iter().enumerate() {
            w.e[k as usize].rank = r as u32;
        }

        let collect = |use_grp: bool, w: &Words| -> (Vec<Obs>, Vec<u32>) {
            let mut map: std::collections::HashMap<u64, u32> = std::collections::HashMap::new();
            let mut prev_r = NONE;
            let mut prevend = usize::MAX;
            let mut waiting = false;
            let mut i = 0usize;
            while i < n {
                if !is_letter(inp[i]) {
                    i += 1;
                    continue;
                }
                let mut j = i + 1;
                while j < n && is_letter(inp[j]) {
                    j += 1;
                }
                let (k, f) = coded_word(inp, i, j, w);
                let kr = if k == NONE { NONE } else { w.e[k as usize].rank };
                let wf_k = 256u32
                    + if kr == NONE {
                        (R + 1) as u32
                    } else if (kr as usize) < R {
                        kr
                    } else if use_grp {
                        (R + 2) as u32 + w.e[k as usize].grp as u32
                    } else {
                        R as u32
                    };
                if waiting {
                    let key = ((prev_r as u64) << 16) | ((fa + FB) as u64 + wf_k as u64);
                    *map.entry(key).or_insert(0) += 1;
                }
                waiting = false;
                if kr != NONE {
                    let mut feat = b'\n' as u32;
                    if i > 0 && inp[i - 1] != b' ' {
                        feat = fold(inp[i - 1]);
                    } else if i > 0 && prevend == i - 1 {
                        feat = 256u32
                            + if prev_r == NONE {
                                (R + 1) as u32
                            } else if (prev_r as usize) < R {
                                prev_r
                            } else if use_grp {
                                (R + 2) as u32 + w.e[sel[prev_r as usize] as usize].grp as u32
                            } else {
                                R as u32
                            };
                    } else if i >= 2 {
                        feat = 128 + fold(inp[i - 2]);
                    }
                    *map.entry(((kr as u64) << 16) | feat as u64).or_insert(0) += 1;
                    *map.entry(((kr as u64) << 16) | (fa as u64 + f as u64))
                        .or_insert(0) += 1;

                    feat = b'\n' as u32;
                    if j < n && inp[j] != b' ' {
                        feat = fold(inp[j]);
                    } else if j + 1 < n && is_letter(inp[j + 1]) {
                        waiting = true;
                    } else if j + 1 < n {
                        feat = 128 + fold(inp[j + 1]);
                    }
                    if !waiting {
                        *map.entry(((kr as u64) << 16) | ((fa + FB) as u64 + feat as u64))
                            .or_insert(0) += 1;
                    }
                }
                prev_r = kr;
                prevend = j;
                i = j;
            }
            let mut per_r: Vec<Vec<Obs>> = vec![Vec::new(); nsel];
            for (key, c) in map {
                let r = (key >> 16) as usize;
                let ft = (key & 0xFFFF) as usize;
                per_r[r].push(Obs {
                    c,
                    ft: ft as u16,
                    p: part(ft) as u8,
                });
            }
            let mut obs = Vec::new();
            let mut first = vec![0u32; nsel + 1];
            for r in 0..nsel {
                per_r[r].sort_unstable_by_key(|o| o.ft);
                first[r] = obs.len() as u32;
                obs.extend_from_slice(&per_r[r]);
            }
            first[nsel] = obs.len() as u32;
            (obs, first)
        };

        let mut n_cnt = vec![0u32; nf * k_flat];
        let mut t_cnt = vec![0u64; NPARTS * k_flat];

        let move_ref = |wobs: &[Obs], g: usize, in_: bool, n_cnt: &mut [u32], t_cnt: &mut [u64]| {
            for o in wobs {
                let idx = g * nf + o.ft as usize;
                let tidx = (o.p as usize) * k_flat + g;
                if in_ {
                    n_cnt[idx] += o.c;
                    t_cnt[tidx] += o.c as u64;
                } else {
                    n_cnt[idx] -= o.c;
                    t_cnt[tidx] -= o.c as u64;
                }
            }
        };

        let eval_group = |wobs: &[Obs], g: usize, n_cnt: &[u32], t_cnt: &[u64]| -> i64 {
            let mut cost = 0i64;
            for o in wobs {
                let ci = o.c as i64;
                let tg = t_cnt[(o.p as usize) * k_flat + g];
                let ng = n_cnt[g * nf + o.ft as usize];
                cost += ci * (lg(tg + fsize[o.p as usize]) - lg(ng as u64 + 1));
            }
            cost
        };

        let settle_ref = |w: &mut Words,
                          obs: &[Obs],
                          first: &[u32],
                          n_cnt: &mut [u32],
                          t_cnt: &mut [u64],
                          ng: usize,
                          pairs: bool| {
            n_cnt.fill(0);
            t_cnt.fill(0);
            for (r, &k) in sel.iter().enumerate() {
                let grp = w.e[k as usize].grp as usize;
                move_ref(&obs[first[r] as usize..first[r + 1] as usize], grp, true, n_cnt, t_cnt);
            }
            for _round in 0..ROUNDS {
                let mut moved = 0usize;
                for (r, &k) in sel.iter().enumerate() {
                    let ku = k as usize;
                    let cur = w.e[ku].grp as usize;
                    let wobs = &obs[first[r] as usize..first[r + 1] as usize];
                    move_ref(wobs, cur, false, n_cnt, t_cnt);
                    let mut best = cur;
                    let mut best_cost = eval_group(wobs, cur, n_cnt, t_cnt);
                    if pairs {
                        let other = cur ^ 1;
                        let c = eval_group(wobs, other, n_cnt, t_cnt);
                        if c < best_cost {
                            best = other;
                        }
                    } else {
                        for cand in 0..ng {
                            if cand == cur {
                                continue;
                            }
                            let c = eval_group(wobs, cand, n_cnt, t_cnt);
                            if c < best_cost {
                                best = cand;
                                best_cost = c;
                            }
                        }
                    }
                    move_ref(wobs, best, true, n_cnt, t_cnt);
                    if best != cur {
                        w.e[ku].grp = best as u16;
                        moved += 1;
                    }
                }
                if moved == 0 {
                    break;
                }
            }
        };

        let (obs1, first1) = collect(false, w);
        let mut half = vec![0u32; k_flat];
        for &k in sel {
            w.e[k as usize].grp = 0;
        }
        let mut g = 1usize;
        while g < k_flat {
            for &k in sel {
                let x = &mut w.e[k as usize].grp;
                let hv = half[*x as usize];
                half[*x as usize] = hv + 1;
                *x = (2 * (*x as u32) + (hv & 1)) as u16;
            }
            half.fill(0);
            settle_ref(w, &obs1, &first1, &mut n_cnt, &mut t_cnt, g * 2, true);
            g *= 2;
        }
        settle_ref(w, &obs1, &first1, &mut n_cnt, &mut t_cnt, k_flat, false);

        let (obs2, first2) = collect(true, w);
        settle_ref(w, &obs2, &first2, &mut n_cnt, &mut t_cnt, k_flat, false);

        let mut depth = 0u32;
        while (k_flat << depth) < kall {
            depth += 1;
        }
        if depth == 0 {
            return;
        }
        let mut byg: Vec<u32> = (0..nsel as u32).collect();
        byg.sort_by_key(|&r| w.e[sel[r as usize] as usize].grp);
        let mut todo: Vec<(usize, usize, u32)> = Vec::new();
        let mut lo = 0usize;
        while lo < byg.len() {
            let mut hi = lo + 1;
            let g0 = w.e[sel[byg[lo] as usize] as usize].grp;
            while hi < byg.len() && w.e[sel[byg[hi] as usize] as usize].grp == g0 {
                hi += 1;
            }
            todo.push((lo, hi, 0));
            lo = hi;
        }
        let mut path = vec![0u16; nsel];
        let mut side = vec![0u8; nsel];
        while let Some((rlo, rhi, rlevel)) = todo.pop() {
            if rlevel == depth {
                continue;
            }
            if rhi - rlo < 2 {
                for &r in &byg[rlo..rhi] {
                    path[r as usize] <<= depth - rlevel;
                }
                continue;
            }
            n_cnt[..nf * 2].fill(0);
            t_cnt.fill(0);
            for (i, &r) in byg[rlo..rhi].iter().enumerate() {
                let ru = r as usize;
                let sd = (i & 1) as u8;
                side[ru] = sd;
                move_ref(&obs2[first2[ru] as usize..first2[ru + 1] as usize], sd as usize, true, &mut n_cnt, &mut t_cnt);
            }
            for _round in 0..ROUNDS {
                let mut moved = 0usize;
                for &r in &byg[rlo..rhi] {
                    let ru = r as usize;
                    let cur = side[ru] as usize;
                    let other = cur ^ 1;
                    let wobs = &obs2[first2[ru] as usize..first2[ru + 1] as usize];
                    move_ref(wobs, cur, false, &mut n_cnt, &mut t_cnt);
                    let c_cur = eval_group(wobs, cur, &n_cnt, &t_cnt);
                    let c_oth = eval_group(wobs, other, &n_cnt, &t_cnt);
                    let best = if c_oth < c_cur { other } else { cur };
                    move_ref(wobs, best, true, &mut n_cnt, &mut t_cnt);
                    if best != cur {
                        side[ru] = best as u8;
                        moved += 1;
                    }
                }
                if moved == 0 {
                    break;
                }
            }
            for &r in &byg[rlo..rhi] {
                let ru = r as usize;
                path[ru] = 2 * path[ru] + side[ru] as u16;
            }
            let mut left = Vec::new();
            let mut right = Vec::new();
            for &r in &byg[rlo..rhi] {
                if side[r as usize] == 0 {
                    left.push(r);
                } else {
                    right.push(r);
                }
            }
            let mid = rlo + left.len();
            byg[rlo..mid].copy_from_slice(&left);
            byg[mid..rhi].copy_from_slice(&right);
            todo.push((mid, rhi, rlevel + 1));
            todo.push((rlo, mid, rlevel + 1));
        }
        for (r, &k) in sel.iter().enumerate() {
            let ku = k as usize;
            w.e[ku].grp = (w.e[ku].grp << depth) | path[r];
        }
    }

    fn wrt_encode_oracle(inp: &[u8], out: &mut Vec<u8>) -> bool {
        out.clear();
        let n = inp.len();
        let mut l = Layout::new();
        let sizes = [96, 24, 8, 0, 0];
        if !l.set(&sizes) || n < MINSIZE {
            return false;
        }
        l.pick_controls(inp);
        out.push(FORMAT);
        for &cnt in &l.cnt[..5] {
            out.push(cnt as u8);
        }
        out.push(l.esc);
        out.push(l.f1);
        out.push(l.f2);
        out.extend_from_slice(&(n as u64).to_le_bytes());

        const MINFREQ: u32 = 6;
        const GROUPS: usize = 4096;
        const GFLAT: usize = 256;
        let mut w = Words::new();
        let mut g: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut i = 0usize;
        while i < n {
            if !is_letter(inp[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < n && is_letter(inp[j]) {
                j += 1;
            }
            if codable(inp, i, j) {
                let p = &inp[i..j];
                let (fm, h) = form_and_hash(p);
                if fm >= 0 {
                    let id = w.find_or_add(p, h) as usize;
                    w.e[id].cnt = w.e[id].cnt.saturating_add(1);
                }
            }
            i = j;
        }
        let mut cand: Vec<u32> = Vec::new();
        for (k, ent) in w.e.iter().enumerate() {
            if ent.cnt >= MINFREQ {
                cand.push(k as u32);
            }
        }
        cand.sort_unstable_by(|&a, &b| {
            let x = &w.e[a as usize];
            let y = &w.e[b as usize];
            y.cnt.cmp(&x.cnt).then_with(|| {
                let sx = &w.text[x.off as usize..x.off as usize + x.len as usize];
                let sy = &w.text[y.off as usize..y.off as usize + y.len as usize];
                sx.cmp(sy)
            })
        });
        let mut sel: Vec<u32> = Vec::new();
        for &k in &cand {
            let ku = k as usize;
            let len = w.e[ku].len as u32;
            for (c, gc) in g.iter().enumerate().take(Layout::NW) {
                if w.e[ku].cls == Layout::NW as u8 && gc.len() < l.cap(c) && len > Layout::clen(c) {
                    w.e[ku].cls = c as u8;
                    break;
                }
            }
            if (w.e[ku].cls as usize) < Layout::NW {
                g[w.e[ku].cls as usize].push(k);
                sel.push(k);
            }
        }
        let mut gain = 0u64;
        let mut cost = 0u64;
        for &k in &sel {
            let ent = &w.e[k as usize];
            gain += (ent.cnt as u64) * ((ent.len as u32 - Layout::clen(ent.cls as usize)) as u64);
            cost += ent.len as u64 + 1;
        }
        let left = if gain > cost { n as u64 - (gain - cost) } else { n as u64 };
        if left + left / 8 >= n as u64 {
            out.clear();
            return false;
        }
        if !sel.is_empty() {
            w.rebuild_for_selected(&sel);
            group_words_oracle(inp, &mut w, &sel, GROUPS, GFLAT);
        }
        g[0].sort_unstable_by(|&a, &b| {
            let x = &w.e[a as usize];
            let y = &w.e[b as usize];
            x.grp.cmp(&y.grp).then_with(|| x.rank.cmp(&y.rank))
        });
        for gc in g.iter_mut().take(Layout::NW).skip(1) {
            gc.sort_unstable_by(|&a, &b| {
                let x = &w.e[a as usize];
                let y = &w.e[b as usize];
                x.grp.cmp(&y.grp).then_with(|| {
                    let sx = &w.text[x.off as usize..x.off as usize + x.len as usize];
                    let sy = &w.text[y.off as usize..y.off as usize + y.len as usize];
                    sx.cmp(sy)
                })
            });
        }
        for gc in g.iter().take(Layout::NW) {
            for (next, &k) in gc.iter().enumerate() {
                let ku = k as usize;
                w.e[ku].code = next as u32;
                let off = w.e[ku].off as usize;
                let len = w.e[ku].len as usize;
                out.extend_from_slice(&w.text[off..off + len]);
                out.push(b'\n');
            }
            out.push(b'\n');
        }
        out.extend_from_slice(&[0u8; 4]);
        let mut i = 0usize;
        while i < n {
            let c = inp[i];
            if is_letter(c) {
                let mut j = i + 1;
                while j < n && is_letter(inp[j]) {
                    j += 1;
                }
                let tag =
                    i > 0 && (inp[i - 1] == b'<' || (inp[i - 1] == b'/' && i > 1 && inp[i - 2] == b'<'));
                let (k, f) = if tag { (NONE, -1) } else { coded_word(inp, i, j, &w) };
                if k != NONE {
                    if f != 0 {
                        out.push(if f == 1 { l.f1 } else { l.f2 });
                    }
                    let ent = &w.e[k as usize];
                    put_code(out, &l, ent.cls as usize, ent.code);
                } else {
                    out.extend_from_slice(&inp[i..j]);
                }
                i = j;
            } else if c >= 128 {
                out.push(l.esc);
                while i < n && inp[i] >= 128 {
                    out.push(inp[i]);
                    i += 1;
                }
            } else {
                if l.reserved(c) {
                    out.push(l.esc);
                }
                out.push(c);
                i += 1;
            }
        }
        out.len() + out.len() / 8 < n
    }

    fn assert_matches_oracle(label: &str, inp: &[u8]) {
        let mut enc_opt = Vec::new();
        let mut enc_ref = Vec::new();
        let ok_opt = wrt_encode(inp, &mut enc_opt);
        let ok_ref = wrt_encode_oracle(inp, &mut enc_ref);
        assert_eq!(ok_opt, ok_ref, "{label}: ok mismatch");
        assert_eq!(enc_opt, enc_ref, "{label}: encoded bytes mismatch");
        if ok_opt {
            assert!(wrt_decodes_to(&enc_opt, inp), "{label}: wrt_decodes_to failed");
            let mut dec = Vec::new();
            assert!(wrt_decode(&enc_opt, &mut dec), "{label}: wrt_decode failed");
            assert_eq!(dec, inp, "{label}: roundtrip bytes mismatch");
        }
    }

    #[test]
    fn differential_synthetic_english() {
        let text = crate::wrt::test_data::english(60_000);
        assert_matches_oracle("english_60k", &text);
    }

    #[test]
    fn differential_repeated_words_and_equal_cost_groups() {
        // Construct > 300 distinct words with identical symmetric contexts so pair-settling
        // hits exact cost ties (`cost_other == cost_cur`) and exercises all pair levels up to 128.
        let mut buf = Vec::new();
        for rep in 0..8 {
            for w in 0..320u32 {
                let a = b'a' + ((w / 26) % 26) as u8;
                let b = b'a' + (w % 26) as u8;
                let c = b'a' + ((w / 676) % 26) as u8;
                buf.extend_from_slice(b"the ");
                buf.extend_from_slice(&[a, b, c, b'x', b'y']);
                buf.extend_from_slice(if (w + rep) % 2 == 0 { b" and " } else { b" for " });
            }
            buf.push(b'\n');
        }
        assert_matches_oracle("repeated_equal_cost", &buf);
    }

    #[test]
    fn differential_mixed_case_tags_and_non_ascii() {
        let mut buf = Vec::new();
        let words = [
            "alpha", "Alpha", "ALPHA", "AlPhA", "beta", "Beta", "BETA", "gamma", "Gamma", "GAMMA",
            "delta", "Delta", "epsilon", "zeta", "theta", "lambda", "omega", "sigma",
        ];
        for i in 0..700usize {
            let w = words[i % words.len()];
            let nxt = words[(i * 7 + 3) % words.len()];
            buf.extend_from_slice(w.as_bytes());
            buf.push(b' ');
            buf.extend_from_slice(nxt.as_bytes());
            if i % 11 == 0 {
                buf.extend_from_slice(b" <tag>alpha</tag> ");
            }
            if i % 13 == 0 {
                buf.extend_from_slice(" café naïve über résumé ".as_bytes());
            }
            if i % 17 == 0 {
                buf.extend_from_slice(&[0x01, 0x02, 0x06, 0x80, 0xFF, b' ']);
            }
            buf.push(if i % 5 == 0 { b'\n' } else { b' ' });
        }
        assert_matches_oracle("mixed_case_non_ascii", &buf);
    }

    /// The words of `inp` that occur at least `min_cnt` times, most frequent first, set up the way
    /// `encode_words` hands them to `group_words`.
    fn words_of(inp: &[u8], min_cnt: u32) -> (Words, Vec<u32>) {
        let mut w = Words::new();
        let mut i = 0usize;
        while i < inp.len() {
            if !is_letter(inp[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < inp.len() && is_letter(inp[j]) {
                j += 1;
            }
            if codable(inp, i, j) {
                let p = &inp[i..j];
                let (fm, h) = form_and_hash(p);
                if fm >= 0 {
                    let id = w.find_or_add(p, h) as usize;
                    w.e[id].cnt += 1;
                }
            }
            i = j;
        }
        let mut sel: Vec<u32> =
            (0..w.e.len() as u32).filter(|&k| w.e[k as usize].cnt >= min_cnt).collect();
        for &k in &sel {
            w.e[k as usize].cls = 0;
        }
        sel.sort_unstable_by(|&a, &b| w.e[b as usize].cnt.cmp(&w.e[a as usize].cnt).then(a.cmp(&b)));
        w.rebuild_for_selected(&sel);
        (w, sel)
    }

    /// Checks `group_words` against the oracle and returns the number of words grouped.
    fn assert_same_groups(label: &str, inp: &[u8], min_cnt: u32, groups: usize, flat: usize) -> usize {
        let (mut w_opt, sel) = words_of(inp, min_cnt);
        let (mut w_ref, sel_ref) = words_of(inp, min_cnt);
        assert_eq!(sel, sel_ref);
        group_words(inp, &mut w_opt, &sel, groups, flat);
        group_words_oracle(inp, &mut w_ref, &sel, groups, flat);
        let of = |w: &Words| -> Vec<u16> { sel.iter().map(|&k| w.e[k as usize].grp).collect() };
        assert_eq!(of(&w_opt), of(&w_ref), "{label}: groups={groups} flat={flat} mismatch");
        sel.len()
    }

    /// Letters-only name of word `i`.
    fn name(i: usize) -> [u8; 4] {
        [b'a' + (i / 676 % 26) as u8, b'a' + (i / 26 % 26) as u8, b'a' + (i % 26) as u8, b'x']
    }

    /// `n` words drawn by `pick` from a 64-bit LCG, with a few kinds of separators.
    fn drawn_words(n: usize, seed: u64, pick: impl Fn(u64) -> usize) -> Vec<u8> {
        let mut x = seed;
        let mut buf = Vec::new();
        for _ in 0..n {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let r = x >> 33;
            buf.extend_from_slice(&name(pick(r)));
            buf.extend_from_slice(match (x >> 27) & 31 {
                0 => b". ",
                1 => b", ",
                2 => b"\n",
                3 => b" 7 ",
                _ => b" ",
            });
        }
        buf
    }

    /// `settle_flat` without any pruning: every visit compares every group.
    fn settle_flat_plain(s: &WordObs, grp: &mut [u16], k_flat: usize) {
        let mut n = vec![vec![0u32; s.nf]; k_flat];
        let mut t = vec![[0u64; NPARTS]; k_flat];
        for (r, &g) in grp.iter().enumerate() {
            for o in s.of(r) {
                n[g as usize][o.ft as usize] += o.c;
                t[g as usize][o.p as usize] += o.c as u64;
            }
        }
        for _ in 0..ROUNDS {
            let mut moved = false;
            for (r, own) in grp.iter_mut().enumerate() {
                let cur = *own as usize;
                for o in s.of(r) {
                    n[cur][o.ft as usize] -= o.c;
                    t[cur][o.p as usize] -= o.c as u64;
                }
                let cost = |g: usize| -> i64 {
                    let part: i64 = (0..NPARTS).map(|p| s.c_part[r][p] * lg(t[g][p] + s.fsize[p])).sum();
                    let feat: i64 =
                        s.of(r).iter().map(|o| o.c as i64 * lg(n[g][o.ft as usize] as u64 + 1)).sum();
                    part - feat
                };
                let (mut best, mut best_cost) = (cur, cost(cur));
                for g in 0..k_flat {
                    let c = cost(g);
                    if c < best_cost {
                        (best, best_cost) = (g, c);
                    }
                }
                for o in s.of(r) {
                    n[best][o.ft as usize] += o.c;
                    t[best][o.p as usize] += o.c as u64;
                }
                moved |= best != cur;
                *own = best as u16;
            }
            if !moved {
                break;
            }
        }
    }

    #[test]
    fn settle_flat_matches_plain_settling() {
        // Words made of a few topics plus noise, from random groups. Some words are copies of the
        // one before (ties), some have counts that need 64-bit sums. The many small cases put
        // every word on a slot refresh and leave empty groups; the wide ones change more groups
        // in a round than there are `HOT` slots.
        const CASES: usize = 1600;
        let mut x = 0x5EED_u64;
        let mut rnd = move |n: usize| -> usize {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((x >> 33) % n as u64) as usize
        };
        for case in 0..CASES {
            let small = case % 64 != 0;
            let k_flat = if small { 2 << rnd(5) } else { 128 << rnd(2) };
            let nsel = if small { 2 + rnd(40) } else { 800 + rnd(800) };
            let max_len = 1 + rnd(14);
            let fa = 10 + rnd(200);
            let nf = 2 * fa + 3;
            let topics = 2 + rnd(k_flat.min(40));
            let mut obs: Vec<Obs> = Vec::new();
            let mut first = vec![0u32];
            let mut c_part: Vec<[i64; NPARTS]> = Vec::new();
            let mut splits: Vec<(u32, u32)> = Vec::new();
            for r in 0..nsel {
                let mut own: Vec<Obs> = Vec::new();
                if r > 0 && rnd(6) == 0 {
                    own.extend_from_slice(&obs[first[r - 1] as usize..]);
                } else {
                    let topic = rnd(topics);
                    for _ in 0..1 + rnd(max_len) {
                        let ft = if rnd(4) == 0 { rnd(nf) } else { (topic * 17 + rnd(9)) % nf };
                        let c = match rnd(60) {
                            0 => 2100 + rnd(40_000),
                            1..=15 => 2 + rnd(9),
                            _ => 1,
                        } as u32;
                        let p = if ft < fa { 0 } else { 1 + u8::from(ft >= fa + 3) };
                        if own.iter().all(|o| o.ft as usize != ft) {
                            own.push(Obs { c, ft: ft as u16, p });
                        }
                    }
                    // Counts of 1, then up to `MAX_C32`, then larger: the order of `build_c_part`.
                    own.sort_by_key(|o| u8::from(o.c > 1) + u8::from(o.c > MAX_C32));
                }
                let mut cp = [0i64; NPARTS];
                for o in &own {
                    cp[o.p as usize] += o.c as i64;
                }
                c_part.push(cp);
                splits.push((
                    own.iter().filter(|o| o.c == 1).count() as u32,
                    own.iter().filter(|o| o.c <= MAX_C32).count() as u32,
                ));
                obs.extend(own);
                first.push(obs.len() as u32);
            }
            let s = WordObs {
                obs: &obs,
                first: &first,
                c_part: &c_part,
                splits: &splits,
                nf,
                fsize: [fa as u64, 3, fa as u64],
            };
            let mut opt: Vec<u16> = (0..nsel).map(|_| rnd(k_flat) as u16).collect();
            let mut plain = opt.clone();
            settle_flat(&s, &mut FlatTables::new(nf, k_flat), &mut opt);
            settle_flat_plain(&s, &mut plain, k_flat);
            assert_eq!(opt, plain, "case {case}: k_flat={k_flat} nsel={nsel} nf={nf}");
        }
    }

    #[test]
    fn differential_group_words_few_words() {
        for n in 1..=9usize {
            let buf: Vec<u8> = (0..n * 12)
                .flat_map(|i| [&name((i * 5 + i / n) % n)[..], b" "].concat())
                .collect();
            for (groups, flat) in [(2, 2), (8, 4), (4096, 256)] {
                assert_eq!(assert_same_groups("few", &buf, 1, groups, flat), n);
            }
        }
    }

    #[test]
    fn differential_group_words_wide_flat_over_128_pairs() {
        // `flat` from 2 groups to 512, that is up to 256 pairs and more groups than `HOT` slots.
        let text = crate::wrt::test_data::english(24_000);
        for (groups, flat) in [(4, 2), (16, 4), (256, 256), (512, 512), (4096, 256)] {
            assert!(assert_same_groups("wide", &text, 6, groups, flat) > 100);
        }
    }

    #[test]
    fn differential_group_words_more_moves_than_hot_slots() {
        // Uniform draws leave no structure to settle on: hundreds of groups change in a round, so
        // the compact copy overflows and comes back later.
        let buf = drawn_words(14_000, 7, |r| r as usize % 1100);
        assert!(assert_same_groups("uniform", &buf, 3, 4096, 256) > 1000);
        assert!(assert_same_groups("uniform", &buf, 3, 1024, 1024) > 1000);
    }

    #[test]
    fn differential_group_words_skewed_counts() {
        // A few words take most of the text: their counts exceed `MAX_C32`, on single features too.
        let buf = drawn_words(30_000, 99, |r| {
            let u = (r % 4096) as usize;
            if u < 2600 { u % 3 } else { 3 + u * u / 4096 % 400 }
        });
        let (w, sel) = words_of(&buf, 6);
        assert!(w.e[sel[0] as usize].cnt > 2 * MAX_C32);
        for (groups, flat) in [(4096, 256), (64, 16)] {
            assert_same_groups("skewed", &buf, 6, groups, flat);
        }
    }

    #[test]
    fn differential_group_words_ties() {
        // Every word has the same count and the same neighbours as many others, so most
        // comparisons tie: the own group has to win, then the lowest group.
        let mut buf = Vec::new();
        for rep in 0..7usize {
            for i in 0..600usize {
                buf.extend_from_slice(&name(i));
                buf.extend_from_slice(if (i + rep).is_multiple_of(2) { b" of " } else { b", " });
            }
            buf.push(b'\n');
        }
        for (groups, flat) in [(4096, 256), (512, 512), (32, 8)] {
            assert!(assert_same_groups("ties", &buf, 6, groups, flat) >= 600);
        }
    }

    #[test]
    fn differential_enwik8_slices() {
        // Opt-in, like the other corpus tests. The oracle is slow: short slices only.
        let Some(dir) = std::env::var_os("UZ_CORPUS_DIR") else {
            return;
        };
        let path = std::path::Path::new(&dir).join("enwik8-10M");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read enwik8-10M");
        for at in [0usize, 4_000_000, 9_000_000] {
            let Some(slice) = data.get(at..at + 400_000) else {
                continue;
            };
            assert_matches_oracle("enwik8 slice", slice);
            assert!(assert_same_groups("enwik8 slice", slice, 6, 4096, 256) > 500);
        }
    }
}
