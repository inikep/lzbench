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
    cur: usize,
    cost_cur: i64,
) -> usize {
    let cp0 = cp[0];
    let cp1 = cp[1];
    let cp2 = cp[2];
    let lt0 = lt_cnt.as_ptr();
    let dst = costs.as_mut_ptr();
    let lnp = ln_cnt.as_ptr();

    // SAFETY: Caller guarantees `k_flat` is a power of 2 (`1 << k_shift`), `lt_cnt.len() == 3 * k_flat`,
    // `costs.len() == k_flat`, `cur < k_flat`, `c1_len <= sm_len <= word_obs.len()`, and every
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

        *dst.add(cur) = cost_cur;
        let min_val = if k_flat >= 16 {
            let mut m0 = _mm256_loadu_si256(dst as *const __m256i);
            let mut m1 = _mm256_loadu_si256(dst.add(4) as *const __m256i);
            let mut m2 = _mm256_loadu_si256(dst.add(8) as *const __m256i);
            let mut m3 = _mm256_loadu_si256(dst.add(12) as *const __m256i);
            let mut g = 16usize;
            while g < k_flat {
                let v0 = _mm256_loadu_si256(dst.add(g) as *const __m256i);
                let v1 = _mm256_loadu_si256(dst.add(g + 4) as *const __m256i);
                let v2 = _mm256_loadu_si256(dst.add(g + 8) as *const __m256i);
                let v3 = _mm256_loadu_si256(dst.add(g + 12) as *const __m256i);
                m0 = _mm256_blendv_epi8(m0, v0, _mm256_cmpgt_epi64(m0, v0));
                m1 = _mm256_blendv_epi8(m1, v1, _mm256_cmpgt_epi64(m1, v1));
                m2 = _mm256_blendv_epi8(m2, v2, _mm256_cmpgt_epi64(m2, v2));
                m3 = _mm256_blendv_epi8(m3, v3, _mm256_cmpgt_epi64(m3, v3));
                g += 16;
            }
            m0 = _mm256_blendv_epi8(m0, m1, _mm256_cmpgt_epi64(m0, m1));
            m2 = _mm256_blendv_epi8(m2, m3, _mm256_cmpgt_epi64(m2, m3));
            m0 = _mm256_blendv_epi8(m0, m2, _mm256_cmpgt_epi64(m0, m2));
            let mut tmp = [0i64; 4];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, m0);
            tmp[0].min(tmp[1]).min(tmp[2]).min(tmp[3])
        } else {
            let mut mv = *dst;
            for g in 1..k_flat {
                mv = mv.min(*dst.add(g));
            }
            mv
        };
        if min_val < cost_cur {
            for g in 0..k_flat {
                if *dst.add(g) == min_val {
                    return g;
                }
            }
        }
        cur
    }
}

fn group_words(inp: &[u8], w: &mut Words, sel: &[u32], groups: usize, flat: usize) {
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

    // Column-major `n_cnt[g * nf + ft]` keeps all features of one group in a ~6 KB slice;
    // row-major `ln_cnt[ft * stride + g]` keeps all groups of one feature contiguous for AVX2;
    // `t_cnt`/`lt_cnt` indexed by `[s * stride + g]`.
    let k_shift = k_flat.trailing_zeros();
    let mut n_cnt = vec![0u32; nf * k_flat];
    let mut ln_cnt = vec![0u32; nf * k_flat];
    let mut t_cnt = vec![0u64; NPARTS * k_flat];
    let mut lt_cnt = vec![0i64; NPARTS * k_flat];

    let move_word = |word_obs: &[Obs],
                     g: usize,
                     in_: bool,
                     shift: u32,
                     n_cnt: &mut [u32],
                     ln_cnt: &mut [u32],
                     t_cnt: &mut [u64],
                     lt_cnt: &mut [i64]| {
        // Shared invariants for the unchecked accesses in this function and in `settle`:
        // `stride = 1 << shift <= k_flat`, `first[r] <= first[r + 1] <= obs.len()`, every
        // observed feature `o.ft < nf` and every group `g < stride`, so `g * nf + o.ft <
        // stride * nf <= n_cnt.len()`, `(o.ft << shift) + g < nf * stride <= ln_cnt.len()`,
        // and `o.p < NPARTS` gives `(o.p << shift) + g < NPARTS * stride <= t_cnt.len() == lt_cnt.len()`.
        let n_col = g * nf;
        for o in word_obs {
            let ft = o.ft as usize;
            let n_idx = n_col + ft;
            let ln_idx = (ft << shift) + g;
            let tidx = ((o.p as usize) << shift) + g;
            // SAFETY: `n_idx < n_cnt.len()`, `ln_idx < ln_cnt.len()`, `tidx < t_cnt.len()`
            // (invariants above); the three slices are distinct `&mut` borrows.
            unsafe {
                let x = n_cnt.get_unchecked_mut(n_idx);
                let t = t_cnt.get_unchecked_mut(tidx);
                if in_ {
                    *x += o.c;
                    *t += o.c as u64;
                } else {
                    *x -= o.c;
                    *t -= o.c as u64;
                }
                *ln_cnt.get_unchecked_mut(ln_idx) = lg_plus1(*x);
            }
        }
        for (s, &fs) in fsize.iter().enumerate() {
            let tidx = (s << shift) + g;
            // SAFETY: `s < NPARTS` and `g < stride <= k_flat`, so `tidx < t_cnt.len() == lt_cnt.len()`.
            unsafe {
                *lt_cnt.get_unchecked_mut(tidx) = lg(*t_cnt.get_unchecked(tidx) + fs);
            }
        }
    };

    let move_word_swap = |word_obs: &[Obs],
                          old_g: usize,
                          new_g: usize,
                          cp: &[i64; NPARTS],
                          shift: u32,
                          n_cnt: &mut [u32],
                          ln_cnt: &mut [u32],
                          t_cnt: &mut [u64],
                          lt_cnt: &mut [i64]| {
        let old_col = old_g * nf;
        let new_col = new_g * nf;
        for o in word_obs {
            let ft = o.ft as usize;
            let n_oi = old_col + ft;
            let n_ni = new_col + ft;
            let ln_base = ft << shift;
            let ln_oi = ln_base + old_g;
            let ln_ni = ln_base + new_g;
            // SAFETY: `ft < nf` and `old_g, new_g < stride <= k_flat`, so `n_oi, n_ni < n_cnt.len()`
            // and `ln_oi, ln_ni < ln_cnt.len()`.
            unsafe {
                let ox = n_cnt.get_unchecked_mut(n_oi);
                *ox -= o.c;
                let ov = *ox;
                *ln_cnt.get_unchecked_mut(ln_oi) = lg_plus1(ov);
                let nx = n_cnt.get_unchecked_mut(n_ni);
                *nx += o.c;
                let nv = *nx;
                *ln_cnt.get_unchecked_mut(ln_ni) = lg_plus1(nv);
            }
        }
        for (s, &fs) in fsize.iter().enumerate() {
            let c = cp[s] as u64;
            if c != 0 {
                let base = s << shift;
                // SAFETY: `s < NPARTS` and `old_g, new_g < stride <= k_flat`, so both indices are
                // `< t_cnt.len() == lt_cnt.len()`.
                unsafe {
                    let ot = t_cnt.get_unchecked_mut(base + old_g);
                    *ot -= c;
                    *lt_cnt.get_unchecked_mut(base + old_g) = lg(*ot + fs);
                    let nt = t_cnt.get_unchecked_mut(base + new_g);
                    *nt += c;
                    *lt_cnt.get_unchecked_mut(base + new_g) = lg(*nt + fs);
                }
            }
        }
    };

    let mut costs = vec![0i64; k_flat];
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

    let settle = |w: &mut Words,
                  obs: &[Obs],
                  first: &[u32],
                  word_c_part: &[[i64; NPARTS]],
                  word_splits: &[(u32, u32)],
                  n_cnt: &mut [u32],
                  ln_cnt: &mut [u32],
                  t_cnt: &mut [u64],
                  lt_cnt: &mut [i64],
                  costs: &mut [i64],
                  stride: usize,
                  pairs: bool| {
        let shift = stride.trailing_zeros();
        n_cnt[..nf * stride].fill(0);
        ln_cnt[..nf * stride].fill(0);
        t_cnt[..NPARTS * stride].fill(0);
        for (s, &fs) in fsize.iter().enumerate() {
            let v = lg(fs);
            let base = s * stride;
            lt_cnt[base..base + stride].fill(v);
        }
        for (r, &k) in sel.iter().enumerate() {
            let grp = w.e[k as usize].grp as usize;
            let wobs = &obs[first[r] as usize..first[r + 1] as usize];
            move_word(wobs, grp, true, shift, n_cnt, ln_cnt, t_cnt, lt_cnt);
        }
        if pairs {
            // Each word can only move between `cur` and `cur ^ 1`, so pairs `(2p, 2p + 1)` are
            // completely decoupled. If no word in pair `p` moved during a round, pair `p`'s
            // columns and assignments are unchanged and it can be skipped in all later rounds.
            // `k_flat` is clamped to `<= 1024`, so `n_pairs = stride / 2 <= 512` (at most 8 u64
            // words; `GFLAT = 256` touches only `[u64; 2]`).
            const MAX_PAIR_WORDS: usize = 8;
            let n_pairs = stride >> 1;
            assert!(n_pairs <= MAX_PAIR_WORDS * 64);
            let active_words = n_pairs.div_ceil(64);
            let mut active = [u64::MAX; MAX_PAIR_WORDS];
            for _round in 0..ROUNDS {
                let mut next_active = [0u64; MAX_PAIR_WORDS];
                let mut any_moved = false;
                for (r, &k) in sel.iter().enumerate() {
                    let ku = k as usize;
                    let cur = w.e[ku].grp as usize;
                    let pair = cur >> 1;
                    // SAFETY: `cur < stride`, so `pair < n_pairs <= MAX_PAIR_WORDS * 64`.
                    if (unsafe { *active.get_unchecked(pair >> 6) } & (1u64 << (pair & 63))) == 0 {
                        continue;
                    }
                    let c_part = word_c_part[r];
                    let cp0 = c_part[0];
                    let cp1 = c_part[1];
                    let cp2 = c_part[2];
                    let o0 = first[r] as usize;
                    let o1 = first[r + 1] as usize;
                    let wobs = &obs[o0..o1];
                    // `other = cur ^ 1` is the partner in `(cur & !1, (cur & !1) + 1)`; tie keeps `cur`.
                    let other = cur ^ 1;
                    // SAFETY: `cur, other < stride <= k_flat`, so `s * stride + {cur, other} < t_cnt.len()`.
                    let lt_cur0 = unsafe { lg(*t_cnt.get_unchecked(cur) - cp0 as u64 + fsize[0]) };
                    let lt_cur1 = unsafe { lg(*t_cnt.get_unchecked(stride + cur) - cp1 as u64 + fsize[1]) };
                    let lt_cur2 = unsafe { lg(*t_cnt.get_unchecked(2 * stride + cur) - cp2 as u64 + fsize[2]) };
                    let mut cost_cur = cp0 * lt_cur0 + cp1 * lt_cur1 + cp2 * lt_cur2;
                    let mut cost_other = unsafe {
                        cp0 * *lt_cnt.get_unchecked(other)
                            + cp1 * *lt_cnt.get_unchecked(stride + other)
                            + cp2 * *lt_cnt.get_unchecked(2 * stride + other)
                    };
                    // SAFETY: `cur < stride <= k_flat`, so `n_col[0..nf]` is inside `n_cnt`.
                    let n_col = unsafe { n_cnt.as_ptr().add(cur * nf) };
                    for o in wobs {
                        // SAFETY: `o.ft < nf`, `other < stride <= k_flat`.
                        unsafe {
                            let ft = o.ft as usize;
                            let ci = o.c as i64;
                            let n_rem = *n_col.add(ft) - o.c;
                            cost_cur -= ci * (lg_plus1(n_rem) as i64);
                            cost_other -= ci * (*ln_cnt.get_unchecked((ft << shift) + other) as i64);
                        }
                    }
                    if cost_other < cost_cur {
                        move_word_swap(wobs, cur, other, &c_part, shift, n_cnt, ln_cnt, t_cnt, lt_cnt);
                        w.e[ku].grp = other as u16;
                        // SAFETY: `pair >> 6 < MAX_PAIR_WORDS`.
                        unsafe {
                            *next_active.get_unchecked_mut(pair >> 6) |= 1u64 << (pair & 63);
                        }
                        any_moved = true;
                    }
                }
                if !any_moved {
                    break;
                }
                active[..active_words].copy_from_slice(&next_active[..active_words]);
            }
        } else {
            for _round in 0..ROUNDS {
                let mut moved = 0usize;
                for (r, &k) in sel.iter().enumerate() {
                    let ku = k as usize;
                    let cur = w.e[ku].grp as usize;
                    let c_part = word_c_part[r];
                    let cp0 = c_part[0];
                    let cp1 = c_part[1];
                    let cp2 = c_part[2];
                    let o0 = first[r] as usize;
                    let o1 = first[r + 1] as usize;
                    let wobs = &obs[o0..o1];
                    // Evaluate column `cur` in its removed state on the fly (every feature `o.ft` in
                    // `wobs` is unique), and leave other columns untouched. Only mutate the tables
                    // when `best != cur`.
                    // SAFETY: `cur < stride <= k_flat`, so `s * stride + cur < t_cnt.len()` for `s in 0..3`.
                    let lt_cur0 = unsafe { lg(*t_cnt.get_unchecked(cur) - cp0 as u64 + fsize[0]) };
                    let lt_cur1 = unsafe { lg(*t_cnt.get_unchecked(stride + cur) - cp1 as u64 + fsize[1]) };
                    let lt_cur2 = unsafe { lg(*t_cnt.get_unchecked(2 * stride + cur) - cp2 as u64 + fsize[2]) };
                    let mut cost_cur = cp0 * lt_cur0 + cp1 * lt_cur1 + cp2 * lt_cur2;

                    // SAFETY: `cur < k_flat`, so `n_col[0..nf]` is inside `n_cnt`.
                    let n_col = unsafe { n_cnt.as_ptr().add(cur * nf) };
                    for o in wobs {
                        // SAFETY: `o.ft < nf`, so `n_col.add(o.ft)` is inside `n_cnt`.
                        unsafe {
                            let n_rem = *n_col.add(o.ft as usize) - o.c;
                            cost_cur -= (o.c as i64) * (lg_plus1(n_rem) as i64);
                        }
                    }
                    let best = {
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        {
                            let (c1_len, sm_len) = word_splits[r];
                            eval_flat_avx2(
                                wobs,
                                c1_len as usize,
                                sm_len as usize,
                                c_part,
                                lt_cnt,
                                ln_cnt,
                                costs,
                                k_flat,
                                k_shift,
                                cur,
                                cost_cur,
                            )
                        }
                        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                        {
                            let _ = word_splits;
                            // SAFETY: `lt_cnt.len() == 3 * k_flat`, `costs.len() == k_flat`, `o.ft < nf`.
                            unsafe {
                                let lt0 = lt_cnt.as_ptr();
                                let lt1 = lt0.add(k_flat);
                                let lt2 = lt1.add(k_flat);
                                let dst = costs.as_mut_ptr();
                                for g in 0..k_flat {
                                    *dst.add(g) = cp0 * *lt0.add(g) + cp1 * *lt1.add(g) + cp2 * *lt2.add(g);
                                }
                                let lnp = ln_cnt.as_ptr();
                                for o in wobs {
                                    let row = lnp.add((o.ft as usize) << k_shift);
                                    let ci = o.c as i64;
                                    for g in 0..k_flat {
                                        *dst.add(g) -= ci * (*row.add(g) as i64);
                                    }
                                }
                            }
                            costs[cur] = cost_cur;
                            let mut best = cur;
                            let mut bestcost = cost_cur;
                            for (g, &cost) in costs.iter().enumerate() {
                                if cost < bestcost {
                                    best = g;
                                    bestcost = cost;
                                }
                            }
                            best
                        }
                    };
                    if best != cur {
                        move_word_swap(wobs, cur, best, &c_part, shift, n_cnt, ln_cnt, t_cnt, lt_cnt);
                        w.e[ku].grp = best as u16;
                        moved += 1;
                    }
                }
                if moved == 0 {
                    break;
                }
            }
        }
    };

    build_c_part(&mut obs, &first, &mut word_c_part, &mut word_splits);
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
        settle(w, &obs, &first, &word_c_part, &word_splits, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt, &mut costs, g * 2, true);
        g *= 2;
    }
    settle(w, &obs, &first, &word_c_part, &word_splits, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt, &mut costs, k_flat, false);

    // Phase 2 collect: reuse static observations from Phase 1 (dropping only `256 + R` and
    // `fa + FB + 256 + R`) and expand recorded `adj` edges into per-group counts per word.
    {
        let mut grp_by_rank = vec![0u16; nsel];
        for (r, &k) in sel.iter().enumerate() {
            grp_by_rank[r] = w.e[k as usize].grp;
        }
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
                dl_grp[pos] = grp_by_rank[pru];
            }
            if kru >= R {
                let pos = dr_cur[pru] as usize;
                dr_cur[pru] = (pos + 1) as u32;
                dr_grp[pos] = grp_by_rank[kru];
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
    settle(w, &obs, &first, &word_c_part, &word_splits, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt, &mut costs, k_flat, false);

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
    // Binary splits only ever use 2 columns (stride = 2, shift = 1), keeping `n_cnt`/`ln_cnt`
    // working set in L1/L2 cache (~24 KB instead of `nf * k_flat * 4`).
    n_cnt[..nf * 2].fill(0);
    ln_cnt[..nf * 2].fill(0);
    let mut left: Vec<u32> = Vec::new();
    let mut right: Vec<u32> = Vec::new();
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
        for (s, &fs) in fsize.iter().enumerate() {
            let base = s * 2;
            let v = lg(fs);
            t_cnt[base] = 0;
            t_cnt[base + 1] = 0;
            lt_cnt[base] = v;
            lt_cnt[base + 1] = v;
        }
        for (i, &r) in byg[rlo..rhi].iter().enumerate() {
            let r = r as usize;
            let sd = (i & 1) as u8;
            side[r] = sd;
            let wobs = &obs[first[r] as usize..first[r + 1] as usize];
            move_word(wobs, sd as usize, true, 1, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt);
        }
        for _round in 0..ROUNDS {
            let mut moved = 0usize;
            for &r in &byg[rlo..rhi] {
                let r = r as usize;
                let cur = side[r] as usize;
                let other = cur ^ 1;
                let c_part = word_c_part[r];
                let cp0 = c_part[0];
                let cp1 = c_part[1];
                let cp2 = c_part[2];
                let wobs = &obs[first[r] as usize..first[r + 1] as usize];
                // SAFETY: `cur, other in {0, 1}` and `2 <= k_flat`, so `s * 2 + {cur, other} < t_cnt.len() == lt_cnt.len()`.
                let mut cost_cur = unsafe {
                    cp0 * lg(*t_cnt.get_unchecked(cur) - cp0 as u64 + fsize[0])
                        + cp1 * lg(*t_cnt.get_unchecked(2 + cur) - cp1 as u64 + fsize[1])
                        + cp2 * lg(*t_cnt.get_unchecked(4 + cur) - cp2 as u64 + fsize[2])
                };
                let mut cost_other = unsafe {
                    cp0 * *lt_cnt.get_unchecked(other)
                        + cp1 * *lt_cnt.get_unchecked(2 + other)
                        + cp2 * *lt_cnt.get_unchecked(4 + other)
                };
                // SAFETY: `cur in {0, 1}` and `2 <= k_flat`, so `n_col[0..nf]` is inside `n_cnt`.
                let n_col = unsafe { n_cnt.as_ptr().add(cur * nf) };
                for o in wobs {
                    let ft = o.ft as usize;
                    let ci = o.c as i64;
                    // SAFETY: `ft < nf`, `other < 2 <= k_flat`, so `(ft << 1) + other < ln_cnt.len()`.
                    unsafe {
                        let n_rem = *n_col.add(ft) - o.c;
                        cost_cur -= ci * (lg_plus1(n_rem) as i64);
                        cost_other -= ci * (*ln_cnt.get_unchecked((ft << 1) + other) as i64);
                    }
                }
                if cost_other < cost_cur {
                    move_word_swap(wobs, cur, other, &c_part, 1, &mut n_cnt, &mut ln_cnt, &mut t_cnt, &mut lt_cnt);
                    side[r] = other as u8;
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
        for &r in &byg[rlo..rhi] {
            let ru = r as usize;
            for o in &obs[first[ru] as usize..first[ru + 1] as usize] {
                let ft = o.ft as usize;
                n_cnt[ft] = 0;
                n_cnt[nf + ft] = 0;
                let base = ft << 1;
                ln_cnt[base] = 0;
                ln_cnt[base + 1] = 0;
            }
            path[ru] = 2 * path[ru] + side[ru] as u16;
        }
        // stable partition byg[rlo..rhi] by side[r] == 0
        left.clear();
        right.clear();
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
    fn reserve_hint(&mut self, cap: usize);
    fn written(&self) -> u64;
    fn push(&mut self, b: u8) -> bool;
}

struct WrtVecSink<'a>(&'a mut Vec<u8>);

impl WrtSink for WrtVecSink<'_> {
    #[inline(always)]
    fn reserve_hint(&mut self, cap: usize) {
        self.0.reserve(cap);
    }
    #[inline(always)]
    fn written(&self) -> u64 {
        self.0.len() as u64
    }
    #[inline(always)]
    fn push(&mut self, b: u8) -> bool {
        self.0.push(b);
        true
    }
}

struct WrtVerifySink<'a> {
    expected: &'a [u8],
    pos: usize,
}

impl WrtSink for WrtVerifySink<'_> {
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
    out.clear();
    let mut sink = WrtVecSink(out);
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

    #[test]
    fn differential_group_words_wide_flat_over_128_pairs() {
        // Exercises `flat = 512` (256 pairs -> 4 u64 mask words, > `[u64; 2]`) and small `flat = 2`.
        let text = crate::wrt::test_data::english(24_000);
        for &(groups, flat) in &[(4, 2), (16, 4), (512, 512)] {
            let build = |inp: &[u8]| -> (Words, Vec<u32>) {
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
                let mut sel: Vec<u32> = (0..w.e.len() as u32)
                    .filter(|&k| w.e[k as usize].cnt >= 6)
                    .collect();
                for &k in &sel {
                    w.e[k as usize].cls = 0;
                }
                sel.sort_unstable_by(|&a, &b| w.e[b as usize].cnt.cmp(&w.e[a as usize].cnt).then(a.cmp(&b)));
                w.rebuild_for_selected(&sel);
                (w, sel)
            };
            let (mut w_opt, sel_opt) = build(&text);
            let (mut w_ref, sel_ref) = build(&text);
            assert_eq!(sel_opt, sel_ref);
            group_words(&text, &mut w_opt, &sel_opt, groups, flat);
            group_words_oracle(&text, &mut w_ref, &sel_ref, groups, flat);
            let grps_opt: Vec<u16> = sel_opt.iter().map(|&k| w_opt.e[k as usize].grp).collect();
            let grps_ref: Vec<u16> = sel_ref.iter().map(|&k| w_ref.e[k as usize].grp).collect();
            assert_eq!(grps_opt, grps_ref, "groups={groups} flat={flat} mismatch");
        }
    }
}
