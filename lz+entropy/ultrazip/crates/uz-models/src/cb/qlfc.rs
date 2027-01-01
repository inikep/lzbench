// Fast QLFC-v2 (MTF + Run-Length + Logistic Mixing + APM/SSE) with 15-bit Binary Range Coder.
// QLFC exponent/mantissa concept inspired by Ilya Grebnov's `libbsc` (independent implementation;
// zero `libbsc` code or tables). `BinEnc`/`BinDec` and `Mix4`/`Apm` follow Matt Mahoney's
// ZPAQ (`libzpaq`, Public Domain) lineage.
// Deterministic integer-only math (identical output on all CPUs/compilers).

use core::marker::PhantomData;
use std::sync::OnceLock;

// 32-bit byte-normalizing binary range coder with 15-bit probability p in [1..32767].
//
// Invariant: `out.as_ptr() <= cur <= end == out.as_ptr() + out.capacity()`, and every byte in
// `out[out.len()..cur]` has been written by `encode`/`flush`. Bytes are emitted straight into the
// spare capacity and `out.len()` is published in `grow`, `flush` and `Drop`.
pub struct BinEnc<'a> {
    lo: u32,
    hi: u32,
    cur: *mut u8,
    end: *mut u8,
    out: &'a mut Vec<u8>,
}

impl<'a> BinEnc<'a> {
    #[inline]
    pub fn new(out: &'a mut Vec<u8>) -> Self {
        if out.capacity() - out.len() < 4096 {
            out.reserve(4096);
        }
        let (cur, end) = Self::spare_range(out);
        Self {
            lo: 0,
            hi: 0xFFFF_FFFF,
            cur,
            end,
            out,
        }
    }

    /// Raw `[len, capacity)` bounds of `out`'s spare capacity.
    ///
    /// Uses `Vec::as_mut_ptr`, which never materializes a reference to the buffer, so the
    /// returned pointers stay valid across later `as_ptr`/`set_len` calls on `out`.
    #[inline(always)]
    fn spare_range(out: &mut Vec<u8>) -> (*mut u8, *mut u8) {
        let base = out.as_mut_ptr();
        // SAFETY: `len <= capacity`, so both offsets stay within (or one past) the allocation.
        unsafe { (base.add(out.len()), base.add(out.capacity())) }
    }

    /// Number of bytes in `out` that are initialized (`out.len()` plus pending output).
    #[inline(always)]
    fn written(&self) -> usize {
        // SAFETY: `cur` and `out.as_ptr()` point into the same allocation with `cur >= base`
        // (struct invariant), so the offset is in bounds and non-negative.
        unsafe { self.cur.offset_from_unsigned(self.out.as_ptr()) }
    }

    /// Publishes all bytes emitted so far as initialized `Vec` elements.
    #[inline(always)]
    fn commit(&mut self) {
        let written = self.written();
        // SAFETY: `written <= capacity` and bytes `[0, written)` are initialized (struct invariant).
        unsafe { self.out.set_len(written) };
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        self.commit();
        let extra = self.out.capacity().max(65536);
        self.out.reserve(extra);
        (self.cur, self.end) = Self::spare_range(self.out);
    }

    #[inline(always)]
    pub fn encode(&mut self, bit: i32, p: u32) {
        let mid = self
            .lo
            .wrapping_add((((self.hi - self.lo) as u64 * p as u64) >> 15) as u32);
        let is_one = bit != 0;
        self.hi = if is_one { mid } else { self.hi };
        self.lo = if is_one { self.lo } else { mid.wrapping_add(1) };
        while ((self.lo ^ self.hi) & 0xFF00_0000) == 0 {
            if self.cur == self.end {
                self.grow();
            }
            // SAFETY: `cur < end` (just checked/grown), so `cur` is in the spare capacity and
            // `cur + 1 <= end` stays within the allocation.
            unsafe {
                *self.cur = (self.lo >> 24) as u8;
                self.cur = self.cur.add(1);
            }
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 0xFF;
        }
    }

    /// [`encode`](Self::encode) without a branch on the number of bytes that leave (0 to 4).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn encode_branchless(&mut self, bit: i32, p: u32) {
        let mid = self.lo.wrapping_add((((self.hi - self.lo) as u64 * p as u64) >> 15) as u32);
        self.hi = std::hint::select_unpredictable(bit != 0, mid, self.hi);
        self.lo = std::hint::select_unpredictable(bit != 0, self.lo, mid.wrapping_add(1));
        if (self.end as usize - self.cur as usize) < 4 {
            self.grow();
        }
        let shift = (self.lo ^ self.hi).leading_zeros() & !7;
        // SAFETY: there are at least four spare bytes. Only the common high bytes are
        // committed. The following bits or flush will overwrite the speculative suffix.
        unsafe {
            self.cur.cast::<u32>().write_unaligned(self.lo.to_be());
            self.cur = self.cur.add((shift / 8) as usize);
        }
        self.lo = ((self.lo as u64) << shift) as u32;
        self.hi = !(((!self.hi as u64) << shift) as u32);
    }

    /// Codes bits in order, each below twice its probability of a 1: the same bytes as
    /// [`encode`](Self::encode) for one after the other.
    ///
    /// The interval is `lo` and `hi - lo` here, both in registers. Bytes leave at few of the bits,
    /// so that is a branch, and the next bit only waits for a product and a choice.
    #[inline(always)]
    pub(crate) fn encode_all(&mut self, bits: &[u16]) {
        const AT_ONCE: usize = 16;
        let (mut lo, mut wide) = (self.lo, self.hi - self.lo);
        for bits in bits.chunks(AT_ONCE) {
            if (self.end as usize - self.cur as usize) < 4 * AT_ONCE {
                self.grow();
            }
            let mut cur = self.cur;
            for &entry in bits {
                // With `m = (wide * p) >> 15`, a 1 leaves `m`, and a 0 `wide - (m + 1)`, which is
                // `(wide * (2^15 - p) - 1) >> 15`: one product in both cases.
                let p = u64::from(entry >> 1);
                let zero = u32::from(entry & 1 ^ 1);
                let share = std::hint::select_unpredictable(zero != 0, (1 << 15) - p, p);
                let next = ((u64::from(wide) * share).wrapping_sub(u64::from(zero)) >> 15) as u32;
                lo += wide.wrapping_sub(next) & zero.wrapping_neg();
                wide = next;
                while (lo ^ (lo + wide)) >> 24 == 0 {
                    // SAFETY: a bit ends at most four bytes, and there is room for as many for each.
                    unsafe {
                        *cur = (lo >> 24) as u8;
                        cur = cur.add(1);
                    }
                    lo <<= 8;
                    wide = wide << 8 | 0xFF;
                }
            }
            self.cur = cur;
        }
        self.lo = lo;
        self.hi = lo + wide;
    }

    pub fn flush(&mut self) {
        if (self.end as usize - self.cur as usize) < 4 {
            self.grow();
        }
        for _ in 0..4 {
            // SAFETY: at least 4 spare bytes remained (`grow` adds >= 64 KiB), so each write and
            // increment stays within `[cur, end]`.
            unsafe {
                *self.cur = (self.lo >> 24) as u8;
                self.cur = self.cur.add(1);
            }
            self.lo <<= 8;
        }
        self.commit();
    }
}

impl Drop for BinEnc<'_> {
    fn drop(&mut self) {
        if self.written() > self.out.len() {
            self.commit();
        }
    }
}

pub struct BinDec<'a> {
    lo: u32,
    hi: u32,
    x: u32,
    cur: *const u8,
    end: *const u8,
    _inp: PhantomData<&'a [u8]>,
}

impl<'a> BinDec<'a> {
    #[inline]
    pub fn new(inp: &'a [u8]) -> Self {
        let cur = inp.as_ptr();
        // SAFETY: `inp.len()` is the exact length of `inp`.
        let end = unsafe { cur.add(inp.len()) };
        let mut d = Self {
            lo: 0,
            hi: 0xFFFF_FFFF,
            x: 0,
            cur,
            end,
            _inp: PhantomData,
        };
        for _ in 0..4 {
            d.x = (d.x << 8) | d.next_byte();
        }
        d
    }

    /// Next input byte, or 0 past the end (truncated streams decode as zero padding).
    #[inline(always)]
    fn next_byte(&mut self) -> u32 {
        if self.cur < self.end {
            // SAFETY: `cur < end` within `inp` (struct invariant).
            let v = unsafe { *self.cur };
            // SAFETY: `cur < end`, so `cur + 1 <= end` stays within `inp`.
            self.cur = unsafe { self.cur.add(1) };
            v as u32
        } else {
            0
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn decode_tail(&mut self, p: u32) -> i32 {
        self.decode(p)
    }

    /// [`decode`](Self::decode) without a branch on the number of bytes that enter: `x` is always the
    /// last four bytes read.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn decode_branchless(&mut self, p: u32) -> i32 {
        if (self.end as usize - self.cur as usize) < 4 {
            // Includes short or zero-padded streams and the end of valid streams.
            return self.decode_tail(p);
        }
        let mid = self.lo.wrapping_add((((self.hi - self.lo) as u64 * p as u64) >> 15) as u32);
        let is_one = self.x <= mid;
        self.hi = std::hint::select_unpredictable(is_one, mid, self.hi);
        self.lo = std::hint::select_unpredictable(is_one, self.lo, mid.wrapping_add(1));
        let shift = (self.lo ^ self.hi).leading_zeros() & !7;
        self.lo = ((self.lo as u64) << shift) as u32;
        self.hi = !(((!self.hi as u64) << shift) as u32);
        // SAFETY: `end - cur >= 4` and `shift / 8 <= 4`, and `new()` already consumed 4 bytes
        // when `inp.len() >= 4`, so `[cur - 4, cur)` stays inside `inp`.
        unsafe {
            self.cur = self.cur.add((shift / 8) as usize);
            self.x = u32::from_be(self.cur.sub(4).cast::<u32>().read_unaligned());
        }
        i32::from(is_one)
    }

    #[inline(always)]
    pub fn decode(&mut self, p: u32) -> i32 {
        let mid = self
            .lo
            .wrapping_add((((self.hi - self.lo) as u64 * p as u64) >> 15) as u32);
        let is_one = self.x <= mid;
        self.hi = if is_one { mid } else { self.hi };
        self.lo = if is_one { self.lo } else { mid.wrapping_add(1) };
        while ((self.lo ^ self.hi) & 0xFF00_0000) == 0 {
            self.lo <<= 8;
            self.hi = (self.hi << 8) | 0xFF;
            self.x = (self.x << 8) | self.next_byte();
        }
        i32::from(is_one)
    }
}

// ---- Deterministic Stretch / Squash tables (12-bit p <-> logit in [-2048..2047]) ----
#[repr(C)]
pub struct LogitTables {
    pub stretch_tab: [i16; 4096],
    pub squash_tab: [u16; 4096],
}

pub fn logit_tables() -> &'static LogitTables {
    static TAB: OnceLock<LogitTables> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut stretch_tab = [0i16; 4096];
        let mut squash_tab = [0u16; 4096];
        for (i, slot) in stretch_tab.iter_mut().enumerate() {
            let p = (i as f64 + 0.5) / 4096.0;
            let s = (p / (1.0 - p)).ln() * 256.0;
            let v = (s.round() as i32).clamp(-2047, 2047);
            *slot = v as i16;
        }
        for (i, slot) in squash_tab.iter_mut().enumerate() {
            let x = (i as i32 - 2048) as f64 / 256.0;
            let p = 1.0 / (1.0 + (-x).exp());
            let v = ((p * 32768.0).round() as i32).clamp(1, 32767);
            *slot = v as u16;
        }
        LogitTables {
            stretch_tab,
            squash_tab,
        }
    })
}

impl LogitTables {
    #[inline(always)]
    pub fn stretch15(&self, p15: u32) -> i32 {
        debug_assert!(p15 <= 32767, "p15 out of range: {p15}");
        self.stretch_tab[((p15 >> 3) as usize) & 4095] as i32
    }

    #[inline(always)]
    pub fn squash15(&self, d: i32) -> u32 {
        self.squash_tab[(d.clamp(-2047, 2047) + 2048) as usize] as u32
    }
}

#[inline(always)]
pub fn stretch15(p15: u32) -> i32 {
    logit_tables().stretch15(p15)
}

#[inline(always)]
pub fn squash15(d: i32) -> u32 {
    logit_tables().squash15(d)
}

/// Moves the probability `p` of a 1 towards `bit` by `2^-rate` of the gap, for `rate >= 1`.
///
/// It stays in `1..=32767`: the step towards `32768` is less than the gap, so only 0 needs a check.
#[inline(always)]
pub(super) fn adapt15(p: u16, bit: i32, rate: i32) -> u16 {
    debug_assert!((1..=31).contains(&rate));
    let np = p as i32 + (((bit << 15) - p as i32) >> rate);
    (np + i32::from(np == 0)) as u16
}

// Fast 15-bit adaptive probability model (branchless update).
// `repr(transparent)` guarantees identical layout to `u16` for SIMD pointer casts in `fast_avx2`.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Prob15 {
    pub p: u16,
}

impl Default for Prob15 {
    #[inline(always)]
    fn default() -> Self {
        Self { p: 16384 }
    }
}

impl Prob15 {
    #[inline(always)]
    pub fn get(self) -> u32 {
        self.p as u32
    }

    /// Moves the probability toward `bit` with `rate >= 1`.
    #[inline(always)]
    pub fn upd(&mut self, bit: i32, rate: i32) {
        self.p = adapt15(self.p, bit, rate);
    }
}

// 4-input adaptive logistic mixer (int32 weights, Q10 fixed point).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Mix4 {
    pub w: [i32; 4],
}

impl Default for Mix4 {
    #[inline(always)]
    fn default() -> Self {
        Self {
            w: [256, 256, 256, 256],
        }
    }
}

impl Mix4 {
    #[inline(always)]
    pub fn mix(&self, x0: i32, x1: i32, x2: i32, x3: i32) -> i32 {
        // 32-bit scalar tree dot product: 6-cycle latency on the serial decode critical path
        // (avoids GP->XMM->GP crossing + 10-cycle pmulld latency), bit-exact with i64 weights.
        let p01 = self.w[0].wrapping_mul(x0).wrapping_add(self.w[1].wrapping_mul(x1));
        let p23 = self.w[2].wrapping_mul(x2).wrapping_add(self.w[3].wrapping_mul(x3));
        (p01.wrapping_add(p23) >> 10).clamp(-2047, 2047)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path scalar inputs stay in registers; matches Mix4::upd"
    )]
    pub(crate) fn upd_sse41(&mut self, x0: i32, x1: i32, x2: i32, x3: i32, bit: i32, p15: u32, lr: i32) {
        use core::arch::x86_64::*;
        let err = (bit << 15) - p15 as i32;
        let half = 1i32 << (lr - 1);
        // SAFETY: `Mix4` is `#[repr(C, align(16))]` with 4 `i32`s and SSE4.1 is enabled.
        unsafe {
            let vw = _mm_load_si128(self.w.as_ptr() as *const __m128i);
            let vx = _mm_setr_epi32(x0, x1, x2, x3);
            let prod = _mm_add_epi32(
                _mm_mullo_epi32(_mm_set1_epi32(err), vx),
                _mm_set1_epi32(half),
            );
            let delta = if lr == 19 {
                _mm_srai_epi32(prod, 19)
            } else {
                _mm_sra_epi32(prod, _mm_cvtsi32_si128(lr))
            };
            _mm_store_si128(self.w.as_mut_ptr() as *mut __m128i, _mm_add_epi32(vw, delta));
        }
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "hot-path scalar inputs stay in registers; signature shared with bwt_cm and tests"
    )]
    pub fn upd<const AVX2: bool>(&mut self, x0: i32, x1: i32, x2: i32, x3: i32, bit: i32, p15: u32, lr: i32) {
        #[cfg(target_arch = "x86_64")]
        if AVX2 || cfg!(target_feature = "sse4.1") {
            // SAFETY: the caller checked the CPU for `AVX2`, or the build requires SSE4.1.
            return unsafe { self.upd_sse41(x0, x1, x2, x3, bit, p15, lr) };
        }
        let err = (bit << 15) - p15 as i32;
        let half = 1i64 << (lr - 1);
        self.w[0] = self.w[0].wrapping_add(((err as i64 * x0 as i64 + half) >> lr) as i32);
        self.w[1] = self.w[1].wrapping_add(((err as i64 * x1 as i64 + half) >> lr) as i32);
        self.w[2] = self.w[2].wrapping_add(((err as i64 * x2 as i64 + half) >> lr) as i32);
        self.w[3] = self.w[3].wrapping_add(((err as i64 * x3 as i64 + half) >> lr) as i32);
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(16))]
struct MtfShufTable([[u8; 16]; 16]);

#[cfg(target_arch = "x86_64")]
const MTF_SHUF16: MtfShufTable = {
    let mut t = [[0u8; 16]; 16];
    let mut r = 0usize;
    while r < 16 {
        t[r][0] = r as u8;
        let mut k = 1usize;
        while k <= r {
            t[r][k] = (k - 1) as u8;
            k += 1;
        }
        while k < 16 {
            t[r][k] = k as u8;
            k += 1;
        }
        r += 1;
    }
    MtfShufTable(t)
};

/// [`mtf_move_to_front`] with one shuffle for the ranks below 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
#[inline]
fn mtf_move_to_front_ssse3(mtf: &mut [u8; 256], r: usize, target: u8) {
    if r < 16 {
        use core::arch::x86_64::*;
        // SAFETY: `mtf` has 256 bytes (>= 16), `r < 16`, and `MTF_SHUF16` is 16-byte aligned.
        unsafe {
            let v = _mm_loadu_si128(mtf.as_ptr() as *const __m128i);
            let mask = _mm_load_si128(MTF_SHUF16.0.get_unchecked(r).as_ptr() as *const __m128i);
            _mm_storeu_si128(mtf.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(v, mask));
        }
        return;
    }
    mtf.copy_within(0..r, 1);
    mtf[0] = target;
}

// Move `mtf[r]` (which equals `target`) to front `mtf[0]`, shifting `mtf[0..r]` right by 1.
#[inline(always)]
pub(crate) fn mtf_move_to_front<const AVX2: bool>(mtf: &mut [u8; 256], r: usize, target: u8) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 || cfg!(target_feature = "ssse3") {
        // SAFETY: the caller checked the CPU for `AVX2`, or the build requires SSSE3.
        return unsafe { mtf_move_to_front_ssse3(mtf, r, target) };
    }
    mtf.copy_within(0..r, 1);
    mtf[0] = target;
}

/// [`mtf_move_to_front`] without a call for the ranks from 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn mtf_move_to_front_avx2(mtf: &mut [u8; 256], r: usize, target: u8) {
    use core::arch::x86_64::*;
    if r < 16 {
        return mtf_move_to_front_ssse3(mtf, r, target);
    }
    assert!(r < 256);
    let p = mtf.as_mut_ptr();
    // SAFETY: every read is inside `mtf[..r]` and every write inside `mtf[..=r]`. Each step writes
    // above what the next ones read, except the first bytes, read before the loop.
    unsafe {
        if r <= 32 {
            let first = _mm_loadu_si128(p as *const __m128i);
            let last = _mm_loadu_si128(p.add(r - 16) as *const __m128i);
            _mm_storeu_si128(p.add(1) as *mut __m128i, first);
            _mm_storeu_si128(p.add(r - 15) as *mut __m128i, last);
        } else {
            let first = _mm256_loadu_si256(p as *const __m256i);
            let mut k = r;
            while k > 32 {
                k -= 32;
                let v = _mm256_loadu_si256(p.add(k) as *const __m256i);
                _mm256_storeu_si256(p.add(k + 1) as *mut __m256i, v);
            }
            _mm256_storeu_si256(p.add(1) as *mut __m256i, first);
        }
    }
    mtf[0] = target;
}

/// AVX2 rank lookup for runtime-dispatched x86-64 kernels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn mtf_find_avx2(mtf: &[u8; 256], target: u8) -> usize {
    use core::arch::x86_64::*;
    // SAFETY: `mtf` has 256 bytes; AVX2 is enabled by `target_feature`.
    unsafe {
        let tv = _mm256_set1_epi8(target as i8);
        let v0 = _mm256_loadu_si256(mtf.as_ptr() as *const __m256i);
        let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, tv)) as u32;
        if m0 != 0 {
            return m0.trailing_zeros() as usize;
        }
        let mut off = 32usize;
        while off < 256 {
            let v = _mm256_loadu_si256(mtf.as_ptr().add(off) as *const __m256i);
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, tv)) as u32;
            if m != 0 {
                return off + m.trailing_zeros() as usize;
            }
            off += 32;
        }
        255
    }
}

// Find rank `r in 1..=255` of `target` in `mtf` (precondition: `mtf[0] != target` and `mtf` is a permutation).
#[inline(always)]
pub(crate) fn mtf_find<const AVX2: bool>(mtf: &[u8; 256], target: u8) -> usize {
    #[cfg(target_arch = "x86_64")]
    if AVX2 || cfg!(target_feature = "avx2") {
        // SAFETY: the caller checked the CPU for `AVX2`, or the build requires it.
        return unsafe { mtf_find_avx2(mtf, target) };
    }
    let mut r = 1usize;
    // SAFETY: `mtf` is a permutation of `0..=255` and `target != mtf[0]`.
    unsafe {
        while *mtf.get_unchecked(r) != target {
            r += 1;
        }
    }
    r
}

/// AVX2 run-length scanner for runtime-dispatched x86-64 kernels.
///
/// # Safety
///
/// `lp[0..n]` must be readable and `i <= n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) unsafe fn scan_run_avx2(lp: *const u8, i: usize, n: usize, c1: u8) -> u32 {
    // SAFETY: per the contract, `lp[0..n]` is readable; every dereference is guarded by
    // `p < end` (or the AVX2 loop's `end - p >= 32`), so reads never pass `lp + n`.
    unsafe {
        let start = lp.add(i);
        let end = lp.add(n);
        if start >= end || *start != c1 {
            return 0;
        }
        let mut p = start.add(1);
        if p < end && *p == c1 {
            p = p.add(1);
            if p < end && *p == c1 {
                p = p.add(1);
                use core::arch::x86_64::*;
                let vc = _mm256_set1_epi8(c1 as i8);
                while (end as usize - p as usize) >= 32 {
                    let v = _mm256_loadu_si256(p as *const __m256i);
                    let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vc)) as u32;
                    if eq != 0xFFFF_FFFF {
                        return ((p as usize - start as usize)
                            + (!eq).trailing_zeros() as usize) as u32;
                    }
                    p = p.add(32);
                }
                while p < end && *p == c1 {
                    p = p.add(1);
                }
            }
        }
        (p as usize - start as usize) as u32
    }
}

/// Scan run length of byte `c1` starting at `lp.add(i)` up to `lp.add(n)`.
///
/// # Safety
///
/// `lp[0..n]` must be readable (e.g. `lp = slice.as_ptr()` with `n <= slice.len()`) and `i <= n`.
/// With `AVX2`, the CPU must have it.
#[inline(always)]
pub(crate) unsafe fn scan_run<const AVX2: bool>(lp: *const u8, i: usize, n: usize, c1: u8) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if AVX2 || cfg!(target_feature = "avx2") {
        // SAFETY: per the contract; the caller checked the CPU for `AVX2`, or the build requires it.
        return unsafe { scan_run_avx2(lp, i, n, c1) };
    }
    // SAFETY: per the contract, `lp[0..n]` is readable; every dereference is guarded by `p < end`.
    unsafe {
        let start = lp.add(i);
        let end = lp.add(n);
        if start >= end || *start != c1 {
            return 0;
        }
        let mut p = start.add(1);
        while p < end && *p == c1 {
            p = p.add(1);
        }
        (p as usize - start as usize) as u32
    }
}

// 2-input adaptive logistic mixer.
#[derive(Clone, Copy)]
pub struct Mix2 {
    pub w0: i32,
    pub w1: i32,
}

impl Default for Mix2 {
    #[inline(always)]
    fn default() -> Self {
        Self { w0: 512, w1: 512 }
    }
}

impl Mix2 {
    #[inline(always)]
    pub fn mix(&self, x0: i32, x1: i32) -> i32 {
        let d = ((self.w0 as i64 * x0 as i64 + self.w1 as i64 * x1 as i64) >> 10) as i32;
        d.clamp(-2047, 2047)
    }

    #[inline(always)]
    pub fn upd(&mut self, x0: i32, x1: i32, bit: i32, p15: u32, lr: i32) {
        let err = (if bit != 0 { 32768i32 } else { 0i32 }) - p15 as i32;
        let half = 1i64 << (lr - 1);
        self.w0 = self.w0.wrapping_add(((err as i64 * x0 as i64 + half) >> lr) as i32);
        self.w1 = self.w1.wrapping_add(((err as i64 * x1 as i64 + half) >> lr) as i32);
    }
}

// Fast 33-bin Secondary Symbol Estimator (APM) over logit [-2048..2047].
//
// `NCTX` must be a power of two: contexts are masked with `NCTX - 1`, which keeps every access in
// bounds (and lets the compiler drop bounds checks) without changing results for valid contexts.
pub struct Apm<const NCTX: usize> {
    pub(super) t: Box<[[u16; 33]; NCTX]>,
    // Invariant: `last_ctx < NCTX` and `last_bin <= 32` (only ever set by `p`).
    last_ctx: usize,
    last_bin: usize,
}

impl<const NCTX: usize> Default for Apm<NCTX> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const NCTX: usize> Apm<NCTX> {
    pub fn new() -> Self {
        const { assert!(NCTX.is_power_of_two(), "Apm NCTX must be a power of two") };
        let row: [u16; 33] = core::array::from_fn(|b| squash15((b as i32 - 16) * 128) as u16);
        Self {
            t: Box::new([row; NCTX]),
            last_ctx: 0,
            last_bin: 0,
        }
    }

    #[inline(always)]
    pub fn p(&mut self, ctx: usize, logit: i32) -> u32 {
        // Callers already pass `ctx < NCTX`; the mask is a no-op for them and enforces the invariant.
        let ctx = ctx & (NCTX - 1);
        let pos = (logit + 2048).clamp(0, 4095) as usize;
        let bin = pos >> 7;
        let frac = (pos & 127) as u32;
        self.last_ctx = ctx;
        self.last_bin = bin + ((frac >> 6) as usize);
        let row = &self.t[ctx];
        let (p0, p1) = (row[bin] as u32, row[bin + 1] as u32);
        let res = (p0 * (128 - frac) + p1 * frac) >> 7;
        res.clamp(1, 32767)
    }

    /// Moves the probability toward `bit` with `rate >= 1`.
    #[inline(always)]
    pub fn upd(&mut self, bit: i32, rate: i32) {
        // SAFETY: struct invariant: `p` stores `last_ctx = ctx & (NCTX - 1) < NCTX` and
        // `last_bin <= 31 + 1 = 32 < 33`; both start at 0.
        let v = unsafe {
            self.t
                .get_unchecked_mut(self.last_ctx)
                .get_unchecked_mut(self.last_bin)
        };
        *v = adapt15(*v, bit, rate);
    }
}

#[inline(always)]
pub fn quant_run(run: u32) -> usize {
    usize::from(run > 0) + usize::from(run > 1) + usize::from(run > 4)
}

#[inline(always)]
pub fn quant_rank(r: usize) -> usize {
    (32 - ((r.saturating_sub(1)) as u32).leading_zeros() as usize).min(7)
}

#[inline(always)]
pub fn ilog2(v: u32) -> usize {
    (31 - v.leading_zeros()) as usize
}

// Index bounds relied on by the unchecked accesses in `qlfc_encode`/`qlfc_decode`
// ("QlfcModel bounds" in SAFETY comments):
//  - `c`, `m1`, `m2` are MTF bytes (< 256), so `(c << 8) | m` < 65536 = len of the `*_pair` tables;
//  - `prev_run_q = quant_run(..) <= 3`, `prev_rank_q = quant_rank(..) <= 7`;
//  - history contexts are masked: `rep_hist & 15`, `r1_hist & 15`, `(.. & 3)`, `(.. & 7)`;
//  - run exponent `e <= 30` (`< 31` rows/cols of `rexp_loc`/`rmant`), `kk = e.min(7) < 8`;
//  - rank exponent `e <= 7`, `k in 1..7`; mantissa tree `ctx < 2^e` fits each `rm_e*` table.
struct QlfcModel {
    // 1. Repeat decision
    rep_sym_fast: [Prob15; 256],
    rep_sym_slow: [[Prob15; 4]; 256],
    rep_loc: [[[Prob15; 16]; 4]; 8],
    rep_pair: Box<[Prob15]>, // 256 * 256
    rep_mix: [Mix4; 16],
    rep_apm: Apm<32>,

    // 2. Run exponent unary bits
    rexp_loc: [[Prob15; 31]; 4],
    rexp_sym: [[Prob15; 8]; 256],
    rexp_mix: [Mix2; 16],
    rmant: [[Prob15; 31]; 31],

    // 3. Rank exponent unary bits
    rank_loc: [[[Prob15; 7]; 4]; 8],
    rank_sym_fast: [[Prob15; 7]; 256],
    rank_sym_slow: [[Prob15; 7]; 256],
    rank1_pair: Box<[Prob15]>, // 256 * 256
    rank1_hist: [[Prob15; 4]; 16],
    rank1_mix: [Mix4; 16],
    rank1_apm: Apm<32>,
    rankk_mix: [Mix2; 28],

    // 4. Rank mantissa trees
    rm_e1_loc: [[Prob15; 4]; 8],
    rm_e1_pair: Box<[Prob15]>, // 256 * 256
    rm_e1_mix: [Mix2; 8],
    rm_e2: [[Prob15; 4]; 8],
    rm_e2_sym: [[Prob15; 4]; 256],
    rm_e3: [[Prob15; 8]; 4],
    rm_e4: [[Prob15; 16]; 4],
    rm_e5: [Prob15; 32],
    rm_e6: [Prob15; 64],
    rm_e7: [Prob15; 128],

    mtf: [u8; 256],
}

impl QlfcModel {
    fn new() -> Box<Self> {
        let mtf: [u8; 256] = core::array::from_fn(|i| i as u8);
        Box::new(Self {
            rep_sym_fast: [Prob15::default(); 256],
            rep_sym_slow: [[Prob15::default(); 4]; 256],
            rep_loc: [[[Prob15::default(); 16]; 4]; 8],
            rep_pair: vec![Prob15::default(); 65536].into_boxed_slice(),
            rep_mix: [Mix4::default(); 16],
            rep_apm: Apm::new(),
            rexp_loc: [[Prob15::default(); 31]; 4],
            rexp_sym: [[Prob15::default(); 8]; 256],
            rexp_mix: [Mix2::default(); 16],
            rmant: [[Prob15::default(); 31]; 31],
            rank_loc: [[[Prob15::default(); 7]; 4]; 8],
            rank_sym_fast: [[Prob15::default(); 7]; 256],
            rank_sym_slow: [[Prob15::default(); 7]; 256],
            rank1_pair: vec![Prob15::default(); 65536].into_boxed_slice(),
            rank1_hist: [[Prob15::default(); 4]; 16],
            rank1_mix: [Mix4::default(); 16],
            rank1_apm: Apm::new(),
            rankk_mix: [Mix2::default(); 28],
            rm_e1_loc: [[Prob15::default(); 4]; 8],
            rm_e1_pair: vec![Prob15::default(); 65536].into_boxed_slice(),
            rm_e1_mix: [Mix2::default(); 8],
            rm_e2: [[Prob15::default(); 4]; 8],
            rm_e2_sym: [[Prob15::default(); 4]; 256],
            rm_e3: [[Prob15::default(); 8]; 4],
            rm_e4: [[Prob15::default(); 16]; 4],
            rm_e5: [Prob15::default(); 32],
            rm_e6: [Prob15::default(); 64],
            rm_e7: [Prob15::default(); 128],
            mtf,
        })
    }
}

pub fn qlfc_encode(l: &[u8], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if super::bwt_cm::has_ultra_avx2() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        fn avx2(l: &[u8], out: &mut Vec<u8>) {
            encode::<true>(l, out);
        }
        // SAFETY: the CPU has the features.
        return unsafe { avx2(l, out) };
    }
    encode::<false>(l, out);
}

/// `AVX2` writes the same bytes: the CPU must have what [`has_ultra_avx2`](super::bwt_cm::has_ultra_avx2) checks.
#[inline(always)]
fn encode<const AVX2: bool>(l: &[u8], out: &mut Vec<u8>) {
    let n = l.len();
    if n == 0 {
        return;
    }
    let lt = logit_tables();
    let mut m = QlfcModel::new();
    let mut enc = BinEnc::new(out);

    {
        let c0 = l[0];
        for b in (0..8).rev() {
            enc.encode(((c0 >> b) & 1) as i32, 16384);
        }
        if c0 > 0 {
            m.mtf.copy_within(0..c0 as usize, 1);
            m.mtf[0] = c0;
        }
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;
    let mut r1_hist = 0u32;
    let lp = l.as_ptr();

    while i < n {
        let c = m.mtf[0] as usize;
        let m1 = m.mtf[1] as usize;
        // SAFETY: `lp = l.as_ptr()` with `l.len() == n`, and `i < n` bounds the scan end `<= n`.
        let run = unsafe { scan_run::<AVX2>(lp, i, n.min(i.saturating_add(0x7FFF_FFFF)), c as u8) };

        // 1. Code is_repeat = (run > 0)
        let is_rep = i32::from(run > 0);
        // SAFETY: every index obeys the QlfcModel bounds documented above `QlfcModel`.
        unsafe {
            let pair_idx = (c << 8) | m1;
            let rh = (rep_hist & 15) as usize;
            let x0 = lt.stretch15(m.rep_sym_fast.get_unchecked(c).get());
            let x1 = lt.stretch15(m.rep_sym_slow.get_unchecked(c).get_unchecked(prev_run_q).get());
            let x2 = lt.stretch15(
                m.rep_loc
                    .get_unchecked(prev_rank_q)
                    .get_unchecked(prev_run_q)
                    .get_unchecked(rh)
                    .get(),
            );
            let x3 = lt.stretch15(m.rep_pair.get_unchecked(pair_idx).get());
            let mctx = (prev_run_q << 2) | prev_rank_q.min(3);
            let mx = m.rep_mix.get_unchecked_mut(mctx);
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.rep_apm.p((prev_run_q << 3) | (rep_hist & 7) as usize, logit);
            let pfinal = (pmix + papm * 3) >> 2;
            enc.encode(is_rep, pfinal);
            mx.upd::<AVX2>(x0, x1, x2, x3, is_rep, pmix, 19);
            m.rep_apm.upd(is_rep, 5);
            m.rep_sym_fast.get_unchecked_mut(c).upd(is_rep, 3);
            m.rep_sym_slow.get_unchecked_mut(c).get_unchecked_mut(prev_run_q).upd(is_rep, 5);
            m.rep_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(rh)
                .upd(is_rep, 4);
            m.rep_pair.get_unchecked_mut(pair_idx).upd(is_rep, 4);
        }
        rep_hist = (rep_hist << 1) | (is_rep as u32);

        if is_rep != 0 {
            let e = ilog2(run).min(30);
            // SAFETY: QlfcModel bounds: `e <= 30`, `k < e`, `kk < 8`, `b < e`, `mctx <= 15`.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c);
                let prq_gt1 = usize::from(prev_run_q > 1);
                for k in 0..e {
                    let kk = k.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(k).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let pe = lt.squash15(mx.mix(x0, x1));
                    enc.encode(1, pe);
                    mx.upd(x0, x1, 1, pe, 19);
                    rexp_row.get_unchecked_mut(k).upd(1, 4);
                    rsym_row.get_unchecked_mut(kk).upd(1, 5);
                }
                if e < 30 {
                    let kk = e.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(e).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let pe = lt.squash15(mx.mix(x0, x1));
                    enc.encode(0, pe);
                    mx.upd(x0, x1, 0, pe, 19);
                    rexp_row.get_unchecked_mut(e).upd(0, 4);
                    rsym_row.get_unchecked_mut(kk).upd(0, 5);
                }
                let rm_row = m.rmant.get_unchecked_mut(e);
                for b in (0..e).rev() {
                    let bit = ((run >> b) & 1) as i32;
                    let pm = rm_row.get_unchecked_mut(b);
                    enc.encode(bit, pm.get());
                    pm.upd(bit, 5);
                }
            }
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        // 2. Find MTF rank r in [1..255] of L[i]
        let target = l[i];
        i += 1;
        let r = mtf_find::<AVX2>(&m.mtf, target);
        let m2 = m.mtf[2] as usize;
        mtf_move_to_front::<AVX2>(&mut m.mtf, r, target);

        // 3. Code rank r via exponent e = ilog2(r) in [0..7] + e mantissa bits
        let e = ilog2(r as u32);
        // SAFETY: every index obeys the QlfcModel bounds documented above `QlfcModel`.
        unsafe {
            let bit = i32::from(e > 0);
            let pair_idx = (c << 8) | m1;
            let rh1 = (r1_hist & 15) as usize;
            let x0 = lt.stretch15(
                m.rank_loc
                    .get_unchecked(prev_rank_q)
                    .get_unchecked(prev_run_q)
                    .get_unchecked(0)
                    .get(),
            );
            let x1 = lt.stretch15(m.rank_sym_fast.get_unchecked(c).get_unchecked(0).get());
            let x2 = lt.stretch15(m.rank1_pair.get_unchecked(pair_idx).get());
            let x3 = lt.stretch15(m.rank1_hist.get_unchecked(rh1).get_unchecked(prev_run_q).get());
            let mctx = (prev_run_q << 2) | (r1_hist & 3) as usize;
            let mx = m.rank1_mix.get_unchecked_mut(mctx);
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.rank1_apm.p((prev_run_q << 3) | (r1_hist & 7) as usize, logit);
            let pfinal = (pmix + papm * 3) >> 2;
            enc.encode(bit, pfinal);
            mx.upd::<AVX2>(x0, x1, x2, x3, bit, pmix, 19);
            m.rank1_apm.upd(bit, 5);
            m.rank_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(0)
                .upd(bit, 4);
            m.rank_sym_fast.get_unchecked_mut(c).get_unchecked_mut(0).upd(bit, 3);
            m.rank1_pair.get_unchecked_mut(pair_idx).upd(bit, 4);
            m.rank1_hist.get_unchecked_mut(rh1).get_unchecked_mut(prev_run_q).upd(bit, 4);
            r1_hist = (r1_hist << 1) | u32::from(bit == 0);
        }

        if e > 0 {
            // SAFETY: QlfcModel bounds: `1 <= e <= 7` (`r <= 255`), `k < 7`, `mctx <= 27`,
            // `prev_rank_q >> 1 <= 3`, and mantissa `ctx < 2^e` fits `rm_e{2..7}`.
            unsafe {
                let rloc_row = m
                    .rank_loc
                    .get_unchecked_mut(prev_rank_q)
                    .get_unchecked_mut(prev_run_q);
                let rsym_row = m.rank_sym_slow.get_unchecked_mut(c);
                for k in 1..7 {
                    let bit = i32::from(e > k);
                    let x0 = lt.stretch15(rloc_row.get_unchecked(k).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(k).get());
                    let mctx = (k << 2) | prev_run_q;
                    let mx = m.rankk_mix.get_unchecked_mut(mctx);
                    let pr = lt.squash15(mx.mix(x0, x1));
                    enc.encode(bit, pr);
                    mx.upd(x0, x1, bit, pr, 19);
                    rloc_row.get_unchecked_mut(k).upd(bit, 4);
                    rsym_row.get_unchecked_mut(k).upd(bit, 5);
                    if bit == 0 {
                        break;
                    }
                }

                if e == 1 {
                    let bit = (r & 1) as i32;
                    let pair_idx = (c << 8) | m2;
                    let p_loc = m.rm_e1_loc.get_unchecked_mut(prev_rank_q).get_unchecked_mut(prev_run_q);
                    let p_pair = m.rm_e1_pair.get_unchecked_mut(pair_idx);
                    let x0 = lt.stretch15(p_loc.get());
                    let x1 = lt.stretch15(p_pair.get());
                    let mx = m.rm_e1_mix.get_unchecked_mut(prev_rank_q);
                    let pr = lt.squash15(mx.mix(x0, x1));
                    enc.encode(bit, pr);
                    mx.upd(x0, x1, bit, pr, 19);
                    p_loc.upd(bit, 4);
                    p_pair.upd(bit, 4);
                } else if e == 2 {
                    let mut ctx = 1usize;
                    let r_loc = m.rm_e2.get_unchecked_mut(prev_rank_q);
                    let r_sym = m.rm_e2_sym.get_unchecked_mut(c);
                    for b in (0..2).rev() {
                        let bit = ((r >> b) & 1) as i32;
                        let p0 = r_loc.get_unchecked_mut(ctx);
                        let p1 = r_sym.get_unchecked_mut(ctx);
                        let pr = lt.squash15((lt.stretch15(p0.get()) + lt.stretch15(p1.get())) >> 1);
                        enc.encode(bit, pr);
                        p0.upd(bit, 4);
                        p1.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                    }
                } else if e == 3 {
                    let mut ctx = 1usize;
                    let tab = m.rm_e3.get_unchecked_mut(prev_rank_q >> 1);
                    for b in (0..3).rev() {
                        let bit = ((r >> b) & 1) as i32;
                        let pm = tab.get_unchecked_mut(ctx);
                        enc.encode(bit, pm.get());
                        pm.upd(bit, 4);
                        ctx = (ctx << 1) | bit as usize;
                    }
                } else if e == 4 {
                    let mut ctx = 1usize;
                    let tab = m.rm_e4.get_unchecked_mut(prev_rank_q >> 1);
                    for b in (0..4).rev() {
                        let bit = ((r >> b) & 1) as i32;
                        let pm = tab.get_unchecked_mut(ctx);
                        enc.encode(bit, pm.get());
                        pm.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                    }
                } else {
                    let tab: &mut [Prob15] = if e == 5 {
                        &mut m.rm_e5
                    } else if e == 6 {
                        &mut m.rm_e6
                    } else {
                        &mut m.rm_e7
                    };
                    let mut ctx = 1usize;
                    for b in (0..e).rev() {
                        let bit = ((r >> b) & 1) as i32;
                        let pm = tab.get_unchecked_mut(ctx);
                        enc.encode(bit, pm.get());
                        pm.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                    }
                }
            }
        }

        prev_rank_q = quant_rank(r);
    }

    enc.flush();
}

// No AVX2 form: only the weights and the short moves would use it, and it measured no faster.
pub fn qlfc_decode(inp: &[u8], l: &mut [u8]) -> bool {
    let n = l.len();
    if n == 0 {
        return true;
    }
    if inp.len() < 4 {
        return false;
    }
    let lt = logit_tables();
    let mut m = QlfcModel::new();
    let mut dec = BinDec::new(inp);

    {
        let mut c0 = 0u8;
        for _ in 0..8 {
            c0 = (c0 << 1) | (dec.decode(16384) as u8);
        }
        l[0] = c0;
        if c0 > 0 {
            m.mtf.copy_within(0..c0 as usize, 1);
            m.mtf[0] = c0;
        }
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;
    let mut r1_hist = 0u32;

    while i < n {
        let c = m.mtf[0] as usize;
        let m1 = m.mtf[1] as usize;
        let is_rep;
        // SAFETY: every index obeys the QlfcModel bounds documented above `QlfcModel`.
        unsafe {
            let pair_idx = (c << 8) | m1;
            let rh = (rep_hist & 15) as usize;
            let x0 = lt.stretch15(m.rep_sym_fast.get_unchecked(c).get());
            let x1 = lt.stretch15(m.rep_sym_slow.get_unchecked(c).get_unchecked(prev_run_q).get());
            let x2 = lt.stretch15(
                m.rep_loc
                    .get_unchecked(prev_rank_q)
                    .get_unchecked(prev_run_q)
                    .get_unchecked(rh)
                    .get(),
            );
            let x3 = lt.stretch15(m.rep_pair.get_unchecked(pair_idx).get());
            let mctx = (prev_run_q << 2) | prev_rank_q.min(3);
            let mx = m.rep_mix.get_unchecked_mut(mctx);
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.rep_apm.p((prev_run_q << 3) | (rep_hist & 7) as usize, logit);
            let pfinal = (pmix + papm * 3) >> 2;
            is_rep = dec.decode(pfinal);
            mx.upd::<false>(x0, x1, x2, x3, is_rep, pmix, 19);
            m.rep_apm.upd(is_rep, 5);
            m.rep_sym_fast.get_unchecked_mut(c).upd(is_rep, 3);
            m.rep_sym_slow.get_unchecked_mut(c).get_unchecked_mut(prev_run_q).upd(is_rep, 5);
            m.rep_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(rh)
                .upd(is_rep, 4);
            m.rep_pair.get_unchecked_mut(pair_idx).upd(is_rep, 4);
        }
        rep_hist = (rep_hist << 1) | (is_rep as u32);

        if is_rep != 0 {
            let mut e = 0usize;
            let mut run;
            // SAFETY: QlfcModel bounds: the loop caps `e <= 30`, so `kk < 8`, `mctx <= 15`,
            // `rmant[e]` and `b < e` are in bounds.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c);
                let prq_gt1 = usize::from(prev_run_q > 1);
                while e < 30 {
                    let kk = e.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(e).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let pe = lt.squash15(mx.mix(x0, x1));
                    let bit = dec.decode(pe);
                    mx.upd(x0, x1, bit, pe, 19);
                    rexp_row.get_unchecked_mut(e).upd(bit, 4);
                    rsym_row.get_unchecked_mut(kk).upd(bit, 5);
                    if bit == 0 {
                        break;
                    }
                    e += 1;
                }
                run = 1u32 << e;
                let rm_row = m.rmant.get_unchecked_mut(e);
                for b in (0..e).rev() {
                    let pm = rm_row.get_unchecked_mut(b);
                    let bit = dec.decode(pm.get());
                    pm.upd(bit, 5);
                    run |= (bit as u32) << b;
                }
            }
            if run == 0 || (run as usize) > n - i {
                return false;
            }
            l[i..i + run as usize].fill(c as u8);
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        // Decode rank r in [1..255]
        let m2 = m.mtf[2] as usize;
        let mut e = 0usize;
        // SAFETY: every index obeys the QlfcModel bounds documented above `QlfcModel`.
        unsafe {
            let pair_idx = (c << 8) | m1;
            let rh1 = (r1_hist & 15) as usize;
            let x0 = lt.stretch15(
                m.rank_loc
                    .get_unchecked(prev_rank_q)
                    .get_unchecked(prev_run_q)
                    .get_unchecked(0)
                    .get(),
            );
            let x1 = lt.stretch15(m.rank_sym_fast.get_unchecked(c).get_unchecked(0).get());
            let x2 = lt.stretch15(m.rank1_pair.get_unchecked(pair_idx).get());
            let x3 = lt.stretch15(m.rank1_hist.get_unchecked(rh1).get_unchecked(prev_run_q).get());
            let mctx = (prev_run_q << 2) | (r1_hist & 3) as usize;
            let mx = m.rank1_mix.get_unchecked_mut(mctx);
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.rank1_apm.p((prev_run_q << 3) | (r1_hist & 7) as usize, logit);
            let pfinal = (pmix + papm * 3) >> 2;
            let bit = dec.decode(pfinal);
            mx.upd::<false>(x0, x1, x2, x3, bit, pmix, 19);
            m.rank1_apm.upd(bit, 5);
            m.rank_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(0)
                .upd(bit, 4);
            m.rank_sym_fast.get_unchecked_mut(c).get_unchecked_mut(0).upd(bit, 3);
            m.rank1_pair.get_unchecked_mut(pair_idx).upd(bit, 4);
            m.rank1_hist.get_unchecked_mut(rh1).get_unchecked_mut(prev_run_q).upd(bit, 4);
            r1_hist = (r1_hist << 1) | u32::from(bit == 0);
            if bit != 0 {
                e = 1;
            }
        }

        let mut r = 1usize;
        if e > 0 {
            // SAFETY: QlfcModel bounds: the `k in 1..7` loop caps `e <= 7`, so `mctx <= 27`,
            // `prev_rank_q >> 1 <= 3`, and mantissa `ctx < 2^e` fits `rm_e{2..7}`.
            unsafe {
                let rloc_row = m
                    .rank_loc
                    .get_unchecked_mut(prev_rank_q)
                    .get_unchecked_mut(prev_run_q);
                let rsym_row = m.rank_sym_slow.get_unchecked_mut(c);
                for k in 1..7 {
                    let x0 = lt.stretch15(rloc_row.get_unchecked(k).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(k).get());
                    let mctx = (k << 2) | prev_run_q;
                    let mx = m.rankk_mix.get_unchecked_mut(mctx);
                    let pr = lt.squash15(mx.mix(x0, x1));
                    let bit = dec.decode(pr);
                    mx.upd(x0, x1, bit, pr, 19);
                    rloc_row.get_unchecked_mut(k).upd(bit, 4);
                    rsym_row.get_unchecked_mut(k).upd(bit, 5);
                    if bit == 0 {
                        break;
                    }
                    e += 1;
                }

                r = 1usize << e;
                if e == 1 {
                    let pair_idx = (c << 8) | m2;
                    let p_loc = m.rm_e1_loc.get_unchecked_mut(prev_rank_q).get_unchecked_mut(prev_run_q);
                    let p_pair = m.rm_e1_pair.get_unchecked_mut(pair_idx);
                    let x0 = lt.stretch15(p_loc.get());
                    let x1 = lt.stretch15(p_pair.get());
                    let mx = m.rm_e1_mix.get_unchecked_mut(prev_rank_q);
                    let pr = lt.squash15(mx.mix(x0, x1));
                    let bit = dec.decode(pr);
                    mx.upd(x0, x1, bit, pr, 19);
                    p_loc.upd(bit, 4);
                    p_pair.upd(bit, 4);
                    r |= bit as usize;
                } else if e == 2 {
                    let mut ctx = 1usize;
                    let r_loc = m.rm_e2.get_unchecked_mut(prev_rank_q);
                    let r_sym = m.rm_e2_sym.get_unchecked_mut(c);
                    for b in (0..2).rev() {
                        let p0 = r_loc.get_unchecked_mut(ctx);
                        let p1 = r_sym.get_unchecked_mut(ctx);
                        let pr = lt.squash15((lt.stretch15(p0.get()) + lt.stretch15(p1.get())) >> 1);
                        let bit = dec.decode(pr);
                        p0.upd(bit, 4);
                        p1.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                        r |= (bit as usize) << b;
                    }
                } else if e == 3 {
                    let mut ctx = 1usize;
                    let tab = m.rm_e3.get_unchecked_mut(prev_rank_q >> 1);
                    for b in (0..3).rev() {
                        let pm = tab.get_unchecked_mut(ctx);
                        let bit = dec.decode(pm.get());
                        pm.upd(bit, 4);
                        ctx = (ctx << 1) | bit as usize;
                        r |= (bit as usize) << b;
                    }
                } else if e == 4 {
                    let mut ctx = 1usize;
                    let tab = m.rm_e4.get_unchecked_mut(prev_rank_q >> 1);
                    for b in (0..4).rev() {
                        let pm = tab.get_unchecked_mut(ctx);
                        let bit = dec.decode(pm.get());
                        pm.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                        r |= (bit as usize) << b;
                    }
                } else {
                    let tab: &mut [Prob15] = if e == 5 {
                        &mut m.rm_e5
                    } else if e == 6 {
                        &mut m.rm_e6
                    } else {
                        &mut m.rm_e7
                    };
                    let mut ctx = 1usize;
                    for b in (0..e).rev() {
                        let pm = tab.get_unchecked_mut(ctx);
                        let bit = dec.decode(pm.get());
                        pm.upd(bit, 5);
                        ctx = (ctx << 1) | bit as usize;
                        r |= (bit as usize) << b;
                    }
                }
            }
        }

        if !(1..=255).contains(&r) {
            return false;
        }
        let sym = m.mtf[r];
        mtf_move_to_front::<false>(&mut m.mtf, r, sym);
        l[i] = sym;
        i += 1;
        prev_rank_q = quant_rank(r);
    }
    true
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::super::bwt_cm::check_streams;
    use super::*;

    #[test]
    fn streams_match_scalar_and_decode() {
        check_streams([encode::<false>, qlfc_encode], [qlfc_decode; 2]);
    }
}
