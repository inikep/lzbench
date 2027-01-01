//! The predictor of level 3 for CPUs with AVX2. It codes the streams of its generic form
//! ([`FastPredictorT`]), which stays the reference: same tables, same integer arithmetic.
//!
//! What it does differently:
//! - The buckets of a nibble are copied, so that every context reads and writes its states alike,
//!   whether it is in a run, new or neither.
//! - What every bit reads sits in the frame of the coder ([`Near`]): it takes no register to reach.
//! - The decoder learns in vectors. The encoder, which knows the bits, first gathers the inputs of a
//!   few bytes, then mixes and learns the 8 bits of each together ([`code`]).

use core::arch::x86_64::*;
use std::hint::select_unpredictable;

use super::*;

#[cfg(test)]
mod tests;

pub(super) type Level3 = FastPredictorT<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>;

/// Contexts looked up in the bucket table.
const NH: usize = 5;

/// The states of a nibble, by node (`1..16`). What comes first is of no meaning.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Bucket([u8; 16]);

/// For each nibble, the shuffle that makes the bucket of a run of it from the states after a run
/// of 0s (byte 0) and of 1s (byte 1): the nodes the nibble visits, 0 on the others.
static RUN_PATHS: [Bucket; 16] = {
    let mut t = [Bucket([0x80; 16]); 16];
    let mut nib = 0;
    while nib < 16 {
        let mut node = 1;
        let mut k = 0;
        while k < 4 {
            let bit = (nib >> (3 - k)) & 1;
            t[nib].0[node] = bit as u8;
            node = (node << 1) | bit;
            k += 1;
        }
        nib += 1;
    }
    t
};

/// The tables of a coder that every bit reads.
#[repr(C, align(64))]
struct Near {
    blends: [QpBucket; 256],
    /// Rows of 16 cells first, to keep them aligned.
    weights: [[i16; 16]; 256],
    apm1: [[u16; 16]; 256],
    /// The buckets of the current nibble, one per context.
    own: [Bucket; NH],
    /// `[s0, s1, s0, s1]`, the states after `n` equal bits.
    runs: [u32; 256],
    /// The next states after a 0, and after a 1.
    next: [[u8; 256]; 2],
    stretch: [i16; 4096],
    squash: [u16; 4096],
    /// The cells of the match model, and one to learn in when it is out.
    guess: [u16; 257],
}

impl Near {
    /// Takes the tables of `m`.
    fn new(m: &Level3) -> Self {
        let tbl = m.tbl;
        let qp = m.back.qp.as_ref().expect("level 3 codes with its blend");
        // SAFETY: `w0` and the first APM have 256 rows of 16 cells.
        let (weights, apm1) =
            unsafe { ((m.back.w0 as *const [[i16; 16]; 256]).read(), (m.back.apm1.t as *const [[u16; 16]; 256]).read()) };
        Self {
            own: [Bucket([0; 16]); NH],
            runs: std::array::from_fn(|n| {
                u32::from_le_bytes([tbl.rs[0][n], tbl.rs[1][n], tbl.rs[0][n], tbl.rs[1][n]])
            }),
            next: std::array::from_fn(|y| std::array::from_fn(|s| tbl.ns[s][y])),
            guess: std::array::from_fn(|k| m.mm.sm[k & 255]),
            stretch: crate::util::STRETCH_T,
            squash: crate::util::SQUASH16_T,
            weights,
            apm1,
            blends: std::array::from_fn(|k| qp.b[k]),
        }
    }

    /// Copies the buckets of a nibble, from the table or made for the runs: the high nibble with
    /// `shift` 4, the low one with 0.
    ///
    /// # Safety
    /// `cx.home` must point to live buckets.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn open(&mut self, cx: &Contexts, shift: u32) {
        // SAFETY: `count` is 0 outside of runs, so that the states of a run are 0 there; `home` is
        // `void`, all 0, for the runs.
        unsafe {
            _mm_storeu_si128(cx.void as *mut __m128i, _mm_setzero_si128());
            for k in 0..NH {
                let pair = _mm_set1_epi32(self.runs[cx.count[k] as usize] as i32);
                let nib = (cx.expect >> (8 * k as u32 + shift)) as usize & 15;
                let path = _mm_load_si128(RUN_PATHS[nib].0.as_ptr() as *const __m128i);
                let table = _mm_loadu_si128(cx.home[k] as *const __m128i);
                let own = _mm_or_si128(table, _mm_shuffle_epi8(pair, path));
                _mm_store_si128(self.own[k].0.as_mut_ptr() as *mut __m128i, own);
            }
        }
    }

    /// Writes in bucket `b` the states after `count` nibbles `nib`, and one more up to bit `at`, which
    /// is `y`, not that of `nib`.
    ///
    /// # Safety
    /// `b` must point to a live bucket.
    unsafe fn unroll(&self, b: *mut u8, nib: u8, count: u8, at: u32, y: usize) {
        let state = |count: u8, bit: usize| self.runs[count as usize].to_le_bytes()[bit];
        // SAFETY: the states of a bucket are at `1..16`.
        unsafe {
            std::ptr::write_bytes(b.add(1), 0, 15);
            let mut node = 1;
            for j in 0..4 {
                let bit = (nib >> (3 - j)) as usize & 1;
                *b.add(node) = match j.cmp(&at) {
                    std::cmp::Ordering::Less => state(count.saturating_add(1), bit),
                    std::cmp::Ordering::Equal => self.next[y][state(count, bit) as usize],
                    std::cmp::Ordering::Greater => state(count, bit),
                };
                node = (node << 1) | bit;
            }
        }
    }
}

/// A 1 in each of the 4 bytes of a word.
const ONES: u32 = 0x0101_0101;

/// A line of the bucket table: the tags of its 4 buckets, then the 15 states of each. In the generic
/// form each bucket starts with its tag. A bucket is pointed to a byte before its states, so that they
/// are at `1..16`, as in [`Bucket`].
#[repr(C, align(64))]
struct Line([u8; 64]);

impl Line {
    /// The tag that finds the first bucket of `VOID`.
    const VOID_TAG: u32 = ONES;
    const VOID: Self = {
        let mut line = [0; 64];
        line[0] = 1;
        Self(line)
    };
}

/// Where a context is looked up: a line, and its tag 4 times.
#[derive(Clone, Copy)]
struct Place {
    line: *mut u8,
    tag: u32,
}

/// The bucket table.
#[derive(Clone, Copy)]
struct Buckets(*mut u8);

impl Buckets {
    /// The table of `m`, which must be new.
    fn new(m: &Level3) -> Self {
        assert!(m.ht.n == 1 << 20, "level 3 has 2^20 buckets");
        // SAFETY: the first look-ups of a new predictor have written nothing but their tags.
        m.b0_ptr.iter().for_each(|&b| unsafe { *b = 0 });
        Self(m.ht.t)
    }

    /// `FastBucketTable::prep_prefetch`, for 2^20 buckets.
    #[inline(always)]
    fn place(self, key: u64) -> Place {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // SAFETY: under the 2^24 bytes of the table.
        let line = unsafe { self.0.add((h >> 40) as usize & 0xff_ffc0) };
        prefetch_t0(line);
        Place { line, tag: ((h >> 24) as u8).max(1) as u32 * ONES }
    }

    #[inline(always)]
    fn places(self, keys: &[u64; NH]) -> [Place; NH] {
        std::array::from_fn(|k| self.place(keys[k]))
    }

    /// The places of a nibble after the high one, `nib`.
    #[inline(always)]
    fn low_places(self, keys: &[u64; NH], nib: usize) -> [Place; NH] {
        std::array::from_fn(|k| self.place(Level3::mix_lo(keys[k], nib as i32)))
    }

    /// `FastBucketTable::find_pre`.
    ///
    /// # Safety
    /// `at` must be from [`Self::place`], or a [`Line`].
    #[inline(always)]
    unsafe fn find(at: Place) -> *mut u8 {
        // SAFETY: a line has 4 tags, and bucket `way < 4` at `3 + 15 * way`.
        unsafe {
            let tags = (at.line as *const u32).read();
            let x = tags ^ at.tag;
            let hit = x.wrapping_sub(ONES) & !x & (ONES << 7);
            if hit == 0 {
                return Self::replace(at, tags);
            }
            at.line.add(3 + 15 * (hit.trailing_zeros() as usize >> 3))
        }
    }

    /// Gives the context of `at` a free bucket of its line, or that which has learned the least.
    ///
    /// # Safety
    /// As [`Self::find`]; `tags` must be those of the line.
    #[inline(never)]
    unsafe fn replace(at: Place, tags: u32) -> *mut u8 {
        // SAFETY: as in `find`.
        unsafe {
            let free = tags.wrapping_sub(ONES) & !tags & (ONES << 7);
            let way = if free != 0 {
                free.trailing_zeros() as usize >> 3
            } else {
                let learned = |way: usize| {
                    let b = at.line.add(3 + 15 * way);
                    if *b.add(1) == 255 { *b.add(3) } else { *b.add(1) }
                };
                (1..4).fold(0, |least, way| if learned(way) < learned(least) { way } else { least })
            };
            let only = 0xff << (8 * way);
            (at.line as *mut u32).write(tags & !only | at.tag & only);
            let b = at.line.add(3 + 15 * way);
            std::ptr::write_bytes(b.add(1), 0, 15);
            b
        }
    }
}

/// The contexts of the byte being coded.
struct Contexts {
    /// The bucket of the byte, that of its high nibble.
    first: [*mut u8; NH],
    /// The bucket of the current nibble in the table, `void` without one.
    home: [*mut u8; NH],
    /// The bucket of the contexts without one in the table: runs and new contexts.
    void: *mut u8,
    /// 1 at the top of byte `k`: context `k` is in a run.
    run: u64,
    /// 1 at the top of byte `k`: context `k` is new.
    new: u64,
    /// The byte the run of each context expects.
    expect: u64,
    /// The length of the run, 0 outside of one.
    count: [u8; NH],
}

impl Contexts {
    /// Looks the contexts of a byte up.
    ///
    /// # Safety
    /// `places` must be from the table, `void` the first bucket of a [`Line::VOID`].
    #[inline(always)]
    unsafe fn look_up(places: &[Place; NH], void: *mut u8) -> Self {
        let mut cx = Self { first: [void; NH], home: [void; NH], void, run: 0, new: 0, expect: 0, count: [0; NH] };
        for (k, &at) in places.iter().enumerate() {
            // SAFETY: a bucket has 16 bytes.
            let (b, kind, byte, count) = unsafe {
                let b = Buckets::find(at);
                // Before the next look-up, which may replace this bucket.
                (b, *b.add(1), *b.add(2), *b.add(3))
            };
            let run = kind == 255;
            cx.first[k] = b;
            cx.expect |= u64::from(byte) << (8 * k);
            cx.count[k] = if run { count } else { 0 };
            cx.run |= u64::from(run) << (8 * k + 7);
            cx.new |= u64::from(kind == 0) << (8 * k + 7);
            // 0 and 255.
            cx.home[k] = select_unpredictable(kind.wrapping_sub(1) >= 254, void, b);
        }
        cx
    }

    /// Looks the contexts that are not in a run or new up in the low nibble.
    ///
    /// # Safety
    /// As [`Self::look_up`].
    #[inline(always)]
    unsafe fn look_up_low(&mut self, places: &[Place; NH]) {
        // SAFETY: `void` starts at the fourth byte of its line.
        unsafe {
            for (k, at) in places.iter().enumerate() {
                // `void` finds itself.
                let plain = self.plain(k);
                self.home[k] = Buckets::find(Place {
                    line: select_unpredictable(plain, at.line, self.void.sub(3)),
                    tag: select_unpredictable(plain, at.tag, Line::VOID_TAG),
                });
            }
        }
    }

    /// The byte the run of context `k` expects.
    #[inline(always)]
    fn byte(&self, k: usize) -> u8 {
        (self.expect >> (8 * k)) as u8
    }

    /// The likely byte, if any: the one `guess` of the match model, or that of a run, the longest
    /// context first.
    #[inline(always)]
    fn likely(&self, guess: usize) -> Option<u8> {
        if guess != 0 {
            return Some(guess as u8);
        }
        [3, 4, 1, 2, 0].into_iter().find(|&k| self.in_run(k)).map(|k| self.byte(k))
    }

    /// Learns the whole `byte` in the buckets of the runs it continues, and starts a run in those of
    /// the new contexts.
    ///
    /// # Safety
    /// `self.first` must point to live buckets.
    #[inline(always)]
    unsafe fn learn_runs(&self, byte: u8) {
        let mut left = self.run | self.new;
        while left != 0 {
            let k = left.trailing_zeros() as usize >> 3;
            left &= left - 1;
            // SAFETY: a bucket has 16 bytes, the first of which is not its own.
            unsafe {
                let b = self.first[k] as *mut u32;
                // What was there, 255, the byte, the count.
                let old = b.read_unaligned();
                let of = (byte as u32) << 16 | 0xff00;
                let more = old & 0xff_ff00 == of && old < 255 << 24;
                let run = old + (u32::from(more) << 24);
                let start = select_unpredictable(old & 0xff00 == 0, old & 255 | of | 1 << 24, old);
                b.write_unaligned(select_unpredictable(self.in_run(k), run, start));
            }
        }
    }

    /// Whether context `k` is in a run.
    #[inline(always)]
    fn in_run(&self, k: usize) -> bool {
        (self.run >> (8 * k + 7)) & 1 != 0
    }

    /// Whether context `k` has a bucket of its own in the table.
    #[inline(always)]
    fn plain(&self, k: usize) -> bool {
        ((self.run | self.new) >> (8 * k + 7)) & 1 == 0
    }
}

/// Learns a bit `y`, after those of `c0`, that breaks at least one run. Runs move their buckets to the
/// table, where this may replace a bucket another context is using: it is done there, in the order of
/// the contexts.
///
/// # Safety
/// `cx` must be the contexts of the byte of `m`, `near` their buckets, `t` the table.
#[cold]
#[inline(never)]
unsafe fn break_runs(m: &Level3, t: Buckets, near: &mut Near, cx: &mut Contexts, c0: usize, y: usize) {
    let at = c0.ilog2();
    let bits = at & 3;
    let node = c0 & ((1 << bits) - 1) | 1 << bits;
    // SAFETY: `node < 16`; `home` and `first` point to live buckets.
    unsafe {
        for k in 0..NH {
            let byte = cx.byte(k);
            if !cx.in_run(k) {
                *cx.home[k].add(node) = near.next[y][near.own[k].0[node] as usize];
            } else if (byte >> (7 - at)) as usize & 1 != y {
                let count = cx.count[k];
                cx.home[k] = cx.first[k];
                near.unroll(cx.home[k], byte >> 4, count, at, y);
                if at >= 4 {
                    cx.home[k] = Buckets::find(t.place(Level3::mix_lo(m.hkey[k], (byte >> 4) as i32)));
                    near.unroll(cx.home[k], byte & 15, count, at - 4, y);
                }
                cx.run &= !(0x80 << (8 * k));
                cx.count[k] = 0;
            }
        }
        for k in 0..NH {
            if cx.plain(k) {
                near.own[k] = (cx.home[k] as *const Bucket).read_unaligned();
            }
        }
    }
}

/// `QpMixer::update` for the bucket `bk`, the differences `d` and the blend `p` of the bit `y`.
#[target_feature(enable = "avx2")]
#[inline]
fn learn_blend(bk: &mut QpBucket, d: [i64; 2], p: u32, y: usize) {
    let at = bk as *mut QpBucket;
    // SAFETY: `p` is in `1..65536`, so is its complement; the fields of `QpBucket` are in the order
    // of `repr(C)`: `a` (3 * 8 bytes), `g` (8 bytes).
    unsafe {
        let share = std::num::NonZeroU32::new_unchecked(if y != 0 { p } else { QP_ONE as u32 - p });
        let inv = _mm_set1_epi64x(((1u32 << 28) / share) as i64);
        // `|d * inv| < 2^44`: bits 16..48 are the whole quotient.
        let g = _mm_srli_epi64(_mm_mul_epi32(_mm_set_epi64x(d[1], d[0]), inv), 16);
        let g = _mm_min_epi32(_mm_max_epi32(g, _mm_set1_epi32(-QP_GMAX as i32)), _mm_set1_epi32(QP_GMAX as i32));
        let g4 = _mm256_castsi128_si256(g);
        // `g0 * g0, g0 * g1, g1 * g1`.
        let gg = _mm256_mul_epi32(
            _mm256_permute4x64_epi64::<0b01_01_00_00>(g4),
            _mm256_permute4x64_epi64::<0b01_01_01_00>(g4),
        );
        let a = _mm256_load_si256(at as *const __m256i);
        let old = _mm256_blend_epi32(
            _mm256_srli_epi64(a, QP_K as i32),
            _mm256_srai_epi32(a, QP_K as i32),
            0b1010_1010,
        );
        let a = _mm256_add_epi64(_mm256_sub_epi64(a, old), gg);
        let sums = (at as *mut __m128i).add(1);
        let sum = _mm_loadl_epi64((at as *const u8).add(24) as *const __m128i);
        let g = _mm_shuffle_epi32(g, 0b00_00_10_00);
        let sum = if y != 0 { _mm_sub_epi32(sum, g) } else { _mm_add_epi32(sum, g) };
        _mm_store_si128(at as *mut __m128i, _mm256_castsi256_si128(a));
        _mm_store_si128(sums, _mm_unpacklo_epi64(_mm256_extracti128_si256(a, 1), sum));
        (*at).n = (*at).n.wrapping_add(1);
        if (*at).n & ((1 << QP_PER_LOG2) - 1) == 0 {
            QpMixer::step(&mut *at);
        }
    }
}

/// Learns a bit in the cells of an APM: `v + ((g - v) >> 7)`, `g = 65662 y`.
#[target_feature(enable = "avx2")]
#[inline]
fn learn_apm(cells: __m128i, y: usize) -> __m128i {
    // On the complement for a 1: `v - ceil(v / 128)` either way.
    let ones = _mm_set1_epi32(-(y as i32));
    let v = _mm_xor_si128(cells, ones);
    let v = _mm_sub_epi16(v, _mm_srli_epi16(_mm_avg_epu16(v, _mm_set1_epi16(126)), 6));
    _mm_xor_si128(v, ones)
}

/// Learns a bit in a probability: `v + ((g - v) >> RATE)`, `g = 65535 y`.
#[inline(always)]
fn learn_cell<const RATE: u32>(v: u16, y: usize) -> u16 {
    if y != 0 {
        v + ((u16::MAX - v) >> RATE)
    } else {
        v - ((v as u32 + (1 << RATE) - 1) >> RATE) as u16
    }
}

impl Level3 {
    /// Moves the match model to the next byte, whose hash is `mm_h`, and starts loading its rows.
    ///
    /// # Safety
    /// As `start_byte_preps`.
    #[inline(always)]
    unsafe fn move_match(&mut self, mm_h: u64) {
        // SAFETY: forwarded from the caller.
        unsafe {
            self.mm.byte_update_pre(self.buf, self.pos, mm_h);
            self.mm.cache_byte(self.buf);
            let c1 = (self.c4 & 255) as usize;
            prefetch_t0(self.o1.as_ptr().add(c1 << 8));
            prefetch_t0(self.o1p.as_ptr().add(c1 << 8) as *const u8);
        }
    }
}

/// Decodes `n` bytes to `base`.
///
/// # Safety
/// `m` must be new, with its blend, on the `n` writable bytes at `base`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode(mut m: Level3, base: *mut u8, n: usize, dec: &mut Decoder) {
    let mut near = Near::new(&m);
    let table = Buckets::new(&m);
    let mut void = Line::VOID;
    // SAFETY: the first bucket of the line.
    let void = unsafe { (&raw mut void as *mut u8).add(3) };
    let (o1, o1p, apm2) = (m.o1.as_mut_ptr(), m.o1p.as_mut_ptr(), m.back.apm2.t);
    let mut d = dec.clone();
    // SAFETY: `c0` is in `1..256` and `node` in `1..16`; the tables have the rows of the generic
    // form; `stretch` and `squash` are read below 4096.
    unsafe {
        let mut cx = Contexts::look_up(&table.places(&m.hkey), void);
        for i in 0..n {
            let c1 = (m.c4 & 255) as usize;
            let (o1, o1p) = (o1.add(c1 << 8), o1p.add(c1 << 8));
            let apm2 = apm2.add((((c1 << 8) ^ (((m.c4 >> 8) & 0xf0) << 4) as usize) & m.apm2_mask) << 4);
            // The byte the match model expects, with a 1 above it.
            let guess = m.mm.ebyte as usize;
            // The likely byte: its look-ups can start now rather than when it is known.
            let likely = cx.likely(guess);
            let mut ahead = None;
            if let Some(byte) = likely {
                *base.add(i) = byte;
                let keys = m.peek_keys(byte);
                let places = table.places(&keys);
                let mm_h = m.mm.prep_prefetch(m.buf, m.pos + 1);
                let low = table.low_places(&m.hkey, (byte >> 4) as usize);
                ahead = Some((byte, keys, places, mm_h, low));
            }
            let guess_row = m.mm.ctx_base as usize;
            let sure = m.mm.kl;
            let mut expect = cx.expect;
            // What is left of the byte the match model expects, from the top, and a 1 after it; 0 once it
            // is wrong, or without one.
            let mut guess = (guess << 24 | (guess >> 8) << 23) as u32;
            let mut c0 = 1usize;
            for high in [true, false] {
                if !high {
                    let places = match &ahead {
                        Some((byte, _, _, mm_h, low)) if (byte >> 4) as usize == c0 & 15 => {
                            if m.mm.ptr == 0 {
                                let at = *m.mm.ht.add(*mm_h as usize) as usize;
                                prefetch_t0(m.buf.wrapping_add(at).wrapping_sub(8));
                            }
                            *low
                        }
                        _ => table.low_places(&m.hkey, c0 & 15),
                    };
                    cx.look_up_low(&places);
                }
                near.open(&cx, if high { 4 } else { 0 });
                let mut node = 1usize;
                while node < 16 {
                    // Inputs.
                    let row2 = apm2.add(c0 << 4);
                    prefetch_t0(row2 as *const u8);
                    let stretch = |p: u16| near.stretch[(p >> 4) as usize] as u16 as i32;
                    let s0 = *m.o0.get_unchecked(c0) as usize;
                    let s1 = *o1.add(c0) as usize;
                    let lane = |k: usize| stretch(m.sm[2 + k].t[*near.own[k].0.get_unchecked(node) as usize]);
                    let lo = _mm_cvtsi32_si128(stretch(m.sm[0].t[s0]));
                    let lo = _mm_insert_epi16(lo, stretch(m.sm[1].t[s1]), 1);
                    let lo = _mm_insert_epi16(lo, lane(0), 2);
                    let lo = _mm_insert_epi16(lo, lane(1), 3);
                    let hi = _mm_cvtsi32_si128(lane(2));
                    let hi = _mm_insert_epi16(hi, lane(3), 1);
                    let hi = _mm_insert_epi16(hi, lane(4), 2);
                    let xa = _mm_unpacklo_epi64(lo, hi);
                    let p1 = *o1p.add(c0);
                    let mut last = stretch(p1) as u64 | (256 << 16);
                    let mut guess_cell = 256;
                    if guess != 0 {
                        let bit = (guess >> 31) as usize;
                        guess_cell = (guess_row | bit) & 255;
                        let far = if bit != 0 { sure } else { -sure };
                        last |= (stretch(near.guess[guess_cell]) as u64) << 32 | (far as u16 as u64) << 48;
                    }
                    let xb = _mm_cvtsi64_si128(last as i64);

                    // Mix.
                    let w = near.weights.get_unchecked_mut(c0).as_mut_ptr() as *mut __m128i;
                    let (wa, wb) = (_mm_load_si128(w), _mm_load_si128(w.add(1)));
                    let s = _mm_add_epi32(_mm_madd_epi16(xa, wa), _mm_madd_epi16(xb, wb));
                    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b11_10_11_10));
                    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_01_01_01));
                    let s = _mm_add_epi32(_mm_srai_epi32(s, 12), _mm_set1_epi32(2048));
                    let s = _mm_min_epi32(_mm_max_epi32(s, _mm_set1_epi32(1)), _mm_set1_epi32(4095));
                    let at = _mm_cvtsi128_si32(s) as u32;
                    let mix = near.squash[at as usize & 4095] as u32;

                    // The two APMs, then their blend.
                    let pos = (at * 15) >> 4;
                    let (cell, far) = ((pos >> 8) as usize, (pos & 255) as i32);
                    let cells1 = (near.apm1.get_unchecked_mut(c0).as_mut_ptr()).add(cell);
                    let cells2 = row2.add(cell);
                    let read = |cells: *mut u16| {
                        let (a, b) = (*cells as i32, *cells.add(1) as i32);
                        a + (((b - a) * far) >> 8)
                    };
                    let (pa1, pa2) = (read(cells1), read(cells2));
                    let diff = [mix as i64 - pa2 as i64, pa1 as i64 - pa2 as i64];
                    let u = near.blends.get_unchecked(c0).u;
                    let p = pa2 as i64 + ((u[0] as i64 * diff[0] + u[1] as i64 * diff[1]) >> 16);
                    // Between values under 65536: only 0 is out of the range of the coder.
                    let p = (p as u32).max(1);

                    macro_rules! learn {
                        ($y:literal) => {{
                            learn_blend(near.blends.get_unchecked_mut(c0), diff, p, $y);
                            // The states and the probabilities are read again rather than kept: there
                            // are more of them than registers.
                            let learn = |t: &mut FastStateMap, s: usize| {
                                let cell: *mut u16 = t.t.get_unchecked_mut(s);
                                *cell = learn_cell::<6>(cell.read_volatile(), $y);
                            };
                            let s = (m.o0.as_ptr().add(c0)).read_volatile() as usize;
                            learn(&mut m.sm[0], s);
                            *m.o0.as_mut_ptr().add(c0) = near.next[$y][s];
                            let s = o1.add(c0).read_volatile() as usize;
                            learn(&mut m.sm[1], s);
                            *o1.add(c0) = near.next[$y][s];
                            *o1p.add(c0) = learn_cell::<5>(p1, $y);
                            near.guess[guess_cell] = learn_cell::<6>(near.guess[guess_cell], $y);
                            let broken = if $y != 0 { !expect } else { expect } & cx.run;
                            for k in 0..NH {
                                let own = &raw const *near.own[k].0.get_unchecked(node);
                                let s = own.read_volatile() as usize;
                                learn(&mut m.sm[2 + k], s);
                                if broken == 0 {
                                    *cx.home[k].add(node) = near.next[$y][s];
                                }
                            }
                            if broken != 0 {
                                break_runs(&m, table, &mut near, &mut cx, c0, $y);
                            }
                            let err = _mm_set1_epi16(((($y << 12) - (mix >> 4) as i32) >> 1) as i16);
                            _mm_store_si128(w, _mm_adds_epi16(wa, _mm_mulhrs_epi16(xa, err)));
                            _mm_store_si128(w.add(1), _mm_adds_epi16(wb, _mm_mulhrs_epi16(xb, err)));
                            let cells = _mm_cvtsi32_si128((cells1 as *const i32).read_unaligned());
                            let cells = _mm_insert_epi32(cells, (cells2 as *const i32).read_unaligned(), 1);
                            let cells = learn_apm(cells, $y);
                            (cells1 as *mut i32).write_unaligned(_mm_cvtsi128_si32(cells));
                            (cells2 as *mut i32).write_unaligned(_mm_extract_epi32(cells, 1));
                            guess = if (guess >> 31) == $y { guess << 1 } else { 0 };
                            c0 = (c0 << 1) | $y;
                            node = (node << 1) | $y;
                        }};
                    }
                    // A branch rather than a value: the next bits start on the likely one.
                    if d.take_one(p) {
                        learn!(1);
                    } else {
                        d.take_zero(p);
                        learn!(0);
                    }
                    expect <<= 1;
                    d.fill();
                }
            }
            let byte = c0 as u8;
            *base.add(i) = byte;
            m.push_history(byte);
            cx.learn_runs(byte);
            let (places, mm_h) = match &ahead {
                Some((likely, keys, places, mm_h, _)) if *likely == byte => {
                    m.hkey = *keys;
                    (*places, *mm_h)
                }
                _ => {
                    let mm_h = m.mm.prep_prefetch(m.buf, m.pos);
                    m.build_keys();
                    (table.places(&m.hkey), mm_h)
                }
            };
            m.move_match(mm_h);
            cx = Contexts::look_up(&places, void);
        }
    }
    *dec = d;
}

/// Bytes whose inputs are gathered before they are mixed: enough for the writes of the first to be
/// over when they are read again, few enough to stay in the nearest cache.
const BATCH: usize = 16;

/// The inputs of the mixers for a byte.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Inputs {
    /// Those of each bit: two orders, the contexts, 0, order 1 by itself, the bias, two of the match
    /// model, 0s.
    bits: [[i16; 16]; 8],
    /// Where the rows of the second APM start.
    row2: u32,
    byte: u8,
}

/// Reads the input of state `s` in the cells `t`, and learns the bit `y` in both.
///
/// # Safety
/// `next` and `stretch` must be the tables of [`Near`].
#[inline(always)]
unsafe fn learn_state(
    t: &mut FastStateMap,
    next: *const [u8; 256],
    stretch: *const i16,
    s: *const u8,
    to: *mut u8,
    y: usize,
) -> i16 {
    // SAFETY: a state is under 256, a probability over 16 under 4096, a bit under 2.
    unsafe {
        let state = *s as usize;
        let p = t.t[state];
        t.t[state] = learn_value::<6>(p, y);
        *to = (*next.add(y & 1))[state];
        *stretch.add((p >> 4) as usize)
    }
}

/// [`learn_cell`] for a bit that is not known to the compiler.
#[inline(always)]
fn learn_value<const RATE: u32>(v: u16, y: usize) -> u16 {
    let goal = (y as i32).wrapping_neg() & 0xffff;
    (v as i32 + ((goal - v as i32) >> RATE)) as u16
}

/// Learns the nibble `byte >> shift` in the states of the contexts.
///
/// # Safety
/// As [`break_runs`]; `inputs` are those of the nibble.
#[inline(always)]
unsafe fn learn_nibble(
    m: &mut Level3,
    t: Buckets,
    near: &mut Near,
    cx: &mut Contexts,
    inputs: &mut [[i16; 16]],
    byte: u8,
    shift: u32,
) {
    const EACH: u64 = 0x01_0101_0101;
    // The runs the nibble breaks: a byte of 4 bits and 0x7f has its top bit if the bits are not 0.
    let differ = ((cx.expect ^ (EACH * byte as u64)) >> shift) & (EACH * 15);
    let broken = (differ + EACH * 0x7f) & cx.run;
    if broken != 0 {
        // SAFETY: forwarded from the caller.
        return unsafe { learn_breaking_nibble(m, t, near, cx, inputs, byte, shift) };
    }
    let nib = (byte >> shift) as usize & 15;
    let (next, stretch) = (near.next.as_ptr(), near.stretch.as_ptr());
    for k in 0..NH {
        let (own, home) = (near.own[k].0.as_ptr(), cx.home[k]);
        let t = &mut m.sm[2 + k];
        for (j, inputs) in inputs.iter_mut().enumerate() {
            let node = (16 | nib) >> (4 - j);
            let y = (nib >> (3 - j)) & 1;
            // SAFETY: a node is in `1..16`.
            inputs[2 + k] = unsafe { learn_state(t, next, stretch, own.add(node), home.add(node), y) };
        }
    }
}

/// [`learn_nibble`] when it breaks runs, a bit at a time.
///
/// # Safety
/// As [`learn_nibble`].
#[inline(never)]
unsafe fn learn_breaking_nibble(
    m: &mut Level3,
    t: Buckets,
    near: &mut Near,
    cx: &mut Contexts,
    inputs: &mut [[i16; 16]],
    byte: u8,
    shift: u32,
) {
    for (j, inputs) in inputs.iter_mut().enumerate() {
        let left = shift + 3 - j as u32;
        let c0 = (256 | byte as usize) >> (left + 1);
        let node = (16 | (byte >> shift) as usize & 15) >> (4 - j);
        let y = (byte >> left) as usize & 1;
        let breaks = (0..NH).any(|k| cx.in_run(k) && (cx.byte(k) >> left) as usize & 1 != y);
        for k in 0..NH {
            let own = near.own[k].0[node] as usize;
            let t = &mut m.sm[2 + k].t[own];
            inputs[2 + k] = near.stretch[(*t >> 4) as usize];
            *t = learn_value::<6>(*t, y);
            if !breaks {
                // SAFETY: a bucket has 16 bytes.
                unsafe { *cx.home[k].add(node) = near.next[y][own] };
            }
        }
        if breaks {
            // SAFETY: forwarded from the caller.
            unsafe { break_runs(m, t, near, cx, c0, y) };
        }
    }
}

/// Codes the bytes of `batch`, whose inputs are known: the 8 bits of a byte use distinct rows of
/// every table, so that they are mixed together and learned together.
///
/// # Safety
/// `apm2` must have the rows `batch` refers to.
#[target_feature(enable = "avx2")]
unsafe fn code(near: &mut Near, apm2: *mut u16, batch: &[Inputs], enc: &mut Encoder) {
    #[repr(C, align(32))]
    struct Lanes<T, const N: usize>([T; N]);
    let set = |v: i32| _mm256_set1_epi32(v);
    let high = |v: __m256i| _mm256_srli_epi64::<32>(v);
    for inputs in batch {
        // SAFETY: `c0` is in `1..256`, `cell` in `0..15`; `at` is in `1..4096`.
        unsafe {
            let whole = 256 | inputs.byte as usize;
            let c0 = |j: usize| whole >> (8 - j);
            let c0s = _mm256_srlv_epi32(set(whole as i32), _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1));
            let ys = _mm256_srlv_epi32(set(whole as i32), _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0));
            let ones = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_and_si256(ys, set(1)));

            // Mix.
            let weights = near.weights.as_mut_ptr();
            let dot = |j: usize| {
                let x = _mm256_load_si256(inputs.bits[j].as_ptr() as *const __m256i);
                _mm256_madd_epi16(x, _mm256_load_si256(weights.add(c0(j)) as *const __m256i))
            };
            let four = |j: usize| {
                _mm256_hadd_epi32(
                    _mm256_hadd_epi32(dot(j), dot(j + 1)),
                    _mm256_hadd_epi32(dot(j + 2), dot(j + 3)),
                )
            };
            let (a, b) = (four(0), four(4));
            let s = _mm256_add_epi32(
                _mm256_permute2x128_si256::<0x20>(a, b),
                _mm256_permute2x128_si256::<0x31>(a, b),
            );
            let at = _mm256_add_epi32(_mm256_srai_epi32::<12>(s), set(2048));
            let at = _mm256_min_epi32(_mm256_max_epi32(at, set(1)), set(4095));
            // The cell before comes with it: `at` is not 0.
            let squash = near.squash.as_ptr().wrapping_sub(1) as *const i32;
            let mix = _mm256_srli_epi32::<16>(_mm256_i32gather_epi32::<2>(squash, at));

            // The two APMs, then their blend.
            let pos = _mm256_srli_epi32::<4>(_mm256_sub_epi32(_mm256_slli_epi32::<4>(at), at));
            let far = _mm256_and_si256(pos, set(255));
            let cell1 = _mm256_add_epi32(_mm256_slli_epi32::<4>(c0s), _mm256_srli_epi32::<8>(pos));
            let apm1 = near.apm1.as_mut_ptr() as *mut u16;
            let apm2 = apm2.add((inputs.row2 as usize) << 4);
            let cells1 = _mm256_i32gather_epi32::<2>(apm1 as *const i32, cell1);
            let cells2 = _mm256_i32gather_epi32::<2>(apm2 as *const i32, cell1);
            // `(a * (256 - far) + b * far) >> 8`, on cells made signed.
            let share = _mm256_add_epi32(_mm256_sub_epi32(_mm256_slli_epi32::<16>(far), far), set(256));
            let signed = set(0x8000_8000u32 as i32);
            let read = |cells| {
                let v = _mm256_madd_epi16(_mm256_xor_si256(cells, signed), share);
                _mm256_add_epi32(_mm256_srai_epi32::<8>(v), set(32768))
            };
            let (pa1, pa2) = (read(cells1), read(cells2));
            let (d0, d1) = (_mm256_sub_epi32(mix, pa2), _mm256_sub_epi32(pa1, pa2));
            // The differences of the bits 0, 1, 4, 5 and 2, 3, 6, 7, in pairs.
            let (da, db) = (_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
            let order = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_slli_epi32::<3>(c0s));
            let blends = near.blends.as_mut_ptr();
            let shares = (blends as *const u8).add(std::mem::offset_of!(QpBucket, u)) as *const i64;
            let ua = _mm256_i32gather_epi64::<8>(shares, _mm256_castsi256_si128(order));
            let ub = _mm256_i32gather_epi64::<8>(shares, _mm256_extracti128_si256::<1>(order));
            let blend = |u, d| {
                let v = _mm256_add_epi64(_mm256_mul_epi32(u, d), _mm256_mul_epi32(high(u), high(d)));
                _mm256_castsi256_ps(_mm256_srli_epi64::<16>(v))
            };
            let v = _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(blend(ua, da), blend(ub, db)));
            // Between values under 65536: only 0 is out of the range of the coder.
            let p = _mm256_max_epi32(_mm256_add_epi32(pa2, v), set(1));
            let mut ps = Lanes([0u32; 8]);
            _mm256_store_si256(ps.0.as_mut_ptr() as *mut __m256i, p);
            enc.encode_byte(inputs.byte, &ps.0);

            // Learn the blends: `QpMixer::update`. The quotient is exact: it is under 2^28, and at
            // least 2^-16 away from the next integer if it is not one.
            let py = _mm256_blendv_epi8(_mm256_sub_epi32(set(QP_ONE as i32), p), p, ones);
            let inv = |p| {
                _mm256_cvttpd_epi32(_mm256_div_pd(
                    _mm256_set1_pd((1u32 << 28) as f64),
                    _mm256_cvtepi32_pd(p),
                ))
            };
            let inv = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(inv(_mm256_castsi256_si128(py))),
                inv(_mm256_extracti128_si256::<1>(py)),
            );
            let top = set(QP_GMAX as i32);
            let slope = |d, inv| {
                let (g0, g1) = (_mm256_mul_epi32(d, inv), _mm256_mul_epi32(high(d), inv));
                let g = _mm256_blend_epi32::<0b1010_1010>(
                    _mm256_srli_epi64::<16>(g0),
                    _mm256_slli_epi64::<16>(g1),
                );
                _mm256_min_epi32(_mm256_max_epi32(g, set(-QP_GMAX as i32)), top)
            };
            let ga = slope(da, _mm256_unpacklo_epi32(inv, inv));
            let gb = slope(db, _mm256_unpackhi_epi32(inv, inv));
            let mut gs = Lanes([0i64; 8]);
            let to = gs.0.as_mut_ptr() as *mut __m256i;
            _mm256_store_si256(to, _mm256_permute2x128_si256::<0x20>(ga, gb));
            _mm256_store_si256(to.add(1), _mm256_permute2x128_si256::<0x31>(ga, gb));
            for (j, &g) in gs.0.iter().enumerate() {
                let bk = blends.add(c0(j));
                let y = (inputs.byte >> (7 - j)) as i32 & 1;
                let g = _mm256_set1_epi64x(g);
                // `g0 * g0, g0 * g1, g1 * g1`.
                let gg = _mm256_mul_epi32(
                    _mm256_blend_epi32::<0b1111_0000>(g, high(g)),
                    _mm256_blend_epi32::<0b1111_1100>(g, high(g)),
                );
                let a = _mm256_load_si256(bk as *const __m256i);
                let old = _mm256_blend_epi32::<0b1010_1010>(
                    _mm256_srli_epi64::<{ QP_K as i32 }>(a),
                    _mm256_srai_epi32::<{ QP_K as i32 }>(a),
                );
                let sums = _mm256_add_epi64(_mm256_sub_epi64(a, old), gg);
                let sign = set(-y);
                let g = _mm256_sub_epi32(_mm256_xor_si256(g, sign), sign);
                let all = _mm256_blend_epi32::<0b1100_0000>(sums, _mm256_add_epi32(a, g));
                _mm256_store_si256(bk as *mut __m256i, all);
                (*bk).n = (*bk).n.wrapping_add(1);
                if (*bk).n & ((1 << QP_PER_LOG2) - 1) == 0 {
                    QpMixer::step(&mut *bk);
                }
            }

            // Learn the weights.
            let goal = _mm256_and_si256(ones, set(1 << 12));
            let mut errs = Lanes([0i32; 8]);
            _mm256_store_si256(
                errs.0.as_mut_ptr() as *mut __m256i,
                _mm256_srai_epi32::<1>(_mm256_sub_epi32(goal, _mm256_srli_epi32::<4>(mix))),
            );
            for j in 0..8 {
                let w = weights.add(c0(j)) as *mut __m256i;
                let x = _mm256_load_si256(inputs.bits[j].as_ptr() as *const __m256i);
                let step = _mm256_mulhrs_epi16(x, _mm256_set1_epi16(errs.0[j] as i16));
                _mm256_store_si256(w, _mm256_adds_epi16(_mm256_load_si256(w), step));
            }

            // Learn the cells of the APMs: `learn_apm`.
            let learn = |cells| {
                let v = _mm256_xor_si256(cells, ones);
                let less = _mm256_srli_epi16::<6>(_mm256_avg_epu16(v, _mm256_set1_epi16(126)));
                _mm256_xor_si256(_mm256_sub_epi16(v, less), ones)
            };
            let (mut at1, mut to1, mut to2) = (Lanes([0u32; 8]), Lanes([0u32; 8]), Lanes([0u32; 8]));
            _mm256_store_si256(at1.0.as_mut_ptr() as *mut __m256i, cell1);
            _mm256_store_si256(to1.0.as_mut_ptr() as *mut __m256i, learn(cells1));
            _mm256_store_si256(to2.0.as_mut_ptr() as *mut __m256i, learn(cells2));
            for j in 0..8 {
                let at = at1.0[j] as usize;
                (apm1.add(at) as *mut u32).write_unaligned(to1.0[j]);
                (apm2.add(at) as *mut u32).write_unaligned(to2.0[j]);
            }
        }
    }
}

/// Encodes `src`. Nothing the states learn depends on the mixers: the inputs of [`BATCH`] bytes come
/// first, then their bits are mixed.
///
/// # Safety
/// `m` must be new, with its blend, on `src`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn encode(mut m: Level3, src: &[u8], enc: &mut Encoder) {
    let mut near = Near::new(&m);
    let table = Buckets::new(&m);
    let mut void = Line::VOID;
    // SAFETY: the first bucket of the line.
    let void = unsafe { (&raw mut void as *mut u8).add(3) };
    let (o1, o1p, apm2) = (m.o1.as_mut_ptr(), m.o1p.as_mut_ptr(), m.back.apm2.t);
    let mut batch = [Inputs { bits: [[0; 16]; 8], row2: 0, byte: 0 }; BATCH];
    // SAFETY: as in `decode`; the bytes of `src` are at `m.buf`.
    unsafe {
        let mut cx = Contexts::look_up(&table.places(&m.hkey), void);
        let nib = |at: usize| src.get(at).map_or(0, |b| b >> 4) as usize;
        let mut low = table.low_places(&m.hkey, nib(0));
        for (b, chunk) in src.chunks(BATCH).enumerate() {
            for (i, (&byte, to)) in chunk.iter().zip(&mut batch).enumerate() {
                near.open(&cx, 4);
                let c1 = (m.c4 & 255) as usize;
                let (o1, o1p) = (o1.add(c1 << 8), o1p.add(c1 << 8));
                to.byte = byte;
                to.row2 = (((c1 << 8) ^ (((m.c4 >> 8) & 0xf0) << 4) as usize) & m.apm2_mask) as u32;
                // The look-ups of the next byte start now.
                let keys = m.peek_keys(byte);
                let places = table.places(&keys);
                let mm_h = m.mm.prep_prefetch(m.buf, m.pos + 1);
                let next_low = table.low_places(&keys, nib(b * BATCH + i + 1));

                let whole = 256 | byte as usize;
                let (next, stretch) = (near.next.as_ptr(), near.stretch.as_ptr());
                for (j, to) in to.bits.iter_mut().enumerate() {
                    let c0 = whole >> (8 - j);
                    let y = (whole >> (7 - j)) & 1;
                    let o0 = &raw mut m.o0[c0 & 255];
                    to[0] = learn_state(&mut m.sm[0], next, stretch, o0, o0, y);
                    to[1] = learn_state(&mut m.sm[1], next, stretch, o1.add(c0), o1.add(c0), y);
                    let p = *o1p.add(c0);
                    *o1p.add(c0) = learn_value::<5>(p, y);
                    let alone = *stretch.add((p >> 4) as usize) as u16;
                    (to.as_mut_ptr().add(8) as *mut u64).write_unaligned(alone as u64 | 256 << 16);
                }
                // The bits the byte the match model expects has a say in.
                let guess = m.mm.ebyte as usize;
                let told = (((guess ^ whole) as u32).leading_zeros() - 23).min(8) as usize;
                for (j, to) in to.bits[..told].iter_mut().enumerate() {
                    let bit = (guess >> (7 - j)) & 1;
                    let cell = &mut near.guess[(m.mm.ctx_base as usize | bit) & 255];
                    to[10] = near.stretch[(*cell >> 4) as usize];
                    to[11] = if bit != 0 { m.mm.kl } else { -m.mm.kl };
                    *cell = learn_value::<6>(*cell, (whole >> (7 - j)) & 1);
                }

                learn_nibble(&mut m, table, &mut near, &mut cx, &mut to.bits[..4], byte, 4);
                cx.look_up_low(&low);
                near.open(&cx, 0);
                learn_nibble(&mut m, table, &mut near, &mut cx, &mut to.bits[4..], byte, 0);

                m.push_history(byte);
                cx.learn_runs(byte);
                m.hkey = keys;
                m.move_match(mm_h);
                cx = Contexts::look_up(&places, void);
                low = next_low;
            }
            code(&mut near, apm2, &batch[..chunk.len()], enc);
        }
    }
    enc.flush();
}
