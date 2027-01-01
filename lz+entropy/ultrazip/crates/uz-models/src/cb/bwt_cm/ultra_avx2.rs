//! AVX2 form of the ultra coder: the encoder and the decoder share one bit step.
//!
//! It computes the same integers as the scalar code, which the format depends on, with a layout made
//! for vectors: the three frequency trees are interleaved, the visit count of a mixer lives in a slot
//! of its weights that has no input, and the seven bit-history maps of a bit are updated together.
//!
//! The trees and the Fixed-Share weights do not change within a byte. So their part of the inputs is
//! ready before a bit needs it: the encoder, which knows the byte, computes its eight bits at once,
//! and the decoder computes both children of a node while it decodes the bit that picks one.

use core::arch::x86_64::*;

use uz_kernels::simd::reduce::{hsum3_i32x8, hsum4_i32x8};

use super::super::qlfc::{
    BinDec, BinEnc, LogitTables, Mix4, Prob15, ilog2, logit_tables, mtf_find_avx2, mtf_move_to_front_avx2,
    quant_rank, quant_run, scan_run_avx2,
};
use super::{
    RECIP_TABLE, Row256, StateMap, hash_o2, hash_o3, hash_rep3, mtf_bitplanes32_avx2, mtf_qrank, prefetch_t0,
    state_table,
};

/// Visits are stored as `VIS0 + visits`: the saturating add of the weights stops them at 8192.
const VIS0: i16 = i16::MAX - 8192;

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Weights([i16; 16]);

const W0: Weights = {
    let mut w = [256i16; 16];
    w[15] = VIS0;
    Weights(w)
};

/// The fast, medium and slow `ExpTree`, node by node. The fourth lane stays 0.
#[repr(C, align(64))]
struct Trees {
    t: [[u32; 4]; 512],
    inc: [u32; 4],
}

#[repr(C, align(64))]
struct Model {
    trees: Trees,
    sm: [[u32; 256]; 7],
    rep_sm: [[u32; 256]; 7],
    /// Fixed-Share weights of each bit position, fast then slow: `w | (32768 - w) << 16`.
    fs: [[u32; 2]; 8],
    mix0: [Weights; 256],
    mix1: [[Weights; 16]; 8],
    mix2: [Weights; 64],
    rep_mix0: [Weights; 16],
    rep_mix1: [Weights; 256],
    mtf_hint: [[[u8; 4]; 8]; 64],
    apm1: [[u16; 33]; 256],
    apm2: [[u16; 33]; 128],
    rep_apm1: [[u16; 33]; 64],
    rep_apm2: [[u16; 33]; 256],
    rexp_apm: [[u16; 33]; 64],
    mtf: [u8; 256],
    rep_sym: [[u8; 4]; 256],
    rep_loc: [[[u8; 16]; 4]; 8],
    rep_c1_rh: [[u8; 8]; 256],
    rep_c1_rk: [[u8; 8]; 256],
    rep_rh8: [[u8; 256]; 4],
    rexp_loc: [[Prob15; 31]; 4],
    rexp_sym: [[Prob15; 8]; 256],
    rexp_rk: [[Prob15; 8]; 8],
    rexp_mix: [Mix4; 16],
    rexp_pair: [[Prob15; 8]; 4096],
    rmant: [[[[Prob15; 2]; 31]; 31]; 4],
    o1: [Row256; 256],
    o1_run: [Row256; 1024],
    skip1: [Row256; 256],
    skip2: [Row256; 256],
    rep_pair: [u8; 65536],
    rep_triple: [u8; 131072],
    o2: [Row256; 8192],
    o3: [Row256; 16384],
}

/// `slice::fill`, once in the program for each type: a model has many tables, filled only once.
#[cold]
#[inline(never)]
fn fill<T: Copy>(to: &mut [T], v: T) {
    to.fill(v);
}

impl Model {
    fn new(lt: &LogitTables) -> Box<Self> {
        let layout = std::alloc::Layout::new::<Self>();
        // SAFETY: the layout is not empty; every field is an array of integers, valid when zero.
        let mut m = unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut Self;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(p)
        };
        let sm = StateMap::new().t;
        m.trees.inc = [256, 256, 256, 0];
        fill(&mut m.sm, sm);
        fill(&mut m.rep_sm, sm);
        m.fs = [[16384 | 16384 << 16; 2]; 8];
        fill(&mut m.mix0, W0);
        fill(m.mix1.as_flattened_mut(), W0);
        fill(&mut m.mix2, W0);
        fill(&mut m.rep_mix0, W0);
        fill(&mut m.rep_mix1, W0);
        let row: [u16; 33] = core::array::from_fn(|b| lt.squash15((b as i32 - 16) * 128) as u16);
        fill(&mut m.apm1, row);
        fill(&mut m.apm2, row);
        fill(&mut m.rep_apm1, row);
        fill(&mut m.rep_apm2, row);
        fill(&mut m.rexp_apm, row);
        m.mtf = core::array::from_fn(|i| i as u8);
        let half = Prob15::default();
        fill(m.rexp_loc.as_flattened_mut(), half);
        fill(m.rexp_sym.as_flattened_mut(), half);
        fill(m.rexp_rk.as_flattened_mut(), half);
        fill(m.rexp_pair.as_flattened_mut(), half);
        fill(m.rmant.as_flattened_mut().as_flattened_mut().as_flattened_mut(), half);
        m.rexp_mix = [Mix4::default(); 16];
        m
    }
}

impl Trees {
    /// `ExpTree::rescale` of the trees in `mask`.
    #[cold]
    #[inline(never)]
    fn rescale(&mut self, mask: i32) {
        for k in (0..3).filter(|k| mask >> k & 1 != 0) {
            for v in &mut self.t[256..] {
                v[k] >>= 12;
            }
            for i in (1..256).rev() {
                self.t[i][k] = self.t[i * 2][k] + self.t[i * 2 + 1][k];
            }
            self.inc[k] = (self.inc[k] >> 12).max(256);
        }
    }

    /// `ExpTree::add` on the three trees, each with its own multiplier.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn add(&mut self, c: u8, mult: __m128i) {
        // SAFETY: nodes are `(256 + c) >> 0..=8`, in `1..512`; every row is 16 bytes, aligned.
        unsafe {
            let mut inc = _mm_load_si128(self.inc.as_ptr() as *const __m128i);
            let mut delta = _mm_mullo_epi32(inc, mult);
            let root = _mm_load_si128(self.t[1].as_ptr() as *const __m128i);
            let full = _mm_cmpgt_epi32(_mm_add_epi32(root, delta), _mm_set1_epi32((1 << 28) - 1));
            if _mm_testz_si128(full, full) == 0 {
                self.rescale(_mm_movemask_ps(_mm_castsi128_ps(full)));
                inc = _mm_load_si128(self.inc.as_ptr() as *const __m128i);
                delta = _mm_mullo_epi32(inc, mult);
            }
            let t = self.t.as_mut_ptr() as *mut __m128i;
            let leaf = 256 + c as usize;
            macro_rules! up {
                ($($s:literal)*) => { $( {
                    let p = t.add(leaf >> $s);
                    _mm_store_si128(p, _mm_add_epi32(_mm_load_si128(p), delta));
                } )* };
            }
            up!(0 1 2 3 4 5 6 7 8);
            let step = _mm_srlv_epi32(inc, _mm_setr_epi32(3, 6, 9, 31));
            inc = _mm_add_epi32(inc, _mm_max_epu32(step, _mm_setr_epi32(1, 1, 1, 0)));
            _mm_store_si128(self.inc.as_mut_ptr() as *mut __m128i, inc);
            let big = _mm_cmpgt_epi32(inc, _mm_set1_epi32((1 << 22) - 1));
            if _mm_testz_si128(big, big) == 0 {
                self.rescale(_mm_movemask_ps(_mm_castsi128_ps(big)));
            }
        }
    }
}

/// `fast_prob15` of the first three lanes, for `num <= den` and `den` in `2..2^31`.
#[target_feature(enable = "avx2")]
#[inline]
fn prob15x3(num: __m128i, den: __m128i) -> __m128i {
    // See `lzcnt31x8`.
    let top = _mm_andnot_si128(_mm_srli_epi32::<1>(den), den);
    let exp = _mm_srli_epi32::<23>(_mm_castps_si128(_mm_cvtepi32_ps(top)));
    let lz = _mm_sub_epi32(_mm_set1_epi32(127 + 31), exp);
    let ix = _mm_srli_epi32::<22>(_mm_sllv_epi32(den, lz));
    let nn = _mm_srli_epi32::<22>(_mm_sllv_epi32(num, lz));
    let lo = _mm_cvtsi128_si64(ix) as u64;
    let hi = _mm_extract_epi32::<2>(ix) as usize;
    // SAFETY: `& 511` keeps every index inside the 512-entry table.
    let r = unsafe {
        let at = |i: usize| *RECIP_TABLE.get_unchecked(i & 511) as i32;
        _mm_setr_epi32(at(lo as usize), at((lo >> 32) as usize), at(hi), 0)
    };
    let p = _mm_srli_epi32::<10>(_mm_mullo_epi32(nn, r));
    _mm_min_epi32(_mm_max_epi32(p, _mm_set1_epi32(1)), _mm_set1_epi32(32767))
}

/// Constants that depend on the coded bit.
#[repr(C, align(64))]
struct ByBit {
    target: [u32; 8],
    y12: [i32; 4],
    flip: [u16; 4],
    bias: [u16; 4],
}

static BY_BIT: [ByBit; 2] = [
    ByBit { target: [0; 8], y12: [0; 4], flip: [0; 4], bias: [0; 4] },
    ByBit { target: [1 << 22; 8], y12: [4096; 4], flip: [0xFFFF; 4], bias: [0x8001; 4] },
];

/// `StateMap::upd` of every lane.
#[target_feature(enable = "avx2")]
#[inline]
fn train_maps(e: __m256i, by: &ByBit) -> __m256i {
    let n = _mm256_and_si256(e, _mm256_set1_epi32(255));
    // `DT_TABLE[n] = floor(65536 / (n + 1.5))`, exact in `f32` for the 256 counts.
    let d = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_set1_ps(65536.0),
        _mm256_add_ps(_mm256_cvtepi32_ps(n), _mm256_set1_ps(1.5)),
    ));
    // SAFETY: 32 bytes, aligned to 32.
    let target = unsafe { _mm256_load_si256(by.target.as_ptr() as *const __m256i) };
    let x = _mm256_sub_epi32(target, _mm256_srli_epi32::<10>(e));
    let even = _mm256_srli_epi64::<6>(_mm256_mul_epi32(x, d));
    let odd = _mm256_mul_epi32(_mm256_srli_epi64::<32>(x), _mm256_srli_epi64::<32>(d));
    let step = _mm256_blend_epi32::<0xAA>(even, _mm256_slli_epi64::<26>(odd));
    let step = _mm256_and_si256(step, _mm256_set1_epi32(!1023));
    // The count is the low byte: it saturates at 255.
    _mm256_add_epi32(_mm256_adds_epu8(e, _mm256_set1_epi32(1)), step)
}

/// Errors `fr_div_fast` of up to four mixers. `p` holds their 12-bit outputs.
#[target_feature(enable = "avx2")]
#[inline]
fn fisher_rao<const RECIP_TAB: bool>(p: __m128i, lam: __m128i, xn2: __m128i, by: &ByBit) -> __m128i {
    let q = _mm_madd_epi16(p, _mm_sub_epi32(_mm_set1_epi32(4096), p));
    // `q * xn2 >> 24`, a product below `2^37`.
    let even = _mm_srli_epi64::<24>(_mm_mul_epu32(q, xn2));
    let odd = _mm_slli_epi64::<8>(_mm_mul_epu32(_mm_srli_epi64::<32>(q), xn2));
    let den = _mm_add_epi32(lam, _mm_blend_epi16::<0b1100_1100>(even, odd));
    // `den` is in `3072..16384`: its `f32` is exact, bits 22..14 are `dnorm - 512`.
    let f = _mm_castps_si128(_mm_cvtepi32_ps(den));
    let shift = _mm_sub_epi32(_mm_srli_epi32::<23>(f), _mm_set1_epi32(127 + 9 - 13));
    let r = if RECIP_TAB {
        let ix = _mm_srli_epi32::<14>(f);
        let lo = _mm_cvtsi128_si64(ix) as u64;
        let hi = _mm_extract_epi32::<2>(ix) as usize;
        // SAFETY: `& 511` keeps every index inside the 512-entry `RECIP_TABLE`.
        unsafe {
            let at = |i: usize| *RECIP_TABLE.get_unchecked(i & 511) as i32;
            _mm_setr_epi32(at(lo as usize), at((lo >> 32) as usize), at(hi), 0)
        }
    } else {
        // `RECIP_TABLE`, see `recip`: the ten bits as an `f32` in `512..1024`.
        let d = _mm_or_si128(_mm_and_si128(f, _mm_set1_epi32(0x007F_C000)), _mm_set1_epi32(0x4400_0000));
        let r = _mm_cvttps_epi32(_mm_div_ps(_mm_set1_ps((1 << 25) as f32), _mm_castsi128_ps(d)));
        _mm_add_epi32(r, _mm_cmpeq_epi32(d, _mm_set1_epi32(753f32.to_bits() as i32)))
    };
    // SAFETY: 16 bytes, aligned to 16.
    let y = unsafe { _mm_load_si128(by.y12.as_ptr() as *const __m128i) };
    _mm_srav_epi32(_mm_mullo_epi32(_mm_sub_epi32(y, p), r), shift)
}

/// `fr_warmup_lam` of the stored visit counts.
#[target_feature(enable = "avx2")]
#[inline]
fn warmup(vis: __m128i) -> __m128i {
    let mid = _mm_cmpgt_epi32(vis, _mm_set1_epi32(VIS0 as i32 + 2047));
    let old = _mm_cmpeq_epi32(vis, _mm_set1_epi32(i16::MAX as i32));
    let lam = _mm_add_epi32(_mm_set1_epi32(3072), _mm_and_si128(mid, _mm_set1_epi32(3072)));
    _mm_add_epi32(lam, _mm_and_si128(old, _mm_set1_epi32(6144)))
}

/// Trains one set of weights and counts the visit.
///
/// # Safety
///
/// `w` must be valid for reads and writes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn train(w: *mut Weights, x: __m256i, err: __m256i) {
    let visit = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1);
    // SAFETY: valid by contract, and `Weights` is aligned to 32.
    unsafe {
        let v = _mm256_load_si256(w as *const __m256i);
        let step = _mm256_sub_epi16(_mm256_mulhrs_epi16(x, err), visit);
        _mm256_store_si256(w as *mut __m256i, _mm256_adds_epi16(v, step));
    }
}

/// The two cells around `bin` of a row of each APM.
///
/// # Safety
///
/// Both pointers must be valid for four bytes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn apm_cells(a: *const u16, b: *const u16) -> __m128i {
    // SAFETY: valid by contract.
    unsafe {
        _mm_setr_epi32((a as *const i32).read_unaligned(), (b as *const i32).read_unaligned(), 0, 0)
    }
}

/// Interpolated prediction between two adjacent cells, each below `2^15`.
///
/// # Safety
///
/// `at` must be valid for reads of two cells.
#[inline(always)]
unsafe fn apm_p(at: *const u16, frac: usize) -> u32 {
    // SAFETY: valid by contract.
    let (a, b) = unsafe { (*at as i32, *at.add(1) as i32) };
    ((a * 128 + (b - a) * frac as i32) >> 7) as u32
}

/// Moves the cells towards the bit by `cell * rate >> 16`: on a 1, `32768 - cell` decays instead.
#[target_feature(enable = "avx2")]
#[inline]
fn apm_train(cells: __m128i, by: &ByBit, rate: __m128i) -> __m128i {
    // SAFETY: eight readable bytes each.
    let (flip, bias) = unsafe {
        (
            _mm_loadl_epi64(by.flip.as_ptr() as *const __m128i),
            _mm_loadl_epi64(by.bias.as_ptr() as *const __m128i),
        )
    };
    let x = _mm_add_epi16(_mm_xor_si128(cells, flip), bias);
    let x = _mm_sub_epi16(x, _mm_mulhi_epu16(x, rate));
    _mm_add_epi16(_mm_xor_si128(x, flip), bias)
}

/// Where the coded bits go to or come from.
trait Coder {
    const ENCODE: bool;
    /// Codes `bit`. A decoder ignores it and returns the bit it reads.
    fn code(&mut self, bit: i32, p: u32) -> i32;
}

impl Coder for BinEnc<'_> {
    const ENCODE: bool = true;
    #[inline(always)]
    fn code(&mut self, bit: i32, p: u32) -> i32 {
        self.encode_branchless(bit, p);
        bit
    }
}

impl Coder for BinDec<'_> {
    const ENCODE: bool = false;
    #[inline(always)]
    fn code(&mut self, _: i32, p: u32) -> i32 {
        self.decode_branchless(p)
    }
}

/// `clamp(d >> 12) + 2048` of the first three lanes, and the fourth (never negative) `>> 12`.
#[target_feature(enable = "avx2")]
#[inline]
fn outputs(dots: __m128i) -> __m128i {
    let v = _mm_srai_epi32::<12>(dots);
    let v = _mm_min_epi32(v, _mm_setr_epi32(2047, 2047, 2047, i32::MAX));
    let v = _mm_max_epi32(v, _mm_setr_epi32(-2047, -2047, -2047, 0));
    _mm_add_epi32(v, _mm_setr_epi32(2048, 2048, 2048, 0))
}

/// `(sum - 3 * 2048) / 3 + 2048`, rounded like the signed division, for `sum` in `0..=3 * 4095`.
#[inline(always)]
fn mean3(sum: usize) -> usize {
    ((sum + 2 * usize::from(sum < 3 * 2048)) * 21846) >> 16
}

/// Next states of every state, by bit. `black_box` keeps LLVM from unrolling a loop that runs once
/// into 1.5 KB of code.
#[cold]
#[inline(never)]
fn build_next_states() -> [[u8; 256]; 2] {
    let st = state_table();
    let mut t = [[0u8; 256]; 2];
    let mut s = 0usize;
    while core::hint::black_box(s) < 256 {
        t[0][s] = st.ns[s][0];
        t[1][s] = st.ns[s][1];
        s += 1;
    }
    t
}

/// Next states of every state: `ns[0][s]` on a 0, `ns[1][s]` on a 1.
fn next_states() -> &'static [[u8; 256]; 2] {
    static T: std::sync::OnceLock<[[u8; 256]; 2]> = std::sync::OnceLock::new();
    T.get_or_init(build_next_states)
}

/// Long run-length fill, kept out of the hot loop so short runs never call `memset`.
///
/// # Safety
///
/// `dst[..len]` must be valid for writes.
#[cold]
#[inline(never)]
unsafe fn write_run_long(dst: *mut u8, val: u8, len: usize) {
    // SAFETY: valid by contract.
    unsafe { dst.write_bytes(val, len) };
}

/// Fills `dst[..len]` with `val` (`len >= 1`) without touching bytes past `len`.
///
/// # Safety
///
/// `dst[..len]` must be valid for writes and `len >= 1`.
#[inline(always)]
unsafe fn write_run(dst: *mut u8, val: u8, len: usize) {
    // SAFETY: valid by contract; every write stays inside `dst[..len]`.
    unsafe {
        if len == 1 {
            *dst = val;
        } else if len <= 4 {
            let w = u16::from_ne_bytes([val, val]);
            dst.cast::<u16>().write_unaligned(w);
            dst.add(len - 2).cast::<u16>().write_unaligned(w);
        } else if len <= 8 {
            let d = u32::from_ne_bytes([val; 4]);
            dst.cast::<u32>().write_unaligned(d);
            dst.add(len - 4).cast::<u32>().write_unaligned(d);
        } else {
            write_run_long(dst, val, len);
        }
    }
}

/// `maps[k][s[k]]` for the seven maps.
#[target_feature(enable = "avx2")]
#[inline]
fn load_maps(maps: &[[u32; 256]; 7], s: &[u8; 7]) -> __m256i {
    let at = |k: usize| maps[k][s[k] as usize] as i32;
    _mm256_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(6), 0)
}

#[target_feature(enable = "avx2")]
#[inline]
fn store_maps(maps: &mut [[u32; 256]; 7], s: &[u8; 7], e: __m256i) {
    let (lo, hi) = (_mm256_castsi256_si128(e), _mm256_extracti128_si256::<1>(e));
    maps[0][s[0] as usize] = _mm_cvtsi128_si32(lo) as u32;
    maps[1][s[1] as usize] = _mm_extract_epi32::<1>(lo) as u32;
    maps[2][s[2] as usize] = _mm_extract_epi32::<2>(lo) as u32;
    maps[3][s[3] as usize] = _mm_extract_epi32::<3>(lo) as u32;
    maps[4][s[4] as usize] = _mm_cvtsi128_si32(hi) as u32;
    maps[5][s[5] as usize] = _mm_extract_epi32::<1>(hi) as u32;
    maps[6][s[6] as usize] = _mm_extract_epi32::<2>(hi) as u32;
}

/// Mixer inputs: the seven stretched maps, 256, then `rest`.
#[target_feature(enable = "avx2")]
#[inline]
fn inputs(lt: &LogitTables, maps: &[[u32; 256]; 7], s: &[u8; 7], rest: __m128i) -> __m256i {
    let at = |k: usize| lt.stretch_tab[(maps[k][s[k] as usize] >> 20) as usize] as i32;
    // Two short chains of inserts instead of a long one.
    let a = _mm_cvtsi32_si128(at(0) & 0xFFFF);
    let a = _mm_insert_epi16::<1>(a, at(1));
    let a = _mm_insert_epi16::<2>(a, at(2));
    let a = _mm_insert_epi16::<3>(a, at(3));
    let b = _mm_cvtsi32_si128(256 << 16 | at(4) & 0xFFFF);
    let b = _mm_insert_epi16::<2>(b, at(5));
    let b = _mm_insert_epi16::<3>(b, at(6));
    let lo = _mm_unpacklo_epi64(a, b);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), rest)
}

/// `leading_zeros` of each lane, for lanes in `1..2^31`.
///
/// The exponent of the lane as an `f32` is the position of its top bit, unless rounding to 24
/// bits carries into the next power of two. Clearing the bit below the top one rules that out:
/// a lane in `2^k..2^(k+1)` becomes a value in `2^k..=1.5 * 2^k`.
#[target_feature(enable = "avx2")]
#[inline]
fn lzcnt31x8(x: __m256i) -> __m256i {
    let top = _mm256_andnot_si256(_mm256_srli_epi32::<1>(x), x);
    let exp = _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(top)));
    _mm256_sub_epi32(_mm256_set1_epi32(127 + 31), exp)
}

/// `RECIP_TABLE[d - 512]` of each lane, `d` in `512..1024`.
#[target_feature(enable = "avx2")]
#[inline]
fn recip(d: __m256i) -> __m256i {
    // `2^25 / d` in `f32` rounds up to the next integer for one `d` only: 753 divides `2^25 + 1`.
    let q = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_set1_ps((1 << 25) as f32), _mm256_cvtepi32_ps(d)));
    _mm256_add_epi32(q, _mm256_cmpeq_epi32(d, _mm256_set1_epi32(753)))
}

/// `fast_prob15` of each lane, for `num <= den` and `den` in `2..2^31`.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn prob15x8(num: __m256i, den: __m256i) -> __m256i {
    let lz = lzcnt31x8(den);
    let dnorm = _mm256_srli_epi32::<22>(_mm256_sllv_epi32(den, lz));
    let nnorm = _mm256_srli_epi32::<22>(_mm256_sllv_epi32(num, lz));
    let p = _mm256_srli_epi32::<10>(_mm256_mullo_epi32(nnorm, recip(dnorm)));
    _mm256_min_epi32(_mm256_max_epi32(p, _mm256_set1_epi32(1)), _mm256_set1_epi32(32767))
}

/// Tree inputs of eight nodes: stretch-table indices (fast, medium, slow, -, both mixtures), and the
/// pair of experts of the Fixed-Share step, twice.
#[repr(C, align(32))]
struct Nodes {
    ix: [[u16; 8]; 8],
    pair: [[u64; 2]; 8],
}

/// Fills the rows `2 * two` and `2 * two + 1` of `out`, one per 128-bit half: `all` counts, `ones` of
/// them under the 1 child.
#[target_feature(enable = "avx2")]
#[inline]
fn node_inputs(all: __m256i, ones: __m256i, sm: __m256i, fs: __m256i, out: &mut Nodes, two: usize) {
    assert!(two < 4);
    let p = prob15x8(_mm256_add_epi32(ones, sm), _mm256_add_epi32(all, _mm256_add_epi32(sm, sm)));
    let pair = _mm256_shuffle_epi8(p, _mm256_set1_epi64x(0x0908_0100_0908_0100));
    let shares = _mm256_srli_epi32::<15>(_mm256_madd_epi16(fs, pair));
    let ix = _mm256_srli_epi16::<3>(_mm256_packus_epi32(p, shares));
    // SAFETY: `two < 4`, and each pair of rows is 32 bytes, aligned to 32.
    unsafe {
        _mm256_store_si256((out.ix.as_mut_ptr() as *mut __m256i).add(two), ix);
        _mm256_store_si256((out.pair.as_mut_ptr() as *mut __m256i).add(two), pair);
    }
}

/// Fixed-Share weights after the byte. `pairs` holds the two experts of each bit, twice.
#[target_feature(enable = "avx2")]
#[inline]
fn train_shares(fs: &mut [[u32; 2]; 8], pairs: [__m256i; 2], c1: u8, target: u8) {
    let bits = _mm256_set1_epi32(target as i32);
    // The last bit is not coded when all the others match `c1`: its weights stay.
    let coded = if (c1 ^ target) < 2 { 7 } else { 8 };
    let last = fs[7];
    for (half, mask) in [_mm256_setr_epi32(128, 128, 64, 64, 32, 32, 16, 16), _mm256_setr_epi32(8, 8, 4, 4, 2, 2, 1, 1)]
        .into_iter()
        .enumerate()
    {
        // SAFETY: `half <= 1`: 32 bytes of each 64-byte array.
        unsafe {
            let at = fs.as_mut_ptr().add(4 * half) as *mut __m256i;
            let w = _mm256_loadu_si256(at);
            let ps = pairs[half];
            // Likelihood of the bit under both experts: `p` for a 1, `32768 - p` for a 0.
            let ones = _mm256_cmpeq_epi32(_mm256_and_si256(bits, mask), mask);
            let lk = _mm256_blendv_epi8(_mm256_sub_epi16(_mm256_set1_epi16(i16::MIN), ps), ps, ones);
            let lk0 = _mm256_and_si256(lk, _mm256_set1_epi32(0xFFFF));
            let post = prob15x8(_mm256_madd_epi16(w, lk0), _mm256_madd_epi16(w, lk));
            // `(post * 31 + 16384) >> 5` and `(post * 255 + 16384) >> 8`.
            let rate = _mm256_set1_epi64x(8 << 32 | 5);
            let n = _mm256_sub_epi32(_mm256_sllv_epi32(post, rate), post);
            let n = _mm256_srlv_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(16384)), rate);
            let rest = _mm256_sub_epi32(_mm256_set1_epi32(32768), n);
            _mm256_storeu_si256(at, _mm256_or_si256(n, _mm256_slli_epi32::<16>(rest)));
        }
    }
    if coded == 7 {
        fs[7] = last;
    }
}

/// See `bwt_cm_ultra_encode`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(super) fn encode(l: &[u8], out: &mut Vec<u8>) {
    if !l.is_empty() {
        let mut enc = BinEnc::new(out);
        // SAFETY: this function has the features, and an encoder only reads the `l.len()` bytes.
        unsafe { code(&mut enc, l.as_ptr().cast_mut(), l.len()) };
        enc.flush();
    }
}

/// See `bwt_cm_ultra_decode`.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
pub(super) fn decode(inp: &[u8], l: &mut [u8]) -> bool {
    if l.is_empty() {
        return true;
    }
    if inp.len() < 4 {
        return false;
    }
    // SAFETY: this function has the features, and `l` is not empty.
    unsafe { code(&mut BinDec::new(inp), l.as_mut_ptr(), l.len()) }
}

/// Codes `lp[..n]`: reads it when `C` encodes, writes it when `C` decodes. Returns `false` if a run
/// is longer than what is left.
///
/// # Safety
///
/// The CPU must have AVX2, BMI1, BMI2 and LZCNT. `lp` must be valid for reads of `n >= 1` bytes, and
/// for writes if `C` decodes.
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn code<C: Coder>(cd: &mut C, lp: *mut u8, n: usize) -> bool {
    let lt = logit_tables();
    let ns = next_states();
    let stretch = |i: u64| lt.stretch_tab[(i & 4095) as usize] as i32;
    let mut m = Model::new(lt);
    let m = &mut *m;
    let one3 = _mm_setr_epi32(1, 1, 1, 0);
    let rate_nr = _mm_set1_epi16(1 << 10);
    let rate_rep = _mm_setr_epi16(1 << 10, 1 << 10, 1 << 9, 1 << 9, 0, 0, 0, 0);

    {
        // SAFETY: `n >= 1`.
        let first = if C::ENCODE { unsafe { *lp } } else { 0 };
        let mut c0 = 0u8;
        for b in (0..8).rev() {
            c0 = (c0 << 1) | cd.code(((first >> b) & 1) as i32, 16384) as u8;
        }
        if !C::ENCODE {
            // SAFETY: `n >= 1`, and a decoder may write.
            unsafe { *lp = c0 };
        }
        m.mtf.copy_within(0..c0 as usize, 1);
        m.mtf[0] = c0;
        m.trees.add(c0, one3);
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;
    let mut nodes = Nodes { ix: [[0; 8]; 8], pair: [[1 << 32 | 1; 2]; 8] };
    // Decoder: the experts of each bit. They stay above 0, also those of a last bit that is not coded:
    // `train_shares` divides by their sum.
    let mut pairs = [1u64 << 32 | 1; 8];

    while i < n {
        let c1 = m.mtf[0];
        let c2 = m.mtf[1];
        let c3 = m.mtf[2];
        let o2_row = m.o2[hash_o2(c1, c2 as usize)].0.as_mut_ptr();
        let o3_row = m.o3[hash_o3(c1, c2 as usize, c3 as usize)].0.as_mut_ptr();
        if !C::ENCODE {
            prefetch_t0(o2_row);
            prefetch_t0(o2_row.wrapping_add(64));
            prefetch_t0(o3_row);
            prefetch_t0(o3_row.wrapping_add(64));
        }
        for row in [&m.o1[c1 as usize], &m.skip1[c2 as usize], &m.skip2[c3 as usize]] {
            prefetch_t0(row.0.as_ptr());
            prefetch_t0(row.0.as_ptr().wrapping_add(64));
        }
        let mut run = 0;
        if C::ENCODE {
            // SAFETY: `i < n` and `lp[..n]` is readable.
            run = unsafe { scan_run_avx2(lp, i, n.min(i.saturating_add(0x7FFF_FFFF)), c1) };
        }

        // ---- Does the last symbol repeat? ----
        // SAFETY: `c1`/`c2`/`c3` are bytes, `prev_run_q <= 3`, `prev_rank_q <= 7`; the histories are
        // masked to the row lengths, so every pointer is inside its table. APM rows have 33 cells and
        // `bin <= 31`. Rows and tables are aligned as their types say.
        let is_rep = unsafe {
            let rh = (rep_hist & 15) as usize;
            let hist: [*mut u8; 7] = [
                m.rep_sym.as_mut_ptr().add(c1 as usize).cast::<u8>().add(prev_run_q),
                m.rep_loc.as_mut_ptr().add(prev_rank_q).cast::<u8>().add(prev_run_q << 4 | rh),
                m.rep_pair.as_mut_ptr().add((c1 as usize) << 8 | c2 as usize),
                m.rep_triple.as_mut_ptr().add(hash_rep3(c1, c2, c3)),
                m.rep_c1_rh.as_mut_ptr().add(c1 as usize).cast::<u8>().add((rep_hist & 7) as usize),
                m.rep_c1_rk.as_mut_ptr().add(c1 as usize).cast::<u8>().add(prev_rank_q),
                m.rep_rh8.as_mut_ptr().add(prev_run_q).cast::<u8>().add((rep_hist & 255) as usize),
            ];
            let s = [*hist[0], *hist[1], *hist[2], *hist[3], *hist[4], *hist[5], *hist[6]];
            let t = m.trees.t.as_ptr() as *const __m128i;
            let inc = _mm_load_si128(m.trees.inc.as_ptr() as *const __m128i);
            let sm = _mm_add_epi32(_mm_srli_epi32::<1>(inc), _mm_set1_epi32(1));
            let num = _mm_add_epi32(_mm_load_si128(t.add(256 + c1 as usize)), sm);
            let den = _mm_add_epi32(_mm_load_si128(t.add(1)), _mm_slli_epi32::<8>(sm));
            let ix = _mm_srli_epi32::<3>(prob15x3(num, den));
            let lo = _mm_cvtsi128_si64(ix) as u64;
            let rest = _mm_insert_epi16::<0>(_mm_setzero_si128(), stretch(lo));
            let rest = _mm_insert_epi16::<1>(rest, stretch(lo >> 32));
            let rest = _mm_insert_epi16::<2>(rest, stretch(_mm_extract_epi32::<2>(ix) as u64));
            let e = load_maps(&m.rep_sm, &s);
            let x = inputs(lt, &m.rep_sm, &s, rest);
            // The encoder knows the bit: it trains at once, the decoder at the end.
            macro_rules! train_states {
                ($b:expr) => {{
                    let b = $b;
                    store_maps(&mut m.rep_sm, &s, train_maps(e, BY_BIT.get_unchecked(b)));
                    let nst = &ns[b];
                    for (p, s) in hist.into_iter().zip(s) {
                        *p = nst[s as usize];
                    }
                }};
            }
            if C::ENCODE {
                train_states!(usize::from(run > 0));
            }

            let mx0 = m.rep_mix0.as_mut_ptr().add((prev_run_q << 2) | prev_rank_q.min(3));
            let mx1 = m.rep_mix1.as_mut_ptr().add(c1 as usize);
            let (d0, d1, xn2) = hsum3_i32x8(
                _mm256_madd_epi16(x, _mm256_load_si256(mx0 as *const __m256i)),
                _mm256_madd_epi16(x, _mm256_load_si256(mx1 as *const __m256i)),
                _mm256_madd_epi16(x, x),
            );
            let st0 = ((d0 >> 12).clamp(-2047, 2047) + 2048) as usize;
            let st1 = ((d1 >> 12).clamp(-2047, 2047) + 2048) as usize;
            let pos = (st0 + st1) >> 1;
            let squash = lt.squash_tab.as_ptr();
            let bin = pos >> 7;
            let a1 = m.rep_apm1.as_mut_ptr().add((prev_run_q << 4) | rh).cast::<u16>().add(bin);
            let a2 = m.rep_apm2.as_mut_ptr().add(c1 as usize).cast::<u16>().add(bin);
            let p = (*squash.add(pos) as u32 + 2 * apm_p(a1, pos & 127) + apm_p(a2, pos & 127)) >> 2;
            let is_rep = cd.code(i32::from(run > 0), p);

            let by = BY_BIT.get_unchecked(is_rep as usize);
            let ps = _mm_setr_epi32(*squash.add(st0) as i32, *squash.add(st1) as i32, 0, 0);
            let vis = _mm_setr_epi32((*mx0).0[15] as i32, (*mx1).0[15] as i32, 0, 0);
            let err = if C::ENCODE {
                fisher_rao::<false>(_mm_srli_epi32::<3>(ps), warmup(vis), _mm_set1_epi32(xn2 >> 12), by)
            } else {
                fisher_rao::<true>(_mm_srli_epi32::<3>(ps), warmup(vis), _mm_set1_epi32(xn2 >> 12), by)
            };
            train(mx0, x, _mm256_broadcastw_epi16(err));
            train(mx1, x, _mm256_broadcastw_epi16(_mm_srli_si128::<4>(err)));
            let cells = apm_train(apm_cells(a1, a2), by, rate_rep);
            (a1 as *mut i32).write_unaligned(_mm_cvtsi128_si32(cells));
            (a2 as *mut i32).write_unaligned(_mm_extract_epi32::<1>(cells));
            if !C::ENCODE {
                train_states!(is_rep as usize);
            }
            is_rep
        };
        rep_hist = (rep_hist << 1) | is_rep as u32;

        // ---- Run length ----
        prev_run_q = if is_rep == 0 {
            0
        } else {
            let len = if C::ENCODE { ilog2(run).min(30) } else { 0 };
            let mut e = 0usize;
            // SAFETY: `prev_run_q <= 3`, `prev_rank_q <= 7`, `pair_h <= 4095`, `e <= 30`, `kk <= 7`,
            // the mixer index `<= 15`, `b < e` and `pbit <= 1` are inside the tables.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c1 as usize);
                let pair_h = (((c1 as u32) * 131) ^ ((c2 as u32) * 37)) as usize & 4095;
                let rpair_row = m.rexp_pair.get_unchecked_mut(pair_h);
                let rrk_row = m.rexp_rk.get_unchecked_mut(prev_rank_q);
                let prq_gt1 = usize::from(prev_run_q > 1);
                let rk_gt1 = usize::from(prev_rank_q > 1);
                let squash = lt.squash_tab.as_ptr();
                while e < 30 {
                    let kk = e.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(e).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let x2 = lt.stretch15(rpair_row.get_unchecked(kk).get());
                    let x3 = lt.stretch15(rrk_row.get_unchecked(kk).get());
                    let mx = m.rexp_mix.get_unchecked_mut((kk << 1) | prq_gt1);
                    let lg = mx.mix(x0, x1, x2, x3);
                    let pos = (lg + 2048) as usize;
                    let pe = *squash.add(pos) as u32;
                    let ra = m
                        .rexp_apm
                        .as_mut_ptr()
                        .add((kk << 3) | (prev_run_q << 1) | rk_gt1)
                        .cast::<u16>()
                        .add(pos >> 7);
                    let pa = apm_p(ra, pos & 127);
                    let bit = cd.code(i32::from(e < len), (pe + pa * 3) >> 2);
                    let by = BY_BIT.get_unchecked(bit as usize);
                    let cells =
                        apm_train(_mm_cvtsi32_si128((ra as *const i32).read_unaligned()), by, rate_nr);
                    (ra as *mut i32).write_unaligned(_mm_cvtsi128_si32(cells));
                    mx.upd_sse41(x0, x1, x2, x3, bit, pe, 19);
                    rexp_row.get_unchecked_mut(e).upd(bit, 4);
                    rsym_row.get_unchecked_mut(kk).upd(bit, 5);
                    rpair_row.get_unchecked_mut(kk).upd(bit, 5);
                    rrk_row.get_unchecked_mut(kk).upd(bit, 5);
                    if bit == 0 {
                        break;
                    }
                    e += 1;
                }
                let rm_row = m.rmant.get_unchecked_mut(prev_run_q).get_unchecked_mut(e);
                let mut got = 1u32;
                let mut pbit = 0usize;
                for b in (0..e).rev() {
                    let pm = rm_row.get_unchecked_mut(b).get_unchecked_mut(pbit);
                    let bit = cd.code(((run >> b) & 1) as i32, pm.get());
                    pm.upd(bit, 5);
                    got = (got << 1) | bit as u32;
                    pbit = bit as usize;
                }
                if !C::ENCODE {
                    run = got;
                    if run as usize > n - i {
                        return false;
                    }
                    write_run(lp.add(i), c1, run as usize);
                }
            }
            m.trees.add(c1, _mm_min_epu32(_mm_set1_epi32(run as i32), _mm_setr_epi32(6, 12, 24, 0)));
            i += run as usize;
            if i >= n {
                break;
            }
            quant_run(run)
        };

        // ---- The next symbol, which is not `c1` ----
        // SAFETY: `i < n`.
        let known = if C::ENCODE { unsafe { *lp.add(i) } } else { 0 };
        let rows: [*mut u8; 6] = [
            m.o1[c1 as usize].0.as_mut_ptr(),
            m.o1_run[((c1 as usize) << 2) | (prev_run_q & 3)].0.as_mut_ptr(),
            m.skip1[c2 as usize].0.as_mut_ptr(),
            m.skip2[c3 as usize].0.as_mut_ptr(),
            o2_row,
            o3_row,
        ];
        prefetch_t0(rows[1]);
        prefetch_t0(rows[1].wrapping_add(64));

        if C::ENCODE {
            // Prefetch bit-7 cache line of current rows upfront (avoids `if bpos == 0` in the bit loop).
            let off = 128 + (known >> 1) as usize;
            for row in &rows {
                prefetch_t0(row.wrapping_add(off));
            }
            // The three last symbols of the next step: its large rows are fetched one symbol early.
            let third = if known == c2 { c3 } else { c2 };
            let o2p = m.o2[hash_o2(known, c1 as usize)].0.as_ptr();
            let o3p = m.o3[hash_o3(known, c1 as usize, third as usize)].0.as_ptr();
            prefetch_t0(o2p);
            prefetch_t0(o2p.wrapping_add(64));
            prefetch_t0(o3p);
            prefetch_t0(o3p.wrapping_add(64));
        }

        let mut bmasks = [0u32; 8];
        mtf_bitplanes32_avx2(&m.mtf, &mut bmasks);
        let mut alive = u32::MAX;
        let mut c0 = 1usize;
        // SAFETY: `c0 < 256` at the top of the loop, `bpos < 8`, `hctx < 64`, `row < 128` and
        // `bin <= 31` (APM rows have 33 cells). States and table indices are bytes or masked. Rows and
        // tables are aligned as their types say.
        unsafe {
            let t = m.trees.t.as_ptr() as *const __m128i;
            // What `c1` takes from the counts of two sibling nodes: nothing once a bit differs from
            // its own, else its count from the sibling it is under.
            let leaf = _mm256_zextsi128_si256(_mm_load_si128(t.add(256 + c1 as usize)));
            let drop = [
                _mm256_setzero_si256(),
                leaf,
                _mm256_permute2x128_si256::<0x01>(leaf, leaf),
                _mm256_permute2x128_si256::<0x00>(leaf, leaf),
            ];
            let mut eq = 1usize;
            let mut inc = _mm256_broadcastsi128_si256(_mm_load_si128(m.trees.inc.as_ptr() as *const __m128i));
            // Inputs of the two children of `parent`, at bit `bpos`. `under`: 0 if `c1` is under
            // neither, else 1 or 2. The children of 0 are 0, which no bit uses, and the root.
            macro_rules! look_ahead {
                ($parent:expr, $bpos:expr, $under:expr) => {{
                    let (v, bpos, under) = (2 * $parent, $bpos, $under);
                    inc = _mm256_srli_epi32::<1>(inc);
                    let all = _mm256_load_si256(t.add(v) as *const __m256i);
                    let ones = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_load_si128(t.add(2 * v + 1))),
                        _mm_load_si128(t.add(2 * v + 3)),
                    );
                    let c1_one = (c1 >> (7 - bpos)) as usize & 1;
                    node_inputs(
                        _mm256_sub_epi32(all, _mm256_load_si256(drop.as_ptr().add(under))),
                        _mm256_sub_epi32(ones, _mm256_load_si256(drop.as_ptr().add(under & c1_one.wrapping_neg()))),
                        _mm256_add_epi32(inc, _mm256_set1_epi32(1)),
                        _mm256_broadcastq_epi64(_mm_loadl_epi64(m.fs.as_ptr().add(bpos) as *const __m128i)),
                        &mut nodes,
                        0,
                    );
                }};
            }
            // Inputs of the nodes of `known` at bits `bpos` and `bpos + 1`.
            macro_rules! two_levels {
                ($bpos:expr) => {{
                    let bpos = $bpos;
                    let v = (256 | known as usize) >> (7 - bpos);
                    let w = (256 | c1 as usize) >> (7 - bpos);
                    let two = |a: *const __m128i, b: *const __m128i| {
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_load_si128(a)), _mm_load_si128(b))
                    };
                    let all = two(t.add(v >> 1), t.add(v));
                    let ones = two(t.add(v | 1), t.add(2 * v + 1));
                    let c1_next = (c1 as usize) >> (6 - bpos) & 1;
                    let (e0, e1) = (usize::from(v >> 1 == w >> 1), usize::from(v == w));
                    node_inputs(
                        _mm256_sub_epi32(all, _mm256_load_si256(drop.as_ptr().add(e0 | e1 << 1))),
                        _mm256_sub_epi32(ones, _mm256_load_si256(drop.as_ptr().add(e0 & w | (e1 & c1_next) << 1))),
                        _mm256_add_epi32(inc, _mm256_set1_epi32(1)),
                        _mm256_permute4x64_epi64::<0x50>(_mm256_castsi128_si256(_mm_loadu_si128(
                            m.fs.as_ptr().add(bpos) as *const __m128i,
                        ))),
                        &mut nodes,
                        bpos / 2,
                    );
                    inc = _mm256_srli_epi32::<2>(inc);
                }};
            }
            if C::ENCODE {
                inc = _mm256_srlv_epi32(inc, _mm256_setr_epi32(1, 1, 1, 1, 2, 2, 2, 2));
                two_levels!(0usize);
                two_levels!(2usize);
                two_levels!(4usize);
                two_levels!(6usize);
            } else {
                look_ahead!(0usize, 0usize, 2usize);
            }
            let squash = lt.squash_tab.as_ptr();
            let stretch_p = lt.stretch_tab.as_ptr();
            // Trains the maps and the bit histories, of states `s`, on `b`.
            macro_rules! train_states {
                ($at:expr, $s:expr, $e:expr, $b:expr) => {{
                    let (at, s, b) = ($at, $s, $b);
                    store_maps(&mut m.sm, &s, train_maps($e, BY_BIT.get_unchecked(b)));
                    let nst = &ns[b];
                    *at[0] = nst[s[0] as usize];
                    *at[1] = nst[s[1] as usize];
                    *at[2] = nst[s[2] as usize];
                    *at[3] = nst[s[3] as usize];
                    *at[4] = nst[s[4] as usize];
                    *at[5] = nst[s[5] as usize];
                    *at[6] = nst[s[6] as usize];
                }};
            }
            let nbits = if C::ENCODE && (c1 ^ known) < 2 { 7 } else { 8 };
            for bpos in 0..nbits {
                let shift = 7 - bpos;
                let c1_bit = if C::ENCODE { 0 } else { (c1 >> shift) as usize & 1 };
                if !C::ENCODE && bpos == 7 && eq != 0 {
                    c0 = (c0 << 1) | (1 - c1_bit);
                    break;
                }
                let bm = *bmasks.get_unchecked(bpos);
                let a1 = alive & bm;
                let a0 = alive & !bm;
                let q0 = mtf_qrank(a0.trailing_zeros() as usize + 1);
                let q1 = mtf_qrank(a1.trailing_zeros() as usize + 1);
                let hctx = (q0 << 3) | q1;
                let row = bpos << 4 | prev_run_q << 2 | (alive & 3) as usize;

                let node = if C::ENCODE { bpos } else { c0 & 1 };
                let ix = nodes.ix.get_unchecked(node);
                // `ix` holds `p >> 3` for `p <= 32767`, so every entry is in `0..=4095`.
                let word = |k: usize| *stretch_p.add(*ix.get_unchecked(k) as usize) as i32;
                let rest = _mm_insert_epi16::<0>(_mm_setzero_si128(), word(0));
                let rest = _mm_insert_epi16::<1>(rest, word(1));
                let rest = _mm_insert_epi16::<2>(rest, word(2));
                let rest = _mm_insert_epi16::<3>(rest, word(4));
                let rest = _mm_insert_epi16::<4>(rest, word(5));
                if !C::ENCODE {
                    *pairs.get_unchecked_mut(bpos) = nodes.pair.get_unchecked(node)[0];
                }

                let hint = m.mtf_hint.as_mut_ptr().add(hctx).cast::<u8>().add(bpos << 2 | prev_run_q);
                let at = [
                    rows[0].add(c0),
                    rows[1].add(c0),
                    rows[2].add(c0),
                    rows[3].add(c0),
                    rows[4].add(c0),
                    rows[5].add(c0),
                    hint,
                ];
                let s = [*at[0], *at[1], *at[2], *at[3], *at[4], *at[5], *at[6]];
                let e = load_maps(&m.sm, &s);
                let x = inputs(lt, &m.sm, &s, rest);
                if C::ENCODE {
                    // The encoder knows the bit: nothing has to be kept for later.
                    train_states!(at, s, e, (known >> shift) as usize & 1);
                }

                let mx0 = m.mix0.as_mut_ptr().add(c0);
                let mx1 = m.mix1.as_mut_ptr().cast::<Weights>().add(row);
                let mx2 = m.mix2.as_mut_ptr().add(hctx);
                let out = outputs(hsum4_i32x8(
                    _mm256_madd_epi16(x, _mm256_load_si256(mx0 as *const __m256i)),
                    _mm256_madd_epi16(x, _mm256_load_si256(mx1 as *const __m256i)),
                    _mm256_madd_epi16(x, _mm256_load_si256(mx2 as *const __m256i)),
                    _mm256_madd_epi16(x, x),
                ));
                let lo = _mm_cvtsi128_si64(out) as u64;
                let (st0, st1) = (lo as u32 as usize, (lo >> 32) as usize);
                let st2 = _mm_extract_epi32::<2>(out) as u32 as usize;
                let pos = mean3(st0 + st1 + st2);
                let bin = pos >> 7;
                let ap1 = m.apm1.as_mut_ptr().add(c0).cast::<u16>().add(bin);
                let ap2 = m.apm2.as_mut_ptr().add(row).cast::<u16>().add(bin);
                let pr = (*squash.add(pos) as u32 + 2 * apm_p(ap1, pos & 127) + apm_p(ap2, pos & 127)) >> 2;
                if !C::ENCODE && bpos < 7 {
                    look_ahead!(c0, bpos + 1, eq << c1_bit);
                }
                let bit = cd.code(((known >> shift) & 1) as i32, pr);
                let b = bit as usize;
                if !C::ENCODE && bpos == 0 {
                    let off = 128 + (b << 6);
                    prefetch_t0(o2_row.wrapping_add(off));
                    prefetch_t0(o3_row.wrapping_add(off));
                    for row in &rows[..4] {
                        prefetch_t0(row.wrapping_add(off));
                    }
                }

                let by = BY_BIT.get_unchecked(b);
                let zero = _mm_setzero_si128();
                let ps = _mm_insert_epi16::<0>(zero, *squash.add(st0) as i32);
                let ps = _mm_insert_epi16::<2>(ps, *squash.add(st1) as i32);
                let ps = _mm_insert_epi16::<4>(ps, *squash.add(st2) as i32);
                let load = |w: *mut Weights| _mm256_load_si256(w as *const __m256i);
                let (w0, w1, w2) = (load(mx0), load(mx1), load(mx2));
                // The visits: the last lane of each set.
                let vis = _mm256_unpackhi_epi64(_mm256_unpackhi_epi32(w0, w1), _mm256_unpackhi_epi32(w2, w2));
                let vis = _mm_srai_epi32::<16>(_mm256_extracti128_si256::<1>(vis));
                let xn2 = _mm_shuffle_epi32::<0xFF>(out);
                let err = if C::ENCODE {
                    fisher_rao::<false>(_mm_srli_epi32::<3>(ps), warmup(vis), xn2, by)
                } else {
                    fisher_rao::<true>(_mm_srli_epi32::<3>(ps), warmup(vis), xn2, by)
                };
                train(mx0, x, _mm256_broadcastw_epi16(err));
                train(mx1, x, _mm256_broadcastw_epi16(_mm_srli_si128::<4>(err)));
                train(mx2, x, _mm256_broadcastw_epi16(_mm_srli_si128::<8>(err)));
                let cells = apm_train(apm_cells(ap1, ap2), by, rate_nr);
                (ap1 as *mut i32).write_unaligned(_mm_cvtsi128_si32(cells));
                (ap2 as *mut i32).write_unaligned(_mm_extract_epi32::<1>(cells));
                if !C::ENCODE {
                    // The states again: reading them costs less than keeping them.
                    let s = [*at[0], *at[1], *at[2], *at[3], *at[4], *at[5], *at[6]];
                    train_states!(at, s, e, b);
                    eq &= usize::from(c1_bit == b);
                }
                alive = std::hint::select_unpredictable(bit != 0, a1, a0);
                c0 = (c0 << 1) | b;
            }
        }
        let target = if C::ENCODE { known } else { c0 as u8 };
        // SAFETY: `k < 2`. The encoder reads rows `4 * k..4 * k + 4` of eight, aligned to 32; the decoder
        // 32 of 64 bytes.
        let experts = [0, 1].map(|k| unsafe {
            if C::ENCODE {
                // Each expert pair is there twice: one of each is enough.
                let at = (nodes.pair.as_ptr() as *const __m256i).add(2 * k);
                let two = _mm256_unpacklo_epi64(_mm256_load_si256(at), _mm256_load_si256(at.add(1)));
                _mm256_permute4x64_epi64::<0xD8>(two)
            } else {
                _mm256_loadu_si256((pairs.as_ptr() as *const __m256i).add(k))
            }
        });
        train_shares(&mut m.fs, experts, c1, target);
        if !C::ENCODE {
            // SAFETY: `i < n`, and a decoder may write.
            unsafe { *lp.add(i) = target };
        }
        i += 1;
        m.trees.add(target, one3);
        let r = mtf_find_avx2(&m.mtf, target);
        mtf_move_to_front_avx2(&mut m.mtf, r, target);
        prev_rank_q = quant_rank(r);
    }
    true
}

#[cfg(test)]
pub(super) mod tests;
