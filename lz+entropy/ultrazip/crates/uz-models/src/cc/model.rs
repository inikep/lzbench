// Fast Context Mixing predictor v3:
// - SuperFast (L1): direct o0p/o1p + direct-mapped o2p/o3p + Match + 8-in SIMD mixer
// - UltraFastT<3> (L2): direct o0p/o1p + 3 hashed ctx + 8-in SIMD mixer + 16-bin APM
// - FastPredictorT (L3-L9): monomorphized <NH, NS, NSELS, SM, APM>, 16/33-bin APM,
//   shift-rate FastStateMap or adaptive StateMap, batch prefetching, inline run-mode buckets,
//   16-input AVX2 mixer.
use std::collections::VecDeque;
use std::ptr;
use std::sync::{Condvar, Mutex};
use uz_kernels::SpareThreads;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, __m256i};
#[cfg(target_arch = "x86_64")]
use uz_kernels::simd::reduce::{hsum2_i32x8, hsum3_i32x8, hsum4_i32x8, hsum_i32x8, hsum_i32x8_halves, i32x4_lanes};

use super::common::{aligned_bytes, tables, AlignedBuf, Decoder, Encoder, Tables};

#[cfg(target_arch = "x86_64")]
mod level3_avx2;

#[derive(Clone, Copy)]
pub struct LevelCfg {
    pub hash_mb: usize,
    pub match_bits: usize,
    pub match_minlen: usize,
    pub match_miss: u32,
    pub apm2_bits: usize,
    pub block_mb: u32,
    pub sm_limit: i32,
}

pub fn level_cfg(level: i32) -> LevelCfg {
    let lv = level.clamp(1, 9) as usize;
    const CFGS: [LevelCfg; 9] = [
        // L1: ultra-fast (SuperFast)
        LevelCfg { hash_mb: 2,   match_bits: 18, match_minlen: 4, match_miss: 0, apm2_bits: 0,  block_mb: 8,   sm_limit: 255  },
        // L2: very fast (UltraFastT<3>)
        LevelCfg { hash_mb: 4,   match_bits: 19, match_minlen: 4, match_miss: 0, apm2_bits: 0,  block_mb: 8,   sm_limit: 255  },
        // L3: fast (5 hashed, fast SM, 1 sel, APM2)
        LevelCfg { hash_mb: 16,  match_bits: 20, match_minlen: 5, match_miss: 0, apm2_bits: 11, block_mb: 8,   sm_limit: 511  },
        // L4: balanced-fast (6 hashed, fast SM, 2 sels)
        LevelCfg { hash_mb: 32,  match_bits: 21, match_minlen: 5, match_miss: 0, apm2_bits: 12, block_mb: 16,  sm_limit: 511  },
        // L5: balanced (7 hashed, fast SM, 2 sels)
        LevelCfg { hash_mb: 64,  match_bits: 21, match_minlen: 5, match_miss: 2, apm2_bits: 12, block_mb: 16,  sm_limit: 1023 },
        // L6: high-fast (8 hashed, fast SM, 3 sels)
        LevelCfg { hash_mb: 128, match_bits: 22, match_minlen: 5, match_miss: 4, apm2_bits: 12, block_mb: 16,  sm_limit: 1023 },
        // L7: high (8 hashed, adaptive SM, 3 sels, 64 MB blk)
        LevelCfg { hash_mb: 192, match_bits: 22, match_minlen: 6, match_miss: 4, apm2_bits: 13, block_mb: 64,  sm_limit: 1023 },
        // L8: very high (10 hashed, adaptive SM, 3 sels, 100 MB blk)
        LevelCfg { hash_mb: 256, match_bits: 22, match_minlen: 6, match_miss: 6, apm2_bits: 13, block_mb: 100, sm_limit: 1023 },
        // L9: max (12 hashed, adaptive SM, 3 sels, 100 MB blk)
        LevelCfg { hash_mb: 384, match_bits: 23, match_minlen: 6, match_miss: 8, apm2_bits: 14, block_mb: 100, sm_limit: 1023 },
    ];
    CFGS[lv - 1]
}

#[inline(always)]
fn prefetch_t0(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `prefetcht0` is a hint that never faults, even for invalid addresses; SSE is
    // baseline on x86_64.
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

// ---- StateMap trait + Adaptive StateMap / Shift-rate FastStateMap -----------
trait StateMapOps: Sized {
    fn new_init(t: &Tables) -> Self;
    fn p(&self, s: u8) -> i32;
    fn update(&mut self, s: u8, y: i32, t: &Tables, limit: i32);
}

const CC_WARM2: u16 = 2048;
const CC_WARM: u16 = 8192;

#[inline(always)]
fn fr_warmup_lam(vis_slot: &mut u16) -> i32 {
    let vis = *vis_slot;
    let lam = if vis < CC_WARM2 {
        2048
    } else if vis < CC_WARM {
        4096
    } else {
        8192
    };
    if vis < CC_WARM {
        *vis_slot = vis + 1;
    }
    lam
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn fr_div_pair_avx2(n0: i32, d0: i32, n1: i32, d1: i32) -> (i16, i16) {
    use core::arch::x86_64::*;
    // Exact f64 division: |n| <= 2^24, d in [2048, 32768], >25 bits of mantissa headroom.
    let nv = _mm_set_epi32(0, 0, n1, n0);
    let dv = _mm_set_epi32(1, 1, d1, d0);
    let q = _mm_cvttpd_epi32(_mm_div_pd(_mm_cvtepi32_pd(nv), _mm_cvtepi32_pd(dv)));
    let qc = _mm_min_epi32(_mm_max_epi32(q, _mm_set1_epi32(-32767)), _mm_set1_epi32(32767));
    let lo64 = _mm_cvtsi128_si64(qc) as u64;
    (lo64 as i32 as i16, (lo64 >> 32) as i32 as i16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn fr_div_quad(
    n0: i32,
    d0: i32,
    n1: i32,
    d1: i32,
    n2: i32,
    d2: i32,
    n3: i32,
    d3: i32,
) -> (i16, i16, i16, i32) {
    use core::arch::x86_64::*;
    // Single 4-lane vdivpd computes the 3 Fisher-Rao step sizes (clamped to [-32767, 32767])
    // and an unclamped 4th quotient (used for QpMixer's 2^28 / p(y)) in parallel (~14c).
    let nv = _mm_set_epi32(n3, n2, n1, n0);
    let dv = _mm_set_epi32(d3, d2, d1, d0);
    let q = _mm256_cvttpd_epi32(_mm256_div_pd(_mm256_cvtepi32_pd(nv), _mm256_cvtepi32_pd(dv)));
    let qc = _mm_min_epi32(_mm_max_epi32(q, _mm_set1_epi32(-32767)), _mm_set1_epi32(32767));
    let lo64 = _mm_cvtsi128_si64(qc) as u64;
    (
        lo64 as i32 as i16,
        (lo64 >> 32) as i32 as i16,
        _mm_extract_epi32(qc, 2) as i16,
        _mm_extract_epi32(q, 3),
    )
}

/// Two Fisher-Rao step sizes. With `AVX2`, the CPU must have it.
#[inline(always)]
fn fr_div_pair<const AVX2: bool>(n0: i32, d0: i32, n1: i32, d1: i32) -> (i16, i16) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        // SAFETY: the caller checked the CPU.
        return unsafe { fr_div_pair_avx2(n0, d0, n1, d1) };
    }
    (
        (n0 / d0).clamp(-32767, 32767) as i16,
        (n1 / d1).clamp(-32767, 32767) as i16,
    )
}

#[inline(always)]
fn fr_div_triple(n0: i32, d0: i32, n1: i32, d1: i32, n2: i32, d2: i32) -> (i16, i16, i16) {
    (
        (n0 / d0).clamp(-32767, 32767) as i16,
        (n1 / d1).clamp(-32767, 32767) as i16,
        (n2 / d2).clamp(-32767, 32767) as i16,
    )
}

/// Computes the 3 Fisher-Rao step sizes and learns `y` in `qp`. `AVX2` (the CPU must have it) folds
/// the `2^28 / p(y)` of `QpMixer::update` into lane 3 of the 4-lane `vdivpd`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn fr_div_triple_and_qp<const AVX2: bool>(
    n0: i32,
    d0: i32,
    n1: i32,
    d1: i32,
    n2: i32,
    d2: i32,
    y: i32,
    qp: Option<&mut QpMixer>,
) -> (i16, i16, i16) {
    #[cfg(target_arch = "x86_64")]
    if AVX2 {
        let (n3, d3) = match &qp {
            Some(q) => (1 << 28, q.denom(y)),
            None => (0, 1),
        };
        // SAFETY: the caller checked the CPU.
        let (e0, e1, e2, qp_inv) = unsafe { fr_div_quad(n0, d0, n1, d1, n2, d2, n3, d3) };
        if let Some(q) = qp {
            q.update_with_inv(y, qp_inv as i64);
        }
        return (e0, e1, e2);
    }
    if let Some(q) = qp {
        q.update(y);
    }
    fr_div_triple(n0, d0, n1, d1, n2, d2)
}

// 8 KB L1d-resident compile-time reciprocal LUT for Q15 Fixed-Share normalization.
// For normalized sum `s_norm` in [32768, 65535], index `idx = (s_norm - 32768) >> 3` in 0..4096.
// Stores floor(32768 * 65536 / (32768 + idx * 8 + 4)) in [32768, 65528].
const fn make_fs_recip_lut() -> [u16; 4096] {
    let mut lut = [0u16; 4096];
    let mut i = 0usize;
    while i < 4096 {
        let d = 32768u64 + (i as u64) * 8 + 4;
        let q = (32768u64 << 16) / d;
        lut[i] = if q > 65535 { 65535 } else { q as u16 };
        i += 1;
    }
    lut
}

static FS_RECIP_LUT: [u16; 4096] = make_fs_recip_lut();

// 2-slot Q15 integer AVX2 Fixed-Share switching mixture (fast alpha=0.04, slow alpha=0.004).
// 64 bytes state (1 cache line): packs w0[8]+w1[8] in one __m256i, zero vdivps, 100% cross-ISA deterministic.
#[repr(C, align(32))]
/// Fixed-Share expert switching (Mark Herbster & Manfred K. Warmuth, 1998).
struct FixedShareQ15 {
    w: [u16; 16],
    p: [u16; 16],
}

impl FixedShareQ15 {
    fn new() -> Self {
        Self {
            w: [4096u16; 16],
            p: [2048u16; 16],
        }
    }

    /// [`Self::predict_scalar`] on the 8 inputs already in a vector (lane `k` = `sq[k]`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn predict_vec(&mut self, v32: core::arch::x86_64::__m256i) -> (i32, i32) {
        use core::arch::x86_64::*;
        let clamped = _mm256_min_epi32(
            _mm256_max_epi32(v32, _mm256_set1_epi32(1)),
            _mm256_set1_epi32(4095),
        );
        let lo128 = _mm256_castsi256_si128(clamped);
        let hi128 = _mm256_extracti128_si256(clamped, 1);
        let p8 = _mm_packus_epi32(lo128, hi128);
        let pv = _mm256_broadcastsi128_si256(p8);
        // SAFETY: `self.p` is a 32-byte aligned (`repr(align(32))`) 32-byte `[u16; 16]`.
        unsafe { _mm256_store_si256(self.p.as_mut_ptr() as *mut __m256i, pv) };
        // SAFETY: `self.w` is a 32-byte aligned 32-byte `[u16; 16]`.
        let wv = unsafe { _mm256_load_si256(self.w.as_ptr() as *const __m256i) };
        let prod = _mm256_madd_epi16(wv, pv);
        let (sum0, sum1) = hsum_i32x8_halves(prod);
        (
            ((sum0 + 16384) >> 15).clamp(1, 4095),
            ((sum1 + 16384) >> 15).clamp(1, 4095),
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn update_avx2(&mut self, y: i32) {
        use core::arch::x86_64::*;
        // SAFETY: `self.w` and `self.p` are 32-byte aligned `[u16; 16]`.
        let pv = unsafe { _mm256_load_si256(self.p.as_ptr() as *const __m256i) };
        // SAFETY: as above.
        let wv = unsafe { _mm256_load_si256(self.w.as_ptr() as *const __m256i) };
        let lk = if y != 0 {
            pv
        } else {
            _mm256_sub_epi16(_mm256_set1_epi16(4096), pv)
        };
        let vv = _mm256_mulhrs_epi16(wv, _mm256_slli_epi16(lk, 3));
        let (s0_i, s1_i) = hsum_i32x8_halves(_mm256_madd_epi16(vv, _mm256_set1_epi16(1)));
        let s0 = s0_i as u32;
        let s1 = s1_i as u32;
        if s0 == 0 || s1 == 0 {
            self.w = [4096u16; 16];
            return;
        }
        let sh0 = s0.leading_zeros().saturating_sub(16);
        let sh1 = s1.leading_zeros().saturating_sub(16);
        let idx0 = (((s0 << sh0).saturating_sub(32768)) >> 3).min(4095) as usize;
        let idx1 = (((s1 << sh1).saturating_sub(32768)) >> 3).min(4095) as usize;
        // `idx0`/`idx1` are `.min(4095)`-clamped, so these bounds checks are elided.
        let r0 = FS_RECIP_LUT[idx0] as u32;
        let r1 = FS_RECIP_LUT[idx1] as u32;
        let inv0 = ((r0 * 62915) >> 16) as u16;
        let inv1 = ((r1 * 65274) >> 16) as u16;
        let sh_mul = _mm256_set_m128i(
            _mm_set1_epi16((1u16 << sh1) as i16),
            _mm_set1_epi16((1u16 << sh0) as i16),
        );
        let v_norm = _mm256_mullo_epi16(vv, sh_mul);
        let inv_vec = _mm256_set_m128i(
            _mm_set1_epi16(inv1 as i16),
            _mm_set1_epi16(inv0 as i16),
        );
        let floor_vec = _mm256_set_m128i(_mm_set1_epi16(17), _mm_set1_epi16(164));
        let w_new = _mm256_add_epi16(_mm256_mulhi_epu16(v_norm, inv_vec), floor_vec);
        // SAFETY: `self.w` is a 32-byte aligned 32-byte `[u16; 16]`.
        unsafe { _mm256_store_si256(self.w.as_mut_ptr() as *mut __m256i, w_new) };
    }

    #[inline(always)]
    fn predict_scalar(&mut self, sq: &[i32; 8]) -> (i32, i32) {
        let mut sum0 = 0i32;
        let mut sum1 = 0i32;
        for k in 0..8 {
            let pk = sq[k].clamp(1, 4095) as u16;
            self.p[k] = pk;
            self.p[8 + k] = pk;
            sum0 += (self.w[k] as i32) * (pk as i32);
            sum1 += (self.w[8 + k] as i32) * (pk as i32);
        }
        (
            ((sum0 + 16384) >> 15).clamp(1, 4095),
            ((sum1 + 16384) >> 15).clamp(1, 4095),
        )
    }

    #[inline(always)]
    fn update_scalar(&mut self, y: i32) {
        let mut v = [0u16; 16];
        let mut s0 = 0u32;
        let mut s1 = 0u32;
        for k in 0..8 {
            let lk = if y != 0 { self.p[k] } else { 4096 - self.p[k] };
            let v0 = (((self.w[k] as i32) * ((lk as i32) << 3) + 16384) >> 15) as u16;
            let v1 = (((self.w[8 + k] as i32) * ((lk as i32) << 3) + 16384) >> 15) as u16;
            v[k] = v0;
            v[8 + k] = v1;
            s0 += v0 as u32;
            s1 += v1 as u32;
        }
        if s0 == 0 || s1 == 0 {
            self.w = [4096u16; 16];
            return;
        }
        let sh0 = s0.leading_zeros().saturating_sub(16);
        let sh1 = s1.leading_zeros().saturating_sub(16);
        let idx0 = (((s0 << sh0).saturating_sub(32768)) >> 3).min(4095) as usize;
        let idx1 = (((s1 << sh1).saturating_sub(32768)) >> 3).min(4095) as usize;
        let r0 = FS_RECIP_LUT[idx0] as u32;
        let r1 = FS_RECIP_LUT[idx1] as u32;
        let inv0 = (r0 * 62915) >> 16;
        let inv1 = (r1 * 65274) >> 16;
        for k in 0..8 {
            let vn0 = v[k].wrapping_mul(1u16 << sh0) as u32;
            let vn1 = v[8 + k].wrapping_mul(1u16 << sh1) as u32;
            self.w[k] = (((vn0 * inv0) >> 16) as u16).wrapping_add(164);
            self.w[8 + k] = (((vn1 * inv1) >> 16) as u16).wrapping_add(17);
        }
    }

    /// With `AVX2`, the CPU must have it.
    #[inline(always)]
    fn update<const AVX2: bool>(&mut self, y: i32) {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            // SAFETY: the caller checked the CPU.
            return unsafe { self.update_avx2(y) };
        }
        self.update_scalar(y);
    }
}

/// Adapted from Matt Mahoney's ZPAQ (`libzpaq`, Public Domain) `StateMap` (`131072 / (2*i + 3)`).
struct StateMap {
    t: [u32; 256],
}

impl StateMapOps for StateMap {
    fn new_init(tbl: &Tables) -> Self {
        let mut t = [0u32; 256];
        for s in 0..256 {
            let n0 = tbl.ns[s][2] as u64;
            let n1 = tbl.ns[s][3] as u64;
            t[s] = ((((2 * n1 + 1) << 22) / (2 * (n0 + n1) + 2)) as u32) << 10;
        }
        Self { t }
    }

    #[inline(always)]
    fn p(&self, s: u8) -> i32 {
        // `u8` index into a 256-entry array: bounds check is statically elided.
        (self.t[s as usize] >> 20) as i32
    }

    #[inline(always)]
    fn update(&mut self, s: u8, y: i32, tbl: &Tables, limit: i32) {
        let slot = &mut self.t[s as usize];
        let e = *slot;
        let n = (e & 1023) as i32;
        let pp = (e >> 10) as i32;
        let err = ((y << 22) - pp) >> 7;
        // `n < 1024` by the mask above, matching `dt.len()`: no runtime bounds check.
        let dt = tbl.dt[(e & 1023) as usize];
        let np = pp + (err.wrapping_mul(dt) >> 9);
        let nn = n + i32::from(n < limit);
        *slot = ((np as u32) << 10) | (nn as u32);
    }
}

struct FastStateMap {
    t: [u16; 256],
}

impl StateMapOps for FastStateMap {
    fn new_init(tbl: &Tables) -> Self {
        let mut t = [0u16; 256];
        for s in 0..256 {
            let n0 = tbl.ns[s][2] as u64;
            let n1 = tbl.ns[s][3] as u64;
            t[s] = (((2 * n1 + 1) << 16) / (2 * (n0 + n1) + 2)) as u16;
        }
        Self { t }
    }

    #[inline(always)]
    fn p(&self, s: u8) -> i32 {
        // `u8` index into a 256-entry array: bounds check is statically elided.
        (self.t[s as usize] >> 4) as i32
    }

    #[inline(always)]
    fn update(&mut self, s: u8, y: i32, _tbl: &Tables, _limit: i32) {
        let slot = &mut self.t[s as usize];
        let g = (y << 16) - y;
        *slot = (*slot as i32 + ((g - *slot as i32) >> 6)) as u16;
    }
}

// ---- 64-byte-line 4-way 16-byte BucketTable with Inline Run-Mode ------------
#[derive(Clone, Copy)]
struct BucketPrep {
    base: *mut u8,
    chk: u8,
}

impl BucketPrep {
    const EMPTY: Self = Self {
        base: ptr::null_mut(),
        chk: 0,
    };
}

/// What the High encoder computes for the next byte at the start of a byte, from the byte it
/// is about to code: the keys, bucket preps and match hash `finish_byte` would compute.
struct Ahead<const NH: usize> {
    keys: [u64; NH],
    preps: [BucketPrep; NH],
    mm_h: u64,
}

#[cfg(test)]
std::thread_local! {
    /// Makes the predictors run on this thread use their scalar kernels (tests).
    static SCALAR_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Look-ahead values checked against the recomputed ones on this thread (tests).
    static AHEAD_CHECKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

struct FastBucketTable {
    _mem: AlignedBuf,
    t: *mut u8,
    n: u64,
}

impl FastBucketTable {
    /// Heap bytes `new(bytes)` allocates.
    fn heap_bytes(bytes: usize) -> usize {
        let n = (((bytes >> 4) as u64) & !3u64).max(4) as usize;
        aligned_bytes(n.saturating_mul(16))
    }

    fn new(bytes: usize) -> Self {
        let mut n = ((bytes >> 4) as u64) & !3u64;
        if n < 4 {
            n = 4;
        }
        let mut mem = AlignedBuf::alloc_zeroed((n as usize) * 16);
        let t = mem.as_mut_ptr();
        Self { _mem: mem, t, n }
    }

    #[inline(always)]
    fn prep_prefetch(&self, key: u64) -> BucketPrep {
        let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut chk = (h >> 24) as u8;
        if chk == 0 {
            chk = 1;
        }
        let line_idx = (((h >> 32).wrapping_mul(self.n)) >> 32) as usize & !3usize;
        // SAFETY: `(h32 * n) >> 32 < n` and `n` is a multiple of 4, so the 4-bucket line
        // `line_idx..line_idx + 4` lies within the `n * 16`-byte table.
        let base = unsafe { self.t.add(line_idx * 16) };
        prefetch_t0(base);
        BucketPrep { base, chk }
    }

    /// Replacement priority of a bucket (lower = evicted first).
    ///
    /// # Safety
    /// `b` must point to a readable 16-byte bucket.
    #[inline(always)]
    unsafe fn prio(b: *const u8) -> i32 {
        // SAFETY: caller guarantees `b` points to a 16-byte bucket.
        unsafe {
            let b1 = *b.add(1);
            if b1 == 255 {
                *b.add(3) as i32
            } else {
                b1 as i32
            }
        }
    }

    #[inline(always)]
    fn find_pre(&mut self, pr: BucketPrep) -> *mut u8 {
        // SAFETY: `pr` comes from `self.prep_prefetch`, so `pr.base` is the start of a 64-byte
        // line of four 16-byte buckets inside this table; all offsets below are `< 64`.
        unsafe {
            let b0 = pr.base;
            let tags = (*b0 as u32)
                | ((*b0.add(16) as u32) << 8)
                | ((*b0.add(32) as u32) << 16)
                | ((*b0.add(48) as u32) << 24);
            let x = tags ^ (0x0101_0101u32.wrapping_mul(pr.chk as u32));
            let match_mask = x.wrapping_sub(0x0101_0101u32) & !x & 0x8080_8080u32;
            if match_mask != 0 {
                let idx = (match_mask.trailing_zeros() >> 3) as usize;
                return b0.add(idx << 4);
            }

            let empty_mask = tags.wrapping_sub(0x0101_0101u32) & !tags & 0x8080_8080u32;
            if empty_mask != 0 {
                let idx = (empty_mask.trailing_zeros() >> 3) as usize;
                let r = b0.add(idx << 4);
                *r = pr.chk;
                return r;
            }

            let b1 = b0.add(16);
            let b2 = b0.add(32);
            let b3 = b0.add(48);
            let mut r = b0;
            let mut rp = Self::prio(b0);
            let p1 = Self::prio(b1);
            if p1 < rp {
                r = b1;
                rp = p1;
            }
            let p2 = Self::prio(b2);
            if p2 < rp {
                r = b2;
                rp = p2;
            }
            let p3 = Self::prio(b3);
            if p3 < rp {
                r = b3;
            }
            ptr::write_bytes(r, 0, 16);
            *r = pr.chk;
            r
        }
    }

    #[inline(always)]
    fn find(&mut self, key: u64) -> *mut u8 {
        let pr = self.prep_prefetch(key);
        self.find_pre(pr)
    }
}

// ---- MatchModel trait + FastMatchModel (L1-L6 & V2-V4) + 3-way Bucket3 FastMatchModel3 (V5 L7-L9) ----
trait MatchModelOps: Sized {
    fn new(hash_bits: usize, min_len: usize, max_miss: u32) -> Self;
    /// Heap bytes `new(hash_bits, ..)` allocates.
    fn heap_bytes(hash_bits: usize) -> usize;
    /// Hashes the `minlen` bytes ending at `pos` and prefetches the table slot.
    ///
    /// # Safety
    /// `buf[0..pos]` must be readable and initialized.
    unsafe fn prep_prefetch(&self, buf: *const u8, pos: u32) -> u64;
    /// Extends/replaces the current match after byte `pos - 1` was coded.
    ///
    /// # Safety
    /// `buf[0..pos]` must be readable and initialized, and `h` must be the value returned by
    /// `prep_prefetch(buf, pos)` on this model.
    unsafe fn byte_update_pre(&mut self, buf: *const u8, pos: u32, h: u64);
    /// Caches the predicted next byte.
    ///
    /// # Safety
    /// `buf` must be the same buffer passed to `byte_update_pre`, readable up to the current
    /// position (the match pointer is always `< pos`).
    unsafe fn cache_byte(&mut self, buf: *const u8);
    fn predict(&mut self, c0: i32, bpos: i32, tbl: &Tables) -> (i16, i16, i32);
    fn update(&mut self, y: i32);
    fn state_sel(&self) -> usize;
}

/// Multiplicative hash of the `minlen` bytes `buf[pos_u - minlen..pos_u]`.
///
/// # Safety
/// `pos_u >= minlen`, `minlen <= 8`, and `buf[0..pos_u]` must be readable.
#[inline(always)]
unsafe fn match_hash_bytes(buf: *const u8, pos_u: usize, minlen: usize) -> u64 {
    // SAFETY: caller ensures `pos_u >= minlen` and `buf[0..pos_u]` is readable.
    unsafe {
        let p = buf.add(pos_u - minlen);
        let v: u64 = match minlen {
            4 => ptr::read_unaligned(p as *const u32).to_le() as u64,
            5 => {
                (ptr::read_unaligned(p as *const u32).to_le() as u64)
                    | ((*p.add(4) as u64) << 32)
            }
            6 => {
                (ptr::read_unaligned(p as *const u32).to_le() as u64)
                    | ((ptr::read_unaligned(p.add(4) as *const u16).to_le() as u64) << 32)
            }
            _ => {
                let mut tmp = 0u64;
                ptr::copy_nonoverlapping(p, &mut tmp as *mut u64 as *mut u8, minlen);
                tmp.to_le()
            }
        };
        v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// Length (capped at 512) of the common suffix of `buf[..cand]` and `buf[..pos]`.
///
/// # Safety
/// `cand < pos` and `buf[0..pos]` must be readable.
#[inline(always)]
unsafe fn backward_match_len(buf: *const u8, cand: u32, pos: u32) -> u32 {
    // SAFETY: caller ensures `cand < pos` and `buf[0..pos]` is readable.
    unsafe {
        let mut l = 0u32;
        let mut maxl = cand.min(512);
        while l + 8 <= maxl {
            let a = ptr::read_unaligned(buf.add((cand - 8 - l) as usize) as *const u64).to_le();
            let b = ptr::read_unaligned(buf.add((pos - 8 - l) as usize) as *const u64).to_le();
            let diff = a ^ b;
            if diff != 0 {
                l += diff.leading_zeros() >> 3;
                maxl = l;
                break;
            }
            l += 8;
        }
        while l < maxl && *buf.add((cand - 1 - l) as usize) == *buf.add((pos - 1 - l) as usize) {
            l += 1;
        }
        l
    }
}

// ---- Fast MatchModel (4/5/6-byte hash, optional recovery, prefetchable) -----
struct FastMatchModel {
    _mem: AlignedBuf,
    ht: *mut u32,
    mask: u32,
    minlen: usize,
    maxmiss: u32,
    sm: [u16; 256],
    ptr: u32,
    len: u32,
    miss: u32,
    ctx: i32,
    ebyte: i32,
    ctx_base: i32,
    kl: i16,
}

impl FastMatchModel {
    /// Class of a match length: the lengths under 16, then 4 to 8 steps per octave up to 512.
    #[inline(always)]
    fn quant(l: u32) -> i32 {
        const CLASSES: [u8; 513] = {
            let mut t = [0; 513];
            let mut l = 0;
            while l < 513 {
                t[l] = match l {
                    0..16 => l,
                    16..32 => 16 + ((l - 16) >> 2),
                    32..64 => 20 + ((l - 32) >> 3),
                    64..128 => 24 + ((l - 64) >> 4),
                    128..512 => 28 + ((l - 128) >> 7),
                    _ => 31,
                } as u8;
                l += 1;
            }
            t
        };
        CLASSES[l.min(512) as usize] as i32
    }
}

impl MatchModelOps for FastMatchModel {
    fn heap_bytes(hash_bits: usize) -> usize {
        aligned_bytes(4usize << hash_bits)
    }

    fn new(hash_bits: usize, min_len: usize, max_miss: u32) -> Self {
        let mut mem = AlignedBuf::alloc_zeroed(4usize << hash_bits);
        let ht = mem.as_mut_ptr() as *mut u32;
        Self {
            _mem: mem,
            ht,
            mask: (1u32 << hash_bits) - 1,
            minlen: min_len,
            maxmiss: max_miss,
            sm: [32768u16; 256],
            ptr: 0,
            len: 0,
            miss: 0,
            ctx: -1,
            ebyte: 0,
            ctx_base: 0,
            kl: 0,
        }
    }

    #[inline(always)]
    unsafe fn prep_prefetch(&self, buf: *const u8, pos: u32) -> u64 {
        let pos_u = pos as usize;
        if pos_u < self.minlen {
            return 0;
        }
        // SAFETY: `pos_u >= self.minlen` and caller ensures `buf[0..pos_u]` is readable.
        unsafe {
            let mix = match_hash_bytes(buf, pos_u, self.minlen);
            let h = (mix >> 40) as u32 & self.mask;
            prefetch_t0(self.ht.add(h as usize) as *const u8);
            h as u64
        }
    }

    #[inline(always)]
    unsafe fn byte_update_pre(&mut self, buf: *const u8, pos: u32, h: u64) {
        let h = h as u32;
        // SAFETY: caller ensures `buf[0..pos]` is readable and `h <= self.mask`.
        unsafe {
            if self.ptr != 0 {
                if *buf.add(self.ptr as usize) == *buf.add((pos - 1) as usize) {
                    if self.len < 65535 {
                        self.len += 1;
                    }
                    self.ptr += 1;
                    if self.miss != 0 && self.len >= 24 {
                        self.miss = 0;
                    }
                } else if self.miss < self.maxmiss {
                    self.miss += 1;
                    self.len = 0;
                    self.ptr += 1;
                } else {
                    self.ptr = 0;
                    self.len = 0;
                    self.miss = 0;
                }
            }
            if (pos as usize) >= self.minlen {
                if self.ptr == 0 || (self.miss != 0 && (self.len as usize) < self.minlen) {
                    let cand = *self.ht.add(h as usize);
                    if cand != 0 && cand < pos {
                        let l = backward_match_len(buf, cand, pos);
                        let min_req = if self.minlen > 4 { 4 } else { self.minlen as u32 };
                        if l >= min_req && l > self.len {
                            self.ptr = cand;
                            self.len = l;
                            self.miss = 0;
                        }
                    }
                }
                *self.ht.add(h as usize) = pos;
            }
            if self.ptr != 0 {
                prefetch_t0(buf.add(self.ptr as usize));
            }
        }
    }

    #[inline(always)]
    unsafe fn cache_byte(&mut self, buf: *const u8) {
        // SAFETY: when `self.ptr != 0`, `self.ptr < pos` so `buf[self.ptr]` is readable.
        unsafe {
            if self.ptr != 0 {
                self.ebyte = (*buf.add(self.ptr as usize) as i32) | 256;
                let mq = self.miss.min(3) as i32;
                self.ctx_base = (mq * 32 + Self::quant(self.len)) << 1;
                self.kl = if self.miss != 0 {
                    0
                } else {
                    ((self.len.min(32) as i32) << 6).min(2047) as i16
                };
            } else {
                self.ebyte = 0;
            }
        }
    }

    #[inline(always)]
    fn predict(&mut self, c0: i32, bpos: i32, tbl: &Tables) -> (i16, i16, i32) {
        let e = self.ebyte;
        if e != 0 {
            if (e >> (8 - bpos)) == c0 {
                let ebit = (e >> (7 - bpos)) & 1;
                let ctx = self.ctx_base | ebit;
                self.ctx = ctx;
                // SAFETY: `ctx_base` is in `0..=254` (even), `ebit` in `0..=1`, so `ctx` is in `0..256`.
                let mp = (unsafe { *self.sm.get_unchecked(ctx as usize) } >> 4) as i32;
                let out0 = tbl.stretch(mp) as i16;
                let out1 = if ebit != 0 { self.kl } else { -self.kl };
                return (out0, out1, mp);
            }
            // First bit mismatch kills match for all remaining bits of this byte.
            self.ebyte = 0;
        }
        self.ctx = -1;
        (0, 0, 2048)
    }

    #[inline(always)]
    fn update(&mut self, y: i32) {
        if self.ctx >= 0 {
            // SAFETY: a non-negative `ctx` was set by `predict` to `ctx_base | ebit`, which is in `0..256`.
            let slot = unsafe { self.sm.get_unchecked_mut(self.ctx as usize) };
            let g = (y << 16) - y;
            *slot = (*slot as i32 + ((g - *slot as i32) >> 6)) as u16;
        }
    }

    #[inline(always)]
    fn state_sel(&self) -> usize {
        if self.ptr == 0 {
            0
        } else if self.miss != 0 {
            1
        } else if self.len < 12 {
            2
        } else {
            3
        }
    }
}

// ---- 3-way Tagged 16-byte Bucket3 MatchModel (V5 L7-L9, 1 cache-line fetch) ----
#[repr(C, align(16))]
struct MatchBucket3 {
    pos: [u32; 3],
    tags: [u8; 4],
}

struct FastMatchModel3 {
    _mem: AlignedBuf,
    ht: *mut MatchBucket3,
    mask: u32,
    minlen: usize,
    maxmiss: u32,
    sm: [u16; 256],
    ptr: u32,
    len: u32,
    miss: u32,
    ctx: i32,
    ebyte: i32,
    ctx_base: i32,
    kl: i16,
}

impl MatchModelOps for FastMatchModel3 {
    /// Buckets on `hash_bits - 1` bits (at least 12): half the 1-way table's bucket count.
    fn heap_bytes(hash_bits: usize) -> usize {
        aligned_bytes(std::mem::size_of::<MatchBucket3>() << hash_bits.saturating_sub(1).max(12))
    }

    fn new(hash_bits: usize, min_len: usize, max_miss: u32) -> Self {
        // 16-byte 3-way buckets: `hash_bits - 1` uses 2x RAM vs 1-way (32 MB on L7-L8, 64 MB on L9)
        // for 1.5x total slots + 3-way associativity + 8-bit hash tags (~29-bit effective key).
        let bbits = hash_bits.saturating_sub(1).max(12);
        let mut mem = AlignedBuf::alloc_zeroed(std::mem::size_of::<MatchBucket3>() << bbits);
        let ht = mem.as_mut_ptr() as *mut MatchBucket3;
        Self {
            _mem: mem,
            ht,
            mask: (1u32 << bbits) - 1,
            minlen: min_len,
            maxmiss: max_miss,
            sm: [32768u16; 256],
            ptr: 0,
            len: 0,
            miss: 0,
            ctx: -1,
            ebyte: 0,
            ctx_base: 0,
            kl: 0,
        }
    }

    #[inline(always)]
    unsafe fn prep_prefetch(&self, buf: *const u8, pos: u32) -> u64 {
        let pos_u = pos as usize;
        if pos_u < self.minlen {
            return 0;
        }
        // SAFETY: `pos_u >= self.minlen` and caller ensures `buf[0..pos_u]` is readable.
        unsafe {
            let mix = match_hash_bytes(buf, pos_u, self.minlen);
            let idx = (mix >> 40) as u32 & self.mask;
            let tag = ((mix >> 32) as u8) | 1;
            prefetch_t0(self.ht.add(idx as usize) as *const u8);
            (idx as u64) | ((tag as u64) << 32)
        }
    }

    #[inline(always)]
    unsafe fn byte_update_pre(&mut self, buf: *const u8, pos: u32, packed: u64) {
        let idx = packed as u32;
        let tag = (packed >> 32) as u8;
        // SAFETY: caller ensures `buf[0..pos]` is readable and `idx <= self.mask`.
        unsafe {
            if self.ptr != 0 {
                if *buf.add(self.ptr as usize) == *buf.add((pos - 1) as usize) {
                    if self.len < 65535 {
                        self.len += 1;
                    }
                    self.ptr += 1;
                    if self.miss != 0 && self.len >= 24 {
                        self.miss = 0;
                    }
                } else if self.miss < self.maxmiss {
                    self.miss += 1;
                    self.len = 0;
                    self.ptr += 1;
                } else {
                    self.ptr = 0;
                    self.len = 0;
                    self.miss = 0;
                }
            }
            if (pos as usize) >= self.minlen {
                let b = &mut *self.ht.add(idx as usize);
                // Search all 3 tagged candidates on new match OR longer-match upgrade (`len < 32`).
                if self.ptr == 0 || (self.miss != 0 && (self.len as usize) < self.minlen) || self.len < 32 {
                    let min_req = if self.minlen > 4 { 4 } else { self.minlen as u32 };
                    let mut best_l = self.len;
                    let mut best_cand = 0u32;
                    for k in 0..3 {
                        if b.tags[k] == tag {
                            let cand = b.pos[k];
                            if cand != 0 && cand < pos && cand != self.ptr {
                                let l = backward_match_len(buf, cand, pos);
                                if l >= min_req && l > best_l {
                                    best_l = l;
                                    best_cand = cand;
                                }
                            }
                        }
                    }
                    if best_cand != 0 {
                        self.ptr = best_cand;
                        self.len = best_l;
                        self.miss = 0;
                    }
                }
                // MRU shift-insert.
                b.pos[2] = b.pos[1];
                b.pos[1] = b.pos[0];
                b.pos[0] = pos;
                b.tags[2] = b.tags[1];
                b.tags[1] = b.tags[0];
                b.tags[0] = tag;
            }
            if self.ptr != 0 {
                prefetch_t0(buf.add(self.ptr as usize));
            }
        }
    }

    #[inline(always)]
    unsafe fn cache_byte(&mut self, buf: *const u8) {
        // SAFETY: when `self.ptr != 0`, `self.ptr < pos` so `buf[self.ptr]` is readable.
        unsafe {
            if self.ptr != 0 {
                self.ebyte = (*buf.add(self.ptr as usize) as i32) | 256;
                let mq = self.miss.min(3) as i32;
                self.ctx_base = (mq * 32 + FastMatchModel::quant(self.len)) << 1;
                self.kl = if self.miss != 0 {
                    0
                } else {
                    ((self.len.min(32) as i32) << 6).min(2047) as i16
                };
            } else {
                self.ebyte = 0;
            }
        }
    }

    #[inline(always)]
    fn predict(&mut self, c0: i32, bpos: i32, tbl: &Tables) -> (i16, i16, i32) {
        let e = self.ebyte;
        if e != 0 {
            if (e >> (8 - bpos)) == c0 {
                let ebit = (e >> (7 - bpos)) & 1;
                let ctx = self.ctx_base | ebit;
                self.ctx = ctx;
                // SAFETY: `ctx_base` is in `0..=254` (even), `ebit` in `0..=1`, so `ctx` is in `0..256`.
                let mp = (unsafe { *self.sm.get_unchecked(ctx as usize) } >> 4) as i32;
                let out0 = tbl.stretch(mp) as i16;
                let out1 = if ebit != 0 { self.kl } else { -self.kl };
                return (out0, out1, mp);
            }
            self.ebyte = 0;
        }
        self.ctx = -1;
        (0, 0, 2048)
    }

    #[inline(always)]
    fn update(&mut self, y: i32) {
        if self.ctx >= 0 {
            // SAFETY: a non-negative `ctx` was set by `predict` to `ctx_base | ebit`, which is in `0..256`.
            let slot = unsafe { self.sm.get_unchecked_mut(self.ctx as usize) };
            let g = (y << 16) - y;
            *slot = (*slot as i32 + ((g - *slot as i32) >> 6)) as u16;
        }
    }

    #[inline(always)]
    fn state_sel(&self) -> usize {
        if self.ptr == 0 {
            0
        } else if self.miss != 0 {
            1
        } else if self.len < 12 {
            2
        } else {
            3
        }
    }
}

// ---- APM trait + FastAPM16 (L2-L6) / FastAPM33 (L7-L9) ----------------------
trait ApmOps: Sized {
    fn new_empty() -> Self;
    fn new_init(n: usize, tbl: &Tables) -> Self;
    /// Heap bytes `new_init(n, ..)` allocates.
    fn heap_bytes(n: usize) -> usize;
    fn prefetch(&self, cx: usize);
    fn pp(&mut self, st: i32, cx: usize) -> i32;
    fn update(&mut self, y: i32, rate: i32);
}

/// Inspired by Serge Osnach & Matt Mahoney's interpolated `APM` (ZPAQ / `libzpaq`, Public Domain).
struct FastAPM16 {
    _mem: AlignedBuf,
    t: *mut u16,
    idx: usize,
}

// SAFETY: `t` points exclusively into the owned `_mem` buffer (or null when empty).
unsafe impl Send for FastAPM16 {}

impl ApmOps for FastAPM16 {
    fn new_empty() -> Self {
        Self {
            _mem: AlignedBuf::new(),
            t: ptr::null_mut(),
            idx: 0,
        }
    }

    fn heap_bytes(n: usize) -> usize {
        aligned_bytes(n.saturating_mul(16 * 2))
    }

    fn new_init(n: usize, tbl: &Tables) -> Self {
        let mut mem = AlignedBuf::alloc_zeroed(n * 16 * 2);
        for (i, slot) in mem.as_mut_slice_u16().iter_mut().enumerate() {
            let j = (i & 15) as i32;
            *slot = tbl.squash16((j * 4096) / 15 - 2048) as u16;
        }
        let t = mem.as_mut_ptr() as *mut u16;
        Self {
            _mem: mem,
            t,
            idx: 0,
        }
    }

    #[inline(always)]
    fn prefetch(&self, cx: usize) {
        // SAFETY: callers pass `cx < n` (APM context), so row `cx` lies inside the table;
        // the prefetch itself cannot fault.
        unsafe { prefetch_t0(self.t.add(cx << 4) as *const u8) };
    }

    #[inline(always)]
    fn pp(&mut self, st: i32, cx: usize) -> i32 {
        let s = ((st + 2048) * 15) >> 4;
        let w = s & 255;
        let idx = (cx << 4) + (s >> 8) as usize;
        self.idx = idx;
        // SAFETY: `st` in `[-2047, 2047]` gives `s >> 8` in `0..=14`, so `idx + 1` stays in row
        // `cx` (16 entries) and `cx < n`.
        unsafe {
            let a = *self.t.add(idx) as i32;
            let b = *self.t.add(idx + 1) as i32;
            (a * (256 - w) + b * w) >> 8
        }
    }

    #[inline(always)]
    fn update(&mut self, y: i32, rate: i32) {
        let g = (y << 16) + (y << rate) - y - y;
        // SAFETY: `self.idx` was set by `pp`, so `idx` and `idx + 1` are in bounds.
        unsafe {
            let p0 = self.t.add(self.idx);
            let p1 = self.t.add(self.idx + 1);
            *p0 = (*p0 as i32 + ((g - *p0 as i32) >> rate)) as u16;
            *p1 = (*p1 as i32 + ((g - *p1 as i32) >> rate)) as u16;
        }
    }
}

/// Inspired by Serge Osnach & Matt Mahoney's 33-bin interpolated `APM` (ZPAQ / `libzpaq`, Public Domain).
struct FastAPM33 {
    _mem: AlignedBuf,
    t: *mut u16,
    idx: usize,
}

// SAFETY: `t` points exclusively into the owned `_mem` buffer (or null when empty).
unsafe impl Send for FastAPM33 {}

impl ApmOps for FastAPM33 {
    fn new_empty() -> Self {
        Self {
            _mem: AlignedBuf::new(),
            t: ptr::null_mut(),
            idx: 0,
        }
    }

    fn heap_bytes(n: usize) -> usize {
        aligned_bytes(n.saturating_mul(33 * 2))
    }

    fn new_init(n: usize, tbl: &Tables) -> Self {
        let mut mem = AlignedBuf::alloc_zeroed(n * 33 * 2);
        let t = mem.as_mut_ptr() as *mut u16;
        // SAFETY: `mem` holds `n * 33` `u16` entries.
        unsafe {
            for i in 0..n {
                for j in 0..33i32 {
                    *t.add(i * 33 + j as usize) = tbl.squash16((j - 16) * 128) as u16;
                }
            }
        }
        Self {
            _mem: mem,
            t,
            idx: 0,
        }
    }

    #[inline(always)]
    fn prefetch(&self, cx: usize) {
        // SAFETY: `cx < n`, so `cx * 33` and `cx * 33 + 32` are both in bounds of `self.t`.
        // Each 33-entry (66-byte) row spans two 64-byte cache lines; prefetching both avoids
        // L2/L3 stalls when `st_mix >= 0`.
        unsafe {
            let base = self.t.add(cx * 33);
            prefetch_t0(base as *const u8);
            prefetch_t0(base.add(32) as *const u8);
        }
    }

    #[inline(always)]
    fn pp(&mut self, st: i32, cx: usize) -> i32 {
        let s = st + 2048;
        let w = s & 127;
        let idx = cx * 33 + (s >> 7) as usize;
        self.idx = idx;
        // SAFETY: `st` in `[-2047..=2047]`, so `s >> 7` in `0..=31`, `idx + 1 < n * 33`.
        unsafe {
            let a = *self.t.add(idx) as i32;
            let b = *self.t.add(idx + 1) as i32;
            (a * (128 - w) + b * w) >> 7
        }
    }

    #[inline(always)]
    fn update(&mut self, y: i32, rate: i32) {
        let g = (y << 16) + (y << rate) - y - y;
        // SAFETY: `self.idx` was set by `pp`, so `self.idx` and `self.idx + 1` are in bounds.
        unsafe {
            let p0 = self.t.add(self.idx);
            let p1 = self.t.add(self.idx + 1);
            *p0 = (*p0 as i32 + ((g - *p0 as i32) >> rate)) as u16;
            *p1 = (*p1 as i32 + ((g - *p1 as i32) >> rate)) as u16;
        }
    }
}

// ---- Aligned input buffers & SIMD int16 Mixers (8-input, 16-input, 32-input) ----
#[repr(C, align(16))]
struct Align16([i16; 8]);

#[repr(C, align(64))]
struct Align64([i16; 32]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn pack8_avx2(x: &[i16; 8]) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    let p0 = (x[0] as u16 as u64) | ((x[1] as u16 as u64) << 16);
    let p1 = (x[2] as u16 as u64) | ((x[3] as u16 as u64) << 16);
    let p2 = (x[4] as u16 as u64) | ((x[5] as u16 as u64) << 16);
    let p3 = (x[6] as u16 as u64) | ((x[7] as u16 as u64) << 16);
    _mm_set_epi64x((p2 | (p3 << 32)) as i64, (p0 | (p1 << 32)) as i64)
}

/// # Safety
/// `w` must be 16-byte aligned and valid for reads of 8 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot8_vec(xv: core::arch::x86_64::__m128i, w: *const i16) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w` is 16-byte aligned and points to 8 readable `i16`s.
    let wv = unsafe { _mm_load_si128(w as *const __m128i) };
    let mut s = _mm_madd_epi16(xv, wv);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    _mm_cvtsi128_si32(s)
}

/// # Safety
/// `w` must be 16-byte aligned and valid for reads and writes of 8 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn train8_vec(xv: core::arch::x86_64::__m128i, w: *mut i16, err_scaled: i16) {
    use core::arch::x86_64::*;
    let ev = _mm_set1_epi16(err_scaled);
    // SAFETY: caller ensures `w` is 16-byte aligned and points to 8 writable `i16`s.
    let wv = unsafe { _mm_load_si128(w as *const __m128i) };
    let nw = _mm_adds_epi16(wv, _mm_mulhrs_epi16(xv, ev));
    // SAFETY: same 16-byte aligned writable buffer as above.
    unsafe { _mm_store_si128(w as *mut __m128i, nw) };
}

/// # Safety
/// `w` must be 32-byte aligned and valid for reads of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot16_vec(xv: core::arch::x86_64::__m256i, w: *const i16) -> i32 {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w` is 32-byte aligned and points to 16 readable `i16`s.
    let wv = unsafe { _mm256_load_si256(w as *const __m256i) };
    hsum_i32x8(_mm256_madd_epi16(xv, wv))
}

/// # Safety
/// `w0` and `w1` must each be 32-byte aligned and valid for reads of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot16x2_vec(
    xv: core::arch::x86_64::__m256i,
    w0: *const i16,
    w1: *const i16,
) -> (i32, i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w0`, `w1` are 32-byte aligned with 16 readable `i16`s each.
    let (v0, v1) = unsafe {
        (
            _mm256_load_si256(w0 as *const __m256i),
            _mm256_load_si256(w1 as *const __m256i),
        )
    };
    hsum2_i32x8(_mm256_madd_epi16(xv, v0), _mm256_madd_epi16(xv, v1))
}

/// # Safety
/// `w0`, `w1` and `w2` must each be 32-byte aligned and valid for reads of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot16x3_vec(
    xv: core::arch::x86_64::__m256i,
    w0: *const i16,
    w1: *const i16,
    w2: *const i16,
) -> (i32, i32, i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w0`, `w1`, `w2` are 32-byte aligned with 16 readable `i16`s each.
    let (v0, v1, v2) = unsafe {
        (
            _mm256_load_si256(w0 as *const __m256i),
            _mm256_load_si256(w1 as *const __m256i),
            _mm256_load_si256(w2 as *const __m256i),
        )
    };
    hsum3_i32x8(_mm256_madd_epi16(xv, v0), _mm256_madd_epi16(xv, v1), _mm256_madd_epi16(xv, v2))
}

/// # Safety
/// `w0` and `w1` must each be 32-byte aligned and valid for reads of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot16x2_norm_vec(
    xv: core::arch::x86_64::__m256i,
    w0: *const i16,
    w1: *const i16,
) -> (i32, i32, i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w0`, `w1` are 32-byte aligned with 16 readable `i16`s each.
    let (v0, v1) = unsafe {
        (
            _mm256_load_si256(w0 as *const __m256i),
            _mm256_load_si256(w1 as *const __m256i),
        )
    };
    hsum3_i32x8(_mm256_madd_epi16(xv, v0), _mm256_madd_epi16(xv, v1), _mm256_madd_epi16(xv, xv))
}

/// # Safety
/// `w0`, `w1` and `w2` must each be 32-byte aligned and valid for reads of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot16x3_norm_vec(
    xv: core::arch::x86_64::__m256i,
    w0: *const i16,
    w1: *const i16,
    w2: *const i16,
) -> (i32, i32, i32, i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w0`, `w1`, `w2` are 32-byte aligned with 16 readable `i16`s each.
    let (v0, v1, v2) = unsafe {
        (
            _mm256_load_si256(w0 as *const __m256i),
            _mm256_load_si256(w1 as *const __m256i),
            _mm256_load_si256(w2 as *const __m256i),
        )
    };
    i32x4_lanes(hsum4_i32x8(
        _mm256_madd_epi16(xv, v0),
        _mm256_madd_epi16(xv, v1),
        _mm256_madd_epi16(xv, v2),
        _mm256_madd_epi16(xv, xv),
    ))
}

/// # Safety
/// `w` must be 32-byte aligned and valid for reads and writes of 16 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn train16_vec(xv: core::arch::x86_64::__m256i, w: *mut i16, err_scaled: i16) {
    use core::arch::x86_64::*;
    let ev = _mm256_set1_epi16(err_scaled);
    let dv = _mm256_mulhrs_epi16(xv, ev);
    // SAFETY: caller ensures `w` is 32-byte aligned and points to 16 writable `i16`s.
    let wv = unsafe { _mm256_load_si256(w as *const __m256i) };
    let nw = _mm256_adds_epi16(wv, dv);
    // SAFETY: same 32-byte aligned writable buffer as above.
    unsafe { _mm256_store_si256(w as *mut __m256i, nw) };
}

/// # Safety
/// `w0`, `w1` and `w2` must each be 32-byte aligned and valid for reads of 24 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot24x3_norm_vec(
    xv0: core::arch::x86_64::__m256i,
    xv1: core::arch::x86_64::__m128i,
    w0: *const i16,
    w1: *const i16,
    w2: *const i16,
) -> (i32, i32, i32, i32) {
    use core::arch::x86_64::*;
    // SAFETY: caller ensures `w0`, `w1`, `w2` are 32-byte aligned with 24+ readable `i16`s each.
    let (v0a, v1a, v2a, v0b, v1b, v2b) = unsafe {
        (
            _mm256_load_si256(w0 as *const __m256i),
            _mm256_load_si256(w1 as *const __m256i),
            _mm256_load_si256(w2 as *const __m256i),
            _mm_load_si128(w0.add(16) as *const __m128i),
            _mm_load_si128(w1.add(16) as *const __m128i),
            _mm_load_si128(w2.add(16) as *const __m128i),
        )
    };
    // Integer sums are associative: fold the 8-element tail into the low lanes, then reduce once.
    let row = |hi: __m256i, lo: __m128i| _mm256_add_epi32(hi, _mm256_zextsi128_si256(lo));
    i32x4_lanes(hsum4_i32x8(
        row(_mm256_madd_epi16(xv0, v0a), _mm_madd_epi16(xv1, v0b)),
        row(_mm256_madd_epi16(xv0, v1a), _mm_madd_epi16(xv1, v1b)),
        row(_mm256_madd_epi16(xv0, v2a), _mm_madd_epi16(xv1, v2b)),
        row(_mm256_madd_epi16(xv0, xv0), _mm_madd_epi16(xv1, xv1)),
    ))
}

/// # Safety
/// `w` must be 32-byte aligned and valid for reads and writes of 24 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn train24_vec(
    xv0: core::arch::x86_64::__m256i,
    xv1: core::arch::x86_64::__m128i,
    w: *mut i16,
    err_scaled: i16,
) {
    // SAFETY: caller guarantees `w[0..24]` is 32-byte aligned and writable, so `w[0..16]`
    // (32-byte aligned) and `w[16..24]` (16-byte aligned) satisfy the callees' contracts.
    unsafe {
        train16_vec(xv0, w, err_scaled);
        train8_vec(xv1, w.add(16), err_scaled);
    }
}

/// # Safety
/// `x` and `w` must each be valid for reads of 32 `i16`s.
#[inline(always)]
unsafe fn dot32(x: *const i16, w: *const i16) -> i32 {
    // SAFETY: caller ensures `x` and `w` have 32 readable `i16` elements.
    unsafe {
        let mut s = 0i32;
        for i in 0..32 {
            s = s.wrapping_add((*x.add(i) as i32) * (*w.add(i) as i32));
        }
        s
    }
}

/// # Safety
/// `x` must be valid for reads and `w` for reads and writes of 32 `i16`s.
#[inline(always)]
unsafe fn train32(x: *const i16, w: *mut i16, err_scaled: i16) {
    // SAFETY: caller ensures `x` has 32 readable and `w` has 32 writable `i16` elements.
    unsafe {
        for i in 0..32 {
            let d = (((*x.add(i) as i32) * (err_scaled as i32)) + 16384) >> 15;
            let nw = ((*w.add(i) as i32) + d).clamp(-32768, 32767);
            *w.add(i) = nw as i16;
        }
    }
}

/// # Safety
/// `x` and `w` must each be valid for reads of 8 `i16`s.
#[inline(always)]
unsafe fn dot8(x: *const i16, w: *const i16) -> i32 {
    // SAFETY: caller ensures `x` and `w` have 8 readable `i16` elements.
    unsafe {
        let mut s = 0i32;
        for i in 0..8 {
            s = s.wrapping_add((*x.add(i) as i32) * (*w.add(i) as i32));
        }
        s
    }
}

/// # Safety
/// `x` must be valid for reads and `w` for reads and writes of 8 `i16`s.
#[inline(always)]
unsafe fn train8(x: *const i16, w: *mut i16, err_scaled: i16) {
    // SAFETY: caller ensures `x` has 8 readable and `w` has 8 writable `i16` elements.
    unsafe {
        for i in 0..8 {
            let d = (((*x.add(i) as i32) * (err_scaled as i32)) + 16384) >> 15;
            let nw = ((*w.add(i) as i32) + d).clamp(-32768, 32767);
            *w.add(i) = nw as i16;
        }
    }
}

/// # Safety
/// `x` and `w` must each be valid for reads of 16 `i16`s.
#[inline(always)]
unsafe fn dot16(x: *const i16, w: *const i16) -> i32 {
    // SAFETY: caller ensures `x` and `w` have 16 readable `i16` elements.
    unsafe {
        let mut s = 0i32;
        for i in 0..16 {
            s = s.wrapping_add((*x.add(i) as i32) * (*w.add(i) as i32));
        }
        s
    }
}

/// # Safety
/// `x` must be valid for reads and `w` for reads and writes of 16 `i16`s.
#[inline(always)]
unsafe fn train16(x: *const i16, w: *mut i16, err_scaled: i16) {
    // SAFETY: caller ensures `x` has 16 readable and `w` has 16 writable `i16` elements.
    unsafe {
        for i in 0..16 {
            let d = (((*x.add(i) as i32) * (err_scaled as i32)) + 16384) >> 15;
            let nw = ((*w.add(i) as i32) + d).clamp(-32768, 32767);
            *w.add(i) = nw as i16;
        }
    }
}

// ---- Mixer rows, AVX2 or scalar ----------------------------------------------
// The AVX2 forms take the inputs from registers (`Packed`), the scalar ones from memory (`Align64`).
// `AVX2` is a constant all the way up to `dispatch_encode!` and `dispatch_decode!`, which check the CPU.

/// The first 24 mixer inputs in registers. The scalar forms do not read it.
#[cfg(target_arch = "x86_64")]
type Packed = (__m256i, __m128i);
#[cfg(not(target_arch = "x86_64"))]
type Packed = ();

/// Dot products of the inputs with `rows`, then with themselves.
///
/// # Safety
/// Each row must be 32-byte aligned and valid for reads of `N_IN` `i16`s. With `AVX2`, the CPU must
/// have it.
#[inline(always)]
unsafe fn dot_x3_norm<const AVX2: bool, const N_IN: usize>(
    x: &Align64,
    xv: Packed,
    [w0, w1, w2]: [*const i16; 3],
) -> (i32, i32, i32, i32) {
    let xp = x.0.as_ptr();
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return if N_IN == 32 {
                dot24x3_norm_vec(xv.0, xv.1, w0, w1, w2)
            } else {
                dot16x3_norm_vec(xv.0, w0, w1, w2)
            };
        }
        let _ = xv;
        if N_IN == 32 {
            (dot32(xp, w0), dot32(xp, w1), dot32(xp, w2), dot32(xp, xp))
        } else {
            (dot16(xp, w0), dot16(xp, w1), dot16(xp, w2), dot16(xp, xp))
        }
    }
}

/// [`dot_x3_norm`] on 16 inputs, without their norm.
///
/// # Safety
/// As [`dot_x3_norm`].
#[inline(always)]
unsafe fn dot16_x3<const AVX2: bool>(x: &Align64, xv: Packed, [w0, w1, w2]: [*const i16; 3]) -> (i32, i32, i32) {
    let xp = x.0.as_ptr();
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return dot16x3_vec(xv.0, w0, w1, w2);
        }
        let _ = xv;
        (dot16(xp, w0), dot16(xp, w1), dot16(xp, w2))
    }
}

/// [`dot_x3_norm`] on 16 inputs and two rows.
///
/// # Safety
/// As [`dot_x3_norm`].
#[inline(always)]
unsafe fn dot16_x2_norm<const AVX2: bool>(x: &Align64, xv: Packed, [w0, w1]: [*const i16; 2]) -> (i32, i32, i32) {
    let xp = x.0.as_ptr();
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return dot16x2_norm_vec(xv.0, w0, w1);
        }
        let _ = xv;
        (dot16(xp, w0), dot16(xp, w1), dot16(xp, xp))
    }
}

/// [`dot16_x2_norm`] without the norm.
///
/// # Safety
/// As [`dot_x3_norm`].
#[inline(always)]
unsafe fn dot16_x2<const AVX2: bool>(x: &Align64, xv: Packed, [w0, w1]: [*const i16; 2]) -> (i32, i32) {
    let xp = x.0.as_ptr();
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return dot16x2_vec(xv.0, w0, w1);
        }
        let _ = xv;
        (dot16(xp, w0), dot16(xp, w1))
    }
}

/// Dot product of 16 inputs with one row.
///
/// # Safety
/// As [`dot_x3_norm`].
#[inline(always)]
unsafe fn dot16_x1<const AVX2: bool>(x: &Align64, xv: Packed, w: *const i16) -> i32 {
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return dot16_vec(xv.0, w);
        }
        let _ = xv;
        dot16(x.0.as_ptr(), w)
    }
}

/// Adds `err_scaled` times the inputs to `w`.
///
/// # Safety
/// `w` must be 32-byte aligned and valid for reads and writes of `N_IN` `i16`s. With `AVX2`, the CPU
/// must have it.
#[inline(always)]
unsafe fn train_row<const AVX2: bool, const N_IN: usize>(x: &Align64, xv: Packed, w: *mut i16, err_scaled: i16) {
    // SAFETY: forwarded from the caller; `x` holds 32 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return if N_IN == 32 {
                train24_vec(xv.0, xv.1, w, err_scaled)
            } else {
                train16_vec(xv.0, w, err_scaled)
            };
        }
        let _ = xv;
        if N_IN == 32 {
            train32(x.0.as_ptr(), w, err_scaled)
        } else {
            train16(x.0.as_ptr(), w, err_scaled)
        }
    }
}

/// The 8 inputs of L1 and L2 in a register. The scalar forms do not read it.
#[cfg(target_arch = "x86_64")]
type Packed8 = __m128i;
#[cfg(not(target_arch = "x86_64"))]
type Packed8 = ();

/// # Safety
/// With `AVX2`, the CPU must have it.
#[inline(always)]
unsafe fn pack8<const AVX2: bool>(x: &Align16) -> Packed8 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the caller checked the CPU; an all-zero `__m128i` is valid.
    unsafe {
        if AVX2 { pack8_avx2(&x.0) } else { core::mem::zeroed() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x;
}

/// # Safety
/// `w` must be 16-byte aligned and valid for reads of 8 `i16`s. With `AVX2`, the CPU must have it.
#[inline(always)]
unsafe fn dot8_x<const AVX2: bool>(x: &Align16, xv: Packed8, w: *const i16) -> i32 {
    // SAFETY: forwarded from the caller; `x` holds 8 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return dot8_vec(xv, w);
        }
        let _ = xv;
        dot8(x.0.as_ptr(), w)
    }
}

/// # Safety
/// `w` must be 16-byte aligned and valid for reads and writes of 8 `i16`s. With `AVX2`, the CPU must
/// have it.
#[inline(always)]
unsafe fn train8_x<const AVX2: bool>(x: &Align16, xv: Packed8, w: *mut i16, err_scaled: i16) {
    // SAFETY: forwarded from the caller; `x` holds 8 `i16`s.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            return train8_vec(xv, w, err_scaled);
        }
        let _ = xv;
        train8(x.0.as_ptr(), w, err_scaled)
    }
}

// ---- Coder trait for zero-cost monomorphization of encode/decode ------------
trait BitCoder {
    fn step(&mut self, bit_in: i32, p16: u32) -> i32;
}

impl BitCoder for Encoder {
    #[inline(always)]
    fn step(&mut self, bit_in: i32, p16: u32) -> i32 {
        self.encode(bit_in, p16);
        bit_in
    }
}

impl BitCoder for Decoder<'_> {
    #[inline(always)]
    fn step(&mut self, _bit_in: i32, p16: u32) -> i32 {
        self.decode(p16)
    }
}

/// Whether the predictors use their AVX2 kernels. A build that requires AVX2 knows it at compile time,
/// and leaves the scalar kernels out.
#[inline(always)]
fn use_avx2() -> bool {
    #[cfg(test)]
    if SCALAR_ONLY.get() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    return std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

// ---- SuperFast Direct-Prob CM Predictor (L1) --------------------------------
struct SuperFast {
    tbl: &'static Tables,
    buf: *const u8,
    pos: u32,
    o0p: [u16; 256],
    o1p: Vec<u16>,
    o5p: Vec<u16>,
    ic1: [u8; 256],
    _o2_buf: AlignedBuf,
    _o3_buf: AlignedBuf,
    o2p: *mut u16,
    o3p: *mut u16,
    mm: FastMatchModel,
    _w0_buf: AlignedBuf,
    w0: *mut i16,
    c4: u32,
    p2: *mut u16,
    p3: *mut u16,
}

impl SuperFast {
    const N_IN: usize = 8;
    const O2_BITS: usize = 16;
    const O3_BITS: usize = 16;

    /// Heap bytes `new(.., cfg)` allocates.
    fn heap_bytes(cfg: LevelCfg) -> usize {
        aligned_bytes((1usize << Self::O2_BITS) * 16 * 2)
            + aligned_bytes((1usize << Self::O3_BITS) * 16 * 2)
            + FastMatchModel::heap_bytes(cfg.match_bits)
            + aligned_bytes(256 * Self::N_IN * 2)
            + 2 * 65536 * 2 // o1p, o5p
    }

    fn new(buf: *const u8, cfg: LevelCfg) -> Self {
        let tbl = tables();
        let mut o2_buf = AlignedBuf::alloc_zeroed((1usize << Self::O2_BITS) * 16 * 2);
        let mut o3_buf = AlignedBuf::alloc_zeroed((1usize << Self::O3_BITS) * 16 * 2);
        o2_buf.as_mut_slice_u16().fill(32768);
        o3_buf.as_mut_slice_u16().fill(32768);
        let o2p = o2_buf.as_mut_ptr() as *mut u16;
        let o3p = o3_buf.as_mut_ptr() as *mut u16;
        let mm = FastMatchModel::new(cfg.match_bits, 4, 0);
        let mut w0_buf = AlignedBuf::alloc_zeroed(256 * Self::N_IN * 2);
        w0_buf.as_mut_slice_i16().fill(512);
        let w0 = w0_buf.as_mut_ptr() as *mut i16;
        let o5p = vec![32768u16; 65536];
        Self {
            tbl,
            buf,
            pos: 0,
            o0p: [32768u16; 256],
            o1p: vec![32768u16; 65536],
            o5p,
            ic1: [0u8; 256],
            _o2_buf: o2_buf,
            _o3_buf: o3_buf,
            o2p,
            o3p,
            mm,
            _w0_buf: w0_buf,
            w0,
            c4: 0,
            p2: o2p,
            p3: o3p,
        }
    }

    #[inline(always)]
    fn h2(c4: u32, hi: u32) -> usize {
        let k = (c4 & 0xffff) | (hi << 16);
        (k.wrapping_mul(0x9E37_79B1) >> (32 - Self::O2_BITS)) as usize
    }

    #[inline(always)]
    fn h3(c4: u32, hi: u32) -> usize {
        let k = (c4 & 0x00ff_ffff) ^ hi.wrapping_mul(0x517C_C1B7);
        (k.wrapping_mul(0x9E37_79B1) >> (32 - Self::O3_BITS)) as usize
    }

    #[inline(always)]
    fn start_low(&mut self, hi_nib: i32) {
        // SAFETY: `h2`/`h3` return indices within `1 << O2_BITS`/`O3_BITS` of 16-entry rows.
        unsafe {
            self.p2 = self.o2p.add(Self::h2(self.c4, hi_nib as u32) << 4);
            self.p3 = self.o3p.add(Self::h3(self.c4, hi_nib as u32) << 4);
            prefetch_t0(self.p2 as *const u8);
            prefetch_t0(self.p3 as *const u8);
        }
    }

    /// Advances the context after `byte` has been coded at `self.pos`.
    ///
    /// # Safety
    /// `self.buf` must be readable for `self.pos + 1` bytes, i.e. `byte` has already been stored at
    /// `buf[self.pos]` (the encoder source or the decoder output written so far).
    #[inline(always)]
    unsafe fn finish_byte(&mut self, byte: u8) {
        let prev_c1 = (self.c4 & 255) as usize;
        self.ic1[prev_c1] = byte;
        self.c4 = (self.c4 << 8) | (byte as u32);
        self.pos += 1;
        // SAFETY: caller ensures `self.buf[0..self.pos]` is valid and initialized.
        unsafe {
            let mm_h = self.mm.prep_prefetch(self.buf, self.pos);
            let p2 = self.o2p.add(Self::h2(self.c4, 16) << 4);
            let p3 = self.o3p.add(Self::h3(self.c4, 16) << 4);
            prefetch_t0(p2 as *const u8);
            prefetch_t0(p3 as *const u8);
            let new_c1 = (self.c4 & 255) as usize;
            prefetch_t0(self.o1p.as_ptr().add(new_c1 << 8) as *const u8);
            let ic = self.ic1[new_c1] as usize;
            prefetch_t0(self.o5p.as_ptr().add(ic << 8) as *const u8);
            self.p2 = p2;
            self.p3 = p3;
            self.mm.byte_update_pre(self.buf, self.pos, mm_h);
        }
    }

    /// Codes one source byte.
    ///
    /// # Safety
    /// `self.buf` must point to the live source block with `buf[0..=self.pos]` readable.
    #[inline(always)]
    unsafe fn encode_byte<const AVX2: bool>(&mut self, enc: &mut Encoder, byte: u8) {
        let c1 = (self.c4 & 255) as usize;
        let b = byte as i32;
        let mut c0 = 1i32;
        let tbl = self.tbl;
        // SAFETY: caller ensures `self.buf` covers `self.pos + 1` bytes; `c0` in 1..256, `nnode` in 1..16.
        unsafe {
            let o1_row = self.o1p.as_mut_ptr().add(c1 << 8);
            let o5_row = self.o5p.as_mut_ptr().add((self.ic1[c1] as usize) << 8);
            self.mm.cache_byte(self.buf);
            let hi_nib = (byte >> 4) as u32;
            let p2_lo = self.o2p.add(Self::h2(self.c4, hi_nib) << 4);
            let p3_lo = self.o3p.add(Self::h3(self.c4, hi_nib) << 4);
            macro_rules! step {
                ($bpos:expr, $nnode:expr) => {{
                    let bit = (b >> (7 - $bpos)) & 1;
                    let nnode: usize = $nnode;
                    let c0u = c0 as usize;
                    let mut x = Align16([0i16; 8]);
                    x.0[0] = tbl.stretch((*self.o0p.get_unchecked(c0u) >> 4) as i32) as i16;
                    x.0[1] = tbl.stretch((*o1_row.add(c0u) >> 4) as i32) as i16;
                    x.0[2] = tbl.stretch((*self.p2.add(nnode) >> 4) as i32) as i16;
                    x.0[3] = tbl.stretch((*self.p3.add(nnode) >> 4) as i32) as i16;
                    x.0[4] = 256;
                    x.0[5] = tbl.stretch((*o5_row.add(c0u) >> 4) as i32) as i16;
                    let (m0, m1, _) = self.mm.predict(c0, $bpos, tbl);
                    x.0[6] = m0;
                    x.0[7] = m1;
                    let row0 = self.w0.add(c0u * 8);
                    let xv = pack8::<AVX2>(&x);
                    let st_mix = dot8_x::<AVX2>(&x, xv, row0) >> 12;
                    // `squash16` always returns in `[22, 65514]`, strictly inside `[1, 65535]`.
                    let p16 = tbl.squash16(st_mix);
                    enc.encode(bit, p16 as u32);
                    let g = (bit << 16) - bit;
                    let s0 = self.o0p.get_unchecked_mut(c0u);
                    *s0 = (*s0 as i32 + ((g - *s0 as i32) >> 5)) as u16;
                    let s1 = o1_row.add(c0u);
                    *s1 = (*s1 as i32 + ((g - *s1 as i32) >> 5)) as u16;
                    let s2 = self.p2.add(nnode);
                    *s2 = (*s2 as i32 + ((g - *s2 as i32) >> 4)) as u16;
                    let s3 = self.p3.add(nnode);
                    *s3 = (*s3 as i32 + ((g - *s3 as i32) >> 4)) as u16;
                    let s5 = o5_row.add(c0u);
                    *s5 = (*s5 as i32 + ((g - *s5 as i32) >> 5)) as u16;
                    self.mm.update(bit);
                    train8_x::<AVX2>(&x, xv, row0, (((bit << 12) - (p16 >> 4)) >> 1) as i16);
                    bit
                }};
            }
            c0 = (c0 << 1) | step!(0, c0 as usize);
            c0 = (c0 << 1) | step!(1, c0 as usize);
            prefetch_t0(p2_lo as *const u8);
            prefetch_t0(p3_lo as *const u8);
            c0 = (c0 << 1) | step!(2, c0 as usize);
            c0 = (c0 << 1) | step!(3, c0 as usize);
            self.p2 = p2_lo;
            self.p3 = p3_lo;
            let mut nn = 1usize;
            let y = step!(4, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let y = step!(5, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let y = step!(6, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let _ = step!(7, nn);
            self.finish_byte(byte);
        }
    }

    /// Decodes one byte into `dst_slot`.
    ///
    /// # Safety
    /// `dst_slot` must be the writable slot `self.buf + self.pos` inside the live output block, and
    /// `buf[0..self.pos]` must hold the bytes decoded so far.
    #[inline(always)]
    unsafe fn decode_byte<const AVX2: bool>(&mut self, dec: &mut Decoder, dst_slot: *mut u8) {
        let c1 = (self.c4 & 255) as usize;
        let mut c0 = 1i32;
        let tbl = self.tbl;
        // SAFETY: caller ensures `dst_slot` points to `self.buf.add(self.pos)` and is writable;
        // `c0` in 1..256, `nnode` in 1..16.
        unsafe {
            let o1_row = self.o1p.as_mut_ptr().add(c1 << 8);
            let o5_row = self.o5p.as_mut_ptr().add((self.ic1[c1] as usize) << 8);
            self.mm.cache_byte(self.buf);
            macro_rules! step {
                ($bpos:expr, $nnode:expr) => {{
                    let nnode: usize = $nnode;
                    let c0u = c0 as usize;
                    let mut x = Align16([0i16; 8]);
                    x.0[0] = tbl.stretch((*self.o0p.get_unchecked(c0u) >> 4) as i32) as i16;
                    x.0[1] = tbl.stretch((*o1_row.add(c0u) >> 4) as i32) as i16;
                    x.0[2] = tbl.stretch((*self.p2.add(nnode) >> 4) as i32) as i16;
                    x.0[3] = tbl.stretch((*self.p3.add(nnode) >> 4) as i32) as i16;
                    x.0[4] = 256;
                    x.0[5] = tbl.stretch((*o5_row.add(c0u) >> 4) as i32) as i16;
                    let (m0, m1, _) = self.mm.predict(c0, $bpos, tbl);
                    x.0[6] = m0;
                    x.0[7] = m1;
                    let row0 = self.w0.add(c0u * 8);
                    let xv = pack8::<AVX2>(&x);
                    let st_mix = dot8_x::<AVX2>(&x, xv, row0) >> 12;
                    if $bpos == 3 {
                        let pred_hi = (((c0 & 7) << 1) as u32) | u32::from(st_mix >= 0);
                        prefetch_t0(self.o2p.add(Self::h2(self.c4, pred_hi) << 4) as *const u8);
                        prefetch_t0(self.o3p.add(Self::h3(self.c4, pred_hi) << 4) as *const u8);
                    }
                    let p16 = tbl.squash16(st_mix);
                    let y = dec.decode(p16 as u32);
                    let g = (y << 16) - y;
                    let s0 = self.o0p.get_unchecked_mut(c0u);
                    *s0 = (*s0 as i32 + ((g - *s0 as i32) >> 5)) as u16;
                    let s1 = o1_row.add(c0u);
                    *s1 = (*s1 as i32 + ((g - *s1 as i32) >> 5)) as u16;
                    let s2 = self.p2.add(nnode);
                    *s2 = (*s2 as i32 + ((g - *s2 as i32) >> 4)) as u16;
                    let s3 = self.p3.add(nnode);
                    *s3 = (*s3 as i32 + ((g - *s3 as i32) >> 4)) as u16;
                    let s5 = o5_row.add(c0u);
                    *s5 = (*s5 as i32 + ((g - *s5 as i32) >> 5)) as u16;
                    self.mm.update(y);
                    train8_x::<AVX2>(&x, xv, row0, (((y << 12) - (p16 >> 4)) >> 1) as i16);
                    y
                }};
            }
            c0 = (c0 << 1) | step!(0, c0 as usize);
            c0 = (c0 << 1) | step!(1, c0 as usize);
            c0 = (c0 << 1) | step!(2, c0 as usize);
            c0 = (c0 << 1) | step!(3, c0 as usize);
            self.start_low(c0 & 15);
            let mut nn = 1usize;
            let y = step!(4, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let y = step!(5, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let y = step!(6, nn);
            c0 = (c0 << 1) | y;
            nn = (nn << 1) | y as usize;
            let y = step!(7, nn);
            c0 = (c0 << 1) | y;
            let byte = (c0 & 255) as u8;
            *dst_slot = byte;
            self.finish_byte(byte);
        }
    }
}

// Read-only zeroed sentinel bucket used when a context slot is new (`new_mask`) or in run mode (`run_mask`).
// Static lifetime avoids any self-referential stack pointer when predictors are returned or moved by value.
static ZERO_BUCKET: [u8; 16] = [0u8; 16];

// ---- UltraFast CM Predictor (L2: NH=3) --------------------------------------
struct UltraFastT<const NH: usize> {
    tbl: &'static Tables,
    buf: *const u8,
    pos: u32,
    o0p: [u16; 256],
    o1p: Vec<u16>,
    ht: FastBucketTable,
    mm: FastMatchModel,
    sm: [FastStateMap; NH],
    _w0_buf: AlignedBuf,
    w0: *mut i16,
    apm1: FastAPM16,
    c4: u32,
    wh0: u64,
    hkey: [u64; NH],
    slot: [*mut u8; NH],
    b0_ptr: [*mut u8; NH],
    run_mask: u32,
    new_mask: u32,
    reb: [u8; NH],
    rcnt: [u8; NH],
}

impl<const NH: usize> UltraFastT<NH> {
    const N_IN: usize = 8;

    /// Heap bytes `new(.., cfg)` allocates.
    fn heap_bytes(cfg: LevelCfg) -> usize {
        FastBucketTable::heap_bytes(cfg.hash_mb << 20)
            + FastMatchModel::heap_bytes(cfg.match_bits)
            + aligned_bytes(256 * Self::N_IN * 2)
            + FastAPM16::heap_bytes(256)
            + 65536 * 2 // o1p
    }

    fn new(buf: *const u8, cfg: LevelCfg) -> Self {
        let tbl = tables();
        let ht = FastBucketTable::new(cfg.hash_mb << 20);
        let mm = FastMatchModel::new(cfg.match_bits, cfg.match_minlen, 0);
        let sm = std::array::from_fn(|_| FastStateMap::new_init(tbl));
        let mut w0_buf = AlignedBuf::alloc_zeroed(256 * Self::N_IN * 2);
        w0_buf.as_mut_slice_i16().fill(512);
        let w0 = w0_buf.as_mut_ptr() as *mut i16;
        let apm1 = FastAPM16::new_init(256, tbl);
        let mut s = Self {
            tbl,
            buf,
            pos: 0,
            o0p: [32768u16; 256],
            o1p: vec![32768u16; 65536],
            ht,
            mm,
            sm,
            _w0_buf: w0_buf,
            w0,
            apm1,
            c4: 0,
            wh0: 0,
            hkey: [0u64; NH],
            slot: [ptr::null_mut(); NH],
            b0_ptr: [ptr::null_mut(); NH],
            run_mask: 0,
            new_mask: 0,
            reb: [0u8; NH],
            rcnt: [0u8; NH],
        };
        // SAFETY: `do_mm == false` skips the match-model update, and `cache_byte` reads nothing
        // while the fresh match pointer is 0.
        unsafe { s.start_byte(0, false) };
        s
    }

    #[inline(always)]
    fn mix_lo(k: u64, hi_nib: i32) -> u64 {
        k ^ ((hi_nib as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
    }

    /// Looks up the per-byte context buckets and (if `do_mm`) updates the match model.
    ///
    /// # Safety
    /// If `do_mm`, `self.buf[0..self.pos]` must be readable and `mm_h` must come from
    /// `self.mm.prep_prefetch(self.buf, self.pos)`.
    #[inline(always)]
    unsafe fn start_byte(&mut self, mm_h: u64, do_mm: bool) {
        let c1 = self.c4 & 255;
        self.hkey[0] = (((self.c4 & 0xffff) as u64) << 8) | 0x01;
        self.hkey[1] = (((self.c4 & 0x00ff_ffff) as u64) << 8) | 0x02;
        if NH > 2 {
            self.hkey[2] =
                ((self.wh0 ^ (c1 as u64).wrapping_mul(0x517C_C1B7_2722_0A95)) << 8) | 0x03;
        }

        let mut preps = [BucketPrep::EMPTY; NH];
        for i in 0..NH {
            preps[i] = self.ht.prep_prefetch(self.hkey[i]);
        }
        // SAFETY: caller ensures `self.buf[0..self.pos]` is readable when `do_mm` is true,
        // and `find_pre` returns valid 16-byte bucket pointers.
        unsafe {
            if do_mm {
                self.mm.byte_update_pre(self.buf, self.pos, mm_h);
            }
            prefetch_t0(self.o1p.as_ptr().add((c1 as usize) << 8) as *const u8);

            self.run_mask = 0;
            self.new_mask = 0;
            let scratch = ZERO_BUCKET.as_ptr() as *mut u8;
            for i in 0..NH {
                let b = self.ht.find_pre(preps[i]);
                self.b0_ptr[i] = b;
                let b1 = *b.add(1);
                if b1 == 255 {
                    self.run_mask |= 1u32 << i;
                    self.reb[i] = *b.add(2);
                    self.rcnt[i] = *b.add(3);
                    self.slot[i] = scratch;
                } else if b1 == 0 {
                    self.new_mask |= 1u32 << i;
                    self.slot[i] = scratch;
                } else {
                    self.slot[i] = b;
                }
            }
            self.mm.cache_byte(self.buf);
        }
    }

    #[inline(always)]
    fn start_low_nibble(&mut self, hi_nib: i32) {
        let mut preps = [BucketPrep::EMPTY; NH];
        let mut active = [0usize; NH];
        let mut na = 0usize;
        let skip = self.run_mask | self.new_mask;
        for i in 0..NH {
            if ((skip >> i) & 1) == 0 {
                preps[na] = self.ht.prep_prefetch(Self::mix_lo(self.hkey[i], hi_nib));
                active[na] = i;
                na += 1;
            }
        }
        for k in 0..na {
            self.slot[active[k]] = self.ht.find_pre(preps[k]);
        }
    }

    /// Converts the inline run bucket `i` back into a regular bit-history bucket.
    ///
    /// # Safety
    /// `self.b0_ptr[i]` must point to a live 16-byte bucket of `self.ht` (set by `start_byte`).
    #[cold]
    unsafe fn promote_run(&mut self, i: usize, bpos: i32, bit: i32) {
        let b0 = self.b0_ptr[i];
        let eb = self.reb[i];
        let cnt = self.rcnt[i] as usize;
        let cnt1 = if cnt < 255 { cnt + 1 } else { 255 };
        // SAFETY: `b0` and `b4` point to valid 16-byte buckets, `nd` stays in `1..16`.
        unsafe {
            ptr::write_bytes(b0.add(1), 0, 15);
            let mut nd = 1usize;
            for k in 0..4i32 {
                let eb_k = ((eb >> (7 - k)) & 1) as usize;
                *b0.add(nd) = if bpos >= 4 || k < bpos {
                    self.tbl.rs[eb_k][cnt1]
                } else if k == bpos {
                    self.tbl.ns[self.tbl.rs[eb_k][cnt] as usize][bit as usize]
                } else {
                    self.tbl.rs[eb_k][cnt]
                };
                nd = (nd << 1) | eb_k;
            }
            if bpos >= 4 {
                let b4 = self.ht.find(Self::mix_lo(self.hkey[i], ((eb >> 4) & 15) as i32));
                ptr::write_bytes(b4.add(1), 0, 15);
                nd = 1;
                for k in 4..8i32 {
                    let eb_k = ((eb >> (7 - k)) & 1) as usize;
                    *b4.add(nd) = if k < bpos {
                        self.tbl.rs[eb_k][cnt1]
                    } else if k == bpos {
                        self.tbl.ns[self.tbl.rs[eb_k][cnt] as usize][bit as usize]
                    } else {
                        self.tbl.rs[eb_k][cnt]
                    };
                    nd = (nd << 1) | eb_k;
                }
                self.slot[i] = b4;
            } else {
                self.slot[i] = b0;
            }
        }
        self.run_mask &= !(1u32 << i);
    }

    /// Predicts, codes and learns one bit. `AVX2` picks the kernels and codes the same bits.
    ///
    /// # Safety
    /// As `step_bit_in`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn step_bit<C: BitCoder, const AVX2: bool>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                return self.step_bit_avx2(coder, bit_in, c0, bpos, nnode, c1);
            }
            self.step_bit_scalar(coder, bit_in, c0, bpos, nnode, c1)
        }
    }

    // Not `inline(always)`: a byte has two call sites, which share one copy when that is cheaper.
    /// # Safety
    /// As `step_bit_in`; the CPU must have AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn step_bit_avx2<C: BitCoder>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe { self.step_bit_in::<C, true>(coder, bit_in, c0, bpos, nnode, c1) }
    }

    /// # Safety
    /// As `step_bit_in`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn step_bit_scalar<C: BitCoder>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe { self.step_bit_in::<C, false>(coder, bit_in, c0, bpos, nnode, c1) }
    }

    /// Predicts, codes and learns one bit.
    ///
    /// # Safety
    /// `start_byte` (and `start_low_nibble` for `bpos >= 4`) must have set up `self.slot` /
    /// `self.b0_ptr` for the current nibble; `c0` must be in `1..256`, `nnode` in `1..16`, `c1 < 256`.
    #[inline(always)]
    unsafe fn step_bit_in<C: BitCoder, const AVX2: bool>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
    ) -> i32 {
        // SAFETY: `c0` in 1..256, `c1` in 0..256, `nnode` in 1..16, slots point to 16-byte buckets
        // or read-only zeroed `scratch_b`.
        unsafe {
            let tbl = self.tbl;
            let rm = self.run_mask;
            let nm = self.new_mask;
            let mut x = Align16([0i16; 8]);
            let mut cur_st = [0u8; NH];
            let o1_idx = ((c1 << 8) | (c0 as u32)) as usize;
            x.0[0] = tbl.stretch((*self.o0p.get_unchecked(c0 as usize) >> 4) as i32) as i16;
            x.0[1] = tbl.stretch((*self.o1p.get_unchecked(o1_idx) >> 4) as i32) as i16;

            let shift = 7 - bpos;
            for i in 0..NH {
                let s = if ((rm >> i) & 1) != 0 {
                    let eb_bit = ((self.reb[i] >> shift) & 1) as usize;
                    *tbl.rs.get_unchecked(eb_bit).get_unchecked(self.rcnt[i] as usize)
                } else {
                    *self.slot[i].add(nnode)
                };
                cur_st[i] = s;
                x.0[2 + i] = tbl.stretch(self.sm[i].p(s)) as i16;
            }
            x.0[5] = 256;
            let (m0, m1, _) = self.mm.predict(c0, bpos, tbl);
            x.0[6] = m0;
            x.0[7] = m1;

            let row0 = self.w0.add((c0 as usize) * 8);
            let xv = pack8::<AVX2>(&x);
            let st_mix = (dot8_x::<AVX2>(&x, xv, row0) >> 12).clamp(-2047, 2047);
            let p_mix12 = tbl.squash(st_mix);
            let p_mix16 = tbl.squash16(st_mix);
            let pa1 = self.apm1.pp(st_mix, c0 as usize);
            let p16 = ((p_mix16 + 3 * pa1) >> 2).clamp(1, 65535);

            let y = coder.step(bit_in, p16 as u32);

            let g = (y << 16) - y;
            let s0 = self.o0p.get_unchecked_mut(c0 as usize);
            *s0 = (*s0 as i32 + ((g - *s0 as i32) >> 5)) as u16;
            let s1 = self.o1p.get_unchecked_mut(o1_idx);
            *s1 = (*s1 as i32 + ((g - *s1 as i32) >> 5)) as u16;

            for i in 0..NH {
                self.sm[i].update(cur_st[i], y, tbl, 0);
            }
            for i in 0..NH {
                if ((rm >> i) & 1) != 0 {
                    if y != ((self.reb[i] >> shift) & 1) as i32 {
                        self.promote_run(i, bpos, y);
                    }
                } else if ((nm >> i) & 1) == 0 {
                    *self.slot[i].add(nnode) =
                        *tbl.ns.get_unchecked(cur_st[i] as usize).get_unchecked(y as usize);
                }
            }
            self.mm.update(y);
            train8_x::<AVX2>(&x, xv, row0, (((y << 12) - p_mix12) >> 1) as i16);
            self.apm1.update(y, 7);
            y
        }
    }

    /// Advances the context after `byte` has been coded at `self.pos`.
    ///
    /// # Safety
    /// `self.buf` must be readable for `self.pos + 1` bytes, i.e. `byte` has already been stored at
    /// `buf[self.pos]` (the encoder source or the decoder output written so far).
    #[inline(always)]
    unsafe fn finish_byte(&mut self, byte: u8) {
        self.c4 = (self.c4 << 8) | (byte as u32);
        if NH > 2 {
            if byte.is_ascii_alphabetic() || byte >= 128 {
                let lc = if byte.is_ascii_uppercase() {
                    byte + 32
                } else {
                    byte
                };
                self.wh0 = self
                    .wh0
                    .wrapping_mul(0x9E37_79B1)
                    .wrapping_add(lc as u64 + 1);
            } else if self.wh0 != 0 {
                self.wh0 = 0;
            }
        }
        self.pos += 1;
        // SAFETY: `self.buf[0..self.pos]` is valid and `b0_ptr[i]` points to valid 16-byte buckets.
        unsafe {
            let mm_h = self.mm.prep_prefetch(self.buf, self.pos);
            let rm = self.run_mask;
            let nm = self.new_mask;
            if (rm | nm) != 0 {
                for (i, &bp) in self.b0_ptr.iter().enumerate() {
                    if ((rm >> i) & 1) != 0 {
                        if *bp.add(1) == 255 && *bp.add(2) == byte && *bp.add(3) < 255 {
                            *bp.add(3) += 1;
                        }
                    } else if ((nm >> i) & 1) != 0 && *bp.add(1) == 0 {
                        *bp.add(1) = 255;
                        *bp.add(2) = byte;
                        *bp.add(3) = 1;
                    }
                }
            }
            self.start_byte(mm_h, true);
        }
    }

    /// Codes one source byte.
    ///
    /// # Safety
    /// `self.buf` must point to the live source block with `buf[0..=self.pos]` readable.
    #[inline(always)]
    unsafe fn encode_byte<const AVX2: bool>(&mut self, enc: &mut Encoder, byte: u8) {
        let c1 = self.c4 & 255;
        let b = byte as i32;
        let mut c0 = 1i32;
        // SAFETY: caller ensures `self.buf` covers `self.pos + 1` bytes.
        unsafe {
            for bpos in 0..4 {
                c0 = (c0 << 1)
                    | self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, c0 as usize, c1);
            }
            self.start_low_nibble(c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, nn, c1);
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            self.finish_byte(byte);
        }
    }

    /// Decodes one byte into `dst_slot`.
    ///
    /// # Safety
    /// `dst_slot` must be the writable slot `self.buf + self.pos` inside the live output block, and
    /// `buf[0..self.pos]` must hold the bytes decoded so far.
    #[inline(always)]
    unsafe fn decode_byte<const AVX2: bool>(&mut self, dec: &mut Decoder, dst_slot: *mut u8) {
        let c1 = self.c4 & 255;
        let mut c0 = 1i32;
        // SAFETY: caller ensures `dst_slot` points to `self.buf.add(self.pos)` and is writable.
        unsafe {
            for bpos in 0..4 {
                c0 = (c0 << 1) | self.step_bit::<_, AVX2>(dec, 0, c0, bpos, c0 as usize, c1);
            }
            self.start_low_nibble(c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = self.step_bit::<_, AVX2>(dec, 0, c0, bpos, nn, c1);
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            let byte = (c0 & 255) as u8;
            *dst_slot = byte;
            self.finish_byte(byte);
        }
    }
}

// ---- Causal simplex mixer for the final blend (`FLAG_QP_MIXER`) -------------
//
// The final probability is a convex combination `w0 q0 + w1 q1 + w2 q2` of the three last
// estimates `q = (p_mix16, pa1, pa2)` (16-bit probabilities of a 1). The weights live in the
// difference coordinates `u = (w0, w1)`, `w2 = 1 - u0 - u1`, so the blend is
// `p = q2 + u0 (q0 - q2) + u1 (q1 - q2)` and the simplex is the triangle
// `{u0 >= 0, u1 >= 0, u0 + u1 <= 1}`. Everything is integer arithmetic, so encoder and decoder
// reproduce it bit for bit on every platform.

/// `1.0` in the Q16 weight scale.
const QP_ONE: i64 = 1 << 16;

/// `num / den` in Q16 for `0 < num < den`; the result is in `[0, QP_ONE]`.
#[inline]
fn qp_ratio_q16(num: i64, den: i64) -> i64 {
    debug_assert!(0 < num && num < den);
    // Keep `den` under 2^46 so that `num << 16` cannot overflow; `den >> k >= 2^45` when `k > 0`.
    let k = (64 - den.leading_zeros()).saturating_sub(46);
    ((num >> k) << 16) / (den >> k)
}

/// Q16 minimizer `t` in `[0, 1]` of `0.5 den t^2 - num t`.
#[inline]
fn qp_clamped_t(num: i64, den: i64) -> i64 {
    if den <= 0 {
        // Linear (or, after rounding, slightly concave) along the edge: best endpoint.
        if 2 * num as i128 > den as i128 { QP_ONE } else { 0 }
    } else if num <= 0 {
        0
    } else if num >= den {
        QP_ONE
    } else {
        qp_ratio_q16(num, den)
    }
}

/// `2^32 * 2 f(u)` up to a constant, for `f(u) = 0.5 u^T M u - c^T u` and Q16 `u`.
#[inline]
fn qp_obj2(m: [i64; 3], c: [i64; 2], u: [i64; 2]) -> i128 {
    let (u0, u1) = (u[0] as i128, u[1] as i128);
    m[0] as i128 * u0 * u0 + 2 * m[1] as i128 * u0 * u1 + m[2] as i128 * u1 * u1
        - ((c[0] as i128 * u0 + c[1] as i128 * u1) << 17)
}

/// Exact minimizer, in Q16, of `f(u) = 0.5 u^T M u - c^T u` over the triangle
/// `{u0 >= 0, u1 >= 0, u0 + u1 <= 1}`, for symmetric positive semidefinite
/// `M = [[m[0], m[1]], [m[1], m[2]]]`.
///
/// The minimizer lies in the relative interior of one of the 7 faces (3 vertices, 3 edges,
/// the interior). If the interior stationary point is feasible it is the minimizer (convexity).
/// Otherwise the minimizer is on the boundary: each edge's minimizer, clamped to the edge
/// (which covers its vertices), is computed and the one with the smallest objective wins, ties
/// going to the first edge. The inputs are first scaled down together to 30 bits; the result
/// is then exact up to the Q16 rounding of `u` (floor).
fn qp_triangle(m: [i128; 3], c: [i128; 2]) -> [i32; 2] {
    let mx = m[0].unsigned_abs() | m[1].unsigned_abs() | m[2].unsigned_abs()
        | c[0].unsigned_abs() | c[1].unsigned_abs();
    let s = (128 - mx.leading_zeros()).saturating_sub(30);
    let m = [(m[0] >> s) as i64, (m[1] >> s) as i64, (m[2] >> s) as i64];
    let c = [(c[0] >> s) as i64, (c[1] >> s) as i64];
    // Interior: M u = c.
    let det = m[0] * m[2] - m[1] * m[1];
    if det > 0 && m[0] > 0 {
        let n0 = c[0] * m[2] - c[1] * m[1];
        let n1 = c[1] * m[0] - c[0] * m[1];
        if n0 > 0 && n1 > 0 && n0 + n1 < det {
            return [qp_ratio_q16(n0, det) as i32, qp_ratio_q16(n1, det) as i32];
        }
    }
    // Edge u1 = 0 (w2 -> w0), edge u0 = 0 (w2 -> w1), edge u0 + u1 = 1 (w0 -> w1).
    let ta = qp_clamped_t(c[0], m[0]);
    let tb = qp_clamped_t(c[1], m[2]);
    let tc = qp_clamped_t(m[0] - m[1] - c[0] + c[1], m[0] - 2 * m[1] + m[2]);
    let cands = [[ta, 0], [0, tb], [QP_ONE - tc, tc]];
    let mut best = cands[0];
    let mut best_f = qp_obj2(m, c, best);
    for &u in &cands[1..] {
        let f = qp_obj2(m, c, u);
        if f < best_f {
            best_f = f;
            best = u;
        }
    }
    [best[0] as i32, best[1] as i32]
}

// Online Newton Step (ONS) on the binary log-loss, in the difference coordinates `u`, one
// state per `c0` (partial byte). Per coded bit: the gradient
// `g = d (p - y) / (p (1 - p))` (`d = (q0 - q2, q1 - q2)`, Q12, clamped), its decayed outer
// product `A = sum lam^k g g^T` (`lam = 1 - 2^-QP_K`, Q24) and the plain gradient sum `G` since
// the last step. Every `2^QP_PER_LOG2` updates of a state, one Newton step with A-norm
// projection: `u <- argmin_{v in triangle} |v - (u - A^-1 G / gamma)|_A`, which is the QP
// `min 0.5 v^T A v - (A u - G / gamma)^T v` solved exactly by [`qp_triangle`] (no inverse).

/// Decay of the second-moment sums: `lam = 1 - 2^-QP_K`.
const QP_K: u32 = 16;
/// Solve period of a state: every `2^QP_PER_LOG2` of its updates.
const QP_PER_LOG2: u32 = 6;
/// Newton step scale `1 / gamma = 2^QP_GS` (`gamma = 1/2`).
const QP_GS: u32 = 1;
/// Floor of `A`, `eps [[2, 1], [1, 2]]` (the Euclidean norm of `w` restricted to the simplex
/// plane), `eps = 16` in the Q24 scale of `A`.
const QP_EPS: i128 = 1 << 28;
/// Gradient clamp: `|g| <= 128` (Q12).
const QP_GMAX: i64 = 1 << 19;

/// Number of states: one per `c0`.
const QP_BUCKETS: usize = 256;

/// State index of the partial byte `c0` (`1..=255`).
#[inline(always)]
fn qp_bucket(c0: usize) -> usize {
    c0 & 255
}

/// Per-`c0` state of [`QpMixer`]: one 64-byte cache line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct QpBucket {
    /// Decayed `sum g g^T`, `[00, 01, 11]` (Q24). With `|g| <= 2^19` the sums stay under
    /// `2^38 * 2^QP_K = 2^54`.
    a: [i64; 3],
    /// Gradient sums since the last step (Q12): at most `2^QP_PER_LOG2 * 2^19 = 2^25`.
    g: [i32; 2],
    /// Weights `(w0, w1)` (Q16), on the triangle.
    u: [i32; 2],
    /// Updates of this state.
    n: u32,
}

/// Causal `c0`-bucketed adaptive simplex blend of the final three estimates.
/// Simplex Online Newton Step mixer (Hazan, Agarwal & Kale, 2007) with original Q16 triangle solver.
struct QpMixer {
    b: Vec<QpBucket>,
    // Pending bit, set by `predict` and consumed by `update`.
    cur: usize,
    d: [i64; 2],
    p: i64,
}

impl QpMixer {
    fn new() -> Self {
        // Initial weights: the legacy blend `(1/8, 3/8, 4/8)`.
        let b0 = QpBucket { a: [0; 3], g: [0; 2], u: [1 << 13, 3 << 13], n: 0 };
        Self { b: vec![b0; QP_BUCKETS], cur: 0, d: [0; 2], p: 0 }
    }

    /// Blended probability of a 1, in `[1, 65535]`, for the partial byte `c0` (`1..=255`).
    #[inline(always)]
    fn predict(&mut self, c0: usize, q0: i32, q1: i32, q2: i32) -> i32 {
        let cur = qp_bucket(c0);
        // SAFETY: `qp_bucket` is below `QP_BUCKETS == self.b.len()`.
        let u = unsafe { self.b.get_unchecked(cur).u };
        let d = [(q0 - q2) as i64, (q1 - q2) as i64];
        // A convex combination of values in `[0, 65535]`; the clamp only lifts 0 to 1.
        let p = (q2 as i64 + ((u[0] as i64 * d[0] + u[1] as i64 * d[1]) >> 16)).clamp(1, 65535);
        self.cur = cur;
        self.d = d;
        self.p = p;
        p as i32
    }

    /// Divisor `p(y)` in `[1, 65535]` for the coded bit `y` of the last [`Self::predict`].
    #[inline(always)]
    fn denom(&self, y: i32) -> i32 {
        (if y != 0 { self.p } else { QP_ONE - self.p }) as i32
    }

    /// Learns the coded bit `y` of the last [`Self::predict`] from a precomputed
    /// `inv = floor(2^28 / p(y))`.
    #[inline(always)]
    fn update_with_inv(&mut self, y: i32, inv: i64) {
        // Q12 gradient: `-d / p` when `y = 1`, `d / (1 - p)` when `y = 0`; `|d * inv| < 2^44`.
        let sg = if y != 0 { -1 } else { 1 };
        let g0 = sg * ((self.d[0] * inv) >> 16).clamp(-QP_GMAX, QP_GMAX);
        let g1 = sg * ((self.d[1] * inv) >> 16).clamp(-QP_GMAX, QP_GMAX);
        // SAFETY: `self.cur < QP_BUCKETS == self.b.len()`.
        let bk = unsafe { self.b.get_unchecked_mut(self.cur) };
        bk.a[0] += g0 * g0 - (bk.a[0] >> QP_K);
        bk.a[1] += g0 * g1 - (bk.a[1] >> QP_K);
        bk.a[2] += g1 * g1 - (bk.a[2] >> QP_K);
        bk.g[0] += g0 as i32;
        bk.g[1] += g1 as i32;
        bk.n = bk.n.wrapping_add(1);
        if bk.n & ((1 << QP_PER_LOG2) - 1) == 0 {
            Self::step(bk);
        }
    }

    /// Learns the coded bit `y` of the last [`Self::predict`].
    #[inline(always)]
    fn update(&mut self, y: i32) {
        // `2^28 / p(y)`, `p(y)` in `[1, 65535]`.
        let inv = ((1u32 << 28) / self.denom(y) as u32) as i64;
        self.update_with_inv(y, inv);
    }

    /// The periodic ONS step, scaled by 2^16 (Q40) so that `A u` keeps its precision.
    #[cold]
    #[inline(never)]
    fn step(bk: &mut QpBucket) {
        let a = [
            bk.a[0] as i128 + 2 * QP_EPS,
            bk.a[1] as i128 + QP_EPS,
            bk.a[2] as i128 + 2 * QP_EPS,
        ];
        let (u0, u1) = (bk.u[0] as i128, bk.u[1] as i128);
        let c = [
            a[0] * u0 + a[1] * u1 - ((bk.g[0] as i128) << (28 + QP_GS)),
            a[1] * u0 + a[2] * u1 - ((bk.g[1] as i128) << (28 + QP_GS)),
        ];
        bk.u = qp_triangle([a[0] << 16, a[1] << 16, a[2] << 16], c);
        bk.g = [0; 2];
    }
}

/// Stage-B mixer, APM, QP, and Fixed-Share state owned independently so a second thread can run
/// Stage B while Stage A produces the next batch of [`BitRec`] records.
struct FastMixerBack<APM: ApmOps> {
    _w0_buf: AlignedBuf,
    _w1_buf: AlignedBuf,
    _w2_buf: AlignedBuf,
    w0: *mut i16,
    w1: *mut i16,
    w2: *mut i16,
    w0_vis: [u16; 256],
    w1_vis: Vec<u16>,
    w2_vis: Vec<u16>,
    lw: [i16; 3],
    fs5: FixedShareQ15,
    apm1: APM,
    apm2: APM,
    qp: Option<Box<QpMixer>>,
}

// SAFETY: `w0`/`w1`/`w2` point exclusively into owned `_w0_buf`/`_w1_buf`/`_w2_buf` (or null when
// empty), and all other fields are `Send` when `APM: Send`.
unsafe impl<APM: ApmOps + Send> Send for FastMixerBack<APM> {}

impl<APM: ApmOps> FastMixerBack<APM> {
    fn empty() -> Self {
        Self {
            _w0_buf: AlignedBuf::new(),
            _w1_buf: AlignedBuf::new(),
            _w2_buf: AlignedBuf::new(),
            w0: ptr::null_mut(),
            w1: ptr::null_mut(),
            w2: ptr::null_mut(),
            w0_vis: [0u16; 256],
            w1_vis: Vec::new(),
            w2_vis: Vec::new(),
            lw: [0i16; 3],
            fs5: FixedShareQ15::new(),
            apm1: APM::new_empty(),
            apm2: APM::new_empty(),
            qp: None,
        }
    }
}

/// One 64-byte cache-line record handed from Stage A (lookups/states) to Stage B (mixer/coder).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BitRec {
    /// [0]=x_o0, [1]=x_o1, [2..2+NH]=hashed (0 past 2+NH), [16]=x_o1p, [17]=m0, [18]=m1, [19]=0.
    x_a: [i16; 20],
    /// FixedShare Q15 inputs: cur_p[1,2,3,4,5,6,8] and mp (valid when `use_fs`).
    fs_p: [u16; 8],
    sel1: u16,
    sel2: u16,
    cx2: u16,
    c0: u8,
    y: u8,
}
const _: () = assert!(core::mem::size_of::<BitRec>() == 64);

const CC_PIPE_SLOTS: usize = 4;
const CC_PIPE_BATCH_BITS: usize = 2048; // 256 source bytes = 128 KiB/slot (512 KiB ring total)
const CC_PIPE_MIN_BYTES: usize = 16_384;
const CC_PIPE_MEM_BYTES: usize =
    CC_PIPE_SLOTS * CC_PIPE_BATCH_BITS * core::mem::size_of::<BitRec>() + (2 << 20);

// ---- Monomorphized High-Ratio Fast CM Predictor (L3-L9) ---------------------
struct FastPredictorT<
    const NH: usize,
    const NS: usize,
    const NSELS: usize,
    const N_IN: usize,
    SM: StateMapOps,
    APM: ApmOps,
    MM: MatchModelOps,
> {
    tbl: &'static Tables,
    cfg: LevelCfg,
    buf: *const u8,
    pos: u32,

    o0: [u8; 256],
    o1: Vec<u8>,
    o1p: Vec<u16>,

    ht: FastBucketTable,
    mm: MM,
    sm: [SM; NS],

    back: FastMixerBack<APM>,

    c4: u32,
    c8: u32,
    wh0: u64,
    wh1: u64,
    wlen: u8,
    bin_ema: i32,
    ic1: [u8; 256],
    ic2: Vec<u8>,

    hkey: [u64; NH],
    slot: [*mut u8; NH],
    b0_ptr: [*mut u8; NH],
    run_mask: u32,
    new_mask: u32,
    reb: [u8; NH],
    rcnt: [u8; NH],

    cur_sel1: usize,
    cur_sel2: usize,
    apm2_mask: usize,
    /// Private writable scratch bucket (16 bytes used) for run and new contexts when
    /// `BRANCHLESS_SLOTS` is enabled: zeroed at each nibble, written by the branch-free state
    /// store, never read back within the nibble (each bit uses a deeper node). On the heap so
    /// `slot` stays valid when the predictor moves; empty when disabled (uses `ZERO_BUCKET`).
    scr_buf: Vec<u8>,
    /// `eb_mask[bpos]` bit `i`: expected bit at `bpos` of run context `i` (built in `start_byte`
    /// when `BRANCHLESS_SLOTS` is enabled).
    eb_mask: [u32; 8],
}

impl<
        const NH: usize,
        const NS: usize,
        const NSELS: usize,
        const N_IN: usize,
        SM: StateMapOps,
        APM: ApmOps,
        MM: MatchModelOps,
    > FastPredictorT<NH, NS, NSELS, N_IN, SM, APM, MM>
{
    const BIG_SEL: bool = N_IN == 32;
    const W1_ROWS: usize = if Self::BIG_SEL { 4096 } else { 2048 };
    const W2_ROWS: usize = if Self::BIG_SEL { 2048 } else { 1024 };
    /// Branch-free context-slot read/store wins at L9 (`NH = 14`, -6..-8% wall) but regresses
    /// smaller `NH` (L3-L7, `NH = 5..8`) due to per-byte `eb_mask` and scratch zeroing overhead.
    const BRANCHLESS_SLOTS: bool = NH >= 14;
    /// The APM2 context bits `new` uses.
    fn apm2_bits(cfg: LevelCfg) -> usize {
        if Self::BIG_SEL && cfg.apm2_bits > 0 {
            (cfg.apm2_bits + 1).min(15)
        } else {
            cfg.apm2_bits
        }
    }

    /// Heap bytes `new(.., cfg, qp)` allocates, item for item.
    fn heap_bytes(cfg: LevelCfg, qp: bool) -> usize {
        let use_fr = NH >= 7;
        let apm2_bits = Self::apm2_bits(cfg);
        [
            if NH > 10 { 65536 } else { 0 }, // ic2
            FastBucketTable::heap_bytes(cfg.hash_mb << 20),
            MM::heap_bytes(cfg.match_bits),
            aligned_bytes(256 * N_IN * 2),
            if NSELS >= 2 { aligned_bytes(Self::W1_ROWS * N_IN * 2) } else { 0 },
            if NSELS >= 3 { aligned_bytes(Self::W2_ROWS * N_IN * 2) } else { 0 },
            if use_fr && NSELS >= 2 { Self::W1_ROWS * 2 } else { 0 },
            if use_fr && NSELS >= 3 { Self::W2_ROWS * 2 } else { 0 },
            APM::heap_bytes(256),
            if apm2_bits > 0 { APM::heap_bytes(1usize << apm2_bits) } else { 0 },
            65536 + 65536 * 2, // o1, o1p
            if qp {
                std::mem::size_of::<QpMixer>() + QP_BUCKETS * std::mem::size_of::<QpBucket>()
            } else {
                0
            },
        ]
        .into_iter()
        .fold(0, usize::saturating_add)
    }

    fn new(buf: *const u8, cfg: LevelCfg, qp: bool) -> Self {
        let tbl = tables();
        let ic2 = if NH > 10 { vec![0u8; 65536] } else { Vec::new() };
        let ht = FastBucketTable::new(cfg.hash_mb << 20);
        let mm = MM::new(cfg.match_bits, cfg.match_minlen, cfg.match_miss);
        let sm = std::array::from_fn(|_| SM::new_init(tbl));

        let mut w0_buf = AlignedBuf::alloc_zeroed(256 * N_IN * 2);
        w0_buf.as_mut_slice_i16().fill(256);
        let w0 = w0_buf.as_mut_ptr() as *mut i16;

        let (w1_buf, w1) = if NSELS >= 2 {
            let mut b = AlignedBuf::alloc_zeroed(Self::W1_ROWS * N_IN * 2);
            b.as_mut_slice_i16().fill(256);
            let p = b.as_mut_ptr() as *mut i16;
            (b, p)
        } else {
            (AlignedBuf::new(), ptr::null_mut())
        };

        let (w2_buf, w2, lw) = if NSELS >= 3 {
            let mut b = AlignedBuf::alloc_zeroed(Self::W2_ROWS * N_IN * 2);
            b.as_mut_slice_i16().fill(256);
            let p = b.as_mut_ptr() as *mut i16;
            (b, p, [768i16, 768, 768])
        } else {
            (AlignedBuf::new(), ptr::null_mut(), [1024i16, 1024, 1024])
        };

        let use_fr = NH >= 7;
        let w1_vis = if use_fr && NSELS >= 2 {
            vec![0u16; Self::W1_ROWS]
        } else {
            Vec::new()
        };
        let w2_vis = if use_fr && NSELS >= 3 {
            vec![0u16; Self::W2_ROWS]
        } else {
            Vec::new()
        };

        let apm1 = APM::new_init(256, tbl);
        let apm2_bits = Self::apm2_bits(cfg);
        let (apm2, apm2_mask) = if apm2_bits > 0 {
            let n = 1usize << apm2_bits;
            (APM::new_init(n, tbl), n - 1)
        } else {
            (APM::new_empty(), 0)
        };

        let mut s = Self {
            tbl,
            cfg,
            buf,
            pos: 0,
            o0: [0u8; 256],
            o1: vec![0u8; 65536],
            o1p: vec![32768u16; 65536],
            ht,
            mm,
            sm,
            back: FastMixerBack {
                _w0_buf: w0_buf,
                _w1_buf: w1_buf,
                _w2_buf: w2_buf,
                w0,
                w1,
                w2,
                w0_vis: [0u16; 256],
                w1_vis,
                w2_vis,
                lw,
                fs5: FixedShareQ15::new(),
                apm1,
                apm2,
                qp: qp.then(|| Box::new(QpMixer::new())),
            },
            c4: 0,
            c8: 0,
            wh0: 0,
            wh1: 0,
            wlen: 0,
            bin_ema: 0,
            ic1: [0u8; 256],
            ic2,
            hkey: [0u64; NH],
            slot: [ptr::null_mut(); NH],
            b0_ptr: [ptr::null_mut(); NH],
            run_mask: 0,
            new_mask: 0,
            reb: [0u8; NH],
            rcnt: [0u8; NH],
            cur_sel1: 0,
            cur_sel2: 0,
            apm2_mask,
            scr_buf: if Self::BRANCHLESS_SLOTS { vec![0u8; 64] } else { Vec::new() },
            eb_mask: [0u32; 8],
        };
        debug_assert!(s.apm2_mask <= u16::MAX as usize);
        // SAFETY: `do_mm == false` skips the match-model update, and `cache_byte` reads nothing
        // while the fresh match pointer is 0.
        unsafe { s.start_byte(0, false) };
        s
    }

    #[inline(always)]
    fn mix_lo(k: u64, hi_nib: i32) -> u64 {
        k ^ ((hi_nib as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
    }

    #[inline(always)]
    fn build_keys(&mut self) {
        let c1 = (self.c4 & 255) as usize;
        let ic1v = if NH > 8 { self.ic1[c1] } else { 0 };
        let ic2v = if NH > 10 {
            // SAFETY: `ic2` has 65536 entries when `NH > 10` and `c4 & 0xffff < 65536`.
            unsafe { *self.ic2.get_unchecked((self.c4 & 0xffff) as usize) }
        } else {
            0
        };
        self.hkey =
            Self::keys_of(self.c4, self.c8, self.wh0, self.wh1, self.bin_ema, self.pos, ic1v, ic2v);
    }

    /// The `NH` context keys of a byte, from its context: the history `c4`/`c8`, the word hashes
    /// `wh0`/`wh1`, `bin_ema`, `pos`, and the values `ic1[c1]` and `ic2[c4 & 0xffff]`
    /// (`ic1v`/`ic2v`, read only when `NH > 8` / `NH > 10`). Pure, so the encoder can compute the
    /// next byte's keys ahead (`peek_keys`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn keys_of(
        c4: u32,
        c8: u32,
        wh0: u64,
        wh1: u64,
        bin_ema: i32,
        pos: u32,
        ic1v: u8,
        ic2v: u8,
    ) -> [u64; NH] {
        let mut k = [0u64; NH];
        let c1 = c4 & 255;
        let c2 = (c4 >> 8) & 255;
        let c3 = (c4 >> 16) & 255;
        let c4b = (c4 >> 24) & 255;
        let c5 = c8 & 255;
        let c6 = (c8 >> 8) & 255;
        let is_bin = bin_ema >= 384;

        k[0] = (((c4 & 0xffff) as u64) << 8) | 0x01;
        k[1] = (((c4 & 0x00ff_ffff) as u64) << 8) | 0x02;
        if is_bin {
            // Binary regime: replace garbage word hash with high-nibble 3-byte + c1 context.
            let nib = (c1 as u64)
                | (((c2 & 0xF0) as u64) << 8)
                | (((c3 & 0xF0) as u64) << 12)
                | (((c4b & 0xF0) as u64) << 16);
            k[2] = (nib << 8) | 0x23;
        } else {
            k[2] = ((wh0 ^ (c1 as u64).wrapping_mul(0x517C_C1B7_2722_0A95)) << 8) | 0x03;
        }
        if NH > 3 {
            k[3] = ((c4 as u64) << 8) | 0x04;
        }
        if NH > 4 {
            if is_bin {
                // Binary regime: alignment phase (pos & 3) + c1 + high nibble of c2.
                k[4] = ((((pos & 3) as u64) | ((c1 as u64) << 2) | (((c2 & 0xF0) as u64) << 10))
                    << 8)
                    | 0x25;
            } else {
                k[4] = ((wh0 ^ wh1.wrapping_mul(0x9E37_79B9_7F4A_7C15)) << 8) | 0x05;
            }
        }
        if NH > 5 {
            k[5] = (((c1 as u64) | ((c3 as u64) << 8)) << 8) | 0x06;
        }
        if NH > 6 {
            k[6] = ((c4 as u64) | ((c5 as u64) << 32)) ^ 0x0700_0000_0000_0007;
        }
        if NH > 7 {
            k[7] = ((c4 as u64) | ((c5 as u64) << 32) | ((c6 as u64) << 40))
                ^ 0x0800_0000_0000_0008;
        }
        if NH > 8 {
            k[8] = (((ic1v as u64) << 8) | (c1 as u64)) ^ 0x0900_0000_0000_0009;
        }
        if NH > 9 {
            k[9] = (((c2 as u64) | ((c4b as u64) << 8)) << 8) | 0x0a;
        }
        if NH > 10 {
            let idx = (c4 & 0xffff) as u64;
            k[10] = (((ic2v as u64) << 16) | idx) ^ 0x0b00_0000_0000_000b;
        }
        if NH > 11 {
            if is_bin {
                // Binary regime: stride-4 (c4b, c8b) + alignment phase.
                let c8b = (c8 >> 24) & 255;
                k[11] = ((((pos & 3) as u64) | ((c4b as u64) << 2) | ((c8b as u64) << 10)) << 8)
                    | 0x2c;
            } else {
                k[11] = (wh0 << 8) | 0x0c;
            }
        }
        if NH > 12 {
            if is_bin {
                // Stride-2 (c2, c4b, c6) + even/odd byte phase.
                k[12] = ((((pos & 1) as u64)
                    | ((c2 as u64) << 1)
                    | ((c4b as u64) << 9)
                    | ((c6 as u64) << 17))
                    << 8)
                    | 0x2d;
            } else {
                // Order-8 full 8-byte history hash.
                k[12] = ((c4 as u64) ^ (c8 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0x0d00_0000_0000_000d;
            }
        }
        if NH > 13 {
            if is_bin {
                // Delta-1 + Delta-2 + alignment phase for smooth binary signals.
                let d1 = c1.wrapping_sub(c2) & 255;
                let d2 = c2.wrapping_sub(c3) & 255;
                k[13] = (((d1 as u64) | ((d2 as u64) << 8) | (((pos & 3) as u64) << 16)) << 8)
                    | 0x2e;
            } else {
                // Previous word + current byte (bridges word boundaries).
                k[13] = ((wh1 ^ (c1 as u64).wrapping_mul(0x517C_C1B7_2722_0A95)) << 8) | 0x0e;
            }
        }
        k
    }

    /// Encoder look-ahead: the keys `finish_byte(byte)` will give the next byte, without
    /// changing any state. Mirrors the context update of `finish_byte`, including its writes
    /// `ic1[c1] = byte` and `ic2[c4 & 0xffff] = byte` that the next byte's keys read back.
    #[inline(always)]
    fn peek_keys(&self, byte: u8) -> [u64; NH] {
        let c1_old = self.c4 & 255;
        let c8 = (self.c8 << 8) | (self.c4 >> 24);
        let c4 = (self.c4 << 8) | (byte as u32);
        let is_ctrl =
            (byte < 32 && byte != b'\n' && byte != b'\r' && byte != b'\t') || byte == 0x7F;
        let bin_ema = self.bin_ema + ((((is_ctrl as i32) << 12) - self.bin_ema) >> 6);
        let mut wh0 = self.wh0;
        let mut wh1 = self.wh1;
        if bin_ema >= 384 {
            wh0 = 0;
        } else if (byte.is_ascii_alphabetic() || byte >= 128) && self.wlen < 24 {
            let lc = if byte.is_ascii_uppercase() {
                byte + 32
            } else {
                byte
            };
            wh0 = wh0.wrapping_mul(0x9E37_79B1).wrapping_add(lc as u64 + 1);
        } else if wh0 != 0 {
            wh1 = wh0;
            wh0 = 0;
        }
        let ic1v = if NH <= 8 {
            0
        } else if c1_old == byte as u32 {
            byte
        } else {
            self.ic1[byte as usize]
        };
        let ic2v = if NH <= 10 {
            0
        } else if (self.c4 & 0xffff) == (c4 & 0xffff) {
            byte
        } else {
            // SAFETY: `ic2` has 65536 entries when `NH > 10` and `c4 & 0xffff < 65536`.
            unsafe { *self.ic2.get_unchecked((c4 & 0xffff) as usize) }
        };
        Self::keys_of(c4, c8, wh0, wh1, bin_ema, self.pos + 1, ic1v, ic2v)
    }

    /// Encoder look-ahead, at the start of the byte: prefetches and returns the low-nibble
    /// bucket preps of every context that may look one up while `byte` is coded, i.e. each
    /// context that is not new and not a run that `byte` continues. `start_low_nibble` looks up
    /// the contexts outside runs and those whose run broke in the high nibble; `promote_run`
    /// looks up the low-nibble bucket of a run that breaks in the low nibble (same key: the high
    /// nibble of `reb[i]` is the high nibble of `byte`). The other entries stay `EMPTY`.
    #[inline(always)]
    fn prep_low_nibble_ahead(&self, byte: u8) -> [BucketPrep; NH] {
        let hi = (byte >> 4) as i32;
        let mut need = !self.new_mask & ((1u32 << NH) - 1);
        let mut rm = self.run_mask;
        while rm != 0 {
            let i = rm.trailing_zeros() as usize;
            rm &= rm - 1;
            if self.reb[i] == byte {
                need &= !(1u32 << i);
            }
        }
        let mut lo = [BucketPrep::EMPTY; NH];
        while need != 0 {
            let i = need.trailing_zeros() as usize;
            need &= need - 1;
            lo[i] = self.ht.prep_prefetch(Self::mix_lo(self.hkey[i], hi));
        }
        lo
    }

    /// `start_low_nibble` with the preps of `prep_low_nibble_ahead` (encoder): the same lookups
    /// in the same order. Every context looked up here has its entry filled: it is not new
    /// (`new_mask` is fixed for the byte) and not in a run, so either it was not in a run at the
    /// start of the byte, or its run broke in the high nibble and `reb[i] != byte`.
    #[inline(always)]
    fn start_low_nibble_pre(&mut self, lo: &[BucketPrep; NH], hi_nib: i32) {
        let skip = self.run_mask | self.new_mask;
        if Self::BRANCHLESS_SLOTS {
            // SAFETY: `scr_buf` holds 64 bytes when `BRANCHLESS_SLOTS`; run and new contexts
            // start the nibble on zeros.
            unsafe { ptr::write_bytes(self.scr_buf.as_mut_ptr(), 0, 16) };
        }
        for i in 0..NH {
            if ((skip >> i) & 1) == 0 {
                #[cfg(any(test, debug_assertions))]
                self.check_ahead_prep(lo[i], Self::mix_lo(self.hkey[i], hi_nib));
                self.slot[i] = self.ht.find_pre(lo[i]);
            }
        }
        let _ = hi_nib;
    }

    /// Look-ahead check (tests and debug builds): `prep` is the prep of `key`.
    #[cfg(any(test, debug_assertions))]
    fn check_ahead_prep(&self, prep: BucketPrep, key: u64) {
        let want = self.ht.prep_prefetch(key);
        assert!(
            prep.base == want.base && prep.chk == want.chk,
            "cc look-ahead: bucket prep differs at pos {}",
            self.pos
        );
        #[cfg(test)]
        AHEAD_CHECKS.with(|c| c.set(c.get() + 1));
    }

    /// Looks up the per-byte context buckets and (if `do_mm`) updates the match model.
    ///
    /// # Safety
    /// If `do_mm`, `self.buf[0..self.pos]` must be readable and `mm_h` must come from
    /// `self.mm.prep_prefetch(self.buf, self.pos)`.
    #[inline(always)]
    unsafe fn start_byte(&mut self, mm_h: u64, do_mm: bool) {
        self.build_keys();

        let mut preps = [BucketPrep::EMPTY; NH];
        for i in 0..NH {
            preps[i] = self.ht.prep_prefetch(self.hkey[i]);
        }
        // SAFETY: forwarded from the caller; `preps` matches `self.hkey`.
        unsafe { self.start_byte_preps(&preps, mm_h, do_mm) }
    }

    /// `start_byte` once the keys are in `self.hkey`.
    ///
    /// # Safety
    /// As `start_byte`, and `preps[i]` must equal `self.ht.prep_prefetch(self.hkey[i])`.
    #[inline(always)]
    unsafe fn start_byte_preps(&mut self, preps: &[BucketPrep; NH], mm_h: u64, do_mm: bool) {
        // SAFETY: caller ensures `self.buf[0..self.pos]` is readable when `do_mm` is true,
        // and `find_pre` returns valid 16-byte bucket pointers.
        unsafe {
            if do_mm {
                self.mm.byte_update_pre(self.buf, self.pos, mm_h);
            }

            let c1 = self.c4 & 255;
            prefetch_t0(self.o1.as_ptr().add((c1 as usize) << 8));
            if N_IN == 32 || NH <= 10 {
                prefetch_t0(self.o1p.as_ptr().add((c1 as usize) << 8) as *const u8);
            }
            if NSELS >= 2 {
                self.cur_sel1 = if Self::BIG_SEL {
                    (c1 >> 4) as usize
                } else {
                    (c1 >> 5) as usize
                };
            }
            if NSELS >= 3 {
                let ms = self.mm.state_sel();
                self.cur_sel2 = if Self::BIG_SEL {
                    let regime = if self.bin_ema >= 384 {
                        (self.pos & 1) as usize
                    } else {
                        usize::from(self.wh0 != 0)
                    };
                    ms | (regime << 2)
                } else {
                    ms
                };
            }

            self.run_mask = 0;
            self.new_mask = 0;
            let scratch = if Self::BRANCHLESS_SLOTS {
                let p = self.scr_buf.as_mut_ptr();
                ptr::write_bytes(p, 0, 16);
                p
            } else {
                ZERO_BUCKET.as_ptr() as *mut u8
            };
            for i in 0..NH {
                let b = self.ht.find_pre(preps[i]);
                self.b0_ptr[i] = b;
                let b1 = *b.add(1);
                if b1 == 255 {
                    self.run_mask |= 1u32 << i;
                    self.reb[i] = *b.add(2);
                    self.rcnt[i] = *b.add(3);
                    self.slot[i] = scratch;
                } else if b1 == 0 {
                    self.new_mask |= 1u32 << i;
                    self.slot[i] = scratch;
                } else {
                    self.slot[i] = b;
                }
            }
            if Self::BRANCHLESS_SLOTS {
                self.eb_mask = [0u32; 8];
                let mut rmm = self.run_mask;
                while rmm != 0 {
                    let i = rmm.trailing_zeros() as usize;
                    rmm &= rmm - 1;
                    let eb = self.reb[i] as u32;
                    for (k, m) in self.eb_mask.iter_mut().enumerate() {
                        *m |= ((eb >> (7 - k)) & 1) << i;
                    }
                }
            }
            self.mm.cache_byte(self.buf);
        }
    }

    #[inline(always)]
    fn start_low_nibble(&mut self, hi_nib: i32) {
        let mut preps = [BucketPrep::EMPTY; NH];
        let mut active = [0usize; NH];
        let mut na = 0usize;
        let skip = self.run_mask | self.new_mask;
        if Self::BRANCHLESS_SLOTS {
            // SAFETY: `scr_buf` holds 64 bytes when `BRANCHLESS_SLOTS`; run and new contexts
            // start the nibble on zeros.
            unsafe { ptr::write_bytes(self.scr_buf.as_mut_ptr(), 0, 16) };
        }
        for i in 0..NH {
            if ((skip >> i) & 1) == 0 {
                preps[na] = self.ht.prep_prefetch(Self::mix_lo(self.hkey[i], hi_nib));
                active[na] = i;
                na += 1;
            }
        }
        for k in 0..na {
            self.slot[active[k]] = self.ht.find_pre(preps[k]);
        }
    }

    /// Converts the inline run bucket `i` back into a regular bit-history bucket.
    ///
    /// # Safety
    /// `self.b0_ptr[i]` must point to a live 16-byte bucket of `self.ht` (set by `start_byte`).
    #[cold]
    unsafe fn promote_run(&mut self, i: usize, bpos: i32, bit: i32) {
        let b0 = self.b0_ptr[i];
        let eb = self.reb[i];
        let cnt = self.rcnt[i] as usize;
        let cnt1 = if cnt < 255 { cnt + 1 } else { 255 };
        // SAFETY: `b0` and `b4` point to valid 16-byte buckets, `nd` stays in `1..16`.
        unsafe {
            ptr::write_bytes(b0.add(1), 0, 15);
            let mut nd = 1usize;
            for k in 0..4i32 {
                let eb_k = ((eb >> (7 - k)) & 1) as usize;
                *b0.add(nd) = if bpos >= 4 || k < bpos {
                    self.tbl.rs[eb_k][cnt1]
                } else if k == bpos {
                    self.tbl.ns[self.tbl.rs[eb_k][cnt] as usize][bit as usize]
                } else {
                    self.tbl.rs[eb_k][cnt]
                };
                nd = (nd << 1) | eb_k;
            }
            if bpos >= 4 {
                let b4 = self.ht.find(Self::mix_lo(self.hkey[i], ((eb >> 4) & 15) as i32));
                ptr::write_bytes(b4.add(1), 0, 15);
                nd = 1;
                for k in 4..8i32 {
                    let eb_k = ((eb >> (7 - k)) & 1) as usize;
                    *b4.add(nd) = if k < bpos {
                        self.tbl.rs[eb_k][cnt1]
                    } else if k == bpos {
                        self.tbl.ns[self.tbl.rs[eb_k][cnt] as usize][bit as usize]
                    } else {
                        self.tbl.rs[eb_k][cnt]
                    };
                    nd = (nd << 1) | eb_k;
                }
                self.slot[i] = b4;
            } else {
                self.slot[i] = b0;
            }
        }
        self.run_mask &= !(1u32 << i);
    }

    /// Predicts, codes and learns one bit. `AVX2` picks the kernels and codes the same bits.
    ///
    /// # Safety
    /// As `step_bit_in`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn step_bit<C: BitCoder, const AVX2: bool>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
        c2_hi: usize,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                return self.step_bit_avx2(coder, bit_in, c0, bpos, nnode, c1, c2_hi);
            }
            self.step_bit_scalar(coder, bit_in, c0, bpos, nnode, c1, c2_hi)
        }
    }

    // Not `inline(always)`: a byte has two call sites, which share one copy when that is cheaper.
    /// # Safety
    /// As `step_bit_in`; the CPU must have AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn step_bit_avx2<C: BitCoder>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
        c2_hi: usize,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe { self.step_bit_in::<C, true>(coder, bit_in, c0, bpos, nnode, c1, c2_hi) }
    }

    /// # Safety
    /// As `step_bit_in`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn step_bit_scalar<C: BitCoder>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
        c2_hi: usize,
    ) -> i32 {
        // SAFETY: forwarded from the caller.
        unsafe { self.step_bit_in::<C, false>(coder, bit_in, c0, bpos, nnode, c1, c2_hi) }
    }

    /// Predicts, codes and learns one bit. `AVX2` picks the kernels and codes the same bits.
    ///
    /// # Safety
    /// `start_byte` (and `start_low_nibble` for `bpos >= 4`) must have set up `self.slot` /
    /// `self.b0_ptr` for the current nibble; `c0` must be in `1..256`, `nnode` in `1..16`, `c1 < 256`.
    /// With `AVX2`, the CPU must have it.
    // Per-bit hot path: scalar register arguments (inlined into `encode_byte`/`decode_byte`);
    // bundling them into a struct buys nothing and risks codegen drift.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn step_bit_in<C: BitCoder, const AVX2: bool>(
        &mut self,
        coder: &mut C,
        bit_in: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
        c2_hi: usize,
    ) -> i32 {
        // SAFETY: `c0` in 1..256, `c1` in 0..256, `nnode` in 1..16, slots point to valid
        // 16-byte buckets, read-only `ZERO_BUCKET` (`!BRANCHLESS_SLOTS`), or the private 64-byte
        // `scr_buf` (`BRANCHLESS_SLOTS`), `rcnt` < 256 indexes `rs`, weight tables are 32-byte
        // aligned.
        unsafe {
            let tbl = self.tbl;
            let rm = self.run_mask;
            let nm = self.new_mask;
            let cx2 = ((((c1 as usize) << 8) | (c0 as usize)) ^ c2_hi) & self.apm2_mask;
            self.back.apm2.prefetch(cx2);
            let row1 = if NSELS >= 2 {
                let r = self.back.w1.add(((self.cur_sel1 << 8) | (c0 as usize)) * N_IN);
                prefetch_t0(r as *const u8);
                r
            } else {
                ptr::null_mut()
            };
            let row2 = if NSELS >= 3 {
                let r = self.back.w2.add(((self.cur_sel2 << 8) | (c0 as usize)) * N_IN);
                prefetch_t0(r as *const u8);
                r
            } else {
                ptr::null_mut()
            };

            let mut x = Align64([0i16; 32]);
            let mut cur_st = [0u8; NS];

            let o1_idx = ((c1 << 8) | (c0 as u32)) as usize;
            cur_st[0] = *self.o0.get_unchecked(c0 as usize);
            cur_st[1] = *self.o1.get_unchecked(o1_idx);
            let mut cur_p = [2048i32; NS];
            cur_p[0] = self.sm[0].p(cur_st[0]);
            let p_o1 = self.sm[1].p(cur_st[1]);
            cur_p[1] = p_o1;
            let x_o0 = tbl.stretch(cur_p[0]) as i16;
            let x_o1 = tbl.stretch(p_o1) as i16;
            // With AVX2 only the hashed lanes go through `x.0`; the others stay in registers.
            if !AVX2 {
                x.0[0] = x_o0;
                x.0[1] = x_o1;
            }

            let shift = 7 - bpos;
            for i in 0..NH {
                let s = if Self::BRANCHLESS_SLOTS {
                    // Both candidates are always loadable (run and new slots point at `scr_buf`):
                    // select without a branch.
                    let eb_bit = ((self.reb[i] >> shift) & 1) as usize;
                    let s_run = *tbl.rs.get_unchecked(eb_bit).get_unchecked(self.rcnt[i] as usize);
                    let s_slot = *self.slot[i].add(nnode);
                    if ((rm >> i) & 1) != 0 { s_run } else { s_slot }
                } else if ((rm >> i) & 1) != 0 {
                    let eb_bit = ((self.reb[i] >> shift) & 1) as usize;
                    *tbl.rs.get_unchecked(eb_bit).get_unchecked(self.rcnt[i] as usize)
                } else {
                    *self.slot[i].add(nnode)
                };
                cur_st[2 + i] = s;
                let pm = self.sm[2 + i].p(s);
                cur_p[2 + i] = pm;
                x.0[2 + i] = tbl.stretch(pm) as i16;
            }

            let (m0, m1, mp) = self.mm.predict(c0, bpos, tbl);
            let use_fs = (N_IN == 16 && (7..=8).contains(&NH)) || N_IN == 32;
            let x_o1p = if N_IN == 32 || NH <= 10 {
                tbl.stretch((*self.o1p.get_unchecked(o1_idx) >> 4) as i32) as i16
            } else {
                0
            };
            // Q15 Fixed-Share over o1, o2, o3, word0 / nibble3, o4, word01 / align, o5, match.
            let x_fs = if use_fs {
                #[cfg(target_arch = "x86_64")]
                let avx2 = if AVX2 {
                    use core::arch::x86_64::_mm256_set_epi64x;
                    // The loop above stored `cur_p[2..]` one `i32` at a time: read them back the
                    // same way, so each load forwards from its store (one 32-byte reload of narrow
                    // stores cannot forward and stalls on the path to the dot products).
                    let r = |i: usize| ptr::read_volatile(cur_p.as_ptr().add(i)) as u32 as u64;
                    Some(self.back.fs5.predict_vec(_mm256_set_epi64x(
                        (r(8) | ((mp as u32 as u64) << 32)) as i64,
                        (r(5) | (r(6) << 32)) as i64,
                        (r(3) | (r(4) << 32)) as i64,
                        ((p_o1 as u32 as u64) | (r(2) << 32)) as i64,
                    )))
                } else {
                    None
                };
                #[cfg(not(target_arch = "x86_64"))]
                let avx2 = None;
                let (pf, ps) = match avx2 {
                    Some(p) => p,
                    None => self.back.fs5.predict_scalar(&[
                        cur_p[1], cur_p[2], cur_p[3], cur_p[4], cur_p[5], cur_p[6], cur_p[8], mp,
                    ]),
                };
                (tbl.stretch(pf) as i16, tbl.stretch(ps) as i16)
            } else {
                (0, 0)
            };

            if AVX2 {
                // In registers: `xv` below.
            } else if N_IN == 32 {
                // 32-input layout (L8-L9): o0..o1 + NH hashed (up to 16) + o1p + bias + match + Q15 Fixed-Share.
                x.0[18] = x_o1p;
                x.0[19] = 256;
                x.0[20] = m0;
                x.0[21] = m1;
                if use_fs {
                    x.0[22] = x_fs.0;
                    x.0[23] = x_fs.1;
                }
            } else {
                if NH <= 10 {
                    x.0[12] = x_o1p;
                    x.0[13] = 256;
                } else if NH <= 11 {
                    x.0[13] = 256;
                }
                x.0[14] = m0;
                x.0[15] = m1;
                if use_fs {
                    x.0[10] = x_fs.0;
                    x.0[11] = x_fs.1;
                }
            }

            // The same 24 lanes as `x.0[..24]`, built in registers: a wide load of `x.0` right
            // after its 2-byte stores cannot forward and stalls. Only the lanes the hashed loop
            // stored are read back, one 2-byte load each (volatile, so they are not merged into a
            // wide load again). Arms in the order of the scalar-path writes above: the later wins.
            #[cfg(target_arch = "x86_64")]
            let xv: Packed = if AVX2 {
                use core::arch::x86_64::{_mm256_set_epi64x, _mm_set_epi64x};
                let lane = |l: usize| -> u64 {
                    let v: i16 = match l {
                        0 => x_o0,
                        1 => x_o1,
                        18 if N_IN == 32 => x_o1p,
                        19 if N_IN == 32 => 256,
                        20 if N_IN == 32 => m0,
                        21 if N_IN == 32 => m1,
                        22 if N_IN == 32 => x_fs.0,
                        23 if N_IN == 32 => x_fs.1,
                        10 if N_IN != 32 && use_fs => x_fs.0,
                        11 if N_IN != 32 && use_fs => x_fs.1,
                        12 if N_IN != 32 && NH <= 10 => x_o1p,
                        13 if N_IN != 32 && NH <= 11 => 256,
                        14 if N_IN != 32 => m0,
                        15 if N_IN != 32 => m1,
                        _ if l >= 2 && l < 2 + NH => ptr::read_volatile(x.0.as_ptr().add(l)),
                        _ => 0,
                    };
                    v as u16 as u64
                };
                let q = |k: usize| {
                    (lane(4 * k)
                        | (lane(4 * k + 1) << 16)
                        | (lane(4 * k + 2) << 32)
                        | (lane(4 * k + 3) << 48)) as i64
                };
                (_mm256_set_epi64x(q(3), q(2), q(1), q(0)), _mm_set_epi64x(q(5), q(4)))
            } else {
                core::mem::zeroed()
            };
            #[cfg(not(target_arch = "x86_64"))]
            let xv: Packed = ();

            let idx0 = c0 as usize;
            let idx1 = (self.cur_sel1 << 8) | idx0;
            let idx2 = (self.cur_sel2 << 8) | idx0;
            let row0 = self.back.w0.add(idx0 * N_IN);
            let p0_12;
            let mut st_mix;
            let mut p1_12 = 2048;
            let mut p2_12 = 2048;
            let mut st0 = 0;
            let mut st1 = 0;
            let mut st2 = 0;
            let mut x_norm2 = 0i32;

            let use_fr = NH >= 7;

            if NSELS == 3 {
                let rows = [row0 as *const i16, row1, row2];
                let (r0, r1, r2) = if use_fr {
                    let (a0, a1, a2, xn) = dot_x3_norm::<AVX2, N_IN>(&x, xv, rows);
                    x_norm2 = xn;
                    (a0, a1, a2)
                } else {
                    dot16_x3::<AVX2>(&x, xv, rows)
                };
                let d0 = r0 >> 12;
                let d1 = r1 >> 12;
                let d2 = r2 >> 12;
                p0_12 = tbl.squash(d0);
                p1_12 = tbl.squash(d1);
                p2_12 = tbl.squash(d2);
                st0 = d0.clamp(-2047, 2047);
                st1 = d1.clamp(-2047, 2047);
                st2 = d2.clamp(-2047, 2047);
                st_mix =
                    (st0 * self.back.lw[0] as i32 + st1 * self.back.lw[1] as i32 + st2 * self.back.lw[2] as i32)
                        >> 11;
            } else if NSELS == 2 {
                let rows = [row0 as *const i16, row1];
                let (r0, r1) = if use_fr {
                    let (a0, a1, xn) = dot16_x2_norm::<AVX2>(&x, xv, rows);
                    x_norm2 = xn;
                    (a0, a1)
                } else {
                    dot16_x2::<AVX2>(&x, xv, rows)
                };
                let d0 = r0 >> 12;
                let d1 = r1 >> 12;
                p0_12 = tbl.squash(d0);
                p1_12 = tbl.squash(d1);
                st0 = d0.clamp(-2047, 2047);
                st1 = d1.clamp(-2047, 2047);
                st_mix = (st0 * self.back.lw[0] as i32 + st1 * self.back.lw[1] as i32) >> 11;
            } else {
                let d0 = dot16_x1::<AVX2>(&x, xv, row0) >> 12;
                p0_12 = tbl.squash(d0);
                st_mix = d0;
            }

            st_mix = st_mix.clamp(-2047, 2047);
            let p_mix16 = tbl.squash16_clamped(st_mix);
            let p_mix12 = p_mix16 >> 4;
            let pa1 = self.back.apm1.pp(st_mix, c0 as usize);
            let p16 = (p_mix16 + 3 * pa1) >> 2;
            let pa2 = if Self::BIG_SEL {
                // `p16` is strictly in `[5, 65529]`, so `p16 >> 4` is in `[0, 4095]`.
                let st_a1 = tbl.stretch(p16 >> 4);
                self.back.apm2.pp(st_a1, cx2)
            } else {
                self.back.apm2.pp(st_mix, cx2)
            };
            let p16 = match self.back.qp.as_deref_mut() {
                // In `[1, 65535]`.
                Some(qp) => qp.predict(c0 as usize, p_mix16, pa1, pa2),
                // `p16` >= 5 and `pa2` in `[0, 65535]`, so `(p16 + pa2) >> 1` is strictly in
                // `[2, 65532]`.
                None => (p16 + pa2) >> 1,
            };

            let y = coder.step(bit_in, p16 as u32);
            // With `use_fr && NSELS == 3` (L6-L9), `fr_div_triple_and_qp` below does it.
            if !(use_fr && NSELS == 3)
                && let Some(qp) = self.back.qp.as_deref_mut()
            {
                qp.update(y);
            }

            let lim = self.cfg.sm_limit;
            self.sm[0].update(cur_st[0], y, tbl, lim);
            *self.o0.get_unchecked_mut(c0 as usize) =
                *tbl.ns.get_unchecked(cur_st[0] as usize).get_unchecked(y as usize);
            self.sm[1].update(cur_st[1], y, tbl, lim);
            *self.o1.get_unchecked_mut(o1_idx) =
                *tbl.ns.get_unchecked(cur_st[1] as usize).get_unchecked(y as usize);
            if N_IN == 32 || NH <= 10 {
                let s1 = self.o1p.get_unchecked_mut(o1_idx);
                let g = (y << 16) - y;
                *s1 = (*s1 as i32 + ((g - *s1 as i32) >> 5)) as u16;
            }

            for i in 0..NH {
                self.sm[2 + i].update(cur_st[2 + i], y, tbl, lim);
            }
            // When `BRANCHLESS_SLOTS` (`NH >= 14`, L9 only) and no run context breaks at this
            // bit (the usual case): store for every context in ascending `i` (the order matters
            // when two keys share a bucket); run and new contexts write into `scr_buf`, which
            // this nibble never reads back. Lower levels keep `ZERO_BUCKET` and branched loops.
            if Self::BRANCHLESS_SLOTS
                && (rm & (self.eb_mask[bpos as usize] ^ 0u32.wrapping_sub(y as u32))) == 0
            {
                for i in 0..NH {
                    *self.slot[i].add(nnode) =
                        *tbl.ns.get_unchecked(cur_st[2 + i] as usize).get_unchecked(y as usize);
                }
            } else {
                for i in 0..NH {
                    if ((rm >> i) & 1) != 0 {
                        if y != ((self.reb[i] >> shift) & 1) as i32 {
                            self.promote_run(i, bpos, y);
                        }
                    } else if ((nm >> i) & 1) == 0 {
                        *self.slot[i].add(nnode) =
                            *tbl.ns.get_unchecked(cur_st[2 + i] as usize).get_unchecked(y as usize);
                    }
                }
            }

            self.mm.update(y);
            if use_fs {
                self.back.fs5.update::<AVX2>(y);
            }

            let y12 = y << 12;
            let (err0, err1, err2_s) = if use_fr {
                let xn2_nat = (x_norm2 as u32 as u64) >> 12;
                let l0 = fr_warmup_lam(self.back.w0_vis.get_unchecked_mut(idx0));
                let i0 = ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
                let n0 = (y12 - p0_12) << 12;
                let d0 = l0 + i0;
                if NSELS == 3 {
                    let l1 = fr_warmup_lam(self.back.w1_vis.get_unchecked_mut(idx1));
                    let i1 =
                        ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
                    let l2 = fr_warmup_lam(self.back.w2_vis.get_unchecked_mut(idx2));
                    let i2 =
                        ((((p2_12 as u64) * ((4096 - p2_12) as u64)) * xn2_nat) >> 24) as i32;
                    fr_div_triple_and_qp::<AVX2>(
                        n0,
                        d0,
                        (y12 - p1_12) << 12,
                        l1 + i1,
                        (y12 - p2_12) << 12,
                        l2 + i2,
                        y,
                        self.back.qp.as_deref_mut(),
                    )
                } else {
                    let l1 = fr_warmup_lam(self.back.w1_vis.get_unchecked_mut(idx1));
                    let i1 =
                        ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
                    let (e0, e1) = fr_div_pair::<AVX2>(n0, d0, (y12 - p1_12) << 12, l1 + i1);
                    (e0, e1, 0)
                }
            } else {
                (
                    ((y12 - p0_12) >> 1) as i16,
                    ((y12 - p1_12) >> 1) as i16,
                    ((y12 - p2_12) >> 1) as i16,
                )
            };

            train_row::<AVX2, N_IN>(&x, xv, row0, err0);
            if NSELS >= 2 {
                train_row::<AVX2, N_IN>(&x, xv, row1, err1);
                let err2 = y12 - p_mix12;
                let nw0 = self.back.lw[0] as i32 + ((st0 * err2 + 32768) >> 16);
                let nw1 = self.back.lw[1] as i32 + ((st1 * err2 + 32768) >> 16);
                self.back.lw[0] = nw0.clamp(-4096, 4096) as i16;
                self.back.lw[1] = nw1.clamp(-4096, 4096) as i16;
            }
            if NSELS >= 3 {
                train_row::<AVX2, N_IN>(&x, xv, row2, err2_s);
                let err2 = y12 - p_mix12;
                let nw2 = self.back.lw[2] as i32 + ((st2 * err2 + 32768) >> 16);
                self.back.lw[2] = nw2.clamp(-4096, 4096) as i16;
            }

            self.back.apm1.update(y, 7);
            self.back.apm2.update(y, 7);
            y
        }
    }

    /// Adds `byte` to the history the context keys are made of.
    #[inline(always)]
    fn push_history(&mut self, byte: u8) {
        let c1 = self.c4 & 255;
        if NH > 8 {
            self.ic1[c1 as usize] = byte;
        }
        if NH > 10 {
            // SAFETY: `ic2` has length 65536 when `NH > 10`.
            unsafe { *self.ic2.get_unchecked_mut((self.c4 & 0xffff) as usize) = byte };
        }
        self.c8 = (self.c8 << 8) | (self.c4 >> 24);
        self.c4 = (self.c4 << 8) | (byte as u32);
        let is_ctrl =
            (byte < 32 && byte != b'\n' && byte != b'\r' && byte != b'\t') || byte == 0x7F;
        self.bin_ema += (((is_ctrl as i32) << 12) - self.bin_ema) >> 6;
        if self.bin_ema >= 384 {
            self.wh0 = 0;
            self.wlen = 0;
        } else if (byte.is_ascii_alphabetic() || byte >= 128) && self.wlen < 24 {
            let lc = if byte.is_ascii_uppercase() {
                byte + 32
            } else {
                byte
            };
            self.wh0 = self
                .wh0
                .wrapping_mul(0x9E37_79B1)
                .wrapping_add(lc as u64 + 1);
            self.wlen += 1;
        } else if self.wh0 != 0 {
            self.wh1 = self.wh0;
            self.wh0 = 0;
            self.wlen = 0;
        }
        self.pos += 1;
    }

    /// Advances the context after `byte` has been coded at `self.pos`.
    ///
    /// # Safety
    /// `self.buf` must be readable for `self.pos + 1` bytes, i.e. `byte` has already been stored at
    /// `buf[self.pos]` (the encoder source or the decoder output written so far). `ahead`, if
    /// given, must hold what `encode_byte` computed for the next byte from this `byte`.
    #[inline(always)]
    unsafe fn finish_byte(&mut self, byte: u8, ahead: Option<&Ahead<NH>>) {
        // SAFETY: `self.buf[0..self.pos]` is valid once `push_history` counts `byte`; `b0_ptr[i]`
        // points to valid 16-byte buckets.
        unsafe {
            self.push_history(byte);
            let mm_h = match ahead {
                Some(a) => a.mm_h,
                None => self.mm.prep_prefetch(self.buf, self.pos),
            };
            let rm = self.run_mask;
            let nm = self.new_mask;
            if (rm | nm) != 0 {
                for (i, &bp) in self.b0_ptr.iter().enumerate() {
                    if ((rm >> i) & 1) != 0 {
                        if *bp.add(1) == 255 && *bp.add(2) == byte && *bp.add(3) < 255 {
                            *bp.add(3) += 1;
                        }
                    } else if ((nm >> i) & 1) != 0 && *bp.add(1) == 0 {
                        *bp.add(1) = 255;
                        *bp.add(2) = byte;
                        *bp.add(3) = 1;
                    }
                }
            }
            match ahead {
                Some(a) => {
                    #[cfg(any(test, debug_assertions))]
                    {
                        self.build_keys();
                        assert!(
                            self.hkey == a.keys,
                            "cc look-ahead: keys differ at pos {}",
                            self.pos
                        );
                        for i in 0..NH {
                            self.check_ahead_prep(a.preps[i], self.hkey[i]);
                        }
                        assert_eq!(
                            mm_h,
                            self.mm.prep_prefetch(self.buf, self.pos),
                            "cc look-ahead: match hash differs at pos {}",
                            self.pos
                        );
                    }
                    self.hkey = a.keys;
                    self.start_byte_preps(&a.preps, mm_h, true);
                }
                None => self.start_byte(mm_h, true),
            }
        }
    }

    /// Stage A of the 2-stage encoder pipeline: performs all model lookups, context-state
    /// updates, and match-model updates for one known bit without touching `self.back`.
    #[cfg_attr(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_feature(enable = "avx2")
    )]
    #[inline]
    unsafe fn stage_a_step_bit(
        &mut self,
        y: i32,
        c0: i32,
        bpos: i32,
        nnode: usize,
        c1: u32,
        c2_hi: usize,
    ) -> BitRec {
        unsafe {
            let tbl = self.tbl;
            let rm = self.run_mask;
            let nm = self.new_mask;
            let cx2 = ((((c1 as usize) << 8) | (c0 as usize)) ^ c2_hi) & self.apm2_mask;

            let mut x_a = [0i16; 20];
            let mut cur_st = [0u8; NS];
            let mut cur_p = [2048i32; NS];

            let o1_idx = ((c1 << 8) | (c0 as u32)) as usize;
            cur_st[0] = *self.o0.get_unchecked(c0 as usize);
            cur_st[1] = *self.o1.get_unchecked(o1_idx);
            cur_p[0] = self.sm[0].p(cur_st[0]);
            let p_o1 = self.sm[1].p(cur_st[1]);
            cur_p[1] = p_o1;
            x_a[0] = tbl.stretch(cur_p[0]) as i16;
            x_a[1] = tbl.stretch(p_o1) as i16;

            let shift = 7 - bpos;
            for i in 0..NH {
                let s = if Self::BRANCHLESS_SLOTS {
                    let eb_bit = ((self.reb[i] >> shift) & 1) as usize;
                    let s_run = *tbl.rs.get_unchecked(eb_bit).get_unchecked(self.rcnt[i] as usize);
                    let s_slot = *self.slot[i].add(nnode);
                    if ((rm >> i) & 1) != 0 { s_run } else { s_slot }
                } else if ((rm >> i) & 1) != 0 {
                    let eb_bit = ((self.reb[i] >> shift) & 1) as usize;
                    *tbl.rs.get_unchecked(eb_bit).get_unchecked(self.rcnt[i] as usize)
                } else {
                    *self.slot[i].add(nnode)
                };
                cur_st[2 + i] = s;
                let pm = self.sm[2 + i].p(s);
                cur_p[2 + i] = pm;
                x_a[2 + i] = tbl.stretch(pm) as i16;
            }

            let (m0, m1, mp) = self.mm.predict(c0, bpos, tbl);
            let use_fs = (N_IN == 16 && (7..=8).contains(&NH)) || N_IN == 32;
            let x_o1p = if N_IN == 32 || NH <= 10 {
                tbl.stretch((*self.o1p.get_unchecked(o1_idx) >> 4) as i32) as i16
            } else {
                0
            };
            x_a[16] = x_o1p;
            x_a[17] = m0;
            x_a[18] = m1;

            let fs_p = if use_fs {
                [
                    p_o1 as u16,
                    cur_p[2] as u16,
                    cur_p[3] as u16,
                    cur_p[4] as u16,
                    cur_p[5] as u16,
                    cur_p[6] as u16,
                    cur_p[8] as u16,
                    mp as u16,
                ]
            } else {
                [0u16; 8]
            };

            let lim = self.cfg.sm_limit;
            self.sm[0].update(cur_st[0], y, tbl, lim);
            *self.o0.get_unchecked_mut(c0 as usize) =
                *tbl.ns.get_unchecked(cur_st[0] as usize).get_unchecked(y as usize);
            self.sm[1].update(cur_st[1], y, tbl, lim);
            *self.o1.get_unchecked_mut(o1_idx) =
                *tbl.ns.get_unchecked(cur_st[1] as usize).get_unchecked(y as usize);
            if N_IN == 32 || NH <= 10 {
                let s1 = self.o1p.get_unchecked_mut(o1_idx);
                let g = (y << 16) - y;
                *s1 = (*s1 as i32 + ((g - *s1 as i32) >> 5)) as u16;
            }
            for i in 0..NH {
                self.sm[2 + i].update(cur_st[2 + i], y, tbl, lim);
            }
            if Self::BRANCHLESS_SLOTS
                && (rm & (self.eb_mask[bpos as usize] ^ 0u32.wrapping_sub(y as u32))) == 0
            {
                for i in 0..NH {
                    *self.slot[i].add(nnode) =
                        *tbl.ns.get_unchecked(cur_st[2 + i] as usize).get_unchecked(y as usize);
                }
            } else {
                for i in 0..NH {
                    if ((rm >> i) & 1) != 0 {
                        if y != ((self.reb[i] >> shift) & 1) as i32 {
                            self.promote_run(i, bpos, y);
                        }
                    } else if ((nm >> i) & 1) == 0 {
                        *self.slot[i].add(nnode) =
                            *tbl.ns.get_unchecked(cur_st[2 + i] as usize).get_unchecked(y as usize);
                    }
                }
            }
            self.mm.update(y);

            BitRec {
                x_a,
                fs_p,
                sel1: self.cur_sel1 as u16,
                sel2: self.cur_sel2 as u16,
                cx2: cx2 as u16,
                c0: c0 as u8,
                y: y as u8,
            }
        }
    }

    #[cfg_attr(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_feature(enable = "avx2")
    )]
    #[inline]
    unsafe fn stage_a_encode_byte(&mut self, byte: u8, out: &mut Vec<BitRec>) {
        let c1 = self.c4 & 255;
        let c2_hi = (((self.c4 >> 8) & 0xf0) << 4) as usize;
        let b = byte as i32;
        let mut c0 = 1i32;
        unsafe {
            let lo = self.prep_low_nibble_ahead(byte);
            let keys = self.peek_keys(byte);
            let mut preps = [BucketPrep::EMPTY; NH];
            for i in 0..NH {
                preps[i] = self.ht.prep_prefetch(keys[i]);
            }
            let mm_h = self.mm.prep_prefetch(self.buf, self.pos + 1);
            let ahead = Ahead { keys, preps, mm_h };

            for bpos in 0..4 {
                let y = (b >> (7 - bpos)) & 1;
                out.push(self.stage_a_step_bit(y, c0, bpos, c0 as usize, c1, c2_hi));
                c0 = (c0 << 1) | y;
            }
            self.start_low_nibble_pre(&lo, c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = (b >> (7 - bpos)) & 1;
                out.push(self.stage_a_step_bit(y, c0, bpos, nn, c1, c2_hi));
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            self.finish_byte(byte, Some(&ahead));
        }
    }

    /// Stage B of the 2-stage encoder pipeline: Fixed-Share, dot products, Fisher-Rao / SGD
    /// updates, APMs, QP blend, and arithmetic coding for one batch of [`BitRec`] records.
    /// `AVX2` picks the kernels and codes the same bits.
    ///
    /// # Safety
    /// `batch` must hold records of `stage_a_step_bit` for this predictor type; with `AVX2`, the CPU
    /// must have it.
    #[inline(always)]
    unsafe fn stage_b_batch<const AVX2: bool>(
        back: &mut FastMixerBack<APM>,
        enc: &mut Encoder,
        tbl: &'static Tables,
        batch: &[BitRec],
    ) {
        let use_fs = (N_IN == 16 && (7..=8).contains(&NH)) || N_IN == 32;
        let use_fr = NH >= 7;
        let len = batch.len();
        unsafe {
            for k in 0..len {
                let rec = batch.get_unchecked(k);
                if k + 1 < len {
                    let next = batch.get_unchecked(k + 1);
                    let nc0 = next.c0 as usize;
                    back.apm2.prefetch(next.cx2 as usize);
                    if NSELS >= 2 {
                        prefetch_t0(back.w1.add((((next.sel1 as usize) << 8) | nc0) * N_IN) as *const u8);
                    }
                    if NSELS >= 3 {
                        prefetch_t0(back.w2.add((((next.sel2 as usize) << 8) | nc0) * N_IN) as *const u8);
                    }
                }
                let x_fs = if use_fs {
                    let p = &rec.fs_p;
                    #[cfg(target_arch = "x86_64")]
                    let avx2 = if AVX2 {
                        use core::arch::x86_64::_mm256_set_epi64x;
                        Some(back.fs5.predict_vec(_mm256_set_epi64x(
                            ((p[6] as u64) | ((p[7] as u64) << 32)) as i64,
                            ((p[4] as u64) | ((p[5] as u64) << 32)) as i64,
                            ((p[2] as u64) | ((p[3] as u64) << 32)) as i64,
                            ((p[0] as u64) | ((p[1] as u64) << 32)) as i64,
                        )))
                    } else {
                        None
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let avx2 = None;
                    let (pf, ps) = match avx2 {
                        Some(p) => p,
                        None => back.fs5.predict_scalar(&p.map(i32::from)),
                    };
                    (tbl.stretch(pf) as i16, tbl.stretch(ps) as i16)
                } else {
                    (0, 0)
                };

                let mut x = Align64([0i16; 32]);
                if !AVX2 {
                    let mut i = 0;
                    while i < 2 + NH {
                        x.0[i] = rec.x_a[i];
                        i += 1;
                    }
                    if N_IN == 32 {
                        x.0[18] = rec.x_a[16];
                        x.0[19] = 256;
                        x.0[20] = rec.x_a[17];
                        x.0[21] = rec.x_a[18];
                        if use_fs {
                            x.0[22] = x_fs.0;
                            x.0[23] = x_fs.1;
                        }
                    } else {
                        if use_fs {
                            x.0[10] = x_fs.0;
                            x.0[11] = x_fs.1;
                        }
                        if NH <= 10 {
                            x.0[12] = rec.x_a[16];
                        }
                        if NH <= 11 {
                            x.0[13] = 256;
                        }
                        x.0[14] = rec.x_a[17];
                        x.0[15] = rec.x_a[18];
                    }
                }

                #[cfg(target_arch = "x86_64")]
                let xv: Packed = if AVX2 {
                    use core::arch::x86_64::{_mm256_set_epi64x, _mm_set_epi64x};
                    let xa = &rec.x_a;
                    let lane = |l: usize| -> u64 {
                        let v: i16 = if N_IN == 32 {
                            match l {
                                0..=15 => xa[l],
                                18 => xa[16],
                                19 => 256,
                                20 => xa[17],
                                21 => xa[18],
                                22 if use_fs => x_fs.0,
                                23 if use_fs => x_fs.1,
                                _ => 0,
                            }
                        } else {
                            match l {
                                0..=9 => xa[l],
                                10 if use_fs => x_fs.0,
                                11 if use_fs => x_fs.1,
                                12 if NH <= 10 => xa[16],
                                13 if NH <= 11 => 256,
                                14 => xa[17],
                                15 => xa[18],
                                _ => 0,
                            }
                        };
                        v as u16 as u64
                    };
                    let q = |m: usize| {
                        (lane(4 * m)
                            | (lane(4 * m + 1) << 16)
                            | (lane(4 * m + 2) << 32)
                            | (lane(4 * m + 3) << 48)) as i64
                    };
                    (_mm256_set_epi64x(q(3), q(2), q(1), q(0)), _mm_set_epi64x(q(5), q(4)))
                } else {
                    core::mem::zeroed()
                };
                #[cfg(not(target_arch = "x86_64"))]
                let xv: Packed = ();

                let idx0 = rec.c0 as usize;
                let idx1 = ((rec.sel1 as usize) << 8) | idx0;
                let idx2 = ((rec.sel2 as usize) << 8) | idx0;
                let row0 = back.w0.add(idx0 * N_IN);
                let row1 = if NSELS >= 2 { back.w1.add(idx1 * N_IN) } else { ptr::null_mut() };
                let row2 = if NSELS >= 3 { back.w2.add(idx2 * N_IN) } else { ptr::null_mut() };
                let p0_12;
                let mut st_mix;
                let mut p1_12 = 2048;
                let mut p2_12 = 2048;
                let mut st0 = 0;
                let mut st1 = 0;
                let mut st2 = 0;
                let mut x_norm2 = 0i32;

                if NSELS == 3 {
                    let rows = [row0 as *const i16, row1, row2];
                    let (r0, r1, r2) = if use_fr {
                        let (a0, a1, a2, xn) = dot_x3_norm::<AVX2, N_IN>(&x, xv, rows);
                        x_norm2 = xn;
                        (a0, a1, a2)
                    } else {
                        dot16_x3::<AVX2>(&x, xv, rows)
                    };
                    let d0 = r0 >> 12;
                    let d1 = r1 >> 12;
                    let d2 = r2 >> 12;
                    p0_12 = tbl.squash(d0);
                    p1_12 = tbl.squash(d1);
                    p2_12 = tbl.squash(d2);
                    st0 = d0.clamp(-2047, 2047);
                    st1 = d1.clamp(-2047, 2047);
                    st2 = d2.clamp(-2047, 2047);
                    st_mix = (st0 * back.lw[0] as i32
                        + st1 * back.lw[1] as i32
                        + st2 * back.lw[2] as i32)
                        >> 11;
                } else if NSELS == 2 {
                    let rows = [row0 as *const i16, row1];
                    let (r0, r1) = if use_fr {
                        let (a0, a1, xn) = dot16_x2_norm::<AVX2>(&x, xv, rows);
                        x_norm2 = xn;
                        (a0, a1)
                    } else {
                        dot16_x2::<AVX2>(&x, xv, rows)
                    };
                    let d0 = r0 >> 12;
                    let d1 = r1 >> 12;
                    p0_12 = tbl.squash(d0);
                    p1_12 = tbl.squash(d1);
                    st0 = d0.clamp(-2047, 2047);
                    st1 = d1.clamp(-2047, 2047);
                    st_mix = (st0 * back.lw[0] as i32 + st1 * back.lw[1] as i32) >> 11;
                } else {
                    let d0 = dot16_x1::<AVX2>(&x, xv, row0) >> 12;
                    p0_12 = tbl.squash(d0);
                    st_mix = d0;
                }

                st_mix = st_mix.clamp(-2047, 2047);
                let p_mix16 = tbl.squash16_clamped(st_mix);
                let p_mix12 = p_mix16 >> 4;
                let pa1 = back.apm1.pp(st_mix, idx0);
                let p16 = (p_mix16 + 3 * pa1) >> 2;
                let cx2 = rec.cx2 as usize;
                let pa2 = if Self::BIG_SEL {
                    let st_a1 = tbl.stretch(p16 >> 4);
                    back.apm2.pp(st_a1, cx2)
                } else {
                    back.apm2.pp(st_mix, cx2)
                };
                let p16 = match back.qp.as_deref_mut() {
                    Some(qp) => qp.predict(idx0, p_mix16, pa1, pa2),
                    None => (p16 + pa2) >> 1,
                };
                let y = enc.step(rec.y as i32, p16 as u32);
                if !(use_fr && NSELS == 3)
                    && let Some(qp) = back.qp.as_deref_mut()
                {
                    qp.update(y);
                }
                if use_fs {
                    back.fs5.update::<AVX2>(y);
                }

                let y12 = y << 12;
                let (err0, err1, err2_s) = if use_fr {
                    let xn2_nat = (x_norm2 as u32 as u64) >> 12;
                    let l0 = fr_warmup_lam(back.w0_vis.get_unchecked_mut(idx0));
                    let i0 = ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
                    let n0 = (y12 - p0_12) << 12;
                    let d0 = l0 + i0;
                    if NSELS == 3 {
                        let l1 = fr_warmup_lam(back.w1_vis.get_unchecked_mut(idx1));
                        let i1 =
                            ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
                        let l2 = fr_warmup_lam(back.w2_vis.get_unchecked_mut(idx2));
                        let i2 =
                            ((((p2_12 as u64) * ((4096 - p2_12) as u64)) * xn2_nat) >> 24) as i32;
                        fr_div_triple_and_qp::<AVX2>(
                            n0,
                            d0,
                            (y12 - p1_12) << 12,
                            l1 + i1,
                            (y12 - p2_12) << 12,
                            l2 + i2,
                            y,
                            back.qp.as_deref_mut(),
                        )
                    } else {
                        let l1 = fr_warmup_lam(back.w1_vis.get_unchecked_mut(idx1));
                        let i1 =
                            ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
                        let (e0, e1) = fr_div_pair::<AVX2>(n0, d0, (y12 - p1_12) << 12, l1 + i1);
                        (e0, e1, 0)
                    }
                } else {
                    (
                        ((y12 - p0_12) >> 1) as i16,
                        ((y12 - p1_12) >> 1) as i16,
                        ((y12 - p2_12) >> 1) as i16,
                    )
                };

                train_row::<AVX2, N_IN>(&x, xv, row0, err0);
                if NSELS >= 2 {
                    train_row::<AVX2, N_IN>(&x, xv, row1, err1);
                    let err2 = y12 - p_mix12;
                    let nw0 = back.lw[0] as i32 + ((st0 * err2 + 32768) >> 16);
                    let nw1 = back.lw[1] as i32 + ((st1 * err2 + 32768) >> 16);
                    back.lw[0] = nw0.clamp(-4096, 4096) as i16;
                    back.lw[1] = nw1.clamp(-4096, 4096) as i16;
                }
                if NSELS >= 3 {
                    train_row::<AVX2, N_IN>(&x, xv, row2, err2_s);
                    let err2 = y12 - p_mix12;
                    let nw2 = back.lw[2] as i32 + ((st2 * err2 + 32768) >> 16);
                    back.lw[2] = nw2.clamp(-4096, 4096) as i16;
                }
                back.apm1.update(y, 7);
                back.apm2.update(y, 7);
            }
        }
    }

    /// Runs `stage_b_batch` with the kernels `avx2` asks for.
    ///
    /// # Safety
    /// As `stage_b_batch`; `avx2` must be what `use_avx2` returned.
    #[inline(always)]
    unsafe fn stage_b_process_batch(
        avx2: bool,
        back: &mut FastMixerBack<APM>,
        enc: &mut Encoder,
        tbl: &'static Tables,
        batch: &[BitRec],
    ) {
        // The compiler does not know `avx2` on the helper thread: the constants leave out the form
        // that never runs. Tests keep both.
        #[cfg(target_arch = "x86_64")]
        if avx2 || cfg!(all(target_feature = "avx2", not(test))) {
            // SAFETY: forwarded from the caller; the CPU has AVX2.
            return unsafe { Self::stage_b_batch_avx2(back, enc, tbl, batch) };
        }
        let _ = avx2;
        // SAFETY: forwarded from the caller.
        unsafe { Self::stage_b_batch::<false>(back, enc, tbl, batch) }
    }

    /// # Safety
    /// As `stage_b_batch`; the CPU must have AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn stage_b_batch_avx2(
        back: &mut FastMixerBack<APM>,
        enc: &mut Encoder,
        tbl: &'static Tables,
        batch: &[BitRec],
    ) {
        // SAFETY: forwarded from the caller.
        unsafe { Self::stage_b_batch::<true>(back, enc, tbl, batch) }
    }

    /// Encodes `src` into `enc` with Stage A on the calling thread and Stage B on one helper
    /// thread connected by a 4-slot L2-resident batch ring. Calls `enc.flush()` before return.
    ///
    /// # Safety
    /// As `encode_byte` for every byte in `src`.
    #[cfg_attr(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_feature(enable = "avx2")
    )]
    unsafe fn encode_pipelined(mut self, src: &[u8], enc: &mut Encoder)
    where
        APM: Send,
    {
        struct RingState {
            ready: VecDeque<Vec<BitRec>>,
            free: Vec<Vec<BitRec>>,
            done: bool,
        }
        let mut back = core::mem::replace(&mut self.back, FastMixerBack::empty());
        let tbl = self.tbl;
        let mut init_free = Vec::with_capacity(CC_PIPE_SLOTS);
        for _ in 0..(CC_PIPE_SLOTS - 1) {
            init_free.push(Vec::with_capacity(CC_PIPE_BATCH_BITS));
        }
        let first_cur = Vec::with_capacity(CC_PIPE_BATCH_BITS);
        let ring = Mutex::new(RingState {
            ready: VecDeque::with_capacity(CC_PIPE_SLOTS),
            free: init_free,
            done: false,
        });
        let cv_a = Condvar::new();
        let cv_b = Condvar::new();
        let avx2 = use_avx2();

        std::thread::scope(|scope| {
            scope.spawn(|| {
                loop {
                    let mut batch = {
                        let mut g = ring.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(b) = g.ready.pop_front() {
                                break b;
                            }
                            if g.done {
                                enc.flush();
                                return;
                            }
                            g = cv_b.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    // SAFETY: `back` and `enc` are exclusively owned by this thread; `batch` holds
                    // valid Stage-A records produced from `src`; `use_avx2` checked the CPU.
                    unsafe {
                        Self::stage_b_process_batch(avx2, &mut back, enc, tbl, &batch);
                    }
                    batch.clear();
                    let mut g = ring.lock().unwrap_or_else(|e| e.into_inner());
                    g.free.push(batch);
                    cv_a.notify_one();
                }
            });

            let mut cur = first_cur;
            for chunk in src.chunks(CC_PIPE_BATCH_BITS / 8) {
                for &b in chunk {
                    // SAFETY: caller ensures `self.buf` points to `src`.
                    unsafe {
                        self.stage_a_encode_byte(b, &mut cur);
                    }
                }
                let next_cur = {
                    let mut g = ring.lock().unwrap_or_else(|e| e.into_inner());
                    g.ready.push_back(cur);
                    cv_b.notify_one();
                    while g.free.is_empty() {
                        g = cv_a.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    g.free.pop().expect("non-empty free ring slot")
                };
                cur = next_cur;
            }
            drop(cur);
            let mut g = ring.lock().unwrap_or_else(|e| e.into_inner());
            g.done = true;
            cv_b.notify_one();
        });
    }

    /// Codes one source byte.
    ///
    /// # Safety
    /// `self.buf` must point to the live source block with `buf[0..=self.pos]` readable.
    #[inline(always)]
    unsafe fn encode_byte<const AVX2: bool>(&mut self, enc: &mut Encoder, byte: u8) {
        let c1 = self.c4 & 255;
        let c2_hi = (((self.c4 >> 8) & 0xf0) << 4) as usize;
        let b = byte as i32;
        let mut c0 = 1i32;
        // SAFETY: caller ensures `self.buf` covers `self.pos + 1` bytes.
        unsafe {
            // Look-ahead (the encoder knows the byte): request now the low-nibble lines of this
            // byte (4 bits of lead) and the next byte's context lines and match bucket (8 bits),
            // and keep the values `start_low_nibble` and `finish_byte` would compute.
            let lo = self.prep_low_nibble_ahead(byte);
            let keys = self.peek_keys(byte);
            let mut preps = [BucketPrep::EMPTY; NH];
            for i in 0..NH {
                preps[i] = self.ht.prep_prefetch(keys[i]);
            }
            // `buf[pos] == byte`, so this is the hash `finish_byte` takes after `pos += 1`.
            let mm_h = self.mm.prep_prefetch(self.buf, self.pos + 1);
            let ahead = Ahead { keys, preps, mm_h };

            for bpos in 0..4 {
                c0 = (c0 << 1)
                    | self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, c0 as usize, c1, c2_hi);
            }
            self.start_low_nibble_pre(&lo, c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, nn, c1, c2_hi);
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            self.finish_byte(byte, Some(&ahead));
        }
    }

    /// `encode_byte` without the look-ahead (the encoder up to 0.650.0), for the tests that
    /// require identical output.
    ///
    /// # Safety
    /// As `encode_byte`.
    #[cfg(test)]
    unsafe fn encode_byte_plain<const AVX2: bool>(&mut self, enc: &mut Encoder, byte: u8) {
        let c1 = self.c4 & 255;
        let c2_hi = (((self.c4 >> 8) & 0xf0) << 4) as usize;
        let b = byte as i32;
        let mut c0 = 1i32;
        // SAFETY: caller ensures `self.buf` covers `self.pos + 1` bytes.
        unsafe {
            for bpos in 0..4 {
                c0 = (c0 << 1)
                    | self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, c0 as usize, c1, c2_hi);
            }
            self.start_low_nibble(c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = self.step_bit::<_, AVX2>(enc, (b >> (7 - bpos)) & 1, c0, bpos, nn, c1, c2_hi);
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            self.finish_byte(byte, None);
        }
    }

    /// Decodes one byte into `dst_slot`.
    ///
    /// # Safety
    /// `dst_slot` must be the writable slot `self.buf + self.pos` inside the live output block, and
    /// `buf[0..self.pos]` must hold the bytes decoded so far.
    #[inline(always)]
    unsafe fn decode_byte<const AVX2: bool>(&mut self, dec: &mut Decoder, dst_slot: *mut u8) {
        let c1 = self.c4 & 255;
        let c2_hi = (((self.c4 >> 8) & 0xf0) << 4) as usize;
        let mut c0 = 1i32;
        // SAFETY: caller ensures `dst_slot` points to `self.buf.add(self.pos)` and is writable.
        unsafe {
            for bpos in 0..4 {
                c0 = (c0 << 1) | self.step_bit::<_, AVX2>(dec, 0, c0, bpos, c0 as usize, c1, c2_hi);
            }
            self.start_low_nibble(c0 & 15);
            let mut nn = 1usize;
            for bpos in 4..8 {
                let y = self.step_bit::<_, AVX2>(dec, 0, c0, bpos, nn, c1, c2_hi);
                c0 = (c0 << 1) | y;
                nn = (nn << 1) | y as usize;
            }
            let byte = (c0 & 255) as u8;
            *dst_slot = byte;
            self.finish_byte(byte, None);
        }
    }
}

// ---- Level dispatch helpers -------------------------------------------------
// The loop over the bytes picks the kernels once: all it calls is inlined into the function that has
// the target feature, so the compiler vectorises that too.
macro_rules! dispatch_encode {
    ($ty:ty, $pr:expr, $src:expr, $enc:expr) => {{
        /// # Safety
        /// `pr.buf` must point to `src`. With `AVX2`, the CPU must have it.
        #[inline(always)]
        unsafe fn run<const AVX2: bool>(mut pr: $ty, src: &[u8], enc: &mut Encoder) {
            // SAFETY: `pr.buf` points to `src.as_ptr()`, which has `src.len()` readable bytes.
            unsafe {
                for &b in src {
                    pr.encode_byte::<AVX2>(enc, b);
                }
            }
            enc.flush();
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn run_avx2(pr: $ty, src: &[u8], enc: &mut Encoder) {
            // SAFETY: forwarded from the caller.
            unsafe { run::<true>(pr, src, enc) }
        }
        let (pr, src, enc) = ($pr, $src, $enc);
        // SAFETY: `pr` was made for `src`; `use_avx2` checked the CPU.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_avx2() {
                run_avx2(pr, src, enc)
            } else {
                run::<false>(pr, src, enc)
            }
            #[cfg(not(target_arch = "x86_64"))]
            run::<false>(pr, src, enc)
        }
    }};
}

macro_rules! dispatch_decode {
    ($ty:ty, $pr:expr, $base:expr, $n:expr, $dec:expr) => {{
        /// # Safety
        /// `pr.buf` and `base` must point to the same `n` writable bytes. With `AVX2`, the CPU must
        /// have it.
        #[inline(always)]
        unsafe fn run<const AVX2: bool>(mut pr: $ty, base: *mut u8, n: usize, dec: &mut Decoder) {
            // SAFETY: `base` points to `n` writable bytes derived from a single root `dst.as_mut_ptr()`;
            // `pr.buf` derives from the same `base` and only reads `0..i` before writing `base.add(i)`.
            unsafe {
                for i in 0..n {
                    pr.decode_byte::<AVX2>(dec, base.add(i));
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn run_avx2(pr: $ty, base: *mut u8, n: usize, dec: &mut Decoder) {
            // SAFETY: forwarded from the caller.
            unsafe { run::<true>(pr, base, n, dec) }
        }
        let (pr, base, n, dec) = ($pr, $base, $n, $dec);
        // SAFETY: `pr` was made for the `n` bytes at `base`; `use_avx2` checked the CPU.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            if use_avx2() {
                run_avx2(pr, base, n, dec)
            } else {
                run::<false>(pr, base, n, dec)
            }
            #[cfg(not(target_arch = "x86_64"))]
            run::<false>(pr, base, n, dec)
        }
    }};
}

/// `qp` selects the adaptive final blend of `FLAG_QP_MIXER` (levels 3..=9 only; ignored below).
/// Heap bytes the predictor of `level` allocates (the same types as `encode_level_mt` and
/// `decode_level`): context hash table, match buckets, mixer weights, APMs, order-1 tables and,
/// with `qp`, the adaptive blend.
pub fn model_heap_bytes(level: i32, qp: bool) -> usize {
    let cfg = level_cfg(level);
    match level.clamp(1, 9) {
        1 => SuperFast::heap_bytes(cfg),
        2 => UltraFastT::<3>::heap_bytes(cfg),
        3 => FastPredictorT::<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>::heap_bytes(cfg, qp),
        4 => FastPredictorT::<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::heap_bytes(cfg, qp),
        5 => FastPredictorT::<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::heap_bytes(cfg, qp),
        6 => FastPredictorT::<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>::heap_bytes(cfg, qp),
        7 => FastPredictorT::<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>::heap_bytes(cfg, qp),
        8 => FastPredictorT::<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>::heap_bytes(cfg, qp),
        _ => FastPredictorT::<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>::heap_bytes(cfg, qp),
    }
}

macro_rules! dispatch_encode_fast {
    ($ty:ty, $pr:expr, $src:expr, $enc:expr, $spare:expr) => {{
        let pipe = if cfg!(feature = "multi-thread") && $src.len() >= CC_PIPE_MIN_BYTES {
            $spare.and_then(|s| {
                let ts = s.try_take()?;
                let ms = s.try_take_mem(CC_PIPE_MEM_BYTES)?;
                Some((ts, ms))
            })
        } else {
            None
        };
        if let Some((_ts, _ms)) = pipe {
            #[cfg_attr(
                all(target_arch = "x86_64", target_feature = "avx2"),
                target_feature(enable = "avx2")
            )]
            fn run_par(pr: $ty, src: &[u8], enc: &mut Encoder) {
                // SAFETY: `pr.buf` points to `src.as_ptr()`, which has `src.len()` readable bytes.
                unsafe {
                    pr.encode_pipelined(src, enc);
                }
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                run_par($pr, $src, $enc);
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            run_par($pr, $src, $enc);
        } else {
            dispatch_encode!($ty, $pr, $src, $enc);
        }
    }};
}

#[cfg(test)]
pub fn encode_level(level: i32, src: &[u8], enc: &mut Encoder, qp: bool) {
    encode_level_mt(level, src, enc, qp, None);
}

pub fn encode_level_mt(
    level: i32,
    src: &[u8],
    enc: &mut Encoder,
    qp: bool,
    spare: Option<&SpareThreads>,
) {
    let cfg = level_cfg(level);
    let ptr = src.as_ptr();
    #[cfg(target_arch = "x86_64")]
    if level == 3 && qp && use_avx2() {
        // SAFETY: the predictor is new and made for `src`; the CPU has AVX2.
        return unsafe { level3_avx2::encode(level3_avx2::Level3::new(ptr, cfg, qp), src, enc) };
    }
    match level.clamp(1, 9) {
        1 => dispatch_encode!(SuperFast, SuperFast::new(ptr, cfg), src, enc),
        2 => dispatch_encode!(UltraFastT<3>, UltraFastT::<3>::new(ptr, cfg), src, enc),
        3 => dispatch_encode_fast!(
            FastPredictorT<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        4 => dispatch_encode_fast!(
            FastPredictorT<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        5 => dispatch_encode_fast!(
            FastPredictorT<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        6 => dispatch_encode_fast!(
            FastPredictorT<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        7 => dispatch_encode_fast!(
            FastPredictorT<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        8 => dispatch_encode_fast!(
            FastPredictorT<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
        _ => dispatch_encode_fast!(
            FastPredictorT<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            src,
            enc,
            spare
        ),
    }
}

/// `qp` must match the value given to [`encode_level_mt`].
pub fn decode_level(level: i32, dst: &mut [u8], dec: &mut Decoder, qp: bool) {
    let cfg = level_cfg(level);
    let n = dst.len();
    let base = dst.as_mut_ptr();
    let ptr = base as *const u8;
    // End the exclusive `&mut [u8]` reborrow before passing `base` and `pr.buf` (derived from `base`)
    // into `run`, avoiding Stacked-Borrows / LLVM `noalias` UB.
    let _ = dst;
    #[cfg(target_arch = "x86_64")]
    if level == 3 && qp && use_avx2() {
        // SAFETY: the predictor is new and made for the `n` bytes at `base`; the CPU has AVX2.
        return unsafe { level3_avx2::decode(level3_avx2::Level3::new(ptr, cfg, qp), base, n, dec) };
    }
    match level.clamp(1, 9) {
        1 => dispatch_decode!(SuperFast, SuperFast::new(ptr, cfg), base, n, dec),
        2 => dispatch_decode!(UltraFastT<3>, UltraFastT::<3>::new(ptr, cfg), base, n, dec),
        3 => dispatch_decode!(
            FastPredictorT<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        4 => dispatch_decode!(
            FastPredictorT<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        5 => dispatch_decode!(
            FastPredictorT<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        6 => dispatch_decode!(
            FastPredictorT<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>,
            FastPredictorT::<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        7 => dispatch_decode!(
            FastPredictorT<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        8 => dispatch_decode!(
            FastPredictorT<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
        _ => dispatch_decode!(
            FastPredictorT<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>,
            FastPredictorT::<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>::new(ptr, cfg, qp),
            base,
            n,
            dec
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `f64` reference for [`qp_triangle`]: every stationary point of the 7 faces, infeasible
    /// ones dropped, smallest objective kept.
    fn qp_ref(m: [f64; 3], c: [f64; 2]) -> [f64; 2] {
        let f = |u: [f64; 2]| {
            0.5 * (m[0] * u[0] * u[0] + 2.0 * m[1] * u[0] * u[1] + m[2] * u[1] * u[1])
                - c[0] * u[0]
                - c[1] * u[1]
        };
        let mut cands = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        if m[0] > 0.0 {
            cands.push([c[0] / m[0], 0.0]);
        }
        if m[2] > 0.0 {
            cands.push([0.0, c[1] / m[2]]);
        }
        let den = m[0] - 2.0 * m[1] + m[2];
        if den > 0.0 {
            let t = (m[0] - m[1] - c[0] + c[1]) / den;
            cands.push([1.0 - t, t]);
        }
        let det = m[0] * m[2] - m[1] * m[1];
        if det > 0.0 {
            cands.push([(c[0] * m[2] - c[1] * m[1]) / det, (c[1] * m[0] - c[0] * m[1]) / det]);
        }
        let mut best = [0.0, 0.0];
        let mut best_f = f64::INFINITY;
        for u in cands {
            if u[0] >= 0.0 && u[1] >= 0.0 && u[0] + u[1] <= 1.0 && f(u) < best_f {
                best_f = f(u);
                best = u;
            }
        }
        best
    }

    fn obj(m: [f64; 3], c: [f64; 2], u: [f64; 2]) -> f64 {
        0.5 * (m[0] * u[0] * u[0] + 2.0 * m[1] * u[0] * u[1] + m[2] * u[1] * u[1])
            - c[0] * u[0]
            - c[1] * u[1]
    }

    /// Checks the fixed-point result against the `f64` optimum: feasible, and its objective within
    /// the Q16 rounding of the optimum.
    fn check_qp(m: [i128; 3], c: [i128; 2]) -> [i32; 2] {
        let u = qp_triangle(m, c);
        assert!(u[0] >= 0 && u[1] >= 0 && u[0] + u[1] <= 1 << 16, "infeasible {u:?} for {m:?} {c:?}");
        let mf = [m[0] as f64, m[1] as f64, m[2] as f64];
        let cf = [c[0] as f64, c[1] as f64];
        let r = qp_ref(mf, cf);
        let uf = [u[0] as f64 / 65536.0, u[1] as f64 / 65536.0];
        let (fq, fr) = (obj(mf, cf, uf), obj(mf, cf, r));
        // Gradient norm bound times a few Q16 steps (plus the 30-bit input scaling).
        let scale = mf.iter().chain(cf.iter()).fold(0.0f64, |a, &x| a.max(x.abs()));
        assert!(fq - fr <= scale * 1e-4 + 1e-9, "suboptimal {u:?} vs {r:?}: {fq} > {fr} for {m:?} {c:?}");
        u
    }

    fn face(u: [i32; 2]) -> (bool, bool, bool) {
        (u[0] == 0, u[1] == 0, u[0] + u[1] == 1 << 16)
    }

    #[test]
    fn qp_triangle_all_seven_faces() {
        // M = s I, c = M u*: the minimizer is the Euclidean projection of u* on the triangle.
        let s: i128 = 1 << 40;
        let q = |x: f64| (x * s as f64) as i128;
        let cases: [([f64; 2], [i32; 2]); 7] = [
            ([0.25, 0.375], [1 << 14, 3 << 13]), // interior
            ([-1.0, -1.0], [0, 0]),               // vertex w2
            ([2.0, -1.0], [1 << 16, 0]),          // vertex w0
            ([-1.0, 2.0], [0, 1 << 16]),          // vertex w1
            ([0.5, -1.0], [1 << 15, 0]),          // edge u1 = 0
            ([-1.0, 0.25], [0, 1 << 14]),         // edge u0 = 0
            ([1.0, 0.5], [3 << 14, 1 << 14]),     // edge u0 + u1 = 1
        ];
        for (target, want) in cases {
            let u = check_qp([s, 0, s], [q(target[0]), q(target[1])]);
            assert!((u[0] - want[0]).abs() <= 1 && (u[1] - want[1]).abs() <= 1, "{target:?}: {u:?} vs {want:?}");
            assert_eq!(face(u), face(want), "{target:?}");
        }
    }

    #[test]
    fn qp_triangle_degenerate() {
        // Zero problem: any point is optimal; the result must still be feasible.
        check_qp([0, 0, 0], [0, 0]);
        // Linear objectives pick the best vertex.
        assert_eq!(check_qp([0, 0, 0], [1, 2]), [0, 1 << 16]);
        assert_eq!(check_qp([0, 0, 0], [5, -2]), [1 << 16, 0]);
        assert_eq!(check_qp([0, 0, 0], [-1, -1]), [0, 0]);
        // Rank one, singular: M = v v^T with v = (1, -1); minimum set is a line.
        let k: i128 = 1 << 50;
        check_qp([k, -k, k], [k / 3, -k / 3]);
        check_qp([k, k, k], [k / 2, k / 2]);
        // Singular along the hypotenuse direction (den == 0) with a strong pull.
        check_qp([k, k, k], [k * 4, -k * 4]);
        // Extremes of the i128 inputs the mixers can produce.
        let big = 1i128 << 100;
        check_qp([big, big / 2, big], [-big, big]);
        check_qp([1, 0, 1], [big, big]);
    }

    #[test]
    fn qp_triangle_random_matches_f64() {
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut faces = std::collections::BTreeSet::new();
        for i in 0..200_000 {
            // PSD M from a few random outer products (rank 0..=3), magnitudes 2^0..2^60.
            let sh = (next() % 44) as u32;
            let rank = (next() % 4) as usize;
            let mut m = [0i128; 3];
            for _ in 0..rank {
                let a = ((next() >> 40) as i64 - (1 << 23)) as i128 >> (i % 3);
                let b = ((next() >> 40) as i64 - (1 << 23)) as i128;
                m[0] += (a * a) << sh >> 10;
                m[1] += (a * b) << sh >> 10;
                m[2] += (b * b) << sh >> 10;
            }
            let cs = (next() % 50) as u32;
            let c = [
                ((next() >> 32) as i32 as i128) << cs >> 16,
                ((next() >> 32) as i32 as i128) << cs >> 16,
            ];
            let u = check_qp(m, c);
            faces.insert(face(u));
        }
        // Interior, 3 edges and 3 vertices all showed up.
        assert_eq!(faces.len(), 7, "{faces:?}");
    }

    #[test]
    fn qp_mixer_no_overflow_full_range() {
        // Every probability value on every input, adversarial outcomes (always the less likely
        // bit), then long single-bucket runs at the extremes to saturate the decayed sums.
        // Integer overflow panics in this (debug-assertions) profile.
        let mut mx = QpMixer::new();
        for v in 0..=65535i32 {
            let q = [v, 65535 - v, (v * 7919) & 0xffff];
            let c0 = 1 + (v as usize % 255);
            let p = mx.predict(c0, q[0], q[1], q[2]);
            assert!((1..=65535).contains(&p));
            mx.update(i32::from(p < 32768));
        }
        for (q, y) in [([0, 65535, 0], 1), ([65535, 0, 65535], 0), ([0, 65535, 32768], 1), ([1, 1, 65535], 0)] {
            for _ in 0..(1 << 20) {
                let p = mx.predict(1, q[0], q[1], q[2]);
                assert!((1..=65535).contains(&p));
                mx.update(y);
            }
            let u = mx.b[qp_bucket(1)].u;
            assert!(u[0] >= 0 && u[1] >= 0 && u[0] + u[1] <= 1 << 16, "{u:?}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn qp_div_in_fr_lane_exhaustive_exact() {
        #[target_feature(enable = "avx2")]
        fn check_all() {
            // Verify lane 3 does not clamp to [-32767, 32767] while lanes 0..2 do.
            let (e0, e1, e2, q_max) = fr_div_quad(
                1 << 28,
                1,
                -(1 << 28),
                1,
                12345 << 12,
                4096,
                1 << 28,
                1,
            );
            assert_eq!((e0, e1, e2), (32767, -32767, 12345));
            assert_eq!(q_max, 1 << 28);
            const { assert!((1u64 << 28) <= i32::MAX as u64); }

            for d in 1i32..=65535 {
                let expected = ((1u64 << 28) / (d as u64)) as i32;
                let (a0, a1, a2, got) = fr_div_quad(
                    (d * 3) - 98_000,
                    2048 + (d & 0x3fff),
                    4096 - d,
                    4096 + (d & 0x1fff),
                    -(d << 6),
                    8192 + (d & 0xfff),
                    1 << 28,
                    d,
                );
                assert_eq!(got, expected, "lane 3 mismatch at d={d}");
                assert!((-32767..=32767).contains(&a0));
                assert!((-32767..=32767).contains(&a1));
                assert!((-32767..=32767).contains(&a2));
            }

            // Exhaustive QpMixer::update vs QpMixer::update_with_inv parity across all p in 1..=65535.
            let mut ref_mx = QpMixer::new();
            let mut simd_mx = QpMixer::new();
            for p in 1i32..=65535 {
                let c0 = 1 + (p as usize % 255);
                let q = [p, (65536 - p).min(65535), ((p * 7919) & 0xffff)];
                let p_ref = ref_mx.predict(c0, q[0], q[1], q[2]);
                let p_simd = simd_mx.predict(c0, q[0], q[1], q[2]);
                assert_eq!(p_ref, p_simd);
                let y = p & 1;
                ref_mx.update(y);
                let (_, _, _, inv) = fr_div_quad(0, 1, 0, 1, 0, 1, 1 << 28, simd_mx.denom(y));
                simd_mx.update_with_inv(y, inv as i64);
                let rb = &ref_mx.b[qp_bucket(c0)];
                let sb = &simd_mx.b[qp_bucket(c0)];
                assert_eq!((rb.a, rb.g, rb.u, rb.n), (sb.a, sb.g, sb.u, sb.n), "p={p}");
            }
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2.
            unsafe { check_all() };
        }
    }

    /// `step_bit` packs the Fixed-Share inputs in pairs of `u32` per `u64` lane and calls
    /// `predict_vec`: same lanes, same results and weights as `predict_scalar` on the array,
    /// including out-of-range and negative inputs (no sign bits may leak into the next lane).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fixed_share_q15_pair_packed_vec_matches_scalar() {
        use core::arch::x86_64::_mm256_set_epi64x;
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = FixedShareQ15::new();
        let mut v = FixedShareQ15::new();
        let mut rng = 0x0f1e_2d3c_4b5a_6978u64;
        for step in 0..10_000 {
            let mut sq = [2048i32; 8];
            for slot in &mut sq {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *slot = match (rng >> 60) as u32 {
                    _ if step % 20 == 0 => 1,
                    _ if step % 20 == 1 => 4095,
                    0 => -1,
                    1 => i32::MIN,
                    2 => 0,
                    3 => 4096,
                    4 => i32::MAX,
                    _ => ((rng >> 40) as i32) & 4095,
                };
            }
            let pair = |a: i32, b: i32| ((a as u32 as u64) | ((b as u32 as u64) << 32)) as i64;
            let ps = s.predict_scalar(&sq);
            // SAFETY: the CPU has AVX2.
            let pv = unsafe {
                v.predict_vec(_mm256_set_epi64x(
                    pair(sq[6], sq[7]),
                    pair(sq[4], sq[5]),
                    pair(sq[2], sq[3]),
                    pair(sq[0], sq[1]),
                ))
            };
            assert_eq!(ps, pv, "predict mismatch at step {step}");
            let y = ((rng >> 7) & 1) as i32;
            s.update_scalar(y);
            // SAFETY: as above.
            unsafe { v.update_avx2(y) };
            assert_eq!(s.w, v.w, "weight mismatch at step {step}");
        }
    }

    fn lcg(x: u64) -> u64 {
        x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)
    }

    /// Little-endian counters with small steps, random words, zero padding and a mix of control
    /// bytes, tabs, newlines and bytes >= 128: the binary regime, with some word-hash bytes.
    pub(super) fn binary_sample(n: usize, seed: u64) -> Vec<u8> {
        let mut rng = seed | 1;
        let mut v = 0u32;
        let mut out = Vec::with_capacity(n + 8);
        while out.len() < n {
            rng = lcg(rng);
            match rng >> 61 {
                0..=3 => {
                    v = v.wrapping_add((rng >> 40) as u32 & 0xff);
                    out.extend_from_slice(&v.to_le_bytes());
                }
                4 | 5 => out.extend_from_slice(&rng.to_le_bytes()),
                6 => out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, (rng >> 32) as u8]),
                _ => out.extend_from_slice(&[0x7f, 0x1b, b'\n', b'\t', 0x80, 0xff, 0xc3, b'\r']),
            }
        }
        out.truncate(n);
        out
    }

    /// `n` bytes alternating source text (this file), upper-cased text, binary records and runs
    /// of one byte, in pieces of 2-18 KiB, so the text/binary regime and the word hashes switch
    /// often.
    pub(super) fn mixed_sample(n: usize) -> Vec<u8> {
        let text: &[u8] = include_bytes!("model.rs");
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut out = Vec::with_capacity(n + 20_000);
        let mut t = 0usize;
        while out.len() < n {
            rng = lcg(rng);
            let len = 2_000 + (rng >> 50) as usize;
            let piece = (rng >> 40) % 4;
            if piece <= 1 {
                for _ in 0..len {
                    let c = text[t % text.len()];
                    out.push(if piece == 1 { c.to_ascii_uppercase() } else { c });
                    t += 1;
                }
            } else if piece == 2 {
                out.extend(binary_sample(len, rng));
            } else {
                out.resize(out.len() + len / 4, (rng >> 8) as u8);
            }
        }
        out.truncate(n);
        out
    }

    /// Output of the encoder without look-ahead (`encode_byte_plain`).
    fn encode_plain<
        const NH: usize,
        const NS: usize,
        const NSELS: usize,
        const N_IN: usize,
        SM: StateMapOps,
        APM: ApmOps,
        MM: MatchModelOps,
    >(
        level: i32,
        src: &[u8],
        qp: bool,
    ) -> Vec<u8> {
        let mut out = vec![0u8; src.len() * 2 + 1024];
        // SAFETY: `out` outlives `enc` and is not accessed otherwise until `enc` is done.
        let mut enc = unsafe { Encoder::new(out.as_mut_ptr(), out.len()) };
        let mut pr = FastPredictorT::<NH, NS, NSELS, N_IN, SM, APM, MM>::new(
            src.as_ptr(),
            level_cfg(level),
            qp,
        );
        for &b in src {
            // SAFETY: `pr.buf` is `src`, readable up to `pr.pos + 1 <= src.len()`.
            unsafe { pr.encode_byte_plain::<false>(&mut enc, b) };
        }
        enc.flush();
        assert!(!enc.overflow);
        let n = enc.size();
        out.truncate(n);
        out
    }

    fn encode_plain_level(level: i32, src: &[u8], qp: bool) -> Vec<u8> {
        match level {
            3 => encode_plain::<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>(level, src, qp),
            4 => encode_plain::<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>(level, src, qp),
            5 => encode_plain::<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>(level, src, qp),
            6 => encode_plain::<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>(level, src, qp),
            7 => encode_plain::<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>(level, src, qp),
            8 => encode_plain::<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>(level, src, qp),
            9 => encode_plain::<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>(level, src, qp),
            _ => unreachable!("FastPredictorT levels are 3..=9"),
        }
    }

    /// Asserts that `encode_level` (with the look-ahead) checked its look-ahead values, gives
    /// the bytes of the plain encoder, and decodes back to `src`.
    fn check_lookahead(level: i32, src: &[u8], qp: bool, what: &str) {
        let before = AHEAD_CHECKS.with(|c| c.get());
        let encode = || encode_vec(level, src, qp, None);
        let out = generic_form(level, encode);
        let checked = AHEAD_CHECKS.with(|c| c.get()) - before;
        assert!(
            checked >= src.len() as u64,
            "{what} L{level}: {checked} look-ahead checks for {} bytes",
            src.len()
        );
        let plain = encode_plain_level(level, src, qp);
        assert!(
            out == plain,
            "{what} ({} bytes) L{level} qp={qp}: look-ahead output differs from the plain encoder",
            src.len()
        );
        assert!(encode() == plain, "{what} ({} bytes) L{level} qp={qp}: picked encoder", src.len());
        let mut dst = vec![0u8; src.len()];
        let mut dec = Decoder::new(&out);
        decode_level(level, &mut dst, &mut dec, qp);
        assert!(dst == src, "{what} ({} bytes) L{level}: round trip", src.len());
    }

    #[test]
    fn lookahead_short_inputs_runs_and_binary_match_plain_encoder() {
        let text: &[u8] = include_bytes!("model.rs");
        let bin = binary_sample(70_000, 7);
        for level in 3..=9 {
            for n in (0..=17).chain([255, 256]) {
                check_lookahead(level, &text[..n], true, "text prefix");
                check_lookahead(level, &bin[..n], true, "binary prefix");
            }
            // One repeated byte: the `ic1`/`ic2` entries the next byte reads are the ones
            // `finish_byte` has just written.
            check_lookahead(level, &[b'a'; 70_000], true, "run of 'a'");
            check_lookahead(level, &[0u8; 70_000], level % 2 == 0, "run of 0");
            check_lookahead(level, &bin, level % 2 == 1, "binary");
        }
    }

    #[test]
    fn lookahead_checked_over_mixed_mib() {
        let data = mixed_sample(3 << 20);
        for level in [3, 5, 7, 8] {
            check_lookahead(level, &data[..1 << 20], true, "mixed");
        }
        check_lookahead(9, &data, true, "mixed");
    }

    /// Codes `src` with the level-`level` predictor and a custom `cfg`, checks the round trip, and
    /// returns the coded bytes. `hash_mb: 0` gives a 4-bucket context table (one cache line), so
    /// every context collides, evicts and promotes runs.
    fn code_with_cfg(level: i32, cfg: LevelCfg, src: &[u8], qp: bool) -> Vec<u8> {
        macro_rules! both {
            ($ty:ty) => {{
                let mut out = vec![0u8; src.len() + src.len() / 2 + 64];
                // SAFETY: `out` holds `out.len()` writable bytes and outlives `enc`.
                let mut enc = unsafe { Encoder::new(out.as_mut_ptr(), out.len()) };
                dispatch_encode!($ty, <$ty>::new(src.as_ptr(), cfg, qp), src, &mut enc);
                assert!(!enc.overflow, "L{level}: encoder overflow");
                out.truncate(enc.size());
                let mut dst = vec![0u8; src.len()];
                let n = dst.len();
                let base = dst.as_mut_ptr();
                let mut dec = Decoder::new(&out);
                dispatch_decode!($ty, <$ty>::new(base as *const u8, cfg, qp), base, n, &mut dec);
                assert!(dst == src, "L{level} qp={qp} len={}: round trip mismatch", src.len());
                out
            }};
        }
        match level {
            3 => both!(FastPredictorT<5, 7, 1, 16, FastStateMap, FastAPM16, FastMatchModel>),
            4 => both!(FastPredictorT<6, 8, 2, 16, FastStateMap, FastAPM16, FastMatchModel>),
            5 => both!(FastPredictorT<7, 9, 2, 16, FastStateMap, FastAPM16, FastMatchModel>),
            6 => both!(FastPredictorT<8, 10, 3, 16, FastStateMap, FastAPM16, FastMatchModel>),
            7 => both!(FastPredictorT<8, 10, 3, 16, StateMap, FastAPM33, FastMatchModel3>),
            8 => both!(FastPredictorT<12, 14, 3, 32, StateMap, FastAPM33, FastMatchModel3>),
            9 => both!(FastPredictorT<14, 16, 3, 32, StateMap, FastAPM33, FastMatchModel3>),
            _ => unreachable!(),
        }
    }

    /// Text-like input with long byte runs, runs broken at every bit position, repeated phrases
    /// (matches) and noise.
    pub(super) fn slot_stress_input(len: usize) -> Vec<u8> {
        const WORDS: [&[u8]; 12] = [
            b"the ", b"of ", b"and ", b"<page>", b"compress", b"ion ", b"\n", b"  ", b"aaaaaaaa",
            b"0123456789", b"[[link]] ", b"zzzzzzzzzzzzzzzz",
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut v: Vec<u8> = Vec::with_capacity(len + 64);
        while v.len() < len {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            match (rng >> 60) as usize {
                0..=9 => v.extend_from_slice(WORDS[((rng >> 32) % 12) as usize]),
                10 | 11 => {
                    // A run of one byte, then the byte with one bit flipped.
                    let b = (rng >> 24) as u8;
                    let n = 2 + ((rng >> 16) & 31) as usize;
                    v.extend(std::iter::repeat_n(b, n));
                    v.push(b ^ (1u8 << ((rng >> 8) & 7)));
                }
                12 => v.extend((0..8).map(|k| (rng >> (k * 8)) as u8)),
                _ => {
                    let back = 1 + ((rng >> 20) as usize % 64).min(v.len().saturating_sub(1));
                    let start = v.len().saturating_sub(back);
                    let seg: Vec<u8> = v[start..].iter().copied().take(24).collect();
                    v.extend_from_slice(&seg);
                    v.push((rng >> 40) as u8);
                }
            }
        }
        v.truncate(len);
        v
    }

    fn fnv1a(h: &mut u64, bytes: &[u8]) {
        for &b in bytes.iter().chain((bytes.len() as u64).to_le_bytes().iter()) {
            *h = (*h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Coded bytes of levels 3..=9, pinned to the output of develop f8dbff0 (before the
    /// branch-free context-slot read and write), with the default table and with a 4-bucket table
    /// (constant collisions, evictions and run promotions), qp off and on, for short inputs and a
    /// 64 KiB input.
    #[test]
    fn cc_coded_bytes_pinned_l3_l9_short_and_tiny_table() {
        const LENS: [usize; 13] = [0, 1, 2, 3, 15, 16, 17, 255, 256, 257, 4097, 20000, 65536];
        let big = slot_stress_input(65536);
        let mut got = Vec::new();
        for level in 3..=9 {
            for tiny in [false, true] {
                let mut cfg = level_cfg(level);
                if tiny {
                    cfg.hash_mb = 0;
                }
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for qp in [false, true] {
                    for len in LENS {
                        fnv1a(&mut h, &code_with_cfg(level, cfg, &big[..len], qp));
                    }
                }
                got.push((level, tiny, h));
            }
        }
        for (level, tiny, h) in &got {
            eprintln!("L{level} tiny={tiny}: {h:#018x}");
        }
        let want: [(i32, bool, u64); 14] = [
            (3, false, 0x03ca19e81c80a6fa),
            (3, true, 0x6ae160919941f30d),
            (4, false, 0x944e4e96fbb57ed8),
            (4, true, 0x3fb2887e978820a2),
            (5, false, 0xef4477e534d25aa0),
            (5, true, 0x855f251561592be4),
            (6, false, 0x140604296588f994),
            (6, true, 0xf8d77a8c44feced5),
            (7, false, 0xb6f590ca4b2bf6a0),
            (7, true, 0x6a6f33641f7cdfd3),
            (8, false, 0xaa6a2ab64291dc6a),
            (8, true, 0x732e41939003c58c),
            (9, false, 0x816ee65da7eaafb4),
            (9, true, 0xfb9646fb874bcbda),
        ];
        assert_eq!(got.len(), want.len(), "golden table incomplete");
        assert_eq!(got, want, "coded bytes changed");
    }

    /// Runs `f` with the scalar kernels only.
    pub(super) fn scalar_only<R>(f: impl FnOnce() -> R) -> R {
        SCALAR_ONLY.set(true);
        let r = f();
        SCALAR_ONLY.set(false);
        r
    }

    /// Runs `f` with [`FastPredictorT`], which level 3 only takes without AVX2.
    fn generic_form<R>(level: i32, f: impl FnOnce() -> R) -> R {
        if level == 3 { scalar_only(f) } else { f() }
    }

    pub(super) fn encode_vec(level: i32, src: &[u8], qp: bool, spare: Option<&SpareThreads>) -> Vec<u8> {
        let mut out = vec![0u8; src.len() * 2 + 1024];
        // SAFETY: `out` outlives `enc` and is not accessed otherwise until `enc` is done.
        let mut enc = unsafe { Encoder::new(out.as_mut_ptr(), out.len()) };
        encode_level_mt(level, src, &mut enc, qp, spare);
        assert!(!enc.overflow);
        let n = enc.size();
        out.truncate(n);
        out
    }

    /// The scalar kernels and those picked for the CPU code the same bytes, on one thread and in the
    /// two-stage encoder, and decode each other, damaged streams included.
    #[test]
    fn picked_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        assert_eq!(use_avx2(), std::is_x86_feature_detected!("avx2"));
        assert!(!scalar_only(use_avx2));
        let spare = SpareThreads::with_mem_slack(4, 16 << 20);
        let _busy = spare.enter();
        let mut text = slot_stress_input(24_000);
        text.extend(binary_sample(8_768, 7));
        for level in 1..=9 {
            for qp in [false, true] {
                let plain = scalar_only(|| encode_vec(level, &text, qp, None));
                let what = format!("L{level} qp={qp}");
                assert!(encode_vec(level, &text, qp, None) == plain, "{what}: one thread");
                assert!(encode_vec(level, &text, qp, Some(&spare)) == plain, "{what}: two stages");
                let scalar_stages = scalar_only(|| encode_vec(level, &text, qp, Some(&spare)));
                assert!(scalar_stages == plain, "{what}: two scalar stages");

                let decode = |coded: &[u8]| {
                    let mut back = vec![0u8; text.len()];
                    decode_level(level, &mut back, &mut Decoder::new(coded), qp);
                    back
                };
                assert!(decode(&plain) == text, "{what}: decode");
                assert!(scalar_only(|| decode(&plain)) == text, "{what}: scalar decode");
                let mut bad = plain;
                let mid = bad.len() / 2;
                bad[mid] ^= 0x10;
                bad.truncate(mid + mid / 2);
                assert!(decode(&bad) == scalar_only(|| decode(&bad)), "{what}: damaged stream");
            }
        }
    }

    #[cfg(feature = "multi-thread")]
    #[test]
    fn cc_enc_stage_pipeline_matches_serial_exact() {
        let src = slot_stress_input(32_768);
        for level in 3..=9 {
            for qp in [false, true] {
                let cap = src.len() + 64;
                let mut ser_buf = unsafe { AlignedBuf::alloc_uninit(cap) };
                let mut ser_enc = unsafe { Encoder::new(ser_buf.as_mut_ptr(), cap) };
                generic_form(level, || encode_level(level, &src, &mut ser_enc, qp));
                let ser = unsafe { ser_buf.as_slice_prefix(ser_enc.size()).to_vec() };

                let spare = SpareThreads::with_mem_slack(4, 16 << 20);
                let _busy = spare.enter();
                let mut par_buf = unsafe { AlignedBuf::alloc_uninit(cap) };
                let mut par_enc = unsafe { Encoder::new(par_buf.as_mut_ptr(), cap) };
                generic_form(level, || encode_level_mt(level, &src, &mut par_enc, qp, Some(&spare)));
                let par = unsafe { par_buf.as_slice_prefix(par_enc.size()).to_vec() };

                assert!(
                    spare.helpers_started() > 0,
                    "level {level} qp={qp}: stage B helper did not start"
                );
                assert_eq!(
                    ser, par,
                    "level {level} qp={qp}: pipelined bytes differ from serial"
                );
            }
        }
    }
}
