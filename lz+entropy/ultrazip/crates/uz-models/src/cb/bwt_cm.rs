// Direct Bitwise BWT Context-Mixing Coders with:
//  - 1-byte bit-history StateTable + adaptive StateMap
//  - Exact c1-excluded Exponential-Decay Frequency Trees (ExpTree, 2 KB L1 cache)
//  - AVX2 32-entry MTF bitplane rank-tree (bit-identical scalar fallback)
//  - Mode 2 (bwt_cm_fast):   L2-resident 4-input Mix4
// Deterministic integer-only math (identical output on all CPUs/compilers).

#[cfg(target_arch = "x86_64")]
mod fast_avx2;
#[cfg(target_arch = "x86_64")]
mod ultra_avx2;
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) use ultra_avx2::tests::check_streams;

use std::sync::OnceLock;

use super::qlfc::{
    ilog2, logit_tables, mtf_find, mtf_move_to_front, quant_rank, quant_run, scan_run, Apm, BinDec,
    BinEnc, LogitTables, Mix2, Mix4, Prob15,
};

// ---- 1-byte bit-history state machine (ZPAQ / libzpaq, 256 states) ---------
/// Ported to Rust from Matt Mahoney's ZPAQ (`libzpaq.cpp`, Public Domain) 256-state bit-history machine.
struct StateTable {
    ns: [[u8; 4]; 256], // [s][0]=next on 0, [s][1]=next on 1, [s][2]=n0, [s][3]=n1
}

impl StateTable {
    fn num_states(n0: i32, n1: i32) -> i32 {
        const BOUND: [i32; 6] = [20, 48, 15, 8, 6, 5];
        if n0 < n1 {
            return Self::num_states(n1, n0);
        }
        if n0 < 0 || !(0..6).contains(&n1) || n0 > BOUND[n1 as usize] {
            return 0;
        }
        1 + i32::from(n1 > 0 && n0 + n1 <= 17)
    }

    fn discount(n: &mut i32) {
        let v = *n;
        *n = i32::from(v >= 1)
            + i32::from(v >= 2)
            + i32::from(v >= 3)
            + i32::from(v >= 4)
            + i32::from(v >= 5)
            + i32::from(v >= 7)
            + i32::from(v >= 8);
    }

    fn next_state(n0: &mut i32, n1: &mut i32, y: i32) {
        if *n0 < *n1 {
            Self::next_state(n1, n0, 1 - y);
            return;
        }
        if y != 0 {
            *n1 += 1;
            Self::discount(n0);
        } else {
            *n0 += 1;
            Self::discount(n1);
        }
        while Self::num_states(*n0, *n1) == 0 {
            if *n1 < 2 {
                *n0 -= 1;
            } else {
                *n0 = (*n0 * (*n1 - 1) + (*n1 / 2)) / *n1;
                *n1 -= 1;
            }
        }
    }

    fn build() -> Self {
        let mut t = [[[0u8; 2]; 50]; 50];
        let mut ns = [[0u8; 4]; 256];
        let mut state = 0i32;
        for i in 0..50 {
            for n1 in 0..=i {
                let n0 = i - n1;
                let n = Self::num_states(n0, n1);
                if n != 0 {
                    t[n0 as usize][n1 as usize][0] = state as u8;
                    t[n0 as usize][n1 as usize][1] = (state + n - 1) as u8;
                    state += n;
                }
            }
        }
        for n0 in 0..50 {
            for n1 in 0..50 {
                let n = Self::num_states(n0, n1);
                for y in 0..n {
                    let s = t[n0 as usize][n1 as usize][y as usize] as usize;
                    let (mut a, mut b) = (n0, n1);
                    Self::next_state(&mut a, &mut b, 0);
                    ns[s][0] = t[a as usize][b as usize][0];
                    let (mut a, mut b) = (n0, n1);
                    Self::next_state(&mut a, &mut b, 1);
                    ns[s][1] = t[a as usize][b as usize][1];
                    ns[s][2] = n0 as u8;
                    ns[s][3] = n1 as u8;
                }
            }
        }
        Self { ns }
    }
}

fn state_table() -> &'static StateTable {
    static ST: OnceLock<StateTable> = OnceLock::new();
    ST.get_or_init(StateTable::build)
}

// Compact 512-byte StateMap decay table (counts are capped at 255; max entry is 43690 <= u16::MAX).
/// Adapted from Matt Mahoney's ZPAQ (`libzpaq`, Public Domain) `StateMap` harmonic step (`131072 / (2*i + 3)`).
static DT_TABLE: [u16; 256] = {
    let mut dt = [0u16; 256];
    let mut i = 0usize;
    while i < 256 {
        dt[i] = (131072u32 / (2 * i as u32 + 3)) as u16;
        i += 1;
    }
    dt
};

// Adaptive StateMap: maps 1-byte state -> 15-bit prob (1 KB, L1 cache).
struct StateMap {
    t: [u32; 256], // high 22 bits = prob in [0..2^22), low 10 bits = count in [0..255]
}

impl StateMap {
    fn new() -> Self {
        let st = state_table();
        let mut t = [0u32; 256];
        for s in 0..256 {
            let n0 = st.ns[s][2] as u64;
            let n1 = st.ns[s][3] as u64;
            let p22 = (((2 * n1 + 1) << 22) / (2 * (n0 + n1) + 2)) as u32;
            t[s] = p22 << 10;
        }
        Self { t }
    }

    #[inline(always)]
    fn p15(&self, s: u8) -> u32 {
        // `u8` index into a 256-entry array: the bounds check is elided.
        let p = self.t[s as usize] >> 17;
        if p != 0 { p } else { 1 }
    }

    #[inline(always)]
    fn upd(&mut self, s: u8, bit: i32, dt: &[u16; 256]) {
        // `u8` / `& 255` indices into 256-entry arrays: all bounds checks are elided.
        let e = self.t[s as usize];
        let n = (e & 255) as usize;
        let pp = (e >> 10) as i32;
        let d = dt[n] as i64;
        let np = pp + ((((bit << 22) - pp) as i64 * d) >> 16) as i32;
        let nn = n + usize::from(n < 255);
        self.t[s as usize] = ((np as u32) << 10) | (nn as u32);
    }
}

// Compact 2 KB reciprocal table for normalized denominators in [512..=1023] (indexed by dnorm & 511).
static RECIP_TABLE: [u32; 512] = {
    let mut tab = [0u32; 512];
    let mut i = 0u32;
    while i < 512 {
        tab[i as usize] = ((1u64 << 25) / (512 + i) as u64) as u32;
        i += 1;
    }
    tab
};

#[inline(always)]
fn fast_prob15(num: u32, den: u32, rt: &[u32; 512]) -> u32 {
    // Precondition: callers always pass `num <= den` and `den >= 2`, so `dnorm` is strictly in
    // `512..=1023` and `num << lz` never overflows `u32`. Branchless & 100% bit-exact.
    let lz = den.leading_zeros();
    let dnorm = (den << lz) >> 22;
    let nnorm = (num << lz) >> 22;
    // `& 511` index into a 512-entry table: the bounds check is elided.
    let r = rt[(dnorm & 511) as usize];
    let p = ((nnorm as u64 * r as u64) >> 10) as u32;
    p.clamp(1, 32767)
}

// Exact Exponential-Decay 256-Symbol Frequency Tree (2 KB, L1 cache).
struct ExpTree {
    t: [u32; 512],
    inc: u32,
    decay_shift: i32,
    smooth_shift: i32,
}

impl ExpTree {
    fn new(dshift: i32, sshift: i32) -> Self {
        Self {
            t: [0u32; 512],
            inc: 256,
            decay_shift: dshift,
            smooth_shift: sshift,
        }
    }

    #[inline(never)]
    fn rescale(&mut self) {
        for v in &mut self.t[256..] {
            *v >>= 12;
        }
        for i in (1..256).rev() {
            self.t[i] = self.t[i * 2] + self.t[i * 2 + 1];
        }
        self.inc >>= 12;
        if self.inc < 256 {
            self.inc = 256;
        }
    }

    #[inline(always)]
    fn add(&mut self, c: u8, mult: u32) {
        let mut delta = self.inc * mult;
        if self.t[1] + delta >= (1u32 << 28) {
            self.rescale();
            delta = self.inc * mult;
        }
        // Siblings are written together, so that a read of both finds them in one store.
        // SAFETY: `node` goes from `256 + c <= 511` to at least 2: a pair of nodes is one of the 256
        // `u64` of `self.t`, and 1 is in it too.
        unsafe {
            let pairs = self.t.as_mut_ptr() as *mut u64;
            for up in 0..8 {
                let node = (256 + c as usize) >> up;
                let high = (node & 1) ^ usize::from(cfg!(target_endian = "big"));
                let at = pairs.add(node >> 1);
                at.write_unaligned(at.read_unaligned() + ((delta as u64) << (32 * high)));
            }
            *self.t.get_unchecked_mut(1) += delta;
        }
        let step = self.inc >> self.decay_shift;
        self.inc += if step != 0 { step } else { 1 };
        if self.inc >= (1u32 << 22) {
            self.rescale();
        }
    }

    #[inline(always)]
    fn leaf(&self, c: u8) -> u32 {
        // `256 + u8` index into a 512-entry array: the bounds check is elided.
        self.t[256 + c as usize]
    }

    #[inline(always)]
    fn prob_sym15(&self, c: u8, rt: &[u32; 512]) -> u32 {
        let sm = (self.inc >> self.smooth_shift) + 1;
        fast_prob15(self.leaf(c) + sm, self.t[1] + 256 * sm, rt)
    }

    #[inline(always)]
    fn prob_bit15_masked(
        &self,
        c0: usize,
        bpos: usize,
        tc1: u32,
        m0: u32,
        m1: u32,
        rt: &[u32; 512],
    ) -> u32 {
        // SAFETY: callers pass the bitwise context `c0` in `1..=255`, so `c0 * 2 + 1 <= 511`.
        let (w0, w1) = unsafe {
            (
                (*self.t.get_unchecked(c0 * 2)).wrapping_sub(tc1 & m0),
                (*self.t.get_unchecked(c0 * 2 + 1)).wrapping_sub(tc1 & m1),
            )
        };
        let sm = (self.inc >> (self.smooth_shift + bpos as i32)) + 1;
        fast_prob15(w1 + sm, w0 + w1 + 2 * sm, rt)
    }

    #[inline(always)]
    fn prob_bit15(&self, c0: usize, bpos: usize, c1: u8, tc1: u32, eq_c1: bool, rt: &[u32; 512]) -> u32 {
        // SAFETY: callers pass the bitwise context `c0` in `1..=255`, so `c0 * 2 + 1 <= 511`.
        let (mut w0, mut w1) = unsafe {
            (
                *self.t.get_unchecked(c0 * 2),
                *self.t.get_unchecked(c0 * 2 + 1),
            )
        };
        if eq_c1 {
            if ((c1 >> (7 - bpos)) & 1) != 0 {
                w1 -= tc1;
            } else {
                w0 -= tc1;
            }
        }
        let sm = (self.inc >> (self.smooth_shift + bpos as i32)) + 1;
        fast_prob15(w1 + sm, w0 + w1 + 2 * sm, rt)
    }
}

#[inline(always)]
fn mtf_qrank(r: usize) -> usize {
    const QR: [u8; 34] = [
        7, 0, 1, 2, 3, 3, 4, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 7,
    ];
    // SAFETY: callers only pass `r` in `1..=33`.
    unsafe { *QR.get_unchecked(r) as usize }
}

/// Bitplanes of MTF ranks `1..=32` (`mtf[1..33]`): `masks[bpos]` bit `k` = bit `7 - bpos` of `mtf[1 + k]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
fn mtf_bitplanes32_avx2(mtf: &[u8; 256], masks: &mut [u32; 8]) {
    use core::arch::x86_64::*;
    // SAFETY: unaligned 32-byte load of `mtf[1..33]`, in bounds of the 256-byte array.
    let mut v = unsafe { _mm256_loadu_si256(mtf.as_ptr().add(1) as *const __m256i) };
    for slot in masks.iter_mut() {
        *slot = _mm256_movemask_epi8(v) as u32;
        v = _mm256_add_epi8(v, v);
    }
}

#[inline(always)]
fn mtf_bitplanes32_scalar(mtf: &[u8; 256], masks: &mut [u32; 8]) {
    for (bpos, slot) in masks.iter_mut().enumerate() {
        let shift = 7 - bpos;
        let mut m = 0u32;
        for (k, &b) in mtf[1..33].iter().enumerate() {
            m |= (((b >> shift) & 1) as u32) << k;
        }
        *slot = m;
    }
}

#[inline(always)]
fn prefetch_t0(p: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: hardware prefetch hint never traps.
    unsafe {
        core::arch::x86_64::_mm_prefetch(p as *const i8, core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = p;
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Row256([u8; 256]);

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct ProbRow256([Prob15; 256]);

// ---- Mode 2: Fast L2-Resident 4-Input BWT-CM + ExpTree (~390 KB) ----
struct FastBwtCmModel {
    rep_sym: [[Prob15; 4]; 256],
    rep_loc: [[[Prob15; 16]; 4]; 8],
    rep_pair: Box<[Prob15]>, // 256 * 256
    rep_mix: [Mix4; 16],
    rep_apm: Apm<32>,

    rexp_loc: [[Prob15; 31]; 4],
    rexp_sym: [[Prob15; 8]; 256],
    rexp_mix: [Mix2; 16],
    rmant: [[Prob15; 31]; 31],

    et_fast: ExpTree,
    o1: Box<[ProbRow256]>,    // 256 * 256 (64B-aligned rows)
    skip1: Box<[ProbRow256]>, // 256 * 256 (64B-aligned rows)
    mtf_hint: [[[Prob15; 2]; 8]; 64],

    nr_mix: [[Mix4; 8]; 8],
    nr_apm: Apm<64>,
    mtf: [u8; 256],
}

impl FastBwtCmModel {
    fn new() -> Box<Self> {
        let mtf: [u8; 256] = core::array::from_fn(|i| i as u8);
        Box::new(Self {
            rep_sym: [[Prob15::default(); 4]; 256],
            rep_loc: [[[Prob15::default(); 16]; 4]; 8],
            rep_pair: vec![Prob15::default(); 65536].into_boxed_slice(),
            rep_mix: [Mix4::default(); 16],
            rep_apm: Apm::new(),
            rexp_loc: [[Prob15::default(); 31]; 4],
            rexp_sym: [[Prob15::default(); 8]; 256],
            rexp_mix: [Mix2::default(); 16],
            rmant: [[Prob15::default(); 31]; 31],
            et_fast: ExpTree::new(4, 1),
            o1: vec![ProbRow256([Prob15::default(); 256]); 256].into_boxed_slice(),
            skip1: vec![ProbRow256([Prob15::default(); 256]); 256].into_boxed_slice(),
            mtf_hint: [[[Prob15::default(); 2]; 8]; 64],
            nr_mix: [[Mix4::default(); 8]; 8],
            nr_apm: Apm::new(),
            mtf,
        })
    }

    /// Learns the first byte, which is coded without the model.
    fn start(&mut self, first: u8) {
        self.mtf.copy_within(0..usize::from(first), 1);
        self.mtf[0] = first;
        self.et_fast.add(first, 1);
    }

    /// Counts `target` and moves it, not at the front of `mtf`, there. Returns its quantized rank.
    #[inline(always)]
    fn end_symbol<const AVX2: bool>(&mut self, target: u8) -> usize {
        self.et_fast.add(target, 1);
        let r = mtf_find::<AVX2>(&self.mtf, target);
        mtf_move_to_front::<AVX2>(&mut self.mtf, r, target);
        quant_rank(r)
    }
}

pub fn bwt_cm_fast_encode(l: &[u8], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if has_ultra_avx2() {
        // SAFETY: the CPU has the features.
        return fast_encode(l, out, |m, enc, l| unsafe { fast_avx2::encode_runs(m, enc, l) });
    }
    fast_encode(l, out, fast_encode_runs);
}

/// `encode_runs` codes the bytes behind the first one: [`fast_encode_runs`], or the same in another way.
fn fast_encode(l: &[u8], out: &mut Vec<u8>, encode_runs: impl FnOnce(&mut FastBwtCmModel, &mut BinEnc, &[u8])) {
    let Some(&first) = l.first() else { return };
    let mut m = FastBwtCmModel::new();
    let mut enc = BinEnc::new(out);
    for b in (0..8).rev() {
        enc.encode(((first >> b) & 1) as i32, 16384);
    }
    m.start(first);
    encode_runs(&mut m, &mut enc, l);
    enc.flush();
}

/// Codes whether `run`, of the symbol in front, is empty, and how long it is if not. `run_q` and
/// `rank_q` are [`quant_run`] and [`quant_rank`] of what came before it.
fn code_run(
    m: &mut FastBwtCmModel,
    enc: &mut BinEnc,
    lt: &LogitTables,
    run: u32,
    [prev_run_q, prev_rank_q]: [usize; 2],
    rep_hist: u32,
) {
    let rt = &RECIP_TABLE;
    let c1 = m.mtf[0];
    let c2 = m.mtf[1];
    let is_rep = if run > 0 { 1 } else { 0 };
    // SAFETY: `c1`/`c2` are bytes (< 256), `prev_run_q = quant_run(..) <= 3`,
    // `prev_rank_q = quant_rank(..) <= 7`, `rh < 16`, so `pair_idx < 65536 == rep_pair.len()`,
    // `mctx = prev_run_q << 2 | min(prev_rank_q, 3) < 16`, and all fixed-size indices are in bounds.
    unsafe {
        let pair_idx = ((c1 as usize) << 8) | (c2 as usize);
        let rh = (rep_hist & 15) as usize;
        let x0 = lt.stretch15(m.et_fast.prob_sym15(c1, rt));
        let x1 = lt.stretch15(m.rep_sym.get_unchecked(c1 as usize).get_unchecked(prev_run_q).get());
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
        enc.encode(is_rep, (pmix + papm * 3) >> 2);
        mx.upd::<false>(x0, x1, x2, x3, is_rep, pmix, 19);
        m.rep_apm.upd(is_rep, 5);
        m.rep_sym.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_run_q).upd(is_rep, 5);
        m.rep_loc
            .get_unchecked_mut(prev_rank_q)
            .get_unchecked_mut(prev_run_q)
            .get_unchecked_mut(rh)
            .upd(is_rep, 4);
        m.rep_pair.get_unchecked_mut(pair_idx).upd(is_rep, 4);
    }
    if is_rep != 0 {
        model_run_length(m, lt, c1, run, prev_run_q, |bit, p| enc.encode(bit, p));
    }
}

/// Gives `code` the bits of the length of a run that is not empty, each with its probability.
#[inline(always)]
fn model_run_length(
    m: &mut FastBwtCmModel,
    lt: &LogitTables,
    c1: u8,
    run: u32,
    prev_run_q: usize,
    mut code: impl FnMut(i32, u32),
) {
    let e = ilog2(run).min(30);
    // SAFETY: `prev_run_q <= 3` (< 4 rows), `c1 < 256`, `k < e <= 30` (< 31), `kk <= 7` (< 8),
    // `mctx = kk << 1 | 1 <= 15` (< 16), and `b < e <= 30` for the 31x31 `rmant` table.
    unsafe {
        let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
        let rsym_row = m.rexp_sym.get_unchecked_mut(c1 as usize);
        let prq_gt1 = usize::from(prev_run_q > 1);
        for k in 0..e {
            let kk = k.min(7);
            let x0 = lt.stretch15(rexp_row.get_unchecked(k).get());
            let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
            let mctx = (kk << 1) | prq_gt1;
            let mx = m.rexp_mix.get_unchecked_mut(mctx);
            let pe = lt.squash15(mx.mix(x0, x1));
            code(1, pe);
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
            code(0, pe);
            mx.upd(x0, x1, 0, pe, 19);
            rexp_row.get_unchecked_mut(e).upd(0, 4);
            rsym_row.get_unchecked_mut(kk).upd(0, 5);
        }
        let rm_row = m.rmant.get_unchecked_mut(e);
        for b in (0..e).rev() {
            let bit = ((run >> b) & 1) as i32;
            let pm = rm_row.get_unchecked_mut(b);
            code(bit, pm.get());
            pm.upd(bit, 5);
        }
    }
}

/// Codes `l`, whose first byte `enc` has. On CPUs with AVX2, [`fast_avx2::encode_runs`] writes the
/// same bytes.
fn fast_encode_runs(m: &mut FastBwtCmModel, enc: &mut BinEnc, l: &[u8]) {
    let n = l.len();
    let lt = logit_tables();
    let rt = &RECIP_TABLE;
    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;
    let lp = l.as_ptr();

    while i < n {
        let c1 = m.mtf[0];
        // SAFETY: `lp = l.as_ptr()` with `l.len() == n`, and `i < n` (loop condition), so the
        // scanned range `i..min(n, i + 0x7FFF_FFFF)` is readable and non-empty.
        let run = unsafe { scan_run::<false>(lp, i, n.min(i.saturating_add(0x7FFF_FFFF)), c1) };

        code_run(m, enc, lt, run, [prev_run_q, prev_rank_q], rep_hist);
        rep_hist = (rep_hist << 1) | u32::from(run > 0);

        if run > 0 {
            m.et_fast.add(c1, run.min(6));
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        let target = l[i];
        i += 1;
        let m1 = m.mtf[1] as usize;
        let rflag = usize::from(prev_run_q > 0);
        // SAFETY: `o1` and `skip1` have 256 rows; `c1` and `m1` are bytes (< 256).
        let (o1_row, sk_row) = unsafe {
            (
                &mut m.o1.get_unchecked_mut(c1 as usize).0,
                &mut m.skip1.get_unchecked_mut(m1).0,
            )
        };
        // Light upfront prefetch of o1 and skip1 context rows (L2-resident).
        {
            let o1p = o1_row.as_ptr() as *const u8;
            let skp = sk_row.as_ptr() as *const u8;
            let b7 = (128 + ((target >> 1) as usize)) * 2;
            prefetch_t0(o1p);
            prefetch_t0(o1p.wrapping_add(b7));
            prefetch_t0(skp);
            prefetch_t0(skp.wrapping_add(b7));
        }

        let mut bmasks = [0u32; 8];
        mtf_bitplanes32_scalar(&m.mtf, &mut bmasks);
        let tc1 = m.et_fast.leaf(c1);
        let mut alive = 0xFFFF_FFFFu32;
        let mut eq_c1 = true;
        let mut c0 = 1usize;

        for (bpos, &bm) in bmasks.iter().enumerate() {
            let shift = 7 - bpos;
            let bit = ((target >> shift) & 1) as i32;
            if bpos == 7 && eq_c1 {
                break;
            }
            let a1 = alive & bm;
            let a0 = alive & !bm;
            let q0 = mtf_qrank(a0.trailing_zeros() as usize + 1);
            let q1 = mtf_qrank(a1.trailing_zeros() as usize + 1);
            let hctx = (q0 << 3) | q1;

            let p0 = m.et_fast.prob_bit15(c0, bpos, c1, tc1, eq_c1, rt);
            // SAFETY: `c0 < 1 << (bpos + 1) <= 256` (rows have 256 entries), `hctx = q0 << 3 | q1 < 64`
            // (`mtf_qrank` returns `<= 7`), `bpos < 8`, `rflag <= 1`.
            let (x1, x2, x3) = unsafe {
                (
                    lt.stretch15(o1_row.get_unchecked(c0).get()),
                    lt.stretch15(sk_row.get_unchecked(c0).get()),
                    lt.stretch15(
                        m.mtf_hint
                            .get_unchecked(hctx)
                            .get_unchecked(bpos)
                            .get_unchecked(rflag)
                            .get(),
                    ),
                )
            };
            let x0 = lt.stretch15(p0);
            let sub = (prev_run_q << 1) | ((alive & 1) as usize);
            // SAFETY: `bpos < 8` and `sub = prev_run_q << 1 | bit <= 7` index the `[[Mix4; 8]; 8]` table.
            let mx = unsafe { m.nr_mix.get_unchecked_mut(bpos).get_unchecked_mut(sub) };
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.nr_apm.p((bpos << 3) | sub, logit);
            enc.encode(bit, (pmix + papm * 3) >> 2);
            mx.upd::<false>(x0, x1, x2, x3, bit, pmix, 19);
            m.nr_apm.upd(bit, 5);
            // SAFETY: same indices as the reads above (`c0 < 256`, `hctx < 64`, `bpos < 8`, `rflag <= 1`).
            unsafe {
                o1_row.get_unchecked_mut(c0).upd(bit, 3);
                sk_row.get_unchecked_mut(c0).upd(bit, 4);
                m.mtf_hint
                    .get_unchecked_mut(hctx)
                    .get_unchecked_mut(bpos)
                    .get_unchecked_mut(rflag)
                    .upd(bit, 3);
            }

            eq_c1 &= (((c1 >> shift) & 1) as i32) == bit;
            alive = if bit != 0 { a1 } else { a0 };
            c0 = (c0 << 1) | bit as usize;
        }

        prev_rank_q = m.end_symbol::<false>(target);
    }
}

pub fn bwt_cm_fast_decode(inp: &[u8], l: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_ultra_avx2() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        fn avx2(inp: &[u8], l: &mut [u8]) -> bool {
            fast_decode::<true>(inp, l)
        }
        // SAFETY: the CPU has the features.
        return unsafe { avx2(inp, l) };
    }
    fast_decode::<false>(inp, l)
}

/// See [`fast_encode`].
#[inline(always)]
fn fast_decode<const AVX2: bool>(inp: &[u8], l: &mut [u8]) -> bool {
    let n = l.len();
    if n == 0 {
        return true;
    }
    if inp.len() < 4 {
        return false;
    }
    let lt = logit_tables();
    let rt = &RECIP_TABLE;
    let mut m = FastBwtCmModel::new();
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
        m.et_fast.add(c0, 1);
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;

    while i < n {
        let c1 = m.mtf[0];
        let c2 = m.mtf[1];
        let is_rep;
        // SAFETY: `c1`/`c2` are bytes (< 256), `prev_run_q = quant_run(..) <= 3`,
        // `prev_rank_q = quant_rank(..) <= 7`, `rh < 16`, so `pair_idx < 65536 == rep_pair.len()`,
        // `mctx = prev_run_q << 2 | min(prev_rank_q, 3) < 16`, and all fixed-size indices are in bounds.
        unsafe {
            let pair_idx = ((c1 as usize) << 8) | (c2 as usize);
            let rh = (rep_hist & 15) as usize;
            let x0 = lt.stretch15(m.et_fast.prob_sym15(c1, rt));
            let x1 = lt.stretch15(m.rep_sym.get_unchecked(c1 as usize).get_unchecked(prev_run_q).get());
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
            is_rep = dec.decode((pmix + papm * 3) >> 2);
            mx.upd::<AVX2>(x0, x1, x2, x3, is_rep, pmix, 19);
            m.rep_apm.upd(is_rep, 5);
            m.rep_sym.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_run_q).upd(is_rep, 5);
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
            // SAFETY: `prev_run_q <= 3` (< 4 rows), `c1 < 256`, `e <= 30` (< 31), `kk <= 7` (< 8),
            // `mctx = kk << 1 | 1 <= 15` (< 16), and `b < e <= 30` for the 31x31 `rmant` table.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c1 as usize);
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
            l[i..i + run as usize].fill(c1);
            m.et_fast.add(c1, run.min(6));
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            // SAFETY: the caller checked the CPU, and `prev_run_q = quant_run(..) <= 3`.
            let target = unsafe { fast_avx2::decode_symbol(&mut m, &mut dec, lt, prev_run_q) };
            l[i] = target;
            i += 1;
            prev_rank_q = m.end_symbol::<AVX2>(target);
            continue;
        }
        let m1 = m.mtf[1] as usize;
        let rflag = usize::from(prev_run_q > 0);
        // SAFETY: `o1` and `skip1` have 256 rows; `c1` and `m1` are bytes (< 256).
        let (o1_row, sk_row) = unsafe {
            (
                &mut m.o1.get_unchecked_mut(c1 as usize).0,
                &mut m.skip1.get_unchecked_mut(m1).0,
            )
        };
        {
            let o1p = o1_row.as_ptr() as *const u8;
            let skp = sk_row.as_ptr() as *const u8;
            prefetch_t0(o1p);
            prefetch_t0(o1p.wrapping_add(128));
            prefetch_t0(skp);
            prefetch_t0(skp.wrapping_add(128));
        }

        let mut bmasks = [0u32; 8];
        mtf_bitplanes32_scalar(&m.mtf, &mut bmasks);
        let tc1 = m.et_fast.leaf(c1);
        let mut alive = 0xFFFF_FFFFu32;
        let mut eq_c1 = true;
        let mut c0 = 1usize;

        for (bpos, &bm) in bmasks.iter().enumerate() {
            let shift = 7 - bpos;
            if bpos == 7 && eq_c1 {
                c0 = (c0 << 1) | (1 - (c1 & 1) as usize);
                break;
            }
            let a1 = alive & bm;
            let a0 = alive & !bm;
            let q0 = mtf_qrank(a0.trailing_zeros() as usize + 1);
            let q1 = mtf_qrank(a1.trailing_zeros() as usize + 1);
            let hctx = (q0 << 3) | q1;

            let p0 = m.et_fast.prob_bit15(c0, bpos, c1, tc1, eq_c1, rt);
            // SAFETY: `c0 < 1 << (bpos + 1) <= 256` (rows have 256 entries), `hctx = q0 << 3 | q1 < 64`
            // (`mtf_qrank` returns `<= 7`), `bpos < 8`, `rflag <= 1`.
            let (x1, x2, x3) = unsafe {
                (
                    lt.stretch15(o1_row.get_unchecked(c0).get()),
                    lt.stretch15(sk_row.get_unchecked(c0).get()),
                    lt.stretch15(
                        m.mtf_hint
                            .get_unchecked(hctx)
                            .get_unchecked(bpos)
                            .get_unchecked(rflag)
                            .get(),
                    ),
                )
            };
            let x0 = lt.stretch15(p0);
            let sub = (prev_run_q << 1) | ((alive & 1) as usize);
            // SAFETY: `bpos < 8` and `sub = prev_run_q << 1 | bit <= 7` index the `[[Mix4; 8]; 8]` table.
            let mx = unsafe { m.nr_mix.get_unchecked_mut(bpos).get_unchecked_mut(sub) };
            let logit = mx.mix(x0, x1, x2, x3);
            let pmix = lt.squash15(logit);
            let papm = m.nr_apm.p((bpos << 3) | sub, logit);
            let bit = dec.decode((pmix + papm * 3) >> 2);
            mx.upd::<AVX2>(x0, x1, x2, x3, bit, pmix, 19);
            m.nr_apm.upd(bit, 5);
            // SAFETY: same indices as the reads above (`c0 < 256`, `hctx < 64`, `bpos < 8`, `rflag <= 1`).
            unsafe {
                o1_row.get_unchecked_mut(c0).upd(bit, 3);
                sk_row.get_unchecked_mut(c0).upd(bit, 4);
                m.mtf_hint
                    .get_unchecked_mut(hctx)
                    .get_unchecked_mut(bpos)
                    .get_unchecked_mut(rflag)
                    .upd(bit, 3);
            }

            eq_c1 &= (((c1 >> shift) & 1) as i32) == bit;
            alive = if bit != 0 { a1 } else { a0 };
            let b_idx = bit as usize;
            c0 = (c0 << 1) | b_idx;
            if bpos == 0 {
                let b7_off = 256 + (b_idx << 7);
                prefetch_t0((o1_row.as_ptr() as *const u8).wrapping_add(b7_off));
                prefetch_t0((sk_row.as_ptr() as *const u8).wrapping_add(b7_off));
            }
        }

        let target = (c0 & 255) as u8;
        l[i] = target;
        i += 1;
        prev_rank_q = m.end_symbol::<AVX2>(target);
    }
    true
}

// ---- Mode 4 (UB v3): Ultra 16-Input Fisher-Rao + Fixed-Share + O3 BWT-CM ----

#[inline(always)]
fn fr_warmup_lam(vis_slot: &mut u16, w1: u16, w2: u16, l0: i32, l1: i32, l2: i32) -> i32 {
    let vis = *vis_slot;
    let lam = if vis < w1 {
        l0
    } else if vis < w2 {
        l1
    } else {
        l2
    };
    if vis < w2 {
        *vis_slot = vis + 1;
    }
    lam
}

#[inline(always)]
fn fr_div_fast(n: i32, d: i32, rt: &[u32; 512]) -> i16 {
    // Integer Fisher-Rao rank-1 reciprocal via L1-resident RECIP_TABLE (zero FP domain crossing).
    // Precondition: d >= 2048.
    let du = d as u32;
    let lz = du.leading_zeros();
    let dnorm = (du << lz) >> 22;
    // `& 511` index into a 512-entry table: the bounds check is elided.
    let r = rt[(dnorm & 511) as usize] as i64;
    (((n as i64) * r) >> (47 - lz)).clamp(-32767, 32767) as i16
}

/// Inspired by Serge Osnach & Matt Mahoney's 33-bin interpolated `APM` (ZPAQ / `libzpaq`, Public Domain).
struct UltraApm<const N: usize> {
    t: Box<[[u16; 33]; N]>,
    lc: usize,
    lb: usize,
}

impl<const N: usize> UltraApm<N> {
    fn new() -> Self {
        let lt = logit_tables();
        let row: [u16; 33] = core::array::from_fn(|b| lt.squash15((b as i32 - 16) * 128) as u16);
        let t = vec![row; N].into_boxed_slice();
        let raw = Box::into_raw(t) as *mut [[u16; 33]; N];
        // SAFETY: `raw` comes from `Box::into_raw` of a boxed slice of exactly `N` `[u16; 33]`
        // elements, which has the same layout and allocation as `Box<[[u16; 33]; N]>`.
        let t = unsafe { Box::from_raw(raw) };
        Self { t, lc: 0, lb: 0 }
    }

    /// Callers must pass `ctx < N` (checked in debug builds); `logit` is clamped by all callers.
    #[inline(always)]
    fn p(&mut self, ctx: usize, logit: i32) -> u32 {
        debug_assert!(ctx < N && (-2047..=2047).contains(&logit));
        // Callers pass `logit` clamped to `-2047..=2047`, so `pos` is in `1..=4095`.
        let pos = (logit + 2048) as usize;
        let bin = pos >> 7;
        let frac = (pos & 127) as u32;
        self.lc = ctx;
        self.lb = bin;
        // SAFETY: every call site passes `ctx < N` (see the per-call-site context bounds), and
        // `bin = pos >> 7 <= 31`, so `bin + 1 <= 32 < 33`.
        let (p0, p1) = unsafe {
            let row = self.t.get_unchecked(ctx);
            (*row.get_unchecked(bin) as u32, *row.get_unchecked(bin + 1) as u32)
        };
        (p0 * (128 - frac) + p1 * frac) >> 7
    }

    #[inline(always)]
    fn upd(&mut self, bit: i32, rate: i32) {
        let b = self.lb;
        // SAFETY: `lc`/`lb` were stored by `p()` (`lc < N`, `lb <= 31`) or are the initial `0`s.
        unsafe {
            let row = self.t.get_unchecked_mut(self.lc);
            let c0 = *row.get_unchecked(b) as i32;
            let c1 = *row.get_unchecked(b + 1) as i32;
            if bit != 0 {
                *row.get_unchecked_mut(b) = (c0 + ((32768 - c0) >> rate)) as u16;
                *row.get_unchecked_mut(b + 1) = (c1 + ((32768 - c1) >> rate)) as u16;
            } else {
                *row.get_unchecked_mut(b) = (c0 - (c0 >> rate)) as u16;
                *row.get_unchecked_mut(b + 1) = (c1 - (c1 >> rate)) as u16;
            }
        }
    }
}

/// Logistic mixer with rank-1 Fisher-Rao / Online Newton step (inspired by Amari 1998;
/// Hazan, Agarwal & Kale 2007).
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Mix16Fr {
    w: [i16; 16],
}

impl Default for Mix16Fr {
    fn default() -> Self {
        Self { w: [256; 16] }
    }
}

#[repr(C, align(32))]
struct Align32I16([i16; 16]);

impl Mix16Fr {
    #[inline(always)]
    fn dot_norm(&self, x: &[i16; 16]) -> (i32, i32) {
        let mut dot = 0i32;
        let mut xn2 = 0i32;
        for k in 0..16 {
            let xk = x[k] as i32;
            dot = dot.wrapping_add((self.w[k] as i32).wrapping_mul(xk));
            xn2 = xn2.wrapping_add(xk.wrapping_mul(xk));
        }
        (dot, xn2)
    }

    #[inline(always)]
    fn train(&mut self, x: &[i16; 16], err_s: i16) {
        let e = err_s as i32;
        for k in 0..16 {
            let d = (((x[k] as i32 * e) >> 14) + 1) >> 1;
            self.w[k] = self.w[k].saturating_add(d as i16);
        }
    }
}

// 2-slot pure-integer Q15 Fixed-Share switching mixture over fast/slow experts
// (fast alpha = 1/32, slow alpha = 1/256; zero floats, zero divisions via RECIP_TABLE).
#[derive(Clone, Copy)]
/// Fixed-Share expert switching (Mark Herbster & Manfred K. Warmuth, 1998).
struct FixedShareQ15 {
    w0: u32,
    w1: u32,
    p0: u32,
    p1: u32,
}

impl FixedShareQ15 {
    fn new() -> Self {
        Self {
            w0: 16384,
            w1: 16384,
            p0: 16384,
            p1: 16384,
        }
    }

    #[inline(always)]
    fn predict(&mut self, p0: u32, p1: u32) -> (u32, u32) {
        self.p0 = p0;
        self.p1 = p1;
        // w0, w1, p0, p1 are in 1..=32767 so convex combinations stay in 1..=32767.
        let pf = (self.w0 * p0 + (32768 - self.w0) * p1) >> 15;
        let ps = (self.w1 * p0 + (32768 - self.w1) * p1) >> 15;
        (pf.max(1), ps.max(1))
    }

    #[inline(always)]
    fn update(&mut self, y: i32, rt: &[u32; 512]) {
        let (lk0, lk1) = if y != 0 {
            (self.p0, self.p1)
        } else {
            (32768 - self.p0, 32768 - self.p1)
        };
        let a0 = self.w0 * lk0;
        let b0 = (32768 - self.w0) * lk1;
        let post0 = fast_prob15(a0, a0 + b0, rt);
        self.w0 = (post0 * 31 + 16384) >> 5;

        let a1 = self.w1 * lk0;
        let b1 = (32768 - self.w1) * lk1;
        let post1 = fast_prob15(a1, a1 + b1, rt);
        self.w1 = (post1 * 255 + 16384) >> 8;
    }
}

struct UltraBwtCmModel {
    // Repeat prediction (11-input 2-selector Fisher-Rao Mix16Fr + L1-resident extras + dual UltraApm)
    rep_sym: [[u8; 4]; 256],
    rep_loc: [[[u8; 16]; 4]; 8],
    rep_pair: Box<[u8]>,   // 65536
    rep_triple: Box<[u8]>, // 131072 (128 KB)
    rep_c1_rh: [[u8; 8]; 256],
    rep_c1_rk: [[u8; 8]; 256],
    rep_rh8: [[u8; 256]; 4],
    sm_rep1: StateMap,
    sm_rep2: StateMap,
    sm_rep3: StateMap,
    sm_rep4: StateMap,
    sm_rep5: StateMap,
    sm_rep6: StateMap,
    sm_rep7: StateMap,
    rep_mix0: [Mix16Fr; 16],
    rep_vis0: [u16; 16],
    rep_mix1: Box<[Mix16Fr]>, // 256 (8 KB)
    rep_vis1: [u16; 256],
    rep_apm1: UltraApm<64>,
    rep_apm2: UltraApm<256>,

    // Run length coding (P0-safe up to 2^31 - 1; 4-input Mix4 + UltraApm + 4-ctx prev-bit rmant)
    rexp_loc: [[Prob15; 31]; 4],
    rexp_sym: [[Prob15; 8]; 256],
    rexp_pair: Box<[[Prob15; 8]]>, // 4096 * 8 (64 KB)
    rexp_rk: [[Prob15; 8]; 8],
    rexp_mix: [Mix4; 16],
    rexp_apm: UltraApm<64>,
    rmant: Box<[[[[Prob15; 2]; 31]; 31]]>, // 4 * 31 * 31 * 2 (15 KB)

    // Non-repeat byte prediction (L1D-resident hot set + 6 MB sTLB-friendly o2[2MB]+o3[4MB])
    et_fast: ExpTree,
    et_med: ExpTree,
    et_slow: ExpTree,
    o1: Box<[Row256]>,      // 256 * 256 (64 KB)
    o1_run: Box<[Row256]>,  // 1024 * 256 (256 KB, 4-state prev_run_q)
    skip1: Box<[Row256]>,   // 256 * 256 (64 KB)
    skip2: Box<[Row256]>,   // 256 * 256 (64 KB)
    o2_hash: Box<[Row256]>, // 8192 * 256 (2 MB, 64B-aligned)
    o3_hash: Box<[Row256]>, // 16384 * 256 (4 MB, 64B-aligned)
    mtf_hint: [[[u8; 4]; 8]; 64],

    sm_o1: StateMap,
    sm_o1r: StateMap,
    sm_sk1: StateMap,
    sm_sk2: StateMap,
    sm_o2: StateMap,
    sm_o3: StateMap,
    sm_mtf: StateMap,

    fs: [FixedShareQ15; 8],
    nr_mix0: Box<[Mix16Fr]>,    // 256 (8 KB)
    nr_vis0: [u16; 256],
    nr_mix1: [[Mix16Fr; 16]; 8], // 128 (4 KB)
    nr_vis1: [[u16; 16]; 8],
    nr_mix2: [Mix16Fr; 64],     // 64 (2 KB, indexed by hctx)
    nr_vis2: [u16; 64],
    nr_apm1: UltraApm<256>,     // 16.5 KB
    nr_apm2: UltraApm<128>,     // 8.3 KB
    mtf: [u8; 256],
}

impl UltraBwtCmModel {
    fn new() -> Box<Self> {
        let mtf: [u8; 256] = core::array::from_fn(|i| i as u8);
        Box::new(Self {
            rep_sym: [[0u8; 4]; 256],
            rep_loc: [[[0u8; 16]; 4]; 8],
            rep_pair: vec![0u8; 65536].into_boxed_slice(),
            rep_triple: vec![0u8; 131072].into_boxed_slice(),
            rep_c1_rh: [[0u8; 8]; 256],
            rep_c1_rk: [[0u8; 8]; 256],
            rep_rh8: [[0u8; 256]; 4],
            sm_rep1: StateMap::new(),
            sm_rep2: StateMap::new(),
            sm_rep3: StateMap::new(),
            sm_rep4: StateMap::new(),
            sm_rep5: StateMap::new(),
            sm_rep6: StateMap::new(),
            sm_rep7: StateMap::new(),
            rep_mix0: [Mix16Fr::default(); 16],
            rep_vis0: [0u16; 16],
            rep_mix1: vec![Mix16Fr::default(); 256].into_boxed_slice(),
            rep_vis1: [0u16; 256],
            rep_apm1: UltraApm::new(),
            rep_apm2: UltraApm::new(),

            rexp_loc: [[Prob15::default(); 31]; 4],
            rexp_sym: [[Prob15::default(); 8]; 256],
            rexp_pair: vec![[Prob15::default(); 8]; 4096].into_boxed_slice(),
            rexp_rk: [[Prob15::default(); 8]; 8],
            rexp_mix: [Mix4::default(); 16],
            rexp_apm: UltraApm::new(),
            rmant: vec![[[[Prob15::default(); 2]; 31]; 31]; 4].into_boxed_slice(),

            et_fast: ExpTree::new(3, 1),
            et_med: ExpTree::new(6, 1),
            et_slow: ExpTree::new(9, 1),
            o1: vec![Row256([0u8; 256]); 256].into_boxed_slice(),
            o1_run: vec![Row256([0u8; 256]); 1024].into_boxed_slice(),
            skip1: vec![Row256([0u8; 256]); 256].into_boxed_slice(),
            skip2: vec![Row256([0u8; 256]); 256].into_boxed_slice(),
            o2_hash: vec![Row256([0u8; 256]); 8192].into_boxed_slice(),
            o3_hash: vec![Row256([0u8; 256]); 16384].into_boxed_slice(),
            mtf_hint: [[[0u8; 4]; 8]; 64],

            sm_o1: StateMap::new(),
            sm_o1r: StateMap::new(),
            sm_sk1: StateMap::new(),
            sm_sk2: StateMap::new(),
            sm_o2: StateMap::new(),
            sm_o3: StateMap::new(),
            sm_mtf: StateMap::new(),

            fs: [FixedShareQ15::new(); 8],
            nr_mix0: vec![Mix16Fr::default(); 256].into_boxed_slice(),
            nr_vis0: [0u16; 256],
            nr_mix1: [[Mix16Fr::default(); 16]; 8],
            nr_vis1: [[0u16; 16]; 8],
            nr_mix2: [Mix16Fr::default(); 64],
            nr_vis2: [0u16; 64],
            nr_apm1: UltraApm::new(),
            nr_apm2: UltraApm::new(),
            mtf,
        })
    }
}

#[inline(always)]
fn hash_o2(c1: u8, m1: usize) -> usize {
    (((c1 as u32) * 131) ^ ((m1 as u32) * 37 + (c1 as u32))) as usize & 8191
}

#[inline(always)]
fn hash_o3(c1: u8, m1: usize, m2: usize) -> usize {
    let k = ((c1 as u32) << 16) | ((m1 as u32) << 8) | (m2 as u32);
    ((k.wrapping_mul(0x9E37_79B1)) >> 18) as usize & 16383
}

#[inline(always)]
fn hash_rep3(c1: u8, c2: u8, c3: u8) -> usize {
    let k = ((c1 as u32) << 16) | ((c2 as u32) << 8) | (c3 as u32);
    ((k.wrapping_mul(0x85EB_CA6B)) >> 15) as usize & 131071
}

/// Whether the CPU can run [`fast_avx2`], [`ultra_avx2`] and the AVX2 form of `qlfc_encode`. A build
/// that requires these features knows it at compile time, and leaves the scalar forms out.
#[cfg(target_arch = "x86_64")]
pub(super) fn has_ultra_avx2() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("bmi1")
        && std::is_x86_feature_detected!("bmi2")
        && std::is_x86_feature_detected!("lzcnt")
}

pub fn bwt_cm_ultra_encode(l: &[u8], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if has_ultra_avx2() {
        // SAFETY: the CPU has the features.
        unsafe { ultra_avx2::encode(l, out) };
        return;
    }
    bwt_cm_ultra_encode_scalar(l, out);
}

/// Writes the same bytes as [`ultra_avx2::encode`].
fn bwt_cm_ultra_encode_scalar(l: &[u8], out: &mut Vec<u8>) {
    let n = l.len();
    if n == 0 {
        return;
    }
    let lt = logit_tables();
    let st = state_table();
    let dt = &DT_TABLE;
    let rt = &RECIP_TABLE;
    let mut m = UltraBwtCmModel::new();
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
        m.et_fast.add(c0, 1);
        m.et_med.add(c0, 1);
        m.et_slow.add(c0, 1);
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;
    let lp = l.as_ptr();

    while i < n {
        let c1 = m.mtf[0];
        let c2 = m.mtf[1];
        let c3 = m.mtf[2];
        let o2h = hash_o2(c1, c2 as usize);
        let o3h = hash_o3(c1, c2 as usize, c3 as usize);
        {
            let o2p = m.o2_hash.as_ptr().wrapping_add(o2h) as *const u8;
            let o3p = m.o3_hash.as_ptr().wrapping_add(o3h) as *const u8;
            prefetch_t0(o2p);
            prefetch_t0(o2p.wrapping_add(64));
            prefetch_t0(o3p);
            prefetch_t0(o3p.wrapping_add(64));
        }
        // SAFETY: `lp = l.as_ptr()` with `l.len() == n`, and `i < n` (loop condition), so the
        // scanned range `i..min(n, i + 0x7FFF_FFFF)` is readable and non-empty.
        let run = unsafe { scan_run::<false>(lp, i, n.min(i.saturating_add(0x7FFF_FFFF)), c1) };

        let is_rep = i32::from(run > 0);
        // SAFETY: `c1`/`c2` are bytes (< 256), `prev_run_q <= 3`, `prev_rank_q <= 7`, `rh < 16`,
        // `rh3 < 8`, `rh8 < 256`, `pair_idx < 65536 == rep_pair.len()`, `trip_idx <= 131071 <
        // rep_triple.len()`, `mctx < 16`, `rep_mix1` has 256 entries; states `s*` are `u8` (< 256 rows
        // of `st.ns`) and `ir <= 1`.
        unsafe {
            let pair_idx = ((c1 as usize) << 8) | (c2 as usize);
            let trip_idx = hash_rep3(c1, c2, c3);
            let rh = (rep_hist & 15) as usize;
            let rh3 = (rep_hist & 7) as usize;
            let rh8 = (rep_hist & 255) as usize;
            let s1 = *m.rep_sym.get_unchecked(c1 as usize).get_unchecked(prev_run_q);
            let s2 = *m
                .rep_loc
                .get_unchecked(prev_rank_q)
                .get_unchecked(prev_run_q)
                .get_unchecked(rh);
            let s3 = *m.rep_pair.get_unchecked(pair_idx);
            let s4 = *m.rep_triple.get_unchecked(trip_idx);
            let s5 = *m.rep_c1_rh.get_unchecked(c1 as usize).get_unchecked(rh3);
            let s6 = *m.rep_c1_rk.get_unchecked(c1 as usize).get_unchecked(prev_rank_q);
            let s7 = *m.rep_rh8.get_unchecked(prev_run_q).get_unchecked(rh8);

            let rx0 = lt.stretch15(m.et_fast.prob_sym15(c1, rt)) as i16;
            let rx1 = lt.stretch15(m.et_med.prob_sym15(c1, rt)) as i16;
            let rx2 = lt.stretch15(m.et_slow.prob_sym15(c1, rt)) as i16;
            let rx3 = lt.stretch15(m.sm_rep1.p15(s1)) as i16;
            let rx4 = lt.stretch15(m.sm_rep2.p15(s2)) as i16;
            let rx5 = lt.stretch15(m.sm_rep3.p15(s3)) as i16;
            let rx6 = lt.stretch15(m.sm_rep4.p15(s4)) as i16;
            let rx7 = lt.stretch15(m.sm_rep5.p15(s5)) as i16;
            let rx8 = lt.stretch15(m.sm_rep6.p15(s6)) as i16;
            let rx9 = lt.stretch15(m.sm_rep7.p15(s7)) as i16;
            let mctx = (prev_run_q << 2) | prev_rank_q.min(3);
            let mx0 = m.rep_mix0.get_unchecked_mut(mctx);
            let mx1 = m.rep_mix1.get_unchecked_mut(c1 as usize);
            let xv = Align32I16([
                rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, rx8, rx9, 256, 0, 0, 0, 0, 0,
            ]);
            let (d0, xn2) = mx0.dot_norm(&xv.0);
            let (d1, _) = mx1.dot_norm(&xv.0);
            let st0 = (d0 >> 12).clamp(-2047, 2047);
            let st1 = (d1 >> 12).clamp(-2047, 2047);
            let logit = (st0 + st1) >> 1;
            let pmix = lt.squash15(logit);
            let pa1 = m.rep_apm1.p((prev_run_q << 4) | rh, logit);
            let pa2 = m.rep_apm2.p(c1 as usize, logit);
            enc.encode(is_rep, (pmix + pa1 * 2 + pa2) >> 2);

            let y12 = is_rep << 12;
            let xn2_nat = (xn2 as u32 as u64) >> 12;
            let p0_12 = ((lt.squash15(st0) >> 3) as i32).max(1);
            let p1_12 = ((lt.squash15(st1) >> 3) as i32).max(1);
            let l0 = fr_warmup_lam(m.rep_vis0.get_unchecked_mut(mctx), 2048, 8192, 3072, 6144, 12288);
            let l1 = fr_warmup_lam(m.rep_vis1.get_unchecked_mut(c1 as usize), 2048, 8192, 3072, 6144, 12288);
            let den0 = l0 + ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
            let den1 = l1 + ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
            let e0 = fr_div_fast((y12 - p0_12) << 12, den0, rt);
            let e1 = fr_div_fast((y12 - p1_12) << 12, den1, rt);
            mx0.train(&xv.0, e0);
            mx1.train(&xv.0, e1);
            m.rep_apm1.upd(is_rep, 6);
            m.rep_apm2.upd(is_rep, 7);
            let ir = is_rep as usize;
            m.sm_rep1.upd(s1, is_rep, dt);
            *m.rep_sym.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_run_q) =
                *st.ns.get_unchecked(s1 as usize).get_unchecked(ir);
            m.sm_rep2.upd(s2, is_rep, dt);
            *m.rep_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(rh) = *st.ns.get_unchecked(s2 as usize).get_unchecked(ir);
            m.sm_rep3.upd(s3, is_rep, dt);
            *m.rep_pair.get_unchecked_mut(pair_idx) =
                *st.ns.get_unchecked(s3 as usize).get_unchecked(ir);
            m.sm_rep4.upd(s4, is_rep, dt);
            *m.rep_triple.get_unchecked_mut(trip_idx) =
                *st.ns.get_unchecked(s4 as usize).get_unchecked(ir);
            m.sm_rep5.upd(s5, is_rep, dt);
            *m.rep_c1_rh.get_unchecked_mut(c1 as usize).get_unchecked_mut(rh3) =
                *st.ns.get_unchecked(s5 as usize).get_unchecked(ir);
            m.sm_rep6.upd(s6, is_rep, dt);
            *m.rep_c1_rk.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_rank_q) =
                *st.ns.get_unchecked(s6 as usize).get_unchecked(ir);
            m.sm_rep7.upd(s7, is_rep, dt);
            *m.rep_rh8.get_unchecked_mut(prev_run_q).get_unchecked_mut(rh8) =
                *st.ns.get_unchecked(s7 as usize).get_unchecked(ir);
        }
        rep_hist = (rep_hist << 1) | (is_rep as u32);

        if is_rep != 0 {
            let e = ilog2(run).min(30);
            // SAFETY: `prev_run_q <= 3` (< 4), `c1 < 256`, `pair_h <= 4095` (< 4096 rows),
            // `prev_rank_q <= 7` (< 8), `k < e <= 30` (< 31), `kk <= 7` (< 8), `mctx <= 15` (< 16),
            // `b < e <= 30` and `pbit <= 1` for the `4 x 31 x 31 x 2` `rmant` table.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c1 as usize);
                let pair_h = (((c1 as u32) * 131) ^ ((c2 as u32) * 37)) as usize & 4095;
                let rpair_row = m.rexp_pair.get_unchecked_mut(pair_h);
                let rrk_row = m.rexp_rk.get_unchecked_mut(prev_rank_q);
                let prq_gt1 = usize::from(prev_run_q > 1);
                let rk_gt1 = usize::from(prev_rank_q > 1);
                for k in 0..e {
                    let kk = k.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(k).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let x2 = lt.stretch15(rpair_row.get_unchecked(kk).get());
                    let x3 = lt.stretch15(rrk_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let lg = mx.mix(x0, x1, x2, x3);
                    let pe = lt.squash15(lg);
                    let pa = m.rexp_apm.p((kk << 3) | (prev_run_q << 1) | rk_gt1, lg);
                    enc.encode(1, (pe + pa * 3) >> 2);
                    m.rexp_apm.upd(1, 6);
                    mx.upd::<false>(x0, x1, x2, x3, 1, pe, 19);
                    rexp_row.get_unchecked_mut(k).upd(1, 4);
                    rsym_row.get_unchecked_mut(kk).upd(1, 5);
                    rpair_row.get_unchecked_mut(kk).upd(1, 5);
                    rrk_row.get_unchecked_mut(kk).upd(1, 5);
                }
                if e < 30 {
                    let kk = e.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(e).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let x2 = lt.stretch15(rpair_row.get_unchecked(kk).get());
                    let x3 = lt.stretch15(rrk_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let lg = mx.mix(x0, x1, x2, x3);
                    let pe = lt.squash15(lg);
                    let pa = m.rexp_apm.p((kk << 3) | (prev_run_q << 1) | rk_gt1, lg);
                    enc.encode(0, (pe + pa * 3) >> 2);
                    m.rexp_apm.upd(0, 6);
                    mx.upd::<false>(x0, x1, x2, x3, 0, pe, 19);
                    rexp_row.get_unchecked_mut(e).upd(0, 4);
                    rsym_row.get_unchecked_mut(kk).upd(0, 5);
                    rpair_row.get_unchecked_mut(kk).upd(0, 5);
                    rrk_row.get_unchecked_mut(kk).upd(0, 5);
                }
                let rm_row = m.rmant.get_unchecked_mut(prev_run_q).get_unchecked_mut(e);
                let mut pbit = 0usize;
                for b in (0..e).rev() {
                    let bit = ((run >> b) & 1) as i32;
                    let pm = rm_row.get_unchecked_mut(b).get_unchecked_mut(pbit);
                    enc.encode(bit, pm.get());
                    pm.upd(bit, 5);
                    pbit = bit as usize;
                }
            }
            m.et_fast.add(c1, run.min(6));
            m.et_med.add(c1, run.min(12));
            m.et_slow.add(c1, run.min(24));
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        let target = l[i];
        i += 1;
        let m1 = c2 as usize;
        let m2 = c3 as usize;
        let o1r_idx = ((c1 as usize) << 2) | prev_run_q;
        // SAFETY: `o1`/`skip1`/`skip2` have 256 rows and `c1`/`m1`/`m2` are bytes; `o1_run` has 1024
        // rows and `o1r_idx = c1 << 2 | prev_run_q <= 1023`; `o2h <= 8191` and `o3h <= 16383` index
        // the 8192-row `o2_hash` and 16384-row `o3_hash`.
        let (o1_row, o1r_row, sk1_row, sk2_row, o2_row, o3_row) = unsafe {
            (
                &mut m.o1.get_unchecked_mut(c1 as usize).0,
                &mut m.o1_run.get_unchecked_mut(o1r_idx).0,
                &mut m.skip1.get_unchecked_mut(m1).0,
                &mut m.skip2.get_unchecked_mut(m2).0,
                &mut m.o2_hash.get_unchecked_mut(o2h).0,
                &mut m.o3_hash.get_unchecked_mut(o3h).0,
            )
        };
        {
            let b7_off = 128 + ((target >> 1) as usize);
            let o2p = o2_row.as_ptr();
            let o3p = o3_row.as_ptr();
            let o1rp = o1r_row.as_ptr();
            prefetch_t0(o2p.wrapping_add(b7_off));
            prefetch_t0(o3p.wrapping_add(b7_off));
            prefetch_t0(o1rp);
            prefetch_t0(o1rp.wrapping_add(64));
            prefetch_t0(o1rp.wrapping_add(b7_off));
        }

        let mut bmasks = [0u32; 8];
        mtf_bitplanes32_scalar(&m.mtf, &mut bmasks);
        let tc1_fast = m.et_fast.leaf(c1);
        let tc1_med = m.et_med.leaf(c1);
        let tc1_slow = m.et_slow.leaf(c1);
        let mut alive = 0xFFFF_FFFFu32;
        let mut eq_c1 = true;
        let mut c0 = 1usize;

        for (bpos, &bm) in bmasks.iter().enumerate() {
            let shift = 7 - bpos;
            let bit = ((target >> shift) & 1) as i32;
            if bpos == 7 && eq_c1 {
                break;
            }
            let a1 = alive & bm;
            let a0 = alive & !bm;
            let q0 = mtf_qrank(a0.trailing_zeros() as usize + 1);
            let q1 = mtf_qrank(a1.trailing_zeros() as usize + 1);
            let hctx = (q0 << 3) | q1;

            let eq_mask = 0u32.wrapping_sub(u32::from(eq_c1));
            let c1_bit = ((c1 >> shift) & 1) as u32;
            let m1 = 0u32.wrapping_sub(c1_bit) & eq_mask;
            let m0 = !m1 & eq_mask;
            let p0 = m.et_fast.prob_bit15_masked(c0, bpos, tc1_fast, m0, m1, rt);
            let p1 = m.et_med.prob_bit15_masked(c0, bpos, tc1_med, m0, m1, rt);
            let p2 = m.et_slow.prob_bit15_masked(c0, bpos, tc1_slow, m0, m1, rt);
            let (pf, ps) = m.fs[bpos].predict(p0, p2);
            let [x0, x1, x2, x10, x11] = [p0, p1, p2, pf, ps].map(|p| lt.stretch15(p) as i16);
            // SAFETY: `c0 < 1 << (bpos + 1) <= 256` (rows have 256 entries), `hctx = q0 << 3 | q1 < 64`
            // (`mtf_qrank` returns `<= 7`), `bpos < 8`, `prev_run_q <= 3`.
            let (s_o1, s_o1r, s_sk1, s_sk2, s_o2, s_o3, s_mtf) = unsafe {
                (
                    *o1_row.get_unchecked(c0),
                    *o1r_row.get_unchecked(c0),
                    *sk1_row.get_unchecked(c0),
                    *sk2_row.get_unchecked(c0),
                    *o2_row.get_unchecked(c0),
                    *o3_row.get_unchecked(c0),
                    *m.mtf_hint
                        .get_unchecked(hctx)
                        .get_unchecked(bpos)
                        .get_unchecked(prev_run_q),
                )
            };
            let p_o1 = m.sm_o1.p15(s_o1);
            let p_o1r = m.sm_o1r.p15(s_o1r);
            let p_sk1 = m.sm_sk1.p15(s_sk1);
            let p_sk2 = m.sm_sk2.p15(s_sk2);
            let p_o2 = m.sm_o2.p15(s_o2);
            let p_o3 = m.sm_o3.p15(s_o3);
            let p_mtf = m.sm_mtf.p15(s_mtf);

            let x3 = lt.stretch15(p_o1) as i16;
            let x4 = lt.stretch15(p_o1r) as i16;
            let x5 = lt.stretch15(p_sk1) as i16;
            let x6 = lt.stretch15(p_sk2) as i16;
            let x7 = lt.stretch15(p_o2) as i16;
            let x8 = lt.stretch15(p_o3) as i16;
            let x9 = lt.stretch15(p_mtf) as i16;

            let sub = (prev_run_q << 2) | (alive & 3) as usize;
            // SAFETY: `nr_mix0` has 256 entries and `c0 < 256`; `bpos < 8` and
            // `sub = prev_run_q << 2 | (alive & 3) <= 15` index `[[Mix16Fr; 16]; 8]`; `hctx < 64`.
            let (mx0, mx1, mx2) = unsafe {
                (
                    m.nr_mix0.get_unchecked_mut(c0),
                    m.nr_mix1.get_unchecked_mut(bpos).get_unchecked_mut(sub),
                    m.nr_mix2.get_unchecked_mut(hctx),
                )
            };
            let xv = Align32I16([x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, 256, 0, 0, 0]);
            let (d0, xn2) = mx0.dot_norm(&xv.0);
            let (d1, _) = mx1.dot_norm(&xv.0);
            let (d2, _) = mx2.dot_norm(&xv.0);

            let st0 = (d0 >> 12).clamp(-2047, 2047);
            let st1 = (d1 >> 12).clamp(-2047, 2047);
            let st2 = (d2 >> 12).clamp(-2047, 2047);
            let logit = (st0 + st1 + st2) / 3;
            let pmix = lt.squash15(logit);
            let pa1 = m.nr_apm1.p(c0, logit);
            let pa2 = m.nr_apm2.p((bpos << 4) | sub, logit);
            enc.encode(bit, (pmix + pa1 * 2 + pa2) >> 2);

            let p0_12 = ((lt.squash15(st0) >> 3) as i32).max(1);
            let p1_12 = ((lt.squash15(st1) >> 3) as i32).max(1);
            let p2_12 = ((lt.squash15(st2) >> 3) as i32).max(1);
            let xn2_nat = (xn2 as u32 as u64) >> 12;
            // SAFETY: same bounds as the mixer selection above (`c0 < 256`, `bpos < 8`, `sub <= 15`,
            // `hctx < 64`) for the `[u16; 256]`, `[[u16; 16]; 8]` and `[u16; 64]` visit counters.
            let (vis0, vis1, vis2) = unsafe {
                (
                    m.nr_vis0.get_unchecked_mut(c0),
                    m.nr_vis1.get_unchecked_mut(bpos).get_unchecked_mut(sub),
                    m.nr_vis2.get_unchecked_mut(hctx),
                )
            };
            let l0 = fr_warmup_lam(vis0, 2048, 8192, 3072, 6144, 12288);
            let l1 = fr_warmup_lam(vis1, 2048, 8192, 3072, 6144, 12288);
            let l2 = fr_warmup_lam(vis2, 2048, 8192, 3072, 6144, 12288);
            let den0 = l0 + ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
            let den1 = l1 + ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
            let den2 = l2 + ((((p2_12 as u64) * ((4096 - p2_12) as u64)) * xn2_nat) >> 24) as i32;
            let y12 = bit << 12;
            let e0 = fr_div_fast((y12 - p0_12) << 12, den0, rt);
            let e1 = fr_div_fast((y12 - p1_12) << 12, den1, rt);
            let e2 = fr_div_fast((y12 - p2_12) << 12, den2, rt);
            mx0.train(&xv.0, e0);
            mx1.train(&xv.0, e1);
            mx2.train(&xv.0, e2);

            m.fs[bpos].update(bit, rt);
            m.nr_apm1.upd(bit, 6);
            m.nr_apm2.upd(bit, 6);
            let b_idx = bit as usize;
            m.sm_o1.upd(s_o1, bit, dt);
            m.sm_o1r.upd(s_o1r, bit, dt);
            m.sm_sk1.upd(s_sk1, bit, dt);
            m.sm_sk2.upd(s_sk2, bit, dt);
            m.sm_o2.upd(s_o2, bit, dt);
            m.sm_o3.upd(s_o3, bit, dt);
            m.sm_mtf.upd(s_mtf, bit, dt);
            // SAFETY: same indices as the reads above; states `s_*` are `u8` (< 256 rows of `st.ns`)
            // and `b_idx <= 1`.
            unsafe {
                *o1_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o1 as usize).get_unchecked(b_idx);
                *o1r_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o1r as usize).get_unchecked(b_idx);
                *sk1_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_sk1 as usize).get_unchecked(b_idx);
                *sk2_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_sk2 as usize).get_unchecked(b_idx);
                *o2_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o2 as usize).get_unchecked(b_idx);
                *o3_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o3 as usize).get_unchecked(b_idx);
                *m.mtf_hint
                    .get_unchecked_mut(hctx)
                    .get_unchecked_mut(bpos)
                    .get_unchecked_mut(prev_run_q) =
                    *st.ns.get_unchecked(s_mtf as usize).get_unchecked(b_idx);
            }

            eq_c1 &= (((c1 >> shift) & 1) as i32) == bit;
            alive = if bit != 0 { a1 } else { a0 };
            c0 = (c0 << 1) | b_idx;
        }

        m.et_fast.add(target, 1);
        m.et_med.add(target, 1);
        m.et_slow.add(target, 1);
        let r = mtf_find::<false>(&m.mtf, target);
        mtf_move_to_front::<false>(&mut m.mtf, r, target);
        prev_rank_q = quant_rank(r);
    }
    enc.flush();
}

pub fn bwt_cm_ultra_decode(inp: &[u8], l: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if has_ultra_avx2() {
        // SAFETY: the CPU has the features.
        return unsafe { ultra_avx2::decode(inp, l) };
    }
    bwt_cm_ultra_decode_scalar(inp, l)
}

/// Reads the same bytes as [`ultra_avx2::decode`].
fn bwt_cm_ultra_decode_scalar(inp: &[u8], l: &mut [u8]) -> bool {
    let n = l.len();
    if n == 0 {
        return true;
    }
    if inp.len() < 4 {
        return false;
    }
    let lt = logit_tables();
    let st = state_table();
    let dt = &DT_TABLE;
    let rt = &RECIP_TABLE;
    let mut m = UltraBwtCmModel::new();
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
        m.et_fast.add(c0, 1);
        m.et_med.add(c0, 1);
        m.et_slow.add(c0, 1);
    }

    let mut i = 1usize;
    let mut prev_run_q = 0usize;
    let mut prev_rank_q = 0usize;
    let mut rep_hist = 0u32;

    while i < n {
        let c1 = m.mtf[0];
        let c2 = m.mtf[1];
        let c3 = m.mtf[2];
        // Pre-compute o2/o3 hashes and prefetch both L3 rows BEFORE `is_rep` so the entire
        // repeat decision & run-length decoding hides their L3 latency (c1/c2/c3 don't change on runs).
        let o2h = hash_o2(c1, c2 as usize);
        let o3h = hash_o3(c1, c2 as usize, c3 as usize);
        {
            let o2p = m.o2_hash.as_ptr().wrapping_add(o2h) as *const u8;
            let o3p = m.o3_hash.as_ptr().wrapping_add(o3h) as *const u8;
            prefetch_t0(o2p);
            prefetch_t0(o2p.wrapping_add(64));
            prefetch_t0(o3p);
            prefetch_t0(o3p.wrapping_add(64));
        }
        let is_rep;
        // SAFETY: `c1`/`c2` are bytes (< 256), `prev_run_q <= 3`, `prev_rank_q <= 7`, `rh < 16`,
        // `rh3 < 8`, `rh8 < 256`, `pair_idx < 65536 == rep_pair.len()`, `trip_idx <= 131071 <
        // rep_triple.len()`, `mctx < 16`, `rep_mix1` has 256 entries; states `s*` are `u8` (< 256 rows
        // of `st.ns`) and `ir <= 1`.
        unsafe {
            let pair_idx = ((c1 as usize) << 8) | (c2 as usize);
            let trip_idx = hash_rep3(c1, c2, c3);
            let rh = (rep_hist & 15) as usize;
            let rh3 = (rep_hist & 7) as usize;
            let rh8 = (rep_hist & 255) as usize;
            let s1 = *m.rep_sym.get_unchecked(c1 as usize).get_unchecked(prev_run_q);
            let s2 = *m
                .rep_loc
                .get_unchecked(prev_rank_q)
                .get_unchecked(prev_run_q)
                .get_unchecked(rh);
            let s3 = *m.rep_pair.get_unchecked(pair_idx);
            let s4 = *m.rep_triple.get_unchecked(trip_idx);
            let s5 = *m.rep_c1_rh.get_unchecked(c1 as usize).get_unchecked(rh3);
            let s6 = *m.rep_c1_rk.get_unchecked(c1 as usize).get_unchecked(prev_rank_q);
            let s7 = *m.rep_rh8.get_unchecked(prev_run_q).get_unchecked(rh8);

            let rx0 = lt.stretch15(m.et_fast.prob_sym15(c1, rt)) as i16;
            let rx1 = lt.stretch15(m.et_med.prob_sym15(c1, rt)) as i16;
            let rx2 = lt.stretch15(m.et_slow.prob_sym15(c1, rt)) as i16;
            let rx3 = lt.stretch15(m.sm_rep1.p15(s1)) as i16;
            let rx4 = lt.stretch15(m.sm_rep2.p15(s2)) as i16;
            let rx5 = lt.stretch15(m.sm_rep3.p15(s3)) as i16;
            let rx6 = lt.stretch15(m.sm_rep4.p15(s4)) as i16;
            let rx7 = lt.stretch15(m.sm_rep5.p15(s5)) as i16;
            let rx8 = lt.stretch15(m.sm_rep6.p15(s6)) as i16;
            let rx9 = lt.stretch15(m.sm_rep7.p15(s7)) as i16;
            let mctx = (prev_run_q << 2) | prev_rank_q.min(3);
            let mx0 = m.rep_mix0.get_unchecked_mut(mctx);
            let mx1 = m.rep_mix1.get_unchecked_mut(c1 as usize);
            let (rx, d0, d1, xn2) = {
                let rx = Align32I16([
                    rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, rx8, rx9, 256, 0, 0, 0, 0, 0,
                ]);
                let (d0, xn2) = mx0.dot_norm(&rx.0);
                let (d1, _) = mx1.dot_norm(&rx.0);
                (rx, d0, d1, xn2)
            };
            let st0 = (d0 >> 12).clamp(-2047, 2047);
            let st1 = (d1 >> 12).clamp(-2047, 2047);
            let logit = (st0 + st1) >> 1;
            let pmix = lt.squash15(logit);
            let pa1 = m.rep_apm1.p((prev_run_q << 4) | rh, logit);
            let pa2 = m.rep_apm2.p(c1 as usize, logit);
            let xn2_nat = (xn2 as u32 as u64) >> 12;
            let p0_12 = ((lt.squash15(st0) >> 3) as i32).max(1);
            let p1_12 = ((lt.squash15(st1) >> 3) as i32).max(1);
            let l0 = fr_warmup_lam(m.rep_vis0.get_unchecked_mut(mctx), 2048, 8192, 3072, 6144, 12288);
            let l1 = fr_warmup_lam(m.rep_vis1.get_unchecked_mut(c1 as usize), 2048, 8192, 3072, 6144, 12288);
            let den0 = l0 + ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
            let den1 = l1 + ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
            is_rep = dec.decode((pmix + pa1 * 2 + pa2) >> 2);

            let y12 = is_rep << 12;
            let e0 = fr_div_fast((y12 - p0_12) << 12, den0, rt);
            let e1 = fr_div_fast((y12 - p1_12) << 12, den1, rt);
            {
                mx0.train(&rx.0, e0);
                mx1.train(&rx.0, e1);
            }
            m.rep_apm1.upd(is_rep, 6);
            m.rep_apm2.upd(is_rep, 7);
            let ir = is_rep as usize;
            m.sm_rep1.upd(s1, is_rep, dt);
            *m.rep_sym.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_run_q) =
                *st.ns.get_unchecked(s1 as usize).get_unchecked(ir);
            m.sm_rep2.upd(s2, is_rep, dt);
            *m.rep_loc
                .get_unchecked_mut(prev_rank_q)
                .get_unchecked_mut(prev_run_q)
                .get_unchecked_mut(rh) = *st.ns.get_unchecked(s2 as usize).get_unchecked(ir);
            m.sm_rep3.upd(s3, is_rep, dt);
            *m.rep_pair.get_unchecked_mut(pair_idx) =
                *st.ns.get_unchecked(s3 as usize).get_unchecked(ir);
            m.sm_rep4.upd(s4, is_rep, dt);
            *m.rep_triple.get_unchecked_mut(trip_idx) =
                *st.ns.get_unchecked(s4 as usize).get_unchecked(ir);
            m.sm_rep5.upd(s5, is_rep, dt);
            *m.rep_c1_rh.get_unchecked_mut(c1 as usize).get_unchecked_mut(rh3) =
                *st.ns.get_unchecked(s5 as usize).get_unchecked(ir);
            m.sm_rep6.upd(s6, is_rep, dt);
            *m.rep_c1_rk.get_unchecked_mut(c1 as usize).get_unchecked_mut(prev_rank_q) =
                *st.ns.get_unchecked(s6 as usize).get_unchecked(ir);
            m.sm_rep7.upd(s7, is_rep, dt);
            *m.rep_rh8.get_unchecked_mut(prev_run_q).get_unchecked_mut(rh8) =
                *st.ns.get_unchecked(s7 as usize).get_unchecked(ir);
        }
        rep_hist = (rep_hist << 1) | (is_rep as u32);

        if is_rep != 0 {
            let mut e = 0usize;
            let mut run;
            // SAFETY: `prev_run_q <= 3` (< 4), `c1 < 256`, `pair_h <= 4095` (< 4096 rows),
            // `prev_rank_q <= 7` (< 8), `e <= 30` (< 31), `kk <= 7` (< 8), `mctx <= 15` (< 16),
            // `b < e <= 30` and `pbit <= 1` for the `4 x 31 x 31 x 2` `rmant` table.
            unsafe {
                let rexp_row = m.rexp_loc.get_unchecked_mut(prev_run_q);
                let rsym_row = m.rexp_sym.get_unchecked_mut(c1 as usize);
                let pair_h = (((c1 as u32) * 131) ^ ((c2 as u32) * 37)) as usize & 4095;
                let rpair_row = m.rexp_pair.get_unchecked_mut(pair_h);
                let rrk_row = m.rexp_rk.get_unchecked_mut(prev_rank_q);
                let prq_gt1 = usize::from(prev_run_q > 1);
                let rk_gt1 = usize::from(prev_rank_q > 1);
                while e < 30 {
                    let kk = e.min(7);
                    let x0 = lt.stretch15(rexp_row.get_unchecked(e).get());
                    let x1 = lt.stretch15(rsym_row.get_unchecked(kk).get());
                    let x2 = lt.stretch15(rpair_row.get_unchecked(kk).get());
                    let x3 = lt.stretch15(rrk_row.get_unchecked(kk).get());
                    let mctx = (kk << 1) | prq_gt1;
                    let mx = m.rexp_mix.get_unchecked_mut(mctx);
                    let lg = mx.mix(x0, x1, x2, x3);
                    let pe = lt.squash15(lg);
                    let pa = m.rexp_apm.p((kk << 3) | (prev_run_q << 1) | rk_gt1, lg);
                    let bit = dec.decode((pe + pa * 3) >> 2);
                    m.rexp_apm.upd(bit, 6);
                    mx.upd::<false>(x0, x1, x2, x3, bit, pe, 19);
                    rexp_row.get_unchecked_mut(e).upd(bit, 4);
                    rsym_row.get_unchecked_mut(kk).upd(bit, 5);
                    rpair_row.get_unchecked_mut(kk).upd(bit, 5);
                    rrk_row.get_unchecked_mut(kk).upd(bit, 5);
                    if bit == 0 {
                        break;
                    }
                    e += 1;
                }
                run = 1u32 << e;
                let rm_row = m.rmant.get_unchecked_mut(prev_run_q).get_unchecked_mut(e);
                let mut pbit = 0usize;
                for b in (0..e).rev() {
                    let pm = rm_row.get_unchecked_mut(b).get_unchecked_mut(pbit);
                    let bit = dec.decode(pm.get());
                    pm.upd(bit, 5);
                    run |= (bit as u32) << b;
                    pbit = bit as usize;
                }
            }
            if run == 0 || (run as usize) > n - i {
                return false;
            }
            l[i..i + run as usize].fill(c1);
            m.et_fast.add(c1, run.min(6));
            m.et_med.add(c1, run.min(12));
            m.et_slow.add(c1, run.min(24));
            i += run as usize;
            prev_run_q = quant_run(run);
            if i >= n {
                break;
            }
        } else {
            prev_run_q = 0;
        }

        let m1 = c2 as usize;
        let m2 = c3 as usize;
        let o1r_idx = ((c1 as usize) << 2) | prev_run_q;
        // SAFETY: `o1`/`skip1`/`skip2` have 256 rows and `c1`/`m1`/`m2` are bytes; `o1_run` has 1024
        // rows and `o1r_idx = c1 << 2 | prev_run_q <= 1023`; `o2h <= 8191` and `o3h <= 16383` index
        // the 8192-row `o2_hash` and 16384-row `o3_hash`.
        let (o1_row, o1r_row, sk1_row, sk2_row, o2_row, o3_row) = unsafe {
            (
                &mut m.o1.get_unchecked_mut(c1 as usize).0,
                &mut m.o1_run.get_unchecked_mut(o1r_idx).0,
                &mut m.skip1.get_unchecked_mut(m1).0,
                &mut m.skip2.get_unchecked_mut(m2).0,
                &mut m.o2_hash.get_unchecked_mut(o2h).0,
                &mut m.o3_hash.get_unchecked_mut(o3h).0,
            )
        };
        {
            let o1rp = o1r_row.as_ptr();
            prefetch_t0(o1rp);
            prefetch_t0(o1rp.wrapping_add(64));
        }

        let mut bmasks = [0u32; 8];
        mtf_bitplanes32_scalar(&m.mtf, &mut bmasks);
        let tc1_fast = m.et_fast.leaf(c1);
        let tc1_med = m.et_med.leaf(c1);
        let tc1_slow = m.et_slow.leaf(c1);
        let mut alive = 0xFFFF_FFFFu32;
        let mut eq_c1 = true;
        let mut c0 = 1usize;

        for (bpos, &bm) in bmasks.iter().enumerate() {
            let shift = 7 - bpos;
            if bpos == 7 && eq_c1 {
                c0 = (c0 << 1) | (1 - (c1 & 1) as usize);
                break;
            }
            let a1 = alive & bm;
            let a0 = alive & !bm;
            let q0 = mtf_qrank(a0.trailing_zeros() as usize + 1);
            let q1 = mtf_qrank(a1.trailing_zeros() as usize + 1);
            let hctx = (q0 << 3) | q1;

            let eq_mask = 0u32.wrapping_sub(u32::from(eq_c1));
            let c1_bit = ((c1 >> shift) & 1) as u32;
            let m1 = 0u32.wrapping_sub(c1_bit) & eq_mask;
            let m0 = !m1 & eq_mask;
            let p0 = m.et_fast.prob_bit15_masked(c0, bpos, tc1_fast, m0, m1, rt);
            let p1 = m.et_med.prob_bit15_masked(c0, bpos, tc1_med, m0, m1, rt);
            let p2 = m.et_slow.prob_bit15_masked(c0, bpos, tc1_slow, m0, m1, rt);
            // SAFETY: `c0 < 1 << (bpos + 1) <= 256` (rows have 256 entries), `hctx = q0 << 3 | q1 < 64`
            // (`mtf_qrank` returns `<= 7`), `bpos < 8`, `prev_run_q <= 3`.
            let (s_o1, s_o1r, s_sk1, s_sk2, s_o2, s_o3, s_mtf) = unsafe {
                (
                    *o1_row.get_unchecked(c0),
                    *o1r_row.get_unchecked(c0),
                    *sk1_row.get_unchecked(c0),
                    *sk2_row.get_unchecked(c0),
                    *o2_row.get_unchecked(c0),
                    *o3_row.get_unchecked(c0),
                    *m.mtf_hint
                        .get_unchecked(hctx)
                        .get_unchecked(bpos)
                        .get_unchecked(prev_run_q),
                )
            };
            let p_o1 = m.sm_o1.p15(s_o1);
            let p_o1r = m.sm_o1r.p15(s_o1r);
            let p_sk1 = m.sm_sk1.p15(s_sk1);
            let p_sk2 = m.sm_sk2.p15(s_sk2);
            let p_o2 = m.sm_o2.p15(s_o2);
            let p_o3 = m.sm_o3.p15(s_o3);
            let p_mtf = m.sm_mtf.p15(s_mtf);

            let fs_slot = &mut m.fs[bpos];
            let (pf, ps) = fs_slot.predict(p0, p2);

            let x0 = lt.stretch15(p0) as i16;
            let x1 = lt.stretch15(p1) as i16;
            let x2 = lt.stretch15(p2) as i16;
            let x3 = lt.stretch15(p_o1) as i16;
            let x4 = lt.stretch15(p_o1r) as i16;
            let x5 = lt.stretch15(p_sk1) as i16;
            let x6 = lt.stretch15(p_sk2) as i16;
            let x7 = lt.stretch15(p_o2) as i16;
            let x8 = lt.stretch15(p_o3) as i16;
            let x9 = lt.stretch15(p_mtf) as i16;
            let x10 = lt.stretch15(pf) as i16;
            let x11 = lt.stretch15(ps) as i16;

            let sub = (prev_run_q << 2) | (alive & 3) as usize;
            // SAFETY: `nr_mix0` has 256 entries and `c0 < 256`; `bpos < 8` and
            // `sub = prev_run_q << 2 | (alive & 3) <= 15` index `[[Mix16Fr; 16]; 8]`; `hctx < 64`.
            let (mx0, mx1, mx2) = unsafe {
                (
                    m.nr_mix0.get_unchecked_mut(c0),
                    m.nr_mix1.get_unchecked_mut(bpos).get_unchecked_mut(sub),
                    m.nr_mix2.get_unchecked_mut(hctx),
                )
            };
            let (xv, d0, d1, d2, xn2) = {
                let xv = Align32I16([
                    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, 256, 0, 0, 0,
                ]);
                let (d0, xn2) = mx0.dot_norm(&xv.0);
                let (d1, _) = mx1.dot_norm(&xv.0);
                let (d2, _) = mx2.dot_norm(&xv.0);
                (xv, d0, d1, d2, xn2)
            };

            let st0 = (d0 >> 12).clamp(-2047, 2047);
            let st1 = (d1 >> 12).clamp(-2047, 2047);
            let st2 = (d2 >> 12).clamp(-2047, 2047);
            let logit = (st0 + st1 + st2) / 3;
            let pmix = lt.squash15(logit);
            let pa1 = m.nr_apm1.p(c0, logit);
            let pa2 = m.nr_apm2.p((bpos << 4) | sub, logit);

            // Precompute bit-independent Fisher-Rao terms while `dec.decode` resolves.
            let p0_12 = ((lt.squash15(st0) >> 3) as i32).max(1);
            let p1_12 = ((lt.squash15(st1) >> 3) as i32).max(1);
            let p2_12 = ((lt.squash15(st2) >> 3) as i32).max(1);
            let xn2_nat = (xn2 as u32 as u64) >> 12;
            // SAFETY: same bounds as the mixer selection above (`c0 < 256`, `bpos < 8`, `sub <= 15`,
            // `hctx < 64`) for the `[u16; 256]`, `[[u16; 16]; 8]` and `[u16; 64]` visit counters.
            let (vis0, vis1, vis2) = unsafe {
                (
                    m.nr_vis0.get_unchecked_mut(c0),
                    m.nr_vis1.get_unchecked_mut(bpos).get_unchecked_mut(sub),
                    m.nr_vis2.get_unchecked_mut(hctx),
                )
            };
            let l0 = fr_warmup_lam(vis0, 2048, 8192, 3072, 6144, 12288);
            let l1 = fr_warmup_lam(vis1, 2048, 8192, 3072, 6144, 12288);
            let l2 = fr_warmup_lam(vis2, 2048, 8192, 3072, 6144, 12288);
            let den0 = l0 + ((((p0_12 as u64) * ((4096 - p0_12) as u64)) * xn2_nat) >> 24) as i32;
            let den1 = l1 + ((((p1_12 as u64) * ((4096 - p1_12) as u64)) * xn2_nat) >> 24) as i32;
            let den2 = l2 + ((((p2_12 as u64) * ((4096 - p2_12) as u64)) * xn2_nat) >> 24) as i32;

            let bit = dec.decode((pmix + pa1 * 2 + pa2) >> 2);
            let b_idx = bit as usize;

            if bpos == 0 {
                let b7_off = 128 + (b_idx << 6);
                prefetch_t0(o2_row.as_ptr().wrapping_add(b7_off));
                prefetch_t0(o3_row.as_ptr().wrapping_add(b7_off));
                prefetch_t0(o1r_row.as_ptr().wrapping_add(b7_off));
            }

            let y12 = bit << 12;
            let e0 = fr_div_fast((y12 - p0_12) << 12, den0, rt);
            let e1 = fr_div_fast((y12 - p1_12) << 12, den1, rt);
            let e2 = fr_div_fast((y12 - p2_12) << 12, den2, rt);
            {
                mx0.train(&xv.0, e0);
                mx1.train(&xv.0, e1);
                mx2.train(&xv.0, e2);
            }

            fs_slot.update(bit, rt);
            m.nr_apm1.upd(bit, 6);
            m.nr_apm2.upd(bit, 6);
            m.sm_o1.upd(s_o1, bit, dt);
            m.sm_o1r.upd(s_o1r, bit, dt);
            m.sm_sk1.upd(s_sk1, bit, dt);
            m.sm_sk2.upd(s_sk2, bit, dt);
            m.sm_o2.upd(s_o2, bit, dt);
            m.sm_o3.upd(s_o3, bit, dt);
            m.sm_mtf.upd(s_mtf, bit, dt);
            // SAFETY: same indices as the reads above; states `s_*` are `u8` (< 256 rows of `st.ns`)
            // and `b_idx <= 1`.
            unsafe {
                *o1_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o1 as usize).get_unchecked(b_idx);
                *o1r_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o1r as usize).get_unchecked(b_idx);
                *sk1_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_sk1 as usize).get_unchecked(b_idx);
                *sk2_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_sk2 as usize).get_unchecked(b_idx);
                *o2_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o2 as usize).get_unchecked(b_idx);
                *o3_row.get_unchecked_mut(c0) = *st.ns.get_unchecked(s_o3 as usize).get_unchecked(b_idx);
                *m.mtf_hint
                    .get_unchecked_mut(hctx)
                    .get_unchecked_mut(bpos)
                    .get_unchecked_mut(prev_run_q) =
                    *st.ns.get_unchecked(s_mtf as usize).get_unchecked(b_idx);
            }

            eq_c1 &= (((c1 >> shift) & 1) as i32) == bit;
            alive = if bit != 0 { a1 } else { a0 };
            c0 = (c0 << 1) | b_idx;
        }

        let target = (c0 & 255) as u8;
        l[i] = target;
        i += 1;
        m.et_fast.add(target, 1);
        m.et_med.add(target, 1);
        m.et_slow.add(target, 1);
        let r = mtf_find::<false>(&m.mtf, target);
        mtf_move_to_front::<false>(&mut m.mtf, r, target);
        prev_rank_q = quant_rank(r);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::qlfc::adapt15;
    use super::*;

    /// Every probability a slot can hold, at every rate in use and more.
    #[test]
    fn probabilities_stay_in_range() {
        for rate in 1..=8 {
            for bit in 0..2 {
                for p in 1..=32767u16 {
                    let exact = p as i32 + (((bit << 15) - p as i32) >> rate);
                    assert_eq!(adapt15(p, bit, rate) as i32, exact.clamp(1, 32767), "p {p} bit {bit} rate {rate}");
                }
            }
        }
    }

    #[test]
    fn ultra_mixer_steps_match_reference() {
        let mut m0 = Mix16Fr::default();
        let mut m1 = Mix16Fr::default();
        let mut m2 = Mix16Fr::default();
        let mut w0_ref = [256i16; 16];
        let mut w1_ref = [256i16; 16];
        let mut w2_ref = [256i16; 16];
        let mut fs = FixedShareQ15::new();
        let rt = &RECIP_TABLE;

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let mut next_u64 = || -> u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        for step in 0..2000 {
            let mut x16 = Align32I16([0i16; 16]);
            for v in x16.0.iter_mut() {
                *v = (((next_u64() >> 40) as i32 % 4095) - 2047) as i16;
            }
            let ((d0, d1, xn), (d0_3, d1_3, d2_3, xn_3)) = {
                let (d0, xn) = m0.dot_norm(&x16.0);
                let (d1, _) = m1.dot_norm(&x16.0);
                let (d2, _) = m2.dot_norm(&x16.0);
                ((d0, d1, xn), (d0, d1, d2, xn))
            };

            let (mut r0, mut r1, mut r2, mut rxn) = (0i32, 0i32, 0i32, 0i32);
            for k in 0..16 {
                let xk = x16.0[k] as i32;
                r0 = r0.wrapping_add((w0_ref[k] as i32) * xk);
                r1 = r1.wrapping_add((w1_ref[k] as i32) * xk);
                r2 = r2.wrapping_add((w2_ref[k] as i32) * xk);
                rxn = rxn.wrapping_add(xk * xk);
            }
            assert_eq!((d0, d1, xn), (r0, r1, rxn), "dot2 step {step}");
            assert_eq!((d0_3, d1_3, d2_3, xn_3), (r0, r1, r2, rxn), "dot3 step {step}");

            let bit = (next_u64() & 1) as i32;
            let p0 = ((next_u64() >> 40) as i32 % 4095) + 1;
            let p1 = ((next_u64() >> 40) as i32 % 4095) + 1;
            let p2 = ((next_u64() >> 40) as i32 % 4095) + 1;
            let xn_nat = (rxn as u32 as u64) >> 12;
            let n0 = ((bit << 12) - p0) << 12;
            let n1 = ((bit << 12) - p1) << 12;
            let n2 = ((bit << 12) - p2) << 12;
            let dn0 = 3072 + ((((p0 as u64) * ((4096 - p0) as u64)) * xn_nat) >> 24) as i32;
            let dn1 = 6144 + ((((p1 as u64) * ((4096 - p1) as u64)) * xn_nat) >> 24) as i32;
            let dn2 = 12288 + ((((p2 as u64) * ((4096 - p2) as u64)) * xn_nat) >> 24) as i32;
            let ep0 = fr_div_fast(n0, dn0, rt);
            let ep1 = fr_div_fast(n1, dn1, rt);
            let ep2 = fr_div_fast(n2, dn2, rt);
            let ref_e0 = (n0 / dn0).clamp(-32767, 32767) as i16;
            let ref_e1 = (n1 / dn1).clamp(-32767, 32767) as i16;
            let ref_e2 = (n2 / dn2).clamp(-32767, 32767) as i16;
            assert!((ep0 as i32 - ref_e0 as i32).abs() <= 6, "fr_div_fast0 step {step}");
            assert!((ep1 as i32 - ref_e1 as i32).abs() <= 6, "fr_div_fast1 step {step}");
            assert!((ep2 as i32 - ref_e2 as i32).abs() <= 6, "fr_div_fast2 step {step}");

            {
                m0.train(&x16.0, ep0);
                m1.train(&x16.0, ep1);
                m2.train(&x16.0, ep2);
            }
            for k in 0..16 {
                let d0 = (((x16.0[k] as i32 * ep0 as i32) >> 14) + 1) >> 1;
                let d1 = (((x16.0[k] as i32 * ep1 as i32) >> 14) + 1) >> 1;
                let d2 = (((x16.0[k] as i32 * ep2 as i32) >> 14) + 1) >> 1;
                w0_ref[k] = w0_ref[k].saturating_add(d0 as i16);
                w1_ref[k] = w1_ref[k].saturating_add(d1 as i16);
                w2_ref[k] = w2_ref[k].saturating_add(d2 as i16);
            }
            assert_eq!(m0.w, w0_ref, "Mix16Fr train0 step {step}");
            assert_eq!(m1.w, w1_ref, "Mix16Fr train1 step {step}");
            assert_eq!(m2.w, w2_ref, "Mix16Fr train2 step {step}");

            let pa = ((next_u64() >> 40) as u32 % 32767) + 1;
            let pb = ((next_u64() >> 40) as u32 % 32767) + 1;
            let (pf, ps) = fs.predict(pa, pb);
            assert!((1..=32767).contains(&pf), "FixedShareQ15 pf bounds step {step}");
            assert!((1..=32767).contains(&ps), "FixedShareQ15 ps bounds step {step}");
            fs.update(bit, rt);
            assert!((1..=32767).contains(&fs.w0), "FixedShareQ15 w0 bounds step {step}");
            assert!((1..=32767).contains(&fs.w1), "FixedShareQ15 w1 bounds step {step}");
        }
    }

    #[test]
    #[ignore]
    fn bench_bwt_cm_ultra_enwik8_10m() {
        let p = std::path::Path::new(
            r"C:\Users\dev\Desktop\IA workspace\ultra-zip\corpus\files\enwik8-10M",
        );
        let data = std::fs::read(p).expect("read enwik8-10M");
        let wrt = super::super::fast_wrt::fast_wrt_encode_with_groups(&data, 3, 1024, 32)
            .expect("wrt");
        let src = match super::super::lzp::lzp_encode(&wrt, 21, 32) {
            Some((buf, _)) => buf,
            None => wrt,
        };
        let (l_buf, _) = super::super::sais::bwt_forward(&src);

        let t2 = std::time::Instant::now();
        let mut enc_ultra = Vec::new();
        bwt_cm_ultra_encode(&l_buf, &mut enc_ultra);
        let dt_uc = t2.elapsed().as_secs_f64();
        let mut dec_u = vec![0u8; l_buf.len()];
        let t3 = std::time::Instant::now();
        assert!(bwt_cm_ultra_decode(&enc_ultra, &mut dec_u));
        let dt_ud = t3.elapsed().as_secs_f64();
        assert_eq!(dec_u, l_buf);

        eprintln!(
            "enwik8-10M BWT-CM (bwt_n={}):\n  ultra:  {} B | c={:.2} MB/s ({:.2}s) | d={:.2} MB/s ({:.2}s)",
            l_buf.len(),
            enc_ultra.len(),
            10.0 / dt_uc,
            dt_uc,
            10.0 / dt_ud,
            dt_ud,
        );
    }
}
