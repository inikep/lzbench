// Fast 16-bit-renormalized static rANS (4-way interleaved + 2-way multi-context).
// Uses exact high-half reciprocal multiplication on encode and single-load 32-bit LUT on decode.

#[inline(always)]
pub fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline(always)]
pub fn get_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline(always)]
pub fn get_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline(always)]
pub fn get_u64(p: &[u8]) -> u64 {
    u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
}

/// Reads a little-endian `u16` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 2 bytes.
#[inline(always)]
unsafe fn get_u16_ptr(p: *const u8) -> u16 {
    // SAFETY: caller guarantees p is valid for 2 bytes.
    u16::from_le(unsafe { core::ptr::read_unaligned(p as *const u16) })
}

/// Reads a little-endian `u32` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 4 bytes.
#[inline(always)]
unsafe fn get_u32_ptr(p: *const u8) -> u32 {
    // SAFETY: caller guarantees p is valid for 4 bytes.
    u32::from_le(unsafe { core::ptr::read_unaligned(p as *const u32) })
}

/// Reads a little-endian `u64` from an unaligned pointer.
///
/// # Safety
/// `p` must be valid for reads of 8 bytes.
#[inline(always)]
unsafe fn get_u64_ptr(p: *const u8) -> u64 {
    // SAFETY: caller guarantees p is valid for 8 bytes.
    u64::from_le(unsafe { core::ptr::read_unaligned(p as *const u64) })
}

#[derive(Copy, Clone, Default)]
struct KlNode {
    score: f32,
    sym: u16,
}

#[inline(always)]
fn kl_gain_score(c: u32, f: u16) -> f32 {
    // Exact ln((f+1)/f) for small f (1..7) where Padé [1/1] has 0.1..3.8% error,
    // and Padé [1/1] 1 / (f + 0.5) for f >= 8 (< 0.04% error, 1 divss, zero ln()).
    const EXACT_LN_STEP: [f32; 8] = [
        0.0,
        core::f32::consts::LN_2, // ln(2/1), bit-identical to the former 0.693_147_2 literal
        0.405_465_1,  // ln(3/2)
        0.287_682_1,  // ln(4/3)
        0.223_143_55, // ln(5/4)
        0.182_321_56, // ln(6/5)
        0.154_150_68, // ln(7/6)
        0.133_531_39, // ln(8/7)
    ];
    let fi = f as usize;
    if fi < 8 {
        (c as f32) * EXACT_LN_STEP[fi]
    } else {
        (c as f32) / (f as f32 + 0.5)
    }
}

/// Max-heap sift-down over the live prefix `heap` (callers pass `&mut heap[..len]`).
/// `left`/`right` are compared against `heap.len()`, so their bounds checks are elided.
#[inline(always)]
fn sift_down_max(heap: &mut [KlNode], mut i: usize) {
    let len = heap.len();
    let item = heap[i];
    loop {
        let left = (i << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut best = left;
        let mut best_node = heap[left];
        if right < len {
            let rnode = heap[right];
            if rnode.score > best_node.score {
                best = right;
                best_node = rnode;
            }
        }
        if item.score >= best_node.score {
            break;
        }
        heap[i] = best_node;
        i = best;
    }
    heap[i] = item;
}

/// Normalize raw counts into frequencies summing to `1 << PROB_BITS` using
/// zero-allocation stack-heap Moffat–Turpin / Duda KL-optimal quantization
/// (minimizes finite-blocklength ANS redundancy `sum c_s * log2(M / f_s)` with `f_s >= 1`).
pub fn normalize_freqs<const PROB_BITS: u32>(counts: &[u32], freqs: &mut [u16]) -> (usize, usize) {
    let m: u32 = 1u32 << PROB_BITS;
    let nsym = counts.len();
    assert!(nsym <= 256 && freqs.len() >= nsym);

    let counts = &counts[..nsym];
    let freqs = &mut freqs[..nsym];
    freqs.fill(0);
    let mut total: u64 = 0;
    let mut active: usize = 0;
    let mut last_sym: usize = 0;
    for (i, &c) in counts.iter().enumerate() {
        if c != 0 {
            total += c as u64;
            active += 1;
            last_sym = i;
        }
    }
    if active == 0 {
        return (0, 0);
    }
    if active == 1 {
        freqs[last_sym] = m as u16;
        return (1, last_sym);
    }

    let mut sum: u32 = 0;
    for (f_out, &c) in freqs.iter_mut().zip(counts) {
        if c == 0 {
            continue;
        }
        let f = (((c as u64) * (m as u64)) / total).max(1) as u32;
        *f_out = f as u16;
        sum += f;
    }

    if sum < m {
        let mut heap = [KlNode { score: 0.0, sym: 0 }; 256];
        let mut hlen: usize = 0;
        for (i, (&c, &f)) in counts.iter().zip(freqs.iter()).enumerate() {
            if c != 0 {
                heap[hlen] = KlNode {
                    score: kl_gain_score(c, f),
                    sym: i as u16,
                };
                hlen += 1;
            }
        }
        let heap = &mut heap[..hlen];
        // Floyd O(active) bottom-up heapify.
        let mut start = hlen >> 1;
        while start > 0 {
            start -= 1;
            sift_down_max(heap, start);
        }
        let mut rem = m - sum;
        while rem > 0 {
            let sym = heap[0].sym as usize;
            freqs[sym] += 1;
            heap[0].score = kl_gain_score(counts[sym], freqs[sym]);
            sift_down_max(heap, 0);
            rem -= 1;
        }
    } else if sum > m {
        let mut heap = [KlNode { score: 0.0, sym: 0 }; 256];
        let mut hlen: usize = 0;
        for (i, (&c, &f)) in counts.iter().zip(freqs.iter()).enumerate() {
            if f > 1 {
                heap[hlen] = KlNode {
                    score: -kl_gain_score(c, f - 1),
                    sym: i as u16,
                };
                hlen += 1;
            }
        }
        let mut start = hlen >> 1;
        while start > 0 {
            start -= 1;
            sift_down_max(&mut heap[..hlen], start);
        }
        let mut excess = sum - m;
        while excess > 0 && hlen > 0 {
            let sym = heap[0].sym as usize;
            freqs[sym] -= 1;
            let f = freqs[sym];
            if f > 1 {
                heap[0].score = -kl_gain_score(counts[sym], f - 1);
                sift_down_max(&mut heap[..hlen], 0);
            } else {
                hlen -= 1;
                if hlen > 0 {
                    heap[0] = heap[hlen];
                    sift_down_max(&mut heap[..hlen], 0);
                }
            }
            excess -= 1;
        }
    }
    (active, 0)
}

static LOG2_U16: std::sync::LazyLock<[f64; 4097]> = std::sync::LazyLock::new(|| {
    core::array::from_fn(|i| if i == 0 { 0.0 } else { (i as f64).log2() })
});

#[inline(always)]
pub(super) fn log2_u16(v: u16) -> f64 {
    let lut = &*LOG2_U16;
    let idx = v as usize;
    if idx < lut.len() {
        lut[idx]
    } else {
        f64::from(v).log2()
    }
}

#[derive(Clone)]
pub(super) struct TableHistory {
    pub lit01_pb: u8,
    pub lit01: [u16; 256],
    pub lit_ctx_pb: [u8; 64],
    pub lit_ctx: [[u16; 256]; 64],
    pub lit_map_valid: bool,
    pub lit_map_nctx: u8,
    pub lit_map: [u8; 256],
    pub lit_o2_map_valid: bool,
    pub lit_o2_map_nctx: u8,
    pub lit_o2_map: [u8; 1024],
    pub tok_valid: bool,
    pub tok: [u16; 244],
    pub tok_p4_valid: [bool; 4],
    pub tok_p4: [[u16; 244]; 4],
    pub tok_prev_valid: [bool; 8],
    pub tok_prev: [[u16; 244]; 8],
    pub tok_prev_map_valid: bool,
    pub tok_prev_map_nctx: u8,
    pub tok_prev_map: [u8; 256],
    pub off_valid: [bool; 4],
    pub off: [[u16; 64]; 4],
    pub align4_valid: bool,
    pub align4: [u16; 16],
    pub ell_valid: bool,
    pub ell: [u16; 48],
    pub eml_valid: bool,
    pub eml: [u16; 48],
}

impl TableHistory {
    pub fn new() -> Box<Self> {
        Box::new(Self {
            lit01_pb: 0,
            lit01: [0; 256],
            lit_ctx_pb: [0; 64],
            lit_ctx: [[0; 256]; 64],
            lit_map_valid: false,
            lit_map_nctx: 0,
            lit_map: [0; 256],
            lit_o2_map_valid: false,
            lit_o2_map_nctx: 0,
            lit_o2_map: [0; 1024],
            tok_valid: false,
            tok: [0; 244],
            tok_p4_valid: [false; 4],
            tok_p4: [[0; 244]; 4],
            tok_prev_valid: [false; 8],
            tok_prev: [[0; 244]; 8],
            tok_prev_map_valid: false,
            tok_prev_map_nctx: 0,
            tok_prev_map: [0; 256],
            off_valid: [false; 4],
            off: [[0; 64]; 4],
            align4_valid: false,
            align4: [0; 16],
            ell_valid: false,
            ell: [0; 48],
            eml_valid: false,
            eml: [0; 48],
        })
    }

    pub fn clear(&mut self) {
        self.lit01_pb = 0;
        self.lit_ctx_pb.fill(0);
        self.lit_map_valid = false;
        self.lit_map_nctx = 0;
        self.lit_o2_map_valid = false;
        self.lit_o2_map_nctx = 0;
        self.tok_valid = false;
        self.tok_p4_valid.fill(false);
        self.tok_prev_valid.fill(false);
        self.tok_prev_map_valid = false;
        self.tok_prev_map_nctx = 0;
        self.off_valid.fill(false);
        self.align4_valid = false;
        self.ell_valid = false;
        self.eml_valid = false;
    }
}

#[inline(always)]
fn write_varint(out: &mut Vec<u8>, v: u16) {
    if v < 128 {
        out.push(v as u8);
    } else {
        out.push(0x80 | (v & 0x7F) as u8);
        out.push((v >> 7) as u8);
    }
}

#[inline(always)]
fn zigzag_u16(d: i32) -> u16 {
    ((d << 1) ^ (d >> 31)) as u16
}

#[inline(always)]
pub(super) fn eg_bits(v: u32, k: u32) -> usize {
    let u = (v >> k) + 1;
    let b = 31 - u.leading_zeros();
    (2 * b + 1 + k) as usize
}

#[inline(always)]
fn patch_k_gap(nsym: usize, edits: usize) -> u32 {
    (nsym / edits.max(1)).max(1).ilog2().saturating_sub(1).min(5)
}

struct TableBitWriter<'a> {
    out: &'a mut Vec<u8>,
    acc: u64,
    bits: u32,
}

impl<'a> TableBitWriter<'a> {
    #[inline(always)]
    fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, acc: 0, bits: 0 }
    }

    #[inline(always)]
    fn put_bits(&mut self, val: u32, n: u32) {
        debug_assert!(self.bits < 32 && n <= 32);
        if n == 0 {
            return;
        }
        self.acc |= u64::from(val) << self.bits;
        self.bits += n;
        if self.bits >= 32 {
            self.out.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    #[inline(always)]
    fn put_eg(&mut self, v: u32, k: u32) {
        let u = (v >> k) + 1;
        let b = 31 - u.leading_zeros();
        let need = 2 * b + 1 + k;
        debug_assert!(need <= 32);
        let rem_u = u & ((1u32 << b) - 1);
        let low = v & ((1u32 << k) - 1);
        let code = (1u32 << b) | (rem_u << (b + 1)) | (low << (2 * b + 1));
        self.put_bits(code, need);
    }

    #[inline(always)]
    fn finish(mut self) {
        while self.bits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
        if self.bits > 0 {
            self.out.push(self.acc as u8);
        }
    }
}

struct TableBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> TableBitReader<'a> {
    #[inline(always)]
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, acc: 0, bits: 0 }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.pos + 4 <= self.data.len() {
            let w = u32::from_le_bytes([
                self.data[self.pos],
                self.data[self.pos + 1],
                self.data[self.pos + 2],
                self.data[self.pos + 3],
            ]);
            self.acc |= u64::from(w) << self.bits;
            self.pos += 4;
            self.bits += 32;
        } else {
            while self.bits <= 56 && self.pos < self.data.len() {
                self.acc |= u64::from(self.data[self.pos]) << self.bits;
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    #[inline(always)]
    fn get_bit(&mut self) -> Option<u32> {
        if self.bits == 0 {
            self.refill();
            if self.bits == 0 {
                return None;
            }
        }
        let v = (self.acc & 1) as u32;
        self.acc >>= 1;
        self.bits -= 1;
        Some(v)
    }

    #[inline(always)]
    fn get_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return None;
            }
        }
        let mask = if n == 32 { 0xFFFF_FFFF } else { (1u64 << n) - 1 };
        let v = (self.acc & mask) as u32;
        self.acc >>= n;
        self.bits -= n;
        Some(v)
    }

    #[inline(always)]
    fn get_eg(&mut self, k: u32, max_b: u32) -> Option<u32> {
        debug_assert!(2 * max_b + 1 + k <= 32);
        if self.bits <= 32 {
            self.refill();
        }
        let b = self.acc.trailing_zeros();
        if b > max_b || b >= self.bits {
            return None;
        }
        let need = 2 * b + 1 + k;
        if need > self.bits {
            return None;
        }
        let rest = self.acc >> (b + 1);
        let rem_u = (rest as u32) & ((1u32 << b) - 1);
        let q = ((1u32 << b) | rem_u) - 1;
        let low = ((rest >> b) as u32) & ((1u32 << k) - 1);
        self.acc >>= need;
        self.bits -= need;
        Some((q << k) | low)
    }

    #[inline(always)]
    fn finish(self) -> Option<usize> {
        let extra_bytes = (self.bits >> 3) as usize;
        let pad_bits = self.bits & 7;
        if pad_bits != 0 && (self.acc & ((1u64 << pad_bits) - 1)) != 0 {
            return None;
        }
        Some(self.pos - extra_bytes)
    }
}

#[derive(Clone, Copy)]
enum FreshTableKind {
    Empty,
    Single,
    LegacySparse,
    LegacyDense,
    LegacyClassNibble,
    BitPack { layout: u8, k: u8 },
}

#[derive(Clone, Copy)]
struct FreshTablePlan {
    active: usize,
    first: usize,
    last: usize,
    best_bytes: usize,
    kind: FreshTableKind,
}

/// The part of a fresh table's layout that depends only on its support (which symbols are
/// nonzero), not on the frequency values.
#[derive(Clone, Copy)]
struct FreshShape {
    nsym: usize,
    active: usize,
    first: usize,
    last: usize,
    /// Exp-Golomb(1) bits of the symbol gaps (mode 7 sparse layout).
    eg_gap1: usize,
}

/// The part of a fresh table's size that depends on the frequency values. For a fixed support,
/// `fresh_table_best` turns it into the exact table size, so a change of one frequency updates
/// the size in O(1) (see `FreshStats::set`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FreshStats {
    /// Frequencies >= 128 (a second varint byte in modes 2 and 3).
    wide: usize,
    /// Frequencies > 12 (an escape byte in mode 4; counted for class tables only).
    extra: usize,
    /// Exp-Golomb(k) bits of `f - 1` for k = 0, 1, 2, over every active symbol except the last
    /// one, whose frequency mode 7 leaves implicit.
    eg: [usize; 3],
}

impl FreshStats {
    /// Accounts for symbol `s` changing from frequency `old` to `new` (both nonzero).
    #[inline(always)]
    fn set<const CLASS: bool>(&mut self, last: usize, s: usize, old: u16, new: u16) {
        debug_assert!(old != 0 && new != 0);
        self.wide = self.wide + usize::from(new >= 128) - usize::from(old >= 128);
        if CLASS {
            self.extra = self.extra + usize::from(new > 12) - usize::from(old > 12);
        }
        if s != last {
            let (vo, vn) = (u32::from(old) - 1, u32::from(new) - 1);
            for (k, e) in self.eg.iter_mut().enumerate() {
                *e = *e + eg_bits(vn, k as u32) - eg_bits(vo, k as u32);
            }
        }
    }
}

fn fresh_shape_stats<const CLASS: bool>(freqs: &[u16]) -> (FreshShape, FreshStats) {
    let mut active: usize = 0;
    let mut extra = 0usize;
    let mut wide = 0usize;
    let mut first: isize = -1;
    let mut last: isize = -1;
    let mut eg = [0usize; 3];
    let mut last_f_v = 0u32;
    let mut eg_gap1 = 0usize;
    let mut next_sym = 0usize;

    for (i, &f) in freqs.iter().enumerate() {
        if f != 0 {
            if first < 0 {
                first = i as isize;
            }
            last = i as isize;
            active += 1;
            if CLASS {
                extra += usize::from(f > 12);
            }
            wide += usize::from(f >= 128);
            let v = u32::from(f) - 1;
            eg[0] += eg_bits(v, 0);
            eg[1] += eg_bits(v, 1);
            eg[2] += eg_bits(v, 2);
            last_f_v = v;
            eg_gap1 += eg_bits((i - next_sym) as u32, 1);
            next_sym = i + 1;
        }
    }
    if active != 0 {
        for (k, e) in eg.iter_mut().enumerate() {
            *e -= eg_bits(last_f_v, k as u32);
        }
    }
    let shape = FreshShape {
        nsym: freqs.len(),
        active,
        first: first.max(0) as usize,
        last: last.max(0) as usize,
        eg_gap1,
    };
    (shape, FreshStats { wide, extra, eg })
}

fn analyze_fresh_table<const PROB_BITS: u32, const CLASS: bool>(freqs: &[u16]) -> FreshTablePlan {
    let (shape, stats) = fresh_shape_stats::<CLASS>(freqs);
    if shape.active == 0 {
        return FreshTablePlan {
            active: 0,
            first: 0,
            last: 0,
            best_bytes: 1,
            kind: FreshTableKind::Empty,
        };
    }
    if shape.active == 1 {
        return FreshTablePlan {
            active: 1,
            first: shape.first,
            last: shape.last,
            best_bytes: 2,
            kind: FreshTableKind::Single,
        };
    }
    let (best_bytes, kind) = fresh_table_best::<PROB_BITS, CLASS>(&shape, &stats);
    FreshTablePlan {
        active: shape.active,
        first: shape.first,
        last: shape.last,
        best_bytes,
        kind,
    }
}

/// Exact size and kind of the shortest fresh table (`active >= 2`) for these statistics.
#[inline(always)]
fn fresh_table_best<const PROB_BITS: u32, const CLASS: bool>(
    shape: &FreshShape,
    stats: &FreshStats,
) -> (usize, FreshTableKind) {
    debug_assert!(shape.active >= 2);
    let FreshShape {
        nsym,
        active,
        first,
        last,
        eg_gap1,
    } = *shape;
    let FreshStats { wide, extra, eg: eg_fs } = *stats;
    let span = last - first + 1;
    let legacy_sparse = 2 + 2 * active + wide;
    let legacy_dense = 3 + span + wide;
    let legacy_class = if CLASS && PROB_BITS == 10 && nsym == 256 {
        33 + active.div_ceil(2) + extra
    } else {
        usize::MAX
    };

    let mut best_k = 0usize;
    if eg_fs[1] < eg_fs[best_k] {
        best_k = 1;
    }
    if eg_fs[2] < eg_fs[best_k] {
        best_k = 2;
    }
    let min_eg_f = eg_fs[best_k];
    let m7_bm = 2 + nsym.div_ceil(8) + min_eg_f.div_ceil(8);
    let m7_sp = 3 + (eg_gap1 + min_eg_f).div_ceil(8);
    let m7_dn = 4 + ((span - 2) + min_eg_f).div_ceil(8);

    let mut best_bytes = legacy_sparse;
    let mut kind = FreshTableKind::LegacySparse;
    if legacy_dense < best_bytes {
        best_bytes = legacy_dense;
        kind = FreshTableKind::LegacyDense;
    }
    if legacy_class < best_bytes {
        best_bytes = legacy_class;
        kind = FreshTableKind::LegacyClassNibble;
    }
    let k = best_k as u8;
    if m7_sp < best_bytes {
        best_bytes = m7_sp;
        kind = FreshTableKind::BitPack { layout: 1, k };
    }
    if m7_dn < best_bytes {
        best_bytes = m7_dn;
        kind = FreshTableKind::BitPack { layout: 2, k };
    }
    if m7_bm < best_bytes {
        best_bytes = m7_bm;
        kind = FreshTableKind::BitPack { layout: 0, k };
    }
    (best_bytes, kind)
}

fn table_bytes<const PROB_BITS: u32, const CLASS: bool>(freqs: &[u16]) -> usize {
    analyze_fresh_table::<PROB_BITS, CLASS>(freqs).best_bytes
}

pub fn write_rans_table<const PROB_BITS: u32>(out: &mut Vec<u8>, freqs: &[u16]) {
    write_table::<PROB_BITS, false>(out, freqs);
}

// Mode 4 is restricted to 10-bit 256-symbol context tables (`PROB_BITS == 10 && freqs.len() == 256`).
// Each of the 256 symbols gets one presence bit. A present frequency uses a nibble:
// 0..11 mean 1..12, 12..15 supply two high bits above a trailing byte.
// Mode 7 supports 3 bit-packed Exp-Golomb(k) fresh layouts omitting the last nonzero frequency.
fn write_table<const PROB_BITS: u32, const CLASS: bool>(out: &mut Vec<u8>, freqs: &[u16]) {
    let start = out.len();
    let plan = analyze_fresh_table::<PROB_BITS, CLASS>(freqs);
    match plan.kind {
        FreshTableKind::Empty => {
            out.push(0);
        }
        FreshTableKind::Single => {
            out.push(1);
            out.push(plan.first as u8);
        }
        FreshTableKind::LegacyClassNibble => {
            out.push(4);
            let bitmap = out.len();
            let codes = bitmap + 32;
            out.resize(codes + plan.active.div_ceil(2), 0);
            let mut i = 0;
            for (symbol, &f) in freqs.iter().enumerate() {
                if f == 0 {
                    continue;
                }
                out[bitmap + symbol / 8] |= 1 << (symbol % 8);
                let code = if f <= 12 {
                    f as u8 - 1
                } else {
                    out.push(f as u8);
                    12 + (f >> 8) as u8
                };
                out[codes + i / 2] |= code << (4 * (i % 2));
                i += 1;
            }
        }
        FreshTableKind::LegacySparse => {
            let span = plan.last - plan.first + 1;
            out.push(2);
            out.push((plan.active - 1) as u8);
            for (i, &f) in freqs.iter().enumerate().skip(plan.first).take(span) {
                if f == 0 {
                    continue;
                }
                out.push(i as u8);
                write_varint(out, f);
            }
        }
        FreshTableKind::LegacyDense => {
            let span = plan.last - plan.first + 1;
            out.push(3);
            out.push(plan.first as u8);
            out.push((span - 1) as u8);
            for &f in &freqs[plan.first..=plan.last] {
                write_varint(out, f);
            }
        }
        FreshTableKind::BitPack { layout: 0, k } => {
            out.push(7);
            out.push(k << 2);
            let bm_start = out.len();
            let bm_bytes = freqs.len().div_ceil(8);
            out.resize(bm_start + bm_bytes, 0);
            for (sym, &f) in freqs.iter().enumerate() {
                if f != 0 {
                    out[bm_start + (sym >> 3)] |= 1 << (sym & 7);
                }
            }
            let mut bw = TableBitWriter::new(out);
            let mut seen = 0usize;
            for &f in freqs {
                if f != 0 {
                    seen += 1;
                    if seen < plan.active {
                        bw.put_eg(u32::from(f) - 1, u32::from(k));
                    }
                }
            }
            bw.finish();
        }
        FreshTableKind::BitPack { layout: 1, k } => {
            debug_assert!(freqs.len() <= 256 && plan.active >= 2);
            out.push(7);
            out.push(1 | (k << 2));
            out.push((plan.active - 2) as u8);
            let mut bw = TableBitWriter::new(out);
            let mut next_sym = 0usize;
            let mut seen = 0usize;
            for (sym, &f) in freqs.iter().enumerate() {
                if f != 0 {
                    bw.put_eg((sym - next_sym) as u32, 1);
                    next_sym = sym + 1;
                    seen += 1;
                    if seen < plan.active {
                        bw.put_eg(u32::from(f) - 1, u32::from(k));
                    }
                }
            }
            bw.finish();
        }
        FreshTableKind::BitPack { layout: _, k } => {
            let span = plan.last - plan.first + 1;
            debug_assert!(span >= 2 && span <= 256);
            out.push(7);
            out.push(2 | (k << 2));
            out.push(plan.first as u8);
            out.push((span - 2) as u8);
            let mut bw = TableBitWriter::new(out);
            bw.put_eg(u32::from(freqs[plan.first]) - 1, u32::from(k));
            for &f in &freqs[plan.first + 1..plan.last] {
                if f == 0 {
                    bw.put_bits(0, 1);
                } else {
                    bw.put_bits(1, 1);
                    bw.put_eg(u32::from(f) - 1, u32::from(k));
                }
            }
            bw.finish();
        }
    }
    debug_assert_eq!(out.len() - start, plan.best_bytes);
}

/// Entropy of `counts` coded with `freqs` (bits), summed like `choose_and_write_table` does.
#[inline]
fn payload_bits<const PROB_BITS: u32>(counts: &[u32], freqs: &[u16]) -> f64 {
    let pb = f64::from(PROB_BITS);
    let mut bits = 0.0f64;
    for (&c, &f) in counts.iter().zip(freqs) {
        if c != 0 {
            bits += f64::from(c) * (pb - log2_u16(f));
        }
    }
    bits
}

/// A per-symbol header cost model of a fresh table: mode 7 with Exp-Golomb parameter `k`, the
/// varint modes 2 and 3 (a frequency >= 128 takes a second byte), or class mode 4 (a frequency
/// above 12 takes an escape byte).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HdrFamily {
    Eg(u32),
    Wide,
    Nibble,
}

impl HdrFamily {
    fn of(kind: FreshTableKind) -> Self {
        match kind {
            FreshTableKind::BitPack { k, .. } => Self::Eg(u32::from(k)),
            FreshTableKind::LegacyClassNibble => Self::Nibble,
            _ => Self::Wide,
        }
    }

    /// The range `[lo, hi]` of frequencies around `f` (nonzero) that cost the same header bits.
    /// `implicit` marks the last active symbol, whose frequency mode 7 does not store.
    #[inline(always)]
    fn bucket(self, f: u16, implicit: bool, m: u32) -> (u32, u32) {
        let f = u32::from(f);
        match self {
            Self::Eg(_) if implicit => (1, m),
            Self::Eg(k) => {
                let b = (((f - 1) >> k) + 1).ilog2();
                ((((1u32 << b) - 1) << k) + 1, ((2u32 << b) - 1) << k)
            }
            Self::Wide if f < 128 => (1, 127),
            Self::Wide => (128, m),
            Self::Nibble if f <= 12 => (1, 12),
            Self::Nibble => (13, m),
        }
    }

    /// Header bits saved by moving a frequency down to the bucket below.
    #[inline(always)]
    fn step_bits(self) -> f64 {
        if matches!(self, Self::Eg(_)) { 2.0 } else { 8.0 }
    }
}

/// Starting point shared by the refinement passes of one fresh table.
struct FreshRefine<'a> {
    counts: &'a [u32],
    f0: &'a [u16],
    /// The active symbols of `f0`, in order.
    syms: &'a [u8],
    shape: FreshShape,
    stats0: FreshStats,
    pay0: f64,
    j0: f64,
}

/// Exact cost (bits) of a fresh table with these statistics and entropy.
#[inline(always)]
fn fresh_cost<const PROB_BITS: u32, const CLASS: bool>(
    shape: &FreshShape,
    stats: &FreshStats,
    pay: f64,
) -> f64 {
    8.0 * fresh_table_best::<PROB_BITS, CLASS>(shape, stats).0 as f64 + pay
}

/// Applies, from `r.f0`, the trims of `cands` in order under `fam`: each trim lowers one
/// frequency to its `target` (the top of a lower bucket) and gives the freed units, one by one,
/// to the symbol with the largest entropy gain among those that stay in their bucket. Symbols
/// with a nonzero `target` never receive. Stops early if the receivers run out of room. Leaves
/// `work`, `stats` and `pay` at the prefix of trims with the lowest exact cost (possibly none).
fn run_fresh_trims<const PROB_BITS: u32, const CLASS: bool>(
    r: &FreshRefine<'_>,
    fam: HdrFamily,
    cands: &[KlNode],
    target: &[u16; 256],
    work: &mut [u16; 256],
    stats: &mut FreshStats,
    pay: &mut f64,
) {
    let m = 1u32 << PROB_BITS;
    let nsym = r.f0.len();
    let last = r.shape.last;
    let eg = matches!(fam, HdrFamily::Eg(_));
    work[..nsym].copy_from_slice(r.f0);
    *stats = r.stats0;
    *pay = r.pay0;

    let gain = |c: u32, f: u16| -> f64 { f64::from(c) * (log2_u16(f + 1) - log2_u16(f)) };
    let mut heap = [KlNode { score: 0.0, sym: 0 }; 256];
    let mut hlen = 0usize;
    let mut room: u32 = 0;
    for &s in r.syms {
        let s = usize::from(s);
        let (c, f) = (r.counts[s], r.f0[s]);
        if c == 0 || target[s] != 0 {
            continue;
        }
        let hi = fam.bucket(f, eg && s == last, m).1;
        if u32::from(f) < hi {
            heap[hlen] = KlNode {
                score: gain(c, f) as f32,
                sym: s as u16,
            };
            hlen += 1;
            room += hi - u32::from(f);
        }
    }
    let mut start = hlen >> 1;
    while start > 0 {
        start -= 1;
        sift_down_max(&mut heap[..hlen], start);
    }

    let mut best_j = r.j0;
    let mut best_f = [0u16; 256];
    best_f[..nsym].copy_from_slice(r.f0);
    let (mut best_stats, mut best_pay) = (r.stats0, r.pay0);
    for cand in cands {
        let s = usize::from(cand.sym);
        let (a, t) = (work[s], target[s]);
        let d = u32::from(a - t);
        if d > room {
            break;
        }
        room -= d;
        work[s] = t;
        stats.set::<CLASS>(last, s, a, t);
        *pay += f64::from(r.counts[s]) * (log2_u16(a) - log2_u16(t));
        for _ in 0..d {
            let b = usize::from(heap[0].sym);
            let fb = work[b];
            work[b] = fb + 1;
            stats.set::<CLASS>(last, b, fb, fb + 1);
            *pay -= gain(r.counts[b], fb);
            if u32::from(fb + 1) < fam.bucket(fb + 1, eg && b == last, m).1 {
                heap[0].score = gain(r.counts[b], fb + 1) as f32;
            } else {
                hlen -= 1;
                heap[0] = heap[hlen];
            }
            if hlen > 0 {
                sift_down_max(&mut heap[..hlen], 0);
            }
        }
        let j = fresh_cost::<PROB_BITS, CLASS>(&r.shape, stats, *pay);
        if j < best_j - 1e-9 {
            best_j = j;
            best_f[..nsym].copy_from_slice(&work[..nsym]);
            (best_stats, best_pay) = (*stats, *pay);
        }
    }
    work[..nsym].copy_from_slice(&best_f[..nsym]);
    (*stats, *pay) = (best_stats, best_pay);
}

/// Lowers trimmable frequencies of `r.f0` into lower buckets under `fam`, cheapest first (net
/// entropy cost per header bit, freed units valued at `lambda`), and keeps the prefix of trims
/// with the lowest exact cost, so trims that only pay off together, once their bits cross a byte
/// boundary, are taken together. Each symbol's target is the bucket top that saves the most at
/// one bit per header bit, or, when none does, the cheapest per bit. Returns false, touching
/// nothing, when the family has no trim that could shorten the table; otherwise leaves the result
/// in `work`, `stats` and `pay`.
fn trim_fresh_family<const PROB_BITS: u32, const CLASS: bool>(
    r: &FreshRefine<'_>,
    fam: HdrFamily,
    lambda: f64,
    work: &mut [u16; 256],
    stats: &mut FreshStats,
    pay: &mut f64,
) -> bool {
    const MAX_DEPTH: usize = 4;
    let m = 1u32 << PROB_BITS;
    let eg = matches!(fam, HdrFamily::Eg(_));
    let mut cands = [KlNode { score: 0.0, sym: 0 }; 256];
    let mut target = [0u16; 256];
    let mut n = 0usize;
    let mut saved_bits = 0usize;
    for &s in r.syms {
        let s = usize::from(s);
        let (c, a) = (r.counts[s], r.f0[s]);
        if c == 0 || a <= 1 || (eg && s == r.shape.last) {
            continue;
        }
        let cf = f64::from(c);
        let la = log2_u16(a);
        // (net cost at one bit per header bit, cost per header bit, target, header bits saved)
        let mut pick = (f64::INFINITY, f64::INFINITY, 0u16, 0usize);
        let mut lo = fam.bucket(a, false, m).0;
        let mut dh = 0usize;
        // At most MAX_DEPTH buckets down (a sixteenth of the frequency for Exp-Golomb).
        for _ in 0..MAX_DEPTH {
            if lo <= 1 {
                break;
            }
            let t = (lo - 1) as u16;
            dh += fam.step_bits() as usize;
            let loss = cf * (la - log2_u16(t)) - lambda * f64::from(a - t);
            let (net, per_bit) = (loss - dh as f64, loss / dh as f64);
            if net < pick.0.min(0.0) || (pick.0 >= 0.0 && net >= 0.0 && per_bit < pick.1) {
                pick = (net, per_bit, t, dh);
            }
            lo = fam.bucket(t, false, m).0;
        }
        // A header bit saves at most 8 bits (one byte), so a dearer trim never pays.
        if pick.2 != 0 && pick.1 < 8.0 {
            cands[n] = KlNode {
                score: pick.1 as f32,
                sym: s as u16,
            };
            target[s] = pick.2;
            saved_bits += pick.3;
            n += 1;
        }
    }
    if n == 0 {
        return false;
    }
    cands[..n].sort_unstable_by(|x, y| x.score.total_cmp(&y.score).then(x.sym.cmp(&y.sym)));
    let cands = &cands[..n];
    // Skip the family when even every trim, with neutral receivers, cannot save a byte.
    let base_bytes = fresh_table_best::<PROB_BITS, CLASS>(&r.shape, &r.stats0).0;
    let mut lb = FreshStats {
        wide: 1 << 20,
        extra: 1 << 20,
        eg: [1 << 24; 3],
    };
    match fam {
        HdrFamily::Eg(k) => lb.eg = [r.stats0.eg[k as usize] - saved_bits; 3],
        HdrFamily::Wide => lb.wide = r.stats0.wide - n,
        HdrFamily::Nibble => lb.extra = r.stats0.extra - n,
    }
    if fresh_table_best::<PROB_BITS, CLASS>(&r.shape, &lb).0 >= base_bytes {
        return false;
    }
    run_fresh_trims::<PROB_BITS, CLASS>(r, fam, cands, &target, work, stats, pay);
    true
}

/// Max-heap of symbols keyed by an `f64`, with each symbol's position so a key can change in place.
struct SymHeap {
    key: [f64; 256],
    heap: [u8; 256],
    pos: [u16; 256],
    len: usize,
}

impl SymHeap {
    const ABSENT: u16 = u16::MAX;

    fn new() -> Self {
        Self {
            key: [0.0; 256],
            heap: [0; 256],
            pos: [Self::ABSENT; 256],
            len: 0,
        }
    }

    fn top(&self) -> Option<(usize, f64)> {
        (self.len > 0).then(|| {
            let s = usize::from(self.heap[0]);
            (s, self.key[s])
        })
    }

    fn place(&mut self, i: usize, s: u8) {
        self.heap[i] = s;
        self.pos[usize::from(s)] = i as u16;
    }

    fn sift_up(&mut self, mut i: usize) {
        let s = self.heap[i];
        let k = self.key[usize::from(s)];
        while i > 0 {
            let p = (i - 1) / 2;
            if self.key[usize::from(self.heap[p])] >= k {
                break;
            }
            self.place(i, self.heap[p]);
            i = p;
        }
        self.place(i, s);
    }

    fn sift_down(&mut self, mut i: usize) {
        let s = self.heap[i];
        let k = self.key[usize::from(s)];
        loop {
            let l = 2 * i + 1;
            if l >= self.len {
                break;
            }
            let r = l + 1;
            let c = if r < self.len
                && self.key[usize::from(self.heap[r])] > self.key[usize::from(self.heap[l])]
            {
                r
            } else {
                l
            };
            if self.key[usize::from(self.heap[c])] <= k {
                break;
            }
            self.place(i, self.heap[c]);
            i = c;
        }
        self.place(i, s);
    }

    /// Inserts `s` with key `k`, or changes its key if present.
    fn set(&mut self, s: usize, k: f64) {
        let old = self.key[s];
        self.key[s] = k;
        let i = self.pos[s];
        if i == Self::ABSENT {
            self.len += 1;
            self.place(self.len - 1, s as u8);
            self.sift_up(self.len - 1);
        } else if k > old {
            self.sift_up(usize::from(i));
        } else {
            self.sift_down(usize::from(i));
        }
    }

    fn remove(&mut self, s: usize) {
        let i = self.pos[s];
        if i == Self::ABSENT {
            return;
        }
        let i = usize::from(i);
        self.pos[s] = Self::ABSENT;
        self.len -= 1;
        if i < self.len {
            let moved = self.heap[self.len];
            self.place(i, moved);
            self.sift_up(i);
            self.sift_down(usize::from(self.pos[usize::from(moved)]));
        }
    }
}

/// Moves single units from the symbol that loses least entropy to the one that gains most while
/// the gain is larger, every frequency staying in its header bucket of the shortest table's
/// family, so the table cannot grow (discrete KKT inside the buckets). At most `max_moves`.
#[allow(clippy::too_many_arguments)]
fn kkt_within_buckets<const PROB_BITS: u32, const CLASS: bool>(
    counts: &[u32],
    shape: &FreshShape,
    syms: &[u8],
    work: &mut [u16; 256],
    stats: &mut FreshStats,
    pay: &mut f64,
    max_moves: usize,
) {
    let m = 1u32 << PROB_BITS;
    let fam = HdrFamily::of(fresh_table_best::<PROB_BITS, CLASS>(shape, stats).1);
    let eg = matches!(fam, HdrFamily::Eg(_));
    let mut lo = [0u32; 256];
    let mut hi = [0u32; 256];
    let mut rcv = SymHeap::new();
    let mut don = SymHeap::new();
    let gain = |s: usize, a: u16| f64::from(counts[s]) * (log2_u16(a + 1) - log2_u16(a));
    let loss = |s: usize, a: u16| f64::from(counts[s]) * (log2_u16(a) - log2_u16(a - 1));
    for &s in syms {
        let s = usize::from(s);
        let a = work[s];
        if counts[s] == 0 {
            continue;
        }
        (lo[s], hi[s]) = fam.bucket(a, eg && s == shape.last, m);
        if u32::from(a) < hi[s] {
            rcv.set(s, gain(s, a));
        }
        if u32::from(a) > lo[s] {
            don.set(s, -loss(s, a));
        }
    }
    for _ in 0..max_moves {
        let (Some((r, g)), Some((d, nl))) = (rcv.top(), don.top()) else {
            break;
        };
        if g <= -nl + 1e-9 {
            break;
        }
        debug_assert_ne!(r, d);
        let (fr, fd) = (work[r], work[d]);
        work[r] = fr + 1;
        work[d] = fd - 1;
        stats.set::<CLASS>(shape.last, r, fr, fr + 1);
        stats.set::<CLASS>(shape.last, d, fd, fd - 1);
        *pay += -nl - g;
        if u32::from(fr + 1) < hi[r] {
            rcv.set(r, gain(r, fr + 1));
        } else {
            rcv.remove(r);
        }
        don.set(r, -loss(r, fr + 1));
        if u32::from(fd - 1) > lo[d] {
            don.set(d, -loss(d, fd - 1));
        } else {
            don.remove(d);
        }
        rcv.set(d, gain(d, fd - 1));
    }
}

/// Moves single units of mass between symbols while that lowers the exact cost, header bytes
/// included. Each step tries, as donors, the symbols that lose least entropy, the cheapest one
/// whose unit keeps its header bucket and those whose unit crosses a bucket downward; as
/// receivers, the symbols that gain most and the best one that keeps its bucket (buckets of the
/// shortest table's family). It takes the pair with the most negative exact cost change, so it
/// both finishes the KL optimization where headers allow it and uses the padding of the last
/// byte. At most `max_moves` moves.
#[allow(clippy::too_many_arguments)]
fn polish_fresh<const PROB_BITS: u32, const CLASS: bool>(
    counts: &[u32],
    shape: &FreshShape,
    syms: &[u8],
    work: &mut [u16; 256],
    stats: &mut FreshStats,
    pay: &mut f64,
    max_moves: usize,
) {
    const TOP: usize = 4;
    // Keeps the TOP smallest keys of (key, sym) pairs, sorted.
    fn push_min(list: &mut [(f64, usize); TOP], n: &mut usize, key: f64, s: usize) {
        if *n < TOP {
            list[*n] = (key, s);
            *n += 1;
        } else if key < list[TOP - 1].0 {
            list[TOP - 1] = (key, s);
        } else {
            return;
        }
        let mut i = *n - 1;
        while i > 0 && list[i].0 < list[i - 1].0 {
            list.swap(i, i - 1);
            i -= 1;
        }
    }
    let m = 1u32 << PROB_BITS;
    // Entropy gain of one more unit and loss of one unit less, per symbol (zero-count symbols
    // never move).
    let mut gain = [0.0f64; 256];
    let mut loss = [f64::INFINITY; 256];
    let set_gl = |gain: &mut [f64; 256], loss: &mut [f64; 256], s: usize, a: u16| {
        let cf = f64::from(counts[s]);
        gain[s] = cf * (log2_u16(a + 1) - log2_u16(a));
        loss[s] = if a > 1 { cf * (log2_u16(a) - log2_u16(a - 1)) } else { f64::INFINITY };
    };
    for &s in syms {
        let s = usize::from(s);
        if counts[s] != 0 {
            set_gl(&mut gain, &mut loss, s, work[s]);
        }
    }
    for _ in 0..max_moves {
        let (bytes, kind) = fresh_table_best::<PROB_BITS, CLASS>(shape, stats);
        let fam = HdrFamily::of(kind);
        let eg = matches!(fam, HdrFamily::Eg(_));
        let mut rcv = [(0.0f64, 0usize); TOP];
        let mut don = [(0.0f64, 0usize); TOP];
        let mut cross = [(0.0f64, 0usize); TOP];
        let (mut nr, mut nd, mut nx) = (0usize, 0usize, 0usize);
        let mut rcv_keep = (f64::INFINITY, usize::MAX);
        let mut don_keep = (f64::INFINITY, usize::MAX);
        for &s in syms {
            let s = usize::from(s);
            if counts[s] == 0 {
                continue;
            }
            let a = work[s];
            let (lo, hi) = fam.bucket(a, eg && s == shape.last, m);
            let g = -gain[s];
            push_min(&mut rcv, &mut nr, g, s);
            if u32::from(a) < hi && g < rcv_keep.0 {
                rcv_keep = (g, s);
            }
            if a > 1 {
                let l = loss[s];
                push_min(&mut don, &mut nd, l, s);
                if u32::from(a) > lo {
                    if l < don_keep.0 {
                        don_keep = (l, s);
                    }
                } else {
                    push_min(&mut cross, &mut nx, l - fam.step_bits(), s);
                }
            }
        }
        let receivers = rcv[..nr].iter().map(|x| x.1).chain([rcv_keep.1]);
        let mut best = (-1e-9f64, usize::MAX, usize::MAX);
        for r in receivers {
            let donors = don[..nd].iter().chain(&cross[..nx]).map(|x| x.1).chain([don_keep.1]);
            for d in donors {
                if r == usize::MAX || d == usize::MAX || r == d {
                    continue;
                }
                let dp = loss[d] - gain[r];
                // One unit moved changes the table by one byte at most (only the donor's code can
                // shrink), so a pair that loses 8 bits of entropy or more cannot win.
                if dp >= 8.0 || dp - 8.0 >= best.0 {
                    continue;
                }
                let (fr, fd) = (work[r], work[d]);
                let mut st = *stats;
                st.set::<CLASS>(shape.last, r, fr, fr + 1);
                st.set::<CLASS>(shape.last, d, fd, fd - 1);
                let new_bytes = fresh_table_best::<PROB_BITS, CLASS>(shape, &st).0;
                let dj = 8.0 * (new_bytes as f64 - bytes as f64) + dp;
                if dj < best.0 {
                    best = (dj, r, d);
                }
            }
        }
        let (_, r, d) = best;
        if r == usize::MAX {
            break;
        }
        *pay += loss[d] - gain[r];
        let (fr, fd) = (work[r], work[d]);
        work[r] = fr + 1;
        work[d] = fd - 1;
        stats.set::<CLASS>(shape.last, r, fr, fr + 1);
        stats.set::<CLASS>(shape.last, d, fd, fd - 1);
        set_gl(&mut gain, &mut loss, r, fr + 1);
        set_gl(&mut gain, &mut loss, d, fd - 1);
    }
}

/// Header-aware refinement of a fresh table (#205). `f0` holds the KL-optimal frequencies of
/// `counts` (sum `1 << PROB_BITS`, at least 2 active symbols). Searches frequencies with the same
/// support and sum that lower the exact fresh cost `8 * table_bytes + sum c_s log2(M / f_s)`:
/// a frequency just above a header threshold (an Exp-Golomb bucket boundary of mode 7, 128 for
/// the varint modes, 12 for class nibbles) drops below it, and the freed units go to symbols whose
/// header cost does not change (mode 7's implicit last symbol, or room left in a bucket). The
/// header families are tried and the best kept; single-unit moves then finish the KL optimization
/// inside the buckets and use the last byte's padding. When trims helped, a second round starts
/// from there. Writes the table to `out` and returns its exact cost when that is strictly below
/// the cost of `f0`; returns `None`, with `out` unspecified, otherwise.
fn refine_fresh_freqs<const PROB_BITS: u32, const CLASS: bool>(
    counts: &[u32],
    f0: &[u16],
    out: &mut [u16; 256],
) -> Option<f64> {
    const ROUNDS: usize = 2;
    const KKT_MOVES: usize = 256;
    const POLISH_MOVES: usize = 8;
    let nsym = f0.len();
    debug_assert!(nsym <= 256 && counts.len() == nsym);
    let m = 1u32 << PROB_BITS;
    let (shape, stats0) = fresh_shape_stats::<CLASS>(f0);
    debug_assert!(shape.active >= 2);
    let mut syms = [0u8; 256];
    let mut nact = 0usize;
    for (s, &f) in f0.iter().enumerate() {
        if f != 0 {
            syms[nact] = s as u8;
            nact += 1;
        }
    }
    let syms = &syms[..nact];
    let total: f64 = counts.iter().map(|&c| f64::from(c)).sum();
    // Entropy value of one unit of mass at the KL optimum; it only ranks the trims.
    let lambda = total / (f64::from(m) * core::f64::consts::LN_2);
    let fams = [
        HdrFamily::Eg(0),
        HdrFamily::Eg(1),
        HdrFamily::Eg(2),
        HdrFamily::Wide,
        HdrFamily::Nibble,
    ];
    let nfam = if CLASS && PROB_BITS == 10 && nsym == 256 { 5 } else { 4 };

    let pay0 = payload_bits::<PROB_BITS>(counts, f0);
    let j0 = fresh_cost::<PROB_BITS, CLASS>(&shape, &stats0, pay0);
    out[..nsym].copy_from_slice(f0);
    let (mut stats, mut pay, mut j) = (stats0, pay0, j0);
    let mut base = [0u16; 256];
    let mut work = [0u16; 256];
    for round in 0..ROUNDS {
        base[..nsym].copy_from_slice(&out[..nsym]);
        let r = FreshRefine {
            counts,
            f0: &base[..nsym],
            syms,
            shape,
            stats0: stats,
            pay0: pay,
            j0: j,
        };
        let base_fam = HdrFamily::of(fresh_table_best::<PROB_BITS, CLASS>(&shape, &stats).1);
        let mut improved = false;
        for &fam in &fams[..nfam] {
            // The winner is nearly always the current family or a neighbour: the next Exp-Golomb
            // parameter, or the varint and nibble codes next to k = 2. The second round keeps
            // the current family only.
            let near = match (fam, base_fam) {
                _ if fam == base_fam => true,
                _ if round > 0 => false,
                (HdrFamily::Eg(k), HdrFamily::Eg(kb)) => k.abs_diff(kb) == 1,
                (HdrFamily::Eg(k), _) => k == 2,
                (_, HdrFamily::Eg(kb)) => kb == 2 && fam == HdrFamily::Nibble,
                _ => false,
            };
            if !near {
                continue;
            }
            let (mut st, mut py) = (r.stats0, r.pay0);
            if trim_fresh_family::<PROB_BITS, CLASS>(&r, fam, lambda, &mut work, &mut st, &mut py) {
                let jf = fresh_cost::<PROB_BITS, CLASS>(&shape, &st, py);
                if jf < j - 1e-9 {
                    (stats, pay, j) = (st, py, jf);
                    out[..nsym].copy_from_slice(&work[..nsym]);
                    improved = true;
                }
            }
        }
        if round > 0 && !improved {
            break;
        }
        kkt_within_buckets::<PROB_BITS, CLASS>(counts, &shape, syms, out, &mut stats, &mut pay, KKT_MOVES);
        polish_fresh::<PROB_BITS, CLASS>(counts, &shape, syms, out, &mut stats, &mut pay, POLISH_MOVES);
        j = fresh_cost::<PROB_BITS, CLASS>(&shape, &stats, pay);
        if !improved {
            break;
        }
    }

    // Exact check from scratch, summed like the cost of `f0`.
    let out = &out[..nsym];
    debug_assert_eq!(out.iter().map(|&f| u32::from(f)).sum::<u32>(), m);
    debug_assert!(out.iter().zip(f0).all(|(&a, &b)| (a == 0) == (b == 0)));
    debug_assert_eq!(fresh_shape_stats::<CLASS>(out).1, stats);
    let jx = 8.0 * table_bytes::<PROB_BITS, CLASS>(out) as f64 + payload_bits::<PROB_BITS>(counts, out);
    (jx < j0 - 1e-3).then_some(jx)
}

/// Normalizes `counts` into `freqs` and writes the table using fresh (modes 2/3/4), exact reuse
/// (mode 5), or Lagrangian sparse zigzag delta patch (mode 6) against `prev`, choosing whichever
/// minimizes exact total bits (table header + coded stream entropy). If mode 5 or 6 wins, `freqs`
/// is updated in place to the emitted frequencies.
fn choose_and_write_table<const PROB_BITS: u32, const CLASS: bool>(
    counts: &[u32],
    freqs: &mut [u16],
    prev: Option<&[u16]>,
    out: &mut Vec<u8>,
    allow_single: bool,
) -> (usize, usize) {
    let (mut active, single) = normalize_freqs::<PROB_BITS>(counts, freqs);
    if !allow_single && active == 1 {
        debug_assert!(freqs.len() >= 2);
        let m_u16 = (1u32 << PROB_BITS) as u16;
        freqs[single] = m_u16 - 1;
        freqs[single ^ 1] = 1;
        active = 2;
    }
    if active <= 1 {
        write_table::<PROB_BITS, CLASS>(out, freqs);
        return (active, single);
    }
    let nsym = freqs.len();
    let mut refined = [0u16; 256];
    let Some(p) = prev else {
        if refine_fresh_freqs::<PROB_BITS, CLASS>(counts, freqs, &mut refined).is_some() {
            freqs.copy_from_slice(&refined[..nsym]);
        }
        write_table::<PROB_BITS, CLASS>(out, freqs);
        return (active, single);
    };
    debug_assert_eq!(p.len(), nsym);

    let pb = f64::from(PROB_BITS);
    let fresh_bytes = table_bytes::<PROB_BITS, CLASS>(freqs);
    let mut fresh_ent = 0.0f64;
    let mut reuse_ent = 0.0f64;
    let mut can_reuse = true;
    for s in 0..nsym {
        let c = counts[s];
        if c != 0 {
            let cf = f64::from(c);
            fresh_ent += cf * (pb - log2_u16(freqs[s]));
            if p[s] == 0 {
                can_reuse = false;
            } else if can_reuse {
                reuse_ent += cf * (pb - log2_u16(p[s]));
            }
        }
    }
    let fresh_bits = 8.0 * (fresh_bytes as f64) + fresh_ent;
    let reuse_bits = if can_reuse { 8.0 + reuse_ent } else { f64::INFINITY };

    // Build sparse patch candidate (mode 6) by Lagrangian selection over individual symbol deltas.
    let m: u32 = 1u32 << PROB_BITS;
    let total: f64 = counts.iter().map(|&c| f64::from(c)).sum();
    let lambda = total / (f64::from(m) * core::f64::consts::LN_2);
    let mut cand = [0u16; 256];
    cand[..nsym].copy_from_slice(p);
    let mut edited = [false; 256];
    let mut any_edited = false;
    let gap_bits = if nsym <= 64 { 4.5 } else { 6.0 };
    for s in 0..nsym {
        if counts[s] > 0 && p[s] == 0 {
            cand[s] = freqs[s];
            edited[s] = true;
            any_edited = true;
        } else if freqs[s] != p[s] {
            let d = i32::from(freqs[s]) - i32::from(p[s]);
            let zz = u32::from(zigzag_u16(d));
            let edit_bits =
                (gap_bits + eg_bits(zz - 1, 0) as f64).min(if zz < 128 { 16.0 } else { 24.0 });
            let direct = if counts[s] > 0 {
                f64::from(counts[s]) * (log2_u16(freqs[s]) - log2_u16(p[s]))
            } else {
                0.0
            };
            if direct - lambda * (d as f64) - edit_bits > 0.0 {
                cand[s] = freqs[s];
                edited[s] = true;
                any_edited = true;
            }
        }
    }

    let mut patch_bits = f64::INFINITY;
    let mut actual_edits: usize = 0;
    let mut use_mode8 = false;
    let mut bp_patch_bytes = usize::MAX;
    let mut bp_k_delta: u32 = 0;
    if any_edited {
        let sum: u32 = cand[..nsym].iter().map(|&f| u32::from(f)).sum();
        if sum > m {
            let mut excess = sum - m;
            let mut slack: u32 = (0..nsym)
                .filter(|&s| edited[s])
                .map(|s| u32::from(cand[s].saturating_sub(u16::from(counts[s] > 0))))
                .sum();
            while slack < excess {
                let mut best_s = usize::MAX;
                let mut best_cost = f64::INFINITY;
                for s in 0..nsym {
                    let min_f = u16::from(counts[s] > 0);
                    if !edited[s] && cand[s] > min_f {
                        let cost = if counts[s] == 0 {
                            -1e30 - f64::from(cand[s])
                        } else {
                            f64::from(kl_gain_score(counts[s], cand[s] - 1))
                        };
                        if cost < best_cost {
                            best_cost = cost;
                            best_s = s;
                        }
                    }
                }
                if best_s == usize::MAX {
                    break;
                }
                edited[best_s] = true;
                slack += u32::from(cand[best_s] - u16::from(counts[best_s] > 0));
            }
            let mut heap = [KlNode { score: 0.0, sym: 0 }; 256];
            let mut hlen: usize = 0;
            for s in 0..nsym {
                let min_f = u16::from(counts[s] > 0);
                if edited[s] && cand[s] > min_f {
                    heap[hlen] = KlNode {
                        score: if counts[s] == 0 {
                            1e30
                        } else {
                            -kl_gain_score(counts[s], cand[s] - 1)
                        },
                        sym: s as u16,
                    };
                    hlen += 1;
                }
            }
            let mut start = hlen >> 1;
            while start > 0 {
                start -= 1;
                sift_down_max(&mut heap[..hlen], start);
            }
            while excess > 0 && hlen > 0 {
                let sym = heap[0].sym as usize;
                cand[sym] -= 1;
                let min_f = u16::from(counts[sym] > 0);
                if cand[sym] > min_f {
                    heap[0].score = if counts[sym] == 0 {
                        1e30
                    } else {
                        -kl_gain_score(counts[sym], cand[sym] - 1)
                    };
                    sift_down_max(&mut heap[..hlen], 0);
                } else {
                    hlen -= 1;
                    if hlen > 0 {
                        heap[0] = heap[hlen];
                        sift_down_max(&mut heap[..hlen], 0);
                    }
                }
                excess -= 1;
            }
        } else if sum < m {
            let mut rem = m - sum;
            if !edited[..nsym]
                .iter()
                .enumerate()
                .any(|(s, &e)| e && counts[s] > 0)
            {
                let mut best_s = usize::MAX;
                let mut best_gain = f32::NEG_INFINITY;
                for s in 0..nsym {
                    if !edited[s] && counts[s] > 0 {
                        let g = kl_gain_score(counts[s], cand[s]);
                        if g > best_gain {
                            best_gain = g;
                            best_s = s;
                        }
                    }
                }
                if best_s != usize::MAX {
                    edited[best_s] = true;
                }
            }
            let mut heap = [KlNode { score: 0.0, sym: 0 }; 256];
            let mut hlen: usize = 0;
            for s in 0..nsym {
                if edited[s] && counts[s] > 0 {
                    heap[hlen] = KlNode {
                        score: kl_gain_score(counts[s], cand[s]),
                        sym: s as u16,
                    };
                    hlen += 1;
                }
            }
            let mut start = hlen >> 1;
            while start > 0 {
                start -= 1;
                sift_down_max(&mut heap[..hlen], start);
            }
            while rem > 0 && hlen > 0 {
                let sym = heap[0].sym as usize;
                cand[sym] += 1;
                heap[0].score = kl_gain_score(counts[sym], cand[sym]);
                sift_down_max(&mut heap[..hlen], 0);
                rem -= 1;
            }
        }

        let mut actual_active = 0usize;
        let mut legacy_patch_bytes = 2usize;
        let mut patch_ent = 0.0f64;
        let mut cand_sum = 0u32;
        for s in 0..nsym {
            cand_sum += u32::from(cand[s]);
            if cand[s] > 0 {
                actual_active += 1;
            }
            if cand[s] != p[s] {
                actual_edits += 1;
                let zz = zigzag_u16(i32::from(cand[s]) - i32::from(p[s]));
                legacy_patch_bytes += 2 + usize::from(zz >= 128);
            }
            let c = counts[s];
            if c != 0 && cand[s] > 0 {
                patch_ent += f64::from(c) * (pb - log2_u16(cand[s]));
            }
        }
        if cand_sum == m && actual_edits > 0 && actual_active >= 2 {
            let mut patch_bytes = legacy_patch_bytes;
            if actual_edits >= 2 && nsym <= 256 {
                let k_gap = patch_k_gap(nsym, actual_edits);
                let mut gap_bits_tot = 0usize;
                let mut delta_bits_tot = [0usize; 3];
                let mut next_sym = 0usize;
                let mut seen = 0usize;
                for s in 0..nsym {
                    if cand[s] != p[s] {
                        gap_bits_tot += eg_bits((s - next_sym) as u32, k_gap);
                        next_sym = s + 1;
                        seen += 1;
                        if seen < actual_edits {
                            let zz = u32::from(zigzag_u16(i32::from(cand[s]) - i32::from(p[s])));
                            let v = zz - 1;
                            delta_bits_tot[0] += eg_bits(v, 0);
                            delta_bits_tot[1] += eg_bits(v, 1);
                            delta_bits_tot[2] += eg_bits(v, 2);
                        }
                    }
                }
                let mut best_kd = 0usize;
                if delta_bits_tot[1] < delta_bits_tot[best_kd] {
                    best_kd = 1;
                }
                if delta_bits_tot[2] < delta_bits_tot[best_kd] {
                    best_kd = 2;
                }
                bp_k_delta = best_kd as u32;
                bp_patch_bytes = 2 + (2 + gap_bits_tot + delta_bits_tot[best_kd]).div_ceil(8);
                if bp_patch_bytes < legacy_patch_bytes {
                    use_mode8 = true;
                    patch_bytes = bp_patch_bytes;
                }
            }
            patch_bits = 8.0 * (patch_bytes as f64) + patch_ent;
        }
    }

    // #205: the fresh table may trade entropy for header bits. The patch above keeps the
    // KL-optimal targets. Skipped when reuse or the patch costs less than the fresh entropy plus
    // two header bytes, which no fresh table of two or more symbols undercuts in practice.
    let mut fresh_bits = fresh_bits;
    let mut use_refined = false;
    if reuse_bits.min(patch_bits) > fresh_ent + 16.0
        && let Some(j) = refine_fresh_freqs::<PROB_BITS, CLASS>(counts, freqs, &mut refined)
    {
        fresh_bits = j;
        use_refined = true;
    }

    if reuse_bits <= fresh_bits && reuse_bits <= patch_bits {
        out.push(5);
        freqs.copy_from_slice(p);
    } else if patch_bits < fresh_bits {
        if use_mode8 {
            let start = out.len();
            let k_gap = patch_k_gap(nsym, actual_edits);
            out.push(8);
            out.push((actual_edits - 2) as u8);
            let mut bw = TableBitWriter::new(out);
            bw.put_bits(bp_k_delta, 2);
            let mut next_sym = 0usize;
            let mut seen = 0usize;
            for s in 0..nsym {
                if cand[s] != p[s] {
                    bw.put_eg((s - next_sym) as u32, k_gap);
                    next_sym = s + 1;
                    seen += 1;
                    if seen < actual_edits {
                        let zz = u32::from(zigzag_u16(i32::from(cand[s]) - i32::from(p[s])));
                        bw.put_eg(zz - 1, bp_k_delta);
                    }
                }
            }
            bw.finish();
            debug_assert_eq!(out.len() - start, bp_patch_bytes);
        } else {
            out.push(6);
            out.push((actual_edits - 1) as u8);
            for s in 0..nsym {
                if cand[s] != p[s] {
                    out.push(s as u8);
                    write_varint(out, zigzag_u16(i32::from(cand[s]) - i32::from(p[s])));
                }
            }
        }
        freqs.copy_from_slice(&cand[..nsym]);
    } else {
        if use_refined {
            freqs.copy_from_slice(&refined[..nsym]);
        }
        write_table::<PROB_BITS, CLASS>(out, freqs);
    }
    (active, single)
}

pub fn read_rans_table<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    freqs: &mut [u16],
) -> Option<(usize, usize)> {
    read_rans_table_with_prev::<PROB_BITS>(data, pos, freqs, None).map(|(a, s, _)| (a, s))
}

pub(super) fn read_rans_table_with_prev<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    freqs: &mut [u16],
    prev: Option<&[u16]>,
) -> Option<(usize, usize, bool)> {
    let m: u32 = 1u32 << PROB_BITS;
    let nsym = freqs.len();
    freqs.fill(0);
    let end = data.len();
    if *pos >= end {
        return None;
    }
    let mode = data[*pos];
    *pos += 1;
    if mode == 0 {
        return Some((0, 0, false));
    }
    if mode == 1 {
        if *pos >= end {
            return None;
        }
        let s = data[*pos] as usize;
        *pos += 1;
        if s >= nsym {
            return None;
        }
        freqs[s] = m as u16;
        return Some((1, s, false));
    }

    let read_f = |p: &mut usize| -> Option<u16> {
        if *p >= end {
            return None;
        }
        let b0 = data[*p];
        *p += 1;
        if (b0 & 0x80) == 0 {
            return Some(b0 as u16);
        }
        if *p >= end {
            return None;
        }
        let b1 = data[*p];
        *p += 1;
        Some(((b0 & 0x7F) as u16) | ((b1 as u16) << 7))
    };

    let mut sum: u32 = 0;
    let mut active: usize = 0;
    let mut reused_exact = false;
    if mode == 5 {
        let p = prev?;
        if p.len() != nsym {
            return None;
        }
        freqs.copy_from_slice(p);
        for &f in freqs.iter() {
            if f != 0 {
                sum += u32::from(f);
                active += 1;
            }
        }
        if active < 2 {
            return None;
        }
        reused_exact = true;
    } else if mode == 6 {
        let p = prev?;
        if p.len() != nsym || *pos >= end {
            return None;
        }
        freqs.copy_from_slice(p);
        let cnt = data[*pos] as usize + 1;
        *pos += 1;
        if cnt > nsym {
            return None;
        }
        let mut prev_sym: isize = -1;
        for _ in 0..cnt {
            if *pos >= end {
                return None;
            }
            let s = data[*pos] as usize;
            *pos += 1;
            if s >= nsym || (s as isize) <= prev_sym {
                return None;
            }
            prev_sym = s as isize;
            let raw = read_f(pos)?;
            let delta = ((raw >> 1) as i32) ^ -((raw & 1) as i32);
            if delta == 0 {
                return None;
            }
            let v = i32::from(freqs[s]) + delta;
            if v < 0 || v > m as i32 {
                return None;
            }
            freqs[s] = v as u16;
        }
        for &f in freqs.iter() {
            if f != 0 {
                sum += u32::from(f);
                active += 1;
            }
        }
        if active < 2 {
            return None;
        }
    } else if mode == 4 && PROB_BITS == 10 && nsym == 256 {
        let bitmap = data.get(*pos..)?.get(..32)?;
        *pos += 32;
        let count = bitmap.iter().map(|b| b.count_ones() as usize).sum::<usize>();
        if count < 2 {
            return None;
        }
        let codes = data.get(*pos..)?.get(..count.div_ceil(2))?;
        *pos += codes.len();
        for (group, &byte) in bitmap.iter().enumerate() {
            let mut bits = byte;
            while bits != 0 {
                let symbol = 8 * group + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let code = (codes[active / 2] >> (4 * (active % 2))) & 15;
                let f = if code < 12 {
                    u16::from(code) + 1
                } else {
                    let lo = *data.get(*pos)?;
                    *pos += 1;
                    let value = u16::from_le_bytes([lo, code - 12]);
                    if value <= 12 {
                        return None;
                    }
                    value
                };
                freqs[symbol] = f;
                sum += u32::from(f);
                active += 1;
            }
        }
    } else if mode == 2 {
        if *pos >= end {
            return None;
        }
        let cnt = data[*pos] as usize + 1;
        *pos += 1;
        for _ in 0..cnt {
            if *pos >= end {
                return None;
            }
            let s = data[*pos] as usize;
            *pos += 1;
            if s >= nsym || freqs[s] != 0 {
                return None;
            }
            let f = read_f(pos)?;
            if f == 0 {
                return None;
            }
            freqs[s] = f;
            sum += f as u32;
            active += 1;
        }
    } else if mode == 3 {
        if end - *pos < 2 {
            return None;
        }
        let first = data[*pos] as usize;
        let span = data[*pos + 1] as usize + 1;
        *pos += 2;
        if first + span > nsym {
            return None;
        }
        for slot in &mut freqs[first..first + span] {
            let f = read_f(pos)?;
            *slot = f;
            if f != 0 {
                sum += f as u32;
                active += 1;
            }
        }
    } else if mode == 7 {
        let sub = *data.get(*pos)?;
        *pos += 1;
        if (sub & 0xF0) != 0 {
            return None;
        }
        let layout = sub & 3;
        let k = u32::from((sub >> 2) & 3);
        if layout > 2 || k > 2 || PROB_BITS < k {
            return None;
        }
        let max_b = PROB_BITS - k;
        if layout == 0 {
            let bm_bytes = nsym.div_ceil(8);
            let bitmap = data.get(*pos..)?.get(..bm_bytes)?;
            *pos += bm_bytes;
            let rem_bits = nsym & 7;
            if rem_bits != 0 && (bitmap[bm_bytes - 1] & !((1u8 << rem_bits) - 1)) != 0 {
                return None;
            }
            let total_active = bitmap.iter().map(|b| b.count_ones() as usize).sum::<usize>();
            if total_active < 2 {
                return None;
            }
            let mut br = TableBitReader::new(data, *pos);
            for (group, &byte) in bitmap.iter().enumerate() {
                let mut bits = byte;
                while bits != 0 {
                    let symbol = 8 * group + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    active += 1;
                    if active < total_active {
                        let f = br.get_eg(k, max_b)? + 1;
                        if sum + f >= m {
                            return None;
                        }
                        freqs[symbol] = f as u16;
                        sum += f;
                    } else {
                        freqs[symbol] = (m - sum) as u16;
                        sum = m;
                    }
                }
            }
            *pos = br.finish()?;
        } else if layout == 1 {
            let total_active = usize::from(*data.get(*pos)?) + 2;
            *pos += 1;
            if total_active > nsym {
                return None;
            }
            let mut br = TableBitReader::new(data, *pos);
            let mut next_sym = 0usize;
            for i in 0..total_active {
                let gap = br.get_eg(1, 8)? as usize;
                let sym = next_sym.checked_add(gap)?;
                if sym >= nsym {
                    return None;
                }
                next_sym = sym + 1;
                if i + 1 < total_active {
                    let f = br.get_eg(k, max_b)? + 1;
                    if sum + f >= m {
                        return None;
                    }
                    freqs[sym] = f as u16;
                    sum += f;
                } else {
                    freqs[sym] = (m - sum) as u16;
                    sum = m;
                }
            }
            active = total_active;
            *pos = br.finish()?;
        } else {
            if end - *pos < 2 {
                return None;
            }
            let first = usize::from(data[*pos]);
            let span = usize::from(data[*pos + 1]) + 2;
            *pos += 2;
            if first + span > nsym {
                return None;
            }
            let last = first + span - 1;
            let mut br = TableBitReader::new(data, *pos);
            let f0 = br.get_eg(k, max_b)? + 1;
            if f0 >= m {
                return None;
            }
            freqs[first] = f0 as u16;
            sum = f0;
            active = 1;
            for slot in &mut freqs[first + 1..last] {
                if br.get_bit()? != 0 {
                    let f = br.get_eg(k, max_b)? + 1;
                    if sum + f >= m {
                        return None;
                    }
                    *slot = f as u16;
                    sum += f;
                    active += 1;
                }
            }
            freqs[last] = (m - sum) as u16;
            sum = m;
            active += 1;
            *pos = br.finish()?;
        }
    } else if mode == 8 {
        let p = prev?;
        if p.len() != nsym {
            return None;
        }
        let edits = usize::from(*data.get(*pos)?) + 2;
        *pos += 1;
        if edits > nsym {
            return None;
        }
        freqs.copy_from_slice(p);
        let mut br = TableBitReader::new(data, *pos);
        let k_delta = br.get_bits(2)?;
        if k_delta > 2 {
            return None;
        }
        let k_gap = patch_k_gap(nsym, edits);
        let max_b_gap = 9u32.saturating_sub(k_gap);
        let max_b_delta = (PROB_BITS + 2).saturating_sub(k_delta);
        let mut next_sym = 0usize;
        let mut delta_sum: i32 = 0;
        for i in 0..edits {
            let gap = br.get_eg(k_gap, max_b_gap)? as usize;
            let sym = next_sym.checked_add(gap)?;
            if sym >= nsym {
                return None;
            }
            next_sym = sym + 1;
            let delta = if i + 1 < edits {
                let zz = br.get_eg(k_delta, max_b_delta)? + 1;
                ((zz >> 1) as i32) ^ -((zz & 1) as i32)
            } else {
                -delta_sum
            };
            if delta == 0 {
                return None;
            }
            let v = i32::from(freqs[sym]) + delta;
            if v < 0 || v > m as i32 {
                return None;
            }
            freqs[sym] = v as u16;
            delta_sum += delta;
        }
        *pos = br.finish()?;
        for &f in freqs.iter() {
            if f != 0 {
                sum += u32::from(f);
                active += 1;
            }
        }
        if active < 2 {
            return None;
        }
    } else {
        return None;
    }

    if sum != m {
        return None;
    }
    Some((active, 0, reused_exact))
}

static RCP_LUT: [u64; 4097] = {
    let mut tbl = [0u64; 4097];
    let mut f = 1usize;
    while f <= 4096 {
        tbl[f] = u64::MAX / (f as u64);
        f += 1;
    }
    tbl
};

/// AoS symbol entry for fast rANS encoding (16 bytes, single cache-line fetch).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EncSym {
    rcp: u64,
    freq: u32,
    cum: u32,
}

impl EncSym {
    #[inline(always)]
    fn new(freq: u32, cum: u32) -> Self {
        let idx = freq as usize;
        let rcp = if idx < RCP_LUT.len() {
            RCP_LUT[idx]
        } else {
            u64::MAX.checked_div(u64::from(freq)).unwrap_or(0)
        };
        Self { rcp, freq, cum }
    }

    #[inline(always)]
    fn advance<const PROB_BITS: u32>(self, x: u32) -> u32 {
        // Write 2^64 = f*rcp + d, 1 <= d <= f. Then
        // (x+1)*rcp/2^64 = (x+1 - (x+1)*d/2^64)/f.
        // The subtracted term is strictly between 0 and 1 for u32 x
        // and 0 < f < 2^32, so the high half equals floor(x/f).
        let q = (((u64::from(x) + 1) as u128 * u128::from(self.rcp)) >> 64) as u32;
        // q*M + (x - q*f) + cum. Renormalization ensures q < 2^(32-P).
        x + q * ((1 << PROB_BITS) - self.freq) + self.cum
    }
}

/// Reusable scratch buffers for multi-context rANS encoding (avoids per-call Vec alloc/free).
pub struct Rans2CtxScratch {
    counts: Vec<u32>,
    enc: Vec<EncSym>,
}

impl Rans2CtxScratch {
    pub fn new() -> Self {
        Self {
            counts: Vec::new(),
            enc: Vec::new(),
        }
    }
}

impl Default for Rans2CtxScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Fills one symbol run of the packed decode LUT; `dst.len()` is the symbol frequency.
#[inline(always)]
fn fill_lut_run(dst: &mut [u32], sym: u32) {
    let freq = dst.len() as u32;
    // Packed LUT layout: bits [0..7] = sym, bits [8..19] = bias (0..4095), bits [20..31] = freq (1..4095).
    // Placing freq in the top 12 bits removes `& 0xFFF` from the multiply critical path.
    let base = sym | (freq << 20);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let k = {
        let mut k: u32 = 0;
        use core::arch::x86_64::*;
        if freq >= 8 {
            let lim = freq & !7u32;
            let p = dst.as_mut_ptr();
            // SAFETY: AVX2 is statically enabled for this build (cfg above), so calling the
            // `#[target_feature(enable = "avx2")]` intrinsics is sound; each 32-byte unaligned
            // store covers `k..k + 8` with `k + 8 <= lim <= dst.len()`.
            unsafe {
                let mut v = _mm256_add_epi32(
                    _mm256_set1_epi32(base as i32),
                    _mm256_setr_epi32(0, 1 << 8, 2 << 8, 3 << 8, 4 << 8, 5 << 8, 6 << 8, 7 << 8),
                );
                let step = _mm256_set1_epi32(8 << 8);
                while k < lim {
                    _mm256_storeu_si256(p.add(k as usize) as *mut __m256i, v);
                    v = _mm256_add_epi32(v, step);
                    k += 8;
                }
            }
        }
        k
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(target_feature = "avx2")))]
    let k = {
        let mut k: u32 = 0;
        use core::arch::x86_64::*;
        if freq >= 4 {
            let lim = freq & !3u32;
            let p = dst.as_mut_ptr();
            // SAFETY: SSE2 is statically enabled for this build (cfg above); each 16-byte unaligned
            // store covers `k..k + 4` with `k + 4 <= lim <= dst.len()`.
            unsafe {
                let mut v = _mm_add_epi32(
                    _mm_set1_epi32(base as i32),
                    _mm_setr_epi32(0, 1 << 8, 2 << 8, 3 << 8),
                );
                let step = _mm_set1_epi32(4 << 8);
                while k < lim {
                    _mm_storeu_si128(p.add(k as usize) as *mut __m128i, v);
                    v = _mm_add_epi32(v, step);
                    k += 4;
                }
            }
        }
        k
    };
    #[cfg(not(all(target_arch = "x86_64", any(target_feature = "avx2", target_feature = "sse2"))))]
    let k: u32 = 0;
    for (slot, kk) in dst[k as usize..].iter_mut().zip(k..) {
        *slot = base | (kk << 8);
    }
}

/// Packed decode table: 1 u32 per slot.
/// bits [0..7] = sym, bits [8..19] = bias (slot - cum), bits [20..31] = freq.
pub struct RansDecTable<const PROB_BITS: u32> {
    pub lut: Vec<u32>,
}

impl<const PROB_BITS: u32> Default for RansDecTable<PROB_BITS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const PROB_BITS: u32> RansDecTable<PROB_BITS> {
    pub fn new() -> Self {
        Self {
            lut: vec![0u32; 1usize << PROB_BITS],
        }
    }

    /// Builds the LUT from frequencies validated by `read_rans_table` (sum == `1 << PROB_BITS`).
    pub fn init(&mut self, freqs: &[u16]) {
        let mut c: usize = 0;
        for (s, &fr) in freqs.iter().enumerate() {
            let f = fr as usize;
            if f == 0 {
                continue;
            }
            // Slicing enforces the sum invariant; validated tables never exceed `lut.len()`.
            fill_lut_run(&mut self.lut[c..c + f], s as u32);
            c += f;
        }
    }
}

/// 4-way interleaved rANS encode using exact high-half reciprocal multiplication.
pub fn rans4_encode<const PROB_BITS: u32>(
    src: &[u8],
    nsym: usize,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
) {
    rans4_encode_with_hist::<PROB_BITS>(src, nsym, out, scratch_u16, None, None);
}

pub(super) fn rans4_encode_with_hist<const PROB_BITS: u32>(
    src: &[u8],
    nsym: usize,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    prev: Option<&[u16]>,
    next: Option<(&mut bool, &mut [u16])>,
) {
    let n = src.len();
    let mut counts = [0u32; 256];
    for &b in src {
        counts[b as usize] += 1;
    }
    let mut freqs = [0u16; 256];
    let (active, _) = choose_and_write_table::<PROB_BITS, false>(
        &counts[..nsym],
        &mut freqs[..nsym],
        prev,
        out,
        true,
    );
    if active >= 2 {
        if let Some((nv, nf)) = next {
            nf[..nsym].copy_from_slice(&freqs[..nsym]);
            *nv = true;
        }
    }
    if active <= 1 || n == 0 {
        return;
    }

    let mut syms = [EncSym::default(); 256];
    let mut c: u32 = 0;
    for (es, &fr) in syms.iter_mut().zip(&freqs[..nsym]) {
        let f = fr as u32;
        *es = EncSym::new(f, c);
        c += f;
    }

    const RANS_L: u32 = 1u32 << 16;
    let xmax_shift: u32 = 32 - PROB_BITS;

    let mut st = [RANS_L; 4];
    scratch_u16.clear();
    if scratch_u16.capacity() < n + 16 {
        scratch_u16.reserve(n + 16 - scratch_u16.len());
    }

    let mut slen: usize = 0;
    // SAFETY: every `src_p.add(i)` uses `i < n == src.len()`; `syms`/`st` indices are a `u8`
    // (< 256) and `i & 3` (< 4). Each symbol emits at most one u16 (x < 2^32 and
    // `x_max >= 2^16` for PROB_BITS <= 16), so `slen <= n < capacity (>= n + 16)` for every
    // `sp.add(slen)` write, and `set_len(slen)` only exposes written elements.
    unsafe {
        let sp = scratch_u16.as_mut_ptr();
        let src_p = src.as_ptr();

        // Tail: indices from n-1 down to n & !3.
        let n4 = n & !3usize;
        let mut i = n;
        while i > n4 {
            i -= 1;
            let lane = i & 3;
            let s = *src_p.add(i) as usize;
            let es = *syms.get_unchecked(s);
            let mut x = *st.get_unchecked(lane);
            let x_max = es.freq << xmax_shift;
            if x >= x_max {
                *sp.add(slen) = (x & 0xFFFF) as u16;
                slen += 1;
                x >>= 16;
            }
            *st.get_unchecked_mut(lane) = es.advance::<PROB_BITS>(x);
        }

        // 4-way unrolled register loop: i-1 (lane 3), i-2 (lane 2), i-3 (lane 1), i-4 (lane 0).
        let (mut s0, mut s1, mut s2, mut s3) = (st[0], st[1], st[2], st[3]);
        while i >= 4 {
            i -= 4;
            let es3 = *syms.get_unchecked(*src_p.add(i + 3) as usize);
            if s3 >= (es3.freq << xmax_shift) {
                *sp.add(slen) = (s3 & 0xFFFF) as u16;
                slen += 1;
                s3 >>= 16;
            }
            s3 = es3.advance::<PROB_BITS>(s3);

            let es2 = *syms.get_unchecked(*src_p.add(i + 2) as usize);
            if s2 >= (es2.freq << xmax_shift) {
                *sp.add(slen) = (s2 & 0xFFFF) as u16;
                slen += 1;
                s2 >>= 16;
            }
            s2 = es2.advance::<PROB_BITS>(s2);

            let es1 = *syms.get_unchecked(*src_p.add(i + 1) as usize);
            if s1 >= (es1.freq << xmax_shift) {
                *sp.add(slen) = (s1 & 0xFFFF) as u16;
                slen += 1;
                s1 >>= 16;
            }
            s1 = es1.advance::<PROB_BITS>(s1);

            let es0 = *syms.get_unchecked(*src_p.add(i) as usize);
            if s0 >= (es0.freq << xmax_shift) {
                *sp.add(slen) = (s0 & 0xFFFF) as u16;
                slen += 1;
                s0 >>= 16;
            }
            s0 = es0.advance::<PROB_BITS>(s0);
        }
        st = [s0, s1, s2, s3];
        scratch_u16.set_len(slen);
    }

    let payload_bytes = 16u32 + (slen as u32) * 2;
    put_u32(out, payload_bytes);
    for &s in &st {
        put_u32(out, s);
    }
    let base = out.len();
    out.reserve(slen * 2);
    // SAFETY: `reserve` guarantees capacity for `base + 2 * slen` bytes; we write exactly
    // `2 * slen` bytes after `base` (reading `scratch_u16[0..slen]`) before `set_len`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(base);
        let sp = scratch_u16.as_ptr();
        let mut k = slen;
        while k > 0 {
            k -= 1;
            let w = (*sp.add(k)).to_le_bytes();
            *dst = w[0];
            *dst.add(1) = w[1];
            dst = dst.add(2);
        }
        out.set_len(base + slen * 2);
    }
}

pub fn rans4_decode<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    dst: &mut [u8],
    n: usize,
    nsym: usize,
    tab: &mut RansDecTable<PROB_BITS>,
) -> bool {
    rans4_decode_with_hist::<PROB_BITS>(data, pos, dst, n, nsym, tab, None)
}

#[inline(always)]
pub(super) fn rans4_decode_with_hist<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    dst: &mut [u8],
    n: usize,
    nsym: usize,
    tab: &mut RansDecTable<PROB_BITS>,
    hist: Option<(&mut bool, &mut [u16])>,
) -> bool {
    rans4_decode_prefix_with_hist::<PROB_BITS>(data, pos, dst, n, n, nsym, tab, hist)
}

/// Decodes the first `n_out` of the `n` symbols of one stream (all of them when `n_out >= n`)
/// and moves `*pos` past the whole stream. The four lanes decode the symbols in order, so a
/// prefix is the same as the start of a full decode; only the full decode checks that the
/// payload ends where the last symbol does.
#[allow(clippy::too_many_arguments)]
pub(super) fn rans4_decode_prefix_with_hist<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    dst: &mut [u8],
    n: usize,
    n_out: usize,
    nsym: usize,
    tab: &mut RansDecTable<PROB_BITS>,
    mut hist: Option<(&mut bool, &mut [u16])>,
) -> bool {
    let mut freqs = [0u16; 256];
    let prev_slice = hist
        .as_ref()
        .and_then(|(valid, prev)| if **valid { Some(&prev[..nsym]) } else { None });
    let Some((active, single, _)) =
        read_rans_table_with_prev::<PROB_BITS>(data, pos, &mut freqs[..nsym], prev_slice)
    else {
        return false;
    };
    if active >= 2 {
        if let Some((valid, prev)) = hist.as_mut() {
            prev[..nsym].copy_from_slice(&freqs[..nsym]);
            **valid = true;
        }
    }
    if n == 0 {
        return true;
    }
    let full = n_out >= n;
    let n = n.min(n_out);
    if dst.len() < n {
        return false;
    }
    if active == 0 {
        return false;
    }
    if active == 1 {
        dst[..n].fill(single as u8);
        return true;
    }
    let end = data.len();
    if end - *pos < 4 {
        return false;
    }
    let payload_bytes = get_u32(&data[*pos..]) as usize;
    *pos += 4;
    if payload_bytes < 16 || end - *pos < payload_bytes {
        return false;
    }
    let sp_start = *pos;
    let send_off = sp_start + payload_bytes;
    *pos = send_off;

    tab.init(&freqs[..nsym]);

    let mask: u32 = (1u32 << PROB_BITS) - 1;
    const RANS_L: u32 = 1u32 << 16;

    // SAFETY: `sp_start + payload_bytes <= data.len()` and `payload_bytes >= 16` cover the
    // four initial u32 loads. Stream loads are guarded by `send - sp`: the 8-symbol loop needs
    // >= 16 bytes for two u64 loads (sp advances <= 8 between them), the 4-symbol loop >= 8
    // for one u64, the scalar tail >= 2 for one u16. LUT indices are `& mask` (< 1 << PROB_BITS
    // <= lut.len(), enforced by `tab.init`). Output stores stay below `n <= dst.len()`.
    unsafe {
        let base_ptr = data.as_ptr();
        let mut sp = base_ptr.add(sp_start);
        let send = base_ptr.add(send_off);
        let mut s0 = get_u32_ptr(sp);
        let mut s1 = get_u32_ptr(sp.add(4));
        let mut s2 = get_u32_ptr(sp.add(8));
        let mut s3 = get_u32_ptr(sp.add(12));
        sp = sp.add(16);

        let lut = tab.lut.as_ptr();
        let dst_p = dst.as_mut_ptr();

        let mut i: usize = 0;
        let n8 = n & !7usize;
        while i < n8 && (send as usize) - (sp as usize) >= 16 {
            // First 4 symbols
            let e0 = *lut.add((s0 & mask) as usize);
            let e1 = *lut.add((s1 & mask) as usize);
            let e2 = *lut.add((s2 & mask) as usize);
            let e3 = *lut.add((s3 & mask) as usize);
            let lo = (e0 & 0xFF)
                | ((e1 & 0xFF) << 8)
                | ((e2 & 0xFF) << 16)
                | ((e3 & 0xFF) << 24);

            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & 0xFFF);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & 0xFFF);
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & 0xFFF);
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & 0xFFF);

            let raw = get_u64_ptr(sp);
            let m0 = (s0 < RANS_L) as u32;
            let m1 = (s1 < RANS_L) as u32;
            let m2 = (s2 < RANS_L) as u32;
            let m3 = (s3 < RANS_L) as u32;
            let m01 = m0 + m1;
            let m23 = m2 + m3;
            let w0 = (raw & 0xFFFF) as u32;
            let w1 = ((raw >> (m0 << 4)) & 0xFFFF) as u32;
            let w2 = ((raw >> (m01 << 4)) & 0xFFFF) as u32;
            let w3 = ((raw >> ((m01 + m2) << 4)) & 0xFFFF) as u32;
            s0 = if m0 != 0 { (s0 << 16) | w0 } else { s0 };
            s1 = if m1 != 0 { (s1 << 16) | w1 } else { s1 };
            s2 = if m2 != 0 { (s2 << 16) | w2 } else { s2 };
            s3 = if m3 != 0 { (s3 << 16) | w3 } else { s3 };
            sp = sp.add(((m01 + m23) as usize) << 1);

            // Second 4 symbols
            let f0 = *lut.add((s0 & mask) as usize);
            let f1 = *lut.add((s1 & mask) as usize);
            let f2 = *lut.add((s2 & mask) as usize);
            let f3 = *lut.add((s3 & mask) as usize);
            let hi = (f0 & 0xFF)
                | ((f1 & 0xFF) << 8)
                | ((f2 & 0xFF) << 16)
                | ((f3 & 0xFF) << 24);
            let out8 = (lo as u64) | ((hi as u64) << 32);
            core::ptr::write_unaligned(dst_p.add(i) as *mut u64, out8.to_le());

            s0 = (f0 >> 20) * (s0 >> PROB_BITS) + ((f0 >> 8) & 0xFFF);
            s1 = (f1 >> 20) * (s1 >> PROB_BITS) + ((f1 >> 8) & 0xFFF);
            s2 = (f2 >> 20) * (s2 >> PROB_BITS) + ((f2 >> 8) & 0xFFF);
            s3 = (f3 >> 20) * (s3 >> PROB_BITS) + ((f3 >> 8) & 0xFFF);

            let raw2 = get_u64_ptr(sp);
            let n0 = (s0 < RANS_L) as u32;
            let n1 = (s1 < RANS_L) as u32;
            let n2 = (s2 < RANS_L) as u32;
            let n3 = (s3 < RANS_L) as u32;
            let n01 = n0 + n1;
            let n23 = n2 + n3;
            let v0 = (raw2 & 0xFFFF) as u32;
            let v1 = ((raw2 >> (n0 << 4)) & 0xFFFF) as u32;
            let v2 = ((raw2 >> (n01 << 4)) & 0xFFFF) as u32;
            let v3 = ((raw2 >> ((n01 + n2) << 4)) & 0xFFFF) as u32;
            s0 = if n0 != 0 { (s0 << 16) | v0 } else { s0 };
            s1 = if n1 != 0 { (s1 << 16) | v1 } else { s1 };
            s2 = if n2 != 0 { (s2 << 16) | v2 } else { s2 };
            s3 = if n3 != 0 { (s3 << 16) | v3 } else { s3 };
            sp = sp.add(((n01 + n23) as usize) << 1);

            i += 8;
        }
        let n4 = n & !3usize;
        while i < n4 && (send as usize) - (sp as usize) >= 8 {
            let e0 = *lut.add((s0 & mask) as usize);
            let e1 = *lut.add((s1 & mask) as usize);
            let e2 = *lut.add((s2 & mask) as usize);
            let e3 = *lut.add((s3 & mask) as usize);
            let out4 = (e0 & 0xFF)
                | ((e1 & 0xFF) << 8)
                | ((e2 & 0xFF) << 16)
                | ((e3 & 0xFF) << 24);
            core::ptr::write_unaligned(dst_p.add(i) as *mut u32, out4.to_le());

            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & 0xFFF);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & 0xFFF);
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & 0xFFF);
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & 0xFFF);

            // Single 64-bit load breaks the 4-way serialized `sp` dependency chain.
            let raw = get_u64_ptr(sp);
            let m0 = (s0 < RANS_L) as u32;
            let m1 = (s1 < RANS_L) as u32;
            let m2 = (s2 < RANS_L) as u32;
            let m3 = (s3 < RANS_L) as u32;

            let sh1 = m0 << 4;
            let m01 = m0 + m1;
            let sh2 = m01 << 4;
            let m012 = m01 + m2;
            let sh3 = m012 << 4;

            let w0 = (raw & 0xFFFF) as u32;
            let w1 = ((raw >> sh1) & 0xFFFF) as u32;
            let w2 = ((raw >> sh2) & 0xFFFF) as u32;
            let w3 = ((raw >> sh3) & 0xFFFF) as u32;

            s0 = if m0 != 0 { (s0 << 16) | w0 } else { s0 };
            s1 = if m1 != 0 { (s1 << 16) | w1 } else { s1 };
            s2 = if m2 != 0 { (s2 << 16) | w2 } else { s2 };
            s3 = if m3 != 0 { (s3 << 16) | w3 } else { s3 };
            sp = sp.add(((m012 + m3) as usize) << 1);

            i += 4;
        }
        let mut st = [s0, s1, s2, s3];
        while i < n {
            let lane = i & 3;
            let mut x = st[lane];
            let e = *lut.add((x & mask) as usize);
            *dst_p.add(i) = e as u8;
            x = (e >> 20) * (x >> PROB_BITS) + ((e >> 8) & 0xFFF);
            if x < RANS_L {
                if (send as usize) - (sp as usize) < 2 {
                    return false;
                }
                x = (x << 16) | (get_u16_ptr(sp) as u32);
                sp = sp.add(2);
            }
            st[lane] = x;
            i += 1;
        }
        !full || sp == send
    }
}

/// 2-way interleaved multi-context rANS encoder for fast inline context-modelled literals.
#[allow(dead_code)]
pub fn rans2_ctx_encode<const PROB_BITS: u32>(
    syms: &[u8],
    ctxs: &[u8],
    nctx: usize,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    ctx_scratch: &mut Rans2CtxScratch,
) {
    encode_ctx::<PROB_BITS, false>(syms, ctxs, nctx, out, scratch_u16, ctx_scratch, None, None);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_ctx<const PROB_BITS: u32, const CLASS: bool>(
    syms: &[u8],
    ctxs: &[u8],
    nctx: usize,
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    ctx_scratch: &mut Rans2CtxScratch,
    prev: Option<(&[u8; 64], &[[u16; 256]; 64])>,
    mut next: Option<(&mut [u8; 64], &mut [[u16; 256]; 64])>,
) {
    const RANS_L: u32 = 1u32 << 16;
    let xmax_shift: u32 = 32 - PROB_BITS;
    let n = syms.len();
    assert!(nctx <= 64 && ctxs.len() >= n);

    const { assert!(PROB_BITS >= 10 && PROB_BITS <= 12) };
    let needed = nctx * 256;
    if ctx_scratch.counts.len() < needed {
        ctx_scratch.counts.resize(needed, 0);
    }
    let counts = &mut ctx_scratch.counts[..needed];
    counts.fill(0);
    // Bounds-checked histogram: indexing `counts` (len nctx * 256) also proves every
    // `ctxs[i] < nctx`, which the unchecked encode loop below relies on.
    for (&s, &c) in syms.iter().zip(ctxs) {
        debug_assert!((c as usize) < nctx);
        counts[((c as usize) << 8) | s as usize] += 1;
    }

    if ctx_scratch.enc.len() < needed {
        ctx_scratch.enc.resize(needed, EncSym::default());
    }
    let enc = &mut ctx_scratch.enc[..needed];
    let mut is_single = [0u8; 64];
    let mut freqs = [0u16; 256];

    for c in 0..nctx {
        let prev_row = prev.and_then(|(pbs, rows)| {
            if pbs[c] == PROB_BITS as u8 { Some(&rows[c][..]) } else { None }
        });
        let (act, _) = choose_and_write_table::<PROB_BITS, CLASS>(
            &counts[c * 256..(c + 1) * 256],
            &mut freqs,
            prev_row,
            out,
            PROB_BITS < 12,
        );
        if act <= 1 {
            is_single[c] = 1;
        } else {
            if let Some((npb, nf)) = next.as_mut() {
                nf[c].copy_from_slice(&freqs);
                npb[c] = PROB_BITS as u8;
            }
            let mut acc: u32 = 0;
            let dst = &mut enc[c * 256..(c + 1) * 256];
            for (es, &fr) in dst.iter_mut().zip(&freqs) {
                let f = fr as u32;
                *es = EncSym::new(f, acc);
                acc += f;
            }
        }
    }

    let mut st = [RANS_L; 2];
    scratch_u16.clear();
    if scratch_u16.capacity() < n + 16 {
        scratch_u16.reserve(n + 16 - scratch_u16.len());
    }

    let mut slen: usize = 0;
    // SAFETY: `i < n <= syms.len(), ctxs.len()`; every `c < nctx <= 64` (proven by the checked
    // histogram above), so `single_p.add(c)` is within `is_single` and
    // `c * 256 + sym < nctx * 256 == enc.len()`; `lane < 2`. At most one u16 is emitted per
    // symbol, so `slen <= n < capacity` and `set_len(slen)` exposes only written elements.
    unsafe {
        let sp = scratch_u16.as_mut_ptr();
        let sym_p = syms.as_ptr();
        let ctx_p = ctxs.as_ptr();
        let enc_p = enc.as_ptr();
        let single_p = is_single.as_ptr();

        let mut i = n;
        while i > 0 {
            i -= 1;
            let c = *ctx_p.add(i) as usize;
            if *single_p.add(c) != 0 {
                continue;
            }
            let lane = i & 1;
            let es = *enc_p.add(c * 256 + (*sym_p.add(i) as usize));
            let mut x = *st.get_unchecked(lane);
            let x_max = es.freq << xmax_shift;
            if x >= x_max {
                *sp.add(slen) = (x & 0xFFFF) as u16;
                slen += 1;
                x >>= 16;
            }
            *st.get_unchecked_mut(lane) = es.advance::<PROB_BITS>(x);
        }
        scratch_u16.set_len(slen);
    }

    let payload_bytes = 8u32 + (slen as u32) * 2;
    put_u32(out, payload_bytes);
    put_u32(out, st[0]);
    put_u32(out, st[1]);
    let base = out.len();
    out.reserve(slen * 2);
    // SAFETY: `reserve` guarantees capacity for `base + 2 * slen` bytes; we write exactly
    // `2 * slen` bytes after `base` (reading `scratch_u16[0..slen]`) before `set_len`.
    unsafe {
        let mut dst = out.as_mut_ptr().add(base);
        let sp = scratch_u16.as_ptr();
        let mut k = slen;
        while k > 0 {
            k -= 1;
            let w = (*sp.add(k)).to_le_bytes();
            *dst = w[0];
            *dst.add(1) = w[1];
            dst = dst.add(2);
        }
        out.set_len(base + slen * 2);
    }
}

pub struct Rans2CtxDecoder<const PROB_BITS: u32> {
    pub luts: Vec<u32>,
    pub st: [u32; 2],
    pub lane: usize,
    pub sp_off: usize,
    pub send_off: usize,
    pub(super) prob_bits: u8,
}

impl<const PROB_BITS: u32> Default for Rans2CtxDecoder<PROB_BITS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const PROB_BITS: u32> Rans2CtxDecoder<PROB_BITS> {
    pub fn new() -> Self {
        Self {
            luts: Vec::new(),
            st: [0, 0],
            lane: 0,
            sp_off: 0,
            send_off: 0,
            prob_bits: PROB_BITS as u8,
        }
    }

    #[allow(dead_code)]
    pub fn init(&mut self, data: &[u8], pos: &mut usize, nctx: usize) -> bool {
        self.init_with_hist_pb::<PROB_BITS>(data, pos, nctx, None)
    }

    #[allow(dead_code)]
    pub(super) fn init_with_hist(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        nctx: usize,
        hist: Option<(&mut [u8; 64], &mut [[u16; 256]; 64], &mut [bool; 64])>,
    ) -> bool {
        self.init_with_hist_pb::<PROB_BITS>(data, pos, nctx, hist)
    }

    pub(super) fn init_with_hist_pb<const PB: u32>(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        nctx: usize,
        hist: Option<(&mut [u8; 64], &mut [[u16; 256]; 64], &mut [bool; 64])>,
    ) -> bool {
        if !read_ctx_luts::<PB>(data, pos, nctx, &mut self.luts, hist) {
            return false;
        }
        self.prob_bits = PB as u8;
        let end = data.len();
        if end - *pos < 4 {
            return false;
        }
        let payload_bytes = get_u32(&data[*pos..]) as usize;
        *pos += 4;
        if payload_bytes < 8 || end - *pos < payload_bytes {
            return false;
        }
        let sp = *pos;
        let send = sp + payload_bytes;
        *pos = send;
        self.st[0] = get_u32(&data[sp..]);
        self.st[1] = get_u32(&data[sp + 4..]);
        self.sp_off = sp + 8;
        self.send_off = send;
        self.lane = 0;
        true
    }
}

/// Reads `nctx` frequency tables (1 to 64) and builds their packed decode rows in `luts`,
/// which then holds `nctx << PROB_BITS` entries. A context with one symbol or none gets
/// the identity row: it yields its symbol and leaves the state as it is.
fn read_ctx_luts<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    nctx: usize,
    luts: &mut Vec<u32>,
    mut hist: Option<(&mut [u8; 64], &mut [[u16; 256]; 64], &mut [bool; 64])>,
) -> bool {
    if nctx == 0
        || nctx > 64
        || (PROB_BITS == 11 && nctx > 32)
        || (PROB_BITS == 12 && nctx > 16)
    {
        return false;
    }
    let m: usize = 1usize << PROB_BITS;
    let old_ctx = luts.len() / m;
    if luts.len() != nctx * m {
        luts.resize(nctx * m, 0);
        if let Some((_, _, synced)) = hist.as_mut() {
            if nctx < old_ctx {
                // Shrinking `luts` drops rows >= nctx; mark them unsynced so a later growth
                // cannot mistake zero-filled rows for a cached LUT.
                synced[nctx..].fill(false);
            } else if old_ctx < nctx {
                synced[old_ctx..nctx].fill(false);
            }
        }
    }
    let mut freqs = [0u16; 256];
    for (c, lut) in luts[..nctx * m].chunks_exact_mut(m).enumerate() {
        let prev_slice = hist.as_ref().and_then(|(pbs, prev, _)| {
            if pbs[c] == PROB_BITS as u8 { Some(&prev[c][..]) } else { None }
        });
        let Some((act, single, reused_exact)) =
            read_rans_table_with_prev::<PROB_BITS>(data, pos, &mut freqs, prev_slice)
        else {
            return false;
        };
        if act == 1 && PROB_BITS == 12 {
            return false;
        }
        if act <= 1 {
            if let Some((_, _, synced)) = hist.as_mut() {
                synced[c] = false;
            }
            if PROB_BITS == 12 {
                lut.fill(0);
            } else {
                // Identity transition: freq = M, bias = slot -> state_new = state!
                fill_lut_run(lut, (single as u32) & 0xFF);
            }
        } else if reused_exact {
            let need_fill = match hist.as_mut() {
                Some((_, _, synced)) => {
                    let need = !synced[c];
                    synced[c] = true;
                    need
                }
                None => true,
            };
            if need_fill {
                let mut acc: usize = 0;
                for (s, &fr) in freqs.iter().enumerate() {
                    let f = fr as usize;
                    if f == 0 {
                        continue;
                    }
                    fill_lut_run(&mut lut[acc..acc + f], s as u32);
                    acc += f;
                }
            }
        } else {
            if let Some((pbs, prev, synced)) = hist.as_mut() {
                prev[c].copy_from_slice(&freqs);
                pbs[c] = PROB_BITS as u8;
                synced[c] = true;
            }
            // `read_rans_table_with_prev` verified sum(freqs) == M == lut.len().
            let mut acc: usize = 0;
            for (s, &fr) in freqs.iter().enumerate() {
                let f = fr as usize;
                if f == 0 {
                    continue;
                }
                fill_lut_run(&mut lut[acc..acc + f], s as u32);
                acc += f;
            }
        }
    }
    true
}

// Quartered class coder.
//
// The symbols are cut into four quarters, the last one taking the `len % 4` symbols left
// over, and the quarters are coded side by side with one rANS state each. The context of a
// symbol is the class (`>> shift`) of the symbol before it in its quarter, class 0 at the
// start of a quarter. A decoder then follows four chains that do not wait for each other,
// where one chain through the whole stream would hold every symbol back until the one
// before it is known.
//
// Stream: one frequency table per class, the payload size (u32), the four states, then the
// 16-bit words in the order the decoder takes them: for each position of a quarter the
// quarters 0 to 3, then the symbols the last quarter has beyond the others.

/// Counts for [`rans4q_class_encode`]: `counts[class][symbol]` over the `256 >> shift`
/// classes of the quartered class coder.
pub(super) fn rans4q_class_counts(syms: &[u8], shift: u32, counts: &mut [[u32; 256]]) {
    for row in counts.iter_mut() {
        row.fill(0);
    }
    let q = syms.len() / 4;
    for j in 0..4 {
        let part = if j < 3 { &syms[j * q..(j + 1) * q] } else { &syms[3 * q..] };
        let mut prev = 0u8;
        for &s in part {
            counts[usize::from(prev >> shift)][usize::from(s)] += 1;
            prev = s;
        }
    }
}

/// Codes `syms` with the quartered class coder. `counts` comes from
/// [`rans4q_class_counts`] on the same symbols and `shift` (2 to 7).
#[allow(clippy::too_many_arguments)]
pub(super) fn rans4q_class_encode<const PROB_BITS: u32>(
    syms: &[u8],
    shift: u32,
    counts: &[[u32; 256]],
    out: &mut Vec<u8>,
    scratch_u16: &mut Vec<u16>,
    ctx_scratch: &mut Rans2CtxScratch,
    prev: Option<(&[u8; 64], &[[u16; 256]; 64])>,
    mut next: Option<(&mut [u8; 64], &mut [[u16; 256]; 64])>,
) {
    const RANS_L: u32 = 1u32 << 16;
    let xmax_shift: u32 = 32 - PROB_BITS;
    let n = syms.len();
    const { assert!(PROB_BITS >= 10 && PROB_BITS <= 12) };
    assert!((2..=7).contains(&shift));
    let nctx = 256usize >> shift;
    let counts = &counts[..nctx];
    debug_assert_eq!(counts.iter().flatten().map(|&c| c as usize).sum::<usize>(), n);

    let needed = nctx * 256;
    if ctx_scratch.enc.len() < needed {
        ctx_scratch.enc.resize(needed, EncSym::default());
    }
    let enc = &mut ctx_scratch.enc[..needed];
    let mut is_single = [false; 64];
    let mut freqs = [0u16; 256];
    for (c, row) in counts.iter().enumerate() {
        let prev_row = prev.and_then(|(pbs, rows)| {
            if pbs[c] == PROB_BITS as u8 { Some(&rows[c][..]) } else { None }
        });
        let (act, _) = choose_and_write_table::<PROB_BITS, true>(
            row,
            &mut freqs,
            prev_row,
            out,
            PROB_BITS < 12,
        );
        if act <= 1 {
            is_single[c] = true;
        } else {
            if let Some((npb, nf)) = next.as_mut() {
                nf[c].copy_from_slice(&freqs);
                npb[c] = PROB_BITS as u8;
            }
            let mut acc: u32 = 0;
            for (es, &fr) in enc[c * 256..(c + 1) * 256].iter_mut().zip(&freqs) {
                let f = fr as u32;
                *es = EncSym::new(f, acc);
                acc += f;
            }
        }
    }

    let q = n / 4;
    let mut st = [RANS_L; 4];
    scratch_u16.clear();
    if scratch_u16.capacity() < n + 16 {
        scratch_u16.reserve(n + 16 - scratch_u16.len());
    }

    let mut slen: usize = 0;
    // SAFETY: every symbol index is below `n == syms.len()`, and a symbol that is not the
    // first of its quarter has the one before it in the same slice. A class is a byte
    // `>> shift`, below `nctx <= 64`, so `is_single[c]` and `enc[c * 256 + sym]` are in
    // bounds. A symbol emits at most one u16 whatever its table entry holds (one `if`), so
    // `slen <= n < capacity` and `set_len(slen)` exposes only written elements.
    unsafe {
        let sp = scratch_u16.as_mut_ptr();
        let sym_p = syms.as_ptr();
        let enc_p = enc.as_ptr();

        // Codes the symbol at `$idx` on `$lane`; `$first` says it starts its quarter.
        macro_rules! put {
            ($lane:expr, $idx:expr, $first:expr) => {{
                let idx: usize = $idx;
                let c = if $first { 0 } else { (*sym_p.add(idx - 1) >> shift) as usize };
                if !*is_single.get_unchecked(c) {
                    let es = *enc_p.add(c * 256 + *sym_p.add(idx) as usize);
                    let mut x = st[$lane];
                    if x >= (es.freq << xmax_shift) {
                        *sp.add(slen) = (x & 0xFFFF) as u16;
                        slen += 1;
                        x >>= 16;
                    }
                    st[$lane] = es.advance::<PROB_BITS>(x);
                }
            }};
        }

        // The reverse of the decoding order: the symbols the last quarter has beyond the
        // others, then every position of a quarter from the last one, quarters 3 to 0.
        let mut t = n;
        while t > 4 * q {
            t -= 1;
            put!(3, t, t == 3 * q);
        }
        let mut i = q;
        while i > 0 {
            i -= 1;
            put!(3, 3 * q + i, i == 0);
            put!(2, 2 * q + i, i == 0);
            put!(1, q + i, i == 0);
            put!(0, i, i == 0);
        }
        scratch_u16.set_len(slen);
    }

    let payload_bytes = 16u32 + (slen as u32) * 2;
    put_u32(out, payload_bytes);
    for &s in &st {
        put_u32(out, s);
    }
    // The words were produced last to first.
    out.reserve(slen * 2);
    for &w in scratch_u16.iter().rev() {
        put_u16(out, w);
    }
}

/// Decodes the `n` symbols of a [`rans4q_class_encode`] stream into `dst[..n]`. `luts` is
/// the table scratch. Returns false on a malformed stream.
pub(super) fn rans4q_class_decode<const PROB_BITS: u32>(
    data: &[u8],
    pos: &mut usize,
    dst: &mut [u8],
    n: usize,
    shift: u32,
    luts: &mut Vec<u32>,
    hist: Option<(&mut [u8; 64], &mut [[u16; 256]; 64], &mut [bool; 64])>,
) -> bool {
    // The packed LUT has a 12-bit frequency field; singletons at P=12 are promoted by encoder.
    const { assert!(PROB_BITS >= 7 && PROB_BITS <= 12) };
    if !(2..=7).contains(&shift) || dst.len() < n || *pos > data.len() {
        return false;
    }
    if !read_ctx_luts::<PROB_BITS>(data, pos, 256usize >> shift, luts, hist) {
        return false;
    }
    let end = data.len();
    if end - *pos < 4 {
        return false;
    }
    let payload_bytes = get_u32(&data[*pos..]) as usize;
    *pos += 4;
    if payload_bytes < 16 || end - *pos < payload_bytes {
        return false;
    }
    let sp_start = *pos;
    let send_off = sp_start + payload_bytes;
    *pos = send_off;

    let mask: u32 = (1u32 << PROB_BITS) - 1;
    const RANS_L: u32 = 1u32 << 16;
    // The table row of the class of a symbol starts at `(symbol >> shift) << PROB_BITS`:
    // one shift and one mask of the table entry, whose low byte is the symbol.
    let up = PROB_BITS - shift;
    let rows = (0xFFu32 >> shift) << PROB_BITS;
    let q = n / 4;

    // SAFETY: `sp_start + payload_bytes <= data.len()` and `payload_bytes >= 16` cover the
    // four initial u32 loads. The four-symbol loop needs 8 stream bytes for its one u64 load
    // and takes at most 8; a checked step needs 2 for its u16. A table index is a row start,
    // at most `rows`, plus a state `& mask`: below `(256 >> shift) << PROB_BITS`, the length
    // `read_ctx_luts` gave `luts`. Output stores are below `4 * q <= n <= dst.len()` in the
    // loops over the quarters and below `n` after them.
    unsafe {
        let base_ptr = data.as_ptr();
        let mut sp = base_ptr.add(sp_start);
        let send = base_ptr.add(send_off);
        let mut s0 = get_u32_ptr(sp);
        let mut s1 = get_u32_ptr(sp.add(4));
        let mut s2 = get_u32_ptr(sp.add(8));
        let mut s3 = get_u32_ptr(sp.add(12));
        sp = sp.add(16);

        let lut = luts.as_ptr();
        let d0 = dst.as_mut_ptr();
        let d1 = d0.add(q);
        let d2 = d0.add(2 * q);
        let d3 = d0.add(3 * q);
        let (mut r0, mut r1, mut r2, mut r3) = (0usize, 0usize, 0usize, 0usize);

        let mut i: usize = 0;
        while i < q && (send as usize) - (sp as usize) >= 8 {
            let e0 = *lut.add(r0 + (s0 & mask) as usize);
            let e1 = *lut.add(r1 + (s1 & mask) as usize);
            let e2 = *lut.add(r2 + (s2 & mask) as usize);
            let e3 = *lut.add(r3 + (s3 & mask) as usize);
            *d0.add(i) = e0 as u8;
            *d1.add(i) = e1 as u8;
            *d2.add(i) = e2 as u8;
            *d3.add(i) = e3 as u8;
            r0 = ((e0 << up) & rows) as usize;
            r1 = ((e1 << up) & rows) as usize;
            r2 = ((e2 << up) & rows) as usize;
            r3 = ((e3 << up) & rows) as usize;

            s0 = (e0 >> 20) * (s0 >> PROB_BITS) + ((e0 >> 8) & 0xFFF);
            s1 = (e1 >> 20) * (s1 >> PROB_BITS) + ((e1 >> 8) & 0xFFF);
            s2 = (e2 >> 20) * (s2 >> PROB_BITS) + ((e2 >> 8) & 0xFFF);
            s3 = (e3 >> 20) * (s3 >> PROB_BITS) + ((e3 >> 8) & 0xFFF);

            // One 64-bit load serves the four states, as in `rans4_decode`.
            let raw = get_u64_ptr(sp);
            let m0 = (s0 < RANS_L) as u32;
            let m1 = (s1 < RANS_L) as u32;
            let m2 = (s2 < RANS_L) as u32;
            let m3 = (s3 < RANS_L) as u32;
            let m01 = m0 + m1;
            let m012 = m01 + m2;
            let w0 = (raw & 0xFFFF) as u32;
            let w1 = ((raw >> (m0 << 4)) & 0xFFFF) as u32;
            let w2 = ((raw >> (m01 << 4)) & 0xFFFF) as u32;
            let w3 = ((raw >> (m012 << 4)) & 0xFFFF) as u32;
            s0 = if m0 != 0 { (s0 << 16) | w0 } else { s0 };
            s1 = if m1 != 0 { (s1 << 16) | w1 } else { s1 };
            s2 = if m2 != 0 { (s2 << 16) | w2 } else { s2 };
            s3 = if m3 != 0 { (s3 << 16) | w3 } else { s3 };
            sp = sp.add(((m012 + m3) as usize) << 1);
            i += 1;
        }

        // Checked steps: what is left of the quarters once fewer than 8 stream bytes
        // remain, then the symbols the last quarter has beyond the others.
        let mut st = [s0, s1, s2, s3];
        let mut row = [r0, r1, r2, r3];
        macro_rules! step {
            ($lane:expr, $idx:expr) => {{
                let lane: usize = $lane;
                let mut x = st[lane];
                let e = *lut.add(row[lane] + (x & mask) as usize);
                *d0.add($idx) = e as u8;
                row[lane] = ((e << up) & rows) as usize;
                x = (e >> 20) * (x >> PROB_BITS) + ((e >> 8) & 0xFFF);
                if x < RANS_L {
                    if (send as usize) - (sp as usize) < 2 {
                        return false;
                    }
                    x = (x << 16) | (get_u16_ptr(sp) as u32);
                    sp = sp.add(2);
                }
                st[lane] = x;
            }};
        }
        while i < q {
            for lane in 0..4 {
                step!(lane, lane * q + i);
            }
            i += 1;
        }
        for t in 4 * q..n {
            step!(3, t);
        }
        // Decoding must invert all four chains back to the encoder seed.
        sp == send && st == [RANS_L; 4]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_mode4_for_test(freqs: &[u16; 256]) -> Vec<u8> {
        let active = freqs.iter().filter(|&&f| f != 0).count();
        let mut out = vec![4u8];
        let bitmap = out.len();
        let codes = bitmap + 32;
        out.resize(codes + active.div_ceil(2), 0);
        let mut i = 0usize;
        for (symbol, &f) in freqs.iter().enumerate() {
            if f == 0 {
                continue;
            }
            out[bitmap + symbol / 8] |= 1 << (symbol % 8);
            let code = if f <= 12 {
                f as u8 - 1
            } else {
                out.push(f as u8);
                12 + (f >> 8) as u8
            };
            out[codes + i / 2] |= code << (4 * (i % 2));
            i += 1;
        }
        out
    }

    #[test]
    fn class_tables_choose_the_shorter_representation() {
        for major in [12, 13, 127, 128, 255, 256, 511, 512, 767, 768, 895] {
            let mut freq = [0u16; 256];
            // Odd population, alternating holes and both ends of the alphabet.
            for i in 0..128 {
                freq[i * 2] = 1;
            }
            freq[0] = major;
            freq[255] = 1024 - major - 127;
            let mode4 = write_mode4_for_test(&freq);
            let mut legacy = Vec::new();
            write_rans_table::<10>(&mut legacy, &freq);
            let mut packed = Vec::new();
            write_table::<10, true>(&mut packed, &freq);
            assert_eq!(packed[0], 7);
            assert!(packed.len() < mode4.len());
            assert!(legacy.len() < mode4.len());
            for table in [&packed, &legacy, &mode4] {
                let mut decoded = [0; 256];
                let mut pos = 0;
                assert_eq!(read_rans_table::<10>(table, &mut pos, &mut decoded), Some((129, 0)));
                assert_eq!(pos, table.len());
                assert_eq!(decoded, freq);
            }
            for table in [&packed, &mode4] {
                for end in 0..table.len() {
                    assert!(read_rans_table::<10>(&table[..end], &mut 0, &mut [0; 256]).is_none());
                }
            }
            let mut bad_m4 = mode4.clone();
            bad_m4[33] ^= 1;
            assert!(read_rans_table::<10>(&bad_m4, &mut 0, &mut [0; 256]).is_none());
        }
        let mut sparse = [0; 256];
        sparse[0] = 1023;
        sparse[255] = 1;
        let mut out = Vec::new();
        write_table::<10, true>(&mut out, &sparse);
        assert!(out[0] == 2 || out[0] == 7);
        let mut dec = [0; 256];
        let mut pos = 0;
        assert_eq!(read_rans_table::<10>(&out, &mut pos, &mut dec), Some((2, 0)));
        assert_eq!(pos, out.len());
        assert_eq!(dec, sparse);
    }

    #[test]
    fn reuse_and_patch_tables_roundtrip_and_reject_corrupt() {
        fn check<const P: u32, const N: usize>() {
            let mut c1 = [0u32; N];
            for i in 0..N {
                c1[i] = (((i * 13 + 7) % 19) as u32 + 1) * 10;
            }
            c1[0] = 2000;
            c1[N / 2] = 2000;
            let mut f1 = [0u16; N];
            assert!(normalize_freqs::<P>(&c1, &mut f1).0 >= 2);

            // Identical counts -> mode 5 (1-byte exact reuse).
            let mut f_reuse = [0u16; N];
            let mut out_reuse = Vec::new();
            choose_and_write_table::<P, true>(&c1, &mut f_reuse, Some(&f1), &mut out_reuse, true);
            assert_eq!(out_reuse, [5]);
            let mut dec = [0u16; N];
            let mut pos = 0;
            assert_eq!(
                read_rans_table_with_prev::<P>(&out_reuse, &mut pos, &mut dec, Some(&f1)),
                Some((N, 0, true))
            );
            assert_eq!(dec, f1);
            assert!(read_rans_table_with_prev::<P>(&out_reuse, &mut 0, &mut dec, None).is_none());

            // Localized zero-sum drift on 2 symbols -> sparse delta patch (mode 6 or 8), smaller than fresh & reuse.
            let mut c2 = c1;
            c2[0] += 1500;
            c2[N / 2] -= 1500;
            let mut f_patch = [0u16; N];
            let mut out_patch = Vec::new();
            choose_and_write_table::<P, true>(&c2, &mut f_patch, Some(&f1), &mut out_patch, true);
            let mut fresh = Vec::new();
            let mut f_fresh = [0u16; N];
            normalize_freqs::<P>(&c2, &mut f_fresh);
            write_table::<P, true>(&mut fresh, &f_fresh);
            assert!(out_patch[0] == 6 || out_patch[0] == 8);
            assert!(out_patch.len() < fresh.len());
            let mut pos = 0;
            let res = read_rans_table_with_prev::<P>(&out_patch, &mut pos, &mut dec, Some(&f1));
            assert!(res.is_some());
            assert!(!res.unwrap().2);
            assert_eq!(pos, out_patch.len());
            assert_eq!(dec, f_patch);
            assert_eq!(dec.iter().map(|&x| u32::from(x)).sum::<u32>(), 1u32 << P);

            // Truncation at every byte offset must fail.
            for end in 0..out_patch.len() {
                assert!(read_rans_table_with_prev::<P>(&out_patch[..end], &mut 0, &mut dec, Some(&f1)).is_none());
            }
            // No prev must reject patch modes.
            assert!(read_rans_table_with_prev::<P>(&out_patch, &mut 0, &mut dec, None).is_none());

            // Unrelated distribution -> falls back to fresh (not 5, 6, or 8).
            let mut c3 = [0u32; N];
            c3[N - 1] = 900;
            c3[N - 2] = 100;
            let mut f_unrel = [0u16; N];
            let mut out_unrel = Vec::new();
            choose_and_write_table::<P, true>(&c3, &mut f_unrel, Some(&f1), &mut out_unrel, true);
            assert!(!matches!(out_unrel[0], 5 | 6 | 8));

            // Corrupt mode 6 payloads: delta=0, duplicate/out-of-order sym, wrong sum, active < 2.
            let bad_zero_delta = [6, 0, 0, 0];
            assert!(read_rans_table_with_prev::<P>(&bad_zero_delta, &mut 0, &mut dec, Some(&f1)).is_none());
            let bad_order = [6, 1, 2, 1, 1, 2];
            assert!(read_rans_table_with_prev::<P>(&bad_order, &mut 0, &mut dec, Some(&f1)).is_none());
            let bad_sum = [6, 0, 0, 2]; // +1 only -> sum = M + 1
            assert!(read_rans_table_with_prev::<P>(&bad_sum, &mut 0, &mut dec, Some(&f1)).is_none());
            let mut only_two = [0u16; N];
            only_two[0] = (1u16 << P) - 1;
            only_two[1] = 1;
            let mut bad_single = vec![6, 1, 0, 2]; // sym 0 += 1 (zz=2), sym 1 -= 1 (zz=1) -> active=1
            bad_single.push(1);
            bad_single.push(1);
            assert!(read_rans_table_with_prev::<P>(&bad_single, &mut 0, &mut dec, Some(&only_two)).is_none());
        }
        check::<10, 256>();
        check::<10, 64>();
        check::<11, 256>();
        check::<12, 244>();
    }

    #[test]
    fn bitpack_tables_and_patches_roundtrip_and_reject_corrupt() {
        fn check_fresh<const P: u32, const N: usize>(
            seen_layouts: &mut [bool; 3],
            seen_ks: &mut [bool; 3],
        ) {
            let m = 1u16 << P;
            let mut cases: Vec<Vec<u16>> = Vec::new();
            // Case A: sparse layout (scattered active symbols across 0..N).
            {
                let mut f = vec![0u16; N];
                let step = (N / 12).max(2);
                let mut sum = 0u16;
                let mut last_s = 0usize;
                for (idx, s) in (0..N - 1).step_by(step).enumerate() {
                    let v = ((idx % 3) + 1) as u16;
                    if sum + v + 4 <= m {
                        f[s] = v;
                        sum += v;
                        last_s = s;
                    }
                }
                if last_s == N - 1 {
                    f[0] += m - sum;
                } else {
                    f[N - 1] = m - sum;
                }
                cases.push(f);
            }
            // Case B: dense span with moderate frequencies (exercises layout 2 and k=0/1/2).
            for base_v in [1u16, 4u16, 10u16] {
                let mut f = vec![0u16; N];
                let start = if N >= 64 { 8 } else { 2 };
                let stop = (start + N / 2).min(N - 1);
                let mut sum = 0u16;
                for s in start..stop {
                    if (s - start) % 5 == 2 {
                        continue;
                    }
                    let v = base_v + ((s % 3) as u16);
                    if sum + v + base_v <= m {
                        f[s] = v;
                        sum += v;
                    }
                }
                if sum > 0 && sum < m {
                    f[stop] = m - sum;
                    cases.push(f);
                }
            }
            // Case C: dense bitmap across whole alphabet (every 2nd symbol -> layout 0).
            if N >= 64 {
                for base_v in [1u16, 3u16, 8u16] {
                    let mut f = vec![0u16; N];
                    let mut sum = 0u16;
                    for s in (0..N - 1).step_by(2) {
                        if sum + base_v + 1 >= m {
                            break;
                        }
                        f[s] = base_v;
                        sum += base_v;
                    }
                    if sum > 0 && sum < m {
                        f[N - 1] = m - sum;
                        cases.push(f);
                    }
                }
            }

            for freq in cases {
                let mut out = Vec::new();
                write_table::<P, false>(&mut out, &freq);
                let mut dec = vec![0u16; N];
                let mut pos = 0usize;
                let (act, _, _) =
                    read_rans_table_with_prev::<P>(&out, &mut pos, &mut dec, None).unwrap();
                assert_eq!(pos, out.len());
                assert_eq!(dec, freq);
                assert_eq!(act, freq.iter().filter(|&&x| x != 0).count());
                if out[0] == 7 {
                    let sub = out[1];
                    seen_layouts[(sub & 3) as usize] = true;
                    seen_ks[((sub >> 2) & 3) as usize] = true;
                }
                for end in 0..out.len() {
                    assert!(
                        read_rans_table_with_prev::<P>(&out[..end], &mut 0, &mut dec, None)
                            .is_none(),
                        "accepted truncated mode {} fresh table at {end}/{}",
                        out[0],
                        out.len()
                    );
                }
            }

            // Corrupt Mode 7 cases.
            let mut dec = vec![0u16; N];
            for bad_sub in [0x03u8, 0x0Cu8, 0x10u8, 0x80u8] {
                let bad = [7u8, bad_sub, 0, 0, 0xFF];
                assert!(read_rans_table_with_prev::<P>(&bad, &mut 0, &mut dec, None).is_none());
            }
            // Corrupt bitmap with sum >= M before last symbol.
            let mut bm_bad = vec![7u8, 0u8];
            let bm_bytes = N.div_ceil(8);
            bm_bad.resize(2 + bm_bytes, 0);
            bm_bad[2] = 0b11; // active sym 0 and 1
            let mut bw = TableBitWriter::new(&mut bm_bad);
            bw.put_eg(u32::from(m) - 1, 0); // f0 = M >= M before sym 1
            bw.finish();
            assert!(read_rans_table_with_prev::<P>(&bm_bad, &mut 0, &mut dec, None).is_none());

            // Non-zero bit padding in trailing byte of Mode 7 bitmap.
            if N >= 16 {
                let mut pad_bad = vec![7u8, 0u8];
                pad_bad.resize(2 + bm_bytes, 0);
                pad_bad[2] = 0b11;
                let mut bw = TableBitWriter::new(&mut pad_bad);
                bw.put_eg(0, 0); // 1 bit "1" (f0 = 1), 7 bits left over in byte
                bw.finish();
                *pad_bad.last_mut().unwrap() |= 0x80;
                assert!(read_rans_table_with_prev::<P>(&pad_bad, &mut 0, &mut dec, None).is_none());
            }
            // Sparse layout sum >= M before last symbol.
            let mut sp_bad = vec![7u8, 1u8, 0u8]; // layout=1, k=0, active=2
            let mut bw = TableBitWriter::new(&mut sp_bad);
            bw.put_eg(0, 1); // sym 0
            bw.put_eg(u32::from(m) - 1, 0); // f0 = M >= M
            bw.put_eg(0, 1); // sym 1
            bw.finish();
            assert!(read_rans_table_with_prev::<P>(&sp_bad, &mut 0, &mut dec, None).is_none());
            // Dense layout sum >= M before last symbol.
            let mut dn_bad = vec![7u8, 2u8, 0u8, 0u8]; // layout=2, k=0, first=0, span=2
            let mut bw = TableBitWriter::new(&mut dn_bad);
            bw.put_eg(u32::from(m) - 1, 0);
            bw.finish();
            assert!(read_rans_table_with_prev::<P>(&dn_bad, &mut 0, &mut dec, None).is_none());
        }

        fn check_patch<const P: u32, const N: usize>(seen_k_deltas: &mut [bool; 3]) {
            let mut c_base = vec![100u32; N];
            c_base[0] = 5000;
            c_base[N / 2] = 5000;
            let mut prev = vec![0u16; N];
            normalize_freqs::<P>(&c_base, &mut prev);

            // Pattern 1: small -1 drops on prev[s] == 1 symbols (d = -1, zz = 1 -> k_delta = 0).
            let mut c_sb = vec![100u32; N];
            c_sb[N - 1] = 200_000;
            let mut prev_sb = vec![0u16; N];
            normalize_freqs::<P>(&c_sb, &mut prev_sb);
            let mut c_small = c_sb.clone();
            let mut shifted = 0u32;
            for idx in 0..12usize.min(N / 4) {
                let s = 1 + idx * 2;
                if s + 1 < N {
                    shifted += c_small[s];
                    c_small[s] = 0;
                }
            }
            c_small[N - 1] += shifted;
            {
                let mut out = Vec::new();
                let mut freqs = vec![0u16; N];
                choose_and_write_table::<P, false>(&c_small, &mut freqs, Some(&prev_sb), &mut out, true);
                let mut dec = vec![0u16; N];
                let mut pos = 0usize;
                let res = read_rans_table_with_prev::<P>(&out, &mut pos, &mut dec, Some(&prev_sb))
                    .expect("valid k_delta=0 patch");
                assert_eq!(pos, out.len());
                assert_eq!(dec, freqs);
                if out[0] == 8 {
                    assert!(!res.2);
                    seen_k_deltas[(out[2] & 3) as usize] = true;
                }
            }

            // Pattern 2: small +2/-2/+3/-3 shifts (zz = 3..6 -> k_delta = 1).
            let mut c_mid = c_base.clone();
            let mid_pairs = 6usize.min(N / 8);
            let step_d = ((c_base.iter().sum::<u32>() as usize * 3) >> P).max(1) as u32;
            for p_idx in 0..mid_pairs {
                let s1 = 1 + p_idx * 3;
                let s2 = 2 + p_idx * 3;
                if s2 < N && s1 != N / 2 && s2 != N / 2 {
                    let mag = step_d.min(c_mid[s2].saturating_sub(5));
                    c_mid[s1] += mag;
                    c_mid[s2] -= mag;
                }
            }

            let mut patterns: Vec<Vec<u32>> = vec![c_mid];
            for &(edits, delta_mag) in &[(2usize, 3000i32), (5, 1200), (20, 400), (60, 150)] {
                if edits * 2 > N {
                    continue;
                }
                let mut counts = c_base.clone();
                let step = (N / edits).max(2);
                let mut pairs = 0usize;
                let mut idx = 0usize;
                while pairs < edits / 2 && idx + step / 2 < N {
                    let s1 = idx;
                    let s2 = (idx + step / 2).min(N - 1);
                    let mag = (delta_mag as u32).min(counts[s2].saturating_sub(10));
                    counts[s1] += mag;
                    counts[s2] -= mag;
                    pairs += 1;
                    idx += step;
                }
                patterns.push(counts);
            }

            for counts in patterns {
                let mut out = Vec::new();
                let mut freqs = vec![0u16; N];
                choose_and_write_table::<P, false>(&counts, &mut freqs, Some(&prev), &mut out, true);
                let mut dec = vec![0u16; N];
                let mut pos = 0usize;
                let res = read_rans_table_with_prev::<P>(&out, &mut pos, &mut dec, Some(&prev))
                    .expect("valid patched or fresh table");
                assert_eq!(pos, out.len());
                assert_eq!(dec, freqs);
                if out[0] == 8 {
                    assert!(!res.2);
                    let kd = out[2] & 3;
                    seen_k_deltas[kd as usize] = true;
                    for end in 0..out.len() {
                        assert!(read_rans_table_with_prev::<P>(
                            &out[..end],
                            &mut 0,
                            &mut dec,
                            Some(&prev),
                        )
                        .is_none());
                    }
                    assert!(
                        read_rans_table_with_prev::<P>(&out, &mut 0, &mut dec, None).is_none()
                    );
                }
            }

            // Explicit Mode 8 corruption checks.
            let mut dec = vec![0u16; N];
            // k_delta == 3 rejected.
            let mut bad_kd = vec![8u8, 0u8];
            let mut bw = TableBitWriter::new(&mut bad_kd);
            bw.put_bits(3, 2);
            bw.finish();
            assert!(read_rans_table_with_prev::<P>(&bad_kd, &mut 0, &mut dec, Some(&prev)).is_none());

            // edits == 2 where delta0 = +1, delta1 = -1 on [M-1, 1] -> active == 1 -> rejected.
            let m = 1u16 << P;
            let mut only_two = vec![0u16; N];
            only_two[0] = m - 1;
            only_two[1] = 1;
            let k_gap = patch_k_gap(N, 2);
            let mut m8_single = vec![8u8, 0u8]; // edits = 2
            let mut bw = TableBitWriter::new(&mut m8_single);
            bw.put_bits(0, 2); // k_delta = 0
            bw.put_eg(0, k_gap); // sym 0
            bw.put_eg(1, 0); // zz = 2 (+1)
            bw.put_eg(0, k_gap); // sym 1 (delta1 = -1 -> only_two[1] becomes 0)
            bw.finish();
            assert!(
                read_rans_table_with_prev::<P>(&m8_single, &mut 0, &mut dec, Some(&only_two))
                    .is_none()
            );

            // edits == 3 where d0 = +1, d1 = -1 -> d2 = -delta_sum = 0 -> rejected!
            let mut m8_d0 = vec![8u8, 1u8]; // edits = 3
            let k_gap3 = patch_k_gap(N, 3);
            let mut bw = TableBitWriter::new(&mut m8_d0);
            bw.put_bits(0, 2);
            bw.put_eg(0, k_gap3);
            bw.put_eg(1, 0); // +1
            bw.put_eg(0, k_gap3);
            bw.put_eg(0, 0); // -1
            bw.put_eg(0, k_gap3);
            bw.finish();
            assert!(
                read_rans_table_with_prev::<P>(&m8_d0, &mut 0, &mut dec, Some(&prev)).is_none()
            );

            // Out-of-range frequency (v > M) rejected, and non-zero trailing bit padding rejected.
            let mut m8_oob = vec![8u8, 0u8];
            let mut bw = TableBitWriter::new(&mut m8_oob);
            bw.put_bits(0, 2);
            bw.put_eg(0, k_gap);
            bw.put_eg(u32::from(m) * 2, 0); // big positive delta exceeding M
            bw.put_eg(0, k_gap);
            bw.finish();
            assert!(
                read_rans_table_with_prev::<P>(&m8_oob, &mut 0, &mut dec, Some(&prev)).is_none()
            );
        }

        let mut seen_layouts = [false; 3];
        let mut seen_ks = [false; 3];
        check_fresh::<10, 256>(&mut seen_layouts, &mut seen_ks);
        check_fresh::<10, 64>(&mut seen_layouts, &mut seen_ks);
        check_fresh::<11, 256>(&mut seen_layouts, &mut seen_ks);
        check_fresh::<12, 244>(&mut seen_layouts, &mut seen_ks);
        assert_eq!(seen_layouts, [true, true, true]);
        assert_eq!(seen_ks, [true, true, true]);

        // Specific nsym=244 Mode 7 bitmap padding check.
        let mut bm244_pad = vec![7u8, 0u8];
        bm244_pad.resize(2 + 31, 0);
        bm244_pad[2] = 0b11;
        bm244_pad[32] = 0x10; // invalid bit 244 >= 244
        let mut bw = TableBitWriter::new(&mut bm244_pad);
        bw.put_eg(0, 0);
        bw.finish();
        let mut dec244 = [0u16; 244];
        assert!(read_rans_table_with_prev::<12>(&bm244_pad, &mut 0, &mut dec244, None).is_none());

        let mut seen_kd = [false; 3];
        check_patch::<10, 256>(&mut seen_kd);
        check_patch::<10, 64>(&mut seen_kd);
        check_patch::<11, 256>(&mut seen_kd);
        check_patch::<12, 244>(&mut seen_kd);
        assert!(seen_kd[0] && seen_kd[1], "seen_kd={seen_kd:?}");

        // Edge-case tests for TableBitReader buffering/rewinding and padding-bit validation.
        fn check_reader_edges(out: &[u8], expected: &[u16], prev: Option<&[u16]>) {
            let n = expected.len();
            let mut dec = vec![0u16; n];
            for &extra in &[0usize, 1, 2, 3, 4, 5, 8] {
                let mut padded = out.to_vec();
                padded.resize(out.len() + extra, 0xFF);
                let mut pos = 0usize;
                let res = read_rans_table_with_prev::<10>(&padded, &mut pos, &mut dec, prev)
                    .expect("table with trailing garbage bytes should decode cleanly");
                assert_eq!(pos, out.len());
                assert_eq!(dec, expected);
                assert!(!res.2);
            }
            for &extra in &[0usize, 5] {
                let mut bad_pad = out.to_vec();
                *bad_pad.last_mut().unwrap() |= 0x80;
                bad_pad.resize(out.len() + extra, 0xFF);
                assert!(
                    read_rans_table_with_prev::<10>(&bad_pad, &mut 0, &mut dec, prev).is_none(),
                    "accepted non-zero padding bit with {extra} trailing bytes"
                );
            }
            for end in 1..out.len() {
                assert!(
                    read_rans_table_with_prev::<10>(&out[..end], &mut 0, &mut dec, prev).is_none(),
                    "accepted truncated mode {} table at {end}/{}",
                    out[0],
                    out.len()
                );
            }
        }

        // Mode 7 table guaranteed to have unused non-byte-aligned padding bits (11 payload bits -> 5 pad bits).
        {
            let mut freqs = [0u16; 256];
            freqs[0] = 1;
            freqs[2] = 1;
            freqs[4] = 1;
            freqs[6] = 1021;
            let mut out = Vec::new();
            write_table::<10, false>(&mut out, &freqs);
            assert_eq!(out[0], 7);
            check_reader_edges(&out, &freqs, None);
        }

        // Mode 8 patch table guaranteed to have an unused padding bit (15 payload bits -> 1 pad bit).
        {
            let mut prev = [0u16; 256];
            prev[0] = 3;
            prev[1] = 1;
            prev[2] = 1020;
            let mut counts = [0u32; 256];
            counts[0] = 2000;
            counts[1] = 2000;
            counts[2] = 1_020_000;
            let mut freqs = [0u16; 256];
            let mut out = Vec::new();
            choose_and_write_table::<10, false>(&counts, &mut freqs, Some(&prev), &mut out, true);
            assert_eq!(out[0], 8);
            check_reader_edges(&out, &freqs, Some(&prev));
        }
    }

    #[test]
    fn reciprocal_step_matches_integer_division() {
        fn check<const P: u32>() {
            let m = 1u32 << P;
            for f in 1..m {
                let sym = EncSym::new(f, m - f);
                let limit = f << (32 - P);
                for q in [0, 1, 17, (1 << (32 - P)) - 1] {
                    let x = q * f;
                    for v in [x.saturating_sub(1), x, x + 1, x + f - 1, limit - 1] {
                        if v < limit {
                            assert_eq!(sym.advance::<P>(v), (v / f) * m + v % f + (m - f));
                        }
                    }
                }
            }
        }
        check::<10>();
        check::<11>();
        check::<12>();
    }

    /// Bytes whose top three bits name a class; the class before picks the two classes
    /// that may follow and shifts the low five bits.
    fn class_chain(n: usize, mut seed: u64) -> Vec<u8> {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut class = 0u64;
        (0..n)
            .map(|_| {
                let r = next();
                let value = (r & 31).min((r >> 5) & 31);
                let to = (class * 3 + 1 + ((r >> 10) & 1)) & 7;
                let byte = (to << 5) | ((value + 7 * class) & 31);
                class = to;
                byte as u8
            })
            .collect()
    }

    fn quartered(src: &[u8], shift: u32) -> Vec<u8> {
        let mut counts = vec![[0u32; 256]; 256 >> shift];
        rans4q_class_counts(src, shift, &mut counts);
        let mut enc = vec![0xAA];
        rans4q_class_encode::<10>(
            src,
            shift,
            &counts,
            &mut enc,
            &mut Vec::new(),
            &mut Rans2CtxScratch::new(),
            None,
            None,
        );
        enc
    }

    #[test]
    fn quartered_class_coder_round_trips() {
        let mut luts = Vec::new();
        let constant = vec![0x41u8; 1000];
        let two: Vec<u8> = (0..1001).map(|i| if i % 3 == 0 { 0x20 } else { 0xE5 }).collect();
        for shift in 2..=7u32 {
            let mut sources = vec![constant.clone(), two.clone()];
            for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 1000, 4099, 70_001] {
                sources.push(class_chain(n, 0x9E37_79B9_7F4A_7C15 ^ (n as u64) << 8 ^ u64::from(shift)));
            }
            for src in &sources {
                let enc = quartered(src, shift);
                let mut dst = vec![0u8; src.len()];
                let mut pos = 1;
                assert!(rans4q_class_decode::<10>(&enc, &mut pos, &mut dst, src.len(), shift, &mut luts, None));
                assert_eq!(pos, enc.len(), "shift {shift}, {} symbols", src.len());
                assert!(dst == *src, "shift {shift}, {} symbols", src.len());
            }
        }
    }

    #[test]
    fn quartered_class_coder_beats_order_0_on_a_class_chain() {
        let src = class_chain(200_000, 0x9E37_79B9_7F4A_7C15);
        let mut order0 = Vec::new();
        rans4_encode::<11>(&src, 256, &mut order0, &mut Vec::new());
        let by_class = quartered(&src, 5);
        assert!(
            (by_class.len() as f64) < 0.8 * order0.len() as f64,
            "{} bytes by class, {} at order 0",
            by_class.len(),
            order0.len()
        );
    }

    #[test]
    fn quartered_decoder_checks_each_final_state() {
        // A single-symbol context consumes no renormalization words.
        // A damaged state therefore leaves both the length and output intact.
        let src = [0u8; 64];
        let enc = quartered(&src, 5);
        for lane in 0..4 {
            let mut bad = enc.clone();
            let at = enc.len() - 16 + 4 * lane;
            bad[at] ^= 1;
            let mut pos = 1;
            assert!(!rans4q_class_decode::<10>(
                &bad, &mut pos, &mut [0; 64], src.len(), 5, &mut Vec::new(), None
            ));
        }
    }

    #[test]
    fn quartered_class_decoder_refuses_damaged_streams() {
        let src = class_chain(4099, 0x9E37_79B9_7F4A_7C15);
        let enc = quartered(&src, 5);
        let mut luts = Vec::new();
        let mut dst = vec![0u8; src.len() + 8];
        let mut decode = |data: &[u8], n: usize, shift: u32| {
            let mut pos = 1;
            rans4q_class_decode::<10>(data, &mut pos, &mut dst, n, shift, &mut luts, None) && pos == data.len()
        };
        assert!(decode(&enc, src.len(), 5));
        // Cut anywhere, the stream is refused.
        for len in 1..enc.len() {
            assert!(!decode(&enc[..len], src.len(), 5), "accepted when cut to {len} bytes");
        }
        // A shift outside 2..=7, or more symbols than the buffer holds.
        for shift in [0, 1, 8, 9, 255] {
            assert!(!decode(&enc, src.len(), shift));
        }
        assert!(!decode(&enc, src.len() + 9, 5));
        // Other symbol counts and damaged bytes must not read or write out of bounds; the
        // answer itself is free.
        for n in [0, 1, 3, 4, 4098, 4100, 4107] {
            let _ = decode(&enc, n, 5);
        }
        let mut bad = enc.clone();
        for at in (1..enc.len()).step_by(7) {
            bad[at] ^= 0x5A;
            let _ = decode(&bad, src.len(), 5);
            bad[at] = enc[at];
        }
    }

    #[test]
    fn adaptive_prec_ctx_and_quartered_roundtrip_and_reject_corrupt() {
        let mut hist = TableHistory::new();
        let mut scratch = Rans2CtxScratch::new();
        let mut scratch_u16 = Vec::new();
        let mut dec = Rans2CtxDecoder::<10>::new();
        let mut dec_hist = TableHistory::new();
        let mut dec_synced = [false; 64];

        let decode_ctx_block = |pb: u8,
                                data: &[u8],
                                nctx: usize,
                                syms: &[u8],
                                ctxs: &[u8],
                                dec: &mut Rans2CtxDecoder<10>,
                                dec_hist: &mut TableHistory,
                                dec_synced: &mut [bool; 64]| {
            let mut pos = 0usize;
            let ok = match pb {
                10 => dec.init_with_hist_pb::<10>(
                    data,
                    &mut pos,
                    nctx,
                    Some((&mut dec_hist.lit_ctx_pb, &mut dec_hist.lit_ctx, dec_synced)),
                ),
                11 => dec.init_with_hist_pb::<11>(
                    data,
                    &mut pos,
                    nctx,
                    Some((&mut dec_hist.lit_ctx_pb, &mut dec_hist.lit_ctx, dec_synced)),
                ),
                12 => dec.init_with_hist_pb::<12>(
                    data,
                    &mut pos,
                    nctx,
                    Some((&mut dec_hist.lit_ctx_pb, &mut dec_hist.lit_ctx, dec_synced)),
                ),
                _ => unreachable!(),
            };
            assert!(ok, "pb={pb} nctx={nctx}");
            assert_eq!(pos, data.len());
            assert_eq!(dec.prob_bits, pb);
            let mut sp = dec.sp_off;
            let mut st = dec.st;
            let mut lane = dec.lane;
            let m_mask = (1u32 << pb) - 1;
            let pb_u32 = u32::from(pb);
            let mut out = Vec::with_capacity(syms.len());
            for &c in ctxs {
                let row = (c as usize) << pb_u32;
                let e = dec.luts[row + (st[lane] & m_mask) as usize];
                out.push(e as u8);
                let mut x = (e >> 20) * (st[lane] >> pb_u32) + ((e >> 8) & 0xFFF);
                if x < (1u32 << 16) {
                    x = (x << 16) | u32::from(get_u16(&data[sp..]));
                    sp += 2;
                }
                st[lane] = x;
                lane ^= 1;
            }
            assert_eq!(sp, dec.send_off);
            assert_eq!(out, syms);
        };

        // Sequence of cross-precision blocks: P=10(32) -> P=12(16, with singleton & empty) ->
        // P=11(32, with singleton & empty) -> P=12(16, reuse/patch) -> P=10(32).
        let make_block = |nctx: usize, seed: u64, force_single: bool| -> (Vec<u8>, Vec<u8>) {
            let mut syms = Vec::with_capacity(4096);
            let mut ctxs = Vec::with_capacity(4096);
            let mut x = seed;
            for i in 0..4096usize {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let mut c = (x as usize) % nctx;
                if force_single {
                    if c == 1 {
                        c = 0; // context 1 stays empty (act == 0)
                    } else if c == 2 {
                        // context 2 gets a single symbol value (act == 1 -> promoted at P=12)
                        ctxs.push(2);
                        syms.push(0x42);
                        continue;
                    }
                }
                ctxs.push(c as u8);
                syms.push(((x >> 24) as u8).wrapping_add((i & 15) as u8));
            }
            (syms, ctxs)
        };

        let (s0, c0) = make_block(32, 0x1111_2222_3333_4444, false);
        let mut out0 = Vec::new();
        let mut next_pb = hist.lit_ctx_pb;
        let mut next_rows = hist.lit_ctx;
        encode_ctx::<10, true>(
            &s0, &c0, 32, &mut out0, &mut scratch_u16, &mut scratch,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            Some((&mut next_pb, &mut next_rows)),
        );
        hist.lit_ctx_pb = next_pb;
        hist.lit_ctx = next_rows;
        decode_ctx_block(10, &out0, 32, &s0, &c0, &mut dec, &mut dec_hist, &mut dec_synced);

        let (s1, c1) = make_block(16, 0xAAAA_BBBB_CCCC_DDDD, true);
        let mut out1 = Vec::new();
        next_pb = hist.lit_ctx_pb;
        next_rows = hist.lit_ctx;
        encode_ctx::<12, true>(
            &s1, &c1, 16, &mut out1, &mut scratch_u16, &mut scratch,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            Some((&mut next_pb, &mut next_rows)),
        );
        hist.lit_ctx_pb = next_pb;
        hist.lit_ctx = next_rows;
        assert_eq!(hist.lit_ctx_pb[1], 10); // empty at P=12 keeps old pb=10!
        assert_eq!(hist.lit_ctx_pb[2], 12); // singleton promoted to (4095, 1) -> pb=12!
        decode_ctx_block(12, &out1, 16, &s1, &c1, &mut dec, &mut dec_hist, &mut dec_synced);
        dec_synced.fill(false);

        let (s2, c2) = make_block(32, 0x5555_6666_7777_8888, true);
        let mut out2 = Vec::new();
        next_pb = hist.lit_ctx_pb;
        next_rows = hist.lit_ctx;
        encode_ctx::<11, true>(
            &s2, &c2, 32, &mut out2, &mut scratch_u16, &mut scratch,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            Some((&mut next_pb, &mut next_rows)),
        );
        hist.lit_ctx_pb = next_pb;
        hist.lit_ctx = next_rows;
        decode_ctx_block(11, &out2, 32, &s2, &c2, &mut dec, &mut dec_hist, &mut dec_synced);
        dec_synced.fill(false);

        // Reuse/patch at P=12 after P=11 overwrote some rows (must sync properly).
        let mut out3 = Vec::new();
        next_pb = hist.lit_ctx_pb;
        next_rows = hist.lit_ctx;
        encode_ctx::<12, true>(
            &s1, &c1, 16, &mut out3, &mut scratch_u16, &mut scratch,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            Some((&mut next_pb, &mut next_rows)),
        );
        hist.lit_ctx_pb = next_pb;
        hist.lit_ctx = next_rows;
        decode_ctx_block(12, &out3, 16, &s1, &c1, &mut dec, &mut dec_hist, &mut dec_synced);
        dec_synced.fill(false);

        let mut out4 = Vec::new();
        next_pb = hist.lit_ctx_pb;
        next_rows = hist.lit_ctx;
        encode_ctx::<10, true>(
            &s0, &c0, 32, &mut out4, &mut scratch_u16, &mut scratch,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            Some((&mut next_pb, &mut next_rows)),
        );
        decode_ctx_block(10, &out4, 32, &s0, &c0, &mut dec, &mut dec_hist, &mut dec_synced);

        // Quartered class coder at P=12 (shifts 4..=7, including constant/singleton class).
        let mut qhist = TableHistory::new();
        let mut qluts = Vec::new();
        let mut qdec_hist = TableHistory::new();
        let mut qsynced = [false; 64];
        for shift in 4..=7u32 {
            let nctx = 256usize >> shift;
            let mut src = class_chain(4099, 0xCAFE_BABE_1234_5678 ^ u64::from(shift));
            // Force a constant stream test too on first iteration.
            if shift == 5 {
                src[..512].fill(0x00);
            }
            let mut counts = vec![[0u32; 256]; nctx];
            rans4q_class_counts(&src, shift, &mut counts);
            let mut enc = Vec::new();
            let mut qnpb = qhist.lit_ctx_pb;
            let mut qnrows = qhist.lit_ctx;
            rans4q_class_encode::<12>(
                &src, shift, &counts, &mut enc, &mut scratch_u16, &mut scratch,
                Some((&qhist.lit_ctx_pb, &qhist.lit_ctx)),
                Some((&mut qnpb, &mut qnrows)),
            );
            qhist.lit_ctx_pb = qnpb;
            qhist.lit_ctx = qnrows;
            let mut dst = vec![0u8; src.len()];
            let mut pos = 0usize;
            assert!(rans4q_class_decode::<12>(
                &enc, &mut pos, &mut dst, src.len(), shift, &mut qluts,
                Some((&mut qdec_hist.lit_ctx_pb, &mut qdec_hist.lit_ctx, &mut qsynced)),
            ));
            assert_eq!(pos, enc.len());
            assert_eq!(dst, src);
        }

        // Verify read_ctx_luts rejects Mode 1 singleton at P=12, nctx=17 at P=12, nctx=33 at P=11.
        let mode1_single = [1u8, 0x2Au8];
        let mut dummy_luts = Vec::new();
        assert!(!read_ctx_luts::<12>(&mode1_single, &mut 0, 1, &mut dummy_luts, None));
        assert!(!read_ctx_luts::<12>(&[0u8; 32], &mut 0, 17, &mut dummy_luts, None));
        assert!(!read_ctx_luts::<11>(&[0u8; 64], &mut 0, 33, &mut dummy_luts, None));
    }

    // ---- #205: header-aware fresh tables ----

    /// Exact fresh cost: table bytes plus the entropy of `counts` under `freqs`.
    fn fresh_bits<const P: u32, const CLASS: bool>(counts: &[u32], freqs: &[u16]) -> f64 {
        8.0 * table_bytes::<P, CLASS>(freqs) as f64 + payload_bits::<P>(counts, freqs)
    }

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Random sparse, low-count histogram: the tables whose headers matter most.
    fn sparse_counts(n: usize, seed: &mut u64) -> Vec<u32> {
        let density = 2 + (xorshift(seed) % 6) as usize;
        let scale = 1 + (xorshift(seed) % 40) as u32;
        let mut c = vec![0u32; n];
        for x in c.iter_mut() {
            if (xorshift(seed) as usize).is_multiple_of(density) {
                let r = (xorshift(seed) % 1000) as u32;
                *x = 1 + (r * r / 1000) * scale / 40;
            }
        }
        c[(xorshift(seed) as usize) % n] += 50 * scale;
        c[(xorshift(seed) as usize) % n] += 1;
        c
    }

    #[test]
    fn header_buckets_match_the_coded_widths() {
        let m = 4096u32;
        for k in 0..3 {
            let fam = HdrFamily::Eg(k);
            for f in 1..m as u16 {
                let (lo, hi) = fam.bucket(f, false, m);
                assert!(lo <= u32::from(f) && u32::from(f) <= hi, "k={k} f={f}");
                let w = eg_bits(u32::from(f) - 1, k);
                assert_eq!((eg_bits(lo - 1, k), eg_bits(hi - 1, k)), (w, w));
                assert_eq!(eg_bits(hi, k), w + 2);
                if lo > 1 {
                    assert_eq!(eg_bits(lo - 2, k) + 2, w);
                }
                assert_eq!(fam.bucket(f, true, m), (1, m));
            }
        }
        // The Exp-Golomb cliffs: 2 -> 1, 4 -> 3, 8 -> 7, 16 -> 15 for k = 0, then k = 1 and 2.
        for (f, t) in [(2u16, 1u32), (4, 3), (8, 7), (16, 15), (17, 15)] {
            assert_eq!(HdrFamily::Eg(0).bucket(f, false, m).0 - 1, t);
        }
        assert_eq!(HdrFamily::Eg(1).bucket(3, false, m), (3, 6));
        assert_eq!(HdrFamily::Eg(2).bucket(13, false, m), (13, 28));
        assert_eq!(HdrFamily::Wide.bucket(127, false, m), (1, 127));
        assert_eq!(HdrFamily::Wide.bucket(128, false, m), (128, m));
        assert_eq!(HdrFamily::Nibble.bucket(12, false, m), (1, 12));
        assert_eq!(HdrFamily::Nibble.bucket(13, false, m), (13, m));
    }

    #[test]
    fn fresh_stats_follow_every_frequency_change() {
        fn check<const P: u32, const CLASS: bool>(n: usize, seed: &mut u64) {
            for _ in 0..24 {
                let counts = sparse_counts(n, seed);
                let mut f = vec![0u16; n];
                if normalize_freqs::<P>(&counts, &mut f).0 < 2 {
                    continue;
                }
                let (shape, mut stats) = fresh_shape_stats::<CLASS>(&f);
                let act: Vec<usize> = (0..n).filter(|&s| f[s] != 0).collect();
                for _ in 0..48 {
                    let a = act[xorshift(seed) as usize % act.len()];
                    let b = act[xorshift(seed) as usize % act.len()];
                    if a == b || f[a] <= 1 {
                        continue;
                    }
                    let d = 1 + (xorshift(seed) % u64::from(f[a] - 1)) as u16;
                    stats.set::<CLASS>(shape.last, a, f[a], f[a] - d);
                    stats.set::<CLASS>(shape.last, b, f[b], f[b] + d);
                    f[a] -= d;
                    f[b] += d;
                    assert_eq!(stats, fresh_shape_stats::<CLASS>(&f).1);
                    let mut out = Vec::new();
                    write_table::<P, CLASS>(&mut out, &f);
                    assert_eq!(out.len(), fresh_table_best::<P, CLASS>(&shape, &stats).0);
                    let mut dec = vec![0u16; n];
                    let mut pos = 0;
                    assert!(read_rans_table::<P>(&out, &mut pos, &mut dec).is_some());
                    assert_eq!((pos, &dec), (out.len(), &f));
                }
            }
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15;
        check::<10, true>(256, &mut seed);
        check::<10, false>(64, &mut seed);
        check::<11, true>(256, &mut seed);
        check::<12, false>(244, &mut seed);
        check::<10, false>(48, &mut seed);
    }

    /// Lowest exact fresh cost over every 3-symbol table with full support (P = 10).
    fn exhaustive3(counts: &[u32; 3]) -> f64 {
        let m = 1024u32;
        let mut best = f64::INFINITY;
        for f1 in 1..=m - 2 {
            for f2 in 1..=m - 1 - f1 {
                let f = [f1 as u16, f2 as u16, (m - f1 - f2) as u16];
                best = best.min(fresh_bits::<10, false>(counts, &f));
            }
        }
        best
    }

    #[test]
    fn refined_tables_reach_the_exhaustive_optimum_on_three_symbols() {
        let refine = |counts: &[u32; 3]| {
            let mut f0 = [0u16; 3];
            normalize_freqs::<10>(counts, &mut f0);
            let j0 = fresh_bits::<10, false>(counts, &f0);
            let mut out = [0u16; 256];
            let jr = refine_fresh_freqs::<10, false>(counts, &f0, &mut out);
            if let Some(j) = jr {
                assert!((fresh_bits::<10, false>(counts, &out[..3]) - j).abs() < 1e-9);
                assert!(j < j0);
            }
            (f0, j0, jr.map(|j| (j, [out[0], out[1], out[2]])))
        };
        // Header cliffs the KL table sits just above (one or more Exp-Golomb buckets).
        for (counts, f0_want, f_want) in [
            ([3u32, 3, 400], [8u16, 8, 1008], [6u16, 6, 1012]),
            ([7, 7, 1000], [7, 7, 1010], [6, 6, 1012]),
            ([9, 9, 1000], [9, 9, 1006], [6, 6, 1012]),
        ] {
            let (f0, j0, jr) = refine(&counts);
            assert_eq!(f0, f0_want);
            let (j, f) = jr.expect("a cliff to trim");
            assert_eq!(f, f_want);
            assert!(j < j0 - 5.0);
            assert!((j - exhaustive3(&counts)).abs() < 1e-9, "{counts:?}");
        }
        // Already optimal: nothing to change.
        for counts in [[4u32, 4, 1000], [15, 15, 1000], [120, 120, 1000], [5, 9, 300]] {
            let (_, j0, jr) = refine(&counts);
            assert!(jr.is_none());
            assert!((j0 - exhaustive3(&counts)).abs() < 1e-9, "{counts:?}");
        }
        // Random histograms: never worse than the KL table, never better than the optimum.
        let mut seed = 0x2545_F491_4F6C_DD1D;
        let mut optimal = 0;
        for _ in 0..10 {
            let scale = 1 + (xorshift(&mut seed) % 400) as u32;
            let counts = [
                1 + (xorshift(&mut seed) % 12) as u32,
                1 + (xorshift(&mut seed) % 40) as u32,
                scale * 3,
            ];
            let (_, j0, jr) = refine(&counts);
            let j = jr.map_or(j0, |x| x.0);
            let best = exhaustive3(&counts);
            assert!(best <= j + 1e-9 && j <= j0 + 1e-9, "{counts:?}");
            optimal += usize::from(j - best < 1e-6);
        }
        assert!(optimal >= 7, "optimal on {optimal}/10");
    }

    #[test]
    fn trims_that_only_pay_together_are_batched() {
        // Rare symbols at f = 1 keep Exp-Golomb(0) the best code (1 bit each); the symbols at f = 2
        // cost 3 bits there, and dropping one to f = 1 saves 2 bits but loses about 3.4 bits of
        // entropy net, so it pays only when the bits saved complete a byte. Depending on the
        // padding left, that takes two trims or more, and no single move helps.
        let mut batched = 0;
        for n_one in 1..=8usize {
            for k_small in 1..=6usize {
                let n = n_one + k_small + 1;
                let mut counts = vec![1u32; n];
                counts[n_one..n - 1].fill(9);
                counts[n - 1] = 4000 - (n_one + 9 * k_small) as u32;
                let mut f0 = vec![0u16; n];
                normalize_freqs::<10>(&counts, &mut f0);
                assert!(f0[..n_one].iter().all(|&f| f == 1) && f0[n_one..n - 1].iter().all(|&f| f == 2));
                let j0 = fresh_bits::<10, false>(&counts, &f0);
                let mut single = f64::INFINITY;
                for d in (0..n).filter(|&d| f0[d] > 1) {
                    for r in (0..n).filter(|&r| r != d) {
                        let mut f = f0.clone();
                        f[d] -= 1;
                        f[r] += 1;
                        single = single.min(fresh_bits::<10, false>(&counts, &f));
                    }
                }
                let mut out = [0u16; 256];
                if let Some(j) = refine_fresh_freqs::<10, false>(&counts, &f0, &mut out) {
                    assert!(j < j0);
                    if single >= j0 {
                        let trimmed = out[..n - 1].iter().zip(&f0).filter(|(a, b)| a < b).count();
                        assert!(trimmed >= 2, "n1={n_one} k={k_small}: {:?}", &out[..n]);
                        batched += 1;
                    }
                }
            }
        }
        assert!(batched >= 3, "batched {batched}");
    }

    #[test]
    fn refined_fresh_tables_never_cost_more_and_stay_valid() {
        fn check<const P: u32, const CLASS: bool>(n: usize, seed: &mut u64, changed: &mut usize) {
            let m = 1u32 << P;
            for round in 0..40 {
                let counts = sparse_counts(n, seed);
                let mut f0 = vec![0u16; n];
                if normalize_freqs::<P>(&counts, &mut f0).0 < 2 {
                    continue;
                }
                let j0 = fresh_bits::<P, CLASS>(&counts, &f0);
                // Half the tables have a related previous table, so reuse and patches compete.
                let prev = (round % 2 == 1).then(|| {
                    let mut c = counts.clone();
                    for x in c.iter_mut().step_by(3) {
                        *x += 1;
                    }
                    let mut p = vec![0u16; n];
                    normalize_freqs::<P>(&c, &mut p);
                    p
                });
                let mut f = vec![0u16; n];
                let mut out = Vec::new();
                choose_and_write_table::<P, CLASS>(&counts, &mut f, prev.as_deref(), &mut out, true);
                let mut again = Vec::new();
                let mut f2 = vec![0u16; n];
                choose_and_write_table::<P, CLASS>(&counts, &mut f2, prev.as_deref(), &mut again, true);
                assert_eq!((&again, &f2), (&out, &f));
                let j = 8.0 * out.len() as f64 + payload_bits::<P>(&counts, &f);
                assert!(j <= j0 + 1e-6, "{j} > {j0}");
                assert_eq!(f.iter().map(|&x| u32::from(x)).sum::<u32>(), m);
                assert!(counts.iter().zip(&f).all(|(&c, &x)| c == 0 || x != 0));
                if !matches!(out[0], 5 | 6 | 8) {
                    assert!(f.iter().zip(&f0).all(|(&a, &b)| (a == 0) == (b == 0)));
                    *changed += usize::from(f != f0);
                }
                let mut dec = vec![0u16; n];
                let mut pos = 0;
                assert!(read_rans_table_with_prev::<P>(&out, &mut pos, &mut dec, prev.as_deref()).is_some());
                assert_eq!((pos, &dec), (out.len(), &f));
                for end in 0..out.len() {
                    assert!(
                        read_rans_table_with_prev::<P>(&out[..end], &mut 0, &mut dec, prev.as_deref())
                            .is_none()
                    );
                }
            }
        }
        let mut seed = 0xD1B5_4A32_D192_ED03;
        let mut changed = 0;
        check::<10, true>(256, &mut seed, &mut changed);
        check::<10, false>(64, &mut seed, &mut changed);
        check::<10, false>(48, &mut seed, &mut changed);
        check::<11, true>(256, &mut seed, &mut changed);
        check::<12, false>(244, &mut seed, &mut changed);
        check::<12, true>(256, &mut seed, &mut changed);
        assert!(changed >= 20, "refined {changed} tables");
    }

    #[test]
    fn empty_and_single_symbol_tables_are_left_alone() {
        fn check<const P: u32>() {
            let m = 1u16 << P;
            let mut f = [0u16; 64];
            let mut out = Vec::new();
            assert_eq!(choose_and_write_table::<P, false>(&[0; 64], &mut f, None, &mut out, true), (0, 0));
            assert_eq!(out, [0]);
            let mut c = [0u32; 64];
            c[9] = 77;
            out.clear();
            assert_eq!(choose_and_write_table::<P, false>(&c, &mut f, None, &mut out, true), (1, 9));
            assert_eq!(out, [1, 9]);
            // No single-symbol mode: the zero-count partner keeps f = 1.
            for prev in [None, Some([1u16; 64])] {
                let mut p = prev;
                if let Some(p) = p.as_mut() {
                    p[0] = m - 63;
                }
                out.clear();
                let r = choose_and_write_table::<P, true>(&c, &mut f, p.as_ref().map(|x| &x[..]), &mut out, false);
                assert_eq!(r.0, 2);
                let mut dec = [0u16; 64];
                let mut pos = 0;
                read_rans_table_with_prev::<P>(&out, &mut pos, &mut dec, p.as_ref().map(|x| &x[..])).unwrap();
                assert_eq!((pos, dec), (out.len(), f));
                if !matches!(out[0], 5 | 6 | 8) {
                    assert_eq!((f[9], f[8]), (m - 1, 1));
                }
            }
        }
        check::<10>();
        check::<11>();
        check::<12>();
    }

    #[test]
    fn refined_tables_round_trip_through_the_coders() {
        fn check<const P: u32>(nsym: usize, seed: &mut u64, changed: &mut usize) {
            for _ in 0..16 {
                let counts = sparse_counts(nsym, seed);
                let mut src: Vec<u8> = Vec::new();
                for (s, &c) in counts.iter().enumerate() {
                    src.extend(std::iter::repeat_n(s as u8, c as usize));
                }
                for i in (1..src.len()).rev() {
                    src.swap(i, xorshift(seed) as usize % (i + 1));
                }
                let mut enc = Vec::new();
                let (mut valid, mut next) = (false, [0u16; 256]);
                rans4_encode_with_hist::<P>(&src, nsym, &mut enc, &mut Vec::new(), None, Some((&mut valid, &mut next[..nsym])));
                let mut f0 = vec![0u16; nsym];
                if normalize_freqs::<P>(&counts, &mut f0).0 >= 2 {
                    assert!(valid);
                    if next[..nsym] != f0[..] {
                        *changed += 1;
                        assert!(fresh_bits::<P, false>(&counts, &next[..nsym]) < fresh_bits::<P, false>(&counts, &f0));
                    }
                }
                let mut dst = vec![0u8; src.len()];
                let mut pos = 0;
                assert!(rans4_decode::<P>(&enc, &mut pos, &mut dst, src.len(), nsym, &mut RansDecTable::<P>::new()));
                assert_eq!((pos, &dst), (enc.len(), &src));
            }
        }
        let mut seed = 0x8CB9_2BA7_2F3D_8DD7;
        let mut changed = 0;
        check::<10>(64, &mut seed, &mut changed);
        check::<10>(48, &mut seed, &mut changed);
        check::<11>(256, &mut seed, &mut changed);
        check::<12>(244, &mut seed, &mut changed);
        check::<12>(256, &mut seed, &mut changed);
        assert!(changed >= 10, "refined {changed} tables");
    }
}
