//! High-performance inverse Burrows-Wheeler Transform (`libsais_unbwt`, `libsais_unbwt_par`,
//! `libsais_unbwt_aux`).
//!
//! Uses a 2-byte (`65536`-entry) merged `biPSI` table with a 17-bit `fastbits` lookup table
//! and 24-way / 128-way interleaved chain chasing (`UNBWT_MARK`) with explicit software
//! prefetching to hide L3/DRAM latency even when only a single primary index is available.
//!
//! The multi-threaded variant (`libsais_unbwt_par`) runs the setup on per-thread blocks of the
//! BWT and lets `std::thread::scope` workers draw chains and output chunks from shared atomic
//! counters, following the OpenMP scheme of `libsais` with zero external dependencies.

use crate::sysmon::Span;
use crate::{Context, Error};
use std::sync::atomic::{AtomicUsize, Ordering};

mod rows;

const ALPHABET_SIZE: usize = 256;
const UNBWT_FASTBITS: usize = 17;
const UNBWT_CHAINS: usize = 24;
const UNBWT_CHAINS_LARGE: usize = 128;
const UNBWT_CHAINS_LARGE_MIN_SIZE: usize = 8 * 1024 * 1024;
const UNBWT_CHAIN_MARKS: usize = 4096;
const UNBWT_CHAIN_MIN_SIZE: usize = 65_536;
/// Below this size a single thread runs the setup and the decode.
const UNBWT_CHAIN_THREADS_MIN_SIZE: usize = 262_144;
const UNBWT_CHUNK_SIZE: usize = 16_320;
const UNBWT_MARK: u32 = 1u32 << 31;
/// Per-thread setup table: `count1[256]`, `bucket1[256]`, `bucket2[65536]`.
const PAR_TABLE: usize = 2 * ALPHABET_SIZE + ALPHABET_SIZE * ALPHABET_SIZE;

/// Raw pointer handed to scoped workers that access provably disjoint elements.
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);

// SAFETY: every use site documents why concurrent accesses through the pointer are disjoint.
unsafe impl<T> Send for SyncPtr<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Returns the pointer (a method, so closures capture the `Send` wrapper, not the field).
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

/// Worker count for an `n`-byte inverse BWT under a `threads` budget (`libsais_unbwt_chains_threads`).
fn unbwt_threads(n: usize, threads: usize) -> usize {
    if n < UNBWT_CHAIN_THREADS_MIN_SIZE {
        return 1;
    }
    let t = if n / 524_288 > 8 {
        n / 524_288
    } else if n / 131_072 > 8 {
        8
    } else if n / 131_072 > 4 {
        n / 131_072
    } else {
        4
    };
    t.min(threads).clamp(1, 64)
}

/// `[start, end)` of block `t` when `n` positions are split into `threads` 16-aligned blocks.
#[inline]
fn block_range(n: usize, threads: usize, t: usize) -> (usize, usize) {
    let stride = (n / threads) & !15;
    let start = t * stride;
    (start, if t + 1 == threads { n } else { start + stride })
}

#[inline(always)]
fn prefetch_read<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_prefetch` is a non-faulting hint instruction on x86_64.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = ptr;
}

/// Computes the 256-entry byte histogram using 4 independent lanes to avoid store-to-load stalls.
#[inline(never)]
fn compute_histogram(src: &[u8], counts: &mut [u32; ALPHABET_SIZE]) {
    if src.len() < 1024 {
        // Short ranges (most bigram rows): clearing 4 KiB of lanes would cost more than the count.
        for &b in src {
            counts[b as usize] = counts[b as usize].wrapping_add(1);
        }
        return;
    }
    let mut lanes = [[0u32; ALPHABET_SIZE]; 4];
    let (blocks, rem) = src.as_chunks::<64>();
    for block in blocks {
        count_block64(block, &mut lanes);
    }
    for &b in rem {
        lanes[0][b as usize] += 1;
    }
    for i in 0..ALPHABET_SIZE {
        counts[i] = counts[i].wrapping_add(lanes[0][i] + lanes[1][i] + lanes[2][i] + lanes[3][i]);
    }
}

/// Counts a 64-byte block into 4 histogram lanes, with the `libsais` uniform-block fast path:
/// BWT output is full of runs, and a run of 64 equal bytes is one addition.
#[inline(always)]
fn count_block64(block: &[u8; 64], lanes: &mut [[u32; ALPHABET_SIZE]; 4]) {
    let (words, _) = block.as_chunks::<8>();
    let w0 = u64::from_ne_bytes(words[0]);
    let x = u64::from(block[0]).wrapping_mul(0x0101_0101_0101_0101);
    if w0 == x && words.iter().fold(0u64, |acc, w| acc | (u64::from_ne_bytes(*w) ^ x)) == 0 {
        lanes[0][block[0] as usize] += 64;
        return;
    }
    let (quads, _) = block.as_chunks::<4>();
    for ch in quads {
        lanes[0][ch[0] as usize] += 1;
        lanes[1][ch[1] as usize] += 1;
        lanes[2][ch[2] as usize] += 1;
        lanes[3][ch[3] as usize] += 1;
    }
}

/// Transposes the `256 x 256` bigram table in-place (`bucket2[c << 8 | d]` <-> `bucket2[d << 8 | c]`)
/// over the 16-aligned symbol range `sym_start..sym_end`, in 16 x 16 tiles: a naive column walk
/// strides 1 KiB, so every access lands in the same few L1 sets and the transpose alone cost a
/// third of a 64 KiB inverse BWT.
///
/// Tiles that hold only zeros (most of the table: a block uses a few thousand of the 64K bigrams)
/// are found with one vectorised OR pass and skipped: a pair of zero tiles is its own transpose.
fn transpose_bucket2(bucket2: &mut [u32], sym_start: usize, sym_end: usize) {
    const TILE: usize = 16;
    debug_assert!(sym_start.is_multiple_of(TILE) && sym_end.is_multiple_of(TILE) && sym_end <= ALPHABET_SIZE);
    let b: &mut [u32; ALPHABET_SIZE * ALPHABET_SIZE] =
        (&mut bucket2[..ALPHABET_SIZE * ALPHABET_SIZE]).try_into().expect("64K-entry bigram table");
    // `& 0xffff` keeps every index provably in bounds (it never changes a valid one).
    let at = |r: usize, c: usize| ((r << 8) | c) & 0xffff;

    // `busy[tr] >> tc & 1`: tile (tile row `tr`, tile column `tc`) holds a non-zero count.
    let mut busy = [0u16; ALPHABET_SIZE / TILE];
    for x in (sym_start..sym_end).step_by(TILE) {
        let mut row_bits = 0u16;
        for y in (sym_start..sym_end).step_by(TILE) {
            let mut acc = 0u32;
            for i in 0..TILE {
                let (seg, _) = b[at(x + i, y)..].as_chunks::<TILE>();
                acc |= seg[0].iter().fold(0, |a, &v| a | v);
            }
            row_bits |= u16::from(acc != 0) << (y / TILE);
        }
        busy[x / TILE] = row_bits;
    }
    let busy_at = |r: usize, c: usize| (busy[r / TILE] >> (c / TILE)) & 1 != 0;

    for x in (sym_start..sym_end).step_by(TILE) {
        if busy_at(x, x) {
            for i in 0..TILE {
                for j in (i + 1)..TILE {
                    b.swap(at(x + i, x + j), at(x + j, x + i));
                }
            }
        }
        for y in (x + TILE..sym_end).step_by(TILE) {
            if !busy_at(x, y) && !busy_at(y, x) {
                continue;
            }
            for i in 0..TILE {
                for j in 0..TILE {
                    b.swap(at(x + i, y + j), at(y + j, x + i));
                }
            }
        }
    }
}

#[inline(always)]
fn mark_row(mark: usize, marks_shift: u32, end: usize) -> usize {
    let hash = ((mark.wrapping_sub(end >> marks_shift)) as u32).wrapping_mul(0x9E37_79B9);
    let mask = (1usize << marks_shift) - 1;
    let offset = end.wrapping_add(((u64::from(hash) << marks_shift) >> 32) as usize) & mask;
    (mark << marks_shift) + offset
}

#[derive(Clone, Copy, Default)]
struct Chain {
    row: u32,
    next: u32,
    lf: u32,
    lf_next: u32,
    chunk: u32,
    offset: u32,
    length: u32,
    successor: u32,
    position: u32,
    gap: u8,
}

#[derive(Clone, Copy)]
struct Slot {
    p: usize,
    chain: usize,
    chunk: usize,
    out_ptr: *mut u8,
    end_ptr: *mut u8,
    length: usize,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            p: 0,
            chain: 0,
            chunk: 0,
            out_ptr: std::ptr::null_mut(),
            end_ptr: std::ptr::null_mut(),
            length: 0,
        }
    }
}

/// Makes `buf` at least `len` bytes long for chain-decode output chunks, which are always written
/// before they are read. A short buffer is replaced by a fresh zeroed allocation rather than grown
/// in place, so large pools come straight from the OS and only the chunks the decode actually
/// draws are ever faulted in (lower peak RSS).
fn grow_chunk_pool(buf: &mut Vec<u8>, len: usize) {
    if buf.len() < len {
        *buf = vec![0u8; len];
    }
}

#[inline(always)]
fn chunk_slice<'a>(u: &'a [u8], slack: &'a [u8], u_chunks: usize, chunk: usize) -> &'a [u8] {
    if chunk < u_chunks {
        let off = chunk * UNBWT_CHUNK_SIZE;
        &u[off..off + UNBWT_CHUNK_SIZE]
    } else {
        let off = (chunk - u_chunks) * UNBWT_CHUNK_SIZE;
        &slack[off..off + UNBWT_CHUNK_SIZE]
    }
}

/// Bigram lanes of the zero-skip prefix sum (`LIBSAIS_UNBWT_BIGRAM_LANES`).
const BIGRAM_LANES: usize = 16;

/// Turns the bigram counts of rows `sym_start..sym_end` into exclusive starts (rank 1-based, `+1`
/// once the `lastc` row begins) and fills `fastbits[v]` with the first bigram covering rank
/// `v << shift`. Groups of 16 empty bigrams (most of the 64K table) are skipped wholesale.
/// Returns the first unfilled `fastbits` slot.
fn prefix_bigrams_and_fastbits(
    bucket2: &mut [u32],
    fastbits: &mut [u16],
    lastc: usize,
    shift: u32,
    sym_start: usize,
    sym_end: usize,
) -> usize {
    let mut sum = 1usize;
    let mut v = 0usize;
    for c in sym_start..sym_end {
        if c == lastc {
            sum += 1;
        }
        for g in (0..ALPHABET_SIZE).step_by(BIGRAM_LANES) {
            let w0 = (c << 8) + g;
            let group = &mut bucket2[w0..w0 + BIGRAM_LANES];
            if group.iter().fold(0u32, |acc, &x| acc | x) == 0 {
                group.fill(sum as u32);
                continue;
            }
            for (k, x) in group.iter_mut().enumerate() {
                let count = *x as usize;
                *x = sum as u32;
                if count != 0 {
                    sum += count;
                    let v_end = (sum - 1) >> shift;
                    while v <= v_end {
                        fastbits[v] = (w0 + k) as u16;
                        v += 1;
                    }
                }
            }
        }
    }
    v
}

/// Lanes of the uniform-run fast path (`LIBSAIS_UNBWT_RUN_LANES`).
const RUN_LANES: usize = 16;

/// `true` if the 16 bytes at `ptr` are all equal.
///
/// # Safety
/// `ptr[0..16]` must be readable.
#[inline(always)]
unsafe fn uniform16(ptr: *const u8) -> bool {
    // SAFETY: the caller guarantees 16 readable bytes; unaligned reads.
    let (a, b) = unsafe {
        (
            (ptr as *const u64).read_unaligned(),
            (ptr.add(8) as *const u64).read_unaligned(),
        )
    };
    let x = (a & 0xff).wrapping_mul(0x0101_0101_0101_0101);
    (a ^ x) | (b ^ x) == 0
}

/// Landmark bookkeeping for [`build_bipsi_and_marks`] (`row == usize::MAX` disables marks).
struct Marks {
    slots: *mut u32,
    shift: u32,
    end: usize,
    mark: usize,
    row: usize,
}

impl Marks {
    /// Landmarks from the first landmark row `>= row0` on (disabled when `marks` is `None`).
    fn new(marks: Option<(SyncPtr<u32>, u32, usize)>, row0: usize) -> Self {
        match marks {
            Some((slots, shift, end)) => {
                let mut mark = row0 >> shift;
                let mut row = mark_row(mark, shift, end);
                if row < row0 {
                    mark += 1;
                    row = mark_row(mark, shift, end);
                }
                Self {
                    slots: slots.get(),
                    shift,
                    end,
                    mark,
                    row,
                }
            }
            None => Self {
                slots: std::ptr::null_mut(),
                shift: 0,
                end: 0,
                mark: 0,
                row: usize::MAX,
            },
        }
    }

    #[inline(always)]
    fn advance(&mut self) {
        self.mark += 1;
        self.row = mark_row(self.mark, self.shift, self.end);
    }

    /// Records `LF(row) = pos` if `row` is the next landmark row.
    ///
    /// # Safety
    /// `slots[mark]` must be writable whenever `row` is the next landmark row.
    #[inline(always)]
    unsafe fn hit(&mut self, row: usize, pos: usize) {
        if row == self.row {
            // SAFETY: caller contract.
            unsafe { *self.slots.add(self.mark) = pos as u32 };
            self.advance();
        }
    }
}

/// Builds the 2-step `biPSI` entries of the BWT symbols `T[block.0 .. block.1]` and records
/// `marks[m] = LF(mark_row(m))` for the landmark rows they cover, with the `libsais` 2.12
/// uniform-run fast path: when 16 equal BWT symbols map onto 16 equal symbols, their 16 rows are
/// stored as one ascending run. Rows below the sentinel row `index` hold `T[row]`, rows above it
/// `T[row - 1]`.
///
/// With `SYMBOL_ROWS` (`n <= UNBWT_SYMBOL_ROWS_MAX_SIZE`) every entry stores `(row << 8) | c`, the
/// next row plus its BWT symbol `c`, so the decoder needs no `bucket2` / `fastbits` search for the
/// second byte of each step (`libsais_unbwt_calculate_biPSI_marks_symbol_rows`).
///
/// `bucket1_start` and `bucket2` hold the first LF row of every symbol and the first `biPSI` slot
/// of every bigram *for this block*: the global starts plus the counts of all earlier blocks.
///
/// # Safety
/// `p` must point to `T.len() + 1` writable entries and the bucket starts must be the counting-sort
/// starts described above, so every scattered write stays inside `p[0..=n]` and is disjoint from
/// the writes of all other blocks; `marks`, if any, must point to `(n >> shift) + 2` entries.
#[inline(never)]
unsafe fn build_bipsi_and_marks<const SYMBOL_ROWS: bool>(
    t: &[u8],
    p: SyncPtr<u32>,
    bucket1_start: &[u32; ALPHABET_SIZE],
    bucket2: &mut [u32],
    index: usize,
    block: (usize, usize),
    marks: Option<(SyncPtr<u32>, u32, usize)>,
) {
    let n = t.len();
    let (bs, be) = block;
    assert!(bucket2.len() >= ALPHABET_SIZE * ALPHABET_SIZE && index >= 1 && index <= n && bs <= be && be <= n);
    let mut bucket1 = *bucket1_start;
    let tptr = t.as_ptr();
    let pptr = p.get();
    let b2ptr = bucket2.as_mut_ptr();
    let mut mk = Marks::new(marks, bs + usize::from(bs >= index));

    // One LF step for BWT symbol `T[sym]` sitting in matrix row `row`.
    // SAFETY (callers): `sym < n`, `row <= n`; `bucket1[c]` stays within `1..=n` and every
    // `bucket2[w]` within `0..=n` (counting-sort invariants), so all `P`/`T` accesses are in bounds.
    macro_rules! step {
        ($sym:expr, $row:expr, $marks:expr) => {{
            let sym: usize = $sym;
            let row: usize = $row;
            let c = *tptr.add(sym) as usize;
            let pos = bucket1[c] as usize;
            bucket1[c] = (pos + 1) as u32;
            if $marks {
                mk.hit(row, pos);
            }
            if pos != index {
                let w = ((*tptr.add(pos - usize::from(pos > index)) as usize) << 8) | c;
                let dst = *b2ptr.add(w) as usize;
                *b2ptr.add(w) = (dst + 1) as u32;
                *pptr.add(dst) = if SYMBOL_ROWS { ((row << 8) | c) as u32 } else { row as u32 };
            }
        }};
    }

    // Uniform-run fast path for rows `row .. row + 16` holding BWT symbols `T[sym .. sym + 16]`.
    // SAFETY (callers): `sym + 16 <= be`; the LF targets `pos .. pos + 16` exist (16 more `c`).
    macro_rules! try_run {
        ($sym:expr, $row:expr) => {{
            let sym: usize = $sym;
            let row: usize = $row;
            let mut taken = false;
            if uniform16(tptr.add(sym)) {
                let c = *tptr.add(sym) as usize;
                let pos = bucket1[c] as usize;
                if pos + RUN_LANES - 1 < index || pos > index {
                    let src = pos - usize::from(pos > index);
                    if uniform16(tptr.add(src)) {
                        let w = ((*tptr.add(src) as usize) << 8) | c;
                        let d = *b2ptr.add(w) as usize;
                        while mk.row < row + RUN_LANES {
                            *mk.slots.add(mk.mark) = (pos + (mk.row - row)) as u32;
                            mk.advance();
                        }
                        bucket1[c] = (pos + RUN_LANES) as u32;
                        *b2ptr.add(w) = (d + RUN_LANES) as u32;
                        for k in 0..RUN_LANES {
                            *pptr.add(d + k) =
                                if SYMBOL_ROWS { (((row + k) << 8) | c) as u32 } else { (row + k) as u32 };
                        }
                        taken = true;
                    }
                }
            }
            taken
        }};
    }

    // SAFETY: see the macro contracts; loop bounds keep `sym + 16 <= be` for runs and `sym < be`.
    unsafe {
        // Part 1: rows `bs .. min(index, be)` hold BWT symbols `T[row]`.
        let j = index.min(be);
        let mut i = bs;
        while i + RUN_LANES <= j {
            if try_run!(i, i) {
                i += RUN_LANES;
                continue;
            }
            let e = i + RUN_LANES;
            if e <= mk.row {
                while i < e {
                    step!(i, i, false);
                    i += 1;
                }
            } else {
                while i < e {
                    step!(i, i, true);
                    i += 1;
                }
            }
        }
        while i < j {
            step!(i, i, true);
            i += 1;
        }

        // The sentinel row `index` carries no symbol.
        if mk.row == index {
            mk.advance();
        }

        // Part 2: rows `max(index, bs) + 1 ..= be` hold BWT symbols `T[row - 1]`.
        let mut r = index.max(bs) + 1;
        while r + RUN_LANES <= be + 1 {
            if try_run!(r - 1, r) {
                r += RUN_LANES;
                continue;
            }
            let e = r + RUN_LANES;
            if e <= mk.row {
                while r < e {
                    step!(r - 1, r, false);
                    r += 1;
                }
            } else {
                while r < e {
                    step!(r - 1, r, true);
                    r += 1;
                }
            }
        }
        while r <= be {
            step!(r - 1, r, true);
            r += 1;
        }
    }
}

/// Resolves the 2-byte bigram `(c0, c1)` for `biPSI` row `p` using `fastbits` + `bucket2`.
/// Returns big-endian packed `u16` ready for `to_be_bytes()`.
#[inline(always)]
unsafe fn resolve_bigram(
    p: usize,
    bucket2: *const u32,
    fastbits: *const u16,
    shift: u32,
) -> u16 {
    // SAFETY: Caller guarantees `p <= n` and `fastbits` covers `0..=(n >> shift)` and `bucket2` has 65536 entries.
    unsafe {
        let mut c = *fastbits.add(p >> shift) as usize;
        // `bucket2[w]` holds the END of bigram `w` after `build_bipsi_and_marks` finishes! The first
        // probe usually hits; the scan only runs when the `fastbits` cell spans several bigrams.
        if (*bucket2.add(c) as usize) <= p {
            c += 1;
            while (*bucket2.add(c) as usize) <= p {
                c += 1;
            }
        }
        c as u16
    }
}

/// Decode state shared by all workers. Chains and output chunks are drawn from the atomic
/// counters, so every chain record, chunk and `links[chunk]` entry has exactly one writer.
struct DecodeCtx<'a> {
    p: SyncPtr<u32>,
    bucket2: SyncPtr<u32>,
    fastbits: SyncPtr<u16>,
    shift: u32,
    chains: SyncPtr<Chain>,
    chains_count: usize,
    chains_taken: &'a AtomicUsize,
    u: SyncPtr<u8>,
    slack: SyncPtr<u8>,
    u_chunks: usize,
    links: SyncPtr<u32>,
    chunks_count: usize,
    chunks_taken: &'a AtomicUsize,
}

impl DecodeCtx<'_> {
    /// Draws the next undecoded chain.
    #[inline(always)]
    fn take_chain(&self) -> Option<usize> {
        let c = self.chains_taken.fetch_add(1, Ordering::Relaxed);
        (c < self.chains_count).then_some(c)
    }

    /// Draws a fresh output chunk into `slot` (`false` once the pool is exhausted).
    #[inline(always)]
    fn take_chunk(&self, slot: &mut Slot) -> bool {
        let ch = self.chunks_taken.fetch_add(1, Ordering::Relaxed);
        if ch >= self.chunks_count {
            return false;
        }
        let base = if ch < self.u_chunks {
            self.u.get().wrapping_add(ch * UNBWT_CHUNK_SIZE)
        } else {
            self.slack.get().wrapping_add((ch - self.u_chunks) * UNBWT_CHUNK_SIZE)
        };
        slot.chunk = ch;
        slot.out_ptr = base;
        slot.end_ptr = base.wrapping_add(UNBWT_CHUNK_SIZE);
        true
    }

    /// Starts chain `ch_idx` in `slot`: records where its output begins and writes its first bigram.
    ///
    /// # Safety
    /// `ch_idx` was drawn by this worker and `slot` owns a chunk with at least 2 bytes left.
    #[inline(always)]
    unsafe fn start_chain(&self, slot: &mut Slot, ch_idx: usize) {
        slot.chain = ch_idx;
        // SAFETY: caller contract; `row <= n` and the bigram tables are complete.
        unsafe {
            let ch = &mut *self.chains.get().add(ch_idx);
            ch.chunk = slot.chunk as u32;
            ch.offset = (UNBWT_CHUNK_SIZE - slot.end_ptr.offset_from(slot.out_ptr) as usize) as u32;
            slot.length = 0;
            let bi = resolve_bigram(ch.row as usize, self.bucket2.get(), self.fastbits.get(), self.shift);
            (slot.out_ptr as *mut u16).write_unaligned(bi.swap_bytes());
            slot.out_ptr = slot.out_ptr.add(2);
            slot.p = ch.next as usize;
        }
        prefetch_read(self.p.get().wrapping_add(slot.p));
    }

    /// Closes the chain decoded by `slot` (its output ends at `slot.out_ptr`) with landmark `q`.
    ///
    /// # Safety
    /// `slot.chain` was drawn by this worker.
    #[inline(always)]
    unsafe fn finish_chain(&self, slot: &Slot, q: u32) {
        // SAFETY: caller contract; `out_ptr` lies inside the current chunk.
        unsafe {
            let ch = &mut *self.chains.get().add(slot.chain);
            let used = UNBWT_CHUNK_SIZE - slot.end_ptr.offset_from(slot.out_ptr) as usize;
            let skip = if ch.chunk as usize == slot.chunk { ch.offset as usize } else { 0 };
            ch.successor = q ^ UNBWT_MARK;
            ch.length = (slot.length + used - skip) as u32;
        }
    }

    /// Moves `slot` from its full chunk to a fresh one and links the two.
    ///
    /// # Safety
    /// `slot.chain` and `slot.chunk` were drawn by this worker.
    #[inline(always)]
    unsafe fn next_chunk(&self, slot: &mut Slot) -> bool {
        let old = slot.chunk;
        // SAFETY: caller contract.
        let ch = unsafe { &*self.chains.get().add(slot.chain) };
        slot.length += UNBWT_CHUNK_SIZE - if ch.chunk as usize == old { ch.offset as usize } else { 0 };
        if !self.take_chunk(slot) {
            return false;
        }
        // SAFETY: `old` was owned by this worker, so `links[old]` has no other writer.
        unsafe { *self.links.get().add(old) = slot.chunk as u32 };
        true
    }
}

/// One worker of the chain decode: chases `SLOTS` chains in lockstep with software prefetching
/// and branch-free chunk pointers. Returns `false` if the shared chunk pool ran out.
///
/// # Safety
/// `d` must describe the complete setup: `P[0..=n]` (every unmarked entry `<= n`), the bigram
/// tables, `chains_count` chain records and `chunks_count` chunks of `UNBWT_CHUNK_SIZE` bytes.
#[inline(never)]
unsafe fn decode_chains_interleaved<const SLOTS: usize>(d: &DecodeCtx<'_>) -> bool {
    let mut slots = [Slot::default(); SLOTS];
    let mut active = 0usize;
    let pptr = d.p.get() as *const u32;
    let b2ptr = d.bucket2.get() as *const u32;
    let fbptr = d.fastbits.get() as *const u16;
    let shift = d.shift;

    // SAFETY: every chain and chunk used below was drawn by this worker (see `DecodeCtx`), every
    // `p` is `<= n`, and each write stays inside the slot's current chunk (`room` bounds offsets).
    unsafe {
        while active < SLOTS {
            let Some(ch_idx) = d.take_chain() else { break };
            if !d.take_chunk(&mut slots[active]) {
                return false;
            }
            d.start_chain(&mut slots[active], ch_idx);
            active += 1;
        }

        // Steady state: hoist `offset` outer, zero branches inside the inner `SLOTS` loop.
        while active == SLOTS {
            let mut room = slots[0].end_ptr.offset_from(slots[0].out_ptr) as usize;
            for slot in slots.iter().skip(1) {
                room = room.min(slot.end_ptr.offset_from(slot.out_ptr) as usize);
            }
            room &= !1usize;

            // Walk the slots by pointer (like C): an index walk costs a multiply-add per step. The
            // opaque base keeps LLVM from folding it back into a stack offset, which costs an extra
            // address add per step (cachegrind: -5% instructions in this loop).
            let base = std::hint::black_box(slots.as_mut_ptr());
            let stop = base.add(SLOTS);
            let mut offset = 0usize;
            'steps: while offset < room {
                let mut sp = base;
                while sp != stop {
                    let slot = &mut *sp;
                    let p = slot.p;
                    let q = *pptr.add(p);
                    if (q & UNBWT_MARK) == 0 {
                        let qu = q as usize;
                        prefetch_read(pptr.wrapping_add(qu));
                        let bi = resolve_bigram(p, b2ptr, fbptr, shift);
                        (slot.out_ptr.add(offset) as *mut u16).write_unaligned(bi.swap_bytes());
                        slot.p = qu;
                    } else {
                        // One step in thousands: keep its registers out of the hot path.
                        std::hint::cold_path();
                        slot.out_ptr = slot.out_ptr.add(offset);
                        d.finish_chain(slot, q);
                        if let Some(next) = d.take_chain() {
                            // The slot keeps `room - offset >= 2` bytes in its chunk. Rewind
                            // `out_ptr` by `offset + 2` so the hoisted `offset` stays aligned.
                            d.start_chain(slot, next);
                            slot.out_ptr = slot.out_ptr.sub(offset + 2);
                        } else {
                            // Sync the other slots' `out_ptr` with their progress and leave the steady state.
                            let s = sp.offset_from(base) as usize;
                            for o in 0..SLOTS {
                                if o != s {
                                    let other = &mut *base.add(o);
                                    other.out_ptr = other.out_ptr.add(offset + if o < s { 2 } else { 0 });
                                }
                            }
                            active -= 1;
                            if s != active {
                                *sp = *base.add(active);
                            }
                            break 'steps;
                        }
                    }
                    sp = sp.add(1);
                }
                offset += 2;
            }

            if active == SLOTS {
                for slot in &mut slots {
                    slot.out_ptr = slot.out_ptr.add(room);
                }
            }

            for slot in slots.iter_mut().take(active) {
                if slot.out_ptr == slot.end_ptr && !d.next_chunk(slot) {
                    return false;
                }
            }
        }

        // Drain the remaining `active < SLOTS` chains.
        while active > 0 {
            let mut s = 0usize;
            while s < active {
                if slots[s].out_ptr == slots[s].end_ptr && !d.next_chunk(&mut slots[s]) {
                    return false;
                }
                let p = slots[s].p;
                let q = *pptr.add(p);
                if (q & UNBWT_MARK) == 0 {
                    let qu = q as usize;
                    prefetch_read(pptr.wrapping_add(qu));
                    let bi = resolve_bigram(p, b2ptr, fbptr, shift);
                    (slots[s].out_ptr as *mut u16).write_unaligned(bi.swap_bytes());
                    slots[s].out_ptr = slots[s].out_ptr.add(2);
                    slots[s].p = qu;
                    s += 1;
                } else {
                    d.finish_chain(&slots[s], q);
                    let Some(next) = d.take_chain() else {
                        active -= 1;
                        if s != active {
                            slots[s] = slots[active];
                        }
                        continue;
                    };
                    if slots[s].out_ptr == slots[s].end_ptr && !d.take_chunk(&mut slots[s]) {
                        return false;
                    }
                    d.start_chain(&mut slots[s], next);
                    s += 1;
                }
            }
        }
    }

    true
}

/// Fallback single-chain 2-byte-per-hop decoder when chain splitting detects a short cycle.
fn decode_single_chain(
    u: &mut [u8],
    p_arr: &[u32],
    bucket2: &[u32],
    fastbits: &[u16],
    shift: u32,
    start: usize,
    last_byte: u8,
) {
    let n = u.len();
    let pptr = p_arr.as_ptr();
    let b2ptr = bucket2.as_ptr();
    let fbptr = fastbits.as_ptr();
    let mut p = start;
    let mut pos = 0usize;
    while pos + 2 <= n {
        // SAFETY: `p <= n`, `pos + 1 < n`.
        unsafe {
            let q = *pptr.add(p) as usize;
            prefetch_read(pptr.wrapping_add(q));
            let bi = resolve_bigram(p, b2ptr, fbptr, shift);
            let bytes = bi.to_be_bytes();
            *u.get_unchecked_mut(pos) = bytes[0];
            *u.get_unchecked_mut(pos + 1) = bytes[1];
            p = q;
        }
        pos += 2;
    }
    if pos < n {
        u[n - 1] = last_byte;
    }
}

/// Runs `f(t, &mut items[t])` for every item on scoped threads (the caller runs item 0).
fn par_each<T: Send, F: Fn(usize, &mut T) + Sync>(items: &mut [T], f: F) {
    let Some((first, rest)) = items.split_first_mut() else {
        return;
    };
    std::thread::scope(|s| {
        let f = &f;
        for (i, item) in rest.iter_mut().enumerate() {
            s.spawn(move || f(i + 1, item));
        }
        f(0, first);
    });
}

/// Validates a caller-provided histogram (non-negative, summing to `n`).
fn checked_freq(f: &[i32; ALPHABET_SIZE], n: usize) -> Result<[u32; ALPHABET_SIZE], Error> {
    let mut count1 = [0u32; ALPHABET_SIZE];
    let mut total = 0usize;
    for c in 0..ALPHABET_SIZE {
        if f[c] < 0 {
            return Err(Error::InvalidInput);
        }
        count1[c] = f[c] as u32;
        total += f[c] as usize;
    }
    if total != n {
        return Err(Error::InvalidInput);
    }
    Ok(count1)
}

/// Makes `bucket2` a 64K-entry table whose window rows `w_lo..w_hi` are zero. A fresh table comes
/// zeroed from the allocator, so only a reused one is cleared (one pass over it instead of two).
fn zeroed_bucket2(bucket2: &mut Vec<u32>, w_lo: usize, w_hi: usize) {
    if bucket2.len() < ALPHABET_SIZE * ALPHABET_SIZE {
        *bucket2 = vec![0u32; ALPHABET_SIZE * ALPHABET_SIZE];
    } else {
        bucket2[w_lo..w_hi].fill(0);
    }
}

/// Symbol counts, bucket starts and the 16-aligned symbol window `sym_start..sym_end` of a BWT.
struct Counts {
    count1: [u32; ALPHABET_SIZE],
    bucket1: [u32; ALPHABET_SIZE],
    sym_start: usize,
    sym_end: usize,
}

impl Counts {
    fn new(count1: [u32; ALPHABET_SIZE]) -> Self {
        let mut sym_start = 0usize;
        while sym_start < ALPHABET_SIZE - 1 && count1[sym_start] == 0 {
            sym_start += 1;
        }
        let mut sym_end = ALPHABET_SIZE;
        while sym_end > sym_start + 1 && count1[sym_end - 1] == 0 {
            sym_end -= 1;
        }
        Self { count1, bucket1: bucket_starts(&count1), sym_start: sym_start & !15, sym_end: (sym_end + 15) & !15 }
    }

    /// `bucket2` index range of the window rows.
    fn window(&self) -> (usize, usize) {
        (self.sym_start << 8, self.sym_end << 8)
    }
}

/// Counting stage of the multi-threaded paths (`libsais_unbwt_init_parallel`): exact per-block
/// histograms (so a caller `freq` is checked for free), then the bigram rows of the LF ranges each
/// block owns, transposed and summed into the window rows of `ctx.bucket2`. Leaves every block's
/// `[counts | LF starts | bigram counts]` in `ctx.par_tables` for [`par_build_bipsi`].
fn par_count(
    ctx: &mut Context,
    bwt: &[u8],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    index: usize,
    threads: usize,
    sp: &mut Span,
) -> Result<Counts, Error> {
    let n = bwt.len();
    let Context { par_tables, bucket2, .. } = ctx;
    par_tables.resize(threads * PAR_TABLE, 0);
    let mut tabs: Vec<&mut [u32]> = par_tables[..threads * PAR_TABLE].chunks_mut(PAR_TABLE).collect();
    par_each(&mut tabs, |t, tab| {
        let (bs, be) = block_range(n, threads, t);
        let cnt: &mut [u32; ALPHABET_SIZE] = (&mut tab[..ALPHABET_SIZE]).try_into().expect("count table");
        cnt.fill(0);
        compute_histogram(&bwt[bs..be], cnt);
    });
    let mut count1 = [0u32; ALPHABET_SIZE];
    for tab in &tabs {
        for c in 0..ALPHABET_SIZE {
            count1[c] += tab[c];
        }
    }
    if let Some(f) = freq {
        // The block histograms are exact, so an inconsistent `freq` is rejected for free.
        if checked_freq(f, n)? != count1 {
            return Err(Error::InvalidInput);
        }
    }
    let counts = Counts::new(count1);
    sp.phase("histogram");

    // Per-block LF starts: global starts plus the counts of all earlier blocks.
    let (w_lo, w_hi) = counts.window();
    let (sym_start, sym_end) = (counts.sym_start, counts.sym_end);
    let mut run = counts.bucket1;
    for tab in &mut tabs {
        let (cnt, starts) = tab[..2 * ALPHABET_SIZE].split_at_mut(ALPHABET_SIZE);
        for ((s, r), &k) in starts.iter_mut().zip(run.iter_mut()).zip(cnt.iter()) {
            *s = *r;
            *r += k;
        }
    }
    par_each(&mut tabs, |_, tab| {
        let (head, b2) = tab.split_at_mut(2 * ALPHABET_SIZE);
        b2[w_lo..w_hi].fill(0);
        for c in 0..ALPHABET_SIZE {
            if head[c] != 0 {
                let row = &mut b2[(c << 8)..((c + 1) << 8)];
                bigram_row(bwt, row, head[ALPHABET_SIZE + c] as usize, head[c] as usize, index);
            }
        }
        transpose_bucket2(b2, sym_start, sym_end);
    });
    zeroed_bucket2(bucket2, w_lo, w_hi);
    for tab in &tabs {
        for (g, &x) in bucket2[w_lo..w_hi].iter_mut().zip(&tab[2 * ALPHABET_SIZE + w_lo..2 * ALPHABET_SIZE + w_hi]) {
            *g += x;
        }
    }
    Ok(counts)
}

/// Parallel `biPSI` build of the multi-threaded paths: every block gets the global bigram starts
/// plus the counts of all earlier blocks, then scatters its own rows. On entry the window rows of
/// `ctx.bucket2` hold the global bigram starts, on exit the bigram ends.
///
/// # Safety
/// [`par_count`] filled `ctx.par_tables` for the same `bwt`, `index` and `threads`, and the window
/// rows of `ctx.bucket2` hold the exclusive starts of its summed counts; `p` points to `n + 1`
/// writable entries and `marks`, if any, to `(n >> shift) + 2`.
unsafe fn par_build_bipsi<const SYMBOL_ROWS: bool>(
    ctx: &mut Context,
    bwt: &[u8],
    p: SyncPtr<u32>,
    index: usize,
    threads: usize,
    window: (usize, usize),
    marks: Option<(SyncPtr<u32>, u32, usize)>,
) {
    let n = bwt.len();
    let (w_lo, w_hi) = window;
    let Context { par_tables, bucket2, .. } = ctx;
    let mut tabs: Vec<&mut [u32]> = par_tables[..threads * PAR_TABLE].chunks_mut(PAR_TABLE).collect();
    for tab in &mut tabs {
        for (x, g) in tab[2 * ALPHABET_SIZE + w_lo..2 * ALPHABET_SIZE + w_hi].iter_mut().zip(&mut bucket2[w_lo..w_hi]) {
            let cnt = *x;
            *x = *g;
            *g += cnt;
        }
    }
    par_each(&mut tabs, |t, tab| {
        let (head, b2) = tab.split_at_mut(2 * ALPHABET_SIZE);
        let b1: &[u32; ALPHABET_SIZE] = head[ALPHABET_SIZE..].try_into().expect("bucket table");
        // SAFETY: caller contract; block `t` scatters into its private slice of every bigram
        // range of `P` and records the landmarks of its own rows only.
        unsafe {
            build_bipsi_and_marks::<SYMBOL_ROWS>(bwt, p, b1, b2, index, block_range(n, threads, t), marks);
        }
    });
}

/// Exclusive 1-based starts of the symbol buckets (row 0 is the sentinel).
fn bucket_starts(count1: &[u32; ALPHABET_SIZE]) -> [u32; ALPHABET_SIZE] {
    let mut bucket1 = [0u32; ALPHABET_SIZE];
    let mut sum = 1u32;
    for c in 0..ALPHABET_SIZE {
        bucket1[c] = sum;
        sum += count1[c];
    }
    bucket1
}

/// `true` if the untransposed bigram rows (`bucket2[c << 8 | d]`) plus `T[0]` reproduce `count1`.
/// Whatever `count1` was, its buckets partition the rows `1..=n`, so the rows cover every BWT
/// symbol except `T[0]` exactly once: this proves a caller-provided histogram exact (and with it
/// every unchecked scatter of the `biPSI` build in bounds) for 64K additions.
fn bigrams_match_counts(bucket2: &[u32], count1: &[u32; ALPHABET_SIZE], first: u8, sym_start: usize, sym_end: usize) -> bool {
    let mut col = [0u32; ALPHABET_SIZE];
    col[first as usize] = 1;
    for c in sym_start..sym_end {
        for (x, &y) in col.iter_mut().zip(&bucket2[(c << 8)..((c + 1) << 8)]) {
            *x = x.wrapping_add(y);
        }
    }
    col == *count1
}

/// Bigram histogram of the LF targets `prev .. prev + count` of one symbol (sentinel row skipped).
#[inline]
fn bigram_row(bwt: &[u8], row: &mut [u32], prev: usize, count: usize, index: usize) {
    let end_r = prev + count;
    let s = prev - usize::from(prev > index);
    let e = end_r - usize::from(end_r > index);
    let row: &mut [u32; ALPHABET_SIZE] = row.try_into().expect("256-entry bigram row");
    compute_histogram(&bwt[s..e], row);
}

/// Bytes of scratch the context holds after a call (sysmon `ctx_bytes`).
fn ctx_bytes(ctx: &Context) -> u64 {
    let b = ctx.bucket2.capacity() * 4
        + ctx.fastbits.capacity() * 2
        + ctx.marks.capacity() * 4
        + ctx.slack.capacity()
        + ctx.links.capacity() * 4
        + ctx.first_symbols.capacity()
        + ctx.par_tables.capacity() * 4;
    b as u64
}

/// Inverse BWT driver shared by the single- and multi-threaded entry points (one sysmon line per call).
fn unbwt_main(
    ctx: &mut Context,
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
    threads: usize,
) -> Result<(), Error> {
    let mut sp = Span::start(if threads > 1 { "unbwt_par" } else { "unbwt" });
    sp.num("n", bwt.len() as u64);
    sp.num("threads", threads as u64);
    let r = unbwt_run(ctx, bwt, out, work, freq, primary_index, threads, &mut sp);
    if crate::sysmon::enabled() {
        sp.num("ok", u64::from(r.is_ok()));
        sp.num("ctx_bytes", ctx_bytes(ctx));
    }
    sp.finish();
    r
}

/// Body of [`unbwt_main`]. Stage marks: `histogram`, `bigram`, `prefix`, `bipsi`, `chains`, `decode`,
/// `reassemble` (or `fallback`); `path` = 1 packed, 2 symbol rows, 3 chains; `workers` = threads used.
#[allow(clippy::too_many_arguments)]
fn unbwt_run(
    ctx: &mut Context,
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
    threads: usize,
    sp: &mut Span,
) -> Result<(), Error> {
    let n = bwt.len();
    if n > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    if out.len() < n || work.len() < n + 1 {
        return Err(Error::BufferTooSmall);
    }
    if n == 0 {
        if let Some(f) = freq {
            checked_freq(f, 0)?;
        }
        return if primary_index == 0 {
            Ok(())
        } else {
            Err(Error::InvalidPrimaryIndex)
        };
    }
    if primary_index < 1 || (primary_index as usize) > n {
        return Err(Error::InvalidPrimaryIndex);
    }
    if n == 1 {
        if let Some(f) = freq
            && checked_freq(f, 1)?[bwt[0] as usize] != 1
        {
            return Err(Error::InvalidInput);
        }
        out[0] = bwt[0];
        return Ok(());
    }

    let index = primary_index as usize;
    crate::advise_huge_pages(ctx, &mut work[..n + 1]);
    // SAFETY: `i32` and `u32` have identical size and alignment; `work` is exclusively borrowed.
    let p_arr: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(work.as_mut_ptr() as *mut u32, n + 1) };

    if n <= rows::UNBWT_PACKED_MAX_SIZE {
        sp.num("path", 1);
        return rows::unbwt_packed(bwt, out, p_arr, freq, index, sp);
    }

    let threads = unbwt_threads(n, threads);
    sp.num("workers", threads as u64);
    if n <= rows::UNBWT_SYMBOL_ROWS_MAX_SIZE {
        // Every thread count takes the symbol-rows decoder, as in C: the classic decoder returns
        // other bytes on input that is not a valid BWT.
        sp.num("path", 2);
        return rows::unbwt_symbol_rows(ctx, bwt, out, p_arr, freq, index, threads, sp);
    }
    sp.num("path", 3);
    unbwt_chains(ctx, bwt, out, p_arr, freq, index, threads, sp)
}

/// Inverse BWT for `n > 8 MiB` (`libsais_unbwt_init_single` / `_init_parallel` + classic
/// `libsais_unbwt_decode_split`): `bucket2` + `fastbits` `biPSI`, landmark chains decoded by
/// 128 (up to 4 workers) or 24 interleaved slots per worker. `p_arr` holds `n + 1` entries.
#[allow(clippy::too_many_arguments)]
fn unbwt_chains(
    ctx: &mut Context,
    bwt: &[u8],
    out: &mut [u8],
    p_arr: &mut [u32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    index: usize,
    threads: usize,
    sp: &mut Span,
) -> Result<(), Error> {
    let n = bwt.len();
    let lastc = bwt[0] as usize;

    // 1-2. Symbol histogram and bigram histograms (`bucket2[d << 8 | c]` counts the LF targets
    // of `c` that hold `d`), for the whole BWT or per thread block. One thread keeps histogram
    // checkpoints in `P[1..]` (overwritten by the `biPSI` below), so the bigram pass rescans only
    // partial checkpoint intervals instead of the whole BWT.
    let counts = if threads > 1 {
        par_count(ctx, bwt, freq, index, threads, sp)?
    } else {
        rows::single_count(ctx, bwt, p_arr, freq, index, sp)?
    };
    let Counts { bucket1, sym_start, sym_end, .. } = counts;
    let (w_lo, w_hi) = counts.window();
    sp.phase("bigram");

    p_arr[bucket1[lastc] as usize] = 0;
    // Initialize row 0 before saving end_next so the fallback never restores a stale marker.
    p_arr[0] = index as u32;

    // 3. Prefix sum bucket2 & fill fastbits LUT.
    let mut shift = 0u32;
    while (n >> shift) > (1usize << UNBWT_FASTBITS) {
        shift += 1;
    }
    ctx.fastbits.resize((n >> shift) + 1, 0);

    let mut v = prefix_bigrams_and_fastbits(&mut ctx.bucket2, &mut ctx.fastbits, lastc, shift, sym_start, sym_end);
    while v < ctx.fastbits.len() {
        ctx.fastbits[v] = (w_hi - 1) as u16;
        v += 1;
    }
    sp.phase("prefix");

    // 4. Build biPSI + landmark marks.
    let mut marks_shift = 0u32;
    while (n >> (marks_shift + 1)) >= UNBWT_CHAIN_MARKS {
        marks_shift += 1;
    }
    let marks_len = (n >> marks_shift) + 2;
    ctx.marks.resize(marks_len, 0);

    let end = 0usize;
    let p_sync = SyncPtr(p_arr.as_mut_ptr());
    let marks_sync = SyncPtr(ctx.marks.as_mut_ptr());
    if threads > 1 {
        // SAFETY: `par_count` filled the block tables and `bucket2` holds the global starts;
        // `p_arr` has `n + 1` entries and `marks` `marks_len`.
        unsafe {
            par_build_bipsi::<false>(ctx, bwt, p_sync, index, threads, (w_lo, w_hi), Some((marks_sync, marks_shift, end)));
        }
    } else {
        // SAFETY: global counting-sort starts; `p_arr` has `n + 1` entries and `marks` `marks_len`.
        unsafe {
            build_bipsi_and_marks::<false>(bwt, p_sync, &bucket1, &mut ctx.bucket2, index, (0, n), Some((marks_sync, marks_shift, end)));
        }
    }

    // `ctx.bucket2[w]` now holds the END of bigram `w` (empty bigrams hold the end of the previous
    // one), so the table is non-decreasing; make sure the last bigram ends past every row.
    let last_w = w_hi - 1;
    if (ctx.bucket2[last_w] as usize) <= n {
        ctx.bucket2[last_w] = (n + 1) as u32;
    }
    sp.phase("bipsi");

    // 5. Set up chains & mark P[row] / P[lf] with UNBWT_MARK.
    let end_lf = ctx.marks[end >> marks_shift] as usize;
    let end_next = p_arr[end];
    let end_lf_next = p_arr[end_lf];

    let mut chains = Vec::with_capacity(marks_len + 2);
    chains.push(Chain {
        row: index as u32,
        next: p_arr[index],
        successor: u32::MAX,
        ..Chain::default()
    });

    for (m, &lf_raw) in ctx.marks.iter().enumerate().take((n >> marks_shift) + 1) {
        let row = mark_row(m, marks_shift, end);
        if row <= n && row != 0 && row != index && row != end_lf {
            let lf = lf_raw as usize;
            if lf != index && lf <= n && mark_row(lf >> marks_shift, marks_shift, end) != lf {
                chains.push(Chain {
                    row: row as u32,
                    lf: lf as u32,
                    next: p_arr[row],
                    lf_next: p_arr[lf],
                    gap: bwt[row - usize::from(row > index)],
                    successor: u32::MAX,
                    ..Chain::default()
                });
            }
        }
    }

    let count = chains.len();
    for (c, ch) in chains.iter().enumerate().skip(1) {
        p_arr[ch.row as usize] = UNBWT_MARK | ((c as u32) << 1);
        p_arr[ch.lf as usize] = UNBWT_MARK | ((c as u32) << 1) | 1;
    }
    chains.push(Chain {
        gap: bwt[0],
        ..Chain::default()
    });

    p_arr[index] = UNBWT_MARK;
    p_arr[end] = UNBWT_MARK | ((count as u32) << 1);
    p_arr[end_lf] = UNBWT_MARK | ((count as u32) << 1) | 1;

    // 6. Interleaved multi-chain decode (every worker draws from the same chain / chunk pools).
    let slots_count = if n >= UNBWT_CHAINS_LARGE_MIN_SIZE && threads <= 4 {
        UNBWT_CHAINS_LARGE
    } else {
        UNBWT_CHAINS
    };
    let u_chunks = n / UNBWT_CHUNK_SIZE;
    // Same pool as C: chains write at most `n` bytes in total and a chunk is only abandoned when
    // full, so at most `u_chunks` chunks fill up and every worker holds at most `slots_count`
    // partially written ones. Running out only happens on malformed input (exact fallback below).
    let chunks_count = u_chunks + slots_count * threads;
    grow_chunk_pool(&mut ctx.slack, (chunks_count - u_chunks) * UNBWT_CHUNK_SIZE);
    ctx.links.resize(chunks_count, 0);
    sp.num("chains", count as u64);
    sp.phase("chains");

    let chains_taken = AtomicUsize::new(0);
    let chunks_taken = AtomicUsize::new(0);
    let dctx = DecodeCtx {
        p: SyncPtr(p_arr.as_mut_ptr()),
        bucket2: SyncPtr(ctx.bucket2.as_mut_ptr()),
        fastbits: SyncPtr(ctx.fastbits.as_mut_ptr()),
        shift,
        chains: SyncPtr(chains.as_mut_ptr()),
        chains_count: count,
        chains_taken: &chains_taken,
        u: SyncPtr(out.as_mut_ptr()),
        slack: SyncPtr(ctx.slack.as_mut_ptr()),
        u_chunks,
        links: SyncPtr(ctx.links.as_mut_ptr()),
        chunks_count,
        chunks_taken: &chunks_taken,
    };
    // SAFETY: the setup above completed every table `dctx` points to; `out` holds `u_chunks`
    // chunks and `slack` the rest, and neither is touched outside the workers until they finish.
    let decode = || unsafe {
        if slots_count == UNBWT_CHAINS_LARGE {
            decode_chains_interleaved::<UNBWT_CHAINS_LARGE>(&dctx)
        } else {
            decode_chains_interleaved::<UNBWT_CHAINS>(&dctx)
        }
    };
    let ok = if threads > 1 {
        let failed = AtomicUsize::new(0);
        let mut workers = vec![(); threads];
        par_each(&mut workers, |_, _| {
            if !decode() {
                failed.fetch_add(1, Ordering::Relaxed);
            }
        });
        failed.load(Ordering::Relaxed) == 0
    } else {
        decode()
    };
    sp.phase("decode");

    // 7. Link chains in order and check full coverage.
    let mut linked = 0usize;
    let mut position = 0usize;
    let mut c = 0usize;
    for ch in &mut chains[..count] {
        ch.position = n as u32;
    }
    if ok {
        while c < count && linked < count && (chains[c].length as usize) <= n - position {
            chains[c].position = position as u32;
            let succ = chains[c].successor;
            position += chains[c].length as usize + (succ & 1) as usize;
            c = (succ >> 1) as usize;
            linked += 1;
        }
    }

    if !ok || c != count || position == 0 {
        // Restore marked entries and fall back to exact single-chain decoder.
        p_arr[index] = chains[0].next;
        p_arr[end] = end_next;
        p_arr[end_lf] = end_lf_next;
        for ch in &chains[1..count] {
            p_arr[ch.row as usize] = ch.next;
            p_arr[ch.lf as usize] = ch.lf_next;
        }
        decode_single_chain(out, p_arr, &ctx.bucket2, &ctx.fastbits, shift, index, bwt[0]);
        sp.phase("fallback");
        return Ok(());
    }

    // 8. Reassemble decoded chunks into `p_arr`'s backing memory (`4 * (n+1) >= n` bytes!), then copy to `out`.
    // `P` is no longer read, so its `(n + 1) * 4 >= n` bytes serve as the scratch target.
    let scratch = SyncPtr(p_arr.as_mut_ptr() as *mut u8);
    let (u_all, slack, links, chains) = (&*out, &ctx.slack[..], &ctx.links[..], &chains[..]);
    let copy_chains = |lo: usize, hi: usize| {
        for ch in &chains[lo..hi] {
            let pos = ch.position as usize;
            if pos >= position {
                continue;
            }
            let mut dst_off = pos;
            let mut chunk = ch.chunk as usize;
            let mut offset = ch.offset as usize;
            let mut len = ch.length as usize;
            while len > 0 {
                let take = (UNBWT_CHUNK_SIZE - offset).min(len);
                let src = &chunk_slice(u_all, slack, u_chunks, chunk)[offset..offset + take];
                // SAFETY: linked chains cover disjoint ranges of `[0, position)` with
                // `position <= n`, inside the `4 * (n + 1)` bytes of `P` (disjoint from `out`).
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), scratch.get().add(dst_off), take) };
                dst_off += take;
                len -= take;
                offset = 0;
                if len > 0 {
                    chunk = links[chunk] as usize;
                }
            }
            if (ch.successor & 1) != 0 {
                // SAFETY: the gap byte closes this chain's own range (`dst_off < position`).
                unsafe { *scratch.get().add(dst_off) = chains[(ch.successor >> 1) as usize].gap };
            }
        }
    };
    if threads > 1 {
        let mut workers = vec![(); threads];
        par_each(&mut workers, |t, _| {
            let (lo, hi) = block_range(count, threads, t);
            copy_chains(lo, hi);
        });
    } else {
        copy_chains(0, count);
    }

    // SAFETY: the scratch bytes `[0, n)` lie inside `p_arr`, which is exclusively borrowed.
    let scratch: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(scratch.get(), n) };
    // Periodic strings: replicate the decoded period.
    let mut filled = position;
    while filled < n {
        let take = filled.min(n - filled);
        scratch.copy_within(0..take, filled);
        filled += take;
    }

    if threads > 1 {
        let step = n.div_ceil(threads);
        let scratch = &*scratch;
        let mut parts: Vec<&mut [u8]> = out[..n].chunks_mut(step).collect();
        par_each(&mut parts, |t, part| part.copy_from_slice(&scratch[t * step..t * step + part.len()]));
    } else {
        out[..n].copy_from_slice(scratch);
    }
    sp.phase("reassemble");
    Ok(())
}

/// Computes the inverse BWT of `bwt` using `primary_index` and a reusable [`Context`].
///
/// `work` must have length at least `bwt.len() + 1`. `out` must have length at least `bwt.len()`.
///
/// # Errors
/// Returns [`Error::InvalidInput`], [`Error::BufferTooSmall`], or [`Error::InvalidPrimaryIndex`] on invalid inputs.
pub fn libsais_unbwt_with_ctx(
    ctx: &mut Context,
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
) -> Result<(), Error> {
    unbwt_main(ctx, bwt, out, work, freq, primary_index, 1)
}

/// Computes the inverse BWT of `bwt` using `primary_index`.
///
/// # Errors
/// Returns [`Error`] if arguments or buffers are invalid.
pub fn libsais_unbwt(
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_unbwt_with_ctx(&mut ctx, bwt, out, work, freq, primary_index)
}

/// Multi-threaded [`libsais_unbwt_with_ctx`]: splits the setup into per-thread blocks and decodes
/// the chains on up to `threads` scoped threads (`0` = [`std::thread::available_parallelism`]).
///
/// The output is identical to the single-threaded inverse BWT for every thread count. Inputs
/// below 256 KiB are decoded on the calling thread. When `freq` is given it must match the
/// symbol histogram of `bwt` exactly.
///
/// # Errors
/// Returns [`Error::InvalidInput`], [`Error::BufferTooSmall`], or [`Error::InvalidPrimaryIndex`] on invalid inputs.
pub fn libsais_unbwt_par_with_ctx(
    ctx: &mut Context,
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
    threads: usize,
) -> Result<(), Error> {
    let threads = if threads == 0 {
        std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
    } else {
        threads
    };
    unbwt_main(ctx, bwt, out, work, freq, primary_index, threads)
}

/// Multi-threaded [`libsais_unbwt`] on up to `threads` scoped threads (`0` = all available cores).
///
/// # Errors
/// Returns [`Error`] if arguments or buffers are invalid (see [`libsais_unbwt_par_with_ctx`]).
pub fn libsais_unbwt_par(
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    primary_index: i32,
    threads: usize,
) -> Result<(), Error> {
    let mut ctx = Context::new();
    libsais_unbwt_par_with_ctx(&mut ctx, bwt, out, work, freq, primary_index, threads)
}

/// Computes the inverse BWT of `bwt` using auxiliary indices `aux` sampled at power-of-two rate `r`.
///
/// Uses direct 8-way interleaved stripe decoding on `biPSI` with zero chunk-copy overhead.
///
/// # Errors
/// Returns [`Error`] if `r` is not a power of two or buffers/indices are invalid.
pub fn libsais_unbwt_aux(
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &[i32],
) -> Result<(), Error> {
    let n = bwt.len();
    if r == 0 || !r.is_power_of_two() || (r & 1) != 0 && r != 1 {
        return Err(Error::InvalidAuxRate);
    }
    if n == 0 {
        if let Some(f) = freq {
            checked_freq(f, 0)?;
        }
        return Ok(());
    }
    let num_aux = (n - 1) / r + 1;
    if aux.len() < num_aux {
        return Err(Error::InvalidAuxRate);
    }
    if num_aux < 8 || n < UNBWT_CHAIN_MIN_SIZE || (r & 1) != 0 {
        return libsais_unbwt(bwt, out, work, freq, aux[0]);
    }
    if out.len() < n || work.len() < n + 1 {
        return Err(Error::BufferTooSmall);
    }
    let index = aux[0] as usize;
    if aux[0] < 1 || index > n {
        return Err(Error::InvalidPrimaryIndex);
    }
    for &idx in &aux[..num_aux] {
        if idx < 1 || (idx as usize) > n {
            return Err(Error::InvalidPrimaryIndex);
        }
    }
    let mut sp = Span::start("unbwt_aux");
    sp.num("n", n as u64);
    sp.num("r", r as u64);
    let res = unbwt_aux_run(bwt, out, work, freq, r, aux, &mut sp);
    if crate::sysmon::enabled() {
        sp.num("ok", u64::from(res.is_ok()));
    }
    sp.finish();
    res
}

/// Stripe decode of [`libsais_unbwt_aux`] once the arguments are validated (`n >= 65536`, even `r`).
fn unbwt_aux_run(
    bwt: &[u8],
    out: &mut [u8],
    work: &mut [i32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    r: usize,
    aux: &[i32],
    sp: &mut Span,
) -> Result<(), Error> {
    let n = bwt.len();
    let num_aux = (n - 1) / r + 1;
    let index = aux[0] as usize;

    // Build biPSI + fastbits once, then decode 8 stripes in parallel via 8-way interleaved LF!
    let mut ctx = Context::new();
    // SAFETY: `i32` and `u32` have identical layout.
    let p_arr: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(work.as_mut_ptr() as *mut u32, n + 1) };

    let count1 = if let Some(f) = freq {
        checked_freq(f, n)?
    } else {
        let mut count1 = [0u32; ALPHABET_SIZE];
        compute_histogram(bwt, &mut count1);
        count1
    };
    let bucket1 = bucket_starts(&count1);

    ctx.bucket2.resize(ALPHABET_SIZE * ALPHABET_SIZE, 0);
    for c in 0..ALPHABET_SIZE {
        if count1[c] != 0 {
            let row = &mut ctx.bucket2[(c << 8)..((c + 1) << 8)];
            bigram_row(bwt, row, bucket1[c] as usize, count1[c] as usize, index);
        }
    }
    if freq.is_some() && !bigrams_match_counts(&ctx.bucket2, &count1, bwt[0], 0, ALPHABET_SIZE) {
        return Err(Error::InvalidInput);
    }
    transpose_bucket2(&mut ctx.bucket2, 0, ALPHABET_SIZE);

    let lastc = bwt[0] as usize;
    p_arr[bucket1[lastc] as usize] = 0;
    // Keep row 0 in bounds if a malformed BWT enters the sentinel row.
    p_arr[0] = index as u32;

    let mut shift = 0u32;
    while (n >> shift) > (1usize << UNBWT_FASTBITS) {
        shift += 1;
    }
    ctx.fastbits.resize((n >> shift) + 1, 0);
    let mut v = prefix_bigrams_and_fastbits(&mut ctx.bucket2, &mut ctx.fastbits, lastc, shift, 0, ALPHABET_SIZE);
    while v < ctx.fastbits.len() {
        ctx.fastbits[v] = 0xffff;
        v += 1;
    }

    // SAFETY: global counting-sort starts and `p_arr` has `n + 1` entries.
    unsafe {
        build_bipsi_and_marks::<false>(bwt, SyncPtr(p_arr.as_mut_ptr()), &bucket1, &mut ctx.bucket2, index, (0, n), None);
    }
    if (ctx.bucket2[0xffff] as usize) <= n {
        ctx.bucket2[0xffff] = (n + 1) as u32;
    }
    sp.phase("setup");

    // 8-way interleaved stripe decode across full stripes of length `r` (even).
    let full_stripes = (n / r).min(num_aux);
    let pptr = p_arr.as_ptr();
    let b2ptr = ctx.bucket2.as_ptr();
    let fbptr = ctx.fastbits.as_ptr();
    let uptr = out.as_mut_ptr();

    let mut b = 0usize;
    while b + 8 <= full_stripes {
        let mut p = [0usize; 8];
        for k in 0..8 {
            p[k] = aux[b + k] as usize;
            prefetch_read(pptr.wrapping_add(p[k]));
        }
        let mut off = 0usize;
        while off < r {
            for (k, pk) in p.iter_mut().enumerate() {
                // SAFETY: `*pk <= n`, `(b + k) * r + off + 1 < n`.
                unsafe {
                    let q = *pptr.add(*pk) as usize;
                    prefetch_read(pptr.wrapping_add(q));
                    let bi = resolve_bigram(*pk, b2ptr, fbptr, shift);
                    let bytes = bi.to_be_bytes();
                    let dst = (b + k) * r + off;
                    *uptr.add(dst) = bytes[0];
                    *uptr.add(dst + 1) = bytes[1];
                    *pk = q;
                }
            }
            off += 2;
        }
        b += 8;
    }

    // Remaining stripes + tail
    while b < num_aux {
        let start = b * r;
        let end = (start + r).min(n);
        let mut p = aux[b] as usize;
        let mut pos = start;
        while pos + 2 <= end {
            // SAFETY: `p <= n`, `pos + 1 < n`.
            unsafe {
                let q = *pptr.add(p) as usize;
                prefetch_read(pptr.wrapping_add(q));
                let bi = resolve_bigram(p, b2ptr, fbptr, shift);
                let bytes = bi.to_be_bytes();
                *uptr.add(pos) = bytes[0];
                *uptr.add(pos + 1) = bytes[1];
                p = q;
            }
            pos += 2;
        }
        if pos < end {
            out[n - 1] = bwt[0];
        }
        b += 1;
    }
    sp.phase("decode");

    Ok(())
}
