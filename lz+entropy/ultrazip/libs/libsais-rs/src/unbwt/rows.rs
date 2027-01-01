//! Inverse BWT paths of `libsais` 2.12.3 for small and medium inputs:
//!
//! - the packed decoder (`n <= 65535`, `libsais_unbwt_packed`): one 32-bit entry per row holds the
//!   row two LF steps ahead plus both decoded bytes, so the decode is one dependent load per 2 bytes;
//! - the single-threaded symbol-rows chain decoder (`65536 <= n <= 8 MiB`,
//!   `libsais_unbwt_decode_chains_symbol_rows`): `biPSI` entries store `(row << 8) | symbol`, the
//!   first byte of each step comes from a 32 KiB first-symbol table instead of the 256 KiB bigram
//!   table, and 24 interleaved chains hide the memory latency of the random `P` loads.

use super::{
    ALPHABET_SIZE, BIGRAM_LANES, Chain, Context, Counts, Error, SyncPtr, UNBWT_CHAIN_MARKS, UNBWT_CHAINS, UNBWT_CHUNK_SIZE,
    UNBWT_MARK, bigram_row, bigrams_match_counts, block_range, build_bipsi_and_marks, checked_freq, compute_histogram,
    count_block64, decode_single_chain, grow_chunk_pool, mark_row, par_build_bipsi, par_count, par_each, prefetch_read,
    prefix_bigrams_and_fastbits, transpose_bucket2, zeroed_bucket2,
};
use crate::sysmon::Span;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Largest input decoded by [`unbwt_packed`] (`UNBWT_PACKED_MAX_SIZE`): rows fit in 16 bits.
pub(super) const UNBWT_PACKED_MAX_SIZE: usize = 65_535;
/// Largest input decoded by [`unbwt_symbol_rows`] (`UNBWT_SYMBOL_ROWS_MAX_SIZE`): rows fit in 23 bits.
pub(super) const UNBWT_SYMBOL_ROWS_MAX_SIZE: usize = 8_388_607;
/// Output chunk of the chain decoder below `UNBWT_CHAIN_THREADS_MIN_SIZE` (`UNBWT_CHUNK_SIZE_SMALL`).
const UNBWT_CHUNK_SIZE_SMALL: usize = 4080;
/// Below this size the chain decoder uses [`UNBWT_CHUNK_SIZE_SMALL`] chunks.
const UNBWT_SMALL_CHUNKS_MAX_SIZE: usize = 262_143;
/// `log2` of the first-symbol table size (`UNBWT_FIRST_SYMBOLS`).
const UNBWT_FIRST_SYMBOLS: u32 = 15;

/// Packed inverse BWT (`libsais_unbwt_init_packed` + `libsais_unbwt_decode_packed_1`) for
/// `2 <= n <= 65535`. `p` must hold at least `n + 1` entries; `index` is the 1-based primary index.
pub(super) fn unbwt_packed(
    t: &[u8],
    u: &mut [u8],
    p: &mut [u32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    index: usize,
    sp: &mut Span,
) -> Result<(), Error> {
    let n = t.len();
    debug_assert!((2..=UNBWT_PACKED_MAX_SIZE).contains(&n) && (1..=n).contains(&index));
    let m = n >> 1;
    let mut count_lo = [0u32; ALPHABET_SIZE];
    let mut count_hi = [0u32; ALPHABET_SIZE];
    compute_histogram(&t[..m], &mut count_lo);
    compute_histogram(&t[m..n], &mut count_hi);
    if let Some(f) = freq {
        // Both halves are counted anyway, so a caller histogram is checked exactly for free.
        let fc = checked_freq(f, n)?;
        if (0..ALPHABET_SIZE).any(|c| fc[c] != count_lo[c] + count_hi[c]) {
            return Err(Error::InvalidInput);
        }
    }

    sp.phase("histogram");
    let mut start_lo = [0u32; ALPHABET_SIZE];
    let mut start_hi = [0u32; ALPHABET_SIZE];
    let mut sum = 1u32;
    for c in 0..ALPHABET_SIZE {
        start_lo[c] = sum;
        start_hi[c] = sum + count_lo[c];
        sum += count_lo[c] + count_hi[c];
    }

    // Every bucket start is in `1..=n` and the buckets partition `1..=n` (exact histograms), so
    // all indices below are in bounds; `row(j) <= n` as well.
    let p = &mut p[..=n];
    let row = |j: usize| j + usize::from(j >= index);

    // 1. `P[x]` = the row one LF step from row `x` (two independent counting-sort streams).
    let (mut lo, mut hi) = (start_lo, start_hi);
    for j in 0..m {
        let (ca, cb) = (t[j] as usize, t[m + j] as usize);
        p[lo[ca] as usize] = row(j) as u32;
        lo[ca] += 1;
        p[hi[cb] as usize] = row(m + j) as u32;
        hi[cb] += 1;
    }
    for (j, &b) in t.iter().enumerate().skip(2 * m) {
        let cb = b as usize;
        p[hi[cb] as usize] = row(j) as u32;
        hi[cb] += 1;
    }
    p[0] = index as u32;

    // 2. High half: the row two LF steps ahead (`P[P[x]]`).
    let (mut lo, mut hi) = (start_lo, start_hi);
    for j in 0..m {
        let (ca, cb) = (t[j] as usize, t[m + j] as usize);
        let (ra, rb) = (row(j), row(m + j));
        let (xa, xb) = (lo[ca] as usize, hi[cb] as usize);
        p[xa] += (p[ra] & 0xffff) << 16;
        lo[ca] += 1;
        p[xb] += (p[rb] & 0xffff) << 16;
        hi[cb] += 1;
    }
    for (j, &b) in t.iter().enumerate().skip(2 * m) {
        let cb = b as usize;
        let x = hi[cb] as usize;
        p[x] += (p[row(j)] & 0xffff) << 16;
        hi[cb] += 1;
    }

    // 3. Pack `next2 | (second byte << 16) | (first byte << 24)`.
    let mut x = 1usize;
    for c in 0..ALPHABET_SIZE {
        let e = x + (count_lo[c] + count_hi[c]) as usize;
        while x < e {
            let b = (p[x] >> 16) as usize;
            let s = t[b + usize::from(b < index) - 1];
            p[x] = b as u32 | (u32::from(s) << 16) | ((c as u32) << 24);
            x += 1;
        }
    }

    sp.phase("bipsi");

    // 4. Decode two bytes per dependent load.
    let mut q0 = index;
    let (pairs, _) = u[..n].as_chunks_mut::<2>();
    for pair in pairs {
        let q = p[q0];
        pair[0] = (q >> 24) as u8;
        pair[1] = (q >> 16) as u8;
        q0 = (q & 0xffff) as usize;
    }
    u[n - 1] = t[0];
    sp.phase("decode");
    Ok(())
}

/// Cumulative histograms of `t[0 .. k << shift]` for `k = 0..=t.len() >> shift`, stored as 256-entry
/// rows in `cps`; adds the full histogram of `t` to `counts` and returns the checkpoint count
/// (`libsais_unbwt_compute_histogram_checkpoints`).
fn histogram_checkpoints(t: &[u8], counts: &mut [u32; ALPHABET_SIZE], cps: &mut [u32], shift: u32) -> usize {
    let step = 1usize << shift;
    let full = t.len() >> shift;
    let mut lanes = [[0u32; ALPHABET_SIZE]; 4];
    let snapshot = |lanes: &[[u32; ALPHABET_SIZE]; 4], cp: &mut [u32]| {
        for (c, x) in cp.iter_mut().enumerate() {
            *x = lanes[0][c] + lanes[1][c] + lanes[2][c] + lanes[3][c];
        }
    };
    for k in 0..full {
        snapshot(&lanes, &mut cps[k * ALPHABET_SIZE..(k + 1) * ALPHABET_SIZE]);
        // `step` is a multiple of 64 (`shift >= 11`).
        let (blocks, _) = t[k * step..(k + 1) * step].as_chunks::<64>();
        for block in blocks {
            count_block64(block, &mut lanes);
        }
    }
    snapshot(&lanes, &mut cps[full * ALPHABET_SIZE..(full + 1) * ALPHABET_SIZE]);
    for &b in &t[full * step..] {
        lanes[0][b as usize] += 1;
    }
    for c in 0..ALPHABET_SIZE {
        counts[c] += lanes[0][c] + lanes[1][c] + lanes[2][c] + lanes[3][c];
    }
    full + 1
}

/// Bigram histograms (`bucket2[c << 8 | d]`, untransposed) from the checkpoints where a symbol's
/// LF range spans whole checkpoint intervals (`libsais_unbwt_compute_bigram_histogram`).
#[allow(clippy::too_many_arguments)]
fn bigram_histogram(
    t: &[u8],
    bucket1: &[u32; ALPHABET_SIZE],
    count1: &[u32; ALPHABET_SIZE],
    bucket2: &mut [u32],
    index: usize,
    cps: &[u32],
    cp_count: usize,
    shift: u32,
) {
    for c in 0..ALPHABET_SIZE {
        if count1[c] == 0 {
            continue;
        }
        let row: &mut [u32; ALPHABET_SIZE] =
            (&mut bucket2[(c << 8)..((c + 1) << 8)]).try_into().expect("256-entry bigram row");
        let prev = bucket1[c] as usize;
        let sum = prev + count1[c] as usize;
        let start = prev - usize::from(prev > index);
        let end = sum - usize::from(sum > index);
        let first = (start + (1usize << shift) - 1) >> shift;
        let last = (end >> shift).min(cp_count.saturating_sub(1));
        if cp_count > 0 && last > first {
            let fp = &cps[first * ALPHABET_SIZE..(first + 1) * ALPHABET_SIZE];
            let lp = &cps[last * ALPHABET_SIZE..(last + 1) * ALPHABET_SIZE];
            for d in 0..ALPHABET_SIZE {
                row[d] = lp[d] - fp[d];
            }
            compute_histogram(&t[start..first << shift], row);
            compute_histogram(&t[last << shift..end], row);
        } else {
            compute_histogram(&t[start..end], row);
        }
    }
}

/// Single-threaded counting stage (`libsais_unbwt_init_single`): the symbol histogram (with
/// checkpoints in `P[1..]` unless `freq` is given, so the bigram pass rescans only partial
/// checkpoint intervals), then the bigram histograms, proven against `freq` when it is given, and
/// transposed (`bucket2[d << 8 | c]` counts the LF targets of `c` that hold `d`).
pub(super) fn single_count(
    ctx: &mut Context,
    t: &[u8],
    p: &mut [u32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    index: usize,
    sp: &mut Span,
) -> Result<Counts, Error> {
    let n = t.len();
    let mut cshift = 11u32;
    while cshift < 16 && (1usize << (2 * cshift - 1)) < n {
        cshift += 1;
    }
    let (count1, cp_count) = if let Some(f) = freq {
        (checked_freq(f, n)?, 0)
    } else {
        let mut count1 = [0u32; ALPHABET_SIZE];
        let k = histogram_checkpoints(t, &mut count1, &mut p[1..], cshift);
        (count1, k)
    };
    let counts = Counts::new(count1);
    sp.phase("histogram");

    let (w_lo, w_hi) = counts.window();
    zeroed_bucket2(&mut ctx.bucket2, w_lo, w_hi);
    bigram_histogram(t, &counts.bucket1, &counts.count1, &mut ctx.bucket2, index, &p[1..], cp_count, cshift);
    if freq.is_some() && !bigrams_match_counts(&ctx.bucket2, &counts.count1, t[0], counts.sym_start, counts.sym_end) {
        return Err(Error::InvalidInput);
    }
    transpose_bucket2(&mut ctx.bucket2, counts.sym_start, counts.sym_end);
    Ok(counts)
}

/// Exclusive bigram starts (`libsais_unbwt_calculate_bigram_starts`): like
/// [`prefix_bigrams_and_fastbits`] without the `fastbits` table.
fn bigram_starts(bucket2: &mut [u32], lastc: usize, sym_start: usize, sym_end: usize) {
    let mut sum = 1u32;
    for c in sym_start..sym_end {
        if c == lastc {
            sum += 1;
        }
        for group in bucket2[(c << 8)..((c + 1) << 8)].as_chunks_mut::<BIGRAM_LANES>().0 {
            // Most groups of 16 bigrams are empty: skip them wholesale.
            if group.iter().fold(0u32, |acc, &x| acc | x) == 0 {
                group.fill(sum);
                continue;
            }
            for x in group {
                let count = *x;
                *x = sum;
                sum += count;
            }
        }
    }
}

/// First-column symbol of a row: a 32 KiB table of the first symbol of every row cell plus the
/// 256 symbol ends (`libsais_unbwt_calculate_first_symbols`).
struct FirstSymbols<'a> {
    first: &'a [u8],
    ends: [u32; ALPHABET_SIZE],
    shift: u32,
}

impl FirstSymbols<'_> {
    /// Symbol of the first column at row `p` (`p <= n`).
    #[inline(always)]
    fn get(&self, p: usize) -> u8 {
        let mut c = self.first[p >> self.shift] as usize;
        // `ends[255] = n + 1 > p`, so the scan stops at a valid symbol (`& 255` only drops the bound check).
        while self.ends[c & 255] as usize <= p {
            c += 1;
        }
        c as u8
    }
}

/// Slow path of the first-symbol lookup: the first symbol `>= c` whose end lies past row `p`.
#[cold]
#[inline(never)]
fn scan_symbol(ends: &[u32; ALPHABET_SIZE], mut c: usize, p: usize) -> u8 {
    // `ends[255] = n + 1 > p`, so the scan stops at a valid symbol (`& 255` only drops the bound check).
    while ends[c & 255] as usize <= p {
        c += 1;
    }
    c as u8
}

/// Fills `first` (resized to `(n >> shift) + 1` cells) and returns the lookup.
fn first_symbols<'a>(first: &'a mut Vec<u8>, bucket1: &[u32; ALPHABET_SIZE], n: usize) -> FirstSymbols<'a> {
    let mut shift = 0u32;
    while (n >> shift) >= (1usize << UNBWT_FIRST_SYMBOLS) {
        shift += 1;
    }
    let cells = (n >> shift) + 1;
    let mut ends = [0u32; ALPHABET_SIZE];
    ends[..ALPHABET_SIZE - 1].copy_from_slice(&bucket1[1..]);
    ends[ALPHABET_SIZE - 1] = (n + 1) as u32;
    first.resize(cells, 0);
    let mut c = 0usize;
    while ends[c] <= 1 {
        c += 1;
    }
    let mut j = 0usize;
    while j < cells {
        let e = ((((ends[c] - 1) as usize) >> shift) + 1).min(cells);
        if e > j {
            first[j..e].fill(c as u8);
            j = e;
        }
        c += 1;
    }
    FirstSymbols { first, ends, shift }
}

/// One decoding slot of [`decode_chains_rows`] (`LIBSAIS_UNBWT_SLOT`).
#[derive(Clone, Copy)]
struct RowSlot {
    p: usize,
    chain: usize,
    chunk: usize,
    length: isize,
    out: *mut u8,
    end: *mut u8,
}

/// Draws chain and chunk numbers: a plain counter for one worker, a shared atomic one for several
/// (`libsais_unbwt_take`).
trait Take {
    fn take(&mut self) -> usize;
}

/// Counter of a single-threaded decode.
struct Local(usize);

impl Take for Local {
    #[inline(always)]
    fn take(&mut self) -> usize {
        self.0 += 1;
        self.0 - 1
    }
}

/// Counter shared by the workers of a multi-threaded decode.
struct Shared<'a>(&'a AtomicUsize);

impl Take for Shared<'_> {
    #[inline(always)]
    fn take(&mut self) -> usize {
        self.0.fetch_add(1, Ordering::Relaxed)
    }
}

/// Chain and chunk pools of one decode worker. Every chain record, chunk and `links[chunk]` entry
/// has exactly one writer: the worker that drew it.
struct RowDecoder<'a, const CHUNK: usize, K: Take> {
    p: *const u32,
    first: &'a FirstSymbols<'a>,
    chains: *mut Chain,
    chains_count: usize,
    chains_taken: K,
    u: *mut u8,
    slack: *mut u8,
    u_chunks: usize,
    links: *mut u32,
    chunks_count: usize,
    chunks_taken: K,
}

impl<const CHUNK: usize, K: Take> RowDecoder<'_, CHUNK, K> {
    #[inline(always)]
    fn take_chain(&mut self) -> usize {
        self.chains_taken.take()
    }

    /// Points `slot` at a fresh chunk (`false` once the pool is exhausted).
    #[inline(always)]
    fn take_chunk(&mut self, slot: &mut RowSlot) -> bool {
        let chunk = self.chunks_taken.take();
        if chunk >= self.chunks_count {
            return false;
        }
        let base = if chunk < self.u_chunks {
            self.u.wrapping_add(chunk * CHUNK)
        } else {
            self.slack.wrapping_add((chunk - self.u_chunks) * CHUNK)
        };
        slot.chunk = chunk;
        slot.out = base;
        slot.end = base.wrapping_add(CHUNK);
        true
    }

    /// Moves `slot` from its full chunk to a fresh one and links the two.
    ///
    /// # Safety
    /// `slot.chunk < chunks_count`.
    #[inline(always)]
    unsafe fn next_chunk(&mut self, slot: &mut RowSlot) -> bool {
        let old = slot.chunk;
        if !self.take_chunk(slot) {
            return false;
        }
        // SAFETY: caller contract; `links` has `chunks_count` entries.
        unsafe { *self.links.add(old) = slot.chunk as u32 };
        slot.length += CHUNK as isize;
        true
    }

    /// Starts chain `slot.chain` at `slot.out` and writes its first two bytes.
    ///
    /// # Safety
    /// `slot.chain < chains_count` and the slot's chunk has at least 2 bytes left.
    #[inline(always)]
    unsafe fn start_chain(&mut self, slot: &mut RowSlot) {
        // SAFETY: caller contract; `row <= n` and `next >> 8 <= n` (unmarked `P` entry).
        unsafe {
            let chain = &mut *self.chains.add(slot.chain);
            let offset = CHUNK - slot.end.offset_from(slot.out) as usize;
            chain.chunk = slot.chunk as u32;
            chain.offset = offset as u32;
            slot.length = -(offset as isize);
            let q = chain.next as usize;
            *slot.out = self.first.get(chain.row as usize);
            *slot.out.add(1) = q as u8;
            slot.out = slot.out.add(2);
            slot.p = q >> 8;
        }
    }

    /// Ends the chain of `slot` (its output stops at `slot.out`) at the marked entry `q`.
    ///
    /// # Safety
    /// `slot.chain < chains_count`.
    #[inline(always)]
    unsafe fn finish_chain(&mut self, slot: &RowSlot, q: u32) {
        // SAFETY: caller contract.
        unsafe {
            let chain = &mut *self.chains.add(slot.chain);
            chain.successor = q ^ UNBWT_MARK;
            chain.length = (slot.length + (CHUNK as isize - slot.end.offset_from(slot.out))) as u32;
        }
    }
}

/// Symbol-rows chain decode of one worker (`libsais_unbwt_decode_chains_symbol_rows[_small]`).
/// Returns `false` if the chunk pool ran out.
///
/// # Safety
/// `P[0..=n]` must hold the symbol-rows `biPSI` with every chain row / LF marked, and `d` must
/// describe `chains_count` chain records plus `chunks_count` chunks of `CHUNK` bytes.
#[inline(never)]
unsafe fn decode_chains_rows<const CHUNK: usize, K: Take>(d: &mut RowDecoder<'_, CHUNK, K>) -> bool {
    const SLOTS: usize = UNBWT_CHAINS;
    let empty = RowSlot { p: 0, chain: 0, chunk: 0, length: 0, out: std::ptr::null_mut(), end: std::ptr::null_mut() };
    let mut slots = [empty; SLOTS];
    let pptr = d.p;
    let mut active = 0usize;
    // The first-symbol lookup lives in locals: the output byte stores (raw `*mut u8`) may alias any
    // heap memory, which would force a reload of every table field after each store.
    let first = d.first.first;
    let fs_shift = d.first.shift;
    let ends = d.first.ends;
    let sym = |p: usize| -> u8 {
        // Same scan as `FirstSymbols::get`; `p <= n`, so `p >> fs_shift < first.len()`.
        // SAFETY: see above.
        let c = unsafe { *first.get_unchecked(p >> fs_shift) } as usize;
        if ends[c] as usize <= p {
            // Rare: the cell spans a symbol boundary (kept out of line to spare registers).
            return scan_symbol(&ends, c + 1, p);
        }
        c as u8
    };

    // SAFETY: every `p` is a row `<= n` (chain rows and unmarked entries `>> 8`), every write
    // stays inside the slot's current chunk (`room` / `end` bound it), and chain / chunk indices
    // come from the pools.
    unsafe {
        while active < SLOTS {
            let chain = d.take_chain();
            if chain >= d.chains_count {
                break;
            }
            let slot = &mut slots[active];
            if !d.take_chunk(slot) {
                return false;
            }
            slot.chain = chain;
            d.start_chain(slot);
            active += 1;
        }

        while active == SLOTS {
            let mut room = usize::MAX;
            for slot in &slots {
                room = room.min(slot.end.offset_from(slot.out) as usize);
            }

            // Walk the slots by pointer (like C): an index walk costs a multiply and a spilled
            // register per step in this register-starved loop. The opaque base keeps LLVM from
            // folding it back into a stack offset, which costs an extra address add per step
            // (cachegrind: -4% instructions in this loop).
            let base = std::hint::black_box(slots.as_mut_ptr());
            let stop = base.add(SLOTS);
            let mut offset = 0usize;
            'steps: while offset < room {
                let mut sp = base;
                while sp != stop {
                    let slot = &mut *sp;
                    let p = slot.p;
                    let q = *pptr.add(p);
                    if q & UNBWT_MARK == 0 {
                        let next = (q >> 8) as usize;
                        prefetch_read(pptr.wrapping_add(next));
                        // Symbol then low byte of the next row, as one 2-byte store.
                        (slot.out.add(offset) as *mut u16).write_unaligned(u16::from_le_bytes([sym(p), q as u8]));
                        slot.p = next;
                    } else {
                        // One step in thousands: keep its registers out of the hot path.
                        std::hint::cold_path();
                        slot.out = slot.out.add(offset);
                        d.finish_chain(slot, q);
                        let chain = d.take_chain();
                        if chain >= d.chains_count {
                            let s = sp.offset_from(base) as usize;
                            for o in 0..SLOTS {
                                if o != s {
                                    let other = &mut *base.add(o);
                                    other.out = other.out.add(offset + if o < s { 2 } else { 0 });
                                }
                            }
                            active -= 1;
                            if s != active {
                                *sp = *base.add(active);
                            }
                            break 'steps;
                        }
                        slot.chain = chain;
                        d.start_chain(slot);
                        slot.out = slot.out.sub(offset + 2);
                    }
                    sp = sp.add(1);
                }
                offset += 2;
            }

            if active == SLOTS {
                for slot in &mut slots {
                    slot.out = slot.out.add(room);
                }
            }
            for slot in slots.iter_mut().take(active) {
                if slot.out == slot.end && !d.next_chunk(slot) {
                    return false;
                }
            }
        }

        while active > 0 {
            let mut s = 0usize;
            while s < active {
                let slot = &mut slots[s];
                let p = slot.p;
                let q = *pptr.add(p);
                if q & UNBWT_MARK == 0 {
                    let next = (q >> 8) as usize;
                    prefetch_read(pptr.wrapping_add(next));
                    *slot.out = sym(p);
                    *slot.out.add(1) = q as u8;
                    slot.out = slot.out.add(2);
                    slot.p = next;
                } else {
                    d.finish_chain(slot, q);
                    let chain = d.take_chain();
                    if chain >= d.chains_count {
                        active -= 1;
                        if s != active {
                            slots[s] = slots[active];
                        }
                        continue;
                    }
                    slot.chain = chain;
                    d.start_chain(slot);
                }
                if slot.out == slot.end && !d.next_chunk(slot) {
                    return false;
                }
                s += 1;
            }
        }
    }
    true
}

/// Inverse BWT for `65536 <= n <= 8 MiB` (`libsais_unbwt_init_single` / `_init_parallel` with
/// symbol rows + `libsais_unbwt_decode_split`), on `threads` workers (one below 256 KiB). `p` must
/// hold at least `n + 1` entries. Every thread count gives the same bytes, also on input that is
/// not a valid BWT, because the setup builds the same `P` and the same landmark chains.
#[allow(clippy::too_many_arguments)]
pub(super) fn unbwt_symbol_rows(
    ctx: &mut Context,
    t: &[u8],
    u: &mut [u8],
    p: &mut [u32],
    freq: Option<&[i32; ALPHABET_SIZE]>,
    index: usize,
    threads: usize,
    sp: &mut Span,
) -> Result<(), Error> {
    let n = t.len();
    debug_assert!(n > UNBWT_PACKED_MAX_SIZE && n <= UNBWT_SYMBOL_ROWS_MAX_SIZE && (1..=n).contains(&index));
    debug_assert!(threads == 1 || n > UNBWT_SMALL_CHUNKS_MAX_SIZE);
    let p = &mut p[..=n];
    let lastc = t[0] as usize;

    // 1-2. Symbol and bigram histograms (exact, or `freq` proven equal to them).
    let counts = if threads > 1 { par_count(ctx, t, freq, index, threads, sp)? } else { single_count(ctx, t, p, freq, index, sp)? };
    let (sym_start, sym_end) = (counts.sym_start, counts.sym_end);
    p[counts.bucket1[lastc] as usize] = 0;
    // Initialize sentinel row 0 so malformed cycles cannot read stale work data.
    p[0] = ((index as u32) << 8) | t[0] as u32;
    bigram_starts(&mut ctx.bucket2, lastc, sym_start, sym_end);
    sp.phase("bigram");

    // 3. Landmarks every `n >> 8` rows (at most 4096) and the symbol-rows `biPSI`.
    let chain_marks = (n >> 8).min(UNBWT_CHAIN_MARKS);
    let mut marks_shift = 0u32;
    while (n >> (marks_shift + 1)) >= chain_marks {
        marks_shift += 1;
    }
    let marks_len = (n >> marks_shift) + 2;
    ctx.marks.resize(marks_len, 0);
    let marks = Some((SyncPtr(ctx.marks.as_mut_ptr()), marks_shift, 0));
    if threads > 1 {
        // SAFETY: `par_count` filled the block tables and `bucket2` holds the global starts;
        // `p` has `n + 1` entries and `marks` `(n >> marks_shift) + 2`.
        unsafe { par_build_bipsi::<true>(ctx, t, SyncPtr(p.as_mut_ptr()), index, threads, counts.window(), marks) };
    } else {
        // SAFETY: exact histograms make `bucket1` / `bucket2` the counting-sort starts, `p` has
        // `n + 1` entries and `marks` `(n >> marks_shift) + 2`.
        unsafe { build_bipsi_and_marks::<true>(t, SyncPtr(p.as_mut_ptr()), &counts.bucket1, &mut ctx.bucket2, index, (0, n), marks) };
    }

    let first = first_symbols(&mut ctx.first_symbols, &counts.bucket1, n);
    sp.phase("bipsi");
    let decoded = if n <= UNBWT_SMALL_CHUNKS_MAX_SIZE {
        // Below 256 KiB the slack chunks and links live in the bigram table (C `decode_in_tables`).
        let pool = ChunkPool { slack: &mut ctx.slack, links: &mut ctx.links, tables: Some(&mut ctx.bucket2[..]) };
        decode_split_rows::<UNBWT_CHUNK_SIZE_SMALL>(t, u, p, index, &ctx.marks, marks_shift, &first, pool, threads, sp)
    } else {
        let pool = ChunkPool { slack: &mut ctx.slack, links: &mut ctx.links, tables: None };
        decode_split_rows::<UNBWT_CHUNK_SIZE>(t, u, p, index, &ctx.marks, marks_shift, &first, pool, threads, sp)
    };
    if !decoded {
        // Rebuild the classic `biPSI` (`P` now holds marks and symbol rows) and decode one chain.
        fallback_single_chain(ctx, t, u, p, &counts, index);
        sp.phase("fallback");
    }
    Ok(())
}

/// Slack chunks and chunk links of one chain decode.
struct ChunkPool<'a> {
    slack: &'a mut Vec<u8>,
    links: &'a mut Vec<u32>,
    /// The bigram table, unused by the symbol-rows decode once the `biPSI` is built: when it is
    /// given and large enough, the slack and links live in it and nothing is allocated (the
    /// fallback re-zeroes and rebuilds its window rows, the only rows any path reads).
    tables: Option<&'a mut [u32]>,
}

/// Splits the cycle into landmark chains, decodes them, and reassembles the output
/// (`libsais_unbwt_decode_split`). Returns `false` (with `P` partially marked) when the chains
/// do not link into one cycle or the chunk pool runs out; the caller then re-decodes.
#[allow(clippy::too_many_arguments)]
fn decode_split_rows<const CHUNK: usize>(
    t: &[u8],
    u: &mut [u8],
    p: &mut [u32],
    index: usize,
    marks: &[u32],
    marks_shift: u32,
    first: &FirstSymbols<'_>,
    pool: ChunkPool<'_>,
    threads: usize,
    sp: &mut Span,
) -> bool {
    let n = t.len();
    let end = 0usize;
    let end_lf = marks[0] as usize;
    if end_lf == 0 || end_lf > n {
        return false;
    }

    let mut chains: Vec<Chain> = Vec::with_capacity(marks_len_hint(n, marks_shift));
    chains.push(Chain { row: index as u32, next: p[index], successor: u32::MAX, ..Chain::default() });
    for (m, &lf_raw) in marks.iter().enumerate().take((n >> marks_shift) + 1) {
        let row = mark_row(m, marks_shift, end);
        if row <= n && row != 0 && row != index && row != end_lf {
            let lf = lf_raw as usize;
            if lf != index && lf <= n && mark_row(lf >> marks_shift, marks_shift, end) != lf {
                chains.push(Chain { row: row as u32, lf: lf as u32, successor: u32::MAX, ..Chain::default() });
            }
        }
    }
    let count = chains.len();
    for (c, ch) in chains.iter_mut().enumerate().skip(1) {
        let (row, lf) = (ch.row as usize, ch.lf as usize);
        ch.next = p[row];
        ch.lf_next = p[lf];
        ch.gap = t[row - usize::from(row > index)];
        p[row] = UNBWT_MARK | ((c as u32) << 1);
        p[lf] = UNBWT_MARK | ((c as u32) << 1) | 1;
    }
    chains.push(Chain { gap: t[0], ..Chain::default() });
    p[index] = UNBWT_MARK;
    p[end] = UNBWT_MARK | ((count as u32) << 1);
    p[end_lf] = UNBWT_MARK | ((count as u32) << 1) | 1;

    // Same pool as C: the chains write at most `n` bytes and a chunk is only left when full, so
    // at most `u_chunks` chunks fill up and every worker holds at most `UNBWT_CHAINS` others.
    let u_chunks = n / CHUNK;
    let chunks_count = u_chunks + UNBWT_CHAINS * threads;
    let slack_len = UNBWT_CHAINS * threads * CHUNK;
    let (slack, links): (&mut [u8], &mut [u32]) = match pool.tables {
        Some(tables) if slack_len.div_ceil(4) + chunks_count <= tables.len() => {
            let (s, l) = tables.split_at_mut(slack_len.div_ceil(4));
            // SAFETY: initialised `u32` memory viewed as bytes (no alignment or validity
            // requirement), exclusively borrowed for the rest of this call.
            (unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, slack_len) }, &mut l[..chunks_count])
        }
        _ => {
            grow_chunk_pool(pool.slack, slack_len);
            pool.links.resize(chunks_count, 0);
            (&mut pool.slack[..slack_len], &mut pool.links[..chunks_count])
        }
    };
    sp.num("chains", count as u64);
    sp.phase("chains");
    let (pp, cp, up, sl, lp) =
        (SyncPtr(p.as_mut_ptr()), SyncPtr(chains.as_mut_ptr()), SyncPtr(u.as_mut_ptr()), SyncPtr(slack.as_mut_ptr()), SyncPtr(links.as_mut_ptr()));
    let decoded = if threads > 1 {
        let (chains_taken, chunks_taken, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        let mut workers = vec![(); threads];
        par_each(&mut workers, |_, _| {
            let mut dec = RowDecoder::<CHUNK, Shared<'_>> {
                p: pp.get(),
                first,
                chains: cp.get(),
                chains_count: count,
                chains_taken: Shared(&chains_taken),
                u: up.get(),
                slack: sl.get(),
                u_chunks,
                links: lp.get(),
                chunks_count,
                chunks_taken: Shared(&chunks_taken),
            };
            // SAFETY: as below; the shared counters hand every chain and chunk to one worker.
            if !unsafe { decode_chains_rows(&mut dec) } {
                failed.store(true, Ordering::Relaxed);
            }
        });
        !failed.load(Ordering::Relaxed)
    } else {
        let mut dec = RowDecoder::<CHUNK, Local> {
            p: pp.get(),
            first,
            chains: cp.get(),
            chains_count: count,
            chains_taken: Local(0),
            u: up.get(),
            slack: sl.get(),
            u_chunks,
            links: lp.get(),
            chunks_count,
            chunks_taken: Local(0),
        };
        // SAFETY: `P` is the complete symbol-rows `biPSI` with chains marked above; `out` holds
        // `u_chunks` chunks and `slack` the other `UNBWT_CHAINS * threads`, `links` `chunks_count`.
        unsafe { decode_chains_rows(&mut dec) }
    };
    sp.phase("decode");
    if !decoded {
        return false;
    }

    // Link the chains in text order; they must cover one cycle of at most `n` bytes.
    let mut position = 0usize;
    let mut linked = 0usize;
    let mut c = 0usize;
    for ch in &mut chains[..count] {
        ch.position = n as u32;
    }
    while c < count && linked < count && position <= n && (chains[c].length as usize) <= n - position {
        chains[c].position = position as u32;
        let succ = chains[c].successor;
        position += chains[c].length as usize + (succ & 1) as usize;
        c = (succ >> 1) as usize;
        linked += 1;
    }
    if c != count || position == 0 || position > n {
        return false;
    }

    // Reassemble into `P`'s bytes (`4 * (n + 1) >= n`), replicate a period, copy to `out`.
    let scratch = SyncPtr(p.as_mut_ptr() as *mut u8);
    let (u_all, slack, links, chains) = (&*u, &slack[..], &links[..], &chains[..]);
    let copy_chains = |lo: usize, hi: usize| {
        for ch in &chains[lo..hi] {
            let pos = ch.position as usize;
            if pos >= position {
                continue;
            }
            let (mut dst, mut chunk, mut offset, mut len) = (pos, ch.chunk as usize, ch.offset as usize, ch.length as usize);
            while len > 0 {
                let take = (CHUNK - offset).min(len);
                let src = if chunk < u_chunks {
                    &u_all[chunk * CHUNK + offset..chunk * CHUNK + offset + take]
                } else {
                    let base = (chunk - u_chunks) * CHUNK + offset;
                    &slack[base..base + take]
                };
                // SAFETY: linked chains cover disjoint ranges of `[0, position)` with
                // `position <= n`, inside the `4 * (n + 1)` bytes of `P` (disjoint from `out`).
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), scratch.get().add(dst), take) };
                dst += take;
                len -= take;
                offset = 0;
                if len > 0 {
                    chunk = links[chunk] as usize;
                }
            }
            if ch.successor & 1 != 0 {
                // SAFETY: the gap byte closes this chain's own range (`dst < position`).
                unsafe { *scratch.get().add(dst) = chains[(ch.successor >> 1) as usize].gap };
            }
        }
    };
    if threads > 1 {
        let mut workers = vec![(); threads];
        par_each(&mut workers, |w, _| {
            let (lo, hi) = block_range(count, threads, w);
            copy_chains(lo, hi);
        });
    } else {
        copy_chains(0, count);
    }
    // SAFETY: `P` is exclusively borrowed, no longer read as `biPSI`, and holds `4 * (n + 1)` bytes.
    let scratch: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(scratch.get(), n + 1) };
    let mut filled = position;
    while filled < n {
        let take = filled.min(n - filled);
        scratch.copy_within(0..take, filled);
        filled += take;
    }
    if threads > 1 {
        let step = n.div_ceil(threads);
        let scratch = &*scratch;
        let mut parts: Vec<&mut [u8]> = u[..n].chunks_mut(step).collect();
        par_each(&mut parts, |w, part| part.copy_from_slice(&scratch[w * step..w * step + part.len()]));
    } else {
        u[..n].copy_from_slice(&scratch[..n]);
    }
    sp.phase("reassemble");
    true
}

#[inline]
fn marks_len_hint(n: usize, marks_shift: u32) -> usize {
    (n >> marks_shift) + 3
}

/// Classic `biPSI` + `fastbits` setup followed by the exact single-chain decoder, used when the
/// symbol-rows chains do not form one cycle (`libsais_unbwt_core` fallback).
fn fallback_single_chain(ctx: &mut Context, t: &[u8], u: &mut [u8], p: &mut [u32], counts: &Counts, index: usize) {
    let n = t.len();
    let lastc = t[0] as usize;
    let Counts { count1, bucket1, sym_start, sym_end } = counts;
    let (sym_start, sym_end) = (*sym_start, *sym_end);
    let (w_lo, w_hi) = counts.window();
    ctx.bucket2[w_lo..w_hi].fill(0);
    for c in 0..ALPHABET_SIZE {
        if count1[c] != 0 {
            bigram_row(t, &mut ctx.bucket2[(c << 8)..((c + 1) << 8)], bucket1[c] as usize, count1[c] as usize, index);
        }
    }
    transpose_bucket2(&mut ctx.bucket2, sym_start, sym_end);
    p[bucket1[lastc] as usize] = 0;
    // Row 0 is only visited on malformed BWTs whose cycle enters row 0 early;
    // clear any UNBWT_MARK left by decode_split_rows so decode_single_chain stays in bounds.
    p[0] = index as u32;

    let mut shift = 0u32;
    while (n >> shift) > (1usize << super::UNBWT_FASTBITS) {
        shift += 1;
    }
    ctx.fastbits.resize((n >> shift) + 1, 0);
    let mut v = prefix_bigrams_and_fastbits(&mut ctx.bucket2, &mut ctx.fastbits, lastc, shift, sym_start, sym_end);
    while v < ctx.fastbits.len() {
        ctx.fastbits[v] = (w_hi - 1) as u16;
        v += 1;
    }
    // SAFETY: the histograms were proven exact by the caller; `p` has `n + 1` entries.
    unsafe {
        build_bipsi_and_marks::<false>(t, SyncPtr(p.as_mut_ptr()), bucket1, &mut ctx.bucket2, index, (0, n), None);
    }
    if (ctx.bucket2[w_hi - 1] as usize) <= n {
        ctx.bucket2[w_hi - 1] = (n + 1) as u32;
    }
    decode_single_chain(u, p, &ctx.bucket2, &ctx.fastbits, shift, index, t[0]);
}
