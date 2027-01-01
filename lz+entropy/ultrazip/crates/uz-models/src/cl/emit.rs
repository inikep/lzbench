//! Emission of one coded block: literals, sequence streams, and the literal-only retry.

use super::*;

/// A block whose matches average this many bytes or fewer is also coded without any match,
/// and the smaller coding is kept. Matches that short barely pay for their token and
/// offset; in noise-like data (audio or image residuals) they cost more than the literals
/// they replace, and the prices of the optimal parser do not leave that state by themselves.
// Measured at level 6, 256 KiB blocks: on raw x-ray the blocks that gain average 1.4 bytes
// per match or less and give 1.7 % of the file, with a plain entropy 1.5 times their coded
// size; on enwik8 and mozilla no block gains, and 4 blocks of 218 average 4 or less.
const LITERAL_ONLY_MAX_MATCH: usize = 4;

/// Bytes in front of the streams of a coded block: its length, its mode, the stream size.
const CODED_BLOCK_HEADER: usize = 9;
/// Bytes in front of a raw block: its length and its mode.
const RAW_BLOCK_HEADER: usize = 5;

/// Step 1 of a block of levels 6 to 9 (and mode 1 fallbacks): its literals go to `bb.lits`, with their sub-literals,
/// previous bytes and positions. Returns the counts of the previous bytes.
fn gather_literals(
    chunk_src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    bb: &mut BlockBuffers,
) -> [u32; 256] {
    bb.lits.clear();
    let mut prev_cnt = [0u32; 256];
    bb.lits_sub.clear();
    bb.lit_prev.clear();
    bb.lit_pos4.clear();
    let mut rep = *init_rep;
    let mut pos = blk_start;
    let mut push_lits = |count: u32, pos: &mut usize, rep0: u32| {
        if count == 0 {
            return;
        }
        let r0 = rep0 as usize;
        for _ in 0..count {
            let p = *pos;
            let c = chunk_src[p];
            let prev = if p > 0 { chunk_src[p - 1] } else { 0 };
            let prev2 = if p > 1 { chunk_src[p - 2] } else { 0 };
            let ref_b = if p >= r0 { chunk_src[p - r0] } else { 0 };
            bb.lits.push(c);
            bb.lits_sub.push(c.wrapping_sub(ref_b));
            bb.lit_prev.push(prev);
            bb.lit_pos4.push(((p & 3) as u8) | (PREV2_CLS4[prev2 as usize] << 2));
            prev_cnt[prev as usize] += 1;
            *pos = p + 1;
        }
    };
    for s in seqs {
        push_lits(s.ll, &mut pos, rep[0]);
        if s.ml >= 2 {
            apply_rep_update(&mut rep, s.off_type(), s.off());
        }
        pos += s.ml as usize;
    }
    push_lits(last_ll, &mut pos, rep[0]);
    prev_cnt
}

/// Bytes an order-0 coder would take for `raw`, estimated from one 32-byte line in every `step`
/// bytes.
fn sampled_order0_bytes(raw: &[u8], step: usize) -> usize {
    // Four counters in turn: the same byte twice in a row waits for its own last count.
    let mut turns = [[0u32; 256]; 4];
    let mut total = 0u32;
    for line in raw.chunks(step) {
        let line = &line[..line.len().min(32)];
        let (quads, rest) = line.as_chunks::<4>();
        for four in quads.iter().map(|quad| &quad[..]).chain([rest]) {
            for (counts, &b) in turns.iter_mut().zip(four) {
                counts[usize::from(b)] += 1;
            }
        }
        total += line.len() as u32;
    }
    let log = &*COUNT_LOG;
    let mut sum_cl = 0.0f64;
    for s in 0..256 {
        let c: u32 = turns.iter().map(|counts| counts[s]).sum();
        if c != 0 {
            sum_cl += log.get(c as usize).copied().unwrap_or_else(|| {
                let cf = f64::from(c);
                cf * cf.log2()
            });
        }
    }
    let sampled = f64::from(total.max(1));
    let bits = sampled * sampled.log2() - sum_cl;
    (bits / 8.0 * (raw.len() as f64 / sampled)) as usize
}

/// Appends one block to `out`: coded when that is shorter than the block, raw otherwise.
/// Returns whether it is coded.
fn write_block(out: &mut Vec<u8>, raw: &[u8], coded: &[u8]) -> bool {
    put_u32(out, raw.len() as u32);
    if coded.len() < raw.len() {
        out.push(1);
        put_u32(out, coded.len() as u32);
        out.extend_from_slice(coded);
        true
    } else {
        out.push(0);
        out.extend_from_slice(raw);
        false
    }
}

/// First number of literals the token leaves to a slot.
const LL_IN_TOKEN: u32 = 3;
/// The same for a match length, counted from 2.
const ML_IN_TOKEN: u32 = 11;

/// What the two lengths of a sequence put in the streams.
#[derive(Clone, Copy)]
struct LenCodes {
    /// Raw bits, those of the literals first.
    extra: u32,
    /// How many there are.
    bits: u8,
    /// The token of a sequence with offset type 0.
    token: u8,
    /// Slots, for the lengths the token leaves to them.
    ll_slot: u8,
    ml_slot: u8,
}

impl LenCodes {
    /// For `ll` literals and a match of `ml + 2` bytes.
    const fn new(ll: u32, ml: u32) -> Self {
        /// Part of the token, slot, number of raw bits, raw bits. Slots are those of `len_to_slot`.
        const fn code(len: u32, in_token: u32) -> (u32, u32, u32, u32) {
            if len < in_token {
                return (len, 0, 0, 0);
            }
            let v = len - in_token;
            if v < 8 {
                return (in_token, v, 0, 0);
            }
            let bits = (v - 4).ilog2() - 1;
            let slot = 2 * bits + ((v - 4) >> bits) + 4;
            (in_token, slot, bits, v - LEN_TABLES.base[slot as usize])
        }
        let (ll_token, ll_slot, ll_bits, ll_extra) = code(ll, LL_IN_TOKEN);
        let (ml_token, ml_slot, ml_bits, ml_extra) = code(ml, ML_IN_TOKEN);
        Self {
            extra: ll_extra | ml_extra << ll_bits,
            bits: (ll_bits + ml_bits) as u8,
            token: (4 * ml_token + ll_token) as u8,
            ll_slot: ll_slot as u8,
            ml_slot: ml_slot as u8,
        }
    }
}

/// `LenCodes::new(ll, ml)` at `[ml][ll]`, for the lengths of most sequences.
static LEN_CODES: [[LenCodes; 16]; 64] = {
    let mut codes = [[LenCodes::new(0, 0); 16]; 64];
    let mut i = 0;
    while i < 16 * 64 {
        codes[i / 16][i % 16] = LenCodes::new(i as u32 % 16, i as u32 / 16);
        i += 1;
    }
    codes
};

/// Offset type of a match at a new offset. The types below it repeat one of the last four.
pub(super) const NEW_OFFSET: u32 = 4;

/// Step 1 of a block of mode 1 at levels 1 to 4: each sequence of its parse goes straight into the
/// streams.
///
/// What gives them owns the sink until the end. Its pointers stay in registers that way, where
/// behind a reference each of them would be stored again after every byte.
pub(super) struct SeqSink<'a> {
    bb: &'a mut BlockBuffers,
    lits: *mut u8,
    tokens: *mut u8,
    off_slots: [*mut u8; 4],
    extra_ll: *mut u8,
    extra_ml: *mut u8,
    extra_bits: *mut u8,
    /// Raw bits that wait for the end of their byte: 7 at most between two sequences.
    acc: u64,
    n_bits: u32,
}

impl<'a> SeqSink<'a> {
    /// Empties the streams of `bb` and makes room for those of a block of `blk` bytes.
    pub(super) fn new(bb: &'a mut BlockBuffers, blk: usize) -> Self {
        bb.clear_seq_streams();
        bb.lits.clear();
        bb.reserve(&BlockLimits::fast(blk));
        Self {
            lits: bb.lits.as_mut_ptr(),
            tokens: bb.tokens.as_mut_ptr(),
            off_slots: bb.off_slots.each_mut().map(|slots| slots.as_mut_ptr()),
            extra_ll: bb.extra_ll.as_mut_ptr(),
            extra_ml: bb.extra_ml.as_mut_ptr(),
            extra_bits: bb.extra_bits.buf.as_mut_ptr(),
            acc: 0,
            n_bits: 0,
            bb,
        }
    }

    /// Whether all that a sequence with `ll` literals may write fits in the buffers.
    fn has_room(&self, ll: usize) -> bool {
        let fits = |v: &Vec<u8>, end: *mut u8, n: usize| end as usize - v.as_ptr() as usize + n <= v.capacity();
        fits(&self.bb.lits, self.lits, ll.max(16))
            && fits(&self.bb.tokens, self.tokens, 1)
            && self.bb.off_slots.iter().zip(self.off_slots).all(|(v, end)| fits(v, end, 1))
            && fits(&self.bb.extra_ll, self.extra_ll, 1)
            && fits(&self.bb.extra_ml, self.extra_ml, 1)
            && fits(&self.bb.extra_bits.buf, self.extra_bits, 4 + 8)
    }

    /// Adds the `n` low bits of `v`, which has no other, to the raw bits.
    ///
    /// # Safety
    /// `n <= 57`, and 8 bytes can be written at `self.extra_bits`.
    #[inline(always)]
    unsafe fn put_bits(&mut self, v: u64, n: u32) {
        self.acc |= v << self.n_bits;
        // SAFETY: the caller grants the 8 bytes, and the end moves by 8 at most.
        unsafe {
            self.extra_bits.cast::<[u8; 8]>().write_unaligned(self.acc.to_le_bytes());
            let n = self.n_bits + n;
            self.extra_bits = self.extra_bits.add((n / 8) as usize);
            self.acc >>= n & !7;
            self.n_bits = n % 8;
        }
    }

    /// Puts all of a sequence but its offset. The raw bits of the codes returned come next.
    ///
    /// # Safety
    /// That of [`Self::push_new`] and [`Self::push_rep`].
    #[inline(always)]
    unsafe fn push_lens(&mut self, from: *const u8, ll: usize, ml: usize, off_type: u32) -> LenCodes {
        // Two lengths in a block of this size have 31 raw bits at most.
        const { assert!(FAST_BLOCK_SIZE <= 256 << 10) };
        debug_assert!(ll + ml + 2 <= FAST_BLOCK_SIZE && self.has_room(ll));
        // SAFETY: the sequence lies in the block, and so do the 16 bytes at `from`. The sequences
        // before it put a literal, half a token, a quarter of a slot of any kind and 25 / 4 raw
        // bits at most per byte they span, which `BlockLimits::fast` counts for the whole block.
        // They end 16 bytes before its end or earlier. What is left takes the literals, 16 bytes
        // or `ll`, one byte in each other stream, and 12 bytes of raw bits: the 7 that wait and
        // the 31 of the lengths, then the 8 bytes `push_new` writes after them.
        unsafe {
            // Most runs of literals are short: 16 bytes are copied whatever the length.
            let lits = self.lits;
            let copy16 = |at: usize| {
                let bytes = from.add(at).cast::<[u8; 16]>().read_unaligned();
                lits.add(at).cast::<[u8; 16]>().write_unaligned(bytes);
            };
            let codes = if ll < 16 && ml < 64 {
                copy16(0);
                LEN_CODES[ml][ll]
            } else {
                if ll <= 32 {
                    copy16(0);
                    copy16(ll.saturating_sub(16));
                } else {
                    lits.copy_from_nonoverlapping(from, ll);
                }
                let codes = LenCodes::new(ll as u32, ml as u32);
                self.put_bits(u64::from(codes.extra), u32::from(codes.bits));
                LenCodes { extra: 0, bits: 0, ..codes }
            };
            self.lits = lits.add(ll);
            *self.tokens = off_type as u8 * 48 + codes.token;
            self.tokens = self.tokens.add(1);
            // Slots are written in any case and stay when they count, which saves the branches
            // that data decides at random.
            *self.extra_ll = codes.ll_slot;
            self.extra_ll = self.extra_ll.add(usize::from(ll >= LL_IN_TOKEN as usize));
            *self.extra_ml = codes.ml_slot;
            self.extra_ml = self.extra_ml.add(usize::from(ml >= ML_IN_TOKEN as usize));
            codes
        }
    }

    /// Adds `ll` literals, those at `from`, and a match of `ml + 2` bytes at the new offset `off`.
    ///
    /// # Safety
    /// The sequences given to the sink follow each other in its block, whose bytes `from` points
    /// to. Each one starts 16 bytes before the end of the block or earlier, and one with a new
    /// offset spans 4 bytes or more. `off` is 1 to `1 << 27`.
    #[inline(always)]
    pub(super) unsafe fn push_new(&mut self, from: *const u8, ll: usize, ml: usize, off: u32) {
        debug_assert!((1..=1 << 27).contains(&off) && ll + ml >= 2);
        // SAFETY: the same contract. The raw bits have the room `push_lens` counts, for 6 of two
        // short lengths and 25 of the offset at most.
        unsafe {
            let codes = self.push_lens(from, ll, ml, NEW_OFFSET);
            // As `offset_to_slot`.
            let d = off - 1;
            let bits = (d | 2).ilog2() - 1;
            let slots = &mut self.off_slots[ml.min(3)];
            **slots = (2 * bits + (d >> bits)) as u8;
            *slots = slots.add(1);
            let off_extra = d & ((1 << bits) - 1);
            let extra = u64::from(codes.extra) | u64::from(off_extra) << codes.bits;
            self.put_bits(extra, u32::from(codes.bits) + bits);
        }
    }

    /// The same at the repeated offset number `off_type`, below [`NEW_OFFSET`].
    ///
    /// # Safety
    /// That of [`Self::push_new`], less what it asks of new offsets.
    #[inline(always)]
    pub(super) unsafe fn push_rep(&mut self, from: *const u8, ll: usize, ml: usize, off_type: u32) {
        debug_assert!(off_type < NEW_OFFSET);
        // SAFETY: the same contract.
        unsafe {
            let codes = self.push_lens(from, ll, ml, off_type);
            self.put_bits(u64::from(codes.extra), u32::from(codes.bits));
        }
    }

    /// Ends the block with the literals `last`.
    #[inline(always)]
    pub(super) fn finish(self, last: &[u8]) {
        let bb = self.bb;
        let set_end = |v: &mut Vec<u8>, end: *mut u8| {
            let len = end as usize - v.as_ptr() as usize;
            assert!(len <= v.capacity());
            // SAFETY: `len` bytes were written, inside the buffer.
            unsafe { v.set_len(len) };
        };
        set_end(&mut bb.lits, self.lits);
        set_end(&mut bb.tokens, self.tokens);
        for (slots, end) in bb.off_slots.iter_mut().zip(self.off_slots) {
            set_end(slots, end);
        }
        set_end(&mut bb.extra_ll, self.extra_ll);
        set_end(&mut bb.extra_ml, self.extra_ml);
        set_end(&mut bb.extra_bits.buf, self.extra_bits);
        if self.n_bits > 0 {
            bb.extra_bits.buf.push(self.acc as u8);
        }
        bb.lits.extend_from_slice(last);
    }
}

/// Codes the streams a [`SeqSink`] left in `bb` into `bb.encoded`, their literals by `plan`.
fn code_block_fast(plan: LitPlan, n_seqs: usize, last_ll: u32, bb: &mut BlockBuffers) {
    *bb.pending_hist = (*bb.hist).clone();
    let flags = match plan {
        LitPlan::Order0 { high_prec, .. } => u8::from(high_prec) << 7,
        LitPlan::Classes(_) => 7,
    };
    put_block_header(bb, flags, false, n_seqs, last_ll);
    let hist = &bb.hist;
    let next = &mut bb.pending_hist;
    match plan {
        LitPlan::Order0 { counts, high_prec } => encode_lit01_adaptive(
            &bb.lits,
            &counts,
            TableEffort::Fast,
            high_prec,
            &mut bb.encoded,
            &mut bb.rans_scratch,
            hist.lit01_pb,
            &hist.lit01,
            &mut next.lit01_pb,
            &mut next.lit01,
        ),
        LitPlan::Classes(counts) => {
            bb.encoded.push(5);
            rans4q_class_encode::<10>(
                &bb.lits,
                5,
                &counts,
                TableEffort::Fast,
                &mut bb.encoded,
                &mut bb.rans_scratch,
                &mut bb.rans_ctx_scratch,
                Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
                Some((&mut next.lit_ctx_pb, &mut next.lit_ctx)),
            );
        }
    }
    if n_seqs > 0 {
        rans4_encode_counted::<12>(
            &bb.tokens,
            &byte_counts(&bb.tokens)[..244],
            TableEffort::Fast,
            &mut bb.encoded,
            &mut bb.rans_scratch,
            hist.tok_valid.then_some(&hist.tok[..]),
            Some((&mut next.tok_valid, &mut next.tok)),
        );
        put_slot_streams(bb, TableEffort::Fast, false);
    }
}

/// Levels 1 to 4 store a block when its coding saves less than one part in this many of it: the
/// stored one decodes several times faster.
// Against any saving at all, on 188 files: 0.02 % larger, and the 47 of them that have such blocks
// are 12 % faster to extract.
pub(super) const FAST_MIN_SAVING: usize = 128;

/// Whether `raw` may be shorter without its matches, when it takes `block_len` bytes with them,
/// `lits_size` of which for its `n_lits` literals.
// Levels 1 to 3 on 188 files: 3 to 5 % of the bytes are looked at again, three quarters of them or
// more for a gain, and the files are 0.003 to 0.03 % larger than if all of them were.
pub(super) fn matches_may_not_pay(
    raw: &[u8],
    block_len: usize,
    lits_size: usize,
    n_lits: usize,
) -> bool {
    // Here the matches cover the block at next to no cost.
    if block_len < raw.len() / 32 {
        return false;
    }
    // Every byte at the price of these literals, or else at the plain entropy of the block: what
    // the matches leave may be its rare bytes, dearer than the others. A look at a quarter of the
    // lines is enough for most blocks.
    lits_size as u64 * (raw.len() as u64) < block_len as u64 * n_lits as u64
        || sampled_order0_bytes(raw, 2048) < block_len + block_len / 4
            && sampled_order0_bytes(raw, 512) < block_len
}

/// Levels 1 to 4, for a block that is much larger as a fast one: codes `raw` in mode 1, from the
/// streams a [`SeqSink`] left in `bb` with `last_ll` literals behind the last match, and appends it
/// to `out`. Returns whether the sequences were coded, as [`emit_block_v4`].
pub(super) fn emit_block_fast(raw: &[u8], last_ll: u32, bb: &mut BlockBuffers, out: &mut Vec<u8>) -> bool {
    let at = out.len();
    let (n_lits, n_seqs) = (bb.lits.len(), bb.tokens.len());
    let (plan, lits_size) = plan_literals(&bb.lits);
    let most = raw.len() - raw.len() / FAST_MIN_SAVING;
    let worth_coding = lits_size + bb.extra_bits.buf.len() < most && {
        code_block_fast(plan, n_seqs, last_ll, bb);
        bb.encoded.len() < most
    };
    let mut coded = write_block(out, raw, if worth_coding { &bb.encoded } else { raw });
    let mut with_matches = coded;

    // The same bytes without any match, kept when smaller.
    let block_len = out.len() - at;
    if n_seqs > 0 && matches_may_not_pay(raw, block_len, lits_size, n_lits) {
        let limit = block_len.saturating_sub(CODED_BLOCK_HEADER).min(most);
        let (plan, size) = plan_literals(raw);
        if size < limit {
            // The tables of the coding with matches wait in `hist_seq`.
            let hist_seq = bb.hist_seq.get_or_insert_with(TableHistory::new);
            core::mem::swap(hist_seq, &mut bb.pending_hist);
            SeqSink::new(bb, raw.len()).finish(raw);
            code_block_fast(plan, 0, raw.len() as u32, bb);
            if bb.encoded.len() < limit {
                out.truncate(at);
                coded = write_block(out, raw, &bb.encoded);
                with_matches = false;
            } else {
                core::mem::swap(bb.hist_seq.as_mut().expect("hist_seq"), &mut bb.pending_hist);
            }
        }
    }
    if coded {
        core::mem::swap(&mut bb.hist, &mut bb.pending_hist);
    }
    with_matches
}

/// Levels 5 to 9: codes one block from its parse and appends it to `out`. Returns whether the
/// sequences were coded: a block stored raw or without its matches leaves the decoder's offset
/// history as it was at the block start. `from_update`: the last price update was fitted to this
/// parse after the same `bb.hist`, so what it kept in `ParseCosts` is not worked out again.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_block_v4(
    chunk_src: &[u8],
    blk_start: usize,
    blk_len: u32,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    lit_effort: u8,
    use_align4: bool,
    from_update: bool,
    bb: &mut BlockBuffers,
    out: &mut Vec<u8>,
) -> bool {
    let raw = &chunk_src[blk_start..blk_start + blk_len as usize];

    // 1. Extract literals, sub-literals and prev bytes.
    let prev_cnt = gather_literals(chunk_src, blk_start, seqs, last_ll, init_rep, bb);

    // 2. Build token, 4-context offset slot, align4, extra_ll, extra_ml, extra_bits streams.
    bb.clear_seq_streams();
    bb.tokens.reserve(seqs.len());
    let blk_use_align4 = if use_align4 && !seqs.is_empty() {
        let mut cnt_a4 = [0u32; 16];
        let mut tot_a4 = 0u32;
        for s in seqs {
            if s.off_type() == 4 {
                let (_, ev, eb) = offset_to_slot(s.off());
                if eb >= 4 {
                    cnt_a4[(ev & 15) as usize] += 1;
                    tot_a4 += 1;
                }
            }
        }
        should_use_align4(&cnt_a4, tot_a4, &bb.hist)
    } else {
        false
    };
    for s in seqs {
        let llc = if s.ll < 3 { s.ll } else { 3 };
        if s.ll >= 3 {
            let (ls, ev, eb) = len_to_slot(s.ll - 3);
            bb.extra_ll.push(ls);
            if eb != 0 {
                bb.extra_bits.put(ev, eb as u32);
            }
        }
        let tok = if s.ml == 1 {
            (240 + llc) as u8
        } else {
            let m = s.ml - 2;
            let mlc = if m < 11 { m } else { 11 };
            if m >= 11 {
                let (ms, ev, eb) = len_to_slot(m - 11);
                bb.extra_ml.push(ms);
                if eb != 0 {
                    bb.extra_bits.put(ev, eb as u32);
                }
            }
            if s.off_type() == 4 {
                let (slot, ev, eb) = offset_to_slot(s.off());
                let ls = if s.ml >= 5 { 3usize } else { (s.ml - 2) as usize };
                bb.off_slots[ls].push(slot);
                if blk_use_align4 && eb >= 4 {
                    if eb > 4 {
                        bb.extra_bits.put(ev >> 4, (eb - 4) as u32);
                    }
                    bb.align4.push((ev & 15) as u8);
                } else if eb != 0 {
                    bb.extra_bits.put(ev, eb as u32);
                }
            }
            ((s.off_type() as u32) * 48 + mlc * 4 + llc) as u8
        };
        bb.tokens.push(tok);
    }
    bb.extra_bits.flush();

    // 3. Encode the literals, then put the streams together.
    let (lit_mode, lit_slot, lit_sub_cfg, lit_high_prec) = encode_literals(lit_effort, from_update, &prev_cnt, bb);
    let tok_plan = if seqs.len() >= 512 {
        let hs = bb.hist_scratch.get_or_insert_with(LitModeHistScratch::new);
        let select = |hs: &mut LitModeHistScratch| {
            let mut prev_tot = [0u32; 256];
            let mut sp = blk_start;
            for s in seqs {
                let prev = if sp > 0 { chunk_src[sp - 1] } else { 0 };
                prev_tot[prev as usize] += 1;
                sp += s.ll as usize + s.ml as usize;
            }
            hs.clear_cnt256_active(&prev_tot);
            let mut cnt_tok1 = [0u32; 244];
            let mut cnt_tok4 = [[0u32; 244]; 4];
            let mut tot_tok4 = [0u32; 4];
            let mut sp = blk_start;
            for (s, &tok) in seqs.iter().zip(&bb.tokens) {
                let prev = if sp > 0 { chunk_src[sp - 1] } else { 0 };
                hs.cnt256[prev as usize][tok as usize] += 1;
                cnt_tok1[tok as usize] += 1;
                cnt_tok4[sp & 3][tok as usize] += 1;
                tot_tok4[sp & 3] += 1;
                sp += s.ll as usize + s.ml as usize;
            }
            select_tok_plan(
                &cnt_tok1,
                seqs.len() as u32,
                &cnt_tok4,
                &tot_tok4,
                lit_mode != 4,
                &prev_tot,
                &bb.hist,
                hs,
            )
        };
        // The literal mode, which may be another than the update priced, decides whether the plan
        // can take the previous byte.
        let known = hs.costs.toks.take().filter(|(prev, _)| from_update && *prev == (lit_mode != 4));
        let plan = if let Some((_, plan)) = known {
            debug_assert!(select(hs) == plan, "the price update counted other tokens");
            plan
        } else {
            select(hs)
        };
        match plan {
            TokPlan::Order0 => TokPlan::Order0,
            TokPlan::Pos4(lens) => {
                let mut offs = [0usize, lens[0], lens[0] + lens[1], lens[0] + lens[1] + lens[2]];
                bb.lit_ctx.resize(seqs.len(), 0);
                let mut seq_pos = blk_start;
                for (s, &tok) in seqs.iter().zip(&bb.tokens) {
                    let p4 = seq_pos & 3;
                    bb.lit_ctx[offs[p4]] = tok;
                    offs[p4] += 1;
                    seq_pos += s.ll as usize + s.ml as usize;
                }
                TokPlan::Pos4(lens)
            }
            TokPlan::Prev { hdr, nctx, map, lens, update_hist_map } => {
                let mut offs = [0usize; 8];
                let mut acc = 0usize;
                for c in 0..nctx {
                    offs[c] = acc;
                    acc += lens[c];
                }
                bb.lit_ctx.resize(seqs.len(), 0);
                let mut seq_pos = blk_start;
                for (s, &tok) in seqs.iter().zip(&bb.tokens) {
                    let prev = if seq_pos > 0 { chunk_src[seq_pos - 1] } else { 0 };
                    let tc = map[prev as usize] as usize;
                    bb.lit_ctx[offs[tc]] = tok;
                    offs[tc] += 1;
                    seq_pos += s.ll as usize + s.ml as usize;
                }
                TokPlan::Prev { hdr, nctx, map, lens, update_hist_map }
            }
        }
    } else {
        TokPlan::Order0
    };
    assemble_block(
        bb,
        lit_mode,
        lit_slot,
        lit_sub_cfg,
        lit_high_prec,
        blk_use_align4,
        seqs.len(),
        tok_plan,
        last_ll,
    );
    let at = out.len();
    let coded = write_block(out, raw, &bb.encoded);

    // 4. The same bytes without any match, kept when smaller. Tried when the matches are
    //    short, or when the plain entropy of the bytes is already near the coded size; the
    //    context modes can go an eighth below that entropy and more.
    let matched = raw.len() - bb.lits.len();
    let block_len = out.len() - at;
    if seqs.is_empty()
        || (matched > LITERAL_ONLY_MAX_MATCH * seqs.len()
            && sampled_order0_bytes(raw, 512) >= block_len + block_len / 8)
    {
        if coded {
            core::mem::swap(&mut bb.hist, &mut bb.pending_hist);
        }
        return coded;
    }
    // The tables the block leaves if its matches stay.
    let kept = if coded { &bb.pending_hist } else { &bb.hist };
    **bb.hist_seq.get_or_insert_with(TableHistory::new) = (**kept).clone();
    if replace_by_literals(chunk_src, blk_start, raw.len(), init_rep, lit_effort, bb, at, out) {
        return false;
    }
    core::mem::swap(&mut bb.hist, bb.hist_seq.as_mut().expect("hist_seq"));
    coded
}

/// Codes `len` bytes at `start` without any match, in pieces of at most `FAST_BLOCK_SIZE`
/// bytes with their own tables: the statistics of such data drift, and one large block
/// codes it worse. If these blocks are smaller than `out[at..]`, the coding with matches,
/// they replace it, `bb.hist` is the history they leave, and the result is true. Otherwise
/// `out` keeps its bytes, and `bb.hist` is of no use: the coding stops at the piece that
/// makes the blocks as large as `out[at..]`.
// Measured on x-ray after the PCM transform, literal-only: 3,604,289 B in 256 KiB blocks,
// 3,602,837 B in 512 KiB blocks, 3,646,944 B in the blocks of level 9 (1.4 MiB on average).
#[allow(clippy::too_many_arguments)]
fn replace_by_literals(
    chunk_src: &[u8],
    start: usize,
    len: usize,
    init_rep: &[u32; 4],
    lit_effort: u8,
    bb: &mut BlockBuffers,
    at: usize,
    out: &mut Vec<u8>,
) -> bool {
    let limit = out.len() - at;
    let piece_len = len.div_ceil(len.div_ceil(FAST_BLOCK_SIZE));
    // The sequence streams stay empty from here on, so `extra_bits` lends its buffer to the
    // blocks of all pieces but the last. It never grows: they take less than `limit`, which
    // is `len + 8` at most.
    bb.clear_seq_streams();
    let mut blocks = core::mem::take(&mut bb.extra_bits.buf);
    let mut total = 0;
    let mut pos = start;
    let smaller = loop {
        let n = piece_len.min(start + len - pos);
        let prev_cnt = gather_literals(chunk_src, pos, &[], n as u32, init_rep, bb);
        let (lit_mode, lit_slot, lit_sub_cfg, lit_high_prec) =
            encode_literals(lit_effort, false, &prev_cnt, bb);
        assemble_block(
            bb,
            lit_mode,
            lit_slot,
            lit_sub_cfg,
            lit_high_prec,
            false,
            0,
            TokPlan::Order0,
            n as u32,
        );
        let piece = &chunk_src[pos..pos + n];
        total += if bb.encoded.len() < n {
            core::mem::swap(&mut bb.hist, &mut bb.pending_hist);
            CODED_BLOCK_HEADER + bb.encoded.len()
        } else {
            RAW_BLOCK_HEADER + n
        };
        if total >= limit {
            break false;
        }
        pos += n;
        if pos == start + len {
            out.truncate(at);
            out.extend_from_slice(&blocks);
            write_block(out, piece, &bb.encoded);
            break true;
        }
        write_block(&mut blocks, piece, &bb.encoded);
    };
    blocks.clear();
    bb.extra_bits.buf = blocks;
    smaller
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The coding `replace_by_literals` chooses from, as it was made before: every piece,
    /// whatever the others take. Returns the bytes of each piece's block and the literals.
    fn literal_only_blocks(
        src: &[u8],
        (start, len): (usize, usize),
        lit_effort: u8,
        bb: &mut BlockBuffers,
        out: &mut Vec<u8>,
    ) -> Vec<(usize, Vec<u8>)> {
        let piece_len = len.div_ceil(len.div_ceil(FAST_BLOCK_SIZE));
        let mut pieces = Vec::new();
        for pos in (start..start + len).step_by(piece_len) {
            let n = piece_len.min(start + len - pos);
            let prev_cnt = gather_literals(src, pos, &[], n as u32, &[1, 2, 3, 4], bb);
            bb.clear_seq_streams();
            let (mode, slot, sub_cfg, high_prec) = encode_literals(lit_effort, false, &prev_cnt, bb);
            let plan = TokPlan::Order0;
            assemble_block(bb, mode, slot, sub_cfg, high_prec, false, 0, plan, n as u32);
            let at = out.len();
            if write_block(out, &src[pos..pos + n], &bb.encoded) {
                core::mem::swap(&mut bb.hist, &mut bb.pending_hist);
            }
            pieces.push((out.len() - at, bb.lits.clone()));
        }
        pieces
    }

    /// Whether all fields of two histories are equal.
    fn same_history(a: &TableHistory, b: &TableHistory) -> bool {
        macro_rules! same {
            ($($field:ident)*) => {{
                let TableHistory { $($field),* } = a;
                true $(&& *$field == b.$field)*
            }};
        }
        same!(lit01_pb lit01 lit_ctx_pb lit_ctx lit_map_valid lit_map_nctx lit_map lit_o2_map_valid
            lit_o2_map_nctx lit_o2_map tok_valid tok tok_p4_valid tok_p4 tok_prev_valid tok_prev
            tok_prev_map_valid tok_prev_map_nctx tok_prev_map off_valid off align4_valid align4
            ell_valid ell eml_valid eml)
    }

    /// `len` bytes drawn evenly from the 256 values, or mostly from the low ones.
    fn noise(len: usize, mut seed: u64, even: bool) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let byte = (seed >> 24) as u8;
                if even { byte } else { byte.trailing_zeros() as u8 }
            })
            .collect()
    }

    #[test]
    fn literals_replace_a_block_when_they_are_smaller() {
        const PIECE: usize = FAST_BLOCK_SIZE;
        // Blocks of one coded or raw piece, and of several of both.
        let blocks: [(&str, u8, &[(usize, bool)]); 6] = [
            ("one coded piece, effort 1", 1, &[(20_000, false)]),
            ("two pieces, effort 1", 1, &[(PIECE, true), (PIECE, false)]),
            ("two uneven pieces, effort 1", 1, &[(131_073, false), (131_072, true)]),
            ("one coded piece, effort 2", 2, &[(20_000, false)]),
            ("one raw piece, effort 2", 2, &[(5_000, true)]),
            ("three pieces, effort 2", 2, &[(174_763, false), (174_763, true), (174_763, false)]),
        ];
        for (name, lit_effort, parts) in blocks {
            // Another block goes first, for a history to code against.
            let mut src = noise(9_000, 5, false);
            let start = src.len();
            for (i, &(len, even)) in parts.iter().enumerate() {
                src.extend(noise(len, 77 + i as u64, even));
            }
            let len = src.len() - start;
            let limits = BlockLimits::opt(len);
            let after_first_block = || {
                let mut bb = BlockBuffers::new();
                bb.reserve(&limits);
                literal_only_blocks(&src, (0, start), lit_effort, &mut bb, &mut Vec::new());
                // Leftovers of a block with matches.
                bb.tokens.push(1);
                bb.extra_bits.put(0x1FF, 9);
                bb.extra_bits.put(u32::MAX, 32);
                bb
            };
            let mut all = after_first_block();
            let mut blocks = Vec::new();
            let pieces = literal_only_blocks(&src, (start, len), lit_effort, &mut all, &mut blocks);
            assert_eq!(pieces.len(), parts.len(), "{name}");
            let total = blocks.len();
            assert_eq!(total, pieces.iter().map(|(bytes, _)| bytes).sum::<usize>());

            // Sizes of the coding with matches: around every sum the pieces make, the last of
            // which is the tie, and the largest one there is.
            let mut sizes = vec![RAW_BLOCK_HEADER, len + CODED_BLOCK_HEADER - 1];
            let mut sum = 0;
            for (bytes, _) in &pieces {
                sum += bytes;
                sizes.extend([sum - 1, sum, sum + 1]);
            }
            for with_matches in sizes {
                let case = format!("{name}: {total} against {with_matches}");
                let mut bb = after_first_block();
                let lent = (bb.extra_bits.buf.as_ptr(), bb.extra_bits.buf.capacity());
                let mut out = vec![0xA5; 3 + with_matches];
                let smaller = replace_by_literals(
                    &src, start, len, &[1, 2, 3, 4], lit_effort, &mut bb, 3, &mut out,
                );
                assert_eq!(smaller, total < with_matches, "{case}");
                assert!(out[..3] == [0xA5; 3], "{case}");
                if smaller {
                    assert!(out[3..] == blocks, "{case}");
                    assert!(same_history(&bb.hist, &all.hist), "{case}");
                } else {
                    assert!(out[3..] == vec![0xA5; with_matches], "{case}");
                }
                // It codes no piece after the one that settles it.
                let mut sum = 0;
                let last = pieces.iter().position(|(bytes, _)| {
                    sum += bytes;
                    sum >= with_matches
                });
                assert!(bb.lits == pieces[last.unwrap_or(pieces.len() - 1)].1, "{case}");
                // The lent buffer is back, empty, and never grew.
                let BitWriter { buf, acc, bits } = &bb.extra_bits;
                assert_eq!((buf.as_ptr(), buf.capacity()), lent, "{case}");
                assert_eq!((buf.len(), *acc, *bits), (0, 0, 0), "{case}");
            }
        }
    }

    /// The `len` bytes the chunk `coded` decodes to.
    fn decoded(coded: &[u8], len: usize) -> Vec<u8> {
        let mut dec = vec![MaybeUninit::new(0u8); len];
        decompress_chunk(coded, &mut dec, &mut DecompressScratch::new()).unwrap();
        // SAFETY: every element was written as an initialized `u8`.
        dec.iter().map(|byte| unsafe { byte.assume_init() }).collect()
    }

    /// Every buffer a [`SeqSink`] writes.
    fn streams(bb: &BlockBuffers) -> [&Vec<u8>; 9] {
        let [a, b, c, d] = &bb.off_slots;
        [&bb.lits, &bb.tokens, a, b, c, d, &bb.extra_ll, &bb.extra_ml, &bb.extra_bits.buf]
    }

    /// What a [`SeqSink`] should leave, made one field at a time.
    fn plain_split(raw: &[u8], seqs: &[Seq]) -> BlockBuffers {
        let mut bb = BlockBuffers::new();
        let mut pos = 0;
        for s in seqs {
            bb.lits.extend_from_slice(&raw[pos..pos + s.ll as usize]);
            pos += (s.ll + s.ml) as usize;
            let ml = s.ml - 2;
            bb.tokens.push(s.off_type() * 48 + (4 * ml.min(11) + s.ll.min(3)) as u8);
            for (len, in_token, slots) in [(s.ll, 3, &mut bb.extra_ll), (ml, 11, &mut bb.extra_ml)] {
                if len >= in_token {
                    let (slot, extra, bits) = len_to_slot(len - in_token);
                    slots.push(slot);
                    bb.extra_bits.put(extra, u32::from(bits));
                }
            }
            if s.off_type() == 4 {
                let (slot, extra, bits) = offset_to_slot(s.off());
                bb.off_slots[ml.min(3) as usize].push(slot);
                bb.extra_bits.put(extra, u32::from(bits));
            }
        }
        bb.lits.extend_from_slice(&raw[pos..]);
        bb.extra_bits.flush();
        bb
    }

    /// Gives the parse `seqs` of `raw` to a sink over `bb`.
    fn fill(raw: &[u8], seqs: &[Seq], bb: &mut BlockBuffers) {
        // A sequence may end with `raw` here, so the 16 bytes that any of them copies go on
        // behind it.
        let padded = [raw, &[0; 16]].concat();
        let mut sink = SeqSink::new(bb, padded.len());
        let mut pos = 0;
        for s in seqs {
            let (ll, ml) = (s.ll as usize, s.ml as usize);
            assert!(pos + ll + ml <= raw.len());
            let from = padded[pos..].as_ptr();
            // SAFETY: each sequence lies in `raw`, 16 bytes before the end of `padded`, and the
            // tests give new offsets to those of 4 bytes or more.
            unsafe {
                match u32::from(s.off_type()) {
                    NEW_OFFSET => sink.push_new(from, ll, ml - 2, s.off()),
                    off_type => sink.push_rep(from, ll, ml - 2, off_type),
                }
            }
            pos += ll + ml;
        }
        sink.finish(&raw[pos..]);
    }

    #[test]
    fn a_sink_makes_the_streams_of_a_plain_split() {
        const FULL: usize = FAST_BLOCK_SIZE;
        const FAR: u32 = 1 << 27;
        let src = noise(FULL, 3, true);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u32 % n
        };
        // Sequences that fill a block, or leave it literals only. The second list holds the most
        // raw bits a sequence can have, with 7 more waiting in front of them.
        let mut blocks = vec![
            (FULL, vec![]),
            (FULL, vec![Seq::new(0, 4, 512, 4), Seq::new(98_310, 163_830, FAR, 4)]),
            (FULL, vec![Seq::new(0, FULL as u32, 1, 4)]),
            (FULL, vec![Seq::new(FULL as u32 - 2, 2, 0, 3)]),
            // The most sequences, the most new offsets, and as many of them as far as can be.
            (FULL, vec![Seq::new(0, 2, 1, 0); FULL / 2]),
            (FULL, vec![Seq::new(0, 4, 1, 4); FULL / 4]),
            (FULL, vec![Seq::new(0, 4, FAR, 4); FULL / 4]),
        ];
        // Bounds of both lengths: every slot, and both sides of every limit in the code.
        let mut shapes = vec![(FULL, 24, 80), (FULL, 3, 12), (FULL, 3_000, 3_000), (FULL, 90_000, 90_000)];
        shapes.extend((1..80).map(|len| (len, 24, 24)));
        for (len, max_ll, max_ml) in shapes {
            let mut seqs = Vec::new();
            let mut left = len as u32;
            loop {
                let (ll, ml) = (below(max_ll), 2 + below(max_ml));
                if ll + ml > left {
                    break;
                }
                left -= ll + ml;
                // A new offset is worth 4 bytes at least.
                let off_type = below(if ml < 4 { 4 } else { 9 }).min(4) as u8;
                let bits = below(28);
                seqs.push(Seq::new(ll, ml, 1 + below(1 << bits), off_type));
            }
            blocks.push((len, seqs));
        }

        let mut reserved = BlockBuffers::new();
        reserved.reserve(&BlockLimits::fast(FULL + 16));
        let place = |bb: &BlockBuffers| streams(bb).map(|v| (v.as_ptr(), v.capacity()));
        let reserved_at = place(&reserved);
        for (len, seqs) in &blocks {
            let raw = &src[..*len];
            let want = plain_split(raw, seqs);
            fill(raw, seqs, &mut reserved);
            assert!(streams(&reserved) == streams(&want), "{len} bytes, {} sequences", seqs.len());
            assert_eq!(place(&reserved), reserved_at, "a buffer grew");
        }
    }

    #[test]
    fn literals_of_levels_1_to_3_take_the_planned_size() {
        // Bytes that depend on the class of the byte before.
        let classes = |len: usize, seed: u64| {
            let mut class = 0u8;
            let mut bytes = noise(len, seed, true);
            for b in &mut bytes {
                class = (class * 3 + 1 + (*b >> 7)) & 7;
                *b = class << 5 | (*b & (*b >> 3) & 15);
            }
            bytes
        };
        // Kinds of literals and the flags of their blocks.
        let kinds: [(&str, u8, &dyn Fn(usize) -> Vec<u8>); 7] = [
            ("sparse", 0x80, &|len| {
                noise(2 * len, 10, true).chunks(2).map(|b| if b[0] < 4 { b[1] } else { 0 }).collect()
            }),
            ("skewed", 0, &|len| noise(len, 11, false)),
            ("one value", 0, &|len| vec![0x5A; len]),
            ("two values", 0, &|len| noise(len, 12, true).iter().map(|b| b & 0x80).collect()),
            ("even", 0, &|len| noise(len, 13, true)),
            ("by class", 7, &|len| classes(len, 14)),
            ("by class again", 7, &|len| classes(len, 15)),
        ];
        let mut src = Vec::new();
        let mut out = vec![0u8];
        let mut bb = BlockBuffers::new();
        for len in [1, 2, 3, 63, FAST_CLASS_MIN_LITS - 1, FAST_CLASS_MIN_LITS, 50_000, FAST_BLOCK_SIZE] {
            for (name, flags, make) in &kinds {
                let raw = make(len);
                let case = format!("{name}, {len} bytes");
                let (plan, planned) = plan_literals(&raw);
                let by_class = matches!(plan, LitPlan::Classes(_));
                assert_eq!(by_class, *flags == 7 && len >= FAST_CLASS_MIN_LITS, "{case}");
                // Without a table to repeat, the estimate holds.
                let mut alone = BlockBuffers::new();
                fill(&raw, &[], &mut alone);
                code_block_fast(plan, 0, len as u32, &mut alone);
                assert!(len < FAST_CLASS_MIN_LITS || alone.encoded[0] == *flags, "{case}");
                let coded = alone.encoded.len();
                assert!(planned.abs_diff(coded) <= 200 + coded / 200, "{case}: {planned}, {coded}");

                let at = out.len();
                fill(&raw, &[], &mut bb);
                let with_matches = emit_block_fast(&raw, len as u32, &mut bb, &mut out);
                assert_eq!(with_matches, out[at + 4] == 1);
                assert!(out.len() - at <= RAW_BLOCK_HEADER + len, "{case}");
                src.extend(raw);
            }
        }
        assert!(decoded(&out, src.len()) == src);
    }

    #[test]
    fn a_block_that_saves_too_little_is_stored() {
        // Even noise over fewer values takes their logarithm: 0.4 % less than 8 bits, or 1.5 %.
        for (values, coded) in [(251, 0), (235, 1)] {
            let mut raw = noise(2 * FAST_BLOCK_SIZE, 21, true);
            raw.retain(|&byte| byte < values);
            raw.truncate(FAST_BLOCK_SIZE);
            let (mut bb, mut out) = (BlockBuffers::new(), Vec::new());
            fill(&raw, &[], &mut bb);
            emit_block_fast(&raw, raw.len() as u32, &mut bb, &mut out);
            assert_eq!(out[4], coded, "{values} values: {} bytes", out.len());
        }
    }

    #[test]
    fn a_refused_retry_keeps_the_tables_of_the_matches() {
        // Skewed noise with copies: the short ones cost more than their literals, the long ones
        // pay. In between, the coding without matches is made and refused.
        let mut src = Vec::new();
        let mut out = vec![0u8];
        let mut bb = BlockBuffers::new();
        let (mut refused, mut replaced) = (0, 0);
        for block in 0..100 {
            let start = src.len();
            let mut seqs = Vec::new();
            let mut anchor = start;
            let fresh = noise(8_000, 1 + block, false);
            let dice = noise(240, 1000 + block, true);
            for (fresh, dice) in fresh.chunks(100).zip(dice.chunks(3)) {
                src.extend_from_slice(&fresh[..40 + usize::from(dice[0] % 60)]);
                let dist = 40 + 4 * usize::from(dice[1]);
                let ml = 9 + block as usize % 8 + usize::from(dice[2] % 4);
                if src.len() - start >= dist {
                    seqs.push(Seq::new((src.len() - anchor) as u32, ml as u32, dist as u32, 4));
                    let from = src.len() - dist;
                    src.extend_from_within(from..from + ml);
                    anchor = src.len();
                }
            }
            let raw = &src[start..];
            let last_ll = (src.len() - anchor) as u32;
            fill(raw, &seqs, &mut bb);
            let with_matches = emit_block_fast(raw, last_ll, &mut bb, &mut out);
            // The literals are those of the last coding made.
            let retried = bb.lits.len() == raw.len();
            refused += usize::from(with_matches && retried);
            replaced += usize::from(!with_matches);
            assert!(with_matches || retried);
        }
        assert!(refused >= 5 && replaced >= 5, "{refused} refused, {replaced} replaced");
        assert!(decoded(&out, src.len()) == src);
    }

    /// `len` bytes after `src`, each `kind` with its own best way to code literals: text, records
    /// whose fields change little by little, or by position, and noise.
    fn push_literals(src: &mut Vec<u8>, kind: usize, len: usize, seed: u64) {
        for (i, r) in noise(len, seed, true).into_iter().enumerate() {
            let back = |n: usize| src.len().checked_sub(n).map_or(0, |p| src[p]);
            let byte = match kind {
                0 => b'a' + (back(1) % 13) * 2 % 26 + (r % 5) * u8::from(r > 60) + back(2) % 2,
                1 => back(4).wrapping_add(r % 3),
                2 => back(4).wrapping_add(if i % 4 == 0 { r % 2 } else { r % 32 }),
                _ => r,
            };
            src.push(byte);
        }
    }

    #[test]
    fn the_emission_takes_what_it_would_score_from_the_last_price_update() {
        const REP: [u32; 4] = [4, 8, 12, 16];
        // Blocks whose update looked at sub-literals and not, with `pos_sub`, order-2 and sticky
        // maps, and with a token plan that was taken.
        let mut seen = [0usize; 6];
        for n_lits in [10, 64, 3_000, 5_000, 9_000, 17_000, 26_000, 70_000] {
            for kinds in [[0; 3], [1; 3], [2; 3], [3; 3], [0, 1, 2], [2, 0, 1]] {
                let mut src = Vec::new();
                let mut pm = PriceModel::new_default(true);
                let (mut bb, mut alone) = (BlockBuffers::new(), BlockBuffers::new());
                let (mut out, mut want) = (Vec::new(), Vec::new());
                for (i, kind) in kinds.into_iter().enumerate() {
                    let case = format!("{n_lits} literals of kinds {kinds:?}, block {i}");
                    let start = src.len();
                    let n_seqs = n_lits / 12;
                    push_literals(&mut src, kind, n_lits + 4 * n_seqs, 91 + i as u64);
                    let seqs: Vec<Seq> =
                        (0..n_seqs).map(|s| Seq::new(11, 4, 4 << (s % 7 / 6), 4)).collect();
                    let last_ll = (n_lits - 11 * n_seqs) as u32;

                    let hs = bb.hist_scratch.get_or_insert_with(LitModeHistScratch::new);
                    update_prices_from_parse(&src, start, &seqs, last_ll, &REP, &bb.hist, &mut pm, hs, true);
                    if n_lits >= 64 {
                        let prev_cnt = gather_literals(&src, start, &seqs, last_ll, &REP, &mut bb);
                        gather_literals(&src, start, &seqs, last_ll, &REP, &mut alone);
                        let (mut map64, mut list64) = ([0; 256], [0; 64]);
                        let k63 = build_prev_ctx_map(&prev_cnt, 63, &mut map64, &mut list64);
                        let map32 = map64.map(|rank| rank.min(k63.min(31) as u8));
                        let taken = lit_cands_from_update(&prev_cnt, k63, &map32, &list64, &mut bb);
                        let scored =
                            score_lit_cands(2, &prev_cnt, k63, &map64, &map32, &list64, &mut alone);
                        assert!(taken.get() == scored.get(), "{case}");
                        let hs = [&bb, &alone].map(|bb| bb.hist_scratch.as_ref().expect("scratch"));
                        assert!(hs[0].kl_maps == hs[1].kl_maps, "{case}");
                        assert!(hs[0].kl_o2_maps == hs[1].kl_o2_maps, "{case}");
                        let has = |f: fn(&LitKind) -> bool| usize::from(taken.get().iter().any(|c| f(&c.kind)));
                        seen[usize::from(hs[0].costs.topk_sub.n == 0)] += 1;
                        seen[2] += has(|k| matches!(k, LitKind::PosSub(_)));
                        seen[3] += has(|k| matches!(k, LitKind::KlO2FreshRaw(..)));
                        seen[4] += has(|k| matches!(k, LitKind::KlStickyRaw(_) | LitKind::KlStickySub(_)));
                        seen[5] += usize::from(hs[0].costs.toks.is_some());
                    }
                    let len = (src.len() - start) as u32;
                    let emit = |from_update, bb: &mut BlockBuffers, out: &mut Vec<u8>| {
                        emit_block_v4(&src, start, len, &seqs, last_ll, &REP, 2, true, from_update, bb, out)
                    };
                    let coded = emit(true, &mut bb, &mut out);
                    assert_eq!(emit(false, &mut alone, &mut want), coded, "{case}");
                    assert!(out == want, "{case}");
                    assert!(same_history(&bb.hist, &alone.hist), "{case}");
                }
            }
        }
        assert!(seen.iter().all(|&n| n >= 5), "{seen:?}");
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Kept {
        Matches,
        Literals,
        Raw,
    }

    #[test]
    fn every_outcome_leaves_the_history_of_the_decoder() {
        use Kept::*;
        let order = [Matches, Literals, Raw, Literals, Matches, Raw, Matches, Literals];
        // Levels 1 to 4, then the literal efforts of the levels above.
        for lit_effort in [None, Some(1), Some(2)] {
            let mut src = Vec::new();
            let mut out = vec![0u8];
            let mut rep = [1u32, 4, 8, 16];
            let mut bb = BlockBuffers::new();
            for (i, kept) in order.into_iter().enumerate() {
                // Copies of 3 to 5 bytes pay in even noise, far ones of 2 bytes cost more than
                // skewed literals, and a single copy does not pay for a coded block.
                let start = src.len();
                let mut seqs = Vec::new();
                let mut anchor = start;
                for fresh in noise(16_000, 31 + i as u64, kept != Literals).chunks_exact(4) {
                    src.extend_from_slice(fresh);
                    let (dist, ml) = match kept {
                        Literals => (2500, 2),
                        _ => (40 << (seqs.len() % 5), 3 + seqs.len() % 3),
                    };
                    if src.len() - start >= dist && (kept != Raw || seqs.is_empty()) {
                        seqs.push(Seq::new((src.len() - anchor) as u32, ml as u32, dist as u32, 4));
                        let from = src.len() - dist;
                        src.extend_from_within(from..from + ml);
                        anchor = src.len();
                    }
                }
                let (len, last_ll) = ((src.len() - start) as u32, (src.len() - anchor) as u32);
                let emit = |bb: &mut BlockBuffers, out: &mut Vec<u8>| {
                    let at = out.len();
                    let coded = match lit_effort {
                        None => {
                            fill(&src[start..], &seqs, bb);
                            emit_block_fast(&src[start..], last_ll, bb, out)
                        }
                        Some(effort) => emit_block_v4(
                            &src, start, len, &seqs, last_ll, &rep, effort, false, false, bb, out,
                        ),
                    };
                    (coded, out[at + 4], out.len() - at)
                };
                let (coded, mode, size) = emit(&mut bb, &mut out);
                assert_eq!((coded, mode), (kept == Matches, u8::from(kept != Raw)), "block {i}");
                // Tables of the same kind go before these blocks: a wrong history shows.
                let alone = emit(&mut BlockBuffers::new(), &mut Vec::new()).2;
                let helps = size < alone;
                assert!(helps || ![3, 4, 6].contains(&i), "block {i}: {size}, {alone} alone");
                if coded {
                    for s in &seqs {
                        apply_rep_update(&mut rep, s.off_type(), s.off());
                    }
                }
            }
            assert!(decoded(&out, src.len()) == src);
        }
    }
}
