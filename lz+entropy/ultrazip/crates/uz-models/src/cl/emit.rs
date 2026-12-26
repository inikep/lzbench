//! Emission of one coded block: literal gathering, sequence streams, and the literal-only retry.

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

/// Step 1 of a block: its literals go to `bb.lits`, with their sub-literals, previous
/// bytes and positions when every literal mode is tried. Returns the counts of the
/// previous bytes.
fn gather_literals(
    chunk_src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    try_all_lit_modes: bool,
    bb: &mut BlockBuffers,
) -> [u32; 256] {
    bb.lits.clear();
    let mut prev_cnt = [0u32; 256];
    if try_all_lit_modes {
        bb.lits_sub.clear();
        bb.lit_prev.clear();
        bb.lit_pos4.clear();
    }
    let mut rep = *init_rep;
    let mut pos = blk_start;
    let mut push_lits = |count: u32, pos: &mut usize, rep0: u32| {
        if count == 0 {
            return;
        }
        let c_usize = count as usize;
        if !try_all_lit_modes {
            bb.lits.extend_from_slice(&chunk_src[*pos..*pos + c_usize]);
            *pos += c_usize;
            return;
        }
        let r0 = rep0 as usize;
        for _ in 0..c_usize {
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

/// Bytes an order-0 coder would take for `raw`, estimated from one 32-byte line in every
/// 512 bytes.
fn sampled_order0_bytes(raw: &[u8]) -> usize {
    let mut counts = [0u32; 256];
    let mut total = 0u32;
    for line in raw.chunks(512) {
        let line = &line[..line.len().min(32)];
        for &b in line {
            counts[usize::from(b)] += 1;
        }
        total += line.len() as u32;
    }
    let log = &*COUNT_LOG;
    let mut sum_cl = 0.0f64;
    for &c in &counts {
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

/// Codes one block from its parse and appends it to `out`. Returns whether the sequences
/// were coded: a block stored raw or without its matches leaves the decoder's offset
/// history as it was at the block start.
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
    bb: &mut BlockBuffers,
    out: &mut Vec<u8>,
) -> bool {
    let raw = &chunk_src[blk_start..blk_start + blk_len as usize];

    // 1. Extract literals (and sub-literals + prev bytes when lit_effort != 0).
    let prev_cnt =
        gather_literals(chunk_src, blk_start, seqs, last_ll, init_rep, lit_effort != 0, bb);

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
    let track_tok4 = lit_effort != 0 && seqs.len() >= 512;
    let mut cnt_tok1 = [0u32; 244];
    let mut cnt_tok4 = [[0u32; 244]; 4];
    let mut tot_tok4 = [0u32; 4];
    let mut seq_pos = blk_start;
    for s in seqs {
        let p4 = seq_pos & 3;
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
        if track_tok4 {
            cnt_tok1[tok as usize] += 1;
            cnt_tok4[p4][tok as usize] += 1;
            tot_tok4[p4] += 1;
        }
        seq_pos += s.ll as usize + s.ml as usize;
    }
    bb.extra_bits.flush();

    // 3. Encode the literals, then put the streams together.
    let (lit_mode, lit_slot, lit_sub_cfg, lit_high_prec) = encode_literals(lit_effort, &prev_cnt, bb);
    let tok_plan = if track_tok4 {
        let hs = bb.hist_scratch.get_or_insert_with(LitModeHistScratch::new);
        let mut prev_tot = [0u32; 256];
        let mut sp = blk_start;
        for s in seqs {
            let prev = if sp > 0 { chunk_src[sp - 1] } else { 0 };
            prev_tot[prev as usize] += 1;
            sp += s.ll as usize + s.ml as usize;
        }
        hs.clear_cnt256_active(&prev_tot);
        let mut sp = blk_start;
        for (s, &tok) in seqs.iter().zip(&bb.tokens) {
            let prev = if sp > 0 { chunk_src[sp - 1] } else { 0 };
            hs.cnt256[prev as usize][tok as usize] += 1;
            sp += s.ll as usize + s.ml as usize;
        }
        let plan = select_tok_plan(
            &cnt_tok1,
            seqs.len() as u32,
            &cnt_tok4,
            &tot_tok4,
            lit_mode != 4,
            &prev_tot,
            &bb.hist,
            hs,
        );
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
    //    context modes of levels 4 and up can go an eighth below that entropy and more.
    let matched = raw.len() - bb.lits.len();
    let block_len = out.len() - at;
    let slack = if lit_effort != 0 { block_len / 8 } else { 0 };
    if seqs.is_empty()
        || (matched > LITERAL_ONLY_MAX_MATCH * seqs.len()
            && sampled_order0_bytes(raw) >= block_len + slack)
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
    // is `len + 8` at most. At level 4 this is one piece of two, at levels 1 to 3 none.
    bb.clear_seq_streams();
    let mut blocks = core::mem::take(&mut bb.extra_bits.buf);
    let mut total = 0;
    let mut pos = start;
    let smaller = loop {
        let n = piece_len.min(start + len - pos);
        let prev_cnt =
            gather_literals(chunk_src, pos, &[], n as u32, init_rep, lit_effort != 0, bb);
        let (lit_mode, lit_slot, lit_sub_cfg, lit_high_prec) =
            encode_literals(lit_effort, &prev_cnt, bb);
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
            let prev_cnt =
                gather_literals(src, pos, &[], n as u32, &[1, 2, 3, 4], lit_effort != 0, bb);
            bb.clear_seq_streams();
            let (mode, slot, sub_cfg, high_prec) = encode_literals(lit_effort, &prev_cnt, bb);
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
        let blocks: [(&str, u8, &[(usize, bool)]); 8] = [
            ("one coded piece, level 1", 0, &[(PIECE, false)]),
            ("one raw piece, level 1", 0, &[(70_000, true)]),
            ("one coded piece, level 4", 1, &[(20_000, false)]),
            ("two pieces, level 4", 1, &[(PIECE, true), (PIECE, false)]),
            ("two uneven pieces, level 4", 1, &[(131_073, false), (131_072, true)]),
            ("one coded piece, level 9", 2, &[(20_000, false)]),
            ("one raw piece, level 9", 2, &[(5_000, true)]),
            ("three pieces, level 9", 2, &[(174_763, false), (174_763, true), (174_763, false)]),
        ];
        for (name, lit_effort, parts) in blocks {
            // Another block goes first, for a history to code against.
            let mut src = noise(9_000, 5, false);
            let start = src.len();
            for (i, &(len, even)) in parts.iter().enumerate() {
                src.extend(noise(len, 77 + i as u64, even));
            }
            let len = src.len() - start;
            let limits = match lit_effort {
                0 => BlockLimits::fast(len),
                1 => BlockLimits::hc4(len),
                _ => BlockLimits::opt(len),
            };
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
        for lit_effort in [0, 1, 2] {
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
                    let coded = emit_block_v4(
                        &src, start, len, &seqs, last_ll, &rep, lit_effort, false, bb, out,
                    );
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
            let mut dec = vec![MaybeUninit::new(0u8); src.len()];
            decompress_chunk(&out, &mut dec, &mut DecompressScratch::new()).unwrap();
            // SAFETY: every element was written as an initialized `u8`.
            assert!(dec.iter().zip(&src).all(|(d, s)| unsafe { d.assume_init() } == *s));
        }
    }
}
