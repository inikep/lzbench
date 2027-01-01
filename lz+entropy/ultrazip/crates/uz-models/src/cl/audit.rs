//! Read-only block/stream dissection for `cl` compressed segments (used by `cl_vs_bsc_audit`).

use super::*;

#[derive(Clone, Copy, Debug, Default)]
pub struct AuditSeq {
    pub pos: u32,
    pub ll: u32,
    pub ml: u32,
    pub otype: u8,
    pub off: u32,
}

#[derive(Clone, Debug, Default)]
pub struct BlockBreakdown {
    pub blk_start: usize,
    pub blk_len: usize,
    pub is_raw: bool,
    /// A block of mode 2. Its `lit_mode` is the kind of its literals, 0 to 3, and `tok_bytes` has
    /// all that its sequences take.
    pub is_fast: bool,
    pub lit_mode: u8,
    pub lit_is_o2: bool,
    pub high_prec: bool,
    pub nctx: usize,
    pub has_align4: bool,
    pub has_tok_pos4: bool,
    pub has_tok_prev: bool,
    pub tok_prev_nctx: usize,
    pub tok_map_bytes: usize,
    pub total_bytes: usize,
    pub hdr_bytes: usize,
    pub lit_map_bytes: usize,
    pub lit_table_bytes: usize,
    pub lit_payload_bytes: usize,
    pub tok_bytes: usize,
    pub off_slot_bytes: [usize; 4],
    pub align4_bytes: usize,
    pub ell_bytes: usize,
    pub eml_bytes: usize,
    pub eb_bytes: usize,
    pub eb_ll_bits: u64,
    pub eb_ml_bits: u64,
    pub eb_off_bits: u64,
    pub n_lits: usize,
    pub n_seqs: usize,
    pub last_ll: u32,
    pub init_rep: [u32; 4],
    pub seqs: Vec<AuditSeq>,
}

#[derive(Clone, Debug, Default)]
pub struct ChunkAudit {
    pub bcj_hdr_bytes: usize,
    pub blocks: Vec<BlockBreakdown>,
}

fn audit_err<T>(msg: &'static str) -> Result<T> {
    Err(Error::CorruptStream(msg.into()))
}

/// Dissects a `ClCodec` segment payload (the `encode_for_tier` output including the 10-byte
/// `traits::Block` header) against its already-decoded `decoded` bytes.
pub fn inspect_segment_payload(payload: &[u8], decoded: &[u8]) -> Result<ChunkAudit> {
    if payload.len() < 10 {
        return audit_err("audit: truncated segment header");
    }
    let level = payload[1];
    if level == 0 {
        // Stored segment.
        return Ok(ChunkAudit {
            bcj_hdr_bytes: 10,
            blocks: vec![BlockBreakdown {
                blk_start: 0,
                blk_len: decoded.len(),
                is_raw: true,
                total_bytes: payload.len() - 10,
                ..Default::default()
            }],
        });
    }
    inspect_chunk(&payload[10..], decoded)
}

/// Dissects a raw `cl` chunk (the bytes after the 10-byte `traits::Block` header).
pub fn inspect_chunk(src: &[u8], decoded: &[u8]) -> Result<ChunkAudit> {
    let mut p = 0usize;
    let end = src.len();
    if p >= end {
        return audit_err("audit: truncated chunk flags");
    }
    let chunk_flags = src[p];
    p += 1;
    let mut bcj_plain: Vec<u8> = Vec::new();
    if (chunk_flags & 1) != 0 {
        if end - p < 4 {
            return audit_err("audit: truncated bcj header");
        }
        let bcj_nsegs = get_u32(&src[p..]) as usize;
        p += 4;
        let mbytes = (bcj_nsegs + 7) >> 3;
        if end - p < mbytes {
            return audit_err("audit: truncated bcj bitmap");
        }
        let mask = &src[p..p + mbytes];
        p += mbytes;
        bcj_plain.extend_from_slice(decoded);
        for s in 0..bcj_nsegs {
            if (mask[s >> 3] & (1u8 << (s & 7))) != 0 {
                let off = s * BCJ_SEG_SIZE;
                if off < bcj_plain.len() {
                    let len = BCJ_SEG_SIZE.min(bcj_plain.len() - off);
                    bcj_x86_encode(&mut bcj_plain[off..off + len]);
                }
            }
        }
    }
    let plain_bytes: &[u8] = if bcj_plain.is_empty() { decoded } else { &bcj_plain };
    let bcj_hdr_bytes = p;

    let mut sc = DecompressScratch::new();
    let mut fast = fast_block::Decoder::new();
    let mut rep = [1u32, 4, 8, 16];
    let mut blk_start = 0usize;
    let mut blocks = Vec::new();

    while p < end {
        if end - p < 5 {
            return audit_err("audit: truncated block header");
        }
        let blk_len = get_u32(&src[p..]) as usize;
        let mode = src[p + 4];
        p += 5;
        if mode == 0 {
            if end - p < blk_len {
                return audit_err("audit: truncated raw block");
            }
            blocks.push(BlockBreakdown {
                blk_start,
                blk_len,
                is_raw: true,
                total_bytes: 5 + blk_len,
                hdr_bytes: 5,
                init_rep: rep,
                ..Default::default()
            });
            p += blk_len;
            blk_start += blk_len;
            continue;
        }
        if !matches!(mode, 1 | fast_block::MODE) || end - p < 4 {
            return audit_err("audit: invalid coded block header");
        }
        let csize = get_u32(&src[p..]) as usize;
        p += 4;
        if end - p < csize {
            return audit_err("audit: truncated coded block");
        }
        let blk_slice = &src[p..p + csize];
        p += csize;

        let mut b = BlockBreakdown {
            blk_start,
            blk_len,
            is_raw: false,
            total_bytes: 9 + csize,
            init_rep: rep,
            ..Default::default()
        };

        if mode == fast_block::MODE {
            let mut pos = blk_start;
            let parts = fast.inspect(blk_slice, blk_len, &mut rep, |ll, ml, otype, off| {
                b.seqs.push(AuditSeq { pos: pos as u32, ll: ll as u32, ml: ml as u32, otype, off });
                pos += ll + ml;
            })?;
            b.is_fast = true;
            b.lit_mode = parts.kind;
            b.n_lits = parts.n_lits;
            b.n_seqs = b.seqs.len();
            b.last_ll = parts.last as u32;
            b.hdr_bytes = 9 + parts.head;
            b.lit_table_bytes = parts.lit_tables;
            b.lit_payload_bytes = parts.lits;
            b.tok_bytes = parts.seqs;
            blocks.push(b);
            blk_start += blk_len;
            continue;
        }

        let flags = blk_slice[0];
        let lit_mode = flags & 7;
        let lit_sub_cfg = (flags >> 5) & 3;
        let high_prec = (flags & 0x80) != 0;
        let has_align4 = (flags & 8) != 0;
        let has_tok_pos4 = (flags & 16) != 0;
        let has_tok_prev = lit_mode != 4 && (flags & 32) != 0;
        b.lit_mode = lit_mode;
        b.high_prec = high_prec;
        b.has_align4 = has_align4;
        b.has_tok_pos4 = has_tok_pos4;
        b.has_tok_prev = has_tok_prev;

        let mut bp = 1usize;
        let n_lits = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("n_lits".into()))? as usize;
        let n_seqs = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("n_seqs".into()))? as usize;
        b.n_lits = n_lits;
        b.n_seqs = n_seqs;

        let mut n_offs = [0usize; 4];
        let mut n_a4 = 0usize;
        let mut last_ll = n_lits as u32;
        let mut ell_sz = 0usize;
        let mut eml_sz = 0usize;
        let mut eb_sz = 0usize;
        if n_seqs > 0 {
            for ls in 0..4 {
                n_offs[ls] = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("noff".into()))? as usize;
            }
            if has_align4 {
                n_a4 = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("na4".into()))? as usize;
            }
            last_ll = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("last_ll".into()))?;
            ell_sz = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("ell".into()))? as usize;
            eml_sz = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("eml".into()))? as usize;
            eb_sz = get_varint_u32(blk_slice, &mut bp).ok_or_else(|| Error::CorruptStream("eb".into()))? as usize;
        }
        b.last_ll = last_ll;
        b.hdr_bytes = 9 + bp;

        let lit_start = bp;
        if lit_mode <= 1 {
            b.nctx = 1;
            sc.lits.resize(n_lits + 528, 0);
            let target_pb: u8 = if high_prec { 12 } else { 11 };
            let mut lit01_valid = sc.table_hist.lit01_pb == target_pb;
            let ok = if high_prec {
                rans4_decode_with_hist::<12>(
                    blk_slice, &mut bp, &mut sc.lits[..n_lits], n_lits, 256,
                    &mut sc.rtab12, Some((&mut lit01_valid, &mut sc.table_hist.lit01)),
                )
            } else {
                rans4_decode_with_hist::<11>(
                    blk_slice, &mut bp, &mut sc.lits[..n_lits], n_lits, 256,
                    &mut sc.rtab11, Some((&mut lit01_valid, &mut sc.table_hist.lit01)),
                )
            };
            if !ok {
                return audit_err("audit: corrupt lit01");
            }
            if lit01_valid {
                sc.table_hist.lit01_pb = target_pb;
            }
            let tot_lit_stream = bp - lit_start;
            // rans4 writes table + payload; for mode 0/1 payload is ~tot - table.
            // Measure payload directly from rans4 header? Keep total in payload, table in table if known.
            b.lit_payload_bytes = tot_lit_stream;
        } else {
            let map_start = bp;
            let mut class_shift = 0u32;
            let nctx = if lit_mode <= 3 {
                let hdr = blk_slice[bp];
                bp += 1;
                let max_k = if lit_mode == 2 { 63 } else { 31 };
                if (1..=max_k).contains(&(hdr as usize)) {
                    let k = hdr as usize;
                    sc.prev_to_ctx.fill(k as u8);
                    for i in 0..k {
                        sc.prev_to_ctx[blk_slice[bp + i] as usize] = i as u8;
                    }
                    bp += k;
                    k + 1
                } else if (0x80..=0xBF).contains(&hdr) {
                    let nc = usize::from(hdr & 0x3F) + 1;
                    if !unpack_kl_ctx_map(blk_slice, &mut bp, nc, &mut sc.prev_to_ctx) {
                        return audit_err("audit: corrupt kl map");
                    }
                    sc.table_hist.lit_map = sc.prev_to_ctx;
                    sc.table_hist.lit_map_nctx = nc as u8;
                    sc.table_hist.lit_map_valid = true;
                    nc
                } else if hdr == 0xC0 {
                    sc.prev_to_ctx = sc.table_hist.lit_map;
                    sc.table_hist.lit_map_nctx as usize
                } else if lit_mode == 2 && hdr == 0xC1 {
                    sc.o2_to_ctx = sc.table_hist.lit_o2_map;
                    b.lit_is_o2 = true;
                    sc.table_hist.lit_o2_map_nctx as usize
                } else if lit_mode == 2 && (0xC2..=0xC4).contains(&hdr) {
                    let nc = match hdr {
                        0xC2 => 16usize,
                        0xC3 => 32usize,
                        _ => 64usize,
                    };
                    if !unpack_kl_o2_map(blk_slice, &mut bp, nc, &mut sc.o2_to_ctx) {
                        return audit_err("audit: corrupt kl o2 map");
                    }
                    sc.table_hist.lit_o2_map = sc.o2_to_ctx;
                    sc.table_hist.lit_o2_map_nctx = nc as u8;
                    sc.table_hist.lit_o2_map_valid = true;
                    b.lit_is_o2 = true;
                    nc
                } else {
                    return audit_err("audit: corrupt ctx hdr");
                }
            } else if lit_mode == 6 || lit_mode == 7 {
                let shift = blk_slice[bp];
                bp += 1;
                class_shift = u32::from(shift);
                256 >> shift
            } else if lit_mode == 4 {
                class_shift = u32::from(lit_sub_cfg);
                pos_sub_params(lit_sub_cfg).0
            } else {
                32
            };
            b.nctx = nctx;
            b.lit_map_bytes = bp - map_start;

            let tables_start = bp;
            let pb = check_ctx_pb(nctx, high_prec).ok_or_else(|| Error::CorruptStream("pb".into()))?;
            if sc.ctx_lut_pb != pb {
                sc.ctx_lut_synced.fill(false);
                sc.ctx_lut_pb = pb;
            }
            if pb == 10 {
                let hist = Some((
                    &mut sc.table_hist.lit_ctx_pb,
                    &mut sc.table_hist.lit_ctx,
                    &mut sc.ctx_lut_synced,
                ));
                if lit_mode == 7 {
                    sc.lits.resize(n_lits + 528, 0);
                    if !rans4q_class_decode::<10>(
                        blk_slice, &mut bp, &mut sc.lits[..n_lits], n_lits, class_shift,
                        &mut sc.ctx_dec.luts, hist,
                    ) {
                        return audit_err("audit: corrupt mode 7");
                    }
                    b.lit_payload_bytes = bp - tables_start;
                } else {
                    if !sc.ctx_dec.init_with_hist_pb::<10>(blk_slice, &mut bp, nctx, hist) {
                        return audit_err("audit: corrupt ctx10");
                    }
                    let pay = sc.ctx_dec.send_off - (sc.ctx_dec.sp_off - 8) + 4;
                    let tot = bp - tables_start;
                    b.lit_payload_bytes = pay;
                    b.lit_table_bytes = tot.saturating_sub(pay);
                }
            } else {
                init_ctx_hp_stream(lit_mode, pb, nctx, class_shift, n_lits, blk_slice, &mut bp, &mut sc)?;
                if lit_mode == 7 {
                    b.lit_payload_bytes = bp - tables_start;
                } else {
                    let pay = sc.ctx_dec.send_off - (sc.ctx_dec.sp_off - 8) + 4;
                    let tot = bp - tables_start;
                    b.lit_payload_bytes = pay;
                    b.lit_table_bytes = tot.saturating_sub(pay);
                }
            }
        }

        if n_seqs > 0 {
            let tok_start = bp;
            let mut tok_ctx_offs = [0usize; 8];
            if has_tok_pos4 {
                let c0 = get_varint_u32(blk_slice, &mut bp).unwrap() as usize;
                let c1 = get_varint_u32(blk_slice, &mut bp).unwrap() as usize;
                let c2 = get_varint_u32(blk_slice, &mut bp).unwrap() as usize;
                let c3 = n_seqs - c0 - c1 - c2;
                let n_tok_p4 = [c0, c1, c2, c3];
                sc.tokens.resize(n_seqs + 128, 0);
                let mut off = 0usize;
                for p4 in 0..4 {
                    tok_ctx_offs[p4] = off;
                    let cnt = n_tok_p4[p4];
                    if !rans4_decode_with_hist::<12>(
                        blk_slice, &mut bp, &mut sc.tokens[off..off + cnt], cnt, 244,
                        &mut sc.rtab12, Some((&mut sc.table_hist.tok_p4_valid[p4], &mut sc.table_hist.tok_p4[p4])),
                    ) {
                        return audit_err("audit: corrupt tok_p4");
                    }
                    off += cnt + 32;
                }
            } else if has_tok_prev {
                let tp_hdr = blk_slice[bp];
                bp += 1;
                let nctx = match tp_hdr {
                    0x00 => {
                        for i in 0..256 {
                            sc.tok_prev_map[i] = (i >> 6) as u8;
                        }
                        4usize
                    }
                    0x01 => {
                        for i in 0..256 {
                            sc.tok_prev_map[i] = (i >> 5) as u8;
                        }
                        8usize
                    }
                    0x83 | 0x87 => {
                        let nc = if tp_hdr == 0x83 { 4usize } else { 8usize };
                        if !unpack_tok_prev_map(blk_slice, &mut bp, nc, &mut sc.tok_prev_map) {
                            return audit_err("audit: corrupt tok_prev map");
                        }
                        sc.table_hist.tok_prev_map = sc.tok_prev_map;
                        sc.table_hist.tok_prev_map_nctx = nc as u8;
                        sc.table_hist.tok_prev_map_valid = true;
                        nc
                    }
                    0xC0 => {
                        sc.tok_prev_map = sc.table_hist.tok_prev_map;
                        sc.table_hist.tok_prev_map_nctx as usize
                    }
                    _ => return audit_err("audit: corrupt tok_prev hdr"),
                };
                b.tok_prev_nctx = nctx;
                b.tok_map_bytes = bp - tok_start;
                let mut n_tok_ctx = [0usize; 8];
                let mut sum = 0usize;
                for c in 0..nctx - 1 {
                    let cnt = get_varint_u32(blk_slice, &mut bp).unwrap() as usize;
                    n_tok_ctx[c] = cnt;
                    sum += cnt;
                }
                n_tok_ctx[nctx - 1] = n_seqs - sum;
                sc.tokens.resize(n_seqs + nctx * 32, 0);
                let mut off = 0usize;
                for c in 0..nctx {
                    tok_ctx_offs[c] = off;
                    let cnt = n_tok_ctx[c];
                    if !rans4_decode_with_hist::<12>(
                        blk_slice,
                        &mut bp,
                        &mut sc.tokens[off..off + cnt],
                        cnt,
                        244,
                        &mut sc.rtab12,
                        Some((
                            &mut sc.table_hist.tok_prev_valid[c],
                            &mut sc.table_hist.tok_prev[c],
                        )),
                    ) {
                        return audit_err("audit: corrupt tok_prev");
                    }
                    off += cnt + 32;
                }
            } else {
                sc.tokens.resize(n_seqs, 0);
                if !rans4_decode_with_hist::<12>(
                    blk_slice, &mut bp, &mut sc.tokens[..n_seqs], n_seqs, 244,
                    &mut sc.rtab12, Some((&mut sc.table_hist.tok_valid, &mut sc.table_hist.tok)),
                ) {
                    return audit_err("audit: corrupt tok");
                }
            }
            b.tok_bytes = bp - tok_start;

            for ls in 0..4 {
                let os_start = bp;
                sc.off_slots[ls].resize(n_offs[ls] + 32, 0);
                if !rans4_decode_with_hist::<10>(
                    blk_slice, &mut bp, &mut sc.off_slots[ls][..n_offs[ls]], n_offs[ls], 64,
                    &mut sc.rtab10, Some((&mut sc.table_hist.off_valid[ls], &mut sc.table_hist.off[ls])),
                ) {
                    return audit_err("audit: corrupt off_slot");
                }
                b.off_slot_bytes[ls] = bp - os_start;
            }
            if has_align4 {
                let a4_start = bp;
                sc.align4.resize(n_a4 + 32, 0);
                if !rans4_decode_with_hist::<10>(
                    blk_slice, &mut bp, &mut sc.align4[..n_a4], n_a4, 16,
                    &mut sc.rtab10, Some((&mut sc.table_hist.align4_valid, &mut sc.table_hist.align4)),
                ) {
                    return audit_err("audit: corrupt align4");
                }
                b.align4_bytes = bp - a4_start;
            }
            let ell_start = bp;
            sc.extra_ll.resize(ell_sz + 32, 0);
            if !rans4_decode_with_hist::<10>(
                blk_slice, &mut bp, &mut sc.extra_ll[..ell_sz], ell_sz, 48,
                &mut sc.rtab10, Some((&mut sc.table_hist.ell_valid, &mut sc.table_hist.ell)),
            ) {
                return audit_err("audit: corrupt ell");
            }
            b.ell_bytes = bp - ell_start;

            let eml_start = bp;
            sc.extra_ml.resize(eml_sz + 32, 0);
            if !rans4_decode_with_hist::<10>(
                blk_slice, &mut bp, &mut sc.extra_ml[..eml_sz], eml_sz, 48,
                &mut sc.rtab10, Some((&mut sc.table_hist.eml_valid, &mut sc.table_hist.eml)),
            ) {
                return audit_err("audit: corrupt eml");
            }
            b.eml_bytes = bp - eml_start;
            b.eb_bytes = eb_sz;
            let eb_slice = &blk_slice[bp..bp + eb_sz];

            // Replay sequences to recover exact (pos, ll, ml, otype, off) and extra-bit attribution.
            let mut bit_idx = 0usize;
            let read_bits = |bit_idx: &mut usize, nb: u32| -> u32 {
                if nb == 0 {
                    return 0;
                }
                let mut v = 0u32;
                for k in 0..nb as usize {
                    let bi = *bit_idx + k;
                    let byte = eb_slice.get(bi >> 3).copied().unwrap_or(0);
                    v |= u32::from((byte >> (bi & 7)) & 1) << k;
                }
                *bit_idx += nb as usize;
                v
            };

            let mut tp_i = tok_ctx_offs;
            let mut os_i = [0usize; 4];
            let mut a4_i = 0usize;
            let mut ell_i = 0usize;
            let mut eml_i = 0usize;
            let mut pos = blk_start;
            b.seqs.reserve(n_seqs);
            for si in 0..n_seqs {
                let tok = if has_tok_pos4 {
                    let p4 = pos & 3;
                    let t = sc.tokens[tp_i[p4]];
                    tp_i[p4] += 1;
                    t
                } else if has_tok_prev {
                    let prev = if pos > 0 { plain_bytes[pos - 1] } else { 0 };
                    let tc = sc.tok_prev_map[prev as usize] as usize;
                    let t = sc.tokens[tp_i[tc]];
                    tp_i[tc] += 1;
                    t
                } else {
                    sc.tokens[si]
                };
                let te = TOK_LUT[tok as usize];
                let llc = te & 3;
                let ll = if llc < 3 {
                    llc
                } else {
                    let ls = sc.extra_ll[ell_i] as usize;
                    ell_i += 1;
                    let eb = u32::from(LEN_TABLES.ebits[ls]);
                    let ev = read_bits(&mut bit_idx, eb);
                    b.eb_ll_bits += u64::from(eb);
                    3 + LEN_TABLES.base[ls] + ev
                };
                let seq_pos = pos as u32;
                pos += ll as usize;

                if (te & (1u32 << 9)) != 0 {
                    b.seqs.push(AuditSeq { pos: seq_pos, ll, ml: 1, otype: 0, off: rep[0] });
                    pos += 1;
                    continue;
                }
                let otype = ((te >> 6) & 7) as u8;
                let mlc = (te >> 2) & 15;
                let ml = if mlc < 11 {
                    mlc + 2
                } else {
                    let ms = sc.extra_ml[eml_i] as usize;
                    eml_i += 1;
                    let eb = u32::from(LEN_TABLES.ebits[ms]);
                    let ev = read_bits(&mut bit_idx, eb);
                    b.eb_ml_bits += u64::from(eb);
                    13 + LEN_TABLES.base[ms] + ev
                };
                let off = if otype == 4 {
                    let ls = (te >> 16) as usize;
                    let slot = sc.off_slots[ls][os_i[ls]] as usize;
                    os_i[ls] += 1;
                    let oe = OFF_TABLES[slot];
                    let eb = oe.ebits;
                    let ev = if has_align4 && eb >= 4 {
                        let a4 = u32::from(sc.align4[a4_i]);
                        a4_i += 1;
                        let hi_eb = eb - 4;
                        let hi = read_bits(&mut bit_idx, hi_eb);
                        b.eb_off_bits += u64::from(hi_eb);
                        (hi << 4) | a4
                    } else {
                        let v = read_bits(&mut bit_idx, eb);
                        b.eb_off_bits += u64::from(eb);
                        v
                    };
                    oe.base + ev
                } else {
                    rep[otype as usize]
                };
                apply_rep_update(&mut rep, otype, off);
                b.seqs.push(AuditSeq { pos: seq_pos, ll, ml, otype, off });
                pos += ml as usize;
            }
        }
        blocks.push(b);
        blk_start += blk_len;
    }

    Ok(ChunkAudit { bcj_hdr_bytes, blocks })
}
