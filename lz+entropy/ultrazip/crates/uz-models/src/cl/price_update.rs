//! Price update of the optimal parser: histograms of a block's parse, turned into the costs of
//! the next DP pass.

use super::*;

fn fill_cnt256_from_parse<const SUB: bool>(
    src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    prev_cnt: &[u32; 256],
    hs: &mut LitModeHistScratch,
) {
    hs.clear_cnt256_active(prev_cnt);
    let mut rep = *init_rep;
    let mut pos = blk_start;
    let mut fill_lits = |count: u32, pos: &mut usize, rep0: u32| {
        let r0 = rep0 as usize;
        for _ in 0..count {
            let p = *pos;
            let c = src[p];
            let prev = if p > 0 { src[p - 1] } else { 0 };
            let sym = if SUB {
                let ref_b = if p >= r0 { src[p - r0] } else { 0 };
                c.wrapping_sub(ref_b)
            } else {
                c
            };
            hs.cnt256[prev as usize][sym as usize] += 1;
            *pos = p + 1;
        }
    };
    for s in seqs {
        fill_lits(s.ll, &mut pos, rep[0]);
        if s.ml >= 2 {
            apply_rep_update(&mut rep, s.off_type(), s.off());
        }
        pos += s.ml as usize;
    }
    fill_lits(last_ll, &mut pos, rep[0]);
}

fn fill_pos_sub_from_parse(
    src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    cfg: u8,
    rows: &mut [[u32; 256]; 64],
    tots: &mut [u32; 64],
) {
    let (nctx, pos_mask, pos_sh, prev_sh) = pos_sub_params(cfg);
    for row in &mut rows[..nctx] {
        row.fill(0);
    }
    tots[..nctx].fill(0);
    let mut rep = *init_rep;
    let mut pos = blk_start;
    let mut fill_lits = |count: u32, pos: &mut usize, rep0: u32| {
        let r0 = rep0 as usize;
        for _ in 0..count {
            let p = *pos;
            let c = src[p];
            let prev = if p > 0 { src[p - 1] } else { 0 };
            let ref_b = if p >= r0 { src[p - r0] } else { 0 };
            let d = c.wrapping_sub(ref_b);
            let ctx = ((p & pos_mask) << pos_sh) | ((prev as usize) >> prev_sh);
            rows[ctx][d as usize] += 1;
            tots[ctx] += 1;
            *pos = p + 1;
        }
    };
    for s in seqs {
        fill_lits(s.ll, &mut pos, rep[0]);
        if s.ml >= 2 {
            apply_rep_update(&mut rep, s.off_type(), s.off());
        }
        pos += s.ml as usize;
    }
    fill_lits(last_ll, &mut pos, rep[0]);
}

/// Visits every literal `(c, prev1, prev2_cls4)` of a block parse `(seqs, last_ll)`.
#[inline]
fn for_each_parse_lit_o2(
    src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    mut f: impl FnMut(u8, u8, u8),
) {
    let mut pos = blk_start;
    let mut visit = |count: u32, pos: &mut usize| {
        for _ in 0..count {
            let p = *pos;
            let c = src[p];
            let prev = if p > 0 { src[p - 1] } else { 0 };
            let prev2 = if p > 1 { src[p - 2] } else { 0 };
            f(c, prev, PREV2_CLS4[prev2 as usize]);
            *pos = p + 1;
        }
    };
    for s in seqs {
        visit(s.ll, &mut pos);
        pos += s.ml as usize;
    }
    visit(last_ll, &mut pos);
}

#[allow(clippy::too_many_arguments)]
fn eval_o2_lit_cands_from_parse(
    src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    n_lits: usize,
    allow_hp: bool,
    hist: &TableHistory,
    hs: &mut LitModeHistScratch,
    cands: &mut [LitCand],
    ncands: &mut usize,
) {
    // 1. Sticky O2 reuse (`0xC1`).
    if hist.lit_o2_map_valid && matches!(hist.lit_o2_map_nctx, 16 | 32 | 64) {
        let hn = usize::from(hist.lit_o2_map_nctx);
        for row in &mut hs.rows64[..hn] {
            row.fill(0);
        }
        let mut tots = [0u32; 64];
        for_each_parse_lit_o2(src, blk_start, seqs, last_ll, |c, prev, c2| {
            let st = ((c2 as usize) << 8) | (prev as usize);
            let cls = hist.lit_o2_map[st] as usize;
            hs.rows64[cls][c as usize] += 1;
            tots[cls] += 1;
        });
        let (b10, loss10) =
            score_ctx_rows_loss::<10>(&hs.rows64[..hn], &tots[..hn], &hist.lit_ctx_pb, &hist.lit_ctx);
        let (est_st, hp_st) = select_hp_cand(hn, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
            12 => score_ctx_rows_loss::<12>(&hs.rows64[..hn], &tots[..hn], &hist.lit_ctx_pb, &hist.lit_ctx),
            _ => score_ctx_rows_loss::<11>(&hs.rows64[..hn], &tots[..hn], &hist.lit_ctx_pb, &hist.lit_ctx),
        });
        cands[*ncands] = LitCand {
            est: est_st + 1.0,
            kind: LitKind::KlO2StickyRaw(hn as u8),
            high_prec: hp_st,
        };
        *ncands += 1;
    }

    // 2. Top-256 projected fresh O2 KL clustering (16/32/64 clusters).
    let mut o2_tot = [0u32; 1024];
    for_each_parse_lit_o2(src, blk_start, seqs, last_ll, |_c, prev, c2| {
        let st = ((c2 as usize) << 8) | (prev as usize);
        o2_tot[st] += 1;
    });
    let mut best_p1_st = [0u16; 256];
    let mut best_p1_cnt = [0u32; 256];
    let mut active_o2 = [0u16; 1024];
    let mut n_act_o2 = 0usize;
    for st in 0..1024usize {
        let cnt = o2_tot[st];
        if cnt != 0 {
            active_o2[n_act_o2] = st as u16;
            n_act_o2 += 1;
            let p1 = st & 0xFF;
            if cnt > best_p1_cnt[p1] {
                best_p1_cnt[p1] = cnt;
                best_p1_st[p1] = st as u16;
            }
        }
    }
    if n_act_o2 <= 16 {
        return;
    }
    sort_o2_by_count(&mut active_o2[..n_act_o2], &o2_tot);
    let n_direct = if n_act_o2 <= 256 { n_act_o2 } else { 255 };
    let mut state_slot = [u8::MAX; 1024];
    let mut slot_rep = [0u16; 256];
    for slot in 0..n_direct {
        let st = active_o2[slot];
        state_slot[st as usize] = slot as u8;
        slot_rep[slot] = st;
    }
    let mut used_fallback = false;
    for &st_u16 in &active_o2[n_direct..n_act_o2] {
        let st = st_u16 as usize;
        let sib = best_p1_st[st & 0xFF] as usize;
        let s_slot = state_slot[sib];
        if s_slot != u8::MAX {
            state_slot[st] = s_slot;
        } else {
            state_slot[st] = 255;
            if !used_fallback {
                slot_rep[255] = st_u16;
                used_fallback = true;
            }
        }
    }

    let mut slot_tot = [0u32; 256];
    for &st_u16 in &active_o2[..n_act_o2] {
        let st = st_u16 as usize;
        slot_tot[state_slot[st] as usize] += o2_tot[st];
    }
    hs.clear_cnt256_active(&slot_tot);
    for_each_parse_lit_o2(src, blk_start, seqs, last_ll, |c, prev, c2| {
        let st = ((c2 as usize) << 8) | (prev as usize);
        hs.cnt256[state_slot[st] as usize][c as usize] += 1;
    });

    let mut nz_off = [0u32; 257];
    let mut order = [0usize; 256];
    let n_act = prepare_kl_rows(
        &hs.cnt256,
        &slot_tot,
        &mut hs.kl_nz_sym,
        &mut nz_off,
        &mut order,
    );

    let specs: &[(usize, u8, usize, f64)] = &[
        (16usize, 0u8, 16384usize, 513.0f64),
        (32usize, 1u8, 16384usize, 769.0f64),
        (64usize, 2u8, 32768usize, 769.0f64),
    ];
    for &(k, map_idx, min_lits, map_bytes) in specs {
        if n_lits < min_lits || n_act <= k {
            continue;
        }
        let mut warm_buf = [0u8; 256];
        let warm = if hist.lit_o2_map_valid && usize::from(hist.lit_o2_map_nctx) == k {
            for slot in 0..256 {
                warm_buf[slot] = hist.lit_o2_map[slot_rep[slot] as usize];
            }
            Some(&warm_buf)
        } else {
            None
        };
        let mut slot_map = [0u8; 256];
        kl_means_prepared(
            &hs.cnt256,
            &slot_tot,
            &order[..n_act],
            &hs.kl_nz_sym,
            &nz_off,
            k,
            6,
            warm,
            Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
            &mut hs.rows64,
            &mut hs.kl_work,
            &mut slot_map,
        );
        let (b10, loss10) = score_map_rows_loss::<10>(
            &hs.cnt256,
            &slot_tot,
            &slot_map,
            k,
            &mut hs.rows64,
            &hist.lit_ctx_pb,
            &hist.lit_ctx,
        );
        let (est_kl, hp_kl) =
            select_hp_cand(k, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                12 => score_map_rows_loss::<12>(
                    &hs.cnt256,
                    &slot_tot,
                    &slot_map,
                    k,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                ),
                _ => score_map_rows_loss::<11>(
                    &hs.cnt256,
                    &slot_tot,
                    &slot_map,
                    k,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                ),
            });
        let o2_out = &mut hs.kl_o2_maps[map_idx as usize];
        for st in 0..1024usize {
            let sl = state_slot[st];
            o2_out[st] = if sl != u8::MAX {
                slot_map[sl as usize]
            } else {
                let sib = best_p1_st[st & 0xFF] as usize;
                let s_sl = state_slot[sib];
                if s_sl != u8::MAX {
                    slot_map[s_sl as usize]
                } else {
                    0
                }
            };
        }
        cands[*ncands] = LitCand {
            est: est_kl + map_bytes,
            kind: LitKind::KlO2FreshRaw(k as u8, map_idx),
            high_prec: hp_kl,
        };
        *ncands += 1;
    }
}

/// Fits `pm` to a parse. After the `last` pass of a block, `hs.costs` keeps what the emission of
/// this parse would work out again.
#[allow(clippy::too_many_arguments)]
pub(super) fn update_prices_from_parse(
    src: &[u8],
    blk_start: usize,
    seqs: &[Seq],
    last_ll: u32,
    init_rep: &[u32; 4],
    hist: &TableHistory,
    pm: &mut PriceModel,
    hs: &mut LitModeHistScratch,
    last: bool,
) {
    let mut prev_cnt = [0u32; 256];
    let mut cnt_o0 = [0u32; 256];
    let mut cnt_sub = [0u32; 256];
    let mut cnt_tok = [0u32; 244];
    let mut cnt_tok_p4 = [[0u32; 244]; 4];
    let mut tot_tok_p4 = [0u32; 4];
    let mut cnt_slot = [[0u32; 64]; 4];
    let mut cnt_a4 = [0u32; 16];
    let mut cnt_ell = [0u32; 48];
    let mut cnt_eml = [0u32; 48];
    let mut tot_lit: u32 = 0;
    let mut tot_tok: u32 = 0;
    let mut tot_slot = [0u32; 4];
    let mut tot_a4: u32 = 0;
    let mut tot_ell: u32 = 0;
    let mut tot_eml: u32 = 0;

    hs.clear_counts();
    let mut tot_p4raw = [0u32; 32];

    let mut rep = *init_rep;
    let mut pos = blk_start;
    let mut count_lits = |count: u32, pos: &mut usize, rep0: u32| {
        let r0 = rep0 as usize;
        for _ in 0..count {
            let p = *pos;
            let c = src[p];
            let prev = if p > 0 { src[p - 1] } else { 0 };
            let ref_b = if p >= r0 { src[p - r0] } else { 0 };
            let d = c.wrapping_sub(ref_b);
            prev_cnt[prev as usize] += 1;
            cnt_o0[c as usize] += 1;
            cnt_sub[d as usize] += 1;
            hs.cnt256[prev as usize][c as usize] += 1;
            let p4r = ((p & 3) << 3) | ((prev as usize) >> 5);
            hs.cnt_p4raw[p4r][c as usize] += 1;
            tot_p4raw[p4r] += 1;
            tot_lit += 1;
            *pos = p + 1;
        }
    };

    for s in seqs {
        let seq_p4 = pos & 3;
        count_lits(s.ll, &mut pos, rep[0]);
        let llc = if s.ll < 3 { s.ll } else { 3 };
        if s.ll >= 3 {
            let (ls, _, _) = len_to_slot(s.ll - 3);
            cnt_ell[ls as usize] += 1;
            tot_ell += 1;
        }
        if s.ml == 1 {
            let tok_sym = (240 + llc) as usize;
            cnt_tok[tok_sym] += 1;
            cnt_tok_p4[seq_p4][tok_sym] += 1;
            tot_tok_p4[seq_p4] += 1;
            tot_tok += 1;
            pos += 1;
            continue;
        }
        let m = s.ml - 2;
        let mlc = if m < 11 { m } else { 11 };
        if m >= 11 {
            let (ms, _, _) = len_to_slot(m - 11);
            cnt_eml[ms as usize] += 1;
            tot_eml += 1;
        }
        let tok_sym = (s.off_type() as usize) * 48 + (mlc as usize) * 4 + (llc as usize);
        cnt_tok[tok_sym] += 1;
        cnt_tok_p4[seq_p4][tok_sym] += 1;
        tot_tok_p4[seq_p4] += 1;
        tot_tok += 1;
        if s.off_type() == 4 {
            let (slot, ev, eb) = offset_to_slot(s.off());
            let ls = if s.ml >= 5 { 3usize } else { (s.ml - 2) as usize };
            cnt_slot[ls][slot as usize] += 1;
            tot_slot[ls] += 1;
            if eb >= 4 {
                cnt_a4[(ev & 15) as usize] += 1;
                tot_a4 += 1;
            }
        }
        apply_rep_update(&mut rep, s.off_type(), s.off());
        pos += s.ml as usize;
    }
    count_lits(last_ll, &mut pos, rep[0]);

    let mut list64 = [0u8; 64];
    let mut map64 = [0u8; 256];
    let k64 = build_prev_ctx_map(&prev_cnt, 63, &mut map64, &mut list64);
    let k32 = k64.min(31);
    let map32 = map64.map(|rank| rank.min(31));

    let n_lits = tot_lit as usize;
    let nl_f = f64::from(tot_lit);
    let allow_hp_o0 = n_lits >= 4096;
    let allow_hp = n_lits >= 8192;

    let mut cands = [LitCand {
        est: f64::INFINITY,
        kind: LitKind::Order0Raw,
        high_prec: false,
    }; 36];
    let mut ncands: usize = 0;
    let (b0, hp0) = score_order0_adaptive(&cnt_o0, tot_lit, hist.lit01_pb, &hist.lit01, allow_hp_o0);
    let (b1, hp1) = score_order0_adaptive(&cnt_sub, tot_lit, hist.lit01_pb, &hist.lit01, allow_hp_o0);
    cands[ncands] = LitCand { est: b0, kind: LitKind::Order0Raw, high_prec: hp0 };
    ncands += 1;
    cands[ncands] = LitCand { est: b1, kind: LitKind::Order0Sub, high_prec: hp1 };
    ncands += 1;

    // The prices take the first cut only. The emission compares the others too.
    let mut topk_raw = LitCands::default();
    score_topk_splits(
        &hs.cnt256,
        &prev_cnt,
        &map64,
        &list64,
        k64,
        if last { &[63, 47, 31, 15] } else { &[63] },
        &hist.lit_ctx_pb,
        &hist.lit_ctx,
        false,
        allow_hp,
        &mut topk_raw.list,
        &mut topk_raw.n,
    );
    cands[ncands] = topk_raw.list[0];
    ncands += 1;
    let (b_p4, loss_p4) =
        score_ctx_rows_loss::<10>(&hs.cnt_p4raw, &tot_p4raw, &hist.lit_ctx_pb, &hist.lit_ctx);
    let (est_p4, hp_p4) = select_hp_cand(32, b_p4, loss_p4, allow_hp, &hist.lit_ctx_pb, |_| {
        score_ctx_rows_loss::<11>(&hs.cnt_p4raw, &tot_p4raw, &hist.lit_ctx_pb, &hist.lit_ctx)
    });
    cands[ncands] = LitCand { est: est_p4, kind: LitKind::Pos4Raw, high_prec: hp_p4 };
    ncands += 1;

    for c in 0..64 {
        let mut row = [0u32; 256];
        for p in c * 4..(c + 1) * 4 {
            if prev_cnt[p] == 0 {
                continue;
            }
            let rsrc = &hs.cnt256[p];
            for s in 0..256 {
                row[s] += rsrc[s];
            }
        }
        hs.rows64[c] = row;
    }
    for shift in 2..=5u8 {
        let classes = 256usize >> shift;
        if shift > 2 {
            for c in 0..classes {
                let lo = hs.rows64[2 * c];
                let hi = hs.rows64[2 * c + 1];
                for (dst, (a, b)) in hs.rows64[c].iter_mut().zip(lo.iter().zip(&hi)) {
                    *dst = a + b;
                }
            }
        }
        let (b10, loss10) =
            class_bytes_loss::<10>(&hs.rows64[..classes], &hist.lit_ctx_pb, &hist.lit_ctx);
        let (est_cls, hp_cls) =
            select_hp_cand(classes, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                12 => class_bytes_loss::<12>(&hs.rows64[..classes], &hist.lit_ctx_pb, &hist.lit_ctx),
                _ => class_bytes_loss::<11>(&hs.rows64[..classes], &hist.lit_ctx_pb, &hist.lit_ctx),
            });
        cands[ncands] = LitCand {
            est: CTX_STREAM_OVERHEAD + est_cls,
            kind: LitKind::ClassShift(shift),
            high_prec: hp_cls,
        };
        ncands += 1;
    }

    if hist.lit_map_valid {
        let hn = usize::from(hist.lit_map_nctx);
        if (2..=64).contains(&hn) {
            let (b10, loss10) = score_map_rows_loss::<10>(
                &hs.cnt256,
                &prev_cnt,
                &hist.lit_map,
                hn,
                &mut hs.rows64,
                &hist.lit_ctx_pb,
                &hist.lit_ctx,
            );
            let (est_st, hp_st) =
                select_hp_cand(hn, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                    12 => score_map_rows_loss::<12>(&hs.cnt256, &prev_cnt, &hist.lit_map, hn, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                    _ => score_map_rows_loss::<11>(&hs.cnt256, &prev_cnt, &hist.lit_map, hn, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                });
            cands[ncands] =
                LitCand { est: est_st + 1.0, kind: LitKind::KlStickyRaw(hn as u8), high_prec: hp_st };
            ncands += 1;
        }
    }

    if n_lits >= 4096 && b0 <= b1 + nl_f * 0.05 {
        let mut nz_off = [0u32; 257];
        let mut order = [0usize; 256];
        let n_act = prepare_kl_rows(
            &hs.cnt256,
            &prev_cnt,
            &mut hs.kl_nz_sym,
            &mut nz_off,
            &mut order,
        );
        for &(k, map_idx, min_lits, map_bytes) in &[
            (16usize, 0u8, 4096usize, 128.0f64),
            (32usize, 1u8, 16384usize, 192.0f64),
            (64usize, 2u8, 65536usize, 192.0f64),
        ] {
            if n_lits >= min_lits && n_act > k {
                let warm = if hist.lit_map_valid && usize::from(hist.lit_map_nctx) == k {
                    Some(&hist.lit_map)
                } else {
                    None
                };
                kl_means_prepared(
                    &hs.cnt256,
                    &prev_cnt,
                    &order[..n_act],
                    &hs.kl_nz_sym,
                    &nz_off,
                    k,
                    6,
                    warm,
                    Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
                    &mut hs.rows64,
                    &mut hs.kl_work,
                    &mut hs.kl_maps[map_idx as usize],
                );
                let (b10, loss10) = score_map_rows_loss::<10>(
                    &hs.cnt256,
                    &prev_cnt,
                    &hs.kl_maps[map_idx as usize],
                    k,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                );
                let (est_kl, hp_kl) =
                    select_hp_cand(k, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                        12 => score_map_rows_loss::<12>(&hs.cnt256, &prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                        _ => score_map_rows_loss::<11>(&hs.cnt256, &prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                    });
                cands[ncands] = LitCand {
                    est: est_kl + map_bytes,
                    kind: LitKind::KlFreshRaw(k as u8, map_idx),
                    high_prec: hp_kl,
                };
                ncands += 1;
            }
        }
    }

    let best_raw = cands[..ncands]
        .iter()
        .filter(|c| !matches!(c.kind, LitKind::Order0Sub))
        .map(|c| c.est)
        .fold(f64::INFINITY, f64::min);
    let mut cnt256_is_sub = false;
    let mut topk_sub = LitCands::default();
    if b1 <= b0 + nl_f * 0.15 {
        fill_cnt256_from_parse::<true>(src, blk_start, seqs, last_ll, init_rep, &prev_cnt, hs);
        cnt256_is_sub = true;
        score_topk_splits(
            &hs.cnt256,
            &prev_cnt,
            &map32,
            &list64,
            k32,
            if last { &[31, 15] } else { &[31] },
            &hist.lit_ctx_pb,
            &hist.lit_ctx,
            true,
            allow_hp,
            &mut topk_sub.list,
            &mut topk_sub.n,
        );
        cands[ncands] = topk_sub.list[0];
        ncands += 1;
        if hist.lit_map_valid {
            let hn = usize::from(hist.lit_map_nctx);
            if (2..=32).contains(&hn) {
                let (b10, loss10) = score_map_rows_loss::<10>(
                    &hs.cnt256,
                    &prev_cnt,
                    &hist.lit_map,
                    hn,
                    &mut hs.rows64,
                    &hist.lit_ctx_pb,
                    &hist.lit_ctx,
                );
                let (est_st, hp_st) =
                    select_hp_cand(hn, b10, loss10, allow_hp, &hist.lit_ctx_pb, |pb| match pb {
                        12 => score_map_rows_loss::<12>(&hs.cnt256, &prev_cnt, &hist.lit_map, hn, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                        _ => score_map_rows_loss::<11>(&hs.cnt256, &prev_cnt, &hist.lit_map, hn, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx),
                    });
                cands[ncands] =
                    LitCand { est: est_st + 1.0, kind: LitKind::KlStickySub(hn as u8), high_prec: hp_st };
                ncands += 1;
            }
        }
        if n_lits >= 4096 && b1 <= b0 + nl_f * 0.05 {
            let mut nz_off = [0u32; 257];
            let mut order = [0usize; 256];
            let n_act = prepare_kl_rows(
                &hs.cnt256,
                &prev_cnt,
                &mut hs.kl_nz_sym,
                &mut nz_off,
                &mut order,
            );
            for &(k, map_idx, min_lits, map_bytes) in
                &[(8usize, 3u8, 4096usize, 128.0f64), (16usize, 4u8, 16384usize, 128.0f64)]
            {
                if n_lits >= min_lits && n_act > k {
                    let warm = if hist.lit_map_valid && usize::from(hist.lit_map_nctx) == k {
                        Some(&hist.lit_map)
                    } else {
                        None
                    };
                    kl_means_prepared(
                        &hs.cnt256,
                        &prev_cnt,
                        &order[..n_act],
                        &hs.kl_nz_sym,
                        &nz_off,
                        k,
                        6,
                        warm,
                        Some((&hist.lit_ctx_pb, &hist.lit_ctx)),
                        &mut hs.rows64,
                        &mut hs.kl_work,
                        &mut hs.kl_maps[map_idx as usize],
                    );
                    let (b10, loss10) = score_map_rows_loss::<10>(
                        &hs.cnt256,
                        &prev_cnt,
                        &hs.kl_maps[map_idx as usize],
                        k,
                        &mut hs.rows64,
                        &hist.lit_ctx_pb,
                        &hist.lit_ctx,
                    );
                    let (est_kl, hp_kl) =
                        select_hp_cand(k, b10, loss10, allow_hp, &hist.lit_ctx_pb, |_| {
                            score_map_rows_loss::<12>(&hs.cnt256, &prev_cnt, &hs.kl_maps[map_idx as usize], k, &mut hs.rows64, &hist.lit_ctx_pb, &hist.lit_ctx)
                        });
                    cands[ncands] = LitCand {
                        est: est_kl + map_bytes,
                        kind: LitKind::KlFreshSub(k as u8, map_idx),
                        high_prec: hp_kl,
                    };
                    ncands += 1;
                }
            }
        }
        if tot_lit >= 64 && b1 <= best_raw + nl_f * 0.12 && b1 <= b0 + nl_f * 0.10 {
            let mut tots = [0u32; 64];
            fill_pos_sub_from_parse(
                src,
                blk_start,
                seqs,
                last_ll,
                init_rep,
                1,
                &mut hs.rows64,
                &mut tots,
            );
            score_pos_sub_pair(
                &mut hs.rows64,
                &mut tots,
                32,
                [1, 0],
                &hist.lit_ctx_pb,
                &hist.lit_ctx,
                allow_hp,
                &mut cands,
                &mut ncands,
            );
            fill_pos_sub_from_parse(
                src,
                blk_start,
                seqs,
                last_ll,
                init_rep,
                3,
                &mut hs.rows64,
                &mut tots,
            );
            score_pos_sub_pair(
                &mut hs.rows64,
                &mut tots,
                64,
                [3, 2],
                &hist.lit_ctx_pb,
                &hist.lit_ctx,
                allow_hp,
                &mut cands,
                &mut ncands,
            );
        }
    }

    let mut cnt256_is_o2 = false;
    if n_lits >= 16384 && b0 <= b1 + nl_f * 0.05 {
        eval_o2_lit_cands_from_parse(
            src,
            blk_start,
            seqs,
            last_ll,
            n_lits,
            allow_hp,
            hist,
            hs,
            &mut cands,
            &mut ncands,
        );
        cnt256_is_o2 = true;
    }

    debug_assert!(ncands <= cands.len());
    if last {
        let lits = LitCands { list: cands, n: ncands };
        hs.costs = ParseCosts { lits, topk_raw, topk_sub, toks: None };
    }
    let mut best_idx = 0usize;
    for idx in 1..ncands {
        if cands[idx].est < cands[best_idx].est {
            best_idx = idx;
        }
    }
    let best_cand = cands[best_idx];
    let winner = best_cand.kind;
    if (cnt256_is_sub || cnt256_is_o2)
        && matches!(
            winner,
            LitKind::TopKRaw(_)
                | LitKind::ClassShift(_)
                | LitKind::KlStickyRaw(_)
                | LitKind::KlFreshRaw(_, _)
        )
    {
        fill_cnt256_from_parse::<false>(src, blk_start, seqs, last_ll, init_rep, &prev_cnt, hs);
    } else if cnt256_is_o2
        && matches!(
            winner,
            LitKind::TopKSub(_) | LitKind::KlStickySub(_) | LitKind::KlFreshSub(_, _)
        )
    {
        fill_cnt256_from_parse::<true>(src, blk_start, seqs, last_ll, init_rep, &prev_cnt, hs);
    }

    fn fill_kl_costs<const PROB_BITS: u32>(cnt: &[u32], tot: u32, dst: &mut [u16]) {
        let nsym = cnt.len();
        if tot == 0 {
            dst.fill((8 * PRICE_SCALE) as u16);
            return;
        }
        let mut freqs = [0u16; 256];
        let (active, single) = rans::normalize_freqs::<PROB_BITS>(cnt, &mut freqs[..nsym]);
        let zc = PriceModel::freq_to_cost(0, tot, nsym as u32)
            .max(((PROB_BITS + 1) * PRICE_SCALE) as u16);
        if active <= 1 {
            dst.fill(zc);
            if active == 1 {
                dst[single] = 4;
            }
            return;
        }
        let pb = f64::from(PROB_BITS);
        let scale = f64::from(PRICE_SCALE);
        let max_c = (16 * PRICE_SCALE) as i32;
        for i in 0..nsym {
            let f = freqs[i];
            dst[i] = if f == 0 {
                zc
            } else {
                let c = ((pb - log2_u16(f)) * scale).round() as i32;
                c.clamp(4, max_c) as u16
            };
        }
    }
    let fill_kl_costs_pb = |pb: u8, cnt: &[u32], tot: u32, dst: &mut [u16]| match pb {
        12 => fill_kl_costs::<12>(cnt, tot, dst),
        11 => fill_kl_costs::<11>(cnt, tot, dst),
        _ => fill_kl_costs::<10>(cnt, tot, dst),
    };
    let hp = best_cand.high_prec;

    pm.lit_mode = winner.wire_mode().min(5);
    match winner {
        LitKind::Order0Raw => fill_kl_costs_pb(if hp { 12 } else { 11 }, &cnt_o0, tot_lit, &mut pm.lit[0]),
        LitKind::Order0Sub => fill_kl_costs_pb(if hp { 12 } else { 11 }, &cnt_sub, tot_lit, &mut pm.lit[0]),
        LitKind::TopKRaw(max_k) => {
            let pb = check_ctx_pb(k64.min(max_k as usize) + 1, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            pm.ctx_map = map64;
            aggregate_map_rows(&hs.cnt256, &prev_cnt, &map64, k64 + 1, &mut hs.rows64, &mut row_tots);
            for c in 0..=k64 {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::TopKSub(max_k) => {
            let pb = check_ctx_pb(k32.min(max_k as usize) + 1, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            pm.ctx_map = map32;
            aggregate_map_rows(&hs.cnt256, &prev_cnt, &map32, k32 + 1, &mut hs.rows64, &mut row_tots);
            for c in 0..=k32 {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::PosSub(cfg) => {
            let (nctx, pos_mask, pos_sh, prev_sh) = pos_sub_params(cfg);
            let pb = check_ctx_pb(nctx, hp).unwrap_or(10);
            pm.pos_sub_mask = pos_mask as u8;
            pm.pos_sub_sh = pos_sh as u8;
            pm.pos_sub_prev_sh = prev_sh as u8;
            let mut row_tots = [0u32; 64];
            fill_pos_sub_from_parse(
                src,
                blk_start,
                seqs,
                last_ll,
                init_rep,
                cfg,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::Pos4Raw => {
            let pb = check_ctx_pb(32, hp).unwrap_or(10);
            for c in 0..32 {
                fill_kl_costs_pb(pb, &hs.cnt_p4raw[c], tot_p4raw[c], &mut pm.lit[c]);
            }
        }
        LitKind::ClassShift(shift) => {
            pm.lit_mode = 2;
            pm.ctx_map = core::array::from_fn(|b| (b >> shift) as u8);
            let nctx = 256usize >> shift;
            let pb = check_ctx_pb(nctx, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            let ctx_map = pm.ctx_map;
            aggregate_map_rows(
                &hs.cnt256,
                &prev_cnt,
                &ctx_map,
                nctx,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::KlStickyRaw(nctx) => {
            pm.lit_mode = 2;
            pm.ctx_map = hist.lit_map;
            let nctx_u = usize::from(nctx);
            let pb = check_ctx_pb(nctx_u, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            let ctx_map = pm.ctx_map;
            aggregate_map_rows(
                &hs.cnt256,
                &prev_cnt,
                &ctx_map,
                nctx_u,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx_u {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::KlFreshRaw(nctx, map_idx) => {
            pm.lit_mode = 2;
            pm.ctx_map = hs.kl_maps[map_idx as usize];
            let nctx_u = usize::from(nctx);
            let pb = check_ctx_pb(nctx_u, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            let ctx_map = pm.ctx_map;
            aggregate_map_rows(
                &hs.cnt256,
                &prev_cnt,
                &ctx_map,
                nctx_u,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx_u {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::KlStickySub(nctx) => {
            pm.lit_mode = 3;
            pm.ctx_map = hist.lit_map;
            let nctx_u = usize::from(nctx);
            let pb = check_ctx_pb(nctx_u, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            let ctx_map = pm.ctx_map;
            aggregate_map_rows(
                &hs.cnt256,
                &prev_cnt,
                &ctx_map,
                nctx_u,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx_u {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::KlFreshSub(nctx, map_idx) => {
            pm.lit_mode = 3;
            pm.ctx_map = hs.kl_maps[map_idx as usize];
            let nctx_u = usize::from(nctx);
            let pb = check_ctx_pb(nctx_u, hp).unwrap_or(10);
            let mut row_tots = [0u32; 64];
            let ctx_map = pm.ctx_map;
            aggregate_map_rows(
                &hs.cnt256,
                &prev_cnt,
                &ctx_map,
                nctx_u,
                &mut hs.rows64,
                &mut row_tots,
            );
            for c in 0..nctx_u {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
        LitKind::KlO2StickyRaw(nctx) | LitKind::KlO2FreshRaw(nctx, _) => {
            pm.lit_mode = 6;
            *pm.o2_ctx_map = match winner {
                LitKind::KlO2StickyRaw(_) => hist.lit_o2_map,
                LitKind::KlO2FreshRaw(_, map_idx) => hs.kl_o2_maps[map_idx as usize],
                _ => unreachable!(),
            };
            let nctx_u = usize::from(nctx);
            let pb = check_ctx_pb(nctx_u, hp).unwrap_or(10);
            for row in &mut hs.rows64[..nctx_u] {
                row.fill(0);
            }
            let mut row_tots = [0u32; 64];
            let o2m = &pm.o2_ctx_map;
            for_each_parse_lit_o2(src, blk_start, seqs, last_ll, |c, prev, c2| {
                let st = ((c2 as usize) << 8) | (prev as usize);
                let cls = (o2m[st] as usize).min(nctx_u - 1);
                hs.rows64[cls][c as usize] += 1;
                row_tots[cls] += 1;
            });
            for c in 0..nctx_u {
                fill_kl_costs_pb(pb, &hs.rows64[c], row_tots[c], &mut pm.lit[c]);
            }
        }
    }

    fill_kl_costs::<10>(&cnt_ell, tot_ell, &mut pm.extra_ll);
    fill_kl_costs::<10>(&cnt_eml, tot_eml, &mut pm.extra_ml);
    let mut tok_tmp = [0u16; 244];
    let tok_plan = if tot_tok >= 512 {
        let mut tok_prev_tot = [0u32; 256];
        let mut sp = blk_start;
        for s in seqs {
            let prev = if sp > 0 { src[sp - 1] } else { 0 };
            tok_prev_tot[prev as usize] += 1;
            sp += s.ll as usize + s.ml as usize;
        }
        hs.clear_cnt256_active(&tok_prev_tot);
        let mut sp = blk_start;
        for s in seqs {
            let prev = if sp > 0 { src[sp - 1] } else { 0 };
            let llc = s.ll.min(3);
            let tok_sym = if s.ml == 1 {
                (240 + llc) as usize
            } else {
                let mlc = (s.ml - 2).min(11);
                (s.off_type() as usize) * 48 + (mlc as usize) * 4 + (llc as usize)
            };
            hs.cnt256[prev as usize][tok_sym] += 1;
            sp += s.ll as usize + s.ml as usize;
        }
        select_tok_plan(
            &cnt_tok,
            tot_tok,
            &cnt_tok_p4,
            &tot_tok_p4,
            pm.lit_mode != 4,
            &tok_prev_tot,
            hist,
            hs,
        )
    } else {
        TokPlan::Order0
    };
    if last && tot_tok >= 512 {
        hs.costs.toks = Some((pm.lit_mode != 4, tok_plan.clone()));
    }
    match tok_plan {
        TokPlan::Pos4(_) => {
            pm.tok_ctx_mode = 1;
            for p4 in 0..4 {
                fill_kl_costs::<12>(&cnt_tok_p4[p4], tot_tok_p4[p4], &mut tok_tmp);
                pm.set_tok_row(p4, &tok_tmp);
            }
        }
        TokPlan::Prev { nctx, map, .. } => {
            pm.tok_ctx_mode = 2;
            pm.tok_prev_map = map;
            let mut tok_prev_tot = [0u32; 256];
            let mut sp = blk_start;
            for s in seqs {
                let prev = if sp > 0 { src[sp - 1] } else { 0 };
                tok_prev_tot[prev as usize] += 1;
                sp += s.ll as usize + s.ml as usize;
            }
            let mut row_tots = [0u32; 64];
            aggregate_map_rows(&hs.cnt256, &tok_prev_tot, &map, nctx, &mut hs.rows64, &mut row_tots);
            for c in 0..nctx {
                fill_kl_costs::<12>(&hs.rows64[c][..244], row_tots[c], &mut tok_tmp);
                pm.set_tok_row(c, &tok_tmp);
            }
        }
        TokPlan::Order0 => {
            pm.tok_ctx_mode = 0;
            fill_kl_costs::<12>(&cnt_tok, tot_tok, &mut tok_tmp);
            pm.set_tok_row(0, &tok_tmp);
            let dp0 = pm.tok_dp[0];
            let sr0 = pm.short_rep_dp[0];
            for c in 1..8 {
                pm.tok_dp[c] = dp0;
                pm.short_rep_dp[c] = sr0;
            }
        }
    }
    for ls in 0..4 {
        fill_kl_costs::<10>(&cnt_slot[ls], tot_slot[ls], &mut pm.off_slot[ls]);
    }
    pm.use_align4 = should_use_align4(&cnt_a4, tot_a4, hist);
    if pm.use_align4 {
        fill_kl_costs::<10>(&cnt_a4, tot_a4, &mut pm.align4);
    }
    pm.rebuild_luts();
}
