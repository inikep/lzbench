//! Generic 100% Lossless POSIX/USTAR TAR Structural Decomposition & Content-Type Grouping (`tar_repr.h`).

use super::biject_v2;
use super::pred_wrt;
use super::reorder::{MatchSink, Sink};

#[inline]
pub fn get_u16(p: &[u8]) -> u16 {
    u16::from_le_bytes([p[0], p[1]])
}

#[inline]
pub fn get_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
pub fn get_u64(p: &[u8]) -> u64 {
    u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]])
}

#[inline]
pub fn put_u16(o: &mut Vec<u8>, v: u16) {
    o.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
}

pub fn tar_chksum_ok(h: &[u8]) -> bool {
    if h.len() < 512 {
        return false;
    }
    let mut stored = 0u64;
    let mut any = false;
    for &c in &h[148..156] {
        if (b'0'..=b'7').contains(&c) {
            stored = (stored << 3) | (c - b'0') as u64;
            any = true;
        } else if any && (c == 0 || c == b' ') {
            break;
        } else if !any && c == b' ' {
            continue;
        } else {
            return false;
        }
    }
    if !any {
        return false;
    }
    let mut usum = 0u64;
    let mut ssum = 0i64;
    for (i, &hb) in h.iter().enumerate().take(512) {
        let b = if (148..156).contains(&i) { b' ' } else { hb };
        usum += b as u64;
        ssum += (b as i8) as i64;
    }
    stored == usum || (stored as i64) == ssum
}

pub fn tar_parse_size(h: &[u8]) -> Option<u64> {
    if h.len() < 512 || (h[124] & 0x80) != 0 {
        return None;
    }
    let mut sz = 0u64;
    let mut any = false;
    for &c in &h[124..136] {
        if (b'0'..=b'7').contains(&c) {
            sz = (sz << 3) | (c - b'0') as u64;
            any = true;
        } else if any && (c == 0 || c == b' ') {
            break;
        } else if !any && c == b' ' {
            continue;
        } else {
            return None;
        }
    }
    if any { Some(sz) } else { None }
}

fn is_text_payload(p: &[u8]) -> bool {
    if p.is_empty() {
        return false;
    }
    let lim = p.len().min(4096);
    let mut ok = 0usize;
    let mut i = 0usize;
    while i < lim {
        let c = p[i];
        if c == 0 {
            return false;
        }
        if (32..127).contains(&c) || matches!(c, b'\n' | b'\r' | b'\t' | 0x0C) {
            ok += 1;
            i += 1;
        } else if (c & 0xE0) == 0xC0 && i + 1 < lim && (p[i + 1] & 0xC0) == 0x80 {
            ok += 2;
            i += 2;
        } else if (c & 0xF0) == 0xE0
            && i + 2 < lim
            && (p[i + 1] & 0xC0) == 0x80
            && (p[i + 2] & 0xC0) == 0x80
        {
            ok += 3;
            i += 3;
        } else if (c & 0xF8) == 0xF0
            && i + 3 < lim
            && (p[i + 1] & 0xC0) == 0x80
            && (p[i + 2] & 0xC0) == 0x80
            && (p[i + 3] & 0xC0) == 0x80
        {
            ok += 4;
            i += 4;
        } else {
            i += 1;
        }
    }
    ok * 100 >= lim * 90
}

fn alpha_bcj_fwd(p: &mut [u8], cond: bool) {
    let mut i = 0;
    while i + 4 <= p.len() {
        let mut w = u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        let op = w >> 26;
        if op == 0x30 || op == 0x34 || (cond && (0x38..=0x3F).contains(&op)) {
            let nd = (w & 0x1F_FFFF).wrapping_add((i >> 2) as u32) & 0x1F_FFFF;
            w = (w & 0xFFE0_0000) | nd;
            p[i..i + 4].copy_from_slice(&w.to_le_bytes());
        }
        i += 4;
    }
}

fn alpha_bcj_inv(p: &mut [u8], cond: bool) {
    let mut i = 0;
    while i + 4 <= p.len() {
        let mut w = u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        let op = w >> 26;
        if op == 0x30 || op == 0x34 || (cond && (0x38..=0x3F).contains(&op)) {
            let disp = (w & 0x1F_FFFF).wrapping_sub((i >> 2) as u32) & 0x1F_FFFF;
            w = (w & 0xFFE0_0000) | disp;
            p[i..i + 4].copy_from_slice(&w.to_le_bytes());
        }
        i += 4;
    }
}

pub fn encode(
    p: &[u8],
    out: &mut Vec<u8>,
    text_wrt_mode: i32,
    allow_alpha_bcj: i32,
    require_text_majority: bool,
    allow_x86_bcj: bool,
) -> bool {
    let n = p.len();
    if n < 32768 || n as u64 > 0xFFFF_FFF0 || (n & 511) != 0 || !tar_chksum_ok(p) {
        return false;
    }

    struct Entry {
        hdr_off: usize,
        data_off: usize,
        size: u32,
        ext_off: u32,
        pad_len: u16,
        cls: u8,
        ext_len: u8,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(256);
    let mut ext_arena: Vec<u8> = Vec::with_capacity(1024);
    let mut ext_stack = [0u8; 100];
    let mut pos = 0usize;
    let mut alpha_bytes = 0usize;
    let mut x86_bytes = 0usize;

    while pos + 512 <= n {
        if p[pos..pos + 512].iter().all(|&b| b == 0) {
            break;
        }
        if !tar_chksum_ok(&p[pos..pos + 512]) {
            return false;
        }
        let sz = match tar_parse_size(&p[pos..pos + 512]) {
            Some(v) => v,
            None => return false,
        };
        let tf = p[pos + 156];
        let data_sz = if matches!(tf, 0 | b'0' | b'L' | b'K' | b'x' | b'g') {
            sz as usize
        } else if sz == 0 {
            0
        } else {
            return false;
        };
        if data_sz > 0x7FFF_FFFF {
            return false;
        }
        let data_off = pos + 512;
        if data_off + data_sz > n {
            return false;
        }
        let padded = (data_sz + 511) & !511;
        if data_off + padded > n {
            return false;
        }
        let pad_len = (padded - data_sz) as u16;
        if p[data_off + data_sz..data_off + padded].iter().any(|&b| b != 0) {
            return false;
        }

        let name_end = p[pos..pos + 100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = &p[pos..pos + name_end];
        let dot = name.iter().rposition(|&b| b == b'.');
        let sl = name.iter().rposition(|&b| b == b'/');
        let (ext_off, ext_len) = match dot {
            Some(d) if sl.is_none_or(|s| d > s) => {
                let raw = &name[d..];
                let elen = raw.len();
                for (dst, &c) in ext_stack[..elen].iter_mut().zip(raw.iter()) {
                    *dst = if c.is_ascii_uppercase() { c + 32 } else { c };
                }
                let off = ext_arena.len() as u32;
                ext_arena.extend_from_slice(&ext_stack[..elen]);
                (off, elen as u8)
            }
            _ => (0, 0),
        };

        let dp = &p[data_off..data_off + data_sz];
        let mut cls = 2u8;
        if data_sz >= 4
            && ((dp[0] == 0x7f && dp[1] == b'E' && dp[2] == b'L' && dp[3] == b'F')
                || (dp[0] == 0x83 && dp[1] == 0x01)
                || (dp[0] == b'M' && dp[1] == b'Z'))
        {
            cls = 1;
            if dp[0] == 0x83 && dp[1] == 0x01 {
                alpha_bytes += data_sz;
            } else {
                x86_bytes += data_sz;
            }
        } else if data_sz >= 4
            && ((dp[0] == b'P' && dp[1] == b'K' && dp[2] == 3 && dp[3] == 4)
                || (dp[0] == b'G' && dp[1] == b'I' && dp[2] == b'F')
                || (dp[0] == 0x89 && dp[1] == b'P' && dp[2] == b'N' && dp[3] == b'G')
                || (dp[0] == 0xFF && dp[1] == 0xD8 && dp[2] == 0xFF)
                || (dp[0] == 0x1F && dp[1] == 0x8B)
                || (dp[0] == b'%' && dp[1] == b'P' && dp[2] == b'D' && dp[3] == b'F'))
        {
            cls = 3;
        } else if is_text_payload(dp) {
            cls = 0;
        }

        entries.push(Entry {
            hdr_off: pos,
            data_off,
            size: data_sz as u32,
            ext_off,
            pad_len,
            cls,
            ext_len,
        });
        pos = data_off + padded;
    }

    if entries.len() < 16 || pos * 100 < n * 80 {
        return false;
    }

    let tail_off = pos;
    let tail_len = n - tail_off;
    let tail_zeros = p[tail_off..n].iter().all(|&b| b == 0);

    let ext_of = |e: &Entry| -> &[u8] {
        &ext_arena[e.ext_off as usize..e.ext_off as usize + e.ext_len as usize]
    };

    let ne = entries.len();
    let mut order: Vec<u32> = (0..ne as u32).collect();
    order.sort_by(|&a, &b| {
        let ea = &entries[a as usize];
        let eb = &entries[b as usize];
        ea.cls.cmp(&eb.cls).then_with(|| ext_of(ea).cmp(ext_of(eb)))
    });

    let mut gsize = [0usize; 4];
    for e in &entries {
        gsize[e.cls as usize] += e.size as usize;
    }
    let gather = |c: u8| -> Vec<u8> {
        let mut g = Vec::with_capacity(gsize[c as usize]);
        for &k in &order {
            let e = &entries[k as usize];
            if e.cls == c && e.size > 0 {
                g.extend_from_slice(&p[e.data_off..e.data_off + e.size as usize]);
            }
        }
        g
    };

    let total_payload = gsize[0] + gsize[1] + gsize[2] + gsize[3];
    if require_text_majority && gsize[0] * 2 < total_payload {
        return false;
    }
    if total_payload > 0 {
        let max_grp = gsize[0].max(gsize[1]).max(gsize[2]).max(gsize[3]);
        if text_wrt_mode == 0 && gsize[0] < 65536 && max_grp * 100 >= total_payload * 95 {
            return false;
        }
        if n < 524288 && max_grp * 100 >= total_payload * 95 {
            let ext0 = ext_of(&entries[0]);
            let multi_ext = entries[1..].iter().any(|e| ext_of(e) != ext0);
            if !multi_ext {
                return false;
            }
        }
    }
    if text_wrt_mode == 3 && gsize[0] < 2_097_152 {
        return false;
    }

    let mut applied_text = 0u8;
    let mut text_buf = Vec::new();
    if text_wrt_mode > 0 && gsize[0] >= 16384 {
        let mut cfg = pred_wrt::Config::default();
        if text_wrt_mode == 1 {
            cfg.pred_case = true;
            cfg.sentence_flip = true;
            cfg.implicit_space = true;
            cfg.sort_mode = 2;
        } else if text_wrt_mode == 2 {
            cfg.pred_case = false;
            cfg.sentence_flip = false;
            cfg.implicit_space = false;
            cfg.sort_mode = 2;
        } else {
            cfg.pred_case = false;
            cfg.sentence_flip = false;
            cfg.implicit_space = false;
            cfg.sort_mode = 3;
            cfg.n2_leads = 61;
            cfg.n3_leads = 0;
        }
        let text = gather(0);
        if pred_wrt::encode(&text, &mut text_buf, &cfg) {
            applied_text = 1;
        } else {
            text_buf.clear();
        }
    }

    let mut applied_exec = 0u8;
    let mut exec_buf = Vec::new();
    if gsize[1] >= 16384 {
        if allow_alpha_bcj > 0 && alpha_bytes * 2 >= gsize[1] {
            exec_buf = gather(1);
            alpha_bcj_fwd(&mut exec_buf, allow_alpha_bcj == 2);
            applied_exec = allow_alpha_bcj as u8;
        } else if x86_bytes * 2 >= gsize[1] {
            let exec = gather(1);
            let sp = biject_v2::auto_select(&exec, true);
            if (sp.mode == biject_v2::Mode::BcjX86 && allow_x86_bcj)
                || sp.mode == biject_v2::Mode::BcjArm64
            {
                biject_v2::forward(&exec, &mut exec_buf, &sp);
                applied_exec = if sp.mode == biject_v2::Mode::BcjX86 { 3 } else { 4 };
            }
        }
    }

    let stream = [
        if applied_text != 0 { text_buf.len() } else { gsize[0] },
        if applied_exec != 0 { exec_buf.len() } else { gsize[1] },
        gsize[2],
        gsize[3],
    ];
    if stream.iter().any(|&s| s as u64 > 0xFFFF_FFF0) || tail_len as u64 > 0xFFFF_FFF0 {
        return false;
    }
    let tail_stored = !tail_zeros && tail_len > 0;
    out.clear();
    out.reserve(
        16 + ne * (7 + 4 + 512)
            + 16
            + stream[0]
            + stream[1]
            + stream[2]
            + stream[3]
            + 5
            + if tail_stored { tail_len } else { 0 },
    );
    out.push(b'T');
    out.push(b'R');
    put_u64(out, n as u64);
    put_u32(out, ne as u32);
    out.push(applied_text);
    out.push(applied_exec);

    for e in &entries {
        out.push(e.cls);
        put_u32(out, e.size);
        put_u16(out, e.pad_len);
    }
    for &idx in &order {
        put_u32(out, idx);
    }
    for e in &entries {
        out.extend_from_slice(&p[e.hdr_off..e.hdr_off + 512]);
    }
    for c in 0u8..4 {
        put_u32(out, stream[c as usize] as u32);
        if c == 0 && applied_text != 0 {
            out.extend_from_slice(&text_buf);
            text_buf = Vec::new();
        } else if c == 1 && applied_exec != 0 {
            out.extend_from_slice(&exec_buf);
            exec_buf = Vec::new();
        } else {
            for &k in &order {
                let e = &entries[k as usize];
                if e.cls == c && e.size > 0 {
                    out.extend_from_slice(&p[e.data_off..e.data_off + e.size as usize]);
                }
            }
        }
    }
    out.push(if tail_zeros { 1 } else { 0 });
    put_u32(out, tail_len as u32);
    if tail_stored {
        out.extend_from_slice(&p[tail_off..n]);
    }
    true
}

pub fn decode_into<O: Sink>(p: &[u8], out: &mut O) -> bool {
    let n = p.len();
    if n < 16 || p[0] != b'T' || p[1] != b'R' {
        return false;
    }
    let orig_size = get_u64(&p[2..10]);
    let ne = get_u32(&p[10..14]) as usize;
    let applied_text = p[14];
    let applied_exec = p[15];
    if ne == 0 || orig_size > 0xFFFF_FFF0 || ne > (n - 16) / 523 {
        return false;
    }

    let mut pos = 16usize;
    let recipe_bytes = ne * 7;
    let perm_bytes = ne * 4;
    let hdr_bytes = ne * 512;
    if pos + recipe_bytes + perm_bytes + hdr_bytes > n {
        return false;
    }

    struct Rec {
        cls: u8,
        size: u32,
        pad: u16,
    }
    let mut recs = Vec::with_capacity(ne);
    for _ in 0..ne {
        let cls = p[pos];
        let size = get_u32(&p[pos + 1..pos + 5]);
        let pad = get_u16(&p[pos + 5..pos + 7]);
        if cls >= 4 || pad >= 512 {
            return false;
        }
        recs.push(Rec { cls, size, pad });
        pos += 7;
    }

    let mut order = Vec::with_capacity(ne);
    let mut seen = vec![false; ne];
    for _ in 0..ne {
        let idx = get_u32(&p[pos..pos + 4]) as usize;
        if idx >= ne || seen[idx] {
            return false;
        }
        seen[idx] = true;
        order.push(idx);
        pos += 4;
    }
    let hdrs = &p[pos..pos + hdr_bytes];
    pos += hdr_bytes;

    let mut raw_slices: [&[u8]; 4] = [&[]; 4];
    let mut text = Vec::new();
    let mut exec = Vec::new();
    for c in 0..4 {
        if pos + 4 > n {
            return false;
        }
        let glen = get_u32(&p[pos..pos + 4]) as usize;
        pos += 4;
        if glen > n - pos {
            return false;
        }
        raw_slices[c] = &p[pos..pos + glen];
        if c == 0 && applied_text == 1
            && !pred_wrt::decode(raw_slices[0], &mut text) {
                return false;
            }
        pos += glen;
    }

    if applied_exec == 1 || applied_exec == 2 {
        exec = raw_slices[1].to_vec();
        alpha_bcj_inv(&mut exec, applied_exec == 2);
    } else if applied_exec == 3 || applied_exec == 4 {
        let sp = biject_v2::Spec {
            mode: if applied_exec == 3 {
                biject_v2::Mode::BcjX86
            } else {
                biject_v2::Mode::BcjArm64
            },
            ..Default::default()
        };
        biject_v2::inverse(raw_slices[1], &mut exec, &sp);
    }

    let gp: [&[u8]; 4] = [
        if applied_text == 1 { &text } else { raw_slices[0] },
        if (1..=4).contains(&applied_exec) { &exec } else { raw_slices[1] },
        raw_slices[2],
        raw_slices[3],
    ];

    if pos + 5 > n {
        return false;
    }
    let tail_zeros = p[pos] != 0;
    pos += 1;
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if !tail_zeros && tail_len != n - pos {
        return false;
    }
    if tail_zeros && pos != n {
        return false;
    }

    let mut entry_off = vec![0usize; ne];
    let mut gpos = [0usize; 4];
    for &orig_idx in &order {
        let c = recs[orig_idx].cls as usize;
        entry_off[orig_idx] = gpos[c];
        gpos[c] += recs[orig_idx].size as usize;
    }
    for c in 0..4 {
        if gpos[c] != gp[c].len() {
            return false;
        }
    }

    out.reserve_hint(orig_size as usize);
    let zeros = [0u8; 512];
    let mut written = 0usize;
    for i in 0..ne {
        out.push_slice(&hdrs[i * 512..(i + 1) * 512]);
        written += 512;
        let sz = recs[i].size as usize;
        if sz > 0 {
            let off = entry_off[i];
            out.push_slice(&gp[recs[i].cls as usize][off..off + sz]);
            written += sz;
        }
        let pad = recs[i].pad as usize;
        if pad > 0 {
            out.push_slice(&zeros[..pad]);
            written += pad;
        }
    }
    if tail_len > 0 {
        if tail_zeros {
            let mut rem = tail_len;
            while rem > 0 {
                let chunk = rem.min(zeros.len());
                out.push_slice(&zeros[..chunk]);
                rem -= chunk;
            }
        } else {
            out.push_slice(&p[pos..pos + tail_len]);
        }
        written += tail_len;
    }
    written == orig_size as usize
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    decode_into(p, out)
}

pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let mut m = MatchSink::new(want);
    decode_into(p, &mut m) && m.matched()
}

pub fn find_group_spans(p: &[u8]) -> Option<Vec<(usize, usize)>> {
    let n = p.len();
    if n < 16 || p[0] != b'T' || p[1] != b'R' {
        return None;
    }
    let ne = get_u32(&p[10..14]) as usize;
    let hdr_end = 16 + ne * (7 + 4 + 512);
    if hdr_end + 4 > n {
        return None;
    }
    let mut spans = Vec::new();
    let mut pos = hdr_end;
    let g0_len = get_u32(&p[pos..pos + 4]) as usize;
    if pos + 4 + g0_len > n {
        return None;
    }
    spans.push((0, pos + 4));
    pos += 4;
    if g0_len > 0 {
        spans.push((pos, g0_len));
        pos += g0_len;
    }
    for c in 1..4 {
        if pos + 4 > n {
            return None;
        }
        let glen = get_u32(&p[pos..pos + 4]) as usize;
        let end = if c == 3 { n } else { pos + 4 + glen };
        if end > n || pos + 4 + glen > n {
            return None;
        }
        if end > pos {
            spans.push((pos, end - pos));
        }
        pos = end;
    }
    if pos == n && !spans.is_empty() {
        Some(spans)
    } else {
        None
    }
}
