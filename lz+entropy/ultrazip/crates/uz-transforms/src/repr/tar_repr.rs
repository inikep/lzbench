//! Generic 100% Lossless POSIX/USTAR TAR Structural Decomposition & Content-Type Grouping (`tar_repr.h`).

#[cfg(feature = "encode")]
use crate::bcj::{self, BcjKind, BranchScore};
use super::biject_v2;
use super::bounded::decode_to;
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

/// `applied_exec` header byte written by [`encode`] when ARM64 BCJ is applied to group 1
/// (`2 + BcjKind::Arm64.id()`).
#[cfg(feature = "encode")]
pub(crate) const APPLIED_EXEC_ARM64: u8 = 2 + BcjKind::Arm64.id();

/// Metadata returned by [`encode_with_meta`] so callers (Balanced `try_tar_repr`) can evaluate
/// whether group-1 ARM64 BCJ gain outweighs TAR decomposition overhead without re-scanning.
#[cfg(feature = "encode")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EncodeMeta {
    pub applied_exec: u8,
    pub entries: usize,
    pub g1_len: usize,
    pub arm64_gain: i64,
}

#[cfg(feature = "encode")]
pub fn encode(
    p: &[u8],
    out: &mut Vec<u8>,
    text_wrt_mode: i32,
    allow_alpha_bcj: i32,
    require_text_majority: bool,
    allow_x86_bcj: bool,
) -> bool {
    encode_with_meta(
        p,
        out,
        text_wrt_mode,
        allow_alpha_bcj,
        require_text_majority,
        allow_x86_bcj,
    )
    .is_some()
}

#[cfg(feature = "encode")]
pub(crate) fn encode_with_meta(
    p: &[u8],
    out: &mut Vec<u8>,
    text_wrt_mode: i32,
    allow_alpha_bcj: i32,
    require_text_majority: bool,
    allow_x86_bcj: bool,
) -> Option<EncodeMeta> {
    let n = p.len();
    if n < 32768 || n as u64 > 0xFFFF_FFF0 || (n & 511) != 0 || !tar_chksum_ok(p) {
        return None;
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
            return None;
        }
        let sz = tar_parse_size(&p[pos..pos + 512])?;
        let tf = p[pos + 156];
        let data_sz = if matches!(tf, 0 | b'0' | b'L' | b'K' | b'x' | b'g') {
            sz as usize
        } else if sz == 0 {
            0
        } else {
            return None;
        };
        if data_sz > 0x7FFF_FFFF {
            return None;
        }
        let data_off = pos + 512;
        if data_off + data_sz > n {
            return None;
        }
        let padded = (data_sz + 511) & !511;
        if data_off + padded > n {
            return None;
        }
        let pad_len = (padded - data_sz) as u16;
        if p[data_off + data_sz..data_off + padded].iter().any(|&b| b != 0) {
            return None;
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
        return None;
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
        return None;
    }
    if total_payload > 0 {
        let max_grp = gsize[0].max(gsize[1]).max(gsize[2]).max(gsize[3]);
        if text_wrt_mode == 0 && gsize[0] < 65536 && max_grp * 100 >= total_payload * 95 {
            return None;
        }
        if n < 524288 && max_grp * 100 >= total_payload * 95 {
            let ext0 = ext_of(&entries[0]);
            let multi_ext = entries[1..].iter().any(|e| ext_of(e) != ext0);
            if !multi_ext {
                return None;
            }
        }
    }
    if text_wrt_mode == 3 && gsize[0] < 2_097_152 {
        return None;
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
    let mut arm64_gain = 0i64;
    let mut exec_buf = Vec::new();
    if gsize[1] >= 16384 {
        if allow_alpha_bcj > 0 && alpha_bytes * 2 >= gsize[1] {
            exec_buf = gather(1);
            alpha_bcj_fwd(&mut exec_buf, allow_alpha_bcj == 2);
            applied_exec = allow_alpha_bcj as u8;
        } else if x86_bytes * 2 >= gsize[1] {
            // Scored in place, so that a group no filter helps is not copied.
            let mut score = BranchScore::default();
            let mut pos = 0usize;
            for e in order.iter().map(|&k| &entries[k as usize]).filter(|e| e.cls == 1) {
                score.add(pos, &p[e.data_off..e.data_off + e.size as usize]);
                pos += e.size as usize;
            }
            if let Some(kind) = score.best().filter(|&k| allow_x86_bcj || k == BcjKind::Arm64) {
                if kind == BcjKind::Arm64 {
                    arm64_gain = score.arm64_gain();
                }
                exec_buf = gather(1);
                bcj::encode_inplace(kind, &mut exec_buf);
                applied_exec = 2 + kind.id();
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
        return None;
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
    Some(EncodeMeta { applied_exec, entries: ne, g1_len: gsize[1], arm64_gain })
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
    if ne == 0 || orig_size > 0xFFFF_FFF0 || orig_size > out.limit() as u64 || ne > (n - 16) / 523 {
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
            && !pred_wrt::decode_bounded(raw_slices[0], &mut text, orig_size as usize) {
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
    if written + tail_len != orig_size as usize {
        return false;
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
    }
    true
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that announces more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    decode_to(out, max_out, |out| decode_into(p, out))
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

/// True when `dp` begins with one of the group-1 executable magic signatures recognised by
/// [`encode`].
#[cfg(feature = "encode")]
#[inline]
fn is_exec_magic(dp: &[u8]) -> bool {
    dp.len() >= 4
        && ((dp[0] == 0x7f && dp[1] == b'E' && dp[2] == b'L' && dp[3] == b'F')
            || (dp[0] == 0x83 && dp[1] == 0x01)
            || (dp[0] == b'M' && dp[1] == b'Z'))
}

/// True when `dp` begins with one of the group-3 pre-compressed/container magic signatures
/// recognised by [`encode`].
#[cfg(feature = "encode")]
#[inline]
fn is_compressed_magic(dp: &[u8]) -> bool {
    dp.len() >= 4
        && ((dp[0] == b'P' && dp[1] == b'K' && dp[2] == 3 && dp[3] == 4)
            || (dp[0] == b'G' && dp[1] == b'I' && dp[2] == b'F')
            || (dp[0] == 0x89 && dp[1] == b'P' && dp[2] == b'N' && dp[3] == b'G')
            || (dp[0] == 0xFF && dp[1] == 0xD8 && dp[2] == 0xFF)
            || (dp[0] == 0x1F && dp[1] == 0x8B)
            || (dp[0] == b'%' && dp[1] == b'P' && dp[2] == b'D' && dp[3] == b'F'))
}

/// Minimum order-1 / stride-2 / stride-4 delta entropy (thousandths of a bit per byte) required
/// for [`opaque_compressed_span`] to treat a group-3 lane as truly incompressible. Genuine
/// random/compressed/encrypted streams passing [`looks_random_lane`] stay above `7930` even at
/// 4 KiB, whereas order-0-uniform random walks (`walk_pdf` ~`4088`), smooth ramps (`0`), and
/// stride-2/stride-4 correlated signals fall well below `7800`.
#[cfg(feature = "encode")]
const OPAQUE_MIN_DELTA_MILLIBITS: f64 = 7800.0;

/// Whether the byte values of `p` are spread as evenly as in random data (matching `cb::looks_random`).
#[cfg(feature = "encode")]
fn looks_random_lane(p: &[u8]) -> bool {
    let mut count = [0u64; 256];
    for &b in p {
        count[usize::from(b)] += 1;
    }
    let n = p.len() as u128;
    let sum_sq: u128 = count.iter().map(|&c| u128::from(c) * u128::from(c)).sum();
    sum_sq <= n * n / 256 + n * n / (256 * 256) + 2 * n
}

/// True when `lane` has low order-1, stride-2, or stride-4 wrapping byte-difference entropy over
/// up to 8 evenly spaced 4 KiB windows (32 KiB total, stack-only `[u32; 256]`, zero heap
/// allocation). Rejects order-0-uniform streams with strong local or stride predictability (e.g.
/// random walks, smooth ramps, stride-2/stride-4 counters) that order-0 histograms and exact-repeat
/// checks miss.
#[cfg(feature = "encode")]
fn has_low_delta_entropy(lane: &[u8]) -> bool {
    const CHUNKS: usize = 8;
    const CHUNK_LEN: usize = 4096;
    const STRIDES: [usize; 3] = [1, 2, 4];

    let n = lane.len();
    if n < 16 {
        return false;
    }
    let full = n <= CHUNKS * CHUNK_LEN;
    let mut hist = [0u32; 256];

    for &stride in &STRIDES {
        hist.fill(0);
        let mut total = 0u32;
        if full {
            for (&a, &b) in lane[stride..].iter().zip(lane) {
                hist[usize::from(a.wrapping_sub(b))] += 1;
            }
            total = (n - stride) as u32;
        } else {
            let span = n - CHUNK_LEN;
            for k in 0..CHUNKS {
                let start = k * span / (CHUNKS - 1);
                let win = &lane[start..start + CHUNK_LEN];
                for (&a, &b) in win[stride..].iter().zip(win) {
                    hist[usize::from(a.wrapping_sub(b))] += 1;
                }
                total += (CHUNK_LEN - stride) as u32;
            }
        }
        let inv_n = 1.0 / f64::from(total);
        let mut bits = 0.0f64;
        for &c in &hist {
            if c > 0 {
                let p = f64::from(c) * inv_n;
                bits -= p * p.log2();
            }
        }
        if bits * 1000.0 < OPAQUE_MIN_DELTA_MILLIBITS {
            return true;
        }
    }
    false
}

/// Whether `p` has non-negligible 8+ byte repeated runs (e.g. repeated GZIP/PDF headers or short
/// duplicated blocks below `pdf_repr::lane_is_opaque`'s 32-byte chunk floor). Truly opaque
/// pre-compressed streams stay well below 1/512 (`< 0.2%`) matched bytes.
#[cfg(feature = "encode")]
fn has_short_repeats(p: &[u8]) -> bool {
    const TABLE_BITS: u32 = 14;
    const MAX_MATCH_SHARE: usize = 512;
    let n = p.len();
    if n < 16 {
        return false;
    }
    let mut table = vec![u32::MAX; 1 << TABLE_BITS];
    let mut matched = 0usize;
    let mut i = 0usize;
    while i + 8 <= n {
        let w = get_u64(&p[i..i + 8]);
        let slot = (w.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - TABLE_BITS)) as usize;
        let prev = table[slot];
        table[slot] = i as u32;
        if prev != u32::MAX {
            let pr = prev as usize;
            if i - pr >= 8 && p[pr..pr + 8] == p[i..i + 8] {
                let mut ml = 8usize;
                while i + ml < n && p[pr + ml] == p[i + ml] {
                    ml += 1;
                }
                matched += ml;
                if matched.saturating_mul(MAX_MATCH_SHARE) >= n {
                    return true;
                }
                i += ml;
                continue;
            }
        }
        i += 1;
    }
    false
}

/// Largest transformed segment length that fits Balanced L8-L9 (`CbCodec::fits`: 24 MiB tables +
/// 16x segment <= 72 MiB default Balanced L8 worker budget for 4 MiB segments).
#[cfg(feature = "encode")]
pub(crate) const CB_L8_FIT_LIMIT: usize = ((72 << 20) - (24 << 20) - 10) / 16;

/// Minimum segment size where `CbCodec`'s L8-L9 order-4 LZP (20-bit direct-mapped table) can
/// benefit enough from extension-grouped TAR order to outweigh `tar_repr` overhead. Keeping this
/// above the 4 MiB default segment size keeps default `-m256` runs at zero probe cost.
#[cfg(feature = "encode")]
const CB_LZP_PROBE_MIN_BYTES: usize = 4 << 20;

/// Result of the fast O(entries) TAR header pre-check for Balanced (`CODEC_BWT`).
#[cfg(feature = "encode")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BwtTarCandidate {
    /// Skip `tar_repr` completely.
    Skip,
    /// Keep `tar_repr` unconditionally: framing-heavy tiny-member TAR (`ne * 512 > payload_total`),
    /// or at L8-L9 when padding stripping drops a `> 3 MiB` segment under [`CB_L8_FIT_LIMIT`].
    Keep,
    /// Run `tar_repr::encode` and keep it only if group 3 yields a strictly opaque raw span (when
    /// `check_opaque`), extension grouping materially improves L8-L9 order-4 LZP coverage (when
    /// `check_lzp`), or ARM64 BCJ applies to group 1 with gain outweighing TAR grouping overhead
    /// (when `check_arm64`).
    Probe { check_opaque: bool, check_lzp: bool, check_arm64: bool },
}

/// True when group-1 ARM64 BCJ branch-repeat savings outweigh `tar_repr` decomposition overhead on
/// Balanced (`CODEC_BWT`).
///
/// `bcj::BranchScore` measures net repeated branch targets (`~2.5 B` saved per repeat in BWT),
/// while `tar_repr` costs `~4 B` per entry (recipe/perm + header-payload separation) plus `~0.05%`
/// of non-executable bytes from BWT group splitting (`2.5 * gain >= 4 * entries + non_exec / 2048`,
/// scaled by 2 to stay in integer arithmetic).
#[cfg(feature = "encode")]
pub(crate) fn arm64_gain_outweighs_overhead(
    arm64_gain: i64,
    entries: usize,
    raw_len: usize,
    exec_len: usize,
) -> bool {
    arm64_gain > 0
        && (arm64_gain as u64).saturating_mul(5)
            >= (entries as u64)
                .saturating_mul(8)
                .saturating_add((raw_len.saturating_sub(exec_len) >> 10) as u64)
}

/// Counts net bytes removed by `CbCodec`'s L8-L9 order-4 LZP pre-pass (`hash_bits = 20`,
/// `min_len = 128`, skipping single-byte runs). Used only on large (`> 4 MiB`) multi-extension
/// TAR segments at Balanced L8-L9 to detect when extension-sorting improves LZP hash locality.
#[cfg(feature = "encode")]
fn lzp_removed_bytes(p: &[u8], ht: &mut [u32]) -> usize {
    const HASH_BITS: u32 = 20;
    const SHIFT: u32 = 32 - HASH_BITS;
    const MIN_LEN: usize = 128;
    let n = p.len();
    if n < MIN_LEN + 4 || n as u64 > 0xFFFF_FFF0 {
        return 0;
    }
    ht.fill(0);
    let mut removed = 0usize;
    let mut run_end = 0usize;
    let mut i = 4usize;
    while i < n {
        let w = u32::from_le_bytes([p[i - 4], p[i - 3], p[i - 2], p[i - 1]]);
        let h = (w.wrapping_mul(2_654_435_761u32) >> SHIFT) as usize;
        let r = ht[h] as usize;
        ht[h] = i as u32;
        if r > 0 && i >= run_end && i + MIN_LEN <= n && p[r..r + 8] == p[i..i + 8] {
            let mut len = 8usize;
            let max_len = n - i;
            while len + 8 <= max_len && p[r + len..r + len + 8] == p[i + len..i + len + 8] {
                len += 8;
            }
            while len < max_len && p[r + len] == p[i + len] {
                len += 1;
            }
            if len >= MIN_LEN {
                let first = p[i];
                if p[i + 1..i + len].iter().all(|&b| b == first) {
                    run_end = i + len;
                } else {
                    let token_bytes = 2 + (len - MIN_LEN) / 254;
                    removed += len - token_bytes;
                    i += len;
                    continue;
                }
            }
        }
        i += 1;
    }
    removed
}

/// True when `tar_repr` extension grouping increases `CbCodec` L8-L9 order-4 LZP match removal by
/// at least `0.5%` of `raw.len()` over raw TAR order, outweighing `tar_repr`'s recipe overhead.
#[cfg(feature = "encode")]
pub(crate) fn lzp_ordering_wins(raw: &[u8], repr: &[u8]) -> bool {
    let mut ht = vec![0u32; 1 << 20];
    let raw_rem = lzp_removed_bytes(raw, &mut ht);
    let repr_rem = lzp_removed_bytes(repr, &mut ht);
    repr_rem > raw_rem.saturating_add(raw.len() / 200)
}

/// Cheap O(entries) header pre-check for Balanced (`CODEC_BWT`): avoids copying and encoding
/// normal TARs that Balanced skips, unless:
/// - 512-byte TAR headers alone exceed total payloads (`avg < 512 B`, framing-heavy tiny-member
///   TARs where interleaved headers/padding break BWT context across members),
/// - at L8-L9, stripping TAR padding moves a `> 3 MiB` segment under [`CB_L8_FIT_LIMIT`],
/// - group 3 clears [`opaque_compressed_span`]'s size and 25% share gates, or
/// - at L8-L9 on a `> 4 MiB` multi-extension segment, extension grouping may boost order-4 LZP
///   locality across distant subtrees.
#[cfg(feature = "encode")]
pub(crate) fn bwt_tar_candidate(p: &[u8], level: i32) -> BwtTarCandidate {
    let n = p.len();
    if n < 32768 || n as u64 > 0xFFFF_FFF0 || (n & 511) != 0 || !tar_chksum_ok(p) {
        return BwtTarCandidate::Skip;
    }
    let mut pos = 0usize;
    let mut ne = 0usize;
    let mut payload_total = 0usize;
    let mut g1_bytes = 0usize;
    let mut exec_bytes = 0usize;
    let mut g3_bytes = 0usize;
    let mut first_ext: Option<&[u8]> = None;
    let mut multi_ext = false;
    while pos + 512 <= n {
        if p[pos..pos + 512].iter().all(|&b| b == 0) {
            break;
        }
        if !tar_chksum_ok(&p[pos..pos + 512]) {
            return BwtTarCandidate::Skip;
        }
        let Some(sz) = tar_parse_size(&p[pos..pos + 512]) else {
            return BwtTarCandidate::Skip;
        };
        let tf = p[pos + 156];
        let data_sz = if matches!(tf, 0 | b'0' | b'L' | b'K' | b'x' | b'g') {
            sz as usize
        } else if sz == 0 {
            0
        } else {
            return BwtTarCandidate::Skip;
        };
        if data_sz > 0x7FFF_FFFF {
            return BwtTarCandidate::Skip;
        }
        let data_off = pos + 512;
        let Some(padded) = data_sz.checked_add(511).map(|v| v & !511) else {
            return BwtTarCandidate::Skip;
        };
        if data_off.checked_add(padded).is_none_or(|end| end > n) {
            return BwtTarCandidate::Skip;
        }
        if !multi_ext {
            let name_end = p[pos..pos + 100].iter().position(|&b| b == 0).unwrap_or(100);
            let name = &p[pos..pos + name_end];
            let dot = name.iter().rposition(|&b| b == b'.');
            let sl = name.iter().rposition(|&b| b == b'/');
            let ext = match dot {
                Some(d) if sl.is_none_or(|s| d > s) => &name[d..],
                _ => &[],
            };
            match first_ext {
                None => first_ext = Some(ext),
                Some(first) if !first.eq_ignore_ascii_case(ext) => multi_ext = true,
                _ => {}
            }
        }
        let dp = &p[data_off..data_off + data_sz];
        if is_exec_magic(dp) {
            g1_bytes += data_sz;
            if !(dp[0] == 0x83 && dp[1] == 0x01) {
                exec_bytes += data_sz;
            }
        } else if is_compressed_magic(dp) {
            g3_bytes += data_sz;
        }
        payload_total += data_sz;
        ne += 1;
        pos = data_off + padded;
    }
    if ne < 16 || pos * 100 < n * 80 {
        return BwtTarCandidate::Skip;
    }
    let tail_len = n - pos;
    let tail_zeros = p[pos..n].iter().all(|&b| b == 0);
    let tail_stored = if !tail_zeros && tail_len > 0 { tail_len } else { 0 };
    // Exact encoded length for `text_wrt_mode == 0` (BCJ is length-preserving).
    let encoded_len = 16 + ne * 523 + 16 + payload_total + 5 + tail_stored;
    if payload_total > 0 && ne.saturating_mul(512) > payload_total {
        return BwtTarCandidate::Keep;
    }
    if level >= 8 && n > CB_L8_FIT_LIMIT && encoded_len <= CB_L8_FIT_LIMIT {
        return BwtTarCandidate::Keep;
    }
    let check_opaque = g3_bytes >= super::pdf_repr::MIN_OPAQUE_TAIL
        && g3_bytes < encoded_len
        && g3_bytes >= encoded_len.div_ceil(4);
    let check_lzp = level >= 8 && n > CB_LZP_PROBE_MIN_BYTES && multi_ext;
    let check_arm64 = g1_bytes >= 16_384 && exec_bytes.saturating_mul(2) >= g1_bytes;
    if check_opaque || check_lzp || check_arm64 {
        return BwtTarCandidate::Probe { check_opaque, check_lzp, check_arm64 };
    }
    BwtTarCandidate::Skip
}

/// Byte range of group 3 (pre-compressed payloads) inside a `tar_repr` stream `p` when it is large
/// enough for Balanced's `BLOCK_FLAG_RAW_SPAN` budget (`>= 25%` of `p` and `>= 4 KiB`) and strictly
/// opaque (uniform byte distribution, high order-0 entropy, near-zero repeated chunks via
/// [`super::pdf_repr::lane_is_opaque`], and near-zero short 8-byte repeats).
///
/// Any `p` is safe: malformed, truncated, compressible, or duplicated streams return `None`.
#[cfg(feature = "encode")]
pub fn opaque_compressed_span(p: &[u8]) -> Option<std::ops::Range<usize>> {
    let n = p.len();
    if n < 16 || p[0] != b'T' || p[1] != b'R' {
        return None;
    }
    let ne = get_u32(&p[10..14]) as usize;
    if ne == 0 || ne > (n - 16) / 523 {
        return None;
    }
    let mut pos = 16 + ne * 523;
    for _ in 0..3 {
        if pos + 4 > n {
            return None;
        }
        let glen = get_u32(&p[pos..pos + 4]) as usize;
        pos += 4;
        if glen > n - pos {
            return None;
        }
        pos += glen;
    }
    if pos + 4 > n {
        return None;
    }
    let g3_len = get_u32(&p[pos..pos + 4]) as usize;
    let g3_start = pos + 4;
    if g3_len < super::pdf_repr::MIN_OPAQUE_TAIL || g3_len > n - g3_start {
        return None;
    }
    let g3_end = g3_start + g3_len;
    if g3_end + 5 > n {
        return None;
    }
    let tail_zeros = p[g3_end] != 0;
    let tail_len = get_u32(&p[g3_end + 1..g3_end + 5]) as usize;
    let expected_end = if tail_zeros {
        g3_end + 5
    } else {
        g3_end.checked_add(5)?.checked_add(tail_len)?
    };
    if expected_end != n {
        return None;
    }
    if g3_len >= n || g3_len < n.div_ceil(4) {
        return None;
    }
    let lane = &p[g3_start..g3_end];
    if !looks_random_lane(lane)
        || has_low_delta_entropy(lane)
        || !super::pdf_repr::lane_is_opaque(lane)
        || has_short_repeats(lane)
    {
        return None;
    }
    Some(g3_start..g3_end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_tar_entry(archive: &mut Vec<u8>, name: &str, body: &[u8]) {
        let mut hdr = [0u8; 512];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        hdr[100..108].copy_from_slice(b"0000644\0");
        hdr[108..116].copy_from_slice(b"0000000\0");
        hdr[116..124].copy_from_slice(b"0000000\0");
        let sz_str = format!("{:011o}\0", body.len());
        hdr[124..136].copy_from_slice(sz_str.as_bytes());
        hdr[136..148].copy_from_slice(b"00000000000\0");
        hdr[148..156].fill(b' ');
        hdr[156] = b'0';
        hdr[257..263].copy_from_slice(b"ustar\0");
        hdr[263..265].copy_from_slice(b"00");
        let cksum: u64 = hdr.iter().map(|&b| b as u64).sum();
        let ck_str = format!("{cksum:06o}\0 ");
        hdr[148..156].copy_from_slice(ck_str.as_bytes());
        archive.extend_from_slice(&hdr);
        archive.extend_from_slice(body);
        let pad = (512 - (body.len() & 511)) & 511;
        archive.resize(archive.len() + pad, 0);
    }

    fn build_tar(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut archive = Vec::new();
        for (name, body) in files {
            append_tar_entry(&mut archive, name, body);
        }
        // Standard 1024-byte zero trailer.
        archive.resize(archive.len() + 1024, 0);
        archive
    }

    fn make_x86_elf(size: usize, seed: u32) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        buf[..4].copy_from_slice(b"\x7fELF");
        let mut st = seed.wrapping_mul(0x9E37_79B9) | 1;
        let mut i = 64;
        while i + 8 <= size {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 16 == 0 {
                // CALL/JMP to one of 256 functions.
                buf[i] = if (st & 1) == 0 { 0xE8 } else { 0xE9 };
                let rel = (st >> 24) as i32 * 64 - i as i32;
                buf[i + 1..i + 5].copy_from_slice(&rel.to_le_bytes());
                buf[i + 5] = 0x48;
                buf[i + 6] = 0x89;
                buf[i + 7] = 0xE5;
                i += 8;
            } else {
                buf[i] = (st >> 24) as u8;
                i += 1;
            }
        }
        buf
    }

    fn make_x86_pe(size: usize, seed: u32) -> Vec<u8> {
        let mut buf = make_x86_elf(size, seed);
        buf[0] = b'M';
        buf[1] = b'Z';
        buf[2] = 0x90;
        buf[3] = 0x00;
        buf
    }

    fn make_arm64_elf(size: usize, seed: u32) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        buf[..4].copy_from_slice(b"\x7fELF");
        let mut st = seed.wrapping_mul(0x85EB_CA6B) | 1;
        let mut i = 64;
        while i + 4 <= size {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let inst: u32 = if (st & 0x0F) == 0 {
                // ARM64 B/BL to one of 128 functions (~6% density).
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let imm = ((st >> 25) * 64).wrapping_sub(i as u32 / 4) & 0x03FF_FFFF;
                let op = if (st & 1) == 0 { 0x1400_0000 } else { 0x9400_0000 };
                op | imm
            } else {
                // Varied non-branch 32-bit instruction without fixed stride structure,
                // avoiding 0xE8/0xE9 bytes, which would look like x86 branches.
                let mut w = st ^ (st.rotate_left(13));
                if (w & 0x7C00_0000) == 0x1400_0000 {
                    w ^= 0x2000_0000;
                }
                let mut b = w.to_le_bytes();
                for byte in &mut b {
                    if *byte == 0xE8 || *byte == 0xE9 {
                        *byte ^= 0x10;
                    }
                }
                u32::from_le_bytes(b)
            };
            buf[i..i + 4].copy_from_slice(&inst.to_le_bytes());
            i += 4;
        }
        buf
    }

    fn make_non_exec_structured_elf(size: usize) -> Vec<u8> {
        // ELF magic puts it in group 1, but payload is stride-8 little-endian counters so
        // `biject_v2::auto_select` selects a non-BCJ record/shuffle mode while `detect_exec_mode`
        // returns `None`.
        let mut buf = vec![0u8; size];
        let mut r = 0usize;
        while r * 8 + 8 <= size {
            let v0 = (r as u32).wrapping_mul(17).wrapping_add(1000);
            let v1 = (r as u32).wrapping_mul(3).wrapping_add(500);
            buf[r * 8..r * 8 + 4].copy_from_slice(&v0.to_le_bytes());
            buf[r * 8 + 4..r * 8 + 8].copy_from_slice(&v1.to_le_bytes());
            r += 1;
        }
        buf[..4].copy_from_slice(b"\x7fELF");
        buf
    }

    fn make_prose(size: usize, tag: usize) -> Vec<u8> {
        let line = format!(
            "Entry {tag:03}: lossless tar representation test line with varied vocabulary.\n"
        );
        line.as_bytes().iter().copied().cycle().take(size).collect()
    }

    fn make_png_stub(size: usize, seed: u8) -> Vec<u8> {
        let mut buf = vec![0u8; size];
        buf[..4].copy_from_slice(b"\x89PNG");
        for (i, b) in buf[4..].iter_mut().enumerate() {
            *b = seed.wrapping_add((i.wrapping_mul(73) ^ (i >> 3)) as u8);
        }
        buf
    }

    /// Reference group-1 encoding: the group gathered first, then scored and filtered as one
    /// buffer. Scoring it in place must give the same bytes.
    fn reference_group1_bytes(
        encoded_stream: &[u8],
        allow_x86_bcj: bool,
    ) -> (u8, Vec<u8>) {
        let orig_size = get_u64(&encoded_stream[2..10]) as usize;
        let ne = get_u32(&encoded_stream[10..14]) as usize;
        let applied_exec = encoded_stream[15];
        let mut pos = 16 + ne * (7 + 4 + 512);
        let g0_len = get_u32(&encoded_stream[pos..pos + 4]) as usize;
        pos += 4 + g0_len;
        let g1_len = get_u32(&encoded_stream[pos..pos + 4]) as usize;
        let g1_encoded = &encoded_stream[pos + 4..pos + 4 + g1_len];
        let raw_g1 = match applied_exec {
            3 => {
                let mut v = g1_encoded.to_vec();
                biject_v2::bcj_x86_inverse_inplace(&mut v);
                v
            }
            4 => {
                let mut v = g1_encoded.to_vec();
                biject_v2::bcj_arm64_inverse_inplace(&mut v);
                v
            }
            0 => g1_encoded.to_vec(),
            other => panic!("unexpected applied_exec {other}"),
        };
        assert!(raw_g1.len() <= orig_size);
        match bcj::detect(&raw_g1).filter(|&k| allow_x86_bcj || k == BcjKind::Arm64) {
            Some(kind) => {
                let mut expected = raw_g1;
                bcj::encode_inplace(kind, &mut expected);
                (if kind == BcjKind::X86 { 3 } else { 4 }, expected)
            }
            None => (0, raw_g1),
        }
    }

    fn assert_parity_and_roundtrip(
        tar: &[u8],
        text_wrt_mode: i32,
        allow_x86_bcj: bool,
        expected_exec_flag: u8,
    ) {
        let mut out = Vec::new();
        assert!(
            encode(tar, &mut out, text_wrt_mode, 0, false, allow_x86_bcj),
            "tar_repr::encode should accept test archive"
        );
        assert!(decodes_to(&out, tar), "streaming decodes_to mismatch");
        let mut decoded = Vec::new();
        assert!(decode(&out, &mut decoded), "tar_repr::decode failed");
        assert_eq!(decoded, tar, "roundtrip bytes differ");

        assert_eq!(
            out[15], expected_exec_flag,
            "unexpected applied_exec flag for allow_x86_bcj={allow_x86_bcj}"
        );

        let (ref_flag, ref_g1) = reference_group1_bytes(&out, allow_x86_bcj);
        assert_eq!(
            out[15], ref_flag,
            "applied_exec diverged from the gathered group"
        );
        let ne = get_u32(&out[10..14]) as usize;
        let mut pos = 16 + ne * (7 + 4 + 512);
        let g0_len = get_u32(&out[pos..pos + 4]) as usize;
        pos += 4 + g0_len;
        let g1_len = get_u32(&out[pos..pos + 4]) as usize;
        let actual_g1 = &out[pos + 4..pos + 4 + g1_len];
        assert_eq!(
            actual_g1,
            ref_g1.as_slice(),
            "group-1 bytes diverged from the gathered group"
        );
    }

    #[test]
    fn x86_elf_and_pe_tar_allow_x86_bcj_parity() {
        // Multi-entry x86 ELF TAR where group-1 spans well past the 256 KiB probe window
        // (both first entry < 256 KiB and first entry > 256 KiB cases).
        let mut files = Vec::new();
        for i in 0..10 {
            files.push((format!("bin/part_{i:02}.elf"), make_x86_elf(40_960, i as u32 + 1)));
        }
        for i in 0..6 {
            files.push((format!("doc/readme_{i:02}.txt"), make_prose(4096, i)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_parity_and_roundtrip(&tar, 0, false, 0);
        assert_parity_and_roundtrip(&tar, 0, true, 3);
        assert_parity_and_roundtrip(&tar, 1, false, 0);
        assert_parity_and_roundtrip(&tar, 1, true, 3);

        // Single large PE entry > 256 KiB exercises the zero-copy borrowed probe path.
        let mut pe_files: Vec<(String, Vec<u8>)> = vec![
            ("app/main.exe".into(), make_x86_pe(320_000, 42)),
            ("app/helper.dll".into(), make_x86_pe(96_000, 43)),
        ];
        for i in 0..14 {
            pe_files.push((format!("txt/f_{i:02}.txt"), make_prose(2048, i)));
        }
        let pe_borrowed: Vec<(&str, Vec<u8>)> =
            pe_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let pe_tar = build_tar(&pe_borrowed);
        assert_parity_and_roundtrip(&pe_tar, 0, false, 0);
        assert_parity_and_roundtrip(&pe_tar, 0, true, 3);
    }

    #[test]
    fn arm64_elf_tar_applies_bcj_regardless_of_allow_x86_bcj() {
        let mut files = Vec::new();
        for i in 0..10 {
            files.push((format!("lib/arm_{i:02}.so"), make_arm64_elf(36_864, i as u32 + 1)));
        }
        for i in 0..6 {
            files.push((format!("doc/notes_{i:02}.txt"), make_prose(4096, i)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_parity_and_roundtrip(&tar, 0, false, 4);
        assert_parity_and_roundtrip(&tar, 0, true, 4);
    }

    #[test]
    fn non_exec_binary_tar_skips_non_bcj_biject_modes_identically() {
        let structured = make_non_exec_structured_elf(320_000);
        let sp = biject_v2::auto_select(&structured, true);
        assert!(
            !sp.is_identity()
                && sp.mode != biject_v2::Mode::BcjX86
                && sp.mode != biject_v2::Mode::BcjArm64,
            "fixture must trigger a non-BCJ biject_v2 mode, got {:?}",
            sp.mode
        );

        let mut files: Vec<(String, Vec<u8>)> = vec![
            ("data/blob_a.bin".into(), structured),
            ("data/blob_b.bin".into(), make_non_exec_structured_elf(65_536)),
        ];
        for i in 0..14 {
            files.push((format!("doc/d_{i:02}.txt"), make_prose(2048, i)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_parity_and_roundtrip(&tar, 0, false, 0);
        assert_parity_and_roundtrip(&tar, 0, true, 0);
    }

    #[test]
    fn mixed_tar_with_all_four_groups_parity() {
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..4 {
            files.push((format!("src/file_{i}.rs"), make_prose(8192, i)));
            files.push((format!("bin/tool_{i}.elf"), make_x86_elf(81_920, i as u32 + 10)));
            files.push((format!("raw/blob_{i}.dat"), vec![(i as u8).wrapping_mul(37); 8192]));
            files.push((format!("img/icon_{i}.png"), make_png_stub(8192, i as u8 + 1)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_parity_and_roundtrip(&tar, 0, false, 0);
        assert_parity_and_roundtrip(&tar, 0, true, 3);
        assert_parity_and_roundtrip(&tar, 1, false, 0);
        assert_parity_and_roundtrip(&tar, 1, true, 3);
    }

    #[test]
    fn filters_are_scored_on_the_whole_group() {
        // Each group starts with 256 KiB or more that says nothing about its code, or says so of
        // the wrong architecture: only the whole group gives the right filter.
        let text = [b"\x7fELF".to_vec(), vec![b'a'; 300_000]].concat();
        let x86 = make_x86_elf(600_000, 7);
        let arm64 = make_arm64_elf(600_000, 9);
        let mut object = make_x86_elf(600_000, 11);
        for unit in object[64..].chunks_exact_mut(16) {
            unit[1..5].fill(0);
        }
        for (what, bodies, flag, flag_no_x86) in [
            ("late x86", vec![text.clone(), x86.clone()], 3, 0),
            ("late ARM64", vec![text, arm64.clone()], 4, 4),
            ("little x86, then ARM64", vec![x86[..280_000].to_vec(), arm64.clone(), arm64.clone()], 4, 4),
            ("relocatable x86", vec![object], 0, 0),
            ("x86, then flat data", vec![x86, [b"\x7fELF".to_vec(), vec![0; 900_000]].concat()], 3, 0),
        ] {
            let mut files: Vec<(String, Vec<u8>)> = Vec::new();
            for (i, body) in bodies.into_iter().enumerate() {
                files.push((format!("bin/{i}.elf"), body));
            }
            for i in 0..15 {
                files.push((format!("doc/{i:02}.txt"), make_prose(8192, i)));
            }
            let borrowed: Vec<(&str, Vec<u8>)> =
                files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
            let tar = build_tar(&borrowed);
            println!("{what}");
            assert_parity_and_roundtrip(&tar, 0, true, flag);
            assert_parity_and_roundtrip(&tar, 0, false, flag_no_x86);
        }
    }

    fn xorshift_bytes(len: usize, mut seed: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            })
            .collect()
    }

    fn make_opaque_png(size: usize, seed: u64) -> Vec<u8> {
        let mut buf = b"\x89PNG\r\n\x1a\n".to_vec();
        buf.extend_from_slice(&xorshift_bytes(size.saturating_sub(8), seed));
        buf
    }

    fn make_fake_zip(size: usize, seed: u64) -> Vec<u8> {
        let mut buf = b"PK\x03\x04\x14\x00\x00\x00\x08\x00".to_vec();
        buf.extend_from_slice(&xorshift_bytes(size.saturating_sub(buf.len()), seed));
        buf
    }

    fn make_compressible_pdf(size: usize, tag: usize) -> Vec<u8> {
        let mut p = b"%PDF-1.7\n".to_vec();
        let mut k = 1usize;
        while p.len() < size {
            let txt = format!(
                "BT /F1 12 Tf 72 712 Td (Doc {tag} obj {k} compressible pdf stream) Tj ET\n"
            )
            .repeat(6);
            p.extend_from_slice(
                format!("{k} 0 obj\n<< /Length {} >>\nstream\n{txt}endstream\nendobj\n", txt.len())
                    .as_bytes(),
            );
            k += 1;
        }
        p.extend_from_slice(b"trailer\n<< /Size 10 >>\n%%EOF\n");
        p
    }

    #[test]
    fn opaque_compressed_span_accepts_strictly_opaque_group3() {
        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..12 {
            files.push((format!("doc/note_{i:02}.txt"), make_prose(4096, i)));
        }
        for i in 0..4 {
            files.push((format!("img/pic_{i:02}.png"), make_opaque_png(24_576, 100 + i as u64)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_eq!(
            bwt_tar_candidate(&tar, 5),
            BwtTarCandidate::Probe { check_opaque: true, check_lzp: false, check_arm64: false }
        );

        let mut enc = Vec::new();
        assert!(encode(&tar, &mut enc, 0, 0, false, false));
        let span = opaque_compressed_span(&enc).expect("opaque g3 span");
        assert_eq!(span.len(), 4 * 24_576);
        assert!(span.len() >= enc.len().div_ceil(4));
        assert!(decodes_to(&enc, &tar));

        // Malformed / extra trailing byte / truncated streams must be rejected.
        let mut extra = enc.clone();
        extra.push(0);
        assert!(opaque_compressed_span(&extra).is_none());
        assert!(opaque_compressed_span(&enc[..enc.len() - 1]).is_none());
        assert!(opaque_compressed_span(&enc[..15]).is_none());
    }

    #[test]
    fn opaque_compressed_span_rejects_duplicated_zips_and_compressible_pdfs() {
        // 1. Duplicated ZIPs: high order-0 entropy, uniform bytes, but repeated payloads.
        let dup_zip = make_fake_zip(16_384, 777);
        let mut dup_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..10 {
            dup_files.push((format!("doc/readme_{i:02}.txt"), make_prose(4096, i)));
        }
        for i in 0..6 {
            dup_files.push((format!("pkg/copy_{i:02}.zip"), dup_zip.clone()));
        }
        let dup_borrowed: Vec<(&str, Vec<u8>)> =
            dup_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let dup_tar = build_tar(&dup_borrowed);
        let mut dup_enc = Vec::new();
        assert!(encode(&dup_tar, &mut dup_enc, 0, 0, false, false));
        assert!(
            opaque_compressed_span(&dup_enc).is_none(),
            "duplicated ZIPs must never bypass as opaque raw span"
        );

        // 2. Compressible PDFs: %PDF magic places them in group 3, but syntax/content shrinks.
        let mut pdf_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..10 {
            pdf_files.push((format!("doc/readme_{i:02}.txt"), make_prose(4096, i)));
        }
        for i in 0..6 {
            pdf_files.push((format!("pdf/doc_{i:02}.pdf"), make_compressible_pdf(16_384, i)));
        }
        let pdf_borrowed: Vec<(&str, Vec<u8>)> =
            pdf_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let pdf_tar = build_tar(&pdf_borrowed);
        let mut pdf_enc = Vec::new();
        assert!(encode(&pdf_tar, &mut pdf_enc, 0, 0, false, false));
        assert!(
            opaque_compressed_span(&pdf_enc).is_none(),
            "compressible PDFs must never bypass as opaque raw span"
        );

        // 3. Almost-random PDFs with repeated 70-byte object headers (short-repeat gate).
        let mut pdf995_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..12 {
            pdf995_files.push((format!("doc/readme_{i:02}.txt"), make_prose(4096, i)));
        }
        for i in 0..8 {
            let mut p = b"%PDF-1.7\n".to_vec();
            for k in 0..4 {
                let fl = xorshift_bytes(4096, (i * 10 + k + 1) as u64);
                p.extend_from_slice(
                    b"1 0 obj\n<< /Length 4096 /Filter /FlateDecode /Type /XObject >>\nstream\n",
                );
                p.extend_from_slice(&fl);
                p.extend_from_slice(b"\nendstream\nendobj\n");
            }
            pdf995_files.push((format!("pdf/hi_{i:02}.pdf"), p));
        }
        let pdf995_borrowed: Vec<(&str, Vec<u8>)> =
            pdf995_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let pdf995_tar = build_tar(&pdf995_borrowed);
        let mut pdf995_enc = Vec::new();
        assert!(encode(&pdf995_tar, &mut pdf995_enc, 0, 0, false, false));
        assert!(
            opaque_compressed_span(&pdf995_enc).is_none(),
            "repeated PDF syntax headers must be rejected by short-repeat check"
        );

        // 4. Below 25% share: small opaque group 3 is rejected.
        let mut small_g3_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..15 {
            small_g3_files.push((format!("doc/big_{i:02}.txt"), make_prose(8192, i)));
        }
        small_g3_files.push(("img/tiny.png".into(), make_opaque_png(8192, 999)));
        let small_borrowed: Vec<(&str, Vec<u8>)> =
            small_g3_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let small_tar = build_tar(&small_borrowed);
        assert_eq!(bwt_tar_candidate(&small_tar, 5), BwtTarCandidate::Skip);
        let mut small_enc = Vec::new();
        assert!(encode(&small_tar, &mut small_enc, 0, 0, false, false));
        assert!(opaque_compressed_span(&small_enc).is_none());
    }

    #[test]
    fn bwt_tar_candidate_keeps_framing_heavy_and_big_head_tiny_tars() {
        // Big head files followed by tiny text members: average payload < 512 B, regardless of
        // whether big files sit at the start of the archive.
        let mut files: Vec<(String, Vec<u8>)> = vec![
            ("big/a.txt".into(), make_prose(40_000, 1)),
            ("big/b.txt".into(), make_prose(40_000, 2)),
        ];
        for i in 0..400 {
            files.push((format!("tiny/t_{i:04}.txt"), make_prose(250, i + 10)));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert_eq!(bwt_tar_candidate(&tar, 5), BwtTarCandidate::Keep);
        assert_eq!(bwt_tar_candidate(&tar, 9), BwtTarCandidate::Keep);

        // Normal medium-member TAR (avg >> 512 B, <= 4 MiB, no opaque group 3) stays Skip.
        let norm: Vec<(String, Vec<u8>)> =
            (0..32).map(|i| (format!("src/f_{i:02}.c"), make_prose(4096, i))).collect();
        let norm_ref: Vec<(&str, Vec<u8>)> =
            norm.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let norm_tar = build_tar(&norm_ref);
        assert_eq!(bwt_tar_candidate(&norm_tar, 5), BwtTarCandidate::Skip);
        assert_eq!(bwt_tar_candidate(&norm_tar, 9), BwtTarCandidate::Skip);
    }

    #[test]
    fn lzp_ordering_wins_detects_extension_locality_gain() {
        // Build two subtrees separated by enough distinct bytes of another extension to evict the
        // 20-bit LZP hash table in raw order, while extension grouping puts the duplicate copies
        // back-to-back.
        let dup_h: Vec<Vec<u8>> = (0..256)
            .map(|i| {
                xorshift_bytes(2_048, 1000 + i as u64)
                    .into_iter()
                    .map(|b| b' ' + (b % 90))
                    .collect()
            })
            .collect();
        // ~7.5 MiB filler with a different extension (.dat) that saturates the 20-bit LZP table
        // between v1/ and v2/ in raw order.
        let filler: Vec<Vec<u8>> = (0..60)
            .map(|i| {
                xorshift_bytes(131_072, 9000 + i as u64)
                    .into_iter()
                    .map(|b| b' ' + (b % 90))
                    .collect()
            })
            .collect();

        let mut files: Vec<(String, Vec<u8>)> = Vec::new();
        for (i, body) in dup_h.iter().enumerate() {
            files.push((format!("v1/inc_{i:02}.h"), body.clone()));
        }
        for (i, body) in filler.iter().enumerate() {
            files.push((format!("mid/fill_{i:02}.dat"), body.clone()));
        }
        for (i, body) in dup_h.iter().enumerate() {
            files.push((format!("v2/inc_{i:02}.h"), body.clone()));
        }
        let borrowed: Vec<(&str, Vec<u8>)> =
            files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = build_tar(&borrowed);
        assert!(tar.len() > CB_LZP_PROBE_MIN_BYTES);
        assert_eq!(bwt_tar_candidate(&tar, 5), BwtTarCandidate::Skip);
        assert_eq!(
            bwt_tar_candidate(&tar, 9),
            BwtTarCandidate::Probe { check_opaque: false, check_lzp: true, check_arm64: false }
        );
        let mut enc = Vec::new();
        assert!(encode(&tar, &mut enc, 0, 0, false, false));
        assert!(lzp_ordering_wins(&tar, &enc));

        // Unique multi-extension TAR with no cross-subtree duplicates must not trigger.
        let mut uniq_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..20 {
            let body: Vec<u8> = xorshift_bytes(131_072, 20_000 + i as u64)
                .into_iter()
                .map(|b| b' ' + (b % 90))
                .collect();
            let ext = if i % 2 == 0 { "h" } else { "c" };
            uniq_files.push((format!("src/u_{i:02}.{ext}"), body));
        }
        let uniq_ref: Vec<(&str, Vec<u8>)> =
            uniq_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let uniq_tar = build_tar(&uniq_ref);
        let mut uniq_enc = Vec::new();
        assert!(encode(&uniq_tar, &mut uniq_enc, 0, 0, false, false));
        assert!(!lzp_ordering_wins(&uniq_tar, &uniq_enc));
    }

    #[test]
    fn bwt_tar_candidate_arm64_heavy_vs_tiny_arm64_mixed_tars() {
        // 1. Sub-threshold (< 16 KiB) ARM64 ELF inside a text TAR stays Skip.
        let mut sub_files: Vec<(String, Vec<u8>)> = vec![
            ("bin/tiny.elf".into(), make_arm64_elf(12_288, 1)),
        ];
        for i in 0..20 {
            sub_files.push((format!("doc/d_{i:02}.txt"), make_prose(4096, i)));
        }
        let sub_ref: Vec<(&str, Vec<u8>)> =
            sub_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let sub_tar = build_tar(&sub_ref);
        assert_eq!(bwt_tar_candidate(&sub_tar, 5), BwtTarCandidate::Skip);
        assert_ne!(
            super::super::auto_repr_encode_opt(&sub_tar, super::super::CODEC_BWT, 5).map(|(id, _)| id),
            Some(super::super::REPR_TAR)
        );

        // 2. ARM64-heavy mixed TAR: bwt_tar_candidate probes arm64 and Balanced keeps REPR_TAR
        //    with applied_exec == APPLIED_EXEC_ARM64 because branch savings outweigh TAR overhead.
        let mut heavy_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..8 {
            heavy_files.push((format!("lib/arm_{i:02}.so"), make_arm64_elf(65_536, i as u32 + 1)));
        }
        for i in 0..24 {
            heavy_files.push((format!("doc/d_{i:02}.txt"), make_prose(8192, i)));
        }
        let heavy_ref: Vec<(&str, Vec<u8>)> =
            heavy_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let heavy_tar = build_tar(&heavy_ref);
        assert_eq!(
            bwt_tar_candidate(&heavy_tar, 5),
            BwtTarCandidate::Probe { check_opaque: false, check_lzp: false, check_arm64: true }
        );
        let mut enc = Vec::new();
        let meta = encode_with_meta(&heavy_tar, &mut enc, 0, 0, false, false).expect("tar encode");
        assert_eq!(meta.applied_exec, APPLIED_EXEC_ARM64);
        assert!(arm64_gain_outweighs_overhead(meta.arm64_gain, meta.entries, heavy_tar.len(), meta.g1_len));
        let (repr_id, _) = super::super::auto_repr_encode_opt(&heavy_tar, super::super::CODEC_BWT, 5)
            .expect("Balanced should keep REPR_TAR for ARM64-heavy mixed TAR");
        assert_eq!(repr_id, super::super::REPR_TAR);

        // 3. Tiny-ARM64 mixed TAR (>= 16 KiB ARM64, but dwarfed by many text entries so TAR
        //    overhead outweighs ARM64 BCJ gain): bwt_tar_candidate probes, Balanced skips REPR_TAR.
        let mut tiny_files: Vec<(String, Vec<u8>)> = vec![
            ("lib/small_arm.so".into(), make_arm64_elf(24_576, 7)),
        ];
        for i in 0..400 {
            tiny_files.push((format!("doc/note_{i:04}.md"), make_prose(4096, i)));
        }
        let tiny_ref: Vec<(&str, Vec<u8>)> =
            tiny_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tiny_tar = build_tar(&tiny_ref);
        assert_eq!(
            bwt_tar_candidate(&tiny_tar, 5),
            BwtTarCandidate::Probe { check_opaque: false, check_lzp: false, check_arm64: true }
        );
        let mut tiny_enc = Vec::new();
        let tiny_meta =
            encode_with_meta(&tiny_tar, &mut tiny_enc, 0, 0, false, false).expect("tar encode");
        assert_eq!(tiny_meta.applied_exec, APPLIED_EXEC_ARM64);
        assert!(!arm64_gain_outweighs_overhead(
            tiny_meta.arm64_gain,
            tiny_meta.entries,
            tiny_tar.len(),
            tiny_meta.g1_len
        ));
        assert_ne!(
            super::super::auto_repr_encode_opt(&tiny_tar, super::super::CODEC_BWT, 5).map(|(id, _)| id),
            Some(super::super::REPR_TAR),
            "Balanced should skip REPR_TAR when tiny ARM64 gain is outweighed by TAR overhead"
        );

        // 4. x86-heavy mixed TAR: Balanced runs with allow_x86_bcj=false, so applied_exec == 0
        //    and Balanced skips REPR_TAR even though exec_bytes is large.
        let mut x86_files: Vec<(String, Vec<u8>)> = Vec::new();
        for i in 0..8 {
            x86_files.push((format!("lib/x86_{i:02}.so"), make_x86_elf(65_536, i as u32 + 1)));
        }
        for i in 0..24 {
            x86_files.push((format!("doc/d_{i:02}.txt"), make_prose(8192, i)));
        }
        let x86_ref: Vec<(&str, Vec<u8>)> =
            x86_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let x86_tar = build_tar(&x86_ref);
        assert_eq!(
            bwt_tar_candidate(&x86_tar, 5),
            BwtTarCandidate::Probe { check_opaque: false, check_lzp: false, check_arm64: true }
        );
        assert_ne!(
            super::super::auto_repr_encode_opt(&x86_tar, super::super::CODEC_BWT, 5).map(|(id, _)| id),
            Some(super::super::REPR_TAR),
            "Balanced must not keep REPR_TAR when x86 BCJ is disabled (applied_exec == 0)"
        );
    }

    #[test]
    fn opaque_compressed_span_rejects_random_walk_and_stride_correlated_streams() {
        let make_walk_pdf = |len: usize, stride: usize, seed: u64| -> Vec<u8> {
            let mut out = b"%PDF-1.4\n".to_vec();
            let mut body = vec![0u8; len];
            let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for lane in 0..stride {
                let mut x = (lane as u8).wrapping_mul(67);
                let mut i = lane;
                while i < len {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    let step = ((st >> 24) % 17) as i16 - 8;
                    x = x.wrapping_add(step as u8);
                    body[i] = x;
                    i += stride;
                }
            }
            out.extend_from_slice(&body);
            out
        };

        let make_ramp_pdf = |len: usize, step: u8| -> Vec<u8> {
            let mut out = b"%PDF-1.4\n".to_vec();
            out.extend((0..len).map(|i| (i as u8).wrapping_mul(step)));
            out
        };

        let make_stride_counter_pdf = |len: usize, stride: usize| -> Vec<u8> {
            let mut out = b"%PDF-1.4\n".to_vec();
            let mut body = vec![0u8; len];
            for k in 0..(len / stride) {
                if stride == 2 {
                    let v = ((k as u32).wrapping_mul(137) & 0xFFFF) as u16;
                    body[k * 2..k * 2 + 2].copy_from_slice(&v.to_le_bytes());
                } else {
                    let v = (k as u32).wrapping_mul(2_654_435_761);
                    body[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            out.extend_from_slice(&body);
            out
        };

        for (label, pdfs) in [
            ("order-1 +-8 walk", (0..4).map(|i| make_walk_pdf(32_768, 1, 10 + i)).collect::<Vec<_>>()),
            ("stride-2 +-8 walk", (0..4).map(|i| make_walk_pdf(32_768, 2, 20 + i)).collect::<Vec<_>>()),
            ("stride-4 +-8 walk", (0..4).map(|i| make_walk_pdf(32_768, 4, 30 + i)).collect::<Vec<_>>()),
            ("smooth ramp", (0..4).map(|i| make_ramp_pdf(32_768, 1 + 2 * i as u8)).collect::<Vec<_>>()),
            ("stride-2 counter", (0..4).map(|_| make_stride_counter_pdf(32_768, 2)).collect::<Vec<_>>()),
            ("stride-4 counter", (0..4).map(|_| make_stride_counter_pdf(32_768, 4)).collect::<Vec<_>>()),
        ] {
            let mut files: Vec<(String, Vec<u8>)> = (0..12)
                .map(|i| (format!("doc/d_{i:02}.txt"), make_prose(4096, i)))
                .collect();
            for (i, body) in pdfs.into_iter().enumerate() {
                files.push((format!("pdf/w_{i:02}.pdf"), body));
            }
            let borrowed: Vec<(&str, Vec<u8>)> =
                files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
            let tar = build_tar(&borrowed);
            let mut enc = Vec::new();
            assert!(encode(&tar, &mut enc, 0, 0, false, false), "{label}: encode");
            assert!(
                opaque_compressed_span(&enc).is_none(),
                "{label}: uniform-order-0 predictable stream must be rejected"
            );
        }

        // Genuine random/compressed lane at the 4 KiB floor and larger must still pass.
        let mut ok_files: Vec<(String, Vec<u8>)> = (0..12)
            .map(|i| (format!("doc/d_{i:02}.txt"), make_prose(4096, i)))
            .collect();
        for i in 0..4 {
            ok_files.push((format!("img/r_{i:02}.png"), make_opaque_png(32_768, 500 + i as u64)));
        }
        let ok_ref: Vec<(&str, Vec<u8>)> =
            ok_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let ok_tar = build_tar(&ok_ref);
        let mut ok_enc = Vec::new();
        assert!(encode(&ok_tar, &mut ok_enc, 0, 0, false, false));
        assert!(
            opaque_compressed_span(&ok_enc).is_some(),
            "genuine random/compressed PNG lane must still pass as opaque"
        );
    }
}
