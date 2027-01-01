//! Generic 100% Lossless XML Tag-Tree + Leaf & Attribute Columnar Shredder (`xml_shred.h`).
//! Inspired by XMill (Hartmut Liefke & Dan Suciu, SIGMOD 2000).
//! Emits and decodes v2 ("X2") streams.

use super::bounded::decode_to;
use super::find_byte;
use super::reorder::{MatchSink, Sink};
use super::struct_text::{
    decode_column, encode_column, get_u32, get_u64, get_uvarint, put_u32, put_u64, put_uvarint,
    DecodedCol, EncodedCol, Slice,
};
use super::{FastBuildHasher, FastMap};

#[inline]
fn is_tag_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

#[inline]
fn is_tag_char(c: u8) -> bool {
    is_tag_start(c) || c.is_ascii_digit() || matches!(c, b':' | b'-' | b'.')
}

fn match_leaf(p: &[u8], pos: usize) -> Option<(usize, usize, usize, usize, usize)> {
    let n = p.len();
    if pos + 7 >= n || p[pos] != b'<' || !is_tag_start(p[pos + 1]) {
        return None;
    }
    let mut j = pos + 2;
    while j < n && j - pos < 48 && is_tag_char(p[j]) {
        j += 1;
    }
    if j >= n {
        return None;
    }
    let tl = j - (pos + 1);
    if p[j] != b'>' {
        if p[j] != b' ' {
            return None;
        }
        let mut k = j + 1;
        let max_k = n.min(pos + 1 + 64);
        while k < max_k && p[k] != b'>' && p[k] != b'<' {
            k += 1;
        }
        if k >= max_k || p[k] != b'>' || p[k - 1] == b'/' {
            return None;
        }
        j = k;
    }
    let ol = j - (pos + 1);
    let vs = j + 1;
    let search_lim = (n - vs).min(4096);
    let rel = find_byte(&p[vs..vs + search_lim], b'<')?;
    let ve = vs + rel;
    if ve + 3 + tl <= n
        && p[ve + 1] == b'/'
        && p[ve + 2..ve + 2 + tl] == p[pos + 1..pos + 1 + tl]
        && p[ve + 2 + tl] == b'>'
    {
        Some((ol, tl, vs, ve, ve + 3 + tl))
    } else {
        None
    }
}

fn match_attr(p: &[u8], tag_end: usize, pos: usize) -> Option<(usize, usize, usize, usize)> {
    if pos + 4 >= tag_end || !is_tag_start(p[pos]) {
        return None;
    }
    let mut j = pos + 1;
    while j < tag_end && j - pos < 36 && is_tag_char(p[j]) {
        j += 1;
    }
    if j + 2 >= tag_end || p[j] != b'=' {
        return None;
    }
    let q = p[j + 1];
    if q != b'"' && q != b'\'' {
        return None;
    }
    let vs = j + 2;
    let lim = tag_end.min(vs + 1024);
    let mut ve = vs;
    while ve < lim && p[ve] != q {
        ve += 1;
    }
    if ve >= lim || p[ve] != q {
        return None;
    }
    Some(((j + 2) - pos, vs, ve, ve + 1))
}

/// Lightweight sample check to early-reject large non-columnar XML files before 3 full-file passes.
fn sample_has_xml_columns(p: &[u8], bwt_mode: bool) -> bool {
    let n = p.len();
    let mut leaf_info: FastMap<&[u8], (u32, u64)> =
        FastMap::with_capacity_and_hasher(128, FastBuildHasher::default());
    let mut i = 0usize;
    while i + 7 < n {
        let rel = match find_byte(&p[i..], b'<') {
            Some(r) => r,
            None => break,
        };
        let pos = i + rel;
        if let Some((ol, _tl, _vs, _ve, te)) = match_leaf(p, pos) {
            let spec = &p[pos + 1..pos + 1 + ol];
            let e = leaf_info.entry(spec).or_insert((0, 0));
            e.0 += 1;
            e.1 += (te - pos) as u64;
            i = te;
        } else {
            i = pos + 1;
        }
    }
    let mut leaf_cov = 0u64;
    for &(cnt, bytes) in leaf_info.values() {
        if cnt >= 2 {
            leaf_cov += bytes;
        }
    }
    if leaf_cov * 100 >= n as u64 * 12 {
        return true;
    }
    let want_attrs = !bwt_mode || (leaf_cov * 100 < n as u64 * 25);
    if !want_attrs {
        return false;
    }
    let mut attr_info: FastMap<&[u8], (u32, u64)> =
        FastMap::with_capacity_and_hasher(64, FastBuildHasher::default());
    let mut i = 0usize;
    while i + 5 < n {
        let rel = match find_byte(&p[i..], b'<') {
            Some(r) => r,
            None => break,
        };
        let pos = i + rel;
        if let Some((ol, _, _, _, te)) = match_leaf(p, pos)
            && leaf_info.get(&p[pos + 1..pos + 1 + ol]).is_some_and(|&(c, _)| c >= 2) {
                i = te;
                continue;
            }
        if pos + 2 < n && is_tag_start(p[pos + 1]) {
            let tlim = n.min(pos + 4096);
            if let Some(gt_rel) = find_byte(&p[pos + 1..tlim], b'>') {
                let gt_pos = pos + 1 + gt_rel;
                let mut a = pos + 2;
                while a < gt_pos && is_tag_char(p[a]) {
                    a += 1;
                }
                while a < gt_pos {
                    if matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                        while a < gt_pos && matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                            a += 1;
                        }
                        if let Some((kl, _, _, ae)) = match_attr(p, gt_pos, a) {
                            let ak = &p[a..a + kl];
                            let e = attr_info.entry(ak).or_insert((0, 0));
                            e.0 += 1;
                            e.1 += (ae - a) as u64;
                            a = ae;
                            continue;
                        }
                    }
                    a += 1;
                }
                i = gt_pos + 1;
                continue;
            }
        }
        i = pos + 1;
    }
    let mut total_cov = leaf_cov;
    for &(cnt, bytes) in attr_info.values() {
        if cnt >= 4 {
            total_cov += bytes;
        }
    }
    total_cov * 100 >= n as u64 * 12
}

pub(crate) fn prefix_might_match(prefix: &[u8], mid: &[u8], total_len: u64, bwt_mode: bool) -> bool {
    if total_len < 8192 {
        return false;
    }
    let lim = total_len.min(65536) as usize;
    if prefix.len() < lim {
        return true;
    }
    let mut lt = 0usize;
    let mut gt = 0usize;
    let mut close_tag = 0usize;
    for i in 0..lim.saturating_sub(2) {
        if prefix[i] == b'<' {
            lt += 1;
            if prefix[i + 1] == b'/' {
                close_tag += 1;
            }
        } else if prefix[i] == b'>' {
            gt += 1;
        }
    }
    if lt < 32 || gt < 32 || (close_tag < 8 && lt < 64) {
        return false;
    }
    if total_len >= 1_048_576 && prefix.len() >= 131_072
        && super::reorder::find_subslice(&prefix[..131_072], super::reorder::MARK).is_some()
            && super::reorder::find_subslice(&prefix[..131_072], b"<revision>").is_some()
        {
            return false;
        }
    if total_len <= 524_288 || prefix.len() < 262_144 {
        return true;
    }
    if sample_has_xml_columns(&prefix[..262_144], bwt_mode) {
        return true;
    }
    if total_len >= 1_048_576 {
        if mid.is_empty() {
            return true;
        }
        let mlen = mid.len().min(131_072);
        return sample_has_xml_columns(&mid[..mlen], bwt_mode);
    }
    false
}

pub fn encode(p: &[u8], out: &mut Vec<u8>, bwt_mode: bool) -> bool {
    let n = p.len();
    if n < 8192 {
        return false;
    }

    let lim = n.min(65536);
    let mut lt = 0usize;
    let mut gt = 0usize;
    let mut close_tag = 0usize;
    for i in 0..lim.saturating_sub(2) {
        if p[i] == b'<' {
            lt += 1;
            if p[i + 1] == b'/' {
                close_tag += 1;
            }
        } else if p[i] == b'>' {
            gt += 1;
        }
    }
    if lt < 32 || gt < 32 || (close_tag < 8 && lt < 64) {
        return false;
    }

    // Early-reject MediaWiki `<page>` dumps (handled by reorder + wiki_meta, never columnar XML).
    if n >= 1_048_576 {
        let scan = n.min(131_072);
        if super::reorder::find_subslice(&p[..scan], super::reorder::MARK).is_some()
            && super::reorder::find_subslice(&p[..scan], b"<revision>").is_some()
        {
            return false;
        }
    }

    // Fast 256 KB sample pre-filter before running 3 full-file passes on large inputs.
    if n > 524_288 && !sample_has_xml_columns(&p[..262_144], bwt_mode) {
        let mid_ok = n >= 1_048_576
            && sample_has_xml_columns(&p[n / 2..(n / 2 + 131_072).min(n)], bwt_mode);
        if !mid_ok {
            return false;
        }
    }

    // 4-way unrolled byte histogram to avoid store-to-load forwarding stalls.
    let mut bf0 = [0u32; 256];
    let mut bf1 = [0u32; 256];
    let mut bf2 = [0u32; 256];
    let mut bf3 = [0u32; 256];
    let (chunks, rem) = p.as_chunks::<4>();
    for ch in chunks {
        bf0[ch[0] as usize] += 1;
        bf1[ch[1] as usize] += 1;
        bf2[ch[2] as usize] += 1;
        bf3[ch[3] as usize] += 1;
    }
    for &b in rem {
        bf0[b as usize] += 1;
    }
    let mut bfreq = [0u32; 256];
    for c in 0..256 {
        bfreq[c] = bf0[c] + bf1[c] + bf2[c] + bf3[c];
    }
    let mut esc = 1u8;
    let mut best_f = u32::MAX;
    for c in [
        1u8, 2, 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
        28, 29, 30, 31, 0,
    ] {
        if bfreq[c as usize] < best_f {
            best_f = bfreq[c as usize];
            esc = c;
        }
    }

    // Pass 1a: count leaf elements
    let mut leaf_info: FastMap<&[u8], (u32, u64, u8)> = FastMap::with_capacity_and_hasher(256, FastBuildHasher::default());
    let mut i = 0usize;
    while i + 7 < n {
        let rel = match find_byte(&p[i..], b'<') {
            Some(r) => r,
            None => break,
        };
        let pos = i + rel;
        if let Some((ol, tl, _vs, _ve, te)) = match_leaf(p, pos) {
            let spec = &p[pos + 1..pos + 1 + ol];
            let entry = leaf_info.entry(spec).or_insert((0, 0, tl as u8));
            entry.0 += 1;
            entry.1 += (te - pos) as u64;
            entry.2 = tl as u8;
            i = te;
        } else {
            i = pos + 1;
        }
    }

    let mut ranked_leaf: Vec<(u64, &[u8], u8)> = leaf_info
        .into_iter()
        .filter(|&(_, (cnt, _, _))| cnt >= 24)
        .map(|(spec, (_, bytes, tl))| (bytes, spec, tl))
        .collect();
    ranked_leaf.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    if ranked_leaf.len() > 180 {
        ranked_leaf.truncate(180);
    }

    struct ColSpec<'a> {
        kind: u8,
        spec: &'a [u8],
        tlen: u8,
    }
    let mut leaf_map: FastMap<&[u8], u8> = FastMap::with_capacity_and_hasher(ranked_leaf.len(), FastBuildHasher::default());
    let mut col_specs: Vec<ColSpec<'_>> = Vec::with_capacity(ranked_leaf.len());
    let mut covered_bytes = 0u64;
    let mut attr_leaf_bytes = 0u64;
    for &(bytes, spec, tl) in &ranked_leaf {
        leaf_map.insert(spec, col_specs.len() as u8);
        col_specs.push(ColSpec {
            kind: 0,
            spec,
            tlen: tl,
        });
        covered_bytes += bytes;
        if (tl as usize) < spec.len() {
            attr_leaf_bytes += bytes;
        }
    }

    if bwt_mode && covered_bytes * 100 >= n as u64 * 25 && attr_leaf_bytes * 2 > covered_bytes {
        return false;
    }

    // Pass 1b: count attributes inside non-matched tags
    let want_attrs = !bwt_mode || (covered_bytes * 100 < n as u64 * 25);
    let mut attr_info: FastMap<&[u8], (u32, u64)> = FastMap::with_capacity_and_hasher(128, FastBuildHasher::default());
    if want_attrs {
        let mut i = 0usize;
        while i + 5 < n {
            let rel = match find_byte(&p[i..], b'<') {
                Some(r) => r,
                None => break,
            };
            let pos = i + rel;
            if let Some((ol, _, _, _, te)) = match_leaf(p, pos)
                && leaf_map.contains_key(&p[pos + 1..pos + 1 + ol]) {
                    i = te;
                    continue;
                }
            if pos + 2 < n && is_tag_start(p[pos + 1]) {
                let tlim = n.min(pos + 4096);
                if let Some(gt_rel) = find_byte(&p[pos + 1..tlim], b'>') {
                    let gt_pos = pos + 1 + gt_rel;
                    let mut a = pos + 2;
                    while a < gt_pos && is_tag_char(p[a]) {
                        a += 1;
                    }
                    while a < gt_pos {
                        if matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                            while a < gt_pos && matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                                a += 1;
                            }
                            if let Some((kl, _, _, ae)) = match_attr(p, gt_pos, a) {
                                let ak = &p[a..a + kl];
                                let e = attr_info.entry(ak).or_insert((0, 0));
                                e.0 += 1;
                                e.1 += (ae - a) as u64;
                                a = ae;
                                continue;
                            }
                        }
                        a += 1;
                    }
                    i = gt_pos + 1;
                    continue;
                }
            }
            i = pos + 1;
        }
    }

    let mut ranked_attr: Vec<(u64, &[u8])> = attr_info
        .into_iter()
        .filter(|&(_, (cnt, _))| cnt >= 128)
        .map(|(ak, (_, bytes))| (bytes, ak))
        .collect();
    ranked_attr.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    let max_attr = 250usize.saturating_sub(col_specs.len());
    if ranked_attr.len() > max_attr {
        ranked_attr.truncate(max_attr);
    }

    let mut attr_map: FastMap<&[u8], u8> = FastMap::with_capacity_and_hasher(ranked_attr.len(), FastBuildHasher::default());
    for &(bytes, ak) in &ranked_attr {
        attr_map.insert(ak, col_specs.len() as u8);
        col_specs.push(ColSpec {
            kind: 1,
            spec: ak,
            tlen: 0,
        });
        covered_bytes += bytes;
    }

    if col_specs.is_empty() || covered_bytes * 100 < n as u64 * 25 {
        return false;
    }

    // Pass 2: collect column slices & skeleton length
    let ncols = col_specs.len();
    let mut cols: Vec<Vec<Slice>> = vec![Vec::new(); ncols];
    let mut item_col: Vec<u8> = Vec::new();
    let mut skel_len = 0usize;
    let mut total_items = 0usize;
    let mut i = 0usize;
    while i < n {
        if p[i] != b'<' {
            let e = match find_byte(&p[i..], b'<') {
                Some(r) => i + r,
                None => n,
            };
            skel_len += e - i;
            if best_f > 0 {
                skel_len += p[i..e].iter().filter(|&&b| b == esc).count();
            }
            i = e;
            continue;
        }
        if let Some((ol, _tl, vs, ve, te)) = match_leaf(p, i)
            && let Some(&cid) = leaf_map.get(&p[i + 1..i + 1 + ol]) {
                cols[cid as usize].push(Slice {
                    off: vs as u32,
                    len: (ve - vs) as u32,
                });
                item_col.push(cid);
                skel_len += 2;
                total_items += 1;
                i = te;
                continue;
            }
        if !attr_map.is_empty() && i + 2 < n && is_tag_start(p[i + 1]) {
            let tlim = n.min(i + 4096);
            if let Some(gt_rel) = find_byte(&p[i + 1..tlim], b'>') {
                let gt_pos = i + 1 + gt_rel;
                let mut a = i;
                skel_len += if p[a] == esc { 2 } else { 1 };
                a += 1;
                while a < gt_pos && is_tag_char(p[a]) {
                    skel_len += if p[a] == esc { 2 } else { 1 };
                    a += 1;
                }
                while a <= gt_pos {
                    if a < gt_pos && matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                        while a < gt_pos && matches!(p[a], b' ' | b'\t' | b'\n' | b'\r') {
                            skel_len += if p[a] == esc { 2 } else { 1 };
                            a += 1;
                        }
                        if let Some((kl, avs, ave, ae)) = match_attr(p, gt_pos, a)
                            && let Some(&cid) = attr_map.get(&p[a..a + kl]) {
                                cols[cid as usize].push(Slice {
                                    off: avs as u32,
                                    len: (ave - avs) as u32,
                                });
                                item_col.push(cid);
                                skel_len += 2;
                                total_items += 1;
                                a = ae;
                                continue;
                            }
                    }
                    if a <= gt_pos {
                        skel_len += if p[a] == esc { 2 } else { 1 };
                        a += 1;
                    }
                }
                i = gt_pos + 1;
                continue;
            }
        }
        skel_len += if p[i] == esc { 2 } else { 1 };
        i += 1;
    }

    if total_items < 64 {
        return false;
    }

    let mut hdr = Vec::new();
    hdr.push(b'X');
    hdr.push(b'2');
    put_u64(&mut hdr, n as u64);
    hdr.push(esc);
    hdr.push(ncols as u8);
    for c in 0..ncols {
        hdr.push(col_specs[c].kind);
        put_uvarint(&mut hdr, col_specs[c].spec.len() as u64);
        hdr.extend_from_slice(col_specs[c].spec);
        if col_specs[c].kind == 0 {
            hdr.push(col_specs[c].tlen);
        }
        put_u32(&mut hdr, cols[c].len() as u32);
    }

    let fixed = hdr.len() + 4 + skel_len;
    if fixed * 100 > n * 75 {
        return false;
    }

    let mut ecols: Vec<Option<EncodedCol>> = Vec::with_capacity(ncols);
    let mut total = fixed;
    for col in cols.iter().take(ncols) {
        if !col.is_empty() {
            let mut ec = encode_column(p, col, &[]);
            total += ec.payload.len();
            if total * 100 > n * 75 {
                return false;
            }
            ec.dict_ids = Vec::new();
            ec.nums = Vec::new();
            ec.num_ok = Vec::new();
            ecols.push(Some(ec));
        } else {
            ecols.push(None);
        }
    }

    out.clear();
    out.reserve(total);
    out.extend_from_slice(&hdr);
    put_u32(out, skel_len as u32);

    let put_lit = |out: &mut Vec<u8>, mut a: usize, b: usize| {
        if best_f == 0 {
            out.extend_from_slice(&p[a..b]);
            return;
        }
        while a < b {
            let e = match find_byte(&p[a..b], esc) {
                Some(r) => a + r,
                None => b,
            };
            out.extend_from_slice(&p[a..e]);
            if e == b {
                break;
            }
            out.push(esc);
            out.push(0xFF);
            a = e + 1;
        }
    };

    let mut next = vec![0usize; ncols];
    let mut at = 0usize;
    for &c in &item_col {
        let cid = c as usize;
        let s = cols[cid][next[cid]];
        next[cid] += 1;
        let cs = &col_specs[cid];
        let from = if cs.kind == 0 {
            s.off as usize - cs.spec.len() - 2
        } else {
            s.off as usize - cs.spec.len()
        };
        put_lit(out, at, from);
        out.push(esc);
        out.push(c);
        at = if cs.kind == 0 {
            s.off as usize + s.len as usize + 3 + cs.tlen as usize
        } else {
            s.off as usize + s.len as usize + 1
        };
    }
    put_lit(out, at, n);
    if out.len() != fixed {
        return false;
    }
    for ec in ecols.into_iter().flatten() {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_v2<O: Sink>(p: &[u8], out: &mut O) -> bool {
    let n = p.len();
    if n < 12 || p[0] != b'X' || p[1] != b'2' {
        return false;
    }
    let orig_size = get_u64(&p[2..10]);
    let esc = p[10];
    let ncols = p[11] as usize;
    if ncols == 0 || ncols > 250 || orig_size > out.limit() as u64 {
        return false;
    }
    let mut pos = 12usize;
    let mut kinds = Vec::with_capacity(ncols);
    let mut specs: Vec<&[u8]> = Vec::with_capacity(ncols);
    let mut tlens = Vec::with_capacity(ncols);
    let mut counts = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        if pos >= n {
            return false;
        }
        let kind = p[pos];
        pos += 1;
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        if sl == 0 || sl > 128 || pos + sl > n {
            return false;
        }
        let spec = &p[pos..pos + sl];
        pos += sl;
        let tlen = if kind == 0 {
            if pos >= n {
                return false;
            }
            let tl = p[pos];
            pos += 1;
            if tl == 0 || tl as usize > spec.len() {
                return false;
            }
            tl
        } else if kind == 1 {
            0
        } else {
            return false;
        };
        if pos + 4 > n {
            return false;
        }
        let cnt = get_u32(&p[pos..pos + 4]) as usize;
        pos += 4;
        kinds.push(kind);
        specs.push(spec);
        tlens.push(tlen);
        counts.push(cnt);
    }
    if pos + 4 > n {
        return false;
    }
    let skel_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + skel_len > n {
        return false;
    }
    let skel = &p[pos..pos + skel_len];
    pos += skel_len;

    let mut dcols = Vec::with_capacity(ncols);
    let mut room = orig_size as usize;
    for &cnt in counts.iter().take(ncols) {
        if cnt > 0 {
            let dc = match decode_column(p, &mut pos, cnt, &[], &mut room) {
                Some(v) => v,
                None => return false,
            };
            dcols.push(dc);
        } else {
            dcols.push(DecodedCol::default());
        }
    }

    let Ok(orig_usize) = usize::try_from(orig_size) else {
        return false;
    };
    out.reserve_hint(orig_usize.min(n.saturating_mul(16).saturating_add(4096)));
    let mut written = 0usize;
    let mut cursor = vec![0usize; ncols];
    let mut i = 0;
    while i < skel_len {
        if skel[i] == esc {
            if i + 1 >= skel_len {
                return false;
            }
            i += 1;
            let code = skel[i];
            if code == 0xFF {
                out.push_byte(esc);
                written += 1;
            } else if (code as usize) < ncols {
                let c = code as usize;
                let idx = cursor[c];
                cursor[c] += 1;
                if idx >= counts[c] {
                    return false;
                }
                let sl = dcols[c].cells[idx];
                let sp = specs[c];
                if kinds[c] == 0 {
                    out.push_byte(b'<');
                    out.push_slice(sp);
                    out.push_byte(b'>');
                    if sl.len > 0 {
                        out.push_slice(&dcols[c].arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    }
                    out.push_slice(b"</");
                    out.push_slice(&sp[..tlens[c] as usize]);
                    out.push_byte(b'>');
                    written += 5 + sp.len() + tlens[c] as usize + sl.len as usize;
                } else {
                    out.push_slice(sp);
                    if sl.len > 0 {
                        out.push_slice(&dcols[c].arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    }
                    let Some(&last) = sp.last() else {
                        return false;
                    };
                    out.push_byte(last);
                    written += sp.len() + sl.len as usize + 1;
                }
            } else {
                return false;
            }
        } else {
            let e = match find_byte(&skel[i..], esc) {
                Some(r) => i + r,
                None => skel_len,
            };
            out.push_slice(&skel[i..e]);
            written += e - i;
            i = e;
            continue;
        }
        i += 1;
    }
    written == orig_size as usize
}

pub fn decode_into<O: Sink>(p: &[u8], out: &mut O) -> bool {
    p.len() >= 2 && p[0] == b'X' && p[1] == b'2' && decode_v2(p, out)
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
