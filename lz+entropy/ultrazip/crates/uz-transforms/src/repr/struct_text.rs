//! Generic 100% lossless Structural Text Shredder (CSV/TSV, JSONL, Structured Logs, KV) (`struct_text.h`).

use super::reorder::{MatchSink, Sink};
use super::{find_byte, FastBuildHasher, FastMap};

#[inline]
pub fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn put_u64(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_le_bytes());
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
pub fn put_uvarint(o: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        o.push(((v & 0x7f) | 0x80) as u8);
        v >>= 7;
    }
    o.push(v as u8);
}

#[inline]
pub fn get_uvarint(p: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut shift = 0u32;
    while *pos < p.len() && shift < 64 {
        let b = p[*pos];
        *pos += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some(v);
        }
        shift += 7;
    }
    None
}

#[inline]
fn zigzag_enc(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

#[inline]
fn zigzag_dec(u: u64) -> i64 {
    ((u >> 1) ^ (u & 1).wrapping_neg()) as i64
}

fn est_bytes_h0(p: &[u8]) -> f64 {
    if p.is_empty() {
        return 0.0;
    }
    let mut cnt = [0u32; 256];
    for &b in p {
        cnt[b as usize] += 1;
    }
    let mut h = 0.0f64;
    let inv = 1.0 / (p.len() as f64);
    for &c in &cnt {
        if c > 0 {
            let q = c as f64 * inv;
            h -= q * f64::from(uz_kernels::fixed_math::log2_f32_det(q as f32));
        }
    }
    (h * p.len() as f64) / 8.0
}

#[derive(Clone, Copy, Default)]
pub struct Slice {
    pub off: u32,
    pub len: u32,
}

fn parse_scaled_int(p: &[u8], frac_digits: usize) -> Option<i64> {
    let len = p.len();
    if len == 0 || len > 20 {
        return None;
    }
    let mut i = 0;
    let neg = if p[0] == b'-' {
        i = 1;
        if i == len {
            return None;
        }
        true
    } else {
        false
    };
    let mut dot = len;
    for (k, &pk) in p.iter().enumerate().take(len).skip(i) {
        if pk == b'.' {
            if dot != len {
                return None;
            }
            dot = k;
        } else if !pk.is_ascii_digit() {
            return None;
        }
    }
    if frac_digits == 0 {
        if dot != len {
            return None;
        }
    } else if dot == len || dot == i || (len - dot - 1) != frac_digits {
        return None;
    }
    let int_len = dot - i;
    if int_len == 0 || (int_len > 1 && p[i] == b'0') {
        return None;
    }
    if neg && int_len == 1 && p[i] == b'0' && frac_digits == 0 {
        return None;
    }
    let mut val = 0u64;
    for &b in &p[i..dot] {
        if val > 900_000_000_000_000_000 {
            return None;
        }
        val = val * 10 + (b - b'0') as u64;
    }
    if frac_digits > 0 {
        for &b in &p[dot + 1..len] {
            if val > 900_000_000_000_000_000 {
                return None;
            }
            val = val * 10 + (b - b'0') as u64;
        }
    }
    if neg && val == 0 {
        return None;
    }
    Some(if neg { -(val as i64) } else { val as i64 })
}

fn format_scaled_int(v: i64, frac_digits: usize, out: &mut Vec<u8>) {
    let mut buf = [0u8; 32];
    let neg = v < 0;
    let mut u = if neg {
        (-(v + 1)) as u64 + 1
    } else {
        v as u64
    };
    let mut n = 0usize;
    if frac_digits == 0 {
        if u == 0 {
            out.push(b'0');
            return;
        }
        while u > 0 {
            buf[n] = b'0' + (u % 10) as u8;
            n += 1;
            u /= 10;
        }
        if neg {
            out.push(b'-');
        }
        while n > 0 {
            n -= 1;
            out.push(buf[n]);
        }
    } else {
        for _ in 0..frac_digits {
            buf[n] = b'0' + (u % 10) as u8;
            n += 1;
            u /= 10;
        }
        buf[n] = b'.';
        n += 1;
        if u == 0 {
            buf[n] = b'0';
            n += 1;
        } else {
            while u > 0 {
                buf[n] = b'0' + (u % 10) as u8;
                n += 1;
                u /= 10;
            }
        }
        if neg {
            out.push(b'-');
        }
        while n > 0 {
            n -= 1;
            out.push(buf[n]);
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ColKind {
    Raw = 0,
    Dict8 = 1,
    NumDelta = 2,
    NumGrpDel = 3,
    NumCross = 4,
    PrefDelta = 5,
    TimeDelta = 6,
    IsoTimeDelta = 7,
}

fn iso_days_from_civil(mut y: i64, m: u32, d: u32) -> i64 {
    if m <= 2 {
        y -= 1;
    }
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe as i64 - 719468
}

fn iso_civil_from_days(mut z: i64) -> (i64, u32, u32) {
    z += 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe as i64 + era * 400 + if m <= 2 { 1 } else { 0 };
    (y, m, d)
}

fn parse_iso_ts(s: &[u8], sep: u8, frac_len: u8) -> Option<i64> {
    let body_len = 19 + if frac_len > 0 { 1 + frac_len as usize } else { 0 };
    if s.len() < body_len {
        return None;
    }
    if s[4] != b'-' || s[7] != b'-' || s[10] != sep || s[13] != b':' || s[16] != b':' {
        return None;
    }
    let dig2 = |off: usize| -> Option<u32> {
        if !s[off].is_ascii_digit() || !s[off + 1].is_ascii_digit() {
            return None;
        }
        Some((s[off] - b'0') as u32 * 10 + (s[off + 1] - b'0') as u32)
    };
    let yh = dig2(0)?;
    let yl = dig2(2)?;
    let mo = dig2(5)?;
    let da = dig2(8)?;
    let hh = dig2(11)?;
    let mm = dig2(14)?;
    let ss = dig2(17)?;
    let yr = (yh * 100 + yl) as i64;
    if !(1970..=2099).contains(&yr) || !(1..=12).contains(&mo) || !(1..=31).contains(&da) || hh > 23 || mm > 59 || ss > 59 {
        return None;
    }
    let days = iso_days_from_civil(yr, mo, da);
    let (cy, cm, cd) = iso_civil_from_days(days);
    if cy != yr || cm != mo || cd != da {
        return None;
    }
    let secs = days * 86400 + hh as i64 * 3600 + mm as i64 * 60 + ss as i64;
    let mut scale = 1i64;
    let mut frac = 0i64;
    if frac_len > 0 {
        if s[19] != b'.' {
            return None;
        }
        for k in 0..frac_len as usize {
            let c = s[20 + k];
            if !c.is_ascii_digit() {
                return None;
            }
            frac = frac * 10 + (c - b'0') as i64;
            scale *= 10;
        }
    }
    Some(secs * scale + frac)
}

pub struct EncodedCol {
    pub kind: ColKind,
    pub is_dict8: bool,
    pub is_num: bool,
    pub frac_digits: usize,
    pub dict_ids: Vec<u8>,
    pub nums: Vec<i64>,
    pub num_ok: Vec<u8>,
    pub payload: Vec<u8>,
}

impl Default for EncodedCol {
    fn default() -> Self {
        Self {
            kind: ColKind::Raw,
            is_dict8: false,
            is_num: false,
            frac_digits: 0,
            dict_ids: Vec::new(),
            nums: Vec::new(),
            num_ok: Vec::new(),
            payload: Vec::new(),
        }
    }
}

pub fn encode_column(data: &[u8], cells: &[Slice], prev_cols: &[EncodedCol]) -> EncodedCol {
    encode_column_inner(data, cells, prev_cols, true)
}

fn encode_column_no_nl(data: &[u8], cells: &[Slice], prev_cols: &[EncodedCol]) -> EncodedCol {
    encode_column_inner(data, cells, prev_cols, false)
}

fn encode_column_inner(
    data: &[u8],
    cells: &[Slice],
    prev_cols: &[EncodedCol],
    check_nl: bool,
) -> EncodedCol {
    let nrows = cells.len();
    let mut ec = EncodedCol::default();
    let mut raw_bytes = 0usize;
    let mut has_nl = false;
    if check_nl {
        for s in cells {
            raw_bytes += s.len as usize + 1;
            if !has_nl
                && s.len > 0
                && find_byte(&data[s.off as usize..s.off as usize + s.len as usize], b'\n').is_some()
            {
                has_nl = true;
            }
        }
    } else {
        for s in cells {
            raw_bytes += s.len as usize + 1;
        }
    }

    let mut best_pay = Vec::new();
    best_pay.push(ColKind::Raw as u8);
    best_pay.push(if has_nl { 1 } else { 0 });
    if !has_nl {
        best_pay.reserve(raw_bytes + 4);
        for s in cells {
            if s.len > 0 {
                best_pay.extend_from_slice(&data[s.off as usize..s.off as usize + s.len as usize]);
            }
            best_pay.push(b'\n');
        }
    } else {
        best_pay.reserve(raw_bytes + nrows);
        for s in cells {
            put_uvarint(&mut best_pay, s.len as u64);
            if s.len > 0 {
                best_pay.extend_from_slice(&data[s.off as usize..s.off as usize + s.len as usize]);
            }
        }
    }
    let mut best_score = est_bytes_h0(&best_pay) + 4.0;
    ec.kind = ColKind::Raw;

    // Candidate 1: Categorical 1-byte dictionary
    {
        let mut dmap: FastMap<&[u8], u8> = FastMap::with_capacity_and_hasher(64, FastBuildHasher::default());
        let mut dict: Vec<&[u8]> = Vec::new();
        // Start modest so high-cardinality columns that bail out early avoid full-column allocs.
        let mut ids = Vec::with_capacity(nrows.min(4096));
        let mut ok = true;
        for s in cells {
            let sl = &data[s.off as usize..s.off as usize + s.len as usize];
            if let Some(&id) = dmap.get(sl) {
                ids.push(id);
            } else {
                if dict.len() >= 255 {
                    ok = false;
                    break;
                }
                let id = dict.len() as u8;
                dmap.insert(sl, id);
                dict.push(sl);
                ids.push(id);
            }
        }
        if ok && !dict.is_empty() {
            ec.is_dict8 = true;
            let mut cand = Vec::with_capacity(16 + nrows);
            cand.push(ColKind::Dict8 as u8);
            cand.push(dict.len() as u8);
            for &w in &dict {
                put_uvarint(&mut cand, w.len() as u64);
                cand.extend_from_slice(w);
            }
            cand.extend_from_slice(&ids);
            ec.dict_ids = ids;
            let sc = est_bytes_h0(&cand);
            if sc + 32.0 < best_score {
                best_score = sc;
                best_pay = cand;
                ec.kind = ColKind::Dict8;
            }
        }
    }

    // Candidate 2: Numeric (int or fixed-decimal)
    let mut detected_frac: Option<usize> = None;
    {
        let mut frac_cnt = [0usize; 8];
        let mut valid_sample = 0usize;
        let samp = nrows.min(256);
        for r in 0..samp {
            let sl = &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize];
            if sl.is_empty() || sl.len() > 20 {
                continue;
            }
            let fd = match sl.iter().position(|&b| b == b'.') {
                None => 0,
                Some(dot) => sl.len() - dot - 1,
            };
            if fd <= 6 && parse_scaled_int(sl, fd).is_some() {
                frac_cnt[fd] += 1;
                valid_sample += 1;
            }
        }
        if valid_sample >= samp * 8 / 10 && valid_sample >= 8 {
            let mut best_f = 0;
            for f in 1..=6 {
                if frac_cnt[f] > frac_cnt[best_f] {
                    best_f = f;
                }
            }
            if frac_cnt[best_f] >= samp * 8 / 10 {
                detected_frac = Some(best_f);
            }
        }
    }

    if let Some(df_val) = detected_frac {
        ec.nums = vec![0i64; nrows];
        ec.num_ok = vec![0u8; nrows];
        let mut ok_cnt = 0usize;
        for r in 0..nrows {
            let sl = &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize];
            if let Some(v) = parse_scaled_int(sl, df_val) {
                ec.nums[r] = v;
                ec.num_ok[r] = 1;
                ok_cnt += 1;
            }
        }
        if ok_cnt * 100 >= nrows * 90 {
            ec.is_num = true;
            ec.frac_digits = df_val;

            let append_exceptions = |cand: &mut Vec<u8>, num_ok: &[u8]| {
                let nexc = nrows - ok_cnt;
                put_uvarint(cand, nexc as u64);
                if nexc > 0 {
                    let mut prev_r = 0usize;
                    for r in 0..nrows {
                        if num_ok[r] == 0 {
                            put_uvarint(cand, (r - prev_r) as u64);
                            prev_r = r;
                            put_uvarint(cand, cells[r].len as u64);
                            if cells[r].len > 0 {
                                cand.extend_from_slice(
                                    &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize],
                                );
                            }
                        }
                    }
                }
            };

            // 2a. Plain row-to-row delta
            {
                let mut cand = Vec::with_capacity(nrows * 2 + 32);
                cand.push(ColKind::NumDelta as u8);
                cand.push(df_val as u8);
                append_exceptions(&mut cand, &ec.num_ok);
                let mut prev = 0i64;
                for r in 0..nrows {
                    if ec.num_ok[r] == 0 {
                        continue;
                    }
                    put_uvarint(&mut cand, zigzag_enc(ec.nums[r] - prev));
                    prev = ec.nums[r];
                }
                let sc = est_bytes_h0(&cand);
                if sc + 16.0 < best_score {
                    best_score = sc;
                    best_pay = cand;
                    ec.kind = ColKind::NumDelta;
                }
            }

            // 2b. Key-grouped delta
            for (kc, prev_col) in prev_cols.iter().enumerate() {
                if !prev_col.is_dict8 {
                    continue;
                }
                let kids = &prev_col.dict_ids;
                let mut cand = Vec::with_capacity(nrows * 2 + 32);
                cand.push(ColKind::NumGrpDel as u8);
                cand.push(df_val as u8);
                cand.push(kc as u8);
                append_exceptions(&mut cand, &ec.num_ok);
                let mut last_by_k = [0i64; 256];
                for r in 0..nrows {
                    if ec.num_ok[r] == 0 {
                        continue;
                    }
                    let k = kids[r] as usize;
                    put_uvarint(&mut cand, zigzag_enc(ec.nums[r] - last_by_k[k]));
                    last_by_k[k] = ec.nums[r];
                }
                let sc = est_bytes_h0(&cand);
                if sc + 16.0 < best_score {
                    best_score = sc;
                    best_pay = cand;
                    ec.kind = ColKind::NumGrpDel;
                }
            }

            // 2c. Cross-column delta
            for (rc, prev_col) in prev_cols.iter().enumerate() {
                if !prev_col.is_num || df_val < prev_col.frac_digits || df_val - prev_col.frac_digits > 3 {
                    continue;
                }
                let df = df_val - prev_col.frac_digits;
                let mut mul_ref = 1i64;
                for _ in 0..df {
                    mul_ref *= 10;
                }
                let mut cand = Vec::with_capacity(nrows * 2 + 32);
                cand.push(ColKind::NumCross as u8);
                cand.push(df_val as u8);
                cand.push(rc as u8);
                cand.push(df as u8);
                append_exceptions(&mut cand, &ec.num_ok);
                let mut prev_raw = 0i64;
                for r in 0..nrows {
                    if ec.num_ok[r] == 0 {
                        continue;
                    }
                    let base = if prev_col.num_ok[r] != 0 {
                        prev_col.nums[r] * mul_ref
                    } else {
                        prev_raw
                    };
                    put_uvarint(&mut cand, zigzag_enc(ec.nums[r] - base));
                    prev_raw = ec.nums[r];
                }
                let sc = est_bytes_h0(&cand);
                if sc + 16.0 < best_score {
                    best_score = sc;
                    best_pay = cand;
                    ec.kind = ColKind::NumCross;
                }
            }
        }
    }

    // Candidate 3: Prefixed fixed-width int / ISO timestamp / HH:MM:SS timestamp
    if ec.kind == ColKind::Raw && nrows >= 32 && (6..=48).contains(&cells[0].len) {
        let l = cells[0].len as usize;
        let s0 = &data[cells[0].off as usize..cells[0].off as usize + l];
        let mut first_diff = l;
        let mut last_diff = 0usize;
        let mut same_len = 0usize;
        let samp = nrows.min(64);
        for r in 0..samp {
            if cells[r].len as usize != l {
                continue;
            }
            same_len += 1;
            let sr = &data[cells[r].off as usize..cells[r].off as usize + l];
            for k in 0..l {
                if sr[k] != s0[k] {
                    if k < first_diff {
                        first_diff = k;
                    }
                    if k > last_diff {
                        last_diff = k;
                    }
                }
            }
        }
        if same_len * 100 >= samp * 90 && first_diff <= last_diff {
            let mut d0 = first_diff;
            let mut d1 = last_diff + 1;
            while d0 > 0 && s0[d0 - 1].is_ascii_digit() {
                d0 -= 1;
            }
            while d1 < l && s0[d1].is_ascii_digit() {
                d1 += 1;
            }
            let dlen = d1 - d0;

            // 3a. Pure fixed-width digits
            if (2..=18).contains(&dlen) && s0[d0..d1].iter().all(|b| b.is_ascii_digit()) {
                let mut ok = vec![0u8; nrows];
                let mut vals = vec![0i64; nrows];
                let mut ok_cnt = 0usize;
                for r in 0..nrows {
                    if cells[r].len as usize != l {
                        continue;
                    }
                    let sr = &data[cells[r].off as usize..cells[r].off as usize + l];
                    if sr[..d0] != s0[..d0] || sr[d1..] != s0[d1..] {
                        continue;
                    }
                    let mut v = 0u64;
                    let mut g = true;
                    for &b in &sr[d0..d1] {
                        if !b.is_ascii_digit() {
                            g = false;
                            break;
                        }
                        v = v * 10 + (b - b'0') as u64;
                    }
                    if g {
                        ok[r] = 1;
                        vals[r] = v as i64;
                        ok_cnt += 1;
                    }
                }
                if ok_cnt * 100 >= nrows * 90 {
                    let mut cand = Vec::with_capacity(nrows * 2 + 64);
                    cand.push(ColKind::PrefDelta as u8);
                    cand.push(d0 as u8);
                    cand.push(dlen as u8);
                    cand.push((l - d1) as u8);
                    cand.extend_from_slice(&s0[..d0]);
                    cand.extend_from_slice(&s0[d1..]);
                    put_uvarint(&mut cand, (nrows - ok_cnt) as u64);
                    let mut prev_r = 0usize;
                    for r in 0..nrows {
                        if ok[r] == 0 {
                            put_uvarint(&mut cand, (r - prev_r) as u64);
                            prev_r = r;
                            put_uvarint(&mut cand, cells[r].len as u64);
                            if cells[r].len > 0 {
                                cand.extend_from_slice(
                                    &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize],
                                );
                            }
                        }
                    }
                    let mut prev = 0i64;
                    for r in 0..nrows {
                        if ok[r] == 0 {
                            continue;
                        }
                        put_uvarint(&mut cand, zigzag_enc(vals[r] - prev));
                        prev = vals[r];
                    }
                    let sc = est_bytes_h0(&cand);
                    if sc + 32.0 < best_score {
                        best_score = sc;
                        best_pay = cand;
                        ec.kind = ColKind::PrefDelta;
                    }
                }
            }

            // 3b. ISO-8601 timestamp
            if ec.kind == ColKind::Raw && l >= 19 {
                let mut found_iso = None;
                for k in 0..=l - 19 {
                    if s0[k + 4] == b'-'
                        && s0[k + 7] == b'-'
                        && (s0[k + 10] == b'T' || s0[k + 10] == b' ')
                        && s0[k + 13] == b':'
                        && s0[k + 16] == b':'
                    {
                        let mut fl = 0u8;
                        if k + 20 < l && s0[k + 19] == b'.' {
                            while k + 20 + (fl as usize) < l && fl < 6 && s0[k + 20 + fl as usize].is_ascii_digit() {
                                fl += 1;
                            }
                        }
                        if parse_iso_ts(&s0[k..], s0[k + 10], fl).is_some() {
                            found_iso = Some((k, s0[k + 10], fl));
                            break;
                        }
                    }
                }
                if let Some((tp, sep, flen)) = found_iso {
                    let blen = 19 + if flen > 0 { 1 + flen as usize } else { 0 };
                    let mut ok = vec![0u8; nrows];
                    let mut ticks = vec![0i64; nrows];
                    let mut ok_cnt = 0usize;
                    for r in 0..nrows {
                        if cells[r].len as usize != l {
                            continue;
                        }
                        let sr = &data[cells[r].off as usize..cells[r].off as usize + l];
                        if sr[..tp] != s0[..tp] || sr[tp + blen..] != s0[tp + blen..] {
                            continue;
                        }
                        if let Some(tv) = parse_iso_ts(&sr[tp..tp + blen], sep, flen) {
                            ok[r] = 1;
                            ticks[r] = tv;
                            ok_cnt += 1;
                        }
                    }
                    if ok_cnt * 100 >= nrows * 90 {
                        let mut cand = Vec::with_capacity(nrows * 3 + 64);
                        cand.push(ColKind::IsoTimeDelta as u8);
                        cand.push(tp as u8);
                        cand.push((l - tp - blen) as u8);
                        cand.push(sep);
                        cand.push(flen);
                        cand.extend_from_slice(&s0[..tp]);
                        cand.extend_from_slice(&s0[tp + blen..]);
                        put_uvarint(&mut cand, (nrows - ok_cnt) as u64);
                        let mut prev_r = 0usize;
                        for r in 0..nrows {
                            if ok[r] == 0 {
                                put_uvarint(&mut cand, (r - prev_r) as u64);
                                prev_r = r;
                                put_uvarint(&mut cand, cells[r].len as u64);
                                if cells[r].len > 0 {
                                    cand.extend_from_slice(
                                        &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize],
                                    );
                                }
                            }
                        }
                        let mut prev = 0i64;
                        for r in 0..nrows {
                            if ok[r] == 0 {
                                continue;
                            }
                            put_uvarint(&mut cand, zigzag_enc(ticks[r] - prev));
                            prev = ticks[r];
                        }
                        let sc = est_bytes_h0(&cand);
                        if sc + 32.0 < best_score {
                            best_score = sc;
                            best_pay = cand;
                            ec.kind = ColKind::IsoTimeDelta;
                        }
                    }
                }
            }

            // 3c. HH:MM:SS timestamp
            if ec.kind == ColKind::Raw && l >= 8 {
                let mut found_t = None;
                for k in 0..=l - 8 {
                    if s0[k + 2] == b':'
                        && s0[k + 5] == b':'
                        && (b'0'..=b'2').contains(&s0[k])
                        && s0[k + 1].is_ascii_digit()
                        && (b'0'..=b'5').contains(&s0[k + 3])
                        && s0[k + 4].is_ascii_digit()
                        && (b'0'..=b'5').contains(&s0[k + 6])
                        && s0[k + 7].is_ascii_digit()
                    {
                        found_t = Some(k);
                        break;
                    }
                }
                if let Some(tp) = found_t {
                    let mut ok = vec![0u8; nrows];
                    let mut secs = vec![0i32; nrows];
                    let mut ok_cnt = 0usize;
                    for r in 0..nrows {
                        if cells[r].len as usize != l {
                            continue;
                        }
                        let sr = &data[cells[r].off as usize..cells[r].off as usize + l];
                        if sr[..tp] != s0[..tp] || sr[tp + 8..] != s0[tp + 8..] {
                            continue;
                        }
                        if sr[tp + 2] != b':' || sr[tp + 5] != b':' {
                            continue;
                        }
                        if !sr[tp].is_ascii_digit()
                            || !sr[tp + 1].is_ascii_digit()
                            || !sr[tp + 3].is_ascii_digit()
                            || !sr[tp + 4].is_ascii_digit()
                            || !sr[tp + 6].is_ascii_digit()
                            || !sr[tp + 7].is_ascii_digit()
                        {
                            continue;
                        }
                        let hh = (sr[tp] - b'0') as i32 * 10 + (sr[tp + 1] - b'0') as i32;
                        let mm = (sr[tp + 3] - b'0') as i32 * 10 + (sr[tp + 4] - b'0') as i32;
                        let ss = (sr[tp + 6] - b'0') as i32 * 10 + (sr[tp + 7] - b'0') as i32;
                        if hh < 24 && mm < 60 && ss < 60 {
                            ok[r] = 1;
                            secs[r] = hh * 3600 + mm * 60 + ss;
                            ok_cnt += 1;
                        }
                    }
                    if ok_cnt * 100 >= nrows * 90 {
                        let mut cand = Vec::with_capacity(nrows * 2 + 64);
                        cand.push(ColKind::TimeDelta as u8);
                        cand.push(tp as u8);
                        cand.push((l - tp - 8) as u8);
                        cand.extend_from_slice(&s0[..tp]);
                        cand.extend_from_slice(&s0[tp + 8..]);
                        put_uvarint(&mut cand, (nrows - ok_cnt) as u64);
                        let mut prev_r = 0usize;
                        for r in 0..nrows {
                            if ok[r] == 0 {
                                put_uvarint(&mut cand, (r - prev_r) as u64);
                                prev_r = r;
                                put_uvarint(&mut cand, cells[r].len as u64);
                                if cells[r].len > 0 {
                                    cand.extend_from_slice(
                                        &data[cells[r].off as usize..cells[r].off as usize + cells[r].len as usize],
                                    );
                                }
                            }
                        }
                        let mut prev = 0i32;
                        for r in 0..nrows {
                            if ok[r] == 0 {
                                continue;
                            }
                            let mut d = secs[r] - prev;
                            if d < -43200 {
                                d += 86400;
                            } else if d > 43200 {
                                d -= 86400;
                            }
                            put_uvarint(&mut cand, zigzag_enc(d as i64));
                            prev = secs[r];
                        }
                        let sc = est_bytes_h0(&cand);
                        if sc + 32.0 < best_score {
                            best_pay = cand;
                            ec.kind = ColKind::TimeDelta;
                        }
                    }
                }
            }
        }
    }

    ec.is_dict8 = ec.kind == ColKind::Dict8;
    ec.is_num = matches!(ec.kind, ColKind::NumDelta | ColKind::NumGrpDel | ColKind::NumCross);
    if !ec.is_dict8 {
        ec.dict_ids = Vec::new();
    }
    if !ec.is_num {
        ec.nums = Vec::new();
        ec.num_ok = Vec::new();
    }
    ec.payload = best_pay;
    ec
}

#[derive(Default)]
pub struct DecodedCol {
    pub is_dict8: bool,
    pub is_num: bool,
    pub frac_digits: usize,
    pub dict_ids: Vec<u8>,
    pub nums: Vec<i64>,
    pub num_ok: Vec<u8>,
    pub arena: Vec<u8>,
    pub cells: Vec<Slice>,
}

pub fn decode_column(p: &[u8], pos: &mut usize, nrows: usize, prev_cols: &[DecodedCol]) -> Option<DecodedCol> {
    let n = p.len();
    if *pos >= n {
        return None;
    }
    let kind = p[*pos];
    *pos += 1;
    let mut dc = DecodedCol {
        cells: vec![Slice::default(); nrows],
        ..Default::default()
    };

    let read_exceptions = |pos: &mut usize, arena: &mut Vec<u8>| -> Option<(Vec<u8>, Vec<Slice>)> {
        let mut is_exc = vec![0u8; nrows];
        let mut exc_sl = vec![Slice::default(); nrows];
        let nexc = get_uvarint(p, pos)? as usize;
        if nexc > nrows {
            return None;
        }
        let mut r = 0usize;
        for _ in 0..nexc {
            let dr = get_uvarint(p, pos)? as usize;
            let sl = get_uvarint(p, pos)? as usize;
            r = r.checked_add(dr)?;
            if r >= nrows || *pos + sl > n {
                return None;
            }
            is_exc[r] = 1;
            let off = arena.len() as u32;
            arena.extend_from_slice(&p[*pos..*pos + sl]);
            exc_sl[r] = Slice { off, len: sl as u32 };
            *pos += sl;
        }
        Some((is_exc, exc_sl))
    };

    match kind {
        0 => {
            // COL_RAW
            if *pos >= n {
                return None;
            }
            let len_mode = p[*pos];
            *pos += 1;
            if len_mode == 0 {
                for r in 0..nrows {
                    let rel = find_byte(&p[*pos..], b'\n')?;
                    let off = dc.arena.len() as u32;
                    dc.arena.extend_from_slice(&p[*pos..*pos + rel]);
                    dc.cells[r] = Slice { off, len: rel as u32 };
                    *pos += rel + 1;
                }
            } else {
                for r in 0..nrows {
                    let sl = get_uvarint(p, pos)? as usize;
                    if *pos + sl > n {
                        return None;
                    }
                    let off = dc.arena.len() as u32;
                    dc.arena.extend_from_slice(&p[*pos..*pos + sl]);
                    dc.cells[r] = Slice { off, len: sl as u32 };
                    *pos += sl;
                }
            }
            Some(dc)
        }
        1 => {
            // COL_DICT8
            if *pos >= n {
                return None;
            }
            let dsz = p[*pos] as usize;
            *pos += 1;
            let mut dwords = Vec::with_capacity(dsz);
            for _ in 0..dsz {
                let wl = get_uvarint(p, pos)? as usize;
                if *pos + wl > n {
                    return None;
                }
                let off = dc.arena.len() as u32;
                dc.arena.extend_from_slice(&p[*pos..*pos + wl]);
                dwords.push(Slice { off, len: wl as u32 });
                *pos += wl;
            }
            if *pos + nrows > n {
                return None;
            }
            dc.is_dict8 = true;
            dc.dict_ids = p[*pos..*pos + nrows].to_vec();
            *pos += nrows;
            for r in 0..nrows {
                let id = dc.dict_ids[r] as usize;
                if id >= dsz {
                    return None;
                }
                dc.cells[r] = dwords[id];
            }
            Some(dc)
        }
        2..=4 => {
            // COL_NUM_DELTA / GRPDEL / CROSS
            if *pos >= n {
                return None;
            }
            let frac = p[*pos] as usize;
            *pos += 1;
            let mut ref_col = 0usize;
            let mut df = 0usize;
            if kind == 3 {
                if *pos >= n {
                    return None;
                }
                ref_col = p[*pos] as usize;
                *pos += 1;
                if ref_col >= prev_cols.len() || !prev_cols[ref_col].is_dict8 {
                    return None;
                }
            } else if kind == 4 {
                if *pos + 2 > n {
                    return None;
                }
                ref_col = p[*pos] as usize;
                df = p[*pos + 1] as usize;
                *pos += 2;
                if ref_col >= prev_cols.len() || !prev_cols[ref_col].is_num || df > 6 {
                    return None;
                }
            }
            let (is_exc, exc_sl) = read_exceptions(pos, &mut dc.arena)?;
            dc.is_num = true;
            dc.frac_digits = frac;
            dc.nums = vec![0i64; nrows];
            dc.num_ok = vec![0u8; nrows];
            dc.arena.reserve(nrows * 8);

            let mut prev = 0i64;
            let mut last_by_k = [0i64; 256];
            let mut mul_ref = 1i64;
            for _ in 0..df {
                mul_ref *= 10;
            }
            for r in 0..nrows {
                if is_exc[r] != 0 {
                    dc.cells[r] = exc_sl[r];
                    continue;
                }
                let d = zigzag_dec(get_uvarint(p, pos)?);
                let v = if kind == 2 {
                    prev = prev.wrapping_add(d);
                    prev
                } else if kind == 3 {
                    let k = prev_cols[ref_col].dict_ids[r] as usize;
                    last_by_k[k] = last_by_k[k].wrapping_add(d);
                    last_by_k[k]
                } else {
                    let base = if prev_cols[ref_col].num_ok[r] != 0 {
                        prev_cols[ref_col].nums[r] * mul_ref
                    } else {
                        prev
                    };
                    prev = base.wrapping_add(d);
                    prev
                };
                dc.nums[r] = v;
                dc.num_ok[r] = 1;
                let off = dc.arena.len() as u32;
                format_scaled_int(v, frac, &mut dc.arena);
                dc.cells[r] = Slice {
                    off,
                    len: dc.arena.len() as u32 - off,
                };
            }
            Some(dc)
        }
        5 => {
            // COL_PREF_DELTA
            if *pos + 3 > n {
                return None;
            }
            let plen = p[*pos] as usize;
            let dlen = p[*pos + 1] as usize;
            let slen = p[*pos + 2] as usize;
            *pos += 3;
            if dlen == 0 || dlen > 18 || *pos + plen + slen > n {
                return None;
            }
            let pref = &p[*pos..*pos + plen];
            *pos += plen;
            let suff = &p[*pos..*pos + slen];
            *pos += slen;
            let (is_exc, exc_sl) = read_exceptions(pos, &mut dc.arena)?;
            let mut prev = 0i64;
            dc.arena.reserve(nrows * (plen + dlen + slen));
            let mut dbuf = [0u8; 20];
            for r in 0..nrows {
                if is_exc[r] != 0 {
                    dc.cells[r] = exc_sl[r];
                    continue;
                }
                prev = prev.wrapping_add(zigzag_dec(get_uvarint(p, pos)?));
                let off = dc.arena.len() as u32;
                dc.arena.extend_from_slice(pref);
                let mut u = prev as u64;
                for k in (0..dlen).rev() {
                    dbuf[k] = b'0' + (u % 10) as u8;
                    u /= 10;
                }
                dc.arena.extend_from_slice(&dbuf[..dlen]);
                dc.arena.extend_from_slice(suff);
                dc.cells[r] = Slice {
                    off,
                    len: (plen + dlen + slen) as u32,
                };
            }
            Some(dc)
        }
        6 => {
            // COL_TIME_DELTA
            if *pos + 2 > n {
                return None;
            }
            let plen = p[*pos] as usize;
            let slen = p[*pos + 1] as usize;
            *pos += 2;
            if *pos + plen + slen > n {
                return None;
            }
            let pref = &p[*pos..*pos + plen];
            *pos += plen;
            let suff = &p[*pos..*pos + slen];
            *pos += slen;
            let (is_exc, exc_sl) = read_exceptions(pos, &mut dc.arena)?;
            let mut prev = 0i32;
            dc.arena.reserve(nrows * (plen + 8 + slen));
            for r in 0..nrows {
                if is_exc[r] != 0 {
                    dc.cells[r] = exc_sl[r];
                    continue;
                }
                let mut v = (prev as i64 + zigzag_dec(get_uvarint(p, pos)?)) as i32 % 86400;
                if v < 0 {
                    v += 86400;
                }
                prev = v;
                let hh = v / 3600;
                let mm = (v / 60) % 60;
                let ss = v % 60;
                let tbuf = [
                    b'0' + (hh / 10) as u8,
                    b'0' + (hh % 10) as u8,
                    b':',
                    b'0' + (mm / 10) as u8,
                    b'0' + (mm % 10) as u8,
                    b':',
                    b'0' + (ss / 10) as u8,
                    b'0' + (ss % 10) as u8,
                ];
                let off = dc.arena.len() as u32;
                dc.arena.extend_from_slice(pref);
                dc.arena.extend_from_slice(&tbuf);
                dc.arena.extend_from_slice(suff);
                dc.cells[r] = Slice {
                    off,
                    len: (plen + 8 + slen) as u32,
                };
            }
            Some(dc)
        }
        7 => {
            // COL_ISO_TIME_DELTA
            if *pos + 4 > n {
                return None;
            }
            let plen = p[*pos] as usize;
            let slen = p[*pos + 1] as usize;
            let sep = p[*pos + 2];
            let flen = p[*pos + 3];
            *pos += 4;
            if flen > 6 || *pos + plen + slen > n {
                return None;
            }
            let pref = &p[*pos..*pos + plen];
            *pos += plen;
            let suff = &p[*pos..*pos + slen];
            *pos += slen;
            let (is_exc, exc_sl) = read_exceptions(pos, &mut dc.arena)?;
            let mut scale = 1i64;
            for _ in 0..flen {
                scale *= 10;
            }
            let blen = 19 + if flen > 0 { 1 + flen as usize } else { 0 };
            let mut prev = 0i64;
            dc.arena.reserve(nrows * (plen + blen + slen));
            let mut tbuf = [0u8; 28];
            for r in 0..nrows {
                if is_exc[r] != 0 {
                    dc.cells[r] = exc_sl[r];
                    continue;
                }
                let tv = prev.wrapping_add(zigzag_dec(get_uvarint(p, pos)?));
                prev = tv;
                if tv < 0 {
                    return None;
                }
                let secs = tv / scale;
                let mut frac = tv % scale;
                let days = secs / 86400;
                let rem = secs % 86400;
                let (yr, mo, da) = iso_civil_from_days(days);
                if !(1970..=2099).contains(&yr) {
                    return None;
                }
                let hh = (rem / 3600) as u32;
                let mm = ((rem / 60) % 60) as u32;
                let ss = (rem % 60) as u32;
                tbuf[0] = b'0' + ((yr / 1000) % 10) as u8;
                tbuf[1] = b'0' + ((yr / 100) % 10) as u8;
                tbuf[2] = b'0' + ((yr / 10) % 10) as u8;
                tbuf[3] = b'0' + (yr % 10) as u8;
                tbuf[4] = b'-';
                tbuf[5] = b'0' + (mo / 10) as u8;
                tbuf[6] = b'0' + (mo % 10) as u8;
                tbuf[7] = b'-';
                tbuf[8] = b'0' + (da / 10) as u8;
                tbuf[9] = b'0' + (da % 10) as u8;
                tbuf[10] = sep;
                tbuf[11] = b'0' + (hh / 10) as u8;
                tbuf[12] = b'0' + (hh % 10) as u8;
                tbuf[13] = b':';
                tbuf[14] = b'0' + (mm / 10) as u8;
                tbuf[15] = b'0' + (mm % 10) as u8;
                tbuf[16] = b':';
                tbuf[17] = b'0' + (ss / 10) as u8;
                tbuf[18] = b'0' + (ss % 10) as u8;
                if flen > 0 {
                    tbuf[19] = b'.';
                    for k in (0..flen as usize).rev() {
                        tbuf[20 + k] = b'0' + (frac % 10) as u8;
                        frac /= 10;
                    }
                }
                let off = dc.arena.len() as u32;
                dc.arena.extend_from_slice(pref);
                dc.arena.extend_from_slice(&tbuf[..blen]);
                dc.arena.extend_from_slice(suff);
                dc.cells[r] = Slice {
                    off,
                    len: (plen + blen + slen) as u32,
                };
            }
            Some(dc)
        }
        _ => None,
    }
}

fn split_lines(p: &[u8]) -> (Vec<Slice>, Slice) {
    let n = p.len();
    let mut lines = Vec::with_capacity(n / 48 + 16);
    let mut i = 0;
    while i < n {
        if let Some(rel) = find_byte(&p[i..], b'\n') {
            lines.push(Slice {
                off: i as u32,
                len: rel as u32,
            });
            i += rel + 1;
        } else {
            return (
                lines,
                Slice {
                    off: i as u32,
                    len: (n - i) as u32,
                },
            );
        }
    }
    (lines, Slice { off: n as u32, len: 0 })
}

fn try_encode_csv(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>) -> bool {
    if lines.len() < 64 {
        return false;
    }
    let delims = *b",\t;|";
    let mut best_delim = 0u8;
    let mut best_ncols = 0usize;
    let mut best_match = 0usize;
    let samp = lines.len().min(256);

    for d in delims {
        let mut cnts = [0usize; 65];
        for r in 0..samp {
            if lines[r].len > 0 && p[lines[r].off as usize] == b'{' {
                continue;
            }
            let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
            let mut nc = 1usize;
            let mut off = 0usize;
            while let Some(rel) = find_byte(&lp[off..], d) {
                nc += 1;
                off += rel + 1;
            }
            if (3..=64).contains(&nc) {
                cnts[nc] += 1;
            }
        }
        for (nc, &cn) in cnts.iter().enumerate().take(65).skip(3) {
            if cn > best_match {
                best_match = cn;
                best_ncols = nc;
                best_delim = d;
            }
        }
    }
    if best_ncols < 3 || best_match * 100 < samp * 85 {
        return false;
    }

    let mut cols: Vec<Vec<Slice>> = (0..best_ncols).map(|_| Vec::with_capacity(lines.len())).collect();
    let mut reg_cnt = 0usize;
    let mut irreg: Vec<(u32, Slice)> = Vec::new();
    let mut row_tmp = vec![Slice::default(); best_ncols];

    for (r, line) in lines.iter().enumerate() {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        let mut nc = 0usize;
        let mut s = 0usize;
        let mut ok = true;
        loop {
            let next = find_byte(&lp[s..], best_delim);
            let k = match next {
                Some(rel) => s + rel,
                None => lp.len(),
            };
            if nc >= best_ncols {
                ok = false;
                break;
            }
            row_tmp[nc] = Slice {
                off: line.off + s as u32,
                len: (k - s) as u32,
            };
            nc += 1;
            if next.is_none() {
                break;
            }
            s = k + 1;
        }
        if ok && nc == best_ncols {
            reg_cnt += 1;
            for (col, &rt) in cols.iter_mut().zip(row_tmp.iter()) {
                col.push(rt);
            }
        } else {
            irreg.push((r as u32, *line));
        }
    }
    if reg_cnt * 100 < lines.len() * 85 {
        return false;
    }

    let mut ecols: Vec<EncodedCol> = Vec::with_capacity(best_ncols);
    for col in cols.iter_mut() {
        let ec = encode_column_no_nl(p, col, &ecols);
        *col = Vec::new();
        ecols.push(ec);
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(1);
    put_u64(out, p.len() as u64);
    out.push(best_delim);
    out.push(best_ncols as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, irreg.len() as u32);
    let mut prev_ir = 0u32;
    for &(idx, sl) in &irreg {
        put_uvarint(out, (idx - prev_ir) as u64);
        prev_ir = idx;
        put_uvarint(out, sl.len as u64);
        if sl.len > 0 {
            out.extend_from_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
        }
    }
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for ec in &ecols {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_csv<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 14 > n {
        return false;
    }
    let delim = p[pos];
    let ncols = p[pos + 1] as usize;
    pos += 2;
    if !(2..=64).contains(&ncols) {
        return false;
    }
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let nirreg = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nirreg > nlines {
        return false;
    }

    let mut is_irreg = vec![false; nlines];
    let mut irreg_sl = vec![Slice::default(); nlines];
    let mut ir = 0usize;
    for _ in 0..nirreg {
        let dr = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        ir = match ir.checked_add(dr) { Some(v) => v, None => return false };
        if ir >= nlines || pos + sl > n {
            return false;
        }
        is_irreg[ir] = true;
        irreg_sl[ir] = Slice { off: pos as u32, len: sl as u32 };
        pos += sl;
    }
    if pos + 4 > n {
        return false;
    }
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let nrows = nlines - nirreg;
    let mut dcols = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let dc = match decode_column(p, &mut pos, nrows, &dcols) {
            Some(v) => v,
            None => return false,
        };
        dcols.push(dc);
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut rr = 0usize;
    for l in 0..nlines {
        if is_irreg[l] {
            let sl = irreg_sl[l];
            if sl.len > 0 {
                out.push_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
        } else {
            for (c, dcol) in dcols.iter().enumerate().take(ncols) {
                if c > 0 {
                    out.push_byte(delim);
                    written += 1;
                }
                let sl = dcol.cells[rr];
                if sl.len > 0 {
                    out.push_slice(&dcol.arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    written += sl.len as usize;
                }
            }
            rr += 1;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

fn parse_jsonl_line(lp: &[u8], off: u32, skel: &mut Vec<u8>, vals: &mut Vec<Slice>) -> bool {
    let len = lp.len();
    skel.clear();
    vals.clear();
    if len < 2 || lp[0] != b'{' || lp[len - 1] != b'}' {
        return false;
    }
    let mut i = 0;
    let mut expect_val = false;
    while i < len {
        let c = lp[i];
        if c == 0x01 {
            return false;
        }
        if c == b'"' {
            let mut j = i + 1;
            while j < len {
                if lp[j] == b'\\' && j + 1 < len {
                    j += 2;
                    continue;
                }
                if lp[j] == b'"' {
                    break;
                }
                j += 1;
            }
            if j >= len {
                return false;
            }
            if expect_val {
                skel.push(b'"');
                skel.push(0x01);
                skel.push(b'"');
                vals.push(Slice {
                    off: off + (i + 1) as u32,
                    len: (j - i - 1) as u32,
                });
                expect_val = false;
            } else {
                skel.extend_from_slice(&lp[i..=j]);
            }
            i = j + 1;
            continue;
        }
        if expect_val && (c == b'-' || c.is_ascii_digit() || matches!(c, b't' | b'f' | b'n')) {
            let mut j = i + 1;
            while j < len && !matches!(lp[j], b',' | b'}' | b']' | b' ' | b'\t') {
                j += 1;
            }
            skel.push(0x01);
            vals.push(Slice {
                off: off + i as u32,
                len: (j - i) as u32,
            });
            expect_val = false;
            i = j;
            continue;
        }
        skel.push(c);
        if c == b':' {
            expect_val = true;
        } else if matches!(c, b',' | b'}' | b']') {
            expect_val = false;
        }
        i += 1;
    }
    !vals.is_empty() && vals.len() <= 64
}

fn try_encode_jsonl(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>) -> bool {
    if lines.len() < 32 {
        return false;
    }
    let samp = lines.len().min(128);
    let mut skel_cnt: FastMap<Vec<u8>, u32> = FastMap::default();
    let mut skel = Vec::new();
    let mut vals = Vec::new();
    let mut json_ok = 0usize;
    let mut best_skel = Vec::new();
    let mut best_cnt = 0u32;
    let mut best_nvals = 0usize;

    for r in 0..samp {
        let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
        if parse_jsonl_line(lp, lines[r].off, &mut skel, &mut vals) {
            json_ok += 1;
            let c = skel_cnt.entry(skel.clone()).or_insert(0);
            *c += 1;
            if *c > best_cnt {
                best_cnt = *c;
                best_skel = skel.clone();
                best_nvals = vals.len();
            }
        }
    }
    if json_ok * 100 < samp * 85 || (best_cnt as usize) * 100 < samp * 60 || best_nvals == 0 {
        return false;
    }

    let mut cols: Vec<Vec<Slice>> = (0..best_nvals).map(|_| Vec::with_capacity(lines.len())).collect();
    let mut irreg: Vec<(u32, Slice)> = Vec::new();
    let mut reg_cnt = 0usize;
    for (r, line) in lines.iter().enumerate() {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if parse_jsonl_line(lp, line.off, &mut skel, &mut vals) && skel == best_skel && vals.len() == best_nvals {
            reg_cnt += 1;
            for (col, &v) in cols.iter_mut().zip(vals.iter()) {
                col.push(v);
            }
        } else {
            irreg.push((r as u32, *line));
        }
    }
    if reg_cnt * 100 < lines.len() * 60 {
        return false;
    }

    let mut ecols: Vec<EncodedCol> = Vec::with_capacity(best_nvals);
    for col in cols.iter_mut() {
        let ec = encode_column_no_nl(p, col, &ecols);
        *col = Vec::new();
        ecols.push(ec);
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(2);
    put_u64(out, p.len() as u64);
    put_u32(out, best_skel.len() as u32);
    out.extend_from_slice(&best_skel);
    out.push(best_nvals as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, irreg.len() as u32);
    let mut prev_ir = 0u32;
    for &(idx, sl) in &irreg {
        put_uvarint(out, (idx - prev_ir) as u64);
        prev_ir = idx;
        put_uvarint(out, sl.len as u64);
        if sl.len > 0 {
            out.extend_from_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
        }
    }
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for ec in &ecols {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_jsonl<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 4 > n {
        return false;
    }
    let skel_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + skel_len + 9 > n {
        return false;
    }
    let skel = &p[pos..pos + skel_len];
    pos += skel_len;
    let nvals = p[pos] as usize;
    pos += 1;
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let nirreg = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nvals == 0 || nvals > 64 || nirreg > nlines {
        return false;
    }

    let mut is_irreg = vec![false; nlines];
    let mut irreg_sl = vec![Slice::default(); nlines];
    let mut ir = 0usize;
    for _ in 0..nirreg {
        let dr = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        ir = match ir.checked_add(dr) { Some(v) => v, None => return false };
        if ir >= nlines || pos + sl > n {
            return false;
        }
        is_irreg[ir] = true;
        irreg_sl[ir] = Slice { off: pos as u32, len: sl as u32 };
        pos += sl;
    }
    if pos + 4 > n {
        return false;
    }
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let nrows = nlines - nirreg;
    let mut dcols = Vec::with_capacity(nvals);
    for _ in 0..nvals {
        let dc = match decode_column(p, &mut pos, nrows, &dcols) {
            Some(v) => v,
            None => return false,
        };
        dcols.push(dc);
    }

    let mut segs: Vec<&[u8]> = Vec::with_capacity(nvals + 1);
    let mut s = 0usize;
    for k in 0..skel_len {
        if skel[k] == 0x01 {
            segs.push(&skel[s..k]);
            s = k + 1;
        }
    }
    segs.push(&skel[s..]);
    if segs.len() != nvals + 1 {
        return false;
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut rr = 0usize;
    for l in 0..nlines {
        if is_irreg[l] {
            let sl = irreg_sl[l];
            if sl.len > 0 {
                out.push_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
        } else {
            for c in 0..nvals {
                if !segs[c].is_empty() {
                    out.push_slice(segs[c]);
                    written += segs[c].len();
                }
                let sl = dcols[c].cells[rr];
                if sl.len > 0 {
                    out.push_slice(&dcols[c].arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    written += sl.len as usize;
                }
            }
            if !segs[nvals].is_empty() {
                out.push_slice(segs[nvals]);
                written += segs[nvals].len();
            }
            rr += 1;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

fn split_log_line(lp: &[u8], off: u32, toks: &mut Vec<Slice>) -> bool {
    let len = lp.len();
    toks.clear();
    let mut i = 0;
    while i < len {
        if lp[i] == b' ' {
            return false;
        }
        let start = i;
        if lp[i] == b'"' {
            i += 1;
            while i < len && lp[i] != b'"' {
                if lp[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if i >= len {
                return false;
            }
            i += 1;
        } else if lp[i] == b'[' {
            i += 1;
            while i < len && lp[i] != b']' {
                i += 1;
            }
            if i >= len {
                return false;
            }
            i += 1;
        } else {
            while i < len && lp[i] != b' ' {
                i += 1;
            }
        }
        toks.push(Slice {
            off: off + start as u32,
            len: (i - start) as u32,
        });
        if i < len {
            if lp[i] != b' ' {
                return false;
            }
            i += 1;
            if i == len {
                return false;
            }
        }
        if toks.len() > 32 {
            return false;
        }
    }
    toks.len() >= 4
}

fn try_encode_logs(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>, lz_mode: bool) -> bool {
    let min_bytes = if lz_mode { 16384 } else { 131072 };
    let min_lines = if lz_mode { 64 } else { 1024 };
    if p.len() < min_bytes || lines.len() < min_lines {
        return false;
    }
    let samp = lines.len().min(256);
    let mut cnts = [0usize; 33];
    let mut toks = Vec::new();
    for r in 0..samp {
        let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
        if split_log_line(lp, lines[r].off, &mut toks) {
            cnts[toks.len()] += 1;
        }
    }
    let mut best_m = 0usize;
    let mut best_c = 0usize;
    for (m, &cm) in cnts.iter().enumerate().take(33).skip(4) {
        if cm > best_c {
            best_c = cm;
            best_m = m;
        }
    }
    if best_m < 4 || best_c * 100 < samp * 85 {
        return false;
    }

    let mut cols: Vec<Vec<Slice>> = (0..best_m).map(|_| Vec::with_capacity(lines.len())).collect();
    let mut irreg: Vec<(u32, Slice)> = Vec::new();
    let mut reg_cnt = 0usize;
    for (r, line) in lines.iter().enumerate() {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if split_log_line(lp, line.off, &mut toks) && toks.len() == best_m {
            reg_cnt += 1;
            for (col, &t) in cols.iter_mut().zip(toks.iter()) {
                col.push(t);
            }
        } else {
            irreg.push((r as u32, *line));
        }
    }
    if reg_cnt * 100 < lines.len() * 85 {
        return false;
    }

    let mut ecols: Vec<EncodedCol> = Vec::with_capacity(best_m);
    for col in cols.iter_mut() {
        let ec = encode_column_no_nl(p, col, &ecols);
        *col = Vec::new();
        ecols.push(ec);
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(3);
    put_u64(out, p.len() as u64);
    out.push(best_m as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, irreg.len() as u32);
    let mut prev_ir = 0u32;
    for &(idx, sl) in &irreg {
        put_uvarint(out, (idx - prev_ir) as u64);
        prev_ir = idx;
        put_uvarint(out, sl.len as u64);
        if sl.len > 0 {
            out.extend_from_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
        }
    }
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for ec in &ecols {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_logs<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 9 > n {
        return false;
    }
    let ncols = p[pos] as usize;
    pos += 1;
    if !(4..=32).contains(&ncols) {
        return false;
    }
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let nirreg = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nirreg > nlines {
        return false;
    }

    let mut is_irreg = vec![false; nlines];
    let mut irreg_sl = vec![Slice::default(); nlines];
    let mut ir = 0usize;
    for _ in 0..nirreg {
        let dr = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        ir = match ir.checked_add(dr) { Some(v) => v, None => return false };
        if ir >= nlines || pos + sl > n {
            return false;
        }
        is_irreg[ir] = true;
        irreg_sl[ir] = Slice { off: pos as u32, len: sl as u32 };
        pos += sl;
    }
    if pos + 4 > n {
        return false;
    }
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let nrows = nlines - nirreg;
    let mut dcols = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let dc = match decode_column(p, &mut pos, nrows, &dcols) {
            Some(v) => v,
            None => return false,
        };
        dcols.push(dc);
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut rr = 0usize;
    for l in 0..nlines {
        if is_irreg[l] {
            let sl = irreg_sl[l];
            if sl.len > 0 {
                out.push_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
        } else {
            for (c, dcol) in dcols.iter().enumerate().take(ncols) {
                if c > 0 {
                    out.push_byte(b' ');
                    written += 1;
                }
                let sl = dcol.cells[rr];
                if sl.len > 0 {
                    out.push_slice(&dcol.arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    written += sl.len as usize;
                }
            }
            rr += 1;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

struct JsonKvField {
    key_tok: Slice,
    val: Slice,
    quoted: u8,
}

fn parse_jsonl_kv_line(lp: &[u8], off: u32, sep_space: bool, out_fields: &mut Vec<JsonKvField>) -> bool {
    let len = lp.len();
    out_fields.clear();
    if len < 4 || lp[0] != b'{' || lp[len - 1] != b'}' {
        return false;
    }
    let mut i = 1;
    while i < len - 1 {
        if lp[i] != b'"' {
            return false;
        }
        let kstart = i;
        i += 1;
        while i < len - 1 {
            if lp[i] == b'\\' && i + 1 < len - 1 {
                i += 2;
                continue;
            }
            if lp[i] == b'"' {
                break;
            }
            i += 1;
        }
        if i >= len - 1 || lp[i] != b'"' {
            return false;
        }
        i += 1;
        if i >= len - 1 || lp[i] != b':' {
            return false;
        }
        i += 1;
        if i < len - 1 && lp[i] == b' ' {
            i += 1;
        }
        let ktok = Slice {
            off: off + kstart as u32,
            len: (i - kstart) as u32,
        };
        if i >= len - 1 {
            return false;
        }

        let val;
        let mut quoted = 0u8;
        if lp[i] == b'"' {
            let vstart = i + 1;
            i += 1;
            while i < len - 1 {
                if lp[i] == b'\\' && i + 1 < len - 1 {
                    i += 2;
                    continue;
                }
                if lp[i] == b'"' {
                    break;
                }
                i += 1;
            }
            if i >= len - 1 || lp[i] != b'"' {
                return false;
            }
            val = Slice {
                off: off + vstart as u32,
                len: (i - vstart) as u32,
            };
            quoted = 1;
            i += 1;
        } else if lp[i] == b'[' || lp[i] == b'{' {
            let vstart = i;
            let mut depth = 0i32;
            while i < len - 1 {
                if lp[i] == b'"' {
                    i += 1;
                    while i < len - 1 {
                        if lp[i] == b'\\' && i + 1 < len - 1 {
                            i += 2;
                            continue;
                        }
                        if lp[i] == b'"' {
                            break;
                        }
                        i += 1;
                    }
                    if i >= len - 1 {
                        return false;
                    }
                } else if lp[i] == b'[' || lp[i] == b'{' {
                    depth += 1;
                } else if lp[i] == b']' || lp[i] == b'}' {
                    depth -= 1;
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            if depth != 0 {
                return false;
            }
            val = Slice {
                off: off + vstart as u32,
                len: (i - vstart) as u32,
            };
        } else {
            let vstart = i;
            while i < len - 1 && lp[i] != b',' {
                i += 1;
            }
            if i == vstart {
                return false;
            }
            val = Slice {
                off: off + vstart as u32,
                len: (i - vstart) as u32,
            };
        }

        out_fields.push(JsonKvField {
            key_tok: ktok,
            val,
            quoted,
        });
        if out_fields.len() > 128 {
            return false;
        }
        if i == len - 1 {
            break;
        }
        if lp[i] != b',' {
            return false;
        }
        i += 1;
        if sep_space {
            if i >= len - 1 || lp[i] != b' ' {
                return false;
            }
            i += 1;
        }
        if i >= len - 1 {
            return false;
        }
    }
    !out_fields.is_empty()
}

fn try_encode_jsonl_kv(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>) -> bool {
    if lines.len() < 32 {
        return false;
    }
    let mut flds = Vec::new();
    let check_n = lines.len().min(32);
    let mut ok0 = 0usize;
    let mut ok1 = 0usize;
    for r in 0..check_n {
        let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
        if parse_jsonl_kv_line(lp, lines[r].off, false, &mut flds) {
            ok0 += 1;
        }
        if parse_jsonl_kv_line(lp, lines[r].off, true, &mut flds) {
            ok1 += 1;
        }
    }
    let sep_space = ok1 > ok0;
    if ok0.max(ok1) * 100 < check_n * 70 {
        return false;
    }

    let mut kfreq: FastMap<&[u8], u32> = FastMap::default();
    let mut samp_ok = 0usize;
    let step = if lines.len() > 512 { lines.len() / 512 } else { 1 };
    let mut checked = 0usize;
    let mut r = 0;
    while r < lines.len() {
        checked += 1;
        let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
        if parse_jsonl_kv_line(lp, lines[r].off, sep_space, &mut flds) {
            samp_ok += 1;
            for f in &flds {
                *kfreq.entry(&p[f.key_tok.off as usize..f.key_tok.off as usize + f.key_tok.len as usize]).or_insert(0) += 1;
            }
        }
        r += step;
    }
    if samp_ok * 100 < checked * 75 || kfreq.is_empty() {
        return false;
    }

    let mut ranked: Vec<(u32, &[u8])> = kfreq.into_iter().map(|(k, c)| (c, k)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    if ranked.len() > 250 {
        ranked.truncate(250);
    }

    let mut kmap: FastMap<&[u8], u8> = FastMap::with_capacity_and_hasher(ranked.len(), FastBuildHasher::default());
    let mut keys: Vec<&[u8]> = Vec::with_capacity(ranked.len());
    for (i, &(_, k)) in ranked.iter().enumerate() {
        kmap.insert(k, i as u8);
        keys.push(k);
    }
    let nkeys = keys.len();
    let mut cols: Vec<Vec<Slice>> = vec![Vec::new(); nkeys];
    let mut qflags: Vec<Vec<u8>> = vec![Vec::new(); nkeys];
    let mut qmask = vec![0u8; nkeys];
    let mut key_stream = Vec::with_capacity(lines.len() * 16);
    let mut irreg: Vec<(u32, Slice)> = Vec::new();
    let mut reg_cnt = 0usize;
    let mut row_kids = Vec::new();

    for (r, line) in lines.iter().enumerate() {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        let mut ok = parse_jsonl_kv_line(lp, line.off, sep_space, &mut flds);
        row_kids.clear();
        if ok {
            for f in &flds {
                let ks = &p[f.key_tok.off as usize..f.key_tok.off as usize + f.key_tok.len as usize];
                if let Some(&kid) = kmap.get(ks) {
                    row_kids.push(kid);
                } else {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            reg_cnt += 1;
            for (j, f) in flds.iter().enumerate() {
                let kid = row_kids[j];
                key_stream.push(kid);
                cols[kid as usize].push(f.val);
                qflags[kid as usize].push(f.quoted);
                qmask[kid as usize] |= 1u8 << f.quoted;
            }
            key_stream.push(0xFF);
        } else {
            irreg.push((r as u32, *line));
        }
    }
    if reg_cnt * 100 < lines.len() * 70 {
        return false;
    }

    let mut ecols: Vec<Option<EncodedCol>> = Vec::with_capacity(nkeys);
    for col in cols.iter().take(nkeys) {
        if !col.is_empty() {
            let mut ec = encode_column_no_nl(p, col, &[]);
            ec.dict_ids = Vec::new();
            ec.nums = Vec::new();
            ec.num_ok = Vec::new();
            ecols.push(Some(ec));
        } else {
            ecols.push(None);
        }
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(4);
    put_u64(out, p.len() as u64);
    out.push(if sep_space { 1 } else { 0 });
    out.push(nkeys as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, irreg.len() as u32);
    let mut prev_ir = 0u32;
    for &(idx, sl) in &irreg {
        put_uvarint(out, (idx - prev_ir) as u64);
        prev_ir = idx;
        put_uvarint(out, sl.len as u64);
        if sl.len > 0 {
            out.extend_from_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
        }
    }
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for k in 0..nkeys {
        let qmode = if qmask[k] == 1 { 0 } else if qmask[k] == 2 { 1 } else { 2 };
        out.push(qmode);
        put_uvarint(out, keys[k].len() as u64);
        out.extend_from_slice(keys[k]);
        put_u32(out, cols[k].len() as u32);
        if qmode == 2 && !qflags[k].is_empty() {
            out.extend_from_slice(&qflags[k]);
        }
    }
    put_u32(out, key_stream.len() as u32);
    out.extend_from_slice(&key_stream);
    for ec in ecols.iter().flatten() {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_jsonl_kv<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 10 > n {
        return false;
    }
    let sep_space = p[pos] != 0;
    let nkeys = p[pos + 1] as usize;
    pos += 2;
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let nirreg = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nkeys == 0 || nkeys > 250 || nirreg > nlines {
        return false;
    }

    let mut is_irreg = vec![false; nlines];
    let mut irreg_sl = vec![Slice::default(); nlines];
    let mut ir = 0usize;
    for _ in 0..nirreg {
        let dr = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        ir = match ir.checked_add(dr) { Some(v) => v, None => return false };
        if ir >= nlines || pos + sl > n {
            return false;
        }
        is_irreg[ir] = true;
        irreg_sl[ir] = Slice { off: pos as u32, len: sl as u32 };
        pos += sl;
    }
    if pos + 4 > n {
        return false;
    }
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let mut qmode = vec![0u8; nkeys];
    let mut keys: Vec<&[u8]> = vec![&[]; nkeys];
    let mut counts = vec![0usize; nkeys];
    let mut qptr: Vec<&[u8]> = vec![&[]; nkeys];
    for k in 0..nkeys {
        if pos >= n {
            return false;
        }
        qmode[k] = p[pos];
        pos += 1;
        let kl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        if pos + kl + 4 > n {
            return false;
        }
        keys[k] = &p[pos..pos + kl];
        pos += kl;
        counts[k] = get_u32(&p[pos..pos + 4]) as usize;
        pos += 4;
        if qmode[k] == 2 {
            if pos + counts[k] > n {
                return false;
            }
            qptr[k] = &p[pos..pos + counts[k]];
            pos += counts[k];
        }
    }
    if pos + 4 > n {
        return false;
    }
    let ks_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + ks_len > n {
        return false;
    }
    let ks = &p[pos..pos + ks_len];
    pos += ks_len;

    let mut dcols = Vec::with_capacity(nkeys);
    for &cnt in counts.iter().take(nkeys) {
        if cnt > 0 {
            let dc = match decode_column(p, &mut pos, cnt, &[]) {
                Some(v) => v,
                None => return false,
            };
            dcols.push(dc);
        } else {
            dcols.push(DecodedCol::default());
        }
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut cursor = vec![0usize; nkeys];
    let mut kpos = 0usize;
    for l in 0..nlines {
        if is_irreg[l] {
            let sl = irreg_sl[l];
            if sl.len > 0 {
                out.push_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
        } else {
            out.push_byte(b'{');
            written += 1;
            let mut first = true;
            while kpos < ks_len && ks[kpos] != 0xFF {
                let kid = ks[kpos] as usize;
                kpos += 1;
                if kid >= nkeys || cursor[kid] >= counts[kid] {
                    return false;
                }
                if !first {
                    out.push_byte(b',');
                    written += 1;
                    if sep_space {
                        out.push_byte(b' ');
                        written += 1;
                    }
                }
                first = false;
                out.push_slice(keys[kid]);
                written += keys[kid].len();
                let idx = cursor[kid];
                cursor[kid] += 1;
                let is_q = qmode[kid] == 1 || (qmode[kid] == 2 && qptr[kid][idx] != 0);
                if is_q {
                    out.push_byte(b'"');
                    written += 1;
                }
                let sl = dcols[kid].cells[idx];
                if sl.len > 0 {
                    out.push_slice(&dcols[kid].arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    written += sl.len as usize;
                }
                if is_q {
                    out.push_byte(b'"');
                    written += 1;
                }
            }
            if kpos >= ks_len || ks[kpos] != 0xFF {
                return false;
            }
            kpos += 1;
            out.push_byte(b'}');
            written += 1;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

fn split_log_prefix(lp: &[u8], off: u32, k: usize, fields_out: &mut [Slice; 8]) -> bool {
    let len = lp.len();
    if len == 0 || lp[0] == b' ' || lp[0] == b'\t' {
        return false;
    }
    let mut i = 0;
    for field in fields_out.iter_mut().take(k) {
        let start = i;
        while i < len && lp[i] != b' ' && lp[i] != b'\t' {
            i += 1;
        }
        if i == start || i >= len {
            return false;
        }
        while i < len && (lp[i] == b' ' || lp[i] == b'\t') {
            i += 1;
        }
        if i >= len {
            return false;
        }
        *field = Slice {
            off: off + start as u32,
            len: (i - start) as u32,
        };
    }
    fields_out[k] = Slice {
        off: off + i as u32,
        len: (len - i) as u32,
    };
    true
}

fn try_encode_log_prefix(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>, lz_mode: bool) -> bool {
    let min_bytes = if lz_mode { 16384 } else { 131072 };
    let min_lines = if lz_mode { 64 } else { 1024 };
    if p.len() < min_bytes || lines.len() < min_lines {
        return false;
    }
    let s0 = if lines[0].len >= 3 && p[lines[0].off as usize..lines[0].off as usize + 3] == [0xEF, 0xBB, 0xBF] {
        1
    } else {
        0
    };
    let samp_end = lines.len().min(s0 + 256);
    if samp_end <= s0 + 32 {
        return false;
    }

    let mut best_k = 0usize;
    let mut has_typed_col = false;
    let mut tmp = [Slice::default(); 8];
    for k in 1..=6 {
        let mut col_s = Vec::with_capacity(256);
        let mut matched = 0usize;
        for r in s0..samp_end {
            let lp = &p[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
            if split_log_prefix(lp, lines[r].off, k, &mut tmp) {
                matched += 1;
                col_s.push(tmp[k - 1]);
            }
        }
        if matched * 100 < (samp_end - s0) * 85 {
            break;
        }
        let ec = encode_column_no_nl(p, &col_s, &[]);
        let good = if matches!(
            ec.kind,
            ColKind::IsoTimeDelta | ColKind::TimeDelta | ColKind::NumDelta | ColKind::PrefDelta
        ) {
            has_typed_col = true;
            true
        } else {
            ec.kind == ColKind::Dict8 && ec.payload.len() >= 2 && ec.payload[1] <= 48
        };
        if !good {
            break;
        }
        best_k = k;
    }
    if best_k < 1 || (!has_typed_col && best_k < 2) {
        return false;
    }

    let ncols = best_k + 1;
    let mut cols: Vec<Vec<Slice>> = (0..ncols).map(|_| Vec::with_capacity(lines.len())).collect();
    let mut irreg: Vec<(u32, Slice)> = Vec::new();
    let mut reg_cnt = 0usize;
    let mut prefix_bytes = 0u64;
    for (r, line) in lines.iter().enumerate() {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if split_log_prefix(lp, line.off, best_k, &mut tmp) {
            reg_cnt += 1;
            for t in tmp.iter().take(best_k) {
                prefix_bytes += t.len as u64;
            }
            for (col, &t) in cols.iter_mut().zip(tmp.iter()) {
                col.push(t);
            }
        } else {
            irreg.push((r as u32, *line));
        }
    }
    if reg_cnt * 100 < lines.len() * 85 || (!has_typed_col && prefix_bytes * 100 < p.len() as u64 * 15) {
        return false;
    }

    let mut ecols: Vec<EncodedCol> = Vec::with_capacity(ncols);
    for col in cols.iter_mut() {
        let ec = encode_column_no_nl(p, col, &ecols);
        *col = Vec::new();
        ecols.push(ec);
    }
    if !ecols[..best_k].iter().any(|e| e.kind != ColKind::Raw) {
        return false;
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(5);
    put_u64(out, p.len() as u64);
    out.push(ncols as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, irreg.len() as u32);
    let mut prev_ir = 0u32;
    for &(idx, sl) in &irreg {
        put_uvarint(out, (idx - prev_ir) as u64);
        prev_ir = idx;
        put_uvarint(out, sl.len as u64);
        if sl.len > 0 {
            out.extend_from_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
        }
    }
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for ec in &ecols {
        out.extend_from_slice(&ec.payload);
    }
    true
}

fn decode_log_prefix<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 9 > n {
        return false;
    }
    let ncols = p[pos] as usize;
    pos += 1;
    if !(2..=8).contains(&ncols) {
        return false;
    }
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let nirreg = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nirreg > nlines {
        return false;
    }

    let mut is_irreg = vec![false; nlines];
    let mut irreg_sl = vec![Slice::default(); nlines];
    let mut ir = 0usize;
    for _ in 0..nirreg {
        let dr = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        ir = match ir.checked_add(dr) { Some(v) => v, None => return false };
        if ir >= nlines || pos + sl > n {
            return false;
        }
        is_irreg[ir] = true;
        irreg_sl[ir] = Slice { off: pos as u32, len: sl as u32 };
        pos += sl;
    }
    if pos + 4 > n {
        return false;
    }
    let tail_len = get_u32(&p[pos..pos + 4]) as usize;
    pos += 4;
    if pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let nrows = nlines - nirreg;
    let mut dcols = Vec::with_capacity(ncols);
    for _ in 0..ncols {
        let dc = match decode_column(p, &mut pos, nrows, &dcols) {
            Some(v) => v,
            None => return false,
        };
        dcols.push(dc);
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut rr = 0usize;
    for l in 0..nlines {
        if is_irreg[l] {
            let sl = irreg_sl[l];
            if sl.len > 0 {
                out.push_slice(&p[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
        } else {
            for dcol in dcols.iter().take(ncols) {
                let sl = dcol.cells[rr];
                if sl.len > 0 {
                    out.push_slice(&dcol.arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                    written += sl.len as usize;
                }
            }
            rr += 1;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

fn parse_kv_line(lp: &[u8], off: u32) -> Option<(&[u8], &[u8], Slice)> {
    let len = lp.len();
    if !(4..=4096).contains(&len) {
        return None;
    }
    let mut eff_len = len;
    if eff_len > 0 && lp[eff_len - 1] == b'\r' {
        eff_len -= 1;
    }
    if eff_len < 4 {
        return None;
    }
    let mut ind = 0usize;
    while ind < eff_len && ind < 12 && (lp[ind] == b' ' || lp[ind] == b'\t') {
        ind += 1;
    }
    if ind >= eff_len {
        return None;
    }

    if lp[ind] == b'"' {
        let mut j = ind + 1;
        while j < eff_len && j - ind <= 40 && lp[j] != b'"' && lp[j] != b'\\' {
            j += 1;
        }
        if j >= eff_len || lp[j] != b'"' || j == ind + 1 {
            return None;
        }
        j += 1;
        if j >= eff_len || lp[j] != b':' {
            return None;
        }
        j += 1;
        if j < eff_len && lp[j] == b' ' {
            j += 1;
        }
        if j >= eff_len {
            return None;
        }
        let mut vstart = j;
        let mut vend = eff_len;
        if lp[vstart] == b'"' {
            let mut endq = eff_len;
            if endq > vstart + 1 && lp[endq - 1] == b',' {
                endq -= 1;
            }
            if endq <= vstart + 1 || lp[endq - 1] != b'"' {
                return None;
            }
            vstart += 1;
            vend = endq - 1;
            return Some((
                &lp[..vstart],
                &lp[vend..len],
                Slice {
                    off: off + vstart as u32,
                    len: (vend - vstart) as u32,
                },
            ));
        }
        if lp[vstart] == b'{' || lp[vstart] == b'[' {
            return None;
        }
        if vend > vstart && lp[vend - 1] == b',' {
            vend -= 1;
        }
        return Some((
            &lp[..vstart],
            &lp[vend..len],
            Slice {
                off: off + vstart as u32,
                len: (vend - vstart) as u32,
            },
        ));
    }

    if ind == 0 {
        let mut j = 0usize;
        while j < eff_len && j < 36 {
            let c = lp[j];
            if c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.') {
                j += 1;
            } else {
                break;
            }
        }
        if j >= 2 && j + 2 <= eff_len && lp[j] == b':' && lp[j + 1] == b' ' {
            let vstart = j + 2;
            return Some((
                &lp[..vstart],
                &lp[eff_len..len],
                Slice {
                    off: off + vstart as u32,
                    len: (eff_len - vstart) as u32,
                },
            ));
        }
    }
    None
}

/// (prefix, suffix) key of a key/value line.
type KvKey<'a> = (&'a [u8], &'a [u8]);

fn try_encode_kv_lines(p: &[u8], lines: &[Slice], tail: Slice, out: &mut Vec<u8>) -> bool {
    if lines.len() < 64 {
        return false;
    }
    let mut kcnt: FastMap<KvKey<'_>, (u32, u64)> = FastMap::default();
    for line in lines {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if let Some((pref, suff, _)) = parse_kv_line(lp, line.off) {
            let e = kcnt.entry((pref, suff)).or_insert((0, 0));
            e.0 += 1;
            e.1 += line.len as u64 + 1;
        }
    }
    let mut ranked: Vec<(u64, KvKey<'_>)> = kcnt
        .into_iter()
        .filter(|&(_, (cnt, _))| cnt >= 16)
        .map(|(k, (_, bytes))| (bytes, k))
        .collect();
    if ranked.is_empty() {
        return false;
    }
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    if ranked.len() > 250 {
        ranked.truncate(250);
    }

    let mut cov = 0u64;
    let mut kmap: FastMap<(&[u8], &[u8]), u8> = FastMap::with_capacity_and_hasher(ranked.len(), FastBuildHasher::default());
    let mut prefs: Vec<&[u8]> = Vec::with_capacity(ranked.len());
    let mut suffs: Vec<&[u8]> = Vec::with_capacity(ranked.len());
    for (i, &(bytes, (pr, su))) in ranked.iter().enumerate() {
        cov += bytes;
        kmap.insert((pr, su), i as u8);
        prefs.push(pr);
        suffs.push(su);
    }
    if cov * 100 < p.len() as u64 * 65 {
        return false;
    }

    let nkeys = prefs.len();
    let mut cols: Vec<Vec<Slice>> = vec![Vec::new(); nkeys];
    let mut skel = Vec::with_capacity(lines.len() * 2 + 256);
    let mut matched = 0usize;
    for line in lines {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if let Some((pr, su, val)) = parse_kv_line(lp, line.off)
            && let Some(&kid) = kmap.get(&(pr, su)) {
                skel.push(kid);
                cols[kid as usize].push(val);
                matched += 1;
                continue;
            }
        skel.push(0xFF);
        put_uvarint(&mut skel, line.len as u64);
        if line.len > 0 {
            skel.extend_from_slice(lp);
        }
    }
    if matched < 64 {
        return false;
    }

    let mut ecols: Vec<Option<EncodedCol>> = Vec::with_capacity(nkeys);
    for col in cols.iter().take(nkeys) {
        if !col.is_empty() {
            let mut ec = encode_column_no_nl(p, col, &[]);
            ec.dict_ids = Vec::new();
            ec.nums = Vec::new();
            ec.num_ok = Vec::new();
            ecols.push(Some(ec));
        } else {
            ecols.push(None);
        }
    }

    out.clear();
    out.reserve(p.len() / 2 + 256);
    out.push(b'S');
    out.push(b'T');
    out.push(6);
    put_u64(out, p.len() as u64);
    out.push(nkeys as u8);
    put_u32(out, lines.len() as u32);
    put_u32(out, tail.len);
    if tail.len > 0 {
        out.extend_from_slice(&p[tail.off as usize..tail.off as usize + tail.len as usize]);
    }
    for k in 0..nkeys {
        put_uvarint(out, prefs[k].len() as u64);
        out.extend_from_slice(prefs[k]);
        put_uvarint(out, suffs[k].len() as u64);
        out.extend_from_slice(suffs[k]);
        put_u32(out, cols[k].len() as u32);
    }
    put_u32(out, skel.len() as u32);
    out.extend_from_slice(&skel);
    for ec in ecols.iter().flatten() {
        out.extend_from_slice(&ec.payload);
    }
    if out.len() * 100 > p.len() * 60 {
        out.clear();
        return false;
    }
    true
}

fn decode_kv_lines<O: Sink>(p: &[u8], mut pos: usize, orig_size: u64, out: &mut O) -> bool {
    let n = p.len();
    if pos + 9 > n {
        return false;
    }
    let nkeys = p[pos] as usize;
    pos += 1;
    let nlines = get_u32(&p[pos..pos + 4]) as usize;
    let tail_len = get_u32(&p[pos + 4..pos + 8]) as usize;
    pos += 8;
    if nkeys == 0 || nkeys > 250 || pos + tail_len > n {
        return false;
    }
    let tail_slice = &p[pos..pos + tail_len];
    pos += tail_len;

    let mut prefs: Vec<&[u8]> = vec![&[]; nkeys];
    let mut suffs: Vec<&[u8]> = vec![&[]; nkeys];
    let mut counts = vec![0usize; nkeys];
    for k in 0..nkeys {
        let pl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        if pos + pl > n {
            return false;
        }
        prefs[k] = &p[pos..pos + pl];
        pos += pl;
        let sl = match get_uvarint(p, &mut pos) { Some(v) => v as usize, None => return false };
        if pos + sl + 4 > n {
            return false;
        }
        suffs[k] = &p[pos..pos + sl];
        pos += sl;
        counts[k] = get_u32(&p[pos..pos + 4]) as usize;
        pos += 4;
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

    let mut dcols = Vec::with_capacity(nkeys);
    for &cnt in counts.iter().take(nkeys) {
        if cnt > 0 {
            let dc = match decode_column(p, &mut pos, cnt, &[]) {
                Some(v) => v,
                None => return false,
            };
            dcols.push(dc);
        } else {
            dcols.push(DecodedCol::default());
        }
    }

    out.reserve_hint(orig_size as usize);
    let mut written = 0usize;
    let mut cursor = vec![0usize; nkeys];
    let mut sp = 0usize;
    for _ in 0..nlines {
        if sp >= skel_len {
            return false;
        }
        let code = skel[sp];
        sp += 1;
        if code == 0xFF {
            let rl = match get_uvarint(skel, &mut sp) { Some(v) => v as usize, None => return false };
            if sp + rl > skel_len {
                return false;
            }
            if rl > 0 {
                out.push_slice(&skel[sp..sp + rl]);
                written += rl;
            }
            sp += rl;
        } else if (code as usize) < nkeys {
            let c = code as usize;
            let idx = cursor[c];
            cursor[c] += 1;
            if idx >= counts[c] {
                return false;
            }
            out.push_slice(prefs[c]);
            written += prefs[c].len();
            let sl = dcols[c].cells[idx];
            if sl.len > 0 {
                out.push_slice(&dcols[c].arena[sl.off as usize..sl.off as usize + sl.len as usize]);
                written += sl.len as usize;
            }
            out.push_slice(suffs[c]);
            written += suffs[c].len();
        } else {
            return false;
        }
        out.push_byte(b'\n');
        written += 1;
    }
    if !tail_slice.is_empty() {
        out.push_slice(tail_slice);
        written += tail_slice.len();
    }
    written == orig_size as usize
}

fn sample_kv_coverage(p: &[u8], lines: &[Slice]) -> u64 {
    let mut cov = 0u64;
    for line in lines {
        let lp = &p[line.off as usize..line.off as usize + line.len as usize];
        if parse_kv_line(lp, line.off).is_some() {
            cov += line.len as u64 + 1;
        }
    }
    cov
}

/// Fast 256 KB sample pre-filter to reject non-structural text (e.g. enwik8/enwik9 prose/XML)
/// without allocating a full-file `Vec<Slice>` via `split_lines(p)`.
fn quick_sample_might_match_parts(
    head: &[u8],
    mid_probe: Option<&[u8]>,
    total_len: u64,
    lz_mode: bool,
) -> bool {
    const SAMPLE_BYTES: usize = 262_144;
    if head.len() < SAMPLE_BYTES {
        return true;
    }
    let samp_slice = &head[..SAMPLE_BYTES];
    let (lines, _) = split_lines(samp_slice);
    // If lines are unusually long (>1 KB avg), skip early-reject and use exact full scan.
    if lines.len() < 257 {
        return true;
    }

    // 1. JSONL (samples lines 0..128)
    {
        let samp = 128usize;
        let mut skel_cnt: FastMap<Vec<u8>, u32> = FastMap::default();
        let mut skel = Vec::new();
        let mut vals = Vec::new();
        let mut json_ok = 0usize;
        let mut best_cnt = 0u32;
        for r in 0..samp {
            let lp = &samp_slice[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
            if parse_jsonl_line(lp, lines[r].off, &mut skel, &mut vals) {
                json_ok += 1;
                let c = skel_cnt.entry(skel.clone()).or_insert(0);
                *c += 1;
                if *c > best_cnt {
                    best_cnt = *c;
                }
            }
        }
        if json_ok * 100 >= samp * 85 && (best_cnt as usize) * 100 >= samp * 60 {
            return true;
        }
    }

    // 2. JSONL-KV (samples lines 0..32)
    {
        let mut flds = Vec::new();
        let check_n = 32usize;
        let mut ok0 = 0usize;
        let mut ok1 = 0usize;
        for r in 0..check_n {
            let lp = &samp_slice[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
            if parse_jsonl_kv_line(lp, lines[r].off, false, &mut flds) {
                ok0 += 1;
            }
            if parse_jsonl_kv_line(lp, lines[r].off, true, &mut flds) {
                ok1 += 1;
            }
        }
        if ok0.max(ok1) * 100 >= check_n * 70 {
            return true;
        }
    }

    // 3. CSV (samples lines 0..256)
    {
        let delims = *b",\t;|";
        let samp = 256usize;
        let mut best_match = 0usize;
        for d in delims {
            let mut cnts = [0usize; 65];
            for r in 0..samp {
                if lines[r].len > 0 && samp_slice[lines[r].off as usize] == b'{' {
                    continue;
                }
                let lp = &samp_slice[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
                let mut nc = 1usize;
                let mut off = 0usize;
                while let Some(rel) = find_byte(&lp[off..], d) {
                    nc += 1;
                    off += rel + 1;
                }
                if (3..=64).contains(&nc) {
                    cnts[nc] += 1;
                }
            }
            for &cn in cnts.iter().take(65).skip(3) {
                if cn > best_match {
                    best_match = cn;
                }
            }
        }
        if best_match * 100 >= samp * 85 {
            return true;
        }
    }

    // 4. Space-delimited logs (samples lines 0..256)
    {
        let min_bytes = if lz_mode { 16384u64 } else { 131072u64 };
        if total_len >= min_bytes {
            let samp = 256usize;
            let mut cnts = [0usize; 33];
            let mut toks = Vec::new();
            for r in 0..samp {
                let lp = &samp_slice[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
                if split_log_line(lp, lines[r].off, &mut toks) {
                    cnts[toks.len()] += 1;
                }
            }
            if cnts[4..=32].iter().copied().max().unwrap_or(0) * 100 >= samp * 85 {
                return true;
            }
        }
    }

    // 5. Log prefix (samples lines s0..s0+256)
    {
        let min_bytes = if lz_mode { 16384u64 } else { 131072u64 };
        if total_len >= min_bytes {
            let s0 = if lines[0].len >= 3
                && samp_slice[lines[0].off as usize..lines[0].off as usize + 3] == [0xEF, 0xBB, 0xBF]
            {
                1
            } else {
                0
            };
            let samp_end = lines.len().min(s0 + 256);
            let mut tmp = [Slice::default(); 8];
            let mut col_s = Vec::with_capacity(256);
            let mut matched = 0usize;
            for r in s0..samp_end {
                let lp = &samp_slice[lines[r].off as usize..lines[r].off as usize + lines[r].len as usize];
                if split_log_prefix(lp, lines[r].off, 1, &mut tmp) {
                    matched += 1;
                    col_s.push(tmp[0]);
                }
            }
            if matched * 100 >= (samp_end - s0) * 85 {
                let ec = encode_column_no_nl(samp_slice, &col_s, &[]);
                let good = matches!(
                    ec.kind,
                    ColKind::IsoTimeDelta | ColKind::TimeDelta | ColKind::NumDelta | ColKind::PrefDelta
                ) || (ec.kind == ColKind::Dict8 && ec.payload.len() >= 2 && ec.payload[1] <= 48);
                if good {
                    return true;
                }
            }
        }
    }

    // 6. KV lines (requires >= 65% full-file coverage; check >= 25% on head 256 KB or mid 128 KB)
    if sample_kv_coverage(samp_slice, &lines) * 100 >= (SAMPLE_BYTES as u64) * 25 {
        return true;
    }
    if total_len >= 1_048_576 {
        let Some(mid_raw) = mid_probe else {
            return true;
        };
        if mid_raw.len() < 4096 {
            return true;
        }
        if let Some(nl) = find_byte(&mid_raw[..4096], b'\n') {
            let s = nl + 1;
            let e = (s + 131_072).min(mid_raw.len());
            if e > s + 4096 {
                let mid = &mid_raw[s..e];
                let (mlines, _) = split_lines(mid);
                if sample_kv_coverage(mid, &mlines) * 100 >= (mid.len() as u64) * 25 {
                    return true;
                }
            }
        }
    }

    false
}

fn quick_sample_might_match(p: &[u8], lz_mode: bool) -> bool {
    let mid_probe = if p.len() >= 1_048_576 {
        let mid_start = p.len() / 2;
        let mid_end = (mid_start + 4096 + 131_072).min(p.len());
        Some(&p[mid_start..mid_end])
    } else {
        None
    };
    quick_sample_might_match_parts(p, mid_probe, p.len() as u64, lz_mode)
}

pub(crate) fn prefix_might_match(prefix: &[u8], mid: &[u8], total_len: u64, lz_mode: bool) -> bool {
    if total_len < 4096 {
        return false;
    }
    let need_hdr = (total_len.min(16384)) as usize;
    if prefix.len() < need_hdr {
        return true;
    }
    let mut ascii = 0usize;
    let mut nl = 0usize;
    let mut nul = 0usize;
    for &c in &prefix[..need_hdr] {
        if c == 0 {
            nul += 1;
        }
        if (32..127).contains(&c) || matches!(c, b'\n' | b'\r' | b'\t') || c >= 0x80 {
            ascii += 1;
        }
        if c == b'\n' {
            nl += 1;
        }
    }
    if nul > 0 || ascii * 100 < need_hdr * 95 || nl < 16 {
        return false;
    }
    if total_len <= 262_144 {
        return true;
    }
    let mid_probe = if mid.is_empty() { None } else { Some(mid) };
    quick_sample_might_match_parts(prefix, mid_probe, total_len, lz_mode)
}

pub fn encode(p: &[u8], out: &mut Vec<u8>, lz_mode: bool) -> bool {
    let n = p.len();
    if n < 4096 {
        return false;
    }
    let lim = n.min(16384);
    let mut ascii = 0usize;
    let mut nl = 0usize;
    let mut nul = 0usize;
    for &c in &p[..lim] {
        if c == 0 {
            nul += 1;
        }
        if (32..127).contains(&c) || matches!(c, b'\n' | b'\r' | b'\t') || c >= 0x80 {
            ascii += 1;
        }
        if c == b'\n' {
            nl += 1;
        }
    }
    if nul > 0 || ascii * 100 < lim * 95 || nl < 16 {
        return false;
    }
    if n > 262_144 && !quick_sample_might_match(p, lz_mode) {
        return false;
    }

    let (lines, tail) = split_lines(p);
    if lines.len() < 32 {
        return false;
    }

    let mut cand = Vec::new();
    let ok = try_encode_jsonl(p, &lines, tail, &mut cand)
        || try_encode_jsonl_kv(p, &lines, tail, &mut cand)
        || try_encode_csv(p, &lines, tail, &mut cand)
        || try_encode_logs(p, &lines, tail, &mut cand, lz_mode)
        || try_encode_log_prefix(p, &lines, tail, &mut cand, lz_mode)
        || try_encode_kv_lines(p, &lines, tail, &mut cand);
    if !ok {
        return false;
    }

    let samp = n.min(262144);
    let raw_est = est_bytes_h0(&p[..samp]) * (n as f64 / samp as f64);
    let new_est = est_bytes_h0(&cand);
    if new_est >= raw_est * 0.88 && cand.len() >= n * 85 / 100 {
        return false;
    }

    *out = cand;
    true
}

pub fn decode_into<O: Sink>(p: &[u8], out: &mut O) -> bool {
    if p.len() < 11 || p[0] != b'S' || p[1] != b'T' {
        return false;
    }
    let mode = p[2];
    let orig_size = get_u64(&p[3..11]);
    match mode {
        1 => decode_csv(p, 11, orig_size, out),
        2 => decode_jsonl(p, 11, orig_size, out),
        3 => decode_logs(p, 11, orig_size, out),
        4 => decode_jsonl_kv(p, 11, orig_size, out),
        5 => decode_log_prefix(p, 11, orig_size, out),
        6 => decode_kv_lines(p, 11, orig_size, out),
        _ => false,
    }
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    decode_into(p, out)
}

pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let mut m = MatchSink::new(want);
    decode_into(p, &mut m) && m.matched()
}
