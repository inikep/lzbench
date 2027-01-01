//! Universal Auto-Detected Reversible Bijective Pre-Transforms v2 (`biject_v2.h`).

#[cfg(target_arch = "x86_64")]
use std::hint::select_unpredictable;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    None = 0,
    Shuf = 1,
    ShufDelta = 2,
    XorDelta = 3,
    RecDelta = 4,
    Pred2d16 = 5,
    ShufXor = 6,
    Pred2d8 = 7,
    BcjX86 = 8,
    BcjArm64 = 9,
    RecDelSh = 10,
    Pred2d16Nlms = 11,
    RecBands = 12,
    Pred2d16Calic = 13,
}

impl Mode {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::None),
            1 => Some(Self::Shuf),
            2 => Some(Self::ShufDelta),
            3 => Some(Self::XorDelta),
            4 => Some(Self::RecDelta),
            5 => Some(Self::Pred2d16),
            6 => Some(Self::ShufXor),
            7 => Some(Self::Pred2d8),
            8 => Some(Self::BcjX86),
            9 => Some(Self::BcjArm64),
            10 => Some(Self::RecDelSh),
            11 => Some(Self::Pred2d16Nlms),
            12 => Some(Self::RecBands),
            13 => Some(Self::Pred2d16Calic),
            _ => None,
        }
    }

    /// True for record, image, and signal transforms (everything except identity and BCJ filters).
    #[cfg(feature = "encode")]
    pub fn is_record_or_image(self) -> bool {
        match self {
            Self::None | Self::BcjX86 | Self::BcjArm64 => false,
            Self::Shuf
            | Self::ShufDelta
            | Self::XorDelta
            | Self::RecDelta
            | Self::Pred2d16
            | Self::ShufXor
            | Self::Pred2d8
            | Self::RecDelSh
            | Self::Pred2d16Nlms
            | Self::RecBands
            | Self::Pred2d16Calic => true,
        }
    }
}

/// Parses the [`Mode`] byte of a framed `BJ` stream header, if valid.
#[cfg(feature = "encode")]
pub fn stream_mode(p: &[u8]) -> Option<Mode> {
    if p.len() < 3 || p[0] != b'B' || p[1] != b'J' {
        return None;
    }
    Mode::from_u8(p[2])
}

const PRED_AVG: u8 = 0;
const PRED_W4: u8 = 1;
const PRED_W6: u8 = 2;
const PRED_MED: u8 = 3;

#[derive(Clone, Copy, Debug, Default)]
pub struct Span {
    pub col: u8,
    pub width: u8,
    pub be: bool,
    pub zz: bool,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub mode: Mode,
    pub stride: u8,
    pub nspans: u8,
    pub spans: [Span; 16],
    pub width2d: u16,
    pub flags2d: u8,
    pub nbands: u8,
    pub col_band: [u8; 128],
}

impl Default for Spec {
    fn default() -> Self {
        Self {
            mode: Mode::None,
            stride: 1,
            nspans: 0,
            spans: [Span::default(); 16],
            width2d: 0,
            flags2d: 0,
            nbands: 0,
            col_band: [0u8; 128],
        }
    }
}

impl Spec {
    pub fn is_identity(&self) -> bool {
        self.mode == Mode::None
    }

    pub fn serialize(&self, out: &mut Vec<u8>) {
        out.push(self.mode as u8);
        match self.mode {
            Mode::None | Mode::BcjX86 | Mode::BcjArm64 => {}
            Mode::Shuf | Mode::ShufDelta | Mode::XorDelta | Mode::ShufXor => {
                out.push(self.stride);
            }
            Mode::RecDelta | Mode::RecDelSh | Mode::RecBands => {
                out.push(self.stride);
                out.push(self.nspans);
                for span in &self.spans[..self.nspans as usize] {
                    out.push(span.col);
                    let mut wf = span.width & 0x3f;
                    if span.zz {
                        wf |= 0x40;
                    }
                    if span.be {
                        wf |= 0x80;
                    }
                    out.push(wf);
                }
                if self.mode == Mode::RecBands {
                    out.push(self.nbands);
                    let mb = (self.stride as usize).div_ceil(4);
                    for i in 0..mb {
                        let mut byte = 0u8;
                        for j in 0..4 {
                            if i * 4 + j < self.stride as usize {
                                byte |= (self.col_band[i * 4 + j] & 3) << (2 * j);
                            }
                        }
                        out.push(byte);
                    }
                }
            }
            Mode::Pred2d16 | Mode::Pred2d8 | Mode::Pred2d16Nlms | Mode::Pred2d16Calic => {
                out.push((self.width2d & 0xff) as u8);
                out.push((self.width2d >> 8) as u8);
                out.push(self.flags2d);
            }
        }
    }

    pub fn deserialize(p: &[u8]) -> Option<(Self, usize)> {
        if p.is_empty() {
            return None;
        }
        let mut sp = Self { mode: Mode::from_u8(p[0])?, ..Self::default() };
        let mut consumed = 1usize;
        match sp.mode {
            Mode::None | Mode::BcjX86 | Mode::BcjArm64 => Some((sp, consumed)),
            Mode::Shuf | Mode::ShufXor => {
                if p.len() < 2 {
                    return None;
                }
                sp.stride = p[1];
                consumed = 2;
                if (2..=128).contains(&sp.stride) { Some((sp, consumed)) } else { None }
            }
            Mode::ShufDelta | Mode::XorDelta => {
                if p.len() < 2 {
                    return None;
                }
                sp.stride = p[1];
                consumed = 2;
                if (1..=128).contains(&sp.stride) { Some((sp, consumed)) } else { None }
            }
            Mode::RecDelta | Mode::RecDelSh | Mode::RecBands => {
                if p.len() < 3 {
                    return None;
                }
                sp.stride = p[1];
                sp.nspans = p[2];
                if !(2..=128).contains(&sp.stride) || !(1..=16).contains(&sp.nspans) {
                    return None;
                }
                let need = 3 + 2 * sp.nspans as usize;
                if p.len() < need {
                    return None;
                }
                let mut used_lo = 0u64;
                let mut used_hi = 0u64;
                for i in 0..sp.nspans as usize {
                    let col = p[3 + 2 * i];
                    let wf = p[4 + 2 * i];
                    let w = wf & 0x3f;
                    if !matches!(w, 1 | 2 | 4 | 8) || (col as u32 + w as u32) > sp.stride as u32 {
                        return None;
                    }
                    for j in 0..w {
                        let c = col + j;
                        if c < 64 {
                            if (used_lo & (1u64 << c)) != 0 {
                                return None;
                            }
                            used_lo |= 1u64 << c;
                        } else {
                            if (used_hi & (1u64 << (c - 64))) != 0 {
                                return None;
                            }
                            used_hi |= 1u64 << (c - 64);
                        }
                    }
                    sp.spans[i] = Span {
                        col,
                        width: w,
                        zz: (wf & 0x40) != 0,
                        be: (wf & 0x80) != 0,
                    };
                }
                consumed = need;
                if sp.mode == Mode::RecBands {
                    let mb = (sp.stride as usize).div_ceil(4);
                    if p.len() < consumed + 1 + mb {
                        return None;
                    }
                    sp.nbands = p[consumed];
                    consumed += 1;
                    if !(2..=4).contains(&sp.nbands) {
                        return None;
                    }
                    for c in 0..sp.stride as usize {
                        sp.col_band[c] = (p[consumed + (c >> 2)] >> ((c & 3) * 2)) & 3;
                        if sp.col_band[c] >= sp.nbands {
                            return None;
                        }
                    }
                    consumed += mb;
                }
                Some((sp, consumed))
            }
            Mode::Pred2d16 => {
                if p.len() < 4 {
                    return None;
                }
                sp.width2d = u16::from_le_bytes([p[1], p[2]]);
                sp.flags2d = p[3];
                if (16..=4096).contains(&sp.width2d) && (sp.flags2d >> 5) == 0 {
                    Some((sp, 4))
                } else {
                    None
                }
            }
            Mode::Pred2d8 => {
                if p.len() < 4 {
                    return None;
                }
                sp.width2d = u16::from_le_bytes([p[1], p[2]]);
                sp.flags2d = p[3];
                if (16..=4096).contains(&sp.width2d) && (sp.flags2d & 3) <= 2 && (sp.flags2d >> 5) == 0 {
                    Some((sp, 4))
                } else {
                    None
                }
            }
            Mode::Pred2d16Nlms => {
                if p.len() < 4 {
                    return None;
                }
                sp.width2d = u16::from_le_bytes([p[1], p[2]]);
                sp.flags2d = p[3];
                if (16..=4096).contains(&sp.width2d) && ((sp.flags2d >> 1) & 3) <= 2 && (sp.flags2d >> 4) == 0 {
                    Some((sp, 4))
                } else {
                    None
                }
            }
            Mode::Pred2d16Calic => {
                if p.len() < 4 {
                    return None;
                }
                sp.width2d = u16::from_le_bytes([p[1], p[2]]);
                sp.flags2d = p[3];
                if (16..=4096).contains(&sp.width2d) && (sp.flags2d >> 1) == 0 {
                    Some((sp, 4))
                } else {
                    None
                }
            }
        }
    }
}

#[inline(always)]
fn read_uint(p: &[u8], w: usize, be: bool) -> u64 {
    match w {
        1 => p[0] as u64,
        2 => {
            let b = [p[0], p[1]];
            (if be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) }) as u64
        }
        4 => {
            let b = [p[0], p[1], p[2], p[3]];
            (if be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }) as u64
        }
        8 => {
            let b = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]];
            if be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) }
        }
        _ => {
            let mut v = 0u64;
            if be {
                for &b in &p[..w] {
                    v = (v << 8) | b as u64;
                }
            } else {
                for (j, &b) in p[..w].iter().enumerate() {
                    v |= (b as u64) << (8 * j);
                }
            }
            v
        }
    }
}

#[inline(always)]
fn write_uint(p: &mut [u8], mut v: u64, w: usize, be: bool) {
    match w {
        1 => p[0] = v as u8,
        2 => {
            let b = if be { (v as u16).to_be_bytes() } else { (v as u16).to_le_bytes() };
            p[..2].copy_from_slice(&b);
        }
        4 => {
            let b = if be { (v as u32).to_be_bytes() } else { (v as u32).to_le_bytes() };
            p[..4].copy_from_slice(&b);
        }
        8 => {
            let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
            p[..8].copy_from_slice(&b);
        }
        _ => {
            if be {
                for j in (0..w).rev() {
                    p[j] = (v & 0xff) as u8;
                    v >>= 8;
                }
            } else {
                for b in p[..w].iter_mut() {
                    *b = (v & 0xff) as u8;
                    v >>= 8;
                }
            }
        }
    }
}

#[inline]
fn mask_for_width(w: usize) -> u64 {
    if w == 8 { u64::MAX } else { (1u64 << (8 * w)) - 1 }
}

#[inline]
pub fn zigzag_enc(v: u64, w: usize) -> u64 {
    let m = mask_for_width(w);
    let sign = 1u64 << (8 * w - 1);
    if (v & sign) != 0 {
        ((v << 1) ^ m) & m
    } else {
        (v << 1) & m
    }
}

#[inline]
pub fn zigzag_dec(v: u64, w: usize) -> u64 {
    let m = mask_for_width(w);
    ((v >> 1) ^ (0u64.wrapping_sub(v & 1))) & m
}

#[inline]
fn zz8_enc(v: u8) -> u8 {
    (v << 1) ^ ((v as i8 >> 7) as u8)
}

#[inline]
fn zz8_dec(v: u8) -> u8 {
    (v >> 1) ^ (0u8.wrapping_sub(v & 1))
}

#[inline]
/// Median Edge Detector (MED) from LOCO-I / JPEG-LS (Weinberger, Seroussi & Sapiro, 2000; ISO/IEC 14495-1).
fn med3(w: i32, n: i32, nw: i32) -> i32 {
    let mx = w.max(n);
    let mn = w.min(n);
    if nw >= mx {
        mn
    } else if nw <= mn {
        mx
    } else {
        w + n - nw
    }
}

#[inline]
fn pred2d16_eval_ring(ring: &[u16], mask: usize, i: usize, w: usize, kind: u8) -> u16 {
    if i == 0 {
        return 0;
    }
    let wl = ring[(i - 1) & mask] as i32;
    if i < w {
        return wl as u16;
    }
    let nl = ring[(i - w) & mask] as i32;
    let nw = if i > w { ring[(i - w - 1) & mask] as i32 } else { nl };
    let ne = if i - w + 1 < i { ring[(i - w + 1) & mask] as i32 } else { nl };
    let p = match kind {
        PRED_AVG => (wl + nl) >> 1,
        PRED_W4 => (5 * wl + 5 * nl - 3 * nw + ne + 4) >> 3,
        PRED_W6 => {
            let ww = if i >= 2 { ring[(i - 2) & mask] as i32 } else { wl };
            let nn = if i >= 2 * w { ring[(i - 2 * w) & mask] as i32 } else { nl };
            (10 * wl + 10 * nl - 5 * nw + 3 * ne - ww - nn + 8) >> 4
        }
        _ => med3(wl, nl, nw),
    };
    p.clamp(0, 65535) as u16
}

const SHUF_TILE_RECS: usize = 4096;

#[inline]
fn shuf_col_offsets(n: usize, k: usize) -> [usize; 128] {
    let mut offs = [0usize; 128];
    let base = n / k;
    let rem = n % k;
    let mut cur = 0usize;
    for (c, off) in offs[..k].iter_mut().enumerate() {
        *off = cur;
        cur += base + usize::from(c < rem);
    }
    offs
}

fn shuf_fwd_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let dst = &mut out[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for d in dst {
                *d = src[pos];
                pos += k;
            }
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        out[offs[c] + nrec] = src[nrec * k + c];
    }
}

fn shuf_inv_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let s = &src[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for &b in s {
                out[pos] = b;
                pos += k;
            }
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        out[nrec * k + c] = src[offs[c] + nrec];
    }
}

fn shuf_delta_fwd_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut prev = [0u8; 128];
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let mut p = prev[c];
            let dst = &mut out[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for d in dst {
                let b = src[pos];
                *d = b.wrapping_sub(p);
                p = b;
                pos += k;
            }
            prev[c] = p;
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        let b = src[nrec * k + c];
        out[offs[c] + nrec] = b.wrapping_sub(prev[c]);
    }
}

fn shuf_delta_inv_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut acc = [0u8; 128];
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let mut a = acc[c];
            let s = &src[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for &b in s {
                a = a.wrapping_add(b);
                out[pos] = a;
                pos += k;
            }
            acc[c] = a;
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        out[nrec * k + c] = acc[c].wrapping_add(src[offs[c] + nrec]);
    }
}

fn shuf_xor_fwd_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut prev = [0u8; 128];
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let mut p = prev[c];
            let dst = &mut out[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for d in dst {
                let b = src[pos];
                *d = b ^ p;
                p = b;
                pos += k;
            }
            prev[c] = p;
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        let b = src[nrec * k + c];
        out[offs[c] + nrec] = b ^ prev[c];
    }
}

fn shuf_xor_inv_tiled(src: &[u8], out: &mut [u8], k: usize) {
    let n = src.len();
    let offs = shuf_col_offsets(n, k);
    let nrec = n / k;
    let mut acc = [0u8; 128];
    let mut r0 = 0usize;
    while r0 < nrec {
        let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
        for c in 0..k {
            let mut a = acc[c];
            let s = &src[offs[c] + r0..offs[c] + r1];
            let mut pos = r0 * k + c;
            for &b in s {
                a ^= b;
                out[pos] = a;
                pos += k;
            }
            acc[c] = a;
        }
        r0 = r1;
    }
    let rem = n - nrec * k;
    for c in 0..rem {
        out[nrec * k + c] = acc[c] ^ src[offs[c] + nrec];
    }
}

#[inline]
fn ch_from_flags8(f: u8) -> usize {
    match f & 3 {
        0 => 1,
        1 => 3,
        _ => 4,
    }
}

#[inline]
fn log2_u32(v: u32) -> i32 {
    if v != 0 { (31 - v.leading_zeros()) as i32 } else { 0 }
}

pub fn forward(input: &[u8], out: &mut Vec<u8>, sp: &Spec) {
    let n = input.len();
    out.resize(n, 0);
    if n == 0 {
        return;
    }

    match sp.mode {
        Mode::None => out.copy_from_slice(input),
        Mode::Shuf => {
            shuf_fwd_tiled(input, out, sp.stride as usize);
        }
        Mode::ShufDelta => {
            shuf_delta_fwd_tiled(input, out, sp.stride as usize);
        }
        Mode::ShufXor => {
            shuf_xor_fwd_tiled(input, out, sp.stride as usize);
        }
        Mode::XorDelta => {
            let k = sp.stride as usize;
            let head = n.min(k);
            out[..head].copy_from_slice(&input[..head]);
            for i in k..n {
                out[i] = input[i] ^ input[i - k];
            }
        }
        Mode::RecDelta | Mode::RecDelSh | Mode::RecBands => {
            let need_tmp = sp.mode != Mode::RecDelta;
            let mut tmp_buf = if need_tmp { input.to_vec() } else { Vec::new() };
            let dst_slice: &mut [u8] = if need_tmp {
                &mut tmp_buf
            } else {
                out.copy_from_slice(input);
                out.as_mut_slice()
            };
            let k = sp.stride as usize;
            let nrec = n / k;
            if nrec >= 2 {
                for span in &sp.spans[..sp.nspans as usize] {
                    let col = span.col as usize;
                    let w = span.width as usize;
                    let be = span.be;
                    let zz = span.zz;
                    let m = mask_for_width(w);
                    let mut prev = read_uint(&input[col..], w, be);
                    for r in 1..nrec {
                        let off = r * k + col;
                        let cur = read_uint(&input[off..], w, be);
                        let mut diff = cur.wrapping_sub(prev) & m;
                        if zz {
                            diff = zigzag_enc(diff, w);
                        }
                        write_uint(&mut dst_slice[off..], diff, w, be);
                        prev = cur;
                    }
                }
            }
            if sp.mode == Mode::RecDelSh {
                shuf_fwd_tiled(&tmp_buf, out, k);
            } else if sp.mode == Mode::RecBands {
                let mut bcols = [[0usize; 128]; 4];
                let mut bcnt = [0usize; 4];
                for (c, &band) in sp.col_band[..k].iter().enumerate() {
                    let b = band as usize;
                    bcols[b][bcnt[b]] = c;
                    bcnt[b] += 1;
                }
                let mut dst = 0;
                for b in 0..sp.nbands as usize {
                    let nc = bcnt[b];
                    for r in 0..nrec {
                        let row = &tmp_buf[r * k..(r + 1) * k];
                        for j in 0..nc {
                            out[dst] = row[bcols[b][j]];
                            dst += 1;
                        }
                    }
                }
                let rem = n - nrec * k;
                if rem > 0 {
                    out[dst..dst + rem].copy_from_slice(&tmp_buf[nrec * k..n]);
                }
            }
        }
        Mode::Pred2d16 => {
            let _ = pred2d16_fixed_impl::<0>(input, out, &[], sp);
        }
        Mode::Pred2d8 => {
            let ch = ch_from_flags8(sp.flags2d);
            let stride_row = sp.width2d as usize * ch;
            let zz = (sp.flags2d & 4) != 0;
            let shuf = (sp.flags2d & 8) != 0;
            let use_med = (sp.flags2d & 16) != 0;
            let npix = n / ch;
            let used_n = npix * ch;
            for px in 0..npix {
                let base = px * ch;
                for c in 0..ch {
                    let i = base + c;
                    let pred = if i >= ch {
                        let wl = input[i - ch] as i32;
                        if i < stride_row {
                            wl
                        } else {
                            let nl = input[i - stride_row] as i32;
                            let nw = if i >= stride_row + ch { input[i - stride_row - ch] as i32 } else { nl };
                            if use_med { med3(wl, nl, nw) } else { (wl + nl) >> 1 }
                        }
                    } else {
                        0
                    };
                    let mut res = input[i].wrapping_sub(pred as u8);
                    if zz {
                        res = zz8_enc(res);
                    }
                    if shuf && ch > 1 {
                        out[c * npix + px] = res;
                    } else {
                        out[i] = res;
                    }
                }
            }
            out[used_n..n].copy_from_slice(&input[used_n..n]);
        }
        Mode::BcjX86 => {
            out.copy_from_slice(input);
            bcj_x86_forward_inplace(out);
        }
        Mode::BcjArm64 => {
            out.copy_from_slice(input);
            bcj_arm64_forward_inplace(out);
        }
        Mode::Pred2d16Nlms => {
            pred2d16_nlms_pass(input, out, sp, true);
        }
        Mode::Pred2d16Calic => {
            pred2d16_calic_pass(input, out, sp, true);
        }
    }
}

pub fn inverse(input: &[u8], out: &mut Vec<u8>, sp: &Spec) {
    out.resize(input.len(), 0);
    inverse_to_slice(input, out, sp);
}

/// [`inverse`] into `out`, which has the length of `input`. All of it is written.
fn inverse_to_slice(input: &[u8], out: &mut [u8], sp: &Spec) {
    let n = input.len();
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }

    match sp.mode {
        Mode::None => out.copy_from_slice(input),
        Mode::Shuf => {
            shuf_inv_tiled(input, out, sp.stride as usize);
        }
        Mode::ShufDelta => {
            shuf_delta_inv_tiled(input, out, sp.stride as usize);
        }
        Mode::ShufXor => {
            shuf_xor_inv_tiled(input, out, sp.stride as usize);
        }
        Mode::XorDelta => {
            let k = sp.stride as usize;
            let head = n.min(k);
            out[..head].copy_from_slice(&input[..head]);
            for i in k..n {
                out[i] = input[i] ^ out[i - k];
            }
        }
        Mode::RecDelta | Mode::RecDelSh | Mode::RecBands => {
            let k = sp.stride as usize;
            let nrec = n / k;
            let offs = if sp.mode == Mode::RecDelSh {
                shuf_col_offsets(n, k)
            } else {
                [0usize; 128]
            };
            let mut bcols = [[0usize; 128]; 4];
            let mut bcnt = [0usize; 4];
            let mut boff = [0usize; 4];
            if sp.mode == Mode::RecBands {
                for (c, &band) in sp.col_band[..k].iter().enumerate() {
                    let b = band as usize;
                    bcols[b][bcnt[b]] = c;
                    bcnt[b] += 1;
                }
                let mut cur = 0usize;
                for b in 0..sp.nbands as usize {
                    boff[b] = cur;
                    cur += bcnt[b] * nrec;
                }
            }
            let nspans = sp.nspans as usize;
            let mut prev = [0u64; 16];
            let mut r0 = 0usize;
            while r0 < nrec {
                let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
                match sp.mode {
                    Mode::RecDelta => {
                        out[r0 * k..r1 * k].copy_from_slice(&input[r0 * k..r1 * k]);
                    }
                    Mode::RecDelSh => {
                        for c in 0..k {
                            let s = &input[offs[c] + r0..offs[c] + r1];
                            let mut pos = r0 * k + c;
                            for &b in s {
                                out[pos] = b;
                                pos += k;
                            }
                        }
                    }
                    Mode::RecBands => {
                        for b in 0..sp.nbands as usize {
                            let nc = bcnt[b];
                            let cols = &bcols[b][..nc];
                            let mut src_i = boff[b] + r0 * nc;
                            for r in r0..r1 {
                                let row = &mut out[r * k..(r + 1) * k];
                                let src_row = &input[src_i..src_i + nc];
                                for (j, &col) in cols.iter().enumerate() {
                                    row[col] = src_row[j];
                                }
                                src_i += nc;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if nrec >= 2 {
                    for (s_idx, span) in sp.spans[..nspans].iter().enumerate() {
                        let col = span.col as usize;
                        let w = span.width as usize;
                        let be = span.be;
                        let zz = span.zz;
                        let m = mask_for_width(w);
                        let mut p = if r0 == 0 {
                            read_uint(&out[col..], w, be)
                        } else {
                            prev[s_idx]
                        };
                        let start_r = r0.max(1);
                        for r in start_r..r1 {
                            let off = r * k + col;
                            let mut diff = read_uint(&out[off..], w, be);
                            if zz {
                                diff = zigzag_dec(diff, w);
                            }
                            p = p.wrapping_add(diff) & m;
                            write_uint(&mut out[off..], p, w, be);
                        }
                        prev[s_idx] = p;
                    }
                }
                r0 = r1;
            }
            let rem = n - nrec * k;
            if rem > 0 {
                match sp.mode {
                    Mode::RecDelta => {
                        out[nrec * k..n].copy_from_slice(&input[nrec * k..n]);
                    }
                    Mode::RecDelSh => {
                        for c in 0..rem {
                            out[nrec * k + c] = input[offs[c] + nrec];
                        }
                    }
                    Mode::RecBands => {
                        let src_i = boff[sp.nbands.saturating_sub(1) as usize]
                            + bcnt[sp.nbands.saturating_sub(1) as usize] * nrec;
                        out[nrec * k..n].copy_from_slice(&input[src_i..src_i + rem]);
                    }
                    _ => unreachable!(),
                }
            }
        }
        Mode::Pred2d16 => {
            let _ = pred2d16_fixed_impl::<1>(input, out, &[], sp);
        }
        Mode::Pred2d8 => {
            let ch = ch_from_flags8(sp.flags2d);
            let stride_row = sp.width2d as usize * ch;
            let zz = (sp.flags2d & 4) != 0;
            let shuf = (sp.flags2d & 8) != 0;
            let use_med = (sp.flags2d & 16) != 0;
            let npix = n / ch;
            let used_n = npix * ch;
            for px in 0..npix {
                let base = px * ch;
                for c in 0..ch {
                    let i = base + c;
                    let mut res = if shuf && ch > 1 {
                        input[c * npix + px]
                    } else {
                        input[i]
                    };
                    if zz {
                        res = zz8_dec(res);
                    }
                    let pred = if i >= ch {
                        let wl = out[i - ch] as i32;
                        if i < stride_row {
                            wl
                        } else {
                            let nl = out[i - stride_row] as i32;
                            let nw = if i >= stride_row + ch { out[i - stride_row - ch] as i32 } else { nl };
                            if use_med { med3(wl, nl, nw) } else { (wl + nl) >> 1 }
                        }
                    } else {
                        0
                    };
                    out[i] = (pred as u8).wrapping_add(res);
                }
            }
            out[used_n..n].copy_from_slice(&input[used_n..n]);
        }
        Mode::BcjX86 => {
            out.copy_from_slice(input);
            bcj_x86_inverse_inplace(out);
        }
        Mode::BcjArm64 => {
            out.copy_from_slice(input);
            bcj_arm64_inverse_inplace(out);
        }
        Mode::Pred2d16Nlms => {
            pred2d16_nlms_pass(input, out, sp, false);
        }
        Mode::Pred2d16Calic => {
            pred2d16_calic_pass(input, out, sp, false);
        }
    }
}

// MODE: 0 = encode (input -> out), 1 = decode (input -> out), 2 = check (decode input == want)
fn pred2d16_nlms_scalar<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    let n = input.len();
    let npix = n / 2;
    let w = sp.width2d as usize;
    let be = (sp.flags2d & 1) != 0;
    let ncc = (sp.flags2d >> 1) & 3;
    let nctx = match ncc {
        0 => 1,
        1 => 4,
        _ => 8,
    };
    let mu: i64 = if (sp.flags2d & 8) != 0 { 128 } else { 64 };
    let ring_len = (2 * w + 2).next_power_of_two();
    let mask = ring_len - 1;
    let mut ring = vec![0u16; ring_len];
    let mut lw = [[256i32, 256, -256, 128, -64, -64, 32, 32]; 8];
    const ONE_PLUS_EPS: f64 = 1.0 + 1.0 / ((1u64 << 40) as f64);

    for i in 0..npix {
        let mut ctx = 0usize;
        let mut f = [0i32; 8];
        let pred = if i == 0 {
            0
        } else if i < w {
            ring[(i - 1) & mask] as i32
        } else {
            let (wl, nl, nw, ne, ww, nn, nnw, nne) = if i > 2 * w {
                // SAFETY: ring.len() == mask + 1 (a power of two), so every `x & mask` index
                // is < ring.len().
                unsafe {
                    (
                        *ring.get_unchecked((i - 1) & mask) as i32,
                        *ring.get_unchecked((i - w) & mask) as i32,
                        *ring.get_unchecked((i - w - 1) & mask) as i32,
                        *ring.get_unchecked((i - w + 1) & mask) as i32,
                        *ring.get_unchecked((i - 2) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w - 1) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w + 1) & mask) as i32,
                    )
                }
            } else {
                let wl = ring[(i - 1) & mask] as i32;
                let nl = ring[(i - w) & mask] as i32;
                let nw = if i > w { ring[(i - w - 1) & mask] as i32 } else { nl };
                let ne = if i - w + 1 < i { ring[(i - w + 1) & mask] as i32 } else { nl };
                let ww = if i >= 2 { ring[(i - 2) & mask] as i32 } else { wl };
                let nn = if i >= 2 * w { ring[(i - 2 * w) & mask] as i32 } else { nl };
                let nnw = nw;
                let nne = if i >= 2 * w && i - 2 * w + 1 < i {
                    ring[(i - 2 * w + 1) & mask] as i32
                } else {
                    ne
                };
                (wl, nl, nw, ne, ww, nn, nnw, nne)
            };
            let base = (wl + nl) >> 1;
            f = [
                wl - base,
                nl - base,
                nw - base,
                ne - base,
                ww - base,
                nn - base,
                nnw - base,
                nne - base,
            ];
            if nctx > 1 {
                let dh = (wl - ww).abs() + (nl - nw).abs() + (ne - nl).abs();
                let dv = (wl - nw).abs() + (nl - nn).abs() + (ne - nne).abs();
                if nctx == 4 {
                    ctx = if dv > dh * 2 {
                        0
                    } else if dh > dv * 2 {
                        1
                    } else if dh + dv < 64 {
                        2
                    } else {
                        3
                    };
                } else {
                    let dir = if dv > dh * 2 {
                        0
                    } else if dh > dv * 2 {
                        1
                    } else if dv > dh {
                        2
                    } else {
                        3
                    };
                    ctx = dir | if dh + dv >= 128 { 4 } else { 0 };
                }
            }
            let mut acc = 0i64;
            let wt = &lw[ctx];
            for k in 0..8 {
                acc += (wt[k] as i64) * (f[k] as i64);
            }
            (base + (acc >> 10) as i32).clamp(0, 65535)
        };
        let val = if MODE == 0 {
            let v = if be {
                u16::from_be_bytes([input[2 * i], input[2 * i + 1]])
            } else {
                u16::from_le_bytes([input[2 * i], input[2 * i + 1]])
            };
            // SAFETY: ring.len() == mask + 1, so `i & mask` < ring.len().
            unsafe {
                *ring.get_unchecked_mut(i & mask) = v;
            }
            let res = zigzag_enc(v.wrapping_sub(pred as u16) as u64, 2) as u16;
            out[i] = (res & 0xff) as u8;
            out[npix + i] = (res >> 8) as u8;
            v
        } else {
            let zz = u16::from_le_bytes([input[i], input[npix + i]]);
            let res = zigzag_dec(zz as u64, 2) as u16;
            let v = (pred as u16).wrapping_add(res);
            // SAFETY: ring.len() == mask + 1, so `i & mask` < ring.len().
            unsafe {
                *ring.get_unchecked_mut(i & mask) = v;
            }
            let (b0, b1) = if be {
                ((v >> 8) as u8, (v & 0xff) as u8)
            } else {
                ((v & 0xff) as u8, (v >> 8) as u8)
            };
            if MODE == 1 {
                out[2 * i] = b0;
                out[2 * i + 1] = b1;
            } else if want[2 * i] != b0 || want[2 * i + 1] != b1 {
                return false;
            }
            v
        };
        if i >= w {
            let err = (val as i32 - pred).clamp(-512, 512) as i64;
            if err != 0 {
                let em = err * mu;
                let mut norm = 256u64;
                for &fk in &f {
                    let fv = fk as i64;
                    norm += (fv * fv) as u64;
                }
                // Exact IEEE-754 f64 reciprocal: |em * f[k]| < 2^32, 256 <= norm < 2^35,
                // both exact in f64 (53-bit significand). With eps = 2^-40, exact multiples
                // round strictly above q, and non-multiples stay strictly below q + 1
                // because u * 2^-39 < 2^-7 < 1. Bit-exact to `(em * f[k]) / norm`.
                let scale = (em as f64) * (ONE_PLUS_EPS / (norm as f64));
                let wt = &mut lw[ctx];
                for k in 0..8 {
                    let delta = ((f[k] as f64) * scale) as i32;
                    wt[k] = (wt[k] + delta).clamp(-2048, 2048);
                }
            }
        }
    }
    if (n & 1) != 0 {
        if MODE == 2 {
            if want[n - 1] != input[n - 1] {
                return false;
            }
        } else {
            out[n - 1] = input[n - 1];
        }
    }
    true
}

fn pred2d16_nlms_impl<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    #[cfg(target_arch = "x86_64")]
    if pred16_simd(sp.width2d as usize) {
        // SAFETY: AVX2 was just detected; the callee checks its own bounds.
        let ok = unsafe {
            if (sp.flags2d >> 1 & 3) == 0 {
                pred2d16_nlms_avx2::<MODE, true>(input, out, want, sp.width2d as usize, sp.flags2d)
            } else {
                pred2d16_nlms_avx2::<MODE, false>(input, out, want, sp.width2d as usize, sp.flags2d)
            }
        };
        return ok && pred2d16_tail::<MODE>(input, out, want);
    }
    pred2d16_nlms_scalar::<MODE>(input, out, want, sp)
}

fn pred2d16_nlms_pass(input: &[u8], out: &mut [u8], sp: &Spec, enc: bool) {
    if enc {
        let _ = pred2d16_nlms_impl::<0>(input, out, &[], sp);
    } else {
        let _ = pred2d16_nlms_impl::<1>(input, out, &[], sp);
    }
}

// MODE: 0 = encode (input -> out), 1 = decode (input -> out), 2 = check (decode input == want)
fn pred2d16_calic_scalar<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    let n = input.len();
    let npix = n / 2;
    let w = sp.width2d as usize;
    let be = (sp.flags2d & 1) != 0;
    let ring_len = (3 * w + 1).next_power_of_two();
    let mask = ring_len - 1;
    let mut ring = vec![0u16; ring_len];
    const NTAPS: usize = 14;
    let mut lms_w = [[0i32; NTAPS]; 4];
    let mut err_bias = [0i32; 128];
    let mut err_w_q = 4i32;
    const ONE_PLUS_EPS: f64 = 1.0 + 1.0 / ((1u64 << 38) as f64);

    for i in 0..npix {
        let mut pred_lms = 0i32;
        let mut lms_reg = 0usize;
        let mut bias_ctx = 0usize;
        let mut lms_f = [0i32; NTAPS];
        let pred_calic = if i == 0 {
            0
        } else if i < w {
            ring[(i - 1) & mask] as i32
        } else {
            let (wl, ww, www, nl, nn, nnn, nw, ne, nww, nee, nnw, nne) = if i >= 3 * w {
                // SAFETY: ring.len() == mask + 1 (a power of two), so every `x & mask` index
                // is < ring.len().
                unsafe {
                    (
                        *ring.get_unchecked((i - 1) & mask) as i32,
                        *ring.get_unchecked((i - 2) & mask) as i32,
                        *ring.get_unchecked((i - 3) & mask) as i32,
                        *ring.get_unchecked((i - w) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w) & mask) as i32,
                        *ring.get_unchecked((i - 3 * w) & mask) as i32,
                        *ring.get_unchecked((i - w - 1) & mask) as i32,
                        *ring.get_unchecked((i - w + 1) & mask) as i32,
                        *ring.get_unchecked((i - w - 2) & mask) as i32,
                        *ring.get_unchecked((i - w + 2) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w - 1) & mask) as i32,
                        *ring.get_unchecked((i - 2 * w + 1) & mask) as i32,
                    )
                }
            } else {
                let wl = ring[(i - 1) & mask] as i32;
                let ww = if i >= 2 { ring[(i - 2) & mask] as i32 } else { wl };
                let www = if i >= 3 { ring[(i - 3) & mask] as i32 } else { ww };
                let nl = ring[(i - w) & mask] as i32;
                let nn = if i >= 2 * w { ring[(i - 2 * w) & mask] as i32 } else { nl };
                let nnn = nn;
                let nw = if i > w { ring[(i - w - 1) & mask] as i32 } else { nl };
                let ne = if i - w + 1 < i { ring[(i - w + 1) & mask] as i32 } else { nl };
                let nww = if i >= w + 2 { ring[(i - w - 2) & mask] as i32 } else { nw };
                let nee = if i - w + 2 < i { ring[(i - w + 2) & mask] as i32 } else { ne };
                let nnw = if i > 2 * w { ring[(i - 2 * w - 1) & mask] as i32 } else { nw };
                let nne = if i >= 2 * w && i - 2 * w + 1 < i {
                    ring[(i - 2 * w + 1) & mask] as i32
                } else {
                    ne
                };
                (wl, ww, www, nl, nn, nnn, nw, ne, nww, nee, nnw, nne)
            };
            let pred_med = med3(wl, nl, nw);
            // CALIC Gradient-Adjusted Predictor (GAP; Wu & Memon, IEEE TComm 1997, thresholds 80/32/8).
            let dh = (wl - ww).abs() + (nl - nw).abs() + (ne - nl).abs();
            let dv = (wl - nw).abs() + (nl - nn).abs() + (ne - nne).abs();
            let pred_gap = if dv - dh > 80 {
                wl
            } else if dh - dv > 80 {
                nl
            } else {
                let mut pg = ((wl + nl) >> 1) + ((ne - nw) >> 2);
                if dv - dh > 32 {
                    pg = (pg + wl) >> 1;
                } else if dh - dv > 32 {
                    pg = (pg + nl) >> 1;
                } else if dv - dh > 8 {
                    pg = (3 * pg + wl) >> 2;
                } else if dh - dv > 8 {
                    pg = (3 * pg + nl) >> 2;
                }
                pg.clamp(0, 65535)
            };
            let g = ((wl - nw).abs() + (nl - nw).abs() + (nl - ne).abs() + ((wl - ww).abs() >> 1)) as u32;
            let lg = log2_u32(g + 1);
            let shift = if lg > 0 { lg - 1 } else { 0 };
            let grad_q32 = (lg * 2 + ((g >> shift) & 1) as i32).min(31);
            let grad_q8 = grad_q32 >> 2;
            lms_reg = (grad_q8 >> 1) as usize;
            let lms_base = (wl + nl) >> 1;
            let raw_f = [
                wl - lms_base,
                nl - lms_base,
                nw - lms_base,
                ne - lms_base,
                ww - lms_base,
                nn - lms_base,
                pred_med - lms_base,
                pred_gap - lms_base,
                nww - lms_base,
                nee - lms_base,
                nnw - lms_base,
                nne - lms_base,
                www - lms_base,
                nnn - lms_base,
            ];
            let mut dot = 0i64;
            let lw = &lms_w[lms_reg];
            for k in 0..NTAPS {
                let fv = raw_f[k].clamp(-4095, 4095);
                lms_f[k] = fv;
                dot += (lw[k] as i64) * (fv as i64);
            }
            let pl = (lms_base + ((dot + (1 << 13)) >> 14) as i32).clamp(0, 65535);
            pred_lms = pl;
            let val_band = if pl < 8 { 0 } else if pl < 24 { 1 } else if pl < 96 { 2 } else { 3 };
            bias_ctx = ((grad_q8 as usize) << 4)
                | (if wl > nl { 1 } else { 0 } << 3)
                | (val_band << 1)
                | if err_w_q > 4 { 1 } else { 0 };
            (pl + ((err_bias[bias_ctx] + 128) >> 8)).clamp(0, 65535)
        };

        let val = if MODE == 0 {
            let v = if be {
                u16::from_be_bytes([input[2 * i], input[2 * i + 1]])
            } else {
                u16::from_le_bytes([input[2 * i], input[2 * i + 1]])
            };
            // SAFETY: ring.len() == mask + 1, so `i & mask` < ring.len().
            unsafe {
                *ring.get_unchecked_mut(i & mask) = v;
            }
            let res = zigzag_enc(v.wrapping_sub(pred_calic as u16) as u64, 2) as u16;
            out[i] = (res & 0xff) as u8;
            out[npix + i] = (res >> 8) as u8;
            v as i32
        } else {
            let zz = u16::from_le_bytes([input[i], input[npix + i]]);
            let res = zigzag_dec(zz as u64, 2) as u16;
            let v = (pred_calic as u16).wrapping_add(res);
            // SAFETY: ring.len() == mask + 1, so `i & mask` < ring.len().
            unsafe {
                *ring.get_unchecked_mut(i & mask) = v;
            }
            let (b0, b1) = if be {
                ((v >> 8) as u8, (v & 0xff) as u8)
            } else {
                ((v & 0xff) as u8, (v >> 8) as u8)
            };
            if MODE == 1 {
                out[2 * i] = b0;
                out[2 * i + 1] = b1;
            } else if want[2 * i] != b0 || want[2 * i + 1] != b1 {
                return false;
            }
            v as i32
        };

        if i >= w {
            let e_raw = val - pred_lms;
            let ec = val - pred_calic;
            err_w_q = if ec < -32 {
                0
            } else if ec < -12 {
                1
            } else if ec < -4 {
                2
            } else if ec < 0 {
                3
            } else if ec == 0 {
                4
            } else if ec <= 4 {
                5
            } else if ec <= 12 {
                6
            } else if ec <= 32 {
                7
            } else {
                8
            };
            let eb_in = e_raw.clamp(-64, 64);
            err_bias[bias_ctx] += ((eb_in << 8) - err_bias[bias_ctx]) >> 5;
            let e = e_raw.clamp(-255, 255) as i64;
            if e != 0 {
                let em = e * 819;
                let mut norm = 64u64;
                for &fk in &lms_f {
                    let fv = fk as i64;
                    norm += (fv * fv) as u64;
                }
                // Exact IEEE-754 f64 reciprocal: |em * lms_f[k]| < 2^30, 64 <= norm < 2^28,
                // both exact in f64. With eps = 2^-38, exact multiples round strictly above q,
                // and non-multiples stay strictly below q + 1 because u * 2^-37 < 2^-7 < 1.
                // Bit-exact to `(em * lms_f[k]) / norm` while vectorizing across 14 taps.
                let scale = (em as f64) * (ONE_PLUS_EPS / (norm as f64));
                let lw = &mut lms_w[lms_reg];
                for k in 0..NTAPS {
                    let delta = ((lms_f[k] as f64) * scale) as i32;
                    lw[k] = (lw[k] + delta).clamp(-32768, 32768);
                }
            }
        }
    }
    if (n & 1) != 0 {
        if MODE == 2 {
            if want[n - 1] != input[n - 1] {
                return false;
            }
        } else {
            out[n - 1] = input[n - 1];
        }
    }
    true
}

fn pred2d16_calic_impl<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    #[cfg(target_arch = "x86_64")]
    if pred16_simd(sp.width2d as usize) {
        let be = (sp.flags2d & 1) != 0;
        // SAFETY: AVX2 was just detected; the callee checks its own bounds.
        return unsafe { pred2d16_calic_avx2::<MODE>(input, out, want, sp.width2d as usize, be) }
            && pred2d16_tail::<MODE>(input, out, want);
    }
    pred2d16_calic_scalar::<MODE>(input, out, want, sp)
}

fn pred2d16_calic_pass(input: &[u8], out: &mut [u8], sp: &Spec, enc: bool) {
    if enc {
        let _ = pred2d16_calic_impl::<0>(input, out, &[], sp);
    } else {
        let _ = pred2d16_calic_impl::<1>(input, out, &[], sp);
    }
}

/// Reference ring implementation of fixed `Mode::Pred2d16` (`MODE`: 0 = encode, 1 = decode, 2 = check).
fn pred2d16_fixed_scalar<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    let n = input.len();
    let npix = n / 2;
    let w = sp.width2d as usize;
    let be = (sp.flags2d & 1) != 0;
    let zz = (sp.flags2d & 2) != 0;
    let shuf = (sp.flags2d & 4) != 0;
    let kind = (sp.flags2d >> 3) & 3;
    let ring_len = (2 * w + 1).next_power_of_two();
    let mask = ring_len - 1;
    let mut ring = vec![0u16; ring_len];
    for i in 0..npix {
        let pred = pred2d16_eval_ring(&ring, mask, i, w, kind);
        if MODE == 0 {
            let v = if be {
                u16::from_be_bytes([input[2 * i], input[2 * i + 1]])
            } else {
                u16::from_le_bytes([input[2 * i], input[2 * i + 1]])
            };
            ring[i & mask] = v;
            let mut res = v.wrapping_sub(pred);
            if zz {
                res = (res << 1) ^ ((res as i16 >> 15) as u16);
            }
            if shuf {
                out[i] = res as u8;
                out[npix + i] = (res >> 8) as u8;
            } else if be {
                out[2 * i] = (res >> 8) as u8;
                out[2 * i + 1] = res as u8;
            } else {
                out[2 * i] = res as u8;
                out[2 * i + 1] = (res >> 8) as u8;
            }
        } else {
            let mut res = if shuf {
                u16::from_le_bytes([input[i], input[npix + i]])
            } else if be {
                u16::from_be_bytes([input[2 * i], input[2 * i + 1]])
            } else {
                u16::from_le_bytes([input[2 * i], input[2 * i + 1]])
            };
            if zz {
                res = (res >> 1) ^ (res & 1).wrapping_neg();
            }
            let v = pred.wrapping_add(res);
            ring[i & mask] = v;
            let (b0, b1) = if be {
                ((v >> 8) as u8, v as u8)
            } else {
                (v as u8, (v >> 8) as u8)
            };
            if MODE == 1 {
                out[2 * i] = b0;
                out[2 * i + 1] = b1;
            } else if want[2 * i] != b0 || want[2 * i + 1] != b1 {
                return false;
            }
        }
    }
    if (n & 1) != 0 {
        if MODE == 2 {
            if want[n - 1] != input[n - 1] {
                return false;
            }
        } else {
            out[n - 1] = input[n - 1];
        }
    }
    true
}

/// The pixel whose prediction is `sum >> SHIFT`, clamped to 16 bits, and whose residual is `res`.
///
/// Each pixel waits for the one before, so what counts is the number of steps from `sum` to the
/// result. Predictions out of range are rare: they leave through a branch.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn unshift_pred<const SHIFT: u32>(sum: i32, res: u16) -> u16 {
    #[cold]
    #[inline(never)]
    fn clamped(pred: i32) -> u16 {
        pred.clamp(0, 65535) as u16
    }
    if (sum as u32) < 1 << (16 + SHIFT) {
        ((sum + (i32::from(res) << SHIFT)) >> SHIFT) as u16
    } else {
        clamped(sum >> SHIFT).wrapping_add(res)
    }
}

/// Bit-exact AVX2 `Mode::Pred2d16` for rows of at least 9 pixels (`Spec::deserialize` enforces `w >= 16`).
///
/// Hoists `be`, `zz`, `shuf`, and `kind` out of the pixel loop, reads neighbor pixels straight
/// from the caller's buffer (zero ring allocation, zero modulo), vectorizes encode and self-check
/// 8 pixels at a time across all 4 predictor kinds, and vectorizes residual unpack + vertical
/// neighbor combinations on decode so the inner horizontal recurrence runs entirely in registers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pred2d16_fixed_avx2<const MODE: u8>(
    input: &[u8],
    out: &mut [u8],
    want: &[u8],
    w: usize,
    flags2d: u8,
) -> bool {
    use std::arch::x86_64::*;
    assert!(w >= 9);
    let be = (flags2d & 1) != 0;
    let zz = (flags2d & 2) != 0;
    let shuf = (flags2d & 4) != 0;
    let kind = (flags2d >> 3) & 3;
    let io = Pred16Io::new::<MODE>(input, out, want, be);
    let npix = io.npix;
    if npix == 0 {
        return true;
    }

    let load_res1 = |i: usize| -> u16 {
        // SAFETY: caller ensures i < npix; `io.res` has 2 * npix readable bytes.
        let mut r = unsafe {
            if shuf {
                u16::from_le_bytes([*io.res.add(i), *io.res.add(npix + i)])
            } else {
                let raw = io.res.add(2 * i).cast::<u16>().read_unaligned();
                if be { raw.swap_bytes() } else { raw }
            }
        };
        if zz {
            r = (r >> 1) ^ (r & 1).wrapping_neg();
        }
        r
    };

    let code_one = |i: usize, pred: u16| -> bool {
        if MODE == 1 {
            let v = pred.wrapping_add(load_res1(i));
            // SAFETY: i < npix, MODE 1 owns `io.pix` mutably.
            unsafe {
                let raw = if be { v.swap_bytes() } else { v };
                io.pix.add(2 * i).cast::<u16>().write_unaligned(raw);
            }
            true
        } else {
            // SAFETY: i < npix.
            let v = unsafe { io.get(i) as u16 };
            let mut r = v.wrapping_sub(pred);
            if zz {
                r = (r << 1) ^ ((r as i16 >> 15) as u16);
            }
            // SAFETY: i < npix; MODE 0 owns `io.res` mutably, MODE 2 only reads `io.res`.
            unsafe {
                if shuf {
                    let (lo, hi) = (r as u8, (r >> 8) as u8);
                    if MODE == 0 {
                        *io.res.add(i) = lo;
                        *io.res.add(npix + i) = hi;
                    } else if *io.res.add(i) != lo || *io.res.add(npix + i) != hi {
                        return false;
                    }
                } else {
                    let raw = if be { r.swap_bytes() } else { r };
                    if MODE == 0 {
                        io.res.add(2 * i).cast::<u16>().write_unaligned(raw);
                    } else if io.res.add(2 * i).cast::<u16>().read_unaligned() != raw {
                        return false;
                    }
                }
            }
            true
        }
    };

    let one16 = _mm_set1_epi16(1);
    let zero16 = _mm_setzero_si128();
    let load_res8 = |i: usize| -> __m128i {
        // SAFETY: caller ensures i + 8 <= npix; `io.res` has 2 * npix readable bytes.
        let mut r = unsafe {
            if shuf {
                let lo = _mm_loadl_epi64(io.res.add(i).cast());
                let hi = _mm_loadl_epi64(io.res.add(npix + i).cast());
                _mm_unpacklo_epi8(lo, hi)
            } else {
                _mm_shuffle_epi8(_mm_loadu_si128(io.res.add(2 * i).cast()), io.order)
            }
        };
        if zz {
            let mask = _mm_sub_epi16(zero16, _mm_and_si128(r, one16));
            r = _mm_xor_si128(_mm_srli_epi16::<1>(r), mask);
        }
        r
    };

    let emit_res8 = |i: usize, pred_v: __m128i| -> bool {
        // SAFETY: caller ensures i + 8 <= npix.
        let pix_v = unsafe { io.get8(i) };
        let mut r = _mm_sub_epi16(pix_v, pred_v);
        if zz {
            r = _mm_xor_si128(_mm_slli_epi16::<1>(r), _mm_srai_epi16::<15>(r));
        }
        // SAFETY: i + 8 <= npix; MODE 0 owns `io.res` mutably, MODE 2 reads `io.res`.
        unsafe {
            if shuf {
                let split = _mm_shuffle_epi8(
                    r,
                    _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15),
                );
                let lo = _mm_cvtsi128_si64(split) as u64;
                let hi = _mm_extract_epi64::<1>(split) as u64;
                if MODE == 0 {
                    io.res.add(i).cast::<u64>().write_unaligned(lo.to_le());
                    io.res.add(npix + i).cast::<u64>().write_unaligned(hi.to_le());
                } else {
                    let want_lo = u64::from_le(io.res.add(i).cast::<u64>().read_unaligned());
                    let want_hi = u64::from_le(io.res.add(npix + i).cast::<u64>().read_unaligned());
                    if lo != want_lo || hi != want_hi {
                        return false;
                    }
                }
            } else {
                let raw = _mm_shuffle_epi8(r, io.order);
                if MODE == 0 {
                    _mm_storeu_si128(io.res.add(2 * i).cast(), raw);
                } else {
                    let got = _mm_loadu_si128(io.res.add(2 * i).cast());
                    let cmp = _mm_cmpeq_epi8(raw, got);
                    if _mm_movemask_epi8(cmp) != 0xffff {
                        return false;
                    }
                }
            }
        }
        true
    };

    let store_pix8 = |i: usize, pix_v: __m128i| {
        // SAFETY: caller ensures i + 8 <= npix and MODE == 1 owns `io.pix` mutably.
        unsafe {
            _mm_storeu_si128(io.pix.add(2 * i).cast(), _mm_shuffle_epi8(pix_v, io.order));
        }
    };

    // Row 0: pixel 0 has pred = 0; pixels 1..w.min(npix) have pred = v[i - 1].
    let row0 = w.min(npix);
    let mut i = 0usize;
    if MODE == 1 {
        let mut prev = 0u16;
        while i + 8 <= row0 {
            let mut s = load_res8(i);
            s = _mm_add_epi16(s, _mm_slli_si128::<2>(s));
            s = _mm_add_epi16(s, _mm_slli_si128::<4>(s));
            s = _mm_add_epi16(s, _mm_slli_si128::<8>(s));
            let pix_v = _mm_add_epi16(s, _mm_set1_epi16(prev as i16));
            store_pix8(i, pix_v);
            prev = _mm_extract_epi16::<7>(pix_v) as u16;
            i += 8;
        }
        while i < row0 {
            if !code_one(i, prev) {
                return false;
            }
            // SAFETY: i < row0 <= npix, written just above.
            prev = unsafe { io.get(i) as u16 };
            i += 1;
        }
    } else {
        if !code_one(0, 0) {
            return false;
        }
        i = 1;
        while i + 8 <= row0 {
            // SAFETY: i >= 1 and i + 8 <= npix.
            let prev_v = unsafe { io.get8(i - 1) };
            if !emit_res8(i, prev_v) {
                return false;
            }
            i += 8;
        }
        while i < row0 {
            // SAFETY: i >= 1 and i < npix.
            let prev = unsafe { io.get(i - 1) as u16 };
            if !code_one(i, prev) {
                return false;
            }
            i += 1;
        }
    }
    if npix <= w {
        return true;
    }

    // Prologue between row 0 and the uniform bulk region (`w + 1` for AVG/W4/MED, `2 * w` for W6).
    let bulk_start = if kind == PRED_W6 { (2 * w).min(npix) } else { (w + 1).min(npix) };
    while i < bulk_start {
        // SAFETY: i >= w >= 9 and i < npix, so i - 1, i - w, i - w + 1 (< i) are all < i < npix.
        let pred = unsafe {
            let wl = io.get(i - 1);
            let nl = io.get(i - w);
            let nw = if i > w { io.get(i - w - 1) } else { nl };
            let ne = io.get(i - w + 1);
            let p = match kind {
                PRED_AVG => (wl + nl) >> 1,
                PRED_W4 => (5 * wl + 5 * nl - 3 * nw + ne + 4) >> 3,
                PRED_W6 => {
                    let ww = io.get(i - 2);
                    let nn = if i >= 2 * w { io.get(i - 2 * w) } else { nl };
                    (10 * wl + 10 * nl - 5 * nw + 3 * ne - ww - nn + 8) >> 4
                }
                _ => med3(wl, nl, nw),
            };
            p.clamp(0, 65535) as u16
        };
        if !code_one(i, pred) {
            return false;
        }
        i += 1;
    }

    // Uniform bulk loop (`i >= bulk_start`, `w >= 9` => `i - w + 8 < i` for every 8-pixel block).
    if MODE != 1 {
        match kind {
            PRED_AVG => {
                let mask_7fff = _mm_set1_epi16(0x7fff);
                while i + 8 <= npix {
                    // SAFETY: i > w and i + 8 <= npix.
                    let (wl, nl) = unsafe { (io.get8(i - 1), io.get8(i - w)) };
                    let avg = _mm_add_epi16(
                        _mm_and_si128(wl, nl),
                        _mm_and_si128(_mm_srli_epi16::<1>(_mm_xor_si128(wl, nl)), mask_7fff),
                    );
                    if !emit_res8(i, avg) {
                        return false;
                    }
                    i += 8;
                }
            }
            PRED_MED => {
                while i + 8 <= npix {
                    // SAFETY: i > w and i + 8 <= npix.
                    let (wl, nl, nw) = unsafe { (io.get8(i - 1), io.get8(i - w), io.get8(i - w - 1)) };
                    let mn = _mm_min_epu16(wl, nl);
                    let mx = _mm_max_epu16(wl, nl);
                    let med = _mm_add_epi16(mn, _mm_subs_epu16(mx, _mm_max_epu16(nw, mn)));
                    if !emit_res8(i, med) {
                        return false;
                    }
                    i += 8;
                }
            }
            PRED_W4 => {
                let four = _mm256_set1_epi32(4);
                while i + 8 <= npix {
                    // SAFETY: i > w, w >= 9, i + 8 <= npix => i - w + 1 + 8 <= i < npix.
                    let (wl, nl, nw, ne) = unsafe {
                        (
                            _mm256_cvtepu16_epi32(io.get8(i - 1)),
                            _mm256_cvtepu16_epi32(io.get8(i - w)),
                            _mm256_cvtepu16_epi32(io.get8(i - w - 1)),
                            _mm256_cvtepu16_epi32(io.get8(i - w + 1)),
                        )
                    };
                    let sum_wn = _mm256_add_epi32(wl, nl);
                    let five_wn = _mm256_add_epi32(_mm256_slli_epi32::<2>(sum_wn), sum_wn);
                    let three_nw = _mm256_add_epi32(_mm256_slli_epi32::<1>(nw), nw);
                    let p = _mm256_srai_epi32::<3>(_mm256_add_epi32(
                        _mm256_sub_epi32(five_wn, three_nw),
                        _mm256_add_epi32(ne, four),
                    ));
                    let p16 = _mm_packus_epi32(
                        _mm256_castsi256_si128(p),
                        _mm256_extracti128_si256::<1>(p),
                    );
                    if !emit_res8(i, p16) {
                        return false;
                    }
                    i += 8;
                }
            }
            _ => {
                let eight = _mm256_set1_epi32(8);
                while i + 8 <= npix {
                    // SAFETY: i >= 2 * w, w >= 9, i + 8 <= npix => all loads lie in 0..npix.
                    let (wl, ww, nl, nw, ne, nn) = unsafe {
                        (
                            _mm256_cvtepu16_epi32(io.get8(i - 1)),
                            _mm256_cvtepu16_epi32(io.get8(i - 2)),
                            _mm256_cvtepu16_epi32(io.get8(i - w)),
                            _mm256_cvtepu16_epi32(io.get8(i - w - 1)),
                            _mm256_cvtepu16_epi32(io.get8(i - w + 1)),
                            _mm256_cvtepu16_epi32(io.get8(i - 2 * w)),
                        )
                    };
                    let sum_wn = _mm256_add_epi32(wl, nl);
                    let ten_wn = _mm256_add_epi32(
                        _mm256_slli_epi32::<3>(sum_wn),
                        _mm256_slli_epi32::<1>(sum_wn),
                    );
                    let five_nw = _mm256_add_epi32(_mm256_slli_epi32::<2>(nw), nw);
                    let three_ne = _mm256_add_epi32(_mm256_slli_epi32::<1>(ne), ne);
                    let p = _mm256_srai_epi32::<4>(_mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm256_sub_epi32(ten_wn, five_nw),
                            _mm256_add_epi32(three_ne, eight),
                        ),
                        _mm256_add_epi32(ww, nn),
                    ));
                    let p16 = _mm_packus_epi32(
                        _mm256_castsi256_si128(p),
                        _mm256_extracti128_si256::<1>(p),
                    );
                    if !emit_res8(i, p16) {
                        return false;
                    }
                    i += 8;
                }
            }
        }
    } else if i < npix {
        // MODE == 1 (decode): specialize on `kind` so the inner 8-pixel recurrence has zero branches.
        // SAFETY: i >= bulk_start >= w + 1 >= 2 and i < npix.
        let mut wl = unsafe { io.get(i - 1) };
        match kind {
            PRED_AVG => {
                let (mut c_arr, mut pix) = ([0i32; 8], [0u16; 8]);
                while i + 8 <= npix {
                    // SAFETY: i > w and i + 8 <= npix; `c_arr` is 32 bytes.
                    unsafe {
                        let nl = _mm256_cvtepu16_epi32(io.get8(i - w));
                        let res = _mm256_cvtepu16_epi32(load_res8(i));
                        let cv = _mm256_add_epi32(nl, _mm256_slli_epi32::<1>(res));
                        _mm256_storeu_si256(c_arr.as_mut_ptr().cast(), cv);
                    }
                    for k in 0..8 {
                        // The residual goes in ahead of the shift, off the path from pixel to pixel.
                        let v = ((wl + c_arr[k]) >> 1) as u16;
                        pix[k] = v;
                        wl = v as i32;
                    }
                    // SAFETY: `pix` is 16 initialized bytes.
                    store_pix8(i, unsafe { _mm_loadu_si128(pix.as_ptr().cast()) });
                    i += 8;
                }
            }
            PRED_MED => {
                let (mut r_arr, mut nl_arr, mut nw_arr, mut pix) =
                    ([0u16; 8], [0u16; 8], [0u16; 8], [0u16; 8]);
                while i + 8 <= npix {
                    // SAFETY: i > w and i + 8 <= npix; local arrays are 16 bytes.
                    unsafe {
                        _mm_storeu_si128(r_arr.as_mut_ptr().cast(), load_res8(i));
                        _mm_storeu_si128(nl_arr.as_mut_ptr().cast(), io.get8(i - w));
                        _mm_storeu_si128(nw_arr.as_mut_ptr().cast(), io.get8(i - w - 1));
                    }
                    for k in 0..8 {
                        let pred = med3(wl, nl_arr[k] as i32, nw_arr[k] as i32) as u16;
                        let v = pred.wrapping_add(r_arr[k]);
                        pix[k] = v;
                        wl = v as i32;
                    }
                    // SAFETY: `pix` is 16 initialized bytes.
                    store_pix8(i, unsafe { _mm_loadu_si128(pix.as_ptr().cast()) });
                    i += 8;
                }
            }
            PRED_W4 => {
                let four = _mm256_set1_epi32(4);
                let (mut r_arr, mut c_arr, mut pix) = ([0u16; 8], [0i32; 8], [0u16; 8]);
                while i + 8 <= npix {
                    // SAFETY: i > w, w >= 9, i + 8 <= npix => i - w + 9 <= i < npix.
                    unsafe {
                        _mm_storeu_si128(r_arr.as_mut_ptr().cast(), load_res8(i));
                        let nl = _mm256_cvtepu16_epi32(io.get8(i - w));
                        let nw = _mm256_cvtepu16_epi32(io.get8(i - w - 1));
                        let ne = _mm256_cvtepu16_epi32(io.get8(i - w + 1));
                        let five_nl = _mm256_add_epi32(_mm256_slli_epi32::<2>(nl), nl);
                        let three_nw = _mm256_add_epi32(_mm256_slli_epi32::<1>(nw), nw);
                        let cv = _mm256_add_epi32(
                            _mm256_sub_epi32(five_nl, three_nw),
                            _mm256_add_epi32(ne, four),
                        );
                        _mm256_storeu_si256(c_arr.as_mut_ptr().cast(), cv);
                    }
                    for k in 0..8 {
                        let v = unshift_pred::<3>(5 * wl + c_arr[k], r_arr[k]);
                        pix[k] = v;
                        wl = v as i32;
                    }
                    // SAFETY: `pix` is 16 initialized bytes.
                    store_pix8(i, unsafe { _mm_loadu_si128(pix.as_ptr().cast()) });
                    i += 8;
                }
            }
            _ => {
                // SAFETY: i >= bulk_start == 2 * w >= 18.
                let mut ww = unsafe { io.get(i - 2) };
                let eight = _mm256_set1_epi32(8);
                let (mut r_arr, mut c_arr, mut pix) = ([0u16; 8], [0i32; 8], [0u16; 8]);
                while i + 8 <= npix {
                    // SAFETY: i >= 2 * w, w >= 9, i + 8 <= npix => all row loads end before i.
                    unsafe {
                        _mm_storeu_si128(r_arr.as_mut_ptr().cast(), load_res8(i));
                        let nl = _mm256_cvtepu16_epi32(io.get8(i - w));
                        let nw = _mm256_cvtepu16_epi32(io.get8(i - w - 1));
                        let ne = _mm256_cvtepu16_epi32(io.get8(i - w + 1));
                        let nn = _mm256_cvtepu16_epi32(io.get8(i - 2 * w));
                        let ten_nl = _mm256_add_epi32(
                            _mm256_slli_epi32::<3>(nl),
                            _mm256_slli_epi32::<1>(nl),
                        );
                        let five_nw = _mm256_add_epi32(_mm256_slli_epi32::<2>(nw), nw);
                        let three_ne = _mm256_add_epi32(_mm256_slli_epi32::<1>(ne), ne);
                        let cv = _mm256_sub_epi32(
                            _mm256_add_epi32(
                                _mm256_sub_epi32(ten_nl, five_nw),
                                _mm256_add_epi32(three_ne, eight),
                            ),
                            nn,
                        );
                        _mm256_storeu_si256(c_arr.as_mut_ptr().cast(), cv);
                    }
                    for k in 0..8 {
                        let v = unshift_pred::<4>(10 * wl + (c_arr[k] - ww), r_arr[k]);
                        pix[k] = v;
                        ww = wl;
                        wl = v as i32;
                    }
                    // SAFETY: `pix` is 16 initialized bytes.
                    store_pix8(i, unsafe { _mm_loadu_si128(pix.as_ptr().cast()) });
                    i += 8;
                }
            }
        }
    }

    // Scalar tail (< 8 remaining pixels).
    while i < npix {
        // SAFETY: i >= bulk_start >= w + 1, w >= 9, i < npix => all neighbors lie in 0..i.
        let pred = unsafe {
            let wl = io.get(i - 1);
            let nl = io.get(i - w);
            let nw = io.get(i - w - 1);
            let ne = io.get(i - w + 1);
            let p = match kind {
                PRED_AVG => (wl + nl) >> 1,
                PRED_W4 => (5 * wl + 5 * nl - 3 * nw + ne + 4) >> 3,
                PRED_W6 => {
                    let ww = io.get(i - 2);
                    let nn = io.get(i - 2 * w);
                    (10 * wl + 10 * nl - 5 * nw + 3 * ne - ww - nn + 8) >> 4
                }
                _ => med3(wl, nl, nw),
            };
            p.clamp(0, 65535) as u16
        };
        if !code_one(i, pred) {
            return false;
        }
        i += 1;
    }
    true
}

fn pred2d16_fixed_impl<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], sp: &Spec) -> bool {
    #[cfg(target_arch = "x86_64")]
    if sp.width2d as usize >= 9 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was just detected and w >= 9; `pred2d16_fixed_avx2` checks buffer lengths.
        return unsafe { pred2d16_fixed_avx2::<MODE>(input, out, want, sp.width2d as usize, sp.flags2d) }
            && pred2d16_tail::<MODE>(input, out, want);
    }
    pred2d16_fixed_scalar::<MODE>(input, out, want, sp)
}

/// Narrowest row the AVX2 predictors take: their 8-pixel row loads must end before pixel `i`.
/// `Spec::deserialize` only lets 16 and up through.
#[cfg(target_arch = "x86_64")]
const PRED16_SIMD_MIN_W: usize = 8;

/// Pixels and residual planes of one AVX2 predictor pass. Pixels are read back from the caller's
/// own buffer (`input`, `out` or `want`), so no ring is needed. The check (MODE 2) codes `want`
/// and compares residuals: up to the first difference both sides hold the same pixels and the
/// same model, and a residual maps to exactly one pixel, so it fails at the same pixel as a
/// decode would, without having to wait for each decoded pixel.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Pred16Io {
    /// `2 * npix` bytes; written only by MODE 1.
    pix: *mut u8,
    /// `2 * npix` bytes, low bytes then high bytes; written only by MODE 0.
    res: *mut u8,
    npix: usize,
    be: bool,
    /// `pshufb` control that brings 8 pixels to native order.
    order: std::arch::x86_64::__m128i,
}

#[cfg(target_arch = "x86_64")]
impl Pred16Io {
    /// Views of the buffers of a `pred2d16_*_impl::<MODE>` call. Panics if one is too short.
    #[target_feature(enable = "avx2")]
    fn new<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], be: bool) -> Self {
        use std::arch::x86_64::{_mm_set_epi8, _mm_setr_epi8};
        let n = input.len();
        assert!(if MODE == 2 { want.len() >= n } else { out.len() >= n }, "pred16: short buffer");
        let (pix, res) = match MODE {
            0 => (input.as_ptr().cast_mut(), out.as_mut_ptr()),
            1 => (out.as_mut_ptr(), input.as_ptr().cast_mut()),
            _ => (want.as_ptr().cast_mut(), input.as_ptr().cast_mut()),
        };
        let order = if be {
            _mm_set_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1)
        } else {
            _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
        };
        Self { pix, res, npix: n / 2, be, order }
    }

    /// Pixel `i`.
    ///
    /// # Safety
    /// `i < npix`, and the buffers given to `new` are still borrowed.
    #[inline(always)]
    unsafe fn get(&self, i: usize) -> i32 {
        // SAFETY: bytes 2i and 2i + 1 are below 2 * npix.
        let v = unsafe { self.pix.add(2 * i).cast::<u16>().read_unaligned() };
        (if self.be { v.swap_bytes() } else { v }) as i32
    }

    /// Pixels `i..i + 8`.
    ///
    /// # Safety
    /// `i + 8 <= npix`, and the buffers given to `new` are still borrowed.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn get8(&self, i: usize) -> std::arch::x86_64::__m128i {
        use std::arch::x86_64::{_mm_loadu_si128, _mm_shuffle_epi8};
        // SAFETY: bytes 2i..2i + 16 are below 2 * npix; loadu needs no alignment.
        _mm_shuffle_epi8(unsafe { _mm_loadu_si128(self.pix.add(2 * i).cast()) }, self.order)
    }

    /// Codes, decodes or checks pixel `i` against its prediction. `None`: the check failed.
    ///
    /// # Safety
    /// `i < npix`, and the buffers given to `new` are still borrowed (mutably for the written one).
    #[inline(always)]
    unsafe fn code<const MODE: u8>(&self, i: usize, pred: i32) -> Option<i32> {
        // SAFETY: i < npix, so i and npix + i are below 2 * npix.
        let (lo, hi) = unsafe { (self.res.add(i), self.res.add(self.npix + i)) };
        if MODE == 1 {
            // SAFETY: `lo` and `hi` are in bounds, see above.
            let z = unsafe { u16::from_le_bytes([*lo, *hi]) };
            let v = (pred as u16).wrapping_add((z >> 1) ^ (z & 1).wrapping_neg());
            // SAFETY: bytes 2i and 2i + 1 are below 2 * npix; MODE 1 took `pix` from `&mut out`.
            unsafe {
                let raw = if self.be { v.swap_bytes() } else { v };
                self.pix.add(2 * i).cast::<u16>().write_unaligned(raw);
            }
            return Some(v as i32);
        }
        // SAFETY: i < npix.
        let v = unsafe { self.get(i) };
        let r = (v - pred) as u16;
        let z = ((r << 1) ^ ((r as i16) >> 15) as u16).to_le_bytes();
        // SAFETY: `lo` and `hi` are in bounds, see above; MODE 0 took `res` from `&mut out`.
        unsafe {
            if MODE == 0 {
                *lo = z[0];
                *hi = z[1];
            } else if [*lo, *hi] != z {
                return None;
            }
        }
        Some(v)
    }

    /// The first row: each pixel is predicted by the one before it.
    ///
    /// # Safety
    /// As for `code`.
    #[inline(always)]
    unsafe fn first_row<const MODE: u8>(&self, w: usize) -> bool {
        let mut pred = 0;
        for i in 0..w.min(self.npix) {
            // SAFETY: i < npix.
            match unsafe { self.code::<MODE>(i, pred) } {
                Some(v) => pred = v,
                None => return false,
            }
        }
        true
    }
}

/// `k / norm` with a hair added, for truncated divisions by `norm` done in f64.
///
/// Claim: with `c = k * (1 + 2^-s)` exact in f64 and `u = e * k * f` an integer, truncating
/// `e * (f * (c / norm))` gives `u / norm` rounded toward zero, for every integer `norm >= 1`
/// with `|u| < 2^(s - 6)` (CALIC: k = 819, s = 38, |u| < 2^30; NLMS: k = mu, s = 40,
/// |u| < 2^32). Proof: `e`, `f` and `norm` are exact, so three roundings leave
/// `|u| / norm * (1 + t)` with `2^-s - 2^-50 < t < 2^(1 - s)`. Let `|u| = q * norm + r`,
/// `0 <= r < norm`. As `t > 0` the value is at least `q`. It is below `q + 1` because
/// `|u| * t < 1 <= norm - r`. The sign is symmetric and `u = 0` gives 0.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn norm_reciprocal(k: f64, s: u32, norm: f64) -> f64 {
    k * (1.0 + 1.0 / (1u64 << s) as f64) / norm
}

/// AVX2 [`pred2d16_calic_scalar`], bit-exact, for rows of [`PRED16_SIMD_MIN_W`] pixels and up.
///
/// Taps are i16 in the order nww nw nl ne nee nnw nn nne | www ww wl nnn med gap 0 0. A weight
/// lies in -32768..=32768, one value too many for i16, so it is held as `lw - over` with
/// `over` 0 or -1 per lane. No i32 lane of the dot product can overflow, whatever the order of
/// the additions: 14 * 32768 * 4095 = 1_878_589_440 < 2^31. Neither can the norm:
/// 64 + 14 * 4095^2 < 2^28. A weight step is at most 255 * 819 * f / (64 + f^2) < 13_053.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pred2d16_calic_avx2<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8], w: usize, be: bool) -> bool {
    use std::arch::x86_64::*;
    assert!(w >= PRED16_SIMD_MIN_W);
    let io = Pred16Io::new::<MODE>(input, out, want, be);
    // SAFETY: the buffers outlive this call and are only touched through `io`.
    if !unsafe { io.first_row::<MODE>(w) } {
        return false;
    }
    if io.npix <= w {
        return true;
    }
    // Two halves of 8 taps: crossing 128-bit lanes would lengthen the chain from one weight
    // update to the next prediction, which bounds the speed.
    let mut lms_w = [[_mm_setzero_si128(); 2]; 4];
    let mut lms_over = lms_w;
    let mut err_bias = [0i32; 128];
    let mut last_up = 0usize;
    // SAFETY: w >= 8 and w - 1 < npix.
    let (mut wl, mut ww, mut www) = unsafe { (io.get(w - 1), io.get(w - 2), io.get(w - 3)) };
    let (mut nl, mut ne, mut nne) = (0, 0, 0);
    for i in w..io.npix {
        let (nw, nn, nnn, rows);
        if i >= 3 * w {
            // SAFETY: every index is at least i - 3w >= 0; the 8-pixel loads start at i - w - 2
            // and i - 2w - 6 (>= w - 6) and end at most at i - w + 5 < i < npix, as w >= 8.
            unsafe {
                (nw, nl, nn) = (nl, ne, nne);
                ne = io.get(i - w + 1);
                nne = io.get(i - 2 * w + 1);
                nnn = io.get(i - 3 * w);
                rows = _mm_blend_epi16::<0b1110_0000>(io.get8(i - w - 2), io.get8(i - 2 * w - 6));
            }
        } else {
            // SAFETY: each index is checked against 0 here and is below i < npix, as w >= 8.
            unsafe {
                nl = io.get(i - w);
                nn = if i >= 2 * w { io.get(i - 2 * w) } else { nl };
                nnn = nn;
                nw = if i > w { io.get(i - w - 1) } else { nl };
                ne = io.get(i - w + 1);
                let nww = if i >= w + 2 { io.get(i - w - 2) } else { nw };
                let nee = io.get(i - w + 2);
                let nnw = if i > 2 * w { io.get(i - 2 * w - 1) } else { nw };
                nne = if i >= 2 * w { io.get(i - 2 * w + 1) } else { ne };
                rows = _mm_setr_epi16(
                    nww as i16, nw as i16, nl as i16, ne as i16, nee as i16, nnw as i16, nn as i16, nne as i16,
                );
            }
        }
        let med = wl.min(nl).max(wl.max(nl).min(wl + nl - nw));
        let (d_wl_ww, d_wl_nw) = ((wl - ww).abs(), (wl - nw).abs());
        let (d_nl_nw, d_ne_nl) = ((nl - nw).abs(), (ne - nl).abs());
        // GAP: step from the smooth prediction toward wl or nl by 0, 1/4, 1/2 or all the way.
        let diff = d_wl_nw + (nl - nn).abs() + (ne - nne).abs() - d_wl_ww - d_nl_nw - d_ne_nl;
        let steep = diff.abs();
        let to = select_unpredictable(diff > 0, wl, nl);
        let smooth = ((wl + nl) >> 1) + ((ne - nw) >> 2);
        let step = (to - smooth) >> ((steep <= 80) as i32 + (steep <= 32) as i32);
        let gap = (smooth + select_unpredictable(steep > 8, step, 0)).clamp(0, 65535);

        // min(31, 2 * lg + next bit) / 4 of the scalar version is min(7, lg / 2).
        let g = (d_wl_nw + d_nl_nw + d_ne_nl + (d_wl_ww >> 1)) as u32;
        let lg = 31 - ((g + 1) | 1).leading_zeros();
        let grad = (lg >> 1).min(7) as usize;
        let reg = grad >> 1;

        let base = (wl + nl) >> 1;
        let base_v = _mm_set1_epi16(base as i16);
        let west = www as u64 | (ww as u64) << 16 | (wl as u64) << 32 | (nnn as u64) << 48;
        let own = _mm_insert_epi32::<0>(base_v, med | gap << 16);
        let near = _mm_unpacklo_epi64(_mm_cvtsi64_si128(west as i64), own);
        let f = [clamped_diff(rows, base_v), clamped_diff(near, base_v)];
        let (lw, over) = (lms_w[reg], lms_over[reg]);
        let dot = _mm_sub_epi32(
            _mm_add_epi32(_mm_madd_epi16(lw[0], f[0]), _mm_madd_epi16(lw[1], f[1])),
            _mm_add_epi32(_mm_madd_epi16(over[0], f[0]), _mm_madd_epi16(over[1], f[1])),
        );
        let dot = _mm_srai_epi32::<14>(_mm_add_epi32(hsum4_epi32(dot), _mm_set1_epi32(1 << 13)));
        let pred_v = clamp_u16(_mm_add_epi32(dot, _mm_cvtsi32_si128(base)));
        let pred_lms = _mm_cvtsi128_si32(pred_v);
        let band = (pred_lms >= 8) as usize + (pred_lms >= 24) as usize + (pred_lms >= 96) as usize;
        let ctx = grad << 4 | ((wl > nl) as usize) << 3 | band << 1 | last_up;
        let bias = err_bias[ctx];
        let pred = (pred_lms + ((bias + 128) >> 8)).clamp(0, 65535);

        // SAFETY: i < npix.
        let Some(val) = (unsafe { io.code::<MODE>(i, pred) }) else { return false };

        last_up = (val > pred) as usize;
        let e = val - pred_lms;
        err_bias[ctx] = bias + (((e.clamp(-64, 64) << 8) - bias) >> 5);

        let norm = hsum4_epi32(_mm_add_epi32(_mm_madd_epi16(f[0], f[0]), _mm_madd_epi16(f[1], f[1])));
        let norm = _mm_cvtsd_f64(_mm_cvtepi32_pd(_mm_add_epi32(norm, _mm_set1_epi32(64))));
        let recip = _mm256_set1_pd(norm_reciprocal(819.0, 38, norm));
        let e = clamped_error::<MODE>(e, val, pred_v, 255);
        for h in 0..2 {
            let step = lms_step(_mm256_cvtepi16_epi32(f[h]), recip, e);
            (lms_w[reg][h], lms_over[reg][h]) = add_weights(lw[h], over[h], step);
        }
        (www, ww, wl) = (ww, wl, val);
    }
    true
}

/// `clamp(tap - base, -4095, 4095)` for eight u16 taps.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn clamped_diff(taps: std::arch::x86_64::__m128i, base: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{_mm_min_epu16, _mm_set1_epi16, _mm_sub_epi16, _mm_subs_epu16};
    let lim = _mm_set1_epi16(4095);
    _mm_sub_epi16(
        _mm_min_epu16(_mm_subs_epu16(taps, base), lim),
        _mm_min_epu16(_mm_subs_epu16(base, taps), lim),
    )
}

/// Each i32 lane clamped to 0..=65535.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn clamp_u16(v: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{_mm_max_epi32, _mm_min_epi32, _mm_set1_epi32, _mm_setzero_si128};
    _mm_min_epi32(_mm_max_epi32(v, _mm_setzero_si128()), _mm_set1_epi32(65535))
}

/// `clamp(e, -lim, lim)` in four f64 lanes, where `e` is `val` minus lane 0 of `pred`. Unless
/// decoding, `val` does not wait for `pred`: staying in vector registers is then faster.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn clamped_error<const MODE: u8>(
    e: i32,
    val: i32,
    pred: std::arch::x86_64::__m128i,
    lim: i32,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    if MODE == 1 {
        return _mm256_set1_pd(e.clamp(-lim, lim) as f64);
    }
    let e = _mm_sub_epi32(_mm_cvtsi32_si128(val), pred);
    let e = _mm_min_epi32(_mm_max_epi32(e, _mm_set1_epi32(-lim)), _mm_set1_epi32(lim));
    _mm256_cvtepi32_pd(_mm_broadcastd_epi32(e))
}

/// Sum of the four i32 lanes, in lane 0.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn hsum4_epi32(v: std::arch::x86_64::__m128i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::{_mm_add_epi32, _mm_shuffle_epi32};
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    _mm_add_epi32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v))
}

/// Truncated `e * k * f / norm` for eight taps, see [`norm_reciprocal`]. Fits i16.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn lms_step(
    f: std::arch::x86_64::__m256i,
    recip: std::arch::x86_64::__m256d,
    e: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let part = |f: __m128i| _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_mul_pd(_mm256_cvtepi32_pd(f), recip), e));
    _mm_packs_epi32(part(_mm256_castsi256_si128(f)), part(_mm256_extracti128_si256::<1>(f)))
}

/// `clamp(weight + step, -32768, 32768)` for weights held as `lw - over`, `over` 0 or -1.
/// `over` is -1 only where `lw` is 32767, and `step` is far from the ends of i16.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
fn add_weights(
    lw: std::arch::x86_64::__m128i,
    over: std::arch::x86_64::__m128i,
    step: std::arch::x86_64::__m128i,
) -> (std::arch::x86_64::__m128i, std::arch::x86_64::__m128i) {
    use std::arch::x86_64::{_mm_add_epi16, _mm_adds_epi16, _mm_cmpgt_epi16, _mm_sub_epi16};
    let step = _mm_sub_epi16(step, over);
    let sat = _mm_adds_epi16(lw, step);
    // The wrapping sum is lower than the saturated one only after an overflow upward.
    (sat, _mm_cmpgt_epi16(sat, _mm_add_epi16(lw, step)))
}

/// AVX2 [`pred2d16_nlms_scalar`], bit-exact, for rows of [`PRED16_SIMD_MIN_W`] pixels and up.
///
/// Taps in the order nw nl ne nnw nn nne ww wl. A tap minus `base` needs 17 bits, so the dot
/// product is taken as `w . (tap - 32768) - w . (base - 32768)`, whose factors are i16. Lanes and
/// sums stay below 8 * 2048 * 65535 < 2^31 in magnitude. The norm (< 2^35) is summed in f64,
/// exactly. A weight step is at most 512 * 128 * f / (256 + f^2) <= 2048, so i16 holds the
/// weight plus step before the clamp to +-2048.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn pred2d16_nlms_avx2<const MODE: u8, const ONE_CTX: bool>(input: &[u8], out: &mut [u8], want: &[u8], w: usize, flags: u8) -> bool {
    use std::arch::x86_64::*;
    assert!(w >= PRED16_SIMD_MIN_W);
    let mu = if (flags & 8) != 0 { 128.0 } else { 64.0 };
    let io = Pred16Io::new::<MODE>(input, out, want, (flags & 1) != 0);
    // SAFETY: the buffers outlive this call and are only touched through `io`.
    if !unsafe { io.first_row::<MODE>(w) } {
        return false;
    }
    if io.npix <= w {
        return true;
    }
    let mut weights = [_mm_setr_epi16(-256, 256, 128, 32, -64, 32, -64, 256); 8];
    let flip = _mm_set1_epi16(i16::MIN);
    // SAFETY: w >= 8 and w - 1 < npix.
    let (mut wl, mut ww) = unsafe { (io.get(w - 1), io.get(w - 2)) };
    let (mut nl, mut ne, mut nne) = (0, 0, 0);
    for i in w..io.npix {
        let (nw, nn, rows);
        if i >= 3 * w {
            // SAFETY: the 8-pixel loads start at i - w - 1 and i - 2w - 4 (>= w - 4) and end at
            // most at i - w + 6 < i < npix, as w >= 8.
            unsafe {
                (nw, nl, nn) = (nl, ne, nne);
                ne = io.get(i - w + 1);
                nne = io.get(i - 2 * w + 1);
                rows = _mm_blend_epi16::<0b1111_1000>(io.get8(i - w - 1), io.get8(i - 2 * w - 4));
            }
        } else {
            // SAFETY: each index is checked against 0 here and is below i < npix, as w >= 8.
            unsafe {
                nl = io.get(i - w);
                nn = if i >= 2 * w { io.get(i - 2 * w) } else { nl };
                nw = if i > w { io.get(i - w - 1) } else { nl };
                ne = io.get(i - w + 1);
                let nnw = if i > 2 * w { io.get(i - 2 * w - 1) } else { nw };
                nne = if i >= 2 * w { io.get(i - 2 * w + 1) } else { ne };
                rows = _mm_setr_epi16(nw as i16, nl as i16, ne as i16, nnw as i16, nn as i16, nne as i16, 0, 0);
            }
        }
        let mut ctx = 0usize;
        if !ONE_CTX {
            let dh = (wl - ww).abs() + (nl - nw).abs() + (ne - nl).abs();
            let dv = (wl - nw).abs() + (nl - nn).abs() + (ne - nne).abs();
            let (flat, busy) = if (flags >> 1 & 3) == 1 {
                ((dh + dv >= 64) as usize, 0)
            } else {
                ((dv <= dh) as usize, (dh + dv >= 128) as usize)
            };
            let dir = select_unpredictable(dh > dv * 2, 1, 2 + flat);
            ctx = select_unpredictable(dv > dh * 2, 0, dir) | busy << 2;
        }
        let base = (wl + nl) >> 1;
        let base_v = _mm_set1_epi16(base as i16);
        let taps = _mm_insert_epi32::<3>(rows, ww | wl << 16);
        let lw = weights[ctx];
        let dot = _mm_sub_epi32(
            _mm_madd_epi16(lw, _mm_xor_si128(taps, flip)),
            _mm_madd_epi16(lw, _mm_xor_si128(base_v, flip)),
        );
        let dot = _mm_srai_epi32::<10>(hsum4_epi32(dot));
        let pred_v = clamp_u16(_mm_add_epi32(dot, _mm_cvtsi32_si128(base)));
        let pred = _mm_cvtsi128_si32(pred_v);

        // SAFETY: i < npix.
        let Some(val) = (unsafe { io.code::<MODE>(i, pred) }) else { return false };

        let f = _mm256_sub_epi32(_mm256_cvtepu16_epi32(taps), _mm256_cvtepu16_epi32(base_v));
        let f_lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(f));
        let f_hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(f));
        let sq = _mm256_add_pd(_mm256_mul_pd(f_lo, f_lo), _mm256_mul_pd(f_hi, f_hi));
        let sq = _mm_add_pd(_mm256_castpd256_pd128(sq), _mm256_extractf128_pd::<1>(sq));
        let norm = 256.0 + _mm_cvtsd_f64(_mm_add_sd(sq, _mm_unpackhi_pd(sq, sq)));
        let recip = _mm256_set1_pd(norm_reciprocal(mu, 40, norm));
        let e = clamped_error::<MODE>(val - pred, val, pred_v, 512);
        let step = _mm_packs_epi32(
            _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_mul_pd(f_lo, recip), e)),
            _mm256_cvttpd_epi32(_mm256_mul_pd(_mm256_mul_pd(f_hi, recip), e)),
        );
        let lim = _mm_set1_epi16(2048);
        let low = _mm_set1_epi16(-2048);
        weights[ctx] = _mm_max_epi16(_mm_min_epi16(_mm_add_epi16(lw, step), lim), low);
        (ww, wl) = (wl, val);
    }
    true
}

/// Whether the AVX2 predictors can take rows of `w` pixels here.
#[cfg(target_arch = "x86_64")]
#[inline]
fn pred16_simd(w: usize) -> bool {
    w >= PRED16_SIMD_MIN_W && std::is_x86_feature_detected!("avx2")
}

/// Copies (or checks) the odd last byte, which no predictor codes.
#[cfg(target_arch = "x86_64")]
fn pred2d16_tail<const MODE: u8>(input: &[u8], out: &mut [u8], want: &[u8]) -> bool {
    let n = input.len();
    if (n & 1) != 0 {
        if MODE == 2 {
            return want[n - 1] == input[n - 1];
        }
        out[n - 1] = input[n - 1];
    }
    true
}

fn calc_h0(p: &[u8]) -> f64 {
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
    h
}

fn calc_h0_stride(p: &[u8], col: usize, k: usize, delta: bool) -> f64 {
    let mut cnt = [0u32; 256];
    let mut m = 0usize;
    if !delta {
        let mut pos = col;
        while pos < p.len() {
            cnt[p[pos] as usize] += 1;
            m += 1;
            pos += k;
        }
    } else {
        if col + k >= p.len() {
            return 8.0;
        }
        let mut prev = p[col];
        let mut pos = col + k;
        while pos < p.len() {
            let b = p[pos];
            cnt[b.wrapping_sub(prev) as usize] += 1;
            prev = b;
            m += 1;
            pos += k;
        }
    }
    if m == 0 {
        return 0.0;
    }
    let mut h = 0.0f64;
    let inv = 1.0 / (m as f64);
    for &c in &cnt {
        if c > 0 {
            let q = c as f64 * inv;
            h -= q * f64::from(uz_kernels::fixed_math::log2_f32_det(q as f32));
        }
    }
    h
}

fn calc_h1(p: &[u8], c2: &mut Vec<u32>) -> f64 {
    if p.len() < 2 {
        return calc_h0(p);
    }
    c2.clear();
    c2.resize(65536, 0);
    let mut c1 = [0u32; 256];
    let mut prev = p[0] as usize;
    for &cur_u8 in &p[1..] {
        let cur = cur_u8 as usize;
        c1[prev] += 1;
        c2[(prev << 8) | cur] += 1;
        prev = cur;
    }
    let mut h = 0.0f64;
    let inv = 1.0 / ((p.len() - 1) as f64);
    for a in 0..256 {
        if c1[a] == 0 {
            continue;
        }
        let inv_a = 1.0 / (c1[a] as f64);
        let row = &c2[a << 8..(a + 1) << 8];
        for &cnt in row {
            if cnt > 0 {
                let p = cnt as f64 * inv_a;
                h -= (cnt as f64 * inv)
                    * f64::from(uz_kernels::fixed_math::log2_f32_det(p as f32));
            }
        }
    }
    h
}

pub(crate) fn looks_like_text(p: &[u8]) -> bool {
    let lim = p.len().min(32768);
    let mut ascii = 0usize;
    let mut alpha = 0usize;
    for &c in &p[..lim] {
        if (32..127).contains(&c) || c == b'\n' || c == b'\r' || c == b'\t' {
            ascii += 1;
            if (c | 32).wrapping_sub(b'a') < 26 {
                alpha += 1;
            }
        }
    }
    ascii * 100 >= lim * 85 && alpha * 100 >= lim * 30
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn sad_u16_stride_avx2(pix: &[u16], w: usize, lim: usize) -> u64 {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256,
        _mm256_storeu_si256, _mm256_subs_epu16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    };
    assert!(lim <= pix.len(), "sad_u16_stride: lim out of bounds");
    let mut i = w;
    let zero = _mm256_setzero_si256();
    let mut acc0 = zero;
    let mut acc1 = zero;
    let ptr = pix.as_ptr();
    while i + 16 <= lim {
        // SAFETY: i + 16 <= lim <= pix.len() (asserted above) and i >= w, so both 16-lane
        // u16 reads at i and i - w are in bounds; loadu has no alignment requirement.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i - w) as *const __m256i),
            )
        };
        let diff = _mm256_or_si256(_mm256_subs_epu16(a, b), _mm256_subs_epu16(b, a));
        acc0 = _mm256_add_epi32(acc0, _mm256_unpacklo_epi16(diff, zero));
        acc1 = _mm256_add_epi32(acc1, _mm256_unpackhi_epi16(diff, zero));
        i += 16;
    }
    let sumv = _mm256_add_epi32(acc0, acc1);
    let mut lanes = [0u32; 8];
    // SAFETY: `lanes` is a local [u32; 8] = 32 writable bytes; storeu needs no alignment.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, sumv);
    }
    let mut acc = 0u64;
    for &v in &lanes {
        acc += v as u64;
    }
    while i < lim {
        acc += (pix[i] as i32 - pix[i - w] as i32).unsigned_abs() as u64;
        i += 1;
    }
    acc
}

#[inline]
fn sad_u16_stride(pix: &[u16], w: usize, lim: usize) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: AVX2 is statically enabled for the crate (cfg target_feature = "avx2"),
        // and the callee has no other preconditions (bounds are asserted inside).
        unsafe { sad_u16_stride_avx2(pix, w, lim) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime just above; the callee has no other
            // preconditions (bounds are asserted inside).
            return unsafe { sad_u16_stride_avx2(pix, w, lim) };
        }
        let mut acc = 0u64;
        for i in w..lim {
            acc += (pix[i] as i32 - pix[i - w] as i32).unsigned_abs() as u64;
        }
        acc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn stride_autocorr_avx2(p: &[u8], k: usize, ac_n: usize) -> (u64, u64) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8,
        _mm256_movemask_epi8, _mm256_sad_epu8, _mm256_setzero_si256, _mm256_storeu_si256,
        _mm256_sub_epi8,
    };
    assert!(ac_n <= p.len(), "stride_autocorr: ac_n out of bounds");
    let mut i = k;
    let zero = _mm256_setzero_si256();
    let mut acc_dv = zero;
    let mut acc_e = 0u64;
    let ptr = p.as_ptr();
    while i + 32 <= ac_n {
        // SAFETY: i + 32 <= ac_n <= p.len() (asserted above) and i >= k, so both 32-byte
        // reads at i and i - k are in bounds; loadu has no alignment requirement.
        let (a, b) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(ptr.add(i - k) as *const __m256i),
            )
        };
        let d1 = _mm256_sub_epi8(a, b);
        let d2 = _mm256_sub_epi8(b, a);
        let circ = _mm256_min_epu8(d1, d2);
        acc_dv = _mm256_add_epi64(acc_dv, _mm256_sad_epu8(circ, zero));
        let eqm = _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32;
        acc_e += eqm.count_ones() as u64;
        i += 32;
    }
    let mut lanes = [0u64; 4];
    // SAFETY: `lanes` is a local [u64; 4] = 32 writable bytes; storeu needs no alignment.
    unsafe {
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc_dv);
    }
    let mut acc_d = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < ac_n {
        let a = p[i];
        let b = p[i - k];
        let d1 = a.wrapping_sub(b);
        let d2 = b.wrapping_sub(a);
        acc_d += d1.min(d2) as u64;
        acc_e += u64::from(a == b);
        i += 1;
    }
    (acc_d, acc_e)
}

#[inline]
fn stride_autocorr(p: &[u8], k: usize, ac_n: usize) -> (u64, u64) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: AVX2 is statically enabled for the crate (cfg target_feature = "avx2"),
        // and the callee has no other preconditions (bounds are asserted inside).
        unsafe { stride_autocorr_avx2(p, k, ac_n) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified at runtime just above; the callee has no other
            // preconditions (bounds are asserted inside).
            return unsafe { stride_autocorr_avx2(p, k, ac_n) };
        }
        let mut acc_d = 0u64;
        let mut acc_e = 0u64;
        for i in k..ac_n {
            let a = p[i];
            let b = p[i - k];
            let d1 = a.wrapping_sub(b);
            let d2 = b.wrapping_sub(a);
            acc_d += d1.min(d2) as u64;
            acc_e += u64::from(a == b);
        }
        (acc_d, acc_e)
    }
}

/// `E8` (CALL rel32) and `E9` (JMP rel32) differ only in their low bit.
#[inline]
fn is_x86_branch(b: u8) -> bool {
    b & 0xFE == 0xE8
}

/// Adds `delta` to the 24-bit operand of the branch at `p` when the byte after that operand is
/// `0x00` or `0xFF`, and returns whether it did. Does nothing if `p + 4` is outside `buf`.
#[inline]
fn bcj_x86_shift_operand(buf: &mut [u8], p: usize, delta: u32) -> bool {
    let Some(op) = buf.get_mut(p + 1..).and_then(|tail| tail.first_chunk_mut::<4>()) else {
        return false;
    };
    let hit = matches!(op[3], 0x00 | 0xFF);
    if hit {
        let w = u32::from_le_bytes(*op);
        *op = ((w & 0xFF00_0000) | (w.wrapping_add(delta) & 0x00FF_FFFF)).to_le_bytes();
    }
    hit
}

/// Bit `k` of the result is set when `block[k]` is `E8` or `E9`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
fn x86_branch_mask_avx2(block: &[u8; 32]) -> u32 {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };
    // SAFETY: AVX2 is enabled for the whole crate (cfg target_feature = "avx2"), `block` is
    // 32 readable bytes and loadu has no alignment requirement.
    unsafe {
        let v = _mm256_loadu_si256(block.as_ptr().cast());
        let v = _mm256_and_si256(v, _mm256_set1_epi8(0xFEu8 as i8));
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(0xE8u8 as i8))) as u32
    }
}

/// The same over 16 bytes, for builds without AVX2 (SSE2 is part of x86-64).
#[cfg(all(target_arch = "x86_64", any(test, not(target_feature = "avx2"))))]
#[inline]
fn x86_branch_mask_sse2(block: &[u8; 16]) -> u32 {
    use std::arch::x86_64::{
        _mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8,
    };
    // SAFETY: SSE2 is part of the x86-64 baseline, `block` is 16 readable bytes and loadu has no
    // alignment requirement.
    unsafe {
        let v = _mm_loadu_si128(block.as_ptr().cast());
        let v = _mm_and_si128(v, _mm_set1_epi8(0xFEu8 as i8));
        _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(0xE8u8 as i8))) as u32
    }
}

/// The byte-by-byte forward scan of the positions from `from` on: the tail of the block loop, and
/// the whole filter off x86-64.
fn bcj_x86_forward_scalar(buf: &mut [u8], from: usize) {
    for p in from..buf.len().saturating_sub(4) {
        if is_x86_branch(buf[p]) {
            bcj_x86_shift_operand(buf, p, p as u32);
        }
    }
}

/// Forward scan that finds the opcodes `N` bytes at a time.
#[cfg(target_arch = "x86_64")]
#[inline]
fn bcj_x86_forward_blocks<const N: usize>(buf: &mut [u8], branches: impl Fn(&[u8; N]) -> u32) {
    let end = buf.len().saturating_sub(4);
    let mut base = 0;
    while base + N <= end {
        let Some(block) = buf[base..].first_chunk() else { break };
        let mut bits = branches(block);
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let p = base + k;
            if bcj_x86_shift_operand(buf, p, p as u32) {
                // The rewrite of `p + 1..=p + 3` can create or destroy opcodes there, so read those
                // three again. The next block is loaded after this, so only this one needs it.
                let live = (1..4).fold(0, |m, d| m | (u32::from(is_x86_branch(buf[p + d])) << d));
                bits = (bits & !(0b1110 << k)) | ((live << k) & (u32::MAX >> (32 - N)));
            }
        }
        base += N;
    }
    bcj_x86_forward_scalar(buf, base);
}

/// Inverse scan that finds the opcodes `N` bytes at a time, from the end down.
///
/// One loop also serves the last, shorter block: the decode-only stub is built for size.
#[cfg(target_arch = "x86_64")]
#[inline]
fn bcj_x86_inverse_blocks<const N: usize>(buf: &mut [u8], branches: impl Fn(&[u8; N]) -> u32) {
    let mut end = buf.len().saturating_sub(4);
    while end != 0 {
        let base = end.saturating_sub(N);
        // A rewrite at `p` only touches bytes after `p`, so the mask stays right for the lower
        // positions. The byte that decides a rewrite can be a rewritten one: it is read from memory.
        let mut bits = match buf[base..end].first_chunk() {
            Some(block) => branches(block),
            None => !(u32::MAX << end), // fewer than `N` positions left: try each one
        };
        while bits != 0 {
            let k = bits.ilog2();
            bits ^= 1 << k;
            let p = base + k as usize;
            if is_x86_branch(buf[p]) {
                bcj_x86_shift_operand(buf, p, (p as u32).wrapping_neg());
            }
        }
        end = base;
    }
}

/// Forward x86 branch filter: turns relative E8/E9 targets into absolute ones, in place.
/// Positions are scanned front to back; `bcj_x86_inverse_inplace` undoes it back to front.
pub fn bcj_x86_forward_inplace(buf: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    bcj_x86_forward_blocks(buf, x86_branch_mask_avx2);
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    bcj_x86_forward_blocks(buf, x86_branch_mask_sse2);
    #[cfg(not(target_arch = "x86_64"))]
    bcj_x86_forward_scalar(buf, 0);
}

/// Exact inverse of `bcj_x86_forward_inplace` (scans from the end towards the start).
pub fn bcj_x86_inverse_inplace(buf: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    bcj_x86_inverse_blocks(buf, x86_branch_mask_avx2);
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    bcj_x86_inverse_blocks(buf, x86_branch_mask_sse2);
    #[cfg(not(target_arch = "x86_64"))]
    for p in (0..buf.len().saturating_sub(4)).rev() {
        if is_x86_branch(buf[p]) {
            bcj_x86_shift_operand(buf, p, (p as u32).wrapping_neg());
        }
    }
}

/// Forward ARM64 `B`/`BL` filter: relative word offsets become absolute, in place.
pub fn bcj_arm64_forward_inplace(buf: &mut [u8]) {
    let n = buf.len();
    let mut i = 0;
    while i + 4 <= n {
        let mut inst = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if (inst & 0x7C00_0000) == 0x1400_0000 {
            let imm = inst.wrapping_add((i >> 2) as u32) & 0x03FF_FFFF;
            inst = (inst & 0xFC00_0000) | imm;
            buf[i..i + 4].copy_from_slice(&inst.to_le_bytes());
        }
        i += 4;
    }
}

/// Exact inverse of `bcj_arm64_forward_inplace`.
pub fn bcj_arm64_inverse_inplace(buf: &mut [u8]) {
    let n = buf.len();
    let mut i = 0;
    while i + 4 <= n {
        let mut inst = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if (inst & 0x7C00_0000) == 0x1400_0000 {
            let imm = inst.wrapping_sub((i >> 2) as u32) & 0x03FF_FFFF;
            inst = (inst & 0xFC00_0000) | imm;
            buf[i..i + 4].copy_from_slice(&inst.to_le_bytes());
        }
        i += 4;
    }
}

/// Pixel geometry `(width, bits per pixel)` for the 2D predictor modes, `None` for other modes.
pub fn image_layout(sp: &Spec) -> Option<(u16, u8)> {
    match sp.mode {
        Mode::Pred2d16 | Mode::Pred2d16Nlms | Mode::Pred2d16Calic => Some((sp.width2d, 16)),
        Mode::Pred2d8 => Some((sp.width2d, (8 * ch_from_flags8(sp.flags2d) as usize) as u8)),
        _ => None,
    }
}

/// Branch filter that pays for the whole buffer: `BcjX86`, `BcjArm64` or none. Needs at least
/// 16 KiB of input.
#[cfg(feature = "encode")]
pub fn detect_exec_mode(input: &[u8]) -> Option<Mode> {
    if input.len() < 16384 {
        return None;
    }
    crate::bcj::detect(input).map(|kind| match kind {
        crate::bcj::BcjKind::X86 => Mode::BcjX86,
        crate::bcj::BcjKind::Arm64 => Mode::BcjArm64,
    })
}

/// Most delta fields a record layout can carry (the wire format's `nspans` limit).
const MAX_SPANS: usize = 16;
/// Header cost of one delta field: one column byte and one width/flags byte.
const SPAN_HEADER_BITS: f64 = 16.0;
/// Fewest held-out records needed before a DP layout may replace the greedy one.
const HOLDOUT_MIN_RECS: usize = 256;

/// One candidate delta field of a record layout, with the best of its endian/zigzag variants.
/// `score` and `h0g` are bits per record estimated on the head sample.
#[derive(Clone, Copy, Debug)]
struct SpanCand {
    span: Span,
    score: f64,
    h0g: f64,
}

impl SpanCand {
    fn mask(&self) -> u128 {
        ((1u128 << self.span.width) - 1) << self.span.col
    }
}

/// Scores every admissible field `(col, width)` of a `k`-byte record once, over the first
/// `eval_recs` records. Widths 1/2/4/8, widths 4 and 8 on even columns only, at least one hot
/// column, and `h0g >= 2`. The table is ordered like the old greedy scan (width 8, 4, 2, 1, then
/// column), and each entry keeps the first best-scoring variant, so a first-max pick over the
/// table reproduces the old greedy choice exactly.
fn score_span_cands(
    input: &[u8],
    k: usize,
    eval_recs: usize,
    col_raw: &[f64],
    hot: &[bool],
    c2: &mut Vec<u32>,
) -> Vec<SpanCand> {
    let mut cands = Vec::new();
    let mut raw_f = vec![0u8; (eval_recs - 1) * 8];
    let mut del_f = vec![0u8; (eval_recs - 1) * 8];
    for w in [8usize, 4, 2, 1] {
        if w > k {
            continue;
        }
        let span_bytes = (eval_recs - 1) * w;
        for sc in 0..=k - w {
            if !hot[sc..sc + w].iter().any(|&h| h) {
                continue;
            }
            if w >= 4 && (sc & 1) != 0 {
                continue;
            }
            let mut h0_raw_sum = 0.0f64;
            for j in 0..w {
                h0_raw_sum += col_raw[sc + j];
            }
            let mut cached_raw_h1: Option<f64> = None;
            let end_cnt = if w == 1 { 1 } else { 2 };
            let m = mask_for_width(w);
            let inv = 1.0 / ((eval_recs - 1) as f64);
            let mut best: Option<SpanCand> = None;
            for ei in 0..end_cnt {
                let be = ei == 1;
                for zi in 0..2 {
                    let zz = zi == 1;
                    let mut cnt_d = [[0u32; 256]; 8];
                    let mut db = [0u8; 8];
                    let mut prev_v = read_uint(&input[sc..], w, be);
                    if w >= 2 {
                        let df_sl = &mut del_f[..span_bytes];
                        for r in 1..eval_recs {
                            let cur_v = read_uint(&input[r * k + sc..], w, be);
                            let mut diff = cur_v.wrapping_sub(prev_v) & m;
                            prev_v = cur_v;
                            if zz {
                                diff = zigzag_enc(diff, w);
                            }
                            write_uint(&mut db, diff, w, be);
                            let base = (r - 1) * w;
                            for j in 0..w {
                                let b = db[j];
                                cnt_d[j][b as usize] += 1;
                                df_sl[base + j] = b;
                            }
                        }
                    } else {
                        for r in 1..eval_recs {
                            let cur_v = input[r * k + sc] as u64;
                            let mut diff = cur_v.wrapping_sub(prev_v) & 0xFF;
                            prev_v = cur_v;
                            if zz {
                                diff = zigzag_enc(diff, 1);
                            }
                            cnt_d[0][diff as usize] += 1;
                        }
                    }
                    let mut h0_del_sum = 0.0f64;
                    for row in &cnt_d[..w] {
                        let mut hd = 0.0f64;
                        for &cv in row.iter() {
                            if cv > 0 {
                                let q = cv as f64 * inv;
                                hd -= q * f64::from(uz_kernels::fixed_math::log2_f32_det(q as f32));
                            }
                        }
                        h0_del_sum += hd;
                    }
                    let h0g = h0_raw_sum - h0_del_sum;
                    let score = if w >= 2 && h0g > 1.5 {
                        let rh1 = match cached_raw_h1 {
                            Some(v) => v,
                            None => {
                                let rf_sl = &mut raw_f[..span_bytes];
                                for r in 1..eval_recs {
                                    let cur_r = &input[r * k + sc..r * k + sc + w];
                                    rf_sl[(r - 1) * w..r * w].copy_from_slice(cur_r);
                                }
                                let v = calc_h1(rf_sl, c2);
                                cached_raw_h1 = Some(v);
                                v
                            }
                        };
                        h0g + 0.5 * (w as f64) * (rh1 - calc_h1(&del_f[..span_bytes], c2))
                    } else {
                        h0g
                    };
                    if h0g >= 2.0 && score > best.map_or(0.0, |b| b.score) {
                        let span = Span { col: sc as u8, width: w as u8, be, zz };
                        best = Some(SpanCand { span, score, h0g });
                    }
                }
            }
            cands.extend(best);
        }
    }
    cands
}

/// The old selection: up to `cap` times, take the first highest-scoring field that overlaps
/// none taken so far. Returns indices into `cands`, in pick order.
fn greedy_spans(cands: &[SpanCand], cap: usize) -> Vec<usize> {
    let mut used = 0u128;
    let mut picked = Vec::new();
    while picked.len() < cap {
        let mut best_sc = 0.0f64;
        let mut best_i = None;
        for (i, c) in cands.iter().enumerate() {
            if used & c.mask() == 0 && c.score > best_sc {
                best_sc = c.score;
                best_i = Some(i);
            }
        }
        let Some(i) = best_i else { break };
        used |= cands[i].mask();
        picked.push(i);
    }
    picked
}

/// Exact interval DP over record columns: picks at most `cap` non-overlapping fields that
/// maximize the sum of `score - pen`. `f[pos][j]` is the best value over columns `[0, pos)` with
/// `j` fields. Returns the optimum and the chosen indices into `cands`, by ascending column.
fn dp_spans(cands: &[SpanCand], k: usize, pen: f64, cap: usize) -> (f64, Vec<usize>) {
    let cap = cap.min(MAX_SPANS);
    let mut by_start: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, c) in cands.iter().enumerate() {
        if c.score - pen > 0.0 {
            by_start[c.span.col as usize].push(i);
        }
    }
    let mut f = vec![[f64::NEG_INFINITY; MAX_SPANS + 1]; k + 1];
    // back[pos][j] = (previous position, field index or usize::MAX for a skipped column)
    let mut back = vec![[(0usize, usize::MAX); MAX_SPANS + 1]; k + 1];
    f[0][0] = 0.0;
    for pos in 0..k {
        for j in 0..=cap {
            let cur = f[pos][j];
            if cur == f64::NEG_INFINITY {
                continue;
            }
            if cur > f[pos + 1][j] {
                f[pos + 1][j] = cur;
                back[pos + 1][j] = (pos, usize::MAX);
            }
            if j == cap {
                continue;
            }
            for &i in &by_start[pos] {
                let end = pos + cands[i].span.width as usize;
                let v = cur + (cands[i].score - pen);
                if v > f[end][j + 1] {
                    f[end][j + 1] = v;
                    back[end][j + 1] = (pos, i);
                }
            }
        }
    }
    let mut best_j = 0;
    for j in 1..=cap {
        if f[k][j] > f[k][best_j] {
            best_j = j;
        }
    }
    let mut picked = Vec::new();
    let (mut pos, mut j) = (k, best_j);
    while pos > 0 {
        let (prev, i) = back[pos][j];
        if i != usize::MAX {
            picked.push(i);
            j -= 1;
        }
        pos = prev;
    }
    picked.reverse();
    (f[k][best_j], picked)
}

/// Estimated bits per record of `sample` after delta-coding `spans`: half per-column order-0
/// entropy, half order-1 entropy of the record stream.
fn layout_cost(sample: &[u8], k: usize, spans: &[Span], tmp: &mut Vec<u8>, c2: &mut Vec<u32>) -> f64 {
    let mut sp = Spec { mode: Mode::RecDelta, stride: k as u8, ..Default::default() };
    if spans.is_empty() {
        sp.mode = Mode::None;
    }
    sp.spans[..spans.len()].copy_from_slice(spans);
    sp.nspans = spans.len() as u8;
    forward(sample, tmp, &sp);
    let h0: f64 = (0..k).map(|c| calc_h0_stride(tmp, c, k, false)).sum();
    0.5 * h0 + 0.5 * (k as f64) * calc_h1(tmp, c2)
}

/// The held-out record sample: up to 8192 records disjoint from the `eval_recs` head records the
/// fields were scored on (from the middle when the input is long enough).
fn holdout_sample(input: &[u8], k: usize, eval_recs: usize) -> Option<&[u8]> {
    let total_recs = input.len() / k;
    let hold_start = if total_recs >= 2 * eval_recs { total_recs / 2 } else { eval_recs };
    let hold_n = total_recs.saturating_sub(hold_start).min(8192);
    (hold_n >= HOLDOUT_MIN_RECS).then(|| &input[hold_start * k..(hold_start + hold_n) * k])
}

/// True when the DP layout differs from the greedy one and beats both greedy and identity on
/// the held-out records; otherwise the greedy layout (the old selection) is kept.
fn prefer_dp(
    input: &[u8],
    k: usize,
    eval_recs: usize,
    cands: &[SpanCand],
    greedy: &[usize],
    dp: &[usize],
    c2: &mut Vec<u32>,
) -> bool {
    let mut g_sorted = greedy.to_vec();
    g_sorted.sort_unstable();
    let mut d_sorted = dp.to_vec();
    d_sorted.sort_unstable();
    if g_sorted == d_sorted {
        return false;
    }
    let Some(sample) = holdout_sample(input, k, eval_recs) else { return false };
    let spans = |idx: &[usize]| idx.iter().map(|&i| cands[i].span).collect::<Vec<_>>();
    let mut tmp = Vec::new();
    let cost_id = layout_cost(sample, k, &[], &mut tmp, c2);
    let cost_g = layout_cost(sample, k, &spans(greedy), &mut tmp, c2);
    let cost_d = layout_cost(sample, k, &spans(dp), &mut tmp, c2);
    // Require a margin so noise in tiny sub-spans cannot flip the layout.
    cost_d + 0.05 + 0.001 * cost_g < cost_g && cost_d < cost_id
}

/// Candidate delta fields of a `k`-byte record and the two layouts picked from them.
struct RecLayouts {
    cands: Vec<SpanCand>,
    greedy: Vec<usize>,
    dp: Vec<usize>,
    use_dp: bool,
}

impl RecLayouts {
    fn chosen(&self) -> &[usize] {
        if self.use_dp { &self.dp } else { &self.greedy }
    }
}

/// Scores the fields of a `rec_k`-byte record layout and picks the delta fields. `None` when
/// no column gets cheaper under a byte delta.
fn record_layouts(input: &[u8], rec_k: usize, c2: &mut Vec<u32>) -> Option<RecLayouts> {
    let n = input.len();
    let rsn = n.min(262144);
    let nrec = rsn / rec_k;
    let mut col_raw = [0.0f64; 128];
    let mut hot = [false; 128];
    for c in 0..rec_k {
        col_raw[c] = calc_h0_stride(&input[..nrec * rec_k], c, rec_k, false);
        let col_d1 = calc_h0_stride(&input[..nrec * rec_k], c, rec_k, true);
        hot[c] = col_d1 < col_raw[c] - 0.50;
    }
    if !hot[..rec_k].contains(&true) {
        return None;
    }
    let eval_recs = nrec.min(8192);
    // Every field's score is independent of the other fields, so each one is scored once here;
    // both the greedy reference layout and the interval DP pick from this table.
    let cands = score_span_cands(input, rec_k, eval_recs, &col_raw[..rec_k], &hot[..rec_k], c2);
    let greedy = greedy_spans(&cands, MAX_SPANS);
    let pen = SPAN_HEADER_BITS / (n / rec_k) as f64;
    let (_, dp) = dp_spans(&cands, rec_k, pen, MAX_SPANS);
    let use_dp = prefer_dp(input, rec_k, eval_recs, &cands, &greedy, &dp, c2);
    Some(RecLayouts { cands, greedy, dp, use_dp })
}

/// Median of a non-empty slice of `f64` values under `f64::total_cmp` (upper middle on even len).
#[cfg(feature = "encode")]
#[inline(never)]
fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_unstable_by(f64::total_cmp);
    vals[vals.len() / 2]
}

#[cfg(feature = "encode")]
pub fn auto_select(input: &[u8], allow_bcj: bool) -> Spec {
    auto_select_with(input, allow_bcj, true)
}

#[cfg(feature = "encode")]
pub fn auto_select_with(input: &[u8], allow_bcj: bool, allow_adaptive_pred16: bool) -> Spec {
    let n = input.len();
    let mut best = Spec::default();
    if n < 4096 || looks_like_text(input) {
        return best;
    }

    let mut c2 = Vec::new();
    let mut best_gain = 0.0f64;

    // 0. Check x86 / ARM64 executable BCJ
    if allow_bcj && n >= 16384 {
        match detect_exec_mode(input) {
            Some(Mode::BcjX86) => {
                best.mode = Mode::BcjX86;
                best_gain = 0.35;
            }
            Some(Mode::BcjArm64) => {
                best.mode = Mode::BcjArm64;
                best_gain = 0.25;
            }
            _ => {}
        }
    }

    // 1. Check 16-bit 2D image prediction
    if n >= 16384 {
        let off = (n / 4) & !1usize;
        let avail = (n - off) & !1usize;
        let sbytes = avail.min(131072);
        let npix = sbytes / 2;
        let sub = &input[off..off + sbytes];
        let h0_even = calc_h0_stride(sub, 0, 2, false);
        let h0_odd = calc_h0_stride(sub, 1, 2, false);

        if (h0_even - h0_odd).abs() > 0.55 && npix >= 8192 {
            let mut mad_le = 0.0f64;
            let mut mad_be = 0.0f64;
            let hcheck = npix.min(32768);
            for i in 1..hcheck {
                let v0_le = u16::from_le_bytes([sub[2 * (i - 1)], sub[2 * (i - 1) + 1]]) as i32;
                let v1_le = u16::from_le_bytes([sub[2 * i], sub[2 * i + 1]]) as i32;
                let v0_be = u16::from_be_bytes([sub[2 * (i - 1)], sub[2 * (i - 1) + 1]]) as i32;
                let v1_be = u16::from_be_bytes([sub[2 * i], sub[2 * i + 1]]) as i32;
                mad_le += (v1_le - v0_le).abs() as f64;
                mad_be += (v1_be - v0_be).abs() as f64;
            }
            mad_le /= (hcheck - 1) as f64;
            mad_be /= (hcheck - 1) as f64;
            let be = mad_be < mad_le;
            let mad_h = if be { mad_be } else { mad_le };

            if mad_h < 2048.0 {
                let mut pix = vec![0u16; npix];
                for i in 0..npix {
                    pix[i] = if be {
                        u16::from_be_bytes([sub[2 * i], sub[2 * i + 1]])
                    } else {
                        u16::from_le_bytes([sub[2 * i], sub[2 * i + 1]])
                    };
                }
                let eval_w = |w: usize| -> f64 {
                    let lim = npix.min(32768);
                    if w >= lim {
                        return 1e9;
                    }
                    let acc = sad_u16_stride(&pix, w, lim);
                    acc as f64 / (lim - w) as f64
                };
                let mut mads = Vec::new();
                let mut best_w = 0usize;
                let mut best_mad = 1e9f64;
                let mut w = 32usize;
                while w <= 2560 {
                    let m = eval_w(w);
                    mads.push(m);
                    if m < best_mad {
                        best_mad = m;
                        best_w = w;
                    }
                    w += 16;
                }
                for w in [3072usize, 3840, 4096] {
                    let m = eval_w(w);
                    mads.push(m);
                    if m < best_mad {
                        best_mad = m;
                        best_w = w;
                    }
                }
                if best_w >= 32 {
                    let lo_w = best_w.saturating_sub(15).max(16);
                    let hi_w = (best_w + 15).min(4096);
                    for w in lo_w..=hi_w {
                        let m = eval_w(w);
                        if m < best_mad {
                            best_mad = m;
                            best_w = w;
                        }
                    }
                }
                let med_mad = median_f64(&mut mads);

                if best_w >= 16 && best_mad < 0.65 * med_mad && best_mad < 3.0 * mad_h + 1.0 {
                    let sub_h0 = calc_h0(sub);
                    let sub_h1 = calc_h1(sub, &mut c2);
                    let mut tmp = Vec::new();
                    let mut best_2d_sc = 1e9f64;
                    let mut cand_2d = Spec::default();
                    for kind in [PRED_W6, PRED_W4, PRED_AVG, PRED_MED] {
                        let sp = Spec {
                            mode: Mode::Pred2d16,
                            width2d: best_w as u16,
                            flags2d: (if be { 1 } else { 0 }) | 2 | 4 | (kind << 3),
                            ..Default::default()
                        };
                        forward(sub, &mut tmp, &sp);
                        let th0 = calc_h0(&tmp);
                        let th1 = calc_h1(&tmp, &mut c2);
                        let sc = 0.45 * th0 + 0.55 * th1;
                        if th0 < sub_h0 - 0.30 && th1 < sub_h1 - 0.30 && sc < best_2d_sc {
                            best_2d_sc = sc;
                            cand_2d = sp;
                        }
                    }
                    if allow_adaptive_pred16 {
                        for ncc in [0u8, 2u8] {
                            let sp = Spec {
                                mode: Mode::Pred2d16Nlms,
                                width2d: best_w as u16,
                                flags2d: (if be { 1 } else { 0 }) | (ncc << 1),
                                ..Default::default()
                            };
                            forward(sub, &mut tmp, &sp);
                            let th0 = calc_h0(&tmp);
                            let th1 = calc_h1(&tmp, &mut c2);
                            let sc = 0.45 * th0 + 0.55 * th1;
                            if th0 < sub_h0 - 0.30 && th1 < sub_h1 - 0.30 && sc < best_2d_sc {
                                best_2d_sc = sc;
                                cand_2d = sp;
                            }
                        }
                        {
                            let sp = Spec {
                                mode: Mode::Pred2d16Calic,
                                width2d: best_w as u16,
                                flags2d: if be { 1 } else { 0 },
                                ..Default::default()
                            };
                            forward(sub, &mut tmp, &sp);
                            let th0 = calc_h0(&tmp);
                            let th1 = calc_h1(&tmp, &mut c2);
                            let sc = 0.45 * th0 + 0.55 * th1;
                            if th0 < sub_h0 - 0.30 && th1 < sub_h1 - 0.30 && sc < best_2d_sc {
                                best_2d_sc = sc;
                                cand_2d = sp;
                            }
                        }
                    }
                    if matches!(
                        cand_2d.mode,
                        Mode::Pred2d16 | Mode::Pred2d16Nlms | Mode::Pred2d16Calic
                    ) {
                        let gain = (0.45 * sub_h0 + 0.55 * sub_h1) - best_2d_sc;
                        if gain > best_gain {
                            best_gain = gain;
                            best = cand_2d;
                        }
                    }
                }
            }
        }
    }

    // 2. Stride autocorrelation detection (k in 1..128)
    let ac_off = if n > 65536 { n / 8 } else { 0 };
    let ac_n = (n - ac_off).min(32768);
    let mut mad = [0.0f64; 129];
    let mut eq = [0.0f64; 129];
    let ac_slice = &input[ac_off..ac_off + ac_n];
    for k in 1..=128 {
        if k >= ac_n {
            break;
        }
        let m = ac_n - k;
        let (acc_d, acc_e) = stride_autocorr(ac_slice, k, ac_n);
        mad[k] = acc_d as f64 / m as f64;
        eq[k] = acc_e as f64 / m as f64;
    }

    let mut mvec: Vec<f64> = (2..=128).filter(|&k| mad[k] > 0.0).map(|k| mad[k]).collect();
    let med_mad = if mvec.is_empty() {
        64.0
    } else {
        median_f64(&mut mvec)
    };

    let mut rec_k = 0usize;
    let mut min_rec_mad = 1e9f64;
    for k in 6..=128 {
        if mad[k] < 0.80 * med_mad && eq[k] > (0.08f64).max(2.5 * eq[1])
            && mad[k] < min_rec_mad {
                min_rec_mad = mad[k];
            }
    }
    if min_rec_mad < 1e8 {
        for k in 6..=128 {
            if mad[k] <= min_rec_mad * 1.05 && eq[k] > (0.08f64).max(2.5 * eq[1]) {
                rec_k = k;
                break;
            }
        }
    }

    // 3. Multi-byte record stride-k delta
    if (4..=128).contains(&rec_k) && n >= rec_k * 64 {
        if let Some(lay) = record_layouts(input, rec_k, &mut c2) {
            let mut rec_sp = Spec {
                mode: Mode::RecDelta,
                stride: rec_k as u8,
                ..Default::default()
            };
            let mut total_bits_saved = 0.0f64;
            for &i in lay.chosen() {
                rec_sp.spans[rec_sp.nspans as usize] = lay.cands[i].span;
                rec_sp.nspans += 1;
                total_bits_saved += lay.cands[i].h0g;
            }

            if rec_sp.nspans > 0 {
                let gain_bpb = total_bits_saved / rec_k as f64;
                if gain_bpb >= 0.15 && gain_bpb > best_gain {
                    let tsn = n.min(131072);
                    let mut t1 = Vec::new();
                    let mut t2 = Vec::new();
                    let mut t3 = Vec::new();
                    forward(&input[..tsn], &mut t1, &rec_sp);
                    let mut rec_sh = rec_sp.clone();
                    rec_sh.mode = Mode::RecDelSh;
                    forward(&input[..tsn], &mut t2, &rec_sh);
                    let mut h1_best = calc_h1(&t1, &mut c2);
                    let mut chosen_rec = rec_sp.clone();
                    let h1_shuf = calc_h1(&t2, &mut c2);
                    if h1_shuf + 0.10 < h1_best {
                        h1_best = h1_shuf;
                        chosen_rec = rec_sh;
                    }

                    let mut post_h0 = [0.0f64; 128];
                    let mut n_struct = 0usize;
                    let mut n_noise = 0usize;
                    let aligned_tsn = (tsn / rec_k) * rec_k;
                    for (c, h) in post_h0[..rec_k].iter_mut().enumerate() {
                        *h = calc_h0_stride(&t1[..aligned_tsn], c, rec_k, false);
                        if *h >= 7.2 {
                            n_noise += 1;
                        } else {
                            n_struct += 1;
                        }
                    }
                    if n_struct >= 2 && n_noise >= 2 {
                        let mut in_delta = [false; 128];
                        for s in 0..rec_sp.nspans as usize {
                            for j in 0..rec_sp.spans[s].width as usize {
                                in_delta[rec_sp.spans[s].col as usize + j] = true;
                            }
                        }
                        let mut raw_band = [0u8; 128];
                        let mut bcnt = [0usize; 3];
                        for c in 0..rec_k {
                            raw_band[c] = if post_h0[c] >= 7.2 {
                                2
                            } else if in_delta[c]
                                || (c >= 2 && post_h0[c - 1] >= 7.2 && post_h0[c] < 3.5)
                                || (c >= 3
                                    && post_h0[c - 2] >= 7.2
                                    && post_h0[c - 1] < 3.5
                                    && post_h0[c] < 1.0)
                            {
                                0
                            } else {
                                1
                            };
                            bcnt[raw_band[c] as usize] += 1;
                        }
                        let mut bmap = [0u8; 3];
                        let mut nb = 0u8;
                        for b in 0..3 {
                            if bcnt[b] > 0 {
                                bmap[b] = nb;
                                nb += 1;
                            }
                        }
                        if nb >= 2 {
                            let mut rec_b = rec_sp.clone();
                            rec_b.mode = Mode::RecBands;
                            rec_b.nbands = nb;
                            for c in 0..rec_k {
                                rec_b.col_band[c] = bmap[raw_band[c] as usize];
                            }
                            forward(&input[..tsn], &mut t3, &rec_b);
                            let h1_band = calc_h1(&t3, &mut c2);
                            if h1_band + 0.05 < h1_best {
                                chosen_rec = rec_b;
                            }
                        }
                    }
                    best_gain = gain_bpb;
                    best = chosen_rec;
                }
            }
        }
    }

    // 4. General BIJ_SHUF / BIJ_SHUF_DELTA / BIJ_SHUF_XOR / BIJ_XOR_DELTA
    if best.is_identity() {
        let gsn = (n - ac_off).min(65536);
        let gsub = &input[ac_off..ac_off + gsn];
        let gh0 = calc_h0(gsub);
        let gh1 = calc_h1(gsub, &mut c2);
        let mut tmp = Vec::new();

        let mut cand_strides = vec![1u8, 2, 4, 8];
        if (2..=128).contains(&rec_k) && !cand_strides.contains(&(rec_k as u8)) {
            cand_strides.push(rec_k as u8);
        }

        for k in cand_strides {
            if k >= 4 {
                let sp = Spec { mode: Mode::Shuf, stride: k, ..Default::default() };
                forward(gsub, &mut tmp, &sp);
                let gain = gh1 - calc_h1(&tmp, &mut c2);
                if gain >= 0.45 && gain > best_gain {
                    best_gain = gain;
                    best = sp;
                }
            }
            if k >= 2 {
                let sp = Spec { mode: Mode::ShufXor, stride: k, ..Default::default() };
                forward(gsub, &mut tmp, &sp);
                let g0 = gh0 - calc_h0(&tmp);
                let g1 = gh1 - calc_h1(&tmp, &mut c2);
                let gain = 0.5 * (g0 + g1);
                if g0 >= 0.40 && g1 >= 0.45 && gain > best_gain {
                    best_gain = gain;
                    best = sp;
                }
            }
            {
                let sp = Spec { mode: Mode::ShufDelta, stride: k, ..Default::default() };
                forward(gsub, &mut tmp, &sp);
                let g0 = gh0 - calc_h0(&tmp);
                let g1 = gh1 - calc_h1(&tmp, &mut c2);
                let gain = 0.5 * (g0 + g1);
                if g0 >= 0.45 && g1 >= 0.45 && gain > best_gain {
                    best_gain = gain;
                    best = sp;
                }
            }
            {
                let sp = Spec { mode: Mode::XorDelta, stride: k, ..Default::default() };
                forward(gsub, &mut tmp, &sp);
                let g0 = gh0 - calc_h0(&tmp);
                let g1 = gh1 - calc_h1(&tmp, &mut c2);
                let gain = 0.5 * (g0 + g1);
                if g0 >= 0.45 && g1 >= 0.45 && gain > best_gain {
                    best_gain = gain;
                    best = sp;
                }
            }
        }
        if !best.is_identity() && n >= 262144 {
            let off2 = (n * 3) / 4;
            let sn2 = (n - off2).min(65536);
            let h1_raw2 = calc_h1(&input[off2..off2 + sn2], &mut c2);
            forward(&input[off2..off2 + sn2], &mut tmp, &best);
            let h1_tr2 = calc_h1(&tmp, &mut c2);
            if h1_raw2 - h1_tr2 < 0.25 {
                best = Spec::default();
            }
        }
    }

    best
}

#[cfg(feature = "encode")]
pub fn encode(p: &[u8], out: &mut Vec<u8>, allow_bcj: bool) -> bool {
    encode_with(p, out, allow_bcj, true)
}

#[cfg(feature = "encode")]
pub fn encode_with(
    p: &[u8],
    out: &mut Vec<u8>,
    allow_bcj: bool,
    allow_adaptive_pred16: bool,
) -> bool {
    let sp = auto_select_with(p, allow_bcj, allow_adaptive_pred16);
    if sp.is_identity() {
        return false;
    }
    let mut body = Vec::new();
    forward(p, &mut body, &sp);
    out.clear();
    out.reserve(body.len() + 64);
    out.push(b'B');
    out.push(b'J');
    sp.serialize(out);
    out.extend_from_slice(&body);
    true
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    if p.len() < 3 || p[0] != b'B' || p[1] != b'J' {
        return false;
    }
    let (sp, used) = match Spec::deserialize(&p[2..]) {
        Some(v) => v,
        None => return false,
    };
    // The inverse keeps the length.
    let input = &p[2 + used..];
    if input.len() > max_out {
        return false;
    }
    inverse(input, out, &sp);
    true
}

/// [`decode`] into a slice that has the length of the original. A stream of another length is refused.
pub fn decode_to_slice(p: &[u8], out: &mut [u8]) -> bool {
    let Some((sp, used)) = p.strip_prefix(b"BJ").and_then(Spec::deserialize) else {
        return false;
    };
    // The inverse keeps the length.
    let input = &p[2 + used..];
    if input.len() != out.len() {
        return false;
    }
    inverse_to_slice(input, out, &sp);
    true
}

/// Zero-full-allocation streaming verification that `decode(p)` equals `want`.
pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    if p.len() < 3 || p[0] != b'B' || p[1] != b'J' {
        return false;
    }
    let (sp, used) = match Spec::deserialize(&p[2..]) {
        Some(v) => v,
        None => return false,
    };
    let input = &p[2 + used..];
    let n = input.len();
    if n != want.len() {
        return false;
    }
    if n == 0 {
        return true;
    }

    match sp.mode {
        Mode::None => input == want,
        Mode::Shuf => {
            let k = sp.stride as usize;
            let offs = shuf_col_offsets(n, k);
            let nrec = n / k;
            let mut r0 = 0usize;
            while r0 < nrec {
                let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
                for c in 0..k {
                    let s = &input[offs[c] + r0..offs[c] + r1];
                    let mut pos = r0 * k + c;
                    for &b in s {
                        if want[pos] != b {
                            return false;
                        }
                        pos += k;
                    }
                }
                r0 = r1;
            }
            for c in 0..(n - nrec * k) {
                if want[nrec * k + c] != input[offs[c] + nrec] {
                    return false;
                }
            }
            true
        }
        Mode::ShufDelta => {
            let k = sp.stride as usize;
            let offs = shuf_col_offsets(n, k);
            let nrec = n / k;
            let mut acc = [0u8; 128];
            let mut r0 = 0usize;
            while r0 < nrec {
                let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
                for c in 0..k {
                    let mut a = acc[c];
                    let s = &input[offs[c] + r0..offs[c] + r1];
                    let mut pos = r0 * k + c;
                    for &b in s {
                        a = a.wrapping_add(b);
                        if want[pos] != a {
                            return false;
                        }
                        pos += k;
                    }
                    acc[c] = a;
                }
                r0 = r1;
            }
            for c in 0..(n - nrec * k) {
                if want[nrec * k + c] != acc[c].wrapping_add(input[offs[c] + nrec]) {
                    return false;
                }
            }
            true
        }
        Mode::ShufXor => {
            let k = sp.stride as usize;
            let offs = shuf_col_offsets(n, k);
            let nrec = n / k;
            let mut acc = [0u8; 128];
            let mut r0 = 0usize;
            while r0 < nrec {
                let r1 = (r0 + SHUF_TILE_RECS).min(nrec);
                for c in 0..k {
                    let mut a = acc[c];
                    let s = &input[offs[c] + r0..offs[c] + r1];
                    let mut pos = r0 * k + c;
                    for &b in s {
                        a ^= b;
                        if want[pos] != a {
                            return false;
                        }
                        pos += k;
                    }
                    acc[c] = a;
                }
                r0 = r1;
            }
            for c in 0..(n - nrec * k) {
                if want[nrec * k + c] != (acc[c] ^ input[offs[c] + nrec]) {
                    return false;
                }
            }
            true
        }
        Mode::XorDelta => {
            let k = sp.stride as usize;
            let head = n.min(k);
            if input[..head] != want[..head] {
                return false;
            }
            for i in k..n {
                if (input[i] ^ want[i - k]) != want[i] {
                    return false;
                }
            }
            true
        }
        Mode::RecDelta | Mode::RecDelSh | Mode::RecBands => {
            let k = sp.stride as usize;
            let nrec = n / k;
            let offs = shuf_col_offsets(n, k);
            let mut bcols = [[0usize; 128]; 4];
            let mut bcnt = [0usize; 4];
            let mut boff = [0usize; 4];
            if sp.mode == Mode::RecBands {
                for (c, &band) in sp.col_band[..k].iter().enumerate() {
                    let b = band as usize;
                    bcols[b][bcnt[b]] = c;
                    bcnt[b] += 1;
                }
                let mut cur = 0usize;
                for b in 0..sp.nbands as usize {
                    boff[b] = cur;
                    cur += bcnt[b] * nrec;
                }
            }
            let mut rec = [0u8; 128];
            let mut prev = [0u64; 16];
            for r in 0..nrec {
                match sp.mode {
                    Mode::RecDelta => {
                        rec[..k].copy_from_slice(&input[r * k..(r + 1) * k]);
                    }
                    Mode::RecDelSh => {
                        for c in 0..k {
                            rec[c] = input[offs[c] + r];
                        }
                    }
                    Mode::RecBands => {
                        for b in 0..sp.nbands as usize {
                            let nc = bcnt[b];
                            let src_row = &input[boff[b] + r * nc..boff[b] + (r + 1) * nc];
                            for j in 0..nc {
                                rec[bcols[b][j]] = src_row[j];
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if r == 0 {
                    for s in 0..sp.nspans as usize {
                        let col = sp.spans[s].col as usize;
                        let w = sp.spans[s].width as usize;
                        prev[s] = read_uint(&rec[col..], w, sp.spans[s].be);
                    }
                } else {
                    for s in 0..sp.nspans as usize {
                        let col = sp.spans[s].col as usize;
                        let w = sp.spans[s].width as usize;
                        let be = sp.spans[s].be;
                        let zz = sp.spans[s].zz;
                        let m = mask_for_width(w);
                        let mut diff = read_uint(&rec[col..], w, be);
                        if zz {
                            diff = zigzag_dec(diff, w);
                        }
                        let cur = prev[s].wrapping_add(diff) & m;
                        write_uint(&mut rec[col..], cur, w, be);
                        prev[s] = cur;
                    }
                }
                if rec[..k] != want[r * k..(r + 1) * k] {
                    return false;
                }
            }
            let rem = n - nrec * k;
            if rem > 0 {
                match sp.mode {
                    Mode::RecDelta => {
                        if input[nrec * k..n] != want[nrec * k..n] {
                            return false;
                        }
                    }
                    Mode::RecDelSh => {
                        for c in 0..rem {
                            if input[offs[c] + nrec] != want[nrec * k + c] {
                                return false;
                            }
                        }
                    }
                    Mode::RecBands => {
                        let tail_start = nrec * k;
                        if input[tail_start..n] != want[tail_start..n] {
                            return false;
                        }
                    }
                    _ => unreachable!(),
                }
            }
            true
        }
        Mode::Pred2d16 => pred2d16_fixed_impl::<2>(input, &mut [], want, &sp),
        Mode::Pred2d8 => {
            let ch = ch_from_flags8(sp.flags2d);
            let stride_row = sp.width2d as usize * ch;
            let zz = (sp.flags2d & 4) != 0;
            let shuf = (sp.flags2d & 8) != 0;
            let use_med = (sp.flags2d & 16) != 0;
            let npix = n / ch;
            let used_n = npix * ch;
            for px in 0..npix {
                let base = px * ch;
                for c in 0..ch {
                    let i = base + c;
                    let mut res = if shuf && ch > 1 {
                        input[c * npix + px]
                    } else {
                        input[i]
                    };
                    if zz {
                        res = zz8_dec(res);
                    }
                    let pred = if i >= ch {
                        let wl = want[i - ch] as i32;
                        if i < stride_row {
                            wl
                        } else {
                            let nl = want[i - stride_row] as i32;
                            let nw = if i >= stride_row + ch { want[i - stride_row - ch] as i32 } else { nl };
                            if use_med { med3(wl, nl, nw) } else { (wl + nl) >> 1 }
                        }
                    } else {
                        0
                    };
                    if (pred as u8).wrapping_add(res) != want[i] {
                        return false;
                    }
                }
            }
            input[used_n..n] == want[used_n..n]
        }
        Mode::BcjX86 => {
            if n < 5 {
                return input == want;
            }
            let mut w = [input[n - 4], input[n - 3], input[n - 2], input[n - 1]];
            for i in (0..=n - 5).rev() {
                let op = input[i];
                if (op == 0xE8 || op == 0xE9) && (w[3] == 0x00 || w[3] == 0xFF) {
                    let mut v = (w[0] as u32) | ((w[1] as u32) << 8) | ((w[2] as u32) << 16);
                    v = v.wrapping_sub(i as u32) & 0xFF_FFFF;
                    w[0] = (v & 255) as u8;
                    w[1] = ((v >> 8) & 255) as u8;
                    w[2] = ((v >> 16) & 255) as u8;
                }
                if w[3] != want[i + 4] {
                    return false;
                }
                w = [op, w[0], w[1], w[2]];
            }
            w == want[..4]
        }
        Mode::BcjArm64 => {
            let mut i = 0;
            while i + 4 <= n {
                let mut inst = u32::from_le_bytes([input[i], input[i + 1], input[i + 2], input[i + 3]]);
                if (inst & 0x7C00_0000) == 0x1400_0000 {
                    let imm = inst.wrapping_sub((i >> 2) as u32) & 0x03FF_FFFF;
                    inst = (inst & 0xFC00_0000) | imm;
                }
                if inst.to_le_bytes() != want[i..i + 4] {
                    return false;
                }
                i += 4;
            }
            input[i..n] == want[i..n]
        }
        Mode::Pred2d16Nlms => pred2d16_nlms_impl::<2>(input, &mut [], want, &sp),
        Mode::Pred2d16Calic => pred2d16_calic_impl::<2>(input, &mut [], want, &sp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn random_bytes(n: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..n).map(|_| (xorshift(&mut s) >> 24) as u8).collect()
    }

    /// 16-byte records: a u32 LE counter (steps 1..=3), a u32 LE random walk (steps -2..=2),
    /// then 8 random bytes. One 8-byte delta over both fields scores higher than either 4-byte
    /// field alone, but less than the two together (the walk wants zigzag, the u64 diff cannot).
    fn trap_records(nrec: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut a: u32 = 0x1000;
        let mut b: u32 = 1 << 20;
        let mut out = Vec::with_capacity(nrec * 16);
        for _ in 0..nrec {
            let r = xorshift(&mut s);
            a = a.wrapping_add(1 + (r % 3) as u32);
            b = b.wrapping_add(((r >> 8) % 5) as u32).wrapping_sub(2);
            out.extend_from_slice(&a.to_le_bytes());
            out.extend_from_slice(&b.to_le_bytes());
            out.extend_from_slice(&xorshift(&mut s).to_le_bytes());
        }
        out
    }

    /// Bytes produced by uz-kernels' binary arithmetic coder under an adaptive order-0 model per
    /// record column (bitwise tree, 16-bit probabilities, rate 1/16).
    fn coded_bytes(data: &[u8], k: usize) -> usize {
        let mut out = Vec::new();
        let mut probs = vec![32768u32; k * 256];
        {
            let mut enc = uz_kernels::coder::Encoder::new(&mut out);
            for (i, &b) in data.iter().enumerate() {
                let base = (i % k) * 256;
                let mut node = 1usize;
                for bi in (0..8).rev() {
                    let bit = ((b >> bi) & 1) as usize;
                    let p = &mut probs[base + node];
                    enc.encode(bit as i32, (*p).clamp(64, 65472));
                    if bit == 1 {
                        *p += (65536 - *p) >> 4;
                    } else {
                        *p -= *p >> 4;
                    }
                    node = node * 2 + bit;
                }
            }
            enc.flush();
        }
        out.len()
    }

    fn rec_spec(k: usize, spans: &[Span]) -> Spec {
        let mut sp = Spec { mode: Mode::RecDelta, stride: k as u8, ..Default::default() };
        sp.spans[..spans.len()].copy_from_slice(spans);
        sp.nspans = spans.len() as u8;
        sp
    }

    fn spans_of(lay: &RecLayouts, idx: &[usize]) -> Vec<Span> {
        idx.iter().map(|&i| lay.cands[i].span).collect()
    }

    fn sorted_cols(spans: &[Span]) -> Vec<(u8, u8)> {
        let mut v: Vec<(u8, u8)> = spans.iter().map(|s| (s.col, s.width)).collect();
        v.sort_unstable();
        v
    }

    fn roundtrip(data: &[u8]) {
        let mut enc = Vec::new();
        if encode(data, &mut enc, false) {
            let mut dec = Vec::new();
            assert!(decode(&enc, &mut dec));
            assert!(dec == data, "decode mismatch");
            assert!(decodes_to(&enc, data));
        }
    }

    fn brute_best(cands: &[SpanCand], pen: f64, cap: usize) -> f64 {
        fn go(cands: &[SpanCand], pen: f64, cap: usize, i: usize, used: u128, cnt: usize, val: f64) -> f64 {
            if i == cands.len() {
                return val;
            }
            let mut best = go(cands, pen, cap, i + 1, used, cnt, val);
            if cnt < cap && used & cands[i].mask() == 0 {
                let v = go(cands, pen, cap, i + 1, used | cands[i].mask(), cnt + 1, val + cands[i].score - pen);
                best = best.max(v);
            }
            best
        }
        go(cands, pen, cap, 0, 0, 0, 0.0)
    }

    #[test]
    fn stream_mode_and_record_or_image_predicate() {
        assert_eq!(stream_mode(b""), None);
        assert_eq!(stream_mode(b"BJ"), None);
        assert_eq!(stream_mode(b"XX\x01"), None);
        assert_eq!(stream_mode(b"BJ\xff"), None);

        for mode in [Mode::None, Mode::BcjX86, Mode::BcjArm64] {
            let hdr = [b'B', b'J', mode as u8];
            assert_eq!(stream_mode(&hdr), Some(mode));
            assert!(!mode.is_record_or_image(), "{mode:?}");
        }
        for mode in [
            Mode::Shuf,
            Mode::ShufDelta,
            Mode::XorDelta,
            Mode::RecDelta,
            Mode::Pred2d16,
            Mode::ShufXor,
            Mode::Pred2d8,
            Mode::RecDelSh,
            Mode::Pred2d16Nlms,
            Mode::RecBands,
            Mode::Pred2d16Calic,
        ] {
            let hdr = [b'B', b'J', mode as u8];
            assert_eq!(stream_mode(&hdr), Some(mode));
            assert!(mode.is_record_or_image(), "{mode:?}");
        }
    }

    #[test]
    fn span_dp_matches_exhaustive_search() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for trial in 0..300 {
            let k = 4 + (trial % 9); // strides 4..=12
            let mut cands = Vec::new();
            for w in [8usize, 4, 2, 1] {
                if w > k {
                    continue;
                }
                for col in 0..=k - w {
                    if (w >= 4 && col & 1 != 0) || xorshift(&mut s) % 10 < 4 {
                        continue;
                    }
                    let score = (xorshift(&mut s) % 4000) as f64 / 100.0;
                    let span = Span { col: col as u8, width: w as u8, be: false, zz: false };
                    cands.push(SpanCand { span, score, h0g: score });
                }
            }
            let pen = [0.0, 0.5, 7.5][trial % 3];
            let cap = [1usize, 2, 3, 16][(trial / 3) % 4];
            let (val, picked) = dp_spans(&cands, k, pen, cap);
            let want = brute_best(&cands, pen, cap);
            assert!((val - want).abs() < 1e-9, "trial {trial}: dp {val} vs brute {want}");
            // The returned layout is feasible and worth exactly the reported optimum.
            assert!(picked.len() <= cap);
            let mut used = 0u128;
            let mut sum = 0.0;
            for &i in &picked {
                assert_eq!(used & cands[i].mask(), 0, "overlapping fields");
                used |= cands[i].mask();
                sum += cands[i].score - pen;
            }
            assert!((sum - val).abs() < 1e-9);
            // The DP never does worse than the greedy pick on the same objective.
            let g: f64 = greedy_spans(&cands, cap).iter().map(|&i| cands[i].score - pen).filter(|&v| v > 0.0).sum();
            assert!(val + 1e-9 >= g);
        }
    }

    #[test]
    fn span_dp_honours_cap_and_header_penalty() {
        let mk = |col: u8, score: f64| SpanCand { span: Span { col, width: 1, be: false, zz: false }, score, h0g: score };
        // 20 disjoint one-byte fields, all worth taking: the cap keeps the 16 best.
        let cands: Vec<SpanCand> = (0..20).map(|c| mk(c, 10.0 + c as f64)).collect();
        let (_, picked) = dp_spans(&cands, 20, 0.0, MAX_SPANS);
        assert_eq!(picked.len(), 16);
        assert_eq!(picked.iter().map(|&i| cands[i].span.col).min(), Some(4));
        assert_eq!(greedy_spans(&cands, MAX_SPANS).len(), 16);
        // A field worth less than its header is dropped; one worth more is kept.
        let cands = vec![mk(0, 2.9), mk(1, 3.1)];
        let (val, picked) = dp_spans(&cands, 2, 3.0, MAX_SPANS);
        assert_eq!(picked, vec![1]);
        assert!((val - 0.1).abs() < 1e-9);
        let (val, picked) = dp_spans(&cands, 2, 4.0, MAX_SPANS);
        assert!(picked.is_empty() && val == 0.0);
    }

    #[test]
    fn span_dp_beats_greedy_trap_on_proxy_and_coded_bytes() {
        let data = trap_records(40_000, 7);
        let k = 16;
        let mut c2 = Vec::new();
        let lay = record_layouts(&data, k, &mut c2).expect("hot columns");
        let greedy = spans_of(&lay, &lay.greedy);
        let dp = spans_of(&lay, &lay.dp);
        // Greedy commits to one 8-byte field over both values; the DP splits them.
        assert!(greedy.iter().any(|s| s.col == 0 && s.width == 8), "greedy {greedy:?}");
        assert!(dp.iter().all(|s| s.col >= 4 || s.col + s.width <= 4), "dp {dp:?}");
        assert!(lay.use_dp, "held-out check should accept the DP layout");
        let pen = SPAN_HEADER_BITS / (data.len() / k) as f64;
        let gv: f64 = lay.greedy.iter().map(|&i| lay.cands[i].score - pen).sum();
        let dv: f64 = lay.dp.iter().map(|&i| lay.cands[i].score - pen).sum();
        assert!(dv > gv, "dp proxy {dv} <= greedy {gv}");

        // Held-out entropy proxy and real coded bytes over the whole input both prefer the DP.
        let hold = holdout_sample(&data, k, 8192).unwrap();
        let mut tmp = Vec::new();
        let cost_g = layout_cost(hold, k, &greedy, &mut tmp, &mut c2);
        let cost_d = layout_cost(hold, k, &dp, &mut tmp, &mut c2);
        assert!(cost_d < cost_g, "held-out cost dp {cost_d} vs greedy {cost_g}");
        let mut tg = Vec::new();
        let mut td = Vec::new();
        forward(&data, &mut tg, &rec_spec(k, &greedy));
        forward(&data, &mut td, &rec_spec(k, &dp));
        let (bg, bd) = (coded_bytes(&tg, k), coded_bytes(&td, k));
        assert!(bd < bg, "coded bytes dp {bd} vs greedy {bg}");

        // auto_select carries the DP layout end to end, and the stream decodes exactly.
        let sp = auto_select(&data, false);
        assert!(matches!(sp.mode, Mode::RecDelta | Mode::RecDelSh | Mode::RecBands), "{:?}", sp.mode);
        assert_eq!(sp.stride as usize, k);
        assert_eq!(sorted_cols(&sp.spans[..sp.nspans as usize]), sorted_cols(&dp));
        roundtrip(&data);
    }

    #[test]
    fn span_layout_respects_cap_on_many_fields() {
        // 64-byte records of 32 (random byte, counter byte) pairs: 32 disjoint useful one-byte
        // fields, twice the wire format's span limit.
        let mut s = 11u64;
        let mut ctr = [0u8; 32];
        let mut data = Vec::new();
        for _ in 0..20_000 {
            for (f, c) in ctr.iter_mut().enumerate() {
                *c = c.wrapping_add(1 + ((xorshift(&mut s) >> (f % 7)) % 3) as u8);
                data.push((xorshift(&mut s) >> 16) as u8);
                data.push(*c);
            }
        }
        let mut c2 = Vec::new();
        let lay = record_layouts(&data, 64, &mut c2).unwrap();
        let singles = lay.cands.iter().filter(|c| c.span.width == 1).count();
        assert!(singles >= 32, "{singles} one-byte fields");
        assert!(lay.greedy.len() <= MAX_SPANS && lay.dp.len() <= MAX_SPANS);
        assert_eq!(dp_spans(&lay.cands, 64, 0.0, 64).1.len(), lay.dp.len(), "cap is clamped to 16");
        let value = |idx: &[usize]| idx.iter().map(|&i| lay.cands[i].score).sum::<f64>();
        assert!(value(&lay.dp) + 1e-9 >= value(&lay.greedy));
        let sp = auto_select(&data, false);
        assert!(sp.nspans as usize <= MAX_SPANS);
        roundtrip(&data);
    }

    #[test]
    fn span_layout_never_triggers_on_random_or_noise_records() {
        for seed in 1..=4u64 {
            let data = random_bytes(1 << 20, seed);
            assert!(auto_select(&data, true).is_identity(), "seed {seed}");
            let mut c2 = Vec::new();
            for k in [6usize, 16, 28, 64] {
                if let Some(lay) = record_layouts(&data, k, &mut c2) {
                    assert!(lay.chosen().is_empty(), "seed {seed} k {k}");
                }
            }
        }
    }

    #[test]
    fn span_layout_is_deterministic() {
        let data = trap_records(30_000, 3);
        let mut c2 = Vec::new();
        let a = record_layouts(&data, 16, &mut c2).unwrap();
        let b = record_layouts(&data, 16, &mut c2).unwrap();
        assert_eq!((a.greedy.clone(), a.dp.clone(), a.use_dp), (b.greedy, b.dp, b.use_dp));
        let (mut ea, mut eb) = (Vec::new(), Vec::new());
        assert!(encode(&data, &mut ea, false));
        assert!(encode(&data, &mut eb, false));
        assert!(ea == eb);
        // Short inputs without held-out records keep the greedy layout.
        let short = trap_records(8192 + 100, 3);
        let lay = record_layouts(&short, 16, &mut c2).unwrap();
        assert!(!lay.use_dp);
        roundtrip(&short);
    }

    #[test]
    fn test_exact_f64_reciprocal_div_calic_and_nlms() {
        const CALIC_EPS: f64 = 1.0 + 1.0 / ((1u64 << 38) as f64);
        for d in [64u64, 65, 127, 256, 1024, 100_003, 1_000_007, 234_766_414] {
            let scale_pos = (255 * 819) as f64 * (CALIC_EPS / d as f64);
            let scale_neg = (-255 * 819) as f64 * (CALIC_EPS / d as f64);
            for f in [-4095i32, -4094, -1000, -1, 0, 1, 1000, 4094, 4095] {
                assert_eq!((f as f64 * scale_pos) as i32, ((255i64 * 819 * f as i64) / d as i64) as i32);
                assert_eq!((f as f64 * scale_neg) as i32, ((-255i64 * 819 * f as i64) / d as i64) as i32);
            }
            // Exact multiples and q*d +/- 1 boundary points for CALIC range
            for q in [1i64, 2, 7, 100, 10_000, 1_000_000] {
                for off in [-1i64, 0, 1] {
                    let num = q * d as i64 + off;
                    if num.abs() <= 855_220_275 {
                        let s = CALIC_EPS / d as f64;
                        assert_eq!((num as f64 * s) as i32, (num / d as i64) as i32);
                        assert_eq!(((-num) as f64 * s) as i32, ((-num) / d as i64) as i32);
                    }
                }
            }
        }
        const NLMS_EPS: f64 = 1.0 + 1.0 / ((1u64 << 40) as f64);
        for d in [256u64, 257, 4096, 1_000_003, 34_358_689_800] {
            let s = NLMS_EPS / d as f64;
            for q in [1i64, 2, 13, 1000, 100_000] {
                for off in [-1i64, 0, 1] {
                    let num = q * d as i64 + off;
                    if num.abs() <= 4_294_901_760 {
                        assert_eq!((num as f64 * s) as i32, (num / d as i64) as i32);
                        assert_eq!(((-num) as f64 * s) as i32, ((-num) / d as i64) as i32);
                    }
                }
            }
        }
    }

    /// 16-bit test images: flat, extreme, alternating, noise, a noisy gradient like a medical
    /// scan, and steep edges that drive the gap branches and large weights.
    fn image16(kind: usize, npix: usize, w: usize, be: bool, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let mut out = Vec::with_capacity(npix * 2 + 1);
        for i in 0..npix {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let r = xorshift(&mut s);
            let v = match kind {
                0 => 0,
                1 => 65535,
                2 => if i & 1 == 0 { 0 } else { 65535 },
                3 => if (x + y) & 1 == 0 { 65535 } else { 0 },
                4 => (r >> 20) as i64 & 0xffff,
                5 => 1000 + x * 3 + y * 5 + ((r >> 20) % 9) as i64 - 4,
                6 => 30000 + (x * x + y * y) / 7 % 9000 + ((r >> 20) % 200) as i64,
                7 => if (x / 5 + y / 3) & 1 == 0 { 12 } else { 4000 + ((r >> 20) % 30) as i64 },
                _ => (x % 3) * 20000 + (y % 2) * 5000 + ((r >> 20) & 1) as i64,
            } as u16;
            out.extend_from_slice(&if be { v.to_be_bytes() } else { v.to_le_bytes() });
        }
        out
    }

    type PredFn = fn(&[u8], &mut [u8], &[u8], &Spec) -> bool;

    /// `[encode, decode, check]` of a predictor against the scalar reference, on one image.
    fn check_pred16(new: [PredFn; 3], old: [PredFn; 3], data: &[u8], sp: &Spec, what: &str) {
        let n = data.len();
        let (mut a, mut b) = (vec![0xA5u8; n], vec![0x5Au8; n]);
        assert!(old[0](data, &mut a, &[], sp) && new[0](data, &mut b, &[], sp));
        assert!(a == b, "encode {what}");
        b.fill(0x5A);
        assert!(new[1](&a, &mut b, &[], sp));
        assert!(b == data, "decode {what}");
        // Residuals no encoder wrote must still decode to the same pixels.
        let noise = random_bytes(n, n as u64 * 77 + 5);
        let mut c = vec![0u8; n];
        assert!(old[1](&noise, &mut c, &[], sp) && new[1](&noise, &mut b, &[], sp));
        assert!(b == c, "decode noise {what}");
        assert!(new[2](&a, &mut [], data, sp), "check {what}");
        assert!(new[2](&noise, &mut [], &c, sp), "check noise {what}");
        if n == 0 {
            return;
        }
        // One flipped bit anywhere, in the pixels or in the residuals, must be seen.
        let w = sp.width2d as usize;
        for at in [0, 1, 2 * w - 1, 2 * w, 4 * w + 1, 6 * w, 6 * w + 1, n / 2, n + n % 2 - 2, n - 1] {
            let at = at.min(n - 1);
            for bit in [1u8, 0x80] {
                let mut bad = data.to_vec();
                bad[at] ^= bit;
                assert!(!old[2](&a, &mut [], &bad, sp) && !new[2](&a, &mut [], &bad, sp), "want {at} {what}");
                let mut bad = a.clone();
                bad[at] ^= bit;
                assert!(!old[2](&bad, &mut [], data, sp) && !new[2](&bad, &mut [], data, sp), "res {at} {what}");
            }
        }
    }

    const PRED16_WIDTHS: [usize; 11] = [1, 2, 3, 4, 7, 8, 9, 16, 33, 256, 512];

    fn pred16_sizes(w: usize) -> [usize; 9] {
        // Bytes: empty, below one pixel, inside and around the three prologue rows, then long.
        [0, 1, 3, 2 * w + 2, 4 * w + 3, 6 * w - 2, 6 * w + 3, 14 * w + 1, 40 * w + 4000]
    }

    #[test]
    fn pred2d16_fixed_simd_matches_scalar() {
        let new: [PredFn; 3] = [
            pred2d16_fixed_impl::<0>,
            pred2d16_fixed_impl::<1>,
            pred2d16_fixed_impl::<2>,
        ];
        let old: [PredFn; 3] = [
            pred2d16_fixed_scalar::<0>,
            pred2d16_fixed_scalar::<1>,
            pred2d16_fixed_scalar::<2>,
        ];
        for w in [1usize, 2, 8, 9, 10, 16, 17, 33, 256, 512] {
            for n in pred16_sizes(w) {
                for img_kind in [0usize, 3, 4, 5, 7, 8] {
                    // Test all 32 valid flags2d combinations: be (bit 0), zz (bit 1),
                    // shuf (bit 2), and all 4 predictor kinds (bits 3..4).
                    for flags in 0u8..32 {
                        let mut data =
                            image16(img_kind, n / 2, w, flags & 1 != 0, (w * 149 + n + flags as usize) as u64);
                        data.resize(n, 0x3C);
                        let sp = Spec {
                            mode: Mode::Pred2d16,
                            width2d: w as u16,
                            flags2d: flags,
                            ..Default::default()
                        };
                        check_pred16(
                            new,
                            old,
                            &data,
                            &sp,
                            &format!("w={w} n={n} img={img_kind} flags={flags:#04x}"),
                        );
                    }
                }
            }
        }
    }

    /// The shortcut for a prediction in range, against the clamp it stands for: around both ends of
    /// the range, and with every kind of residual.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a_residual_added_ahead_of_the_shift_is_the_same() {
        fn check<const SHIFT: u32>() {
            let top = 65_536 << SHIFT;
            let sums = [-(16 * 65_535), -top, -1, 0, 1, top / 2, top - 1, top, top + 1, 26 * 65_535];
            for sum in sums.into_iter().flat_map(|sum| sum - 40..sum + 40) {
                for res in [0u16, 1, 7, 255, 32_767, 32_768, 65_000, 65_534, 65_535] {
                    let want = ((sum >> SHIFT).clamp(0, 65_535) as u16).wrapping_add(res);
                    assert_eq!(unshift_pred::<SHIFT>(sum, res), want, "{sum} >> {SHIFT}, {res}");
                }
            }
        }
        check::<3>();
        check::<4>();
    }

    #[test]
    fn a_slice_takes_what_a_vector_does() {
        let data = image16(5, 5_000, 64, false, 7);
        let spec = |mode| Spec { mode, stride: 2, width2d: 64, ..Default::default() };
        for mode in [Mode::Shuf, Mode::ShufDelta, Mode::Pred2d16, Mode::Pred2d16Calic] {
            let (mut coded, mut body) = (b"BJ".to_vec(), Vec::new());
            spec(mode).serialize(&mut coded);
            forward(&data, &mut body, &spec(mode));
            coded.extend_from_slice(&body);
            let mut out = vec![0xA5; data.len()];
            assert!(decode_to_slice(&coded, &mut out) && out == data, "{mode:?}");
            // Another length, and streams that are none.
            assert!(!decode_to_slice(&coded, &mut out[1..]), "{mode:?}");
            assert!(!decode_to_slice(&coded[..coded.len() - 1], &mut out), "{mode:?}");
            for bad in [&b""[..], b"B", b"BJ", b"XX\0\0\0\0", &[&b"BJ"[..], &[0xFF; 40]].concat()] {
                assert!(!decode_to_slice(bad, &mut out), "{bad:?}");
            }
        }
    }

    #[test]
    fn rec_modes_tiled_inverse_roundtrips_across_tile_boundaries() {
        for mode in [Mode::RecDelta, Mode::RecDelSh, Mode::RecBands] {
            for k in [7usize, 16, 28] {
                for nrec in [0usize, 1, 2, SHUF_TILE_RECS - 1, SHUF_TILE_RECS, SHUF_TILE_RECS + 3, 2 * SHUF_TILE_RECS + 17] {
                    for tail in [0usize, 1, k - 1] {
                        let raw = random_bytes(nrec * k + tail, (k * 977 + nrec * 13 + tail) as u64);
                        let mut sp = Spec {
                            mode,
                            stride: k as u8,
                            nspans: 3,
                            nbands: 3,
                            ..Default::default()
                        };
                        sp.spans[0] = Span { col: 0, width: 1, be: false, zz: true };
                        sp.spans[1] = Span { col: 1, width: 2, be: true, zz: false };
                        sp.spans[2] = Span { col: 3, width: 4, be: (k & 1) == 0, zz: true };
                        for c in 0..k {
                            sp.col_band[c] = (c % 3) as u8;
                        }
                        let mut body = Vec::new();
                        forward(&raw, &mut body, &sp);
                        let mut framed = b"BJ".to_vec();
                        sp.serialize(&mut framed);
                        framed.extend_from_slice(&body);
                        let mut back = Vec::new();
                        assert!(decode(&framed, &mut back), "{mode:?} k={k} nrec={nrec} tail={tail}");
                        assert_eq!(back, raw, "{mode:?} k={k} nrec={nrec} tail={tail}");
                        assert!(decodes_to(&framed, &raw), "{mode:?} k={k} nrec={nrec} tail={tail}");
                    }
                }
            }
        }
    }

    #[test]
    fn calic_simd_matches_scalar() {
        let new: [PredFn; 3] = [pred2d16_calic_impl::<0>, pred2d16_calic_impl::<1>, pred2d16_calic_impl::<2>];
        let old: [PredFn; 3] = [pred2d16_calic_scalar::<0>, pred2d16_calic_scalar::<1>, pred2d16_calic_scalar::<2>];
        for w in PRED16_WIDTHS {
            for n in pred16_sizes(w) {
                for kind in 0..9 {
                    for be in [false, true] {
                        let mut data = image16(kind, n / 2, w, be, (w * 131 + n) as u64);
                        data.resize(n, 0x3C);
                        let sp = Spec { mode: Mode::Pred2d16Calic, width2d: w as u16, flags2d: be as u8, ..Default::default() };
                        check_pred16(new, old, &data, &sp, &format!("w={w} n={n} kind={kind} be={be}"));
                    }
                }
            }
        }
    }

    #[test]
    fn nlms_simd_matches_scalar() {
        let new: [PredFn; 3] = [pred2d16_nlms_impl::<0>, pred2d16_nlms_impl::<1>, pred2d16_nlms_impl::<2>];
        let old: [PredFn; 3] = [pred2d16_nlms_scalar::<0>, pred2d16_nlms_scalar::<1>, pred2d16_nlms_scalar::<2>];
        for w in PRED16_WIDTHS {
            for n in pred16_sizes(w) {
                for kind in 0..9 {
                    // Bit 0: big endian, bits 1-2: 1, 4 or 8 contexts, bit 3: fast rate.
                    for flags in [0u8, 1, 2, 5, 8, 11, 12] {
                        let mut data = image16(kind, n / 2, w, flags & 1 != 0, (w * 137 + n) as u64);
                        data.resize(n, 0x3C);
                        let sp = Spec { mode: Mode::Pred2d16Nlms, width2d: w as u16, flags2d: flags, ..Default::default() };
                        check_pred16(new, old, &data, &sp, &format!("w={w} n={n} kind={kind} flags={flags}"));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn add_weights_matches_i32_clamp() {
        use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_storeu_si128};
        #[target_feature(enable = "avx2")]
        fn run(w: [i32; 8], d: [i32; 8]) -> [i32; 8] {
            let over = w.map(|w| -((w == 32768) as i16));
            let lw: [i16; 8] = std::array::from_fn(|k| (w[k] + over[k] as i32) as i16);
            let d = d.map(|d| d as i16);
            let (mut a, mut b) = ([0i16; 8], [0i16; 8]);
            // SAFETY: every array is 16 bytes; loadu and storeu need no alignment.
            unsafe {
                let load = |p: &[i16; 8]| _mm_loadu_si128(p.as_ptr().cast());
                let (x, y) = add_weights(load(&lw), load(&over), load(&d));
                _mm_storeu_si128(a.as_mut_ptr().cast::<__m128i>(), x);
                _mm_storeu_si128(b.as_mut_ptr().cast::<__m128i>(), y);
            }
            for k in 0..8 {
                assert!(b[k] == 0 || (b[k] == -1 && a[k] == 32767));
            }
            std::array::from_fn(|k| a[k] as i32 - b[k] as i32)
        }
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // Every weight, with every kind of step a pixel can cause (below 13_053 in magnitude).
        for w0 in (-32768..=32768i32).step_by(8) {
            let w: [i32; 8] = std::array::from_fn(|k| (w0 + k as i32).min(32768));
            for d0 in [-13_053, -13_000, -4096, -257, -9, -8, -4, -1, 0, 1, 2, 5, 9, 255, 4095, 12_999, 13_045] {
                for flip in [false, true] {
                    let d: [i32; 8] = std::array::from_fn(|k| d0 + if flip { 7 - k as i32 } else { k as i32 });
                    let want: [i32; 8] = std::array::from_fn(|k| (w[k] + d[k]).clamp(-32768, 32768));
                    // SAFETY: AVX2 was detected above.
                    assert_eq!(unsafe { run(w, d) }, want, "w={w:?} d={d:?}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn norm_reciprocal_truncates_like_i64() {
        let mut s = 0x1234_5678_9ABC_DEFu64;
        // CALIC, then NLMS: k, s, largest |e|, largest |f|, constant and largest norm.
        for (k, sh, emax, fmax, lo, hi) in [
            (819i64, 38u32, 255i64, 4095i64, 64i64, 64 + 14 * 4095 * 4095),
            (64, 40, 512, 65535, 256, 256 + 8 * 65535 * 65535),
            (128, 40, 512, 65535, 256, 256 + 8 * 65535 * 65535),
        ] {
            for t in 0..400_000u64 {
                let r = xorshift(&mut s);
                let e = 1 + (r % emax as u64) as i64;
                let f = 1 + ((r >> 20) % fmax as u64) as i64;
                let u = e * k * f;
                // Divisors that put the quotient on, just above or just below an integer.
                let q = 1 + (xorshift(&mut s) % (u / lo + 1) as u64) as i64;
                let norm = if t % 4 == 0 { lo + (r >> 13) as i64 % (hi - lo + 1) } else { u / q + (t % 4) as i64 - 2 };
                let recip = norm_reciprocal(k as f64, sh, norm.clamp(lo, hi) as f64);
                for (e, f) in [(e, f), (-e, f), (e, -f), (-e, -f), (0, f), (e, 0)] {
                    let got = (f as f64 * recip * e as f64) as i64;
                    assert_eq!(got, e * k * f / norm.clamp(lo, hi), "e={e} f={f} norm={norm}");
                }
            }
        }
    }
    /// Residual bytes are part of the archive format: pin them for both predictors.
    #[test]
    fn pred16_streams_are_frozen() {
        let fnv = |h: u64, p: &[u8]| p.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        for (mode, flags, want) in PRED16_GOLDEN {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for w in [16usize, 100, 512] {
                for kind in 0..9 {
                    let data = image16(kind, 20_000, w, flags & 1 != 0, 9 + w as u64);
                    let mut out = Vec::new();
                    forward(&data, &mut out, &Spec { mode, width2d: w as u16, flags2d: flags, ..Default::default() });
                    h = fnv(h, &out);
                }
            }
            assert_eq!(h, want, "{mode:?} flags={flags} got {h:#018x}");
        }
    }

    const PRED16_GOLDEN: [(Mode, u8, u64); 5] = [
        (Mode::Pred2d16Calic, 0, 0x0263_5e4f_e78a_5384),
        (Mode::Pred2d16Calic, 1, 0x0263_5e4f_e78a_5384),
        (Mode::Pred2d16Nlms, 0, 0x69ac_c267_c489_a6c0),
        (Mode::Pred2d16Nlms, 3, 0x92f4_3c38_19d6_3848),
        (Mode::Pred2d16Nlms, 12, 0x36fa_fa8e_0161_a7bf),
    ];
}

/// The x86 branch filter must match the plain byte-by-byte scan on every input: it is part of the
/// archive format, and a rewritten operand can create or destroy the opcodes that follow it.
#[cfg(test)]
mod bcj_x86_tests {
    use super::*;

    /// One byte-by-byte step: moves the 24-bit operand at `p + 1` by `delta` when the byte after it
    /// is `0x00` or `0xFF`.
    fn reference_step(buf: &mut [u8], p: usize, delta: u32) {
        if (buf[p] == 0xE8 || buf[p] == 0xE9) && (buf[p + 4] == 0x00 || buf[p + 4] == 0xFF) {
            let v = u32::from(buf[p + 1]) | (u32::from(buf[p + 2]) << 8) | (u32::from(buf[p + 3]) << 16);
            let v = v.wrapping_add(delta) & 0x00FF_FFFF;
            buf[p + 1] = v as u8;
            buf[p + 2] = (v >> 8) as u8;
            buf[p + 3] = (v >> 16) as u8;
        }
    }

    fn reference_forward(buf: &mut [u8]) {
        for p in 0..buf.len().saturating_sub(4) {
            reference_step(buf, p, p as u32);
        }
    }

    fn reference_inverse(buf: &mut [u8]) {
        for p in (0..buf.len().saturating_sub(4)).rev() {
            reference_step(buf, p, (p as u32).wrapping_neg());
        }
    }

    type Filter = fn(&mut [u8]);

    /// Every build of the filter that this binary can run: name, forward, inverse.
    fn variants() -> Vec<(&'static str, Filter, Filter)> {
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut all = vec![("public", bcj_x86_forward_inplace as Filter, bcj_x86_inverse_inplace as Filter)];
        // With AVX2 in the build, `public` is the AVX2 path and this is the only run of the SSE2 one.
        #[cfg(target_arch = "x86_64")]
        all.push((
            "sse2",
            |buf| bcj_x86_forward_blocks(buf, x86_branch_mask_sse2),
            |buf| bcj_x86_inverse_blocks(buf, x86_branch_mask_sse2),
        ));
        all
    }

    /// Runs both directions of every variant on `buf[off..]` and compares the whole buffer, so a
    /// write outside the slice also fails. The inverse runs on the raw input too: it must match the
    /// reference on any bytes, not only on filtered ones.
    fn check_at(buf: &[u8], off: usize) {
        let mut fwd = buf.to_vec();
        reference_forward(&mut fwd[off..]);
        let mut inv = buf.to_vec();
        reference_inverse(&mut inv[off..]);
        for (name, forward, inverse) in variants() {
            let mut got = buf.to_vec();
            forward(&mut got[off..]);
            assert_eq!(got, fwd, "{name} forward, len {} off {off}", buf.len() - off);
            inverse(&mut got[off..]);
            assert_eq!(got, buf, "{name} roundtrip, len {} off {off}", buf.len() - off);
            let mut got = buf.to_vec();
            inverse(&mut got[off..]);
            assert_eq!(got, inv, "{name} inverse, len {} off {off}", buf.len() - off);
        }
    }

    fn check(buf: &[u8]) {
        check_at(buf, 0);
    }

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Random bytes where `dense` in 8 come from the opcodes and operand bytes the filter looks at.
    fn mix(len: usize, seed: u64, dense: u64) -> Vec<u8> {
        let mut s = seed | 1;
        (0..len)
            .map(|_| {
                let r = xorshift(&mut s);
                if r & 7 < dense {
                    [0xE8, 0xE9, 0xE7, 0x00, 0xFF, 0x00, 0xFF, 0xE8][(r >> 8) as usize & 7]
                } else {
                    (r >> 24) as u8
                }
            })
            .collect()
    }

    #[test]
    fn every_length_up_to_128() {
        for len in 0..=128 {
            for dense in [0, 4, 7, 8] {
                for seed in 0..24 {
                    check(&mix(len, seed * 1_000_003 + len as u64 + dense, dense));
                }
            }
            for fill in [0x00, 0xE7, 0xE8, 0xE9, 0xFF] {
                check(&vec![fill; len]);
            }
        }
    }

    #[test]
    fn misaligned_slices() {
        for off in 0..=31 {
            for len in [0, 4, 5, 15, 16, 17, 20, 31, 32, 33, 36, 37, 63, 64, 65, 68, 69, 200, 1000] {
                check_at(&mix(off + len, (off * 4099 + len) as u64, 5), off);
                check_at(&mix(off + len, (off * 131 + len) as u64, 8), off);
            }
        }
    }

    #[test]
    fn cascading_runs_across_block_edges() {
        let patterns: [&[u8]; 8] = [
            &[0xE8, 0xE8, 0xE8, 0xE8, 0x00],
            &[0xE8, 0xFF, 0xE9, 0x00, 0xFF],
            &[0xE9, 0xE9, 0xE9, 0xE9, 0xFF],
            &[0xE8, 0x00, 0x00, 0x00, 0x00],
            &[0xE8, 0xFF, 0xFF, 0xFF, 0xFF],
            &[0xE7, 0xE7, 0xE8, 0x00, 0x00, 0x00],
            &[0xE8, 0xE8, 0x00],
            &[0xE9, 0xE8, 0xFF, 0x00],
        ];
        for pattern in patterns {
            for shift in 0..=68 {
                for reps in [1, 2, 3, 8, 40] {
                    let mut buf = vec![0x11; shift];
                    buf.extend(pattern.iter().copied().cycle().take(pattern.len() * reps));
                    check(&buf);
                    buf.extend_from_slice(&[0x11; 37]);
                    check(&buf);
                }
            }
        }
    }

    /// Every string of 9 bytes over the four values that matter, laid over the 16 and 32 byte edges.
    #[test]
    fn all_short_strings_over_block_edges() {
        const ALPHABET: [u8; 4] = [0xE8, 0xE7, 0x00, 0xFF];
        for code in 0..4usize.pow(9) {
            let word: [u8; 9] = std::array::from_fn(|k| ALPHABET[(code >> (2 * k)) & 3]);
            for at in [11, 27] {
                let mut buf = [0x11u8; 48];
                buf[at..at + 9].copy_from_slice(&word);
                check(&buf);
            }
        }
    }

    /// A rewrite at `p` turns operand byte `k` into an opcode, or turns that opcode into another byte.
    #[test]
    fn rewrites_create_and_destroy_opcodes_at_block_edges() {
        for p in 0..=100usize {
            for k in 1..=3usize {
                for opcode in [0xE8u8, 0xE9] {
                    for high in [0x00u8, 0xFF] {
                        let shifted = u32::from(opcode) << (8 * (k - 1));
                        // Forward adds `p`: start below the target so that the sum creates `opcode`.
                        let create = shifted.wrapping_sub(p as u32);
                        // Or start with the opcode already there, for the sum to destroy it.
                        for operand in [create, shifted, shifted.wrapping_add(p as u32)] {
                            let mut buf = vec![0x11u8; p + 48];
                            buf[p] = 0xE8;
                            buf[p + 1..p + 4].copy_from_slice(&operand.to_le_bytes()[..3]);
                            buf[p + 4] = high;
                            buf[p + k + 4] = high;
                            check(&buf);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn random_buffers_up_to_256_kib() {
        let lens = [129, 255, 256, 257, 1023, 1024, 4095, 4101, 65_535, 65_536, 65_541, 262_144];
        for (n, len) in lens.into_iter().enumerate() {
            for dense in [0, 1, 4, 8] {
                check(&mix(len, 0x9E37_79B9 + (n as u64) * 977 + dense, dense));
            }
        }
    }
}
