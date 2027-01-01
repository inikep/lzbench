//! Lossless integer prediction of uncompressed PCM audio (`wav_repr.h`). RIFF/AIFF headers,
//! unknown chunks and TAR framing stay literal.
//!
//! Two stream formats, both decoded forever:
//!
//! * FORMAT 1 (modes 1 `Delta`, 2 `Nlms`): 16-bit PCM WAV only; fixed `ch - ch0` anchor and a
//!   4-tap NLMS; residuals as zigzag low/high byte planes of the same size as the PCM.
//! * FORMAT 2 (mode 3 `Cascade`, see [`v2`]): 8/16/24/32-bit integer PCM and integer-exact
//!   IEEE float32 in WAV (PCM, float, WAVE_FORMAT_EXTENSIBLE) and AIFF/AIFC (`NONE`, `sowt`,
//!   `fl32`), alone or as TAR members. Wasted low bits removed, per-clip stereo choice
//!   (independent with cross-channel taps, L/S, R/S), and a backward-adaptive cascade
//!   (first-order, 10-tap NLMS mixer, sign-sign LMS filters of 256 and 16 taps). Residuals
//!   are zigzag byte planes, `ceil(bits/8)` planes per clip. Experiment
//!   `audio-lossless-transforms`; numbers in `SPEC_AUDIO_LOSSLESS.md`.

use super::biject_v2;
use super::tar_repr::{get_u16, get_u32, put_u32, tar_chksum_ok, tar_parse_size};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Delta = 1,
    Nlms = 2,
    /// FORMAT 2 cascade (written by [`encode`] when it applies).
    Cascade = 3,
    /// FORMAT 2 without the 256-tap filter: about 1.5x faster, a little larger (for fast tiers).
    CascadeFast = 4,
}

const FORMAT: u8 = 1;
const MAX_CHANNELS: usize = 8;
const RECORD_SIZE: usize = 9;

#[derive(Clone, Copy)]
struct Clip {
    offset: u32,
    bytes: u32,
    channels: u8,
}

fn parse_wav(p: &[u8], base: usize) -> Option<Clip> {
    let n = p.len();
    if n < 44 || &p[0..4] != b"RIFF" || &p[8..12] != b"WAVE" {
        return None;
    }
    let riff_size = get_u32(&p[4..8]) as usize;
    if riff_size > n - 8 || riff_size < 36 {
        return None;
    }
    let end = riff_size + 8;
    let mut channels = 0u16;
    let mut pos = 12usize;
    while end - pos >= 8 {
        let tag = &p[pos..pos + 4];
        let len = get_u32(&p[pos + 4..pos + 8]) as usize;
        pos += 8;
        if len > end - pos || (len & 1) > end - pos - len {
            return None;
        }
        if tag == b"fmt " {
            if len < 16 || get_u16(&p[pos..pos + 2]) != 1 || get_u16(&p[pos + 14..pos + 16]) != 16 {
                return None;
            }
            channels = get_u16(&p[pos + 2..pos + 4]);
            if channels == 0
                || channels as usize > MAX_CHANNELS
                || get_u16(&p[pos + 12..pos + 14]) != 2 * channels
            {
                return None;
            }
        } else if tag == b"data" {
            if channels == 0 || len < 256 || !len.is_multiple_of(2 * channels as usize) {
                return None;
            }
            return Some(Clip {
                offset: (base + pos) as u32,
                bytes: len as u32,
                channels: channels as u8,
            });
        }
        pos += len + (len & 1);
    }
    None
}

fn find_clips(p: &[u8]) -> Vec<Clip> {
    let n = p.len();
    let mut clips = Vec::new();
    if n as u64 >= 0xffff_fff0 {
        return clips;
    }
    if let Some(clip) = parse_wav(p, 0) {
        clips.push(clip);
        return clips;
    }
    if n < 512 || (n & 511) != 0 || !tar_chksum_ok(p) {
        return clips;
    }
    let mut pos = 0usize;
    while n - pos >= 512 {
        let header = &p[pos..pos + 512];
        if !tar_chksum_ok(header) {
            break;
        }
        let size = match tar_parse_size(header) {
            Some(v) => v as usize,
            None => break,
        };
        pos += 512;
        if size > n - pos {
            break;
        }
        let tf = header[156];
        if (tf == 0 || tf == b'0')
            && let Some(clip) = parse_wav(&p[pos..pos + size], pos) {
                clips.push(clip);
            }
        let padded = (size + 511) & !511;
        if padded > n - pos {
            break;
        }
        pos += padded;
    }
    clips
}

#[inline]
fn signed_sample(value: u16) -> i32 {
    (value as i16) as i32
}

#[derive(Clone, Copy)]
struct Predictor {
    last: i32,
    deltas: [i32; 4],
    weights: [i32; 4],
}

impl Default for Predictor {
    fn default() -> Self {
        Self {
            last: 0,
            deltas: [0; 4],
            weights: [2048, 0, 0, 0],
        }
    }
}

impl Predictor {
    #[inline]
    fn predict(&self, mode: Mode) -> i32 {
        if mode == Mode::Delta {
            return self.last;
        }
        let mut correction = 0i64;
        for i in 0..4 {
            correction += (self.weights[i] as i64) * (self.deltas[i] as i64);
        }
        (self.last + (correction / 4096) as i32).clamp(-32768, 32767)
    }

    #[inline]
    fn update(&mut self, mode: Mode, sample: i32, error: i32) {
        if mode == Mode::Nlms {
            let mut energy = 65536i64;
            for &d in &self.deltas {
                energy += (d as i64) * (d as i64);
            }
            for i in 0..4 {
                let adj = ((error as i64) * (self.deltas[i] as i64) * 1024 / energy) as i32;
                self.weights[i] = (self.weights[i] + adj).clamp(-8192, 8192);
            }
            for i in (1..4).rev() {
                self.deltas[i] = self.deltas[i - 1];
            }
            self.deltas[0] = signed_sample((sample - self.last) as u16);
        }
        self.last = sample;
    }
}

fn transform_encode_uninit(src: &[u8], dst: &mut [std::mem::MaybeUninit<u8>], clip: Clip, mode: Mode) {
    let ch = clip.channels as usize;
    let frames = clip.bytes as usize / (2 * ch);
    let samples = clip.bytes as usize / 2;
    debug_assert_eq!(dst.len(), clip.bytes as usize);
    debug_assert_eq!(samples * 2, clip.bytes as usize);
    let mut predictors = [Predictor::default(); MAX_CHANNELS];
    for i in 0..frames {
        let mut anchor = 0u16;
        for (channel, predictor) in predictors.iter_mut().enumerate().take(ch) {
            let interleaved = 2 * (i * ch + channel);
            let plane = channel * frames + i;
            let prediction = predictor.predict(mode);
            let value = get_u16(&src[interleaved..interleaved + 2]);
            let sample = signed_sample(value.wrapping_sub(anchor));
            if channel == 0 {
                anchor = value;
            }
            let error = signed_sample((sample - prediction) as u16);
            let coded = biject_v2::zigzag_enc((error as u16) as u64, 2) as u16;
            dst[plane].write(coded as u8);
            dst[samples + plane].write((coded >> 8) as u8);
            predictor.update(mode, sample, error);
        }
    }
}

fn transform_decode_uninit(src: &[u8], dst: &mut [std::mem::MaybeUninit<u8>], clip: Clip, mode: Mode) {
    let ch = clip.channels as usize;
    let frames = clip.bytes as usize / (2 * ch);
    let samples = clip.bytes as usize / 2;
    debug_assert_eq!(dst.len(), clip.bytes as usize);
    let mut predictors = [Predictor::default(); MAX_CHANNELS];
    for i in 0..frames {
        let mut anchor = 0u16;
        for (channel, predictor) in predictors.iter_mut().enumerate().take(ch) {
            let interleaved = 2 * (i * ch + channel);
            let plane = channel * frames + i;
            let prediction = predictor.predict(mode);
            let coded = (src[plane] as u16) | ((src[samples + plane] as u16) << 8);
            let error = signed_sample(biject_v2::zigzag_dec(coded as u64, 2) as u16);
            let sample = signed_sample((error + prediction) as u16);
            let value = (sample as u16).wrapping_add(anchor);
            if channel == 0 {
                anchor = value;
            }
            dst[interleaved].write(value as u8);
            dst[interleaved + 1].write((value >> 8) as u8);
            predictor.update(mode, sample, error);
        }
    }
}

fn transform_check(src: &[u8], want: &[u8], clip: Clip, mode: Mode) -> bool {
    let ch = clip.channels as usize;
    let frames = clip.bytes as usize / (2 * ch);
    let samples = clip.bytes as usize / 2;
    let mut predictors = [Predictor::default(); MAX_CHANNELS];
    for i in 0..frames {
        let mut anchor = 0u16;
        for (channel, predictor) in predictors.iter_mut().enumerate().take(ch) {
            let interleaved = 2 * (i * ch + channel);
            let plane = channel * frames + i;
            let prediction = predictor.predict(mode);
            let coded = (src[plane] as u16) | ((src[samples + plane] as u16) << 8);
            let error = signed_sample(biject_v2::zigzag_dec(coded as u64, 2) as u16);
            let sample = signed_sample((error + prediction) as u16);
            let value = (sample as u16).wrapping_add(anchor);
            if channel == 0 {
                anchor = value;
            }
            if want[interleaved] != (value as u8) || want[interleaved + 1] != ((value >> 8) as u8) {
                return false;
            }
            predictor.update(mode, sample, error);
        }
    }
    true
}

/// Writes FORMAT 2 when the input holds supported PCM, else FORMAT 1 (16-bit WAV) when that
/// applies. Returns false (and leaves `out` unspecified) when neither applies.
pub fn encode(p: &[u8], out: &mut Vec<u8>) -> bool {
    encode_with_mode(p, out, Mode::Cascade) || encode_with_mode(p, out, Mode::Nlms)
}

pub fn encode_with_mode(p: &[u8], out: &mut Vec<u8>, mode: Mode) -> bool {
    match mode {
        Mode::Cascade => return v2::encode(p, out, v2::PROFILE_CASCADE),
        Mode::CascadeFast => return v2::encode(p, out, v2::PROFILE_FAST),
        Mode::Delta | Mode::Nlms => {}
    }
    let n = p.len();
    if n as u64 > 0xffff_fff0 - 6 {
        return false;
    }
    let clips = find_clips(p);
    if clips.is_empty() || clips.len() as u64 > (0xffff_fff0 - n as u64 - 6) / RECORD_SIZE as u64 {
        return false;
    }
    let pcm_bytes: usize = clips.iter().map(|c| c.bytes as usize).sum();
    if pcm_bytes <= n / 2 {
        return false;
    }
    out.clear();
    out.reserve(n + 6 + clips.len() * RECORD_SIZE);
    out.push(FORMAT);
    out.push(mode as u8);
    put_u32(out, clips.len() as u32);
    for clip in &clips {
        put_u32(out, clip.offset);
        put_u32(out, clip.bytes);
        out.push(clip.channels);
    }
    let mut prev_end = 0usize;
    for clip in &clips {
        let off = clip.offset as usize;
        let len = clip.bytes as usize;
        out.extend_from_slice(&p[prev_end..off]);
        let dst_start = out.len();
        out.reserve(len);
        let spare = &mut out.spare_capacity_mut()[..len];
        transform_encode_uninit(&p[off..off + len], spare, *clip, mode);
        // SAFETY: `reserve(len)` guarantees capacity for dst_start + len, so `spare` is exactly `len` bytes.
        // find_clips only yields clips with len % (2 * channels) == 0, so samples == frames * ch and
        // transform_encode_uninit writes every byte of 0..len (low-byte plane 0..samples, high-byte plane
        // samples..2*samples); any out-of-range index would panic before reaching set_len.
        unsafe {
            out.set_len(dst_start + len);
        }
        prev_end = off + len;
    }
    out.extend_from_slice(&p[prev_end..n]);
    true
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    let n = p.len();
    if n >= 1 && p[0] == v2::FORMAT {
        return v2::decode(p, out, max_out);
    }
    if n < 6 || p[0] != FORMAT {
        return false;
    }
    let mode = match p[1] {
        1 => Mode::Delta,
        2 => Mode::Nlms,
        _ => return false,
    };
    let count = get_u32(&p[2..6]) as usize;
    if count == 0 || count > (n - 6) / RECORD_SIZE {
        return false;
    }
    let body = &p[6 + count * RECORD_SIZE..];
    let body_size = body.len();
    if body_size > max_out {
        return false;
    }

    // Validate all clip metadata before allocating `restored`.
    let mut clips = Vec::with_capacity(count);
    let mut previous_end = 0usize;
    for i in 0..count {
        let rec = &p[6 + i * RECORD_SIZE..6 + (i + 1) * RECORD_SIZE];
        let clip = Clip {
            offset: get_u32(&rec[0..4]),
            bytes: get_u32(&rec[4..8]),
            channels: rec[8],
        };
        let off = clip.offset as usize;
        let len = clip.bytes as usize;
        if clip.channels == 0
            || clip.channels as usize > MAX_CHANNELS
            || off < previous_end
            || off > body_size
            || len > body_size - off
            || len < 256
            || !len.is_multiple_of(2 * clip.channels as usize)
        {
            return false;
        }
        clips.push(clip);
        previous_end = off + len;
    }

    let mut restored = Vec::with_capacity(body_size);
    let mut prev_end = 0usize;
    for clip in clips {
        let off = clip.offset as usize;
        let len = clip.bytes as usize;
        restored.extend_from_slice(&body[prev_end..off]);
        let dst_start = restored.len();
        let spare = &mut restored.spare_capacity_mut()[..len];
        transform_decode_uninit(&body[off..off + len], spare, clip, mode);
        // SAFETY: `restored` was created with capacity body_size and clip validation ensures
        // off + len <= body_size, so capacity covers dst_start + len and `spare` is exactly `len` bytes.
        // Validation also ensures len % (2 * channels) == 0, so 2 * frames * ch == len and
        // transform_decode_uninit writes every byte of 0..len (interleaved, 2 bytes per sample).
        unsafe {
            restored.set_len(dst_start + len);
        }
        prev_end = off + len;
    }
    restored.extend_from_slice(&body[prev_end..body_size]);
    *out = restored;
    true
}

pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let n = p.len();
    if n >= 1 && p[0] == v2::FORMAT {
        return v2::decodes_to(p, want);
    }
    if n < 6 || p[0] != FORMAT {
        return false;
    }
    let mode = match p[1] {
        1 => Mode::Delta,
        2 => Mode::Nlms,
        _ => return false,
    };
    let count = get_u32(&p[2..6]) as usize;
    if count == 0 || count > (n - 6) / RECORD_SIZE {
        return false;
    }
    let body = &p[6 + count * RECORD_SIZE..];
    let body_size = body.len();
    if body_size != want.len() {
        return false;
    }
    let mut previous_end = 0usize;
    for i in 0..count {
        let rec = &p[6 + i * RECORD_SIZE..6 + (i + 1) * RECORD_SIZE];
        let clip = Clip {
            offset: get_u32(&rec[0..4]),
            bytes: get_u32(&rec[4..8]),
            channels: rec[8],
        };
        let off = clip.offset as usize;
        let len = clip.bytes as usize;
        if clip.channels == 0
            || clip.channels as usize > MAX_CHANNELS
            || off < previous_end
            || off > body_size
            || len > body_size - off
            || len < 256
            || !len.is_multiple_of(2 * clip.channels as usize)
        {
            return false;
        }
        if body[previous_end..off] != want[previous_end..off] {
            return false;
        }
        if !transform_check(&body[off..off + len], &want[off..off + len], clip, mode) {
            return false;
        }
        previous_end = off + len;
    }
    body[previous_end..] == want[previous_end..]
}

/// FORMAT 2: multi-format PCM with a backward-adaptive prediction cascade.
///
/// Stream: `[2][profile][count u32 LE][count x 14-byte records][body]`. A record is
/// `offset u32, bytes u32` (the clip in the ORIGINAL input), `channels u8, sfmt u8, width u8,
/// shift u8, stereo u8, aux u8`. The body is the original input with every clip replaced by
/// `planes` zigzag residual byte planes (`planes = ceil((width - shift) / 8)`, each plane
/// `frames * channels` bytes, channel-major), so the body is shorter than the input when
/// `planes` is below the container sample size.
///
/// Every stage of the cascade predicts from history only, so the decoder sums the stage
/// predictions, clamps the sum to the sample range and adds the wrapped residual; the stages
/// are then updated with the exact sample. Everything is integer arithmetic with defined
/// wrapping, identical on every platform.
pub mod v2 {
    use super::{get_u32, put_u32, tar_chksum_ok, tar_parse_size};

    pub const FORMAT: u8 = 2;
/// First-order + NLMS mixer (8 own + 2 cross taps; Widrow & Hoff 1960) + sign-sign LMS 256 + 16.
/// Wasted-bit shifting and L/S, R/S stereo concepts inspired by FLAC (Josh Coalson) and WavPack (David Bryant).
    pub const PROFILE_CASCADE: u8 = 3;
    /// Same without the 256-tap filter (`Mode::CascadeFast`; also used for the stereo trial).
    pub const PROFILE_FAST: u8 = 4;

    const MAX_CHANNELS: usize = 8;
    const RECORD: usize = 14;
    const MIN_CLIP_BYTES: usize = 256;
    const MAX_TOTAL: u64 = 0xffff_fff0;

    /// Sample format byte: bytes per sample (1..=4) plus the flags below.
    pub const SF_BYTES: u8 = 0x07;
    /// Big-endian samples (AIFF).
    pub const SF_BE: u8 = 0x08;
    /// Unsigned 8-bit samples (WAV).
    pub const SF_UNSIGNED: u8 = 0x10;
    /// IEEE float32 (coded only when every sample is an exact scaled integer).
    pub const SF_FLOAT: u8 = 0x20;

    const ST_INDEP: u8 = 0;
    const ST_LS: u8 = 1;
    const ST_RS: u8 = 2;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Clip {
        pub offset: usize,
        pub bytes: usize,
        pub channels: usize,
        pub sfmt: u8,
        pub width: u32,
        pub shift: u32,
        pub stereo: u8,
        pub aux: u8,
    }

    impl Clip {
        fn bps(&self) -> usize {
            (self.sfmt & SF_BYTES) as usize
        }
        fn frames(&self) -> usize {
            self.bytes / (self.bps() * self.channels)
        }
        fn weff(&self) -> u32 {
            self.width - self.shift
        }
        fn planes(&self) -> usize {
            self.weff().div_ceil(8) as usize
        }
        fn residual_bytes(&self) -> usize {
            self.frames() * self.channels * self.planes()
        }
        /// Structural validity, shared by the parser and the decoder (untrusted records).
        fn valid(&self, profile: u8) -> bool {
            let b = self.bps();
            let float = self.sfmt & SF_FLOAT != 0;
            if self.sfmt & !(SF_BYTES | SF_BE | SF_UNSIGNED | SF_FLOAT) != 0
                || !(1..=4).contains(&b)
                || self.channels == 0
                || self.channels > MAX_CHANNELS
                || (self.sfmt & SF_UNSIGNED != 0 && (b != 1 || float))
                || self.bytes < MIN_CLIP_BYTES
                || !self.bytes.is_multiple_of(b * self.channels)
                || !(profile == PROFILE_CASCADE || profile == PROFILE_FAST)
                || self.stereo > ST_RS
                || (self.stereo != ST_INDEP && self.channels != 2)
            {
                return false;
            }
            if float {
                b == 4 && (2..=25).contains(&self.width) && self.aux <= 126 && self.shift < self.width
            } else {
                self.width == 8 * b as u32 && self.aux == 0 && self.shift < self.width
            }
        }
    }

    // ---------------------------------------------------------------------------------
    // Container parsing
    // ---------------------------------------------------------------------------------

    #[inline]
    fn be16(p: &[u8]) -> u16 {
        u16::from_be_bytes([p[0], p[1]])
    }
    #[inline]
    fn be32(p: &[u8]) -> u32 {
        u32::from_be_bytes([p[0], p[1], p[2], p[3]])
    }
    #[inline]
    fn le16(p: &[u8]) -> u16 {
        u16::from_le_bytes([p[0], p[1]])
    }

    /// A clip candidate before analysis: offset/bytes/channels/sfmt only.
    fn make_clip(offset: usize, avail: usize, channels: usize, sfmt: u8) -> Option<Clip> {
        let b = (sfmt & SF_BYTES) as usize;
        if channels == 0 || channels > MAX_CHANNELS || b == 0 {
            return None;
        }
        let bytes = avail / (b * channels) * (b * channels);
        let width = if sfmt & SF_FLOAT != 0 { 25 } else { 8 * b as u32 };
        let c = Clip { offset, bytes, channels, sfmt, width, shift: 0, stereo: 0, aux: 0 };
        c.valid(PROFILE_CASCADE).then_some(c)
    }

    fn parse_wav(p: &[u8], base: usize) -> Option<Clip> {
        let n = p.len();
        if n < 44 || &p[0..4] != b"RIFF" || &p[8..12] != b"WAVE" {
            return None;
        }
        let riff = get_u32(&p[4..8]) as usize;
        let end = riff.saturating_add(8).min(n);
        let mut sfmt = 0u8;
        let mut channels = 0usize;
        let mut pos = 12usize;
        while end >= pos + 8 {
            let tag = &p[pos..pos + 4];
            let len = get_u32(&p[pos + 4..pos + 8]) as usize;
            pos += 8;
            if tag == b"data" {
                if sfmt == 0 {
                    return None;
                }
                let avail = len.min(end - pos);
                return make_clip(base + pos, avail, channels, sfmt);
            }
            if len > end - pos {
                return None;
            }
            if tag == b"fmt " {
                if len < 16 {
                    return None;
                }
                let f = &p[pos..pos + len];
                let mut tag_id = le16(&f[0..2]);
                channels = le16(&f[2..4]) as usize;
                let align = le16(&f[12..14]) as usize;
                let bits = le16(&f[14..16]) as usize;
                if tag_id == 0xFFFE {
                    if len < 40 {
                        return None;
                    }
                    tag_id = le16(&f[24..26]);
                    // the rest of the GUID must be the KSDATAFORMAT base
                    if f[26..40] != [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71] {
                        return None;
                    }
                }
                let b = bits / 8;
                if !bits.is_multiple_of(8) || !(1..=4).contains(&b) || align != b * channels {
                    return None;
                }
                sfmt = match tag_id {
                    1 => b as u8 | if b == 1 { SF_UNSIGNED } else { 0 },
                    3 if b == 4 => 4 | SF_FLOAT,
                    _ => return None,
                };
            }
            pos += len + (len & 1);
        }
        None
    }

    fn parse_aiff(p: &[u8], base: usize) -> Option<Clip> {
        let n = p.len();
        if n < 54 || &p[0..4] != b"FORM" || !(&p[8..12] == b"AIFF" || &p[8..12] == b"AIFC") {
            return None;
        }
        let aifc = &p[8..12] == b"AIFC";
        let end = (be32(&p[4..8]) as usize).saturating_add(8).min(n);
        let mut pos = 12usize;
        let mut comm: Option<(usize, usize, u8)> = None; // channels, frames, sfmt
        while end >= pos + 8 {
            let tag = &p[pos..pos + 4];
            let len = be32(&p[pos + 4..pos + 8]) as usize;
            pos += 8;
            if tag == b"SSND" {
                let (channels, frames, sfmt) = comm?;
                if end - pos < 8 {
                    return None;
                }
                let off = be32(&p[pos..pos + 4]) as usize;
                let start = pos.checked_add(8)?.checked_add(off)?;
                let chunk_end = pos.saturating_add(len).min(end);
                if start > chunk_end {
                    return None;
                }
                let b = (sfmt & SF_BYTES) as usize;
                let avail = (chunk_end - start).min(frames.saturating_mul(b * channels));
                return make_clip(base + start, avail, channels, sfmt);
            }
            if len > end - pos {
                return None;
            }
            if tag == b"COMM" {
                if len < 18 {
                    return None;
                }
                let channels = be16(&p[pos..pos + 2]) as usize;
                let frames = be32(&p[pos + 2..pos + 6]) as usize;
                let bits = be16(&p[pos + 6..pos + 8]) as usize;
                let b = bits.div_ceil(8);
                if !(1..=4).contains(&b) || bits == 0 {
                    return None;
                }
                let mut sfmt = b as u8 | SF_BE;
                if aifc {
                    if len < 22 {
                        return None;
                    }
                    match &p[pos + 18..pos + 22] {
                        b"NONE" | b"twos" => {}
                        b"sowt" => sfmt = b as u8,
                        b"fl32" | b"FL32" if b == 4 => sfmt = 4 | SF_FLOAT | SF_BE,
                        _ => return None,
                    }
                }
                comm = Some((channels, frames, sfmt));
            }
            pos += len + (len & 1);
        }
        None
    }

    fn parse_any(p: &[u8], base: usize) -> Option<Clip> {
        parse_wav(p, base).or_else(|| parse_aiff(p, base))
    }

    pub(crate) fn find_clips(p: &[u8]) -> Vec<Clip> {
        let n = p.len();
        let mut clips = Vec::new();
        if n as u64 >= MAX_TOTAL {
            return clips;
        }
        if let Some(c) = parse_any(p, 0) {
            clips.push(c);
            return clips;
        }
        if n < 512 || (n & 511) != 0 || !tar_chksum_ok(p) {
            return clips;
        }
        let mut pos = 0usize;
        while n - pos >= 512 {
            let header = &p[pos..pos + 512];
            if !tar_chksum_ok(header) {
                break;
            }
            let Some(size) = tar_parse_size(header) else { break };
            let size = size as usize;
            pos += 512;
            if size > n - pos {
                break;
            }
            let tf = header[156];
            if (tf == 0 || tf == b'0')
                && let Some(c) = parse_any(&p[pos..pos + size], pos)
            {
                clips.push(c);
            }
            let padded = (size + 511) & !511;
            if padded > n - pos {
                break;
            }
            pos += padded;
        }
        clips
    }

    // ---------------------------------------------------------------------------------
    // Sample I/O
    // ---------------------------------------------------------------------------------

    #[inline]
    fn read_raw(src: &[u8], b: usize, be: bool) -> u32 {
        let mut v = 0u32;
        if be {
            for &x in &src[..b] {
                v = (v << 8) | x as u32;
            }
        } else {
            for i in (0..b).rev() {
                v = (v << 8) | src[i] as u32;
            }
        }
        v
    }

    #[inline]
    fn write_raw(dst: &mut [u8], b: usize, be: bool, v: u32) {
        if be {
            for i in 0..b {
                dst[i] = (v >> (8 * (b - 1 - i))) as u8;
            }
        } else {
            for (i, d) in dst[..b].iter_mut().enumerate() {
                *d = (v >> (8 * i)) as u8;
            }
        }
    }

    #[inline]
    fn sext(v: i64, w: u32) -> i64 {
        (v << (64 - w)) >> (64 - w)
    }

    #[inline]
    fn pow2_f32(e: i32) -> f32 {
        // exact power of two for -126 <= e <= 127
        f32::from_bits(((e + 127) as u32) << 23)
    }

    /// Integer value of one sample before the wasted-bit shift.
    #[inline]
    fn to_int(raw: u32, c: &Clip) -> i64 {
        let b = c.bps();
        if c.sfmt & SF_FLOAT != 0 {
            (f32::from_bits(raw) * pow2_f32(c.aux as i32)) as i64
        } else if c.sfmt & SF_UNSIGNED != 0 {
            raw as i64 - 128
        } else {
            sext(raw as i64, 8 * b as u32)
        }
    }

    #[inline]
    fn from_int(v: i64, c: &Clip) -> u32 {
        let b = c.bps();
        if c.sfmt & SF_FLOAT != 0 {
            ((v as f32) * pow2_f32(-(c.aux as i32))).to_bits()
        } else if c.sfmt & SF_UNSIGNED != 0 {
            (v + 128) as u32 & 0xff
        } else if b == 4 {
            v as u32
        } else {
            (v as u32) & ((1u32 << (8 * b)) - 1)
        }
    }

    /// Analyses a candidate clip: float exactness (scale, width) and wasted low bits.
    /// Returns None when the clip cannot be coded exactly.
    fn analyse(p: &[u8], mut c: Clip) -> Option<Clip> {
        let b = c.bps();
        let be = c.sfmt & SF_BE != 0;
        let data = &p[c.offset..c.offset + c.bytes];
        if c.sfmt & SF_FLOAT != 0 {
            let mut s_need = 0i32;
            for chunk in data.chunks_exact(4) {
                let bits = read_raw(chunk, 4, be);
                if bits & 0x7fff_ffff == 0 {
                    if bits != 0 {
                        return None; // -0.0 has no integer image
                    }
                    continue;
                }
                let e = ((bits >> 23) & 0xff) as i32;
                if e == 0 || e == 255 {
                    return None; // denormal, Inf, NaN
                }
                let sig = (bits & 0x7f_ffff) | 0x80_0000;
                let frac = 150 - e - sig.trailing_zeros() as i32;
                s_need = s_need.max(frac);
                if s_need > 126 {
                    return None;
                }
            }
            let mut maxabs = 0u64;
            for chunk in data.chunks_exact(4) {
                let f = f32::from_bits(read_raw(chunk, 4, be));
                let i = f * pow2_f32(s_need);
                if i.abs() >= 16_777_216.0 {
                    return None;
                }
                let iv = i as i64;
                if (iv as f32) * pow2_f32(-s_need) != f && f != 0.0 {
                    return None;
                }
                maxabs = maxabs.max(iv.unsigned_abs());
            }
            c.aux = s_need as u8;
            c.width = (64 - maxabs.leading_zeros()).max(1) + 1;
        }
        let mut or = 0u64;
        for chunk in data.chunks_exact(b) {
            or |= to_int(read_raw(chunk, b, be), &c) as u64;
            if or & 1 != 0 {
                break;
            }
        }
        c.shift = if or == 0 { 0 } else { (or.trailing_zeros()).min(c.width - 1) };
        c.valid(PROFILE_CASCADE).then_some(c)
    }

    // ---------------------------------------------------------------------------------
    // Prediction cascade
    // ---------------------------------------------------------------------------------

    const ROLL: usize = 512;

    /// Sum of `w[i] * h[i]` wrapping in i32. Lengths are equal multiples of 16. The AVX2 path
    /// (`vpmaddwd`) and the scalar path agree bit for bit: every partial sum is taken modulo
    /// 2^32 and addition modulo 2^32 does not depend on the order.
    #[inline]
    fn dot_i16(w: &[i16], h: &[i16]) -> i32 {
        debug_assert!(w.len() == h.len() && w.len().is_multiple_of(16));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let n = w.len().min(h.len()) / 16 * 16;
            // SAFETY: AVX2 is enabled at compile time; every 32-byte unaligned load reads
            // w[i..i + 16] / h[i..i + 16] with i + 16 <= n <= len.
            unsafe {
                let mut acc = _mm256_setzero_si256();
                let mut i = 0;
                while i < n {
                    let a = _mm256_loadu_si256(w.as_ptr().add(i) as *const __m256i);
                    let b = _mm256_loadu_si256(h.as_ptr().add(i) as *const __m256i);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
                    i += 16;
                }
                let s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                _mm_cvtsi128_si32(s)
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            w.iter().zip(h).fold(0i32, |s, (&a, &b)| s.wrapping_add((a as i32).wrapping_mul(b as i32)))
        }
    }

    /// `w += d` (or `w -= d` when `neg`), wrapping in i16. Same contract as [`dot_i16`].
    #[inline]
    fn adapt_i16(w: &mut [i16], d: &[i16], neg: bool) {
        debug_assert!(w.len() == d.len() && w.len().is_multiple_of(16));
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            let n = w.len().min(d.len()) / 16 * 16;
            // SAFETY: as in dot_i16; the store writes w[i..i + 16] with i + 16 <= n <= w.len().
            unsafe {
                let m = _mm256_set1_epi16(if neg { -1 } else { 0 });
                let mut i = 0;
                while i < n {
                    let pw = w.as_mut_ptr().add(i) as *mut __m256i;
                    let dv = _mm256_loadu_si256(d.as_ptr().add(i) as *const __m256i);
                    let dv = _mm256_sub_epi16(_mm256_xor_si256(dv, m), m);
                    _mm256_storeu_si256(pw, _mm256_add_epi16(_mm256_loadu_si256(pw), dv));
                    i += 16;
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            let m: i16 = if neg { -1 } else { 0 };
            for (x, &dv) in w.iter_mut().zip(d) {
                *x = x.wrapping_add((dv ^ m).wrapping_sub(m));
            }
        }
    }

    /// Sign-sign LMS filter adapted from Monkey's Audio `CNNFilter` (`NNFilter.cpp`) by
    /// Matthew T. Ashland (3-Clause BSD; see `NOTICE`): weights move by +-delta with the sign of
    /// the output, delta magnitude from |input| against a running mean, halved as it ages.
    struct Nn {
        order: usize,
        shift: u32,
        in_shift: u32,
        w: Vec<i16>,
        hist: Vec<i16>,
        delta: Vec<i16>,
        pos: usize,
        avg: i64,
    }

    impl Nn {
        fn new(order: usize, shift: u32, in_shift: u32) -> Self {
            Nn {
                order,
                shift,
                in_shift,
                w: vec![0; order],
                hist: vec![0; order + ROLL],
                delta: vec![0; order + ROLL],
                pos: order,
                avg: 0,
            }
        }

        #[inline]
        fn predict(&self) -> i64 {
            let dot = dot_i16(&self.w, &self.hist[self.pos - self.order..self.pos]);
            ((dot as i64 + (1i64 << (self.shift - 1))) >> self.shift) << self.in_shift
        }

        #[inline]
        fn update(&mut self, input: i64, output: i64) {
            let o = self.order;
            if output != 0 {
                adapt_i16(&mut self.w, &self.delta[self.pos - o..self.pos], output < 0);
            }
            let v = input >> self.in_shift;
            let a = v.unsigned_abs().min(1 << 40) as i64;
            let mag: i16 = if a > self.avg * 3 {
                32
            } else if a > self.avg * 4 / 3 {
                16
            } else if a > 0 {
                8
            } else {
                0
            };
            self.avg += (a - self.avg) / 16;
            let p = self.pos;
            self.delta[p - 1] >>= 1;
            self.delta[p - 2] >>= 1;
            if o >= 8 {
                self.delta[p - 8] >>= 1;
            }
            self.hist[p] = v.clamp(-32768, 32767) as i16;
            self.delta[p] = if v > 0 { mag } else if v < 0 { -mag } else { 0 };
            self.pos += 1;
            if self.pos == self.hist.len() {
                let n = self.hist.len();
                self.hist.copy_within(n - o.., 0);
                self.delta.copy_within(n - o.., 0);
                self.pos = o;
            }
        }
    }

    const RECIP: [u32; 1024] = {
        let mut t = [0u32; 1024];
        let mut i = 0;
        while i < 1024 {
            t[i] = ((1u64 << 31) / (1024 + i as u64)) as u32;
            i += 1;
        }
        t
    };

    const MIX_OWN: usize = 8;
    const MIX_CROSS: usize = 2;
    const MIX_TAPS: usize = MIX_OWN + MIX_CROSS;

    /// NLMS over the last 8 inputs of this stage plus 2 cross-channel taps, Q14 weights.
    struct Mixer {
        w: [i64; MIX_TAPS],
        h: [i64; MIX_TAPS],
        in_shift: u32,
    }

    impl Mixer {
        fn new(in_shift: u32) -> Self {
            Mixer { w: [0; MIX_TAPS], h: [0; MIX_TAPS], in_shift }
        }
        #[inline]
        fn predict(&mut self, cross: [i64; MIX_CROSS]) -> i64 {
            self.h[MIX_OWN] = cross[0] >> self.in_shift;
            self.h[MIX_OWN + 1] = cross[1] >> self.in_shift;
            let mut s = 0i64;
            for i in 0..MIX_TAPS {
                s += self.w[i] * self.h[i];
            }
            (s >> 14) << self.in_shift
        }
        #[inline]
        fn update(&mut self, input: i64, output: i64) {
            let mut energy = 1i64 << 10;
            for &v in &self.h {
                energy += v * v;
            }
            let out = (output >> self.in_shift).clamp(-(1 << 26), 1 << 26);
            // g ~ out * 2^27 / energy through a 10-bit reciprocal (no division per sample):
            // energy = e * 2^(k-10) with e in [1024, 2048), RECIP[e - 1024] = 2^31 / e.
            let k = 63 - energy.leading_zeros(); // >= 10
            let e = (energy >> (k - 10)) as usize;
            let g = (out * RECIP[e - 1024] as i64) >> (k - 6);
            for i in 0..MIX_TAPS {
                let adj = (g * self.h[i]) >> 16;
                self.w[i] = (self.w[i] + adj).clamp(-(1 << 20), 1 << 20);
            }
            self.h.copy_within(0..MIX_OWN - 1, 1);
            self.h[0] = input >> self.in_shift;
        }
    }

    struct Chan {
        last: i64,
        mix: Mixer,
        nn: Vec<Nn>,
    }

    /// Per-sample predictions of one channel, kept between `predict` and `update`.
    struct Pred {
        p0: i64,
        pm: i64,
        pn: [i64; 2],
    }

    struct Engine {
        ch: Vec<Chan>,
        s1_now: [i64; MAX_CHANNELS],
        s1_prev: [i64; MAX_CHANNELS],
        lo: i64,
        hi: i64,
    }

    impl Engine {
        fn new(channels: usize, weff: u32, profile: u8) -> Self {
            let nn_shift = weff.saturating_sub(16);
            let mix_shift = weff.saturating_sub(24);
            let ch = (0..channels)
                .map(|_| Chan {
                    last: 0,
                    mix: Mixer::new(mix_shift),
                    nn: if profile == PROFILE_CASCADE {
                        vec![Nn::new(256, 13, nn_shift), Nn::new(16, 11, nn_shift)]
                    } else {
                        vec![Nn::new(16, 11, nn_shift)]
                    },
                })
                .collect();
            Engine {
                ch,
                s1_now: [0; MAX_CHANNELS],
                s1_prev: [0; MAX_CHANNELS],
                lo: -(1i64 << (weff - 1)),
                hi: (1i64 << (weff - 1)) - 1,
            }
        }

        /// Clamped total prediction for channel `c` (channels in increasing order per frame).
        #[inline]
        fn predict(&mut self, c: usize) -> (i64, Pred) {
            let nch = self.ch.len();
            let cross = if nch < 2 {
                [0, 0]
            } else if c == 0 {
                [self.s1_prev[1], 0]
            } else {
                [self.s1_now[0], self.s1_prev[0]]
            };
            let st = &mut self.ch[c];
            // Leaky 31/32 predictor adapted from Monkey's Audio by Matthew T. Ashland (3-Clause BSD).
            let p0 = (st.last * 31) >> 5;
            let pm = st.mix.predict(cross);
            let mut pn = [0i64; 2];
            for (k, f) in st.nn.iter().enumerate() {
                pn[k] = f.predict();
            }
            let total = p0 + pm + pn[0] + pn[1];
            (total.clamp(self.lo, self.hi), Pred { p0, pm, pn })
        }

        #[inline]
        fn update(&mut self, c: usize, x: i64, pr: &Pred) {
            let st = &mut self.ch[c];
            let s1 = x - pr.p0;
            let mut cur = s1 - pr.pm;
            st.mix.update(s1, cur);
            for (k, f) in st.nn.iter_mut().enumerate() {
                let out = cur - pr.pn[k];
                f.update(cur, out);
                cur = out;
            }
            st.last = x;
            self.s1_now[c] = s1;
            if c + 1 == self.ch.len() {
                self.s1_prev = self.s1_now;
            }
        }
    }

    /// Channel values of one frame after the wasted-bit shift and the stereo transform.
    #[inline]
    fn load_frame(src: &[u8], c: &Clip, frame: usize, out: &mut [i64; MAX_CHANNELS]) {
        let b = c.bps();
        let be = c.sfmt & SF_BE != 0;
        let base = frame * c.channels * b;
        for (k, o) in out.iter_mut().enumerate().take(c.channels) {
            let at = base + k * b;
            *o = to_int(read_raw(&src[at..at + b], b, be), c) >> c.shift;
        }
        let w = c.weff();
        match c.stereo {
            ST_LS => out[1] = sext(out[1] - out[0], w),
            ST_RS => {
                let (l, r) = (out[0], out[1]);
                out[0] = r;
                out[1] = sext(l - r, w);
            }
            _ => {}
        }
    }

    #[inline]
    fn store_frame(dst: &mut [u8], c: &Clip, frame: usize, v: &[i64; MAX_CHANNELS]) {
        let b = c.bps();
        let be = c.sfmt & SF_BE != 0;
        let w = c.weff();
        let mut s = *v;
        match c.stereo {
            ST_LS => s[1] = sext(v[1] + v[0], w),
            ST_RS => {
                s[1] = v[0];
                s[0] = sext(v[1] + v[0], w);
            }
            _ => {}
        }
        let base = frame * c.channels * b;
        for (k, &x) in s.iter().enumerate().take(c.channels) {
            let at = base + k * b;
            write_raw(&mut dst[at..at + b], b, be, from_int(x << c.shift, c));
        }
    }

    #[inline]
    fn zz(e: i64, w: u32) -> u64 {
        let e = sext(e, w);
        (((e << 1) ^ (e >> 63)) as u64) & (u64::MAX >> (64 - w))
    }

    #[inline]
    fn unzz(u: u64) -> i64 {
        ((u >> 1) as i64) ^ -((u & 1) as i64)
    }

    /// Codes `frames` frames of `src`, writing planes into `dst` when given, and returns the
    /// sum of residual bit lengths (the trial cost used to choose the stereo mode).
    fn encode_clip(src: &[u8], c: &Clip, profile: u8, frames: usize, dst: Option<&mut [u8]>) -> u64 {
        #[cfg(all(target_arch = "x86_64", feature = "encode"))]
        let mut dst = dst;
        #[cfg(all(target_arch = "x86_64", feature = "encode"))]
        if let Some(cost) = fused::encode(src, c, profile, frames, dst.as_deref_mut()) {
            return cost;
        }
        encode_clip_ref(src, c, profile, frames, dst)
    }

    fn decode_clip(res: &[u8], c: &Clip, profile: u8, dst: &mut [u8]) {
        #[cfg(all(target_arch = "x86_64", feature = "encode"))]
        if fused::decode(res, c, profile, dst) {
            return;
        }
        decode_clip_ref(res, c, profile, dst)
    }

    fn decodes_to_clip(res: &[u8], c: &Clip, profile: u8, want: &[u8]) -> bool {
        #[cfg(all(target_arch = "x86_64", feature = "encode"))]
        if let Some(ok) = fused::decodes_to(res, c, profile, want) {
            return ok;
        }
        decodes_to_clip_ref(res, c, profile, want)
    }

    /// [`encode_clip`] through [`Engine`] (every format; the reference of the fused kernel).
    fn encode_clip_ref(src: &[u8], c: &Clip, profile: u8, frames: usize, mut dst: Option<&mut [u8]>) -> u64 {
        let nch = c.channels;
        let w = c.weff();
        let planes = c.planes();
        let total = c.frames() * nch;
        let mut eng = Engine::new(nch, w, profile);
        let mut v = [0i64; MAX_CHANNELS];
        let mut cost = 0u64;
        for i in 0..frames {
            load_frame(src, c, i, &mut v);
            for (k, &x) in v.iter().enumerate().take(nch) {
                let (p, pr) = eng.predict(k);
                let u = zz(x - p, w);
                cost += (64 - u.leading_zeros()) as u64;
                if let Some(d) = dst.as_deref_mut() {
                    let s = k * c.frames() + i;
                    for pl in 0..planes {
                        d[pl * total + s] = (u >> (8 * pl)) as u8;
                    }
                }
                eng.update(k, x, &pr);
            }
        }
        cost
    }

    /// Shared frame-decoding loop through [`Engine`] (every format; the reference of the fused
    /// kernel). `on_frame` receives each decoded frame and returns `false` to stop early.
    #[inline(always)]
    fn decode_clip_ref_with(
        res: &[u8],
        c: &Clip,
        profile: u8,
        mut on_frame: impl FnMut(usize, &[i64; MAX_CHANNELS]) -> bool,
    ) -> bool {
        let nch = c.channels;
        let w = c.weff();
        let planes = c.planes();
        let frames = c.frames();
        let total = frames * nch;
        let mut eng = Engine::new(nch, w, profile);
        let mut v = [0i64; MAX_CHANNELS];
        for i in 0..frames {
            for (k, slot) in v.iter_mut().enumerate().take(nch) {
                let (p, pr) = eng.predict(k);
                let s = k * frames + i;
                let mut u = 0u64;
                for pl in 0..planes {
                    u |= (res[pl * total + s] as u64) << (8 * pl);
                }
                let x = sext(unzz(u) + p, w);
                eng.update(k, x, &pr);
                *slot = x;
            }
            if !on_frame(i, &v) {
                return false;
            }
        }
        true
    }

    /// [`decode_clip`] through [`Engine`] (every format; the reference of the fused kernel).
    fn decode_clip_ref(res: &[u8], c: &Clip, profile: u8, dst: &mut [u8]) {
        decode_clip_ref_with(res, c, profile, |i, v| {
            store_frame(dst, c, i, v);
            true
        });
    }

    /// [`decodes_to_clip`] through [`Engine`]: verifies in fixed stack chunks (at most 8 KiB),
    /// short-circuiting on the first mismatched chunk.
    fn decodes_to_clip_ref(res: &[u8], c: &Clip, profile: u8, want: &[u8]) -> bool {
        const CHUNK: usize = 256;
        let frame_bytes = c.channels * c.bps();
        let frames = c.frames();
        let mut buf = [0u8; CHUNK * MAX_CHANNELS * 4];
        let mut chunk_start = 0usize;
        decode_clip_ref_with(res, c, profile, |i, v| {
            let j = i - chunk_start;
            store_frame(&mut buf, c, j, v);
            let next = j + 1;
            if next == CHUNK || i + 1 == frames {
                let byte_off = chunk_start * frame_bytes;
                let byte_len = next * frame_bytes;
                if buf[..byte_len] != want[byte_off..byte_off + byte_len] {
                    return false;
                }
                chunk_start = i + 1;
            }
            true
        })
    }

    /// The cascade of [`Engine`] in one fused AVX2 pass per sample, for 16- and 24-bit signed
    /// little-endian PCM in one or two channels (other formats keep [`Engine`]).
    ///
    /// For each sign-LMS stage, the weight update of sample t and the dot product of sample t+1
    /// are one pass over the weights (`add_epi16` of the signed deltas, store, `madd_epi16`
    /// with the history). The 16-tap stage, the last 16 history values and deltas of the
    /// 256-tap stage, and the mixer's 8 own taps live in registers; the mixer energy is kept
    /// incrementally. The arithmetic is the one of [`Engine`]: same wrapping `i16` weights,
    /// same `i32` sums modulo 2^32 as [`dot_i16`], same shifts, clamps and reciprocal gain, so
    /// the output is identical sample for sample (checked against [`encode_clip_ref`] and
    /// [`decode_clip_ref`] in the tests). Only in the `encode` build: the decode-only build
    /// (the self-extractor) keeps the smaller [`Engine`] code.
    #[cfg(all(target_arch = "x86_64", feature = "encode"))]
    mod fused {
        use super::{Clip, PROFILE_CASCADE, RECIP, ROLL, ST_LS, ST_RS, sext, unzz, zz};
        use std::arch::x86_64::*;

        /// History length of the 256-tap stage: the layout and copy-back of `Nn`.
        const HN: usize = 256 + ROLL;

        /// State of one channel; all-zero bytes are the initial state except `pos`.
        #[repr(C, align(32))]
        struct Ch {
            /// 256-tap weights (32-byte aligned: first field of an aligned struct).
            w1: [i16; 256],
            /// 256-tap history, as `Nn::hist`.
            hist: [i16; HN],
            /// 256-tap deltas, stored already aged (`m >> 3`): they are only read once they are
            /// 17 or more samples old, after `Nn` has halved them three times.
            delta: [i16; HN],
            /// Mixer own weights and history, one `i64` lane per tap: taps 0, 2, 4, 6 in the
            /// even registers, 1, 3, 5, 7 in the odd ones. Weights use the low 32 bits.
            we: __m256i,
            wo: __m256i,
            he: __m256i,
            ho: __m256i,
            /// The last 16 history values and deltas of the 256-tap stage (delta lane 15 is the
            /// newest, not yet aged).
            rh1: __m256i,
            rd1: __m256i,
            /// 16-tap stage: weights, history, deltas.
            w2: __m256i,
            h2: __m256i,
            d2: __m256i,
            /// The mixer's own history again (ring, oldest at `rp & 7`) for the energy.
            ring: [i64; 8],
            /// Mixer cross-channel weights.
            cw: [i64; 2],
            /// Sum of squares of `ring`.
            e_own: i64,
            last: i64,
            avg1: i64,
            avg2: i64,
            pos: usize,
            rp: usize,
            /// Dot products for the next sample of the 256- and 16-tap stages.
            dot1: i32,
            dot2: i32,
        }

        #[inline]
        fn avx2() -> bool {
            cfg!(target_feature = "avx2") || std::is_x86_feature_detected!("avx2")
        }

        #[inline(always)]
        unsafe fn hsum32(acc: __m256i) -> i32 {
            // SAFETY (all helpers): callers run with AVX2 enabled (see `decode` / `encode`).
            unsafe {
                let s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                _mm_cvtsi128_si32(s)
            }
        }

        #[inline(always)]
        unsafe fn hsum64(acc: __m256i) -> i64 {
            unsafe {
                let s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
                let s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
                _mm_cvtsi128_si64(s)
            }
        }

        /// Lanes `v[1..16]` followed by `x`.
        #[inline(always)]
        unsafe fn shift_in(v: __m256i, x: i16) -> __m256i {
            unsafe {
                let n = _mm256_zextsi128_si256(_mm_cvtsi32_si128(x as u16 as i32));
                _mm256_alignr_epi8::<2>(_mm256_permute2x128_si256::<0x21>(v, n), v)
            }
        }

        /// `Nn::update` on the last 16 deltas: halves lanes 15, 14 and 8 (ages 1, 2 and 8),
        /// then shifts the new delta in.
        #[inline(always)]
        unsafe fn age_in(rd: __m256i, m: i64) -> __m256i {
            unsafe {
                let mask = _mm256_set_epi16(-1, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0);
                let t = _mm256_blendv_epi8(rd, _mm256_srai_epi16::<1>(rd), mask);
                shift_in(t, m as i16)
            }
        }

        /// Signed delta of `Nn::update` for input `v`, and the running mean update, without
        /// branches: `3 * a > 4 * avg` is `a > avg * 4 / 3` for integers `a, avg >= 0`, and
        /// the rounding term makes the shift a division by 16 truncated toward zero.
        #[inline(always)]
        fn mag(v: i64, avg: &mut i64) -> i64 {
            let a = v.unsigned_abs().min(1 << 40) as i64;
            let l = (a > 0) as u32 + (3 * a > 4 * *avg) as u32 + (a > 3 * *avg) as u32;
            let d = a - *avg;
            *avg += (d + ((d >> 63) & 15)) >> 4;
            let m = (4i64 << l) & !7; // 0, 8, 16, 32
            if v > 0 { m } else { -m }
        }

        #[cfg(test)]
        pub(super) fn test_mag(v: i64, avg: &mut i64) -> i64 {
            mag(v, avg)
        }

        /// Scalar mixer update of the own taps, for gains the vector path cannot take exactly.
        #[cold]
        #[inline(never)]
        fn mix_slow(we: &mut __m256i, wo: &mut __m256i, he: __m256i, ho: __m256i, g: i64) {
            for (wv, hv) in [(we, he), (wo, ho)] {
                // SAFETY: __m256i and [i64; 4] have the same size and every bit pattern is valid.
                let mut t: [i64; 4] = unsafe { std::mem::transmute(*wv) };
                let h: [i64; 4] = unsafe { std::mem::transmute(hv) };
                for i in 0..4 {
                    let w = t[i] as i32 as i64;
                    t[i] = (w + ((g * (h[i] as i32 as i64)) >> 16)).clamp(-(1 << 20), 1 << 20);
                }
                *wv = unsafe { std::mem::transmute::<[i64; 4], __m256i>(t) };
            }
        }

        /// The four predictions of `Engine::predict` (first order, mixer, 256, 16).
        type Pred = (i64, i64, i64, i64);

        impl Ch {
            #[inline(always)]
            unsafe fn predict<const FULL: bool>(&self, cross: [i64; 2], nsh: u32) -> Pred {
                unsafe {
                    // Leaky 31/32 predictor adapted from Monkey's Audio by Matthew T. Ashland (3-Clause BSD).
                    let p0 = (self.last * 31) >> 5;
                    let s = _mm256_add_epi64(_mm256_mul_epi32(self.we, self.he), _mm256_mul_epi32(self.wo, self.ho));
                    let s = hsum64(s) + self.cw[0] * cross[0] + self.cw[1] * cross[1];
                    let pm = s >> 14;
                    let a = if FULL { ((self.dot1 as i64 + (1 << 12)) >> 13) << nsh } else { 0 };
                    let b = ((self.dot2 as i64 + (1 << 10)) >> 11) << nsh;
                    (p0, pm, a, b)
                }
            }

            /// `Engine::update` for sample `x`; returns the first-order residual `s1`.
            #[inline(always)]
            unsafe fn update<const FULL: bool>(&mut self, x: i64, cross: [i64; 2], pr: Pred, nsh: u32) -> i64 {
                unsafe {
                    let (p0, pm, pa, pb) = pr;
                    let s1 = x - p0;
                    let cur = s1 - pm;
                    // ---- mixer (in_shift 0: weff <= 24)
                    let energy = 1024 + self.e_own + cross[0] * cross[0] + cross[1] * cross[1];
                    let out = cur.clamp(-(1 << 26), 1 << 26);
                    let k = 63 - energy.leading_zeros();
                    let e = (energy >> (k - 10)) as usize;
                    let g = (out * RECIP[(e - 1024) & 1023] as i64) >> (k - 6);
                    // |g * h| / 2^16 <= |out| * 2^11 * |h| / (1024 + h^2) <= 32 |out| < 2^28: the
                    // product fits 47 bits, so the logical shift leaves the exact i32 low half.
                    if g as i32 as i64 == g && out.unsigned_abs() < 1 << 23 {
                        let gv = _mm256_set1_epi32(g as i32);
                        let hi = _mm256_set1_epi32(1 << 20);
                        let lo = _mm256_set1_epi32(-(1 << 20));
                        let ae = _mm256_srli_epi64::<16>(_mm256_mul_epi32(gv, self.he));
                        let ao = _mm256_srli_epi64::<16>(_mm256_mul_epi32(gv, self.ho));
                        self.we = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(self.we, ae), lo), hi);
                        self.wo = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(self.wo, ao), lo), hi);
                    } else {
                        mix_slow(&mut self.we, &mut self.wo, self.he, self.ho, g);
                    }
                    for i in 0..2 {
                        self.cw[i] = (self.cw[i] + ((g * cross[i]) >> 16)).clamp(-(1 << 20), 1 << 20);
                    }
                    // history shift: even' = {s1, h1, h3, h5}, odd' = old even
                    let n = _mm256_zextsi128_si256(_mm_cvtsi64_si128(s1));
                    let t = _mm256_permute4x64_epi64::<0b10_01_00_00>(self.ho);
                    self.ho = self.he;
                    self.he = _mm256_blend_epi32::<0b0000_0011>(t, n);
                    let r = self.rp & 7;
                    let old = self.ring[r];
                    self.ring[r] = s1;
                    self.rp = self.rp.wrapping_add(1);
                    self.e_own += s1 * s1 - old * old;
                    // ---- stage 256
                    let o0 = if FULL { cur - pa } else { cur };
                    if FULL {
                        let v = cur >> nsh;
                        let m = mag(v, &mut self.avg1);
                        let hv = v.clamp(-32768, 32767) as i16;
                        let sv = _mm256_set1_epi16((o0 > 0) as i16 - (o0 < 0) as i16);
                        let p = self.pos;
                        debug_assert!((256..HN).contains(&p));
                        assert!(p < HN);
                        let pw = self.w1.as_mut_ptr();
                        let hp = self.hist.as_mut_ptr();
                        let dp = self.delta.as_mut_ptr();
                        // window of the next sample: hist[p - 255..=p]; deltas[p - 256..p]
                        // (the last 16 of both in rh1 / rd1). 256 <= p < HN: in bounds.
                        *hp.add(p) = hv;
                        *dp.add(p) = (m >> 3) as i16;
                        let ph = hp.add(p - 255) as *const i16;
                        let pd = dp.add(p - 256) as *const i16;
                        let mut acc = _mm256_setzero_si256();
                        let mut i = 0;
                        while i < 240 {
                            let w = pw.add(i) as *mut __m256i;
                            let d = _mm256_sign_epi16(_mm256_loadu_si256(pd.add(i) as *const __m256i), sv);
                            let nw = _mm256_add_epi16(d, _mm256_load_si256(w));
                            _mm256_store_si256(w, nw);
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(nw, _mm256_loadu_si256(ph.add(i) as *const __m256i)));
                            i += 16;
                        }
                        self.rh1 = shift_in(self.rh1, hv);
                        let w = pw.add(240) as *mut __m256i;
                        let nw = _mm256_add_epi16(_mm256_sign_epi16(self.rd1, sv), _mm256_load_si256(w));
                        _mm256_store_si256(w, nw);
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(nw, self.rh1));
                        self.rd1 = age_in(self.rd1, m);
                        self.dot1 = hsum32(acc);
                        self.pos = p + 1;
                        if self.pos == HN {
                            self.hist.copy_within(HN - 256.., 0);
                            self.delta.copy_within(HN - 256.., 0);
                            self.pos = 256;
                        }
                    }
                    // ---- stage 16
                    let o1 = o0 - pb;
                    let v = o0 >> nsh;
                    let m = mag(v, &mut self.avg2);
                    let hv = v.clamp(-32768, 32767) as i16;
                    let sv = _mm256_set1_epi16((o1 > 0) as i16 - (o1 < 0) as i16);
                    self.w2 = _mm256_add_epi16(self.w2, _mm256_sign_epi16(self.d2, sv));
                    self.d2 = age_in(self.d2, m);
                    self.h2 = shift_in(self.h2, hv);
                    self.dot2 = hsum32(_mm256_madd_epi16(self.w2, self.h2));
                    self.last = x;
                    s1
                }
            }
        }

        fn new_chans<const NCH: usize>() -> Box<[Ch; NCH]> {
            // SAFETY: every field of Ch is an integer, an integer array or __m256i, for which
            // all-zero bytes are valid (and the initial state of the cascade).
            let mut ch: Box<[Ch; NCH]> = unsafe { Box::new_zeroed().assume_init() };
            for k in ch.iter_mut() {
                k.pos = 256;
            }
            ch
        }

        /// Cross-channel taps of `Engine::predict` for channel `k`.
        #[inline(always)]
        fn cross<const NCH: usize>(k: usize, now0: i64, prev: [i64; 2]) -> [i64; 2] {
            if NCH < 2 {
                [0, 0]
            } else if k == 0 {
                [prev[1], 0]
            } else {
                [now0, prev[0]]
            }
        }

        /// Formats the kernel covers (the planes then follow from the width).
        #[inline]
        fn covers(c: &Clip) -> bool {
            (c.sfmt == 2 || c.sfmt == 3) && (1..=2).contains(&c.channels) && avx2()
        }

        enum DecOut<'a> {
            Write(&'a mut [u8]),
            Check(&'a [u8]),
        }

        fn run_dec(res: &[u8], c: &Clip, profile: u8, out: DecOut<'_>) -> Option<bool> {
            if profile != PROFILE_CASCADE || !covers(c) {
                return None;
            }
            // SAFETY: covers() checked AVX2 support.
            Some(unsafe {
                match (c.channels, c.bps(), c.planes()) {
                    (1, 2, 2) => dec::<1, 2, 2>(res, c, out),
                    (2, 2, 2) => dec::<2, 2, 2>(res, c, out),
                    (1, 3, 3) => dec::<1, 3, 3>(res, c, out),
                    (2, 3, 3) => dec::<2, 3, 3>(res, c, out),
                    (1, 3, 2) => dec::<1, 3, 2>(res, c, out),
                    (2, 3, 2) => dec::<2, 3, 2>(res, c, out),
                    _ => return None,
                }
            })
        }

        /// [`super::decode_clip`]; false (nothing written) when the clip is not covered.
        pub(super) fn decode(res: &[u8], c: &Clip, profile: u8, dst: &mut [u8]) -> bool {
            run_dec(res, c, profile, DecOut::Write(dst)).is_some()
        }

        /// [`super::decodes_to_clip`]; `None` when the clip is not covered.
        pub(super) fn decodes_to(res: &[u8], c: &Clip, profile: u8, want: &[u8]) -> Option<bool> {
            run_dec(res, c, profile, DecOut::Check(want))
        }

        /// [`super::encode_clip`]; None (nothing written) when the clip is not covered. The fast
        /// profile only serves the stereo trial, so it is covered for two channels only.
        pub(super) fn encode(src: &[u8], c: &Clip, profile: u8, frames: usize, dst: Option<&mut [u8]>) -> Option<u64> {
            if !covers(c) {
                return None;
            }
            let full = profile == PROFILE_CASCADE;
            // SAFETY: covers() checked AVX2 support.
            unsafe {
                Some(match (full, c.channels, c.bps(), c.planes()) {
                    (true, 1, 2, 2) => enc::<1, 2, 2, true>(src, c, frames, dst),
                    (true, 2, 2, 2) => enc::<2, 2, 2, true>(src, c, frames, dst),
                    (true, 1, 3, 3) => enc::<1, 3, 3, true>(src, c, frames, dst),
                    (true, 2, 3, 3) => enc::<2, 3, 3, true>(src, c, frames, dst),
                    (true, 1, 3, 2) => enc::<1, 3, 2, true>(src, c, frames, dst),
                    (true, 2, 3, 2) => enc::<2, 3, 2, true>(src, c, frames, dst),
                    (false, 2, 2, 2) => enc::<2, 2, 2, false>(src, c, frames, dst),
                    (false, 2, 3, 3) => enc::<2, 3, 3, false>(src, c, frames, dst),
                    (false, 2, 3, 2) => enc::<2, 3, 2, false>(src, c, frames, dst),
                    _ => return None,
                })
            }
        }

        #[target_feature(enable = "avx2")]
        fn dec<const NCH: usize, const B: usize, const PL: usize>(res: &[u8], c: &Clip, mut out: DecOut<'_>) -> bool {
            const CHUNK: usize = 1024;
            const { assert!(NCH * B <= 6) };
            let w = c.weff();
            let frames = c.frames();
            let total = frames * NCH;
            let out_len = match &out {
                DecOut::Write(d) => d.len(),
                DecOut::Check(want) => want.len(),
            };
            assert!(res.len() >= total * PL && out_len >= total * B && (9..=24).contains(&w));
            let nsh = w.saturating_sub(16);
            let lo = -(1i64 << (w - 1));
            let hi = (1i64 << (w - 1)) - 1;
            let mut ch = new_chans::<NCH>();
            let r = res.as_ptr();
            let sh = c.shift;
            let mut prev = [0i64; 2];
            let mut scratch = [0u8; CHUNK * 6];
            let mut base = 0usize;
            while base < frames {
                let n = (frames - base).min(CHUNK);
                let byte_off = base * NCH * B;
                let byte_len = n * NCH * B;
                let o = match &mut out {
                    DecOut::Write(d) => {
                        // SAFETY: byte_off + byte_len <= total * B <= d.len() (asserted above).
                        unsafe { d.as_mut_ptr().add(byte_off) }
                    }
                    DecOut::Check(_) => scratch.as_mut_ptr(),
                };
                for j in 0..n {
                    let i = base + j;
                    let mut v = [0i64; 2];
                    let mut now0 = 0;
                    for k in 0..NCH {
                        let cross = cross::<NCH>(k, now0, prev);
                        let st = &mut ch[k];
                        // SAFETY: AVX2 is enabled in this function; s < total, and the reads at
                        // pl * total + s < PL * total <= res.len() (asserted above).
                        unsafe {
                            let pr = st.predict::<true>(cross, nsh);
                            let p = (pr.0 + pr.1 + pr.2 + pr.3).clamp(lo, hi);
                            let s = k * frames + i;
                            let mut u = 0u64;
                            for pl in 0..PL {
                                u |= (*r.add(pl * total + s) as u64) << (8 * pl);
                            }
                            let x = sext(unzz(u) + p, w);
                            let s1 = st.update::<true>(x, cross, pr, nsh);
                            if k == 0 {
                                now0 = s1;
                            } else {
                                prev[1] = s1;
                            }
                            v[k] = x;
                        }
                    }
                    prev[0] = now0;
                    let mut s = v;
                    match c.stereo {
                        ST_LS => s[1] = sext(v[1] + v[0], w),
                        ST_RS => {
                            s[1] = v[0];
                            s[0] = sext(v[1] + v[0], w);
                        }
                        _ => {}
                    }
                    for (k, &x) in s.iter().enumerate().take(NCH) {
                        let y = (x << sh) as u32;
                        // SAFETY: (j * NCH + k) * B + b < n * NCH * B == byte_len; for Write,
                        // byte_off + byte_len <= total * B <= d.len(); for Check,
                        // byte_len <= CHUNK * NCH * B <= CHUNK * 6 == scratch.len().
                        unsafe {
                            let at = o.add((j * NCH + k) * B);
                            for b in 0..B {
                                *at.add(b) = (y >> (8 * b)) as u8;
                            }
                        }
                    }
                }
                if let DecOut::Check(want) = &out
                    && scratch[..byte_len] != want[byte_off..byte_off + byte_len]
                {
                    return false;
                }
                base += n;
            }
            true
        }

        #[target_feature(enable = "avx2")]
        fn enc<const NCH: usize, const B: usize, const PL: usize, const FULL: bool>(
            src: &[u8],
            c: &Clip,
            frames: usize,
            mut dst: Option<&mut [u8]>,
        ) -> u64 {
            let w = c.weff();
            let all = c.frames();
            let total = all * NCH;
            assert!(frames <= all && src.len() >= total * B && (9..=24).contains(&w));
            assert!(dst.as_ref().is_none_or(|d| d.len() >= total * PL));
            let nsh = w.saturating_sub(16);
            let lo = -(1i64 << (w - 1));
            let hi = (1i64 << (w - 1)) - 1;
            let mut ch = new_chans::<NCH>();
            let sp = src.as_ptr();
            let sh = c.shift;
            let mut cost = 0u64;
            let mut prev = [0i64; 2];
            for i in 0..frames {
                let mut v = [0i64; 2];
                for (k, x) in v.iter_mut().enumerate().take(NCH) {
                    let mut raw = 0u32;
                    // SAFETY: (i * NCH + k) * B + b < total * B <= src.len() (asserted above).
                    unsafe {
                        let at = sp.add((i * NCH + k) * B);
                        for b in 0..B {
                            raw |= (*at.add(b) as u32) << (8 * b);
                        }
                    }
                    *x = sext(raw as i64, 8 * B as u32) >> sh;
                }
                match c.stereo {
                    ST_LS => v[1] = sext(v[1] - v[0], w),
                    ST_RS => {
                        let (l, r) = (v[0], v[1]);
                        v[0] = r;
                        v[1] = sext(l - r, w);
                    }
                    _ => {}
                }
                let mut now0 = 0;
                for (k, &x) in v.iter().enumerate().take(NCH) {
                    let cross = cross::<NCH>(k, now0, prev);
                    let st = &mut ch[k];
                    // SAFETY: AVX2 is enabled in this function.
                    let pr = unsafe { st.predict::<FULL>(cross, nsh) };
                    let p = (pr.0 + pr.1 + pr.2 + pr.3).clamp(lo, hi);
                    let u = zz(x - p, w);
                    cost += (64 - u.leading_zeros()) as u64;
                    if let Some(d) = dst.as_deref_mut() {
                        let s = k * all + i;
                        for pl in 0..PL {
                            d[pl * total + s] = (u >> (8 * pl)) as u8;
                        }
                    }
                    // SAFETY: as above.
                    let s1 = unsafe { st.update::<FULL>(x, cross, pr, nsh) };
                    if k == 0 {
                        now0 = s1;
                    } else {
                        prev[1] = s1;
                    }
                }
                prev[0] = now0;
            }
            cost
        }
    }

    /// Picks the stereo mode with the smallest residual bit total on the first 16,384 frames,
    /// coded with the fast profile (the choice only affects size, never correctness).
    fn choose_stereo(p: &[u8], c: &mut Clip) {
        if c.channels != 2 {
            return;
        }
        let src = &p[c.offset..c.offset + c.bytes];
        let frames = c.frames().min(1 << 14);
        let mut best = (u64::MAX, ST_INDEP);
        for mode in [ST_INDEP, ST_LS, ST_RS] {
            c.stereo = mode;
            let cost = encode_clip(src, c, PROFILE_FAST, frames, None);
            if cost < best.0 {
                best = (cost, mode);
            }
        }
        c.stereo = best.1;
    }

    pub fn encode(p: &[u8], out: &mut Vec<u8>, profile: u8) -> bool {
        let n = p.len();
        if n as u64 > MAX_TOTAL - 6 || !(profile == PROFILE_CASCADE || profile == PROFILE_FAST) {
            return false;
        }
        let mut clips: Vec<Clip> = find_clips(p).into_iter().filter_map(|c| analyse(p, c)).collect();
        if clips.is_empty() || (clips.len() * RECORD) as u64 > MAX_TOTAL - 6 - n as u64 {
            return false;
        }
        let pcm: usize = clips.iter().map(|c| c.bytes).sum();
        if pcm <= n / 2 {
            return false;
        }
        for c in clips.iter_mut() {
            choose_stereo(p, c);
        }
        write_stream(p, &clips, profile, out);
        true
    }

    /// FORMAT 2 for headerless PCM: `p[phase..]` holds whole frames of `channels` x `sfmt`
    /// samples (a segment that continues a clip whose header was in an earlier segment);
    /// bytes before `phase` and a trailing partial frame stay literal. The decoder needs no
    /// hint: the stream is an ordinary FORMAT 2 stream with one clip. Returns false when the
    /// format is invalid or the samples cannot be coded exactly (inexact float).
    pub fn encode_raw(p: &[u8], out: &mut Vec<u8>, profile: u8, channels: usize, sfmt: u8, phase: usize) -> bool {
        let n = p.len();
        if n as u64 > MAX_TOTAL - 6 - RECORD as u64 || phase >= n || !(profile == PROFILE_CASCADE || profile == PROFILE_FAST) {
            return false;
        }
        let Some(mut c) = make_clip(phase, n - phase, channels, sfmt).and_then(|c| analyse(p, c)) else {
            return false;
        };
        choose_stereo(p, &mut c);
        write_stream(p, &[c], profile, out);
        true
    }

    fn write_stream(p: &[u8], clips: &[Clip], profile: u8, out: &mut Vec<u8>) {
        let n = p.len();
        out.clear();
        let body: usize = n - clips.iter().map(|c| c.bytes - c.residual_bytes()).sum::<usize>();
        out.reserve(6 + clips.len() * RECORD + body);
        out.push(FORMAT);
        out.push(profile);
        put_u32(out, clips.len() as u32);
        for c in clips {
            put_u32(out, c.offset as u32);
            put_u32(out, c.bytes as u32);
            out.extend_from_slice(&[c.channels as u8, c.sfmt, c.width as u8, c.shift as u8, c.stereo, c.aux]);
        }
        let mut prev = 0usize;
        for c in clips {
            out.extend_from_slice(&p[prev..c.offset]);
            let at = out.len();
            out.resize(at + c.residual_bytes(), 0);
            encode_clip(&p[c.offset..c.offset + c.bytes], c, profile, c.frames(), Some(&mut out[at..]));
            prev = c.offset + c.bytes;
        }
        out.extend_from_slice(&p[prev..]);
    }

    /// Parses and validates the header; returns (profile, clips, body offset, output size).
    fn parse_header(p: &[u8]) -> Option<(u8, Vec<Clip>, usize, usize)> {
        let n = p.len();
        if n < 6 || p[0] != FORMAT {
            return None;
        }
        let profile = p[1];
        let count = get_u32(&p[2..6]) as usize;
        if count == 0 || count > (n - 6) / RECORD {
            return None;
        }
        let body_at = 6 + count * RECORD;
        let body_len = n - body_at;
        let mut clips = Vec::with_capacity(count);
        let mut orig_end = 0usize; // end of the previous clip in the original
        let mut body_pos = 0usize; // matching position in the body
        for i in 0..count {
            let r = &p[6 + i * RECORD..6 + (i + 1) * RECORD];
            let c = Clip {
                offset: get_u32(&r[0..4]) as usize,
                bytes: get_u32(&r[4..8]) as usize,
                channels: r[8] as usize,
                sfmt: r[9],
                width: r[10] as u32,
                shift: r[11] as u32,
                stereo: r[12],
                aux: r[13],
            };
            if !c.valid(profile) || c.offset < orig_end {
                return None;
            }
            let gap = c.offset - orig_end;
            let res = c.residual_bytes();
            body_pos = body_pos.checked_add(gap)?.checked_add(res)?;
            if body_pos > body_len {
                return None;
            }
            orig_end = c.offset.checked_add(c.bytes)?;
            clips.push(c);
        }
        let out_len = orig_end as u64 + (body_len - body_pos) as u64;
        if out_len > MAX_TOTAL {
            return None;
        }
        Some((profile, clips, body_at, out_len as usize))
    }

    pub fn decode(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
        let Some((profile, clips, body_at, out_len)) = parse_header(p) else { return false };
        if out_len > max_out {
            return false;
        }
        let body = &p[body_at..];
        let mut restored = Vec::with_capacity(out_len);
        let mut orig_end = 0usize;
        let mut bp = 0usize;
        for c in &clips {
            let gap = c.offset - orig_end;
            restored.extend_from_slice(&body[bp..bp + gap]);
            bp += gap;
            let at = restored.len();
            restored.resize(at + c.bytes, 0);
            let res = c.residual_bytes();
            decode_clip(&body[bp..bp + res], c, profile, &mut restored[at..]);
            bp += res;
            orig_end = c.offset + c.bytes;
        }
        restored.extend_from_slice(&body[bp..]);
        debug_assert_eq!(restored.len(), out_len);
        *out = restored;
        true
    }

    #[cfg(test)]
    pub(crate) fn test_dot(w: &[i16], h: &[i16]) -> i32 {
        dot_i16(w, h)
    }

    #[cfg(test)]
    pub(crate) fn test_adapt(w: &mut [i16], d: &[i16], neg: bool) {
        adapt_i16(w, d, neg)
    }

    pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
        let Some((profile, clips, body_at, out_len)) = parse_header(p) else { return false };
        if out_len != want.len() {
            return false;
        }
        let body = &p[body_at..];
        let mut orig_end = 0usize;
        let mut bp = 0usize;
        for c in &clips {
            let gap = c.offset - orig_end;
            if body[bp..bp + gap] != want[orig_end..c.offset] {
                return false;
            }
            bp += gap + c.residual_bytes();
            orig_end = c.offset + c.bytes;
        }
        if body[bp..] != want[orig_end..] {
            return false;
        }
        let mut orig_end = 0usize;
        let mut bp = 0usize;
        for c in &clips {
            bp += c.offset - orig_end;
            let res = c.residual_bytes();
            if !decodes_to_clip(&body[bp..bp + res], c, profile, &want[c.offset..c.offset + c.bytes]) {
                return false;
            }
            bp += res;
            orig_end = c.offset + c.bytes;
        }
        true
    }

    #[cfg(all(test, target_arch = "x86_64", feature = "encode"))]
    mod fused_tests {
        use super::*;

        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                self.0 >> 11
            }
        }

        /// Interleaved samples of `kind` (0 tones + noise, 1 full-scale square, 2 silence,
        /// 3 white noise over the full range), low `shift` bits cleared.
        fn samples(kind: u8, frames: usize, ch: usize, bits: u32, shift: u32, seed: u64) -> Vec<i64> {
            let mut r = Rng(seed);
            let lo = -(1i64 << (bits - 1));
            let hi = (1i64 << (bits - 1)) - 1;
            let mut out = Vec::with_capacity(frames * ch);
            for i in 0..frames {
                for k in 0..ch {
                    let v = match kind {
                        0 => {
                            let t = i as f64 + 0.37 * k as f64;
                            let a = (hi as f64) * 0.45;
                            let x = a * (t * 0.031).sin() + a * 0.4 * (t * 0.177 + k as f64).sin();
                            x as i64 + (r.next() % 64) as i64 - 32
                        }
                        1 => {
                            if (i / 37) % 2 == 0 {
                                hi
                            } else {
                                lo
                            }
                        }
                        2 => 0,
                        _ => lo + (r.next() % (1u64 << bits)) as i64,
                    };
                    out.push((v.clamp(lo, hi) >> shift) << shift);
                }
            }
            out
        }

        fn pack(s: &[i64], b: usize) -> Vec<u8> {
            let mut out = Vec::with_capacity(s.len() * b);
            for &v in s {
                out.extend_from_slice(&(v as u32).to_le_bytes()[..b]);
            }
            out
        }

        fn clip(frames: usize, ch: usize, b: usize, shift: u32, stereo: u8) -> Clip {
            Clip {
                offset: 0,
                bytes: frames * ch * b,
                channels: ch,
                sfmt: b as u8,
                width: 8 * b as u32,
                shift,
                stereo,
                aux: 0,
            }
        }

        /// Fused and reference agree on the residual planes, the trial cost and the inverse
        /// (also on arbitrary residual bytes, which drive the cascade to extreme states).
        fn check(src: &[u8], c: &Clip, seed: u64) {
            let frames = c.frames();
            let n = c.residual_bytes();
            for profile in [PROFILE_CASCADE, PROFILE_FAST] {
                for used in [frames, frames / 2] {
                    let mut r1 = vec![0u8; n];
                    let mut r2 = vec![0u8; n];
                    let c1 = encode_clip_ref(src, c, profile, used, Some(&mut r1));
                    let got = fused::encode(src, c, profile, used, Some(&mut r2));
                    if profile == PROFILE_FAST && c.channels == 1 {
                        assert_eq!(got, None);
                        continue;
                    }
                    assert_eq!(got, Some(c1), "cost {c:?} profile {profile} frames {used}");
                    assert!(r1 == r2, "residual {c:?} profile {profile} frames {used}");
                    assert_eq!(fused::encode(src, c, profile, used, None), Some(c1));
                    if profile == PROFILE_CASCADE && used == frames {
                        let mut d1 = vec![0u8; c.bytes];
                        let mut d2 = vec![0u8; c.bytes];
                        decode_clip_ref(&r1, c, profile, &mut d1);
                        assert!(fused::decode(&r1, c, profile, &mut d2));
                        assert!(d1 == src && d2 == src, "inverse {c:?}");
                        assert_eq!(fused::decodes_to(&r1, c, profile, src), Some(true), "decodes_to {c:?}");
                        if !src.is_empty() {
                            let mut flipped = src.to_vec();
                            let last = flipped.len() - 1;
                            flipped[last] ^= 1;
                            assert_eq!(fused::decodes_to(&r1, c, profile, &flipped), Some(false), "decodes_to mismatch {c:?}");
                        }
                    }
                }
            }
            let mut r = Rng(seed);
            let junk: Vec<u8> = (0..n).map(|_| r.next() as u8).collect();
            let mut d1 = vec![0u8; c.bytes];
            let mut d2 = vec![0u8; c.bytes];
            decode_clip_ref(&junk, c, PROFILE_CASCADE, &mut d1);
            assert!(fused::decode(&junk, c, PROFILE_CASCADE, &mut d2));
            assert!(d1 == d2, "inverse of arbitrary residuals {c:?}");
            assert_eq!(fused::decodes_to(&junk, c, PROFILE_CASCADE, &d1), Some(true), "decodes_to junk {c:?}");
        }

        #[test]
        fn fused_cascade_matches_engine_sample_for_sample() {
            let mut seed = 1;
            for b in [2usize, 3] {
                let shifts: &[u32] = if b == 2 { &[0, 3] } else { &[0, 4, 8] };
                for &shift in shifts {
                    for ch in [1usize, 2] {
                        let modes: &[u8] = if ch == 2 { &[ST_INDEP, ST_LS, ST_RS] } else { &[ST_INDEP] };
                        for &stereo in modes {
                            for frames in [0usize, 1, 2, 15, 16, 17, 255, 256, 257, 3000] {
                                for kind in 0..4u8 {
                                    seed += 1;
                                    let s = samples(kind, frames, ch, 8 * b as u32, shift, seed);
                                    let src = pack(&s, b);
                                    check(&src, &clip(frames, ch, b, shift, stereo), seed);
                                }
                            }
                        }
                    }
                }
            }
        }

        #[test]
        fn fused_mag_matches_nn_update() {
            let mut r = Rng(7);
            let mut vals: Vec<i64> = vec![0, 1, -1, 2, 3, 4, 5, 32767, -32768, 1 << 40, (1 << 40) + 5, -(1 << 41)];
            vals.extend((0..20000).map(|i| {
                let x = r.next() as i64;
                (x % (1 << (i % 42 + 1))) - (1 << (i % 42))
            }));
            let mut avg_a = 0i64;
            let mut avg_b = 0i64;
            for &v in &vals {
                // `Nn::update`
                let a = v.unsigned_abs().min(1 << 40) as i64;
                let m: i64 = if a > avg_b * 3 {
                    32
                } else if a > avg_b * 4 / 3 {
                    16
                } else if a > 0 {
                    8
                } else {
                    0
                };
                let want = if v > 0 {
                    m
                } else if v < 0 {
                    -m
                } else {
                    0
                };
                avg_b += (a - avg_b) / 16;
                assert_eq!(fused::test_mag(v, &mut avg_a), want, "v {v}");
                assert_eq!(avg_a, avg_b);
            }
        }

        #[test]
        fn fused_leaves_other_formats_to_engine() {
            for (ch, sfmt) in [(1usize, 1u8 | SF_UNSIGNED), (2, 2 | SF_BE), (1, 4 | SF_FLOAT), (3, 2), (1, 4)] {
                let b = (sfmt & SF_BYTES) as usize;
                let mut c = clip(300, ch, b, 0, ST_INDEP);
                c.sfmt = sfmt;
                if sfmt & SF_FLOAT != 0 {
                    c.width = 24;
                }
                let src = vec![0u8; c.bytes];
                let mut dst = vec![0u8; c.bytes];
                let res = vec![0u8; c.residual_bytes()];
                assert!(!fused::decode(&res, &c, PROFILE_CASCADE, &mut dst));
                assert_eq!(fused::decodes_to(&res, &c, PROFILE_CASCADE, &src), None);
                assert_eq!(fused::encode(&src, &c, PROFILE_CASCADE, c.frames(), None), None);
            }
            // 16-bit with 8 or more wasted bits: one plane, not covered
            let c = clip(300, 2, 2, 8, ST_INDEP);
            assert_eq!(fused::encode(&vec![0u8; c.bytes], &c, PROFILE_CASCADE, 300, None), None);
        }

        /// The universal-v2 audio files, when the corpus is present next to the worktree:
        /// every clip, its three stereo trials and its inverse match the reference.
        #[test]
        fn fused_cascade_matches_engine_on_corpus_audio() {
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../corpus/universal-v2/09_media_uncompressed");
            let names = ["audio_beethoven_pcm24.wav", "audio_openslr_yesno_wav.tar", "audio_speech_pcm16.wav", "media_wav.tar"];
            let mut seen = 0;
            for name in names {
                let Ok(p) = std::fs::read(dir.join(name)) else {
                    eprintln!("skipped: {name} not found in {}", dir.display());
                    continue;
                };
                seen += 1;
                let clips: Vec<Clip> = find_clips(&p).into_iter().filter_map(|c| analyse(&p, c)).collect();
                assert!(!clips.is_empty(), "{name}: no clip");
                let mut covered = 0;
                for mut c in clips {
                    let src = &p[c.offset..c.offset + c.bytes];
                    if c.channels == 2 {
                        let frames = c.frames().min(1 << 14);
                        for mode in [ST_INDEP, ST_LS, ST_RS] {
                            c.stereo = mode;
                            let want = encode_clip_ref(src, &c, PROFILE_FAST, frames, None);
                            let got = fused::encode(src, &c, PROFILE_FAST, frames, None);
                            assert!(got.is_none() || got == Some(want), "{name}: stereo trial");
                        }
                    }
                    choose_stereo(&p, &mut c);
                    let n = c.residual_bytes();
                    let mut r1 = vec![0u8; n];
                    let mut r2 = vec![0u8; n];
                    encode_clip_ref(src, &c, PROFILE_CASCADE, c.frames(), Some(&mut r1));
                    encode_clip(src, &c, PROFILE_CASCADE, c.frames(), Some(&mut r2));
                    assert!(r1 == r2, "{name}: residual of {c:?}");
                    let mut d1 = vec![0u8; c.bytes];
                    decode_clip_ref(&r1, &c, PROFILE_CASCADE, &mut d1);
                    assert!(d1 == src, "{name}: reference inverse");
                    let mut d2 = vec![0u8; c.bytes];
                    if fused::decode(&r1, &c, PROFILE_CASCADE, &mut d2) {
                        covered += 1;
                        assert!(d2 == src, "{name}: fused inverse of {c:?}");
                    }
                }
                eprintln!("{name}: {covered} clips through the fused kernel");
                assert!(covered > 0, "{name}: no clip covered by the fused kernel");
            }
            eprintln!("corpus audio files checked: {seen}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Integer-only deterministic test signal (identical bytes on every platform): two
    /// integer resonators plus LCG noise, `bits`-bit samples, channel 1 a scaled, delayed copy
    /// of channel 0 plus its own noise.
    fn signal(frames: usize, channels: usize, bits: u32, seed: u64) -> Vec<Vec<i64>> {
        let mut s = seed | 1;
        let mut rnd = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as i64 & 0xffff) - 0x8000
        };
        let amp = 1i64 << (bits - 3);
        let (mut a1, mut a2, mut b1, mut b2) = (amp, 0i64, amp / 3, 0i64);
        let mut ch0 = Vec::with_capacity(frames);
        for _ in 0..frames {
            let a = (32420 * a1 >> 14) - a2; // ~ 2 cos(w) with w small
            a2 = a1;
            a1 = a;
            let b = (28000 * b1 >> 14) - b2;
            b2 = b1;
            b1 = b;
            ch0.push(((a + b) >> 1) + (rnd() >> (19 - bits.min(19))));
        }
        let lo = -(1i64 << (bits - 1));
        let hi = (1i64 << (bits - 1)) - 1;
        (0..channels)
            .map(|c| {
                (0..frames)
                    .map(|i| {
                        let base = if c == 0 { ch0[i] } else { ch0[i.saturating_sub(3 * c)] * 3 / 4 };
                        (base + if c == 0 { 0 } else { rnd() >> (20 - bits.min(20)) }).clamp(lo, hi)
                    })
                    .collect()
            })
            .collect()
    }

    fn pack(chans: &[Vec<i64>], bytes: usize, unsigned8: bool, be: bool) -> Vec<u8> {
        let mut d = Vec::new();
        for i in 0..chans[0].len() {
            for ch in chans {
                let v = if unsigned8 { (ch[i] + 128) as u32 } else { ch[i] as u32 };
                let le = v.to_le_bytes();
                if be {
                    d.extend(le[..bytes].iter().rev());
                } else {
                    d.extend_from_slice(&le[..bytes]);
                }
            }
        }
        d
    }

    fn wav(fmt_tag: u16, channels: usize, bits: u16, data: &[u8], extensible: Option<(u16, u16)>) -> Vec<u8> {
        let mut f = Vec::new();
        let ba = channels as u16 * bits / 8;
        let tag = if extensible.is_some() { 0xFFFEu16 } else { fmt_tag };
        f.extend_from_slice(&tag.to_le_bytes());
        f.extend_from_slice(&(channels as u16).to_le_bytes());
        f.extend_from_slice(&44100u32.to_le_bytes());
        f.extend_from_slice(&(44100 * ba as u32).to_le_bytes());
        f.extend_from_slice(&ba.to_le_bytes());
        f.extend_from_slice(&bits.to_le_bytes());
        if let Some((valid, sub)) = extensible {
            f.extend_from_slice(&22u16.to_le_bytes());
            f.extend_from_slice(&valid.to_le_bytes());
            f.extend_from_slice(&3u32.to_le_bytes());
            f.extend_from_slice(&sub.to_le_bytes());
            f.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]);
        }
        let mut w = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        w.extend_from_slice(&(f.len() as u32).to_le_bytes());
        w.extend_from_slice(&f);
        w.extend_from_slice(b"LIST\x04\0\0\0abcd");
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(data.len() as u32).to_le_bytes());
        w.extend_from_slice(data);
        if data.len() % 2 == 1 {
            w.push(0);
        }
        let riff = (w.len() - 8) as u32;
        w[4..8].copy_from_slice(&riff.to_le_bytes());
        w
    }

    fn aiff(channels: usize, bits: u16, frames: usize, data: &[u8], comp: Option<&[u8; 4]>) -> Vec<u8> {
        let mut comm = Vec::new();
        comm.extend_from_slice(&(channels as u16).to_be_bytes());
        comm.extend_from_slice(&(frames as u32).to_be_bytes());
        comm.extend_from_slice(&bits.to_be_bytes());
        comm.extend_from_slice(&[0x40, 0x0E, 0xAC, 0x44, 0, 0, 0, 0, 0, 0]); // 44100 Hz
        if let Some(c) = comp {
            comm.extend_from_slice(c);
            comm.extend_from_slice(&[0, 0]); // empty pstring, padded
        }
        let mut w = b"FORM\0\0\0\0".to_vec();
        w.extend_from_slice(if comp.is_some() { b"AIFC" } else { b"AIFF" });
        w.extend_from_slice(b"COMM");
        w.extend_from_slice(&(comm.len() as u32).to_be_bytes());
        w.extend_from_slice(&comm);
        w.extend_from_slice(b"SSND");
        w.extend_from_slice(&((data.len() + 8) as u32).to_be_bytes());
        w.extend_from_slice(&[0; 8]);
        w.extend_from_slice(data);
        let form = (w.len() - 8) as u32;
        w[4..8].copy_from_slice(&form.to_be_bytes());
        w
    }

    fn tar_member(name: &str, body: &[u8]) -> Vec<u8> {
        let mut h = vec![0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..107].copy_from_slice(b"0000644");
        h[124..135].copy_from_slice(format!("{:011o}", body.len()).as_bytes());
        h[136..147].copy_from_slice(b"00000000000");
        h[156] = b'0';
        h[257..262].copy_from_slice(b"ustar");
        h[148..156].copy_from_slice(b"        ");
        let sum: u32 = h.iter().map(|&b| b as u32).sum();
        h[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        let mut m = h;
        m.extend_from_slice(body);
        m.resize(m.len().div_ceil(512) * 512, 0);
        m
    }

    /// Encodes with FORMAT 2, checks the format byte, the exact roundtrip and decodes_to.
    fn roundtrip_v2(input: &[u8]) -> Vec<u8> {
        let mut enc = Vec::new();
        assert!(encode(input, &mut enc), "encode refused the input");
        assert_eq!(enc[0], v2::FORMAT);
        let mut dec = Vec::new();
        assert!(decode(&enc, &mut dec));
        assert!(dec == input, "FORMAT 2 roundtrip mismatch");
        assert!(decodes_to(&enc, input));
        let mut wrong = input.to_vec();
        let k = wrong.len() - 3;
        wrong[k] ^= 1;
        assert!(!decodes_to(&enc, &wrong));
        enc
    }

    /// Order-0 entropy of a byte string in bits (a codec-free size proxy).
    fn entropy_bits(d: &[u8]) -> f64 {
        let mut h = [0usize; 256];
        for &b in d {
            h[b as usize] += 1;
        }
        let n = d.len() as f64;
        h.iter().filter(|&&c| c > 0).map(|&c| -(c as f64) * (c as f64 / n).log2()).sum()
    }

    #[test]
    fn format1_streams_still_decode_bit_exact() {
        // Golden FORMAT 1 output: SHA-like FNV-1a of the encoder output for a fixed input,
        // pinned from develop@624952f (before FORMAT 2). Both modes must keep encoding and
        // decoding exactly as before.
        let pcm = pack(&signal(5000, 2, 16, 7), 2, false, false);
        let w = wav(1, 2, 16, &pcm, None);
        for (mode, golden) in [(Mode::Delta, GOLDEN_F1_DELTA), (Mode::Nlms, GOLDEN_F1_NLMS)] {
            let mut enc = Vec::new();
            assert!(encode_with_mode(&w, &mut enc, mode));
            assert_eq!(enc[0], 1);
            assert_eq!(enc[1], mode as u8);
            assert_eq!(fnv1a(&enc), golden, "FORMAT 1 {mode:?} bytes changed");
            let mut dec = Vec::new();
            assert!(decode(&enc, &mut dec));
            assert_eq!(dec, w);
            assert!(decodes_to(&enc, &w));
        }
    }

    const GOLDEN_F1_DELTA: u64 = 0x271a_1a03_4795_d4b6;
    const GOLDEN_F1_NLMS: u64 = 0xa9f0_290b_edde_91bd;

    fn fnv1a(d: &[u8]) -> u64 {
        d.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    /// FORMAT 2 bytes are pinned so that the AVX2 build and the scalar build (and any other
    /// platform) are checked to write the same stream: run the tests with and without
    /// `-C target-cpu=x86-64-v3`.
    #[test]
    fn format2_bytes_are_pinned() {
        let pcm = pack(&signal(6000, 2, 24, 31), 3, false, false);
        let w = wav(1, 2, 24, &pcm, None);
        let enc = roundtrip_v2(&w);
        assert_eq!(fnv1a(&enc), GOLDEN_F2, "FORMAT 2 bytes changed: 0x{:016x}", fnv1a(&enc));
    }

    const GOLDEN_F2: u64 = 0xfa48_ee34_c519_3f88;

    #[test]
    fn pcm16_stereo_v2_beats_v1() {
        let pcm = pack(&signal(40000, 2, 16, 1), 2, false, false);
        let w = wav(1, 2, 16, &pcm, None);
        let enc2 = roundtrip_v2(&w);
        let mut enc1 = Vec::new();
        assert!(encode_with_mode(&w, &mut enc1, Mode::Nlms));
        let (e1, e2) = (entropy_bits(&enc1), entropy_bits(&enc2));
        assert!(e2 < e1 * 0.97, "FORMAT 2 entropy {e2:.0} not below FORMAT 1 {e1:.0}");
    }

    #[test]
    fn formats_8_16_24_32_bit_roundtrip() {
        // 8-bit WAV is unsigned; 24 and 32-bit signed little-endian.
        for (bits, ch) in [(8u32, 1usize), (8, 2), (16, 1), (24, 2), (32, 2), (16, 6)] {
            let s = signal(3000, ch, bits, bits as u64 + ch as u64);
            let pcm = pack(&s, (bits / 8) as usize, bits == 8, false);
            roundtrip_v2(&wav(1, ch, bits as u16, &pcm, None));
        }
    }

    #[test]
    fn extensible_24_in_32_removes_wasted_bits() {
        let s: Vec<Vec<i64>> = signal(3000, 2, 24, 3).into_iter().map(|c| c.into_iter().map(|v| v << 8).collect()).collect();
        let pcm = pack(&s, 4, false, false);
        let w = wav(1, 2, 32, &pcm, Some((24, 1)));
        let enc = roundtrip_v2(&w);
        // wasted 8 bits => 3 residual planes instead of 4: the body is shorter than the input
        assert!(enc.len() < w.len() - pcm.len() / 5, "wasted bits not removed");
        assert_eq!(enc[6 + 11], 8, "shift byte");
    }

    #[test]
    fn float32_integer_exact_roundtrip_and_inexact_refused() {
        let s = signal(3000, 2, 16, 5);
        let mut pcm = Vec::new();
        for i in 0..3000 {
            for ch in &s {
                pcm.extend_from_slice(&((ch[i] as f32) / 32768.0).to_le_bytes());
            }
        }
        let w = wav(3, 2, 32, &pcm, None);
        let enc = roundtrip_v2(&w);
        assert_eq!(enc[6 + 13], 15, "float scale 2^15");
        // the same through WAVE_FORMAT_EXTENSIBLE with the float sub-format
        roundtrip_v2(&wav(3, 2, 32, &pcm, Some((32, 3))));
        // a float signal with full mantissas has no exact integer image: not coded
        let mut inexact = pcm.clone();
        for (k, c) in inexact.chunks_exact_mut(4).enumerate() {
            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * 0.773_1 + (k as f32) * 1e-9;
            c.copy_from_slice(&f.to_le_bytes());
        }
        let mut enc = Vec::new();
        assert!(!encode(&wav(3, 2, 32, &inexact, None), &mut enc));
        // -0.0 has no integer image either
        let mut negzero = pcm.clone();
        negzero[100..104].copy_from_slice(&(-0.0f32).to_le_bytes());
        assert!(!encode(&wav(3, 2, 32, &negzero, None), &mut enc));
    }

    #[test]
    fn aiff_and_aifc_roundtrip() {
        let s = signal(3000, 2, 16, 9);
        let be = pack(&s, 2, false, true);
        roundtrip_v2(&aiff(2, 16, 3000, &be, None));
        roundtrip_v2(&aiff(2, 16, 3000, &be, Some(b"NONE")));
        let le = pack(&s, 2, false, false);
        roundtrip_v2(&aiff(2, 16, 3000, &le, Some(b"sowt")));
        let s24 = signal(2000, 1, 24, 2);
        roundtrip_v2(&aiff(1, 24, 2000, &pack(&s24, 3, false, true), None));
        // 12-bit AIFF: left-justified in 2 bytes, 4 wasted bits
        let s12: Vec<Vec<i64>> = signal(2000, 1, 12, 4).into_iter().map(|c| c.into_iter().map(|v| v << 4).collect()).collect();
        roundtrip_v2(&aiff(1, 12, 2000, &pack(&s12, 2, false, true), None));
    }

    #[test]
    fn tar_of_mixed_members_roundtrip() {
        let a = wav(1, 2, 16, &pack(&signal(4000, 2, 16, 11), 2, false, false), None);
        let b = wav(1, 1, 24, &pack(&signal(3000, 1, 24, 12), 3, false, false), None);
        let mut t = tar_member("a.wav", &a);
        t.extend(tar_member("notes.txt", b"not audio at all\n"));
        t.extend(tar_member("b.wav", &b));
        t.extend(vec![0u8; 1024]);
        let enc = roundtrip_v2(&t);
        assert_eq!(get_u32(&enc[2..6]), 2, "two clips");
    }

    #[test]
    fn identical_channels_pick_a_side_mode() {
        let mono = signal(20000, 1, 16, 21).remove(0);
        let pcm = pack(&[mono.clone(), mono], 2, false, false);
        let enc = roundtrip_v2(&wav(1, 2, 16, &pcm, None));
        assert_ne!(enc[6 + 12], 0, "L == R should select L/S or R/S");
    }

    #[test]
    fn truncated_riff_and_odd_tail_roundtrip() {
        let pcm = pack(&signal(5000, 2, 16, 13), 2, false, false);
        let mut w = wav(1, 2, 16, &pcm, None);
        // a segment cut inside the data chunk: RIFF and data sizes claim more than present
        w.truncate(w.len() - 1001);
        let enc = roundtrip_v2(&w);
        // the cut leaves a partial frame: it stays literal after the clip
        let bytes = get_u32(&enc[10..14]) as usize;
        assert_eq!(bytes % 4, 0);
    }

    #[test]
    fn headerless_continuation_segment_roundtrip() {
        // a WAV cut in two at an arbitrary byte: segment 1 keeps the header (truncated RIFF),
        // segment 2 is headerless PCM continuing it, at a phase that re-aligns the frames
        let pcm = pack(&signal(20000, 2, 24, 41), 3, false, false);
        let w = wav(1, 2, 24, &pcm, None);
        let data_at = w.len() - pcm.len();
        let cut = 40_001;
        roundtrip_v2(&w[..cut]);
        let seg2 = &w[cut..];
        let phase = (6 - (cut - data_at) % 6) % 6;
        let mut enc = Vec::new();
        assert!(v2::encode_raw(seg2, &mut enc, v2::PROFILE_CASCADE, 2, 3, phase));
        let mut dec = Vec::new();
        assert!(decode(&enc, &mut dec) && dec == seg2);
        let (e_enc, e_raw) = (entropy_bits(&enc), entropy_bits(seg2));
        assert!(e_enc < e_raw * 0.95, "continuation not smaller: {e_enc:.0} vs {e_raw:.0}");
        // bad descriptors are refused, not mis-coded
        assert!(!v2::encode_raw(seg2, &mut enc, v2::PROFILE_CASCADE, 0, 3, 0));
        assert!(!v2::encode_raw(seg2, &mut enc, v2::PROFILE_CASCADE, 2, 5, 0));
        assert!(!v2::encode_raw(seg2, &mut enc, 9, 2, 3, 0));
    }

    #[test]
    fn non_audio_is_refused() {
        let mut enc = Vec::new();
        assert!(!encode(&vec![7u8; 100_000], &mut enc));
        let mut w = wav(1, 2, 16, &pack(&signal(300, 2, 16, 1), 2, false, false), None);
        w.extend(vec![1u8; 10_000]); // PCM is less than half of the input
        assert!(!encode(&w, &mut enc));
    }

    #[test]
    fn corrupt_streams_never_panic() {
        let pcm = pack(&signal(3000, 2, 24, 17), 3, false, false);
        let w = wav(1, 2, 24, &pcm, None);
        let mut enc = Vec::new();
        assert!(encode(&w, &mut enc));
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut out = Vec::new();
        for round in 0..400 {
            let mut bad = enc.clone();
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match round % 4 {
                0 => bad.truncate((s as usize) % bad.len()),
                1 => {
                    let k = (s as usize) % 40.min(bad.len());
                    bad[k] = (s >> 32) as u8;
                }
                2 => {
                    let k = (s as usize) % bad.len();
                    bad[k] ^= 0x80;
                }
                _ => {
                    let k = 2 + (s as usize) % 4;
                    bad[k] = bad[k].wrapping_add(1);
                }
            }
            let _ = decode(&bad, &mut out);
            let _ = decodes_to(&bad, &w);
        }
        // a header claiming a huge clip must be refused before allocating
        let mut huge = enc.clone();
        huge[10..14].copy_from_slice(&0xffff_f000u32.to_le_bytes());
        assert!(!decode(&huge, &mut out));
    }

    #[test]
    fn simd_kernels_match_scalar_reference() {
        let mut s = 99u64;
        let mut r = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 48) as u16 as i16
        };
        for n in [16usize, 32, 256, 1024] {
            let mut w: Vec<i16> = (0..n).map(|_| r()).collect();
            let h: Vec<i16> = (0..n).map(|i| if i % 7 == 0 { i16::MIN } else { r() }).collect();
            w[0] = i16::MIN;
            let want = w.iter().zip(&h).fold(0i32, |a, (&x, &y)| a.wrapping_add((x as i32).wrapping_mul(y as i32)));
            assert_eq!(v2::test_dot(&w, &h), want);
            let d: Vec<i16> = (0..n).map(|_| r() >> 10).collect();
            for neg in [false, true] {
                let mut got = w.clone();
                v2::test_adapt(&mut got, &d, neg);
                let want: Vec<i16> =
                    w.iter().zip(&d).map(|(&x, &y)| if neg { x.wrapping_sub(y) } else { x.wrapping_add(y) }).collect();
                assert_eq!(got, want);
            }
        }
    }

    fn assert_v2_decodes_to_equiv(enc: &[u8], want: &[u8], label: &str) {
        let mut out = Vec::new();
        let expected = v2::decode(enc, &mut out, want.len()) && out == want;
        assert_eq!(v2::decodes_to(enc, want), expected, "{label}");
    }

    #[test]
    fn v2_decodes_to_matches_decode_and_eq_across_cases() {
        // 1. Single-clip streams covering fused AVX2 (16/24-bit mono/stereo Cascade) and
        //    reference Engine (8-bit unsigned, 32-bit, float32, AIFF BE, 6ch, CascadeFast).
        let cases: Vec<(&str, Vec<u8>, u8)> = vec![
            ("pcm16_stereo_cascade", wav(1, 2, 16, &pack(&signal(2500, 2, 16, 101), 2, false, false), None), v2::PROFILE_CASCADE),
            ("pcm16_stereo_fast", wav(1, 2, 16, &pack(&signal(2500, 2, 16, 102), 2, false, false), None), v2::PROFILE_FAST),
            ("pcm24_stereo_cascade", wav(1, 2, 24, &pack(&signal(2200, 2, 24, 103), 3, false, false), None), v2::PROFILE_CASCADE),
            ("pcm24_mono_shifted", {
                let s: Vec<Vec<i64>> = signal(2100, 1, 16, 104).into_iter().map(|c| c.into_iter().map(|v| v << 8).collect()).collect();
                wav(1, 1, 24, &pack(&s, 3, false, false), None)
            }, v2::PROFILE_CASCADE),
            ("pcm8_unsigned", wav(1, 2, 8, &pack(&signal(1500, 2, 8, 105), 1, true, false), None), v2::PROFILE_CASCADE),
            ("pcm32_stereo", wav(1, 2, 32, &pack(&signal(1200, 2, 32, 106), 4, false, false), None), v2::PROFILE_CASCADE),
            ("pcm16_6ch", wav(1, 6, 16, &pack(&signal(1000, 6, 16, 107), 2, false, false), None), v2::PROFILE_CASCADE),
            ("aiff_be16", aiff(2, 16, 1500, &pack(&signal(1500, 2, 16, 108), 2, false, true), None), v2::PROFILE_CASCADE),
        ];

        for (name, input, profile) in cases {
            let mut enc = Vec::new();
            assert!(v2::encode(&input, &mut enc, profile), "{name}: encode failed");
            assert_v2_decodes_to_equiv(&enc, &input, name);
            assert!(v2::decodes_to(&enc, &input), "{name}: expected true");

            let clip_off = get_u32(&enc[6..10]) as usize;
            let clip_bytes = get_u32(&enc[10..14]) as usize;
            let clip_end = clip_off + clip_bytes;

            // Single-bit flips in want across leading gap, clip start/chunk-boundaries/middle/end, and tail.
            let mut flip_positions = vec![
                0,
                clip_off / 2,
                clip_off - 1,
                clip_off,
                clip_off + 1,
                clip_off + clip_bytes / 2,
                clip_end - 1,
            ];
            // Check around the 1024-frame chunk boundary inside fused::dec when large enough.
            if clip_bytes > 4096 + 16 {
                flip_positions.push(clip_off + 4095);
                flip_positions.push(clip_off + 4096);
                flip_positions.push(clip_off + 4097);
            }
            if clip_end < input.len() {
                flip_positions.push(clip_end);
                flip_positions.push(input.len() - 1);
            }
            for pos in flip_positions {
                let mut flipped = input.clone();
                flipped[pos] ^= 0x01;
                assert_v2_decodes_to_equiv(&enc, &flipped, &format!("{name} want flip @{pos}"));
                assert!(!v2::decodes_to(&enc, &flipped), "{name} want flip @{pos} must be false");
            }

            // Wrong want lengths.
            assert_v2_decodes_to_equiv(&enc, &input[..input.len() - 1], &format!("{name} short want"));
            let mut long = input.clone();
            long.push(0);
            assert_v2_decodes_to_equiv(&enc, &long, &format!("{name} long want"));
            assert_v2_decodes_to_equiv(&enc, &[], &format!("{name} empty want"));

            // Truncated encoded streams.
            for cut in [0, 1, 5, 6, 19, 20, enc.len() / 2, enc.len() - 1] {
                if cut < enc.len() {
                    assert_v2_decodes_to_equiv(&enc[..cut], &input, &format!("{name} trunc @{cut}"));
                }
            }

            // Single-bit flips in encoded stream: header, clip record, leading gap, residuals, tail.
            for pos in [0, 1, 2, 6, 10, 14, 18, 20, enc.len() / 2, enc.len() - 1] {
                if pos < enc.len() {
                    let mut bad = enc.clone();
                    bad[pos] ^= 0x01;
                    assert_v2_decodes_to_equiv(&bad, &input, &format!("{name} enc flip @{pos}"));
                }
            }
        }

        // 2. Multi-clip TAR stream with gaps (before, between, after) + trailing literal bytes.
        let w1 = wav(1, 2, 16, &pack(&signal(2500, 2, 16, 201), 2, false, false), None);
        let w2 = wav(1, 1, 24, &pack(&signal(2500, 1, 24, 202), 3, false, false), None);
        let mut tar = tar_member("lead.txt", b"leading non-audio member\n");
        tar.extend(tar_member("c1.wav", &w1));
        tar.extend(tar_member("mid.txt", b"gap between two clips\n"));
        tar.extend(tar_member("c2.wav", &w2));
        tar.extend(tar_member("tail.txt", b"trailing non-audio member\n"));
        tar.extend(vec![0u8; 1024]);
        let mut enc = Vec::new();
        assert!(v2::encode(&tar, &mut enc, v2::PROFILE_CASCADE));
        assert_eq!(get_u32(&enc[2..6]), 2);
        assert_v2_decodes_to_equiv(&enc, &tar, "multi-clip tar");
        assert!(v2::decodes_to(&enc, &tar));

        let c0_off = get_u32(&enc[6..10]) as usize;
        let c0_len = get_u32(&enc[10..14]) as usize;
        let c1_off = get_u32(&enc[20..24]) as usize;
        let c1_len = get_u32(&enc[24..28]) as usize;
        for (tag, pos) in [
            ("tar_head_gap", 10),
            ("tar_c0_start", c0_off),
            ("tar_c0_mid", c0_off + c0_len / 2),
            ("tar_c0_end", c0_off + c0_len - 1),
            ("tar_mid_gap", c0_off + c0_len + 100),
            ("tar_c1_start", c1_off),
            ("tar_c1_mid", c1_off + c1_len / 2),
            ("tar_c1_end", c1_off + c1_len - 1),
            ("tar_tail_start", c1_off + c1_len),
            ("tar_tail_end", tar.len() - 1),
        ] {
            let mut flipped = tar.clone();
            flipped[pos] ^= 0x80;
            assert_v2_decodes_to_equiv(&enc, &flipped, tag);
            assert!(!v2::decodes_to(&enc, &flipped), "{tag} must be false");
        }

        // 3. Trailing partial-frame bytes via encode_raw with non-zero phase + tail.
        let raw_pcm = pack(&signal(2300, 2, 24, 303), 3, false, false);
        let mut seg = vec![0xAA, 0xBB, 0xCC];
        seg.extend_from_slice(&raw_pcm);
        seg.extend_from_slice(&[0x11, 0x22, 0x33, 0x44]); // partial 6-byte frame tail
        let mut enc_raw = Vec::new();
        assert!(v2::encode_raw(&seg, &mut enc_raw, v2::PROFILE_CASCADE, 2, 3, 3));
        assert_v2_decodes_to_equiv(&enc_raw, &seg, "encode_raw");
        for pos in [0, 2, 3, seg.len() / 2, seg.len() - 5, seg.len() - 4, seg.len() - 1] {
            let mut flipped = seg.clone();
            flipped[pos] ^= 1;
            assert_v2_decodes_to_equiv(&enc_raw, &flipped, &format!("encode_raw flip @{pos}"));
            assert!(!v2::decodes_to(&enc_raw, &flipped));
        }

        // 4. Large clip spanning many 1024-frame chunks (> 2 MiB PCM) + tail.
        let large_frames = 550_000; // 2.2 MiB stereo 16-bit PCM (> 537 chunks of 1024 frames)
        let mut large_pcm = vec![0u8; large_frames * 4];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for (i, frame) in large_pcm.chunks_exact_mut(4).enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let l = (((i as i32).wrapping_mul(17) & 0x3fff) - 0x2000 + ((rng >> 56) as i32)) as i16;
            let r = l.wrapping_add(((rng >> 48) as i8) as i16);
            frame[0..2].copy_from_slice(&l.to_le_bytes());
            frame[2..4].copy_from_slice(&r.to_le_bytes());
        }
        let mut large_wav = wav(1, 2, 16, &large_pcm, None);
        large_wav.extend_from_slice(b"TAIL_BYTES");
        let mut enc_large = Vec::new();
        assert!(v2::encode(&large_wav, &mut enc_large, v2::PROFILE_CASCADE));
        assert_v2_decodes_to_equiv(&enc_large, &large_wav, "large clip");
        assert!(v2::decodes_to(&enc_large, &large_wav));
        let off = get_u32(&enc_large[6..10]) as usize;
        let len = get_u32(&enc_large[10..14]) as usize;
        for pos in [0, off, off + 4096, off + len / 2, off + len - 1, large_wav.len() - 1] {
            let mut flipped = large_wav.clone();
            flipped[pos] ^= 1;
            assert!(!v2::decodes_to(&enc_large, &flipped), "large flip @{pos}");
            assert_v2_decodes_to_equiv(&enc_large, &flipped, &format!("large flip @{pos}"));
        }
    }
}
