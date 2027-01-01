//! Unified Codec-Aware Lossless Representation Engine (`src/repr/auto_repr.h`).

pub mod biject_v2;
pub mod bounded;
pub mod mp3_repr;
pub mod pdf_repr;
pub mod pred_wrt;
pub mod rambot;
pub mod reorder;
pub mod sem_cluster;
pub mod struct_text;
pub mod tar_repr;
pub mod wav_repr;
pub mod wiki_meta;
pub mod wiki_pack;
pub mod xml_shred;

pub const CODEC_LZ: u8 = 1;
pub const CODEC_BWT: u8 = 2;
pub const CODEC_FCM: u8 = 3;
pub const CODEC_CM: u8 = 4;

pub const REPR_NONE: u8 = 0;
pub const REPR_STRUCT_TEXT: u8 = 1;
pub const REPR_XML_SHRED: u8 = 2;
pub const REPR_BIJECT: u8 = 3;
pub const REPR_REORDER: u8 = 4;
pub const REPR_PRED_WRT: u8 = 5;
pub const REPR_RO_PRED_WRT: u8 = 6;
pub const REPR_TAR: u8 = 7;
pub const REPR_WIKI_META: u8 = 8;
pub const REPR_WIKI_META_PW: u8 = 9;
/// PDF stream partitioning: syntax first, payloads grouped by lane ([`pdf_repr`]).
pub const REPR_PDF: u8 = 12;
/// MPEG audio Layer III repack ([`mp3_repr`]).
pub const REPR_MP3: u8 = 13;
pub const REPR_WAV: u8 = 11;

/// Zero-dependency 64-bit FxHasher (multiply-xor with 0x517cc1b727220a95).
/// Adapted from Nicholas Nethercote / Mozilla `rustc-hash` (`FxHasher`, MIT / Apache-2.0).
/// Replaces cryptographic SipHash in internal `repr/` lookup tables.
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(Self::K);
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.add_to_hash(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let chunk = u16::from_ne_bytes([bytes[0], bytes[1]]) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

pub type FastBuildHasher = std::hash::BuildHasherDefault<FxHasher>;
pub type FastMap<K, V> = std::collections::HashMap<K, V, FastBuildHasher>;
pub type FastSet<K> = std::collections::HashSet<K, FastBuildHasher>;

/// AVX2 block scanners. Each returns `Break(pos)` on a hit, or `Continue(i)` where `i`
/// is the first offset not yet scanned (all full 32-byte blocks before it were checked).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_or_si256,
        _mm256_set1_epi8,
    };
    use std::ops::ControlFlow;

    #[inline(always)]
    fn load(h: &[u8], i: usize) -> __m256i {
        let block = &h[i..i + 32];
        // SAFETY: `block` is exactly 32 in-bounds bytes; `_mm256_loadu_si256` has no
        // alignment requirement.
        unsafe { _mm256_loadu_si256(block.as_ptr().cast::<__m256i>()) }
    }

    #[target_feature(enable = "avx2")]
    pub fn find_byte(h: &[u8], needle: u8) -> ControlFlow<usize, usize> {
        let vn = _mm256_set1_epi8(needle as i8);
        let mut i = 0usize;
        while i + 32 <= h.len() {
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(load(h, i), vn)) as u32;
            if mask != 0 {
                return ControlFlow::Break(i + mask.trailing_zeros() as usize);
            }
            i += 32;
        }
        ControlFlow::Continue(i)
    }

    #[target_feature(enable = "avx2")]
    pub fn find_byte2(h: &[u8], b1: u8, b2: u8) -> ControlFlow<usize, usize> {
        let v1 = _mm256_set1_epi8(b1 as i8);
        let v2 = _mm256_set1_epi8(b2 as i8);
        let mut i = 0usize;
        while i + 32 <= h.len() {
            let chunk = load(h, i);
            let eq = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v1), _mm256_cmpeq_epi8(chunk, v2));
            let mask = _mm256_movemask_epi8(eq) as u32;
            if mask != 0 {
                return ControlFlow::Break(i + mask.trailing_zeros() as usize);
            }
            i += 32;
        }
        ControlFlow::Continue(i)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use std::ops::ControlFlow;

/// Fast byte search (AVX2 when enabled, SWAR u64 fallback otherwise).
#[inline(never)]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let n = haystack.len();
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if n >= 32 {
        // SAFETY: this code is only compiled when AVX2 is statically enabled for the
        // whole crate (cfg target_feature = "avx2"), so the executing CPU supports it.
        match unsafe { avx2::find_byte(haystack, needle) } {
            ControlFlow::Break(pos) => return Some(pos),
            ControlFlow::Continue(next) => i = next,
        }
    }

    // SWAR 8-byte fallback / tail
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let rep = (needle as u64).wrapping_mul(LO);
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let x = w ^ rep;
        let m = x.wrapping_sub(LO) & !x & HI;
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < n {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Fast dual-byte search (AVX2 when enabled, SWAR u64 fallback otherwise).
#[inline(never)]
pub fn find_byte2(haystack: &[u8], b1: u8, b2: u8) -> Option<usize> {
    let n = haystack.len();
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if n >= 32 {
        // SAFETY: this code is only compiled when AVX2 is statically enabled for the
        // whole crate (cfg target_feature = "avx2"), so the executing CPU supports it.
        match unsafe { avx2::find_byte2(haystack, b1, b2) } {
            ControlFlow::Break(pos) => return Some(pos),
            ControlFlow::Continue(next) => i = next,
        }
    }

    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let r1 = (b1 as u64).wrapping_mul(LO);
    let r2 = (b2 as u64).wrapping_mul(LO);
    while i + 8 <= n {
        let w = u64::from_le_bytes([
            haystack[i],
            haystack[i + 1],
            haystack[i + 2],
            haystack[i + 3],
            haystack[i + 4],
            haystack[i + 5],
            haystack[i + 6],
            haystack[i + 7],
        ]);
        let x1 = w ^ r1;
        let x2 = w ^ r2;
        let m = (x1.wrapping_sub(LO) & !x1 & HI) | (x2.wrapping_sub(LO) & !x2 & HI);
        if m != 0 {
            return Some(i + (m.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < n {
        if haystack[i] == b1 || haystack[i] == b2 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Decode a representation-transformed buffer back to exact original bytes.
pub fn auto_repr_decode(repr_id: u8, data: &[u8]) -> uz_kernels::Result<Vec<u8>> {
    decode_borrowed(repr_id, data, usize::MAX)
}

fn decode_borrowed(repr_id: u8, data: &[u8], max_out: usize) -> uz_kernels::Result<Vec<u8>> {
    let mut out = Vec::new();
    match repr_id {
        REPR_NONE => {
            if data.len() <= max_out {
                Ok(data.to_vec())
            } else {
                Err(uz_kernels::Error::CorruptStream("segment longer than announced".into()))
            }
        }
        REPR_STRUCT_TEXT => {
            if struct_text::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("struct_text decode failed".into()))
            }
        }
        REPR_XML_SHRED => {
            if xml_shred::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("xml_shred decode failed".into()))
            }
        }
        REPR_BIJECT => {
            if biject_v2::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("biject_v2 decode failed".into()))
            }
        }
        REPR_REORDER => {
            if reorder::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("reorder decode failed".into()))
            }
        }
        REPR_PRED_WRT => {
            if pred_wrt::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("pred_wrt decode failed".into()))
            }
        }
        REPR_RO_PRED_WRT => {
            let mut mid = Vec::new();
            if !pred_wrt::decode_bounded(data, &mut mid, bounded::stage_limit(max_out)) {
                return Err(uz_kernels::Error::CorruptStream("ro_pred_wrt: pred_wrt decode failed".into()));
            }
            if reorder::decode_bounded(&mid, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("ro_pred_wrt: reorder decode failed".into()))
            }
        }
        REPR_TAR => {
            if tar_repr::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("tar_repr decode failed".into()))
            }
        }
        REPR_WIKI_META => {
            if wiki_meta::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("wiki_meta decode failed".into()))
            }
        }
        REPR_WIKI_META_PW => {
            let mut mid = Vec::new();
            if !pred_wrt::decode_bounded(data, &mut mid, bounded::stage_limit(max_out)) {
                return Err(uz_kernels::Error::CorruptStream("wiki_meta_pw: pred_wrt decode failed".into()));
            }
            if wiki_meta::decode_bounded(&mid, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("wiki_meta_pw: wiki_meta decode failed".into()))
            }
        }
        REPR_WAV => {
            if wav_repr::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("wav_repr decode failed".into()))
            }
        }
        REPR_MP3 => {
            if mp3_repr::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("mp3_repr decode failed".into()))
            }
        }
        REPR_PDF => {
            if pdf_repr::decode_bounded(data, &mut out, max_out) {
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("pdf_repr decode failed".into()))
            }
        }
        _ => Err(uz_kernels::Error::CorruptStream(format!("unknown repr_id {repr_id}"))),
    }
}

/// Low-RSS owned decode: consumes `data` and drops each intermediate stage immediately
/// after the next stage is built (slashing multi-stage enwik9 decode peak RSS by ~1.5-2 GB).
pub fn auto_repr_decode_owned(repr_id: u8, data: Vec<u8>) -> uz_kernels::Result<Vec<u8>> {
    auto_repr_decode_bounded(repr_id, data, usize::MAX)
}

/// [`auto_repr_decode_owned`] for at most `max_out` bytes: a stream that gives more is refused.
/// The stages in between are held to [`bounded::stage_limit`].
pub fn auto_repr_decode_bounded(repr_id: u8, data: Vec<u8>, max_out: usize) -> uz_kernels::Result<Vec<u8>> {
    match repr_id {
        // Longer data goes to the last arm, which refuses it.
        REPR_NONE if data.len() <= max_out => Ok(data),
        REPR_RO_PRED_WRT => {
            let mut mid = Vec::new();
            if !pred_wrt::decode_bounded(&data, &mut mid, bounded::stage_limit(max_out)) {
                return Err(uz_kernels::Error::CorruptStream("ro_pred_wrt: pred_wrt decode failed".into()));
            }
            drop(data);
            let mut out = Vec::new();
            if reorder::decode_bounded(&mid, &mut out, max_out) {
                drop(mid);
                Ok(out)
            } else {
                Err(uz_kernels::Error::CorruptStream("ro_pred_wrt: reorder decode failed".into()))
            }
        }
        REPR_WIKI_META => wiki_meta::decode_owned_bounded(data, max_out),
        REPR_WIKI_META_PW => {
            let mut mid = Vec::new();
            if !pred_wrt::decode_bounded(&data, &mut mid, bounded::stage_limit(max_out)) {
                return Err(uz_kernels::Error::CorruptStream("wiki_meta_pw: pred_wrt decode failed".into()));
            }
            drop(data);
            wiki_meta::decode_owned_bounded(mid, max_out)
        }
        _ => {
            let res = decode_borrowed(repr_id, &data, max_out);
            drop(data);
            res
        }
    }
}

/// The bytes of a stream made by the transform `repr_id` that the transform entropy-coded itself, if
/// there are any. Another coder cannot shrink them, and they only blur its statistics of the others.
///
/// Any `data` is safe: a stream that does not parse has none.
pub fn coded_span(repr_id: u8, data: &[u8]) -> Option<std::ops::Range<usize>> {
    match repr_id {
        REPR_MP3 => mp3_repr::coded_mag(data),
        #[cfg(feature = "encode")]
        REPR_TAR => tar_repr::opaque_compressed_span(data),
        _ => None,
    }
}

/// Turbo L4 and L5 (`mode 2` fast optimal blocks): keeps only fast-decoding transforms (`wav_repr`
/// `Mode::Delta`, `pdf_repr`, `struct_text`, `tar_repr` without `pred_wrt`, and fixed
/// `biject_v2` predictors `Pred2d16`/`Pred2d8`/`Rec*`/`Shuf*`), skipping `pred_wrt`,
/// `xml_shred`, and adaptive 16-bit/audio LMS predictors.
#[cfg(feature = "encode")]
const fn fast_opt_lz(codec: u8, level: i32) -> bool {
    codec == CODEC_LZ && matches!(level, 4 | 5)
}

/// Codecs that try [`mp3_repr`]: Balanced (BWT), High (FCM) and the CM tiers. Turbo (LZ) keeps
/// MP3 files as they are, since the repack costs far more decode time than that tier allows
/// (experiment `audio-mp3-lossless-repack`).
fn mp3_codec(codec: u8, level: i32) -> bool {
    codec != CODEC_LZ && level >= 2
}

/// Turbo L1 to L3: [`fast_lz_repr`] replaces the full search, which only starts at L4.
///
/// What it leaves out, on one core and with the self-check: `pred_wrt` codes prose at 105 MB/s
/// and decodes it at 540 to 600, `xml_shred` codes at 135 to 193 MB/s, the adaptive image and
/// audio predictors at 19 to 127. `pdf_repr` made two PDFs of nine 6 to 15 % larger at L1 and
/// L2, and `tar_repr` saved less than 2 % (experiment `io-turbo-l13-fast-transforms`).
#[cfg(feature = "encode")]
pub(crate) fn fast_lz(codec: u8, level: i32) -> bool {
    codec == CODEC_LZ && level <= 3
}

/// Representation search of the fast LZ levels. L1 keeps the input as it is. L2 adds a WAV and a
/// byte-plane transform, each above 300 MB/s with its self-check, L3 the line formats
/// [`shreds_fast`] accepts.
#[cfg(feature = "encode")]
fn fast_lz_repr(data: &[u8], level: i32) -> Option<(u8, Vec<u8>)> {
    if level < 2 || data.len() < 4096 {
        return None;
    }
    let mut out = Vec::new();

    // PCM16 clips that lie in the segment with their WAV header.
    if wav_repr::encode_with_mode(data, &mut out, wav_repr::Mode::Delta) && wav_repr::decodes_to(&out, data) {
        return Some((REPR_WAV, out));
    }

    if level >= 3
        && shreds_fast(data)
        && struct_text::encode(data, &mut out, true)
        && struct_text::decodes_to(&out, data)
    {
        return Some((REPR_STRUCT_TEXT, out));
    }

    let spec = fast_planes(data)?;
    let mut body = Vec::new();
    biject_v2::forward(data, &mut body, &spec);
    out.clear();
    out.reserve(body.len() + 64);
    out.extend_from_slice(b"BJ");
    spec.serialize(&mut out);
    out.extend_from_slice(&body);
    biject_v2::decodes_to(&out, data).then_some((REPR_BIJECT, out))
}

/// True when the head of `data` is JSONL (`struct_text` formats 2 and 4) or a log with a fixed
/// prefix (5). Those code at 224 to 462 MB/s before the self-check and save 11 to 58 % at L3.
/// CSV (1) decodes below 450 MB/s, HTTP logs (3) save 4 to 16 % for half the encode speed, and
/// key-value lines (6) code at 123 to 191 MB/s.
#[cfg(feature = "encode")]
fn shreds_fast(data: &[u8]) -> bool {
    let mut head = Vec::new();
    struct_text::encode(&data[..data.len().min(64 << 10)], &mut head, true) && matches!(head[2], 2 | 4 | 5)
}

/// Byte-plane split of fixed-width numeric data (PCM, 16-bit images, record arrays), with or
/// without a difference to the previous element.
///
/// Stands in for [`biject_v2::auto_select`], which takes 4 to 38 ms per 4 MiB segment, applied
/// or not, and does not see the LZ matches a split breaks (up to +27 % on fonts at L3). Here a
/// stride scan (0.2 ms) picks the candidates and a trial parse of two windows (2.5 ms) must
/// find 10 %.
#[cfg(feature = "encode")]
fn fast_planes(p: &[u8]) -> Option<biject_v2::Spec> {
    use biject_v2::{Mode, Spec};
    const WINDOW: usize = 128 << 10;

    if p.len() < WINDOW || biject_v2::looks_like_text(p) {
        return None;
    }
    let k = byte_stride(p)?;
    let specs = [Mode::Shuf, Mode::ShufDelta].map(|mode| Spec {
        mode,
        stride: k as u8,
        ..Default::default()
    });
    let mut raw = LzCost::new(16);
    let mut split = [LzCost::new(k), LzCost::new(k)];
    let mut planes = Vec::new();
    for quarter in [1, 3] {
        let start = (p.len() - WINDOW) / 4 * quarter / k * k;
        let window = &p[start..start + WINDOW];
        raw.add(window, |_, prev| usize::from(prev >> 4));
        for (cost, spec) in split.iter_mut().zip(&specs) {
            biject_v2::forward(window, &mut planes, spec);
            cost.add(&planes, |i, _| i * k / WINDOW);
        }
    }
    let raw = raw.bytes();
    let [plain, delta] = split.map(|cost| cost.bytes());
    if plain.min(delta) >= 0.9 * raw {
        return None;
    }
    let [plain_spec, delta_spec] = specs;
    Some(if plain <= delta { plain_spec } else { delta_spec })
}

/// Whether samples of both price `predicted`, the bytes after a prediction, below so many
/// `twentieths` of `plain`. Coding `plain` as well would then only confirm that the prediction makes
/// it smaller. The prices are those of a fast LZ coder: one that models more finds more in `plain`,
/// and has to ask for a larger gain.
///
/// Never below 2 MiB, where coding both takes little time. The windows are many and short: a
/// prediction often puts its columns one behind the other, and each has a price of its own.
#[cfg(feature = "encode")]
pub fn clear_prediction_gain(plain: &[u8], predicted: &[u8], twentieths: u8) -> bool {
    const WINDOW: usize = 8 << 10;
    const WINDOWS: usize = 64;
    if plain.len().min(predicted.len()) < 4 * WINDOWS * WINDOW {
        return false;
    }
    let price = |bytes: &[u8]| {
        let mut cost = LzCost::new(8);
        for i in 0..WINDOWS {
            let at = (bytes.len() - WINDOW) / (2 * WINDOWS) * (2 * i + 1);
            cost.add(&bytes[at..at + WINDOW], |_, prev| usize::from(prev >> 5));
        }
        cost.bytes()
    };
    price(predicted) * 20.0 < price(plain) * f64::from(twentieths)
}

/// Element size of numeric data: the smallest distance, 2 to 128, at which bytes differ clearly
/// less than at the median distance. Smooth 8-bit data has distance 1 and nothing to split.
#[cfg(feature = "encode")]
fn byte_stride(p: &[u8]) -> Option<usize> {
    const WINDOW: usize = 16 << 10;
    const MAX_STRIDE: usize = 128;

    let start = p.len() / 8;
    let w = p.get(start..start + WINDOW)?;
    let sad: Vec<u32> = (1..=MAX_STRIDE)
        .map(|k| {
            let earlier = &w[MAX_STRIDE - k..];
            w[MAX_STRIDE..].iter().zip(earlier).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum()
        })
        .collect();
    let mut sorted = sad.clone();
    sorted.sort_unstable();
    let (least, median) = (u64::from(sorted[0]), u64::from(sorted[MAX_STRIDE / 2]));
    if least * 100 >= median * 85 {
        return None;
    }
    let k = 1 + sad.iter().position(|&s| u64::from(s) * 100 <= least * 105)?;
    (k > 1).then_some(k)
}

/// Rough size of data after a fast LZ coder: a greedy parse with one probe per position, 2.5
/// bytes per match, and the other bytes at their entropy within a few contexts.
#[cfg(feature = "encode")]
struct LzCost {
    heads: Vec<u32>,
    literals: Vec<[u32; 256]>,
    matches: u32,
}

#[cfg(feature = "encode")]
impl LzCost {
    const HASH_BITS: u32 = 15;

    fn new(contexts: usize) -> Self {
        Self {
            heads: vec![0; 1 << Self::HASH_BITS],
            literals: vec![[0; 256]; contexts],
            matches: 0,
        }
    }

    /// Parses `p` on its own. `context` maps a literal's position and previous byte to its context.
    fn add(&mut self, p: &[u8], context: impl Fn(usize, u8) -> usize) {
        self.heads.fill(0);
        let word = |i: usize| u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
        let (mut i, mut prev) = (0usize, 0u8);
        while i + 4 <= p.len() {
            let here = word(i);
            let slot = (here.wrapping_mul(0x9E37_79B1) >> (32 - Self::HASH_BITS)) as usize;
            let earlier = std::mem::replace(&mut self.heads[slot], i as u32) as usize;
            if earlier < i && word(earlier) == here {
                self.matches += 1;
                let same = p[i + 4..].iter().zip(&p[earlier + 4..]).take_while(|(a, b)| a == b);
                i += 4 + same.count();
                prev = p[i - 1];
            } else {
                self.literals[context(i, prev)][usize::from(p[i])] += 1;
                prev = p[i];
                i += 1;
            }
        }
    }

    fn bytes(&self) -> f64 {
        let mut bits = 0.0f64;
        for row in &self.literals {
            let total: u32 = row.iter().sum();
            for &n in row.iter().filter(|&&n| n > 0) {
                bits += f64::from(n) * f64::from(uz_kernels::fixed_math::log2_f32_det(total as f32 / n as f32));
            }
        }
        bits / 8.0 + 2.5 * f64::from(self.matches)
    }
}

/// Automatically select, apply, and self-verify the highest-impact lossless representation transform.
/// Codecs that try [`pdf_repr`]. The LZ literal coder gains from contiguous syntax
/// (experiment `pdf-fast-recompress`: Turbo -0.36 % summed over five PDFs). BWT, High and the
/// CM tiers keep the file as is: the permutation measured neutral or negative there. The
/// opaque-tail raw store that would let High and the CM tiers use it (`pdf-opaque-tail-cc-fast`,
/// [`pdf_repr::opaque_tail_offset`], [`pdf_keeps`]) is held back: it cost +1.1 % on a scientific PDF.
#[cfg(feature = "encode")]
fn pdf_codec(codec: u8, level: i32) -> bool {
    match codec {
        CODEC_LZ => !fast_lz(codec, level),
        _ => false,
    }
}

/// Inputs that try [`pdf_repr`]: a TAR holding PDFs is left to `tar_repr`.
#[cfg(feature = "encode")]
fn pdf_applies(data: &[u8], codec: u8, level: i32) -> bool {
    pdf_codec(codec, level) && !tar_repr::tar_chksum_ok(data)
}

/// Whether `codec` keeps the partition `enc`: the context-mixing codecs gain only from an
/// opaque tail they can store raw, and lose up to 0.5 % on the permutation otherwise.
#[cfg(feature = "encode")]
fn pdf_keeps(codec: u8, enc: &[u8]) -> bool {
    codec == CODEC_LZ || pdf_repr::opaque_tail_offset(enc).is_some()
}

/// Applies `tar_repr` when `codec` and `level` use it.
///
/// Balanced (`CODEC_BWT`) skips `tar_repr` on normal TARs (BWT already sorts contexts across the
/// segment and loses ratio + time to TAR decomposition) and keeps it only when group 3 holds an
/// eligible opaque pre-compressed span that `CbCodec` passes raw via `BLOCK_FLAG_RAW_SPAN`.
#[cfg(feature = "encode")]
fn try_tar_repr(data: &[u8], codec: u8, level: i32, out: &mut Vec<u8>) -> bool {
    if !(codec == CODEC_CM || level >= 3) {
        return false;
    }
    let bwt_cand = if codec == CODEC_BWT {
        let cand = tar_repr::bwt_tar_candidate(data, level);
        if cand == tar_repr::BwtTarCandidate::Skip {
            return false;
        }
        Some(cand)
    } else {
        None
    };
    let text_mode = if codec == CODEC_LZ {
        if fast_opt_lz(codec, level) { 0 } else { 1 }
    } else if codec == CODEC_FCM {
        3
    } else {
        0
    };
    let req_text = codec == CODEC_FCM || codec == CODEC_CM;
    let allow_x86_bcj = codec == CODEC_CM;
    if let Some(meta) = tar_repr::encode_with_meta(data, out, text_mode, 0, req_text, allow_x86_bcj) {
        let keep = match bwt_cand {
            None | Some(tar_repr::BwtTarCandidate::Keep) => true,
            Some(tar_repr::BwtTarCandidate::Probe { check_opaque, check_lzp, check_arm64 }) => {
                (check_opaque && tar_repr::opaque_compressed_span(out).is_some())
                    || (check_lzp && tar_repr::lzp_ordering_wins(data, out))
                    || (check_arm64
                        && meta.applied_exec == tar_repr::APPLIED_EXEC_ARM64
                        && tar_repr::arm64_gain_outweighs_overhead(
                            meta.arm64_gain,
                            meta.entries,
                            data.len(),
                            meta.g1_len,
                        ))
            }
            Some(tar_repr::BwtTarCandidate::Skip) => false,
        };
        if keep && tar_repr::decodes_to(out, data) {
            return true;
        }
        out.clear();
    }
    false
}

/// Returns `Some((repr_id, transformed_bytes))` when a representation applies, or `None` when
/// no representation applies (avoiding a full-input clone).
#[cfg(feature = "encode")]
pub fn auto_repr_encode_opt(data: &[u8], codec: u8, level: i32) -> Option<(u8, Vec<u8>)> {
    let n = data.len();
    if n < 4096 {
        return None;
    }
    if fast_lz(codec, level) {
        return fast_lz_repr(data, level);
    }

    let fast_opt = fast_opt_lz(codec, level);
    let mut out = Vec::new();

    // 0a. MPEG audio Layer III repack
    if mp3_codec(codec, level) && mp3_repr::encode(data, &mut out) {
        if mp3_repr::decodes_to(&out, data) {
            return Some((REPR_MP3, out));
        }
        out.clear();
    }

    // 0. PCM16 WAV
    if codec == CODEC_CM || level >= 3 {
        let wav_ok = if fast_opt {
            wav_repr::encode_with_mode(data, &mut out, wav_repr::Mode::Delta)
        } else {
            wav_repr::encode(data, &mut out)
        };
        if wav_ok {
            if wav_repr::decodes_to(&out, data) {
                return Some((REPR_WAV, out));
            }
            out.clear();
        }
    }

    // 0b. PDF stream partitioning (a TAR holding PDFs is left to tar_repr)
    if pdf_applies(data, codec, level) && pdf_repr::encode(data, &mut out) {
        if pdf_keeps(codec, &out) && pdf_repr::decodes_to(&out, data) {
            return Some((REPR_PDF, out));
        }
        out.clear();
    }

    // 1. Generic Structural Text Shredder (CSV/TSV, JSONL, Structured Logs, KV)
    if (codec == CODEC_CM || level >= 2) && struct_text::encode(data, &mut out, codec == CODEC_LZ) {
        if struct_text::decodes_to(&out, data) {
            return Some((REPR_STRUCT_TEXT, out));
        }
        out.clear();
    }

    // 2. Generic XML Tag-Tree + Leaf & Attribute Columnar Shredder
    if codec != CODEC_CM
        && level >= 3
        && !fast_opt
        && xml_shred::encode(data, &mut out, codec == CODEC_BWT)
    {
        if xml_shred::decodes_to(&out, data) {
            return Some((REPR_XML_SHRED, out));
        }
        out.clear();
    }

    // 2b. Generic POSIX/USTAR TAR Structural Decomposition + Content-Type Grouping
    if try_tar_repr(data, codec, level, &mut out) {
        return Some((REPR_TAR, out));
    }

    // 3. Universal Binary & Signal Bijections
    if codec == CODEC_CM || level >= 3 {
        let allow_bcj = codec == CODEC_CM;
        if biject_v2::encode_with(data, &mut out, allow_bcj, !fast_opt) {
            if biject_v2::decodes_to(&out, data) {
                return Some((REPR_BIJECT, out));
            }
            out.clear();
        }
    }

    // 4. MediaWiki Article Reordering + Columnar Metadata Shredder (M3 / M6 / M5) + pred_wrt
    let want_reorder = (codec == CODEC_CM && level >= 9)
        || (codec == CODEC_FCM && level >= 6)
        || (codec == CODEC_LZ && level >= 8)
        || (codec == CODEC_BWT && level >= 9);
    if want_reorder && n >= 1_048_576 {
        let scan = n.min(131_072);
        let has_page = reorder::find_subslice(&data[..scan], reorder::MARK).is_some();
        if has_page {
            let mut ro_out = Vec::new();
            let use_lg = true;
            if reorder::encode(data, &mut ro_out, use_lg) && reorder::decodes_to(&ro_out, data) {
                let pred_wrt_checked = |src: &[u8], dst: &mut Vec<u8>| -> i32 {
                    let cfg = pred_wrt::Config {
                        pred_case: true,
                        sentence_flip: true,
                        implicit_space: true,
                        multilingual: true,
                        sort_mode: 2,
                        ..Default::default()
                    };
                    if !pred_wrt::encode(src, dst, &cfg) {
                        return 0;
                    }
                    if pred_wrt::decodes_to(dst, src) {
                        1
                    } else {
                        -1
                    }
                };

                if codec != CODEC_BWT {
                    let mut m3 = Vec::new();
                    if wiki_meta::encode_from_reordered_m3(&ro_out, &mut m3) {
                        if !wiki_meta::m3_gives(&m3, &ro_out) {
                            if codec == CODEC_CM {
                                return Some((REPR_REORDER, ro_out));
                            }
                            return None;
                        }
                        drop(ro_out);
                        let mut wm_out = Vec::new();
                        let links = codec != CODEC_CM
                            && (wiki_meta::encode_m6_from_m3(&m3, &mut wm_out)
                                || wiki_meta::encode_m5_from_m3(&m3, &mut wm_out));
                        if links {
                            if !wiki_meta::links_layout_gives(&wm_out, &m3) {
                                return None;
                            }
                            drop(m3);
                        } else {
                            wm_out = m3;
                        }
                        if codec == CODEC_LZ {
                            let pw = pred_wrt_checked(&wm_out, &mut out);
                            if pw < 0 {
                                return None;
                            }
                            if pw > 0 {
                                drop(wm_out);
                                return Some((REPR_WIKI_META_PW, out));
                            }
                            drop(out);
                        }
                        return Some((REPR_WIKI_META, wm_out));
                    }
                    drop(m3);
                }

                if codec == CODEC_LZ {
                    let pw = pred_wrt_checked(&ro_out, &mut out);
                    if pw < 0 {
                        return None;
                    }
                    if pw > 0 {
                        drop(ro_out);
                        return Some((REPR_RO_PRED_WRT, out));
                    }
                    drop(out);
                }
                return Some((REPR_REORDER, ro_out));
            }
        }
    }

    if codec == CODEC_CM {
        return None;
    }

    // 5. Predictive-Case + Sentence-Flip + Auto-Implicit-Space WRT for LZ (cl L6..L9)
    if codec == CODEC_LZ && !fast_opt {
        let cfg = pred_wrt::Config {
            pred_case: true,
            sentence_flip: true,
            implicit_space: true,
            multilingual: true,
            sort_mode: 2,
            ..Default::default()
        };
        if pred_wrt::encode(data, &mut out, &cfg) && pred_wrt::decodes_to(&out, data) {
            return Some((REPR_PRED_WRT, out));
        }
    }

    None
}

/// Automatically select, apply, and self-verify the highest-impact lossless representation transform.
/// Returns `(repr_id, transformed_bytes)`. When no representation applies, returns `(REPR_NONE, data.to_vec())`.
#[cfg(feature = "encode")]
pub fn auto_repr_encode(codec: u8, level: i32, data: &[u8]) -> (u8, Vec<u8>) {
    auto_repr_encode_opt(data, codec, level).unwrap_or_else(|| (REPR_NONE, data.to_vec()))
}

/// Owned low-RSS + multi-threaded representation encoder.
/// Returns `(REPR_NONE, data)` without cloning when no repr applies, and drops the original
/// `data` buffer immediately after `reorder::decodes_to` succeeds (cutting enwik9 MediaWiki
/// encode peak RSS by ~1.0 GiB).
#[cfg(feature = "encode")]
pub fn auto_repr_encode_owned(
    data: Vec<u8>,
    codec: u8,
    level: i32,
    threads: usize,
) -> (u8, Vec<u8>) {
    auto_repr_encode_owned_inner(data, codec, level, threads, true)
}

/// Owned CM representation encoder allowing callers to disable M3 metadata shredding in
/// favor of plain MediaWiki article reordering + WRT (`allow_wiki_meta = false`, Hutter R8).
#[cfg(feature = "encode")]
pub fn auto_repr_encode_owned_cm(
    data: Vec<u8>,
    level: i32,
    threads: usize,
    allow_wiki_meta: bool,
) -> (u8, Vec<u8>) {
    auto_repr_encode_owned_inner(data, CODEC_CM, level, threads, allow_wiki_meta)
}

#[cfg(feature = "encode")]
fn auto_repr_encode_owned_inner(
    data: Vec<u8>,
    codec: u8,
    level: i32,
    threads: usize,
    allow_wiki_meta: bool,
) -> (u8, Vec<u8>) {
    auto_repr_stage_inner(data, codec, level, threads, allow_wiki_meta, false).finish_local()
}

/// [`auto_repr_encode_owned`] stopped just before `pred_wrt`, so a caller can code the word
/// transform against a shared dictionary. [`ReprStage::finish_local`] gives exactly what
/// [`auto_repr_encode_owned`] returns. With `keep_tape`, a `pred_wrt` stage keeps the word
/// tape of its local encode for [`PwStage::shared_candidate`] (see [`PwStage::new`]).
#[cfg(feature = "encode")]
pub fn auto_repr_encode_owned_staged(
    data: Vec<u8>,
    codec: u8,
    level: i32,
    threads: usize,
    keep_tape: bool,
) -> ReprStage {
    auto_repr_stage_inner(data, codec, level, threads, true, keep_tape)
}

/// The `pred_wrt` configuration of the LZ tiers (`WrtProfile::LzRevSuffix`).
pub fn lz_pw_config() -> pred_wrt::Config {
    pred_wrt::Config {
        pred_case: true,
        sentence_flip: true,
        implicit_space: true,
        multilingual: true,
        sort_mode: 2,
        ..Default::default()
    }
}

/// True for representations whose last layer is `pred_wrt` (a `PW` stream).
pub fn is_pw_repr(id: u8) -> bool {
    matches!(id, REPR_PRED_WRT | REPR_RO_PRED_WRT | REPR_WIKI_META_PW)
}

/// Outcome of the representation search, possibly stopped at the `pred_wrt` layer.
#[cfg(feature = "encode")]
pub enum ReprStage {
    /// The search ended without reaching `pred_wrt`.
    Done(u8, Vec<u8>),
    /// The search reached `pred_wrt`.
    Pw(PwStage),
}

#[cfg(feature = "encode")]
impl ReprStage {
    /// The result of the plain search: `pred_wrt` with its own dictionary where it applies.
    pub fn finish_local(self) -> (u8, Vec<u8>) {
        match self {
            ReprStage::Done(id, data) => (id, data),
            ReprStage::Pw(stage) => stage.finish_local(),
        }
    }
}

/// What a [`PwStage`] becomes when `pred_wrt` does not apply.
#[cfg(feature = "encode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PwFallback {
    /// Keep the input under this representation id.
    Keep(u8),
    /// The input is an M3/M5/M6 metadata shred: keep it as `REPR_WIKI_META`, or undo it if
    /// the word transform failed its self-check.
    WikiMeta,
    /// The input is an article reorder: keep it as `REPR_REORDER`, or undo it if the word
    /// transform failed its self-check.
    Reorder,
}

#[cfg(feature = "encode")]
enum PwLocal {
    /// Coded with its own dictionary, not yet verified with `pred_wrt::decodes_to`.
    Unverified(Vec<u8>),
    /// `pred_wrt::encode` declined.
    NotApplied,
}

/// Largest word tape a [`PwStage`] keeps for [`PwStage::shared_candidate`] (about 3.5 MB for
/// a 4 MiB segment of English text: 4 MiB segments fit, 16 MiB segments of text do not).
/// A larger one is dropped after the local encode, and a shared candidate tokenises the
/// input again.
#[cfg(feature = "encode")]
const PW_KEEP_TAPE_BYTES: usize = 8 << 20;

/// The input of the `pred_wrt` layer, with its locally coded stream computed (and verified
/// only if selected).
#[cfg(feature = "encode")]
pub struct PwStage {
    pre: Vec<u8>,
    pw_id: u8,
    fallback: PwFallback,
    cfg: pred_wrt::Config,
    local: PwLocal,
    /// Word tape of `pre` from the local encode, replayed by the first
    /// [`Self::shared_candidate`], which takes it: a lookahead holding several stages frees
    /// each tape once used. Otherwise dropped with the stage, before its result is coded.
    tape: std::cell::Cell<Option<pred_wrt::WordTape>>,
}

#[cfg(feature = "encode")]
impl PwStage {
    /// Codes `pre` with its own dictionary; the local self-check is deferred until
    /// [`Self::finish_local`] so a stage that emits [`Self::shared_candidate`] verifies only
    /// the shared stream. With `keep_tape` (callers that may try a shared dictionary next),
    /// the stage also keeps the word tape of `pre` when it takes at most
    /// [`PW_KEEP_TAPE_BYTES`]; without it, nothing outlives the encode.
    pub(crate) fn new(
        pre: Vec<u8>,
        pw_id: u8,
        fallback: PwFallback,
        cfg: pred_wrt::Config,
        keep_tape: bool,
    ) -> Self {
        let mut out = Vec::new();
        let keep_max_bytes = if keep_tape { PW_KEEP_TAPE_BYTES } else { 0 };
        let (coded, tape) = pred_wrt::encode_keeping_tape(&pre, &mut out, &cfg, keep_max_bytes);
        let local = if coded {
            PwLocal::Unverified(out)
        } else {
            PwLocal::NotApplied
        };
        Self {
            pre,
            pw_id,
            fallback,
            cfg,
            local,
            tape: std::cell::Cell::new(tape),
        }
    }

    /// True when the plain search selects the `pred_wrt` representation.
    pub fn selects_pw(&self) -> bool {
        matches!(self.local, PwLocal::Unverified(_))
    }

    /// The bytes `pred_wrt` codes.
    pub fn pre(&self) -> &[u8] {
        &self.pre
    }

    /// The `pred_wrt` configuration of this layer.
    pub fn config(&self) -> &pred_wrt::Config {
        &self.cfg
    }

    /// Representation id when `pred_wrt` applies.
    pub fn pw_repr_id(&self) -> u8 {
        self.pw_id
    }

    /// Length of the locally coded stream, if `pred_wrt` applies with its own dictionary.
    pub fn local_len(&self) -> Option<usize> {
        match &self.local {
            PwLocal::Unverified(out) => Some(out.len()),
            PwLocal::NotApplied => None,
        }
    }

    /// The `PS` stream of [`Self::pre`] coded against `dict`, when that is allowed and looks
    /// better than the local result: `dict` was chosen under this layer's configuration, the
    /// shared stream is shorter than the local `PW` stream (whose word list it no longer
    /// carries), and the shared stream verifies.
    pub fn shared_candidate(&self, dict: &pred_wrt::SharedPwDict) -> Option<Vec<u8>> {
        if dict.config() != &self.cfg {
            return None;
        }
        let mut out = Vec::new();
        let tape = self.tape.take();
        let coded = pred_wrt::encode_with_shared_dict_tape(&self.pre, &mut out, dict, tape.as_ref());
        drop(tape);
        if !coded {
            return None;
        }
        if let Some(local) = self.local_len()
            && out.len() >= local
        {
            return None;
        }
        if !pred_wrt::decodes_to_with_shared_dict(&out, dict, &self.pre) {
            return None;
        }
        Some(out)
    }

    /// [`pred_wrt::SharedPwDict::build`] on the inputs of `stages` one after the other, from
    /// the word tapes they kept. The tapes stay for [`Self::shared_candidate`], in the word
    /// alphabet of the dictionary.
    pub(crate) fn build_shared_dict(stages: &[&Self], cfg: &pred_wrt::Config) -> Option<pred_wrt::SharedPwDict> {
        let mut parts: Vec<_> = stages.iter().map(|s| (s.pre(), s.tape.take())).collect();
        let dict = pred_wrt::SharedPwDict::build_from_tapes(&mut parts, cfg);
        for (stage, (_, tape)) in stages.iter().zip(parts) {
            stage.tape.set(tape.filter(|t| t.heap_bytes() <= PW_KEEP_TAPE_BYTES));
        }
        dict
    }

    /// Verifies the locally coded stream if needed and returns what the plain search returns.
    pub fn finish_local(self) -> (u8, Vec<u8>) {
        match (self.local, self.fallback) {
            (PwLocal::Unverified(out), fallback) => {
                if pred_wrt::decodes_to(&out, &self.pre) {
                    (self.pw_id, out)
                } else {
                    Self::fallback_verify_failed(self.pre, fallback)
                }
            }
            (PwLocal::NotApplied, PwFallback::Keep(id)) => (id, self.pre),
            (PwLocal::NotApplied, PwFallback::WikiMeta) => (REPR_WIKI_META, self.pre),
            (PwLocal::NotApplied, PwFallback::Reorder) => (REPR_REORDER, self.pre),
        }
    }

    fn fallback_verify_failed(pre: Vec<u8>, fallback: PwFallback) -> (u8, Vec<u8>) {
        match fallback {
            PwFallback::Keep(id) => (id, pre),
            // The search checked that `pre` decodes to the input before it made this stage.
            PwFallback::WikiMeta => (REPR_NONE, wiki_meta::decode_owned(pre).expect("verified above")),
            PwFallback::Reorder => {
                let mut orig = Vec::new();
                assert!(reorder::decode(&pre, &mut orig), "verified above");
                (REPR_NONE, orig)
            }
        }
    }
}

#[cfg(feature = "encode")]
fn auto_repr_stage_inner(
    data: Vec<u8>,
    codec: u8,
    level: i32,
    threads: usize,
    allow_wiki_meta: bool,
    keep_tape: bool,
) -> ReprStage {
    let n = data.len();
    if n < 4096 {
        return ReprStage::Done(REPR_NONE, data);
    }
    if fast_lz(codec, level) {
        let (id, out) = fast_lz_repr(&data, level).unwrap_or((REPR_NONE, data));
        return ReprStage::Done(id, out);
    }

    let fast_opt = fast_opt_lz(codec, level);
    let mut out = Vec::new();

    // 0a. MPEG audio Layer III repack
    if mp3_codec(codec, level) && mp3_repr::encode(&data, &mut out) {
        if mp3_repr::decodes_to(&out, &data) {
            drop(data);
            return ReprStage::Done(REPR_MP3, out);
        }
        out.clear();
    }

    // 0. PCM16 WAV
    if codec == CODEC_CM || level >= 3 {
        let wav_ok = if fast_opt {
            wav_repr::encode_with_mode(&data, &mut out, wav_repr::Mode::Delta)
        } else {
            wav_repr::encode(&data, &mut out)
        };
        if wav_ok {
            if wav_repr::decodes_to(&out, &data) {
                drop(data);
                return ReprStage::Done(REPR_WAV, out);
            }
            out.clear();
        }
    }

    // 0b. PDF stream partitioning (a TAR holding PDFs is left to tar_repr)
    if pdf_applies(&data, codec, level) && pdf_repr::encode(&data, &mut out) {
        if pdf_keeps(codec, &out) && pdf_repr::decodes_to(&out, &data) {
            drop(data);
            return ReprStage::Done(REPR_PDF, out);
        }
        out.clear();
    }

    // 1. Generic Structural Text Shredder (CSV/TSV, JSONL, Structured Logs, KV)
    if (codec == CODEC_CM || level >= 2) && struct_text::encode(&data, &mut out, codec == CODEC_LZ)
    {
        if struct_text::decodes_to(&out, &data) {
            drop(data);
            return ReprStage::Done(REPR_STRUCT_TEXT, out);
        }
        out.clear();
    }

    // 2. Generic XML Tag-Tree + Leaf & Attribute Columnar Shredder
    if codec != CODEC_CM
        && level >= 3
        && !fast_opt
        && xml_shred::encode(&data, &mut out, codec == CODEC_BWT)
    {
        if xml_shred::decodes_to(&out, &data) {
            drop(data);
            return ReprStage::Done(REPR_XML_SHRED, out);
        }
        out.clear();
    }

    // 2b. Generic POSIX/USTAR TAR Structural Decomposition + Content-Type Grouping
    if try_tar_repr(&data, codec, level, &mut out) {
        drop(data);
        return ReprStage::Done(REPR_TAR, out);
    }

    // 3. Universal Binary & Signal Bijections
    if codec == CODEC_CM || level >= 3 {
        let allow_bcj = codec == CODEC_CM;
        if biject_v2::encode_with(&data, &mut out, allow_bcj, !fast_opt) {
            if biject_v2::decodes_to(&out, &data) {
                drop(data);
                return ReprStage::Done(REPR_BIJECT, out);
            }
            out.clear();
        }
    }

    // 4. MediaWiki Article Reordering + Columnar Metadata Shredder (M3 / M6 / M5) + pred_wrt
    let want_reorder = (codec == CODEC_CM && level >= 9)
        || (codec == CODEC_FCM && level >= 6)
        || (codec == CODEC_LZ && level >= 8)
        || (codec == CODEC_BWT && level >= 9);
    if want_reorder && n >= 1_048_576 {
        let scan = n.min(131_072);
        let has_page = reorder::find_subslice(&data[..scan], reorder::MARK).is_some();
        if has_page {
            let mut ro_out = Vec::new();
            let use_lg = true;
            if reorder::encode_mt(&data, &mut ro_out, use_lg, threads)
                && reorder::decodes_to(&ro_out, &data)
            {
                // ro_out is verified to decode bit-identically to data; release original buffer now.
                drop(data);

                if codec != CODEC_BWT && (codec != CODEC_CM || allow_wiki_meta) {
                    let mut m3 = Vec::new();
                    if wiki_meta::encode_from_reordered_m3(&ro_out, &mut m3) {
                        if !wiki_meta::m3_gives(&m3, &ro_out) {
                            drop(m3);
                            if codec == CODEC_CM {
                                return ReprStage::Done(REPR_REORDER, ro_out);
                            }
                            let mut orig = Vec::new();
                            assert!(reorder::decode(&ro_out, &mut orig), "verified above");
                            return ReprStage::Done(REPR_NONE, orig);
                        }
                        drop(ro_out);
                        let mut wm_out = Vec::new();
                        let links = codec != CODEC_CM
                            && (wiki_meta::encode_m6_from_m3(&m3, &mut wm_out)
                                || wiki_meta::encode_m5_from_m3(&m3, &mut wm_out));
                        if links {
                            if !wiki_meta::links_layout_gives(&wm_out, &m3) {
                                drop(wm_out);
                                let orig = wiki_meta::decode_owned(m3).expect("verified above");
                                return ReprStage::Done(REPR_NONE, orig);
                            }
                            drop(m3);
                        } else {
                            wm_out = m3;
                        }
                        if codec == CODEC_LZ {
                            return ReprStage::Pw(PwStage::new(
                                wm_out,
                                REPR_WIKI_META_PW,
                                PwFallback::WikiMeta,
                                lz_pw_config(),
                                keep_tape,
                            ));
                        }
                        return ReprStage::Done(REPR_WIKI_META, wm_out);
                    }
                    drop(m3);
                }

                if codec == CODEC_LZ {
                    return ReprStage::Pw(PwStage::new(
                        ro_out,
                        REPR_RO_PRED_WRT,
                        PwFallback::Reorder,
                        lz_pw_config(),
                        keep_tape,
                    ));
                }
                return ReprStage::Done(REPR_REORDER, ro_out);
            }
        }
    }

    if codec == CODEC_CM {
        return ReprStage::Done(REPR_NONE, data);
    }

    // 5. Predictive-Case + Sentence-Flip + Auto-Implicit-Space WRT for LZ (cl L6..L9)
    if codec == CODEC_LZ && !fast_opt {
        return ReprStage::Pw(PwStage::new(
            data,
            REPR_PRED_WRT,
            PwFallback::Keep(REPR_NONE),
            lz_pw_config(),
            keep_tape,
        ));
    }

    ReprStage::Done(REPR_NONE, data)
}

/// Whether an input with this head may hold WAV clips: a RIFF/WAVE file or a TAR.
#[cfg(feature = "encode")]
fn wav_may_apply(prefix: &[u8], total_len: u64) -> bool {
    total_len < 0xFFFF_FFF0
        && (prefix.len() < 12
            || (&prefix[0..4] == b"RIFF" && &prefix[8..12] == b"WAVE")
            || ((total_len & 511) == 0 && (prefix.len() < 512 || tar_repr::tar_chksum_ok(prefix))))
}

/// Conservative streaming pre-probe: returns `false` only when no representation transform
/// can fire on the full input (allowing zero-copy streaming File I/O without changing any archive).
#[cfg(feature = "encode")]
pub fn auto_repr_may_apply_prefix(
    prefix: &[u8],
    mid: &[u8],
    total_len: u64,
    codec: u8,
    level: i32,
) -> bool {
    if total_len < 4096 {
        return false;
    }
    if codec != CODEC_CM && level <= 1 {
        return false;
    }
    if fast_lz(codec, level) {
        let strided = |part: &[u8]| byte_stride(part).is_some();
        return (prefix.len() as u64) < total_len.min(64 << 10)
            || wav_may_apply(prefix, total_len)
            || (level >= 3 && shreds_fast(prefix))
            || (!biject_v2::looks_like_text(prefix)
                && (strided(prefix)
                    || (total_len > prefix.len() as u64 && (mid.len() < 32 << 10 || strided(mid)))));
    }

    let fast_opt = fast_opt_lz(codec, level);

    // 0a. MPEG audio Layer III frames in the head
    if mp3_codec(codec, level) && mp3_repr::looks_like_mp3(prefix) {
        return true;
    }

    // 0. PCM16 WAV (standalone RIFF/WAVE or WAV inside TAR)
    if (codec == CODEC_CM || level >= 3) && wav_may_apply(prefix, total_len) {
        return true;
    }

    // 0b. PDF file (`%PDF-` header) or PDF fragment (stream keywords in the head or middle)
    if pdf_codec(codec, level) {
        if prefix.len() < 1024 || pdf_repr::has_pdf_header(prefix) {
            return true;
        }
        let near = |s: &[u8]| pdf_repr::partition(&s[..s.len().min(256 << 10)]).streams > 0;
        if near(prefix) || near(mid) {
            return true;
        }
    }

    // 1. Generic Structural Text Shredder (256 KB head + optional 128 KB mid KV probe)
    if (codec == CODEC_CM || level >= 2)
        && struct_text::prefix_might_match(prefix, mid, total_len, codec == CODEC_LZ)
    {
        return true;
    }

    // 2. Generic XML Shredder (256 KB head + optional 128 KB mid probe)
    if codec != CODEC_CM
        && level >= 3
        && !fast_opt
        && xml_shred::prefix_might_match(prefix, mid, total_len, codec == CODEC_BWT)
    {
        return true;
    }

    // 2b. POSIX/USTAR TAR (512-byte header checksum + size/alignment)
    if (codec == CODEC_CM || level >= 3)
        && (32768..=0xFFFF_FFF0).contains(&total_len)
        && (total_len & 511) == 0
        && (prefix.len() < 512 || tar_repr::tar_chksum_ok(prefix))
    {
        return true;
    }

    // 3. Universal Binary & Signal Bijections
    if codec == CODEC_CM || level >= 3 {
        let text_lim = total_len.min(32768) as usize;
        let known_text = prefix.len() >= text_lim && biject_v2::looks_like_text(prefix);
        if !known_text {
            let allow_bcj = codec == CODEC_CM;
            if prefix.len() < 4096
                || !biject_v2::auto_select_with(prefix, allow_bcj, !fast_opt).is_identity()
            {
                return true;
            }
            if total_len > prefix.len() as u64
                && (mid.len() < 4096
                    || !biject_v2::auto_select_with(mid, allow_bcj, !fast_opt).is_identity())
            {
                return true;
            }
        }
    }

    // 4. MediaWiki Reorder + WikiMeta
    let want_reorder = (codec == CODEC_CM && level >= 9)
        || (codec == CODEC_FCM && level >= 6)
        || (codec == CODEC_LZ && level >= 8)
        || (codec == CODEC_BWT && level >= 9);
    if want_reorder && total_len >= 1_048_576 {
        let need = total_len.min(131_072) as usize;
        if prefix.len() < need
            || reorder::find_subslice(&prefix[..need], reorder::MARK).is_some()
        {
            return true;
        }
    }

    if codec == CODEC_CM {
        return false;
    }

    // 5. Predictive WRT for LZ (L6..L9)
    if codec == CODEC_LZ && !fast_opt && pred_wrt::prefix_might_match(prefix, mid, total_len) {
        return true;
    }

    false
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use std::path::Path;

    /// Large corpus files are opt-in: set `UZ_CORPUS_DIR` to a directory holding `enwik8-10M`,
    /// `xml`, `mr`, `sao` and friends to run the corpus tests. When it is unset the path does
    /// not exist and those tests return early, so a plain `cargo test` stays light.
    fn corpus_path(name: &str) -> std::path::PathBuf {
        match std::env::var_os("UZ_CORPUS_DIR") {
            Some(dir) => Path::new(&dir).join(name),
            None => Path::new("uz-corpus-dir-not-set").join(name),
        }
    }

    #[test]
    fn test_unknown_repr_and_none_short() {
        assert!(auto_repr_decode(10, b"dummy").is_err());
        assert!(auto_repr_decode(12, b"dummy").is_err());
        assert_eq!(auto_repr_decode(REPR_NONE, b"abc").unwrap(), b"abc");
        assert_eq!(auto_repr_decode_owned(REPR_NONE, b"abc".to_vec()).unwrap(), b"abc");
        assert!(auto_repr_encode_opt(b"too short", CODEC_LZ, 9).is_none());
    }

    #[test]
    fn test_biject_all_modes_roundtrip_and_decodes_to() {
        let mut raw = vec![0u8; 25_001];
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for (idx, b) in raw.iter_mut().enumerate() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = if idx % 23 == 0 { 0xE8 } else if idx % 29 == 0 { 0x00 } else { (s >> 56) as u8 };
        }
        let mut specs = vec![
            biject_v2::Spec { mode: biject_v2::Mode::None, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::Shuf, stride: 13, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::ShufDelta, stride: 17, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::ShufXor, stride: 11, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::XorDelta, stride: 7, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::Pred2d16, width2d: 64, flags2d: 1 | 2 | 4 | (2 << 3), ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::Pred2d8, width2d: 48, flags2d: 1 | 4 | 8 | 16, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::BcjX86, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::BcjArm64, ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::Pred2d16Nlms, width2d: 64, flags2d: 1 | (2 << 1), ..Default::default() },
            biject_v2::Spec { mode: biject_v2::Mode::Pred2d16Calic, width2d: 64, flags2d: 1, ..Default::default() },
        ];
        let mut rec = biject_v2::Spec {
            mode: biject_v2::Mode::RecDelta,
            stride: 12,
            nspans: 2,
            ..Default::default()
        };
        rec.spans[0] = biject_v2::Span { col: 0, width: 4, be: false, zz: true };
        rec.spans[1] = biject_v2::Span { col: 6, width: 2, be: true, zz: false };
        specs.push(rec.clone());
        let mut rsh = rec.clone();
        rsh.mode = biject_v2::Mode::RecDelSh;
        specs.push(rsh);
        let mut rb = rec;
        rb.mode = biject_v2::Mode::RecBands;
        rb.nbands = 3;
        for (c, band) in rb.col_band.iter_mut().enumerate().take(12) {
            *band = (c % 3) as u8;
        }
        specs.push(rb);

        for sp in &specs {
            let mut body = Vec::new();
            biject_v2::forward(&raw, &mut body, sp);
            let mut framed = Vec::new();
            framed.extend_from_slice(b"BJ");
            sp.serialize(&mut framed);
            framed.extend_from_slice(&body);
            let mut back = Vec::new();
            assert!(biject_v2::decode(&framed, &mut back), "decode failed for {:?}", sp.mode);
            assert_eq!(back, raw, "decode mismatch for {:?}", sp.mode);
            assert!(biject_v2::decodes_to(&framed, &raw), "decodes_to failed for {:?}", sp.mode);
            let mut bad = raw.clone();
            bad[12345] ^= 1;
            assert!(!biject_v2::decodes_to(&framed, &bad), "decodes_to false positive for {:?}", sp.mode);
        }
    }

    #[test]
    fn test_owned_decode_enwik8_10m() {
        let path = corpus_path("enwik8-10M");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read enwik8-10M");
        let (id_cc, enc_cc) = auto_repr_encode_opt(&data, CODEC_FCM, 8).expect("some");
        assert_eq!(id_cc, REPR_WIKI_META);
        assert_eq!(auto_repr_decode_owned(id_cc, enc_cc).unwrap(), data);

        let (id_cl, enc_cl) = auto_repr_encode_opt(&data, CODEC_LZ, 9).expect("some");
        assert_eq!(id_cl, REPR_WIKI_META_PW);
        assert_eq!(auto_repr_decode_owned(id_cl, enc_cl).unwrap(), data);
    }

    #[test]
    fn test_struct_text_csv_and_jsonl_roundtrip() {
        // CSV with categorical + delta numeric + cross-column numeric
        let mut csv = Vec::new();
        for i in 0..500u32 {
            let sym = match i % 4 {
                0 => "AAPL",
                1 => "GOOG",
                2 => "MSFT",
                _ => "NVDA",
            };
            let bid = 10000 + (i % 17) * 5;
            let ask = bid + 2;
            let line = format!(
                "2026-12-01T12:00:{:02}.{:03}Z,{},{}.{:02},{}.{:02},req_{:09}\n",
                i % 60,
                (i * 7) % 1000,
                sym,
                bid / 100,
                bid % 100,
                ask / 100,
                ask % 100,
                1000000 + i
            );
            csv.extend_from_slice(line.as_bytes());
        }
        let (id, enc) = auto_repr_encode(CODEC_LZ, 6, &csv);
        assert_eq!(id, REPR_STRUCT_TEXT);
        let dec = auto_repr_decode(id, &enc).unwrap();
        assert_eq!(dec, csv);
        assert_eq!(auto_repr_encode(CODEC_LZ, 5, &csv).0, REPR_STRUCT_TEXT);

        // JSONL
        let mut jsonl = Vec::new();
        for i in 0..300u32 {
            let line = format!(
                "{{\"id\":{},\"user\":\"user_{}\",\"level\":\"INFO\",\"latency\":{}}}\n",
                1000 + i,
                i % 5,
                10 + (i % 7)
            );
            jsonl.extend_from_slice(line.as_bytes());
        }
        assert_eq!(auto_repr_encode(CODEC_LZ, 5, &jsonl).0, REPR_STRUCT_TEXT);
        let (id2, enc2) = auto_repr_encode(CODEC_FCM, 5, &jsonl);
        assert_eq!(id2, REPR_STRUCT_TEXT);
        assert_eq!(auto_repr_decode(id2, &enc2).unwrap(), jsonl);
    }

    #[test]
    fn test_wav_repr_roundtrip() {
        let frames = 2048usize;
        let channels = 2usize;
        let data_bytes = frames * channels * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&(channels as u16).to_le_bytes());
        wav.extend_from_slice(&44100u32.to_le_bytes());
        wav.extend_from_slice(&((44100 * channels * 2) as u32).to_le_bytes());
        wav.extend_from_slice(&((channels * 2) as u16).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        for i in 0..frames {
            let l = ((i as f64 * 0.05).sin() * 12000.0) as i16;
            let r = l.wrapping_add(((i % 13) as i16) - 6);
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        let (id, enc) = auto_repr_encode(CODEC_LZ, 5, &wav);
        assert_eq!(id, REPR_WAV);
        assert_eq!(auto_repr_decode(id, &enc).unwrap(), wav);
    }

    #[test]
    fn test_pdf_repr_selected_for_lz_codec_and_roundtrips() {
        let mut seed = 5u32;
        let mut pdf = b"%PDF-1.6\n".to_vec();
        for k in 0..24 {
            let body: Vec<u8> = (0..2000)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect();
            pdf.extend_from_slice(format!("{k} 0 obj\n<< /Length 2000 /Filter /FlateDecode >>\nstream\n").as_bytes());
            pdf.extend_from_slice(&body);
            pdf.extend_from_slice(b"\nendstream\nendobj\n");
            pdf.extend_from_slice(format!("{} 0 obj\n<< /Type /Page /Contents {k} 0 R >>\nendobj\n", k + 100).as_bytes());
        }
        pdf.extend_from_slice(b"trailer\n<< /Size 25 >>\n%%EOF\n");
        let (id, enc) = auto_repr_encode(CODEC_LZ, 5, &pdf);
        assert_eq!(id, REPR_PDF);
        assert_eq!(auto_repr_decode(id, &enc).unwrap(), pdf);
        assert_eq!(auto_repr_decode_owned(id, enc).unwrap(), pdf);
        assert!(auto_repr_may_apply_prefix(&pdf, &[], pdf.len() as u64, CODEC_LZ, 5));
        // Only the LZ tier partitions: the context-mixing tiers lose ratio on the permutation
        // unless they can store an opaque tail raw (held back, experiment `pdf-opaque-tail-cc-fast`).
        for (codec, level) in [(CODEC_FCM, 6), (CODEC_CM, 9), (CODEC_BWT, 5), (CODEC_LZ, 1)] {
            assert_ne!(auto_repr_encode(codec, level, &pdf).0, REPR_PDF, "codec {codec} level {level}");
        }
        let first = pdf.windows(7).position(|w| w == b"stream\n").unwrap() + 7;
        let body = pdf[first..first + 2000].to_vec();
        let mut dup = b"%PDF-1.6\n".to_vec();
        for k in 0..24 {
            dup.extend_from_slice(format!("{k} 0 obj\n<< /Length 2000 /Filter /FlateDecode >>\nstream\n").as_bytes());
            dup.extend_from_slice(&body);
            dup.extend_from_slice(b"\nendstream\nendobj\n");
        }
        assert_eq!(auto_repr_encode(CODEC_LZ, 5, &dup).0, REPR_PDF);
        for (codec, level) in [(CODEC_FCM, 6), (CODEC_CM, 9)] {
            assert_ne!(auto_repr_encode(codec, level, &dup).0, REPR_PDF, "codec {codec}");
        }
        // A TAR holding the PDF is left to tar_repr.
        let mut tar = vec![0u8; 512];
        tar[..7].copy_from_slice(b"doc.pdf");
        tar[100..107].copy_from_slice(b"0000644");
        tar[124..135].copy_from_slice(format!("{:011o}", pdf.len()).as_bytes());
        tar[156] = b'0';
        tar[148..156].fill(b' ');
        let sum: u32 = tar.iter().map(|&b| u32::from(b)).sum();
        tar[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
        assert!(tar_repr::tar_chksum_ok(&tar));
        tar.extend_from_slice(&pdf);
        assert!(!pdf_applies(&tar, CODEC_LZ, 5));
    }

    #[test]
    fn test_corpus_enwik8_10m_roundtrip() {
        let path = corpus_path("enwik8-10M");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read enwik8-10M");

        // CODEC_FCM level 8 -> REPR_WIKI_META (M6)
        let (id_cc, enc_cc) = auto_repr_encode(CODEC_FCM, 8, &data);
        assert_eq!(id_cc, REPR_WIKI_META, "expected REPR_WIKI_META for cc 8");
        assert_eq!(wiki_meta::layout_of(&enc_cc), b'6', "expected M6 layout on enwik8-10M");
        let dec_cc = auto_repr_decode(id_cc, &enc_cc).expect("decode cc 8");
        assert_eq!(dec_cc, data, "enwik8-10M cc 8 roundtrip mismatch");

        // CODEC_LZ level 9 -> REPR_WIKI_META_PW (M6 + pred_wrt)
        let (id_cl, enc_cl) = auto_repr_encode(CODEC_LZ, 9, &data);
        assert_eq!(id_cl, REPR_WIKI_META_PW, "expected REPR_WIKI_META_PW for cl 9");
        let dec_cl = auto_repr_decode(id_cl, &enc_cl).expect("decode cl 9");
        assert_eq!(dec_cl, data, "enwik8-10M cl 9 roundtrip mismatch");

        // Direct pred_wrt roundtrip on enwik8-10M
        let cfg = pred_wrt::Config {
            pred_case: true,
            sentence_flip: true,
            implicit_space: true,
            multilingual: true,
            sort_mode: 2,
            ..Default::default()
        };
        let mut pw = Vec::new();
        assert!(pred_wrt::encode(&data, &mut pw, &cfg));
        let mut pw_dec = Vec::new();
        assert!(pred_wrt::decode(&pw, &mut pw_dec));
        assert_eq!(pw_dec, data, "enwik8-10M pred_wrt roundtrip mismatch");
    }

    #[test]
    fn test_corpus_xml_roundtrip() {
        let path = corpus_path("xml");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read xml");
        let (id, enc) = auto_repr_encode(CODEC_LZ, 6, &data);
        assert_eq!(id, REPR_XML_SHRED, "expected REPR_XML_SHRED on xml at L6");
        let dec = auto_repr_decode(id, &enc).expect("decode xml");
        assert_eq!(dec, data, "xml roundtrip mismatch");
        assert_eq!(auto_repr_encode(CODEC_LZ, 5, &data).0, REPR_NONE, "L5 skips xml_shred");
    }

    #[test]
    fn test_corpus_mr_roundtrip() {
        let path = corpus_path("mr");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read mr");
        let (id, enc) = auto_repr_encode(CODEC_LZ, 5, &data);
        assert_eq!(id, REPR_BIJECT, "expected REPR_BIJECT on mr");
        let dec = auto_repr_decode(id, &enc).expect("decode mr");
        assert_eq!(dec, data, "mr roundtrip mismatch");
    }

    #[test]
    fn test_corpus_sao_roundtrip() {
        let path = corpus_path("sao");
        if !path.exists() {
            return;
        }
        let data = std::fs::read(&path).expect("read sao");
        let (id, enc) = auto_repr_encode(CODEC_LZ, 5, &data);
        assert_eq!(id, REPR_BIJECT, "expected REPR_BIJECT on sao");
        let dec = auto_repr_decode(id, &enc).expect("decode sao");
        assert_eq!(dec, data, "sao roundtrip mismatch");
    }

    fn fnv64(data: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    #[test]
    #[ignore]
    fn bench_repr_timings() {
        use std::time::Instant;

        let bench_auto = |name: &str, codec: u8, level: i32, iters: usize| {
            let path = corpus_path(name);
            let data = std::fs::read(&path).expect("read corpus");
            let mut enc_ms = Vec::with_capacity(iters);
            let mut dec_ms = Vec::with_capacity(iters);
            let mut last_id = 0u8;
            let mut last_len = 0usize;
            let mut last_hash = 0u64;
            for _ in 0..iters {
                let t0 = Instant::now();
                let (id, enc) = auto_repr_encode(codec, level, &data);
                let te = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = Instant::now();
                let dec = auto_repr_decode(id, &enc).expect("decode");
                let td = t1.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(dec, data, "roundtrip mismatch on {name}");
                enc_ms.push(te);
                dec_ms.push(td);
                last_id = id;
                last_len = enc.len();
                last_hash = fnv64(&enc);
            }
            enc_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            dec_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "BENCH {:<16} codec={} L={} id={} out={} hash={:016x} | enc_med={:7.2}ms (min={:7.2}ms) | dec_med={:7.2}ms (min={:7.2}ms)",
                name,
                codec,
                level,
                last_id,
                last_len,
                last_hash,
                enc_ms[iters / 2],
                enc_ms[0],
                dec_ms[iters / 2],
                dec_ms[0],
            );
        };

        bench_auto("enwik8-10M", CODEC_FCM, 8, 5);
        bench_auto("enwik8-10M", CODEC_LZ, 9, 5);
        bench_auto("xml", CODEC_LZ, 5, 5);
        bench_auto("mr", CODEC_LZ, 5, 5);
        bench_auto("sao", CODEC_LZ, 5, 5);

        // Stage breakdown on enwik8-10M
        let data = std::fs::read(corpus_path("enwik8-10M")).expect("read enwik8-10M");
        let t0 = Instant::now();
        let mut ro = Vec::new();
        assert!(reorder::encode(&data, &mut ro, true));
        let t_ro_enc = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        assert!(reorder::decodes_to(&ro, &data));
        let t_ro_chk = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let mut m3 = Vec::new();
        assert!(wiki_meta::encode_from_reordered_m3(&ro, &mut m3));
        let t_m3_enc = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        assert!(wiki_meta::m3_gives(&m3, &ro));
        let t_m3_chk = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let mut m6 = Vec::new();
        assert!(wiki_meta::encode_m6_from_m3(&m3, &mut m6));
        let t_m6_enc = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        assert!(wiki_meta::links_layout_gives(&m6, &m3));
        let t_m6_chk = t0.elapsed().as_secs_f64() * 1000.0;

        let cfg = pred_wrt::Config {
            pred_case: true,
            sentence_flip: true,
            implicit_space: true,
            multilingual: true,
            sort_mode: 2,
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut pw = Vec::new();
        assert!(pred_wrt::encode(&m6, &mut pw, &cfg));
        let t_pw_enc = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut pw_dec = Vec::new();
        assert!(pred_wrt::decode(&pw, &mut pw_dec));
        let t_pw_dec = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(pw_dec, m6);

        let t0 = Instant::now();
        let mut m3_back = Vec::new();
        assert!(wiki_meta::m6_to_m3(&m6, &mut m3_back, usize::MAX));
        let t_m6_dec = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut ro_back = Vec::new();
        assert!(wiki_meta::decode_to_reordered_m3(&m3_back, &mut ro_back, usize::MAX));
        let t_m3_dec = t0.elapsed().as_secs_f64() * 1000.0;
        let t0 = Instant::now();
        let mut orig_back = Vec::new();
        assert!(reorder::decode(&ro_back, &mut orig_back));
        let t_ro_dec = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(orig_back, data);

        println!(
            "STAGE enwik8-10M: ro_enc={:.2}ms ro_chk={:.2}ms | m3_enc={:.2}ms m3_chk={:.2}ms | m6_enc={:.2}ms m6_chk={:.2}ms | pw_enc={:.2}ms pw_dec={:.2}ms | m6_dec={:.2}ms m3_dec={:.2}ms ro_dec={:.2}ms",
            t_ro_enc, t_ro_chk, t_m3_enc, t_m3_chk, t_m6_enc, t_m6_chk, t_pw_enc, t_pw_dec, t_m6_dec, t_m3_dec, t_ro_dec
        );
        println!(
            "STAGE HASHES: ro={:016x}({}) m3={:016x}({}) m6={:016x}({}) pw={:016x}({})",
            fnv64(&ro), ro.len(), fnv64(&m3), m3.len(), fnv64(&m6), m6.len(), fnv64(&pw), pw.len()
        );

        // Also test pred_wrt sort_mode=3 (exercises sem_cluster_mdl)
        let cfg3 = pred_wrt::Config {
            sort_mode: 3,
            ..cfg
        };
        let t0 = Instant::now();
        let mut pw3 = Vec::new();
        assert!(pred_wrt::encode(&data, &mut pw3, &cfg3));
        let t_pw3 = t0.elapsed().as_secs_f64() * 1000.0;
        let mut pw3_dec = Vec::new();
        assert!(pred_wrt::decode(&pw3, &mut pw3_dec) && pw3_dec == data);
        println!("STAGE pred_wrt_mdl (enwik8-10M): {:.2}ms out={} hash={:016x}", t_pw3, pw3.len(), fnv64(&pw3));

        // Full enwik8 (100 MB) single run: 1T vs 8T (owned)
        if corpus_path("enwik8").exists() {
            let data100 = std::fs::read(corpus_path("enwik8")).expect("read enwik8");

            // Reorder-only 1T vs 8T on enwik8 (100 MB)
            let t0 = Instant::now();
            let mut ro1 = Vec::new();
            assert!(reorder::encode_mt(&data100, &mut ro1, true, 1));
            let t_ro1 = t0.elapsed().as_secs_f64() * 1000.0;
            let h_ro1 = fnv64(&ro1);
            let len_ro1 = ro1.len();
            drop(ro1);

            let t0 = Instant::now();
            let mut ro8 = Vec::new();
            assert!(reorder::encode_mt(&data100, &mut ro8, true, 8));
            let t_ro8 = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(fnv64(&ro8), h_ro1, "reorder 8T hash mismatch vs 1T!");
            assert_eq!(ro8.len(), len_ro1);
            println!(
                "REORDER enwik8 (100 MB): 1T={:.2}ms | 8T={:.2}ms ({:.2}x) | out={} hash={:016x}",
                t_ro1,
                t_ro8,
                t_ro1 / t_ro8,
                len_ro1,
                h_ro1
            );

            // Also benchmark M5 iltitle on enwik8 M3
            let mut m3 = Vec::new();
            assert!(wiki_meta::encode_from_reordered_m3(&ro8, &mut m3));
            drop(ro8);
            let t0 = Instant::now();
            let mut m5 = Vec::new();
            assert!(wiki_meta::encode_m5_from_m3(&m3, &mut m5));
            let t_m5_enc = t0.elapsed().as_secs_f64() * 1000.0;
            let t0 = Instant::now();
            let mut m3_back = Vec::new();
            assert!(wiki_meta::m5_to_m3(&m5, &mut m3_back, usize::MAX));
            let t_m5_dec = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(m3_back, m3);
            println!(
                "ILTITLE M5 enwik8 (100 MB): enc={:.2}ms dec={:.2}ms out={} hash={:016x}",
                t_m5_enc,
                t_m5_dec,
                m5.len(),
                fnv64(&m5)
            );
            drop(m5);
            drop(m3_back);
            drop(m3);

            // Full auto_repr_encode_owned on enwik8 (100 MB) 1T and 8T
            for &(codec, level) in &[(CODEC_FCM, 8), (CODEC_LZ, 9)] {
                let mut h_ref = 0u64;
                for &thr in &[1usize, 8] {
                    let owned = data100.clone();
                    let t0 = Instant::now();
                    let (id, enc) = auto_repr_encode_owned(owned, codec, level, thr);
                    let te = t0.elapsed().as_secs_f64() * 1000.0;
                    let h = fnv64(&enc);
                    let out_len = enc.len();
                    let t1 = Instant::now();
                    let dec = auto_repr_decode_owned(id, enc).expect("decode owned");
                    let td = t1.elapsed().as_secs_f64() * 1000.0;
                    assert_eq!(dec, data100);
                    if thr == 1 {
                        h_ref = h;
                    } else {
                        assert_eq!(h, h_ref, "owned 8T hash mismatch vs 1T");
                    }
                    println!(
                        "BENCH enwik8-owned({}T) codec={} L={} id={} out={} hash={:016x} | enc={:7.2}ms | dec={:7.2}ms",
                        thr, codec, level, id, out_len, h, te, td
                    );
                }
            }
        }
    }

    #[test]
    fn test_find_byte2_exact() {
        let mut buf = vec![b'a'; 513];
        assert_eq!(find_byte2(&buf, b'<', b'['), None);
        for &pos in &[0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 255, 511, 512] {
            buf.fill(b'a');
            buf[pos] = if pos % 2 == 0 { b'<' } else { b'[' };
            assert_eq!(find_byte2(&buf, b'<', b'['), Some(pos), "pos={pos}");
            // Misaligned start
            if pos >= 3 {
                assert_eq!(find_byte2(&buf[3..], b'<', b'['), Some(pos - 3), "off3 pos={pos}");
            }
        }
    }

    #[test]
    fn test_p0_malformed_inputs_no_oom_or_overflow() {
        // 1. pred_wrt: huge num_words and huge orig_size must return false without OOM/panic.
        let mut pw_bad_nw = vec![0u8; 32];
        pw_bad_nw[0] = b'P';
        pw_bad_nw[1] = b'W';
        pw_bad_nw[10..18].copy_from_slice(&100u64.to_le_bytes());
        pw_bad_nw[18..22].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        let mut out = Vec::new();
        assert!(!pred_wrt::decode(&pw_bad_nw, &mut out));
        assert!(!pred_wrt::decodes_to(&pw_bad_nw, &[0u8; 100]));

        let mut pw_bad_orig = vec![0u8; 32];
        pw_bad_orig[0] = b'P';
        pw_bad_orig[1] = b'W';
        pw_bad_orig[10..18].copy_from_slice(&u64::MAX.to_le_bytes());
        pw_bad_orig[18..22].copy_from_slice(&0u32.to_le_bytes());
        assert!(!pred_wrt::decode(&pw_bad_orig, &mut out));

        // orig_size = 100000 with 0 dict words and 10 body bytes -> exceeds bound
        pw_bad_orig[10..18].copy_from_slice(&100_000u64.to_le_bytes());
        assert!(!pred_wrt::decode(&pw_bad_orig, &mut out));

        // 2. wiki_meta M3: huge sl[i] and head+tail overflow must return false cleanly;
        // legacy M2 archives are no longer accepted.
        let encode_a16 = |dst: &mut Vec<u8>, mut v: u64| {
            while v >= 16 {
                dst.push(b'!' + (v & 15) as u8);
                v >>= 4;
            }
            dst.push(b'1' + v as u8);
        };
        let mut wm = vec![b'X'; 64];
        let body_end = wm.len();
        encode_a16(&mut wm, 1); // n = 1
        encode_a16(&mut wm, u64::MAX - 5); // head overflow
        encode_a16(&mut wm, 10); // tail
        encode_a16(&mut wm, 0); // fields
        encode_a16(&mut wm, 0); // rw
        for _ in 0..9 {
            encode_a16(&mut wm, u64::MAX - 1); // huge sl[i]
        }
        let trailer = format!("M3{:014}", body_end);
        wm.extend_from_slice(trailer.as_bytes());
        assert!(!wiki_meta::decode(&wm, &mut out), "malformed M3");
        let mut legacy_m2 = vec![b'X'; 64];
        let m2_be = legacy_m2.len();
        legacy_m2.extend_from_slice(format!("M2{:014}", m2_be).as_bytes());
        assert_eq!(wiki_meta::layout_of(&legacy_m2), 0);
        assert!(!wiki_meta::decode(&legacy_m2, &mut out), "legacy M2");

        // 3. tar_repr: huge ne (would overflow ne * 512) and huge glen
        let mut tr = vec![0u8; 64];
        tr[0] = b'T';
        tr[1] = b'R';
        tr[2..10].copy_from_slice(&1024u64.to_le_bytes());
        tr[10..14].copy_from_slice(&0x1000_0000u32.to_le_bytes());
        assert!(!tar_repr::decode(&tr, &mut out));
    }

    fn noise(len: usize) -> Vec<u8> {
        let mut s = 0x517c_c1b7_2722_0a95u64;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (s >> 56) as u8
            })
            .collect()
    }

    #[test]
    fn test_auto_repr_encode_owned_and_preprobe() {
        // Incompressible pseudo-random 2 MiB buffer: pre-probe must return false & owned returns REPR_NONE
        let rnd = noise(2 << 20);
        let mid_off = rnd.len() / 2;
        for &codec in &[CODEC_LZ, CODEC_BWT, CODEC_FCM] {
            for level in 1..=9 {
                assert!(
                    !auto_repr_may_apply_prefix(
                        &rnd[..262_144],
                        &rnd[mid_off..mid_off + 135_168],
                        rnd.len() as u64,
                        codec,
                        level
                    ),
                    "random should not trigger pre-probe for codec={codec} L={level}"
                );
            }
        }
        let (rid, out_rnd) = auto_repr_encode_owned(rnd.clone(), CODEC_LZ, 9, 4);
        assert_eq!(rid, REPR_NONE);
        assert_eq!(out_rnd, rnd);

        // Level <= 1 always returns false on streaming codecs even for structured data
        let mut csv = Vec::new();
        for i in 0..500u32 {
            csv.extend_from_slice(format!("2026-12-01T12:00:{:02}Z,AAPL,{},{}\n", i % 60, i, i + 2).as_bytes());
        }
        assert!(!auto_repr_may_apply_prefix(&csv, &[], csv.len() as u64, CODEC_LZ, 1));
        assert!(!auto_repr_may_apply_prefix(&csv, &[], csv.len() as u64, CODEC_BWT, 1));
        assert!(!auto_repr_may_apply_prefix(&csv, &[], csv.len() as u64, CODEC_FCM, 1));
        assert!(auto_repr_may_apply_prefix(&csv, &[], csv.len() as u64, CODEC_LZ, 4));

        // Corpus parity: owned (1T & 8T) == ref, and pre-probe never false-negatives
        for &(name, codec, level) in &[
            ("enwik8-10M", CODEC_FCM, 8),
            ("enwik8-10M", CODEC_LZ, 9),
            ("xml", CODEC_LZ, 5),
            ("mr", CODEC_LZ, 5),
            ("sao", CODEC_LZ, 5),
            ("mr", CODEC_LZ, 2),
            ("sao", CODEC_LZ, 3),
        ] {
            let path = corpus_path(name);
            if !path.exists() {
                continue;
            }
            let data = std::fs::read(&path).expect("read corpus");
            let pref = &data[..data.len().min(262_144)];
            let mid = if data.len() >= 1_048_576 {
                let m0 = data.len() / 2;
                &data[m0..(m0 + 135_168).min(data.len())]
            } else {
                &data[data.len() / 2..]
            };
            let (id_ref, enc_ref) = auto_repr_encode(codec, level, &data);
            if id_ref != REPR_NONE {
                assert!(
                    auto_repr_may_apply_prefix(pref, mid, data.len() as u64, codec, level),
                    "pre-probe false negative on {name} codec={codec} L={level}"
                );
            }
            let (id_1t, enc_1t) = auto_repr_encode_owned(data.clone(), codec, level, 1);
            let (id_8t, enc_8t) = auto_repr_encode_owned(data.clone(), codec, level, 8);
            assert_eq!(id_1t, id_ref, "owned 1T id mismatch on {name}");
            assert_eq!(enc_1t, enc_ref, "owned 1T bytes mismatch on {name}");
            assert_eq!(id_8t, id_ref, "owned 8T id mismatch on {name}");
            assert_eq!(enc_8t, enc_ref, "owned 8T bytes mismatch on {name}");
        }
    }

    /// Sound without a period, as little-endian 16-bit samples: small random steps that drift
    /// back to zero.
    fn pcm16(samples: usize) -> Vec<u8> {
        let mut level = 0i32;
        noise(samples)
            .iter()
            .flat_map(|&b| {
                level += 4 * (i32::from(b) - 128) - level / 1024;
                (level as i16).to_le_bytes()
            })
            .collect()
    }

    fn wav_file(pcm: &[u8]) -> Vec<u8> {
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
        wav.extend_from_slice(&44_100u32.to_le_bytes());
        wav.extend_from_slice(&88_200u32.to_le_bytes());
        wav.extend_from_slice(b"\x02\0\x10\0data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(pcm);
        wav
    }

    /// What L1, L2 and L3 of the LZ tier select per kind of data. L4 and L5 keep `struct_text`
    /// and fixed transforms without `pred_wrt` or `xml_shred`, while L6 runs the full search.
    #[test]
    fn fast_lz_levels_select_only_cheap_transforms() {
        let jsonl: Vec<u8> = (0..6000u32)
            .flat_map(|i| {
                let (user, ms) = (i % 5, 10 + i % 7);
                format!("{{\"id\":{i},\"user\":\"user_{user}\",\"ms\":{ms}}}\n").into_bytes()
            })
            .collect();
        let pcm = pcm16(150_000);
        let none = [REPR_NONE; 3];
        let cases = [
            ("prose", crate::wrt::test_data::english(200_000), none),
            ("xml", crate::scanner::test_data::xml_pages(600), none),
            ("csv", crate::scanner::test_data::csv(6000), none),
            ("random", noise(200_000), none),
            ("jsonl", jsonl, [REPR_NONE, REPR_NONE, REPR_STRUCT_TEXT]),
            ("wav", wav_file(&pcm), [REPR_NONE, REPR_WAV, REPR_WAV]),
            ("pcm without a header", pcm, [REPR_NONE, REPR_BIJECT, REPR_BIJECT]),
        ];
        for (name, data, want) in &cases {
            let probe = |level| auto_repr_may_apply_prefix(data, &[], data.len() as u64, CODEC_LZ, level);
            for (level, &want) in (1..).zip(want) {
                let (id, enc) = auto_repr_encode(CODEC_LZ, level, data);
                assert_eq!(id, want, "{name} L{level}");
                assert!(auto_repr_decode(id, &enc).unwrap() == *data, "{name} L{level}");
                let owned = auto_repr_encode_owned(data.clone(), CODEC_LZ, level, 1);
                assert!(owned == (id, enc), "{name} L{level} owned");
                assert!(id == REPR_NONE || probe(level), "{name} L{level} pre-probe");
            }
            assert!(!probe(1), "{name}");
            let want_fast_opt = if *name == "csv" { REPR_STRUCT_TEXT } else { want[2] };
            for fast_opt_level in [4, 5] {
                let (id, enc) = auto_repr_encode(CODEC_LZ, fast_opt_level, data);
                assert_eq!(id, want_fast_opt, "{name} L{fast_opt_level}");
                assert!(auto_repr_decode(id, &enc).unwrap() == *data, "{name} L{fast_opt_level}");
                let owned = auto_repr_encode_owned(data.clone(), CODEC_LZ, fast_opt_level, 1);
                assert!(owned == (id, enc), "{name} L{fast_opt_level} owned");
                assert!(id == REPR_NONE || probe(fast_opt_level), "{name} L{fast_opt_level} pre-probe");
            }
            let l6 = auto_repr_encode(CODEC_LZ, 6, data);
            assert!(l6 == auto_repr_encode_owned(data.clone(), CODEC_LZ, 6, 1), "{name} L6 owned");
        }
    }

    /// Only where the prediction clearly wins is there no need to code the plain bytes as well.
    #[test]
    fn a_clear_prediction_gain_is_seen_from_samples() {
        let sound = pcm16(3 << 19);
        let spec = fast_planes(&sound).unwrap();
        let planes = |data: &[u8]| {
            let mut out = Vec::new();
            biject_v2::forward(data, &mut out, &spec);
            out
        };
        let predicted = planes(&sound);
        let clear_prediction_gain = |plain: &[u8], predicted: &[u8]| clear_prediction_gain(plain, predicted, 18);
        assert!(clear_prediction_gain(&sound, &predicted));
        assert!(!clear_prediction_gain(&predicted, &sound), "a loss");
        assert!(!clear_prediction_gain(&sound, &sound), "no gain");
        let noise = noise(3 << 20);
        assert!(!clear_prediction_gain(&noise, &noise), "noise");
        // Half of the samples in noise: the gain is there, but not a clear one.
        let mixed: Vec<u8> = sound.iter().zip(&noise).map(|(&s, &n)| if n < 200 { n } else { s }).collect();
        assert!(!clear_prediction_gain(&mixed, &planes(&mixed)), "little gain");
        // That of the sound is clear to those who ask for a tenth, not to those who ask for a third.
        assert!(!super::clear_prediction_gain(&sound, &predicted, 13), "not enough");
        let slope: Vec<u8> = (0..3u32 << 19)
            .flat_map(|i| ((i * 37 + u32::from(noise[i as usize] & 7)) as u16).to_le_bytes())
            .collect();
        assert!(super::clear_prediction_gain(&slope, &planes(&slope), 13), "enough");
        // Coding a short segment twice takes little time.
        for len in [0, 1, 8 << 10, (2 << 20) - 2] {
            assert!(!clear_prediction_gain(&sound[..len], &predicted[..len]), "{len} bytes");
        }
        assert!(clear_prediction_gain(&sound[..2 << 20], &planes(&sound[..2 << 20])));
    }

    #[test]
    fn fast_planes_need_a_stride_and_a_gain() {
        use biject_v2::Mode;
        let noise = noise(300_000);

        // Sound: each sample is close to the one before.
        let spec = fast_planes(&pcm16(150_000)).unwrap();
        assert_eq!((spec.mode, spec.stride), (Mode::ShufDelta, 2));
        // Eight fields of noise, each within its own range: a difference would only add noise.
        let fields: Vec<u8> = noise
            .chunks_exact(8)
            .flat_map(|b| {
                let base = [0, 0, 0, 128, 0, 128, 128, 128];
                std::array::from_fn::<u8, 8, _>(|i| base[i] + (b[i] >> 3))
            })
            .collect();
        let spec = fast_planes(&fields).unwrap();
        assert_eq!((spec.mode, spec.stride), (Mode::Shuf, 8));

        // Records with a stride, but each one a copy of an earlier one: LZ matches them whole,
        // and planes would break the matches.
        let table: Vec<[u8; 24]> = noise
            .chunks_exact(12)
            .take(64)
            .map(|b| std::array::from_fn(|i| if i < 12 { b[i] } else { i as u8 }))
            .collect();
        let copies: Vec<u8> = noise.iter().take(12_000).flat_map(|&b| table[usize::from(b & 63)]).collect();
        assert_eq!(byte_stride(&copies), Some(24));
        assert!(fast_planes(&copies).is_none());

        assert!(fast_planes(&noise).is_none(), "no stride");
        assert!(fast_planes(&pcm16(60_000)).is_none(), "shorter than a trial window");
        assert!(fast_planes(&crate::wrt::test_data::english(300_000)).is_none(), "text");
    }

    #[test]
    fn pw_stage_finish_local_rejects_corrupted_stream_and_falls_back() {
        let prose = crate::wrt::test_data::english(200_000);
        let mut stage = PwStage::new(
            prose.clone(),
            REPR_PRED_WRT,
            PwFallback::Keep(REPR_NONE),
            lz_pw_config(),
            false,
        );
        assert!(stage.selects_pw());
        let PwLocal::Unverified(ref mut out) = stage.local else {
            panic!("expected unverified PW");
        };
        let mid = out.len() / 2;
        out[mid] ^= 0xFF;
        assert!(!pred_wrt::decodes_to(out, &prose));
        assert_eq!(stage.finish_local(), (REPR_NONE, prose));

        // Build a synthetic MediaWiki stream whose reordered payload accepts `pred_wrt`.
        let body = String::from_utf8(crate::wrt::test_data::english(10_000)).unwrap();
        let mut wiki = Vec::with_capacity(900_000);
        for i in 0..80 {
            let page = format!(
                "  <page>\n    <title>Article {i}</title>\n    <ns>0</ns>\n    <id>{}</id>\n    <revision><id>{}</id><text xml:space=\"preserve\">{body}</text></revision>\n  </page>\n",
                1000 + i,
                2000 + i
            );
            wiki.extend_from_slice(page.as_bytes());
        }
        let mut ro = Vec::new();
        assert!(reorder::encode(&wiki, &mut ro, true));
        assert!(reorder::decodes_to(&ro, &wiki));
        let mut stage_ro = PwStage::new(
            ro,
            REPR_RO_PRED_WRT,
            PwFallback::Reorder,
            lz_pw_config(),
            false,
        );
        if let PwLocal::Unverified(ref mut out) = stage_ro.local {
            let mid = out.len() / 2;
            out[mid] ^= 0xFF;
            assert!(!pred_wrt::decodes_to(out, &stage_ro.pre));
            assert_eq!(stage_ro.finish_local(), (REPR_NONE, wiki));
        } else {
            panic!("expected unverified RO_PRED_WRT");
        }
    }

    #[test]
    fn pw_stage_shared_candidate_rejects_corrupted_ps_and_falls_back_to_verified_local() {
        let prose_a = crate::wrt::test_data::english(200_000);
        // Find the two most frequent space-delimited 6-byte lowercase words so both are
        // guaranteed to be in `dict`, then swap one occurrence in `prose_b`.
        let mut counts: FastMap<[u8; 6], usize> = FastMap::default();
        for w in prose_a.windows(8) {
            if w[0] == b' ' && w[7] == b' ' && w[1..7].iter().all(u8::is_ascii_lowercase) {
                let mut key = [0u8; 6];
                key.copy_from_slice(&w[1..7]);
                *counts.entry(key).or_default() += 1;
            }
        }
        let mut top: Vec<([u8; 6], usize)> = counts.into_iter().collect();
        top.sort_by(|a, b| b.1.cmp(&a.1));
        let (w1, w2) = (top[0].0, top[1].0);
        let mut prose_b = prose_a.clone();
        let pos = prose_b
            .windows(8)
            .position(|w| w[0] == b' ' && w[7] == b' ' && w[1..7] == w1)
            .expect("top word occurrence");
        prose_b[pos + 1..pos + 7].copy_from_slice(&w2);

        let cfg = lz_pw_config();
        let dict = pred_wrt::SharedPwDict::build(&prose_a, &cfg).expect("shared dict");
        let stage = PwStage::new(
            prose_a.clone(),
            REPR_PRED_WRT,
            PwFallback::Keep(REPR_NONE),
            cfg.clone(),
            false,
        );
        let local_len = stage.local_len().expect("local PW");

        let mut clean_shared = Vec::new();
        assert!(pred_wrt::encode_with_shared_dict(&prose_a, &mut clean_shared, &dict));
        assert!(clean_shared.len() < local_len);

        // Inject a valid-shaped tape from an equal-length, slightly altered text so
        // `encode_with_shared_dict_tape` yields a shorter PS stream that fails verification.
        let (ok_b, tape_b) =
            pred_wrt::encode_keeping_tape(&prose_b, &mut Vec::new(), &cfg, PW_KEEP_TAPE_BYTES);
        assert!(ok_b && tape_b.is_some());
        stage.tape.set(tape_b);

        assert!(stage.shared_candidate(&dict).is_none());
        let (id, local) = stage.finish_local();
        assert_eq!(id, REPR_PRED_WRT);
        assert_eq!(local.len(), local_len);
        assert_eq!(auto_repr_decode(id, &local).unwrap(), prose_a);
    }

    #[test]
    fn pw_stage_shared_candidate_skips_when_not_shorter_than_local() {
        let prose = crate::wrt::test_data::english(200_000);
        let cfg = lz_pw_config();

        // Build a shared dictionary dominated by synthetic words so `prose` still saves >5%
        // against the shared dictionary, yet stays larger than its local PW stream.
        let mut dict_text = Vec::with_capacity(400_000);
        for i in 0..30_000u32 {
            let w = format!("qqzz{:04} ", i % 260);
            dict_text.extend_from_slice(w.as_bytes());
        }
        dict_text.extend_from_slice(&prose[..80_000]);
        let dict = pred_wrt::SharedPwDict::build(&dict_text, &cfg).expect("shared dict");

        let stage = PwStage::new(
            prose.clone(),
            REPR_PRED_WRT,
            PwFallback::Keep(REPR_NONE),
            cfg,
            true,
        );
        let local_len = stage.local_len().expect("local PW");

        let mut shared_out = Vec::new();
        assert!(
            pred_wrt::encode_with_shared_dict(&prose, &mut shared_out, &dict),
            "shared encode must clear 5% gate to exercise the length check"
        );
        assert!(
            shared_out.len() >= local_len,
            "shared={} local={}",
            shared_out.len(),
            local_len
        );

        assert!(stage.shared_candidate(&dict).is_none());
        let (id, local) = stage.finish_local();
        assert_eq!(id, REPR_PRED_WRT);
        assert_eq!(local.len(), local_len);
        assert_eq!(auto_repr_decode(id, &local).unwrap(), prose);
    }

    #[test]
    fn test_tar_repr_codec_gating_and_opaque_span() {
        fn build_ustar(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
            let mut archive = Vec::new();
            for (name, body) in files {
                let mut hdr = [0u8; 512];
                let nb = name.as_bytes();
                hdr[..nb.len()].copy_from_slice(nb);
                hdr[100..108].copy_from_slice(b"0000644\0");
                hdr[108..116].copy_from_slice(b"0000000\0");
                hdr[116..124].copy_from_slice(b"0000000\0");
                hdr[124..136].copy_from_slice(format!("{:011o}\0", body.len()).as_bytes());
                hdr[136..148].copy_from_slice(b"00000000000\0");
                hdr[148..156].fill(b' ');
                hdr[156] = b'0';
                hdr[257..263].copy_from_slice(b"ustar\0");
                hdr[263..265].copy_from_slice(b"00");
                let cksum: u64 = hdr.iter().map(|&b| u64::from(b)).sum();
                hdr[148..156].copy_from_slice(format!("{cksum:06o}\0 ").as_bytes());
                archive.extend_from_slice(&hdr);
                archive.extend_from_slice(body);
                let pad = (512 - (body.len() & 511)) & 511;
                archive.resize(archive.len() + pad, 0);
            }
            archive.resize(archive.len() + 1024, 0);
            archive
        }

        fn prose(size: usize, tag: usize) -> Vec<u8> {
            format!("File {tag:03}: sample source prose for balanced tar gating test.\n")
                .into_bytes()
                .into_iter()
                .cycle()
                .take(size)
                .collect()
        }

        fn rand_png(size: usize, mut seed: u64) -> Vec<u8> {
            let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
            out.extend((0..size.saturating_sub(8)).map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 24) as u8
            }));
            out
        }

        // 1. Normal text TAR: skipped on Balanced (CODEC_BWT), kept on Turbo/High/CM.
        // High (CODEC_FCM) uses text_mode=3 which requires >= 2 MiB text, so check >= 2 MiB too.
        let mut normal_files: Vec<(String, Vec<u8>)> = (0..18)
            .map(|i| (format!("src/mod_{i:02}.rs"), prose(131_072, i)))
            .collect();
        normal_files.push(("doc/readme.md".into(), prose(131_072, 99)));
        let normal_ref: Vec<(&str, Vec<u8>)> =
            normal_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let normal_tar = build_ustar(&normal_ref);

        for level in [5, 6, 7, 8, 9] {
            let (id_opt, _) = auto_repr_encode(CODEC_BWT, level, &normal_tar);
            let (id_own, _) = auto_repr_encode_owned(normal_tar.clone(), CODEC_BWT, level, 1);
            assert_eq!(id_opt, REPR_NONE, "normal TAR must skip tar_repr on BWT L{level}");
            assert_eq!(id_own, REPR_NONE, "normal TAR owned must skip tar_repr on BWT L{level}");
        }
        for (codec, level) in [(CODEC_LZ, 6), (CODEC_FCM, 6), (CODEC_CM, 9)] {
            let (id_opt, enc_opt) = auto_repr_encode(codec, level, &normal_tar);
            let (id_own, enc_own) = auto_repr_encode_owned(normal_tar.clone(), codec, level, 1);
            assert_eq!(id_opt, REPR_TAR, "codec {codec} L{level} must keep REPR_TAR");
            assert_eq!(id_own, REPR_TAR, "codec {codec} L{level} owned must keep REPR_TAR");
            assert_eq!(enc_opt, enc_own);
            assert_eq!(auto_repr_decode(id_opt, &enc_opt).unwrap(), normal_tar);
        }

        // 2. Mixed TAR with >= 25% strictly opaque group-3 payloads: kept on Balanced and exposed
        // through `coded_span(REPR_TAR, ...)`.
        let mut opaque_files: Vec<(String, Vec<u8>)> = (0..12)
            .map(|i| (format!("doc/note_{i:02}.txt"), prose(4096, i)))
            .collect();
        for i in 0..4 {
            opaque_files.push((format!("img/p_{i:02}.png"), rand_png(24_576, 500 + i as u64)));
        }
        let opaque_ref: Vec<(&str, Vec<u8>)> =
            opaque_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let opaque_tar = build_ustar(&opaque_ref);
        let (id_bwt, enc_bwt) = auto_repr_encode(CODEC_BWT, 5, &opaque_tar);
        let (id_bwt_own, enc_bwt_own) = auto_repr_encode_owned(opaque_tar.clone(), CODEC_BWT, 5, 1);
        assert_eq!(id_bwt, REPR_TAR);
        assert_eq!(id_bwt_own, REPR_TAR);
        assert_eq!(enc_bwt, enc_bwt_own);
        let span = coded_span(REPR_TAR, &enc_bwt).expect("coded_span must expose opaque g3");
        assert_eq!(span.len(), 4 * 24_576);
        assert_eq!(auto_repr_decode(id_bwt, &enc_bwt).unwrap(), opaque_tar);

        // 3. Adversarial duplicated-ZIP TAR: must skip tar_repr on Balanced (never bypass).
        let mut dup_zip = b"PK\x03\x04\x14\x00\x00\x00\x08\x00".to_vec();
        dup_zip.extend_from_slice(&noise(20_000));
        let mut dup_files: Vec<(String, Vec<u8>)> = (0..12)
            .map(|i| (format!("doc/note_{i:02}.txt"), prose(4096, i)))
            .collect();
        for i in 0..4 {
            dup_files.push((format!("zips/dup_{i:02}.zip"), dup_zip.clone()));
        }
        let dup_ref: Vec<(&str, Vec<u8>)> =
            dup_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let dup_tar = build_ustar(&dup_ref);
        assert_eq!(auto_repr_encode(CODEC_BWT, 5, &dup_tar).0, REPR_NONE);
        assert_eq!(auto_repr_encode_owned(dup_tar, CODEC_BWT, 5, 1).0, REPR_NONE);

        // 4. Adversarial compressible-PDF TAR: must skip tar_repr on Balanced (never bypass).
        let mut pdf = b"%PDF-1.7\n".to_vec();
        for k in 1..=20 {
            let body = format!("BT /F1 12 Tf (Compressible PDF line {k}) Tj ET\n").repeat(16);
            pdf.extend_from_slice(
                format!("{k} 0 obj\n<< /Length {} >>\nstream\n{body}endstream\nendobj\n", body.len())
                    .as_bytes(),
            );
        }
        pdf.extend_from_slice(b"trailer\n<< /Size 21 >>\n%%EOF\n");
        let mut pdf_files: Vec<(String, Vec<u8>)> = (0..12)
            .map(|i| (format!("doc/note_{i:02}.txt"), prose(4096, i)))
            .collect();
        for i in 0..4 {
            pdf_files.push((format!("pdf/doc_{i:02}.pdf"), pdf.clone()));
        }
        let pdf_ref: Vec<(&str, Vec<u8>)> =
            pdf_files.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let pdf_tar = build_ustar(&pdf_ref);
        assert_eq!(auto_repr_encode(CODEC_BWT, 5, &pdf_tar).0, REPR_NONE);
        assert_eq!(auto_repr_encode_owned(pdf_tar, CODEC_BWT, 5, 1).0, REPR_NONE);
    }

    #[test]
    #[ignore]
    fn bench_rss_enwik8_borrowed() {
        let data = std::fs::read(corpus_path("enwik8")).expect("read enwik8");
        let (id, enc) = auto_repr_encode(CODEC_FCM, 8, &data);
        assert_eq!(id, REPR_WIKI_META);
        std::hint::black_box((&data, &enc));
    }

    #[test]
    #[ignore]
    fn bench_rss_enwik8_owned() {
        let data = std::fs::read(corpus_path("enwik8")).expect("read enwik8");
        let (id, enc) = auto_repr_encode_owned(data, CODEC_FCM, 8, 8);
        assert_eq!(id, REPR_WIKI_META);
        std::hint::black_box(&enc);
    }
}
