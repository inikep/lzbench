//! PDF stream partitioning (`REPR_PDF`).
//!
//! A PDF interleaves compressible syntax (object dictionaries, xref tables, trailers) with
//! stream payloads of very different nature: plain content streams (text operators), raw
//! pixel or font data, already-packed `/FlateDecode` / `/LZWDecode` data, and image codec
//! payloads (`/DCTDecode`, `/JPXDecode`, `/JBIG2Decode`, `/CCITTFaxDecode`). Coded as one
//! buffer, the packed payloads break the statistics of the syntax around them, and a file
//! made mostly of them is stored raw by the high-entropy bypass even though its syntax would
//! compress.
//!
//! This transform cuts every stream payload out of the file and groups the payloads in lanes
//! after the syntax, so the codec sees the compressible bytes first and contiguous, and the
//! opaque bytes last. Nothing is decoded or recompressed: the transform is a lossless byte
//! permutation, linear in the input, with no zlib dependency.
//!
//! Stream extents come from a direct `/Length` integer when the bytes after it are
//! `[EOL]endstream`, otherwise from the next `endstream` keyword. Any extent is correct for
//! the round trip (the decoder only replays the cut); parsing only decides how good the
//! grouping is. A segment that starts or ends inside a PDF (a later segment of a large file)
//! is handled the same way: an unterminated stream stays in the syntax lane.
//!
//! Layout (varints are LEB128, at most 10 bytes):
//!
//! ```text
//! [VERSION u8][n varint]
//! [gap_i varint] * n   syntax bytes between the end of stream i-1 and the start of stream i
//! [len_i varint] * n   payload length of stream i (>= 1)
//! [lane_i u8]    * n   0 text, 1 raw binary, 2 packed, 3 image codec
//! [syntax][lane 0][lane 1][lane 2][lane 3]
//! ```

use super::find_byte;

/// Format version byte.
pub const VERSION: u8 = 1;

/// Unfiltered (or ASCII-armoured) payloads that read as text: content streams, CMaps, XMP.
pub const LANE_TEXT: u8 = 0;
/// Unfiltered binary payloads: raw image samples, unfiltered font programs.
pub const LANE_RAW_BINARY: u8 = 1;
/// General-purpose packed payloads: `/FlateDecode`, `/LZWDecode`, `/RunLengthDecode`, crypt.
pub const LANE_PACKED: u8 = 2;
/// Image codec payloads: `/DCTDecode`, `/JPXDecode`, `/JBIG2Decode`, `/CCITTFaxDecode`.
pub const LANE_IMAGE: u8 = 3;
const LANES: usize = 4;

/// A `%PDF-` header must start within this many bytes for the input to count as a PDF file.
const HEADER_SEARCH: usize = 1024;
/// Bytes searched back from a stream keyword for the `obj` keyword that opens its dictionary.
const DICT_SEARCH: usize = 64 << 10;
/// Dictionary bytes kept when no `obj` keyword is found.
const DICT_FALLBACK: usize = 4096;
/// Payload bytes sampled to tell text from binary in unfiltered streams.
const SNIFF: usize = 4096;
/// A fragment (no `%PDF-` header) needs this many streams to be treated as PDF data.
const MIN_FRAGMENT_STREAMS: usize = 2;
/// Default gate of [`encode`]: packed and image payloads must make at least this share of the
/// input, in 1/1024 units. Uncompressed PDFs keep the text path (word transforms, wiki
/// detection) that serves them better than a lane split.
pub const DEFAULT_MIN_OPAQUE_PER_1024: usize = 64;

/// One stream payload: `p[start..start + len]`, in lane `lane`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub len: usize,
    pub lane: u8,
}

/// Byte totals of a partition.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Partition {
    /// `%PDF-` header near the start.
    pub has_header: bool,
    pub streams: usize,
    /// Bytes outside every payload.
    pub syntax: usize,
    pub lane_bytes: [usize; LANES],
}

impl Partition {
    /// Syntax plus text and raw binary payloads: the bytes a codec can still shrink.
    pub fn compressible(&self) -> usize {
        self.syntax + self.lane_bytes[LANE_TEXT as usize] + self.lane_bytes[LANE_RAW_BINARY as usize]
    }

    /// Packed and image payloads.
    pub fn opaque(&self) -> usize {
        self.lane_bytes[LANE_PACKED as usize] + self.lane_bytes[LANE_IMAGE as usize]
    }

    /// True when the input is a PDF file or holds enough PDF streams to be a piece of one.
    pub fn is_pdf(&self) -> bool {
        (self.has_header && self.streams > 0) || self.streams >= MIN_FRAGMENT_STREAMS
    }
}

#[inline]
fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t' | b'\x0c' | b'\0')
}

#[inline]
fn is_delim(b: u8) -> bool {
    is_ws(b) || matches!(b, b'/' | b'[' | b']' | b'<' | b'>' | b'(' | b')' | b'{' | b'}' | b'%')
}

/// First occurrence of `needle` (non-empty) in `hay`.
fn find_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = needle[0];
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        let k = find_byte(&hay[i..hay.len() - needle.len() + 1], first)?;
        let at = i + k;
        if &hay[at..at + needle.len()] == needle {
            return Some(at);
        }
        i = at + 1;
    }
    None
}

/// Last occurrence of `needle` (non-empty) in `hay`.
fn rfind_sub(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).rposition(|w| w == needle)
}

/// True when `%PDF-` starts within the first [`HEADER_SEARCH`] bytes.
pub fn has_pdf_header(p: &[u8]) -> bool {
    find_sub(&p[..p.len().min(HEADER_SEARCH)], b"%PDF-").is_some()
}

/// Direct integer value of the first `/Length` key in `dict` (not `/Length1`..`/Length3`),
/// or `None` for an indirect reference or no key.
fn parse_length(dict: &[u8]) -> Option<usize> {
    let mut from = 0;
    while let Some(k) = find_sub(&dict[from..], b"/Length") {
        let mut i = from + k + 7;
        from = i;
        if i < dict.len() && !is_delim(dict[i]) {
            continue; // /Length1, /LengthX
        }
        while i < dict.len() && is_ws(dict[i]) {
            i += 1;
        }
        let d0 = i;
        let mut v: usize = 0;
        while i < dict.len() && dict[i].is_ascii_digit() && i - d0 < 15 {
            v = v.saturating_mul(10).saturating_add(usize::from(dict[i] - b'0'));
            i += 1;
        }
        if i == d0 || (i < dict.len() && !is_delim(dict[i])) {
            return None;
        }
        // `N G R` is an indirect reference: the length lives in another object.
        let mut j = i;
        while j < dict.len() && is_ws(dict[j]) {
            j += 1;
        }
        let g0 = j;
        while j < dict.len() && dict[j].is_ascii_digit() {
            j += 1;
        }
        if j > g0 {
            while j < dict.len() && is_ws(dict[j]) {
                j += 1;
            }
            if dict.get(j) == Some(&b'R') {
                return None;
            }
        }
        return Some(v);
    }
    None
}

/// True when `p[e..]` is `[CRLF | LF | CR]endstream`.
fn endstream_at(p: &[u8], e: usize) -> bool {
    let rest = &p[e.min(p.len())..];
    let rest = if rest.starts_with(b"\r\n") {
        &rest[2..]
    } else if rest.starts_with(b"\n") || rest.starts_with(b"\r") {
        &rest[1..]
    } else {
        rest
    };
    rest.starts_with(b"endstream")
}

fn has_any(dict: &[u8], names: &[&[u8]]) -> bool {
    names.iter().any(|n| find_sub(dict, n).is_some())
}

/// Lane of a payload from its dictionary (and a sample of its bytes when unfiltered).
fn classify(dict: &[u8], payload: &[u8]) -> u8 {
    if let Some(f) = find_sub(dict, b"/Filter") {
        if has_any(dict, &[b"/DCT", b"/JPXDecode", b"/JBIG2Decode", b"/CCITTFaxDecode"]) {
            return LANE_IMAGE;
        }
        let mut i = f + 7;
        while i < dict.len() && (is_ws(dict[i]) || dict[i] == b'[') {
            i += 1;
        }
        let first = &dict[i..];
        if first.starts_with(b"/ASCIIHexDecode") || first.starts_with(b"/ASCII85Decode") || first.starts_with(b"/AHx") || first.starts_with(b"/A85") {
            return LANE_TEXT;
        }
        return LANE_PACKED;
    }
    let sample = &payload[..payload.len().min(SNIFF)];
    let control = sample
        .iter()
        .filter(|&&b| (b < 0x20 && !is_ws(b)) || b == 0 || b >= 0x80)
        .count();
    // Text streams (Latin-1 strings included) stay well under a quarter of such bytes.
    if find_sub(dict, b"/Image").is_some() || control * 4 > sample.len() {
        LANE_RAW_BINARY
    } else {
        LANE_TEXT
    }
}

/// Finds every stream payload of `p`, in order, non-overlapping, each at least one byte.
pub fn find_streams(p: &[u8]) -> Vec<Span> {
    let mut spans = Vec::new();
    let mut floor = 0usize; // end of the previous payload
    let mut i = 0usize;
    while let Some(k) = find_stream(&p[i..]) {
        let at = i + k;
        i = at + 6;
        if at >= 3 && &p[at - 3..at] == b"end" {
            continue;
        }
        let s = match (p.get(at + 6), p.get(at + 7)) {
            (Some(b'\n'), _) => at + 7,
            (Some(b'\r'), Some(b'\n')) => at + 8,
            _ => continue,
        };
        // The keyword must close a dictionary: `>>` then optional white space.
        let mut j = at;
        while j > floor && is_ws(p[j - 1]) {
            j -= 1;
        }
        if j < floor + 2 || &p[j - 2..j] != b">>" {
            continue;
        }
        let lo = floor.max(j.saturating_sub(DICT_SEARCH));
        let dict_start = match rfind_sub(&p[lo..j], b"obj") {
            Some(o) => lo + o,
            None => floor.max(j.saturating_sub(DICT_FALLBACK)),
        };
        let dict = &p[dict_start..j];
        let by_length = parse_length(dict)
            .and_then(|l| s.checked_add(l))
            .filter(|&e| e <= p.len() && endstream_at(p, e));
        let end = match by_length {
            Some(e) => e,
            None => {
                let Some(k) = find_endstream(&p[s..]) else {
                    break; // unterminated (segment cut): the rest stays syntax
                };
                let mut e = s + k;
                if e > s && p[e - 1] == b'\n' {
                    e -= 1;
                    if e > s && p[e - 1] == b'\r' {
                        e -= 1;
                    }
                } else if e > s && p[e - 1] == b'\r' {
                    e -= 1;
                }
                e
            }
        };
        if end > s {
            spans.push(Span { start: s, len: end - s, lane: classify(dict, &p[s..end]) });
        }
        i = end;
        floor = end;
    }
    spans
}

/// Byte totals of `spans` over an input of `n` bytes.
fn totals(p: &[u8], spans: &[Span]) -> Partition {
    let mut part = Partition { has_header: has_pdf_header(p), streams: spans.len(), syntax: p.len(), lane_bytes: [0; LANES] };
    for s in spans {
        part.syntax -= s.len;
        part.lane_bytes[usize::from(s.lane)] += s.len;
    }
    part
}

/// Partition statistics of `p` (one linear pass, no allocation beyond the span list).
pub fn partition(p: &[u8]) -> Partition {
    totals(p, &find_streams(p))
}

fn put_varint(out: &mut Vec<u8>, mut v: usize) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(p: &[u8], pos: &mut usize) -> Option<usize> {
    let mut v: u64 = 0;
    for shift in (0..70).step_by(7) {
        let b = *p.get(*pos)?;
        *pos += 1;
        if shift == 63 && b > 1 {
            return None;
        }
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return usize::try_from(v).ok();
        }
    }
    None
}

/// [`encode_with`] with [`DEFAULT_MIN_OPAQUE_PER_1024`].
pub fn encode(p: &[u8], out: &mut Vec<u8>) -> bool {
    encode_with(p, out, DEFAULT_MIN_OPAQUE_PER_1024)
}

/// Partitions `p` into `out` when it is PDF data whose packed and image payloads make at
/// least `min_opaque_per_1024` / 1024 of it. Returns `false` (and leaves `out` empty) otherwise.
pub fn encode_with(p: &[u8], out: &mut Vec<u8>, min_opaque_per_1024: usize) -> bool {
    out.clear();
    let spans = find_streams(p);
    let part = totals(p, &spans);
    if !part.is_pdf() || part.opaque().saturating_mul(1024) < min_opaque_per_1024.saturating_mul(p.len()) {
        return false;
    }
    out.reserve(p.len() + 1 + 10 + spans.len() * 7);
    out.push(VERSION);
    put_varint(out, spans.len());
    let mut prev = 0usize;
    for s in &spans {
        put_varint(out, s.start - prev);
        prev = s.start + s.len;
    }
    for s in &spans {
        put_varint(out, s.len);
    }
    out.extend(spans.iter().map(|s| s.lane));
    let mut prev = 0usize;
    for s in &spans {
        out.extend_from_slice(&p[prev..s.start]);
        prev = s.start + s.len;
    }
    out.extend_from_slice(&p[prev..]);
    for lane in 0..LANES as u8 {
        for s in spans.iter().filter(|s| s.lane == lane) {
            out.extend_from_slice(&p[s.start..s.start + s.len]);
        }
    }
    true
}

/// The checked table of an encoded partition: where each part starts, with every bound
/// verified. Parsing allocates nothing; the varints are read again by [`replay`].
struct Table<'a> {
    /// Offset of the `n` gap varints.
    gaps_at: usize,
    /// Offset of the `n` length varints.
    lens_at: usize,
    lanes: &'a [u8],
    /// Offset of the syntax bytes; the lanes follow them in lane order up to the end.
    syntax_at: usize,
    syntax_len: usize,
    lane_bytes: [usize; LANES],
}

fn parse_table(p: &[u8]) -> Option<Table<'_>> {
    let (&ver, _) = p.split_first()?;
    if ver != VERSION {
        return None;
    }
    let mut pos = 1usize;
    let n = get_varint(p, &mut pos)?;
    // Each stream costs at least 3 table bytes and 1 payload byte.
    if n > p.len() / 4 {
        return None;
    }
    let gaps_at = pos;
    for _ in 0..n {
        get_varint(p, &mut pos)?;
    }
    let lens_at = pos;
    for _ in 0..n {
        get_varint(p, &mut pos).filter(|&l| l > 0)?;
    }
    let lanes = p.get(pos..pos.checked_add(n)?)?;
    let syntax_at = pos + n;
    let body = p.len() - syntax_at;
    let mut lane_bytes = [0usize; LANES];
    let mut payload = 0usize;
    let mut lp = lens_at;
    for &lane in lanes {
        let l = get_varint(p, &mut lp)?;
        if usize::from(lane) >= LANES {
            return None;
        }
        payload = payload.checked_add(l).filter(|&t| t <= body)?;
        lane_bytes[usize::from(lane)] += l; // <= payload <= body
    }
    let syntax_len = body - payload;
    let mut gp = gaps_at;
    let mut gap_sum = 0usize;
    for _ in 0..n {
        let g = get_varint(p, &mut gp)?;
        gap_sum = gap_sum.checked_add(g).filter(|&t| t <= syntax_len)?;
    }
    Some(Table { gaps_at, lens_at, lanes, syntax_at, syntax_len, lane_bytes })
}

/// Replays a partition, handing the original bytes to `sink` in order. Returns `false` on any
/// malformed input (and stops early when `sink` returns `false`).
fn replay(p: &[u8], mut sink: impl FnMut(&[u8]) -> bool) -> bool {
    let Some(t) = parse_table(p) else { return false };
    let syntax = &p[t.syntax_at..t.syntax_at + t.syntax_len];
    let mut lane_pos = [0usize; LANES];
    let mut at = t.syntax_at + t.syntax_len;
    for (lp, &lb) in lane_pos.iter_mut().zip(&t.lane_bytes) {
        *lp = at;
        at += lb;
    }
    let (mut gp, mut lp_var) = (t.gaps_at, t.lens_at);
    let mut sp = 0usize;
    for &lane in t.lanes {
        // `parse_table` read the same varints successfully and checked their sums.
        let (Some(g), Some(l)) = (get_varint(p, &mut gp), get_varint(p, &mut lp_var)) else { return false };
        let lp = &mut lane_pos[usize::from(lane)];
        if !sink(&syntax[sp..sp + g]) || !sink(&p[*lp..*lp + l]) {
            return false;
        }
        sp += g;
        *lp += l;
    }
    sink(&syntax[sp..])
}

/// Smallest packed-plus-image tail that [`opaque_tail_offset`] reports. A smaller tail is not
/// worth a split-block header in the codec.
pub const MIN_OPAQUE_TAIL: usize = 4 << 10;
/// A lane is opaque only when its order-0 entropy is at least this many thousandths of a bit
/// per byte (the scanner's raw-store threshold). Some image payloads (experiment
/// `pdf-opaque-tail-cc-fast`: a synthetic JPEG lane at 7.64 bits) still shrink by 45 % under CM.
const OPAQUE_MIN_MILLIBITS: f64 = 7900.0;
/// Content-defined chunks: a chunk ends where the gear hash has its top `ANCHOR_BITS` clear
/// (one position in 64 on average, whatever the alignment), and is `CHUNK_MIN..=CHUNK_MAX`
/// bytes long, so a run of one byte value makes a few long chunks, not one per position.
const ANCHOR_BITS: u32 = 6;
const CHUNK_MIN: usize = 32;
const CHUNK_MAX: usize = 1024;
/// A lane is opaque only when chunks equal to an earlier chunk make less than 1/`DUP_SHARE`
/// of it. Duplicated streams (one real PDF: 2.6 % of its packed lane gained by LZ) are long
/// matches a codec does find; single-use Flate and JPEG data stays near 0.
const DUP_SHARE: usize = 256;

/// FastCDC / Gear chunking (Xia et al., USENIX ATC 2016) with SplitMix64 table
/// (Steele, Lea & Flood 2014 / Sebastiano Vigna, CC0) for [`lane_is_opaque`].
const GEAR: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s: u64 = 0;
    let mut i = 0;
    while i < 256 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t[i] = z ^ (z >> 31);
        i += 1;
    }
    t
};

/// True when `lane` looks incompressible to a context-mixing codec: high order-0 entropy and
/// almost no repeated content. Two linear passes; the chunk set holds about 1/96 of the lane's
/// length in entries.
pub(crate) fn lane_is_opaque(lane: &[u8]) -> bool {
    if lane.is_empty() {
        return true;
    }
    let mut hist = [0u64; 256];
    for &b in lane {
        hist[usize::from(b)] += 1;
    }
    let n = lane.len() as f64;
    let bits: f64 = hist.iter().filter(|&&c| c > 0).map(|&c| {
        let p = c as f64 / n;
        -p * p.log2()
    }).sum();
    if bits * 1000.0 < OPAQUE_MIN_MILLIBITS {
        return false;
    }
    let mut seen: std::collections::HashSet<u64, std::hash::BuildHasherDefault<super::FxHasher>> =
        std::collections::HashSet::default();
    let (mut h, mut start, mut dup_bytes) = (0u64, 0usize, 0usize);
    for (i, &b) in lane.iter().enumerate() {
        h = (h << 1).wrapping_add(GEAR[usize::from(b)]);
        let len = i + 1 - start;
        if (len >= CHUNK_MIN && h >> (64 - ANCHOR_BITS) == 0) || len == CHUNK_MAX {
            let mut fx = super::FxHasher::default();
            std::hash::Hasher::write(&mut fx, &lane[start..=i]);
            if !seen.insert(std::hash::Hasher::finish(&fx) ^ len as u64) {
                dup_bytes += len;
            }
            start = i + 1;
        }
    }
    dup_bytes.saturating_mul(DUP_SHARE) < lane.len()
}

/// Offset in an encoded partition (the output of [`encode`]) from which the rest of it holds
/// only opaque payloads, which context-mixing codecs cannot shrink: the start of the packed
/// lane when both the packed and the image lanes look incompressible, or the start of the
/// image lane when only that one does ([`lane_is_opaque`]: high order-0 entropy and almost no
/// repeated content). Returns `None` when `encoded` is not a valid partition, when neither
/// tail qualifies, or when the tail is shorter than [`MIN_OPAQUE_TAIL`].
pub fn opaque_tail_offset(encoded: &[u8]) -> Option<usize> {
    let t = parse_table(encoded)?;
    let image = t.lane_bytes[usize::from(LANE_IMAGE)];
    let packed = t.lane_bytes[usize::from(LANE_PACKED)];
    // The syntax and the four lanes fill the input from `syntax_at` to its end.
    let image_at = encoded.len().checked_sub(image).filter(|&s| s >= t.syntax_at)?;
    let packed_at = image_at.checked_sub(packed).filter(|&s| s >= t.syntax_at)?;
    if image > 0 && !lane_is_opaque(&encoded[image_at..]) {
        return None;
    }
    let split = if lane_is_opaque(&encoded[packed_at..image_at]) { packed_at } else { image_at };
    (encoded.len() - split >= MIN_OPAQUE_TAIL).then_some(split)
}

/// Decodes `p` into `out` (cleared first). Returns `false` on malformed input.
pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    out.clear();
    out.reserve(p.len().min(max_out));
    replay(p, |chunk| {
        let fits = chunk.len() <= max_out - out.len();
        if fits {
            out.extend_from_slice(chunk);
        }
        fits
    })
}

/// True when `p` decodes to exactly `want`, without building the decoded buffer.
pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let mut at = 0usize;
    replay(p, |chunk| {
        let ok = want.get(at..at + chunk.len()) == Some(chunk);
        at += chunk.len();
        ok
    }) && at == want.len()
}

// The stream keyword scan is encoder-only and sits below the decoder: decode-only binaries keep
// the line numbers of their panic locations and do not compile the vector code.

/// The keyword that opens a payload; `endstream` ends with it.
#[cfg(feature = "encode")]
const KEYWORD: &[u8; 6] = b"stream";

/// First occurrence of `stream` in `hay`. An `s` at `i` with an `m` at `i + 5` prefilters the
/// positions (32 at once with AVX2, else 8 in a `u64`) and only a hit compares the keyword. A
/// scan for the first byte alone stops at every `s`, which text is full of.
#[cfg(feature = "encode")]
#[inline]
fn find_stream(hay: &[u8]) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: only compiled when AVX2 is statically enabled for the whole crate, so the
    // executing CPU supports it.
    let from = match unsafe { find_stream_avx2(hay) } {
        std::ops::ControlFlow::Break(at) => return Some(at),
        std::ops::ControlFlow::Continue(next) => next,
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    let from = 0;
    find_stream_swar(hay, from)
}

/// The full 32-position blocks of [`find_stream`]: `Break` at the first keyword, else
/// `Continue` with the first position not scanned.
#[cfg(feature = "encode")]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[inline]
fn find_stream_avx2(hay: &[u8]) -> std::ops::ControlFlow<usize, usize> {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };
    use std::ops::ControlFlow;
    let s = _mm256_set1_epi8(b's' as i8);
    let m = _mm256_set1_epi8(b'm' as i8);
    let mut i = 0usize;
    // 32 positions and the 5 bytes the last of them looks ahead.
    while let Some(block) = hay.get(i..i + 37) {
        // SAFETY: `block` is 37 bytes, so both unaligned 32-byte loads, at 0 and at 5, are in
        // bounds.
        let (first, sixth) = unsafe {
            (_mm256_loadu_si256(block.as_ptr().cast()), _mm256_loadu_si256(block.as_ptr().add(5).cast()))
        };
        let eq = _mm256_and_si256(_mm256_cmpeq_epi8(first, s), _mm256_cmpeq_epi8(sixth, m));
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize;
            if block[k..k + 6] == *KEYWORD {
                return ControlFlow::Break(i + k);
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    ControlFlow::Continue(i)
}

/// [`find_stream`] from position `from` without vector instructions, also the tail of the AVX2
/// scan.
#[cfg(feature = "encode")]
#[inline]
fn find_stream_swar(hay: &[u8], from: usize) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let mut i = from;
    while let Some(block) = hay.get(i..).and_then(<[u8]>::first_chunk::<13>) {
        // Written out so that each word compiles to one load.
        let word = |at: usize| {
            u64::from_le_bytes([
                block[at],
                block[at + 1],
                block[at + 2],
                block[at + 3],
                block[at + 4],
                block[at + 5],
                block[at + 6],
                block[at + 7],
            ])
        };
        // A zero byte of `x` is a position where both bytes match. The zero-byte test may also
        // flag bytes above a zero one; the keyword compare drops them.
        let x = (word(0) ^ (LO * u64::from(b's'))) | (word(5) ^ (LO * u64::from(b'm')));
        let mut mask = x.wrapping_sub(LO) & !x & HI;
        while mask != 0 {
            let k = mask.trailing_zeros() as usize >> 3;
            if block[k..k + 6] == *KEYWORD {
                return Some(i + k);
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    let k = hay.get(i..)?.windows(KEYWORD.len()).position(|w| w == KEYWORD)?;
    Some(i + k)
}

/// First occurrence of `endstream` in `hay`: the first [`find_stream`] hit that follows `end`.
#[cfg(feature = "encode")]
fn find_endstream(hay: &[u8]) -> Option<usize> {
    let mut from = 3;
    while from < hay.len() {
        let at = from + find_stream(&hay[from..])?;
        if &hay[at - 3..at] == b"end" {
            return Some(at - 3);
        }
        from = at + KEYWORD.len();
    }
    None
}

// Decode-only builds drop the unused encoder; the plain scan keeps their code as it was.
#[cfg(not(feature = "encode"))]
fn find_stream(hay: &[u8]) -> Option<usize> {
    find_sub(hay, b"stream")
}

#[cfg(not(feature = "encode"))]
fn find_endstream(hay: &[u8]) -> Option<usize> {
    find_sub(hay, b"endstream")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_bytes(len: usize, mut seed: u32) -> Vec<u8> {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect()
    }

    /// A small PDF with a text content stream, a flate-labelled stream whose `/Length` is an
    /// indirect reference, a JPEG-labelled stream with `endstream` inside its payload, and a
    /// raw image.
    fn sample_pdf() -> Vec<u8> {
        let mut p = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n".to_vec();
        let text = b"BT /F1 12 Tf 72 712 Td (Hello, partitioned world) Tj ET\n".repeat(40);
        p.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", text.len()).as_bytes());
        p.extend_from_slice(&text);
        p.extend_from_slice(b"\nendstream\nendobj\n");
        let packed = lcg_bytes(3000, 7);
        p.extend_from_slice(b"5 0 obj\n<< /Length 6 0 R /Filter /FlateDecode >>\nstream\r\n");
        p.extend_from_slice(&packed);
        p.extend_from_slice(b"\r\nendstream\nendobj\n6 0 obj\n3000\nendobj\n");
        let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0];
        jpeg.extend_from_slice(&lcg_bytes(2000, 9));
        jpeg.extend_from_slice(b"endstream inside the payload");
        jpeg.extend_from_slice(&lcg_bytes(500, 11));
        p.extend_from_slice(
            format!("7 0 obj\n<< /Type /XObject /Subtype /Image /Length {} /Filter [/DCTDecode] /Length1 9 >>\nstream\n", jpeg.len())
                .as_bytes(),
        );
        p.extend_from_slice(&jpeg);
        p.extend_from_slice(b"\nendstream\nendobj\n");
        let raw: Vec<u8> = (0..1024u32).map(|i| (i * 7 % 251) as u8).collect();
        p.extend_from_slice(b"8 0 obj\n<< /Subtype /Image /Length 1024 >>\nstream\n");
        p.extend_from_slice(&raw);
        p.extend_from_slice(b"\nendstream\nendobj\nxref\n0 9\n0000000000 65535 f \ntrailer\n<< /Size 9 >>\nstartxref\n0\n%%EOF\n");
        p
    }

    #[test]
    fn finds_every_stream_with_its_lane_and_exact_extent() {
        let p = sample_pdf();
        let spans = find_streams(&p);
        let lanes: Vec<u8> = spans.iter().map(|s| s.lane).collect();
        assert_eq!(lanes, [LANE_TEXT, LANE_PACKED, LANE_IMAGE, LANE_RAW_BINARY]);
        assert_eq!(spans[1].len, 3000, "indirect /Length falls back to endstream minus CRLF");
        assert_eq!(spans[2].len, 4 + 2000 + 28 + 500, "direct /Length wins over an inner endstream");
        for s in &spans {
            assert!(endstream_at(&p, s.start + s.len));
        }
    }

    #[test]
    fn keyword_hits_that_are_not_streams_are_skipped() {
        // `s....m` near misses, `endstream` outside a stream, a keyword without `>>` or EOL, then
        // one real stream whose indirect length is closed by the first `endstream`.
        let mut p = b"%PDF-1.4\nsystem sXXXXm sstrea endstream\n<< >> streams\nstream\n1 0 obj\n<< /Length 2 0 R >>\nstream\n".to_vec();
        let s = p.len();
        p.extend_from_slice(b"stream endstrea endsXXXXm");
        let e = p.len();
        p.extend_from_slice(b"\r\nendstream\nendobj\nstrea");
        assert_eq!(find_streams(&p), [Span { start: s, len: e - s, lane: LANE_TEXT }]);
    }

    /// Checks the prefilter (dispatched and SWAR-only) and the `endstream` search against a
    /// plain window scan and `find_sub`.
    #[cfg(feature = "encode")]
    fn assert_scan_parity(h: &[u8]) {
        let want = h.windows(6).position(|w| w == b"stream");
        assert_eq!(find_sub(h, b"stream"), want, "reference {h:?}");
        assert_eq!(find_stream(h), want, "find_stream {h:?}");
        assert_eq!(find_stream_swar(h, 0), want, "find_stream_swar {h:?}");
        assert_eq!(find_endstream(h), find_sub(h, b"endstream"), "find_endstream {h:?}");
    }

    #[cfg(feature = "encode")]
    #[test]
    fn stream_scan_matches_scalar_at_every_position_length_and_alignment() {
        // Lengths past two 32-byte blocks plus the 5-byte lookahead; every keyword position,
        // the truncated ones at the end of the buffer included.
        let needles: [&[u8]; 6] =
            [b"stream", b"endstream", b"sXXXXm", b"ssssssmmmmmm", b"sstreamstream", b"s....mstream"];
        let mut buf = [0u8; 8 + 140];
        for off in 0..8 {
            for len in 0..=140 {
                for needle in needles {
                    for at in 0..=len {
                        buf.fill(b'.');
                        let h = &mut buf[off..off + len];
                        let k = needle.len().min(len - at);
                        h[at..at + k].copy_from_slice(&needle[..k]);
                        assert_scan_parity(h);
                    }
                }
            }
        }
    }

    #[cfg(feature = "encode")]
    #[test]
    fn stream_scan_matches_scalar_on_dense_false_hits() {
        for fill in [b's', b'm'] {
            for len in 0..=100 {
                assert_scan_parity(&vec![fill; len]);
            }
        }
        // A small alphabet makes `s....m` pairs, partial keywords and real hits all frequent.
        let alphabet = b"ssstrreaamm end>";
        let h: Vec<u8> = lcg_bytes(1 << 16, 17).iter().map(|&b| alphabet[usize::from(b & 15)]).collect();
        for start in 0..h.len() {
            assert_scan_parity(&h[start..h.len().min(start + 1 + start % 131)]);
        }
        // Real keywords planted rarely in bytes that are dense in `s` and `m`.
        let mut h: Vec<u8> =
            lcg_bytes(1 << 14, 23).iter().map(|&b| if b & 1 == 0 { b's' } else { b'm' }).collect();
        for at in (997..h.len() - 9).step_by(1009) {
            h[at..at + 9].copy_from_slice(b"endstream");
        }
        for start in (0..h.len()).step_by(7) {
            assert_scan_parity(&h[start..]);
        }
    }

    #[cfg(feature = "encode")]
    #[test]
    fn stream_scan_matches_scalar_on_pdf_fragments() {
        let p = sample_pdf();
        for start in 0..p.len() {
            assert_scan_parity(&p[start..p.len().min(start + 200)]);
        }
        for end in (0..=p.len()).step_by(3) {
            assert_scan_parity(&p[..end]);
        }
    }

    /// Run with `--release -- --ignored --nocapture` to print the scan speed.
    #[test]
    #[ignore = "throughput report, not a check"]
    fn scan_throughput_on_non_pdf_text() {
        // 4 MiB of words with the letter frequencies that make a first-byte scan stop often.
        let words: [&[u8]; 8] =
            [b"the ", b"is ", b"streets ", b"system ", b"of ", b"seasons ", b"a ", b"most\n"];
        let picks = lcg_bytes(1 << 21, 5);
        let mut p = Vec::with_capacity((4 << 20) + 8);
        for &k in &picks {
            if p.len() >= 4 << 20 {
                break;
            }
            p.extend_from_slice(words[usize::from(k) % words.len()]);
        }
        p.truncate(4 << 20);
        let mut best = std::time::Duration::MAX;
        for _ in 0..200 {
            let t = std::time::Instant::now();
            assert!(find_streams(std::hint::black_box(&p)).is_empty());
            best = best.min(t.elapsed());
        }
        println!("find_streams, {} bytes: {:.2} GB/s", p.len(), p.len() as f64 / best.as_secs_f64() / 1e9);
    }

    #[test]
    fn roundtrips_and_orders_lanes_after_syntax() {
        let p = sample_pdf();
        let mut enc = Vec::new();
        assert!(encode_with(&p, &mut enc, 0));
        // version + count + gaps (the one before the JPEG spans two objects: 2 bytes, the others
        // 1) + 4 two-byte lengths + 4 lane bytes
        assert_eq!(enc.len(), p.len() + 1 + 1 + 5 + 8 + 4);
        assert!(decodes_to(&enc, &p));
        let mut dec = Vec::new();
        assert!(decode(&enc, &mut dec));
        assert_eq!(dec, p);
        // The JPEG payload is the last lane before nothing: it ends the stream.
        let spans = find_streams(&p);
        let jpeg = &p[spans[2].start..spans[2].start + spans[2].len];
        assert!(enc.ends_with(jpeg));
    }

    #[test]
    fn gate_rejects_text_only_pdfs_and_non_pdf_data() {
        let mut p = b"%PDF-1.3\n".to_vec();
        for k in 0..20 {
            p.extend_from_slice(format!("{k} 0 obj\n<< /Length 11 >>\nstream\nBT (hi) Tj\nendstream\nendobj\n").as_bytes());
        }
        let mut out = Vec::new();
        assert!(!encode(&p, &mut out), "no packed payload: default gate declines");
        assert!(out.is_empty());
        assert!(encode_with(&p, &mut out, 0));
        assert!(decodes_to(&out, &p));
        assert!(!encode_with(b"plain text that mentions a stream\nand endstream once", &mut out, 0));
        assert!(!encode_with(&lcg_bytes(10_000, 3), &mut out, 0));
    }

    #[test]
    fn fragments_without_header_and_cut_streams_roundtrip() {
        let p = sample_pdf();
        for cut in [0, 1, 100, 700, 2500, 4000, 6000, p.len() - 30] {
            for end in [p.len(), p.len() - 5, cut + 3000] {
                let frag = &p[cut..end.min(p.len()).max(cut)];
                let mut out = Vec::new();
                if encode_with(frag, &mut out, 0) {
                    assert!(decodes_to(&out, frag), "cut {cut}..{end}");
                    let mut dec = Vec::new();
                    assert!(decode(&out, &mut dec));
                    assert_eq!(dec, frag);
                }
            }
        }
    }

    #[test]
    fn length_parsing() {
        assert_eq!(parse_length(b"<< /Length 42 /Filter /FlateDecode >>"), Some(42));
        assert_eq!(parse_length(b"<< /Length1 9 /Length 7>>"), Some(7));
        assert_eq!(parse_length(b"<< /Length 12 0 R >>"), None);
        assert_eq!(parse_length(b"<< /Length/Foo >>"), None);
        assert_eq!(parse_length(b"<< /Length3 0 >>"), None);
    }

    #[test]
    fn malformed_inputs_never_panic_and_never_validate() {
        let p = sample_pdf();
        let mut enc = Vec::new();
        assert!(encode_with(&p, &mut enc, 0));
        let mut out = Vec::new();
        for cut in 0..enc.len().min(64) {
            let _ = decode(&enc[..cut], &mut out);
            assert!(!decodes_to(&enc[..cut], &p));
        }
        let _ = decode(&enc[..enc.len() - 1], &mut out);
        for i in 0..64.min(enc.len()) {
            for flip in [0x01u8, 0x80, 0xFF] {
                let mut bad = enc.clone();
                bad[i] ^= flip;
                let _ = decode(&bad, &mut out);
            }
        }
        assert!(!decode(&[VERSION, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F], &mut out));
        assert!(!decode(&[], &mut out));
        // Two streams whose lengths sum past usize::MAX must fail, not overflow.
        let huge = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01];
        let mut bad = vec![VERSION, 2, 0, 0];
        bad.extend_from_slice(&huge);
        bad.extend_from_slice(&huge);
        bad.extend_from_slice(&[0, 0]);
        bad.extend_from_slice(&[b'x'; 16]);
        assert!(!decode(&bad, &mut out));
        assert_eq!(parse_length(b"/Length 999999999999999999999 "), None, "over 15 digits");
        assert!(decode(&[VERSION, 0, b'x'], &mut out) && out == b"x");
    }

    /// `sample_pdf` with a larger flate payload, so its opaque tail passes `MIN_OPAQUE_TAIL`.
    fn big_tail_pdf() -> Vec<u8> {
        let mut p = sample_pdf();
        let packed = lcg_bytes(6000, 13);
        p.extend_from_slice(format!("9 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n", packed.len()).as_bytes());
        p.extend_from_slice(&packed);
        p.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        p
    }

    #[test]
    fn opaque_tail_offset_marks_the_packed_and_image_lanes() {
        let p = big_tail_pdf();
        let spans = find_streams(&p);
        let mut enc = Vec::new();
        assert!(encode_with(&p, &mut enc, 0));
        let split = opaque_tail_offset(&enc).expect("tail of 3000 + 2532 + 6000 bytes");
        let opaque: usize = spans.iter().filter(|s| s.lane >= LANE_PACKED).map(|s| s.len).sum();
        assert_eq!(enc.len() - split, opaque);
        // The tail is exactly the packed payloads in order, then the image payload.
        let mut want = Vec::new();
        for lane in [LANE_PACKED, LANE_IMAGE] {
            for s in spans.iter().filter(|s| s.lane == lane) {
                want.extend_from_slice(&p[s.start..s.start + s.len]);
            }
        }
        assert_eq!(&enc[split..], &want[..]);
        // The head ends with the raw-binary lane (the unfiltered 1024-byte image).
        let raw = spans.iter().find(|s| s.lane == LANE_RAW_BINARY).unwrap();
        assert_eq!(&enc[split - raw.len..split], &p[raw.start..raw.start + raw.len]);
    }

    #[test]
    fn opaque_tail_offset_rejects_small_tails_and_malformed_tables() {
        // sample_pdf's opaque tail is 3000 + 2532 bytes: above the minimum.
        let mut enc = Vec::new();
        assert!(encode_with(&sample_pdf(), &mut enc, 0));
        assert!(opaque_tail_offset(&enc).is_some());
        // Text-only partition: no opaque tail.
        let mut p = b"%PDF-1.3\n".to_vec();
        for k in 0..20 {
            p.extend_from_slice(format!("{k} 0 obj\n<< /Length 11 >>\nstream\nBT (hi) Tj\nendstream\nendobj\n").as_bytes());
        }
        let mut text = Vec::new();
        assert!(encode_with(&p, &mut text, 0));
        assert_eq!(opaque_tail_offset(&text), None);
        // A packed tail one byte under the minimum, and one at it.
        for (len, want) in [(MIN_OPAQUE_TAIL - 1, false), (MIN_OPAQUE_TAIL, true)] {
            let payload = lcg_bytes(len, 21);
            let mut t = vec![VERSION, 1, 3];
            put_varint(&mut t, len);
            t.push(LANE_PACKED);
            t.extend_from_slice(b"abc");
            t.extend_from_slice(&payload);
            assert_eq!(opaque_tail_offset(&t), want.then_some(t.len() - len), "tail {len}");
            assert!(decodes_to(&t, &[b"abc".as_slice(), &payload].concat()));
        }
        assert_eq!(opaque_tail_offset(&[]), None);
        assert_eq!(opaque_tail_offset(&[VERSION]), None);
        assert_eq!(opaque_tail_offset(&[VERSION + 1, 0, b'x']), None);
        // Truncations and bit flips never panic, and a reported offset always lies in bounds
        // with the bytes after it being a decodable partition's tail.
        let enc = {
            let mut e = Vec::new();
            assert!(encode_with(&big_tail_pdf(), &mut e, 0));
            e
        };
        for cut in 0..enc.len() {
            if let Some(s) = opaque_tail_offset(&enc[..cut]) {
                assert!(s <= cut && cut - s >= MIN_OPAQUE_TAIL);
            }
        }
        for i in 0..64.min(enc.len()) {
            for flip in [0x01u8, 0x80, 0xFF] {
                let mut bad = enc.clone();
                bad[i] ^= flip;
                if let Some(s) = opaque_tail_offset(&bad) {
                    assert!(s <= bad.len() && bad.len() - s >= MIN_OPAQUE_TAIL);
                }
            }
        }
        // A packed lane whose payloads look compressible stays coded: low entropy, or one
        // payload repeated. An opaque image lane after it is still split off.
        let jpeg = lcg_bytes(6000, 31);
        let noise = lcg_bytes(6000, 33);
        let low: Vec<u8> = noise.iter().map(|&b| b & 0x3F).collect();
        for (packed, opaque_packed) in [(vec![noise.clone()], true), (vec![low], false), (vec![noise.clone(), noise.clone()], false)] {
            let mut t = vec![VERSION];
            put_varint(&mut t, packed.len() + 1);
            t.extend(std::iter::repeat_n(0, packed.len() + 1)); // gaps
            for p in &packed {
                put_varint(&mut t, p.len());
            }
            put_varint(&mut t, jpeg.len());
            t.extend(std::iter::repeat_n(LANE_PACKED, packed.len()));
            t.push(LANE_IMAGE);
            t.extend_from_slice(b"syntax");
            packed.iter().for_each(|p| t.extend_from_slice(p));
            t.extend_from_slice(&jpeg);
            let image_at = t.len() - jpeg.len();
            let packed_at = image_at - packed.iter().map(Vec::len).sum::<usize>();
            let want = if opaque_packed { packed_at } else { image_at };
            assert_eq!(opaque_tail_offset(&t), Some(want), "opaque packed {opaque_packed}");
            // A compressible image lane keeps the whole tail coded.
            let n = t.len();
            for b in &mut t[image_at..n] {
                *b &= 0x0F;
            }
            assert_eq!(opaque_tail_offset(&t), None);
        }
        // A lane id out of range is malformed.
        let mut bad = vec![VERSION, 1, 0];
        put_varint(&mut bad, MIN_OPAQUE_TAIL);
        bad.push(4);
        bad.extend_from_slice(&vec![0; MIN_OPAQUE_TAIL]);
        assert_eq!(opaque_tail_offset(&bad), None);
    }
}
