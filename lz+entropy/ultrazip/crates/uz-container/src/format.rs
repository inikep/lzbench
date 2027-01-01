//! Streaming segmented `UZv2` archive wire format, descriptor codec, and seekable footer index.
//!
//! Layout of a `UZv2` archive:
//! 1. Fixed 28-byte archive header (`UZ2\0`, version, flags, memory ceiling, default segment size,
//!    optional original size hint).
//! 2. When [`ARCHIVE_FLAG_SHARED_DICT`] is set, exactly one shared dictionary record: tag `0x02`, a
//!    17-byte [`SharedDictHeader`] and `stored_len` dictionary bytes (coded at the header's tier and
//!    level, or verbatim with [`SHARED_DICT_FLAG_RAW`]). Segments flagged
//!    [`SEG_FLAG_SHARED_WRT_DICT`] decode their `pred_wrt` layer against it.
//! 3. Zero or more segment records, each prefixed by tag `0x01`, followed by a 24-byte fixed
//!    segment header, a compactly serialized [`StreamDescriptor`], and `stored_len` payload bytes.
//!    No segment is empty.
//! 4. End-of-stream marker tag `0x00` followed by a 16-byte [`EndTrailer`] (`total_orig_bytes`,
//!    `segment_count`, `global_crc32`).
//! 5. When [`ARCHIVE_FLAG_HAS_INDEX`] is set, a seekable `UZ2I` footer index block protected by
//!    CRC-32, followed by a 16-byte EOF pointer (`index_offset: u64`, `index_len: u32`, `b"UZ2I"`).
//!    The catalog of a `UZ2D` directory archive (see [`crate::catalog`]) may follow it.
//!
//! Every reader refuses any other byte between these parts or after them.

use std::io::{Read, Seek, Write};

use uz_kernels::crc32::crc32;
use uz_kernels::{Error, PositionedEvent, Result, StreamDescriptor, StreamEvent, StreamKind, Tier};

use crate::reader::{ArchiveReader, SeekReadAdapter};

/// 4-byte magic identifying a `UZv2` container archive.
pub const CONTAINER_MAGIC: [u8; 4] = *b"UZ2\x00";
/// 4-byte magic framing the seekable footer index block and its EOF pointer.
pub const INDEX_MAGIC: [u8; 4] = *b"UZ2I";
/// Current container header format version.
pub const CONTAINER_VERSION: u16 = 1;
/// Current footer index format version.
pub const INDEX_VERSION: u16 = 1;

/// Fixed archive header size in bytes.
pub const ARCHIVE_HEADER_LEN: usize = 28;
/// Fixed per-segment header size in bytes (after the 1-byte record tag).
pub const SEGMENT_HEADER_LEN: usize = 24;
/// Fixed end-of-stream trailer size in bytes (after the 1-byte end tag).
pub const END_TRAILER_LEN: usize = 16;
/// Fixed `UZ2I` index block header size in bytes.
pub const INDEX_HEADER_LEN: usize = 32;
/// Fixed `UZ2I` index entry size in bytes.
pub const INDEX_ENTRY_LEN: usize = 27;
/// Fixed EOF pointer size in bytes (`index_offset: u64 | index_len: u32 | b"UZ2I"`).
pub const INDEX_EOF_LEN: usize = 16;
/// Minimum physical byte length of a segment record header before `stored_len` payload bytes:
/// 1-byte `RECORD_SEGMENT` tag + 24-byte fixed segment header + 3-byte minimum `StreamDescriptor`.
pub(crate) const MIN_SEGMENT_RECORD_HEAD: u64 = 1 + SEGMENT_HEADER_LEN as u64 + 3;

/// Archive flag: a seekable `UZ2I` footer index follows the end trailer.
pub const ARCHIVE_FLAG_HAS_INDEX: u16 = 1 << 0;
/// Archive flag: the header's `total_orig_bytes_hint` field is populated.
pub const ARCHIVE_FLAG_KNOWN_ORIG_LEN: u16 = 1 << 1;
/// Archive flag: one shared dictionary record (tag `0x02`, an archive-wide `pred_wrt` dictionary)
/// follows the archive header, before the first segment record.
pub const ARCHIVE_FLAG_SHARED_DICT: u16 = 1 << 2;
const KNOWN_ARCHIVE_FLAGS: u16 =
    ARCHIVE_FLAG_HAS_INDEX | ARCHIVE_FLAG_KNOWN_ORIG_LEN | ARCHIVE_FLAG_SHARED_DICT;

/// Segment flag: payload stores the raw original bytes verbatim, bypassing transforms and codecs.
pub const SEG_FLAG_BYPASS_STORE: u8 = 1 << 0;
/// Segment flag: the segment's `pred_wrt` layer is coded against the archive's shared dictionary.
pub const SEG_FLAG_SHARED_WRT_DICT: u8 = 1 << 1;
const KNOWN_SEGMENT_FLAGS: u8 = SEG_FLAG_BYPASS_STORE | SEG_FLAG_SHARED_WRT_DICT;

/// Default memory ceiling (256 MiB).
pub const DEFAULT_MAX_MEM_BYTES: usize = 256 << 20;
/// Default target segment size (4 MiB).
pub const DEFAULT_SEGMENT_BYTES: usize = 4 << 20;
/// Maximum allowed segment size (256 MiB).
pub const MAX_SEGMENT_BYTES: usize = 256 << 20;
/// Minimum allowed memory ceiling (64 KiB).
pub const MIN_MAX_MEM_BYTES: usize = 64 << 10;

pub(crate) const RECORD_END: u8 = 0x00;
pub(crate) const RECORD_SEGMENT: u8 = 0x01;
pub(crate) const RECORD_SHARED_DICT: u8 = 0x02;

/// Shared dictionary kind: a `pred_wrt` word dictionary (`uz_transforms::SharedPwDict`).
pub const DICT_KIND_PRED_WRT: u8 = 1;
/// Shared dictionary flag: the dictionary bytes are stored verbatim (coding did not shrink them).
pub const SHARED_DICT_FLAG_RAW: u8 = 1 << 0;
const KNOWN_SHARED_DICT_FLAGS: u8 = SHARED_DICT_FLAG_RAW;
/// Largest raw or stored shared dictionary (4 MiB).
pub const MAX_SHARED_DICT_BYTES: usize = 4 << 20;
/// Fixed shared dictionary record header size in bytes (after the 1-byte record tag).
pub const SHARED_DICT_HEADER_LEN: usize = 17;

const DESC_FLAG_WRT: u8 = 1 << 0;
const DESC_FLAG_STRIDE: u8 = 1 << 1;
const DESC_FLAG_IMG_WIDTH: u8 = 1 << 2;
const DESC_FLAG_IMG_BPP: u8 = 1 << 3;
const DESC_FLAG_EVENTS: u8 = 1 << 4;
const DESC_FLAG_DERIVED_DOC: u8 = 1 << 5;
const KNOWN_DESC_FLAGS: u8 =
    DESC_FLAG_WRT | DESC_FLAG_STRIDE | DESC_FLAG_IMG_WIDTH | DESC_FLAG_IMG_BPP | DESC_FLAG_EVENTS | DESC_FLAG_DERIVED_DOC;

const EVENT_TAG_DOC_RESET: u8 = 1;
const EVENT_TAG_COL_SWITCH: u8 = 2;
const EVENT_TAG_RECORD_STRIDE: u8 = 3;

pub(crate) const MAX_DESC_BYTES: usize = 64 << 20;
pub(crate) const MAX_INDEX_BYTES: usize = 128 << 20;

/// Most events in one descriptor. The transforms stop at 2^22 document resets (`MAX_DOC_EVENTS` in
/// `uz_transforms::dag`) and add ten column switches at most, so no archive they write is refused.
const MAX_DESC_EVENTS: usize = (1 << 22) + 1024;
/// Memory of that many events, 64 MiB. An event takes 3 bytes in a descriptor and 16 decoded, so a
/// descriptor of [`MAX_DESC_BYTES`] could ask for 341 MiB.
const MAX_EVENT_BYTES: usize = MAX_DESC_EVENTS * size_of::<PositionedEvent>();

/// The first level High codes at. The models under it gave larger archives than Balanced level 9 and
/// decoded slower.
const FIRST_HIGH_LEVEL: i32 = 3;

/// Compression options for creating a `UZv2` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveOptions {
    /// Target speed/ratio tier (`Tier::Turbo` through `Tier::Hutter1T`).
    pub tier: Tier,
    /// Compression effort level (`1..=9`). High levels 1 and 2 are level 3.
    pub level: i32,
    /// Hard total memory ceiling in bytes across all active workers.
    pub max_mem_bytes: usize,
    /// Target uncompressed segment size in bytes (`1..=MAX_SEGMENT_BYTES`).
    pub segment_bytes: usize,
    /// Requested worker thread count (`0` selects available parallelism).
    pub threads: usize,
    /// Whether to append a seekable `UZ2I` footer index at EOF.
    pub write_index: bool,
    /// Whether to store high-entropy segments verbatim via [`SEG_FLAG_BYPASS_STORE`].
    pub bypass_high_entropy: bool,
}

impl Default for ArchiveOptions {
    fn default() -> Self {
        Self {
            tier: Tier::Balanced,
            level: 5,
            max_mem_bytes: DEFAULT_MAX_MEM_BYTES,
            segment_bytes: DEFAULT_SEGMENT_BYTES,
            threads: 0,
            write_index: true,
            bypass_high_entropy: true,
        }
    }
}

impl ArchiveOptions {
    /// Validates option ranges before reading input or writing an archive header.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `level`, `max_mem_bytes`, or `segment_bytes` is out of
    /// range.
    pub fn validate(&self) -> Result<()> {
        if !(1..=9).contains(&self.level) {
            return Err(Error::InvalidInput(format!(
                "compression level must be between 1 and 9 (got {})",
                self.level
            )));
        }
        if self.max_mem_bytes < MIN_MAX_MEM_BYTES {
            return Err(Error::InvalidInput(format!(
                "memory ceiling must be at least {MIN_MAX_MEM_BYTES} bytes (got {})",
                self.max_mem_bytes
            )));
        }
        if self.segment_bytes == 0 || self.segment_bytes > MAX_SEGMENT_BYTES {
            return Err(Error::InvalidInput(format!(
                "segment size must be between 1 and {MAX_SEGMENT_BYTES} bytes (got {})",
                self.segment_bytes
            )));
        }
        Ok(())
    }

    /// These options with the level they are coded at. Less memory than it needs still takes the
    /// models of the lower ones.
    pub(crate) fn resolved(&self) -> Self {
        let first = if self.tier == Tier::High { FIRST_HIGH_LEVEL } else { 1 };
        Self { level: self.level.max(first), ..self.clone() }
    }
}

/// Decoded `UZv2` archive header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveHeader {
    pub version: u16,
    pub flags: u16,
    pub max_mem_bytes: u64,
    pub default_seg_bytes: u32,
    pub total_orig_bytes_hint: Option<u64>,
}

/// Decoded per-segment header including its exact [`StreamDescriptor`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentHeader {
    pub orig_len: u32,
    pub transformed_len: u32,
    pub stored_len: u32,
    pub orig_crc32: u32,
    pub tier: Tier,
    pub level: i8,
    pub flags: u8,
    pub desc: StreamDescriptor,
}

/// End-of-stream summary written immediately after [`RECORD_END`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndTrailer {
    pub total_orig_bytes: u64,
    pub segment_count: u32,
    pub global_crc32: u32,
}

/// Summary metadata for a single segment inside an archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentSummary {
    /// Uncompressed byte offset where this segment starts in the original stream.
    pub orig_offset: u64,
    /// Archive byte offset where this segment record begins (at its `RECORD_SEGMENT` tag).
    pub comp_offset: u64,
    /// Uncompressed byte length of this segment.
    pub orig_len: u32,
    /// Stored payload byte length of this segment (excluding its segment header).
    pub stored_len: u32,
    /// Compression tier used for this segment.
    pub tier: Tier,
    /// Dominant structural stream kind detected for this segment.
    pub kind: StreamKind,
    /// Per-segment flags (such as [`SEG_FLAG_BYPASS_STORE`]).
    pub flags: u8,
}

/// Summary metadata returned by compression, decompression, inspection, and verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveInfo {
    pub version: u16,
    pub flags: u16,
    pub max_mem_bytes: u64,
    pub default_seg_bytes: u32,
    pub total_orig_bytes: u64,
    pub total_comp_bytes: u64,
    pub global_crc32: u32,
    pub has_index: bool,
    pub segments: Vec<SegmentSummary>,
}

/// Decoded contents of a seekable `UZ2I` footer index block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FooterIndex {
    pub total_orig_bytes: u64,
    pub total_comp_bytes: u64,
    pub global_crc32: u32,
    pub segments: Vec<SegmentSummary>,
}

/// Converts a wire tier byte (`1..=6`) into a [`Tier`].
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] for unknown values.
pub fn tier_from_u8(v: u8) -> Result<Tier> {
    match v {
        1 => Ok(Tier::Turbo),
        2 => Ok(Tier::Balanced),
        3 => Ok(Tier::High),
        4 => Ok(Tier::UltraCm),
        5 => Ok(Tier::Extreme),
        6 => Ok(Tier::Hutter1T),
        _ => Err(Error::CorruptStream(format!("unknown compression tier {v}"))),
    }
}

/// Converts a wire stream kind byte (`0..=7`) into a [`StreamKind`].
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] for unknown values.
pub fn stream_kind_from_u8(v: u8) -> Result<StreamKind> {
    match v {
        0 => Ok(StreamKind::Generic),
        1 => Ok(StreamKind::Text),
        2 => Ok(StreamKind::Markup),
        3 => Ok(StreamKind::StructuredTable),
        4 => Ok(StreamKind::ExecCode),
        5 => Ok(StreamKind::Image2D),
        6 => Ok(StreamKind::AudioPcm),
        7 => Ok(StreamKind::HighEntropyRaw),
        _ => Err(Error::CorruptStream(format!("unknown stream kind {v}"))),
    }
}

/// Allocates a zeroed `Vec<u8>` of length `len`, failing cleanly instead of panicking on OOM.
pub(crate) fn try_alloc_vec(len: usize, context: &str) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::CorruptStream(format!("allocation failed while reading {context}")))?;
    v.resize(len, 0);
    Ok(v)
}

/// Reuses `reuse` when available, growing only if its capacity is below `len` and skipping
/// zero-fill on bytes already initialized.
pub(crate) fn try_reuse_vec(reuse: Option<Vec<u8>>, len: usize, context: &str) -> Result<Vec<u8>> {
    let Some(mut v) = reuse else {
        return try_alloc_vec(len, context);
    };
    if v.capacity() < len {
        let extra = len - v.len();
        v.try_reserve_exact(extra)
            .map_err(|_| Error::CorruptStream(format!("allocation failed while reading {context}")))?;
    }
    if v.len() >= len {
        v.truncate(len);
    } else {
        v.resize(len, 0);
    }
    Ok(v)
}

/// Reads exactly `buf.len()` bytes, turning `UnexpectedEof` into [`Error::CorruptStream`].
pub(crate) fn read_exact_checked<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    context: &str,
) -> Result<()> {
    reader.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::CorruptStream(format!("truncated {context}"))
        } else {
            Error::Io(e)
        }
    })
}

pub(crate) fn put_varint_u64(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub(crate) fn get_varint_u64(src: &[u8], pos: &mut usize, context: &str) -> Result<u64> {
    let mut acc = 0u64;
    let mut shift = 0u32;
    for i in 0..10 {
        let b = *src
            .get(*pos)
            .ok_or_else(|| Error::CorruptStream(format!("truncated varint in {context}")))?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err(Error::CorruptStream(format!("varint overflow in {context}")));
        }
        acc |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(acc);
        }
        shift += 7;
    }
    Err(Error::CorruptStream(format!("overlong varint in {context}")))
}

fn read_u8_slice(src: &[u8], pos: &mut usize, context: &str) -> Result<u8> {
    let b = *src
        .get(*pos)
        .ok_or_else(|| Error::CorruptStream(format!("truncated {context}")))?;
    *pos += 1;
    Ok(b)
}

fn read_u16_le_slice(src: &[u8], pos: &mut usize, context: &str) -> Result<u16> {
    let end = pos
        .checked_add(2)
        .ok_or_else(|| Error::CorruptStream(format!("truncated {context}")))?;
    let bytes = src
        .get(*pos..end)
        .ok_or_else(|| Error::CorruptStream(format!("truncated {context}")))?;
    *pos = end;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Compactly serializes a [`StreamDescriptor`] (including delta-varint structural events).
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `desc.events` is not sorted by ascending offset, or is longer
/// than [`decode_stream_descriptor`] accepts.
pub fn encode_stream_descriptor(desc: &StreamDescriptor) -> Result<Vec<u8>> {
    if !desc.events.is_sorted_by_key(|e| e.offset) {
        return Err(Error::InvalidInput(
            "stream descriptor events must be sorted by offset".into(),
        ));
    }
    if desc.events.len() > MAX_DESC_EVENTS {
        return Err(Error::InvalidInput("too many stream descriptor events".into()));
    }

    let mut opt_flags = 0u8;
    if desc.wrt_applied {
        opt_flags |= DESC_FLAG_WRT;
    }
    if desc.record_stride.is_some() {
        opt_flags |= DESC_FLAG_STRIDE;
    }
    if desc.image_width.is_some() {
        opt_flags |= DESC_FLAG_IMG_WIDTH;
    }
    if desc.image_bpp.is_some() {
        opt_flags |= DESC_FLAG_IMG_BPP;
    }
    if !desc.events.is_empty() {
        if desc.derived_doc_events {
            return Err(Error::InvalidInput(
                "derived_doc_events requires empty explicit events".into(),
            ));
        }
        opt_flags |= DESC_FLAG_EVENTS;
    } else if desc.derived_doc_events {
        opt_flags |= DESC_FLAG_DERIVED_DOC;
    }

    let mut out = Vec::with_capacity(12 + desc.events.len().saturating_mul(3));
    out.push(desc.kind as u8);
    out.push(desc.repr_id);
    out.push(opt_flags);

    if let Some(stride) = desc.record_stride {
        out.extend_from_slice(&stride.to_le_bytes());
    }
    if let Some(width) = desc.image_width {
        out.extend_from_slice(&width.to_le_bytes());
    }
    if let Some(bpp) = desc.image_bpp {
        out.push(bpp);
    }

    if !desc.events.is_empty() {
        put_varint_u64(&mut out, desc.events.len() as u64);
        let mut prev_offset = 0u64;
        for ev in &desc.events {
            let off = ev.offset as u64;
            let delta = off - prev_offset;
            put_varint_u64(&mut out, delta);
            prev_offset = off;
            match ev.event {
                StreamEvent::DocReset { doc_id } => {
                    out.push(EVENT_TAG_DOC_RESET);
                    put_varint_u64(&mut out, u64::from(doc_id));
                }
                StreamEvent::ColSwitch { col_id } => {
                    out.push(EVENT_TAG_COL_SWITCH);
                    out.push(col_id);
                }
                StreamEvent::RecordStride { stride_bytes } => {
                    out.push(EVENT_TAG_RECORD_STRIDE);
                    put_varint_u64(&mut out, u64::from(stride_bytes));
                }
            }
        }
    }

    Ok(out)
}

/// Deserializes a [`StreamDescriptor`] previously written by [`encode_stream_descriptor`].
///
/// Accepts as many events as the encoder does, which take 64 MiB in memory.
/// [`decode_stream_descriptor_bounded`] takes a lower limit.
///
/// # Errors
///
/// As [`decode_stream_descriptor_bounded`].
pub fn decode_stream_descriptor(bytes: &[u8]) -> Result<StreamDescriptor> {
    decode_stream_descriptor_bounded(bytes, MAX_EVENT_BYTES)
}

/// [`decode_stream_descriptor`] for a caller that has `max_event_bytes` of memory left for the decoded
/// events. The limit is checked before anything is allocated for them.
///
/// A limit as low as the segment itself refuses some valid archives: each `<title>`, 7 bytes, may come
/// with an event of 16.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] on truncated/malformed input, [`Error::Unsupported`] for unknown
/// descriptor flags or [`Error::InvalidInput`] if the events take more than `max_event_bytes`.
pub fn decode_stream_descriptor_bounded(bytes: &[u8], max_event_bytes: usize) -> Result<StreamDescriptor> {
    let mut pos = 0usize;
    let kind = stream_kind_from_u8(read_u8_slice(bytes, &mut pos, "stream descriptor kind")?)?;
    let repr_id = read_u8_slice(bytes, &mut pos, "stream descriptor repr_id")?;
    let opt_flags = read_u8_slice(bytes, &mut pos, "stream descriptor flags")?;
    if (opt_flags & !KNOWN_DESC_FLAGS) != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported stream descriptor flags 0x{opt_flags:02x}"
        )));
    }

    let wrt_applied = (opt_flags & DESC_FLAG_WRT) != 0;
    let derived_doc_events = (opt_flags & DESC_FLAG_DERIVED_DOC) != 0;
    if derived_doc_events && (opt_flags & DESC_FLAG_EVENTS) != 0 {
        return Err(Error::CorruptStream(
            "stream descriptor cannot set both explicit and derived events".into(),
        ));
    }
    let record_stride = if (opt_flags & DESC_FLAG_STRIDE) != 0 {
        Some(read_u16_le_slice(bytes, &mut pos, "stream descriptor record_stride")?)
    } else {
        None
    };
    let image_width = if (opt_flags & DESC_FLAG_IMG_WIDTH) != 0 {
        Some(read_u16_le_slice(bytes, &mut pos, "stream descriptor image_width")?)
    } else {
        None
    };
    let image_bpp = if (opt_flags & DESC_FLAG_IMG_BPP) != 0 {
        Some(read_u8_slice(bytes, &mut pos, "stream descriptor image_bpp")?)
    } else {
        None
    };

    let events = if (opt_flags & DESC_FLAG_EVENTS) != 0 {
        let count_u64 = get_varint_u64(bytes, &mut pos, "stream descriptor event count")?;
        let count = usize::try_from(count_u64)
            .map_err(|_| Error::CorruptStream("stream descriptor event count overflow".into()))?;
        // Each encoded event consumes at least 3 bytes (delta, tag, value).
        let remaining = bytes.len().saturating_sub(pos);
        if count > remaining / 3 {
            return Err(Error::CorruptStream(
                "stream descriptor event count exceeds buffer size".into(),
            ));
        }
        if count.checked_mul(size_of::<PositionedEvent>()).is_none_or(|bytes| bytes > max_event_bytes) {
            return Err(Error::InvalidInput("stream descriptor events exceed the memory limit".into()));
        }
        let mut events = Vec::new();
        events
            .try_reserve_exact(count)
            .map_err(|_| Error::CorruptStream("stream descriptor event allocation failed".into()))?;
        let mut offset = 0u64;
        for _ in 0..count {
            let delta = get_varint_u64(bytes, &mut pos, "stream event delta")?;
            offset = offset
                .checked_add(delta)
                .ok_or_else(|| Error::CorruptStream("stream event offset overflow".into()))?;
            let offset_usize = usize::try_from(offset)
                .map_err(|_| Error::CorruptStream("stream event offset exceeds usize".into()))?;
            let tag = read_u8_slice(bytes, &mut pos, "stream event tag")?;
            let event = match tag {
                EVENT_TAG_DOC_RESET => {
                    let doc_u64 = get_varint_u64(bytes, &mut pos, "DocReset event")?;
                    let doc_id = u32::try_from(doc_u64)
                        .map_err(|_| Error::CorruptStream("DocReset doc_id overflow".into()))?;
                    StreamEvent::DocReset { doc_id }
                }
                EVENT_TAG_COL_SWITCH => {
                    let col_id = read_u8_slice(bytes, &mut pos, "ColSwitch event")?;
                    StreamEvent::ColSwitch { col_id }
                }
                EVENT_TAG_RECORD_STRIDE => {
                    let stride_u64 = get_varint_u64(bytes, &mut pos, "RecordStride event")?;
                    let stride_bytes = u16::try_from(stride_u64).map_err(|_| {
                        Error::CorruptStream("RecordStride stride_bytes overflow".into())
                    })?;
                    StreamEvent::RecordStride { stride_bytes }
                }
                _ => {
                    return Err(Error::CorruptStream(format!(
                        "unknown stream event tag {tag}"
                    )));
                }
            };
            events.push(PositionedEvent {
                offset: offset_usize,
                event,
            });
        }
        events
    } else {
        Vec::new()
    };

    if pos != bytes.len() {
        return Err(Error::CorruptStream(
            "trailing bytes in stream descriptor".into(),
        ));
    }

    Ok(StreamDescriptor {
        kind,
        repr_id,
        wrt_applied,
        derived_doc_events,
        record_stride,
        image_width,
        image_bpp,
        events,
    })
}

/// Writes the fixed 28-byte `UZv2` archive header.
///
/// # Errors
///
/// Returns [`Error::Io`] on write failure.
pub fn write_archive_header<W: Write>(writer: &mut W, header: &ArchiveHeader) -> Result<()> {
    let mut buf = [0u8; ARCHIVE_HEADER_LEN];
    buf[0..4].copy_from_slice(&CONTAINER_MAGIC);
    buf[4..6].copy_from_slice(&header.version.to_le_bytes());
    let mut flags = header.flags;
    let orig_hint = if let Some(hint) = header.total_orig_bytes_hint {
        flags |= ARCHIVE_FLAG_KNOWN_ORIG_LEN;
        hint
    } else {
        flags &= !ARCHIVE_FLAG_KNOWN_ORIG_LEN;
        0
    };
    buf[6..8].copy_from_slice(&flags.to_le_bytes());
    buf[8..16].copy_from_slice(&header.max_mem_bytes.to_le_bytes());
    buf[16..20].copy_from_slice(&header.default_seg_bytes.to_le_bytes());
    buf[20..28].copy_from_slice(&orig_hint.to_le_bytes());
    writer.write_all(&buf)?;
    Ok(())
}

/// Reads and validates the fixed 28-byte `UZv2` archive header.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] if magic or fields are invalid, [`Error::Unsupported`] for an
/// unsupported version or flags, or [`Error::Io`] on I/O failure.
pub fn read_archive_header<R: Read>(reader: &mut R) -> Result<ArchiveHeader> {
    let mut buf = [0u8; ARCHIVE_HEADER_LEN];
    read_exact_checked(reader, &mut buf, "archive header")?;
    if buf[0..4] != CONTAINER_MAGIC {
        return Err(Error::CorruptStream("not a UZv2 archive".into()));
    }
    let version = u16::from_le_bytes([buf[4], buf[5]]);
    if version != CONTAINER_VERSION {
        return Err(Error::Unsupported(format!(
            "unsupported UZv2 archive version {version} (expected {CONTAINER_VERSION})"
        )));
    }
    let flags = u16::from_le_bytes([buf[6], buf[7]]);
    if (flags & !KNOWN_ARCHIVE_FLAGS) != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported UZv2 archive flags 0x{flags:04x}"
        )));
    }
    let max_mem_bytes = u64::from_le_bytes([
        buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
    ]);
    let default_seg_bytes = u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]);
    if default_seg_bytes == 0 || default_seg_bytes as usize > MAX_SEGMENT_BYTES {
        return Err(Error::CorruptStream(format!(
            "invalid default segment size {default_seg_bytes}"
        )));
    }
    let hint_raw = u64::from_le_bytes([
        buf[20], buf[21], buf[22], buf[23], buf[24], buf[25], buf[26], buf[27],
    ]);
    let total_orig_bytes_hint = if (flags & ARCHIVE_FLAG_KNOWN_ORIG_LEN) != 0 {
        Some(hint_raw)
    } else {
        None
    };
    Ok(ArchiveHeader {
        version,
        flags,
        max_mem_bytes,
        default_seg_bytes,
        total_orig_bytes_hint,
    })
}

/// Writes one segment record (`RECORD_SEGMENT`, fixed header, serialized descriptor, payload)
/// and returns the total number of bytes written.
pub(crate) fn write_segment_record<W: Write>(
    writer: &mut W,
    header: &SegmentHeader,
    payload: &[u8],
) -> Result<u64> {
    if payload.len() != header.stored_len as usize {
        return Err(Error::InvalidInput(
            "segment payload length does not match header stored_len".into(),
        ));
    }
    let desc_bytes = encode_stream_descriptor(&header.desc)?;
    let desc_len = u32::try_from(desc_bytes.len())
        .map_err(|_| Error::InvalidInput("serialized stream descriptor exceeds u32::MAX".into()))?;

    let mut hdr = [0u8; 1 + SEGMENT_HEADER_LEN];
    hdr[0] = RECORD_SEGMENT;
    hdr[1..5].copy_from_slice(&header.orig_len.to_le_bytes());
    hdr[5..9].copy_from_slice(&header.transformed_len.to_le_bytes());
    hdr[9..13].copy_from_slice(&header.stored_len.to_le_bytes());
    hdr[13..17].copy_from_slice(&header.orig_crc32.to_le_bytes());
    hdr[17] = header.tier as u8;
    hdr[18] = header.level as u8;
    hdr[19] = header.flags;
    hdr[20] = 0; // reserved
    hdr[21..25].copy_from_slice(&desc_len.to_le_bytes());

    writer.write_all(&hdr)?;
    writer.write_all(&desc_bytes)?;
    writer.write_all(payload)?;

    let total = (hdr.len() as u64)
        .checked_add(desc_bytes.len() as u64)
        .and_then(|v| v.checked_add(payload.len() as u64))
        .ok_or_else(|| Error::InvalidInput("segment record size overflow".into()))?;
    Ok(total)
}

/// Reads the fixed segment header and serialized descriptor (after `RECORD_SEGMENT` has been read).
/// Returns `(SegmentHeader, header_and_desc_bytes_consumed_excluding_tag)`.
pub(crate) fn read_segment_header<R: Read>(
    reader: &mut R,
    max_desc_bytes: usize,
) -> Result<(SegmentHeader, u64)> {
    let mut hdr = [0u8; SEGMENT_HEADER_LEN];
    read_exact_checked(reader, &mut hdr, "segment header")?;
    let orig_len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
    let transformed_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let stored_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let orig_crc32 = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    let tier = tier_from_u8(hdr[16])?;
    let level = hdr[17] as i8;
    if !(1..=9).contains(&level) {
        return Err(Error::CorruptStream(format!(
            "invalid segment compression level {level}"
        )));
    }
    let flags = hdr[18];
    if (flags & !KNOWN_SEGMENT_FLAGS) != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported segment flags 0x{flags:02x}"
        )));
    }
    let reserved = hdr[19];
    if reserved != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported segment reserved byte 0x{reserved:02x}"
        )));
    }
    if (flags & SEG_FLAG_BYPASS_STORE) != 0
        && (stored_len != orig_len || transformed_len != orig_len)
    {
        return Err(Error::CorruptStream(
            "bypass-stored segment has mismatched lengths".into(),
        ));
    }
    if (flags & SEG_FLAG_BYPASS_STORE) != 0 && (flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
        return Err(Error::CorruptStream(
            "bypass-stored segment cannot use the shared dictionary".into(),
        ));
    }
    let desc_len = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
    let desc_cap = max_desc_bytes.min(MAX_DESC_BYTES);
    if desc_len == 0 || desc_len > desc_cap {
        return Err(Error::CorruptStream(format!(
            "invalid stream descriptor length {desc_len}"
        )));
    }

    let mut desc_buf = try_alloc_vec(desc_len, "stream descriptor")?;
    read_exact_checked(reader, &mut desc_buf, "stream descriptor")?;
    let desc = decode_stream_descriptor(&desc_buf)?;
    if (flags & SEG_FLAG_SHARED_WRT_DICT) != 0 && !uz_transforms::is_pw_repr(desc.repr_id) {
        return Err(Error::CorruptStream(format!(
            "shared-dictionary segment has stream transform {} without a pred_wrt layer",
            desc.repr_id
        )));
    }

    let consumed = (SEGMENT_HEADER_LEN as u64)
        .checked_add(desc_len as u64)
        .ok_or_else(|| Error::CorruptStream("segment header size overflow".into()))?;
    Ok((
        SegmentHeader {
            orig_len,
            transformed_len,
            stored_len,
            orig_crc32,
            tier,
            level,
            flags,
            desc,
        },
        consumed,
    ))
}

/// Fixed header of the shared dictionary record (after its `0x02` tag).
///
/// Wire layout (17 bytes): `dict_id: u8` (0), `dict_kind: u8` ([`DICT_KIND_PRED_WRT`]),
/// `codec_tier: u8`, `codec_level: u8`, `dict_flags: u8`, `raw_len: u32`, `stored_len: u32`,
/// `raw_crc32: u32` (little endian), then `stored_len` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedDictHeader {
    pub dict_id: u8,
    pub dict_kind: u8,
    /// Tier whose codec coded the dictionary bytes (Turbo or Balanced).
    pub codec_tier: Tier,
    pub codec_level: i8,
    pub dict_flags: u8,
    /// Length of the dictionary bytes (`1..=MAX_SHARED_DICT_BYTES`).
    pub raw_len: u32,
    /// Length of the stored bytes that follow the header.
    pub stored_len: u32,
    /// CRC-32 of the raw dictionary bytes.
    pub raw_crc32: u32,
}

impl SharedDictHeader {
    /// Total record length: tag, fixed header and stored bytes.
    pub fn record_len(&self) -> u64 {
        1 + SHARED_DICT_HEADER_LEN as u64 + u64::from(self.stored_len)
    }
}

/// Serializes the complete shared dictionary record (tag, header, `stored`).
pub(crate) fn shared_dict_record_bytes(header: &SharedDictHeader, stored: &[u8]) -> Result<Vec<u8>> {
    if stored.len() != header.stored_len as usize {
        return Err(Error::InvalidInput(
            "shared dictionary length does not match header stored_len".into(),
        ));
    }
    let mut out = Vec::with_capacity(1 + SHARED_DICT_HEADER_LEN + stored.len());
    out.push(RECORD_SHARED_DICT);
    out.push(header.dict_id);
    out.push(header.dict_kind);
    out.push(header.codec_tier as u8);
    out.push(header.codec_level as u8);
    out.push(header.dict_flags);
    out.extend_from_slice(&header.raw_len.to_le_bytes());
    out.extend_from_slice(&header.stored_len.to_le_bytes());
    out.extend_from_slice(&header.raw_crc32.to_le_bytes());
    out.extend_from_slice(stored);
    Ok(out)
}

/// Reads and validates the fixed shared dictionary header (after its `0x02` tag has been read).
///
/// # Errors
///
/// [`Error::Unsupported`] for an unknown dictionary id, kind, flags or codec tier;
/// [`Error::CorruptStream`] for invalid levels or lengths and on truncation.
pub(crate) fn read_shared_dict_header<R: Read>(reader: &mut R) -> Result<SharedDictHeader> {
    let mut buf = [0u8; SHARED_DICT_HEADER_LEN];
    read_exact_checked(reader, &mut buf, "shared dictionary header")?;
    let [dict_id, dict_kind, tier_byte, level_byte, dict_flags, r0, r1, r2, r3, s0, s1, s2, s3, c0, c1, c2, c3] =
        buf;
    if dict_id != 0 {
        return Err(Error::Unsupported(format!("unsupported shared dictionary id {dict_id}")));
    }
    if dict_kind != DICT_KIND_PRED_WRT {
        return Err(Error::Unsupported(format!(
            "unsupported shared dictionary kind {dict_kind}"
        )));
    }
    if (dict_flags & !KNOWN_SHARED_DICT_FLAGS) != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported shared dictionary flags 0x{dict_flags:02x}"
        )));
    }
    let codec_tier = tier_from_u8(tier_byte)?;
    if !matches!(codec_tier, Tier::Turbo | Tier::Balanced) {
        return Err(Error::Unsupported(format!(
            "unsupported shared dictionary codec tier {codec_tier:?}"
        )));
    }
    let codec_level = level_byte as i8;
    if !(1..=9).contains(&codec_level) {
        return Err(Error::CorruptStream(format!(
            "invalid shared dictionary compression level {codec_level}"
        )));
    }
    let raw_len = u32::from_le_bytes([r0, r1, r2, r3]);
    let stored_len = u32::from_le_bytes([s0, s1, s2, s3]);
    if raw_len == 0 || raw_len as usize > MAX_SHARED_DICT_BYTES || stored_len as usize > MAX_SHARED_DICT_BYTES {
        return Err(Error::CorruptStream(format!(
            "invalid shared dictionary lengths (raw {raw_len}, stored {stored_len})"
        )));
    }
    if (dict_flags & SHARED_DICT_FLAG_RAW) != 0 && stored_len != raw_len {
        return Err(Error::CorruptStream(
            "verbatim shared dictionary has mismatched lengths".into(),
        ));
    }
    Ok(SharedDictHeader {
        dict_id,
        dict_kind,
        codec_tier,
        codec_level,
        dict_flags,
        raw_len,
        stored_len,
        raw_crc32: u32::from_le_bytes([c0, c1, c2, c3]),
    })
}

/// Writes `RECORD_END` followed by the 16-byte [`EndTrailer`].
pub(crate) fn write_end_trailer<W: Write>(writer: &mut W, trailer: &EndTrailer) -> Result<u64> {
    let mut buf = [0u8; 1 + END_TRAILER_LEN];
    buf[0] = RECORD_END;
    buf[1..9].copy_from_slice(&trailer.total_orig_bytes.to_le_bytes());
    buf[9..13].copy_from_slice(&trailer.segment_count.to_le_bytes());
    buf[13..17].copy_from_slice(&trailer.global_crc32.to_le_bytes());
    writer.write_all(&buf)?;
    Ok(buf.len() as u64)
}

/// Reads the 16-byte [`EndTrailer`] (after `RECORD_END` has been consumed).
pub(crate) fn read_end_trailer<R: Read>(reader: &mut R) -> Result<EndTrailer> {
    let mut buf = [0u8; END_TRAILER_LEN];
    read_exact_checked(reader, &mut buf, "archive end trailer")?;
    let total_orig_bytes = u64::from_le_bytes([
        buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
    ]);
    let segment_count = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let global_crc32 = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
    Ok(EndTrailer {
        total_orig_bytes,
        segment_count,
        global_crc32,
    })
}

/// Computes the serialized byte length of a `UZ2I` footer index (including CRC-32 and EOF pointer).
pub fn footer_index_encoded_len(segment_count: usize) -> Result<u64> {
    let entries_len = (segment_count as u64)
        .checked_mul(INDEX_ENTRY_LEN as u64)
        .ok_or_else(|| Error::InvalidInput("footer index entry size overflow".into()))?;
    let body_len = (INDEX_HEADER_LEN as u64)
        .checked_add(entries_len)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| Error::InvalidInput("footer index body size overflow".into()))?;
    if body_len > u64::from(u32::MAX) {
        return Err(Error::InvalidInput(
            "footer index exceeds maximum 4 GiB index size".into(),
        ));
    }
    body_len
        .checked_add(INDEX_EOF_LEN as u64)
        .ok_or_else(|| Error::InvalidInput("footer index total size overflow".into()))
}

/// Serializes a seekable `UZ2I` footer index block plus its 16-byte EOF pointer.
///
/// `index_offset` is the absolute byte offset in the archive where the returned bytes will be
/// written.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if entry counts or byte offsets overflow.
pub fn encode_footer_index(index: &FooterIndex, index_offset: u64) -> Result<Vec<u8>> {
    let entry_count = u32::try_from(index.segments.len())
        .map_err(|_| Error::InvalidInput("segment count exceeds u32::MAX".into()))?;
    let total_len_u64 = footer_index_encoded_len(index.segments.len())?;
    let total_len = usize::try_from(total_len_u64)
        .map_err(|_| Error::InvalidInput("footer index size exceeds platform usize".into()))?;
    let body_len = u32::try_from(total_len_u64 - INDEX_EOF_LEN as u64)
        .map_err(|_| Error::InvalidInput("footer index body exceeds u32::MAX".into()))?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&INDEX_MAGIC);
    out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&index.total_orig_bytes.to_le_bytes());
    out.extend_from_slice(&index.total_comp_bytes.to_le_bytes());
    out.extend_from_slice(&index.global_crc32.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());

    for seg in &index.segments {
        out.extend_from_slice(&seg.orig_offset.to_le_bytes());
        out.extend_from_slice(&seg.comp_offset.to_le_bytes());
        out.extend_from_slice(&seg.orig_len.to_le_bytes());
        out.extend_from_slice(&seg.stored_len.to_le_bytes());
        out.push(seg.tier as u8);
        out.push(seg.kind as u8);
        out.push(seg.flags);
    }

    let index_crc = crc32(&out);
    out.extend_from_slice(&index_crc.to_le_bytes());
    debug_assert_eq!(out.len(), body_len as usize);

    out.extend_from_slice(&index_offset.to_le_bytes());
    out.extend_from_slice(&body_len.to_le_bytes());
    out.extend_from_slice(&INDEX_MAGIC);
    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Decodes the body of a `UZ2I` footer index (from `INDEX_MAGIC` through its trailing CRC-32,
/// excluding the 16-byte EOF pointer).
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] on magic/CRC/length/offset corruption or [`Error::Unsupported`]
/// for unsupported index version or flags.
pub fn decode_footer_index_body(body: &[u8]) -> Result<FooterIndex> {
    if body.len() < INDEX_HEADER_LEN + 4 {
        return Err(Error::CorruptStream("truncated UZ2I footer index".into()));
    }
    if body[0..4] != INDEX_MAGIC {
        return Err(Error::CorruptStream("invalid UZ2I footer index magic".into()));
    }
    let version = u16::from_le_bytes([body[4], body[5]]);
    if version != INDEX_VERSION {
        return Err(Error::Unsupported(format!(
            "unsupported UZ2I footer index version {version}"
        )));
    }
    let flags = u16::from_le_bytes([body[6], body[7]]);
    if flags != 0 {
        return Err(Error::Unsupported(format!(
            "unsupported UZ2I footer index flags 0x{flags:04x}"
        )));
    }
    let stored_crc = u32::from_le_bytes([
        body[body.len() - 4],
        body[body.len() - 3],
        body[body.len() - 2],
        body[body.len() - 1],
    ]);
    let computed_crc = crc32(&body[..body.len() - 4]);
    if stored_crc != computed_crc {
        return Err(Error::CorruptStream("UZ2I footer index CRC mismatch".into()));
    }

    let total_orig_bytes = u64::from_le_bytes([
        body[8], body[9], body[10], body[11], body[12], body[13], body[14], body[15],
    ]);
    let total_comp_bytes = u64::from_le_bytes([
        body[16], body[17], body[18], body[19], body[20], body[21], body[22], body[23],
    ]);
    let global_crc32 = u32::from_le_bytes([body[24], body[25], body[26], body[27]]);
    let entry_count = u32::from_le_bytes([body[28], body[29], body[30], body[31]]) as usize;

    let entries_bytes = &body[INDEX_HEADER_LEN..body.len() - 4];
    let expected_entries_bytes = entry_count
        .checked_mul(INDEX_ENTRY_LEN)
        .ok_or_else(|| Error::CorruptStream("UZ2I entry count overflow".into()))?;
    if entries_bytes.len() != expected_entries_bytes {
        return Err(Error::CorruptStream(
            "UZ2I footer index entry length mismatch".into(),
        ));
    }

    let mut segments = Vec::new();
    segments
        .try_reserve_exact(entry_count)
        .map_err(|_| Error::CorruptStream("UZ2I footer index allocation failed".into()))?;

    let mut expected_orig_offset = 0u64;
    let mut min_comp_offset = ARCHIVE_HEADER_LEN as u64;
    for chunk in entries_bytes.as_chunks::<INDEX_ENTRY_LEN>().0 {
        let orig_offset = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let comp_offset = u64::from_le_bytes([
            chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14], chunk[15],
        ]);
        let orig_len = u32::from_le_bytes([chunk[16], chunk[17], chunk[18], chunk[19]]);
        let stored_len = u32::from_le_bytes([chunk[20], chunk[21], chunk[22], chunk[23]]);
        let tier = tier_from_u8(chunk[24])?;
        let kind = stream_kind_from_u8(chunk[25])?;
        let seg_flags = chunk[26];
        if (seg_flags & !KNOWN_SEGMENT_FLAGS) != 0 {
            return Err(Error::Unsupported(format!(
                "unsupported segment flags 0x{seg_flags:02x} in footer index"
            )));
        }
        if orig_offset != expected_orig_offset {
            return Err(Error::CorruptStream(
                "non-contiguous segment orig_offset in UZ2I footer index".into(),
            ));
        }
        expected_orig_offset = expected_orig_offset
            .checked_add(u64::from(orig_len))
            .ok_or_else(|| Error::CorruptStream("orig_offset overflow in UZ2I footer index".into()))?;
        if comp_offset < min_comp_offset {
            return Err(Error::CorruptStream(
                "invalid segment comp_offset in UZ2I footer index".into(),
            ));
        }
        min_comp_offset = comp_offset
            .checked_add(MIN_SEGMENT_RECORD_HEAD)
            .and_then(|v| v.checked_add(u64::from(stored_len)))
            .ok_or_else(|| Error::CorruptStream("comp_offset overflow in UZ2I footer index".into()))?;
        segments.push(SegmentSummary {
            orig_offset,
            comp_offset,
            orig_len,
            stored_len,
            tier,
            kind,
            flags: seg_flags,
        });
    }

    if expected_orig_offset != total_orig_bytes {
        return Err(Error::CorruptStream(
            "UZ2I footer index total_orig_bytes does not match segment lengths".into(),
        ));
    }
    let min_total_comp = min_comp_offset
        .checked_add(1 + END_TRAILER_LEN as u64)
        .and_then(|v| v.checked_add(body.len() as u64))
        .and_then(|v| v.checked_add(INDEX_EOF_LEN as u64))
        .ok_or_else(|| {
            Error::CorruptStream("total_comp_bytes overflow in UZ2I footer index".into())
        })?;
    if total_comp_bytes < min_total_comp {
        return Err(Error::CorruptStream(
            "UZ2I footer index segment comp_offset exceeds total_comp_bytes".into(),
        ));
    }

    Ok(FooterIndex {
        total_orig_bytes,
        total_comp_bytes,
        global_crc32,
        segments,
    })
}

/// Decodes a complete `UZ2I` footer index slice (body plus trailing 16-byte EOF pointer),
/// returning `(FooterIndex, index_offset)`.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] if the EOF pointer or body is invalid.
pub fn decode_footer_index(bytes: &[u8]) -> Result<(FooterIndex, u64)> {
    if bytes.len() < INDEX_HEADER_LEN + 4 + INDEX_EOF_LEN {
        return Err(Error::CorruptStream("truncated UZ2I footer index".into()));
    }
    let (body, eof) = bytes.split_at(bytes.len() - INDEX_EOF_LEN);
    let (index_offset, index_len) = parse_index_eof_pointer(eof)?;
    if index_len as usize != body.len() {
        return Err(Error::CorruptStream(
            "UZ2I EOF pointer length does not match index body".into(),
        ));
    }
    let index = decode_footer_index_body(body)?;
    let min_index_offset = match index.segments.last() {
        Some(last) => last
            .comp_offset
            .checked_add(MIN_SEGMENT_RECORD_HEAD)
            .and_then(|v| v.checked_add(u64::from(last.stored_len)))
            .and_then(|v| v.checked_add(1 + END_TRAILER_LEN as u64)),
        None => Some((ARCHIVE_HEADER_LEN + 1 + END_TRAILER_LEN) as u64),
    }
    .ok_or_else(|| Error::CorruptStream("UZ2I index_offset overflow".into()))?;
    if index_offset < min_index_offset {
        return Err(Error::CorruptStream(
            "UZ2I EOF pointer overlaps segment records or trailer".into(),
        ));
    }
    Ok((index, index_offset))
}

pub(crate) fn parse_index_eof_pointer(eof: &[u8]) -> Result<(u64, u32)> {
    if eof.len() != INDEX_EOF_LEN {
        return Err(Error::CorruptStream("truncated UZ2I EOF pointer".into()));
    }
    if eof[12..16] != INDEX_MAGIC {
        return Err(Error::CorruptStream("missing UZ2I EOF trailer magic".into()));
    }
    let index_offset = u64::from_le_bytes([
        eof[0], eof[1], eof[2], eof[3], eof[4], eof[5], eof[6], eof[7],
    ]);
    let index_len = u32::from_le_bytes([eof[8], eof[9], eof[10], eof[11]]);
    Ok((index_offset, index_len))
}

/// Reads and validates a `UZ2I` footer index sequentially from a non-seekable reader, returning
/// the decoded index and the total index bytes consumed (body + EOF pointer).
pub(crate) fn read_footer_index_stream<R: Read>(
    reader: &mut R,
    expected_index_offset: u64,
) -> Result<(FooterIndex, u64)> {
    let mut hdr = [0u8; INDEX_HEADER_LEN];
    read_exact_checked(reader, &mut hdr, "UZ2I footer index header")?;
    if hdr[0..4] != INDEX_MAGIC {
        return Err(Error::CorruptStream("invalid UZ2I footer index magic".into()));
    }
    let entry_count = u32::from_le_bytes([hdr[28], hdr[29], hdr[30], hdr[31]]) as usize;
    let entries_len = entry_count
        .checked_mul(INDEX_ENTRY_LEN)
        .ok_or_else(|| Error::CorruptStream("UZ2I entry count overflow".into()))?;
    let body_len = INDEX_HEADER_LEN
        .checked_add(entries_len)
        .and_then(|v| v.checked_add(4))
        .ok_or_else(|| Error::CorruptStream("UZ2I footer index size overflow".into()))?;
    if body_len > MAX_INDEX_BYTES {
        return Err(Error::CorruptStream(
            "UZ2I footer index exceeds safety limit".into(),
        ));
    }

    let mut body = try_alloc_vec(body_len, "UZ2I footer index body")?;
    body[..INDEX_HEADER_LEN].copy_from_slice(&hdr);
    read_exact_checked(reader, &mut body[INDEX_HEADER_LEN..], "UZ2I footer index entries")?;
    let index = decode_footer_index_body(&body)?;

    let mut eof = [0u8; INDEX_EOF_LEN];
    read_exact_checked(reader, &mut eof, "UZ2I EOF pointer")?;
    let (index_offset, index_len) = parse_index_eof_pointer(&eof)?;
    if index_offset != expected_index_offset || index_len as usize != body_len {
        return Err(Error::CorruptStream(
            "UZ2I EOF pointer offset or length mismatch".into(),
        ));
    }

    let total_index_bytes = (body_len as u64)
        .checked_add(INDEX_EOF_LEN as u64)
        .ok_or_else(|| Error::CorruptStream("UZ2I total size overflow".into()))?;
    Ok((index, total_index_bytes))
}

/// Inspects a seekable `UZv2` archive without decompressing any segment payload.
///
/// Refuses what [`ArchiveReader`] and [`decompress_stream`](crate::decompress_stream) refuse, except for
/// what only decoding shows: a damaged payload or shared dictionary, or a segment that needs more memory
/// than the reader has. So it reads the start of every segment record, also when the `UZ2I` footer index
/// lists them.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`], [`Error::Unsupported`], or [`Error::Io`] if the archive is
/// malformed, unsupported, or unreadable.
pub fn inspect_archive<R: Read + Seek>(reader: &mut R) -> Result<ArchiveInfo> {
    inspect_archive_with_catalog_budget(reader, crate::catalog::DEFAULT_CATALOG_DECODE_BYTES)
}

/// Inspects a seekable `UZv2` archive with an explicit `UZ2D` catalog decode memory budget.
pub fn inspect_archive_with_catalog_budget<R: Read + Seek>(
    reader: &mut R,
    catalog_decode_bytes: usize,
) -> Result<ArchiveInfo> {
    let archive = ArchiveReader::open_with_cache_and_catalog_budget(
        SeekReadAdapter::new(reader)?,
        0,
        catalog_decode_bytes,
    )?;
    archive.check_segment_heads()?;
    Ok(archive.info().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EVENT_BYTES: usize = size_of::<PositionedEvent>();

    /// A descriptor with `count` events of 3 bytes each, the shortest there are.
    fn crafted(count: usize) -> Vec<u8> {
        let mut bytes = vec![StreamKind::Generic as u8, 0, DESC_FLAG_EVENTS];
        put_varint_u64(&mut bytes, count as u64);
        bytes.extend([0, EVENT_TAG_COL_SWITCH, 7].repeat(count));
        bytes
    }

    #[test]
    fn decoded_events_fill_the_limit_exactly_or_are_refused() {
        let mut desc = StreamDescriptor::generic(StreamKind::Markup);
        desc.record_stride = Some(24);
        desc.push_event(0, StreamEvent::RecordStride { stride_bytes: 24 });
        desc.push_event(9, StreamEvent::DocReset { doc_id: 1 });
        desc.push_event(1 << 22, StreamEvent::ColSwitch { col_id: 255 });
        let bytes = encode_stream_descriptor(&desc).unwrap();
        for limit in [3 * EVENT_BYTES, usize::MAX] {
            assert_eq!(decode_stream_descriptor_bounded(&bytes, limit).unwrap(), desc);
        }
        for limit in [3 * EVENT_BYTES - 1, 0] {
            let refused = decode_stream_descriptor_bounded(&bytes, limit);
            assert!(matches!(refused, Err(Error::InvalidInput(_))), "limit {limit}: {refused:?}");
        }
        // Without events there is nothing to charge.
        let bare = StreamDescriptor::generic(StreamKind::Text);
        let bytes = encode_stream_descriptor(&bare).unwrap();
        assert_eq!(decode_stream_descriptor_bounded(&bytes, 0).unwrap(), bare);
    }

    #[test]
    fn default_limit_is_the_same_to_encode_and_to_decode() {
        let mut desc = decode_stream_descriptor(&crafted(MAX_DESC_EVENTS)).unwrap();
        assert_eq!(desc.events.len(), MAX_DESC_EVENTS);
        // Not `assert_eq!`, which would print millions of events.
        assert!(encode_stream_descriptor(&desc).unwrap() == crafted(MAX_DESC_EVENTS));

        desc.events.push(desc.events[0]);
        assert!(matches!(encode_stream_descriptor(&desc), Err(Error::InvalidInput(_))));
        let refused = decode_stream_descriptor(&crafted(MAX_DESC_EVENTS + 1));
        assert!(matches!(refused, Err(Error::InvalidInput(_))));
    }

    /// The longest descriptor a segment may have, full of events, would take 341 MiB. Its events
    /// are not valid, so another error would mean that they were read, and allocated, first.
    #[test]
    fn amplified_descriptors_are_refused_before_they_are_read() {
        let mut segment = vec![0u8; SEGMENT_HEADER_LEN];
        segment[16..18].copy_from_slice(&[Tier::Turbo as u8, 1]);
        segment[20..24].copy_from_slice(&(MAX_DESC_BYTES as u32).to_le_bytes());
        segment.extend([StreamKind::Generic as u8, 0, DESC_FLAG_EVENTS]);
        put_varint_u64(&mut segment, (MAX_DESC_BYTES as u64 - 8) / 3);
        segment.resize(SEGMENT_HEADER_LEN + MAX_DESC_BYTES, 0);
        let refused = read_segment_header(&mut &segment[..], usize::MAX);
        assert!(matches!(refused, Err(Error::InvalidInput(_))), "{refused:?}");

        // A count beyond the bytes that follow, or beyond any memory, stays a corrupt stream.
        for count in [2, u64::MAX / 16 + 1, u64::MAX] {
            let mut short = vec![StreamKind::Generic as u8, 0, DESC_FLAG_EVENTS];
            put_varint_u64(&mut short, count);
            short.extend([0, EVENT_TAG_COL_SWITCH, 7]);
            assert!(matches!(decode_stream_descriptor(&short), Err(Error::CorruptStream(_))));
        }
    }

    /// The transforms stop at 2^22 document resets. Were that raised, this would fail before an
    /// archive is written that cannot be read.
    #[test]
    fn default_limit_holds_every_event_of_the_transforms() {
        let titles = b"<title>".repeat((1 << 22) + 2048);
        // Only the `cm` tiers have events, and most representations leave them out: `ExecCode` tries none.
        let (_, desc) =
            uz_transforms::dag::apply_owned_mt_level(titles, Tier::UltraCm, StreamKind::ExecCode, 1, 4);
        assert_eq!(desc.events.len(), 1 << 22);
        let bytes = encode_stream_descriptor(&desc).unwrap();
        assert!(bytes.len() <= MAX_DESC_BYTES);
        assert!(decode_stream_descriptor(&bytes).unwrap() == desc);
    }
}
