//! `UZ2D` directory archives: a file-aligned `UZv2` stream followed by an EOF directory catalog.
//!
//! # Layout
//!
//! ```text
//! [UZv2 archive: header | segment records | RECORD_END trailer | UZ2I footer index]
//! [UZ2C catalog body | CRC-32]
//! [UZ2D EOF pointer: catalog_offset u64 | catalog_len u32 | "UZ2D"]
//! ```
//!
//! The embedded `UZv2` stream is an ordinary indexed archive of all file bytes concatenated in
//! packing order, so any `UZv2` decoder (including older `uz d`) still decodes it to that
//! concatenation. Its segments never straddle a micro-solid group: small files are grouped by
//! extension into groups of at most [`DEFAULT_MICRO_SOLID_BYTES`], large files are cut into
//! independent spans of at most [`DEFAULT_LARGE_SPAN_BYTES`], so extracting one file decodes only
//! the segment(s) its bytes live in.
//!
//! # Catalog body (`UZ2C`, version 1)
//!
//! ```text
//! magic "UZ2C" | version u16 | flags u16 (0) | entry_count varint
//! entry_count x {
//!   shared_prefix varint | suffix_len varint | suffix bytes   (front-coded path)
//!   kind u8 (0 file, 1 dir) | mode varint | mtime_secs zigzag varint | mtime_nanos varint
//!   file only: size varint | sha256 [32] | span_count varint
//!              span_count x { seg_idx varint | seg_offset varint | length varint }
//! }
//! crc32 u32 (over everything before it)
//! ```
//!
//! Entries are sorted by path (strictly increasing bytes), which rules out duplicates. Paths are
//! normalized relative `/`-separated UTF-8 with no empty, `.` or `..` component, no `\`, `:` or
//! control character. A file's spans must cover exactly `size` bytes as one contiguous range of
//! the logical stream, and file ranges never overlap. Front-coded decoded paths may expand up to
//! 32 times the catalog body length (clamped to a 64 MiB floor and 1 GiB ceiling) against
//! prefix-compression bombs, and total decoded in-memory catalog storage (entry records, file
//! metadata, spans, paths, and stream order) is bounded by a configurable decode byte budget
//! defaulting to [`DEFAULT_CATALOG_DECODE_BYTES`] (`128 MiB`), which callers such as `uz` scale
//! with `--mem` via [`catalog_decode_budget`]. Exceeding the decode budget returns
//! [`Error::InvalidInput`].

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use uz_kernels::crc32::{crc32, crc32_combine, crc32_update};
use uz_kernels::{CorePreference, Error, Result, SpareThreads};

use crate::format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN, ArchiveHeader,
    ArchiveInfo, ArchiveOptions, CONTAINER_VERSION, END_TRAILER_LEN, EndTrailer, FooterIndex,
    INDEX_EOF_LEN, INDEX_HEADER_LEN, SegmentSummary, encode_footer_index, footer_index_encoded_len,
    get_varint_u64, inspect_archive, put_varint_u64, try_alloc_vec, write_archive_header,
    write_end_trailer,
};
use crate::pipeline::{Limits, run_ordered};
use crate::reader::PositionedRead;
use crate::scheduler::{
    CONTENT_CUT_MIN_BYTES, clamp_workers, compress_with, effective_segment_window,
    worker_budget_for_tier,
};

/// Magic of the 16-byte EOF pointer that marks a `UZ2D` directory archive.
pub const CATALOG_EOF_MAGIC: [u8; 4] = *b"UZ2D";
/// Magic at the start of the catalog body.
pub const CATALOG_MAGIC: [u8; 4] = *b"UZ2C";
/// Catalog body version written by this build.
pub const CATALOG_VERSION: u16 = 1;
/// Byte length of the EOF pointer (`catalog_offset u64 | catalog_len u32 | "UZ2D"`).
pub const CATALOG_EOF_LEN: usize = 16;
/// Upper bound on a catalog body accepted by readers (allocation guard).
pub const MAX_CATALOG_BYTES: usize = 256 << 20;
/// Default ceiling on decoded in-memory catalog storage (entry records, file metadata, spans,
/// paths, and stream order combined). Callers can override this per open via
/// [`DirCatalog::decode_with_budget`] or [`crate::ArchiveReader::open_with_catalog_budget`].
pub const DEFAULT_CATALOG_DECODE_BYTES: usize = 128 << 20;
/// Wire-format sentinel ceiling so entry/file indices never collide with [`DIR_FILE_IDX`] (`u32::MAX`).
const MAX_CATALOG_ENTRIES_WIRE: usize = (u32::MAX as usize) - 1;
/// Minimum catalog decode budget derived by [`catalog_decode_budget`].
const MIN_CATALOG_DECODE_BYTES: usize = 16 << 20;

/// Derives a catalog decode memory budget from a caller's total `--mem` ceiling.
///
/// At the default 256 MiB ceiling this returns [`DEFAULT_CATALOG_DECODE_BYTES`] (`128 MiB`);
/// raising `--mem` scales the budget proportionally (e.g. `-m 1024` -> `512 MiB`) while keeping a
/// `16 MiB` floor for small memory ceilings.
pub const fn catalog_decode_budget(max_mem_bytes: usize) -> usize {
    let half = max_mem_bytes / 2;
    if half < MIN_CATALOG_DECODE_BYTES {
        MIN_CATALOG_DECODE_BYTES
    } else {
        half
    }
}
/// Longest accepted entry path, in bytes.
pub const MAX_ENTRY_PATH_BYTES: usize = 4096;
/// Longest accepted path component, in bytes.
pub const MAX_PATH_COMPONENT_BYTES: usize = 255;
/// Default upper bound of one micro-solid group of small files.
pub const DEFAULT_MICRO_SOLID_BYTES: usize = 512 << 10;
/// Default upper bound of one independent span of a large file.
pub const DEFAULT_LARGE_SPAN_BYTES: usize = 4 << 20;

const KIND_FILE: u8 = 0;
const KIND_DIR: u8 = 1;
/// magic + version + flags + one-byte entry count + CRC-32.
const MIN_CATALOG_BODY: usize = 4 + 2 + 2 + 1 + 4;
const MIN_STREAM_LEN: u64 =
    (ARCHIVE_HEADER_LEN + 1 + END_TRAILER_LEN + INDEX_HEADER_LEN + 4 + INDEX_EOF_LEN) as u64;

// SHA-256 lives in `uz-kernels`; its names stay part of this module.
pub use uz_kernels::sha256::{Sha256, sha256, sha256_hex};

// ---------------------------------------------------------------------------------------------
// Entries and paths
// ---------------------------------------------------------------------------------------------

/// One run of an entry's bytes inside one segment of the embedded `UZv2` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntrySpan {
    /// Segment index in [`ArchiveInfo::segments`].
    pub seg_idx: u32,
    /// Start offset inside the decoded segment.
    pub seg_offset: u32,
    /// Byte count (`>= 1`).
    pub len: u32,
}

/// One file or directory of a `UZ2D` catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogEntry {
    /// Normalized relative path with `/` separators.
    pub path: String,
    /// `true` for a directory.
    pub is_dir: bool,
    /// Unix-style permission bits (`0o644`, `0o755`, `0o444` for read-only on Windows...).
    pub mode: u32,
    /// Modification time, seconds since the Unix epoch.
    pub mtime_secs: i64,
    /// Sub-second part of the modification time (`< 1e9`).
    pub mtime_nanos: u32,
    /// File size in bytes (`0` for directories).
    pub size: u64,
    /// SHA-256 of the file bytes (all zero for directories).
    pub sha256: [u8; 32],
    /// Where the bytes live, in logical order.
    pub spans: Vec<EntrySpan>,
    /// Logical offset of the first byte in the embedded stream (derived from `spans`, not stored).
    pub orig_offset: u64,
}

fn mtime_to_filetime(mtime_secs: i64, mtime_nanos: u32) -> Option<u64> {
    const EPOCH_DIFF_SECS: i64 = 11_644_473_600;
    let secs = u64::try_from(mtime_secs.checked_add(EPOCH_DIFF_SECS)?).ok()?;
    secs.checked_mul(10_000_000)?
        .checked_add(u64::from(mtime_nanos / 100))
}

fn mtime_to_system_time(mtime_secs: i64, mtime_nanos: u32) -> Option<SystemTime> {
    let base = if mtime_secs >= 0 {
        UNIX_EPOCH.checked_add(Duration::from_secs(mtime_secs as u64))?
    } else {
        UNIX_EPOCH.checked_sub(Duration::from_secs(mtime_secs.unsigned_abs()))?
    };
    base.checked_add(Duration::from_nanos(u64::from(mtime_nanos)))
}

impl CatalogEntry {
    /// Modification time as a Windows `FILETIME` (100 ns ticks since 1601), if representable.
    pub fn mtime_filetime(&self) -> Option<u64> {
        mtime_to_filetime(self.mtime_secs, self.mtime_nanos)
    }

    /// Modification time as a [`SystemTime`], if representable.
    pub fn mtime(&self) -> Option<SystemTime> {
        mtime_to_system_time(self.mtime_secs, self.mtime_nanos)
    }
}

/// Borrowed view of one file or directory in a [`DirCatalog`], backed by the catalog's compact
/// path and span arenas with zero per-entry heap allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CatalogEntryRef<'a> {
    /// Normalized relative path with `/` separators.
    pub path: &'a str,
    /// `true` for a directory.
    pub is_dir: bool,
    /// Unix-style permission bits (`0o644`, `0o755`, `0o444` for read-only on Windows...).
    pub mode: u32,
    /// Modification time, seconds since the Unix epoch.
    pub mtime_secs: i64,
    /// Sub-second part of the modification time (`< 1e9`).
    pub mtime_nanos: u32,
    /// File size in bytes (`0` for directories).
    pub size: u64,
    /// SHA-256 of the file bytes (all zero for directories).
    pub sha256: [u8; 32],
    /// Where the bytes live, in logical order.
    pub spans: &'a [EntrySpan],
    /// Logical offset of the first byte in the embedded stream (derived from `spans`, not stored).
    pub orig_offset: u64,
}

impl CatalogEntryRef<'_> {
    /// Modification time as a Windows `FILETIME` (100 ns ticks since 1601), if representable.
    pub fn mtime_filetime(&self) -> Option<u64> {
        mtime_to_filetime(self.mtime_secs, self.mtime_nanos)
    }

    /// Modification time as a [`SystemTime`], if representable.
    pub fn mtime(&self) -> Option<SystemTime> {
        mtime_to_system_time(self.mtime_secs, self.mtime_nanos)
    }

    /// Materializes an owned [`CatalogEntry`] copy.
    pub fn to_owned_entry(&self) -> CatalogEntry {
        CatalogEntry {
            path: self.path.to_owned(),
            is_dir: self.is_dir,
            mode: self.mode,
            mtime_secs: self.mtime_secs,
            mtime_nanos: self.mtime_nanos,
            size: self.size,
            sha256: self.sha256,
            spans: self.spans.to_vec(),
            orig_offset: self.orig_offset,
        }
    }
}

impl From<CatalogEntryRef<'_>> for CatalogEntry {
    fn from(entry: CatalogEntryRef<'_>) -> Self {
        entry.to_owned_entry()
    }
}

impl PartialEq<CatalogEntry> for CatalogEntryRef<'_> {
    fn eq(&self, other: &CatalogEntry) -> bool {
        self.path == other.path
            && self.is_dir == other.is_dir
            && self.mode == other.mode
            && self.mtime_secs == other.mtime_secs
            && self.mtime_nanos == other.mtime_nanos
            && self.size == other.size
            && self.sha256 == other.sha256
            && self.spans == other.spans.as_slice()
            && self.orig_offset == other.orig_offset
    }
}

impl PartialEq<CatalogEntryRef<'_>> for CatalogEntry {
    fn eq(&self, other: &CatalogEntryRef<'_>) -> bool {
        other == self
    }
}

/// Checks that `path` is a normalized relative entry path (see the module docs).
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] naming the offending rule.
pub fn validate_entry_path(path: &str) -> Result<()> {
    let bad = |why: &str| Err(Error::CorruptStream(format!("invalid entry path {path:?}: {why}")));
    if path.is_empty() || path.len() > MAX_ENTRY_PATH_BYTES {
        return bad("empty or longer than 4096 bytes");
    }
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return bad("absolute, empty, '.' or '..' component");
        }
        if comp.len() > MAX_PATH_COMPONENT_BYTES {
            return bad("component longer than 255 bytes");
        }
        if comp.chars().any(|c| c == '\\' || c == ':' || c.is_control()) {
            return bad("'\\', ':' or control character");
        }
    }
    Ok(())
}

/// `true` when every component of a valid entry path can be created on Windows as named
/// (no reserved device name, no trailing dot or space, none of `<>"|?*`).
pub fn is_windows_safe_entry_path(path: &str) -> bool {
    path.split('/').all(|comp| {
        let stem = comp.split('.').next().unwrap_or(comp).trim_end().to_ascii_uppercase();
        let port = stem.strip_prefix("COM").or_else(|| stem.strip_prefix("LPT"));
        // Windows reads these superscripts as digits.
        let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
            || matches!(
                port,
                Some("1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³")
            );
        !reserved
            && !comp.ends_with('.')
            && !comp.ends_with(' ')
            && !comp.contains(['<', '>', '"', '|', '?', '*'])
    })
}

/// Validates a relative archive path for Windows-facing consumers (such as 7-Zip) without
/// allocating: rejects empty or overlong paths, leading `/` or `\`, drive/ADS `:`, empty/`.`/`..`
/// components, ASCII control bytes, names that [`is_windows_safe_entry_path`] refuses (reserved
/// devices such as `aux.c`, `<>"|?*`, trailing `.` or space), and nesting deeper than 256 levels.
///
/// # Errors
///
/// Returns a static error reason describing the violated rule.
pub fn validate_relative_path(raw: &str) -> std::result::Result<(), &'static str> {
    if raw.is_empty() || raw.len() > MAX_ENTRY_PATH_BYTES {
        return Err("empty or overlong entry path");
    }
    if raw.starts_with('/') || raw.starts_with('\\') || raw.contains(':') {
        return Err("absolute, UNC, or ADS path rejected");
    }
    let mut depth = 0usize;
    for comp in raw.split(['/', '\\']) {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err("empty, '.', or '..' path component rejected");
        }
        if comp.bytes().any(|b| b < 0x20) {
            return Err("control character in path component rejected");
        }
        if !is_windows_safe_entry_path(comp) {
            return Err("path component that Windows cannot create as named rejected");
        }
        depth += 1;
        if depth > 256 {
            return Err("directory depth exceeds 256 levels");
        }
    }
    Ok(())
}

/// Zero-allocation predicate wrapping [`validate_relative_path`].
pub fn is_valid_relative_path(path: &str) -> bool {
    validate_relative_path(path).is_ok()
}

/// `s` as a listing or a message should print it: the marks that reorder the text around them
/// (U+202A to U+202E, U+2066 to U+2069) show as `\u{202e}`. Printed as it is, U+202E can make a
/// name that ends in `.exe` look like one that ends in `.txt`.
pub fn sanitize_display_path(s: &str) -> Cow<'_, str> {
    let reorders = |c: char| matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}');
    if !s.contains(reorders) {
        return Cow::Borrowed(s);
    }
    let mut shown = String::with_capacity(s.len() + 16);
    for c in s.chars() {
        if reorders(c) {
            shown.extend(c.escape_unicode());
        } else {
            shown.push(c);
        }
    }
    Cow::Owned(shown)
}

/// Normalizes a user-supplied lookup path: `\` becomes `/`, a leading `./` or `/` is dropped.
pub fn normalize_lookup_path(path: &str) -> String {
    let p = path.replace('\\', "/");
    let mut p = p.as_str();
    while let Some(rest) = p.strip_prefix("./") {
        p = rest;
    }
    p.trim_start_matches('/').trim_end_matches('/').to_string()
}

// ---------------------------------------------------------------------------------------------
// Catalog encode / decode
// ---------------------------------------------------------------------------------------------

/// Sentinel `file_idx` marking a directory entry (no [`FileMeta`] slot allocated).
const DIR_FILE_IDX: u32 = u32::MAX;
/// Bit width of the within-chunk byte end offset packed into [`EntryRecord::path_end`].
const PATH_CHUNK_BITS: u32 = 22;
const PATH_CHUNK_MASK: u32 = (1 << PATH_CHUNK_BITS) - 1;
/// Maximum byte length of one chunk in [`PathArena`] (2 MiB, power-of-two, `<= PATH_CHUNK_MASK`).
const PATH_CHUNK_BYTES: usize = 2 << 20;
const MAX_PATH_CHUNKS: usize = 1 << (32 - PATH_CHUNK_BITS);

/// Fixed 24-byte per-entry record stored contiguously inside [`DirCatalog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EntryRecord {
    mtime_secs: i64,
    /// Packed `(chunk_idx << PATH_CHUNK_BITS) | end_in_chunk` into [`DirCatalog::paths`].
    path_end: u32,
    mode: u32,
    mtime_nanos: u32,
    /// Index into [`DirCatalog::files`], or [`DIR_FILE_IDX`] for a directory.
    file_idx: u32,
}

/// Fixed 56-byte metadata stored only for regular files (directories pay 0 bytes).
/// Uses the 4-byte trailing padding after `span_end` for `span_chunk`, keeping the struct at 56 B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileMeta {
    size: u64,
    orig_offset: u64,
    sha256: [u8; 32],
    /// Chunk index inside [`DirCatalog::spans`].
    span_chunk: u32,
    /// Exclusive end index within `span_chunk`.
    span_end: u32,
}

const _: () = assert!(size_of::<EntryRecord>() == 24);
const _: () = assert!(size_of::<FileMeta>() == 56);

/// Fixed chunk length of [`FileArena`] (`32_768 * 56 B = 1.75 MiB`), bounding reallocation spikes
/// to a single chunk even for multi-million-file catalogs.
const FILE_CHUNK_SHIFT: usize = 15;
const FILE_CHUNK_LEN: usize = 1 << FILE_CHUNK_SHIFT;
const FILE_CHUNK_MASK: usize = FILE_CHUNK_LEN - 1;

/// Chunked arena of [`FileMeta`] records with O(1) bit-shift indexing and <= 1.75 MiB realloc cap.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileArena {
    chunks: Vec<Vec<FileMeta>>,
    len: usize,
}

impl FileArena {
    fn new() -> Self {
        Self { chunks: Vec::new(), len: 0 }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, idx: usize) -> &FileMeta {
        &self.chunks[idx >> FILE_CHUNK_SHIFT][idx & FILE_CHUNK_MASK]
    }

    fn last(&self) -> Option<&FileMeta> {
        self.len.checked_sub(1).map(|i| self.get(i))
    }

    fn push(
        &mut self,
        meta: FileMeta,
        max_remaining: usize,
        mem_room: &mut usize,
        over_budget: impl Fn() -> Error,
    ) -> Result<u32> {
        let corrupt = |m: &str| Error::CorruptStream(format!("UZ2D catalog: {m}"));
        let idx = u32::try_from(self.len)
            .ok()
            .filter(|&n| n != DIR_FILE_IDX)
            .ok_or_else(|| corrupt("file count overflow"))?;
        let need_new_chunk = match self.chunks.last() {
            None => true,
            Some(chunk) => chunk.len() >= FILE_CHUNK_LEN,
        };
        if need_new_chunk {
            if let Some(prev) = self.chunks.last_mut()
                && prev.capacity() > prev.len()
            {
                prev.shrink_to_fit();
                let residual = prev
                    .capacity()
                    .saturating_sub(prev.len())
                    .saturating_mul(size_of::<FileMeta>());
                *mem_room = mem_room.checked_sub(residual).ok_or_else(&over_budget)?;
            }
            self.chunks
                .try_reserve(1)
                .map_err(|_| corrupt("allocation failed for file metadata"))?;
            self.chunks.push(Vec::new());
        }
        let chunk = self
            .chunks
            .last_mut()
            .ok_or_else(|| corrupt("allocation failed for file metadata"))?;
        let needed = chunk.len() + 1;
        if chunk.capacity() < needed {
            let remaining_by_mem = *mem_room / size_of::<FileMeta>();
            let max_cap =
                FILE_CHUNK_LEN.min(needed.saturating_add(max_remaining.min(remaining_by_mem)));
            let target = chunk
                .capacity()
                .saturating_mul(2)
                .max(64)
                .max(needed)
                .min(max_cap);
            if chunk.try_reserve_exact(target - chunk.len()).is_err() {
                chunk
                    .try_reserve_exact(1)
                    .map_err(|_| corrupt("allocation failed for file metadata"))?;
            }
        }
        chunk.push(meta);
        self.len += 1;
        Ok(idx)
    }

    fn closed_slack_bytes(&self) -> usize {
        self.chunks.split_last().map_or(0, |(_, closed)| {
            closed
                .iter()
                .map(|c| {
                    c.capacity()
                        .saturating_sub(c.len())
                        .saturating_mul(size_of::<FileMeta>())
                })
                .sum()
        })
    }
}

/// Target chunk length of [`SpanArena`] (`131_072 * 12 B = 1.5 MiB`), bounding reallocation spikes
/// to a single chunk even for multi-million-span catalogs.
const SPAN_CHUNK_TARGET_LEN: usize = 1 << 17;

/// Chunked arena of [`EntrySpan`] runs. Each file's spans sit contiguously inside one chunk so
/// [`CatalogEntryRef::spans`] remains a zero-copy `&[EntrySpan]` slice, while peak realloc overhead
/// stays bounded to at most one 1.5 MiB chunk (or exact single-shot allocation for a file with
/// more than `SPAN_CHUNK_TARGET_LEN` spans).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SpanArena {
    chunks: Vec<Vec<EntrySpan>>,
    len: usize,
}

impl SpanArena {
    fn new() -> Self {
        Self { chunks: Vec::new(), len: 0 }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn reserve_for_file(
        &mut self,
        span_count: usize,
        mem_room: &mut usize,
        over_budget: impl Fn() -> Error,
    ) -> Result<()> {
        let corrupt = |m: &str| Error::CorruptStream(format!("UZ2D catalog: {m}"));
        let need_new_chunk = match self.chunks.last() {
            None => true,
            Some(chunk) => chunk.len().saturating_add(span_count) > SPAN_CHUNK_TARGET_LEN,
        };
        if need_new_chunk {
            // Release unused doubling slack from the chunk being closed so alternating large/small
            // span counts cannot accumulate ~2x uncharged heap overhead across chunks, and charge
            // any residual capacity the allocator retains against the decode budget.
            if let Some(prev) = self.chunks.last_mut()
                && prev.capacity() > prev.len()
            {
                prev.shrink_to_fit();
                let residual = prev
                    .capacity()
                    .saturating_sub(prev.len())
                    .saturating_mul(size_of::<EntrySpan>());
                *mem_room = mem_room.checked_sub(residual).ok_or_else(&over_budget)?;
            }
            if self.chunks.len() >= u32::MAX as usize {
                return Err(corrupt("span arena chunk limit exceeded"));
            }
            self.chunks
                .try_reserve(1)
                .map_err(|_| corrupt("allocation failed for spans"))?;
            self.chunks.push(Vec::new());
        }
        let chunk = self
            .chunks
            .last_mut()
            .ok_or_else(|| corrupt("allocation failed for spans"))?;
        let needed = chunk
            .len()
            .checked_add(span_count)
            .filter(|&n| n <= u32::MAX as usize)
            .ok_or_else(|| corrupt("span count overflow"))?;
        if chunk.capacity() < needed {
            let remaining_span_room = *mem_room / size_of::<EntrySpan>();
            let target = if span_count > SPAN_CHUNK_TARGET_LEN {
                needed
            } else {
                let max_cap = SPAN_CHUNK_TARGET_LEN.min(needed.saturating_add(remaining_span_room));
                chunk
                    .capacity()
                    .saturating_mul(2)
                    .max(64)
                    .max(needed)
                    .min(max_cap)
            };
            if chunk.try_reserve_exact(target - chunk.len()).is_err() {
                chunk
                    .try_reserve_exact(span_count)
                    .map_err(|_| corrupt("allocation failed for spans"))?;
            }
        }
        Ok(())
    }

    fn shrink_active(&mut self) {
        if let Some(last) = self.chunks.last_mut()
            && last.capacity() > last.len()
        {
            last.shrink_to_fit();
        }
    }

    fn closed_slack_bytes(&self) -> usize {
        self.chunks.split_last().map_or(0, |(_, closed)| {
            closed
                .iter()
                .map(|c| {
                    c.capacity()
                        .saturating_sub(c.len())
                        .saturating_mul(size_of::<EntrySpan>())
                })
                .sum()
        })
    }

    fn push(&mut self, span: EntrySpan) {
        if let Some(chunk) = self.chunks.last_mut() {
            chunk.push(span);
            self.len += 1;
        }
    }

    fn active_position(&self) -> (u32, u32) {
        let idx = self.chunks.len() - 1;
        (idx as u32, self.chunks[idx].len() as u32)
    }

    fn slice(&self, chunk_idx: u32, start: u32, end: u32) -> &[EntrySpan] {
        if start == end {
            return &[];
        }
        &self.chunks[chunk_idx as usize][start as usize..end as usize]
    }
}

/// Chunked UTF-8 path arena: stores all entry paths without per-entry heap allocations and caps
/// every single allocation at [`PATH_CHUNK_BYTES`] (2 MiB) so large catalogs never incur massive
/// realloc spikes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PathArena {
    chunks: Vec<String>,
}

impl PathArena {
    fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    fn push(
        &mut self,
        path: &str,
        path_room: usize,
        mem_room: &mut usize,
        over_budget: impl Fn() -> Error,
    ) -> Result<u32> {
        let corrupt = |m: &str| Error::CorruptStream(format!("UZ2D catalog: {m}"));
        let need_new_chunk = match self.chunks.last() {
            None => true,
            Some(chunk) => chunk.len() + path.len() > PATH_CHUNK_BYTES,
        };
        if need_new_chunk {
            if let Some(prev) = self.chunks.last_mut()
                && prev.capacity() > prev.len()
            {
                prev.shrink_to_fit();
                let residual = prev.capacity().saturating_sub(prev.len());
                *mem_room = mem_room.checked_sub(residual).ok_or_else(&over_budget)?;
            }
            if self.chunks.len() >= MAX_PATH_CHUNKS {
                return Err(corrupt("path arena chunk limit exceeded"));
            }
            self.chunks
                .try_reserve(1)
                .map_err(|_| corrupt("allocation failed for the paths"))?;
            self.chunks.push(String::new());
        }
        let chunk_idx = self.chunks.len() - 1;
        let chunk = &mut self.chunks[chunk_idx];
        let needed = chunk.len() + path.len();
        if chunk.capacity() < needed {
            let remaining_room = path_room.min(*mem_room);
            let max_cap = PATH_CHUNK_BYTES.min(needed.saturating_add(remaining_room));
            let target = chunk
                .capacity()
                .saturating_mul(2)
                .max(4096)
                .max(needed)
                .min(max_cap);
            if chunk.try_reserve_exact(target - chunk.len()).is_err() {
                chunk
                    .try_reserve_exact(path.len())
                    .map_err(|_| corrupt("allocation failed for the paths"))?;
            }
        }
        chunk.push_str(path);
        debug_assert!(chunk.len() <= PATH_CHUNK_MASK as usize);
        Ok(((chunk_idx as u32) << PATH_CHUNK_BITS) | (chunk.len() as u32))
    }

    fn get(&self, entries: &[EntryRecord], index: usize) -> &str {
        let cur = entries[index].path_end;
        let chunk = (cur >> PATH_CHUNK_BITS) as usize;
        let end = (cur & PATH_CHUNK_MASK) as usize;
        let start = if index == 0 {
            0
        } else {
            let prev = entries[index - 1].path_end;
            if (prev >> PATH_CHUNK_BITS) as usize == chunk {
                (prev & PATH_CHUNK_MASK) as usize
            } else {
                0
            }
        };
        &self.chunks[chunk][start..end]
    }

    fn total_bytes(&self) -> usize {
        self.chunks.iter().map(String::len).sum()
    }

    fn closed_slack_bytes(&self) -> usize {
        self.chunks.split_last().map_or(0, |(_, closed)| {
            closed
                .iter()
                .map(|c| c.capacity().saturating_sub(c.len()))
                .sum()
        })
    }
}

fn binary_search_entries(
    entries: &[EntryRecord],
    paths: &PathArena,
    needle: &str,
) -> std::result::Result<usize, usize> {
    let mut lo = 0usize;
    let mut hi = entries.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match paths.get(entries, mid).cmp(needle) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Ok(mid),
        }
    }
    Err(lo)
}

/// Borrowed random-access view over the entries of a [`DirCatalog`].
#[derive(Debug, Clone, Copy)]
pub struct CatalogEntries<'a> {
    catalog: Option<&'a DirCatalog>,
}

impl<'a> CatalogEntries<'a> {
    /// Empty entry view (used for single-stream archives without a catalog).
    pub const fn empty() -> Self {
        Self { catalog: None }
    }

    /// Number of entries in the catalog.
    pub fn len(&self) -> usize {
        self.catalog.map_or(0, DirCatalog::len)
    }

    /// `true` when the catalog has no entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Entry at `index`, if in bounds.
    pub fn get(&self, index: usize) -> Option<CatalogEntryRef<'a>> {
        self.catalog?.get(index)
    }

    /// Iterator over all entries in sorted path order.
    pub fn iter(&self) -> CatalogEntryIter<'a> {
        CatalogEntryIter {
            catalog: self.catalog,
            front: 0,
            back: self.len(),
        }
    }

    /// Materializes owned [`CatalogEntry`] values (primarily for tests and re-encoding).
    pub fn to_vec(&self) -> Vec<CatalogEntry> {
        self.iter().map(|e| e.to_owned_entry()).collect()
    }
}

impl<'a> IntoIterator for CatalogEntries<'a> {
    type Item = CatalogEntryRef<'a>;
    type IntoIter = CatalogEntryIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &CatalogEntries<'a> {
    type Item = CatalogEntryRef<'a>;
    type IntoIter = CatalogEntryIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Double-ended, exact-size iterator over [`CatalogEntryRef`] values of a [`DirCatalog`].
#[derive(Debug, Clone)]
pub struct CatalogEntryIter<'a> {
    catalog: Option<&'a DirCatalog>,
    front: usize,
    back: usize,
}

impl<'a> Iterator for CatalogEntryIter<'a> {
    type Item = CatalogEntryRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        let idx = self.front;
        self.front += 1;
        self.catalog?.get(idx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }
}

impl DoubleEndedIterator for CatalogEntryIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front >= self.back {
            return None;
        }
        self.back -= 1;
        self.catalog?.get(self.back)
    }
}

impl ExactSizeIterator for CatalogEntryIter<'_> {}
impl std::iter::FusedIterator for CatalogEntryIter<'_> {}

/// Decoded, validated `UZ2D` catalog backed by compact contiguous/chunked arenas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirCatalog {
    entries: Vec<EntryRecord>,
    files: FileArena,
    spans: SpanArena,
    paths: PathArena,
    /// Indices of non-empty files sorted by `orig_offset` (their ranges never overlap).
    stream_order: Vec<u32>,
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

fn varint_u32(src: &[u8], pos: &mut usize, what: &str) -> Result<u32> {
    let v = get_varint_u64(src, pos, what)?;
    u32::try_from(v).map_err(|_| Error::CorruptStream(format!("{what} exceeds u32")))
}

/// Checks the start of a catalog body: its magic, version and flags. The caller checked its length.
fn check_catalog_head(body: &[u8]) -> Result<()> {
    if body[..4] != CATALOG_MAGIC {
        return Err(Error::CorruptStream("UZ2D catalog: bad magic".into()));
    }
    let version = u16::from_le_bytes([body[4], body[5]]);
    if version != CATALOG_VERSION {
        return Err(Error::Unsupported(format!("UZ2D catalog version {version}")));
    }
    let flags = u16::from_le_bytes([body[6], body[7]]);
    if flags != 0 {
        return Err(Error::Unsupported(format!("UZ2D catalog flags 0x{flags:04x}")));
    }
    Ok(())
}

/// Most bytes that all the paths of a catalog of `body_len` bytes may take. The catalog leaves out
/// what a path shares with the one before, so 8 bytes of it can stand for 4 KiB in memory.
fn path_bytes_limit(body_len: usize) -> usize {
    body_len.saturating_mul(32).clamp(64 << 20, 1 << 30)
}

impl DirCatalog {
    /// Number of entries in the catalog.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when the catalog has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entry at `index`, if in bounds.
    pub fn get(&self, index: usize) -> Option<CatalogEntryRef<'_>> {
        let rec = self.entries.get(index)?;
        let path = self.paths.get(&self.entries, index);
        if rec.file_idx == DIR_FILE_IDX {
            Some(CatalogEntryRef {
                path,
                is_dir: true,
                mode: rec.mode,
                mtime_secs: rec.mtime_secs,
                mtime_nanos: rec.mtime_nanos,
                size: 0,
                sha256: [0; 32],
                spans: &[],
                orig_offset: 0,
            })
        } else {
            let fi = rec.file_idx as usize;
            let meta = self.files.get(fi);
            let span_start = if fi == 0 {
                0
            } else {
                let prev = self.files.get(fi - 1);
                if prev.span_chunk == meta.span_chunk { prev.span_end } else { 0 }
            };
            Some(CatalogEntryRef {
                path,
                is_dir: false,
                mode: rec.mode,
                mtime_secs: rec.mtime_secs,
                mtime_nanos: rec.mtime_nanos,
                size: meta.size,
                sha256: meta.sha256,
                spans: self.spans.slice(meta.span_chunk, span_start, meta.span_end),
                orig_offset: meta.orig_offset,
            })
        }
    }

    /// Borrowed view over entries sorted by path.
    pub fn entries(&self) -> CatalogEntries<'_> {
        CatalogEntries { catalog: Some(self) }
    }

    /// Iterator over entries sorted by path.
    pub fn iter(&self) -> CatalogEntryIter<'_> {
        self.entries().iter()
    }

    /// Indices of non-empty files in stream order.
    pub fn stream_order(&self) -> &[u32] {
        &self.stream_order
    }

    /// Logical byte footprint of the decoded catalog's compact storage (including any residual
    /// closed-chunk slack left behind by the allocator after `shrink_to_fit`).
    pub fn decoded_bytes(&self) -> usize {
        self.entries.len() * size_of::<EntryRecord>()
            + self.files.len() * size_of::<FileMeta>()
            + self.files.closed_slack_bytes()
            + self.spans.len() * size_of::<EntrySpan>()
            + self.spans.closed_slack_bytes()
            + self.paths.total_bytes()
            + self.paths.closed_slack_bytes()
            + self.stream_order.len() * size_of::<u32>()
    }

    /// Index of the entry at `path` (exact normalized path; see [`normalize_lookup_path`]).
    pub fn find(&self, path: &str) -> Option<usize> {
        binary_search_entries(&self.entries, &self.paths, path).ok()
    }

    /// Serializes `entries` (sorted by path, spans filled in) into a catalog body with CRC-32.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if paths are invalid, unsorted, duplicated, exceed
    /// [`MAX_CATALOG_BYTES`] on the wire, or expand beyond the front-coding path limit.
    pub fn encode(entries: &[CatalogEntry]) -> Result<Vec<u8>> {
        if entries.len() > MAX_CATALOG_ENTRIES_WIRE {
            return Err(Error::InvalidInput(format!(
                "catalog has {} entries, exceeding the {MAX_CATALOG_ENTRIES_WIRE} wire limit",
                entries.len()
            )));
        }
        let mut out = Vec::with_capacity(64 + entries.len().min(65_536) * 64);
        out.extend_from_slice(&CATALOG_MAGIC);
        out.extend_from_slice(&CATALOG_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        put_varint_u64(&mut out, entries.len() as u64);
        let mut prev: &str = "";
        let mut path_bytes = 0usize;
        for (i, e) in entries.iter().enumerate() {
            validate_entry_path(&e.path).map_err(|err| Error::InvalidInput(err.to_string()))?;
            if i > 0 && e.path.as_str() <= prev {
                return Err(Error::InvalidInput(format!(
                    "catalog entries not strictly sorted at {:?}",
                    e.path
                )));
            }
            let shared = prev
                .bytes()
                .zip(e.path.bytes())
                .take_while(|(a, b)| a == b)
                .count();
            let suffix = &e.path.as_bytes()[shared..];
            put_varint_u64(&mut out, shared as u64);
            put_varint_u64(&mut out, suffix.len() as u64);
            out.extend_from_slice(suffix);
            out.push(if e.is_dir { KIND_DIR } else { KIND_FILE });
            put_varint_u64(&mut out, u64::from(e.mode));
            put_varint_u64(&mut out, zigzag(e.mtime_secs));
            put_varint_u64(&mut out, u64::from(e.mtime_nanos));
            if !e.is_dir {
                put_varint_u64(&mut out, e.size);
                out.extend_from_slice(&e.sha256);
                put_varint_u64(&mut out, e.spans.len() as u64);
                for s in &e.spans {
                    put_varint_u64(&mut out, u64::from(s.seg_idx));
                    put_varint_u64(&mut out, u64::from(s.seg_offset));
                    put_varint_u64(&mut out, u64::from(s.len));
                }
            }
            if out.len() + 4 > MAX_CATALOG_BYTES {
                return Err(Error::InvalidInput(format!(
                    "catalog exceeds {MAX_CATALOG_BYTES}-byte limit"
                )));
            }
            prev = &e.path;
            path_bytes = path_bytes.saturating_add(e.path.len());
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        if path_bytes > path_bytes_limit(out.len()) {
            return Err(Error::InvalidInput(format!(
                "the paths take {path_bytes} bytes, too much for one catalog"
            )));
        }
        Ok(out)
    }

    /// Decodes and validates a catalog body against the segments of the embedded stream using the
    /// default [`DEFAULT_CATALOG_DECODE_BYTES`] (`128 MiB`) decoded-memory budget.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the decoded catalog exceeds
    /// [`DEFAULT_CATALOG_DECODE_BYTES`] (call [`Self::decode_with_budget`] with a higher budget),
    /// [`Error::CorruptStream`] on CRC mismatch, truncation, invalid or duplicate paths,
    /// allocation failure, paths that take too much memory for the size of the body, a file nested
    /// under a file, overflow, out-of-bounds or non-contiguous spans, or overlapping files;
    /// [`Error::Unsupported`] for an unknown version or flags.
    pub fn decode(body: &[u8], segments: &[SegmentSummary]) -> Result<Self> {
        Self::decode_with_budget(body, segments, DEFAULT_CATALOG_DECODE_BYTES)
    }

    /// Decodes and validates a catalog body with an explicit decoded-memory ceiling
    /// (`max_decode_bytes`, covering entry records, file metadata, spans, paths, and stream order).
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if the decoded catalog exceeds `max_decode_bytes`;
    /// [`Error::CorruptStream`] on malformed wire data, front-coding path bombs, or fallible
    /// allocation failure; [`Error::Unsupported`] for an unknown version or flags.
    pub fn decode_with_budget(
        body: &[u8],
        segments: &[SegmentSummary],
        max_decode_bytes: usize,
    ) -> Result<Self> {
        let corrupt = |m: &str| Error::CorruptStream(format!("UZ2D catalog: {m}"));
        let over_budget = || {
            Error::InvalidInput(format!(
                "UZ2D catalog decoded size exceeds the {max_decode_bytes}-byte memory budget (raise --mem to open)"
            ))
        };
        if body.len() < MIN_CATALOG_BODY || body.len() > MAX_CATALOG_BYTES {
            return Err(corrupt("bad body length"));
        }
        check_catalog_head(body)?;
        let (data, crc_bytes) = body.split_at(body.len() - 4);
        let stored = u32::from_le_bytes([crc_bytes[0], crc_bytes[1], crc_bytes[2], crc_bytes[3]]);
        if crc32(data) != stored {
            return Err(corrupt("CRC mismatch"));
        }

        let mut pos = 8usize;
        let count = get_varint_u64(data, &mut pos, "UZ2D entry count")?;
        // Every entry takes at least 6 bytes, which bounds the allocation below.
        if count > (data.len() / 6) as u64 {
            return Err(corrupt("entry count exceeds body size"));
        }
        if count > MAX_CATALOG_ENTRIES_WIRE as u64 {
            return Err(corrupt("entry count exceeds maximum"));
        }
        let count = count as usize;

        let mut mem_room = max_decode_bytes;
        let entries_bytes = count
            .checked_mul(size_of::<EntryRecord>())
            .ok_or_else(over_budget)?;
        mem_room = mem_room.checked_sub(entries_bytes).ok_or_else(over_budget)?;

        let mut entries: Vec<EntryRecord> = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| corrupt("allocation failed for the entries"))?;
        let mut files = FileArena::new();
        let mut spans = SpanArena::new();
        let mut paths = PathArena::new();
        let mut path_room = path_bytes_limit(body.len());
        let mut non_empty_files = 0usize;
        let mut path_buf = [0u8; MAX_ENTRY_PATH_BYTES];

        for i in 0..count {
            let shared = get_varint_u64(data, &mut pos, "UZ2D path prefix")?;
            let suffix_len = get_varint_u64(data, &mut pos, "UZ2D path suffix")?;
            let prev_path = if i == 0 { "" } else { paths.get(&entries, i - 1) };
            if shared > prev_path.len() as u64
                || suffix_len > MAX_ENTRY_PATH_BYTES as u64
                || shared + suffix_len > MAX_ENTRY_PATH_BYTES as u64
            {
                return Err(corrupt("path prefix/suffix out of range"));
            }
            let end = pos
                .checked_add(suffix_len as usize)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| corrupt("truncated path"))?;
            let (shared, path_len) = (shared as usize, (shared + suffix_len) as usize);
            path_room = path_room
                .checked_sub(path_len)
                .ok_or_else(|| corrupt("paths too long for its size"))?;
            mem_room = mem_room.checked_sub(path_len).ok_or_else(over_budget)?;

            path_buf[..shared].copy_from_slice(&prev_path.as_bytes()[..shared]);
            path_buf[shared..path_len].copy_from_slice(&data[pos..end]);
            pos = end;
            let path = std::str::from_utf8(&path_buf[..path_len])
                .map_err(|_| corrupt("path is not UTF-8"))?;
            validate_entry_path(path)?;
            if i > 0 && path <= prev_path {
                return Err(corrupt("entries not strictly sorted (duplicate path?)"));
            }
            // An ancestor sorts before its descendants, and must not be a file. The ones shared with
            // the path before were checked there, and a longer one would sort after that path: only
            // the one that ends where the two paths part is left.
            let (before, now) = (prev_path.as_bytes(), path.as_bytes());
            let more = before[shared..].iter().zip(&now[shared..]).take_while(|(a, b)| a == b);
            let common = shared + more.count();
            if now.get(common) == Some(&b'/')
                && let Ok(j) = binary_search_entries(&entries, &paths, &path[..common])
                && entries[j].file_idx != DIR_FILE_IDX
            {
                return Err(corrupt("entry nested under a file"));
            }

            let kind = *data.get(pos).ok_or_else(|| corrupt("truncated entry"))?;
            pos += 1;
            let is_dir = match kind {
                KIND_FILE => false,
                KIND_DIR => true,
                _ => return Err(corrupt("unknown entry kind")),
            };
            let mode = varint_u32(data, &mut pos, "UZ2D mode")?;
            let mtime_secs = unzigzag(get_varint_u64(data, &mut pos, "UZ2D mtime")?);
            let mtime_nanos = varint_u32(data, &mut pos, "UZ2D mtime nanos")?;
            if mtime_nanos >= 1_000_000_000 {
                return Err(corrupt("mtime nanoseconds out of range"));
            }

            let file_idx = if is_dir {
                DIR_FILE_IDX
            } else {
                mem_room = mem_room
                    .checked_sub(size_of::<FileMeta>())
                    .ok_or_else(over_budget)?;
                let size = get_varint_u64(data, &mut pos, "UZ2D size")?;
                if size > 0 {
                    mem_room = mem_room
                        .checked_sub(size_of::<u32>())
                        .ok_or_else(over_budget)?;
                    non_empty_files += 1;
                }
                let sha_end = pos
                    .checked_add(32)
                    .filter(|&e| e <= data.len())
                    .ok_or_else(|| corrupt("truncated SHA-256"))?;
                let mut digest = [0u8; 32];
                digest.copy_from_slice(&data[pos..sha_end]);
                pos = sha_end;
                let span_count = get_varint_u64(data, &mut pos, "UZ2D span count")?;
                if span_count > segments.len() as u64 {
                    return Err(corrupt("more spans than segments"));
                }
                let span_count_usize = usize::try_from(span_count)
                    .map_err(|_| corrupt("span count overflow"))?;
                let span_bytes = span_count_usize
                    .checked_mul(size_of::<EntrySpan>())
                    .ok_or_else(over_budget)?;
                mem_room = mem_room.checked_sub(span_bytes).ok_or_else(over_budget)?;
                spans
                    .len()
                    .checked_add(span_count_usize)
                    .ok_or_else(|| corrupt("span count overflow"))?;
                if span_count_usize > 0 {
                    spans.reserve_for_file(span_count_usize, &mut mem_room, over_budget)?;
                }

                let mut covered = 0u64;
                let mut orig_offset = 0u64;
                let mut next_logical: Option<u64> = None;
                for _ in 0..span_count_usize {
                    let span = EntrySpan {
                        seg_idx: varint_u32(data, &mut pos, "UZ2D span segment")?,
                        seg_offset: varint_u32(data, &mut pos, "UZ2D span offset")?,
                        len: varint_u32(data, &mut pos, "UZ2D span length")?,
                    };
                    let seg = segments
                        .get(span.seg_idx as usize)
                        .ok_or_else(|| corrupt("span segment index out of bounds"))?;
                    let span_end = u64::from(span.seg_offset) + u64::from(span.len);
                    if span.len == 0 || span_end > u64::from(seg.orig_len) {
                        return Err(corrupt("span outside its segment"));
                    }
                    let logical = seg
                        .orig_offset
                        .checked_add(u64::from(span.seg_offset))
                        .ok_or_else(|| corrupt("span offset overflow"))?;
                    match next_logical {
                        None => orig_offset = logical,
                        Some(expected) if expected == logical => {}
                        Some(_) => return Err(corrupt("non-contiguous spans")),
                    }
                    next_logical = Some(logical + u64::from(span.len));
                    covered = covered
                        .checked_add(u64::from(span.len))
                        .ok_or_else(|| corrupt("span length overflow"))?;
                    spans.push(span);
                }
                if covered != size {
                    return Err(corrupt("spans do not cover the file size"));
                }

                let (span_chunk, span_end) = if span_count_usize == 0 {
                    files.last().map_or((0, 0), |prev| (prev.span_chunk, prev.span_end))
                } else {
                    spans.active_position()
                };
                let max_remaining_files = count - i - 1;
                files.push(
                    FileMeta {
                        size,
                        orig_offset,
                        sha256: digest,
                        span_chunk,
                        span_end,
                    },
                    max_remaining_files,
                    &mut mem_room,
                    over_budget,
                )?
            };

            let path_end = paths.push(path, path_room, &mut mem_room, over_budget)?;
            entries.push(EntryRecord {
                mtime_secs,
                path_end,
                mode,
                mtime_nanos,
                file_idx,
            });
        }
        if pos != data.len() {
            return Err(corrupt("trailing bytes after the last entry"));
        }

        spans.shrink_active();

        let mut stream_order: Vec<u32> = Vec::new();
        stream_order
            .try_reserve_exact(non_empty_files)
            .map_err(|_| corrupt("allocation failed for stream order"))?;
        for (i, rec) in entries.iter().enumerate() {
            if rec.file_idx != DIR_FILE_IDX && files.get(rec.file_idx as usize).size > 0 {
                stream_order.push(i as u32);
            }
        }
        stream_order.sort_unstable_by_key(|&i| {
            files.get(entries[i as usize].file_idx as usize).orig_offset
        });
        for pair in stream_order.windows(2) {
            let a = files.get(entries[pair[0] as usize].file_idx as usize);
            let b = files.get(entries[pair[1] as usize].file_idx as usize);
            if a.orig_offset + a.size > b.orig_offset {
                return Err(corrupt("overlapping file ranges"));
            }
        }
        Ok(Self {
            entries,
            files,
            spans,
            paths,
            stream_order,
        })
    }
}

/// Builds the 16-byte EOF pointer.
pub fn encode_catalog_eof(catalog_offset: u64, catalog_len: u32) -> [u8; CATALOG_EOF_LEN] {
    let mut eof = [0u8; CATALOG_EOF_LEN];
    eof[..8].copy_from_slice(&catalog_offset.to_le_bytes());
    eof[8..12].copy_from_slice(&catalog_len.to_le_bytes());
    eof[12..].copy_from_slice(&CATALOG_EOF_MAGIC);
    eof
}

/// Parses the EOF pointer of a `file_len`-byte archive into `(catalog_offset, catalog_len)`.
pub(crate) fn parse_catalog_eof(eof: &[u8], file_len: u64) -> Result<(u64, u32)> {
    let missing = || Error::CorruptStream("missing UZ2D EOF pointer".into());
    let (offset, rest) = eof.split_first_chunk().ok_or_else(missing)?;
    let (len, magic) = rest.split_first_chunk().ok_or_else(missing)?;
    if magic != CATALOG_EOF_MAGIC {
        return Err(missing());
    }
    let (offset, len) = (u64::from_le_bytes(*offset), u32::from_le_bytes(*len));
    if (len as usize) < MIN_CATALOG_BODY || len as usize > MAX_CATALOG_BYTES {
        return Err(Error::CorruptStream("UZ2D catalog length out of range".into()));
    }
    let end = offset
        .checked_add(u64::from(len))
        .and_then(|v| v.checked_add(CATALOG_EOF_LEN as u64));
    if offset < MIN_STREAM_LEN || end != Some(file_len) {
        return Err(Error::CorruptStream(
            "UZ2D EOF pointer points outside archive bounds".into(),
        ));
    }
    Ok((offset, len))
}

/// Reads `reader` to its end, after the `stream_len` bytes of an archive that a sequential decoder has
/// read. Nothing may follow them, unless the stream has an index: then a whole catalog may.
///
/// Takes little memory, whatever follows. So it checks the head, the length and the CRC-32 of the
/// catalog, and its EOF pointer, but not the entries: [`DirCatalog::decode`] does.
pub(crate) fn expect_archive_end<R: Read>(reader: &mut R, stream_len: u64, has_index: bool) -> Result<()> {
    const SHORTEST: usize = MIN_CATALOG_BODY + CATALOG_EOF_LEN;
    let unexpected = || Error::CorruptStream("unexpected bytes after the end of the archive".into());
    let mut unread = Vec::new();
    let mut len = reader.by_ref().take(SHORTEST as u64).read_to_end(&mut unread)?;
    if len == 0 {
        return Ok(());
    }
    if !has_index || len < SHORTEST {
        return Err(unexpected());
    }
    check_catalog_head(&unread)?;

    // The end may come after any byte, so what may be the CRC-32 and the EOF pointer waits.
    let mut crc = 0;
    loop {
        let body = unread.len() - (4 + CATALOG_EOF_LEN);
        crc = crc32_update(crc, &unread[..body]);
        unread.drain(..body);
        let more = reader.by_ref().take(64 << 10).read_to_end(&mut unread)?;
        if more == 0 {
            break;
        }
        len += more;
        if len > MAX_CATALOG_BYTES + CATALOG_EOF_LEN {
            return Err(unexpected());
        }
    }
    let (stored_crc, eof) = unread.split_at(4);
    let (offset, _) = parse_catalog_eof(eof, stream_len.saturating_add(len as u64))?;
    if offset != stream_len {
        return Err(unexpected());
    }
    if stored_crc != crc.to_le_bytes() {
        return Err(Error::CorruptStream("UZ2D catalog: CRC mismatch".into()));
    }
    Ok(())
}

fn tail_has_catalog_magic(tail: &[u8]) -> bool {
    tail.len() == CATALOG_EOF_LEN && tail[12..] == CATALOG_EOF_MAGIC
}

/// Probes a positioned source for a `UZ2D` catalog. Returns `(catalog_offset, body)` when the
/// archive header flags an index and the tail carries the `UZ2D` pointer, `None` otherwise.
/// `whole` is the full archive when the caller already prefetched it.
pub(crate) fn probe_catalog<R: PositionedRead + ?Sized>(
    reader: &R,
    file_len: u64,
    whole: Option<&[u8]>,
) -> Result<Option<(u64, Vec<u8>)>> {
    if file_len < MIN_STREAM_LEN + (MIN_CATALOG_BODY + CATALOG_EOF_LEN) as u64 {
        return Ok(None);
    }
    let read = |off: u64, dst: &mut [u8]| -> Result<()> {
        match whole {
            Some(buf) => {
                dst.copy_from_slice(&buf[off as usize..off as usize + dst.len()]);
                Ok(())
            }
            None => reader.read_exact_at(off, dst),
        }
    };
    let mut eof = [0u8; CATALOG_EOF_LEN];
    read(file_len - CATALOG_EOF_LEN as u64, &mut eof)?;
    if !tail_has_catalog_magic(&eof) {
        return Ok(None);
    }
    let mut head = [0u8; ARCHIVE_HEADER_LEN];
    read(0, &mut head)?;
    let flags = u16::from_le_bytes([head[6], head[7]]);
    if (flags & ARCHIVE_FLAG_HAS_INDEX) == 0 {
        // Unindexed archives end with their trailer CRC, which may spell "UZ2D" by chance.
        return Ok(None);
    }
    let (offset, len) = parse_catalog_eof(&eof, file_len)?;
    let mut body = try_alloc_vec(len as usize, "UZ2D catalog")?;
    read(offset, &mut body)?;
    Ok(Some((offset, body)))
}

// ---------------------------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------------------------

/// Where a packed file's bytes come from.
#[derive(Debug, Clone)]
pub enum PackSource {
    /// No bytes (directories, empty files).
    Empty,
    /// In-memory bytes.
    Bytes(Arc<[u8]>),
    /// A file on disk, read when its group is packed.
    File(PathBuf),
    /// A file that [`collect_directory`] found. Packing fails if another one took its place.
    Scanned(PathBuf, FileIdentity),
}

/// Tells a file from another one that takes its place, a link included.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileIdentity {
    #[cfg(unix)]
    device_and_inode: (u64, u64),
    /// The standard library only gives the number of a file on Unix.
    #[cfg(not(unix))]
    created: Option<SystemTime>,
}

impl FileIdentity {
    fn of(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            #[cfg(unix)]
            device_and_inode: (meta.dev(), meta.ino()),
            #[cfg(not(unix))]
            created: meta.created().ok(),
        }
    }
}

/// One entry to pack.
#[derive(Debug, Clone)]
pub struct PackInput {
    /// Normalized relative path (`/`-separated).
    pub path: String,
    /// `true` for a directory.
    pub is_dir: bool,
    /// Unix-style permission bits.
    pub mode: u32,
    /// Modification time, seconds since the Unix epoch.
    pub mtime_secs: i64,
    /// Sub-second part of the modification time.
    pub mtime_nanos: u32,
    /// Expected size; packing fails if the source holds a different number of bytes.
    pub size: u64,
    /// Byte source.
    pub source: PackSource,
}

impl PackInput {
    /// An in-memory file with mode `0o644` and mtime 0.
    pub fn bytes(path: &str, data: &[u8]) -> Self {
        Self {
            path: path.into(),
            is_dir: false,
            mode: 0o644,
            mtime_secs: 0,
            mtime_nanos: 0,
            size: data.len() as u64,
            source: if data.is_empty() {
                PackSource::Empty
            } else {
                PackSource::Bytes(Arc::from(data))
            },
        }
    }

    /// A directory with mode `0o755` and mtime 0.
    pub fn dir(path: &str) -> Self {
        Self {
            path: path.into(),
            is_dir: true,
            mode: 0o755,
            mtime_secs: 0,
            mtime_nanos: 0,
            size: 0,
            source: PackSource::Empty,
        }
    }
}

/// Options for [`pack_directory`] / [`pack_inputs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirPackOptions {
    /// Codec options of the embedded stream (`write_index` is forced on).
    pub archive: ArchiveOptions,
    /// Upper bound of one micro-solid group of small files.
    pub micro_solid_bytes: usize,
    /// Upper bound of one independent span of a large file.
    pub large_span_bytes: usize,
}

impl Default for DirPackOptions {
    fn default() -> Self {
        Self {
            archive: ArchiveOptions::default(),
            micro_solid_bytes: DEFAULT_MICRO_SOLID_BYTES,
            large_span_bytes: DEFAULT_LARGE_SPAN_BYTES,
        }
    }
}

/// Summary of a packed `UZ2D` archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirPackReport {
    /// Metadata of the embedded `UZv2` stream.
    pub stream: ArchiveInfo,
    /// Total archive bytes written (stream + catalog + EOF pointer).
    pub archive_bytes: u64,
    /// Catalog body bytes (with CRC).
    pub catalog_bytes: u64,
    /// Regular files packed.
    pub files: usize,
    /// Directories packed.
    pub dirs: usize,
    /// Independent pieces (micro-solid groups + large spans) compressed.
    pub pieces: usize,
    /// Symlinks and special files skipped by [`pack_directory`].
    pub skipped: usize,
}

struct PieceItem {
    entry: usize,
    file_offset: u64,
    len: usize,
}

struct Piece {
    items: Vec<PieceItem>,
    len: usize,
}

struct RawSegment {
    record: Vec<u8>,
    orig_len: u32,
    stored_len: u32,
    tier: uz_kernels::Tier,
    kind: uz_kernels::StreamKind,
    flags: u8,
}

/// A piece as its own `UZv2` stream coded it.
struct CodedPiece {
    /// Segment window in the header of that stream.
    seg_bytes: u32,
    /// CRC-32 of the raw bytes.
    crc32: u32,
    segments: Vec<RawSegment>,
}

fn plan_pieces(inputs: &[PackInput], micro: usize, large: usize) -> Vec<Piece> {
    let ext_key = |p: &str| {
        Path::new(p)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
    };
    let mut small: Vec<usize> = Vec::new();
    let mut big: Vec<usize> = Vec::new();
    for (i, e) in inputs.iter().enumerate() {
        if e.is_dir || e.size == 0 {
            continue;
        }
        if e.size <= micro as u64 {
            small.push(i);
        } else {
            big.push(i);
        }
    }
    small.sort_by_cached_key(|&i| (ext_key(&inputs[i].path), inputs[i].path.clone()));

    let mut pieces = Vec::new();
    let mut cur = Piece {
        items: Vec::new(),
        len: 0,
    };
    for i in small {
        let len = inputs[i].size as usize;
        if cur.len > 0 && cur.len + len > micro {
            pieces.push(std::mem::replace(
                &mut cur,
                Piece {
                    items: Vec::new(),
                    len: 0,
                },
            ));
        }
        cur.items.push(PieceItem {
            entry: i,
            file_offset: 0,
            len,
        });
        cur.len += len;
    }
    if cur.len > 0 {
        pieces.push(cur);
    }
    for i in big {
        let size = inputs[i].size;
        let mut off = 0u64;
        while off < size {
            let len = (size - off).min(large as u64) as usize;
            pieces.push(Piece {
                items: vec![PieceItem {
                    entry: i,
                    file_offset: off,
                    len,
                }],
                len,
            });
            off += len as u64;
        }
    }
    pieces
}

/// Appends `len` bytes of `input` starting at `offset` to `out`, failing if the source does not
/// hold exactly `input.size` bytes.
fn read_input_range(input: &PackInput, offset: u64, len: usize, out: &mut Vec<u8>) -> Result<()> {
    let changed = || {
        Error::InvalidInput(format!(
            "'{}' changed size during packing (expected {} bytes)",
            input.path, input.size
        ))
    };
    match &input.source {
        PackSource::Empty => Err(changed()),
        PackSource::Bytes(b) => {
            if b.len() as u64 != input.size {
                return Err(changed());
            }
            let s = offset as usize;
            out.extend_from_slice(&b[s..s + len]);
            Ok(())
        }
        PackSource::File(path) | PackSource::Scanned(path, _) => {
            let mut f = File::open(path)?;
            if let PackSource::Scanned(_, scanned) = &input.source {
                // Opening a file follows the links that the scan leaves out.
                let is_link = fs::symlink_metadata(path).is_ok_and(|meta| meta.is_symlink());
                if is_link || FileIdentity::of(&f.metadata()?) != *scanned {
                    return Err(Error::InvalidInput(format!(
                        "'{}' was replaced during packing",
                        input.path
                    )));
                }
            }
            f.seek(SeekFrom::Start(offset))?;
            let start = out.len();
            out.resize(start + len, 0);
            f.read_exact(&mut out[start..]).map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    changed()
                } else {
                    Error::Io(e)
                }
            })?;
            if offset + len as u64 == input.size {
                let mut probe = [0u8; 1];
                if f.read(&mut probe)? != 0 {
                    return Err(changed());
                }
            }
            Ok(())
        }
    }
}

/// Compresses one piece as a standalone unindexed `UZv2` stream and returns its segment records.
/// A piece whose stream picked a shared dictionary is re-coded per segment, since a segment
/// record that needs the dictionary cannot move to another archive.
fn compress_piece(data: &[u8], opts: &ArchiveOptions) -> Result<CodedPiece> {
    let mut member = Vec::with_capacity(data.len() / 2 + 256);
    // The outer pipeline owns placement. A single-thread piece can belong to a full-width job.
    let spare = SpareThreads::new(clamp_workers(opts.threads));
    compress_with(&mut &data[..], &mut member, opts, &spare, CorePreference::default(), None)?;
    let info = inspect_archive(&mut Cursor::new(&member))?;
    if (info.flags & ARCHIVE_FLAG_SHARED_DICT) != 0 {
        // A one-segment stream never carries a dictionary (the lookahead needs two segments),
        // so the recursion ends on strictly smaller pieces.
        if info.segments.len() < 2 {
            return Err(Error::InvalidInput(
                "unexpected shared dictionary in a one-segment piece".into(),
            ));
        }
        let mut out = Vec::new();
        for seg in &info.segments {
            let s = seg.orig_offset as usize;
            let mut part = compress_piece(&data[s..s + seg.orig_len as usize], opts)?;
            out.append(&mut part.segments);
        }
        return Ok(CodedPiece {
            seg_bytes: info.default_seg_bytes,
            crc32: info.global_crc32,
            segments: out,
        });
    }
    let records_end = info.total_comp_bytes - (1 + END_TRAILER_LEN) as u64;
    let mut out = Vec::with_capacity(info.segments.len());
    for (i, seg) in info.segments.iter().enumerate() {
        let end = info
            .segments
            .get(i + 1)
            .map_or(records_end, |next| next.comp_offset);
        out.push(RawSegment {
            record: member[seg.comp_offset as usize..end as usize].to_vec(),
            orig_len: seg.orig_len,
            stored_len: seg.stored_len,
            tier: seg.tier,
            kind: seg.kind,
            flags: seg.flags,
        });
    }
    Ok(CodedPiece {
        seg_bytes: info.default_seg_bytes,
        crc32: info.global_crc32,
        segments: out,
    })
}

/// Walks `root` (sorted, without following symlinks) into pack inputs. Returns the inputs and
/// the number of skipped symlinks / special files.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] if `root` is not a directory or a name is not UTF-8.
pub fn collect_directory(root: &Path) -> Result<(Vec<PackInput>, usize)> {
    if !fs::metadata(root)?.is_dir() {
        return Err(Error::InvalidInput(format!(
            "'{}' is not a directory",
            root.display()
        )));
    }
    let mut inputs = Vec::new();
    let mut skipped = 0usize;
    let mut stack: Vec<(PathBuf, String)> = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, rel)) = stack.pop() {
        let mut names: Vec<(String, PathBuf)> = Vec::new();
        for item in fs::read_dir(&dir)? {
            let item = item?;
            let name = item.file_name().into_string().map_err(|n| {
                Error::InvalidInput(format!("non UTF-8 file name {n:?} in '{}'", dir.display()))
            })?;
            names.push((name, item.path()));
        }
        names.sort();
        // Pushed in reverse so the stack pops subdirectories in sorted order.
        let mut subdirs = Vec::new();
        for (name, full) in names {
            let rel_path = if rel.is_empty() {
                name
            } else {
                format!("{rel}/{name}")
            };
            let meta = fs::symlink_metadata(&full)?;
            let (mtime_secs, mtime_nanos) = system_time_parts(meta.modified().ok());
            let mode = file_mode(&meta);
            if meta.file_type().is_symlink() {
                skipped += 1;
            } else if meta.is_dir() {
                inputs.push(PackInput {
                    path: rel_path.clone(),
                    is_dir: true,
                    mode,
                    mtime_secs,
                    mtime_nanos,
                    size: 0,
                    source: PackSource::Empty,
                });
                subdirs.push((full, rel_path));
            } else if meta.is_file() {
                let size = meta.len();
                inputs.push(PackInput {
                    path: rel_path,
                    is_dir: false,
                    mode,
                    mtime_secs,
                    mtime_nanos,
                    size,
                    source: if size == 0 {
                        PackSource::Empty
                    } else {
                        PackSource::Scanned(full, FileIdentity::of(&meta))
                    },
                });
            } else {
                skipped += 1;
            }
        }
        stack.extend(subdirs.into_iter().rev());
    }
    Ok((inputs, skipped))
}

fn system_time_parts(t: Option<SystemTime>) -> (i64, u32) {
    match t.map(|t| t.duration_since(UNIX_EPOCH)) {
        Some(Ok(d)) => (i64::try_from(d.as_secs()).unwrap_or(i64::MAX), d.subsec_nanos()),
        Some(Err(e)) => {
            let d = e.duration();
            let secs = i64::try_from(d.as_secs()).unwrap_or(i64::MAX);
            if d.subsec_nanos() == 0 {
                (-secs, 0)
            } else {
                (-secs - 1, 1_000_000_000 - d.subsec_nanos())
            }
        }
        None => (0, 0),
    }
}

#[cfg(unix)]
fn file_mode(meta: &fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o7777
}

#[cfg(not(unix))]
fn file_mode(meta: &fs::Metadata) -> u32 {
    let base = if meta.is_dir() { 0o755 } else { 0o644 };
    if meta.permissions().readonly() {
        base & !0o222
    } else {
        base
    }
}

/// Packs the directory tree under `root` into a `UZ2D` archive written to `writer`.
///
/// # Errors
///
/// See [`collect_directory`] and [`pack_inputs`].
pub fn pack_directory<W: Write>(
    root: &Path,
    writer: &mut W,
    opts: &DirPackOptions,
) -> Result<DirPackReport> {
    let (inputs, skipped) = collect_directory(root)?;
    let mut report = pack_inputs(inputs, writer, opts)?;
    report.skipped = skipped;
    Ok(report)
}

fn varint_encoded_len(mut value: u64) -> usize {
    let mut len = 1usize;
    while value > 0x7F {
        value >>= 7;
        len += 1;
    }
    len
}

/// Validates sorted `inputs` upfront before any segment is compressed or written, catching
/// over-limit catalogs (wire bytes, decoded memory budget, front-coding path limits, and
/// file-under-file nesting) immediately instead of after compressing the payload.
fn validate_pack_catalog_upfront(
    inputs: &[PackInput],
    micro: usize,
    large: usize,
    seg_window: usize,
    catalog_budget: usize,
) -> Result<()> {
    /// Maximum encoded wire bytes of one [`EntrySpan`] (three `u32` varints, at most 5 B each).
    const MAX_SPAN_WIRE_BYTES: usize = 15;

    if inputs.len() > MAX_CATALOG_ENTRIES_WIRE {
        return Err(Error::InvalidInput(format!(
            "catalog has {} entries, exceeding the {MAX_CATALOG_ENTRIES_WIRE} wire limit",
            inputs.len()
        )));
    }
    let entries_decoded_bytes = inputs
        .len()
        .checked_mul(size_of::<EntryRecord>())
        .filter(|&n| n <= catalog_budget)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "catalog decoded size exceeds the {catalog_budget}-byte memory budget (raise --mem)"
            ))
        })?;
    let mut min_decoded_bytes = entries_decoded_bytes;
    let mut min_decoded_without_spans = entries_decoded_bytes;
    // Fixed framing: magic(4) + version(2) + flags(2) + entry_count varint + crc32(4).
    let framing_bytes = 4 + 2 + 2 + varint_encoded_len(inputs.len() as u64) + 4;
    let mut min_encoded_bytes = framing_bytes;
    // Exact upper bound on all catalog body bytes other than the per-span triples themselves.
    let mut max_encoded_base = framing_bytes;
    let mut total_max_spans = 0u64;
    let mut path_bytes = 0usize;
    let mut prev = "";
    for (i, input) in inputs.iter().enumerate() {
        let shared = prev
            .bytes()
            .zip(input.path.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        if i > 0 {
            let (before, now) = (prev.as_bytes(), input.path.as_bytes());
            let more = before[shared..]
                .iter()
                .zip(&now[shared..])
                .take_while(|(a, b)| a == b);
            let common = shared + more.count();
            if now.get(common) == Some(&b'/')
                && let Ok(j) = inputs[..i]
                    .binary_search_by(|e| e.path.as_str().cmp(&input.path[..common]))
                && !inputs[j].is_dir
            {
                return Err(Error::InvalidInput(format!(
                    "entry '{}' nested under file '{}'",
                    input.path, inputs[j].path
                )));
            }
        }
        let suffix_len = input.path.len() - shared;
        let entry_fixed_wire = varint_encoded_len(shared as u64)
            + varint_encoded_len(suffix_len as u64)
            + suffix_len
            + 1
            + varint_encoded_len(u64::from(input.mode))
            + varint_encoded_len(zigzag(input.mtime_secs))
            + varint_encoded_len(u64::from(input.mtime_nanos));

        let mut entry_min_wire = entry_fixed_wire;
        let mut entry_max_base = entry_fixed_wire;
        let mut entry_decoded_no_spans = input.path.len();
        let mut entry_min_spans = 0usize;
        if !input.is_dir {
            let file_fixed_wire = varint_encoded_len(input.size).saturating_add(32);
            // Each piece of length `<= seg_window` cannot be split by `segment_cut` and can only
            // be split by `content_cuts` at TAR members of length `>= CONTENT_CUT_MIN_BYTES`,
            // yielding at most `1 + piece_cap / CONTENT_CUT_MIN_BYTES` segments; every span also
            // covers at least 1 byte and `segments.len() <= u32::MAX`.
            let (min_spans, max_spans) = if input.size == 0 {
                (0usize, 0u64)
            } else if input.size <= micro as u64 {
                let per_piece = if micro <= seg_window {
                    (1 + micro / CONTENT_CUT_MIN_BYTES) as u64
                } else {
                    u64::MAX
                };
                (1usize, input.size.min(per_piece).min(u64::from(u32::MAX)))
            } else {
                let pieces = input.size.div_ceil(large as u64);
                let min_s = usize::try_from(pieces).unwrap_or(usize::MAX);
                let max_s = if large <= seg_window {
                    let per_piece = (1 + large / CONTENT_CUT_MIN_BYTES) as u64;
                    pieces.saturating_mul(per_piece)
                } else {
                    u64::MAX
                };
                (min_s, input.size.min(max_s).min(u64::from(u32::MAX)))
            };
            entry_min_spans = min_spans;
            entry_min_wire = entry_min_wire
                .saturating_add(file_fixed_wire)
                .saturating_add(varint_encoded_len(min_spans as u64))
                .saturating_add(min_spans.saturating_mul(3));
            entry_max_base = entry_max_base
                .saturating_add(file_fixed_wire)
                .saturating_add(varint_encoded_len(max_spans));
            total_max_spans = total_max_spans.saturating_add(max_spans);
            entry_decoded_no_spans = entry_decoded_no_spans
                .saturating_add(size_of::<FileMeta>())
                .saturating_add(if input.size > 0 { size_of::<u32>() } else { 0 });
        }

        min_encoded_bytes = min_encoded_bytes.saturating_add(entry_min_wire);
        if min_encoded_bytes > MAX_CATALOG_BYTES {
            return Err(Error::InvalidInput(format!(
                "catalog would require at least {min_encoded_bytes} bytes, exceeding the {MAX_CATALOG_BYTES}-byte limit"
            )));
        }
        max_encoded_base = max_encoded_base.saturating_add(entry_max_base);
        min_decoded_without_spans = min_decoded_without_spans.saturating_add(entry_decoded_no_spans);
        let entry_decoded = entry_decoded_no_spans
            .saturating_add(entry_min_spans.saturating_mul(size_of::<EntrySpan>()));
        min_decoded_bytes = min_decoded_bytes
            .checked_add(entry_decoded)
            .filter(|&n| n <= catalog_budget)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "catalog decoded size exceeds the {catalog_budget}-byte memory budget (raise --mem)"
                ))
            })?;
        path_bytes = path_bytes.saturating_add(input.path.len());
        prev = &input.path;
    }
    // Any catalog accepted by `pack_inputs` must also decode within `catalog_budget`, which
    // caps total spans across all files to `(catalog_budget - min_decoded_without_spans) / 12`.
    let budget_max_spans = (catalog_budget - min_decoded_without_spans) / size_of::<EntrySpan>();
    let bounded_max_spans = usize::try_from(total_max_spans)
        .unwrap_or(usize::MAX)
        .min(budget_max_spans);
    let max_encoded_bytes = max_encoded_base
        .saturating_add(bounded_max_spans.saturating_mul(MAX_SPAN_WIRE_BYTES))
        .min(MAX_CATALOG_BYTES);
    if path_bytes > path_bytes_limit(max_encoded_bytes) {
        return Err(Error::InvalidInput(format!(
            "the paths take {path_bytes} bytes, too much for one catalog"
        )));
    }
    Ok(())
}

/// Packs `inputs` into a `UZ2D` archive written to `writer` (sequential writes, no seeking).
///
/// The output depends only on the inputs and the codec options, never on `threads`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for invalid options, invalid or duplicate paths, a file nested
/// under a file, catalogs exceeding the wire or decode memory budgets, or a source that changed
/// size or was replaced since the scan; codec and I/O errors otherwise.
pub fn pack_inputs<W: Write>(
    mut inputs: Vec<PackInput>,
    writer: &mut W,
    opts: &DirPackOptions,
) -> Result<DirPackReport> {
    opts.archive.validate()?;
    let micro = opts.micro_solid_bytes.min(opts.archive.segment_bytes);
    let large = opts.large_span_bytes.min(opts.archive.segment_bytes);
    if micro == 0 || large == 0 {
        return Err(Error::InvalidInput("micro-solid and large-span sizes must be > 0".into()));
    }
    for input in &inputs {
        validate_entry_path(&input.path).map_err(|e| Error::InvalidInput(e.to_string()))?;
        if input.is_dir && input.size != 0 {
            return Err(Error::InvalidInput(format!("directory '{}' has a size", input.path)));
        }
        if input.mtime_nanos >= 1_000_000_000 {
            return Err(Error::InvalidInput(format!("bad mtime for '{}'", input.path)));
        }
    }
    inputs.sort_by(|a, b| a.path.cmp(&b.path));
    if let Some(dup) = inputs.windows(2).find(|w| w[0].path == w[1].path) {
        return Err(Error::InvalidInput(format!("duplicate entry path '{}'", dup[0].path)));
    }
    let piece_opts = ArchiveOptions {
        threads: 1,
        write_index: false,
        ..opts.archive.resolved()
    };
    let catalog_budget = catalog_decode_budget(opts.archive.max_mem_bytes);
    let seg_window = effective_segment_window(&piece_opts);
    validate_pack_catalog_upfront(&inputs, micro, large, seg_window, catalog_budget)?;

    // The stream header must match the one each piece was coded under: take it from the codec.
    let default_seg_bytes = compress_piece(&[], &piece_opts)?.seg_bytes;
    let header = ArchiveHeader {
        version: CONTAINER_VERSION,
        flags: ARCHIVE_FLAG_HAS_INDEX,
        max_mem_bytes: opts.archive.max_mem_bytes as u64,
        default_seg_bytes,
        total_orig_bytes_hint: None,
    };
    let mut header_bytes = Vec::with_capacity(ARCHIVE_HEADER_LEN);
    write_archive_header(&mut header_bytes, &header)?;
    writer.write_all(&header_bytes)?;
    let mut pos = header_bytes.len() as u64;

    let mut entries: Vec<CatalogEntry> = inputs
        .iter()
        .map(|i| CatalogEntry {
            path: i.path.clone(),
            is_dir: i.is_dir,
            mode: i.mode,
            mtime_secs: i.mtime_secs,
            mtime_nanos: i.mtime_nanos,
            size: i.size,
            sha256: if i.is_dir { [0; 32] } else { sha256(&[]) },
            spans: Vec::new(),
            orig_offset: 0,
        })
        .collect();

    let pieces = plan_pieces(&inputs, micro, large);
    let budget = worker_budget_for_tier(
        piece_opts.tier,
        piece_opts.level,
        piece_opts.max_mem_bytes,
        micro.max(large),
    )
    .max(1);
    let max_mem = opts.archive.max_mem_bytes;
    let workers = clamp_workers(opts.archive.threads)
        .min((max_mem / budget).max(1))
        .min(pieces.len())
        .max(1);
    // While it is coded, a piece takes a worker's budget, its raw bytes and its coded stream,
    // about as long as them at most. After that only its records wait for their turn. The total
    // stays under the ceiling, or within what all the workers take at once where that is more.
    let largest = pieces.iter().map(|p| p.len).max().unwrap_or(0);
    let item_bytes = budget.saturating_add(largest.saturating_mul(2));
    let limits = Limits {
        workers,
        affinity: CorePreference::for_threads(opts.archive.threads),
        item_bytes,
        total_bytes: max_mem.max(workers.saturating_mul(item_bytes)),
    };

    let mut segments: Vec<SegmentSummary> = Vec::new();
    let mut orig_pos = 0u64;
    let mut global_crc = 0u32;
    let mut hashers: HashMap<usize, Sha256> = HashMap::new();
    let mut digests: Vec<(usize, [u8; 32])> = Vec::new();
    let mut unread = pieces.iter();

    run_ordered(
        limits,
        // Reads the next piece and hashes its files.
        || {
            let Some(piece) = unread.next() else {
                return Ok(None);
            };
            let mut data = Vec::with_capacity(piece.len);
            for item in &piece.items {
                let start = data.len();
                read_input_range(&inputs[item.entry], item.file_offset, item.len, &mut data)?;
                let h = hashers.entry(item.entry).or_default();
                h.update(&data[start..]);
                if item.file_offset + item.len as u64 == inputs[item.entry].size
                    && let Some(h) = hashers.remove(&item.entry)
                {
                    digests.push((item.entry, h.finalize()));
                }
            }
            Ok(Some((piece, data)))
        },
        // Codes it. The raw bytes are freed here, before the records wait.
        |(piece, data)| {
            let coded = compress_piece(&data, &piece_opts)?;
            let bytes = coded.segments.iter().map(|s| s.record.len()).sum();
            Ok(((piece, coded), bytes))
        },
        // Writes its records.
        |(piece, coded)| {
            if coded.seg_bytes != default_seg_bytes {
                return Err(Error::InvalidInput("piece segment window changed".into()));
            }
            let seg_base = segments.len();
            let mut piece_seg_starts = Vec::with_capacity(coded.segments.len());
            let mut piece_off = 0u64;
            for raw in coded.segments {
                piece_seg_starts.push((piece_off, raw.orig_len));
                segments.push(SegmentSummary {
                    orig_offset: orig_pos + piece_off,
                    comp_offset: pos,
                    orig_len: raw.orig_len,
                    stored_len: raw.stored_len,
                    tier: raw.tier,
                    kind: raw.kind,
                    flags: raw.flags,
                });
                writer.write_all(&raw.record)?;
                pos += raw.record.len() as u64;
                piece_off += u64::from(raw.orig_len);
            }
            if piece_off != piece.len as u64 {
                return Err(Error::InvalidInput("piece segments do not cover the piece".into()));
            }
            if segments.len() > u32::MAX as usize {
                return Err(Error::InvalidInput("too many segments".into()));
            }
            global_crc = crc32_combine(global_crc, coded.crc32, piece_off);

            let mut item_off = 0u64;
            for item in &piece.items {
                let (start, end) = (item_off, item_off + item.len as u64);
                let entry = &mut entries[item.entry];
                if item.file_offset == 0 {
                    entry.orig_offset = orig_pos + start;
                }
                for (k, &(seg_start, seg_len)) in piece_seg_starts.iter().enumerate() {
                    let seg_end = seg_start + u64::from(seg_len);
                    let (lo, hi) = (start.max(seg_start), end.min(seg_end));
                    if lo < hi {
                        entry.spans.push(EntrySpan {
                            seg_idx: (seg_base + k) as u32,
                            seg_offset: (lo - seg_start) as u32,
                            len: (hi - lo) as u32,
                        });
                    }
                }
                item_off = end;
            }
            orig_pos += piece_off;
            Ok(())
        },
    )?;
    for (entry, digest) in digests {
        entries[entry].sha256 = digest;
    }

    let trailer = EndTrailer {
        total_orig_bytes: orig_pos,
        segment_count: segments.len() as u32,
        global_crc32: global_crc,
    };
    let mut tail = Vec::new();
    write_end_trailer(&mut tail, &trailer)?;
    let index_offset = pos + tail.len() as u64;
    let total_comp_bytes = index_offset + footer_index_encoded_len(segments.len())?;
    let index = FooterIndex {
        total_orig_bytes: orig_pos,
        total_comp_bytes,
        global_crc32: global_crc,
        segments,
    };
    tail.extend_from_slice(&encode_footer_index(&index, index_offset)?);
    writer.write_all(&tail)?;

    let body = DirCatalog::encode(&entries)?;
    // Self-check: the catalog must pass the reader's own validation under the caller's budget.
    DirCatalog::decode_with_budget(&body, &index.segments, catalog_budget)?;
    let body_len = u32::try_from(body.len())
        .ok()
        .filter(|&l| l as usize <= MAX_CATALOG_BYTES)
        .ok_or_else(|| Error::InvalidInput("catalog exceeds 256 MiB".into()))?;
    writer.write_all(&body)?;
    writer.write_all(&encode_catalog_eof(total_comp_bytes, body_len))?;
    writer.flush()?;

    let files = entries.iter().filter(|e| !e.is_dir).count();
    Ok(DirPackReport {
        stream: ArchiveInfo {
            version: header.version,
            flags: header.flags,
            max_mem_bytes: header.max_mem_bytes,
            default_seg_bytes,
            total_orig_bytes: orig_pos,
            total_comp_bytes,
            global_crc32: global_crc,
            has_index: true,
            segments: index.segments,
        },
        archive_bytes: total_comp_bytes + u64::from(body_len) + CATALOG_EOF_LEN as u64,
        catalog_bytes: u64::from(body_len),
        files,
        dirs: entries.len() - files,
        pieces: pieces.len(),
        skipped: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_fips_vectors_and_incremental() {
        assert_eq!(
            sha256_hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let msg = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            sha256_hex(&sha256(msg)),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let data: Vec<u8> = (0..10_000u32).map(|i| (i * 7 + i / 13) as u8).collect();
        for split in [0usize, 1, 55, 63, 64, 65, 127, 4096, 9999] {
            let mut h = Sha256::new();
            h.update(&data[..split]);
            for chunk in data[split..].chunks(37) {
                h.update(chunk);
            }
            assert_eq!(h.finalize(), sha256(&data), "split {split}");
        }
    }

    #[test]
    fn entry_path_rules() {
        for ok in ["a", "a/b.txt", "dir/sub/file", "été/ü.txt", "a b/c"] {
            validate_entry_path(ok).unwrap();
        }
        for bad in [
            "", "/a", "a/", "a//b", "./a", "a/./b", "../a", "a/../b", "a\\b", "C:x", "a/\0b",
            "a/\nb",
        ] {
            assert!(validate_entry_path(bad).is_err(), "{bad:?} must be rejected");
        }
        assert!(validate_entry_path(&"x".repeat(256)).is_err());
        assert!(is_windows_safe_entry_path("src/lib.rs"));
        for bad in [
            "con", "a/NUL.txt", "lpt1", "a/b.", "a/b ", "a?b", "COM¹", "lpt³.txt", "a/Com².x/b",
            "NUL .txt", "com9 .tar.gz", "LPT¹ .c",
        ] {
            assert!(!is_windows_safe_entry_path(bad), "{bad:?}");
        }
        for ok in [
            "COM", "COM0", "COM10", "COM¹0", "COM⁴", "COMÉ", "LPT", "console", "NULL.txt", "a.NUL",
        ] {
            assert!(is_windows_safe_entry_path(ok), "{ok:?}");
        }
        assert_eq!(normalize_lookup_path(".\\a\\b/"), "a/b");
    }

    #[test]
    fn marks_that_reorder_a_printed_name_show_as_codes() {
        for plain in ["", "a/b.txt", "été", "שלום.txt", "\u{200F}x", "\u{2065}\u{206A}\u{2029}\u{202F}"] {
            let shown = sanitize_display_path(plain);
            assert!(matches!(shown, Cow::Borrowed(s) if s == plain), "{plain:?}");
        }
        // Printed as it is, this name seems to end in "exe.txt".
        assert_eq!(sanitize_display_path("a\u{202E}txt.exe"), "a\\u{202e}txt.exe");
        for mark in ('\u{202A}'..='\u{202E}').chain('\u{2066}'..='\u{2069}') {
            let shown = sanitize_display_path(&format!("é{mark}é")).into_owned();
            assert_eq!(shown, format!("é\\u{{{:x}}}é", u32::from(mark)));
        }
    }

    fn seg(orig_offset: u64, orig_len: u32) -> SegmentSummary {
        SegmentSummary {
            orig_offset,
            comp_offset: 0,
            orig_len,
            stored_len: 0,
            tier: uz_kernels::Tier::Turbo,
            kind: uz_kernels::StreamKind::Generic,
            flags: 0,
        }
    }

    fn file(path: &str, size: u64, spans: &[(u32, u32, u32)]) -> CatalogEntry {
        CatalogEntry {
            path: path.into(),
            is_dir: false,
            mode: 0o644,
            mtime_secs: -5,
            mtime_nanos: 7,
            size,
            sha256: [9; 32],
            spans: spans
                .iter()
                .map(|&(seg_idx, seg_offset, len)| EntrySpan {
                    seg_idx,
                    seg_offset,
                    len,
                })
                .collect(),
            orig_offset: 0,
        }
    }

    #[test]
    fn catalog_roundtrip_and_rejections() {
        let segs = [seg(0, 100), seg(100, 50)];
        let mut d = file("d", 0, &[]);
        d.is_dir = true;
        d.sha256 = [0; 32];
        let entries = vec![
            file("a.txt", 30, &[(0, 0, 30)]),
            d,
            file("d/big", 90, &[(0, 60, 40), (1, 0, 50)]),
            file("d/empty", 0, &[]),
            file("d/x", 30, &[(0, 30, 30)]),
        ];
        let body = DirCatalog::encode(&entries).unwrap();
        let cat = DirCatalog::decode(&body, &segs).unwrap();
        assert_eq!(cat.entries().len(), 5);
        assert_eq!(cat.get(2).unwrap().orig_offset, 60);
        assert_eq!(cat.get(0).unwrap().mtime_secs, -5);
        assert_eq!(cat.find("d/x"), Some(4));
        assert_eq!(cat.stream_order(), &[0, 4, 2]);

        // Bit flips anywhere are caught by the CRC.
        for i in 0..body.len() {
            let mut bad = body.clone();
            bad[i] ^= 0x10;
            assert!(DirCatalog::decode(&bad, &segs).is_err(), "flip at {i}");
        }
        // Truncations fail cleanly.
        for cut in 0..body.len() {
            assert!(DirCatalog::decode(&body[..cut], &segs).is_err());
        }

        let reject = |entries: Vec<CatalogEntry>| {
            // Bypass encode's own sort check by building the body directly when needed.
            let body = match DirCatalog::encode(&entries) {
                Ok(b) => b,
                Err(_) => return,
            };
            assert!(DirCatalog::decode(&body, &segs).is_err());
        };
        reject(vec![file("a", 10, &[(2, 0, 10)])]); // segment out of bounds
        reject(vec![file("a", 10, &[(1, 45, 10)])]); // past the segment end
        reject(vec![file("a", 10, &[(0, 0, 5), (1, 0, 5)])]); // non-contiguous
        reject(vec![file("a", 11, &[(0, 0, 10)])]); // size mismatch
        reject(vec![file("a", 10, &[(0, 0, 10)]), file("b", 10, &[(0, 5, 10)])]); // overlap
        reject(vec![file("a", 10, &[(0, 0, 10)]), file("a/b", 1, &[(0, 20, 1)])]); // under a file
        reject(vec![file("a", 0, &[(0, 0, 0)])]); // empty span
        assert!(DirCatalog::encode(&[file("b", 0, &[]), file("a", 0, &[])]).is_err());
        assert!(DirCatalog::encode(&[file("a", 0, &[]), file("a", 0, &[])]).is_err());
        assert!(DirCatalog::encode(&[file("../a", 0, &[])]).is_err());
    }

    #[test]
    fn decode_rejects_hand_built_traversal_and_duplicates() {
        // Hand-build bodies so encode's checks cannot interfere.
        let build = |paths: &[&str]| {
            let mut out = Vec::new();
            out.extend_from_slice(&CATALOG_MAGIC);
            out.extend_from_slice(&CATALOG_VERSION.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            put_varint_u64(&mut out, paths.len() as u64);
            for p in paths {
                put_varint_u64(&mut out, 0);
                put_varint_u64(&mut out, p.len() as u64);
                out.extend_from_slice(p.as_bytes());
                out.extend_from_slice(&[KIND_DIR, 0, 0, 0]);
            }
            let crc = crc32(&out);
            out.extend_from_slice(&crc.to_le_bytes());
            out
        };
        assert!(DirCatalog::decode(&build(&["a", "b"]), &[]).is_ok());
        for bad in [&["../evil"][..], &["/abs"], &["a\\..\\b"], &["a", "a"], &["b", "a"], &["c:x"]] {
            assert!(DirCatalog::decode(&build(bad), &[]).is_err(), "{bad:?}");
        }
        // A huge declared entry count does not allocate.
        let mut huge = build(&[]);
        huge.truncate(8);
        put_varint_u64(&mut huge, u64::MAX >> 1);
        let crc = crc32(&huge);
        huge.extend_from_slice(&crc.to_le_bytes());
        assert!(DirCatalog::decode(&huge, &[]).is_err());
    }

    /// A catalog of empty files and folders. Each entry gives the bytes that its path shares with
    /// the one before, the rest of the path, and whether it is a folder.
    fn front_coded<'a>(entries: impl ExactSizeIterator<Item = (usize, &'a str, bool)>) -> Vec<u8> {
        let mut out = CATALOG_MAGIC.to_vec();
        out.extend_from_slice(&CATALOG_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        put_varint_u64(&mut out, entries.len() as u64);
        for (shared, rest, is_dir) in entries {
            put_varint_u64(&mut out, shared as u64);
            put_varint_u64(&mut out, rest.len() as u64);
            out.extend_from_slice(rest.as_bytes());
            out.extend_from_slice(&[if is_dir { KIND_DIR } else { KIND_FILE }, 0, 0, 0]);
            if !is_dir {
                out.extend_from_slice(&[0; 1 + 32 + 1]); // size, SHA-256, no span
            }
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    fn common_prefix(a: &str, b: &str) -> usize {
        a.bytes().zip(b.bytes()).take_while(|(a, b)| a == b).count()
    }

    #[test]
    fn nothing_is_below_a_file() {
        // The file ends inside what the last path shares with the one before it, or right at its
        // end. "!" sorts before "/", so "ab!c" stands between "ab" and what is below "ab". With
        // less declared as shared, it ends after the shared part.
        for paths in [
            &["a", "a/x"][..], &["a", "a/x", "a/xy"], &["ab", "ab!c", "ab/c"], &["d/e", "d/e/f/g"],
            &["d", "d!", "d/e/f/g"],
        ] {
            for less in 0..=3usize {
                let body = |first_is_dir: bool| {
                    let shared = |i: usize| match i {
                        0 => 0,
                        _ => common_prefix(paths[i - 1], paths[i]).saturating_sub(less),
                    };
                    let entry = |i: usize| (shared(i), &paths[i][shared(i)..], i > 0 || first_is_dir);
                    front_coded((0..paths.len()).map(entry))
                };
                let refused = DirCatalog::decode(&body(false), &[]);
                assert!(
                    matches!(refused, Err(Error::CorruptStream(_))),
                    "{paths:?}, {less} less: {refused:?}"
                );
                let accepted = DirCatalog::decode(&body(true), &[]).unwrap();
                assert!(accepted.entries().iter().map(|e| e.path).eq(paths.iter().copied()));
            }
        }
    }

    /// Compares the decoder with the plain rule: no file is an ancestor of another entry.
    #[test]
    fn any_catalog_with_an_entry_below_a_file_is_refused() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |end: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 33) as usize % end
        };
        let (mut accepted, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let mut paths = std::collections::BTreeMap::new();
            for _ in 0..2 + below(6) {
                let parts: Vec<&str> =
                    (0..1 + below(3)).map(|_| ["a", "ab", "a!", "b", "b0"][below(5)]).collect();
                paths.insert(parts.join("/"), below(3) > 0);
            }
            let paths: Vec<(String, bool)> = paths.into_iter().collect();
            let bad = paths.iter().any(|(file, is_dir)| {
                let has_below = |(p, _): &(String, bool)| {
                    p.strip_prefix(file).is_some_and(|rest| rest.starts_with('/'))
                };
                !is_dir && paths.iter().any(has_below)
            });
            let shared: Vec<usize> = (0..paths.len())
                .map(|i| match i {
                    0 => 0,
                    _ => below(1 + common_prefix(&paths[i - 1].0, &paths[i].0)),
                })
                .collect();
            let entry = |i: usize| (shared[i], &paths[i].0[shared[i]..], paths[i].1);
            let got = DirCatalog::decode(&front_coded((0..paths.len()).map(entry)), &[]);
            assert_eq!(got.is_err(), bad, "{paths:?}, {shared:?}");
            if bad {
                refused += 1;
            } else {
                accepted += 1;
            }
        }
        assert!(accepted > 4_000 && refused > 4_000, "{accepted} accepted, {refused} refused");
    }

    #[test]
    fn a_large_tree_passes() {
        let mut entries: Vec<CatalogEntry> = (0..50_000)
            .map(|i| {
                let (customer, module, name) = (i / 2_500, i / 50 % 50, i % 50);
                let path = format!("projects/customer-{customer:03}/sources/module_{module}/File{name}.java");
                file(&path, 0, &[])
            })
            .collect();
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        let body = DirCatalog::encode(&entries).unwrap();
        assert_eq!(DirCatalog::decode(&body, &[]).unwrap().entries().to_vec(), entries);
    }

    #[test]
    fn paths_that_outgrow_their_catalog_are_refused() {
        const MIB: usize = 1 << 20;
        for (body, limit) in [(0, 64), (2, 64), (3, 96), (31, 992), (32, 1024), (256, 1024)] {
            assert_eq!(path_bytes_limit(body * MIB), limit * MIB, "{body} MiB");
        }
        // 1 MiB that would become 320 MiB: each entry shares 4,000 bytes and adds 6.
        let folder = format!("{}/", "x".repeat(199)).repeat(20);
        let names: Vec<String> = (0..80_000).map(|i| format!("{i:06}")).collect();
        let first = format!("{folder}{}", names[0]);
        let entry = |i: usize| match i {
            0 => (0, first.as_str(), true),
            _ => (folder.len(), names[i].as_str(), true),
        };
        let body = |count: usize| front_coded((0..count).map(entry));
        let refused = DirCatalog::decode(&body(names.len()), &[]);
        assert!(matches!(&refused, Err(Error::CorruptStream(m)) if m.contains("path")), "{:?}", refused.err());
        // The packer refuses to write what no reader opens. 64 MiB hold 16,752 of these paths.
        let entries: Vec<CatalogEntry> = names[..16_753]
            .iter()
            .map(|name| CatalogEntry { is_dir: true, sha256: [0; 32], ..file(&format!("{folder}{name}"), 0, &[]) })
            .collect();
        assert!(matches!(DirCatalog::encode(&entries), Err(Error::InvalidInput(_))));
        let encoded = DirCatalog::encode(&entries[..16_752]).unwrap();
        assert_eq!(DirCatalog::decode(&encoded, &[]).unwrap().entries().len(), 16_752);
        assert!(DirCatalog::decode(&body(16_752), &[]).is_ok());
        assert!(DirCatalog::decode(&body(16_753), &[]).is_err());
    }

    #[test]
    fn path_arena_spans_multiple_chunks_cleanly() {
        // 30,000 entries x ~100 B = ~3 MiB of paths -> crosses the 2 MiB chunk boundary cleanly.
        let entries: Vec<CatalogEntry> = (0..30_000usize)
            .map(|i| {
                let path = format!("dir_{:03}/sub_{:03}/{i:075}", i / 1000, (i / 10) % 100);
                CatalogEntry {
                    is_dir: true,
                    sha256: [0; 32],
                    ..file(&path, 0, &[])
                }
            })
            .collect();
        let body = DirCatalog::encode(&entries).unwrap();
        let cat = DirCatalog::decode(&body, &[]).unwrap();
        assert_eq!(cat.len(), entries.len());
        for (i, expected) in entries.iter().enumerate() {
            let got = cat.get(i).unwrap();
            assert_eq!(got.path, expected.path, "entry {i}");
        }
        // Binary search across chunk boundaries works for first, boundary, and last entries.
        for probe in [0, 10_000, 20_000, 29_999] {
            assert_eq!(cat.find(&entries[probe].path), Some(probe));
        }
    }

    fn pseudo(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Mostly text-like bytes so the codec has something to model.
                if i % 7 == 0 { (x >> 32) as u8 } else { b'a' + ((x >> 40) % 26) as u8 }
            })
            .collect()
    }

    /// 130 files across nested directories, extensions and sizes (empty, tiny, > micro group).
    fn sample_inputs() -> Vec<(String, Vec<u8>)> {
        let exts = ["txt", "rs", "json", "bin", "md"];
        let mut files = Vec::new();
        for i in 0..126usize {
            let path = format!("d{}/s{}/f{i:03}.{}", i % 4, i % 3, exts[i % exts.len()]);
            let len = match i % 9 {
                0 => 0,
                1 => 1,
                2 => 700,
                _ => 3_000 + (i * 977) % 20_000,
            };
            files.push((path, pseudo(len, i as u64)));
        }
        files.push(("big/large1.bin".into(), pseudo(300_000, 1001)));
        files.push(("big/large2.txt".into(), pseudo(70_000, 1002)));
        files.push(("root.txt".into(), b"hello UZ2D\n".to_vec()));
        files.push(("z/exact_micro.dat".into(), pseudo(64 << 10, 1003)));
        files
    }

    #[cfg(feature = "cl")]
    fn small_opts(threads: usize) -> DirPackOptions {
        DirPackOptions {
            archive: ArchiveOptions {
                tier: uz_kernels::Tier::Turbo,
                level: 3,
                threads,
                ..ArchiveOptions::default()
            },
            micro_solid_bytes: 64 << 10,
            large_span_bytes: 128 << 10,
        }
    }

    #[cfg(feature = "cl")]
    fn pack(files: &[(String, Vec<u8>)], threads: usize) -> (Vec<u8>, DirPackReport) {
        let mut inputs: Vec<PackInput> = files.iter().map(|(p, d)| PackInput::bytes(p, d)).collect();
        inputs.push(PackInput::dir("empty_dir"));
        inputs.push(PackInput::dir("d0"));
        let mut out = Vec::new();
        let report = pack_inputs(inputs, &mut out, &small_opts(threads)).unwrap();
        assert_eq!(report.archive_bytes, out.len() as u64);
        (out, report)
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_pack_open_selective_extract_roundtrip() {
        use crate::reader::{ArchiveReader, ExtractOptions};
        let files = sample_inputs();
        let (archive, report) = pack(&files, 4);
        assert_eq!(report.files, files.len());
        assert!(report.pieces > 4, "micro-solid grouping produced {} pieces", report.pieces);

        // Legacy single-stream decoders still read the stream part: it is the concatenation.
        let mut concat = Vec::new();
        let info = crate::scheduler::decompress_stream(&mut &archive[..], &mut concat, 256 << 20, 2)
            .unwrap();
        let total: usize = files.iter().map(|(_, d)| d.len()).sum();
        assert_eq!(concat.len(), total);
        assert_eq!(info.total_orig_bytes, total as u64);
        let inspected = inspect_archive(&mut Cursor::new(&archive)).unwrap();
        assert_eq!(inspected.segments, report.stream.segments);
        assert_eq!(inspected.total_comp_bytes, report.stream.total_comp_bytes);

        let reader = ArchiveReader::open_catalog(archive.clone()).unwrap();
        assert_eq!(reader.entries().len(), files.len() + 2); // + the two explicit directories
        let opts = ExtractOptions::default();
        for (path, data) in &files {
            reader.clear_cache();
            let idx = reader.entry_index(path).unwrap();
            let entry = reader.entries().get(idx).unwrap();
            assert_eq!(entry.sha256, sha256(data), "{path}");
            let mut out = Vec::new();
            let stats = reader.extract_entry(idx, &mut out, &opts).unwrap();
            assert_eq!(&out, data, "{path}");
            // Only the segments holding the file are decoded.
            assert_eq!(stats.segments_decoded, entry.spans.len(), "{path}");
            if !data.is_empty() && data.len() <= 64 << 10 {
                assert_eq!(entry.spans.len(), 1, "small file {path} stays in one segment");
                let seg = &reader.segments()[entry.spans[0].seg_idx as usize];
                assert!(seg.orig_len as usize <= 64 << 10);
            }
        }
        let mut out = Vec::new();
        reader
            .extract_entry_by_path("big\\large1.bin", &mut out, &opts)
            .unwrap();
        assert_eq!(out, files[126].1);
        assert!(reader.extract_entry_by_path("nope", &mut Vec::new(), &opts).is_err());
        let dir_idx = reader.entry_index("empty_dir").unwrap();
        assert!(reader.extract_entry(dir_idx, &mut Vec::new(), &opts).is_err());
        reader.clear_cache();
        let stats = reader.verify_entries(&opts).unwrap();
        assert_eq!(stats.bytes_written, total as u64);
        assert_eq!(stats.segments_decoded, reader.segments().len());
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_is_bit_identical_across_thread_counts() {
        let files = sample_inputs();
        let (one, _) = pack(&files, 1);
        let (many, _) = pack(&files, 8);
        assert_eq!(sha256(&one), sha256(&many));
    }

    #[cfg(feature = "cl")]
    #[test]
    fn a_coded_piece_reports_the_crc_of_its_bytes() {
        let opts = ArchiveOptions {
            tier: uz_kernels::Tier::Turbo,
            level: 6,
            segment_bytes: 400_000,
            threads: 1,
            write_index: false,
            ..ArchiveOptions::default()
        };
        // The whole text picks a shared dictionary: its segments are coded again, one by one.
        let prose = crate::reader::tests::shared_vocab_prose(1_600_000);
        let info = crate::scheduler::compress_stream(&mut &prose[..], &mut Vec::new(), &opts).unwrap();
        assert_ne!(
            info.flags & ARCHIVE_FLAG_SHARED_DICT,
            0,
            "the sample must pick a dictionary"
        );
        let noise = pseudo(70_000, 3);
        for data in [&prose[..], &prose[..300_000], &noise[..], b"x", b""] {
            let coded = compress_piece(data, &opts).unwrap();
            assert_eq!(coded.crc32, crc32(data), "{} bytes", data.len());
            let covered: usize = coded.segments.iter().map(|s| s.orig_len as usize).sum();
            assert_eq!(covered, data.len());
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_is_bit_identical_at_every_ceiling_and_thread_count() {
        let files = sample_inputs();
        for mem_mib in [8usize, 48, 1024] {
            let pack = |threads| {
                let mut opts = small_opts(threads);
                opts.archive.max_mem_bytes = mem_mib << 20;
                let inputs = files.iter().map(|(p, d)| PackInput::bytes(p, d)).collect();
                let mut out = Vec::new();
                pack_inputs(inputs, &mut out, &opts).unwrap();
                out
            };
            let one = pack(1);
            for threads in [2usize, 3, 4, 8, 22] {
                assert!(pack(threads) == one, "{mem_mib} MiB, {threads} threads");
            }
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_pack_errors_do_not_depend_on_threads() {
        /// Takes `left` bytes, then fails.
        struct FullDisk {
            left: usize,
        }
        impl Write for FullDisk {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.left = self
                    .left
                    .checked_sub(buf.len())
                    .ok_or_else(|| io::Error::other("disk full"))?;
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let files = sample_inputs();
        for threads in [1usize, 8] {
            // Two files hold more bytes than announced: the first in stream order is reported.
            let mut inputs: Vec<PackInput> =
                files.iter().map(|(p, d)| PackInput::bytes(p, d)).collect();
            for i in [40usize, 85] {
                inputs[i].size -= 1;
            }
            let err = pack_inputs(inputs, &mut Vec::new(), &small_opts(threads)).unwrap_err();
            let first = files[40].0.clone().min(files[85].0.clone());
            assert!(
                err.to_string().contains(&format!("'{first}' changed size")),
                "{threads} threads: {err}"
            );

            let inputs = files.iter().map(|(p, d)| PackInput::bytes(p, d)).collect();
            let err = pack_inputs(
                inputs,
                &mut FullDisk { left: 200_000 },
                &small_opts(threads),
            )
            .unwrap_err();
            assert!(matches!(err, Error::Io(_)), "{threads} threads: {err}");
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_corruption_is_detected() {
        use crate::reader::{ArchiveReader, ExtractOptions};
        let files = sample_inputs();
        let (archive, report) = pack(&files, 2);
        let cat_start = report.stream.total_comp_bytes as usize;
        // Any flipped catalog byte or EOF pointer byte fails open (CRC / bounds / magic).
        for i in (cat_start..archive.len()).step_by(7) {
            let mut bad = archive.clone();
            bad[i] ^= 0x01;
            match ArchiveReader::open(bad) {
                Err(_) => {}
                // A flipped magic byte turns the tail into "not a catalog": then the stream
                // index cannot be found either.
                Ok(r) => panic!("flip at {i} opened with {} entries", r.entries().len()),
            }
        }
        // A flipped payload byte surfaces as a segment CRC error on the affected entry only.
        let reader = ArchiveReader::open_catalog(archive.clone()).unwrap();
        let idx = reader.entry_index("big/large1.bin").unwrap();
        let seg = reader.segments()[reader.entries().get(idx).unwrap().spans[0].seg_idx as usize];
        let mut bad = archive.clone();
        let hit = seg.comp_offset as usize + 40 + seg.stored_len as usize / 2;
        bad[hit] ^= 0x55;
        let reader = ArchiveReader::open_catalog(bad).unwrap();
        assert!(reader.extract_entry(idx, &mut Vec::new(), &ExtractOptions::default()).is_err());
        let other = reader.entry_index("root.txt").unwrap();
        let mut out = Vec::new();
        reader.extract_entry(other, &mut out, &ExtractOptions::default()).unwrap();
        assert_eq!(out, b"hello UZ2D\n");
        // Truncated archives never open as a catalog.
        for cut in [archive.len() - 1, archive.len() - 16, cat_start + 3, cat_start] {
            assert!(ArchiveReader::open_catalog(archive[..cut].to_vec()).is_err(), "cut {cut}");
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_rejects_bad_inputs() {
        let mut out = Vec::new();
        let opts = small_opts(1);
        let dup = vec![PackInput::bytes("a", b"1"), PackInput::bytes("a", b"2")];
        assert!(pack_inputs(dup, &mut out, &opts).is_err());
        let nested = vec![PackInput::bytes("a", b"1"), PackInput::bytes("a/b", b"2")];
        assert!(pack_inputs(nested, &mut out, &opts).is_err());
        assert!(pack_inputs(vec![PackInput::bytes("../x", b"1")], &mut out, &opts).is_err());
        let mut lying = PackInput::bytes("a", b"123");
        lying.size = 2;
        assert!(pack_inputs(vec![lying], &mut out, &opts).is_err());
        // An empty directory set is a valid (empty) archive.
        let mut out = Vec::new();
        pack_inputs(Vec::new(), &mut out, &opts).unwrap();
        let reader = crate::reader::ArchiveReader::open_catalog(out).unwrap();
        assert!(reader.entries().is_empty());
    }

    #[cfg(feature = "cl")]
    #[test]
    fn single_stream_archives_are_unchanged_and_have_no_catalog() {
        use crate::reader::ArchiveReader;
        let data = pseudo(200_000, 5);
        let mut archive = Vec::new();
        let opts = ArchiveOptions {
            tier: uz_kernels::Tier::Turbo,
            level: 3,
            ..ArchiveOptions::default()
        };
        crate::scheduler::compress_stream(&mut &data[..], &mut archive, &opts).unwrap();
        let reader = ArchiveReader::open(archive.clone()).unwrap();
        assert!(reader.catalog().is_none() && reader.entries().is_empty());
        assert!(ArchiveReader::open_catalog(archive.clone()).is_err());
        assert_eq!(&archive[archive.len() - 4..], b"UZ2I");
    }

    #[cfg(feature = "cl")]
    #[test]
    fn uz2d_pack_directory_and_unpack_to_dir() {
        use crate::reader::{ArchiveReader, ExtractOptions};
        let base = std::env::temp_dir().join(format!("uz2d_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let files = sample_inputs();
        for (p, d) in &files {
            let target = src.join(p);
            fs::create_dir_all(target.parent().unwrap()).unwrap();
            fs::write(&target, d).unwrap();
        }
        fs::create_dir_all(src.join("empty_dir")).unwrap();
        let mut archive = Vec::new();
        let report = pack_directory(&src, &mut archive, &small_opts(0)).unwrap();
        assert_eq!(report.files, files.len());
        let reader = ArchiveReader::open_catalog(archive).unwrap();
        let dest = base.join("out");
        let unpacked = reader.unpack_to_dir(&dest, &ExtractOptions::default()).unwrap();
        assert_eq!(unpacked.files, files.len());
        for (p, d) in &files {
            assert_eq!(&fs::read(dest.join(p)).unwrap(), d, "{p}");
        }
        assert!(dest.join("empty_dir").is_dir());
        // A second unpack into the now non-empty directory is refused.
        assert!(reader.unpack_to_dir(&dest, &ExtractOptions::default()).is_err());
        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(feature = "cl")]
    #[test]
    fn a_file_swapped_after_the_scan_is_refused() {
        let base = std::env::temp_dir().join(format!("uz2d_swap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let (src, other) = (base.join("src"), base.join("other"));
        fs::create_dir_all(src.join("sub")).unwrap();
        fs::create_dir_all(&other).unwrap();
        fs::write(src.join("g.txt"), pseudo(3_000, 1)).unwrap();
        // Two pieces, so the file is opened twice.
        fs::write(src.join("sub/f.txt"), pseudo(200_000, 2)).unwrap();
        // Windows tells files apart by the time of their creation.
        std::thread::sleep(Duration::from_millis(50));
        fs::write(other.join("f.txt"), pseudo(200_000, 3)).unwrap();

        let pack = |inputs| pack_inputs(inputs, &mut Vec::new(), &small_opts(2));
        let (inputs, _) = collect_directory(&src).unwrap();
        pack(inputs.clone()).unwrap();
        // A file with new bytes is still the same file.
        fs::write(src.join("g.txt"), pseudo(3_000, 4)).unwrap();
        pack(inputs.clone()).unwrap();
        // A link takes the place of the folder: same file name, same size, another file.
        rename(&src.join("sub"), &base.join("away"));
        link_dir(&other, &src.join("sub"));
        let refused = pack(inputs.clone());
        assert!(
            matches!(&refused, Err(Error::InvalidInput(m)) if m.contains("sub/f.txt")),
            "{refused:?}"
        );
        unlink_dir(&src.join("sub"));
        rename(&base.join("away"), &src.join("sub"));
        pack(inputs).unwrap();
        fs::remove_dir_all(&base).unwrap();
    }

    /// A virus scanner may still look at the new files, and Windows then refuses the rename.
    #[cfg(feature = "cl")]
    fn rename(from: &Path, to: &Path) {
        let start = std::time::Instant::now();
        while let Err(e) = fs::rename(from, to) {
            assert!(start.elapsed() < Duration::from_secs(30), "{e}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// A symbolic link needs a privilege on Windows, a junction does not.
    #[cfg(all(feature = "cl", windows))]
    fn link_dir(to: &Path, link: &Path) {
        let made = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .args([link, to])
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
    }

    #[cfg(all(feature = "cl", windows))]
    fn unlink_dir(link: &Path) {
        fs::remove_dir(link).unwrap();
    }

    #[cfg(all(feature = "cl", unix))]
    fn link_dir(to: &Path, link: &Path) {
        std::os::unix::fs::symlink(to, link).unwrap();
    }

    #[cfg(all(feature = "cl", unix))]
    fn unlink_dir(link: &Path) {
        fs::remove_file(link).unwrap();
    }

    #[test]
    fn eof_pointer_bounds() {
        let file_len = 1000u64;
        let eof = encode_catalog_eof(900, 84);
        assert_eq!(parse_catalog_eof(&eof, file_len).unwrap(), (900, 84));
        for bad in [&eof[..15], &eof[1..], &eof[..0], &[&eof[..], b"D"].concat(), &[b'D'; 16]] {
            assert!(parse_catalog_eof(bad, file_len).is_err(), "{bad:?}");
        }
        assert!(parse_catalog_eof(&encode_catalog_eof(900, 83), file_len).is_err());
        assert!(parse_catalog_eof(&encode_catalog_eof(u64::MAX - 10, 84), file_len).is_err());
        assert!(parse_catalog_eof(&encode_catalog_eof(10, 974), file_len).is_err());
    }

    #[test]
    fn relative_path_validator_matches_predicate() {
        for ok in ["a", "src/lib.rs", "src\\lib.rs", "dir/sub/file.txt"] {
            assert!(validate_relative_path(ok).is_ok(), "{ok:?}");
            assert!(is_valid_relative_path(ok), "{ok:?}");
        }
        for bad in [
            "",
            "/abs",
            "\\unc",
            "C:drive",
            "a/./b",
            "a/../b",
            "a//b",
            "a/\x01b",
            "CON",
            "sub/NUL.txt",
            "trailing.",
            "trailing ",
            "bad?.txt",
        ] {
            assert!(validate_relative_path(bad).is_err(), "{bad:?}");
            assert!(!is_valid_relative_path(bad), "{bad:?}");
        }
        let deep_ok = vec!["d"; 256].join("/");
        assert!(is_valid_relative_path(&deep_ok));
        let deep_bad = vec!["d"; 257].join("/");
        assert!(!is_valid_relative_path(&deep_bad));
    }

    #[cfg(feature = "cl")]
    #[test]
    fn pack_inputs_fails_before_compression_on_over_limit_catalog() {
        struct RejectWrite;
        impl Write for RejectWrite {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                panic!("pack_inputs wrote archive bytes before validating catalog bounds");
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        // At max_mem_bytes = 32 MiB, catalog_decode_budget = 16 MiB.
        // Build ~5,000 entries x ~3,500 B paths = ~17.5 MiB decoded (> 16 MiB budget),
        // plus one non-empty file pointing to a nonexistent path: if compression started, either
        // RejectWrite would panic or File::open would return Error::Io.
        let prefix = format!("{}/", "p".repeat(199)).repeat(17); // 3,400 B
        let mut inputs: Vec<PackInput> = (0..5_000usize)
            .map(|i| PackInput::dir(&format!("{prefix}d_{i:06}")))
            .collect();
        inputs.push(PackInput {
            path: "00_payload.bin".into(),
            is_dir: false,
            mode: 0o644,
            mtime_secs: 0,
            mtime_nanos: 0,
            size: 1 << 20,
            source: PackSource::File(PathBuf::from("/nonexistent/must_not_be_opened.bin")),
        });

        let opts_small_mem = DirPackOptions {
            archive: ArchiveOptions {
                tier: uz_kernels::Tier::Turbo,
                level: 1,
                max_mem_bytes: 32 << 20,
                threads: 1,
                ..ArchiveOptions::default()
            },
            ..DirPackOptions::default()
        };
        let err = pack_inputs(inputs, &mut RejectWrite, &opts_small_mem).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidInput(m) if m.contains("memory budget")),
            "expected upfront memory-budget InvalidInput, got {err:?}"
        );

        // File nested under a file must also fail upfront before writing a single byte.
        let nested = vec![
            PackInput {
                path: "a".into(),
                is_dir: false,
                mode: 0o644,
                mtime_secs: 0,
                mtime_nanos: 0,
                size: 4096,
                source: PackSource::File(PathBuf::from("/nonexistent/nested_must_not_open.bin")),
            },
            PackInput::dir("a/child"),
        ];
        let err_nested = pack_inputs(nested, &mut RejectWrite, &opts_small_mem).unwrap_err();
        assert!(
            matches!(&err_nested, Error::InvalidInput(m) if m.contains("nested under file")),
            "expected upfront file-under-file InvalidInput, got {err_nested:?}"
        );

        // Encoded catalog wire size exceeding MAX_CATALOG_BYTES (256 MiB = 268,435,456 B) must
        // fail upfront even with a large --mem budget.
        // 72,000 entries x ~3,772 B unique paths = ~271.6 MB > 256 MiB.
        let mut huge_wire_inputs: Vec<PackInput> = Vec::with_capacity(72_000);
        for i in 0..72_000usize {
            let seg_a = format!("a{i:06}");
            let pad = "q".repeat(250);
            let mut path = String::with_capacity(4010);
            path.push_str(&seg_a);
            for _ in 0..15 {
                path.push('/');
                path.push_str(&pad);
            }
            huge_wire_inputs.push(PackInput::dir(&path));
        }
        let opts_huge_mem = DirPackOptions {
            archive: ArchiveOptions {
                tier: uz_kernels::Tier::Turbo,
                level: 1,
                max_mem_bytes: 2048 << 20, // 1 GiB catalog budget -> MAX_CATALOG_BYTES binds first
                threads: 1,
                ..ArchiveOptions::default()
            },
            ..DirPackOptions::default()
        };
        let err_wire = pack_inputs(huge_wire_inputs, &mut RejectWrite, &opts_huge_mem).unwrap_err();
        assert!(
            matches!(&err_wire, Error::InvalidInput(m) if m.contains("exceeding")),
            "expected upfront MAX_CATALOG_BYTES InvalidInput, got {err_wire:?}"
        );

        // F2 regression: 20,000 one-byte regular files with 3,996-byte shared-prefix paths
        // (79.92 MB decoded paths, ~81.8 MB total decoded < 128 MiB budget, but exceeds the 32x
        // front-coding path limit against the ~1.26 MiB max encoded catalog body) must fail
        // upfront with 0 bytes written before any compression or file read starts.
        let deep_prefix = format!("{}{}/", format!("{}/", "p".repeat(199)).repeat(19), "q".repeat(189));
        assert_eq!(deep_prefix.len(), 3_990);
        let one_byte_files: Vec<PackInput> = (0..20_000usize)
            .map(|i| {
                let path = format!("{deep_prefix}{i:06}");
                assert_eq!(path.len(), 3_996);
                PackInput {
                    path,
                    is_dir: false,
                    mode: 0o644,
                    mtime_secs: 0,
                    mtime_nanos: 0,
                    size: 1,
                    source: PackSource::File(PathBuf::from(
                        "/nonexistent/one_byte_must_not_be_opened.bin",
                    )),
                }
            })
            .collect();
        let opts_default = DirPackOptions {
            archive: ArchiveOptions {
                tier: uz_kernels::Tier::Turbo,
                level: 1,
                threads: 1,
                ..ArchiveOptions::default()
            },
            ..DirPackOptions::default()
        };
        let err_paths = pack_inputs(one_byte_files, &mut RejectWrite, &opts_default).unwrap_err();
        assert!(
            matches!(&err_paths, Error::InvalidInput(m) if m.contains("too much for one catalog")),
            "expected upfront 32x path-limit InvalidInput on 20,000 1-byte files, got {err_paths:?}"
        );
    }
}
