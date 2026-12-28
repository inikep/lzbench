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
//! the logical stream, and file ranges never overlap.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use uz_kernels::crc32::{crc32, crc32_update};
use uz_kernels::{Error, Result};

use crate::format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN, ArchiveHeader,
    ArchiveInfo, ArchiveOptions, CONTAINER_VERSION, END_TRAILER_LEN, EndTrailer, FooterIndex,
    INDEX_EOF_LEN, INDEX_HEADER_LEN, SegmentSummary, encode_footer_index, footer_index_encoded_len,
    get_varint_u64, inspect_archive, put_varint_u64, read_exact_checked, try_alloc_vec,
    write_archive_header, write_end_trailer,
};
use crate::reader::PositionedRead;
use crate::scheduler::{clamp_workers, compress_stream, worker_budget_for_tier};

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

// ---------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4); uz-bench has one too, but it depends on this crate.
// ---------------------------------------------------------------------------------------------

const SHA_INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const SHA_ROUND: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for i in 16..64 {
        let x = w[i - 15];
        let y = w[i - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for (k, word) in SHA_ROUND.into_iter().zip(w) {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(word);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        [a, b, c, d, e, f, g, h] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
    }
    for (prev, next) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *prev = prev.wrapping_add(next);
    }
}

/// Incremental SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a hasher in the FIPS 180-4 initial state.
    pub fn new() -> Self {
        Self {
            state: SHA_INITIAL,
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    /// Absorbs `data`.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let block = self.buf;
            sha_compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        let (blocks, tail) = data.as_chunks::<64>();
        for block in blocks {
            sha_compress(&mut self.state, block);
        }
        self.buf[..tail.len()].copy_from_slice(tail);
        self.buf_len = tail.len();
    }

    /// Returns the digest of everything absorbed.
    pub fn finalize(mut self) -> [u8; 32] {
        let bits = self.total.wrapping_mul(8);
        let mut last = [0u8; 64];
        last[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        last[self.buf_len] = 0x80;
        if self.buf_len >= 56 {
            sha_compress(&mut self.state, &last);
            last.fill(0);
        }
        last[56..].copy_from_slice(&bits.to_be_bytes());
        sha_compress(&mut self.state, &last);
        let mut digest = [0u8; 32];
        for (bytes, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }
        digest
    }
}

/// SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lowercase hex of a digest.
pub fn sha256_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(64);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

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

impl CatalogEntry {
    /// Modification time as a Windows `FILETIME` (100 ns ticks since 1601), if representable.
    pub fn mtime_filetime(&self) -> Option<u64> {
        const EPOCH_DIFF_SECS: i64 = 11_644_473_600;
        let secs = u64::try_from(self.mtime_secs.checked_add(EPOCH_DIFF_SECS)?).ok()?;
        secs.checked_mul(10_000_000)?
            .checked_add(u64::from(self.mtime_nanos / 100))
    }

    /// Modification time as a [`SystemTime`], if representable.
    pub fn mtime(&self) -> Option<SystemTime> {
        let base = if self.mtime_secs >= 0 {
            UNIX_EPOCH.checked_add(Duration::from_secs(self.mtime_secs as u64))?
        } else {
            UNIX_EPOCH.checked_sub(Duration::from_secs(self.mtime_secs.unsigned_abs()))?
        };
        base.checked_add(Duration::from_nanos(u64::from(self.mtime_nanos)))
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
        let reserved = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$")
            || ((stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.len() == 4
                && stem.as_bytes()[3].is_ascii_digit()
                && stem.as_bytes()[3] != b'0');
        !reserved
            && !comp.ends_with('.')
            && !comp.ends_with(' ')
            && !comp.contains(['<', '>', '"', '|', '?', '*'])
    })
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

/// Decoded, validated `UZ2D` catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirCatalog {
    entries: Vec<CatalogEntry>,
    /// Indices of non-empty files sorted by `orig_offset` (their ranges never overlap).
    stream_order: Vec<usize>,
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

impl DirCatalog {
    /// Entries sorted by path.
    pub fn entries(&self) -> &[CatalogEntry] {
        &self.entries
    }

    /// Indices of non-empty files in stream order.
    pub fn stream_order(&self) -> &[usize] {
        &self.stream_order
    }

    /// Index of the entry at `path` (exact normalized path; see [`normalize_lookup_path`]).
    pub fn find(&self, path: &str) -> Option<usize> {
        self.entries
            .binary_search_by(|e| e.path.as_str().cmp(path))
            .ok()
    }

    /// Serializes `entries` (sorted by path, spans filled in) into a catalog body with CRC-32.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if paths are invalid, unsorted or duplicated.
    pub fn encode(entries: &[CatalogEntry]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(64 + entries.len() * 64);
        out.extend_from_slice(&CATALOG_MAGIC);
        out.extend_from_slice(&CATALOG_VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        put_varint_u64(&mut out, entries.len() as u64);
        let mut prev: &str = "";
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
            prev = &e.path;
        }
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Decodes and validates a catalog body against the segments of the embedded stream.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CorruptStream`] on CRC mismatch, truncation, invalid or duplicate paths,
    /// a file nested under a file, overflow, out-of-bounds or non-contiguous spans, or overlapping
    /// files; [`Error::Unsupported`] for an unknown version or flags.
    pub fn decode(body: &[u8], segments: &[SegmentSummary]) -> Result<Self> {
        let corrupt = |m: &str| Error::CorruptStream(format!("UZ2D catalog: {m}"));
        if body.len() < MIN_CATALOG_BODY || body.len() > MAX_CATALOG_BYTES {
            return Err(corrupt("bad body length"));
        }
        if body[..4] != CATALOG_MAGIC {
            return Err(corrupt("bad magic"));
        }
        let version = u16::from_le_bytes([body[4], body[5]]);
        if version != CATALOG_VERSION {
            return Err(Error::Unsupported(format!("UZ2D catalog version {version}")));
        }
        let flags = u16::from_le_bytes([body[6], body[7]]);
        if flags != 0 {
            return Err(Error::Unsupported(format!("UZ2D catalog flags 0x{flags:04x}")));
        }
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
        let mut entries: Vec<CatalogEntry> = Vec::with_capacity(count as usize);
        let mut prev_path = String::new();
        for _ in 0..count {
            let shared = get_varint_u64(data, &mut pos, "UZ2D path prefix")?;
            let suffix_len = get_varint_u64(data, &mut pos, "UZ2D path suffix")?;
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
            let mut raw = prev_path.as_bytes()[..shared as usize].to_vec();
            raw.extend_from_slice(&data[pos..end]);
            pos = end;
            let path = String::from_utf8(raw).map_err(|_| corrupt("path is not UTF-8"))?;
            validate_entry_path(&path)?;
            if !entries.is_empty() && path <= prev_path {
                return Err(corrupt("entries not strictly sorted (duplicate path?)"));
            }
            // An ancestor always sorts before its descendants: it must not be a file.
            for (i, _) in path.match_indices('/') {
                let ancestor = &path[..i];
                if let Ok(j) = entries.binary_search_by(|e| e.path.as_str().cmp(ancestor))
                    && !entries[j].is_dir
                {
                    return Err(corrupt("entry nested under a file"));
                }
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

            let mut entry = CatalogEntry {
                path,
                is_dir,
                mode,
                mtime_secs,
                mtime_nanos,
                size: 0,
                sha256: [0; 32],
                spans: Vec::new(),
                orig_offset: 0,
            };
            if !is_dir {
                entry.size = get_varint_u64(data, &mut pos, "UZ2D size")?;
                let sha_end = pos
                    .checked_add(32)
                    .filter(|&e| e <= data.len())
                    .ok_or_else(|| corrupt("truncated SHA-256"))?;
                entry.sha256.copy_from_slice(&data[pos..sha_end]);
                pos = sha_end;
                let span_count = get_varint_u64(data, &mut pos, "UZ2D span count")?;
                if span_count > segments.len() as u64 {
                    return Err(corrupt("more spans than segments"));
                }
                let mut covered = 0u64;
                let mut next_logical: Option<u64> = None;
                for _ in 0..span_count {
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
                        None => entry.orig_offset = logical,
                        Some(expected) if expected == logical => {}
                        Some(_) => return Err(corrupt("non-contiguous spans")),
                    }
                    next_logical = Some(logical + u64::from(span.len));
                    covered = covered
                        .checked_add(u64::from(span.len))
                        .ok_or_else(|| corrupt("span length overflow"))?;
                    entry.spans.push(span);
                }
                if covered != entry.size {
                    return Err(corrupt("spans do not cover the file size"));
                }
            }
            prev_path.clone_from(&entry.path);
            entries.push(entry);
        }
        if pos != data.len() {
            return Err(corrupt("trailing bytes after the last entry"));
        }

        let mut stream_order: Vec<usize> = (0..entries.len())
            .filter(|&i| !entries[i].is_dir && entries[i].size > 0)
            .collect();
        stream_order.sort_by_key(|&i| entries[i].orig_offset);
        for pair in stream_order.windows(2) {
            let (a, b) = (&entries[pair[0]], &entries[pair[1]]);
            if a.orig_offset + a.size > b.orig_offset {
                return Err(corrupt("overlapping file ranges"));
            }
        }
        Ok(Self {
            entries,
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
    if eof.len() != CATALOG_EOF_LEN || eof[12..] != CATALOG_EOF_MAGIC {
        return Err(Error::CorruptStream("missing UZ2D EOF pointer".into()));
    }
    let offset = u64::from_le_bytes(eof[..8].try_into().expect("8 bytes"));
    let len = u32::from_le_bytes(eof[8..12].try_into().expect("4 bytes"));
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

fn tail_has_catalog_magic(tail: &[u8]) -> bool {
    tail.len() == CATALOG_EOF_LEN && tail[12..] == CATALOG_EOF_MAGIC
}

/// For an indexed archive of `file_len` bytes, returns the length of the `UZv2` stream part:
/// the catalog offset for a `UZ2D` archive, `file_len` otherwise.
pub(crate) fn stream_len_before_catalog<R: Read + Seek>(reader: &mut R, file_len: u64) -> Result<u64> {
    if file_len < MIN_STREAM_LEN + (MIN_CATALOG_BODY + CATALOG_EOF_LEN) as u64 {
        return Ok(file_len);
    }
    reader.seek(SeekFrom::Start(file_len - CATALOG_EOF_LEN as u64))?;
    let mut eof = [0u8; CATALOG_EOF_LEN];
    read_exact_checked(reader, &mut eof, "archive tail")?;
    if !tail_has_catalog_magic(&eof) {
        return Ok(file_len);
    }
    Ok(parse_catalog_eof(&eof, file_len)?.0)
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
        PackSource::File(path) => {
            let mut f = File::open(path)?;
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
fn compress_piece(data: &[u8], opts: &ArchiveOptions) -> Result<(u32, Vec<RawSegment>)> {
    let mut member = Vec::with_capacity(data.len() / 2 + 256);
    compress_stream(&mut &data[..], &mut member, opts)?;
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
            let (_, mut segs) = compress_piece(&data[s..s + seg.orig_len as usize], opts)?;
            out.append(&mut segs);
        }
        return Ok((info.default_seg_bytes, out));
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
    Ok((info.default_seg_bytes, out))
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
                        PackSource::File(full)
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

/// Packs `inputs` into a `UZ2D` archive written to `writer` (sequential writes, no seeking).
///
/// The output depends only on the inputs and the codec options, never on `threads`.
///
/// # Errors
///
/// Returns [`Error::InvalidInput`] for invalid options, invalid or duplicate paths, a file nested
/// under a file, or a source whose size changed; codec and I/O errors otherwise.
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
        ..opts.archive.clone()
    };
    // The stream header must match the one each piece was coded under: take it from the codec.
    let (default_seg_bytes, _) = compress_piece(&[], &piece_opts)?;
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
    let parallel = clamp_workers(opts.archive.threads)
        .min((opts.archive.max_mem_bytes / budget).max(1))
        .max(1);

    let mut segments: Vec<SegmentSummary> = Vec::new();
    let mut orig_pos = 0u64;
    let mut global_crc = 0u32;
    let mut hashers: HashMap<usize, Sha256> = HashMap::new();

    for batch in pieces.chunks(parallel) {
        let mut datas = Vec::with_capacity(batch.len());
        for piece in batch {
            let mut data = Vec::with_capacity(piece.len);
            for item in &piece.items {
                let start = data.len();
                read_input_range(&inputs[item.entry], item.file_offset, item.len, &mut data)?;
                let h = hashers.entry(item.entry).or_default();
                h.update(&data[start..]);
                if item.file_offset + item.len as u64 == inputs[item.entry].size
                    && let Some(h) = hashers.remove(&item.entry)
                {
                    entries[item.entry].sha256 = h.finalize();
                }
            }
            datas.push(data);
        }

        let coded: Vec<Result<(u32, Vec<RawSegment>)>> = if datas.len() == 1 {
            vec![compress_piece(&datas[0], &piece_opts)]
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = datas
                    .iter()
                    .map(|d| s.spawn(|| compress_piece(d, &piece_opts)))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Error::InvalidInput("piece compression panicked".into()))
                        })
                    })
                    .collect()
            })
        };

        for ((piece, data), coded) in batch.iter().zip(&datas).zip(coded) {
            let (seg_bytes, raws) = coded?;
            if seg_bytes != default_seg_bytes {
                return Err(Error::InvalidInput("piece segment window changed".into()));
            }
            let seg_base = segments.len();
            let mut piece_seg_starts = Vec::with_capacity(raws.len());
            let mut piece_off = 0u64;
            for raw in raws {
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
            if piece_off != data.len() as u64 {
                return Err(Error::InvalidInput("piece segments do not cover the piece".into()));
            }
            if segments.len() > u32::MAX as usize {
                return Err(Error::InvalidInput("too many segments".into()));
            }
            global_crc = crc32_update(global_crc, data);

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
            orig_pos += data.len() as u64;
        }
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
    // Self-check: the catalog must pass the reader's own validation.
    DirCatalog::decode(&body, &index.segments)?;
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
        for bad in ["con", "a/NUL.txt", "lpt1", "a/b.", "a/b ", "a?b"] {
            assert!(!is_windows_safe_entry_path(bad), "{bad:?}");
        }
        assert!(is_windows_safe_entry_path("COM0") && is_windows_safe_entry_path("console"));
        assert_eq!(normalize_lookup_path(".\\a\\b/"), "a/b");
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
        assert_eq!(cat.entries()[2].orig_offset, 60);
        assert_eq!(cat.entries()[0].mtime_secs, -5);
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

    fn pack(files: &[(String, Vec<u8>)], threads: usize) -> (Vec<u8>, DirPackReport) {
        let mut inputs: Vec<PackInput> = files.iter().map(|(p, d)| PackInput::bytes(p, d)).collect();
        inputs.push(PackInput::dir("empty_dir"));
        inputs.push(PackInput::dir("d0"));
        let mut out = Vec::new();
        let report = pack_inputs(inputs, &mut out, &small_opts(threads)).unwrap();
        assert_eq!(report.archive_bytes, out.len() as u64);
        (out, report)
    }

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
            let entry = &reader.entries()[idx];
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

    #[test]
    fn uz2d_is_bit_identical_across_thread_counts() {
        let files = sample_inputs();
        let (one, _) = pack(&files, 1);
        let (many, _) = pack(&files, 8);
        assert_eq!(sha256(&one), sha256(&many));
    }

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
        let seg = reader.segments()[reader.entries()[idx].spans[0].seg_idx as usize];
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

    #[test]
    fn eof_pointer_bounds() {
        let file_len = 1000u64;
        let eof = encode_catalog_eof(900, 84);
        assert_eq!(parse_catalog_eof(&eof, file_len).unwrap(), (900, 84));
        assert!(parse_catalog_eof(&encode_catalog_eof(900, 83), file_len).is_err());
        assert!(parse_catalog_eof(&encode_catalog_eof(u64::MAX - 10, 84), file_len).is_err());
        assert!(parse_catalog_eof(&encode_catalog_eof(10, 974), file_len).is_err());
    }
}
