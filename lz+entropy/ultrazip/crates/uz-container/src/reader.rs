//! Random-access `UZv2` archive reader with $O(1)$ tail-index open, selective segment extraction,
//! positioned I/O, lazy shared-dictionary loading, and bounded decoded-segment LRU caching.

use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use uz_kernels::crc32::{crc32, crc32_update};
use uz_kernels::{CorePreference, Error, MemoryPlan, Result, SpareThreads, StreamDescriptor, StreamKind, Tier};
use uz_transforms::SharedPwDict;

use crate::catalog::{
    CatalogEntries, CatalogEntryRef, DEFAULT_CATALOG_DECODE_BYTES, DirCatalog, Sha256,
    is_windows_safe_entry_path, normalize_lookup_path, probe_catalog, sanitize_display_path,
    sha256,
};
use crate::format::{
    ARCHIVE_FLAG_HAS_INDEX, ARCHIVE_FLAG_SHARED_DICT, ARCHIVE_HEADER_LEN, ArchiveHeader,
    ArchiveInfo, DEFAULT_MAX_MEM_BYTES, END_TRAILER_LEN, INDEX_EOF_LEN, INDEX_HEADER_LEN,
    MAX_DESC_BYTES, MAX_INDEX_BYTES, MAX_SEGMENT_BYTES, MIN_MAX_MEM_BYTES,
    MIN_SEGMENT_RECORD_HEAD, RECORD_END, RECORD_SEGMENT, RECORD_SHARED_DICT,
    SEG_FLAG_BYPASS_STORE, SEG_FLAG_SHARED_WRT_DICT, SHARED_DICT_FLAG_RAW, SHARED_DICT_HEADER_LEN,
    SegmentHeader, SegmentSummary, SharedDictHeader, decode_footer_index_body,
    parse_index_eof_pointer, read_archive_header, read_end_trailer, read_exact_checked,
    read_segment_header, read_shared_dict_header, try_alloc_vec, try_reuse_vec,
};
use crate::pipeline::EndOnPanic;
use crate::scheduler::{
    BufPool, DecodeScratch, cb_decode_schedule, clamp_workers, decode_one_segment_reusing,
    decode_pool_caps, has_many_events, high_decode_schedule, worker_budget_for_tier,
};

/// Default byte capacity of [`ArchiveReader`]'s decoded-segment LRU cache (16 MiB).
pub const DEFAULT_READER_CACHE_BYTES: usize = 16 << 20;

/// Most segments that the cache holds. Its capacity counts their bytes alone, and tiny segments take
/// more memory to manage than they contain.
const MAX_CACHED_SEGMENTS: usize = 1 << 14;

/// Tail prefetch size used during [`ArchiveReader::open`] so small/medium `UZ2I` indices and
/// `EndTrailer` are parsed in a single positioned read.
const TAIL_PREFETCH_BYTES: usize = 64 << 10;

/// Positioned random-access byte source for [`ArchiveReader`].
///
/// Intentionally does not require `Send + Sync` on the base trait so thread-affine callers (such
/// as 7-Zip's single-threaded COM `IInStream` wrapped in [`SeekReadAdapter`]) can use
/// [`ArchiveReader`] while still dispatching owned compressed payloads to parallel decode workers.
/// Thread-safe sources like [`std::fs::File`] or `Arc<[u8]>` also allow concurrent `&ArchiveReader`
/// calls across threads.
pub trait PositionedRead {
    /// Total length of the underlying archive in bytes.
    fn byte_len(&self) -> Result<u64>;

    /// Returns `true` when the underlying source contains zero bytes.
    fn is_empty_source(&self) -> Result<bool> {
        Ok(self.byte_len()? == 0)
    }

    /// Fills `dst` completely with bytes starting at `offset`, returning
    /// [`Error::CorruptStream`] if EOF is encountered before `dst` is filled.
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()>;
}

impl PositionedRead for File {
    fn byte_len(&self) -> Result<u64> {
        Ok(self.metadata()?.len())
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            let file_len = self.byte_len()?;
            if offset > file_len {
                return Err(Error::CorruptStream("read offset exceeds archive length".into()));
            }
            return Ok(());
        }

        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut filled = 0usize;
            while filled < dst.len() {
                let cur_off = offset
                    .checked_add(filled as u64)
                    .ok_or_else(|| Error::CorruptStream("archive read offset overflow".into()))?;
                match self.seek_read(&mut dst[filled..], cur_off) {
                    Ok(0) => {
                        return Err(Error::CorruptStream("truncated archive file read".into()));
                    }
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(Error::Io(e)),
                }
            }
            Ok(())
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let mut filled = 0usize;
            while filled < dst.len() {
                let cur_off = offset
                    .checked_add(filled as u64)
                    .ok_or_else(|| Error::CorruptStream("archive read offset overflow".into()))?;
                match self.read_at(&mut dst[filled..], cur_off) {
                    Ok(0) => {
                        return Err(Error::CorruptStream("truncated archive file read".into()));
                    }
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(Error::Io(e)),
                }
            }
            Ok(())
        }

        #[cfg(not(any(windows, unix)))]
        {
            let mut cloned = self.try_clone()?;
            cloned.seek(SeekFrom::Start(offset))?;
            read_exact_checked(&mut cloned, dst, "archive file slice")
        }
    }
}

impl PositionedRead for [u8] {
    fn byte_len(&self) -> Result<u64> {
        Ok(self.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let start = usize::try_from(offset)
            .map_err(|_| Error::CorruptStream("archive slice offset overflow".into()))?;
        let end = start
            .checked_add(dst.len())
            .ok_or_else(|| Error::CorruptStream("archive slice length overflow".into()))?;
        let src = self
            .get(start..end)
            .ok_or_else(|| Error::CorruptStream("truncated archive byte slice".into()))?;
        dst.copy_from_slice(src);
        Ok(())
    }
}

impl PositionedRead for Vec<u8> {
    fn byte_len(&self) -> Result<u64> {
        Ok(self.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        self.as_slice().read_exact_at(offset, dst)
    }
}

impl<T: PositionedRead + ?Sized> PositionedRead for &T {
    fn byte_len(&self) -> Result<u64> {
        (**self).byte_len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        (**self).read_exact_at(offset, dst)
    }
}

impl<T: PositionedRead + ?Sized> PositionedRead for Arc<T> {
    fn byte_len(&self) -> Result<u64> {
        (**self).byte_len()
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        (**self).read_exact_at(offset, dst)
    }
}

/// Adapts any stateful `Read + Seek` stream into a [`PositionedRead`] by serializing each
/// `seek` + `read_exact` pair under an internal [`Mutex`].
pub struct SeekReadAdapter<R> {
    inner: Mutex<R>,
    len: u64,
}

impl<R: Read + Seek> SeekReadAdapter<R> {
    /// Wraps `reader`, probing its total byte length once via `SeekFrom::End(0)`.
    pub fn new(mut reader: R) -> Result<Self> {
        let len = reader.seek(SeekFrom::End(0))?;
        Ok(Self {
            inner: Mutex::new(reader),
            len,
        })
    }

    /// Wraps `reader` with a caller-supplied `len`, avoiding an initial end seek.
    pub fn with_known_len(reader: R, len: u64) -> Self {
        Self {
            inner: Mutex::new(reader),
            len,
        }
    }

    /// Consumes the adapter and returns the underlying stream.
    pub fn into_inner(self) -> R {
        self.inner.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<R: Read + Seek> PositionedRead for SeekReadAdapter<R> {
    fn byte_len(&self) -> Result<u64> {
        Ok(self.len)
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| Error::CorruptStream("archive stream offset overflow".into()))?;
        if end > self.len {
            return Err(Error::CorruptStream("truncated archive stream read".into()));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let mut guard = lock_unpoison(&self.inner);
        guard.seek(SeekFrom::Start(offset))?;
        read_exact_checked(&mut *guard, dst, "archive stream slice")
    }
}

/// Small stack-buffered sequential reader bounded to `[offset, limit)` over a [`PositionedRead`].
///
/// Lets `format::read_segment_header` parse variable-length `StreamDescriptor`s in a single small
/// positioned read without ever reading past `limit`.
struct PositionedWindowReader<'a, R: PositionedRead> {
    source: &'a R,
    pos: u64,
    limit: u64,
    buf: [u8; 512],
    buf_pos: usize,
    buf_len: usize,
}

impl<'a, R: PositionedRead> PositionedWindowReader<'a, R> {
    fn new(source: &'a R, start: u64, limit: u64) -> Self {
        Self {
            source,
            pos: start,
            limit,
            buf: [0u8; 512],
            buf_pos: 0,
            buf_len: 0,
        }
    }

    /// Logical archive offset of the next unconsumed byte.
    fn position(&self) -> u64 {
        self.pos - (self.buf_len - self.buf_pos) as u64
    }

    /// Drains any prefetched bytes remaining in the internal window buffer into `dst`.
    fn drain_buffered(&mut self, dst: &mut [u8]) -> usize {
        let avail = (self.buf_len - self.buf_pos).min(dst.len());
        if avail > 0 {
            dst[..avail].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + avail]);
            self.buf_pos += avail;
        }
        avail
    }
}

impl<R: PositionedRead> Read for PositionedWindowReader<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.buf_pos < self.buf_len {
            return Ok(self.drain_buffered(out));
        }
        let remaining = self.limit.saturating_sub(self.pos);
        if remaining == 0 {
            return Ok(0);
        }
        if out.len() >= self.buf.len() {
            let chunk = (out.len() as u64).min(remaining) as usize;
            self.source
                .read_exact_at(self.pos, &mut out[..chunk])
                .map_err(to_io_err)?;
            self.pos += chunk as u64;
            return Ok(chunk);
        }
        let refill = (self.buf.len() as u64).min(remaining) as usize;
        self.source
            .read_exact_at(self.pos, &mut self.buf[..refill])
            .map_err(to_io_err)?;
        self.pos += refill as u64;
        self.buf_pos = 0;
        self.buf_len = refill;
        Ok(self.drain_buffered(out))
    }
}

fn to_io_err(err: Error) -> io::Error {
    match err {
        Error::Io(e) => e,
        Error::CorruptStream(msg) => io::Error::new(io::ErrorKind::UnexpectedEof, msg),
        other => io::Error::other(other.to_string()),
    }
}

/// Options controlling memory bounds, worker threads, output quotas, and segment caching for
/// [`ArchiveReader`] extraction operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractOptions {
    /// Hard total memory ceiling in bytes across active workers and any loaded shared dictionary.
    pub max_mem_bytes: usize,
    /// Requested worker thread count (`0` selects available parallelism).
    pub threads: usize,
    /// Optional output byte quota rejecting requests whose output exceeds this limit.
    pub max_output_bytes: Option<u64>,
    /// Whether single-segment reads should populate the reader's bounded decoded-segment LRU cache.
    pub populate_cache: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            max_mem_bytes: DEFAULT_MAX_MEM_BYTES,
            threads: 0,
            max_output_bytes: None,
            populate_cache: true,
        }
    }
}

impl ExtractOptions {
    /// Validates extraction options before allocating or reading payloads.
    pub fn validate(&self, requested_output_bytes: u64) -> Result<()> {
        if self.max_mem_bytes < MIN_MAX_MEM_BYTES {
            return Err(Error::InvalidInput(format!(
                "decoder memory ceiling must be at least {MIN_MAX_MEM_BYTES} bytes (got {})",
                self.max_mem_bytes
            )));
        }
        if let Some(limit) = self.max_output_bytes
            && requested_output_bytes > limit
        {
            return Err(Error::InvalidInput(format!(
                "requested extraction of {requested_output_bytes} bytes exceeds {limit}-byte output quota"
            )));
        }
        Ok(())
    }
}

/// Telemetry receipt returned by [`ArchiveReader`] range and segment extraction calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExtractStats {
    /// Number of uncompressed output bytes delivered to the caller.
    pub bytes_written: u64,
    /// Total uncompressed segment bytes reconstructed by codec/store passes (excluding cache hits).
    pub bytes_decoded: u64,
    /// Number of physical segments decoded from the archive (excluding cache hits).
    pub segments_decoded: usize,
    /// Number of segment requests served directly from the in-memory LRU cache.
    pub cache_hits: usize,
}

/// Resolved intersection between a logical `[orig_offset, orig_offset + len)` request and one
/// physical archive segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentSpan {
    /// Zero-based segment index in [`ArchiveInfo::segments`].
    pub segment_index: usize,
    /// Start byte offset within the decoded segment (`0..orig_len`).
    pub slice_start: usize,
    /// Number of bytes to take from the decoded segment (`1..=orig_len - slice_start`).
    pub slice_len: usize,
}

/// The decoded segments used last. Two maps, so that neither a lookup nor an eviction walks them all.
struct SegmentLruCache {
    capacity_bytes: usize,
    used_bytes: usize,
    /// Each segment by its index, with the time of its last use.
    entries: BTreeMap<usize, (u64, Arc<[u8]>)>,
    /// The same segments by the time of their last use, so the next one to evict comes first.
    by_use: BTreeMap<u64, usize>,
    /// Counts the uses.
    clock: u64,
}

impl SegmentLruCache {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            used_bytes: 0,
            entries: BTreeMap::new(),
            by_use: BTreeMap::new(),
            clock: 0,
        }
    }

    fn get(&mut self, seg_idx: usize) -> Option<Arc<[u8]>> {
        let (used_at, buf) = self.entries.get_mut(&seg_idx)?;
        self.by_use.remove(used_at);
        self.clock += 1;
        *used_at = self.clock;
        self.by_use.insert(self.clock, seg_idx);
        Some(Arc::clone(buf))
    }

    fn insert(&mut self, seg_idx: usize, buf: Arc<[u8]>) {
        let len = buf.len();
        if len == 0 || len > self.capacity_bytes {
            return;
        }
        self.clock += 1;
        if let Some((used_at, old)) = self.entries.insert(seg_idx, (self.clock, buf)) {
            self.by_use.remove(&used_at);
            self.used_bytes -= old.len();
        }
        self.by_use.insert(self.clock, seg_idx);
        self.used_bytes += len;
        self.evict();
    }

    fn set_capacity(&mut self, capacity_bytes: usize) {
        self.capacity_bytes = capacity_bytes;
        self.evict();
    }

    /// Lets the segments that waited longest go until the others fit.
    fn evict(&mut self) {
        while self.used_bytes > self.capacity_bytes || self.entries.len() > MAX_CACHED_SEGMENTS {
            let Some((_, seg_idx)) = self.by_use.pop_first() else { break };
            if let Some((_, evicted)) = self.entries.remove(&seg_idx) {
                self.used_bytes -= evicted.len();
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.by_use.clear();
        self.used_bytes = 0;
    }
}

/// Random-access `UZv2` archive reader supporting $O(1)$ tail-indexed open, selective segment
/// decoding, arbitrary byte-range extraction, and bounded LRU segment caching.
pub struct ArchiveReader<R> {
    reader: R,
    header: ArchiveHeader,
    info: ArchiveInfo,
    shared_dict_hdr: Option<SharedDictHeader>,
    records_end_offset: u64,
    shared_dict: Mutex<Option<Arc<SharedPwDict>>>,
    cache: Mutex<SegmentLruCache>,
    catalog: Option<Arc<DirCatalog>>,
    /// Whole archive length, catalog and EOF pointer included.
    physical_len: u64,
}

impl ArchiveReader<File> {
    /// Opens a `UZv2` archive file from disk using lock-free positioned OS reads (`seek_read` on
    /// Windows, `pread` on Unix).
    pub fn open_file(path: &Path) -> Result<Self> {
        Self::open_file_with_catalog_budget(path, DEFAULT_CATALOG_DECODE_BYTES)
    }

    /// Opens a `UZv2` archive file from disk with an explicit `UZ2D` catalog decode memory budget.
    pub fn open_file_with_catalog_budget(path: &Path, catalog_decode_bytes: usize) -> Result<Self> {
        let file = File::open(path)?;
        Self::open_with_catalog_budget(file, catalog_decode_bytes)
    }
}

impl ArchiveReader<Vec<u8>> {
    /// Opens an in-memory `UZv2` archive buffer.
    pub fn open_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::open(bytes)
    }
}

impl<S: Read + Seek> ArchiveReader<SeekReadAdapter<S>> {
    /// Opens a seekable stream by wrapping it in [`SeekReadAdapter`].
    pub fn open_seekable(stream: S) -> Result<Self> {
        let adapter = SeekReadAdapter::new(stream)?;
        Self::open(adapter)
    }
}

impl<R: PositionedRead> ArchiveReader<R> {
    /// Opens a `UZv2` archive with the default 16 MiB decoded-segment LRU cache and
    /// [`DEFAULT_CATALOG_DECODE_BYTES`] (`128 MiB`) catalog decode budget.
    ///
    /// Reads only the archive header, shared-dictionary framing (without decoding dictionary
    /// bytes), and the `UZ2I` footer index + `EndTrailer` (or scans segment headers without
    /// reading payloads when unindexed). Zero segment payloads are decompressed during `open`.
    pub fn open(reader: R) -> Result<Self> {
        Self::open_with_cache_and_catalog_budget(
            reader,
            DEFAULT_READER_CACHE_BYTES,
            DEFAULT_CATALOG_DECODE_BYTES,
        )
    }

    /// Opens a `UZv2` archive with the default 16 MiB decoded-segment LRU cache and an explicit
    /// `UZ2D` catalog decode memory budget.
    pub fn open_with_catalog_budget(reader: R, catalog_decode_bytes: usize) -> Result<Self> {
        Self::open_with_cache_and_catalog_budget(
            reader,
            DEFAULT_READER_CACHE_BYTES,
            catalog_decode_bytes,
        )
    }

    /// Opens a `UZv2` archive with an explicit decoded-segment LRU cache capacity in bytes
    /// (`0` disables caching) and the default [`DEFAULT_CATALOG_DECODE_BYTES`] catalog budget.
    pub fn open_with_cache(reader: R, cache_capacity_bytes: usize) -> Result<Self> {
        Self::open_with_cache_and_catalog_budget(
            reader,
            cache_capacity_bytes,
            DEFAULT_CATALOG_DECODE_BYTES,
        )
    }

    /// Opens a `UZv2` archive with explicit decoded-segment LRU cache capacity and `UZ2D` catalog
    /// decode memory budget.
    pub fn open_with_cache_and_catalog_budget(
        reader: R,
        cache_capacity_bytes: usize,
        catalog_decode_bytes: usize,
    ) -> Result<Self> {
        let file_len = reader.byte_len()?;
        let min_archive_len = (ARCHIVE_HEADER_LEN + 1 + END_TRAILER_LEN) as u64;
        if file_len < min_archive_len {
            return Err(Error::CorruptStream("truncated UZv2 archive".into()));
        }

        // Prefetch up to 64 bytes at offset 0 (covers the 28-byte ArchiveHeader + 1-byte tag +
        // 17-byte SharedDictHeader in a single read). When the whole archive is <= 64 KiB, read
        // the entire file in one positioned I/O so indexed open performs 1 read total.
        let whole = if file_len <= TAIL_PREFETCH_BYTES as u64 {
            let mut whole = try_alloc_vec(file_len as usize, "small archive prefetch")?;
            reader.read_exact_at(0, &mut whole)?;
            Some(whole)
        } else {
            None
        };

        // A UZ2D directory archive is an indexed UZv2 stream followed by its catalog: open the
        // stream part, then validate the catalog against its segments.
        let probed = probe_catalog(&reader, file_len, whole.as_deref())?;
        let stream_len = probed.as_ref().map_or(file_len, |(offset, _)| *offset);
        let mut me = Self::open_from_prefetched(
            reader,
            stream_len,
            whole.as_deref().map(|w| &w[..stream_len as usize]),
            cache_capacity_bytes,
        )?;
        if let Some((_, body)) = probed {
            me.catalog = Some(Arc::new(DirCatalog::decode_with_budget(
                &body,
                &me.info.segments,
                catalog_decode_bytes,
            )?));
        }
        me.physical_len = file_len;
        Ok(me)
    }

    /// Opens a `UZ2D` directory archive, failing if it carries no catalog.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for a plain single-stream archive, or any [`Self::open`]
    /// error.
    pub fn open_catalog(reader: R) -> Result<Self> {
        Self::open_catalog_with_budget(reader, DEFAULT_CATALOG_DECODE_BYTES)
    }

    /// Opens a `UZ2D` directory archive with an explicit catalog decode memory budget, failing if
    /// it carries no catalog.
    pub fn open_catalog_with_budget(reader: R, catalog_decode_bytes: usize) -> Result<Self> {
        let me = Self::open_with_catalog_budget(reader, catalog_decode_bytes)?;
        if me.catalog.is_none() {
            return Err(Error::InvalidInput(
                "archive has no UZ2D directory catalog (single-stream UZv2)".into(),
            ));
        }
        Ok(me)
    }

    /// The `UZ2D` directory catalog, when the archive has one.
    pub fn catalog(&self) -> Option<&DirCatalog> {
        self.catalog.as_deref()
    }

    /// Catalog entries sorted by path (empty for a single-stream archive).
    pub fn entries(&self) -> CatalogEntries<'_> {
        self.catalog
            .as_deref()
            .map_or(CatalogEntries::empty(), DirCatalog::entries)
    }

    /// Index of the entry at `path` (`/` or `\` separators accepted).
    pub fn entry_index(&self, path: &str) -> Option<usize> {
        self.catalog.as_deref()?.find(&normalize_lookup_path(path))
    }

    /// Extracts catalog entry `index` into `out`, decoding only the segment(s) holding its bytes,
    /// and checks its SHA-256.
    ///
    /// Bytes reach `out` before the digest is known: on a [`Error::CorruptStream`] result the
    /// caller must discard what was written.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] for a bad index or a directory entry, and
    /// [`Error::CorruptStream`] on segment CRC or entry SHA-256 mismatch.
    pub fn extract_entry<W: Write>(
        &self,
        index: usize,
        out: &mut W,
        opts: &ExtractOptions,
    ) -> Result<ExtractStats> {
        let entry = self.entries().get(index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "entry index {index} out of bounds (entry count {})",
                self.entries().len()
            ))
        })?;
        if entry.is_dir {
            return Err(Error::InvalidInput(format!("'{}' is a directory", sanitize_display_path(entry.path))));
        }
        opts.validate(entry.size)?;
        let spans: Vec<SegmentSpan> = entry
            .spans
            .iter()
            .map(|s| SegmentSpan {
                segment_index: s.seg_idx as usize,
                slice_start: s.seg_offset as usize,
                slice_len: s.len as usize,
            })
            .collect();
        let mut hashing = HashingWriter {
            inner: out,
            hasher: Sha256::new(),
        };
        let stats = if spans.is_empty() {
            ExtractStats::default()
        } else {
            self.extract_spans(&spans, entry.size, &mut hashing, opts)?
        };
        if hashing.hasher.finalize() != entry.sha256 {
            return Err(sha256_mismatch(entry));
        }
        Ok(stats)
    }

    /// Extracts the entry at `path` (see [`Self::entry_index`]); same checks as
    /// [`Self::extract_entry`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] when no entry has that path.
    pub fn extract_entry_by_path<W: Write>(
        &self,
        path: &str,
        out: &mut W,
        opts: &ExtractOptions,
    ) -> Result<ExtractStats> {
        let index = self
            .entry_index(path)
            .ok_or_else(|| Error::InvalidInput(format!("no entry '{path}' in the archive")))?;
        self.extract_entry(index, out, opts)
    }

    /// Decodes every segment once, in order, checking each segment CRC-32, the global CRC-32 and
    /// every file's SHA-256 (archives without a catalog get the CRC checks only).
    ///
    /// # Errors
    ///
    /// Returns [`Error::CorruptStream`] on any mismatch, and [`Error::InvalidInput`] before decoding
    /// anything if the archive restores more than [`ExtractOptions::max_output_bytes`].
    pub fn verify_entries(&self, opts: &ExtractOptions) -> Result<ExtractStats> {
        opts.validate(self.info.total_orig_bytes)?;
        let mut sink = NullEntrySink;
        self.stream_entries(opts, &mut sink)
    }

    /// Unpacks every catalog entry under `dest` (created if missing; must be empty), decoding each
    /// segment once. Files are created with `create_new`, so nothing outside `dest` and nothing
    /// pre-existing is ever written; a file whose SHA-256 does not match is removed.
    ///
    /// On Unix a file gets the permission bits of its entry that the umask allows, never setuid,
    /// setgid or the sticky bit.
    ///
    /// Nobody else may write in `dest` meanwhile. The folders and files in it are created and opened by
    /// their paths, so whoever puts a link in place of a folder decides where the next files go.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] without a catalog, for a non-empty `dest`, for an entry name
    /// Windows cannot represent (on Windows), or, before it creates anything, if the archive restores
    /// more than [`ExtractOptions::max_output_bytes`]; I/O and integrity errors otherwise.
    pub fn unpack_to_dir(&self, dest: &Path, opts: &ExtractOptions) -> Result<UnpackReport> {
        opts.validate(self.info.total_orig_bytes)?;
        let catalog = self
            .catalog()
            .ok_or_else(|| Error::InvalidInput("archive has no UZ2D directory catalog".into()))?;
        std::fs::create_dir_all(dest)?;
        if std::fs::read_dir(dest)?.next().is_some() {
            return Err(Error::InvalidInput(format!(
                "destination '{}' is not empty",
                dest.display()
            )));
        }
        for entry in catalog.entries() {
            if cfg!(windows) && !is_windows_safe_entry_path(entry.path) {
                return Err(Error::InvalidInput(format!(
                    "entry '{}' cannot be created on Windows",
                    sanitize_display_path(entry.path)
                )));
            }
        }
        let mut report = UnpackReport::default();
        for entry in catalog.entries() {
            let target = entry_target(dest, entry.path);
            if entry.is_dir {
                std::fs::create_dir_all(&target)?;
                report.dirs += 1;
            } else if entry.size == 0 {
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let file = create_entry_file(&target, entry)?;
                if entry.sha256 != sha256(&[]) {
                    drop(file);
                    let _ = std::fs::remove_file(&target);
                    return Err(sha256_mismatch(entry));
                }
                apply_entry_metadata(&file, entry);
                report.files += 1;
            }
        }
        let mut sink = DirEntrySink {
            dest,
            open: None,
            files: 0,
        };
        let stats = self.stream_entries(opts, &mut sink);
        if let Some((file, path)) = sink.open.take() {
            drop(file);
            let _ = std::fs::remove_file(path);
        }
        let stats = stats?;
        report.files += sink.files;
        report.bytes = stats.bytes_written;
        Ok(report)
    }

    /// Streams the whole logical stream through `sink`, routing each file's bytes and checking
    /// CRCs and SHA-256 digests.
    fn stream_entries<S: EntrySink>(&self, opts: &ExtractOptions, sink: &mut S) -> Result<ExtractStats> {
        let empty: [u32; 0] = [];
        let (entries, order): (CatalogEntries<'_>, &[u32]) = match self.catalog() {
            Some(c) => (c.entries(), c.stream_order()),
            None => (CatalogEntries::empty(), &empty),
        };
        let mut router = EntryRouter {
            entries,
            order,
            cur: 0,
            pos: 0,
            hasher: Sha256::new(),
            in_entry: false,
            crc: 0,
            sink,
            err: None,
            written: 0,
        };
        let opts = ExtractOptions {
            max_output_bytes: None,
            populate_cache: false,
            ..opts.clone()
        };
        let mut stats = ExtractStats::default();
        // One call for each run of segments of one tier, hence a single one for what this program
        // writes. A call sizes its workers from its first segment, and the decode pipeline bounds
        // its own memory (workers + 1 segments in flight), whatever the length of the call.
        let mut start = 0usize;
        for run in self.info.segments.chunk_by(|a, b| a.tier == b.tier) {
            let indices: Vec<usize> = (start..start + run.len()).collect();
            start += run.len();
            let res = self.extract_segments(&indices, &mut router, &opts);
            if let Some(err) = router.err.take() {
                return Err(err);
            }
            let s = res?;
            stats.bytes_decoded += s.bytes_decoded;
            stats.segments_decoded += s.segments_decoded;
            stats.cache_hits += s.cache_hits;
        }
        if router.crc != self.info.global_crc32 {
            return Err(Error::CorruptStream("archive global CRC-32 mismatch".into()));
        }
        if router.cur != order.len() || router.in_entry {
            return Err(Error::CorruptStream("catalog entry extends past the stream".into()));
        }
        stats.bytes_written = router.written;
        Ok(stats)
    }

    fn open_from_prefetched(
        reader: R,
        file_len: u64,
        whole_file: Option<&[u8]>,
        cache_capacity_bytes: usize,
    ) -> Result<Self> {
        let head_len = (ARCHIVE_HEADER_LEN + 1 + SHARED_DICT_HEADER_LEN).min(file_len as usize);
        let mut head_stack = [0u8; ARCHIVE_HEADER_LEN + 1 + SHARED_DICT_HEADER_LEN];
        let head = match whole_file {
            Some(buf) => &buf[..head_len],
            None => {
                reader.read_exact_at(0, &mut head_stack[..head_len])?;
                &head_stack[..head_len]
            }
        };

        let header = read_archive_header(&mut Cursor::new(&head[..ARCHIVE_HEADER_LEN]))?;
        let has_dict = (header.flags & ARCHIVE_FLAG_SHARED_DICT) != 0;
        let (shared_dict_hdr, first_segment_offset) = if has_dict {
            let need = ARCHIVE_HEADER_LEN + 1 + SHARED_DICT_HEADER_LEN;
            if head.len() < need {
                return Err(Error::CorruptStream(
                    "truncated shared dictionary header".into(),
                ));
            }
            if head[ARCHIVE_HEADER_LEN] != RECORD_SHARED_DICT {
                return Err(Error::CorruptStream(
                    "archive flags a shared dictionary but its record is missing".into(),
                ));
            }
            let dict_hdr = read_shared_dict_header(&mut Cursor::new(
                &head[ARCHIVE_HEADER_LEN + 1..need],
            ))?;
            let dict_end = (ARCHIVE_HEADER_LEN as u64)
                .checked_add(dict_hdr.record_len())
                .ok_or_else(|| Error::CorruptStream("shared dictionary offset overflow".into()))?;
            if dict_end > file_len {
                return Err(Error::CorruptStream(
                    "truncated shared dictionary record".into(),
                ));
            }
            (Some(dict_hdr), dict_end)
        } else {
            if head[ARCHIVE_HEADER_LEN] == RECORD_SHARED_DICT {
                return Err(Error::CorruptStream(
                    "unexpected shared dictionary record without ARCHIVE_FLAG_SHARED_DICT".into(),
                ));
            }
            (None, ARCHIVE_HEADER_LEN as u64)
        };

        let has_index = (header.flags & ARCHIVE_FLAG_HAS_INDEX) != 0;
        let (info, records_end_offset) = if has_index {
            Self::load_indexed_metadata(
                &reader,
                &header,
                file_len,
                first_segment_offset,
                whole_file,
            )?
        } else {
            Self::scan_unindexed_metadata(&reader, &header, file_len, first_segment_offset)?
        };

        Ok(Self {
            reader,
            header,
            info,
            shared_dict_hdr,
            records_end_offset,
            shared_dict: Mutex::new(None),
            cache: Mutex::new(SegmentLruCache::new(cache_capacity_bytes)),
            catalog: None,
            physical_len: 0,
        })
    }

    fn load_indexed_metadata(
        reader: &R,
        header: &ArchiveHeader,
        file_len: u64,
        first_segment_offset: u64,
        whole_file: Option<&[u8]>,
    ) -> Result<(ArchiveInfo, u64)> {
        let min_indexed_len = first_segment_offset
            .checked_add((1 + END_TRAILER_LEN + INDEX_HEADER_LEN + 4 + INDEX_EOF_LEN) as u64)
            .ok_or_else(|| Error::CorruptStream("archive size overflow".into()))?;
        if file_len < min_indexed_len {
            return Err(Error::CorruptStream("truncated indexed UZv2 archive".into()));
        }

        let tail_owned: Vec<u8>;
        let (tail_start, tail): (u64, &[u8]) = match whole_file {
            Some(buf) => (0, buf),
            None => {
                let tail_len = (TAIL_PREFETCH_BYTES as u64).min(file_len) as usize;
                let start = file_len - tail_len as u64;
                let mut buf = try_alloc_vec(tail_len, "archive tail prefetch")?;
                reader.read_exact_at(start, &mut buf)?;
                tail_owned = buf;
                (start, &tail_owned)
            }
        };

        let eof_slice = &tail[tail.len() - INDEX_EOF_LEN..];
        let (index_offset, index_len) = parse_index_eof_pointer(eof_slice)?;
        let trailer_len = (1 + END_TRAILER_LEN) as u64;
        let min_index_off = first_segment_offset
            .checked_add(trailer_len)
            .ok_or_else(|| Error::CorruptStream("index offset overflow".into()))?;
        let expected_end = index_offset
            .checked_add(u64::from(index_len))
            .and_then(|v| v.checked_add(INDEX_EOF_LEN as u64));
        if index_offset < min_index_off || expected_end != Some(file_len) {
            return Err(Error::CorruptStream(
                "UZ2I EOF pointer points outside archive bounds".into(),
            ));
        }
        if index_len as usize > MAX_INDEX_BYTES {
            return Err(Error::CorruptStream(
                "UZ2I footer index exceeds safety limit".into(),
            ));
        }

        let records_end_offset = index_offset - trailer_len;
        let trailer_and_index_owned: Vec<u8>;
        let (trailer_slice, body_slice): (&[u8], &[u8]) = if records_end_offset >= tail_start {
            let rel_trailer = (records_end_offset - tail_start) as usize;
            let rel_index = (index_offset - tail_start) as usize;
            let rel_end = rel_index + index_len as usize;
            (
                &tail[rel_trailer..rel_index],
                &tail[rel_index..rel_end],
            )
        } else {
            let combined_len = (trailer_len as usize)
                .checked_add(index_len as usize)
                .ok_or_else(|| Error::CorruptStream("UZ2I footer read overflow".into()))?;
            let mut buf = try_alloc_vec(combined_len, "UZ2I trailer and footer index")?;
            reader.read_exact_at(records_end_offset, &mut buf)?;
            trailer_and_index_owned = buf;
            let split = trailer_len as usize;
            (
                &trailer_and_index_owned[..split],
                &trailer_and_index_owned[split..],
            )
        };

        let index = decode_footer_index_body(body_slice)?;
        if index.total_comp_bytes != file_len {
            return Err(Error::CorruptStream(
                "UZ2I footer index total_comp_bytes does not match archive length".into(),
            ));
        }

        // Cross-check EndTrailer right before UZ2I against the decoded FooterIndex.
        if trailer_slice[0] != RECORD_END {
            return Err(Error::CorruptStream(
                "missing RECORD_END marker before UZ2I footer index".into(),
            ));
        }
        let trailer = read_end_trailer(&mut Cursor::new(&trailer_slice[1..]))?;
        if trailer.total_orig_bytes != index.total_orig_bytes
            || trailer.segment_count as usize != index.segments.len()
            || trailer.global_crc32 != index.global_crc32
        {
            return Err(Error::CorruptStream(
                "EndTrailer metadata does not match UZ2I footer index".into(),
            ));
        }

        let has_dict = (header.flags & ARCHIVE_FLAG_SHARED_DICT) != 0;
        if index.segments.is_empty() {
            if first_segment_offset != records_end_offset {
                return Err(Error::CorruptStream(
                    "empty archive contains unexpected bytes before RECORD_END".into(),
                ));
            }
            if index.total_orig_bytes != 0 || index.global_crc32 != 0 {
                return Err(Error::CorruptStream(
                    "empty archive has non-zero original length or CRC-32".into(),
                ));
            }
        } else {
            if index.segments[0].comp_offset != first_segment_offset {
                return Err(Error::CorruptStream(
                    "first segment comp_offset does not match archive header/dictionary boundary"
                        .into(),
                ));
            }
            for seg in &index.segments {
                if seg.orig_len == 0 {
                    return Err(Error::CorruptStream(
                        "zero-length segment in UZ2I footer index".into(),
                    ));
                }
                if !has_dict && (seg.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
                    return Err(Error::CorruptStream(
                        "segment in UZ2I flags shared dictionary without archive flag".into(),
                    ));
                }
            }
            if let Some(last) = index.segments.last() {
                let last_min_end = last
                    .comp_offset
                    .checked_add(MIN_SEGMENT_RECORD_HEAD)
                    .and_then(|v| v.checked_add(u64::from(last.stored_len)));
                if last_min_end.is_none_or(|end| end > records_end_offset) {
                    return Err(Error::CorruptStream(
                        "last segment in UZ2I overlaps EndTrailer".into(),
                    ));
                }
            }
        }

        let info = ArchiveInfo {
            version: header.version,
            flags: header.flags,
            max_mem_bytes: header.max_mem_bytes,
            default_seg_bytes: header.default_seg_bytes,
            total_orig_bytes: index.total_orig_bytes,
            total_comp_bytes: index.total_comp_bytes,
            global_crc32: index.global_crc32,
            has_index: true,
            segments: index.segments,
        };
        Ok((info, records_end_offset))
    }

    fn scan_unindexed_metadata(
        reader: &R,
        header: &ArchiveHeader,
        file_len: u64,
        first_segment_offset: u64,
    ) -> Result<(ArchiveInfo, u64)> {
        let has_dict = (header.flags & ARCHIVE_FLAG_SHARED_DICT) != 0;
        let mut pos = first_segment_offset;
        let mut orig_offset = 0u64;
        let mut segments = Vec::new();

        loop {
            let mut win = PositionedWindowReader::new(reader, pos, file_len);
            let mut tag = [0u8; 1];
            read_exact_checked(&mut win, &mut tag, "segment record tag")?;
            match tag[0] {
                RECORD_SEGMENT => {
                    let comp_offset = pos;
                    let (seg_hdr, hdr_bytes) = read_segment_header(&mut win, MAX_DESC_BYTES)?;
                    if seg_hdr.orig_len == 0 {
                        return Err(Error::CorruptStream(
                            "zero-length segment in UZv2 archive".into(),
                        ));
                    }
                    if !has_dict && (seg_hdr.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
                        return Err(Error::CorruptStream(
                            "segment uses a shared dictionary the archive does not have".into(),
                        ));
                    }
                    let payload_end = comp_offset
                        .checked_add(1)
                        .and_then(|v| v.checked_add(hdr_bytes))
                        .and_then(|v| v.checked_add(u64::from(seg_hdr.stored_len)))
                        .ok_or_else(|| Error::CorruptStream("archive offset overflow".into()))?;
                    if payload_end > file_len {
                        return Err(Error::CorruptStream("truncated segment payload".into()));
                    }
                    segments.push(SegmentSummary {
                        orig_offset,
                        comp_offset,
                        orig_len: seg_hdr.orig_len,
                        stored_len: seg_hdr.stored_len,
                        tier: seg_hdr.tier,
                        kind: seg_hdr.desc.kind,
                        flags: seg_hdr.flags,
                    });
                    orig_offset = orig_offset
                        .checked_add(u64::from(seg_hdr.orig_len))
                        .ok_or_else(|| {
                            Error::CorruptStream("total original size overflow".into())
                        })?;
                    pos = payload_end;
                }
                RECORD_END => {
                    let trailer = read_end_trailer(&mut win)?;
                    if trailer.total_orig_bytes != orig_offset {
                        return Err(Error::CorruptStream(
                            "archive trailer total_orig_bytes mismatch".into(),
                        ));
                    }
                    if trailer.segment_count as usize != segments.len() {
                        return Err(Error::CorruptStream(
                            "archive trailer segment_count mismatch".into(),
                        ));
                    }
                    if segments.is_empty() && trailer.global_crc32 != 0 {
                        return Err(Error::CorruptStream(
                            "empty archive has non-zero global CRC-32".into(),
                        ));
                    }
                    let total_comp_bytes = pos
                        .checked_add(1 + END_TRAILER_LEN as u64)
                        .ok_or_else(|| Error::CorruptStream("archive size overflow".into()))?;
                    if total_comp_bytes != file_len {
                        return Err(Error::CorruptStream(
                            "unindexed archive has trailing bytes after EndTrailer".into(),
                        ));
                    }
                    let info = ArchiveInfo {
                        version: header.version,
                        flags: header.flags,
                        max_mem_bytes: header.max_mem_bytes,
                        default_seg_bytes: header.default_seg_bytes,
                        total_orig_bytes: trailer.total_orig_bytes,
                        total_comp_bytes,
                        global_crc32: trailer.global_crc32,
                        has_index: false,
                        segments,
                    };
                    return Ok((info, pos));
                }
                other => {
                    return Err(Error::CorruptStream(format!(
                        "unexpected archive record tag 0x{other:02x}"
                    )));
                }
            }
        }
    }

    /// Returns a reference to the underlying [`PositionedRead`] source.
    pub fn inner(&self) -> &R {
        &self.reader
    }

    /// Consumes the reader and returns the underlying [`PositionedRead`] source.
    pub fn into_inner(self) -> R {
        self.reader
    }

    /// Decoded fixed 28-byte [`ArchiveHeader`].
    pub fn header(&self) -> &ArchiveHeader {
        &self.header
    }

    /// Full [`ArchiveInfo`] metadata including segment summaries.
    pub fn info(&self) -> &ArchiveInfo {
        &self.info
    }

    /// Ordered slice of physical [`SegmentSummary`] entries.
    pub fn segments(&self) -> &[SegmentSummary] {
        &self.info.segments
    }

    /// Total uncompressed stream size in bytes.
    pub fn total_orig_bytes(&self) -> u64 {
        self.info.total_orig_bytes
    }

    /// Total compressed size of the `UZv2` stream in bytes (a `UZ2D` catalog excluded).
    pub fn total_comp_bytes(&self) -> u64 {
        self.info.total_comp_bytes
    }

    /// Whole archive length in bytes: the stream plus, for `UZ2D`, its catalog and EOF pointer.
    pub fn physical_len(&self) -> u64 {
        self.physical_len
    }

    /// Evicts all decoded segments currently held in the LRU cache.
    pub fn clear_cache(&self) {
        lock_unpoison(&self.cache).clear();
    }

    /// Total uncompressed bytes currently resident in the decoded-segment LRU cache.
    pub fn cached_bytes(&self) -> usize {
        lock_unpoison(&self.cache).used_bytes
    }

    /// Changes how many bytes of decoded segments the cache may hold, [`MAX_SEGMENT_BYTES`] at most,
    /// and evicts what no longer fits. It starts at [`DEFAULT_READER_CACHE_BYTES`], or at what
    /// [`Self::open_with_cache`] was given.
    ///
    /// The cache never holds a segment larger than itself. Whoever reads small parts of an archive one
    /// after the other should make it as large as the largest `orig_len` of [`Self::segments`]: each
    /// part would decode its segment again otherwise.
    ///
    /// These bytes come on top of [`ExtractOptions::max_mem_bytes`], except when a read decodes several
    /// segments of a High or Balanced archive: it counts them, and may run fewer threads.
    pub fn set_cache_capacity(&self, max_bytes: usize) {
        lock_unpoison(&self.cache).set_capacity(max_bytes.min(MAX_SEGMENT_BYTES));
    }

    /// Maps a logical uncompressed byte range `[orig_offset, orig_offset + len)` onto the exact
    /// sequence of intersecting physical segments in $O(\log S)$ time without performing any I/O.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidInput`] if `orig_offset + len` overflows or exceeds
    /// [`Self::total_orig_bytes`].
    pub fn resolve_range(&self, orig_offset: u64, len: u64) -> Result<Vec<SegmentSpan>> {
        let end = orig_offset
            .checked_add(len)
            .ok_or_else(|| Error::InvalidInput("requested byte range overflows u64".into()))?;
        if end > self.info.total_orig_bytes {
            return Err(Error::InvalidInput(format!(
                "requested byte range [{orig_offset}..{end}) exceeds archive uncompressed size {}",
                self.info.total_orig_bytes
            )));
        }
        if len == 0 {
            return Ok(Vec::new());
        }

        let segs = &self.info.segments;
        let first = segs.partition_point(|s| s.orig_offset + u64::from(s.orig_len) <= orig_offset);
        let count = segs[first..].partition_point(|s| s.orig_offset < end);
        let mut spans = Vec::with_capacity(count);
        for (rel, seg) in segs[first..first + count].iter().enumerate() {
            let seg_idx = first + rel;
            let seg_end = seg.orig_offset + u64::from(seg.orig_len);
            let inter_start = orig_offset.max(seg.orig_offset);
            let inter_end = end.min(seg_end);
            debug_assert!(inter_end > inter_start);
            spans.push(SegmentSpan {
                segment_index: seg_idx,
                slice_start: (inter_start - seg.orig_offset) as usize,
                slice_len: (inter_end - inter_start) as usize,
            });
        }
        Ok(spans)
    }

    /// Selectively decodes and CRC-32-verifies one physical segment by index, consulting and
    /// updating the bounded LRU cache when `opts.populate_cache` is enabled.
    pub fn extract_segment(
        &self,
        segment_index: usize,
        opts: &ExtractOptions,
    ) -> Result<Arc<[u8]>> {
        let summary = *self.info.segments.get(segment_index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "segment index {segment_index} out of bounds (segment count {})",
                self.info.segments.len()
            ))
        })?;
        opts.validate(u64::from(summary.orig_len))?;
        let (buf, _) = self.extract_segment_counted(segment_index, opts)?;
        Ok(buf)
    }

    fn extract_segment_counted(
        &self,
        segment_index: usize,
        opts: &ExtractOptions,
    ) -> Result<(Arc<[u8]>, bool)> {
        let summary = *self.info.segments.get(segment_index).ok_or_else(|| {
            Error::InvalidInput(format!(
                "segment index {segment_index} out of bounds (segment count {})",
                self.info.segments.len()
            ))
        })?;
        if opts.max_mem_bytes < MIN_MAX_MEM_BYTES {
            return Err(Error::InvalidInput(format!(
                "decoder memory ceiling must be at least {MIN_MAX_MEM_BYTES} bytes (got {})",
                opts.max_mem_bytes
            )));
        }

        if let Some(cached) = lock_unpoison(&self.cache).get(segment_index) {
            return Ok((cached, true));
        }

        let dict = if (summary.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
            Some(self.ensure_shared_dict(opts.max_mem_bytes)?)
        } else {
            None
        };
        let pool_mem = self.pool_mem_after_dict(opts.max_mem_bytes, dict.as_deref());
        let (seg_hdr, payload) = self.read_validated_segment(segment_index, pool_mem)?;
        let needed = decode_budget_for_segment(&seg_hdr, &self.header, pool_mem)?;
        let budget = if is_cm_tier(seg_hdr.tier) {
            needed
        } else {
            pool_mem
        };
        let spare = SpareThreads::new(clamp_workers(opts.threads));
        let _cores = CorePreference::for_threads(opts.threads).worker();
        let decoded = decode_one_segment(seg_hdr, payload, budget, &spare, dict.as_deref())?;
        let arc_buf: Arc<[u8]> = Arc::from(decoded);
        if opts.populate_cache {
            lock_unpoison(&self.cache).insert(segment_index, Arc::clone(&arc_buf));
        }
        Ok((arc_buf, false))
    }

    /// Selectively extracts an ordered slice of segment indices into `out` without touching any
    /// unrequested segments.
    pub fn extract_segments<W: Write>(
        &self,
        segment_indices: &[usize],
        out: &mut W,
        opts: &ExtractOptions,
    ) -> Result<ExtractStats> {
        let mut total_bytes = 0u64;
        for &idx in segment_indices {
            let seg = self.info.segments.get(idx).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "segment index {idx} out of bounds (segment count {})",
                    self.info.segments.len()
                ))
            })?;
            total_bytes = total_bytes
                .checked_add(u64::from(seg.orig_len))
                .ok_or_else(|| Error::InvalidInput("requested segments overflow u64".into()))?;
        }
        opts.validate(total_bytes)?;
        if segment_indices.is_empty() {
            return Ok(ExtractStats::default());
        }

        let spans: Vec<SegmentSpan> = segment_indices
            .iter()
            .map(|&idx| SegmentSpan {
                segment_index: idx,
                slice_start: 0,
                slice_len: self.info.segments[idx].orig_len as usize,
            })
            .collect();
        self.extract_spans(&spans, total_bytes, out, opts)
    }

    /// Extracts an arbitrary logical byte span `[orig_offset, orig_offset + len)` from the
    /// uncompressed stream into `out`.
    ///
    /// Decodes **only** the physical segments intersecting `[orig_offset, orig_offset + len)`.
    /// Single-segment sub-ranges use the zero-spawn direct path + bounded LRU cache; multi-segment
    /// spans use a bounded `K`-worker `std::thread::scope` parallel pipeline.
    pub fn extract_range<W: Write>(
        &self,
        orig_offset: u64,
        len: u64,
        out: &mut W,
        opts: &ExtractOptions,
    ) -> Result<ExtractStats> {
        opts.validate(len)?;
        let spans = self.resolve_range(orig_offset, len)?;
        if spans.is_empty() {
            return Ok(ExtractStats::default());
        }
        self.extract_spans(&spans, len, out, opts)
    }

    /// Extracts `[orig_offset, orig_offset + len)` directly into a newly allocated `Vec<u8>`.
    pub fn extract_range_to_vec(
        &self,
        orig_offset: u64,
        len: u64,
        opts: &ExtractOptions,
    ) -> Result<Vec<u8>> {
        opts.validate(len)?;
        let _ = self.resolve_range(orig_offset, len)?;
        let cap = usize::try_from(len)
            .map_err(|_| Error::InvalidInput("requested range exceeds platform usize".into()))?;
        let mut out = Vec::new();
        out.try_reserve_exact(cap).map_err(|_| {
            Error::InvalidInput("allocation failed for requested extraction buffer".into())
        })?;
        self.extract_range(orig_offset, len, &mut out, opts)?;
        debug_assert_eq!(out.len(), cap);
        Ok(out)
    }

    /// Filesystem / stream-style positioned read at `orig_offset` into `dst`, clamping cleanly at
    /// [`Self::total_orig_bytes`] and returning the number of bytes copied (`0` at or past EOF).
    pub fn read_at(
        &self,
        orig_offset: u64,
        dst: &mut [u8],
        opts: &ExtractOptions,
    ) -> Result<usize> {
        if dst.is_empty() || orig_offset >= self.info.total_orig_bytes {
            opts.validate(0)?;
            return Ok(0);
        }
        let avail = self.info.total_orig_bytes - orig_offset;
        let to_read = (dst.len() as u64).min(avail);
        let n = to_read as usize;
        let mut cursor = &mut dst[..n];
        let stats = self.extract_range(orig_offset, to_read, &mut cursor, opts)?;
        debug_assert_eq!(stats.bytes_written, to_read);
        Ok(n)
    }

    fn extract_spans(
        &self,
        spans: &[SegmentSpan],
        expected_bytes: u64,
        out: &mut dyn Write,
        opts: &ExtractOptions,
    ) -> Result<ExtractStats> {
        if spans.len() == 1 {
            let span = spans[0];
            let (seg_buf, hit) = self.extract_segment_counted(span.segment_index, opts)?;
            let slice = &seg_buf[span.slice_start..span.slice_start + span.slice_len];
            out.write_all(slice)?;
            return Ok(ExtractStats {
                bytes_written: span.slice_len as u64,
                bytes_decoded: if hit { 0 } else { seg_buf.len() as u64 },
                segments_decoded: usize::from(!hit),
                cache_hits: usize::from(hit),
            });
        }

        // Check whether any requested segment requires the archive's shared dictionary.
        let needs_dict = spans.iter().any(|sp| {
            (self.info.segments[sp.segment_index].flags & SEG_FLAG_SHARED_WRT_DICT) != 0
        });
        let dict = if needs_dict {
            Some(self.ensure_shared_dict(opts.max_mem_bytes)?)
        } else {
            None
        };
        let pool_mem = self.pool_mem_after_dict(opts.max_mem_bytes, dict.as_deref());

        // Deduplicate work when adjacent/repeated spans touch the same segment, and check cache.
        let mut cached_hits = 0usize;
        let mut pre_resolved: Vec<Option<Arc<[u8]>>> = Vec::with_capacity(spans.len());
        let mut uncached_indices: Vec<usize> = Vec::new();
        {
            let mut cache = lock_unpoison(&self.cache);
            for sp in spans {
                if let Some(hit) = cache.get(sp.segment_index) {
                    cached_hits += 1;
                    pre_resolved.push(Some(hit));
                } else {
                    pre_resolved.push(None);
                    uncached_indices.push(sp.segment_index);
                }
            }
        }

        let Some(&first_seg_idx) = uncached_indices.first() else {
            for (sp, buf) in spans.iter().zip(pre_resolved.iter().flatten()) {
                out.write_all(&buf[sp.slice_start..sp.slice_start + sp.slice_len])?;
            }
            out.flush()?;
            return Ok(ExtractStats {
                bytes_written: expected_bytes,
                bytes_decoded: 0,
                segments_decoded: 0,
                cache_hits: cached_hits,
            });
        };
        let (first_hdr, first_payload) = self.read_validated_segment(first_seg_idx, pool_mem)?;
        let first_needed = decode_budget_for_segment(&first_hdr, &self.header, pool_mem)?;

        let requested_workers = clamp_workers(opts.threads);
        let spare = &SpareThreads::new(requested_workers);
        let affinity = CorePreference::for_threads(opts.threads);
        let _cores = affinity.worker();
        // A High archive sizes its workers from the profiles its header allows, as the streaming
        // decoder does; each segment then gets a slot only if it fits one, else decodes alone.
        // Beside the workers this reader holds the cache hits taken above (at most the cache
        // capacity) and, when it fills the cache, the cache itself plus the copy each insertion
        // makes of a restored segment (at most twice the segment window).
        let cache_capacity = lock_unpoison(&self.cache).capacity_bytes;
        let held_by_cache = if opts.populate_cache {
            cache_capacity
                .saturating_mul(2)
                .saturating_add((self.header.default_seg_bytes as usize).saturating_mul(2))
        } else {
            cache_capacity
        };
        let high = high_decode_schedule(
            &first_hdr,
            &first_payload,
            &self.header,
            pool_mem.saturating_sub(held_by_cache),
            opts.threads,
        );
        let cb = if high.is_none() {
            cb_decode_schedule(
                &first_hdr,
                &first_payload,
                &self.header,
                pool_mem.saturating_sub(held_by_cache),
                opts.threads,
            )
        } else {
            None
        };
        let active_workers = if uncached_indices.len() <= 1
            || requested_workers <= 1
            || first_hdr.tier == Tier::Hutter1T
            || !cfg!(feature = "multi-thread")
        {
            1
        } else if let Some(h) = &high {
            h.workers.min(uncached_indices.len())
        } else if let Some(c) = &cb {
            c.workers.min(uncached_indices.len())
        } else if first_hdr.tier == Tier::High
            || (cfg!(feature = "cb") && first_hdr.tier == Tier::Balanced)
        {
            // A High/Balanced first segment too large for a slot: everything decodes in turn.
            1
        } else {
            let mem_slots = (pool_mem / first_needed.max(1)).max(1);
            requested_workers.min(mem_slots).min(uncached_indices.len())
        };

        let mut stats = ExtractStats {
            bytes_written: 0,
            bytes_decoded: 0,
            segments_decoded: 0,
            cache_hits: cached_hits,
        };

        let seg_default = self.header.default_seg_bytes as usize;
        let recycle_cap = seg_default.saturating_add(seg_default / 64 + (128 << 10));
        let is_turbo_dec = first_hdr.tier == Tier::Turbo;
        let reuse_out = is_turbo_dec && !opts.populate_cache;
        let (pool_cap, out_pool_cap) = if is_turbo_dec {
            decode_pool_caps(active_workers, pool_mem, recycle_cap)
        } else {
            (0, 0)
        };

        if active_workers <= 1 {
            let mut dec_scratch = DecodeScratch::new();
            let mut payload_pool = BufPool::new(pool_cap, recycle_cap);
            let mut out_pool = BufPool::new(out_pool_cap, recycle_cap);
            let mut first_pending = Some((first_seg_idx, first_hdr, first_payload, first_needed));
            let mut last_decoded: Option<(usize, Vec<u8>)> = None;

            for (i, sp) in spans.iter().enumerate() {
                let seg_buf: &[u8] = if let Some(hit) = &pre_resolved[i] {
                    hit
                } else if let Some((prev_idx, prev_buf)) = &last_decoded
                    && *prev_idx == sp.segment_index
                {
                    stats.cache_hits += 1;
                    prev_buf
                } else {
                    // The buffer of the segment before this one serves again.
                    if let Some((_, used)) = last_decoded.take() {
                        out_pool.push(used);
                    }
                    let (hdr, payload, needed) = match first_pending.take() {
                        Some((idx, h, p, n)) if idx == sp.segment_index => (h, p, n),
                        _ => {
                            let (h, p) = self.read_validated_segment_reusing(
                                sp.segment_index,
                                pool_mem,
                                payload_pool.pop(),
                            )?;
                            let n = decode_budget_for_segment(&h, &self.header, pool_mem)?;
                            (h, p, n)
                        }
                    };
                    let budget = if is_cm_tier(hdr.tier) { needed } else { pool_mem };
                    let transformed_reuse = pop_holding(&mut out_pool, hdr.transformed_len);
                    let out_reuse = pop_holding(&mut out_pool, hdr.orig_len);
                    let (raw, rec_p, rec_s) = decode_one_segment_reusing(
                        hdr,
                        payload,
                        budget,
                        spare,
                        dict.as_deref(),
                        &mut dec_scratch,
                        transformed_reuse,
                        out_reuse,
                    )?;
                    if let Some(p) = rec_p {
                        payload_pool.push(p);
                    }
                    if let Some(s) = rec_s {
                        out_pool.push(s);
                    }
                    stats.bytes_decoded += raw.len() as u64;
                    stats.segments_decoded += 1;
                    if opts.populate_cache {
                        let shared: Arc<[u8]> = Arc::from(raw.as_slice());
                        lock_unpoison(&self.cache).insert(sp.segment_index, shared);
                    }
                    &last_decoded.insert((sp.segment_index, raw)).1
                };
                out.write_all(&seg_buf[sp.slice_start..sp.slice_start + sp.slice_len])?;
                stats.bytes_written += sp.slice_len as u64;
            }
            out.flush()?;
            debug_assert_eq!(stats.bytes_written, expected_bytes);
            return Ok(stats);
        }

        // Parallel K-worker pipeline: coordinator thread performs all PositionedRead calls and
        // ordered writes while scoped worker threads decode compressed payloads concurrently.
        let worker_budget = pool_mem / active_workers;
        let max_in_flight = active_workers.saturating_add(1);

        struct DecodeJob {
            seq: usize,
            header: SegmentHeader,
            payload: Vec<u8>,
            budget: usize,
        }
        struct DecodePipe {
            in_queue: VecDeque<DecodeJob>,
            ready: BTreeMap<usize, Vec<u8>>,
            free_payload: BufPool,
            free_out: BufPool,
            eof: bool,
            err: Option<Error>,
        }

        let pipe = Mutex::new(DecodePipe {
            in_queue: VecDeque::with_capacity(max_in_flight),
            ready: BTreeMap::new(),
            free_payload: BufPool::new(pool_cap, recycle_cap),
            free_out: BufPool::new(out_pool_cap, recycle_cap),
            eof: false,
            err: None,
        });
        let cv_work = Condvar::new();
        let cv_main = Condvar::new();
        let dict_ref = dict.as_deref();
        let fail_pipe = |e: Error| {
            let mut st = lock_unpoison(&pipe);
            if st.err.is_none() {
                st.err = Some(e);
            }
            st.eof = true;
            cv_work.notify_all();
            cv_main.notify_all();
        };
        let end_on_panic = || EndOnPanic(|| fail_pipe(Error::CorruptStream("a decoder thread panicked".into())));

        std::thread::scope(|scope| {
            let _end = end_on_panic();
            for _ in 0..active_workers {
                scope.spawn(|| {
                    let _end = end_on_panic();
                    let _cores = affinity.worker();
                    let mut dec_scratch = DecodeScratch::new();
                    loop {
                        let (job, t_reuse, o_reuse) = {
                            let mut st = lock_unpoison(&pipe);
                            loop {
                                if st.err.is_some() {
                                    return;
                                }
                                if let Some(j) = st.in_queue.pop_front() {
                                    let tr = st.free_out.pop();
                                    let or = st.free_out.pop();
                                    break (j, tr, or);
                                }
                                if st.eof {
                                    return;
                                }
                                st = wait_unpoison(&cv_work, st);
                            }
                        };
                        match decode_one_segment_reusing(
                            job.header,
                            job.payload,
                            job.budget,
                            spare,
                            dict_ref,
                            &mut dec_scratch,
                            t_reuse,
                            o_reuse,
                        ) {
                            Ok((raw, rec_p, rec_s)) => {
                                let mut st = lock_unpoison(&pipe);
                                if st.err.is_some() {
                                    return;
                                }
                                if let Some(p) = rec_p {
                                    st.free_payload.push(p);
                                }
                                if let Some(s) = rec_s {
                                    st.free_out.push(s);
                                }
                                st.ready.insert(job.seq, raw);
                                cv_main.notify_one();
                            }
                            Err(e) => {
                                fail_pipe(e);
                                return;
                            }
                        }
                    }
                });
            }

            let _coordinator = affinity.coordinator();
            let mut first_pending = Some((first_seg_idx, first_hdr, first_payload, first_needed));
            let mut next_span_to_submit = 0usize;
            let mut next_span_to_write = 0usize;
            let mut in_flight_jobs = 0usize;

            let mut emit_slice = |sp: SegmentSpan, raw: &[u8], decoded_fresh: bool| -> Result<()> {
                if decoded_fresh {
                    stats.bytes_decoded += raw.len() as u64;
                    stats.segments_decoded += 1;
                }
                out.write_all(&raw[sp.slice_start..sp.slice_start + sp.slice_len])?;
                stats.bytes_written += sp.slice_len as u64;
                Ok(())
            };

            loop {
                // Drain consecutive ready outputs in strict span order.
                loop {
                    if next_span_to_write >= spans.len() {
                        break;
                    }
                    if let Some(hit) = &pre_resolved[next_span_to_write] {
                        if let Err(e) = emit_slice(spans[next_span_to_write], hit, false) {
                            fail_pipe(e);
                            return;
                        }
                        next_span_to_write += 1;
                        continue;
                    }
                    let ready_raw = {
                        let mut st = lock_unpoison(&pipe);
                        if st.err.is_some() {
                            return;
                        }
                        st.ready.remove(&next_span_to_write)
                    };
                    let Some(raw) = ready_raw else { break };
                    in_flight_jobs -= 1;
                    let sp = spans[next_span_to_write];
                    if let Err(e) = emit_slice(sp, &raw, true) {
                        fail_pipe(e);
                        return;
                    }
                    if opts.populate_cache {
                        lock_unpoison(&self.cache).insert(sp.segment_index, Arc::from(raw));
                    } else if reuse_out {
                        lock_unpoison(&pipe).free_out.push(raw);
                    }
                    next_span_to_write += 1;
                }

                // Advance `next_span_to_submit` past pre-resolved cache hits.
                while next_span_to_submit < spans.len()
                    && pre_resolved[next_span_to_submit].is_some()
                {
                    next_span_to_submit += 1;
                }

                if next_span_to_submit < spans.len() && in_flight_jobs < max_in_flight {
                    let seq = next_span_to_submit;
                    let seg_idx = spans[seq].segment_index;
                    let read_res = match first_pending.take() {
                        Some((idx, h, p, n)) if idx == seg_idx => Ok((h, p, n)),
                        other => {
                            first_pending = other;
                            let p_reuse = lock_unpoison(&pipe).free_payload.pop();
                            self.read_validated_segment_reusing(seg_idx, pool_mem, p_reuse)
                                .and_then(|(h, p)| {
                                    let n = decode_budget_for_segment(&h, &self.header, pool_mem)?;
                                    Ok((h, p, n))
                                })
                        }
                    };
                    let (hdr, payload, needed) = match read_res {
                        Ok(v) => v,
                        Err(e) => {
                            fail_pipe(e);
                            return;
                        }
                    };

                    let heavy = match (&high, &cb) {
                        (Some(h), _) => !h.fits(&hdr, &payload),
                        (_, Some(c)) => !c.fits(&hdr, &payload),
                        (None, None) => {
                            hdr.tier == Tier::High
                                || hdr.tier == Tier::Hutter1T
                                || needed > worker_budget
                                || has_many_events(&hdr, seg_default)
                        }
                    };
                    if heavy {
                        // Drain in-flight worker jobs so total RAM stays within `opts.max_mem_bytes`,
                        // then decode this heavy segment inline with the full `pool_mem` ceiling.
                        while next_span_to_write < seq {
                            if let Some(hit) = &pre_resolved[next_span_to_write] {
                                if let Err(e) = emit_slice(spans[next_span_to_write], hit, false) {
                                    fail_pipe(e);
                                    return;
                                }
                                next_span_to_write += 1;
                                continue;
                            }
                            let ready_raw = {
                                let mut st = lock_unpoison(&pipe);
                                while st.err.is_none()
                                    && !st.ready.contains_key(&next_span_to_write)
                                {
                                    st = wait_unpoison(&cv_main, st);
                                }
                                if st.err.is_some() {
                                    return;
                                }
                                st.ready.remove(&next_span_to_write)
                            };
                            if let Some(raw) = ready_raw {
                                in_flight_jobs -= 1;
                                let sp = spans[next_span_to_write];
                                if let Err(e) = emit_slice(sp, &raw, true) {
                                    fail_pipe(e);
                                    return;
                                }
                                if opts.populate_cache {
                                    lock_unpoison(&self.cache)
                                        .insert(sp.segment_index, Arc::from(raw));
                                } else if reuse_out {
                                    lock_unpoison(&pipe).free_out.push(raw);
                                }
                                next_span_to_write += 1;
                            }
                        }
                        let inline_budget = if is_cm_tier(hdr.tier) { needed } else { pool_mem };
                        match decode_one_segment(hdr, payload, inline_budget, spare, dict_ref) {
                            Ok(raw) => {
                                let sp = spans[seq];
                                if let Err(e) = emit_slice(sp, &raw, true) {
                                    fail_pipe(e);
                                    return;
                                }
                                if opts.populate_cache {
                                    lock_unpoison(&self.cache)
                                        .insert(sp.segment_index, Arc::from(raw));
                                }
                                next_span_to_write = seq + 1;
                                next_span_to_submit = seq + 1;
                                continue;
                            }
                            Err(e) => {
                                fail_pipe(e);
                                return;
                            }
                        }
                    }

                    let seg_budget = if high.is_some() || cb.is_some() {
                        // High/Balanced plans admit profiles as the sequential path does; the slot
                        // count, not the plan, keeps the total within the ceiling.
                        pool_mem
                    } else if is_cm_tier(hdr.tier) {
                        needed
                    } else {
                        worker_budget
                    };
                    {
                        let mut st = lock_unpoison(&pipe);
                        if st.err.is_some() {
                            return;
                        }
                        st.in_queue.push_back(DecodeJob {
                            seq,
                            header: hdr,
                            payload,
                            budget: seg_budget,
                        });
                    }
                    in_flight_jobs += 1;
                    next_span_to_submit += 1;
                    cv_work.notify_one();
                    continue;
                }

                if next_span_to_submit >= spans.len() {
                    let mut st = lock_unpoison(&pipe);
                    if !st.eof {
                        st.eof = true;
                        cv_work.notify_all();
                    }
                    if next_span_to_write >= spans.len() {
                        break;
                    }
                }

                let mut st = lock_unpoison(&pipe);
                while st.err.is_none() && !st.ready.contains_key(&next_span_to_write) {
                    st = wait_unpoison(&cv_main, st);
                }
                if st.err.is_some() {
                    return;
                }
            }
        });

        let st = pipe.into_inner().unwrap_or_else(PoisonError::into_inner);
        if let Some(err) = st.err {
            return Err(err);
        }
        out.flush()?;
        debug_assert_eq!(stats.bytes_written, expected_bytes);
        Ok(stats)
    }

    fn pool_mem_after_dict(&self, max_mem_bytes: usize, dict: Option<&SharedPwDict>) -> usize {
        max_mem_bytes
            .saturating_sub(dict.map_or(0, SharedPwDict::heap_bytes))
            .max(MIN_MAX_MEM_BYTES)
    }

    fn ensure_shared_dict(&self, max_mem_bytes: usize) -> Result<Arc<SharedPwDict>> {
        if let Some(existing) = lock_unpoison(&self.shared_dict).as_ref().cloned() {
            if existing.heap_bytes() > max_mem_bytes {
                return Err(Error::InvalidInput(
                    "shared dictionary exceeds decoder memory ceiling".into(),
                ));
            }
            return Ok(existing);
        }

        let hdr = self.shared_dict_hdr.ok_or_else(|| {
            Error::CorruptStream("segment uses a shared dictionary the archive does not have".into())
        })?;
        let raw_len = hdr.raw_len as usize;
        let stored_len = hdr.stored_len as usize;
        if raw_len.saturating_add(stored_len) > max_mem_bytes {
            return Err(Error::InvalidInput(
                "shared dictionary exceeds decoder memory ceiling".into(),
            ));
        }

        let dict_payload_offset = (ARCHIVE_HEADER_LEN + 1 + SHARED_DICT_HEADER_LEN) as u64;
        let mut stored = try_alloc_vec(stored_len, "shared dictionary payload")?;
        self.reader.read_exact_at(dict_payload_offset, &mut stored)?;

        let raw = if (hdr.dict_flags & SHARED_DICT_FLAG_RAW) != 0 {
            stored
        } else {
            ensure_tier_enabled(hdr.codec_tier)?;
            let desc = StreamDescriptor::generic(StreamKind::Text);
            let plan = MemoryPlan::compute(max_mem_bytes, raw_len, desc.kind, hdr.codec_tier);
            decode_tier_payload(&stored, &desc, &plan, i32::from(hdr.codec_level), &SpareThreads::new(0))?
        };
        if raw.len() != raw_len {
            return Err(Error::CorruptStream(
                "decoded shared dictionary length mismatch".into(),
            ));
        }
        if crc32(&raw) != hdr.raw_crc32 {
            return Err(Error::CorruptStream(
                "shared dictionary CRC-32 mismatch".into(),
            ));
        }
        let dict = SharedPwDict::from_bytes(&raw)
            .ok_or_else(|| Error::CorruptStream("malformed shared pred_wrt dictionary".into()))?;
        if dict.heap_bytes() > max_mem_bytes {
            return Err(Error::InvalidInput(
                "shared dictionary exceeds decoder memory ceiling".into(),
            ));
        }
        let arc_dict = Arc::new(dict);
        let mut slot = lock_unpoison(&self.shared_dict);
        if let Some(existing) = slot.as_ref() {
            return Ok(Arc::clone(existing));
        }
        *slot = Some(Arc::clone(&arc_dict));
        Ok(arc_dict)
    }

    fn read_validated_segment(
        &self,
        segment_index: usize,
        pool_mem: usize,
    ) -> Result<(SegmentHeader, Vec<u8>)> {
        self.read_validated_segment_reusing(segment_index, pool_mem, None)
    }

    /// Checks the start of every segment record against the index, as reading the segments does.
    /// Without an index, opening the archive has read them all.
    pub(crate) fn check_segment_heads(&self) -> Result<()> {
        if self.info.has_index {
            for segment_index in 0..self.info.segments.len() {
                self.read_segment_head(segment_index, MAX_DESC_BYTES)?;
            }
        }
        Ok(())
    }

    /// Reads a segment record up to its payload, and checks it against the index and the record after
    /// it. The window is left at the first byte of the payload, and may hold more of it.
    fn read_segment_head(
        &self,
        segment_index: usize,
        max_desc_bytes: usize,
    ) -> Result<(SegmentHeader, PositionedWindowReader<'_, R>)> {
        let summary = self.info.segments[segment_index];
        let physical_limit = self
            .info
            .segments
            .get(segment_index + 1)
            .map_or(self.records_end_offset, |next| next.comp_offset);
        if summary.comp_offset >= physical_limit {
            return Err(Error::CorruptStream(
                "segment comp_offset exceeds physical record boundary".into(),
            ));
        }

        let mut win =
            PositionedWindowReader::new(&self.reader, summary.comp_offset, physical_limit);
        let mut tag = [0u8; 1];
        read_exact_checked(&mut win, &mut tag, "segment record tag")?;
        if tag[0] != RECORD_SEGMENT {
            return Err(Error::CorruptStream(format!(
                "expected RECORD_SEGMENT (0x01) at offset {}, found 0x{:02x}",
                summary.comp_offset, tag[0]
            )));
        }
        let (header, hdr_bytes) = read_segment_header(&mut win, max_desc_bytes)?;

        // Cross-check on-disk segment header against the index/scanned SegmentSummary.
        if header.orig_len != summary.orig_len
            || header.stored_len != summary.stored_len
            || header.tier != summary.tier
            || header.desc.kind != summary.kind
            || header.flags != summary.flags
        {
            return Err(Error::CorruptStream(
                "on-disk segment header does not match UZ2I segment summary".into(),
            ));
        }
        if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 && self.shared_dict_hdr.is_none() {
            return Err(Error::CorruptStream(
                "segment uses a shared dictionary the archive does not have".into(),
            ));
        }

        let payload_offset = summary
            .comp_offset
            .checked_add(1)
            .and_then(|v| v.checked_add(hdr_bytes))
            .ok_or_else(|| Error::CorruptStream("segment payload offset overflow".into()))?;
        debug_assert_eq!(win.position(), payload_offset);
        let payload_end = payload_offset
            .checked_add(u64::from(header.stored_len))
            .ok_or_else(|| Error::CorruptStream("segment payload end overflow".into()))?;
        if payload_end != physical_limit {
            return Err(Error::CorruptStream(
                "segment payload does not end where the following record starts".into(),
            ));
        }
        Ok((header, win))
    }

    fn read_validated_segment_reusing(
        &self,
        segment_index: usize,
        pool_mem: usize,
        payload_reuse: Option<Vec<u8>>,
    ) -> Result<(SegmentHeader, Vec<u8>)> {
        let (header, mut win) = self.read_segment_head(segment_index, pool_mem.min(MAX_DESC_BYTES))?;
        let payload_offset = win.position();
        let orig_len = header.orig_len as usize;
        let transformed_len = header.transformed_len as usize;
        let stored_len = header.stored_len as usize;
        if orig_len > MAX_SEGMENT_BYTES
            || transformed_len > MAX_SEGMENT_BYTES.saturating_add(1 << 20)
        {
            return Err(Error::CorruptStream(
                "segment uncompressed length exceeds format limit".into(),
            ));
        }
        if orig_len > pool_mem || stored_len > pool_mem {
            return Err(Error::InvalidInput(
                "segment size exceeds decoder memory ceiling".into(),
            ));
        }

        let mut payload = try_reuse_vec(payload_reuse, stored_len, "segment payload")?;
        let prefetched = win.drain_buffered(&mut payload);
        if prefetched < stored_len {
            self.reader.read_exact_at(
                payload_offset + prefetched as u64,
                &mut payload[prefetched..],
            )?;
        }
        Ok((header, payload))
    }
}

/// Takes a buffer of `pool` that holds `len` bytes as it is. A shorter one is let go: growing it
/// would copy what it held, and could double it.
fn pop_holding(pool: &mut BufPool, len: u32) -> Option<Vec<u8>> {
    pool.pop().filter(|buf| buf.capacity() >= len as usize)
}

fn is_cm_tier(tier: Tier) -> bool {
    matches!(tier, Tier::UltraCm | Tier::Extreme | Tier::Hutter1T)
}

fn ensure_tier_enabled(tier: Tier) -> Result<()> {
    let enabled = match tier {
        Tier::Turbo => cfg!(feature = "cl"),
        Tier::Balanced => cfg!(feature = "cb"),
        Tier::High => cfg!(feature = "cc"),
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => cfg!(feature = "cm"),
    };
    if enabled {
        Ok(())
    } else {
        Err(Error::Unsupported(format!(
            "tier {tier:?} is not enabled in this build"
        )))
    }
}

fn decode_tier_payload(
    payload: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    #[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
    {
        uz_models::decode_for_tier_shared(payload, desc, plan, level, spare)
    }
    #[cfg(not(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
    {
        let _ = (payload, desc, level, spare);
        Err(Error::Unsupported(format!(
            "tier {:?} is not enabled in this build",
            plan.tier
        )))
    }
}

fn decode_budget_for_segment(
    seg_hdr: &SegmentHeader,
    archive_hdr: &ArchiveHeader,
    decode_max_mem: usize,
) -> Result<usize> {
    let enc_max_mem = usize::try_from(archive_hdr.max_mem_bytes)
        .unwrap_or(usize::MAX)
        .max(MIN_MAX_MEM_BYTES);
    let enc_worker = worker_budget_for_tier(
        seg_hdr.tier,
        i32::from(seg_hdr.level),
        enc_max_mem,
        archive_hdr.default_seg_bytes as usize,
    );
    #[cfg(feature = "cl")]
    if seg_hdr.tier == Tier::Turbo {
        let need = uz_models::cl::decode_worker_bytes(
            archive_hdr.default_seg_bytes as usize,
            seg_hdr.transformed_len as usize,
        );
        return Ok(need.min(decode_max_mem));
    }
    if is_cm_tier(seg_hdr.tier) {
        if enc_worker > decode_max_mem {
            return Err(Error::InvalidInput(format!(
                "segment requires {enc_worker} bytes which exceeds the {decode_max_mem}-byte memory ceiling"
            )));
        }
        Ok(enc_worker)
    } else {
        Ok(enc_worker.min(decode_max_mem))
    }
}

fn decode_one_segment(
    header: SegmentHeader,
    payload: Vec<u8>,
    worker_budget: usize,
    spare: &SpareThreads,
    dict: Option<&SharedPwDict>,
) -> Result<Vec<u8>> {
    #[cfg(test)]
    crate::pipeline_tests::hit(header.orig_crc32);
    let _busy = spare.enter();
    let dict = if (header.flags & SEG_FLAG_SHARED_WRT_DICT) != 0 {
        Some(dict.ok_or_else(|| {
            Error::CorruptStream("segment uses a shared dictionary the archive does not have".into())
        })?)
    } else {
        None
    };
    let decoded = if (header.flags & SEG_FLAG_BYPASS_STORE) != 0 {
        payload
    } else {
        ensure_tier_enabled(header.tier)?;
        let plan = MemoryPlan::compute(
            worker_budget,
            header.transformed_len as usize,
            header.desc.kind,
            header.tier,
        );
        let transformed = decode_tier_payload(
            &payload,
            &header.desc,
            &plan,
            i32::from(header.level),
            spare,
        )?;
        if transformed.len() != header.transformed_len as usize {
            return Err(Error::CorruptStream(
                "decoded transformed segment length mismatch".into(),
            ));
        }
        uz_transforms::undo_owned_shared_bounded(transformed, &header.desc, dict, header.orig_len as usize)?
    };

    if decoded.len() != header.orig_len as usize {
        return Err(Error::CorruptStream(
            "decoded segment length does not match header orig_len".into(),
        ));
    }
    if crc32(&decoded) != header.orig_crc32 {
        return Err(Error::CorruptStream("segment CRC-32 mismatch".into()));
    }
    Ok(decoded)
}

fn sha256_mismatch(entry: CatalogEntryRef<'_>) -> Error {
    Error::CorruptStream(format!("SHA-256 mismatch for entry '{}'", sanitize_display_path(entry.path)))
}

/// Counts of a [`ArchiveReader::unpack_to_dir`] run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnpackReport {
    /// Regular files written (empty ones included).
    pub files: usize,
    /// Directories created from explicit catalog entries.
    pub dirs: usize,
    /// File bytes written.
    pub bytes: u64,
}

/// Passes writes through while hashing what `inner` accepted.
struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: Sha256,
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Receives the bytes of each file, in stream order, from [`EntryRouter`].
trait EntrySink {
    fn begin(&mut self, entry: CatalogEntryRef<'_>) -> Result<()>;
    fn write(&mut self, data: &[u8]) -> Result<()>;
    /// Called once the entry's SHA-256 matched.
    fn finish(&mut self, entry: CatalogEntryRef<'_>) -> Result<()>;
}

struct NullEntrySink;

impl EntrySink for NullEntrySink {
    fn begin(&mut self, _: CatalogEntryRef<'_>) -> Result<()> {
        Ok(())
    }
    fn write(&mut self, _: &[u8]) -> Result<()> {
        Ok(())
    }
    fn finish(&mut self, _: CatalogEntryRef<'_>) -> Result<()> {
        Ok(())
    }
}

/// Writes each file under `dest`; the file being written stays in `open` until it verifies.
struct DirEntrySink<'a> {
    dest: &'a Path,
    open: Option<(BufWriter<File>, PathBuf)>,
    files: usize,
}

impl EntrySink for DirEntrySink<'_> {
    fn begin(&mut self, entry: CatalogEntryRef<'_>) -> Result<()> {
        let target = entry_target(self.dest, entry.path);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let file = create_entry_file(&target, entry)?;
        self.open = Some((BufWriter::with_capacity(1 << 20, file), target));
        Ok(())
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        let (w, _) = self
            .open
            .as_mut()
            .ok_or_else(|| Error::InvalidInput("no open entry".into()))?;
        w.write_all(data)?;
        Ok(())
    }

    fn finish(&mut self, entry: CatalogEntryRef<'_>) -> Result<()> {
        let (w, path) = self
            .open
            .take()
            .ok_or_else(|| Error::InvalidInput("no open entry".into()))?;
        let file = match w.into_inner() {
            Ok(f) => f,
            Err(e) => {
                let _ = std::fs::remove_file(&path);
                return Err(Error::Io(e.into_error()));
            }
        };
        apply_entry_metadata(&file, entry);
        self.files += 1;
        Ok(())
    }
}

/// [`Write`] adapter that splits the logical stream into catalog files (stream order), hashes
/// each one, and keeps the global CRC-32.
struct EntryRouter<'a, S: EntrySink> {
    entries: CatalogEntries<'a>,
    order: &'a [u32],
    cur: usize,
    pos: u64,
    hasher: Sha256,
    in_entry: bool,
    crc: u32,
    sink: &'a mut S,
    err: Option<Error>,
    written: u64,
}

impl<S: EntrySink> EntryRouter<'_, S> {
    fn route(&mut self, mut buf: &[u8]) -> Result<()> {
        self.crc = crc32_update(self.crc, buf);
        let entries = self.entries;
        while !buf.is_empty() {
            let Some(&idx) = self.order.get(self.cur) else {
                self.pos += buf.len() as u64;
                return Ok(());
            };
            let Some(entry) = entries.get(idx as usize) else {
                return Err(Error::CorruptStream("catalog stream order index out of bounds".into()));
            };
            if self.pos < entry.orig_offset {
                let skip = (entry.orig_offset - self.pos).min(buf.len() as u64) as usize;
                self.pos += skip as u64;
                buf = &buf[skip..];
                continue;
            }
            if !self.in_entry {
                self.sink.begin(entry)?;
                self.in_entry = true;
                self.hasher = Sha256::new();
            }
            let end = entry.orig_offset + entry.size;
            let take = (end - self.pos).min(buf.len() as u64) as usize;
            self.hasher.update(&buf[..take]);
            self.sink.write(&buf[..take])?;
            self.written += take as u64;
            self.pos += take as u64;
            buf = &buf[take..];
            if self.pos == end {
                if std::mem::take(&mut self.hasher).finalize() != entry.sha256 {
                    return Err(sha256_mismatch(entry));
                }
                self.sink.finish(entry)?;
                self.in_entry = false;
                self.cur += 1;
            }
        }
        Ok(())
    }
}

impl<S: EntrySink> Write for EntryRouter<'_, S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.err.is_some() {
            return Err(io::Error::other("UZ2D entry routing already failed"));
        }
        match self.route(buf) {
            Ok(()) => Ok(buf.len()),
            Err(e) => {
                self.err = Some(e);
                Err(io::Error::other("UZ2D entry routing failed"))
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// `dest` joined with the components of a validated catalog path.
fn entry_target(dest: &Path, path: &str) -> PathBuf {
    path.split('/').fold(dest.to_path_buf(), |p, c| p.join(c))
}

/// Creates the new file of `entry`, open for writing. On Unix it asks for the entry's permission
/// bits (without setuid/setgid/sticky), and the kernel keeps those that the umask, or the default ACL
/// of the folder, allows. The handle can write even if those bits let nobody.
#[cfg_attr(not(unix), allow(unused_variables))]
fn create_entry_file(path: &Path, entry: CatalogEntryRef<'_>) -> io::Result<File> {
    let mut options = File::options();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, entry.mode & 0o777);
    options.open(path)
}

/// Restores mtime and, outside Unix, the read-only bit; [`create_entry_file`] gave the Unix mode.
/// Best effort: metadata failures never fail an extraction whose bytes verified.
fn apply_entry_metadata(file: &File, entry: CatalogEntryRef<'_>) {
    if let Some(t) = entry.mtime() {
        let _ = file.set_modified(t);
    }
    #[cfg(not(unix))]
    if let Ok(meta) = file.metadata() {
        let mut perms = meta.permissions();
        perms.set_readonly(entry.mode & 0o222 == 0);
        let _ = file.set_permissions(perms);
    }
}

#[inline]
pub(crate) fn lock_unpoison<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[inline]
pub(crate) fn wait_unpoison<'a, T>(cv: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cv.wait(guard).unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(feature = "cl")]
    use std::io::Cursor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use uz_kernels::{Error, StreamKind, Tier};

    use super::*;
    #[cfg(feature = "cl")]
    use crate::format::ArchiveOptions;
    use crate::format::{FooterIndex, encode_footer_index, footer_index_encoded_len};
    #[cfg(feature = "cl")]
    use crate::scheduler::compress_stream;

    /// FIPS 180-4 SHA-256 digest used to prove 100% byte-exact roundtrip across sub-range and
    /// multi-segment extractions.
    fn sha256(input: &[u8]) -> [u8; 32] {
        const INITIAL: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        const ROUND: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
            let mut w = [0u32; 64];
            for (dst, src) in w.iter_mut().zip(block.as_chunks::<4>().0) {
                *dst = u32::from_be_bytes(*src);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
            for (k, word) in ROUND.into_iter().zip(w) {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ (!e & g);
                let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(word);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                [a, b, c, d, e, f, g, h] =
                    [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
            }
            for (st, next) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
                *st = st.wrapping_add(next);
            }
        }

        let mut state = INITIAL;
        let (blocks, tail) = input.as_chunks::<64>();
        for block in blocks {
            compress_block(&mut state, block);
        }
        let mut last = [0u8; 64];
        last[..tail.len()].copy_from_slice(tail);
        last[tail.len()] = 0x80;
        if tail.len() >= 56 {
            compress_block(&mut state, &last);
            last.fill(0);
        }
        last[56..].copy_from_slice(&(input.len() as u64).wrapping_mul(8).to_be_bytes());
        compress_block(&mut state, &last);

        let mut out = [0u8; 32];
        for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
            *dst = word.to_be_bytes();
        }
        out
    }

    struct CountingSource {
        data: Vec<u8>,
        read_calls: AtomicUsize,
        bytes_read: AtomicUsize,
        ranges: Mutex<Vec<(u64, u64)>>,
    }

    impl CountingSource {
        fn new(data: Vec<u8>) -> Self {
            Self {
                data,
                read_calls: AtomicUsize::new(0),
                bytes_read: AtomicUsize::new(0),
                ranges: Mutex::new(Vec::new()),
            }
        }

        fn reset_counters(&self) {
            self.read_calls.store(0, Ordering::SeqCst);
            self.bytes_read.store(0, Ordering::SeqCst);
            lock_unpoison(&self.ranges).clear();
        }

        fn touched_any(&self, range_start: u64, range_end: u64) -> bool {
            lock_unpoison(&self.ranges)
                .iter()
                .any(|&(s, e)| s < range_end && range_start < e)
        }
    }

    impl PositionedRead for CountingSource {
        fn byte_len(&self) -> Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            self.data.as_slice().read_exact_at(offset, dst)?;
            self.read_calls.fetch_add(1, Ordering::SeqCst);
            self.bytes_read.fetch_add(dst.len(), Ordering::SeqCst);
            lock_unpoison(&self.ranges).push((offset, offset + dst.len() as u64));
            Ok(())
        }
    }

    fn sample_mixed_stream() -> Vec<u8> {
        let mut out = Vec::with_capacity(240_000);
        for i in 0..450usize {
            out.extend_from_slice(
                format!(
                    "  <doc id=\"{i}\">\n    <title>UltraZip ArchiveReader Segment Verification {i}</title>\n    <body>Selective range extraction verifies CRC-32 and SHA-256 parity across segment boundaries.</body>\n  </doc>\n"
                )
                .as_bytes(),
            );
        }
        // Append high-entropy region to trigger SEG_FLAG_BYPASS_STORE segments alongside coded ones.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..40_000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((seed >> 56) as u8);
        }
        for i in 450..700usize {
            out.extend_from_slice(
                format!(
                    "  <doc id=\"{i}\"><body_tail>Trailing compressible XML block number {i} for multi-segment tail tests.</body_tail></doc>\n"
                )
                .as_bytes(),
            );
        }
        out
    }

    pub(crate) fn shared_vocab_prose(bytes: usize) -> Vec<u8> {
        const COMMON: [&str; 32] = [
            "the", "of", "and", "to", "in", "is", "that", "for", "it", "as", "was", "with", "be",
            "by", "on", "not", "this", "are", "or", "from", "at", "which", "but", "have", "an",
            "they", "their", "one", "all", "can", "more", "when",
        ];
        const SYLLABLES: [&str; 16] = [
            "ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pa", "de", "ru", "ba", "li", "mo",
            "ta", "ne",
        ];
        let mut vocab: Vec<String> = COMMON.iter().map(|w| (*w).to_string()).collect();
        for i in 0..2500u32 {
            let mut w = String::new();
            let mut v = i.wrapping_mul(2_654_435_761) >> 7;
            for _ in 0..(2 + i % 3) {
                w.push_str(SYLLABLES[(v % 16) as usize]);
                v /= 16;
            }
            vocab.push(w);
        }
        let mut out = Vec::with_capacity(bytes + 64);
        let mut seed = 7u32;
        while out.len() < bytes {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            let r = f64::from(seed >> 8) / f64::from(1u32 << 24);
            let idx = ((vocab.len() as f64).powf(r) as usize).saturating_sub(1);
            out.extend_from_slice(vocab[idx].as_bytes());
            out.push(if (seed >> 4).is_multiple_of(19) { b'\n' } else { b' ' });
        }
        out.truncate(bytes);
        out
    }

    #[test]
    fn strict_comp_offset_rejects_equal_and_overlapping_segments_with_valid_index_crc() {
        let s0 = SegmentSummary {
            orig_offset: 0,
            comp_offset: ARCHIVE_HEADER_LEN as u64,
            orig_len: 4096,
            stored_len: 1024,
            tier: Tier::Turbo,
            kind: StreamKind::Text,
            flags: 0,
        };
        let mut s1_equal = s0;
        s1_equal.orig_offset = 4096;

        let make_wire = |s1: SegmentSummary, index_off: u64, total_comp: u64| -> Vec<u8> {
            let idx = FooterIndex {
                total_orig_bytes: 8192,
                total_comp_bytes: total_comp,
                global_crc32: 0x1234_5678,
                segments: vec![s0, s1],
            };
            encode_footer_index(&idx, index_off).unwrap()
        };

        let idx_len = footer_index_encoded_len(2).unwrap();
        // 1. Equal comp_offset (recalculated valid UZ2I CRC) must be rejected.
        let wire_eq = make_wire(s1_equal, 5000, 5000 + idx_len);
        assert!(matches!(
            crate::format::decode_footer_index(&wire_eq),
            Err(Error::CorruptStream(_))
        ));

        // 2. Overlapping comp_offset (< s0.comp_offset + MIN_SEGMENT_RECORD_HEAD + s0.stored_len) must be rejected.
        let mut s1_overlap = s1_equal;
        s1_overlap.comp_offset =
            s0.comp_offset + MIN_SEGMENT_RECORD_HEAD + u64::from(s0.stored_len) - 1;
        let wire_ov = make_wire(s1_overlap, 5000, 5000 + idx_len);
        assert!(matches!(
            crate::format::decode_footer_index(&wire_ov),
            Err(Error::CorruptStream(_))
        ));

        // 3. Exact minimum valid boundary passes decode_footer_index cleanly.
        let mut s1_valid = s1_equal;
        s1_valid.comp_offset = s0.comp_offset + MIN_SEGMENT_RECORD_HEAD + u64::from(s0.stored_len);
        let min_idx_off = s1_valid.comp_offset
            + MIN_SEGMENT_RECORD_HEAD
            + u64::from(s1_valid.stored_len)
            + (1 + END_TRAILER_LEN as u64);
        let wire_ok = make_wire(s1_valid, min_idx_off, min_idx_off + idx_len);
        let (decoded, off) = crate::format::decode_footer_index(&wire_ok).unwrap();
        assert_eq!(off, min_idx_off);
        assert_eq!(decoded.segments.len(), 2);

        // 4. Last segment overlapping EndTrailer / index_offset must be rejected.
        let wire_bad_tail = make_wire(s1_valid, min_idx_off - 1, min_idx_off - 1 + idx_len);
        assert!(matches!(
            crate::format::decode_footer_index(&wire_bad_tail),
            Err(Error::CorruptStream(_))
        ));
    }

    /// The cache as a plain list of segments and their lengths, the least recently used first.
    struct ListCache {
        capacity: usize,
        entries: Vec<(usize, usize)>,
    }

    impl ListCache {
        fn used_bytes(&self) -> usize {
            self.entries.iter().map(|(_, len)| len).sum()
        }

        fn get(&mut self, segment: usize) -> Option<usize> {
            let at = self.entries.iter().position(|(s, _)| *s == segment)?;
            let hit = self.entries.remove(at);
            self.entries.push(hit);
            Some(hit.1)
        }

        fn insert(&mut self, segment: usize, len: usize) {
            if len > 0 && len <= self.capacity {
                self.entries.retain(|(s, _)| *s != segment);
                self.entries.push((segment, len));
                self.set_capacity(self.capacity);
            }
        }

        fn set_capacity(&mut self, capacity: usize) {
            self.capacity = capacity;
            while self.used_bytes() > capacity {
                self.entries.remove(0);
            }
        }
    }

    #[test]
    fn the_cache_keeps_what_a_plain_list_would() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % below
        };
        let mut cache = SegmentLruCache::new(1000);
        let mut list = ListCache { capacity: 1000, entries: Vec::new() };
        for step in 0..100_000 {
            let segment = random(60);
            // A segment keeps its length, as in an archive. The first one is empty.
            let len = segment * 37 % 300;
            match random(100) {
                0..45 => {
                    assert_eq!(cache.get(segment).map(|buf| buf.len()), list.get(segment), "step {step}");
                }
                45..98 => {
                    cache.insert(segment, vec![7; len].into());
                    list.insert(segment, len);
                }
                98 => {
                    let capacity = random(2000);
                    cache.set_capacity(capacity);
                    list.set_capacity(capacity);
                }
                _ => {
                    cache.clear();
                    list.entries.clear();
                }
            }
            assert_eq!(cache.used_bytes, list.used_bytes(), "step {step}");
            assert!(cache.by_use.values().eq(list.entries.iter().map(|(s, _)| s)), "step {step}");
            assert_eq!(cache.entries.len(), list.entries.len(), "step {step}");
        }
    }

    #[test]
    fn the_cache_holds_a_limited_number_of_segments() {
        // Each segment takes more to manage than its single byte, which is all the capacity counts.
        let mut cache = SegmentLruCache::new(DEFAULT_READER_CACHE_BYTES);
        let all = 3 * MAX_CACHED_SEGMENTS;
        for segment in 0..all {
            cache.insert(segment, Arc::from([7u8]));
        }
        assert_eq!(cache.used_bytes, MAX_CACHED_SEGMENTS);
        assert!(cache.get(all - MAX_CACHED_SEGMENTS - 1).is_none());
        assert!((all - MAX_CACHED_SEGMENTS..all).all(|segment| cache.get(segment).is_some()));
    }

    #[cfg(feature = "cl")]
    #[test]
    fn files_of_one_large_segment_are_extracted_from_one_decode() {
        use crate::catalog::{DirPackOptions, PackInput, pack_inputs};

        const FILES: usize = 100;
        const LEN: usize = 200 << 10;
        let text = shared_vocab_prose(LEN + FILES);
        let mut archive = Vec::new();
        pack_inputs(
            (0..FILES).map(|i| PackInput::bytes(&format!("f{i:02}"), &text[i..i + LEN])).collect(),
            &mut archive,
            &DirPackOptions {
                archive: ArchiveOptions {
                    tier: Tier::Turbo,
                    level: 1,
                    segment_bytes: FILES * LEN,
                    ..ArchiveOptions::default()
                },
                micro_solid_bytes: FILES * LEN,
                ..DirPackOptions::default()
            },
        )
        .unwrap();
        let reader = ArchiveReader::open_catalog(archive).unwrap();
        let [segment] = reader.segments() else { panic!("{} segments", reader.segments().len()) };
        let segment_bytes = segment.orig_len as usize;
        assert!(segment_bytes > DEFAULT_READER_CACHE_BYTES);

        let opts = ExtractOptions::default();
        // How many segments are decoded for `files`, extracted one after the other.
        let decoded = |files: std::ops::Range<usize>| -> usize {
            files
                .map(|i| {
                    let mut got = Vec::new();
                    let stats = reader.extract_entry(i, &mut got, &opts).unwrap();
                    assert!(got == text[i..i + LEN], "file {i}");
                    stats.segments_decoded
                })
                .sum()
        };
        assert_eq!(decoded(0..3), 3, "the segment does not fit in the default cache");
        reader.set_cache_capacity(segment_bytes);
        assert_eq!(decoded(0..FILES), 1);
        assert_eq!(reader.cached_bytes(), segment_bytes);

        let mut part = [0u8; 100];
        assert_eq!(reader.read_at(LEN as u64 - 50, &mut part, &opts).unwrap(), 100);
        assert!(part[..50] == text[LEN - 50..LEN] && part[50..] == text[1..51]);

        // A lower capacity lets the segment go, and the next read decodes it again.
        reader.set_cache_capacity(segment_bytes - 1);
        assert_eq!(reader.cached_bytes(), 0);
        assert_eq!(decoded(0..2), 2);
        // Nothing larger than a segment can be asked for.
        reader.set_cache_capacity(usize::MAX);
        assert_eq!(lock_unpoison(&reader.cache).capacity_bytes, MAX_SEGMENT_BYTES);
    }

    #[cfg(feature = "cl")]
    #[test]
    fn reads_of_a_whole_archive_stay_within_the_output_quota() {
        use crate::catalog::{DirPackOptions, PackInput, pack_inputs};

        let data = sample_mixed_stream();
        let options = DirPackOptions {
            archive: ArchiveOptions { tier: Tier::Turbo, level: 1, ..ArchiveOptions::default() },
            ..DirPackOptions::default()
        };
        let inputs = vec![PackInput::bytes("a", &data[..100_000]), PackInput::bytes("b", &data[100_000..])];
        let mut archive = Vec::new();
        pack_inputs(inputs, &mut archive, &options).unwrap();
        let reader = ArchiveReader::open_catalog(archive).unwrap();
        let total = data.len() as u64;
        let dest = std::env::temp_dir().join(format!("uz_reader_quota_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dest);

        for max_output_bytes in [None, Some(total)] {
            let opts = ExtractOptions { max_output_bytes, ..ExtractOptions::default() };
            assert_eq!(reader.verify_entries(&opts).unwrap().bytes_written, total);
            assert_eq!(reader.unpack_to_dir(&dest, &opts).unwrap().bytes, total);
            std::fs::remove_dir_all(&dest).unwrap();
        }
        let opts = ExtractOptions { max_output_bytes: Some(total - 1), ..ExtractOptions::default() };
        assert!(matches!(reader.verify_entries(&opts), Err(Error::InvalidInput(_))));
        assert!(matches!(reader.unpack_to_dir(&dest, &opts), Err(Error::InvalidInput(_))));
        assert!(!dest.exists(), "nothing is created");
    }

    #[cfg(feature = "cl")]
    #[test]
    fn selective_range_extraction_reads_only_intersected_segments_and_caches() {
        let data = sample_mixed_stream();
        let data_sha = sha256(&data);
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: 3,
            max_mem_bytes: 128 << 20,
            segment_bytes: 16 << 10,
            threads: 4,
            write_index: true,
            bypass_high_entropy: true,
        };
        let mut archive = Vec::new();
        let enc_info = compress_stream(&mut Cursor::new(&data), &mut archive, &opts).unwrap();
        assert!(enc_info.segments.len() >= 8);
        assert!(
            enc_info
                .segments
                .iter()
                .any(|s| (s.flags & SEG_FLAG_BYPASS_STORE) != 0),
            "expected at least one bypass-store segment"
        );

        // Make archive > 64 KiB if needed or verify open touches 0 segment interiors in the middle.
        let source = CountingSource::new(archive);
        let reader = ArchiveReader::open(source).unwrap();
        assert_eq!(reader.info(), &enc_info);

        // Reset counters after open() so we measure exclusively what extract_range reads!
        reader.inner().reset_counters();

        // Pick segment 3 alone and extract an interior 333-byte slice.
        let target_seg = reader.segments()[3];
        let sub_off = target_seg.orig_offset + 123;
        let sub_len = 333u64.min(u64::from(target_seg.orig_len) - 123);
        let mut slice_out = Vec::new();
        let ex_opts = ExtractOptions {
            max_mem_bytes: 128 << 20,
            threads: 4,
            max_output_bytes: Some(1 << 20),
            populate_cache: true,
        };
        let stats1 = reader
            .extract_range(sub_off, sub_len, &mut slice_out, &ex_opts)
            .unwrap();
        assert_eq!(stats1.bytes_written, sub_len);
        assert_eq!(stats1.segments_decoded, 1);
        assert_eq!(stats1.cache_hits, 0);
        let expected_slice = &data[sub_off as usize..(sub_off + sub_len) as usize];
        assert_eq!(sha256(&slice_out), sha256(expected_slice));

        // Verify ZERO bytes were read from segments 0..3 or 4..N!
        let seg3_start = target_seg.comp_offset;
        let seg4_start = reader.segments()[4].comp_offset;
        assert!(!reader.inner().touched_any(ARCHIVE_HEADER_LEN as u64, seg3_start));
        assert!(!reader.inner().touched_any(seg4_start, reader.records_end_offset));

        // Second extraction in the same segment must hit the LRU cache with ZERO disk reads!
        reader.inner().reset_counters();
        let mut slice_out_2 = Vec::new();
        let stats2 = reader
            .extract_range(target_seg.orig_offset, 64, &mut slice_out_2, &ex_opts)
            .unwrap();
        assert_eq!(stats2.segments_decoded, 0);
        assert_eq!(stats2.cache_hits, 1);
        assert_eq!(reader.inner().read_calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            sha256(&slice_out_2),
            sha256(&data[target_seg.orig_offset as usize..target_seg.orig_offset as usize + 64])
        );

        // Empty range touches 0 segments and 0 bytes.
        reader.inner().reset_counters();
        let empty_stats = reader
            .extract_range(data.len() as u64, 0, &mut Vec::new(), &ex_opts)
            .unwrap();
        assert_eq!(empty_stats, ExtractStats::default());
        assert_eq!(reader.inner().read_calls.load(Ordering::SeqCst), 0);

        // Full-stream extraction via extract_range_to_vec (both 1T and 4T) must match SHA-256!
        for threads in [1usize, 4usize] {
            reader.clear_cache();
            let full = reader
                .extract_range_to_vec(
                    0,
                    reader.total_orig_bytes(),
                    &ExtractOptions {
                        threads,
                        ..ex_opts.clone()
                    },
                )
                .unwrap();
            assert_eq!(sha256(&full), data_sha);
        }
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc"))]
    #[test]
    fn cross_boundary_ranges_unindexed_shared_dict_and_tempfile_roundtrip_sha256() {
        // 1. Multi-tier boundary sweeps (+/- 1 byte around every segment boundary), indexed & unindexed.
        let data = sample_mixed_stream();
        let data_sha = sha256(&data);

        for (tier, level, write_index) in [
            (Tier::Turbo, 5, true),
            (Tier::Turbo, 3, false),
            (Tier::Balanced, 3, true),
            (Tier::High, 2, true),
        ] {
            let mut arc = Vec::new();
            let info = compress_stream(
                &mut Cursor::new(&data),
                &mut arc,
                &ArchiveOptions {
                    tier,
                    level,
                    max_mem_bytes: 256 << 20,
                    segment_bytes: 24 << 10,
                    threads: 4,
                    write_index,
                    bypass_high_entropy: true,
                },
            )
            .unwrap();
            assert!(info.segments.len() >= 4);

            // Exercise SeekReadAdapter (used by 7-Zip COM IInStream) as well as slice/Vec.
            let reader = ArchiveReader::open_seekable(Cursor::new(arc)).unwrap();
            assert_eq!(reader.total_orig_bytes(), data.len() as u64);

            let ex_opts = ExtractOptions {
                max_mem_bytes: 256 << 20,
                threads: 4,
                max_output_bytes: None,
                populate_cache: false,
            };

            // Check straddling range across every adjacent segment boundary (+/- 1, +/- 17 bytes).
            for pair in reader.segments().windows(2) {
                let boundary = pair[1].orig_offset;
                for delta in [1u64, 17, 513] {
                    let start = boundary.saturating_sub(delta);
                    let end = (boundary + delta).min(reader.total_orig_bytes());
                    let got = reader
                        .extract_range_to_vec(start, end - start, &ex_opts)
                        .unwrap();
                    let want = &data[start as usize..end as usize];
                    assert_eq!(
                        sha256(&got),
                        sha256(want),
                        "{tier:?} index={write_index} boundary={boundary} delta={delta}"
                    );
                }
            }

            // Verify read_at EOF clamping behavior.
            let mut tail_buf = [0u8; 256];
            let tail_start = (data.len() - 61) as u64;
            let n = reader.read_at(tail_start, &mut tail_buf, &ex_opts).unwrap();
            assert_eq!(n, 61);
            assert_eq!(sha256(&tail_buf[..61]), sha256(&data[data.len() - 61..]));
            assert_eq!(
                reader
                    .read_at(data.len() as u64, &mut tail_buf, &ex_opts)
                    .unwrap(),
                0
            );
            assert_eq!(
                reader
                    .read_at(data.len() as u64 + 999, &mut tail_buf, &ex_opts)
                    .unwrap(),
                0
            );

            // Verify full SHA-256 via extract_segments.
            let all_idxs: Vec<usize> = (0..reader.segments().len()).collect();
            let mut full_out = Vec::new();
            reader
                .extract_segments(&all_idxs, &mut full_out, &ex_opts)
                .unwrap();
            assert_eq!(sha256(&full_out), data_sha);
        }

        // 2. Shared pred_wrt dictionary archive on physical Windows/OS File (PositionedRead for File).
        let prose = shared_vocab_prose(1_600_000);
        let prose_sha = sha256(&prose);
        let mut dict_arc = Vec::new();
        let dict_info = compress_stream(
            &mut Cursor::new(&prose),
            &mut dict_arc,
            &ArchiveOptions {
                tier: Tier::Turbo,
                level: 6,
                max_mem_bytes: 256 << 20,
                segment_bytes: 400_000,
                threads: 4,
                write_index: true,
                bypass_high_entropy: true,
            },
        )
        .unwrap();
        assert_ne!(dict_info.flags & ARCHIVE_FLAG_SHARED_DICT, 0);

        let tmp_path = std::env::temp_dir().join(format!(
            "uz_reader_dict_test_{}_{}.uz",
            std::process::id(),
            dict_arc.len()
        ));
        std::fs::write(&tmp_path, &dict_arc).unwrap();
        let file_res = (|| {
            let file_reader = Arc::new(ArchiveReader::open_file(&tmp_path)?);
            // Dictionary must NOT be loaded yet after open_file!
            assert!(lock_unpoison(&file_reader.shared_dict).is_none());

            // Concurrent multi-thread positioned reads over the same `File` handle.
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for t in 0..4usize {
                    let r = Arc::clone(&file_reader);
                    let off = (t * 311_111) as u64;
                    let len = 250_000u64;
                    let expected_sha = sha256(&prose[off as usize..(off + len) as usize]);
                    handles.push(scope.spawn(move || {
                        let got = r
                            .extract_range_to_vec(off, len, &ExtractOptions::default())
                            .unwrap();
                        assert_eq!(sha256(&got), expected_sha);
                    }));
                }
                for h in handles {
                    h.join().unwrap();
                }
            });

            let full = file_reader.extract_range_to_vec(
                0,
                file_reader.total_orig_bytes(),
                &ExtractOptions::default(),
            )?;
            assert_eq!(sha256(&full), prose_sha);
            Ok::<(), Error>(())
        })();
        let _ = std::fs::remove_file(&tmp_path);
        file_res.unwrap();
    }

    #[cfg(feature = "cl")]
    #[test]
    fn empty_archive_and_error_guards_in_archive_reader() {
        let mut empty_arc = Vec::new();
        compress_stream(
            &mut Cursor::new(&[][..]),
            &mut empty_arc,
            &ArchiveOptions {
                tier: Tier::Turbo,
                level: 1,
                ..ArchiveOptions::default()
            },
        )
        .unwrap();

        let empty_reader = ArchiveReader::open_bytes(empty_arc).unwrap();
        assert_eq!(empty_reader.total_orig_bytes(), 0);
        assert!(empty_reader.segments().is_empty());
        assert_eq!(
            empty_reader
                .extract_range_to_vec(0, 0, &ExtractOptions::default())
                .unwrap(),
            Vec::<u8>::new()
        );
        assert!(matches!(
            empty_reader.extract_range_to_vec(0, 1, &ExtractOptions::default()),
            Err(Error::InvalidInput(_))
        ));

        // Output quota rejection (`max_output_bytes`) prevents zip/dedup amplification.
        let sample = b"UltraZip quota guard verification payload".repeat(64);
        let mut arc = Vec::new();
        compress_stream(
            &mut Cursor::new(&sample),
            &mut arc,
            &ArchiveOptions {
                tier: Tier::Turbo,
                level: 1,
                ..ArchiveOptions::default()
            },
        )
        .unwrap();
        let reader = ArchiveReader::open_bytes(arc).unwrap();
        let quota_opts = ExtractOptions {
            max_output_bytes: Some(100),
            ..ExtractOptions::default()
        };
        assert!(matches!(
            reader.extract_range_to_vec(0, 101, &quota_opts),
            Err(Error::InvalidInput(_))
        ));
        assert_eq!(
            reader.extract_range_to_vec(0, 100, &quota_opts).unwrap(),
            &sample[..100]
        );
    }

    /// Each part, cut in segments of `segment_bytes` at most, coded with its own tier and level:
    /// one archive that mixes them as this program never does, without an index. Every segment is
    /// coded alone, so none needs a shared dictionary.
    #[cfg(feature = "cl")]
    pub(crate) fn join_encodes(parts: &[(&[u8], Tier, i32)], segment_bytes: usize) -> Vec<u8> {
        use uz_kernels::crc32::crc32_combine;

        use crate::format::{
            CONTAINER_VERSION, EndTrailer, write_archive_header, write_end_trailer,
        };

        let max_mem_bytes = 256usize << 20;
        let mut out = Vec::new();
        let header = ArchiveHeader {
            version: CONTAINER_VERSION,
            flags: 0,
            max_mem_bytes: max_mem_bytes as u64,
            default_seg_bytes: segment_bytes as u32,
            total_orig_bytes_hint: None,
        };
        write_archive_header(&mut out, &header).unwrap();
        let mut end = EndTrailer {
            total_orig_bytes: 0,
            segment_count: 0,
            global_crc32: 0,
        };
        for &(data, tier, level) in parts {
            let opts = ArchiveOptions {
                tier,
                level,
                max_mem_bytes,
                segment_bytes,
                threads: 1,
                write_index: false,
                bypass_high_entropy: true,
            };
            for segment in data.chunks(segment_bytes) {
                let mut one = Vec::new();
                let info = compress_stream(&mut Cursor::new(segment), &mut one, &opts).unwrap();
                assert_eq!(info.segments.len(), 1);
                out.extend_from_slice(&one[ARCHIVE_HEADER_LEN..one.len() - 1 - END_TRAILER_LEN]);
                end.total_orig_bytes += info.total_orig_bytes;
                end.segment_count += 1;
                end.global_crc32 =
                    crc32_combine(end.global_crc32, info.global_crc32, info.total_orig_bytes);
            }
        }
        write_end_trailer(&mut out, &end).unwrap();
        out
    }

    /// Reads all of `archive` in the three ways that decode many segments, with and without the
    /// cache, on one and on several threads.
    #[cfg(feature = "cl")]
    fn assert_restores(archive: &[u8], want: &[u8], max_mem_bytes: usize) {
        for threads in [1usize, 2, 8] {
            for populate_cache in [false, true] {
                let case =
                    format!("{threads} threads, cache {populate_cache}, {max_mem_bytes} bytes");
                let opts = ExtractOptions {
                    max_mem_bytes,
                    threads,
                    max_output_bytes: None,
                    populate_cache,
                };
                let reader = ArchiveReader::open(archive.to_vec()).unwrap();
                let count = reader.segments().len();

                let stats = reader.verify_entries(&opts).unwrap();
                assert_eq!(stats.segments_decoded, count, "{case}");
                assert_eq!(stats.bytes_decoded, want.len() as u64, "{case}");

                let got = reader
                    .extract_range_to_vec(0, want.len() as u64, &opts)
                    .unwrap();
                assert!(got == want, "range, {case}");
                // Again and backwards: from the cache alone when the read above filled it.
                let backwards: Vec<usize> = (0..count).rev().collect();
                let mut got = Vec::new();
                let stats = reader
                    .extract_segments(&backwards, &mut got, &opts)
                    .unwrap();
                let hits = if populate_cache { count } else { 0 };
                assert_eq!(stats.cache_hits, hits, "{case}");
                assert_eq!(stats.segments_decoded, count - hits, "{case}");
                let mut expected = Vec::new();
                for &i in &backwards {
                    let seg = reader.segments()[i];
                    let start = seg.orig_offset as usize;
                    expected.extend_from_slice(&want[start..start + seg.orig_len as usize]);
                }
                assert!(got == expected, "backwards, {case}");
            }
        }
    }

    #[cfg(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
    #[test]
    fn archives_of_several_tiers_restore_whichever_comes_first() {
        // Text only: a segment of the random region would be stored, not coded. Little of it for
        // the slowest tiers.
        let data = sample_mixed_stream();
        let cl = (&data[..20_000], Tier::Turbo, 3);
        let cl9 = (&data[20_000..40_000], Tier::Turbo, 9);
        let cb = (&data[40_000..60_000], Tier::Balanced, 3);
        let cc = (&data[60_000..75_000], Tier::High, 2);
        let cc4 = (&data[75_000..83_000], Tier::High, 4);
        let cm = (&data[130_000..130_200], Tier::UltraCm, 1);
        for order in [
            vec![cl, cm, cc, cb, cl9],
            vec![cm, cl, cb, cc4],
            vec![cc, cc4, cl, cm, cb],
            vec![cb, cl9, cc4, cm, cc],
        ] {
            let archive = join_encodes(&order, 8 << 10);
            let reader = ArchiveReader::open(archive.clone()).unwrap();
            assert!(reader.segments().iter().all(|s| s.flags & SEG_FLAG_BYPASS_STORE == 0));
            let want: Vec<u8> = order
                .iter()
                .flat_map(|(d, _, _)| d.iter().copied())
                .collect();
            for max_mem_bytes in [256usize << 20, 1 << 30] {
                assert_restores(&archive, &want, max_mem_bytes);
            }
        }

        // The context mixer needs the budget it was coded under. Below it, wherever its segment
        // comes: an error, not a larger allocation.
        for order in [[cl, cm], [cm, cl]] {
            let reader = ArchiveReader::open(join_encodes(&order, 8 << 10)).unwrap();
            for threads in [1usize, 8] {
                let opts = ExtractOptions {
                    max_mem_bytes: 64 << 20,
                    threads,
                    ..ExtractOptions::default()
                };
                let err = reader.verify_entries(&opts).unwrap_err();
                assert!(
                    matches!(err, Error::InvalidInput(_)),
                    "{threads} threads: {err}"
                );
            }
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn reused_buffers_keep_nothing_of_the_segment_before() {
        // Long, short, stored (random bytes) and long again: a buffer that serves twice changes
        // its length and its contents.
        let data = sample_mixed_stream();
        let parts = [
            (&data[..60_000], Tier::Turbo, 6),
            (&data[60_000..60_100], Tier::Turbo, 1),
            (&data[100_000..116_000], Tier::Turbo, 3),
            (&data[70_000..70_001], Tier::Turbo, 9),
            (&data[70_000..110_000], Tier::Turbo, 4),
        ];
        let want: Vec<u8> = parts
            .iter()
            .flat_map(|(d, _, _)| d.iter().copied())
            .collect();
        for segment_bytes in [64usize << 10, 16 << 10] {
            let archive = join_encodes(&parts, segment_bytes);
            let stored = |s: &SegmentSummary| s.flags & SEG_FLAG_BYPASS_STORE != 0;
            assert!(
                ArchiveReader::open(archive.clone())
                    .unwrap()
                    .segments()
                    .iter()
                    .any(stored)
            );
            for max_mem_bytes in [16usize << 20, 256 << 20] {
                assert_restores(&archive, &want, max_mem_bytes);
            }
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn a_segment_asked_twice_in_a_row_is_decoded_once_on_one_thread() {
        let data = sample_mixed_stream();
        let parts = [(&data[..100_000], Tier::Turbo, 3)];
        let reader = ArchiveReader::open(join_encodes(&parts, 16 << 10)).unwrap();
        let asked = [2usize, 2, 0, 0, 0, 2, 1];
        let mut want = Vec::new();
        for i in asked {
            let seg = reader.segments()[i];
            let start = seg.orig_offset as usize;
            want.extend_from_slice(&data[start..start + seg.orig_len as usize]);
        }
        for threads in [1usize, 4] {
            for populate_cache in [false, true] {
                reader.clear_cache();
                let opts = ExtractOptions {
                    threads,
                    populate_cache,
                    ..ExtractOptions::default()
                };
                let mut got = Vec::new();
                let stats = reader.extract_segments(&asked, &mut got, &opts).unwrap();
                assert!(got == want, "{threads} threads, cache {populate_cache}");
                assert_eq!(stats.bytes_written, want.len() as u64);
                if threads == 1 {
                    assert_eq!((stats.segments_decoded, stats.cache_hits), (4, 3));
                }
            }
        }
    }

    #[cfg(feature = "cl")]
    #[test]
    fn an_archive_without_segments_verifies() {
        let reader = ArchiveReader::open(join_encodes(&[], 4096)).unwrap();
        let stats = reader.verify_entries(&ExtractOptions::default()).unwrap();
        assert_eq!(stats, ExtractStats::default());
    }

    #[cfg(feature = "cl")]
    #[test]
    fn a_damaged_segment_fails_verify_and_unpack_but_no_other_read() {
        use crate::catalog::{DirPackOptions, PackInput, pack_inputs};

        // Nine files of one segment each. A byte of the fifth is wrong.
        const LEN: usize = 10_000;
        let data = sample_mixed_stream();
        let name = |i: usize| format!("f{i}");
        let mut archive = Vec::new();
        pack_inputs(
            (0..9).map(|i| PackInput::bytes(&name(i), &data[i * LEN..(i + 1) * LEN])).collect(),
            &mut archive,
            &DirPackOptions {
                archive: ArchiveOptions {
                    tier: Tier::Turbo,
                    level: 4,
                    ..ArchiveOptions::default()
                },
                micro_solid_bytes: LEN,
                ..DirPackOptions::default()
            },
        )
        .unwrap();
        let good = ArchiveReader::open_catalog(archive.clone()).unwrap();
        assert_eq!(good.segments().len(), 9);
        let next = good.segments()[5].comp_offset as usize;
        archive[next - good.segments()[4].stored_len as usize / 2] ^= 0x55;
        let reader = ArchiveReader::open_catalog(archive).unwrap();

        for threads in [1usize, 2, 8] {
            for populate_cache in [false, true] {
                let case = format!("{threads} threads, cache {populate_cache}");
                let opts = ExtractOptions {
                    threads,
                    populate_cache,
                    ..ExtractOptions::default()
                };
                let damaged = |res: Result<()>| {
                    assert!(matches!(res, Err(Error::CorruptStream(_))), "{case}: {res:?}");
                };
                reader.clear_cache();
                damaged(reader.verify_entries(&opts).map(drop));
                damaged(reader.extract_range(0, 9 * LEN as u64, &mut io::sink(), &opts).map(drop));
                // Neither the segments before it, which that read may have cached, nor those after.
                for files in [0..4usize, 5..9] {
                    let range = files.start * LEN..files.end * LEN;
                    let got = reader
                        .extract_range_to_vec(range.start as u64, range.len() as u64, &opts)
                        .unwrap();
                    assert!(got == data[range], "{case}: files {files:?}");
                }

                let dest = std::env::temp_dir()
                    .join(format!("uz_reader_damaged_{}_{threads}_{populate_cache}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dest);
                damaged(reader.unpack_to_dir(&dest, &opts).map(drop));
                // Whole files before the damaged one, and nothing of it or after it.
                let mut left = 0;
                for file in std::fs::read_dir(&dest).unwrap() {
                    let file = file.unwrap();
                    let i = (0..4)
                        .find(|&i| file.file_name() == name(i).as_str())
                        .unwrap_or_else(|| panic!("{case}: {:?} is left", file.file_name()));
                    let got = std::fs::read(file.path()).unwrap();
                    assert!(got == data[i * LEN..(i + 1) * LEN], "{case}: file {i}");
                    left += 1;
                }
                assert!(threads > 1 || left == 4, "{case}: {left} files");
                std::fs::remove_dir_all(&dest).unwrap();
            }
        }
    }
}
