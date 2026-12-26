//! Archive magic detection and legacy UltraZip v1 (`UL`, `UB`, `UC`, `UZ`) decode helpers.

use std::fmt;
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;

use uz_kernels::{Error, Result};

use crate::format::CONTAINER_MAGIC;
use crate::scheduler::{clamp_workers, decompress_stream};

const IO_BUF_SIZE: usize = 1 << 20;

/// Detected UltraZip archive container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArchiveFormat {
    /// UltraZip v2 segmented streaming container (`UZ2\0`).
    UzV2,
    /// Legacy UltraZip v1 LZ-rANS container (`UL`).
    LegacyUl,
    /// Legacy UltraZip v1 BWT container (`UB`).
    LegacyUb,
    /// Legacy UltraZip v1 fast Context Mixing container (`UC`).
    LegacyUc,
    /// Legacy UltraZip v1 deep Context Mixing + Neural container (`UZ`).
    LegacyUz,
}

impl fmt::Display for ArchiveFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ArchiveFormat::UzV2 => write!(f, "UZv2 (segmented container)"),
            ArchiveFormat::LegacyUl => write!(f, "legacy UL (v1 LZ-rANS)"),
            ArchiveFormat::LegacyUb => write!(f, "legacy UB (v1 BWT)"),
            ArchiveFormat::LegacyUc => write!(f, "legacy UC (v1 fast CM)"),
            ArchiveFormat::LegacyUz => write!(f, "legacy UZ (v1 deep CM)"),
        }
    }
}

/// Detects the archive format from the leading bytes of a stream or file.
///
/// Checks the 4-byte `UZ2\0` magic before legacy 2-byte `UZ` so `UZv2` archives are never
/// misclassified as legacy `UZ`.
pub fn detect_format(head: &[u8]) -> Option<ArchiveFormat> {
    if head.len() >= 4 && head[..4] == CONTAINER_MAGIC {
        return Some(ArchiveFormat::UzV2);
    }
    match head.get(..2) {
        Some(b"UL") => Some(ArchiveFormat::LegacyUl),
        Some(b"UB") => Some(ArchiveFormat::LegacyUb),
        Some(b"UC") => Some(ArchiveFormat::LegacyUc),
        Some(b"UZ") => {
            // Avoid misclassifying a truncated `UZ2` prefix as legacy UZ (which uses version 27).
            if head.get(2) == Some(&b'2') {
                None
            } else {
                Some(ArchiveFormat::LegacyUz)
            }
        }
        _ => None,
    }
}

/// Returns `true` when `head` begins with a legacy UltraZip v1 magic (`UL`, `UB`, `UC`, `UZ`).
pub fn is_legacy_magic(head: &[u8]) -> bool {
    matches!(
        detect_format(head),
        Some(
            ArchiveFormat::LegacyUl
                | ArchiveFormat::LegacyUb
                | ArchiveFormat::LegacyUc
                | ArchiveFormat::LegacyUz
        )
    )
}

/// Decompresses an in-memory archive in either `UZv2` or legacy v1 (`UL`, `UB`, `UC`, `UZ`) format.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`] if the header is unrecognized or data is corrupt,
/// [`Error::Unsupported`] if the required codec feature is disabled in this build, or
/// [`Error::InvalidInput`] if `max_mem_bytes` is exceeded.
pub fn decompress_bytes(data: &[u8], max_mem_bytes: usize, threads: usize) -> Result<Vec<u8>> {
    let workers = clamp_workers(threads);
    match detect_format(data) {
        Some(ArchiveFormat::UzV2) => {
            let mut cursor = Cursor::new(data);
            let mut out = Vec::new();
            decompress_stream(&mut cursor, &mut out, max_mem_bytes, workers)?;
            Ok(out)
        }
        Some(ArchiveFormat::LegacyUl) => {
            #[cfg(feature = "cl")]
            {
                uz_models::cl::decompress(data, workers)
            }
            #[cfg(not(feature = "cl"))]
            {
                let _ = workers;
                Err(Error::Unsupported(
                    "legacy UL codec (`cl`) is not enabled in this build".into(),
                ))
            }
        }
        Some(ArchiveFormat::LegacyUb) => {
            #[cfg(feature = "cb")]
            {
                uz_models::cb::decompress(data, workers)
            }
            #[cfg(not(feature = "cb"))]
            {
                let _ = workers;
                Err(Error::Unsupported(
                    "legacy UB codec (`cb`) is not enabled in this build".into(),
                ))
            }
        }
        Some(ArchiveFormat::LegacyUc) => {
            #[cfg(feature = "cc")]
            {
                uz_models::cc::decompress(data, workers)
            }
            #[cfg(not(feature = "cc"))]
            {
                let _ = workers;
                Err(Error::Unsupported(
                    "legacy UC codec (`cc`) is not enabled in this build".into(),
                ))
            }
        }
        Some(ArchiveFormat::LegacyUz) => {
            #[cfg(feature = "cm")]
            {
                uz_models::cm::decompress(data, workers)
            }
            #[cfg(not(feature = "cm"))]
            {
                let _ = workers;
                Err(Error::Unsupported(
                    "legacy UZ codec (`cm`) is not enabled in this build".into(),
                ))
            }
        }
        None => Err(Error::CorruptStream("unrecognized archive header".into())),
    }
}

fn peek_file_head(path: &Path) -> Result<([u8; 4], usize, u64)> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut head = [0u8; 4];
    let mut filled = 0usize;
    while filled < head.len() {
        let n = file.read(&mut head[filled..])?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok((head, filled, len))
}

fn read_all_buffered(path: &Path, len_hint: u64) -> Result<Vec<u8>> {
    let file = File::open(path)?;
    let cap = usize::try_from(len_hint).unwrap_or(0);
    let mut data = Vec::with_capacity(cap);
    let mut reader = BufReader::with_capacity(IO_BUF_SIZE, file);
    reader.read_to_end(&mut data)?;
    Ok(data)
}

fn write_all_buffered(path: &Path, data: &[u8]) -> Result<()> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, file);
    writer.write_all(data)?;
    writer.flush()?;
    Ok(())
}

/// Decompresses an archive file (`UZv2` or legacy v1 `UL`/`UB`/`UC`/`UZ`) from `in_path` to
/// `out_path`, returning `(archive_bytes, decompressed_bytes)`.
///
/// # Errors
///
/// Returns [`Error::CorruptStream`], [`Error::Unsupported`], [`Error::InvalidInput`], or
/// [`Error::Io`] on failure. Removes partial output written to `out_path` if `UZv2` decoding
/// fails mid-stream.
pub fn decompress_file(
    in_path: &Path,
    out_path: &Path,
    max_mem_bytes: usize,
    threads: usize,
) -> Result<(u64, u64)> {
    let (head, filled, file_len) = peek_file_head(in_path)?;
    let format = detect_format(&head[..filled])
        .ok_or_else(|| Error::CorruptStream("unrecognized archive header".into()))?;
    let workers = clamp_workers(threads);

    match format {
        ArchiveFormat::UzV2 => {
            let in_file = File::open(in_path)?;
            let mut reader = BufReader::with_capacity(IO_BUF_SIZE, in_file);
            let out_file = File::create(out_path)?;
            let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, out_file);
            match decompress_stream(&mut reader, &mut writer, max_mem_bytes, workers) {
                Ok(info) => Ok((info.total_comp_bytes, info.total_orig_bytes)),
                Err(e) => {
                    drop(writer);
                    let _ = std::fs::remove_file(out_path);
                    Err(e)
                }
            }
        }
        ArchiveFormat::LegacyUl => {
            #[cfg(feature = "cl")]
            {
                if let (Some(src), Some(dst)) = (in_path.to_str(), out_path.to_str())
                    && let Some(counts) = uz_models::cl::decompress_file_streaming(src, dst, workers)?
                {
                    return Ok(counts);
                }
                let data = read_all_buffered(in_path, file_len)?;
                let decoded = uz_models::cl::decompress(&data, workers)?;
                write_all_buffered(out_path, &decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cl"))]
            {
                let _ = (out_path, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UL codec (`cl`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUb => {
            #[cfg(feature = "cb")]
            {
                if let (Some(src), Some(dst)) = (in_path.to_str(), out_path.to_str())
                    && let Some(counts) = uz_models::cb::decompress_file_streaming(src, dst, workers)?
                {
                    return Ok(counts);
                }
                let data = read_all_buffered(in_path, file_len)?;
                let decoded = uz_models::cb::decompress(&data, workers)?;
                write_all_buffered(out_path, &decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cb"))]
            {
                let _ = (out_path, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UB codec (`cb`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUc => {
            #[cfg(feature = "cc")]
            {
                if let (Some(src), Some(dst)) = (in_path.to_str(), out_path.to_str())
                    && let Some(counts) = uz_models::cc::decompress_file_streaming(src, dst, workers)?
                {
                    return Ok(counts);
                }
                let data = read_all_buffered(in_path, file_len)?;
                let decoded = uz_models::cc::decompress(&data, workers)?;
                write_all_buffered(out_path, &decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cc"))]
            {
                let _ = (out_path, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UC codec (`cc`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUz => {
            #[cfg(feature = "cm")]
            {
                let data = read_all_buffered(in_path, file_len)?;
                let decoded = uz_models::cm::decompress_owned(data, workers)?;
                write_all_buffered(out_path, &decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cm"))]
            {
                let _ = (out_path, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UZ codec (`cm`) is not enabled in this build".into(),
                ))
            }
        }
    }
}
