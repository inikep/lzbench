//! Archive magic detection and legacy UltraZip v1 (`UL`, `UB`, `UC`, `UZ`) decode helpers.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::hash::{BuildHasher, RandomState};
use std::io::{self, BufReader, BufWriter, Cursor, Read, Write};
use std::path::{Path, PathBuf};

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
            decompress_stream(&mut cursor, &mut out, max_mem_bytes, threads)?;
            Ok(out)
        }
        Some(ArchiveFormat::LegacyUl) => {
            #[cfg(feature = "cl")]
            {
                uz_models::cl::decompress_with_limit(data, workers, max_mem_bytes)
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
                uz_models::cb::decompress_with_limit(data, workers, max_mem_bytes)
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
                uz_models::cc::decompress_with_limit(data, workers, max_mem_bytes)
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
                uz_models::cm::decompress_with_limit(data, workers, max_mem_bytes)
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

/// Reads a legacy archive that only decodes from memory. Its codec counts these bytes in the
/// ceiling too, but once they are read.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn read_archive(path: &Path, file_len: u64, max_mem_bytes: usize) -> Result<Vec<u8>> {
    if file_len > max_mem_bytes as u64 {
        return Err(Error::InvalidInput(format!(
            "this archive takes {file_len} bytes of memory before it is decoded, more than the \
             ceiling of {max_mem_bytes} bytes"
        )));
    }
    Ok(fs::read(path)?)
}

/// The output file of a command, written beside the one it replaces.
///
/// The bytes go to a new file in the same folder, which [`OutputFile::commit`] renames to the
/// destination once they are complete. Until then an old file stays as it was, and dropping
/// this removes the new one. That takes room for both at the same time.
///
/// On Unix the new file has the owner, the group and the mode of the old one, as far as the user
/// may give them. On Windows it has the access rights that its folder gives.
///
/// The new file is opened once, and [`OutputFile::file`] gives that handle: whoever puts a link or
/// a file of theirs under its name gets none of the bytes.
///
/// Two kinds of destination are written directly:
/// - An empty file. It has nothing to lose, and whoever made it may still hold it open: a network
///   drive then refuses the rename. Dropping this empties it again.
/// - What no file can be renamed to: a device (`NUL`, `/dev/null`), a pipe, a stream of another
///   file (`a:b` on NTFS). It keeps what was written before an error.
#[derive(Debug)]
pub struct OutputFile {
    /// Where the bytes go.
    path: PathBuf,
    /// The destination, unless `path` is.
    replaces: Option<PathBuf>,
    /// Whether `path` is a file that was empty.
    empty: bool,
    /// `path`, open since `create`. A destination that no file is renamed to is opened by
    /// `file`, when there is something to write.
    file: Option<File>,
}

impl OutputFile {
    /// Prepares to write `output` from `input`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when both are the same file, under any spelling or link.
    /// [`Error::Io`] when the old file is read-only, or when its folder takes no new one.
    pub fn create(input: &Path, output: &Path) -> Result<Self> {
        let direct = |path: &Path, file: Option<File>| {
            Ok(Self { path: path.into(), replaces: None, empty: file.is_some(), file })
        };
        let old = match fs::metadata(output) {
            Ok(meta) if meta.is_file() => Some(meta),
            Err(e) if e.kind() == io::ErrorKind::NotFound && fs::symlink_metadata(output).is_err() => None,
            // Also a link to a file that does not exist: opening it creates that file.
            _ => return direct(output, None),
        };
        let mut target = output.to_path_buf();
        let mut writable = None;
        if old.is_some() {
            // The real name, so that a link stays one. Some volumes cannot tell it.
            let real = |path: &Path| fs::canonicalize(path).unwrap_or_else(|_| path.into());
            target = real(output);
            if target == real(input) {
                return Err(Error::InvalidInput(format!("'{}' is the input too", output.display())));
            }
            // A rename would replace a file that is not to be written.
            writable = Some(OpenOptions::new().write(true).open(&target)?);
        }
        if !is_file_name(output) {
            return direct(output, None);
        }
        if old.as_ref().is_some_and(|old| old.len() == 0) {
            return direct(&target, writable);
        }
        // Not to be held open while it is replaced.
        drop(writable);
        // Another name for each try. A taken one is chance, or someone who makes files here.
        for _ in 1..TEMP_TRIES {
            match Self::temporary(&target, old.as_ref()) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
                done => return Ok(done?),
            }
        }
        Ok(Self::temporary(&target, old.as_ref())?)
    }

    /// Makes the new file that is to replace `target`.
    fn temporary(target: &Path, old: Option<&fs::Metadata>) -> io::Result<Self> {
        // Random keys from the system, so that nobody knows the name before the file has it.
        let random = RandomState::new().hash_one(0u8);
        let path = target.with_file_name(format!(".uz-{}-{random:016x}.tmp", std::process::id()));
        let file = Some(create_like(&path, old)?);
        Ok(Self { path, replaces: Some(target.into()), empty: false, file })
    }

    /// The file to write, at the end of what has been written to it.
    ///
    /// # Errors
    ///
    /// The error of opening a destination that is written directly.
    pub fn file(&mut self) -> io::Result<&mut File> {
        let file = match self.file.take() {
            Some(file) => file,
            None => File::create(&self.path)?,
        };
        Ok(self.file.insert(file))
    }

    /// Gives the complete file its name. The caller closes the input first.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], also when the new file no longer has its name; the old file is then still
    /// there, and the new one is removed.
    pub fn commit(mut self) -> Result<()> {
        if let Some(target) = &self.replaces {
            if let Some(file) = &self.file {
                check_name(file, &self.path)?;
            }
            // Some network drives refuse to rename an open file.
            self.file = None;
            fs::rename(&self.path, target)?;
        }
        (self.replaces, self.empty) = (None, false);
        Ok(())
    }
}

impl Drop for OutputFile {
    fn drop(&mut self) {
        if self.replaces.is_some() {
            // Windows may keep the name of a file until it is closed.
            self.file = None;
            let _ = fs::remove_file(&self.path);
        } else if self.empty
            && let Some(file) = &self.file
        {
            let _ = file.set_len(0);
        }
    }
}

/// Whether a file can be renamed to `path`: `a/` is not a file, and `a:b` is a stream of file `a`
/// on NTFS.
fn is_file_name(path: &Path) -> bool {
    let Some(name) = path.file_name() else { return false };
    let stream = cfg!(windows) && name.to_string_lossy().contains(':');
    !stream && !path.to_string_lossy().ends_with(std::path::is_separator)
}

/// How many names [`OutputFile::create`] tries for its new file.
const TEMP_TRIES: u32 = 16;

/// Refuses to publish under `path` anything but `file`: what was written would be lost, and what
/// someone else put there would take its place.
#[cfg(unix)]
fn check_name(file: &File, path: &Path) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let id = |m: fs::Metadata| (m.dev(), m.ino());
    if id(file.metadata()?) != id(fs::symlink_metadata(path)?) {
        return Err(io::Error::other("the temporary file was replaced by another one"));
    }
    Ok(())
}

/// The standard library cannot tell yet which file has a name.
#[cfg(not(unix))]
fn check_name(_file: &File, _path: &Path) -> io::Result<()> {
    Ok(())
}

/// Creates `path`, which will replace the file `old` if there is one: whoever could not read that
/// one cannot read this one either.
#[cfg(unix)]
fn create_like(path: &Path, old: Option<&fs::Metadata>) -> io::Result<File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt, fchown};
    let Some(old) = old else { return File::create_new(path) };
    // For nobody else until it has its group.
    let file = OpenOptions::new().write(true).create_new(true).mode(0o600).open(path)?;
    // Only root may give a file away.
    let _ = fchown(&file, Some(old.uid()), None);
    // Without set-user-ID: the new file may belong to root.
    let mut mode = old.mode() & 0o777;
    if fchown(&file, None, Some(old.gid())).is_err() {
        // This group is another one. It gets what everybody has.
        mode = (mode & 0o707) | ((mode & 0o007) << 3);
    }
    let _ = file.set_permissions(fs::Permissions::from_mode(mode));
    Ok(file)
}

#[cfg(not(unix))]
fn create_like(path: &Path, _old: Option<&fs::Metadata>) -> io::Result<File> {
    File::create_new(path)
}

/// Decompresses an archive file (`UZv2` or legacy v1 `UL`/`UB`/`UC`/`UZ`) from `in_path` to
/// `out_path`, returning `(archive_bytes, decompressed_bytes)`. An old file at `out_path` is
/// replaced once the whole archive is decoded and checked, see [`OutputFile`].
///
/// # Errors
///
/// Returns [`Error::CorruptStream`], [`Error::Unsupported`], [`Error::InvalidInput`] (also when
/// both paths are the same file), or [`Error::Io`] on failure.
pub fn decompress_file(
    in_path: &Path,
    out_path: &Path,
    max_mem_bytes: usize,
    threads: usize,
) -> Result<(u64, u64)> {
    let (head, filled, file_len) = peek_file_head(in_path)?;
    let format = detect_format(&head[..filled])
        .ok_or_else(|| Error::CorruptStream("unrecognized archive header".into()))?;
    let mut output = OutputFile::create(in_path, out_path)?;
    let sizes = decode_file(format, in_path, file_len, &mut output, max_mem_bytes, threads)?;
    output.commit()?;
    Ok(sizes)
}

/// [`decompress_file`] into `output`, which the caller commits.
fn decode_file(
    format: ArchiveFormat,
    in_path: &Path,
    file_len: u64,
    output: &mut OutputFile,
    max_mem_bytes: usize,
    threads: usize,
) -> Result<(u64, u64)> {
    let workers = clamp_workers(threads);
    match format {
        ArchiveFormat::UzV2 => {
            let mut reader = BufReader::with_capacity(IO_BUF_SIZE, File::open(in_path)?);
            let mut writer = BufWriter::with_capacity(IO_BUF_SIZE, output.file()?);
            let info = decompress_stream(&mut reader, &mut writer, max_mem_bytes, threads)?;
            Ok((info.total_comp_bytes, info.total_orig_bytes))
        }
        ArchiveFormat::LegacyUl => {
            #[cfg(feature = "cl")]
            {
                if let Some(src) = in_path.to_str()
                    && let Some(counts) = uz_models::cl::decompress_file_streaming_into(
                        src,
                        || Ok(output.file()?),
                        workers,
                        max_mem_bytes,
                    )?
                {
                    return Ok(counts);
                }
                let data = read_archive(in_path, file_len, max_mem_bytes)?;
                let decoded = uz_models::cl::decompress_with_limit(&data, workers, max_mem_bytes)?;
                output.file()?.write_all(&decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cl"))]
            {
                let _ = (output, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UL codec (`cl`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUb => {
            #[cfg(feature = "cb")]
            {
                if let Some(src) = in_path.to_str()
                    && let Some(counts) = uz_models::cb::decompress_file_streaming_into(
                        src,
                        || Ok(output.file()?),
                        workers,
                        max_mem_bytes,
                    )?
                {
                    return Ok(counts);
                }
                let data = read_archive(in_path, file_len, max_mem_bytes)?;
                let decoded = uz_models::cb::decompress_with_limit(&data, workers, max_mem_bytes)?;
                output.file()?.write_all(&decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cb"))]
            {
                let _ = (output, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UB codec (`cb`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUc => {
            #[cfg(feature = "cc")]
            {
                if let Some(src) = in_path.to_str()
                    && let Some(counts) = uz_models::cc::decompress_file_streaming_into(
                        src,
                        || Ok(output.file()?),
                        workers,
                        max_mem_bytes,
                    )?
                {
                    return Ok(counts);
                }
                let data = read_archive(in_path, file_len, max_mem_bytes)?;
                let decoded = uz_models::cc::decompress_with_limit(&data, workers, max_mem_bytes)?;
                output.file()?.write_all(&decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cc"))]
            {
                let _ = (output, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UC codec (`cc`) is not enabled in this build".into(),
                ))
            }
        }
        ArchiveFormat::LegacyUz => {
            #[cfg(feature = "cm")]
            {
                let data = read_archive(in_path, file_len, max_mem_bytes)?;
                let decoded = uz_models::cm::decompress_owned_with_limit(data, workers, max_mem_bytes)?;
                output.file()?.write_all(&decoded)?;
                Ok((file_len, decoded.len() as u64))
            }
            #[cfg(not(feature = "cm"))]
            {
                let _ = (output, file_len, workers);
                Err(Error::Unsupported(
                    "legacy UZ codec (`cm`) is not enabled in this build".into(),
                ))
            }
        }
    }
}
