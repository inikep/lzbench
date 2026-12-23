// SPDX-License-Identifier: MIT
//! The entry point krapfli uses: one call that turns an input and a set of
//! reference encoder parameters into a complete Brotli stream.
//!
//! The parameters mirror `krapfli_cref::Params` (the C binding kept as a test
//! oracle), and [`compress`] drives the encoder the way that binding drives
//! the C library: input in 512 KiB `Process` steps, then `Finish`. The output
//! is byte-identical to the C encoder (Google Brotli v1.2.1) for every
//! parameter set krapfli uses; the differential tests in `tests/` check this.

use core::fmt;

use crate::Window;
use crate::compressor::{
    BlockBits, BlockSize, CompressionMode, Compressor, DistanceParams, EncoderConfig,
    EncoderStatus, LiteralContextMode, Operation, Quality, StreamConfig,
};

/// Smallest accepted `lgwin` (log2 of the sliding window size).
pub const MIN_LGWIN: u8 = 10;
/// Largest accepted `lgwin` (large-window mode is never enabled).
pub const MAX_LGWIN: u8 = 24;
/// Smallest accepted quality: this crate keeps only the quality 10 and 11
/// pipeline.
pub const MIN_QUALITY: u8 = 10;
/// Largest accepted quality.
pub const MAX_QUALITY: u8 = 11;
/// Smallest nonzero `lgblock`.
pub const MIN_LGBLOCK: u8 = 16;
/// Largest accepted `lgblock`.
pub const MAX_LGBLOCK: u8 = 24;
/// Largest accepted `npostfix`.
pub const MAX_NPOSTFIX: u8 = 3;

/// This crate's version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The version of the Google Brotli reference encoder whose output this crate
/// reproduces, as `(major, minor, patch)`.
pub const REFERENCE_VERSION: (u8, u8, u8) = (1, 2, 1);

/// Input is fed to the encoder in steps of this size, as the reference
/// command line tool and `krapfli_cref` do.
const INPUT_CHUNK: usize = 1 << 19;

/// Output is drained in steps of this size.
const OUTPUT_CHUNK: usize = 1 << 16;

/// Errors returned by [`compress`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// `quality` was outside `10..=11`.
    InvalidQuality(u8),
    /// `lgwin` was outside `10..=24`.
    InvalidLgwin(u8),
    /// `lgblock` was neither `0` nor within `16..=24`.
    InvalidLgblock(u8),
    /// `size_hint` does not fit in 32 bits (the C API's limit, kept for parity).
    InvalidSizeHint(u64),
    /// `npostfix` was outside `0..=3`.
    InvalidNpostfix(u8),
    /// `ndirect` is not a multiple of `1 << npostfix` that is at most
    /// `15 << npostfix`.
    InvalidNdirect {
        /// The rejected `ndirect` value.
        ndirect: u32,
        /// The effective `npostfix` it was checked against.
        npostfix: u8,
    },
    /// The encoder rejected the configuration or failed while encoding.
    Encoder(String),
    /// The encoder made no progress, so the loop was aborted instead of spinning.
    Stalled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQuality(q) => write!(f, "quality {q} is outside 10..=11"),
            Self::InvalidLgwin(w) => write!(f, "lgwin {w} is outside 10..=24"),
            Self::InvalidLgblock(b) => write!(f, "lgblock {b} is neither 0 nor in 16..=24"),
            Self::InvalidSizeHint(h) => write!(f, "size_hint {h} does not fit in 32 bits"),
            Self::InvalidNpostfix(p) => write!(f, "npostfix {p} is outside 0..=3"),
            Self::InvalidNdirect { ndirect, npostfix } => write!(
                f,
                "ndirect {ndirect} is not a multiple of 1<<{npostfix} up to 15<<{npostfix}"
            ),
            Self::Encoder(message) => write!(f, "encoder: {message}"),
            Self::Stalled => f.write_str("encoder made no progress"),
        }
    }
}

impl std::error::Error for Error {}

/// Compression mode hint (the reference's `BROTLI_PARAM_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Mode {
    /// No assumptions about the input (the default).
    #[default]
    Generic,
    /// The input is UTF-8 text.
    Text,
    /// The input is a WOFF 2.0 font.
    Font,
}

/// Encoder parameters, with the same fields and defaults as
/// `krapfli_cref::Params`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    /// Quality, `10..=11`. Default 11.
    pub quality: u8,
    /// log2 of the sliding window size, `10..=24`. Default 22.
    pub lgwin: u8,
    /// log2 of the input block size: `0` (encoder chooses) or `16..=24`.
    pub lgblock: u8,
    /// Mode hint. Default [`Mode::Generic`].
    pub mode: Mode,
    /// Expected total input size in bytes, if known; must fit in `u32`. At
    /// qualities 10 and 11 the reference encoder does not read it, so it does
    /// not change the output.
    pub size_hint: Option<u64>,
    /// Disable literal context modeling.
    pub disable_literal_context_modeling: bool,
    /// Number of distance postfix bits, `0..=3`; `None` means 0.
    pub npostfix: Option<u8>,
    /// Number of direct distance codes; `None` means 0. Must be a multiple of
    /// `1 << npostfix` and at most `15 << npostfix`.
    pub ndirect: Option<u32>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            quality: 11,
            lgwin: 22,
            lgblock: 0,
            mode: Mode::Generic,
            size_hint: None,
            disable_literal_context_modeling: false,
            npostfix: None,
            ndirect: None,
        }
    }
}

impl Params {
    /// Creates validated parameters with the given quality and window size and
    /// every other field at its default.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if `quality` or `lgwin` is out of range.
    pub fn new(quality: u8, lgwin: u8) -> Result<Self, Error> {
        let params = Self {
            quality,
            lgwin,
            ..Self::default()
        };
        params.validate()?;
        Ok(params)
    }

    /// Checks every field against the accepted ranges.
    ///
    /// # Errors
    ///
    /// Returns the first violated constraint as an [`Error`].
    pub fn validate(&self) -> Result<(), Error> {
        if !(MIN_QUALITY..=MAX_QUALITY).contains(&self.quality) {
            return Err(Error::InvalidQuality(self.quality));
        }
        if !(MIN_LGWIN..=MAX_LGWIN).contains(&self.lgwin) {
            return Err(Error::InvalidLgwin(self.lgwin));
        }
        if self.lgblock != 0 && !(MIN_LGBLOCK..=MAX_LGBLOCK).contains(&self.lgblock) {
            return Err(Error::InvalidLgblock(self.lgblock));
        }
        if let Some(hint) = self.size_hint
            && u32::try_from(hint).is_err()
        {
            return Err(Error::InvalidSizeHint(hint));
        }
        if let Some(p) = self.npostfix
            && p > MAX_NPOSTFIX
        {
            return Err(Error::InvalidNpostfix(p));
        }
        if let Some(ndirect) = self.ndirect {
            let npostfix = self.npostfix.unwrap_or(0);
            let (step, max) = match npostfix {
                0 => (1u32, 15u32),
                1 => (2, 30),
                2 => (4, 60),
                _ => (8, 120),
            };
            if ndirect > max || ndirect.checked_rem(step) != Some(0) {
                return Err(Error::InvalidNdirect { ndirect, npostfix });
            }
        }
        Ok(())
    }

    /// Lowers validated parameters to the adopted encoder's configuration.
    ///
    /// Every conversion below repeats a range [`Params::validate`] has
    /// already checked, so each failure reports that check's error.
    fn config(&self) -> Result<EncoderConfig, Error> {
        let quality = Quality::try_from(self.quality)
            .ok()
            .ok_or(Error::InvalidQuality(self.quality))?;
        let window = Window::standard(self.lgwin)
            .ok()
            .ok_or(Error::InvalidLgwin(self.lgwin))?;
        let block_size = if self.lgblock == 0 {
            BlockSize::Auto
        } else {
            BlockSize::Bits(
                BlockBits::try_from(self.lgblock)
                    .ok()
                    .ok_or(Error::InvalidLgblock(self.lgblock))?,
            )
        };
        let mode = match self.mode {
            Mode::Generic => CompressionMode::Generic,
            Mode::Text => CompressionMode::Text,
            Mode::Font => CompressionMode::Font,
        };
        let distance = if self.npostfix.is_none() && self.ndirect.is_none() {
            DistanceParams::Auto
        } else {
            let ndirect = self.ndirect.unwrap_or(0);
            let npostfix = self.npostfix.unwrap_or(0);
            u16::try_from(ndirect)
                .ok()
                .and_then(|direct| DistanceParams::explicit(npostfix, direct).ok())
                .ok_or(Error::InvalidNdirect { ndirect, npostfix })?
        };
        let literal_context = if self.disable_literal_context_modeling {
            LiteralContextMode::Disabled
        } else {
            LiteralContextMode::Auto
        };
        Ok(EncoderConfig::new()
            .with_quality(quality)
            .with_window(window)
            .with_block_size(block_size)
            .with_mode(mode)
            .with_distance(distance)
            .with_literal_context(literal_context))
    }
}

/// Compresses `input` into a single Brotli stream.
///
/// The output is byte-identical to `krapfli_cref::compress` with the same
/// parameters: the Google Brotli v1.2.1 encoder, input passed to
/// `BrotliEncoderCompressStream` in 512 KiB steps with no output space, and
/// output taken between calls.
///
/// # Errors
///
/// Returns an [`Error`] if `params` is invalid or the encoder fails.
pub fn compress(input: &[u8], params: &Params) -> Result<Vec<u8>, Error> {
    params.validate()?;
    let mut compressor = Compressor::new(params.config()?);
    let session = compressor
        .start(StreamConfig::default())
        .map_err(encoder_error)?;
    let mut driver = Driver {
        block: session.block_limit().max(1),
        session,
        out: Vec::new(),
        buffer: crate::checked::filled(0u8, OUTPUT_CHUNK),
        filled: 0,
        full: false,
        pending: false,
    };
    for chunk in crate::checked::chunks(input, INPUT_CHUNK) {
        let mut remaining = chunk;
        while !remaining.is_empty() {
            remaining = driver.call(remaining)?;
            // `krapfli_cref` takes the output between calls.
            driver.pending = false;
        }
    }
    driver.finish()
}

/// Reports a failure of the adopted encoder, which validated parameters do
/// not cause.
fn encoder_error(error: impl fmt::Display) -> Error {
    Error::Encoder(error.to_string())
}

/// Replays the call structure of `krapfli_cref::compress` on the Rust session.
///
/// The C encoder copies input into its ring buffer one block at a time and
/// encodes a block once it is full, but only while no output is waiting:
/// `krapfli_cref` gives it no output space, so after a block that produced
/// output, the call copies at most one more block and returns. A block left
/// full at the end of the input is then encoded by Finish, as the last
/// meta-block, instead of as a non-last one. The session holds every full
/// block (`eager` off) and encodes one only where C does.
struct Driver<'c, 'd> {
    session: crate::compressor::EncoderSession<'c, 'd>,
    block: usize,
    out: Vec<u8>,
    buffer: Vec<u8>,
    /// Bytes of the current block copied so far.
    filled: usize,
    /// The current block is full and not yet encoded.
    full: bool,
    /// C has output waiting (it cannot encode until it is taken).
    pending: bool,
}

impl Driver<'_, '_> {
    /// One `BrotliEncoderCompressStream(PROCESS)` call; returns the input it
    /// did not consume.
    fn call<'a>(&mut self, mut input: &'a [u8]) -> Result<&'a [u8], Error> {
        loop {
            let room = if self.full {
                0
            } else {
                self.block.saturating_sub(self.filled)
            };
            if room != 0 && !input.is_empty() {
                input = self.copy_block_part(input, room)?;
                continue;
            }
            if self.pending || !self.full {
                return Ok(input);
            }
            self.session.set_eager(true);
            let produced = self.feed(&[]);
            self.session.set_eager(false);
            self.pending = produced? > 0;
            self.full = false;
        }
    }

    /// Copies up to `room` bytes of `input` into the current block; returns
    /// the rest of `input`.
    fn copy_block_part<'a>(&mut self, input: &'a [u8], room: usize) -> Result<&'a [u8], Error> {
        let (copy, rest) = input
            .split_at_checked(room.min(input.len()))
            .ok_or(Error::Stalled)?;
        self.feed(copy)?;
        self.filled = self.filled.saturating_add(copy.len());
        if self.filled == self.block {
            self.full = true;
            self.filled = 0;
        }
        Ok(rest)
    }

    /// Passes `input` to the session with Process and collects all output;
    /// returns the number of bytes produced.
    fn feed(&mut self, mut input: &[u8]) -> Result<usize, Error> {
        let mut total = 0usize;
        loop {
            let progress = self
                .session
                .process(input, &mut self.buffer, Operation::Process)
                .map_err(encoder_error)?;
            self.out.extend(self.buffer.iter().take(progress.produced));
            total = total.saturating_add(progress.produced);
            input = input.get(progress.consumed..).ok_or(Error::Stalled)?;
            if input.is_empty() && progress.status != EncoderStatus::NeedsOutput {
                return Ok(total);
            }
            if progress.consumed == 0 && progress.produced == 0 {
                return Err(Error::Stalled);
            }
        }
    }

    /// Runs Finish until the stream is complete.
    fn finish(mut self) -> Result<Vec<u8>, Error> {
        loop {
            let progress = self
                .session
                .process(&[], &mut self.buffer, Operation::Finish)
                .map_err(encoder_error)?;
            self.out.extend(self.buffer.iter().take(progress.produced));
            if progress.status == EncoderStatus::Finished {
                return Ok(self.out);
            }
            if progress.produced == 0 {
                return Err(Error::Stalled);
            }
        }
    }
}

#[cfg(test)]
mod tests;
