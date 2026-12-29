//! Decompression in pieces: what has to stay between two calls
//!
//! Both sides have a buffer of our own. A piece of the input goes behind what the last one has left: a symbol or a header that wasn't
//! there as a whole. The output is made in a window that always has the last 32 KB, which matches can go back to. So a match is
//! never cut, and the decoder doesn't notice where the caller's pieces end. When a buffer is full, what is still needed moves to the front.
//!
//! The decoder uses the input up to the last complete symbol, whether the caller has room for the output or not.
use super::*;
use crate::mem::keep;

/// Decompresses streams that come in pieces, or that are too large for memory. The pieces can have any size, also 0, on both
/// sides.
///
/// Everything that the input stands for comes out as soon as there is room for it. This one doesn't copy it, but lends it to
/// the caller:
///
#[cfg_attr(feature = "std", doc = "```")]
#[cfg_attr(not(feature = "std"), doc = "```ignore")]
/// use std::io::{Read, Result, Write};
/// use zmash::{Format, StreamDecompressor};
///
/// fn unpack(mut from: impl Read, mut to: impl Write) -> Result<()> {
///     let mut d = StreamDecompressor::new(Format::Gzip);
///     let mut buffer = [0; 16384];
///     loop {
///         let n = from.read(&mut buffer)?;
///         if n == 0 {
///             return Ok(d.result()?); // an error if the input ends before the stream does
///         }
///         let mut input = &buffer[..n];
///         while let Some(chunk) = d.next_chunk(&mut input)? {
///             to.write_all(chunk)?;
///         }
///     }
/// }
/// # let text = "This is a test. This is only a test. ".repeat(1000).into_bytes();
/// # let packed = zmash::Compressor::new(1).unwrap().compress_to_vec(Format::Gzip, &text);
/// # let mut out = Vec::new();
/// # unpack(&packed[..], &mut out).unwrap();
/// # assert!(out == text);
/// # assert_eq!(unpack(&packed[..50], &mut out).unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof);
/// ```
///
/// With buffers of the caller's, [`decompress`](Self::decompress) says how much of them it has used, and what the next call
/// needs:
///
/// ```
/// use zmash::{DecompressError, Format, Status, StreamDecompressor};
///
/// fn unpack(packed: &[u8]) -> Result<Vec<u8>, DecompressError> {
///     let mut d = StreamDecompressor::new(Format::Zlib);
///     let (mut at, mut text, mut buffer) = (0, Vec::new(), [0; 1000]);
///     loop {
///         let p = d.decompress(&packed[at..], &mut buffer)?;
///         at += p.read;
///         text.extend(&buffer[..p.written]);
///         match p.status {
///             Status::NeedsInput => return Err(DecompressError::Truncated), // There was all of it.
///             Status::NeedsOutput => {} // The buffer is free again.
///             Status::Done => return Ok(text), // There can be something else behind `at`.
///         }
///     }
/// }
/// # let text = "This is a test. This is only a test. ".repeat(1000).into_bytes();
/// # let packed = zmash::Compressor::new(1).unwrap().compress_to_vec(Format::Zlib, &text);
/// # assert!(unpack(&packed) == Ok(text));
/// # assert!(unpack(&packed[..50]) == Err(DecompressError::Truncated));
/// ```
///
/// A new one is small and costs next to nothing. It gets its memory when it first needs it, and keeps it for the next streams: 22 KB for
/// nearly all of up to 1 KB with up to 3 KB of output, if nothing else follows in the same piece, and up to 0.4 MB for others (0.5 MB on
/// 64-bit ARM, or 0.6 MB on Apple's systems). When it is gone, that memory waits for the next one, until
/// [`free_unused_memory`](crate::free_unused_memory) gives it back.
#[repr(C)]
pub struct StreamDecompressor {
    memory: Decompressor,
    /// Why the decoder has stopped there: `Truncated` if it needs more input, `NoSpace` if the window is full, or `Ok` at
    /// the end of the stream. Everything else is an error that stays.
    stop: Result<(), DecompressError>,
    /// So much of the buffer for the input has been used, but not so many of the last bits there.
    input_end: usize,
    rest: u64,
    /// So much of the buffer for the output is full, but so many of the last bytes there haven't been handed out yet.
    window_end: usize,
    new: usize,
    place: Place,
}

/// At most so many bytes of the input are copied at a time, so that the output for them mostly fits into the window.
pub(super) const PIECE: usize = 32768;
/// The window has room for so many bytes behind those that matches can go back to. (64-bit ARM needs fewer instructions for a multiple of
/// 4 KB.)
pub(super) const NEW: usize = 131072 + 4096;
/// The window is full if there is less room than this. The longest match has to fit.
const SPARE: usize = 1024;

/// Copies the first `n` bytes. If there are only a few, another number each time, `memcpy` often guesses wrong what to do for them.
/// So this does the same for all numbers up to 16.
#[inline(always)]
fn copy(from: &[u8], to: &mut [u8], n: usize) {
    const MASKS: [[u8; 16]; 2] = [[0xff; 16], [0; 16]];
    if let (Some(new), Some(old)) = (from.first_chunk(), to.first_chunk_mut())
        && let Some(mask) = MASKS.as_flattened().get(16usize.wrapping_sub(n)..).and_then(|rest| rest.first_chunk())
    {
        let [new, now, mask] = [*new, *old, *mask].map(u128::from_ne_bytes);
        *old = (new & mask | now & !mask).to_ne_bytes();
    } else {
        part_mut(to, ..n).copy_from_slice(part(from, ..n));
    }
}

impl StreamDecompressor {
    /// This doesn't allocate anything yet.
    pub fn new(format: Format) -> StreamDecompressor {
        StreamDecompressor {
            memory: Decompressor::new(),
            place: Place::new(format),
            stop: Err(Truncated),
            input_end: 0,
            rest: 0,
            window_end: 0,
            new: 0,
        }
    }

    /// Forgets the current stream, and gets ready for the start of the next one.
    pub fn reset(&mut self, format: Format) {
        self.reset_with_dictionary(format, &[]);
    }

    /// The same, for streams that were compressed with a preset dictionary: data that they can refer to as if it came before
    /// their start. A zlib stream says in its header whether it needs one, and which: if it is another one, that is
    /// [`BadData`]. Gzip streams never use any. An empty dictionary is none.
    pub fn reset_with_dictionary(&mut self, format: Format, dictionary: &[u8]) {
        let StreamDecompressor { place, memory: Decompressor { buffers, .. }, window_end, .. } = self;
        *place = Place::new(format);
        (*window_end, self.stop, self.rest, self.new) = (0, Err(Truncated), 0, 0);
        if format != Format::Gzip && !dictionary.is_empty() {
            let Some(many) = Reused::find(&mut buffers.many) else {
                self.stop = Err(NoMemory); // The next call says so.
                return;
            };
            let size = dictionary.len().min(WINDOW_SIZE);
            many.output[..size].copy_from_slice(&dictionary[dictionary.len() - size..]);
            (*window_end, place.summed) = (size, size);
            place.dictionary = Some(adler32(1, dictionary));
        }
    }

    /// Decompresses as much of `input` as there is room for in `output`. What is in `output` behind the bytes that it says are
    /// written stays as it is.
    ///
    /// - After [`Status::NeedsInput`], everything that the input so far stands for has been written. If there is no more input,
    ///   the stream has been cut off.
    /// - After [`Status::NeedsOutput`], the next call needs new room, and what is left of the input, which can be nothing.
    ///   This also comes back if there is an error behind what has been written: the next call reports that.
    /// - After [`Status::Done`], the checksum has turned out to be right, too. What is left of the input isn't part of the stream. A gzip
    ///   file can have several members: if there is more input, reset the decompressor, and go on with that.
    ///
    /// The end of a stream and errors stay until the next [`reset`](Self::reset): no call reads or writes anything any more.
    #[inline]
    pub fn decompress(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress, DecompressError> {
        let (size, mut rest, mut room) = (output.len(), input, output);
        let status = loop {
            let n = self.new.min(room.len());
            copy(self.window_from(self.new), room, n);
            room = &mut room[n..];
            self.new -= n;
            if self.new != 0 {
                break Status::NeedsOutput;
            }
            match self.make_output(&mut rest) {
                Ok(Status::NeedsOutput) => {}
                Ok(status) => break status,
                Err(e) if room.len() == size => return Err(e),
                Err(_) => break Status::NeedsOutput,
            }
        };
        Ok(Progress { read: input.len() - rest.len(), written: size - room.len(), status })
    }

    /// Decompresses the start of `input` without copying the output: this returns a part of its own memory. `input` then
    /// starts behind what has been read. `None` means that there is no more output without more input, or that the stream has
    /// ended: see [`result`](Self::result).
    pub fn next_chunk(&mut self, input: &mut &[u8]) -> Result<Option<&[u8]>, DecompressError> {
        let status = self.make_output(input)?;
        Ok((status == Status::NeedsOutput).then(|| self.take_chunk()))
    }

    /// The output that waits, which counts as handed out from then on. This is for the C interface.
    #[doc(hidden)]
    #[cfg_attr(target_arch = "x86_64", inline(never))]
    pub fn take_chunk(&mut self) -> &[u8] {
        let new = replace(&mut self.new, 0);
        self.window_from(new).get(..new).unwrap_or_default()
    }

    /// Decodes the start of `input` until there is output that hasn't been handed out, if there is none yet. `input` then starts behind
    /// what has been read.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    pub(super) fn make_output(&mut self, input: &mut &[u8]) -> Result<Status, DecompressError> {
        while self.new == 0 {
            match self.stop {
                Ok(()) => return Ok(Status::Done),
                Err(Truncated) if input.is_empty() => return Ok(Status::NeedsInput),
                Err(Truncated | NoSpace) => self.stop = self.fill(input).unwrap_or(Err(NoMemory)),
                Err(e) => return Err(e),
            }
        }
        Ok(Status::NeedsOutput)
    }

    /// The window from the last `n` bytes of the output on
    #[inline(never)]
    fn window_from(&self, n: usize) -> &[u8] {
        self.memory.buffers.output().get(self.window_end - n..).unwrap_or_default()
    }
    /// The output that hasn't been handed out
    #[cfg(feature = "std")]
    pub(super) fn pending(&self) -> &[u8] {
        self.window_from(self.new).get(..self.new).unwrap_or_default()
    }
    /// So many bytes of it have been handed out.
    #[cfg(feature = "std")]
    pub(super) fn consume(&mut self, bytes: usize) {
        self.new -= bytes.min(self.new);
    }

    /// The part that can decompress in one go, and doesn't know anything of a stream. In C, this type stands for both. What the stream has
    /// done so far is lost, so it has to start anew after that.
    #[doc(hidden)]
    pub fn whole(&mut self) -> &mut Decompressor {
        &mut self.memory
    }

    /// Whether the stream has ended, and all of its output has been handed out. If not, the error is the one that
    /// decompression in one go would report if the input ended here: [`Truncated`], or [`NoSpace`] as long as there is more
    /// output, or [`BadData`].
    pub fn result(&self) -> Result<(), DecompressError> {
        if self.new == 0 { self.stop } else { Err(NoSpace) }
    }

    /// Decodes as much of `piece` as there is room for, when everything in the window has been handed out. `None` if there isn't
    /// enough memory.
    fn fill(&mut self, piece: &mut &[u8]) -> Option<Result<(), DecompressError>> {
        let StreamDecompressor { memory: Decompressor { engine, buffers }, place, input_end, window_end, .. } = self;
        // There can be many small streams in a piece, one behind the other, and each of them gives back what isn't its own. So behind a
        // small one, the next one starts with less.
        let is_small = *window_end == 0 && (1..=TAIL).contains(input_end);
        let n = piece.len().min(if is_small { TAIL } else { PIECE });
        // What is needed again of the last piece, and of the output: matches can go back to it.
        let left = self.rest.div_ceil(8) as usize;
        let is_large = left + n > TAIL || *window_end + SPARE > size_of::<Few>() - TAIL - PAD;
        let [data, window] = buffers.get(is_large)?;
        if left == 0 || *input_end + n + PAD > data.len() {
            keep(data, input_end, left);
        }
        if *window_end + SPARE > window.len() {
            place.sum_up(window, *window_end);
            keep(window, window_end, WINDOW_SIZE);
            place.summed = WINDOW_SIZE;
        }
        let (start, end) = (*input_end, *input_end + n);
        let data = padded(data, start, piece.get(..n)?)?;
        let mut s = Input::new(data, 8 * start as u64 - self.rest, true);
        let max = window.len() - single::ROOM;
        let mut out = Output { data: window, at: *window_end, max };
        let stop = engine.run(place, &mut s, &mut out);
        self.new = out.at.saturating_sub(replace(window_end, out.at)); // It can start again: see `Place::header`.

        // If it needs more input, all that is there has been read. Otherwise, whole bytes that it hasn't used go back to the caller,
        // because they can belong to something else behind the stream.
        let used = if stop == Err(Truncated) { end } else { start.max(s.pos.div_ceil(8) as usize) };
        (self.rest, *input_end) = (8 * used as u64 - s.pos, used);
        *piece = piece.get(used - start..)?;
        Some(stop)
    }
}

#[cfg(test)]
impl StreamDecompressor {
    /// Puts junk into all that an earlier stream may have changed. After that, there has to be a [`reset`](Self::reset).
    pub(super) fn spoil(&mut self, junk: &mut crate::mem::Junk) {
        self.memory.spoil(junk);
    }
}
