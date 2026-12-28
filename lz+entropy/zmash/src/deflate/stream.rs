//! Compression in pieces: what has to stay between two calls
//!
//! New data waits in a buffer of our own, behind the last 32 KB before it, which matches can go back to. When the buffer is
//! full, or when the caller wants everything to come out, all of that is compressed as one [`Segment`], with the same code as
//! an input that is there as a whole. No block and no match goes on in the next segment. So nothing that is only half done
//! has to be kept, and a segment is as fast as any other input.
use super::block::{HISTORY, PADDING};
use super::*;
use crate::mem::keep;
use crate::{Progress, Status};
use core::mem::{ManuallyDrop, replace, take};

/// What has to happen to the end of the input that a [`StreamCompressor`] gets. The numbers are zlib's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Flush {
    /// Nothing special: it can wait for more input. This compresses best.
    None = 0,
    /// All of it has to come out, so that whoever decompresses the output gets everything so far. This takes about 5 bytes,
    /// and the next blocks compress worse if there are few bytes between two flushes. The output ends with `00 00 FF FF`,
    /// like after zlib's `Z_SYNC_FLUSH`.
    Sync = 2,
    /// The same, and nothing behind it refers to anything in front of it. So decompression can start there, too, and a
    /// mistake in front of it does no harm. zlib calls this `Z_FULL_FLUSH`.
    Full = 3,
    /// The stream ends there.
    Finish = 4,
}

/// Compresses streams that come in pieces, or that are too large for memory. The pieces can have any size, also 0, on both
/// sides.
///
/// This one doesn't copy the output, but lends it to the caller:
///
#[cfg_attr(feature = "std", doc = "```")]
#[cfg_attr(not(feature = "std"), doc = "```ignore")]
/// use std::io::{Read, Result, Write};
/// use zmash::{Flush, Format, StreamCompressor};
///
/// fn pack(mut from: impl Read, mut to: impl Write) -> Result<()> {
///     let mut c = StreamCompressor::new(6, Format::Gzip).expect("a level that exists");
///     let mut buffer = [0; 16384];
///     loop {
///         let n = from.read(&mut buffer)?;
///         let flush = if n == 0 { Flush::Finish } else { Flush::None };
///         let mut input = &buffer[..n];
///         while let Some(chunk) = c.next_chunk(&mut input, flush)? {
///             to.write_all(chunk)?;
///         }
///         if n == 0 {
///             return Ok(());
///         }
///     }
/// }
/// # let text = "This is a test. This is only a test. ".repeat(10_000).into_bytes();
/// # let mut packed = Vec::new();
/// # pack(&text[..], &mut packed).unwrap();
/// # let mut out = vec![0; text.len()];
/// # let done = zmash::Decompressor::new().decompress(Format::Gzip, &packed, &mut out).unwrap();
/// # assert!((done.read, done.written) == (packed.len(), text.len()) && out == text);
/// ```
///
/// With a flush, each message comes out at once, and can still refer to those before it. [`compress`](Self::compress)
/// writes to a buffer of the caller's:
///
/// ```
/// use zmash::{Flush, Format, Status, StreamCompressor};
///
/// let mut c = StreamCompressor::new(6, Format::Raw).unwrap();
/// let mut sizes = Vec::new();
/// for message in ["A message to all who read this", "Another message to all who read this"] {
///     let mut packed = vec![0; c.compress_bound(message.len())];
///     let p = c.compress(message.as_bytes(), &mut packed, Flush::Sync)?;
///     assert_eq!((p.read, p.status), (message.len(), Status::NeedsInput)); // It takes more messages.
///     sizes.push(p.written);
/// }
/// assert!(sizes[0] > 30 && sizes[1] < 20);
/// # Ok::<(), zmash::CompressError>(())
/// ```
///
/// It gets its memory when it first needs it, and keeps it for the next streams: what a [`Compressor`] has, and 0.2 MB more. When it is
/// gone, the same waits for the next one as with a [`Compressor`], and those 0.2 MB. So up to level 8, a new one for each stream is nearly
/// as fast as one for all of them.
#[repr(C)] // What is used most comes first, which makes the code for x86-64 shorter.
pub struct StreamCompressor {
    place: Place,
    waiting: Waiting,
    compressor: Compressor,
}

/// Where the input that waits is in [`Buffers::data`]
struct Waiting {
    /// Its start and its end. What is in front of it is what matches in it can go back to.
    from: usize,
    end: usize,
    /// The position of the first byte of the buffer in the stream. Only the lowest bits matter, so this may go around.
    base: usize,
}

zeroable! {
    /// The memory of a stream. Most systems only have to find some for the part that has been in use.
    #[repr(C)]
    pub(crate) struct Buffers {
        /// Room for output that the caller has no room for. (64-bit ARM needs fewer instructions for a multiple of 4 KB.)
        out: [u8; room(SEGMENT).next_multiple_of(4096)],
        /// What matches can go back to, the input that waits, and then at least [`PADDING`] bytes
        data: [u8; HISTORY + SEGMENT + PADDING],
        /// Behind this, there are only zeros in `data`.
        used: usize,
    }
}

/// Where the output of a stream is
pub(super) struct Place {
    format: Format,
    /// The Adler-32 of the preset dictionary, if there is one
    dictionary: Option<u32>,
    /// If nothing has come since the last flush, which one that was. After [`Flush::Finish`], nothing can come. `None` means
    /// that memory has run out. A part of the stream may be missing then, so it can't go on.
    flushed: Option<Flush>,
    /// Checksum and size of the input that has been compressed
    sum: u32,
    size: u32,
    /// The part of `out` that hasn't been handed out
    at: usize,
    to: usize,
    /// The end of the output, with nothing in it before the header. If its last byte isn't complete, that isn't handed out either.
    bits: Bits,
}

/// The most that waits, and is then compressed together. A block can't go on in the next segment, which makes the output up to 0.15%
/// larger on average. With 128 KB, it would be up to 0.07% less than that, but a stream would use up to 0.1 MB more memory.
const SEGMENT: usize = 3 << 15;

/// The most that comes out of so many bytes, with everything that can be around them. A segment takes up to 15 more if it is
/// stored.
const fn room(len: usize) -> usize {
    len.saturating_add(len / (1 << 12) + 64)
}

impl StreamCompressor {
    /// Returns `None` if there is no such level. This doesn't allocate anything yet.
    pub fn new(level: u32, format: Format) -> Option<StreamCompressor> {
        let compressor = Compressor::new(level)?;
        let waiting = Waiting { from: 0, end: 0, base: 0 };
        Some(StreamCompressor { compressor, waiting, place: Place::new(format) })
    }

    /// Forgets the current stream, and gets ready for the start of the next one.
    pub fn reset(&mut self, format: Format) {
        self.reset_with_dictionary(format, &[]);
    }

    /// The same, but the next stream refers to a preset dictionary as if that came before its start. Whoever decompresses it
    /// needs the same dictionary. A zlib stream says in its header which one it is. Gzip streams can't have any, so there, it
    /// isn't used. Only the last 32 KB of a dictionary count, and what is needed most should be at the end. For messages of up to 256
    /// bytes, levels 2 and 3 only know the last 16 KB, and farther away than 8 KB, they mostly find long strings. The other levels
    /// know all 32 KB, but at levels 4 to 8, a dictionary of more than 8 KB makes these messages take 3 to 30 times as long: the larger it
    /// is, the longer.
    pub fn reset_with_dictionary(&mut self, format: Format, dictionary: &[u8]) {
        let StreamCompressor { compressor, waiting, place } = self;
        *place = Place::new(format);
        compressor.forget();
        waiting.forget();
        if format != Format::Gzip && !dictionary.is_empty() {
            match Reused::find(&mut compressor.parts.buffers) {
                Some(buffers) => {
                    waiting.append(buffers, &dictionary[dictionary.len().saturating_sub(WINDOW_SIZE)..]);
                    waiting.from = waiting.end;
                }
                None => place.flushed = None, // The next call says so.
            }
            place.dictionary = Some(adler32(1, dictionary));
        }
    }

    /// Puts junk into all that an earlier stream may have changed. After that, there has to be a [`reset`](Self::reset).
    #[cfg(test)]
    pub(super) fn spoil(&mut self, junk: &mut Junk) {
        let StreamCompressor { place: _, waiting: Waiting { from, end, base }, compressor } = self;
        spoil(from, junk);
        spoil(end, junk);
        spoil(base, junk);
        compressor.spoil(junk);
        let buffers = Reused::get(&mut compressor.parts.buffers).unwrap();
        spoil(buffers, junk);
        buffers.used %= buffers.data.len() + 1;
        buffers.data[buffers.used..].fill(0);
    }

    /// Reads as much of `input` and writes as much to `output` as possible. What is in `output` behind the bytes that it says
    /// are written can change, too.
    ///
    /// If this returns [`Status::NeedsOutput`], it has to be called again with new room, with the rest of the input, which can
    /// be nothing, and with the same `flush`. Otherwise, all of the input has been read. `flush` only counts then. After
    /// [`Status::Done`], more calls do nothing, until [`reset`](Self::reset).
    ///
    /// The only possible error is [`CompressError::NoMemory`]. After that, the stream can't go on, and more calls say the same.
    pub fn compress(&mut self, input: &[u8], output: &mut [u8], flush: Flush) -> Result<Progress, CompressError> {
        let (mut rest, most) = (input, output.len());
        let mut room = output;
        let status = loop {
            let pending = self.written(self.place.at);
            let n = room.len().min(pending.len());
            let (now, later) = take(&mut room).split_at_mut(n);
            now.copy_from_slice(&pending[..n]);
            room = later;
            self.place.at += n;
            if self.place.at != self.place.to {
                break Status::NeedsOutput;
            }
            match self.place.flushed {
                Some(Flush::Finish) => break Status::Done,
                // Each kind of flush does more than the one before.
                Some(flushed) if rest.is_empty() && flush as u8 <= flushed as u8 => break Status::NeedsInput,
                _ => {
                    let n = self.advance(&mut rest, flush, room)?;
                    room = part_mut(take(&mut room), n..);
                }
            }
        };
        Ok(Progress { read: input.len() - rest.len(), written: most - room.len(), status })
    }

    /// The same without copying the output: this returns a part of its own memory. `input` then starts behind what has been
    /// read. `None` means that all of it has been read, and that everything has come out that has to.
    pub fn next_chunk(&mut self, input: &mut &[u8], flush: Flush) -> Result<Option<&[u8]>, CompressError> {
        let p = self.compress(input, &mut [], flush)?;
        *input = &input[p.read..];
        Ok((p.status == Status::NeedsOutput).then(|| self.take_chunk()))
    }

    /// The output that waits, which counts as handed out from then on. This is for the C interface.
    #[doc(hidden)]
    pub fn take_chunk(&mut self) -> &[u8] {
        let at = replace(&mut self.place.at, self.place.to);
        self.written(at)
    }

    /// The part that can compress in one go, and doesn't know anything of a stream. In C, this type stands for both. What the stream has
    /// done so far is lost, so it has to start anew after that.
    #[doc(hidden)]
    pub fn whole(&mut self) -> &mut Compressor {
        &mut self.compressor
    }

    /// The stream has ended, and all of it has come out.
    pub fn is_done(&self) -> bool {
        self.place.flushed == Some(Flush::Finish) && self.place.at == self.place.to
    }

    /// The end of the output in our own memory from here on
    #[inline(never)]
    fn written(&self, at: usize) -> &[u8] {
        let buffers = self.compressor.parts.buffers.as_ref();
        buffers.and_then(|buffers| buffers.out.get(at..self.place.to)).unwrap_or_default()
    }
    /// The output that hasn't been handed out
    #[cfg(feature = "std")]
    pub(super) fn pending(&self) -> &[u8] {
        self.written(self.place.at)
    }
    /// So many bytes of it have been handed out.
    #[cfg(feature = "std")]
    pub(super) fn consume(&mut self, bytes: usize) {
        self.place.at += bytes.min(self.place.to - self.place.at);
    }

    /// With this much room, a single call of [`compress`](Self::compress) reads `len` bytes and writes everything, with any
    /// `flush`.
    pub fn compress_bound(&self, len: usize) -> usize {
        room(len.saturating_add(self.waiting.end - self.waiting.from)).saturating_add(self.place.to - self.place.at)
    }

    /// Reads up to a segment, and compresses it if it is complete, or if `flush` asks for that. Everything from before has to
    /// be handed out. If `output` has enough room for sure, the result goes there. Returns how many bytes that are.
    fn advance(&mut self, input: &mut &[u8], mut flush: Flush, output: &mut [u8]) -> Result<usize, CompressError> {
        let StreamCompressor { compressor, waiting, place } = self;
        place.flushed.take().ok_or(NoMemory)?; // If there is an error below, it stays `None`.
        let (now, rest) = input.split_at(input.len().min(waiting.from + SEGMENT - waiting.end));
        waiting.append(Reused::find(&mut compressor.parts.buffers).ok_or(NoMemory)?, now);
        *input = rest;
        if !rest.is_empty() {
            flush = Flush::None;
        } else if flush == Flush::None {
            place.flushed = Some(flush);
            return Ok(0);
        }
        // They aren't among the compressor's parts while it works, because it needs all of those.
        let mut buffers = take(&mut *compressor.parts.buffers);
        let Buffers { used, out, data } = &mut **buffers.as_mut().ok_or(NoMemory)?;
        // The finders may look at what is behind the end, so without this, the output would depend on what was there before.
        part_mut(&mut data[..], waiting.end..*used).fill(0);
        *used = waiting.end;
        let Waiting { from, end, base } = *waiting;
        let last = flush == Flush::Finish;
        let closed = matches!(flush, Flush::Full | Flush::Finish);
        let segment = Segment { padded: data, from, base, last, closed, ..Segment::whole(&data[..end]) };
        let direct = output.len() >= room(end - from);
        let done = place.segment(compressor, segment, flush, if direct { output } else { out });
        compressor.parts.buffers = ManuallyDrop::new(buffers); // There is `None`, which needs no drop.
        done?;
        let n = place.written();
        waiting.from = waiting.end;
        if flush == Flush::Full {
            waiting.forget();
        }
        (place.at, place.to) = (0, if direct { 0 } else { n });
        Ok(n - place.to)
    }
}

impl Waiting {
    /// Nothing refers to anything before this.
    fn forget(&mut self) {
        (self.from, self.end, self.base) = (0, 0, 0);
    }

    /// Adds these bytes, for which there has to be room in the segment.
    fn append(&mut self, buffers: &mut Buffers, new: &[u8]) {
        let Buffers { used, data, .. } = buffers;
        if self.from >= 2 * HISTORY || self.from > HISTORY && self.end + new.len() > HISTORY + SEGMENT {
            // What is still needed moves to the front. So it doesn't depend on the caller's pieces how long a segment gets, and
            // a stream of short messages only uses half of the memory.
            let start = self.from - HISTORY;
            let n = self.end - start;
            keep(data, &mut self.end, n);
            (self.from, self.base) = (HISTORY, self.base.wrapping_add(start));
        }
        let end = self.end + new.len();
        part_mut(part_mut(data, self.end..), ..new.len()).copy_from_slice(new);
        self.end = end;
        *used = end.max(*used);
    }
}

impl Place {
    /// The start of a stream
    pub(super) fn new(format: Format) -> Place {
        Place {
            format,
            dictionary: None,
            flushed: Some(Flush::None),
            sum: (format == Format::Zlib) as u32, // of nothing
            size: 0,
            at: 0,
            to: 0,
            bits: Bits::default(),
        }
    }

    /// Compresses a segment, with what has to be in front of it and behind it. [`written`](Self::written) says how large that is.
    pub(super) fn segment(
        &mut self,
        compressor: &mut Compressor,
        segment: Segment,
        flush: Flush,
        output: &mut [u8],
    ) -> Result<(), CompressError> {
        let mut out = BitWriter::after(output, self.bits);
        if self.bits.size == 0 {
            self.begin(compressor.level, &mut out);
        }
        let new = part(segment.input, segment.from..);
        self.size = self.size.wrapping_add(new.len() as u32);
        if self.format != Format::Raw {
            self.sum = if self.format == Format::Zlib { adler32 } else { crc32 }(self.sum, new);
        }
        compressor.segment(segment, &mut out)?;
        match flush {
            Flush::None => {}
            Flush::Sync | Flush::Full => out.put_stored(false, 0),
            Flush::Finish => {
                let sum = if self.format == Format::Zlib { self.sum.swap_bytes() } else { self.sum };
                let end = (sum as u64 | (self.size as u64) << 32).to_le_bytes();
                out.put_bytes(&end[..4 * self.format as usize]);
            }
        }
        out.fits()?;
        (self.bits, self.flushed) = (out.bits(), Some(flush));
        Ok(())
    }

    /// How many bytes of the last segment's output are complete
    pub(super) fn written(&self) -> usize {
        (self.bits.size / 8) as usize
    }

    /// Writes what comes in front of the compressed data.
    fn begin(&self, level: u32, out: &mut BitWriter) {
        let (header, bytes) = match self.format {
            Format::Raw => return,
            Format::Gzip => {
                out.put(0x08_8b1f, 56);
                (0xff_0000, 3) // 255 is an unknown operating system.
            }
            Format::Zlib => {
                let (named, id) = (self.dictionary.is_some(), self.dictionary.unwrap_or(0));
                // How hard the compressor has tried, from 0 to 3. Two bits for each level give what zlib writes for that.
                let tried = 0xffff_e550_u32.wrapping_shr(2 * level) & 3;
                // The second byte for each of these, and then with a dictionary. With the first one, it's a multiple of 31.
                let flags = 0xf9bb_7d3f_da9c_5e01_u64.wrapping_shr(8 * tried + 32 * named as u32) as u8;
                (0x78 | (flags as u64) << 8 | (id.swap_bytes() as u64) << 16, 2 + 4 * named as u64)
            }
        };
        out.put(header, 8 * bytes);
    }
}
