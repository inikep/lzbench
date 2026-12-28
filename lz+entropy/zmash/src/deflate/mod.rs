//! Compression: match finders, and [`block`], which turns their matches into bits
mod batches;
mod best;
mod bits;
mod block;
mod codes;
mod counts;
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod fast_arm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod fast_avx2;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
mod fast_plain;
mod header;
mod lanes;
mod middle;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
mod middle_plain;
mod repeats;
mod simd;
mod small;
mod stream;
mod table;
mod tables;
#[cfg(test)]
pub(crate) mod tests;
mod tokens;
mod write;
#[cfg(feature = "std")]
mod writer;

use crate::Format;
use crate::checksum::{adler32, crc32};
use crate::common::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::cpu::Avx2;
use crate::cpu::hidden;
use crate::mem::{Heap, Own, Reused, own};
#[cfg(test)]
use crate::mem::{Junk, Zeroable, spoil};
use CompressError::NoMemory;
use alloc::vec;
use alloc::vec::Vec;
use best::Best;
use bits::{BitWriter, Bits};
use block::{HISTORY, Segment, Stream, more_blocks, store, write_few};
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use fast_arm::FastArm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use fast_avx2::FastAvx2;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use fast_plain::FastPlain;
use middle::Middle;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
use middle_plain::MiddlePlain;
use repeats::Repeats;
use stream::Place;
pub use stream::{Flush, StreamCompressor};
use table::{CONSTANTS, Constants};
#[cfg(feature = "std")]
pub use writer::CompressWriter;

/// Stores the data without compressing it
pub const MIN_LEVEL: u32 = 0;
/// The highest level
pub const MAX_LEVEL: u32 = 10;
/// At this one, only the size of the output matters.
const BEST: u32 = MAX_LEVEL;
/// This one is between that and all others. From here on, a single finder is for inputs of any size.
const PASSES: u32 = BEST - 1;

/// Why there is no compressed data
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressError {
    /// It doesn't fit in the output.
    NoSpace,
    /// There isn't enough memory. Compressors get what they need when they first need it.
    NoMemory,
}

impl core::fmt::Display for CompressError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            CompressError::NoSpace => "the output buffer is too small",
            CompressError::NoMemory => "there isn't enough memory",
        })
    }
}
impl core::error::Error for CompressError {}

/// The only thing that can go wrong while something is compressed: the output is full.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NoSpace;

#[cfg(feature = "std")]
impl From<CompressError> for std::io::Error {
    fn from(e: CompressError) -> std::io::Error {
        match e {
            CompressError::NoSpace => std::io::Error::new(std::io::ErrorKind::WriteZero, e),
            CompressError::NoMemory => std::io::ErrorKind::OutOfMemory.into(),
        }
    }
}

impl From<NoSpace> for CompressError {
    fn from(_: NoSpace) -> CompressError {
        CompressError::NoSpace
    }
}

/// Compresses any number of buffers with one level.
///
/// It gets its memory when it first needs it, and keeps it for the next buffers. That is up to 1 MB at levels 1 to 3, and 1.4 MB at
/// levels 4 to 8. If no input has more than 512 bytes (128 at level 1), it's 0.2 MB. Level 9 asks the system for 12 MB at once, but only
/// uses 0.2 MB of them and 40 to 100 bytes for each one of the input, up to 5.1 MB. Level 10 asks for 56 MB, and uses 0.5 MB and 20 to 100
/// bytes for each one of the input. All but these 12 or 56 MB wait for the next compressor when this one is gone, until
/// [`free_unused_memory`] gives them back. So up to level 8, a new one for each buffer is as fast as one for all of them. At level 10, it
/// takes about 0.05 ms more.
#[repr(C)] // What comes first needs less code.
pub struct Compressor {
    /// Where the stream begins for the finder that sees it now
    start: usize,
    level: u32,
    /// What the CPU can do when this begins: the match finder stays the same, also while a test takes features away.
    cpu: Option<middle::Cpu>,
    /// Match finders for small inputs, for long matches, and for everything else, and what the block encoder needs
    parts: Parts,
    /// Those of the best level and of the one below it. They are too large to wait for the next compressor.
    best: Option<Heap<Best>>,
    passes: Option<Heap<middle::Passes>>,
    /// Whether the finder for long matches goes on with the next segment
    long: bool,
    /// Where it takes over at level 1, see [`LEAST`]
    least: u32,
    /// What takes the place of [`CONSTANTS`] while those are being made
    constants: Own<Constants>,
    /// Which one has seen the stream so far: [`SMALL`], [`GONE`], [`NOBODY`], or else the one for all others. Then this is how many of
    /// the last segments were short ones, and one more, but at most `ready`. With the finder for long matches, it's how many had none
    /// of those.
    seen: u8,
    /// How high that has to get before the one for small inputs takes over
    ready: u8,
}

/// The match finders for everything but small inputs, and what the level decides
enum Finder {
    /// It looks up one of so many positions.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    FastAvx2(Avx2, usize),
    #[cfg(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    FastArm(usize),
    /// It has one table or two.
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    FastPlain(bool),
    Middle(middle::Cpu, &'static middle::Effort),
    Passes(middle::Cpu),
    /// It has all of its passes, or one out of so many.
    Best(usize),
    #[cfg(any(
        test,
        not(any(
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    MiddlePlain,
}

zeroable! {
    /// What the first message needs, however short it is: the finder for `small` inputs, and what the encoder works with. In one piece, this
    /// is large enough for the system's allocator to get fresh memory, in which only what somebody writes to takes room. It would
    /// fill smaller pieces with zeros itself.
    #[repr(C)]
    pub(crate) struct First {
        work: block::Work,
        small: small::Finder,
    }
}
const _: () = assert!(size_of::<First>() > 128 << 10, "The usual allocator of Linux clears pieces of up to 128 KB.");

reused! {
    /// Where the memory of compressors and decompressors that are gone waits for the next ones
    static SPARES;
    /// What a compressor has
    struct Parts {
        first: First,
        buffers: stream::Buffers,
        tokens: block::Tokens,
        repeats: Repeats,
        middle: Middle,
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        fast_avx2: FastAvx2,
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        fast_arm: FastArm,
        #[cfg(any(
            test,
            not(any(
                all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            ))
        ))]
        fast_plain: FastPlain,
        #[cfg(any(
            test,
            not(any(
                all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            ))
        ))]
        middle_plain: MiddlePlain,
        #[cfg(test)]
        numbers: crate::mem::tests::Numbers,
    }
    /// What a decompressor has for a piece of the input and of the output. A stream that has the larger one doesn't use the smaller one any
    /// more.
    struct Buffers in Decompressor {
        few: crate::inflate::Few,
        many: crate::inflate::Many,
    }
    /// The rest: `tables` are those of a block with codes of its own, as long as it is inside of one. `pairs` is for blocks of 1.5 KB or
    /// more, or 3 KB on ARM CPUs without lanes, and then there are `lanes`.
    struct EngineParts in Decompressor {
        tables: crate::inflate::Small,
        pairs: crate::inflate::Large,
        lanes: crate::inflate::Lanes,
    }
}

/// Gives back the memory that waits for the next [`Compressor`], [`StreamCompressor`], [`Decompressor`](crate::Decompressor) or
/// [`StreamDecompressor`](crate::StreamDecompressor).
///
/// When one of them is gone, what it had is kept for the next one, so programs can make a new one for each message, and lose no time.
/// It is never more than a single one needs: at most 1 MB after levels 1 to 3, 1.4 MB after levels 4 to 8, and 0.5 MB after levels 9
/// and 10. If a program uses all levels, it's 2 MB, as they share some of it. Streams have 0.2 MB more. Decompressors leave up to 0.4 MB,
/// 0.5 MB on 64-bit ARM, or 0.6 MB on Apple's systems. The next ones have to get new memory after this. It is for programs that need
/// none of them any more or have little memory, and for libraries that are about to be unloaded. Two tables with 44 KB in all, which
/// everything here shares, stay until the program ends.
pub fn free_unused_memory() {
    crate::mem::free_unused();
}

/// Small complete inputs go to a match finder of their own, up to level 8. So do short messages with a flush after each, from level 2 on:
/// it takes over a stream if a segment has fewer new bytes than `TAKES`, and then keeps it until one has as many as `KEEPS`. Without
/// that difference, streams with messages of all sizes would change their finder all the time.
const TAKES: usize = 256 + 1;
const KEEPS: usize = small::MOST + 1;
/// Four segments in front of that one have to be short as well, unless the stream starts with it: the finder has to go through
/// what was before it first, which takes as long as some of them. This doubles whenever a stream goes back to the other finder,
/// up to a limit, so a stream that always changes doesn't lose much time.
///
/// Four segments without long matches are also what it takes until the finder for those gives a stream back. With short messages, it is
/// slow, or its output is larger. But if it did so at once, a table with a message behind each piece would take up to four times as long.
const READY: u8 = 5;
/// At level 1, the finder for long matches is faster than the other one only where a token stands for so many bytes or more on
/// average. This doubles whenever a stream goes back, as that takes time and makes the output larger.
const LEAST: u32 = 50;
const SMALL: u8 = 253;
/// The one for long matches, but it has given the stream back.
const GONE: u8 = 254;
const NOBODY: u8 = 255;
/// Unit tests have all levels a second time, from this number on, without the finder for small inputs: otherwise it would
/// take most of the inputs that the others are tested with.
const ALONE: u32 = 100;

/// And a third time from this number on, as if the CPU had none of the SIMD instructions that they need
const PLAIN: u32 = 200;

impl Finder {
    /// The one for a level. Level 0 doesn't need any.
    #[allow(irrefutable_let_patterns)] // Only tests have another `Cpu`.
    fn of(number: u32, cpu: Option<middle::Cpu>) -> Option<Finder> {
        // Only on x86-64 do CPUs differ here.
        let cpu = if cfg!(target_arch = "x86_64") { cpu } else { middle::Cpu::get() };
        let plain = cfg!(test) && number > PLAIN;
        let level = (if cfg!(test) { number % ALONE } else { number }).clamp(1, MAX_LEVEL) as usize;
        if level >= BEST as usize {
            return Some(Finder::Best(1));
        }
        if let Some(cpu) = cpu
            && !plain
        {
            return Some(match level {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                1..=3 if let middle::Cpu::Avx2(cpu) = cpu => Finder::FastAvx2(cpu, 4 - level),
                #[cfg(any(
                    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                ))]
                1..=3 => Finder::FastArm(4 - level),
                9 => Finder::Passes(cpu),
                _ => Finder::Middle(cpu, &middle::LEVELS[level - 4]),
            });
        }
        #[cfg(any(
            test,
            not(any(
                all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            ))
        ))]
        return Some(match level {
            1..=3 => Finder::FastPlain(level == 1),
            9 => Finder::Best(3),
            _ => Finder::MiddlePlain,
        });
        #[cfg(not(any(
            test,
            not(any(
                all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            ))
        )))]
        None
    }
}

/// Whether a message with at most 64 `tokens` should get the static codes, judging by its last 64 bytes. With codes of its own, the
/// literals take fewer bits, but the more different ones there are, the less that saves, and the longer the header gets. Neighbors often
/// have codewords of the same length, which the header has together, so four values count as one.
#[inline(always)]
fn are_varied(bytes: &[u8; 64], tokens: usize) -> bool {
    let (mut set, mut most) = (0u64, 10);
    for &byte in bytes {
        no_unrolling();
        let bit = 1 << (byte / 4);
        most = core::hint::select_unpredictable(set & bit == 0, most + 4, most);
        set |= bit;
    }
    tokens <= most
}

impl Compressor {
    /// Returns `None` if there is no such level. This doesn't allocate anything yet.
    pub fn new(level: u32) -> Option<Compressor> {
        let in_tests = cfg!(test) && level < PLAIN + ALONE && (1..BEST).contains(&(level % ALONE));
        if level > MAX_LEVEL && !in_tests {
            return None;
        }
        Some(Compressor {
            level,
            // From here on, the encoder only looks at the features that are known.
            cpu: middle::Cpu::get(),
            parts: Parts::new(),
            best: None,
            passes: None,
            constants: own(),
            // `forget` sets these whenever a stream begins.
            long: false,
            least: 0,
            seen: 0,
            ready: 0,
            start: 0,
        })
    }

    /// Compresses `input` as one complete stream and returns its size. It always fits if `output` has at least
    /// [`compress_bound`] bytes. What is behind the stream in `output` can change, too.
    pub fn compress(&mut self, format: Format, input: &[u8], output: &mut [u8]) -> Result<usize, CompressError> {
        // One stored block doesn't need a stream around it. For small inputs, that would take several times as long.
        if self.level == 0
            && format == Format::Raw
            && let Ok(len) = u16::try_from(input.len())
            && let Some((head, room)) = output.get_mut(..5 + input.len()).and_then(|room| room.split_first_chunk_mut())
        {
            let [first, sizes @ ..]: &mut [u8; 5] = head;
            (*first, *sizes) = (1, (len as u32 | (!len as u32) << 16).to_le_bytes());
            room.copy_from_slice(input);
            return Ok(head.len() + room.len());
        }
        let mut place = Place::new(format);
        place.segment(self, Segment::whole(input), Flush::Finish, output)?;
        Ok(place.written())
    }

    /// Gets ready for another stream, which may also begin with a history.
    fn forget(&mut self) {
        (self.seen, self.ready, self.start, self.long, self.least) = (NOBODY, READY, 0, false, LEAST);
    }

    /// Gets all memory that there can be, and puts junk into what earlier streams may have changed. The next stream has to be a
    /// new one.
    #[cfg(test)]
    fn spoil(&mut self, junk: &mut Junk) {
        let Compressor { level, cpu, parts, best, passes, long, least, constants: _, seen, ready, start } = self;
        spoil(seen, junk);
        spoil(ready, junk);
        spoil(start, junk);
        spoil(long, junk);
        spoil(least, junk);
        parts.spoil_encoder(junk);
        Reused::get(&mut parts.first).unwrap().small.spoil(junk);
        spoil(Reused::get(&mut parts.repeats).unwrap(), junk);
        match Finder::of(*level, *cpu).unwrap() {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Finder::FastAvx2(..) => Reused::get(&mut parts.fast_avx2).unwrap().spoil(junk),
            #[cfg(any(
                all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            Finder::FastArm(_) => Reused::get(&mut parts.fast_arm).unwrap().spoil(junk),
            Finder::FastPlain(_) => Reused::get(&mut parts.fast_plain).unwrap().spoil(junk),
            Finder::Middle(..) => Reused::get(&mut parts.middle).unwrap().spoil(junk),
            Finder::MiddlePlain => Reused::get(&mut parts.middle_plain).unwrap().spoil(junk),
            Finder::Passes(_) => passes.get_or_insert_with(|| middle::Passes::new().unwrap()).spoil(junk),
            Finder::Best(_) => best.get_or_insert_with(|| Best::new().unwrap()).spoil(junk),
        }
    }

    /// Compresses one segment of a stream. The segments have to follow each other. It always fits if there is room for the
    /// whole segment in stored blocks behind the bits that are in `out` already.
    fn segment(&mut self, mut segment: Segment, out: &mut BitWriter) -> Result<(), CompressError> {
        let Segment { input, from, base, last, closed, .. } = segment;
        if self.level == 0 {
            store(&input[from..], last, out);
            return Ok(());
        }
        if from == 0 {
            self.forget();
        }
        let (new, mut seen) = (input.len() - from, self.seen);
        let limit = if self.level == 1 && from != 0 {
            // With the static codes, the other finder is as fast, and it goes through what was before in a third of the time. But it looks
            // up nothing in the shortest messages. So the one for small inputs keeps a stream while it only gets those, but it never takes
            // one over: each change would take as long as hundreds of them.
            if matches!(seen, SMALL | GONE) { batches::LEAST } else { 0 }
        } else if seen == NOBODY && from <= small::LIMIT {
            // With more bytes, the finders of the first levels are 1.5 to 2 times as fast, and those of the others find more. The finder
            // for small inputs only goes back so far. The most for each level: 128 bytes, 512, 1024, 4096, and then always 2048. If the
            // stream goes on: 256 bytes, twice 512, and then always 2048, as the others have to go through all of it before the next
            // message. Without SIMD: 512, twice 2048, and then always 4096.
            let plain = if cfg!(target_arch = "x86_64") { self.cpu.is_none() } else { middle::Cpu::get().is_none() };
            let most: u64 = if plain {
                0xcc_cccc_bb90
            } else if closed {
                0xbb_bbbc_a970
            } else {
                0xbb_bbbb_9980
            };
            (1 << (most >> (4 * self.level % 64) & 15)) + 1
        } else if seen == SMALL {
            KEEPS
        } else {
            TAKES
        };
        // It forgets most of a large dictionary. So from level 4 on, the others do what comes behind one, although they take 3 to 30 times
        // as long for 100 bytes.
        let others = || if seen == NOBODY && from > 2 * small::MOST { 4 } else { PASSES };
        let small = new < limit && seen >= self.ready && self.level < others();
        self.seen = if small {
            // Behind a first message that isn't short, the others find more.
            SMALL + (seen == NOBODY && new >= TAKES) as u8
        } else {
            1 + if (new < TAKES.min(limit)) | self.long && seen < self.ready { seen } else { 0 }
        };
        if seen == SMALL && !small && self.ready < 100 {
            self.ready *= 2;
        }
        debug_assert!(!(small & self.long), "It has to give the stream back first.");
        // The tables of level 9 get larger once, and then they have to see everything again.
        let level = if cfg!(test) { self.level % ALONE } else { self.level };
        let before = base.wrapping_sub(self.start).wrapping_add(from);
        if level == PASSES && (middle::LARGE - 1).wrapping_sub(before) < new {
            seen = GONE;
        }
        loop {
            let from = segment.from;
            if from != 0 && (matches!(seen, GONE | NOBODY) || small != (seen == SMALL)) {
                let start = from.saturating_sub(if small { small::LIMIT } else { HISTORY });
                self.start = base.wrapping_add(start);
                let history =
                    Segment { closed: false, last: false, known: true, ..Segment::whole(part(input, start..from)) };
                self.run(small, &history, &mut [from; 2], out)?;
            }
            // Only the lowest 17 bits matter, so this may go around.
            segment.base = base.wrapping_sub(self.start) % (1 << 29);
            let mut ends = [input.len(); 2];
            self.run(small, &segment, &mut ends, out)?;
            let [end, written] = ends;
            if end == input.len() {
                return Ok(());
            }
            (segment.from, segment.unwritten) = (end, end - written);
            // The rest doesn't consist of long matches any more.
            seen = core::mem::replace(&mut self.seen, 1);
        }
    }

    /// Compresses a segment with the finder for `small` inputs or with the other one, which has seen everything before.
    /// If it stops before the `end`, then that becomes the place where it stopped, and up to where everything is written.
    ///
    /// The segment is a reference for speed: its parts have just been written one by one, and a CPU that copies them all at once has to
    /// wait until they are in its cache. For 64 bytes, that would be 2% of the time.
    fn run(
        &mut self,
        small: bool,
        segment: &Segment,
        [end, written]: &mut [usize; 2],
        out: &mut BitWriter,
    ) -> Result<(), CompressError> {
        let Compressor { parts, best, passes, long, least, seen, constants, .. } = self;
        let constants = CONSTANTS.get(constants).ok_or(NoMemory)?;
        let First { work, small: finder } = Reused::find(&mut parts.first).ok_or(NoMemory)?;
        if small {
            finder.find(segment);
            if segment.known {
                return Ok(());
            }
        }
        let tokens = finder.tokens;
        let (matches, mut list) = finder.matches();
        if small {
            // With 64 tokens, the header of other codes mostly takes more than they save. 192 at level 2 is for speed: messages of 128 to 512
            // bytes take 20 to 60% less time, but get 2 to 4% larger. Level 1 has 448, which are hardly ever too few for its small inputs.
            let few = 64 * (15 >> self.level | 1);
            // Behind others, such messages hardly ever need other codes: what they have in common with those is in the matches.
            let whole = |bytes| segment.from != 0 || are_varied(bytes, tokens);
            if tokens <= few && (self.level <= 2 || segment.input.last_chunk().is_none_or(whole)) {
                write_few(segment, matches, out, list, &constants.table);
                return Ok(());
            }
        } else {
            list = &mut Reused::find(&mut parts.tokens).ok_or(NoMemory)?.list;
        }
        let stream = &mut Stream::go_on(*segment, constants, out, list, work);
        // If the compiler knew that it's the same condition, all of the above would be there twice.
        if hidden(small) {
            return Ok(stream.add(matches, segment.input.len())?);
        }
        let level = if cfg!(test) { self.level % ALONE } else { self.level };
        (stream.long, stream.least) = (*long, if level == 1 { *least } else { 22 });
        let new = segment.input.len() - segment.from;
        if level <= 2 && new > 1 << 15 {
            stream.price = block::SAMPLED;
        }
        // The finder for long matches keeps short segments, too. It may give them to the encoder in several pieces.
        stream.few = level == 1 && !stream.long && !segment.known && new <= batches::FEW;
        if !stream.long {
            match Finder::of(self.level, self.cpu).ok_or(NoMemory)? {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Finder::FastAvx2(cpu, step) => {
                    Reused::find(&mut parts.fast_avx2).ok_or(NoMemory)?.compress(cpu, step, stream)?
                }
                #[cfg(any(
                    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                ))]
                Finder::FastArm(step) => Reused::find(&mut parts.fast_arm).ok_or(NoMemory)?.compress(step, stream)?,
                #[cfg(any(
                    test,
                    not(any(
                        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    ))
                ))]
                Finder::FastPlain(two) => {
                    if !middle::Cpu::ALWAYS {
                        Reused::find(&mut parts.fast_plain).ok_or(NoMemory)?.compress(two, stream)?;
                    }
                }
                Finder::Middle(cpu, effort) => {
                    Reused::find(&mut parts.middle).ok_or(NoMemory)?.compress(cpu, effort, stream)?
                }
                Finder::Passes(cpu) => {
                    if passes.is_none() {
                        *passes = middle::Passes::new();
                    }
                    middle::passes(cpu, passes.as_mut().ok_or(NoMemory)?, stream)?
                }
                Finder::Best(step) => {
                    if best.is_none() {
                        *best = Best::new();
                    }
                    best.as_mut().ok_or(NoMemory)?.compress(step, stream)?
                }
                #[cfg(any(
                    test,
                    not(any(
                        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                        all(target_arch = "wasm32", target_feature = "simd128")
                    ))
                ))]
                Finder::MiddlePlain => {
                    if !middle::Cpu::ALWAYS {
                        Reused::find(&mut parts.middle_plain).ok_or(NoMemory)?.compress(level, stream)?;
                    }
                }
            }
        }
        if stream.long {
            let repeats = match &mut *parts.middle {
                Some(middle) => middle.repeats(),
                None => Reused::find(&mut parts.repeats).ok_or(NoMemory)?,
            };
            repeats.compress(!*long, level, stream)?;
            (*end, *written) = (stream.segment.input.len(), stream.written);
            if stream.any_long {
                *seen = 1;
            }
            if !stream.long {
                *least = least.saturating_mul(2);
            }
            // It goes on until the rest of a segment has no long matches, or several segments in a row.
            *long = stream.long & (*seen < READY);
            if !*long {
                *seen = GONE;
            }
        }
        Ok(())
    }

    /// The same with a new vector.
    ///
    /// # Panics
    /// If there isn't enough memory, like everything else that allocates vectors
    pub fn compress_to_vec(&mut self, format: Format, input: &[u8]) -> Vec<u8> {
        let mut v = vec![0; compress_bound(format, input.len())];
        let n = self.compress(format, input, &mut v).expect("there isn't enough memory");
        v.truncate(n);
        v
    }
}

/// The largest size that [`Compressor::compress`] can make out of `len` bytes, with any level
pub const fn compress_bound(format: Format, len: usize) -> usize {
    let wrapper = match format {
        Format::Raw => 0,
        Format::Zlib => ZLIB_OVERHEAD,
        Format::Gzip => GZIP_OVERHEAD,
    };
    // There is always one block.
    len.saturating_add(5 * more_blocks(len) as usize + 5 + wrapper)
}
