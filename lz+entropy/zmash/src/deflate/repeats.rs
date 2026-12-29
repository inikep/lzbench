//! A match finder for data that consists of long matches, for levels 1 to 8
//!
//! In logs, tables, XML and the like, most bytes are in matches of some hundred bytes. It would be a waste of time to look each
//! of them up. This finder only does it in the gaps between matches, and at the end of each one, where another one may go on
//! farther. So the time that it takes depends on the number of matches, and hardly on the number of bytes. [`Stream::add`]
//! decides where it takes over, and where it stops inside of a segment. After several short ones without long matches, it stops, too.
use super::NoSpace;
use super::batches::equal;
use super::block::{Matches, Segment, Stream};
use crate::common::*;
use crate::mem::clear;
use core::num::NonZeroU32;

/// The size of a piece. It gets larger if the last match goes on.
const PART: usize = 16 << 10;
/// Without the first `EARLY` bytes, the matches of a piece stand for at least `SHORT` bytes each, with the literals in front of them.
/// Otherwise, it ends early: this is probably text, so the other finder is going to take over and do all of the piece again.
const EARLY: usize = 2 << 10;
const SHORT: usize = 24;
/// More than the matches that fit into a piece. The last one can have so many tokens that it goes on for 4 times its size.
const LIST: usize = 2 << 10;
const _: () = assert!((PART + EARLY) / SHORT + 4 * PART / MAX_MATCH + 2 + Matches::SLACK <= LIST);
const BITS: u32 = 13;
/// So many bytes of a position get looked up.
const LONG: usize = 16;

type Found = [u32; 3 * LIST];
zeroable! {
    /// If the other finder is [`Middle`](super::middle::Middle), this is in the memory of its tables.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Repeats {
        /// The matches of a piece. While it is being made, some of them end behind the start of the next one.
        found: Matches<Found>,
        /// For each position, the one before with the same hash value of 16 bytes
        before: [u16; WINDOW_SIZE],
        /// The last position with each hash value of 16 bytes, and with each one of 5 bytes, modulo 2^16
        last: [[u16; 1 << BITS]; 2],
    }
}

plain_struct! { Matches<Found> { base: usize, count: usize, lists: Found } }
plain_struct! { Repeats { found: Matches<Found>, before: [u16; WINDOW_SIZE], last: [[u16; 1 << BITS]; 2] } }

impl Repeats {
    /// Puts a position with these bytes into the tables, and returns how far away the last ones with the same hash values are.
    #[inline(always)]
    fn remember(&mut self, bytes: &[u8; LONG + 4], position: usize) -> [usize; 2] {
        let [first, second] = [0, 8].map(|i| load64(bytes, i));
        let sum = first.wrapping_mul(0x9e37_79b1_85eb_ca87);
        // The lower half of a product knows nothing of the higher bytes, so this is a hash value of 5 bytes.
        let hashes = [sum.wrapping_add(second.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)) >> (64 - BITS), sum >> (40 - BITS)];
        let position = position as u16;
        let [long, short] = &mut self.last;
        let [long, short] = [(long, hashes[0]), (short, hashes[1])]
            .map(|(table, hash)| core::mem::replace(&mut table[hash as usize % (1 << BITS)], position));
        self.before[position as usize % WINDOW_SIZE] = long;
        [long, short].map(|last| position.wrapping_sub(last) as usize)
    }

    /// Hands the `count` matches of a piece over to the encoder. Where two of them overlap, the first one ends early. In the loop below,
    /// the addresses of the lists would take registers away from everything else.
    #[inline(never)]
    fn add(&mut self, count: usize, from: usize, to: usize, stream: &mut Stream) -> Result<(), NoSpace> {
        let [starts, ends, _] = self.found.parts::<LIST>();
        for i in 1..=count % LIST {
            no_unrolling();
            ends[i - 1] = ends[i - 1].min(starts[i]);
        }
        (self.found.base, self.found.count) = (from, count);
        stream.add(&self.found, to)
    }

    /// Goes on with the next piece of a stream. If the finder is `new`, it doesn't know yet what is in front of that. It looks at
    /// so many earlier places to replace a match.
    // 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    pub(super) fn compress(&mut self, new: bool, tries: u32, stream: &mut Stream) -> Result<(), NoSpace> {
        let Segment { input, base, .. } = stream.segment;
        // Where this one is at work, it stays for a bit longer than it would need to take over. The first piece is never given back:
        // the other finder could do that again.
        let least = stream.least * 3 / 4;
        stream.least = if new { 0 } else { least };
        // So many positions at the end of a match get looked up.
        let last = (4 | tries & 8) as usize;
        let step = (32 / tries.max(1)) as usize;
        // If the text has a period, such as records of the same size that are nearly the same, then this is it, and offsets are
        // multiples of it.
        let mut period = NonZeroU32::new(WINDOW_SIZE as u32).unwrap();
        // Where the last match ends, and how many there are
        let mut from = stream.at();
        let (mut at, mut covered, mut count) = (from, from, 0);
        let mut fixed = from;
        if new {
            // This is cheaper than to write zeros where they are needed: into the tables, and in front of the matches.
            clear(self);
            (at, covered) = (from.saturating_sub(WINDOW_SIZE), from + last);
        }
        loop {
            let own = input.get(at..).and_then(|rest| rest.first_chunk::<{ LONG + 4 }>());
            let goes_on = at < covered || at < from + PART && at + EARLY >= from + SHORT * count;
            let Some(own) = own.filter(|_| goes_on) else {
                if at + LONG + 4 > input.len() {
                    at = input.len();
                }
                self.add(count, from, at, stream)?;
                if at == stream.segment.input.len() || !stream.long {
                    return Ok(());
                }
                stream.least = least;
                (from, covered, count) = (at, at, 0);
                fixed = at;
                continue;
            };
            let here = at;
            let [mut offset, short] = self.remember(own, base + here);
            if here + last < covered {
                // Only some positions inside of a match get into the tables.
                at = (covered - last).min(here + step);
                continue;
            }
            at += 1;
            // One that begins near the end of the last match has to cover that and go on farther. And if the last one repeats a few
            // bytes, a large offset would cost too much. Elsewhere, the first one that fits is good enough.
            let inside = here < covered;
            let (mut through, mut most, mut left) = (here, WINDOW_SIZE, 2);
            if inside {
                let i = count % LIST;
                let [starts, _, offsets] = self.found.parts::<LIST>();
                (through, most) = (from + starts[i] as usize + MIN_MATCH - 1, most.min(1024 * offsets[i] as usize));
                left = if (covered - here).is_multiple_of(4) { tries } else { 1 };
            }
            // No piece gets much larger, so that a finder that is faster for endless repeats can take over.
            let limit = from + 4 * PART;
            let (mut found, mut end) = (0, if inside { covered } else { here });
            // One that doesn't go on behind the end is of no use, and most don't. The next bytes show that sooner than all of the match
            // would. Near the end of the input these are others, so there up to 3 bytes can be missed.
            let next = |at: usize| load32(input, at.min(input.len() - 4)) << 8;
            while left > 0 {
                if offset.wrapping_sub(1) < most.min(through) && next(end) == next(end - offset) {
                    let to = through + equal(input, limit, through, offset);
                    if to >= end + MIN_MATCH {
                        (found, end) = (offset, to);
                    }
                }
                let before = self.before[(base + here).wrapping_sub(offset) % WINDOW_SIZE];
                offset = if left == 2 { short } else { ((base + here) as u16).wrapping_sub(before) as usize };
                left -= 1;
            }
            let Some(found_offset) = NonZeroU32::new(found as u32) else { continue };
            let mut start = through;
            while start > fixed
                && let Some(text) = input.get(start.wrapping_sub(found + 8)..start)
                && let (Some(a), Some(b)) = (text.last_chunk::<8>(), text.first_chunk::<8>())
            {
                let differs = u64::from_le_bytes(*a) ^ u64::from_le_bytes(*b);
                start -= differs.leading_zeros() as usize / 8;
                if differs != 0 {
                    break;
                }
            }
            let (mut start, end, found) = ((start.max(fixed) - from) as u32, (end - from) as u32, found as u32);
            const LONGEST: u32 = MAX_MATCH as u32;
            let [starts, ends, offsets] = self.found.parts::<LIST>();
            while count > 0 {
                // It isn't needed if this one covers it, or nearly, or if the one before goes on nearly up to this one.
                if starts[count % LIST] + 4 <= start && ends[(count - 1) % LIST] + 3 < start {
                    break;
                }
                count -= 1;
            }
            debug_assert!(start + MIN_MATCH as u32 <= end && count + Matches::SLACK < LIST);
            // A match gets cut into tokens here. If the text has a period, but for single bytes that are different, that is the best
            // offset, as one that comes again and again has a short code. Only behind such a byte, the source has that one in it,
            // too, so the token there needs a larger one. A few tokens in a row without the period are the end of it.
            let mut smallest = if found % period == 0 { period.get() } else { found };
            let mut failed = 0;
            while start + MIN_MATCH as u32 <= end {
                let (mut offset, to) = (smallest, end.min(start + LONGEST));
                while offset < found
                    && equal(input, from + to as usize, from + start as usize, offset as usize) < (to - start) as usize
                {
                    offset *= 2;
                }
                offset = offset.min(found);
                failed = failed << 1 | (offset == found) as u32;
                if failed % 8 == 7 {
                    (smallest, period) = (found, found_offset);
                }
                count += 1;
                for (list, x) in [(&mut *starts, start), (&mut *ends, to), (&mut *offsets, offset)] {
                    list[count % LIST] = x;
                }
                if to == start + LONGEST {
                    fixed = from + to as usize;
                }
                start = to;
            }
            covered = from + start as usize;
        }
    }
}
