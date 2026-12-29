//! What the fast match finders have around their passes. They get the input in batches of about 16 KB, with a window around
//! each, and the encoder gets the matches of each batch.
use super::NoSpace;
use super::block::{BLOCK_MAX, HISTORY, Matches, PADDING, Segment, Stream};
use super::table::Constants;
use crate::common::*;
use crate::cpu::hidden;
#[cfg(test)]
use crate::mem::{Junk, Zeroable, is_zero, spoil};

/// The part of the input that the passes see. Places in it have 16 bits, so accesses don't need a check.
pub(super) type Window = [u8; (1 << 16) + 192];
/// So many bytes of a window are in use at most: nothing that gets added to a place may make it too large for 16 bits.
pub(super) const REACH: usize = (1 << 16) - (2 << 10);
/// Then there are only zeros, if the input doesn't go on. Since they are the ones that a segment can have behind it, its last
/// window needs no copy.
const _: () = assert!(size_of::<Window>() - REACH == PADDING);
/// No batch starts earlier in the stream. So the passes can always compare this many bytes in front of a place.
pub(super) const FRONT: usize = HISTORY - WINDOW_SIZE;

/// Up to this size, the first level writes a segment with the static codes. Making others would take longer than all the rest at 1 KB,
/// and two thirds of that here. It has to fit into one batch of each finder.
pub(super) const FEW: usize = 4096;
/// Up to this size, it looks up every position, and otherwise one of 2.
const ALL: usize = 384;
/// With fewer bytes than this at the end of a segment, the passes would look up more behind it than in front of it. So they don't start.
pub(super) const LEAST: usize = 8;

/// Room for the matches of a batch. The lists are a bit longer, because 8 matches are written at once.
pub(super) const MATCHES: usize = 8 << 10;

/// Where a batch starts, and what is around it. All places are in the window.
pub(super) struct Batch<'a> {
    /// It has [`HISTORY`] bytes in front of the batch, or else all that there are.
    pub(super) window: &'a Window,
    /// The position of the window in the stream
    pub(super) base: usize,
    pub(super) from: usize,
    /// The end of the segment, or of the window. Matches end here at the latest.
    pub(super) limit: usize,
    /// What the finders look up, see [`strings`]: this XOR `0x0302_0100` has the number of each byte, counted from the place. So with
    /// 0, it's the next 4 bytes.
    #[allow(dead_code)] // The finders without SIMD don't need it.
    pub(super) strings: u32,
    /// What a match costs, in eighths of a literal
    #[allow(dead_code)]
    pub(super) cost: u32,
    /// They should look up one of so many positions.
    #[allow(dead_code)]
    pub(super) step: u32,
    /// The bits of a hash that count. The table has 2^14 entries, but a short message only gets one or two of them for each byte:
    /// that's enough for it, the others needn't get into the cache, and new memory for them would have to be cleared first.
    #[allow(dead_code)]
    pub(super) hash: u32,
    #[allow(dead_code)]
    pub(super) constants: &'a Constants,
    /// The first place that matches can come from. The places in [`Found`] are counted from here.
    #[allow(dead_code)]
    pub(super) floor: usize,
}

/// The first 3 bytes. Instead of the fourth one, there is a 0, as shuffles put one there for a number above 127.
pub(super) const THREE: u32 = 1 << 31;
/// Bytes 0, 2, 4 and 6
pub(super) const EVERY_OTHER: u32 = 0x0604_0200 ^ 0x0302_0100;

#[cfg(all(
    test,
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
impl Batch<'_> {
    /// The bytes that the finders look up at a place, in plain code
    pub(super) fn string(&self, at: usize) -> u32 {
        let places = (0x0302_0100 ^ self.strings).to_le_bytes();
        u32::from_le_bytes(places.map(|i| if i < 128 { self.window[at + i as usize] } else { 0 }))
    }
}

/// The matches of a batch, with places in the window. The first entry stands for what is in front of the batch: it ends at 0
/// and has the offset of the last match, so that there always is one. For its start, the driver adds up how many bytes no batch
/// had because a match went on there. A finder that wants to know that sets it back to 0.
pub(super) type Found = Matches<[u32; 3 * ROOM]>;
pub(super) const ROOM: usize = MATCHES + 1 + Matches::SLACK;
zeroable! {
    /// Memory for [`compress`]
    #[repr(C)] // What comes first needs less code.
    pub(super) struct Space {
        /// How long the last copy was
        used: usize,
        /// What [`strings`] said about the last batch, and memory for it
        kept: u32,
        places: [u8; 256],
        pub(super) found: Found,
        /// A copy of the end of the input. In front of it and behind it, there are only zeros.
        copy: [u8; FRONT + size_of::<Window>()],
    }
}

#[cfg(test)]
impl Space {
    /// Puts junk into all that an earlier stream may have changed.
    pub(super) fn spoil(&mut self, junk: &mut Junk) {
        let Space { found, copy, used, places, kept } = self;
        let (front, copy) = copy.split_at_mut(FRONT);
        assert!(found.parts::<ROOM>()[1][0] == 0 && *front == [0; FRONT] && is_zero(&copy[*used..]));
        spoil(found, junk);
        Zeroable::spoil(copy, junk);
        spoil(used, junk);
        spoil(places, junk);
        spoil(kept, junk);
        found.parts::<ROOM>()[1][0] = 0;
        *used %= copy.len() + 1;
        copy[*used..].fill(0);
    }
}

/// For each hash value the last position, in the lowest [`POSITION_BITS`]. Above them, there is something about the bytes there.
pub(super) type Table = [u32; 1 << 14];
pub(super) const POSITION_BITS: u32 = 22;
/// The passes look up less than this far beyond the end of a segment. 192 would be enough, but the instructions are shorter with this.
pub(super) const ROUND: usize = 4096;

/// What has to be added to a position in the stream for one in the table. These go on from one stream to the next one, so that none has
/// to clear the table. `used` is where the last segment has ended.
// Without SIMD, there is no such table.
#[allow(dead_code)]
#[inline(always)]
pub(super) fn shift(table: &mut Table, used: &mut u64, segment: &Segment) -> u32 {
    /// What the table has from other streams has to be too far away, and so does an empty entry.
    const APART: u64 = (WINDOW_SIZE + ROUND) as u64;
    let Segment { input, from, base, .. } = *segment;
    let new = (input.len() - from) as u64;
    if from == 0 {
        *used += APART;
    }
    // An entry that is more than 1 << POSITION_BITS away can look like a near one. So before that, positions begin again.
    if *used + new > (1 << POSITION_BITS) - ROUND as u64 {
        let back = (*used - APART) as u32;
        // If the compiler knew that this is the same condition, there would be two copies of the one above.
        if hidden(from) == 0 {
            table.fill(0);
        } else {
            // What can still be found keeps its distance.
            for i in 0..table.len() {
                no_unrolling();
                let entry = table[i];
                table[i] = if entry % (1 << POSITION_BITS) > back { entry - back } else { 0 };
            }
        }
        *used = APART;
    }
    let shift = used.wrapping_sub((base + from) as u64) as u32;
    *used += new;
    shift
}

/// Compresses a segment in batches.
///
/// `passes` goes through one batch of up to 16 KB, and returns where it ends. It puts its matches into the list, in their
/// order. None may start in front of the batch. If the last one goes on behind it, then the next batch starts there.
///
/// They should look up one of `step` positions. With 1, tables of numbers take less time than for the others, so this looks for them with
/// more care. 0 is for passes that decide this themselves, and whose window has to begin with the input.
// 64-bit ARM has enough registers for it within its caller, where it takes fewer bytes.
#[cfg_attr(not(target_arch = "aarch64"), inline(never))]
pub(super) fn compress(
    step: usize,
    stream: &mut Stream,
    space: &mut Space,
    passes: &mut dyn FnMut(&Batch, &mut Found, &mut Stream) -> usize,
) -> Result<(), NoSpace> {
    let Segment { input, from, closed, .. } = stream.segment;
    let Space { found, copy, used, places, kept } = space;
    let whole = (from == 0) & closed;
    let new = input.len() - from;
    let mut copied = input.len() + 1; // where the part of the input in `copy` starts
    // The window of a short input begins with the zeros in front of its copy. So the passes can look up its first bytes, too.
    let ahead = if (new <= FEW) & whole & (step != 0) { FRONT } else { 0 };
    let mut step = if stream.few { 1 + (new > ALL) as usize } else { step };
    let mut at = from.max(FRONT - ahead).min(input.len());
    if from == 0 {
        (found.parts::<ROOM>()[2][0], *kept) = (1, 0);
    }
    // Eight bytes in 1..128 look like text, but not behind a table, whose rows can have letters, too. For small texts, looking for a table
    // would take 2 to 3% of the time.
    if let Some(&bytes) = input.get(at..).and_then(|rest| rest.first_chunk()) {
        let bytes = u64::from_le_bytes(bytes);
        if ((bytes.wrapping_sub(!0 / 255) | bytes) & (!0 / 255 << 7) == 0) & (*kept == 0) | stream.few {
            stream.table = 0;
        }
        // Capital letters, such as those of a sequence of DNA. Matches are short there, so every position counts.
        if stream.few & (bytes & (!0 / 255 * 0xe0) == !0 / 255 * 0x40) {
            step = 1;
        }
    }
    loop {
        let Segment { input, padded, base: before, .. } = stream.segment;
        // The static codes that a segment with few tokens gets have long ones for all literals.
        let price = if stream.few { 0 } else { price(input, at) };
        let (mut start, last) = (at, found.parts::<ROOM>()[2][0]);
        found.count = 0;
        // The last match may have been cut at the end of a window or segment. The passes might not find it again, because
        // they don't know what is inside of long ones. In a new stream, the encoder also gets the bytes in front of `FRONT`.
        let more = if at == 0 { 0 } else { equal(input, at + (BLOCK_MAX - FRONT), at, last as usize) };
        if input.len() - at < LEAST {
            at = input.len();
        } else if more >= if stream.few { 64 } else { MIN_MATCH } {
            // This is a batch of its own, and a segment with few tokens can only have one.
            stream.few = false;
            found.count = 1;
            let [start, end, offset] = found.parts::<ROOM>();
            start[0] = start[0].wrapping_add(more as u32);
            (start[1], end[1], offset[1]) = (0, more as u32, last);
        } else {
            start = at.saturating_sub(HISTORY).min(input.len().saturating_sub(REACH));
            let window = match part(padded, start..).first_chunk() {
                Some(window) if ahead == 0 => window,
                _ => {
                    // One copy is enough for the last few batches.
                    if copied != start {
                        copied = start;
                        let (rest, copy) = (&input[start..], &mut copy[FRONT..]);
                        part_mut(copy, ..rest.len()).copy_from_slice(rest);
                        // The passes may look at all of it, but that must not make a difference.
                        if let Some(old) = copy.get_mut(rest.len()..*used) {
                            old.fill(0);
                        }
                        *used = rest.len();
                    }
                    copy[FRONT - ahead..].first_chunk().unwrap()
                }
            };
            // Where the window begins
            let origin = start.wrapping_sub(ahead);
            let (from, limit) = (at.wrapping_sub(origin), REACH.min(input.len().wrapping_sub(origin)));
            let care = (step == 1) as usize * stream.table as usize;
            let strings = if stream.table == 0 { 0 } else { strings(window, [from, limit], places, care) };
            *kept = strings;
            if strings == 0 {
                stream.table = 0;
            }
            let constants = stream.constants;
            let hash = !0 >> if whole { (limit as u32).leading_zeros().saturating_sub(18) } else { 0 };
            let base = before.wrapping_add(origin);
            let step = if strings == 0 { step } else { 1 };
            // x86-64 has no registers left for this here, so its finder does it.
            let step = if cfg!(target_arch = "x86_64") { step } else { denser(step, before.wrapping_add(at)) };
            // 29 is more than 2 literals cost. In tables of numbers, literals cost more, so a match costs one less of them. (There, a match
            // of 2 bytes with a near offset may seem to be worth it. Nobody writes it down then.)
            const _: () = assert!(THREE >> 28 == 8 && EVERY_OTHER >> 28 == 0);
            let (cost, step) = (29 + price - (strings >> 28), step as u32);
            let batch = Batch { window, base, from, limit, strings, cost, step, hash, constants, floor: ahead };
            at = origin.wrapping_add(passes(&batch, found, stream));
        }
        (found.base, found.count) = (start, found.count % MATCHES);
        let last = found.count;
        let [_, ends, offsets] = found.parts::<ROOM>();
        offsets[0] = offsets[last];
        at = at.max(start + ends[last] as usize);
        prof!(encode, stream.add(found, at))?;
        if (at == stream.segment.input.len()) | stream.long | stream.few {
            return Ok(());
        }
    }
}

/// At level 1, the batches look up one of 3 positions, but every eighth one looks up one of 2. This takes 1 to 2% more time for 0.4% less
/// output, because the batches behind it find more, too.
#[inline(always)]
pub(super) fn denser(step: usize, position: usize) -> usize {
    if position & 0x1c000 == 0x10000 { step & !(step >> 1) } else { step }
}

/// Which bytes the finders have to look up here, see [`Batch::strings`]. In most data, that's 4 in a row. In tables of numbers, few of
/// them come again, but many of 3 bytes do, with another byte behind them, and mostly some records of the same size away. So this counts
/// how many are as far away as the last one that did, or a multiple of 8 bytes, and takes off those that aren't. The more `care`, the
/// more it looks at, and the less it asks for. 2 is for data that hardly gets smaller, such as samples of 16 bits or the code of programs:
/// there, a multiple of 2 is enough, and it takes off nothing. 3 is for the start of a segment, where every distance counts.
///
/// Letters that aren't in ASCII often have 2 or 3 bytes, and most of them begin with the same ones. So with care, text would look like a
/// table. But nearly every table has both bytes from 128 on and control characters, and no text does. Those from 8 to 15 don't count,
/// because tabs and the ends of lines are among them. In text with 16 bits for each letter, 4 bytes are only 2 letters, so there it
/// takes every other byte.
///
/// It doesn't matter what is in the list of `places` before: each string gets there before it can come again.
fn strings(window: &Window, [from, limit]: [usize; 2], places: &mut [u8; 256], care: usize) -> u32 {
    let other = care as i32 / 2 - 1;
    // Which bytes there are: one bit for each 8 values. Without care, all of them count as there.
    let (mut count, mut distance, mut wide, mut values) = (care as i32, 0, 0, other as u32);
    // No string goes on behind the end. There are only zeros, and those would count as control characters.
    for i in 0..(128 + 64 * care).min(limit - from - 3) {
        no_unrolling();
        let load = |i: usize| load32(window, (from + i) as u16 as usize);
        let string = load(i);
        // Two letters with 16 bits each, from every other place
        wide += (string.wrapping_sub(0x0020_0020) & 0xff80_ff80 == 0) as i32;
        let hash = (string << 8).wrapping_mul(0x9e37_79b1) >> 24;
        let old = core::mem::replace(&mut places[hash as usize], i as u8) as usize;
        values |= 1 << (string >> 27);
        let differs = string ^ load(old);
        if differs != 0 && differs << 8 == 0 && old < i {
            let before = core::mem::replace(&mut distance, i - old);
            count += if distance == before || distance & 7 >> care == 0 { 1 } else { other };
        }
    }
    if wide > 52 {
        EVERY_OTHER
    } else if count > 5 && values & 0b1101 != 0 && values >> 16 != 0 {
        THREE
    } else {
        0
    }
}

/// How much more a match costs in the batch at `at` than in most, in eighths of a literal: if there are only a few different bytes, literals
/// have short codes, and a match costs as much as more of them. In less than 1000 bytes, a sample would tell too little.
fn price(input: &[u8], at: usize) -> u32 {
    let size = (input.len().wrapping_sub(at) as u32).min(1 << 14);
    if size < 1000 {
        return 0;
    }
    let most = 16 + (size * 3 >> 13);
    // With less than 4 different ones, there are only a few long matches, which get the static codes in a small batch. So this counts
    // from -4 on.
    let (mut number, mut seen, mut place) = (!3u32, 0u64, 1u32);
    while let Some(bytes) =
        input.get(at + (place as u64 * (size - 8) as u64 >> 32) as usize..).and_then(<[u8]>::first_chunk)
    {
        let mut bytes = u64::from_le_bytes(*bytes);
        // Runs are worth a match however short the codes are. The finder with AVX2 does better without this.
        if cfg!(not(target_arch = "x86_64")) && bytes == bytes.rotate_left(8) {
            number = number.wrapping_add(4);
        }
        loop {
            no_unrolling();
            // Letters, digits and what is between them only have different numbers in the lowest 6 bits.
            number = number.wrapping_add((seen >> (bytes & 63) & 1 == 0) as u32);
            seen |= 1 << (bytes & 63);
            bytes >>= 8;
            if bytes == 0 {
                break;
            }
        }
        // This jumps around, to 14 places. With the same distance between them, all could be in the same few columns of a table.
        const JUMP: u32 = 0x9e37_79b1;
        place = place.wrapping_mul(JUMP);
        if place == JUMP.wrapping_pow(14) || number as i32 >= most as i32 {
            break;
        }
    }
    most.saturating_sub(number)
}

/// How many bytes from `at` on, but in front of the place `limit`, are the same as those that begin `offset` bytes earlier
#[inline(never)]
pub(super) fn equal(bytes: &[u8], limit: usize, at: usize, offset: usize) -> usize {
    let (limit, mut end) = (limit.min(bytes.len()), at);
    if let Some(last) = limit.checked_sub(16) {
        let load = |at: usize| u128::from_le_bytes(*bytes[at.min(last)..].first_chunk().unwrap());
        while end <= last {
            let differs = load(end) ^ load(end.wrapping_sub(offset));
            if differs != 0 {
                return end + differs.trailing_zeros() as usize / 8 - at;
            }
            end += 16;
        }
    }
    while end < limit && bytes.get(end) == bytes.get(end.wrapping_sub(offset)) {
        no_unrolling();
        end += 1;
    }
    end - at
}
