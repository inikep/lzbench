//! Writes bits to a buffer, the lowest one of each byte first.
use super::NoSpace;
use crate::common::{BLOCK_STORED, likely, no_unrolling};
use crate::cpu::hidden;

pub(crate) struct BitWriter<'a> {
    out: &'a mut [u8],
    /// How many bits there are. The last byte is already in `out`, even if it isn't complete.
    size: u64,
    /// The last 64 of them, the latest one at the top
    last: u64,
}

/// How many bytes it takes to have room for so many bits. `div_ceil` needs more code, because it works for the largest numbers, too.
#[inline(always)]
fn bytes_for(bits: u64) -> u64 {
    (bits + 7) >> 3
}

/// What is known about an output, and what the next one has to know if the stream goes on there
#[derive(Clone, Copy, Default)]
pub(crate) struct Bits {
    /// How many there are
    pub(crate) size: u64,
    /// The last 64 of them, the latest one at the top
    last: u64,
}

impl Bits {
    /// How many bytes they take. If the last one isn't complete, the rest of it are zeros.
    #[cfg(test)]
    pub(crate) fn bytes(self) -> usize {
        self.size.div_ceil(8) as usize
    }
}

/// The end of the output, for a loop that keeps it in registers
pub(crate) struct Tail<'a> {
    out: &'a mut [u8],
    /// The last place in it where 8 bytes can start
    most: usize,
    /// How many bits there are, minus 57. Eight times less than that is where the last 8 bytes start.
    at: u64,
    last: u64,
    /// The number 7, but the compiler doesn't know that. Otherwise it wouldn't use the instruction for "and not".
    seven: u64,
}

/// Joins the codewords of some entries. Returns them at the top of a word, and their number of bits in the lowest byte of another
/// one. What is in the lowest 6 bits of the first one, or above that byte, means nothing.
#[inline(always)]
pub(crate) fn join<const N: usize>(entries: [u64; N]) -> (u64, u64) {
    let (mut word, mut bits) = (entries[0], entries[0]);
    for &e in &entries[1..] {
        word = word.wrapping_shr(e as u32) | e;
        bits = bits.wrapping_add(e);
    }
    (word, bits)
}

impl Tail<'_> {
    /// How many can be appended at once: a byte of a word may already have 7 others.
    pub(crate) const MOST: u64 = 57;

    /// Appends codewords that are [`join`]ed, which have to have at most [`MOST`](Self::MOST) bits.
    ///
    /// Returns whether that was possible. It isn't while the output has fewer than 8 bytes. Then [`BitWriter::append`] has to be
    /// used.
    #[inline(always)]
    pub(crate) fn append(&mut self, (word, bits): (u64, u64)) -> bool {
        let at = self.at.wrapping_add(bits as u8 as u64);
        // The last of these 8 bytes has the last bit, so nothing is written behind it.
        let from = (at >> 3) as usize;
        // On ARM, this makes the check of the range shorter. Other CPUs have no register left for one more number.
        let fits = !cfg!(target_arch = "aarch64") || from <= self.most;
        let to = self.out.get_mut(from..from.wrapping_add(8));
        if likely(fits && to.is_some())
            && let Some(to) = to
        {
            self.last = self.last.wrapping_shr(bits as u32) | word & !63;
            self.at = at;
            to.copy_from_slice(&self.last.wrapping_shr((!at & self.seven) as u32).to_le_bytes());
            return true;
        }
        false
    }

    /// Whether the number in the lowest byte, which is at most 185, is one that can be appended at once
    #[inline(always)]
    pub(crate) fn fits(bits: u64) -> bool {
        if cfg!(target_arch = "aarch64") {
            // A test of one bit is one instruction less than one of a byte.
            bits.wrapping_add(127 - Tail::MOST) & 128 == 0
        } else {
            bits as u8 <= Tail::MOST as u8
        }
    }

    /// What the writer has to know: see [`BitWriter::set`]
    #[inline(always)]
    pub(crate) fn state(&self) -> (u64, u64) {
        (self.at, self.last)
    }
}

impl<'a> BitWriter<'a> {
    #[cfg(test)]
    pub(crate) fn new(out: &'a mut [u8]) -> BitWriter<'a> {
        BitWriter::after(out, Bits::default())
    }

    /// Goes on behind the last output. If that ended with a byte that isn't complete, it is the first one here.
    pub(crate) fn after(out: &'a mut [u8], bits: Bits) -> BitWriter<'a> {
        // With a 7 that the compiler knows, it would take both numbers at once, and need 16 bytes of memory for that.
        BitWriter { out, size: bits.size & hidden(7), last: bits.last }
    }

    /// How many bits there are so far
    pub(crate) fn position(&self) -> u64 {
        self.size
    }

    /// Fails if there was no room for all of them. Nothing else here tells about that: what doesn't fit isn't written.
    pub(crate) fn fits(&self) -> Result<(), NoSpace> {
        if self.size <= self.out.len() as u64 * 8 { Ok(()) } else { Err(NoSpace) }
    }

    /// Appends the lowest `count` bits (1 to 57). The others have to be zeros.
    #[inline(never)]
    pub(crate) fn put(&mut self, bits: u64, count: u64) {
        debug_assert!((1..=57).contains(&count) && bits >> count == 0);
        self.append(bits << (count.wrapping_neg() & 63) | count);
    }

    /// Appends the highest n bits of an entry, where n is the lowest 6 bits. The bits between have to be zeros. If there is no room,
    /// they only get counted.
    #[inline(never)]
    pub(crate) fn append(&mut self, entry: u64) {
        self.last = self.last.wrapping_shr(entry as u32) | entry & !63;
        self.size += entry & 63;
        // The last 8 bytes, or the first ones while there aren't so many
        let start = bytes_for(self.size).saturating_sub(8);
        let bits = self.last.wrapping_shr((start * 8).wrapping_sub(self.size) as u32).to_le_bytes();
        let Some(out) = self.out.get_mut(start as usize..) else { return };
        if let Some(to) = out.first_chunk_mut() {
            *to = bits;
        } else if start == 0 {
            // There is only room for fewer.
            out.copy_from_slice(&bits[..out.len()]);
        }
    }

    /// The end of the output, where [`Tail::append`] writes 8 bytes at a time, if there is room for so many
    #[inline(always)]
    pub(crate) fn tail(&mut self) -> Option<Tail<'_>> {
        let most = self.out.len().checked_sub(8)?;
        let at = self.size.wrapping_sub(Tail::MOST);
        Some(Tail { out: self.out, most, at, last: self.last, seven: hidden(7) })
    }

    /// Takes over what has been appended to the [`Tail`].
    #[inline(always)]
    pub(crate) fn set(&mut self, (at, last): (u64, u64)) {
        (self.size, self.last) = (at.wrapping_add(Tail::MOST), last);
    }

    /// Forgets everything behind what [`bits`](Self::bits) were there.
    pub(crate) fn back(&mut self, to: Bits) {
        (self.size, self.last) = (to.size, to.last);
    }

    /// Appends the start of a stored block with so many bytes, which begin at the next whole byte.
    #[inline(never)]
    pub(crate) fn put_stored(&mut self, last: bool, len: usize) {
        let before = 3 + (self.size + 3).wrapping_neg() % 8;
        let len = len as u16 as u64;
        self.put(last as u64 | (BLOCK_STORED as u64) << 1 | (len | (len ^ 0xffff) << 16) << before, before + 32);
    }

    /// Goes on to the next whole byte and appends these.
    #[inline(never)]
    pub(crate) fn put_bytes(&mut self, bytes: &[u8]) {
        let start = bytes_for(self.size);
        self.last >>= start * 8 - self.size;
        let end = start + bytes.len() as u64;
        self.size = end * 8;
        for &byte in &bytes[bytes.len().saturating_sub(8)..] {
            no_unrolling();
            self.last = self.last >> 8 | (byte as u64) << 56;
        }
        if let Some(out) = self.out.get_mut(start as usize..end as usize) {
            out.copy_from_slice(bytes);
        }
    }

    pub(crate) fn bits(&self) -> Bits {
        Bits { size: self.size, last: self.last }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// Some bytes, such as the header of zlib, and then bit by bit: the words that are written also have what is in front.
    #[test]
    fn after_bytes() {
        for n in 0..20 {
            let mut want: Vec<u8> = (0..n).map(|i: u8| 0xa5 ^ i.wrapping_mul(37)).collect();
            let mut out = vec![0; n as usize + 10];
            let mut w = BitWriter::new(&mut out);
            w.put_bytes(&want);
            (0..80).for_each(|_| w.put(1, 1));
            want.resize(n as usize + 10, 0xff);
            assert_eq!(out, want);
        }
    }

    /// Entries of all sizes at all positions in a byte, one after the other and three at a time, up to the last byte of the output
    #[test]
    fn append() {
        let mut random = 1u64;
        let (rounds, step) = if cfg!(miri) { (10, 5) } else { (100, 1) };
        for n in (1..=Tail::MOST).step_by(step) {
            for start in (0..8).step_by(step) {
                let size = start as usize + rounds * 3 * n as usize;
                let (mut out, mut want) = (vec![0x55; size.div_ceil(8)], Vec::new());
                let mut w = BitWriter::new(&mut out);
                let mut add = |bits: u64, n: u64| want.extend((0..n).map(|i| (bits >> i & 1) as u8));
                if start != 0 {
                    w.put(0x55 >> (8 - start), start);
                    add(0x55 >> (8 - start), start);
                }
                for round in 0..rounds {
                    let entries = [(); 3].map(|_| {
                        random = random.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                        let word = random & !(!0 >> n) & !63;
                        add(word.rotate_left(n as u32), n);
                        word | n
                    });
                    let start = w.position();
                    let Some(mut tail) = w.tail() else {
                        // The output has less than 8 bytes. That's only so in Miri.
                        entries.iter().for_each(|&entry| w.append(entry));
                        continue;
                    };
                    let fits = 3 * n <= Tail::MOST;
                    // 57 bits, which no token has, would get into the lowest byte.
                    assert!(n > 56 || Tail::fits(join(entries).1) == fits);
                    let done = round % 2 == 0 && fits && tail.append(join(entries));
                    let state = tail.state();
                    w.set(state);
                    if !done {
                        assert!(round % 2 == 1 || !fits || start + 3 * n < 64);
                        entries.iter().for_each(|&entry| w.append(entry));
                    }
                }
                assert_eq!(w.position() as usize, want.len());
                let got = |i: usize| if i < size { out[i / 8] >> (i % 8) & 1 } else { 0 };
                assert!(want.iter().enumerate().all(|(i, &b)| got(i) == b), "{n} bits after {start}");
            }
        }
    }

    /// A stored block behind more than 512 MB of output
    #[test]
    fn stored_far_behind() {
        for size in (1u64 << 32) - 20..(1 << 32) + 20 {
            let mut w = BitWriter { out: &mut [], size, last: 0 };
            w.put_stored(false, 0);
            assert_eq!(w.position(), (size + 3).next_multiple_of(8) + 32);
        }
    }
}
