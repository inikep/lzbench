//! Decodes the symbols of a block one after the other.
use super::DecompressError::{self, BadData, NoSpace, Truncated};
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
use super::copy;
use super::input::{ASKS, Input, position};
use super::narrow;
use super::tables::*;
use crate::common::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::cpu::Avx2;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
use crate::cpu::Neon;
use core::hint::cold_path;

/// Where the output goes
pub(super) struct Output<'a> {
    /// The buffer can be larger than what the caller has room for.
    pub(super) data: &'a mut [u8],
    pub(super) at: usize,
    /// The most bytes that fit into the caller's buffer
    pub(super) max: usize,
}

/// A round of the loop writes up to so many bytes, if there is no match of more than 32: an entry with up to 3 literals, as far as the
/// compiler knows, and the 32 bytes that are always copied. Two entries with literals, or several at once, need less.
pub(super) const ROUND: usize = 3 + 32;
/// The fast ways to copy a match can change up to so many bytes from its start on.
pub(super) const MATCH_ROOM: usize = MAX_MATCH.next_multiple_of(64);
/// With so much room behind the end of the output, everything goes the fast way.
pub(super) const ROOM: usize = 7 + MATCH_ROOM;

/// Decodes up to the end of the block. After `NoSpace`, it can go on with a larger `out.max`, and after `Truncated`, with more input if
/// this was a piece: `s` and `out` are in front of a symbol that isn't decoded yet, which could be the end.
#[inline(never)]
pub(super) fn decode(t: &Small, large: Option<&Large>, s: &mut Input, out: &mut Output) -> Result<(), DecompressError> {
    let t = t.view(large);
    if t.litlen.is_empty() {
        return Err(BadData); // It never is. If `fast` had to find that out, there would be two loops here.
    }
    loop {
        if !ASKS {
            s.before = (out.at, s.pos);
        }
        let (pos, at) = fast(&t, s, out);
        (s.pos, out.at) = (pos & !ENDED, at);
        // `fast` can go past the real ends of the input and the output, but it stops right after the output's.
        if s.pos > s.end {
            // From the last place that is known not to be past the end, only what is there as a whole counts.
            ((out.at, s.pos), s.near) = (s.before, 0);
        } else if out.at > out.max {
            return Err(NoSpace);
        } else if pos & ENDED != 0 {
            return Ok(());
        }
        if careful(&t, s, out)? {
            return Ok(());
        }
    }
}

/// Decodes one symbol with all checks. Returns whether the block has ended.
#[cold]
#[inline(never)]
pub(super) fn careful(t: &View, s: &mut Input, out: &mut Output) -> Result<bool, DecompressError> {
    let b = s.peek();
    let (bits, bytes) = step(t, b, s.end - s.pos, out.data, out.at, out.max)?;
    s.pos += bits as u64;
    out.at += bytes as usize;
    Ok(bytes == 0)
}

/// Decodes the symbol at the lowest bit of `b`, which has `left` bits. Returns how many of them that has used, and the number of bytes of
/// output, which is 0 if the block ends there.
#[cold]
#[inline(never)]
fn step(t: &View, b: u64, left: u64, out: &mut [u8], at: usize, max: usize) -> Result<(u32, u32), DecompressError> {
    let x = t.symbol(b);
    let is_literal = x.entry >> 6 & 3 == 1;
    let to = at + is_literal as usize;
    let bytes = is_literal as u32 + x.len;
    if x.bits as u64 > left {
        return Err(Truncated);
    }
    if x.len != 0 && (x.offset as usize).wrapping_sub(1) >= to {
        return Err(BadData);
    }
    if at + bytes as usize > max {
        return Err(NoSpace);
    }
    if is_literal {
        *part_mut(out, at) = (x.entry >> 16) as u8;
    }
    copy_plain(out, to, x.offset as usize, x.len as usize);
    Ok((x.bits, bytes))
}

/// In a position in the input: the block has ended there.
pub(super) const ENDED: u64 = 1 << 63;
/// Decodes as long as there is so much input and room for output that nothing has to be checked, up to the end of the block or another
/// entry that is left to [`careful`]. Returns where that is in the input, maybe with [`ENDED`], and in the output. (While it runs,
/// these aren't worth registers.)
fn fast(t: &View, s: &mut Input, out: &mut Output) -> (u64, usize) {
    if NARROW {
        return narrow::fast(t, s, out);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    return fast_loop(Neon::get(), t, s, out);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(cpu) = Avx2::get() {
        return fast_avx2(cpu, cpu, t, s, out);
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")))]
    fast_plain(t, s, out)
}
/// This would need so many registers in its caller that small streams would take longer on other CPUs.
#[cfg(not(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")))]
#[inline(never)]
fn fast_plain(t: &View, s: &mut Input, out: &mut Output) -> (u64, usize) {
    fast_loop((), t, s, out)
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
    fn fast_avx2(cpu: Avx2, t: &View, s: &mut Input, out: &mut Output) -> (u64, usize) { fast_loop(cpu, t, s, out) }
}

/// Copies a match, as far as there is room.
#[inline(never)]
pub(super) fn copy_plain(out: &mut [u8], to: usize, offset: usize, len: usize) {
    const N: usize = 32;
    let (mut at, end, mut distance) = (to, to + len, offset);
    while at < end {
        no_unrolling();
        let Some(part) = out.get_mut(at.wrapping_sub(distance)..at + N).filter(|part| part.len() >= N) else {
            // too near to the end
            for i in at..end.min(out.len()) {
                no_unrolling();
                let Some(&byte) = out.get(i.wrapping_sub(offset)) else { return };
                out[i] = byte;
            }
            return;
        };
        let bytes: [u8; N] = *part.first_chunk().unwrap();
        *part.last_chunk_mut().unwrap() = bytes;
        if unlikely(distance < N) {
            // The bytes repeat, so that they are also right at twice the distance.
            (at, distance) = (at + distance, 2 * distance);
        } else {
            at += N; // The CPU knows this at once.
        }
    }
}

/// What the loops do differently on some CPUs
trait Cpu: Copy {
    /// Whether the loop also has what makes it faster, but larger
    const LARGE: bool;
    /// Whether a wrong branch takes longer than [`repeat`](Cpu::repeat) for every match
    const REPEATS: bool = false;
    /// If `offset` is less than 16, the first 16 bytes become the first `offset` of them again and again. Only used if `LARGE`.
    #[inline(always)]
    fn repeat(self, _: &Rows, bytes: [u8; 32], _offset: usize) -> [u8; 32] {
        bytes
    }
    /// Copies a match, as far as there is room. Up to [`MATCH_ROOM`] bytes can change.
    #[inline(always)]
    fn copy(self, _: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) {
        copy_plain(out, to, offset, len);
    }
    /// The lowest `n & 63` bits of v
    #[inline(always)]
    fn low_bits(self, v: u64, n: u32) -> u64 {
        v & ((1 << (n & 63)) - 1)
    }
    /// The extra bits of an entry (see [`extra`])
    #[inline(always)]
    fn extra(self, b: u64, e: u32) -> usize {
        // (`& 15` would be right for all entries, but it takes one more instruction.)
        (self.low_bits(b, e) >> (e >> 9 & 63)) as usize
    }
}
/// Plain code
#[cfg(not(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")))]
impl Cpu for () {
    const LARGE: bool = false;
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl Cpu for Avx2 {
    const LARGE: bool = true;
    #[inline(always)]
    fn repeat(self, rows: &Rows, bytes: [u8; 32], offset: usize) -> [u8; 32] {
        copy::repeat_first(self, rows, bytes, offset)
    }
    #[inline(always)]
    fn copy(self, rows: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) {
        copy::near_match_lanes(self, rows, out, to, offset, len);
    }
    #[inline(always)]
    fn low_bits(self, v: u64, n: u32) -> u64 {
        low_bits_avx2(self, v, n)
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
    // The mask is the only one that doesn't make the compiler do this before it shifts by the same number.
    fn low_bits_avx2(v: u64, n: u32) -> u64 { core::arch::x86_64::_bzhi_u64(v, n & !0xc0) }
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
impl Cpu for Neon {
    const LARGE: bool = true;
    const REPEATS: bool = !ARM_SERVER;
    #[inline(always)]
    fn repeat(self, rows: &Rows, bytes: [u8; 32], offset: usize) -> [u8; 32] {
        copy::repeat_first(self, rows, bytes, offset)
    }
    #[inline(always)]
    fn copy(self, rows: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) {
        copy::near_match_lanes(self, rows, out, to, offset, len);
    }
}

/// Which of the next literals in a static block don't have 8 bits: the lowest bit of their byte is set. `buf` has at least 57 bits.
#[inline(always)]
fn not_eight(buf: u64) -> u64 {
    // The codes of 8 bits are 0x30 to 0xbf. So the first two bits aren't both 1, and if they are both 0, the next two are both 1.
    let (second, third, fourth) = (buf >> 1, buf >> 2, buf >> 3);
    (buf & second | !(buf | second | third & fourth)) & 0x0101_0101_0101_0101
}

#[inline(always)]
fn fast_loop<C: Cpu>(cpu: C, t: &View, s: &mut Input, out: &mut Output) -> (u64, usize) {
    let (all, litlen, offsets) = (s.data, t.litlen, &t.small.offset);
    let rows = &t.small.codes.constants.rows;
    // In a static block, which of the next literals have to have 8 bits so that they come at once. In others, this is 0.
    let mut eights = t.small.codes.is_static as u64;
    let Output { data: out, at, max } = out;
    let (mut at, mut next) = (*at, (s.pos >> 3) as usize);
    let nothing = (s.pos, at);
    let Some(data) = all.get(..s.near) else { return nothing };
    let (Some(last), Some(limit)) = (data.len().checked_sub(8), out.len().checked_sub(ROUND)) else {
        return nothing;
    };
    // The compiler knows what these mean: no index that has been masked can be too large, and neither can one up to `limit` for
    // `ROUND` bytes.
    let Some(mask) = litlen.len().checked_sub(1) else { return nothing };
    let look_up = |b: u64| litlen[b as usize & mask];
    let limit = limit.min(*max);
    let Some(first) = all.get(next..).and_then(|d| d.first_chunk()) else { return nothing };
    // The low 6 bits of `left` say how many bits of `buf` are valid at least. `next` is the byte that the bits behind those
    // come from.
    let mut buf = u64::from_le_bytes(*first) >> (s.pos & 7);
    let mut left = 56 - (s.pos & 7) as u32;
    next += 7;

    /// Fills `buf`. Then all 64 bits are valid, although `left` only counts whole bytes.
    macro_rules! refill {
        ($all:lifetime) => {
            let more = if likely(next <= last) {
                load64(data, next)
            } else {
                match s.load_behind(at, next, left) {
                    Some(more) => more,
                    None => break $all false,
                }
            };
            buf |= more << (left & 63);
            next += (!left >> 3 & 7) as usize;
            left |= 56;
        };
    }

    // The usual symbols never leave the inner loop.
    let ended = 'all: loop {
        let mut e = look_up(buf);
        'rounds: loop {
            refill!('all);
            // In a static block, literals of 8 bits come several at once.
            if C::LARGE && unlikely(eights != 0) {
                let others = not_eight(buf);
                if others & eights == 0 {
                    if at > limit {
                        break 'all false;
                    }
                    let window: &mut [u8; ROUND] = out[at..].first_chunk_mut().unwrap();
                    let codes = buf.reverse_bits().swap_bytes();
                    put(window, 0, codes.wrapping_sub(0x3030_3030_3030_3030).to_le_bytes());
                    if likely(others << 8 == 0) {
                        // If the CPU has guessed this, the next ones don't have to wait. `buf` doesn't have enough bits for an index any
                        // more, so `e` becomes an entry with no literals and no bits. The one behind it is looked up if it is needed.
                        (buf, left, at, e) = (buf >> 56, left.wrapping_sub(56), at + 7, LITERALS);
                        continue 'rounds;
                    }
                    let bits = others.trailing_zeros();
                    buf >>= bits & 63;
                    left = left.wrapping_sub(bits);
                    at += bits as usize / 8;
                    e = look_up(buf);
                    if e & LITERALS != 0 {
                        // This one has 9 bits, so there are probably more. Fewer than four between them aren't worth a wrong guess of
                        // the CPU.
                        eights = 0x0101_0101;
                    }
                    continue 'rounds;
                }
            }

            // Two entries without a match use up to 24 bits. One and a match use up to 12 + 12 + 5 + 8 + 13, and the next index needs 12
            // more.
            if e & LITERALS != 0 {
                if at > limit {
                    break 'all false;
                }
                let window: &mut [u8; ROUND] = out[at..].first_chunk_mut().unwrap();
                buf >>= e & 63;
                let next = look_up(buf);
                put(window, 0, ((e >> 16) as u16).to_le_bytes());
                let n = (e >> 6 & 3) as usize;
                at += n;
                left = left.wrapping_sub(e);
                e = next;
                if e & LITERALS != 0 {
                    buf >>= e & 63;
                    let next = look_up(buf);
                    put(window, n, ((e >> 16) as u16).to_le_bytes());
                    at += (e >> 6 & 3) as usize;
                    left = left.wrapping_sub(e);
                    e = next;
                    continue 'rounds;
                }
            }
            if at > limit {
                break 'all false;
            }
            // What the next round has to wait for comes first.
            let c = buf >> (e & 63);
            let o = offsets[c as u8 as usize];
            let d = c >> (o & 63);
            let after = look_up(d);
            let window: &mut [u8; ROUND] = out[at..].first_chunk_mut().unwrap();
            put(window, 0, ((e >> 16) as u16).to_le_bytes());
            let n = (e >> 6 & 3) as usize;
            let extra = || cpu.extra(buf, e);
            let mut len = (e >> 24) as usize + if EXTRA_IN_LOOP { extra() } else { 0 };
            let offset = (o >> 16) as usize + cpu.extra(c, o);
            let mut to = at + n;
            let from = to.wrapping_sub(offset); // too large if the offset is
            let right = if C::REPEATS { offset.max(16) } else { offset };
            if likely(n != 3) && likely(len <= right && from <= limit) && (!C::REPEATS || likely(o & LONG == 0)) {
                let mut part: [u8; 32] = *out[from..].first_chunk().unwrap();
                if C::REPEATS {
                    part = cpu.repeat(rows, part, offset);
                }
                let window: &mut [u8; ROUND] = out[at..].first_chunk_mut().unwrap();
                put(window, n, part);
            } else {
                cold_path();
                if n == 3 {
                    if e & (LONG | NO_OFFSET) != 0 {
                        break;
                    }
                    (to, len) = (at, (e >> 24) as usize + MIN_MATCH + extra());
                }
                if offset.wrapping_sub(1) >= to {
                    break; // It isn't in the table, or is invalid.
                }
                if !C::LARGE {
                    cpu.copy(rows, out, to, offset, len);
                } else if !C::REPEATS && len <= 16 {
                    let part = cpu.repeat(rows, *chunk(out, to - offset), offset);
                    *chunk_mut(out, to) = part;
                } else {
                    // In data that repeats, the same match often follows again and again, unless there is a literal in front.
                    let (bits, one, mut rest) = (e.wrapping_add(o) & 63, len, d); // 2 to 40 bits
                    left = left.wrapping_sub(bits);
                    while (buf ^ rest) << (bits.wrapping_neg() & 63) == 0
                        && n != 1
                        && left & 63 >= bits + LITLEN_BITS as u32 // Behind them, there have to be enough for `e`.
                        && to + len + one <= limit
                    {
                        left = left.wrapping_sub(bits);
                        rest >>= bits;
                        len += one;
                    }
                    cpu.copy(rows, out, to, offset, len);
                    (at, buf) = (to + len, rest);
                    continue 'all;
                }
            }
            left = left.wrapping_sub(e).wrapping_sub(o);
            (at, buf, e) = (to + len, d, after);
        }
        // The end of the block, or `e` or the offset behind it isn't in the tables.
        // Behind the end of the room, nothing counts as done, not even the end of the block. The next round stops in front of it.
        if e & UNKNOWN == END_OF_BLOCK && at <= limit {
            left = left.wrapping_sub(e);
            break true;
        }
        if left & 63 < 56 {
            continue; // More bits have to be valid, as many as at the start of a round.
        }
        // A literal, a match and an index can take 7 + 48 + 12 bits, more than there are. If there may not be enough for the index, the
        // symbol is left to `careful`.
        let most = (left & 63) as u64 - LITLEN_BITS as u64;
        let Ok((bits, bytes @ 1..)) = step(t, buf, most, out, at, out.len()) else { break false };
        (buf, left, at) = (buf >> (bits & 63), left.wrapping_sub(bits), at + bytes as usize);
    };
    (position(next, left) | (ended as u64) << 63, at)
}

#[cfg(test)]
mod tests {
    use crate::common::EOB;
    use crate::cpu::limit_cpu_features;
    use crate::{Decompressor, Format, StreamDecompressor};
    use alloc::vec::Vec;

    /// Pseudo-random numbers below `n`
    struct Random(u64);
    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
            ((self.0 >> 32) * n as u64 >> 32) as usize
        }
    }

    /// The input, bit by bit
    struct Bits(Vec<bool>);
    impl Bits {
        fn put(&mut self, v: usize, n: usize) {
            self.0.extend((0..n).map(|i| v >> i & 1 != 0));
        }
        /// Writes the symbol of a code with these lengths.
        fn symbol(&mut self, lens: &[u8], symbol: usize) {
            let n = lens[symbol];
            let shorter: usize = lens.iter().filter(|&&l| l != 0 && l < n).map(|&l| 1 << (n - l)).sum();
            let code = shorter + lens[..symbol].iter().filter(|&&l| l == n).count();
            self.0.extend((0..n).rev().map(|i| code >> i & 1 != 0));
        }
        fn bytes(&self) -> Vec<u8> {
            self.0.chunks(8).map(|b| b.iter().rev().fold(0, |v, &b| v << 1 | b as u8)).collect()
        }
    }

    /// The loop stops wherever there is no more room, and then goes on. That can be next to the end of a block.
    #[test]
    fn end_near_limits() {
        let lens: Vec<u8> =
            [(8, 144), (9, 112), (7, 24), (8, 8)].iter().flat_map(|&(n, num)| [n].repeat(num)).collect();
        let mut rng = Random(1);
        // The limits: a part of a block, and what the smaller window has room for
        let (sizes, rest) = if cfg!(miri) { (4096..4097, 100) } else { (3740..4120, 5000) };
        for size in sizes {
            let (mut s, mut out) = (Bits(Vec::new()), Vec::new());
            for is_last in [false, true] {
                s.put(is_last as usize | 1 << 1, 3);
                for _ in 0..if is_last { rest } else { size } {
                    let literal = rng.below(256);
                    s.symbol(&lens, literal);
                    out.push(literal as u8);
                }
                s.symbol(&lens, EOB);
            }
            let stream = s.bytes();
            for features in [0, !0].into_iter().skip(cfg!(miri) as usize) {
                limit_cpu_features(features);
                let mut found = alloc::vec![0; out.len()];
                assert!(Decompressor::new().decompress(Format::Raw, &stream, &mut found).is_ok(), "{size}");
                assert!(found == out, "{size}");
                let (mut d, mut rest, mut at) = (StreamDecompressor::new(Format::Raw), &stream[..], 0);
                while let Some(chunk) = d.next_chunk(&mut rest).unwrap() {
                    assert!(out[at..].starts_with(chunk), "{size}: behind {at}");
                    at += chunk.len();
                }
                assert_eq!((d.result(), at), (Ok(()), out.len()), "{size}");
            }
            limit_cpu_features(!0);
        }
    }

    /// Any order of codes with up to 15 bits. A literal, a match and the literal behind it can take more bits than the loop has at once.
    #[test]
    fn long_codes() {
        /// Symbols, their first lengths and offsets, and the extra bits
        const LENGTHS: [[usize; 3]; 6] =
            [[257, 3, 0], [264, 10, 0], [285, 258, 0], [276, 59, 3], [283, 195, 5], [284, 227, 5]];
        const OFFSETS: [[usize; 3]; 16] = [
            [0, 1, 0],
            [1, 2, 0],
            [2, 3, 0],
            [3, 4, 0],
            [5, 7, 1],
            [7, 13, 2],
            [9, 25, 3],
            [11, 49, 4],
            [13, 97, 5],
            [15, 193, 6],
            [17, 385, 7],
            [20, 1025, 9],
            [23, 3073, 10],
            [26, 8193, 12],
            [28, 16385, 13],
            [29, 24577, 13],
        ];
        const LITERALS: [usize; 9] = [0, 1, 97, 98, 99, 100, 101, 102, 255];
        let mut rng = Random(1);
        let mut d = Decompressor::new();
        // In Miri, only the first 13 offsets get used, which takes less room.
        let (rounds, room, used_offsets) = if cfg!(miri) { (2, 4096, 13) } else { (300, 32768, OFFSETS.len()) };
        for round in 0..rounds {
            let mut lens = [[0u8; 286], [0; 286]];
            let used = [&LITERALS[..], &[EOB], &LENGTHS.map(|l| l[0])].concat();
            for (lens, mut symbols) in lens.iter_mut().zip([used, OFFSETS.map(|o| o[0]).to_vec()]) {
                for n in (1..=16).rev() {
                    // The longest codes are mostly for the symbols with the most extra bits.
                    let i = if n > 14 && rng.below(4) != 0 { symbols.len() - 1 } else { rng.below(symbols.len()) };
                    lens[symbols.remove(i)] = n.min(15) as u8;
                }
            }
            let [litlen, offset] = &lens;
            // A stored block makes room for the offsets.
            let mut out: Vec<u8> = (0..room + rng.below(100)).map(|i| (i * i >> 7) as u8).collect();
            let mut s = Bits(Vec::new());
            s.put(0, 8);
            s.put(out.len() | (!out.len() & 0xffff) << 16, 32);
            out.iter().for_each(|&b| s.put(b as usize, 8));
            s.put(1 | 2 << 1 | 29 << 3 | 29 << 8 | 15 << 13, 17);
            s.put(0, 9); // no symbols for repeated lengths, but the others have 4 bits
            (0..16).for_each(|_| s.put(4, 3));
            for &n in litlen.iter().chain(&offset[..30]) {
                s.symbol(&[4; 16], n as usize);
            }
            for _ in 0..if cfg!(miri) { 300 } else { 1000 } {
                if rng.below(2) == 0 {
                    let literal = LITERALS[rng.below(LITERALS.len())];
                    s.symbol(litlen, literal);
                    out.push(literal as u8);
                    continue;
                }
                let [symbol, first, more] = LENGTHS[rng.below(LENGTHS.len())];
                let [offset_symbol, near, further] = OFFSETS[rng.below(used_offsets)];
                let (a, b) = (rng.below(1 << more), rng.below(1 << further));
                s.symbol(litlen, symbol);
                s.put(a, more);
                s.symbol(offset, offset_symbol);
                s.put(b, further);
                (0..first + a).for_each(|_| out.push(out[out.len() - near - b]));
            }
            s.symbol(litlen, EOB);
            // What is behind the end counts for the choice of the table.
            let mut stream = s.bytes();
            stream.resize(stream.len() + (round % 2 << 15), 0);
            for features in [0, !0].into_iter().skip(cfg!(miri) as usize) {
                limit_cpu_features(features);
                let mut found = alloc::vec![1; out.len()];
                let result = d.decompress(Format::Raw, &stream, &mut found);
                limit_cpu_features(!0);
                assert!(result.is_ok(), "round {round}");
                assert!(found == out, "round {round}: at {:?}", (0..out.len()).find(|&i| found[i] != out[i]));
            }
        }
    }

    /// The loop takes several matches at once if one follows itself again and again. Nothing else must be taken for one of them, and
    /// what comes behind them has to be found.
    #[test]
    fn repeated_matches() {
        /// Symbols, their first lengths and offsets, and the extra bits
        const LENGTHS: [[usize; 3]; 5] = [[258, 4, 0], [270, 23, 2], [280, 115, 4], [284, 227, 5], [285, 258, 0]];
        const OFFSETS: [[usize; 3]; 9] = [
            [0, 1, 0],
            [2, 3, 0],
            [5, 7, 1],
            [9, 25, 3],
            [13, 97, 5],
            [20, 1025, 9],
            [27, 12289, 12],
            [28, 16385, 13],
            [29, 24577, 13],
        ];
        let mut rng = Random(1);
        let mut d = Decompressor::new();
        for round in 0..if cfg!(miri) { 3 } else { 300 } {
            // The lengths of the codes are 1, 2, 3 and so on, for the symbols in any order.
            let mut lens = [[0u8; 286], [0; 286]];
            let used = [&LENGTHS.map(|l| l[0])[..], &[97, 98, 0, EOB]].concat();
            for (lens, mut symbols) in lens.iter_mut().zip([used, OFFSETS.map(|o| o[0]).to_vec()]) {
                let most = symbols.len() - 1;
                for n in 1..=most + 1 {
                    lens[symbols.swap_remove(rng.below(symbols.len()))] = n.min(most) as u8;
                }
            }
            let [litlen, offset] = &lens;
            let mut s = Bits(Vec::new());
            s.put(1 | 2 << 1 | 29 << 3 | 29 << 8 | 15 << 13, 17);
            s.put(0, 9); // no symbols for repeated lengths, but the others have 4 bits
            (0..16).for_each(|_| s.put(4, 3));
            for &n in litlen.iter().chain(&offset[..30]) {
                s.symbol(&[4; 16], n as usize);
            }
            let (mut out, size) = (Vec::new(), rng.below(60_000));
            while out.len() < size {
                let [symbol, first, more] = LENGTHS[rng.below(LENGTHS.len())];
                let [offset_symbol, near, further] = OFFSETS[rng.below(OFFSETS.len())];
                let (a, b) = (rng.below(1 << more), rng.below(1 << further));
                if near + b > out.len() || rng.below(3) == 0 {
                    let literal = [97, 98, 0][rng.below(3)];
                    s.symbol(litlen, literal);
                    out.push(literal as u8);
                    continue;
                }
                for _ in 0..=rng.below(60) {
                    s.symbol(litlen, symbol);
                    s.put(a, more);
                    s.symbol(offset, offset_symbol);
                    s.put(b, further);
                    (0..first + a).for_each(|_| out.push(out[out.len() - near - b]));
                }
            }
            s.symbol(litlen, EOB);
            let stream = s.bytes();
            let mut found = alloc::vec![1; out.len()];
            assert!(d.decompress(Format::Raw, &stream, &mut found).is_ok(), "round {round}");
            assert!(found == out, "round {round}: at {:?}", (0..out.len()).find(|&i| found[i] != out[i]));
        }
    }
}
