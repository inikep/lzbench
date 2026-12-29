//! The replay for NEON, with groups of 8 records, which stay in registers
//!
//! What a group does follows from a long chain of calculations. While a CPU waits for each step of it, it needs something else to do:
//! writing the output of the group before. Apple's cores look so far ahead that they find that by themselves ([`look_ahead`]). For others,
//! the writes are in between ([`interleave`]).
use super::groups::*;
use super::*;
use crate::cpu::hidden;
use crate::mem::*;
use core::arch::aarch64::*;

const G: usize = 8;
/// Multiplying by this adds up numbers that are in one register. (There is no carry: all sums are below 2^16.)
const EACH: u64 = 0x0001_0001_0001_0001;
/// The highest bit of the byte that each record has
const ONE_BIT: u64 = 0x8080_8080_8080_8080;
/// From how many on, `Large::matches` of more than 16 bytes, and of more than 32, are many
const OFTEN: [u32; 2] = [(1 << 16) / 24, (1 << 16) / 16];

/// What a group does, without knowing where it starts: 16 bits per record
#[derive(Clone, Copy)]
struct Group {
    /// How many bytes of output there are, and how many of them are literals
    size: uint16x8_t,
    literals: uint16x8_t,
    /// How far back the bytes to copy are. For records without a match, that is some place that can be read.
    offset: uint16x8_t,
    /// The match's offset, or 0 if there is none, or if it is too large
    reach: uint16x8_t,
    /// The literals: 32 bits per record
    text: [uint16x8_t; 2],
    /// One byte for each record, whose highest bit is set if it needs more than the usual copy, or if it is something else
    special: u64,
}

/// Where the output of the records goes, and where it comes from: 16 bits for each, in two registers. (With one number for each
/// register, the compiler does the sums for both at once, in a vector. Moving them there and back costs 5% of the time.)
#[derive(Clone, Copy)]
struct Places {
    start: u128,
    to: u128,
    from: u128,
}

impl Places {
    /// `start`, `to` and `from` for the first four records of a group, or for the others
    #[inline(always)]
    fn half(self, i: usize) -> [u64; 3] {
        // Without `map`, here and below: if a program is built for size, the compiler would make calls of that.
        let part = |v: u128| if i == 0 { v as u64 } else { (v >> 64) as u64 };
        [part(self.start), part(self.to), part(self.from)]
    }
}

/// Number k of eight (a shift of all 128 bits would take more instructions if k isn't a constant)
#[inline(always)]
fn pick(v: u128, k: usize) -> usize {
    (if k < 4 { v as u64 } else { (v >> 64) as u64 } >> (16 * (k % 4))) as u16 as usize
}

#[target_feature(enable = "neon")]
#[inline]
fn halves(v: uint16x8_t) -> [u64; 2] {
    let v = vreinterpretq_u64_u16(v);
    [vgetq_lane_u64::<0>(v), vgetq_lane_u64::<1>(v)]
}
#[inline(always)]
fn whole(v: [u64; 2]) -> u128 {
    v[0] as u128 | (v[1] as u128) << 64
}
#[target_feature(enable = "neon")]
#[inline]
fn vector(v: u128) -> uint16x8_t {
    vreinterpretq_u16_u64(vcombine_u64(vcreate_u64(v as u64), vcreate_u64((v >> 64) as u64)))
}
#[target_feature(enable = "neon")]
#[inline]
fn set(v: u32) -> uint16x8_t {
    vdupq_n_u16(v as u16)
}
/// [`hidden`] for these
#[target_feature(enable = "neon")]
#[inline]
fn hide(v: uint16x8_t) -> uint16x8_t {
    vreinterpretq_u16_u8(hidden(vreinterpretq_u8_u16(v)))
}
/// Which matches are longer than what is copied, or repeat what they have written themselves: one byte for each. The same goes for
/// records that are neither literals nor a match: they have a size, but nothing else.
#[target_feature(enable = "neon")]
#[inline]
fn too_long(size: uint16x8_t, literals: uint16x8_t, reach: uint16x8_t, copied: uint16x8_t) -> u64 {
    bytes(vcgtq_u16(size, vaddq_u16(literals, vminq_u16(reach, copied))))
}
/// How far copies in steps of 32 bytes can be right
#[target_feature(enable = "neon")]
#[inline]
fn in_steps(reach: uint16x8_t) -> uint16x8_t {
    vqaddq_u16(reach, vbicq_u16(reach, set(31)))
}
#[target_feature(enable = "neon")]
#[inline]
fn bytes(v: uint16x8_t) -> u64 {
    vget_lane_u64::<0>(vreinterpret_u64_u8(vmovn_u16(v)))
}

/// `copied` is how many bytes every record gets at first. `between` is called with 0 to 7, at places all over the calculation. Each kind
/// of `between` needs a FORM of its own: if the code were the same up to there, the compiler would calculate everything first, only once
/// for all of them, and then write.
#[target_feature(enable = "neon")]
#[inline]
fn prepare<const FORM: usize>([e, c, x]: [&[u32; G]; 3], copied: uint16x8_t, mut between: impl FnMut(usize)) -> Group {
    let load = |v: &[u32; 8]| {
        let v = v.as_chunks::<4>().0;
        (load128_32(&v[0]), load128_32(&v[1]))
    };
    let low = |a, b| vuzp1q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
    let high = |a, b| vuzp2q_u16(vreinterpretq_u16_u32(a), vreinterpretq_u16_u32(b));
    let ((mut e0, mut e1), (c0, c1), (x0, x1)) = (load(e), load(c), load(x));
    let other = |v| vreinterpretq_u32_u16(hide(vreinterpretq_u16_u32(v)));
    if FORM & 1 != 0 {
        e0 = other(e0);
    }
    if FORM & 2 != 0 {
        e1 = other(e1);
    }
    let (el, eh, xh) = (low(e0, e1), high(e0, e1), high(x0, x1));
    between(0);

    // The offsets (see `offset_x`)
    let extra = |c, x| {
        let c = vshlq_u32(c, vreinterpretq_s32_u32(vsubq_u32(vdupq_n_u32(32), x)));
        vshlq_u32(c, vreinterpretq_s32_u32(vshrq_n_u32::<8>(x)))
    };
    let extra = [extra(c0, x0), extra(c1, x1)];
    between(1);
    let offset = vaddq_u16(low(extra[0], extra[1]), xh);
    between(2);

    // The number of literals and the length. For a long match, they are 3 and the length - 3. Without a match, there may be another
    // literal: `x` has the bit for that in the same place as the entry has NO_OFFSET.
    let none = vtstq_u16(el, set(NO_OFFSET));
    let num_first = vshlq_n_u16::<8>(el); // in the two highest bits
    let num = vshrq_n_u16::<14>(num_first);
    let is_long = vceqq_u16(num, set(3));
    between(3);
    let num = vsraq_n_u16::<8>(num, vandq_u16(vandq_u16(el, xh), set(NO_OFFSET)));
    let size = vsraq_n_u16::<8>(num, vbicq_u16(eh, none));
    let literals = vbicq_u16(num, is_long);
    between(4);
    // That one goes behind the one or two of the entry. (What is behind the last one doesn't matter.)
    let two = vbslq_u16(vcltzq_s16(vreinterpretq_s16_u16(num_first)), eh, vsliq_n_u16::<8>(eh, xh));
    let reach = vbicq_u16(offset, none);
    between(5);
    // One byte for each record: its highest bit is that of `too_long`, and bit 5 says whether the entry is `OPEN`. (Hidden, or else the
    // compiler makes four instructions and a constant of these two.)
    let special = vcgtq_u16(size, vaddq_u16(literals, vminq_u16(reach, copied)));
    between(6);
    let special = vshrn_n_u16::<8>(hide(vsriq_n_u16::<1>(special, el)));
    let special = vget_lane_u64::<0>(vreinterpret_u64_u8(special));
    between(7);
    let text = [vzip1q_u16(two, xh), vzip2q_u16(two, xh)];
    Group { size, literals, offset, reach, text, special }
}

/// Finds offsets that may be too large in a group that starts at `begin`. (Without a match, the offset is one that may be too large
/// for this place, too.)
#[target_feature(enable = "neon")]
#[inline]
fn at_the_start(g: Group, begin: u64) -> Group {
    let begin = set(begin as u32);
    let bad = vcgtq_u16(g.reach, begin);
    Group { offset: vminq_u16(g.offset, begin), reach: vbicq_u16(g.reach, bad), special: g.special | bytes(bad), ..g }
}

/// Where the output of a group goes that starts at `begin`, and where it ends, if that isn't behind `limit`. Also finds offsets that are
/// too large.
#[target_feature(enable = "neon")]
#[inline]
fn find_places(g: &mut Group, begin: u64, limit: usize) -> Option<(Places, u64)> {
    // (Hidden, or else the compiler replaces the shifts below by multiplications with one more constant.)
    let [low, high] = halves(g.size);
    let sums = [hidden(low.wrapping_mul(EACH)), hidden(high.wrapping_mul(EACH))];
    let middle = begin + (sums[0] >> 48);
    let end = middle + (sums[1] >> 48);
    if end > limit as u64 {
        return None;
    }
    let start = whole([
        (sums[0] << 16).wrapping_add(begin.wrapping_mul(EACH)),
        (sums[1] << 16).wrapping_add(middle.wrapping_mul(EACH)),
    ]);
    let to = start.wrapping_add(whole(halves(g.literals)));
    if begin < WINDOW_SIZE as u64 {
        *g = at_the_start(*g, begin);
    }
    Some((Places { start, to, from: to.wrapping_sub(whole(halves(g.offset))) }, end))
}

/// Writes the output of record k of the four in one half of a group, and copies SIZE bytes for it. All arguments are in registers.
#[target_feature(enable = "neon")]
#[inline]
fn write_one<const SIZE: usize>(w: &mut Window, text: uint16x8_t, places: [u64; 3], k: usize) -> Option<()> {
    let text = vreinterpretq_u32_u16(text);
    let literals = match k {
        0 => vgetq_lane_u32::<0>(text),
        1 => vgetq_lane_u32::<1>(text),
        2 => vgetq_lane_u32::<2>(text),
        _ => vgetq_lane_u32::<3>(text),
    };
    let part = |v: u64| (v >> (16 * k)) as u16 as usize;
    let (start, to, from) = (part(places[0]), part(places[1]), part(places[2]));
    *room(w, start)? = literals.to_le_bytes();
    if SIZE == 16 {
        let bytes = read::<16>(w, from)?;
        *room(w, to)? = bytes;
    } else {
        let bytes = read::<32>(w, from)?;
        *room(w, to)? = bytes;
    }
    if SIZE == 64 {
        let bytes = read::<32>(w, from + 32)?;
        *room(w, to + 32)? = bytes;
    }
    Some(())
}

/// The same for a whole group. Returns how many records are done.
#[target_feature(enable = "neon")]
#[inline]
fn write<const SIZE: usize>(w: &mut Window, [mut text, text2]: [uint16x8_t; 2], p: Places) -> Option<usize> {
    let (mut places, places2): ([u64; 3], [u64; 3]) = (p.half(0), p.half(1));
    let mut half = |text, places| {
        write_one::<SIZE>(w, text, places, 0)?;
        write_one::<SIZE>(w, text, places, 1)?;
        write_one::<SIZE>(w, text, places, 2)?;
        write_one::<SIZE>(w, text, places, 3)
    };
    if SIZE < 64 {
        half(text, places)?;
        half(text2, places2)?;
        return Some(G);
    }
    // With so many copies, a loop is as fast, and shorter. An XOR with what differs turns one half into the other one: if the compiler saw
    // which one comes when, it would write down both rounds.
    let (a, b): ([u64; 3], _) = (core::array::from_fn(|i| places[i] ^ places2[i]), veorq_u16(text, text2));
    for _ in 0..hidden(2u32) {
        half(text, places)?;
        (places, text) = (core::array::from_fn(|i| places[i] ^ a[i]), veorq_u16(text, b));
    }
    Some(G)
}

/// How many bytes each record of a group has to copy if 16 aren't enough: 32 if no match is longer than `short`, or else 64, and then this
/// copies what is behind them. Returns 0 if [`special`] has to write the output.
#[target_feature(enable = "neon")]
#[inline]
fn larger(w: &mut Window, g: Group, p: Places, begin: u64, short: uint16x8_t) -> usize {
    if too_long(g.size, g.literals, g.reach, short) == 0 {
        return 32;
    }
    // (Hidden, so that this number isn't in a register all the time.)
    let long = too_long(g.size, g.literals, in_steps(g.reach), hide(set(64)));
    if long == 0 || ends(w, g, p, begin, long).is_some() { 64 } else { 0 }
}

/// Copies what is behind the first 64 bytes of the matches in `long` (one byte for each record). Then the usual copies can follow:
/// those of the records in front of a long match don't reach that far, and those behind it overwrite what this writes too much.
/// Returns `None` if that isn't possible, because a match needs what the group writes itself, or a record is something else. The group
/// starts at `begin`.
#[target_feature(enable = "neon")]
#[inline]
fn ends(w: &mut Window, g: Group, p: Places, begin: u64, mut long: u64) -> Option<()> {
    let len = vsubq_u16(g.size, g.literals);
    let end = vaddq_u16(vector(p.from), len);
    if long & bytes(vorrq_u16(vcgtq_u16(end, set(begin as u32)), vceqzq_u16(g.reach))) != 0 {
        return None;
    }
    long &= ONE_BIT;
    while long != 0 {
        let k = long.trailing_zeros() as usize / 8;
        copy_rest(w, pick(p.to, k), pick(p.from, k));
        long &= long - 1;
    }
    Some(())
}

/// Writes the output of a group for which that isn't possible. Returns how many records are done.
#[target_feature(enable = "neon")]
#[cold]
#[inline]
fn special(rows: &Rows, w: &mut Window, g: &Group, p: &Places) -> usize {
    let len = vsubq_u16(g.size, g.literals);
    // The first matches of the output can come from their own group, so what counts is where each one is.
    let reach = vbicq_u16(g.reach, vcgtq_u16(g.reach, vector(p.to)));
    let other = bytes(vandq_u16(vceqzq_u16(reach), vtstq_u16(len, len)));
    let mut l = List::<G>::NEW;
    for (to, v) in l.text.as_chunks_mut::<4>().0.iter_mut().zip(g.text) {
        store128_32(to, vreinterpretq_u32_u16(v));
    }
    // (`p.from` isn't right for those: see `at_the_start`.)
    let from = vsubq_u16(vector(p.to), g.offset);
    let all = [vector(p.start), vector(p.to), from, len, reach];
    for (to, v) in [&mut l.start, &mut l.to, &mut l.from, &mut l.len, &mut l.offset].into_iter().zip(all) {
        store128_16(to, v);
    }
    one_by_one(rows, w, &l, |k| k, other.trailing_zeros() as usize / 8, false).unwrap_or(0)
}

/// See [`drive`]. The records of a group get copies of 16 bytes if no match among them is longer than `short[0]`, or of 32 if none is
/// longer than `short[1]`, or else of 64. The next group is looked at before this one's output is written. So it will be known in time how
/// much that one has to copy, and the CPU loses little time if it has guessed wrong.
#[target_feature(enable = "neon")]
fn look_ahead(
    t: &Large,
    rows: &Rows,
    short: [u32; 2],
    w: &mut Window,
    limit: usize,
    records: &mut Records,
    at: &mut usize,
) -> bool {
    let short = short.map(|n| set(n));
    let mut begin = *at as u64;
    // A group that does nothing in front of the first one. (If its records copied what they have just written, it would take long.)
    let nothing = set(0);
    let offset = set(DUMMY_OFFSET as u32);
    let mut group = Group { size: nothing, literals: nothing, offset, reach: nothing, text: [nothing; 2], special: 0 };
    let mut i = records.from;
    loop {
        let mut next = group;
        let is_last = i >= records.to;
        if !is_last {
            // Whether it has to be completed is found out together with the rest: a look of its own at the entries takes longer.
            let [e, c, x] = records.group(i);
            loop {
                next = prepare::<0>([e, c, x], short[0], |_| ());
                if next.special & (ONE_BIT >> 2) == 0 {
                    break;
                }
                complete(t, [e, c, x]);
            }
        }
        let mut g = group;
        let Some((places, end)) = find_places(&mut g, begin, limit) else { break };
        let size = if g.special & ONE_BIT == 0 { 16 } else { larger(w, g, places, begin, short[1]) };
        let done = match size {
            16 => write::<16>(w, g.text, places),
            32 => write::<32>(w, g.text, places),
            64 => write::<64>(w, g.text, places),
            _ => Some(special(rows, w, &{ group }, &{ places })),
        };
        let done = done.unwrap_or(0);
        // (The group begins G records in front of the next one.)
        records.from = i + done - G;
        if done != G {
            *at = pick(places.start, done);
            return false;
        }
        begin = end;
        if is_last {
            break;
        }
        group = next;
        i += G;
    }
    *at = begin as usize;
    true
}

/// The same, but the output of a group is written while the next one is looked at: an instruction here and there. Only copies of 64 bytes
/// come right behind that.
#[target_feature(enable = "neon")]
fn interleave(
    t: &Large,
    rows: &Rows,
    short: [u32; 2],
    w: &mut Window,
    limit: usize,
    records: &mut Records,
    at: &mut usize,
) -> bool {
    let short = short.map(|n| set(n));
    let (mut i, mut begin) = (records.from, *at as u64);
    // What is left to do for the group before: `size` is how many bytes each record copies, or 0 if all of its output is there.
    let nothing = ([set(0); 2], Places { start: 0, to: 0, from: 0 }, 0);
    let (mut text, mut places, mut size) = nothing;
    loop {
        // Behind the last group, its records are looked at once more, only so that its output gets written. (That can't fail: the window
        // goes on behind the last position that 16 bits can have.)
        let is_over = i >= records.to;
        let [e, c, x] = records.group(if is_over { i - G } else { i });
        // (These are hidden, or else the compiler takes them apart before, with more instructions, and has more copies of this code.)
        let late = |v: u128| whole([hidden(v as u64), hidden((v >> 64) as u64)]);
        let p = Places { start: late(places.start), to: late(places.to), from: late(places.from) };
        let text16 = [hide(text[0]), hide(text[1])];
        let mut group = match hidden(size as u32) {
            16 => prepare::<1>([e, c, x], short[0], |k| {
                let _ = write_one::<16>(w, text16[k / 4], p.half(k / 4), k % 4);
            }),
            32 => prepare::<2>([e, c, x], short[0], |k| {
                let _ = write_one::<32>(w, text16[k / 4], p.half(k / 4), k % 4);
            }),
            _ => {
                let group = prepare::<3>([e, c, x], short[0], |_| ());
                if size != 0 {
                    let _ = write::<64>(w, text16, p);
                }
                group
            }
        };
        if is_over {
            break;
        }
        // Whether it has to be completed is found out together with the rest: a look of its own at the entries takes longer.
        if group.special & (ONE_BIT >> 2) != 0 {
            complete(t, [e, c, x]);
            (text, places, size) = nothing;
            continue;
        }
        let as_read = group;
        let Some((next, end)) = find_places(&mut group, begin, limit) else { break };
        (text, places, size) = (group.text, next, 16);
        if group.special & ONE_BIT != 0 {
            size = larger(w, group, places, begin, short[1]);
            if size == 0 {
                let done = special(rows, w, &{ as_read }, &{ places });
                if done != G {
                    records.from = i + done;
                    *at = pick(places.start, done);
                    return false;
                }
                (text, places, size) = nothing;
            }
        }
        i += G;
        begin = end;
    }
    records.from = i;
    *at = begin as usize;
    true
}

simd_fn! { Neon = "neon"; pub(super) fn replay(t: &Large, rows: &Rows, records: Records, out: &mut Output) -> usize {
    // If there are many longer matches, the CPU can't guess which groups have some. Then all of them get the longer copies.
    let [_, more, most] = t.matches;
    let short = [if more + most > OFTEN[0] { 0 } else { 16 }, if most > OFTEN[1] { 0 } else { 32 }];
    drive(records, out, |w, limit, records, at| {
        if cfg!(target_vendor = "apple") {
            look_ahead(t, rows, short, w, limit, records, at)
        } else {
            interleave(t, rows, short, w, limit, records, at)
        }
    })
} }
