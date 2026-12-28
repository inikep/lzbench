//! The loop of `single.rs` for CPUs whose registers have 32 bits. With 64 bits in the buffer, every shift would take several instructions.
use super::input::Input;
use super::single::{ENDED, Output, ROUND, copy_plain};
use super::tables::*;
use crate::common::*;
use core::hint::cold_path;

/// So many bits an offset can use if there is a [`Large`] table: then the next index is still there of the 32 in the buffer.
pub(super) const OFFSET_MAX: u32 = 32 - LITLEN_BITS as u32;
/// So many bytes are copied at once.
const UNIT: usize = if PLAIN_32 { 4 } else { 16 };

/// The same as `fast` in `single.rs`. Tables with [`LITLEN_BITS`] have a loop of their own, in which the compiler knows how many bits the
/// index has. If only a [`Large`] one can have so many, then the index contains all extra bits of a length, unless the entry is `SPECIAL`
/// anyway.
#[inline(never)]
pub(super) fn fast(t: &View, s: &mut Input, out: &mut Output) -> (u64, usize) {
    if let Some(litlen) = t.litlen.first_chunk::<{ 1 << LITLEN_BITS }>() {
        return fast_loop::<{ LITLEN_BITS > SMALL_BITS }>(|b| litlen[b as usize % (1 << LITLEN_BITS)], t, s, out);
    }
    let Some(mask) = t.litlen.len().checked_sub(1) else { return (s.pos, out.at) };
    fast_loop::<false>(|b| t.litlen[b as usize & mask], t, s, out)
}

/// Copies a match, as far as there is room. Each step can copy all that is there so far.
#[inline(never)]
fn copy_far(out: &mut [u8], to: usize, offset: usize, len: usize) {
    let (mut at, end) = (to, (to + len).min(out.len()));
    while at < end {
        no_unrolling();
        let n = (at - to + offset).min(end - at);
        if let Some((before, behind)) = out.split_at_mut_checked(at)
            && let (Some(from), Some(to)) = (before.get(to - offset..).and_then(|b| b.get(..n)), behind.get_mut(..n))
        {
            to.copy_from_slice(from);
        }
        at += n;
    }
}

/// This leaves what isn't in the tables to `careful`, and the last bytes of the input, too. Doing that in here would take registers from
/// the usual symbols.
#[inline(always)]
fn fast_loop<const LARGE: bool>(
    look_up: impl Fn(u32) -> u32,
    t: &View,
    s: &mut Input,
    out: &mut Output,
) -> (u64, usize) {
    let offsets = &t.small.offset;
    let Output { data: out, at, max } = out;
    let mut at = *at;
    let nothing = (s.pos, at);
    // The position counts from here on, so that it has 32 bits, too.
    let start = (s.pos >> 3) as usize;
    let mut pos = s.pos as u32 & 7;
    let end = s.near.min(start.saturating_add(1 << 28));
    let Some(data @ [_, behind @ ..]) = s.data.get(start..end) else { return nothing };
    // The last one of these bytes can be behind the end, so the loop doesn't read it.
    let (Some(first), Some(last), Some(limit)) =
        (data.first_chunk(), behind.len().checked_sub(5), out.len().checked_sub(ROUND))
    else {
        return nothing;
    };
    let limit = limit.min(*max);

    let mut buf = u32::from_le_bytes(*first) >> pos;
    let mut e = look_up(buf);
    while at <= limit {
        /// Makes all 32 bits of `buf` valid. The lowest ones already are, up to the end of their byte.
        macro_rules! refill {
            ($pos:expr) => {
                let next = ($pos >> 3) as usize;
                if unlikely(next > last) {
                    break;
                }
                buf |= load32(behind, next) << (8 - ($pos & 7));
            };
        }
        refill!(pos);
        let window: &mut [u8; ROUND] = out[at..].first_chunk_mut().unwrap();
        put(window, 0, ((e >> 16) as u16).to_le_bytes());
        let (n, used) = ((e >> 6 & 3) as usize, e & 31);
        if e & LITERALS != 0 {
            buf >>= used;
            pos += used;
            at += n;
            e = look_up(buf);
            continue;
        }
        let mut len = (e >> 24) as usize + if LARGE { 0 } else { extra_narrow(buf, e) as usize };
        buf >>= used; // up to 11 + 5 bits, which leaves enough for the index
        let o = offsets[buf as u8 as usize];
        refill!(pos + used);
        let offset = (o >> 16) as usize + extra_narrow(buf, o) as usize;
        let mut to = at + n;
        let from = to.wrapping_sub(offset); // too large if the offset is
        let right = if UNIT == 4 { offset >= 4 } else { offset >= len };
        if likely(n != 3) && likely(right && from <= limit) {
            macro_rules! copy {
                ($start:literal) => {
                    for i in ($start..$start + 16).step_by(UNIT) {
                        let part: [u8; UNIT] = *chunk(out[from..].first_chunk::<ROUND>().unwrap(), i);
                        put(out[at..].first_chunk_mut::<ROUND>().unwrap(), n + i, part);
                    }
                };
            }
            copy!(0);
            if len > 16 {
                copy!(16);
            }
        } else {
            cold_path();
            if n == 3 {
                if e & (LONG | NO_OFFSET) != 0 {
                    break;
                }
                (to, len) = (at, len + MIN_MATCH);
            }
            if offset.wrapping_sub(1) >= to {
                break; // It isn't in the table, or is invalid.
            }
            if PLAIN_32 {
                copy_far(out, to, offset, len); // `copy_plain` would call a function for every 32 bytes.
            } else {
                copy_plain(out, to, offset, len);
            }
        }
        buf >>= o & 31;
        pos += used + (o & 31);
        at = to + len;
        e = look_up(buf);
    }
    let pos = 8 * start as u64 + pos as u64;
    // Behind the end of the room, nothing counts as done, not even the end of the block. The next call stops in front of it.
    if at <= limit && e & UNKNOWN == END_OF_BLOCK {
        return (pos + (e & 31) as u64 | ENDED, at);
    }
    (pos, at)
}
