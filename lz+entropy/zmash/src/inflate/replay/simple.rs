//! The simplest replay, which the others are compared to
use super::plain::x_of;
use super::*;

/// Writes the output of the records. Returns how many of them are done.
pub(super) fn replay(t: &Large, mut records: Records, out: &mut Output) -> usize {
    let parts = records.parts();
    let one = |i: &usize| {
        let record = core::array::from_fn(|part| parts.get(part).map_or(0, |part| part[*i]));
        one(t, record, &mut out.data[..out.max], &mut out.at).is_some()
    };
    (0..parts[0].len()).take_while(one).count()
}

/// What a record stands for: its literals, how many these are, and the match's length (or 0) and offset. `None` if it is the end of a
/// block, or invalid
pub(super) fn fields(t: &Large, record: [u32; 3]) -> Option<([u8; 4], usize, usize, usize)> {
    let mut record = record.map(|part| [part]);
    let mut parts = record.iter_mut();
    complete(t, core::array::from_fn(|_| parts.next().unwrap()));
    let [[e], [rest], [x]] = record;
    let mut literals = (e >> 6 & 3) as usize;
    let mut len = if e & NO_OFFSET != 0 { 0 } else { (e >> 24) as usize };
    if literals == 3 {
        if e & NO_OFFSET != 0 {
            return None;
        }
        (literals, len) = (0, len + MIN_MATCH);
    }
    let mut text = (e >> 16).to_le_bytes();
    let mut offset = 1;
    let x = x_of(t, [e, rest, x]);
    if MORE_LITERALS && e & NO_OFFSET != 0 && x >> 24 & 1 != 0 {
        text[literals] = (x >> 16) as u8;
        literals += 1;
    }
    if len != 0 {
        offset = if e & LONG != 0 { (rest >> 16) as usize + 1 } else { record_offset(x, rest) };
    }
    Some((text, literals, len, offset))
}

/// Writes the output of a record, or returns `None` if that isn't possible.
fn one(t: &Large, record: [u32; 3], out: &mut [u8], at: &mut usize) -> Option<()> {
    let (text, literals, len, offset) = fields(t, record)?;
    if offset > *at + literals && len != 0 {
        return None;
    }
    let room = out.get_mut(..*at + literals + len)?;
    room[*at..*at + literals].copy_from_slice(&text[..literals]);
    for k in *at + literals..room.len() {
        room[k] = room[k - offset];
    }
    *at = room.len();
    Some(())
}

/// The offset that a record stands for, unless it has `LONG`
fn record_offset(x: u32, rest: u32) -> usize {
    let (total, extra) = (x & 0xff, x >> 8 & 0xff);
    let (total, extra) = if HAS_X { (total, extra - 224) } else { (32 - total, 32 - extra) };
    (x >> 16) as usize + (rest as u64 >> (total - extra) & ((1 << extra) - 1)) as usize
}
