//! The replay in plain Rust, for CPUs without a faster version
use super::*;

/// How many bytes the loop copies for every record, needed or not
const COPY: usize = 32;

/// See [`replay`](super::replay)
pub(super) fn replay(t: &Large, mut records: Records, out: &mut Output) -> usize {
    let first = records.from;
    let base = out.at.saturating_sub(WINDOW_SIZE);
    let w = &mut out.data[base..out.max];
    // With fewer than 2^30 bytes, a position minus an offset that is too large can't be one of them, even in 32 bits.
    let size = w.len().min(1 << 30);
    let mut pos = out.at - base;
    loop {
        records.from += easy(t, &mut records, &mut w[..size], &mut pos);
        if records.from == records.to || !one(t, &mut records, w, &mut pos) {
            break;
        }
        records.from += 1;
    }
    out.at = base + pos;
    records.from - first
}

impl Records<'_> {
    /// The parts of all of them
    #[inline(always)]
    pub(super) fn parts(&mut self) -> [&mut [u32]; PARTS] {
        let mut parts = self.all[self.from..].chunks_mut(STRIDE);
        core::array::from_fn(|_| &mut parts.next().unwrap()[..self.to - self.from])
    }
}

/// Does records until there is one that needs something else. Returns how many.
///
/// All usual records do the same, without a branch that is hard to predict: they write four bytes for the literals, and copy 32
/// bytes for the match.
#[inline(never)]
fn easy(t: &Large, records: &mut Records, w: &mut [u8], at: &mut usize) -> usize {
    let mut pos = *at as u32;
    let n = records.to - records.from;
    let records = records.parts().map(|part| &part[..n]); // Now the compiler knows that all have this length.
    let mut i = 0;
    while i < n {
        let record = [records[0][i], records[1][i], records[PARTS - 1][i]];
        let [e, rest, x] = [record[0], record[1], x_of(t, record)];
        let offset = offset(x, rest);
        let is_match = (e >> 8 & 1).wrapping_sub(1); // all bits, or none
        let (mut num, mut len) = (e >> 6 & 3, e >> 24 & is_match);
        if num == 3 {
            if e & (NO_OFFSET | LONG) != 0 {
                break;
            }
            (num, len) = (0, len + MIN_MATCH as u32);
        }
        if len > offset {
            break;
        }
        // Behind the literals, there may be another one, or something that gets overwritten.
        let text = e >> 16 | (x >> 16 & 0xff) << (8 * num);
        num += x >> 24 & !is_match & 1;
        let (start, to) = (pos as usize, (pos + num) as usize);
        // where the match comes from; 0 without one
        let from = ((pos + num).wrapping_sub(offset) & is_match) as usize;
        // (This many bytes get written at most.)
        let Some(room) = w.get_mut(start..to + len as usize + COPY).and_then(|room| room.first_chunk_mut()) else {
            break;
        };
        *room = text.to_le_bytes();
        if copy(w, to, from).is_none() {
            break; // an invalid offset
        }
        let mut done = COPY;
        while done < len as usize {
            copy(w, to + done, from + done);
            done += COPY;
        }
        pos += num + len;
        i += 1;
    }
    *at = pos as usize;
    i
}

/// Copies COPY bytes, or returns `None` if they aren't there.
#[inline(always)]
fn copy(w: &mut [u8], to: usize, from: usize) -> Option<()> {
    let bytes: [u8; COPY] = *w.get(from..from.checked_add(COPY)?)?.first_chunk()?;
    *w.get_mut(to..to + COPY)?.first_chunk_mut()? = bytes;
    Some(())
}

/// Writes the output of the first of these records, whatever it is, to `out[*at..]`. Returns whether that has worked.
#[inline(never)]
fn one(t: &Large, records: &mut Records, out: &mut [u8], at: &mut usize) -> bool {
    let mut group = records.parts().map(|part| part.first_chunk_mut::<1>().unwrap());
    complete(t, group.each_mut().map(|part| &mut **part));
    let record = [group[0][0], group[1][0], group[PARTS - 1][0]];
    let [e, rest, x] = [record[0], record[1], x_of(t, record)];
    if e & END_OF_BLOCK == END_OF_BLOCK {
        return false;
    }
    let (mut num, mut len, mut offset) = ((e >> 6 & 3) as usize, (e >> 24) as usize, offset(x, rest) as usize);
    let mut text = (e >> 16).to_le_bytes();
    if e & NO_OFFSET != 0 {
        text[num] = (x >> 16) as u8;
        (num, len) = (num + (x >> 24 & 1) as usize, 0);
    } else if num == 3 {
        (num, len) = (0, len + MIN_MATCH);
        if e & LONG != 0 {
            offset = (rest >> 16) as usize + 1;
        }
    }
    let to = *at + num;
    if len != 0 && offset > to {
        return false;
    }
    let Some(room) = out.get_mut(..to + len) else { return false };
    room[*at..to].copy_from_slice(&text[..num]);
    let mut done = 0;
    while done < len {
        // What is there of the match repeats itself, so each step can copy twice as much as the one before.
        let n = (offset + done).min(len - done);
        room.copy_within(to - offset..to - offset + n, to + done);
        done += n;
    }
    *at = to + len;
    true
}

/// The offset that x and the input `rest` stand for
#[inline(always)]
fn offset(x: u32, rest: u32) -> u32 {
    // The left shift is by 32 - the bits in front of the offset's end, and the right one by 32 - the extra bits, which may be 0.
    let (left, right) = if HAS_X { (x.wrapping_neg(), !(x >> 8)) } else { (x, (x >> 8).wrapping_sub(1)) };
    (rest << (left & 31) >> 1 >> (right & 31)) + (x >> 16)
}

/// What [`offset_x`] says about the offset of a record, or about another literal
#[inline(always)]
pub(super) fn x_of(t: &Large, [e, rest, x]: [u32; 3]) -> u32 {
    if HAS_X {
        return x;
    }
    let both = t.offset_x[rest as u8 as usize];
    (if e & NO_OFFSET != 0 { both >> 32 } else { both }) as u32
}
