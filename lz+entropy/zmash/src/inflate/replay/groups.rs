//! What the versions with SIMD instructions share.
//!
//! They find out for a group of records at once where its output goes and where the matches come from, so that no record has to
//! wait for the one before. Then every record does the same: it writes four bytes for the literals and copies a few bytes for the
//! match, needed or not. What this writes too much is overwritten by the next records. Groups with longer matches need something
//! else. To know that in time, the versions look at each group before they write the output of the one before.
use super::super::copy::{repeat, up_to_16};
use super::*;
use crate::cpu::hidden;

/// Behind the output of whole groups, there has to be room for this many bytes: for the last ones of those that [`copy_rest`] writes for
/// a match that begins at any 16-bit position. So it needs no checks.
const MARGIN: usize = MAX_MATCH.next_multiple_of(32);

/// The part of the output that is worked on. Positions in it are 16-bit numbers, and what they can't leave needs no checks.
pub(in super::super) type Window = [u8; (1 << 16) + MARGIN];

/// N bytes from there on, or `None` if they aren't there
#[inline(always)]
pub(super) fn read<const N: usize>(w: &Window, from: usize) -> Option<[u8; N]> {
    w.get(from..)?.first_chunk().copied()
}
/// Room for N bytes there, or `None` if it isn't there
#[inline(always)]
pub(super) fn room<const N: usize>(w: &mut Window, to: usize) -> Option<&mut [u8; N]> {
    w.get_mut(to..)?.first_chunk_mut()
}

/// What the records of a group do (see [`one_by_one`] for their order)
#[repr(C)]
#[cfg_attr(target_arch = "x86_64", repr(align(64)))]
pub(super) struct List<const G: usize> {
    /// Where the literals go, where the match goes, and where it comes from. Without a match, that is some place that can be read.
    pub(super) start: [u16; G],
    pub(super) to: [u16; G],
    pub(super) from: [u16; G],
    pub(super) text: [u32; G],
    /// How long the match is, and how far back, or 0 if there is no match, or if that is in front of all output
    pub(super) len: [u16; G],
    pub(super) offset: [u16; G],
}
impl<const G: usize> List<G> {
    pub(super) const NEW: List<G> =
        List { start: [0; G], to: [0; G], from: [0; G], text: [0; G], len: [0; G], offset: [0; G] };
}

features! {
    /// Copies what a match can have behind its first 64 bytes, if it comes from at least 32 bytes back.
    #[cfg_attr(target_arch = "x86_64", inline(never))]
    #[cfg_attr(not(target_arch = "x86_64"), inline)]
    pub(super) fn copy_rest(w: &mut Window, to: usize, from: usize) {
        // (`from` can be in front of the window here, but the 64 bytes more aren't.)
        let (to, from) = (to as u16 as usize + 64, from.wrapping_add(64) as u16 as usize);
        for i in 0..7 {
            let bytes: [u8; 32] = read(w, from + 32 * i).unwrap();
            *room(w, to + 32 * i).unwrap() = bytes;
        }
    }

    /// Writes the output of the first `count` records of a group, one after the other, however near and long their matches are. Record k
    /// is number `place(k)` in the list. If the group is `short`, no match has more than 16 bytes. (64-bit ARM doesn't need to know that.)
    #[inline]
    pub(super) fn one_by_one<const G: usize>(
        rows: &Rows,
        w: &mut Window,
        l: &List<G>,
        place: impl Fn(usize) -> usize,
        count: usize,
        short: bool,
    ) -> Option<usize> {
        for k in 0..count {
            no_unrolling();
            let i = place(k) % G;
            let (start, to, from) = (l.start[i] as usize, l.to[i] as usize, l.from[i] as usize);
            let (len, offset) = (l.len[i] as usize, l.offset[i] as usize);
            // Without literals, these go where nobody has to wait for them.
            *room(w, if to == start { start + 16 } else { start })? = l.text[i].to_le_bytes();
            let bytes: [u8; 16] = repeat(rows, read(w, from)?, offset);
            *room(w, to)? = bytes;
            // What is left comes from a multiple of the offset that is at least 16.
            let multiple = from.wrapping_sub(up_to_16(rows, offset));
            if cfg!(target_arch = "aarch64") {
                let mut at = 16;
                while at < len {
                    no_unrolling();
                    for i in [0, 16] {
                        let bytes: [u8; 16] = read(w, multiple.wrapping_add(at) as u16 as usize + i)?;
                        *room(w, to + at + i)? = bytes;
                    }
                    at += 32;
                }
                continue;
            }
            // (Without `hidden`, the compiler would make a loop for each case.)
            if hidden(short) {
                continue;
            }
            // x86 CPUs lose more time when they guess wrong how many bytes there are, so everything gets 64.
            for i in [16, 32, 48] {
                // (These numbers always fit in 16 bits, and then there are no checks.)
                let bytes: [u8; 16] = read(w, multiple.wrapping_add(16) as u16 as usize + i - 16)?;
                *room(w, to + i)? = bytes;
            }
            if len > 64 {
                copy_rest(w, to, if offset < 32 { multiple.wrapping_mul(2).wrapping_sub(to) } else { multiple });
            }
        }
        Some(count)
    }
}

/// Calls `work` for one part of the output after the other. It writes the output of whole groups of records: of all, or up to a record that
/// needs something else. Its arguments are the part, a position that no group may end behind, the records, which become those that aren't
/// done, and where their output starts, which becomes where it ends. There are at least [`MARGIN`] bytes behind that position. It returns
/// `false` if the next record needs something else, and `true` if only the room is used up, or if no records are left.
#[inline(always)]
pub(super) fn drive(
    mut records: Records,
    out: &mut Output,
    mut work: impl FnMut(&mut Window, usize, &mut Records, &mut usize) -> bool,
) -> usize {
    let last = out.data.len().saturating_sub(size_of::<Window>());
    let first = records.from;
    while records.from < records.to {
        // The part of the output that has everything that matches can refer to, and as much room as there is
        let base = out.at.saturating_sub(WINDOW_SIZE).min(last);
        let Some(w) = part_mut(out.data, base..).first_chunk_mut() else { break };
        let limit = (out.max - base).min(size_of::<Window>() - MARGIN - 1);
        let mut pos = out.at - base;
        let before = records.from;
        let goes_on = work(w, limit, &mut records, &mut pos);
        out.at = base + pos;
        if !goes_on || records.from == before {
            break;
        }
    }
    records.from - first
}
