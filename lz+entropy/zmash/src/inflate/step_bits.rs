//! The table that the lanes take the bits of a step from: those that a litlen entry and the offset after it use together.
//!
//! It is indexed by bits 8–12 of the entry (the row), and the 8 bits behind what the entry has used, where the offset's code
//! starts. If the entry misses some of a length's extra bits, these come first. If there is no offset, these bits often have the
//! whole code of another literal, and then the step takes that, too.
//!
//! The table says 0 where a lane has to stop: at the end of a block, and where one of the codes is invalid or too long for the
//! tables.
//!
//! With [`HAS_X`], this is only the lowest byte of a number. The rest is what the replay needs to know about the offset or the
//! literal (see [`offset_x`](super::tables::offset_x)).
//!
//! It has a type of its own because an unsafe loop relies on [`STEP_MAX`].
use super::tables::{HAS_X, LITLEN_BITS, OFFSET_BITS};
use crate::common::no_unrolling;
use core::array::from_fn;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) type Cell = u8;
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
pub(super) type Cell = u32;

/// No number of bits in the table is larger. An entry can use 15 bits, and what follows it 21. With `HAS_X`, a record only has
/// 32 bits of the input. (It is a power of two so that there are no divisions by it.)
pub(super) const STEP_MAX: u32 = if HAS_X { 32 } else { 64 };
const COLUMNS: usize = 1 << OFFSET_BITS;
/// The compiler makes good code for so many cells at once.
const CHUNK: usize = if size_of::<Cell>() == 1 { 64 } else { 32 };
/// So many cells are in one register. A loop over more at once would be hardly faster, but much longer.
const ONE: usize = 16 / size_of::<Cell>();
/// What the 8 bits behind an entry tell, made by [`offset_column`] and [`literal_column`], or 0 if that isn't enough
pub(super) type Columns = [Cell; COLUMNS];

/// Bits 0–5: 32 + the bits used, 6–7: how many other bits there can be in front of the code so that all of it is in the index,
/// up to 3. `x` is what `offset_x` says.
#[inline(always)]
pub(super) fn offset_column(x: u32, total: u32, code: u32) -> Cell {
    let spare = (OFFSET_BITS as u32).wrapping_sub(code).min(3) << 6;
    (if HAS_X { x & !0xff } else { 0 } | 32 + total | spare) as Cell
}
#[inline(always)]
pub(super) fn literal_column(x: u32, bits: u32) -> Cell {
    offset_column(x, bits, OFFSET_BITS as u32)
}

zeroable! {
    #[repr(transparent)]
    pub(super) struct StepBits {
        cells: [Cell; 32 * COLUMNS],
    }
}

impl StepBits {
    /// Puts junk into all that earlier blocks may have changed. The rows for entries with 0 bits always stay zeros.
    #[cfg(test)]
    pub(super) fn spoil(&mut self, junk: &mut crate::mem::Junk) {
        crate::mem::spoil(self, junk);
        self.cells[..2 * COLUMNS].fill(0);
    }

    /// Fills the rows for entries that use `shortest` bits or more. The first of each two is for entries with an offset, like the
    /// first of the columns, and the second one for those without. If there isn't another literal, its column has 0 bits for it.
    #[inline(always)]
    pub(super) fn build(&mut self, both: &mut [Columns; 2], shortest: usize) {
        // An entry with 0 bits stops the lane: `shortest` is at least 1, so its rows are always 0.
        for i in 2 * shortest..self.cells.len() / COLUMNS {
            let entry = i as Cell / 2;
            let offset = &mut both[0];
            if i % 2 == 0 && entry > LITLEN_BITS as Cell {
                // One more bit is in front of the offset. (From the back, nothing gets overwritten before its turn.)
                for i in (0..COLUMNS / (2 * ONE)).rev() {
                    no_unrolling();
                    let one: [Cell; ONE] = *offset[ONE * i..].first_chunk().unwrap();
                    let one: [Cell; ONE] = from_fn(|i| if one[i] & 0xc0 != 0 { one[i] - 0x40 } else { 0 });
                    *offset[2 * ONE * i..].first_chunk_mut().unwrap() = from_fn::<_, ONE, _>(|i| one[i / 2]);
                    *offset[2 * ONE * i + ONE..].first_chunk_mut().unwrap() =
                        from_fn::<_, ONE, _>(|i| one[(ONE + i) / 2]);
                }
            }
            if HAS_X && i % 2 == 0 && entry >= LITLEN_BITS as Cell {
                for column in &mut *offset {
                    *column = if *column & 63 > 64 - entry { 0 } else { *column };
                }
            }
            let row = self.cells[i * COLUMNS..].as_chunks_mut::<CHUNK>().0;
            for (to, columns) in row.iter_mut().zip(both[i % 2].as_chunks::<CHUNK>().0) {
                no_unrolling();
                // As a copy, it can't overlap with `to`. Otherwise, some builds work on one cell after the other.
                let columns = *columns;
                for (to, column) in to.iter_mut().zip(&columns) {
                    *to = (column & !0xc0).saturating_sub(32 - entry);
                }
            }
        }
    }
}

impl core::ops::Index<usize> for StepBits {
    type Output = Cell;
    #[inline(always)]
    fn index(&self, i: usize) -> &Cell {
        &self.cells[i]
    }
}
