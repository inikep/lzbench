//! How DEFLATE codes the lengths and offsets of matches, and the lengths of codewords
use crate::common::*;

/// Symbols for literals, the end of the block, and lengths
pub(crate) const NUM_LITLEN_USED: usize = 286;
/// Symbols for offsets
pub(crate) const NUM_OFFSET_USED: usize = 30;
/// There is a column for each offset symbol, and for the two that no offset has.
pub(crate) const COLUMNS: usize = NUM_OFFSET;
/// All symbols of a block in one row: the literals and lengths, then the offsets
pub(crate) const SYMBOLS: usize = NUM_LITLEN + COLUMNS;
/// The symbols of the precode are behind them.
pub(crate) const PRECODE: usize = SYMBOLS;

/// The number of extra bits of all symbols from the lengths on
pub(crate) static EXTRA: [u8; PRECODE + NUM_PRECODE - (EOB + 1)] = {
    let (mut extra, mut i) = ([0; PRECODE + NUM_PRECODE - (EOB + 1)], 0);
    while i < MAX_MATCH - MIN_MATCH {
        let (slot, bits) = length_slot(i);
        extra[slot] = bits as u8;
        i += 1;
    }
    i = 2;
    while i < NUM_OFFSET_USED {
        extra[NUM_LITLEN - (EOB + 1) + i] = offset_extra(i) as u8;
        i += 1;
    }
    // No block has the last two. As prices, these numbers are so high that no match of up to 16 bytes with one costs less than literals.
    (extra[NUM_LITLEN - (EOB + 1) + 30], extra[NUM_LITLEN - (EOB + 1) + 31]) = (240, 240);
    let precode = PRECODE - (EOB + 1);
    (extra[precode + 16], extra[precode + 17], extra[precode + 18]) = (2, 3, 7);
    extra
};

/// For a length minus 3: its symbol minus 257, and the number of extra bits
#[inline(never)]
pub(crate) const fn length_slot(x: usize) -> (usize, u32) {
    // Length 258 has a symbol of its own, the one that 259 would have, but no extra bits.
    let x = x as u32 + (x == 255) as u32;
    let extra = (x | 4).ilog2() - 2;
    ((4 * extra + (x >> extra)) as usize, if x > 255 { 0 } else { extra })
}
const _: () = assert!(length_slot(255).0 == NUM_LITLEN_USED - 1 - (EOB + 1));

/// When the length of each precode symbol is sent: 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
pub(crate) static PRECODE_PLACE: [u8; 32] =
    [3, 17, 15, 13, 11, 9, 7, 5, 4, 6, 8, 10, 12, 14, 16, 18, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// For each length from 3 to 34, minus 3: its symbol minus 257
pub(crate) static LENGTH_SLOT: [u8; 32] = {
    let (mut slots, mut len) = ([0; 32], 0);
    while len < 32 {
        slots[len] = length_slot(len).0 as u8;
        len += 1;
    }
    slots
};

/// The number of extra bits of an offset symbol
#[inline(always)]
pub(crate) const fn offset_extra(symbol: usize) -> u32 {
    (symbol as u32 / 2).saturating_sub(1)
}

/// The symbol of an offset, which is given minus 1
#[inline(always)]
pub(crate) const fn offset_symbol(offset: u32) -> usize {
    let extra = 30 - (offset | 2).leading_zeros(); // all bits but the two highest
    (2 * extra + (offset >> extra)) as usize
}
