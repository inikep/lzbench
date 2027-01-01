//! Sequences of a fast block: the codes of their lengths and offsets, the tANS tables of these
//! codes, and the loops that write and read them.
//!
//! A sequence has three codes, for its literals, its match and its offset. The two lengths have a
//! table for the sequences with a new offset, and one for those that repeat an offset. The decoder
//! reads each offset with the lengths of the sequence before: it knows the tables of the lengths
//! in time, and does not wait for them.
//!
//! The encoder goes from the last sequence to the first. The decoder reads the same bits forward,
//! the lowest first. In the first byte, zeros and a one come before the first state. Then come:
//!
//! - the states of the literals, of the match and of the offset, 9 bits each;
//! - for each sequence, the bits the next state of the offset takes and the raw ones of the offset,
//!   then those the next states of the literals and of the match take, the raw bits of the match,
//!   and those of the literals.
//!
//! After the last sequence, which ends the last byte, all three states are 0.

use super::super::rans::log2_q12;
use super::super::apply_rep_update;
use super::huff::{word_at, Description, Row, Rows};
use super::{Bits, MAX_BLOCK};
use core::mem::MaybeUninit;

/// Shortest match.
pub(super) const MIN_MATCH: usize = 3;
/// Farthest offset.
const FAR: u32 = 1 << 27;

/// The values from `base` on that `bits` raw bits tell apart.
#[derive(Clone, Copy)]
struct Code {
    base: u32,
    bits: u32,
}

/// Raw bits of the last code of a length: with the ones before, it covers a block.
const LAST_BITS: usize = MAX_BLOCK.ilog2() as usize - 1;
/// Numbers of literals that have a code of their own.
const LL_EXACT: usize = 32;
/// Match lengths, from [`MIN_MATCH`] on, that have a code of their own.
const ML_EXACT: usize = 62;
const LL_CODES: usize = LL_EXACT + 5 + LAST_BITS - 6;
const ML_CODES: usize = ML_EXACT + 4 + LAST_BITS - 5;

/// `N` codes in a row: `exact` of one value each, then one for each of `bits`, then others, each
/// with one raw bit more than the last.
const fn codes<const N: usize>(exact: usize, bits: &[u32]) -> [Code; N] {
    let mut codes = [Code { base: 0, bits: 0 }; N];
    let mut base = 0;
    let mut i = 0;
    while i < N {
        codes[i] = Code {
            base,
            bits: match i.checked_sub(exact) {
                None => 0,
                Some(i) if i < bits.len() => bits[i],
                Some(_) => codes[i - 1].bits + 1,
            },
        };
        base += 1 << codes[i].bits;
        i += 1;
    }
    codes
}

/// 0 to 31 literals, then 32, 40, 48, 64, 96, 128, 256 and so on. A sequence of the fast loop has
/// a code without raw bits, here and below.
const LL: [Code; LL_CODES] = codes(LL_EXACT, &[3, 3, 4, 5, 5, 7]);
/// Match length less [`MIN_MATCH`]: 0 to 61, then 62, 70, 78, 94, 126, 190 and so on.
const ML: [Code; ML_CODES] = codes(ML_EXACT, &[3, 3, 4, 5, 6]);

/// Code of each value below 128.
const fn code_of(codes: &[Code]) -> [u8; 128] {
    let mut of = [0; 128];
    let mut code = 0;
    let mut v = 0;
    while v < 128 {
        if code + 1 < codes.len() && codes[code + 1].base <= v as u32 {
            code += 1;
        }
        of[v] = code as u8;
        v += 1;
    }
    of
}

#[inline(always)]
pub(super) fn ll_code(ll: u32) -> u8 {
    static OF: [u8; 128] = code_of(&LL);
    // 128 has code 37 and 7 raw bits.
    if ll < 128 { OF[ll as usize] } else { ll.ilog2() as u8 + 30 }
}

/// `ml`: a match length less [`MIN_MATCH`].
#[inline(always)]
pub(super) fn ml_code(ml: u32) -> u8 {
    static OF: [u8; 128] = code_of(&ML);
    // 126, 64 above 62, has code 66 and 6 raw bits.
    if ml < 128 { OF[ml as usize] } else { (ml - ML_EXACT as u32).ilog2() as u8 + 60 }
}

/// Codes of offsets below this one repeat one of the last four. The others stand for new offsets
/// less one, and there are two kinds of them. Both have a code for each of 0 to 3, then:
///
/// - two for each power of two, by the bit under the highest;
/// - four for each, by the two lowest bits, with the other bits as raw ones. In data made of units
///   of two or four bytes, most matches lie a whole number of them back.
const NEW: usize = 4;
const HIGH_CODES: usize = NEW + 2 * FAR.ilog2() as usize;
const LOW_CODES: usize = 4 * FAR.ilog2() as usize;
/// Low bits of an offset the codes of the second kind tell.
const LOW_BITS: u32 = 2;

/// Raw bits of a code for an offset.
const fn of_bits(code: usize, low: bool) -> u32 {
    match code as u32 {
        ..8 => 0,
        code if low => code / 4 - 2,
        code => code / 2 - 3,
    }
}
/// The first offset of a code, 0 for those that repeat one.
const fn of_base(code: usize, low: bool) -> u32 {
    let code32 = code as u32;
    match code32 {
        0..4 => 0,
        4..8 => code32 - 3,
        _ if low => (1 << (code32 / 4)) + code32 % 4 + 1,
        _ => ((2 + code32 % 2) << of_bits(code, false)) + 1,
    }
}

/// A sequence of the parse: from the lowest byte on, the codes of its literals, of its match and of
/// its offset, the last one as in [`KINDS`]. The first two have [`Self::AGAIN`] added when the
/// sequence repeats an offset. A new offset, less one, is in the high half.
///
/// When a length has raw bits, another entry follows for them: 16 bits for each length, in the high
/// half, above [`Self::RAW`].
#[derive(Clone, Copy)]
pub(super) struct Packed(u64);

impl Packed {
    /// The lengths of sequences that repeat an offset have their own codes.
    const AGAIN: usize = ROOM;
    /// In place of the codes. No sequence has the last one.
    const RAW: u32 = u32::from_le_bytes([ROOM as u8 - 1, ROOM as u8 - 1, u8::MAX, 0]);

    /// Puts a sequence at `to`: `ll` literals, a match of `ml` bytes, and what
    /// [`Self::new_offset`] or [`Self::again`] made of its offset. Returns where the next one goes.
    ///
    /// # Safety
    /// Two entries can be written at `to` when a length has raw bits, otherwise one.
    #[inline(always)]
    pub(super) unsafe fn put(to: *mut Self, ll: usize, ml: usize, offset: u64) -> *mut Self {
        debug_assert!(ml >= MIN_MATCH && ll + ml <= MAX_BLOCK);
        let ml = ml - MIN_MATCH;
        // SAFETY: the caller grants the entries.
        unsafe {
            if ll < LL_EXACT && ml < ML_EXACT {
                to.write(Self(ll as u64 | (ml as u64) << 8 | offset));
                return to.add(1);
            }
            let [codes, raw] = long_lengths(ll as u32, ml as u32);
            to.write(Self(codes | offset));
            to.add(1).write(Self(raw));
            to.add(2)
        }
    }

    /// `off`: 1 to [`FAR`].
    #[inline(always)]
    pub(super) fn new_offset(off: u32) -> u64 {
        debug_assert!((1..=FAR).contains(&off));
        let less_one = off - 1;
        let top = (less_one | 2).ilog2();
        let code = 4 * (2 * top + ((2 * less_one) >> top)) + less_one % 4;
        u64::from(code) << 16 | u64::from(less_one) << 32
    }

    /// The offset number `which` of the last four, behind `ll` literals.
    #[inline(always)]
    pub(super) fn again(which: u32, ll: usize) -> u64 {
        debug_assert!(which < 4);
        // Without literals, the offset of the match before would make that one longer: the others
        // come first.
        let code = (which + 4 - u32::from(ll == 0)) % 4;
        u64::from(code) << 16 | (Self::AGAIN | Self::AGAIN << 8) as u64
    }

    #[inline(always)]
    fn codes(self) -> [u8; 3] {
        let [ll, ml, of, _] = (self.0 as u32).to_le_bytes();
        [ll, ml, of]
    }

    /// Whether this is the entry for the raw bits of the one before it.
    #[inline(always)]
    fn is_raw(self) -> bool {
        self.0 as u32 == Self::RAW
    }

    /// The codes of the lengths, without what tells that an offset is repeated.
    fn lengths(self) -> [Code; 2] {
        let [ll, ml, _] = self.codes().map(|code| usize::from(code) % ROOM);
        [LL[ll], ML[ml]]
    }

    /// How many raw bits the lengths have.
    #[cold]
    fn raw_bits(&self) -> [u32; 2] {
        self.lengths().map(|code| code.bits)
    }

    /// The sequences in `entries`: how many literals, the length of the match, and its offset plus
    /// 3 when that is a new one, else its number among the last four.
    pub(super) fn list(entries: &[Self]) -> impl Iterator<Item = (usize, usize, u32)> + '_ {
        let mut entries = entries.iter().peekable();
        core::iter::from_fn(move || {
            let seq = entries.next()?;
            let raw = entries.next_if(|next| next.is_raw()).map_or(0, |next| next.0 >> 32);
            let [ll, ml] = seq.lengths().map(|code| code.base as usize);
            let (ll, ml) = (ll + raw as usize % (1 << 16), ml + (raw >> 16) as usize + MIN_MATCH);
            let of = u32::from(seq.codes()[2]);
            let again = (of + u32::from(ll == 0)) % 4;
            Some((ll, ml, if of < NEW as u32 { again } else { (seq.0 >> 32) as u32 + 4 }))
        })
    }
}

/// The codes of two lengths, one of them with raw bits, and the entry for these. `ml` is less
/// [`MIN_MATCH`].
#[cold]
#[inline(never)]
fn long_lengths(ll: u32, ml: u32) -> [u64; 2] {
    const { assert!(LAST_BITS <= 16) };
    let codes = [ll_code(ll), ml_code(ml)];
    let [ll_raw, ml_raw] = [ll - LL[usize::from(codes[0])].base, ml - ML[usize::from(codes[1])].base];
    let raw = u64::from(ll_raw | ml_raw << 16);
    [u64::from(u16::from_le_bytes(codes)), u64::from(Packed::RAW) | raw << 32]
}

/// The codes of an offset, in both kinds, from the one in [`Packed`]. That is 0 to 3 for one that
/// repeats. For the others it is four times what tells the two highest bits of the offset less one,
/// plus its two lowest bits.
pub(super) static KINDS: [[u8; 256]; 2] = {
    let mut kinds = [[0; 256]; 2];
    let mut of = 0;
    while of < 256 {
        let (high, low) = (of / 4, of % 4);
        kinds[0][of] = if of < NEW { of } else { high + 2 } as u8;
        kinds[1][of] = match high {
            0 => of,
            1..6 => 4 + low,
            _ => 4 * (high / 2 - 1) + low,
        } as u8;
        of += 1;
    }
    kinds
};

/// Bits of a state. All tables have as many states: those of a length follow each other in turn.
const LOG: u32 = 9;
const STATES: usize = 1 << LOG;
/// A description may tell shares of fewer states than that, from 1 to this power of two on.
const MIN_LOG: u32 = 5;

/// The tables: those of sequences with a new offset, that of the offsets, and at [`AGAIN`] places
/// more, those of the lengths of sequences that repeat an offset.
const LENGTHS: usize = 0;
const OFFSETS: usize = 2;
const AGAIN: usize = 3;
const TABLES: usize = 5;
/// What tells about each table is in as many rows, with one more for the second kind of offsets.
const LOW_OFFSETS: usize = 5;
const ROWS: usize = 6;
const CODES: [usize; ROWS] = [LL_CODES, ML_CODES, HIGH_CODES, LL_CODES, ML_CODES, LOW_CODES];
/// Room for the codes of any kind: a code of 7 bits selects one.
pub(super) const ROOM: usize = 128;

/// The row of a table. `low`: offsets have codes of the second kind.
const fn row_of(table: usize, low: bool) -> usize {
    if table == OFFSETS && low { LOW_OFFSETS } else { table }
}

/// Raw bits of each code.
pub(super) static RAW_BITS: [[u8; ROOM]; ROWS] = {
    let mut bits = [[0; ROOM]; ROWS];
    let mut row = 0;
    while row < ROWS {
        let mut code = 0;
        while code < CODES[row] {
            bits[row][code] = match row % AGAIN {
                0 => LL[code].bits,
                1 => ML[code].bits,
                _ => of_bits(code, row == LOW_OFFSETS),
            } as u8;
            code += 1;
        }
        row += 1;
    }
    bits
};

/// Shares of the states, for blocks with too few sequences to describe them: averages over the
/// starts of 188 files of all kinds. They are part of the format and never change.
pub(super) static DEFAULT: [[u16; ROOM]; ROWS] = {
    /// The shares given, and then one state for each code left.
    const fn row(codes: usize, slots: &[u16]) -> [u16; ROOM] {
        let mut row = [0; ROOM];
        let mut i = 0;
        let mut sum = 0;
        while i < codes {
            row[i] = if i < slots.len() { slots[i] } else { 1 };
            sum += row[i];
            i += 1;
        }
        assert!(sum == STATES as u16);
        row
    }
    [
        row(LL_CODES, &[
            145, 36, 27, 23, 20, 17, 14, 16, 11, 10, 9, 7, 6, 6, 5, 5, 5, 5, 4, 3, 4, 3, 3, 2, 2,
            3, 2, 2, 2, 2, 2, 2, 11, 8, 11, 12, 7, 17, 15, 10, 7, 4, 3,
        ]),
        row(ML_CODES, &[
            1, 74, 33, 46, 53, 42, 31, 23, 17, 15, 12, 15, 11, 9, 6, 6, 6, 7, 5, 4, 3, 3, 3, 3, 2,
            4, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 5, 6, 2, 3,
        ]),
        row(HIGH_CODES, &[
            149, 4, 2, 1, 3, 2, 1, 1, 3, 4, 5, 4, 8, 8, 12, 12, 21, 18, 22, 18, 24, 16, 23, 18, 22,
            14, 18, 12, 15, 9, 8, 6, 4,
        ]),
        row(LL_CODES, &[
            49, 148, 59, 36, 31, 29, 15, 8, 8, 8, 9, 4, 4, 13, 3, 3, 2, 3, 1, 1, 2, 2, 1, 1, 1, 1,
            1, 3, 2, 1, 1, 1, 6, 4, 4, 5, 3, 22, 4, 3, 3, 2,
        ]),
        row(ML_CODES, &[
            77, 57, 42, 34, 24, 18, 15, 15, 15, 10, 12, 10, 7, 7, 6, 8, 8, 6, 5, 4, 4, 4, 4, 3, 2,
            3, 2, 2, 4, 2, 2, 2, 2, 2, 1, 1, 4, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 5, 4, 8, 9, 9, 7, 7,
        ]),
        row(LOW_CODES, &[
            142, 3, 2, 1, 3, 2, 1, 1, 1, 1, 1, 3, 2, 2, 2, 2, 4, 3, 3, 5, 5, 6, 5, 7, 8, 9, 8, 11,
            9, 9, 9, 11, 9, 10, 9, 11, 9, 10, 9, 11, 8, 9, 8, 10, 7, 7, 7, 8, 5, 6, 6, 7, 3, 3, 3,
            4,
        ]),
    ]
};

/// Shares `1 << log` states between the symbols that `counts` has, by how frequent they are.
fn share(counts: &[u32], log: u32) -> [u16; ROOM] {
    let total: u32 = counts.iter().sum();
    let scale = (1u64 << (32 + log)) / u64::from(total);
    let mut slots = [0; ROOM];
    let mut left = 1i32 << log;
    let mut top = 0;
    for (s, &c) in counts.iter().enumerate() {
        if c != 0 {
            slots[s] = (((u64::from(c) * scale + (1 << 31)) >> 32) as u16).max(1);
            left -= i32::from(slots[s]);
            if c > counts[top] {
                top = s;
            }
        }
    }
    // The most frequent symbol takes what rounding leaves, unless that is much of its share:
    // then many rare ones got a state they have no right to, and the largest shares pay.
    let share = i32::from(slots[top]);
    if share + left > share / 2 {
        slots[top] = (share + left) as u16;
        return slots;
    }
    while left < 0 {
        let largest = slots.iter_mut().max().expect("a slot");
        let paid = (i32::from(*largest) / 4).clamp(1, -left);
        *largest -= paid as u16;
        left += paid;
    }
    slots
}

/// Gives `put` each state in order, and its symbol. Those of a symbol lie at even distances, nearly.
/// State-spread step `STATES / 2 + STATES / 8 + 3` (`FSE_TABLESTEP`) and 3-stream tANS sequence
/// design adapted from Yann Collet's Zstandard / FiniteStateEntropy (BSD-3-Clause).
#[inline(always)]
fn spread(slots: &[u16; ROOM], mut put: impl FnMut(usize, usize)) {
    /// From a state to the next one that a symbol gets, and the other way: how many places in the
    /// list of all symbols lie between two states next to each other.
    const STEP: usize = STATES / 2 + STATES / 8 + 3;
    const BACK: usize = {
        let mut back = 1;
        while back * STEP % STATES != 1 {
            back += 2;
        }
        back
    };
    /// Places written at a time: few symbols have more.
    const RUN: usize = 32;
    debug_assert!(slots.iter().sum::<u16>() == STATES as u16);
    // Each symbol as many times in a row as it has states.
    let mut list = [0u8; STATES + RUN];
    let mut at = 0;
    for (s, &n) in slots.iter().enumerate() {
        let n = usize::from(n);
        list[at..][..RUN].fill(s as u8);
        if n > RUN {
            list[at..][..n].fill(s as u8);
        }
        at += n;
    }
    for state in 0..STATES {
        put(state, usize::from(list[state * BACK % STATES]) % ROOM);
    }
}

/// What codes one kind: the offsets, or a length. The states go from [`STATES`] to twice that. For a
/// length, the second half of both lists is the table of the sequences that repeat an offset.
struct EncTable {
    /// For each code in [`Packed`]: what makes a state the number of bits to write, from bit 16 on,
    /// and what makes the rest of the state the place of the next one in `next`.
    symbols: [(u32, u32); 256],
    next: [u16; 2 * STATES],
}

impl EncTable {
    const fn new() -> Self {
        Self { symbols: [(0, 0); 256], next: [0; 2 * STATES] }
    }

    /// Makes the table of one half. `slots` adds up to [`STATES`].
    fn set(&mut self, half: usize, slots: &[u16; ROOM]) {
        let mut at = (half * STATES) as u16;
        let mut places = [0u16; ROOM];
        let symbols = &mut self.symbols[half * ROOM..][..ROOM];
        for ((symbol, place), &n) in symbols.iter_mut().zip(&mut places).zip(slots) {
            *symbol = (ADDS[usize::from(n) % ADDS.len()], u32::from(at).wrapping_sub(u32::from(n)));
            *place = at;
            at += n;
        }
        spread(slots, |state, s| {
            self.next[usize::from(places[s]) % (2 * STATES)] = (STATES + state) as u16;
            places[s] += 1;
        });
    }

    /// Makes the table of the second half the same as the first.
    fn double(&mut self) {
        let (first, second) = self.symbols.split_at_mut(ROOM);
        for (to, &(add, find)) in second.iter_mut().zip(&*first) {
            *to = (add, find.wrapping_add(STATES as u32));
        }
        self.next.copy_within(..STATES, STATES);
    }

    /// Gives the table of offsets the codes these have in [`Packed`].
    fn take_packed_codes(&mut self, low: bool) {
        let symbols = self.symbols;
        for (to, &code) in self.symbols.iter_mut().zip(&KINDS[usize::from(low)]) {
            *to = symbols[usize::from(code)];
        }
    }
}

/// What makes a state the number of bits to write, from bit 16 on, by how many states the symbol
/// has: `(state + add) >> 16` is the most bits it writes, or one less for a low state.
static ADDS: [u32; 2 * STATES] = {
    let mut adds = [0; 2 * STATES];
    let mut n = 1;
    while n <= STATES as u32 {
        let most = LOG - if n > 1 { (n - 1).ilog2() } else { 0 };
        adds[n as usize] = (most << 16) - (n << most);
        n += 1;
    }
    adds
};

/// What a symbol costs without a state.
const NO_STATE: u16 = u16::MAX;

/// Costs in 1/4096 bit of symbols that have these shares of `1 << log` states.
fn costs(slots: &[u16; ROOM], log: u32) -> [u16; ROOM] {
    slots.map(|n| if n == 0 { NO_STATE } else { (4096 * log - log2_q12(u32::from(n))) as u16 })
}

/// Bits that the symbols take; `None` when one of them has no state.
fn total(counts: &[u32; ROOM], costs: &[u16; ROOM]) -> Option<usize> {
    let mut sum = 0u64;
    let mut missing = false;
    for (&c, &cost) in counts.iter().zip(costs) {
        sum += u64::from(c) * u64::from(cost);
        missing |= c != 0 && cost == NO_STATE;
    }
    (!missing).then_some((sum >> 12) as usize)
}

/// Where a table comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Source {
    Default = 0,
    /// One symbol, which takes no bit.
    One = 1,
    Described = 2,
    /// The last block with sequences.
    Last = 3,
    /// Only for the lengths behind a repeated offset: as for those behind a new one. That is the
    /// same table, or when it is a default one or the last, the other one that goes with it.
    Same = 4,
}

/// The tables of the first byte of the sequences, two bits for each. Then:
/// offsets have codes of the second kind;
const LOW: u8 = 1 << 6;
/// one byte more has the sources of the other two tables, three bits for each. Without it they
/// are [`Source::Same`].
const MORE: u8 = 1 << 7;

/// How to code the symbols of a table.
#[derive(Clone)]
struct Choice {
    source: Source,
    /// Bits of the symbols and of the description.
    bits: usize,
    /// Shares of the symbols, of `1 << log` states, and what these make them cost.
    slots: [u16; ROOM],
    log: u32,
    costs: [u16; ROOM],
}

/// How to code the sequences of a block.
pub(super) struct SeqPlan {
    tables: [Choice; TABLES],
    /// Offsets have codes of the second kind.
    low: bool,
    /// Bytes for all.
    pub(super) size: usize,
    /// Bytes the bits may take at most, and what the first word writes behind them.
    room: usize,
}

/// Codes the sequences of the blocks of a chunk.
pub(super) struct SeqCoder {
    /// The tables of the last block, for the literal lengths, the match lengths and the offsets.
    kinds: [EncTable; 3],
    /// Raw bits of the offsets, by their codes in [`Packed`].
    raw_bits: [u8; 256],
    /// The offsets have codes of the second kind.
    low: bool,
    /// Whether all this is of a block of this chunk.
    known: bool,
    /// What the symbols of each of these tables cost, and those of [`DEFAULT`].
    costs: [[u16; ROOM]; TABLES],
    default_costs: [[u16; ROOM]; ROWS],
    text: Description<true>,
}

impl SeqCoder {
    pub(super) fn new() -> Self {
        Self {
            kinds: [const { EncTable::new() }; 3],
            raw_bits: [0; 256],
            low: false,
            known: false,
            costs: [[NO_STATE; ROOM]; TABLES],
            default_costs: DEFAULT.each_ref().map(|slots| costs(slots, LOG)),
            text: Description::new(),
        }
    }

    /// Forgets the tables: the next chunk does not know them.
    pub(super) fn forget(&mut self) {
        self.known = false;
    }

    /// The shortest way to code symbols with these counts, or a faster one that is close.
    fn choose(&self, row: usize, counts: &[u32; ROOM]) -> Choice {
        let old = |source, bits| Choice { source, bits, slots: [0; ROOM], log: LOG, costs: [0; ROOM] };
        if counts.iter().all(|&c| c == 0) {
            return old(Source::Default, 0);
        }
        let mut best = Self::new_table(row, counts);
        if let Some(bits) = total(counts, &self.default_costs[row])
            && bits <= best.bits
        {
            best = old(Source::Default, bits);
        }
        let table = if row == LOW_OFFSETS { OFFSETS } else { row };
        // The same table again saves the time to make it, on both sides.
        if self.known
            && row == row_of(table, self.low)
            && let Some(bits) = total(counts, &self.costs[table])
            && bits <= best.bits + best.bits / 256
        {
            best = old(Source::Last, bits);
        }
        best
    }

    /// A table made for the symbols with these counts, one at least.
    fn new_table(row: usize, counts: &[u32; ROOM]) -> Choice {
        let used = counts.iter().filter(|&&c| c != 0).count() as u32;
        if used == 1 {
            let slots = counts.map(|c| if c != 0 { STATES as u16 } else { 0 });
            return Choice { source: Source::One, bits: 8, slots, log: LOG, costs: costs(&slots, LOG) };
        }
        let n: u32 = counts.iter().sum();
        let log = n.ilog2().clamp(MIN_LOG.max((used - 1).ilog2() + 2), LOG);
        let slots = share(&counts[..CODES[row]], log);
        // A token takes 3 to 4 bits, then come the low bits of the share.
        let low_bits: u32 = slots.iter().filter_map(|n| n.checked_ilog2()).sum();
        let text = 11 + 4 * used + low_bits;
        let costs = costs(&slots, log);
        let bits = total(counts, &costs).expect("a state for each") + text as usize;
        Choice { source: Source::Described, bits, slots, log, costs }
    }

    /// How often each code comes, for each row.
    fn counts(seqs: &[Packed]) -> [[u32; ROOM]; ROWS] {
        // Two counters in turn: the same code twice in a row waits for its own last count.
        let mut turns = [[[0u32; 256]; 3]; 2];
        let mut count = |turn: usize, seq: &Packed| {
            for (counts, code) in turns[turn].iter_mut().zip(seq.codes()) {
                counts[usize::from(code)] += 1;
            }
        };
        let (pairs, last) = seqs.as_chunks::<2>();
        for [a, b] in pairs {
            count(0, a);
            count(1, b);
        }
        last.iter().for_each(|seq| count(0, seq));
        let [mut kinds, others] = turns;
        for (counts, others) in kinds.iter_mut().zip(&others) {
            counts.iter_mut().zip(others).for_each(|(count, other)| *count += other);
        }
        // The entries for raw bits are no sequences.
        for (counts, code) in kinds.iter_mut().zip(Packed(u64::from(Packed::RAW)).codes()) {
            counts[usize::from(code)] = 0;
        }
        let mut rows = [[0; ROOM]; ROWS];
        for kind in [LENGTHS, LENGTHS + 1] {
            for (row, counts) in [kind, kind + AGAIN].into_iter().zip(kinds[kind].as_chunks::<ROOM>().0) {
                rows[row] = *counts;
            }
        }
        for (row, codes) in [OFFSETS, LOW_OFFSETS].into_iter().zip(&KINDS) {
            for (&code, &c) in codes.iter().zip(&kinds[OFFSETS]) {
                rows[row][usize::from(code) % ROOM] += c;
            }
        }
        rows
    }

    /// Plans the coding of `seqs`, one at least.
    pub(super) fn plan(&self, seqs: &[Packed]) -> SeqPlan {
        let counts = Self::counts(seqs);
        let raw_bits = |row: usize| -> usize {
            counts[row].iter().zip(&RAW_BITS[row]).map(|(&c, &bits)| c as usize * usize::from(bits)).sum()
        };
        let offsets = [OFFSETS, LOW_OFFSETS].map(|row| {
            let choice = self.choose(row, &counts[row]);
            (choice.bits + raw_bits(row), choice)
        });
        let [high, low] = offsets;
        let is_low = low.0 < high.0;
        let (of_bits, offsets) = if is_low { low } else { high };

        // One table for all lengths of a kind, or two.
        let [ll, ml] = [LENGTHS, LENGTHS + 1].map(|row| {
            let (new, again) = (&counts[row], &counts[row + AGAIN]);
            let mut apart = [self.choose(row, new), self.choose(row + AGAIN, again)];
            let none_again = again.iter().all(|&c| c == 0);
            if !none_again {
                let one = Self::new_table(row, &core::array::from_fn(|s| new[s] + again[s]));
                if one.bits <= apart[0].bits + apart[1].bits {
                    apart[1] = Choice { source: Source::Same, bits: 0, ..one };
                    apart[0] = one;
                    return apart;
                }
            }
            let kept = matches!(apart[0].source, Source::Default | Source::Last);
            if none_again || kept && apart[0].source == apart[1].source {
                apart[1].source = Source::Same;
            }
            apart
        });

        let raw: usize = (0..ROWS).filter(|row| row % AGAIN != OFFSETS).map(raw_bits).sum();
        let [ll, ll_again] = ll;
        let [ml, ml_again] = ml;
        let tables = [ll, ml, offsets, ll_again, ml_again];
        let more = tables[AGAIN..].iter().any(|table| table.source != Source::Same);
        let described = tables.iter().any(|table| table.source == Source::Described);
        let bits = raw
            + of_bits
            + tables.iter().enumerate().map(|(i, t)| if i == OFFSETS { 0 } else { t.bits }).sum::<usize>()
            + if described { 45 } else { 0 }
            + 3 * LOG as usize
            + 1;
        let all_raw = raw + raw_bits(OFFSETS).max(raw_bits(LOW_OFFSETS));
        SeqPlan {
            tables,
            low: is_low,
            size: 1 + usize::from(more) + bits.div_ceil(8),
            room: (all_raw + (seqs.len() + 1) * 3 * LOG as usize + 1).div_ceil(8) + 8,
        }
    }

    /// Makes a table, for codes of the second kind when it is that of the offsets and `low`.
    fn set(&mut self, table: usize, low: bool, slots: &[u16; ROOM], costs: [u16; ROOM]) {
        self.costs[table] = costs;
        self.kinds[table % AGAIN].set(table / AGAIN, slots);
        if table == OFFSETS {
            self.kinds[OFFSETS].take_packed_codes(low);
            let raw_bits = &RAW_BITS[row_of(OFFSETS, low)];
            self.raw_bits = KINDS[usize::from(low)].map(|code| raw_bits[usize::from(code) % ROOM]);
        }
    }

    /// Appends the sequences [`Self::plan`] just planned to `out`.
    pub(super) fn put(&mut self, seqs: &[Packed], plan: &SeqPlan, out: &mut Vec<u8>, wide: bool) {
        let sources = plan.tables.each_ref().map(|table| table.source as u8);
        let first = sources[0] | sources[1] << 2 | sources[2] << 4 | if plan.low { LOW } else { 0 };
        if sources[AGAIN..] == [Source::Same as u8; 2] {
            out.push(first);
        } else {
            out.extend_from_slice(&[first | MORE, sources[AGAIN] | sources[AGAIN + 1] << 3]);
        }
        self.text.clear();
        let mut described = false;
        for (table, choice) in plan.tables.iter().enumerate() {
            let row = row_of(table, plan.low);
            match choice.source {
                Source::Last => {}
                Source::Default => self.set(table, plan.low, &DEFAULT[row], self.default_costs[row]),
                Source::One => {
                    out.push(choice.slots.iter().position(|&n| n != 0).expect("a symbol") as u8);
                    self.set(table, plan.low, &choice.slots, choice.costs);
                }
                Source::Described => {
                    described = true;
                    self.text.add(&Row::new(&choice.slots), (choice.log - MIN_LOG) as usize);
                    let slots = choice.slots.map(|n| n << (LOG - choice.log));
                    self.set(table, plan.low, &slots, choice.costs);
                }
                Source::Same => match plan.tables[table - AGAIN].source {
                    Source::Default => self.set(table, false, &DEFAULT[row], self.default_costs[row]),
                    Source::One | Source::Described => {
                        self.costs[table] = self.costs[table - AGAIN];
                        self.kinds[table - AGAIN].double();
                    }
                    Source::Last | Source::Same => {}
                },
            }
        }
        if described {
            self.text.finish();
            self.text.put(out);
        }
        self.known = true;
        self.low = plan.low;

        out.reserve(plan.room);
        let (at, room) = (out.len(), &mut out.spare_capacity_mut()[..plan.room]);
        // SAFETY: the room is that of the raw bits, 9 bits per state and 8 bytes more, and `wide`
        // says that the processor has the instructions.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            let from = match (wide, plan.low) {
                (true, false) => self.put_wide::<false>(seqs, room),
                (true, true) => self.put_wide::<true>(seqs, room),
                (false, false) => self.put_bits::<Plain, false>(seqs, room),
                (false, true) => self.put_bits::<Plain, true>(seqs, room),
            };
            #[cfg(not(target_arch = "x86_64"))]
            let from = {
                let _ = wide;
                if plan.low {
                    self.put_bits::<Plain, true>(seqs, room)
                } else {
                    self.put_bits::<Plain, false>(seqs, room)
                }
            };
            let bytes = from..plan.room - 8;
            let len = bytes.len();
            room.copy_within(bytes, 0);
            out.set_len(at + len);
        }
    }

    /// # Safety
    /// That of [`Self::put_bits`], and the processor has the instructions.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn put_wide<const LOW: bool>(&self, seqs: &[Packed], room: &mut [MaybeUninit<u8>]) -> usize {
        // SAFETY: the same contract.
        unsafe { self.put_bits::<Wide, LOW>(seqs, room) }
    }

    /// Writes the bits of `seqs` from the end of `room` down, 8 bytes before it. Returns where they
    /// start. `LOW`: offsets have codes of the second kind.
    ///
    /// # Safety
    /// `room` has these 8 bytes, the raw bits of all sequences, and 27 bits for each sequence and
    /// for the last states. The tables have a state for each code.
    #[inline(always)]
    unsafe fn put_bits<I: Isa, const LOW: bool>(
        &self,
        seqs: &[Packed],
        room: &mut [MaybeUninit<u8>],
    ) -> usize {
        let mut out = Back { pos: 8 * (room.len() - 8), room: room.as_mut_ptr().cast(), last: 0 };
        let [mut sl, mut sm, mut so] = [STATES as u64; 3];
        let [ll_table, ml_table, of_table] = &self.kinds;
        // SAFETY: the entries come from [`Packed::put`]: one for raw bits follows another. The
        // codes have a state. From one word to the next come 52 bits at most: 25 of an offset and
        // 27 of the states, or 34 of two lengths.
        unsafe {
            let first = seqs.as_ptr();
            let mut seq = first.add(seqs.len());
            while seq != first {
                seq = seq.sub(1);
                let entry = *seq;
                if entry.is_raw() {
                    let [ll_bits, ml_bits] = (*seq.sub(1)).raw_bits();
                    out.add::<I>(entry.0 >> 32, ll_bits);
                    out.add::<I>(entry.0 >> 48, ml_bits);
                    out.write();
                    continue;
                }
                let [ll, ml, of] = entry.codes();
                out.step::<I>(&mut sm, ml_table, ml);
                out.step::<I>(&mut sl, ll_table, ll);
                let raw_bits = u32::from(self.raw_bits[usize::from(of)]);
                out.add::<I>(entry.0 >> if LOW { 32 + LOW_BITS } else { 32 }, raw_bits);
                out.step::<I>(&mut so, of_table, of);
                out.write();
            }
            for state in [so, sm, sl] {
                out.add::<I>(state, LOG);
            }
            // The lowest bit that is set tells where the first state starts.
            out.add::<I>(1, 1);
            out.write();
        }
        out.pos / 8
    }
}

/// How often the sequences of the blocks before had each code. Older blocks count less.
pub(super) struct SeqStats([[u32; ROOM]; ROWS]);

impl SeqStats {
    /// Without a block: those of the default tables.
    pub(super) fn new() -> Self {
        Self(DEFAULT.map(|row| row.map(|share| u32::from(share) / 2)))
    }

    /// Counts the sequences of a block.
    pub(super) fn learn(&mut self, seqs: &[Packed]) {
        let new = SeqCoder::counts(seqs);
        for (count, new) in self.0.as_flattened_mut().iter_mut().zip(new.as_flattened()) {
            *count = *count / 4 + new;
        }
    }

    /// Tells what each number of literals and each match length takes, with a new offset and with
    /// a repeated one, and each code of an offset: in 1/256 of a bit.
    pub(super) fn prices<const RUNS: usize, const LENS: usize>(
        &self,
        runs: &mut [[u32; RUNS]; 2],
        lens: &mut [[u32; LENS]; 2],
        offsets: &mut [u32; 256],
    ) {
        let price: [[u32; ROOM]; ROWS] = core::array::from_fn(|row| {
            let counts = &self.0[row][..CODES[row]];
            let all = log2_q12(8 * counts.iter().sum::<u32>() + CODES[row] as u32);
            core::array::from_fn(|code| match counts.get(code) {
                Some(&count) => {
                    all.saturating_sub(log2_q12(8 * count + 1)) / 16 + 256 * u32::from(RAW_BITS[row][code])
                }
                None => 1 << 16,
            })
        });
        for (kind, (runs, lens)) in runs.iter_mut().zip(lens).enumerate() {
            let [run, len] = [LENGTHS, LENGTHS + 1].map(|row| &price[row + kind * AGAIN]);
            for (n, to) in runs.iter_mut().enumerate() {
                *to = run[usize::from(ll_code(n as u32))];
            }
            for (n, to) in lens.iter_mut().enumerate() {
                *to = len[usize::from(ml_code(n.saturating_sub(MIN_MATCH) as u32))];
            }
        }
        // The offsets have the codes of the kind that takes less, as in `SeqCoder::plan`.
        let sum = |row: usize| -> u64 {
            let each = self.0[row][..CODES[row]].iter().zip(&price[row]);
            each.map(|(&count, &price)| u64::from(count) * u64::from(price)).sum()
        };
        let low = sum(LOW_OFFSETS) < sum(OFFSETS);
        for (to, &code) in offsets.iter_mut().zip(&KINDS[usize::from(low)]) {
            *to = price[row_of(OFFSETS, low)][usize::from(code) % ROOM];
        }
    }
}

/// Writes bits, each one in front of the last.
struct Back {
    room: *mut u8,
    /// The place of the last bit in `room`.
    pos: usize,
    /// The last 64 bits, the last one lowest.
    last: u64,
}

impl Back {
    /// Adds the `n` low bits of `v`.
    ///
    /// # Safety
    /// That of [`Isa::low`].
    #[inline(always)]
    unsafe fn add<I: Isa>(&mut self, v: u64, n: u32) {
        // SAFETY: the same contract.
        self.last = self.last << (n & 63) | unsafe { I::low(v, n) };
        self.pos -= n as usize;
    }

    /// Writes the bits added since the last call, 56 at most.
    ///
    /// # Safety
    /// 8 bytes can be written where the last bit goes.
    #[inline(always)]
    unsafe fn write(&mut self) {
        let word = self.last << (self.pos % 8);
        // SAFETY: the caller grants the bytes. What is above the new bits was there before.
        unsafe { self.room.add(self.pos / 8).cast::<[u8; 8]>().write_unaligned(word.to_le_bytes()) };
    }

    /// Adds what tells `state` from the others that lead to the next one, and takes the state there.
    ///
    /// # Safety
    /// `code` has a state in `table`, `state` is one of it, and the processor has the instructions.
    #[inline(always)]
    unsafe fn step<I: Isa>(&mut self, state: &mut u64, table: &EncTable, code: u8) {
        let (add, find) = table.symbols[usize::from(code)];
        let n = (*state as u32).wrapping_add(add) >> 16;
        // SAFETY: the rest of the state, less the bits added, selects one of those of the symbol,
        // which `next` holds.
        unsafe {
            self.add::<I>(*state, n);
            let at = ((*state >> (n & 63)) as u32).wrapping_add(find);
            *state = u64::from(*table.next.get_unchecked(at as usize));
        }
    }
}

/// A code with raw bits, in the count of all bits of an entry: far above any count.
const LONG: u32 = 64;
/// Place of that count, and of the next state behind it. No place is a byte of its own above the
/// lowest: the compiler would read it from a register that makes it wait two cycles longer.
const USED_AT: u32 = 9;
const NEXT_AT: u32 = 17;
/// Place in an entry of an offset of what brings the tables of the lengths behind it: how far
/// they are, in bytes, from those behind a new one.
const TABLES_AT: u32 = 5;
const TO_AGAIN: usize = AGAIN * size_of::<[[u32; 2]; STATES]>();
const _: () = assert!(TO_AGAIN << TABLES_AT == 3 << 17);

/// Tables that decode sequences.
#[repr(C, align(64))]
pub(super) struct SeqTables {
    /// For each table and each state: how many bits the next state reads, how many the code reads
    /// in all, from bit [`USED_AT`] on, the least of the next states, from bit [`NEXT_AT`] on, and
    /// a value:
    ///
    /// - the base of a number of literals, and `80 << 24` when it is 0;
    /// - the base of a match length;
    /// - the raw bits of an offset, its code from bit [`USED_AT`] on, [`TO_AGAIN`] from bit
    ///   [`TABLES_AT`] on when it repeats one, and the least of its code and 4 from bit 28 on. The
    ///   sum with the first value has the place in `turns`, in bytes, from bit 24 on.
    entries: [[[u32; 2]; STATES]; TABLES],
    /// First offset of each code, 0 for those that repeat one, for both kinds of codes.
    offsets: [[u32; ROOM]; 2],
    /// What brings an offset to the front of the last four: lanes of the shuffles that do it, for
    /// each code up to 4, first with literals, then without.
    turns: [[u8; 16]; 10],
    /// The table of offsets is for codes of the second kind.
    low: bool,
    /// Whether the tables are those of a block of this chunk.
    known: bool,
}

/// Number of the offset for each of `SeqTables::turns`, 4 for a new one.
const TURNS: [u8; 10] = [0, 1, 2, 3, 4, 1, 2, 3, 0, 4];

/// What an entry has of the step to the next state, for each state that a symbol comes from: 1 to
/// twice [`STATES`].
static STEPS: [u32; 2 * STATES] = {
    let mut steps = [0; 2 * STATES];
    let mut state = 1;
    while state < 2 * STATES as u32 {
        let bits = LOG - if state < STATES as u32 { state.ilog2() } else { LOG };
        let least = (state << bits) - STATES as u32;
        steps[state as usize] = bits | bits << USED_AT | least << NEXT_AT;
        state += 1;
    }
    steps
};

/// What an entry has of its code: raw bits, counted from bit [`USED_AT`] on, and the value.
static VALUES: [[[u32; 2]; ROOM]; ROWS] = {
    let mut values = [[[0; 2]; ROOM]; ROWS];
    let mut row = 0;
    while row < ROWS {
        let mut code = 0;
        while code < CODES[row] {
            let bits = RAW_BITS[row][code] as u32;
            let long = if bits > 0 { bits + LONG } else { 0 };
            let [used, value] = match row % AGAIN {
                0 => [long, LL[code].base | if code == 0 { 80 << 24 } else { 0 }],
                1 => [long, ML[code].base + MIN_MATCH as u32],
                _ => {
                    let again = if code < NEW { (TO_AGAIN as u32) << TABLES_AT } else { 0 };
                    let turn = if code < NEW { code } else { NEW } as u32;
                    [bits, bits | (code as u32) << USED_AT | again | turn << 28]
                }
            };
            values[row][code] = [used << USED_AT, value];
            code += 1;
        }
        row += 1;
    }
    values
};

impl SeqTables {
    pub(super) const fn new() -> Self {
        let mut tables = Self {
            entries: [[[0; 2]; STATES]; TABLES],
            offsets: [[0; ROOM]; 2],
            turns: [[0; 16]; 10],
            low: false,
            known: false,
        };
        let mut code = 0;
        while code < LOW_CODES {
            if code < HIGH_CODES {
                tables.offsets[0][code] = of_base(code, false);
            }
            tables.offsets[1][code] = of_base(code, true);
            code += 1;
        }
        let mut i = 0;
        while i < 10 {
            // Lane 8 has none of the old offsets: its bytes are zeros.
            let lanes: [u8; 4] = match TURNS[i] {
                0 => [0, 1, 2, 3],
                1 => [1, 0, 2, 3],
                2 => [2, 0, 1, 3],
                3 => [3, 0, 1, 2],
                _ => [0x20, 0, 1, 2],
            };
            let mut b = 0;
            while b < 16 {
                tables.turns[i][b] = 4 * lanes[b / 4] + b as u8 % 4;
                b += 1;
            }
            i += 1;
        }
        tables
    }

    /// Forgets the tables: those of the next chunk do not follow from them.
    pub(super) fn forget(&mut self) {
        self.known = false;
    }

    /// Makes a table. `slots` adds up to [`STATES`], for codes it has.
    fn set(&mut self, table: usize, slots: &[u16; ROOM]) {
        let values = &VALUES[row_of(table, self.low)];
        // The states of a symbol take the states before them in order, in runs of a power of two
        // that the bits tell apart.
        let mut next = *slots;
        let entries = &mut self.entries[table];
        spread(slots, |state, s| {
            let [raw, value] = values[s];
            entries[state] = [STEPS[usize::from(next[s]) % (2 * STATES)] + raw, value];
            next[s] += 1;
        });
    }

    /// Reads the tables of a block from the front of `src`. Returns how many bytes they took.
    pub(super) fn read(&mut self, src: &[u8]) -> Option<usize> {
        let known = core::mem::replace(&mut self.known, false);
        let &first = src.first()?;
        let more = if first & MORE != 0 { *src.get(1)? } else { 4 | 4 << 3 };
        let sources = [first & 3, first >> 2 & 3, first >> 4 & 3, more & 7, more >> 3];
        let low = first & LOW != 0;
        // The last table of offsets must be for the same codes.
        if sources[AGAIN..].iter().any(|&source| source > 4) || sources[OFFSETS] == 3 && low != self.low {
            return None;
        }
        self.low = low;
        let mut at = 1 + usize::from(first & MORE != 0);
        for (table, source) in sources.into_iter().enumerate() {
            match source {
                0 => self.set(table, &DEFAULT[row_of(table, low)]),
                1 => {
                    let mut slots = [0; ROOM];
                    let codes = CODES[row_of(table, low)];
                    *slots[..codes].get_mut(usize::from(*src.get(at)?))? = STATES as u16;
                    at += 1;
                    self.set(table, &slots);
                }
                3 if !known => return None,
                _ => {}
            }
        }
        if sources.contains(&2) {
            let mut bits = Bits::new(src.get(at..)?);
            let rows = Rows::<true>::new(&mut bits)?;
            for table in (0..TABLES).filter(|&table| sources[table] == 2) {
                let log = MIN_LOG + bits.take(3);
                let mut slots = [0u16; ROOM + 16];
                // A number comes up to ten times, and only zeros more often.
                let used = rows.read(&mut bits, CODES[row_of(table, low)], |code, _, n| {
                    slots[code % ROOM..][..16].fill(n);
                })?;
                slots[used..][..16].fill(0);
                let slots = slots.first_chunk::<ROOM>()?;
                let sum: u32 = slots.iter().map(|&n| u32::from(n)).sum();
                if log > LOG || sum != 1 << log {
                    return None;
                }
                self.set(table, &slots.map(|n| n << (LOG - log)));
            }
            at += bits.finish()?;
        }
        for table in (AGAIN..TABLES).filter(|&table| sources[table] == 4) {
            match sources[table - AGAIN] {
                0 => self.set(table, &DEFAULT[table]),
                3 => {}
                _ => self.entries[table] = self.entries[table - AGAIN],
            }
        }
        self.known = true;
        Some(at)
    }
}

/// What the sequences of a block work on.
pub(super) struct Job<'a> {
    /// The bits take `bits` of it. What follows them can be read, but means nothing.
    pub(super) src: &'a [u8],
    pub(super) bits: core::ops::Range<usize>,
    /// The literals, and at least 64 bytes more than the sequences make.
    pub(super) lits: &'a [u8],
    /// The output, `room` bytes, the first `span.start` of them made before.
    pub(super) dst: *mut u8,
    pub(super) room: usize,
    /// What the sequences make of it.
    pub(super) span: core::ops::Range<usize>,
}

/// Where a decoder is.
struct At {
    /// The next bit of the input.
    pos: usize,
    /// Those of the lengths, and that of the offset after `offset`.
    states: [usize; 3],
    /// Of the next sequence: its offset when that is a new one, and the value of its entry.
    offset: [u32; 2],
    reps: [u32; 4],
    lit: usize,
    out: usize,
}

impl At {
    /// Where the sequences start whose bits are `src[bits]`. They make what comes after `out` bytes.
    /// `None` when no bit is set in the first byte.
    fn new(
        tables: &SeqTables,
        src: &[u8],
        bits: &core::ops::Range<usize>,
        out: usize,
        reps: [u32; 4],
    ) -> Option<Self> {
        // The states start behind the lowest bit that is set.
        let first = word_at(src, bits.start);
        let skip = first.trailing_zeros();
        if skip > 7 {
            return None;
        }
        let state = |i: u32| (first >> (skip + 1 + i * LOG)) as usize % STATES;
        let mut at = Self {
            pos: 8 * bits.start + (skip + 1 + 3 * LOG) as usize,
            states: [state(0), state(1), state(2)],
            offset: [0; 2],
            reps,
            lit: 0,
            out,
        };
        at.read_offset(tables, src);
        Some(at)
    }

    /// The next `n` bits, 25 at most, and zeros past the end of `src`.
    fn take(&mut self, src: &[u8], n: u32) -> usize {
        let bits = word_at(src, self.pos / 8) >> (self.pos % 8);
        self.pos += n as usize;
        bits as usize & ((1 << n) - 1)
    }

    /// Reads `offset`.
    fn read_offset(&mut self, tables: &SeqTables, src: &[u8]) {
        let [entry, value] = tables.entries[OFFSETS][self.states[2]];
        self.states[2] = self.take(src, entry & 15) + (entry >> NEXT_AT) as usize;
        let raw = self.take(src, value & 31) as u32;
        let base = tables.offsets[usize::from(tables.low)][(value >> USED_AT) as usize % ROOM];
        self.offset = [(raw << if tables.low { LOW_BITS } else { 0 }) + base, value];
    }

    /// Reads a sequence: how many literals, the length of the match, and the number of its offset
    /// among the last four, or 4 for a new one. The offset is the first of `reps` then.
    fn read(&mut self, tables: &SeqTables, src: &[u8]) -> (usize, usize, u8) {
        let [new, turn] = self.offset;
        let pair = if turn >> 28 < NEW as u32 { AGAIN } else { LENGTHS };
        let [l, m] = [0, 1].map(|kind| tables.entries[pair + kind][self.states[kind]]);
        for (i, [entry, _]) in [l, m].into_iter().enumerate() {
            self.states[i] = self.take(src, entry & 15) + (entry >> NEXT_AT) as usize;
        }
        let raw = |[entry, _]: [u32; 2]| ((entry >> USED_AT) % LONG) - (entry & 15);
        let ml = m[1] as usize + self.take(src, raw(m));
        let ll = (l[1] as usize & 0xFF_FFFF) + self.take(src, raw(l));
        self.read_offset(tables, src);

        let which = TURNS[(l[1].wrapping_add(turn) >> 28) as usize];
        let off = if which == 4 { new } else { self.reps[usize::from(which)] };
        apply_rep_update(&mut self.reps, which, off);
        (ll, ml, which)
    }

    /// Whether the bits end at the byte `end`, once the last sequence is read: the encoder started
    /// there, from states of 0.
    fn is_at_end(&self, tables: &SeqTables, src: &[u8], end: usize) -> bool {
        // With the last lengths came an offset the encoder did not write. It is the one read from
        // there, and tells its state: no two states of a code lead to the same one.
        let mut there = Self { pos: 8 * end, states: [0; 3], ..*self };
        there.read_offset(tables, src);
        (self.pos, self.states, self.offset) == (there.pos, there.states, there.offset)
    }
}

/// Reads the sequences whose bits are `src[bits]`, and that make `len` bytes, without making them.
/// `each` gets how many literals, the length of the match, the number of its offset among the last
/// four or 4 for a new one, and the offset, which may be out of the output. Returns how many
/// literals they take, or `None` as [`decode`] does.
pub(super) fn walk(
    tables: &SeqTables,
    src: &[u8],
    bits: core::ops::Range<usize>,
    len: usize,
    reps: &mut [u32; 4],
    mut each: impl FnMut(usize, usize, u8, u32),
) -> Option<usize> {
    let mut at = At::new(tables, src, &bits, 0, *reps)?;
    while at.out < len {
        let (ll, ml, which) = at.read(tables, src);
        if ll + ml > len - at.out {
            return None;
        }
        each(ll, ml, which, at.reps[0]);
        at.lit += ll;
        at.out += ll + ml;
    }
    *reps = at.reps;
    at.is_at_end(tables, src, bits.end).then_some(at.lit)
}

/// Decodes the sequences of a block. Returns how many literals they took; `None` when the bits do
/// not make what they should. `reps` has the last four offsets, none of them 0.
///
/// # Safety
/// `job.dst` can be written for `job.room` bytes, where `job.span` lies, and its first
/// `job.span.start` bytes are initialized. Those of the span are when this returns `Some`.
pub(super) unsafe fn decode(
    tables: &SeqTables,
    job: &Job,
    reps: &mut [u32; 4],
    wide: bool,
) -> Option<usize> {
    let Job { src, bits, lits, room, span, .. } = job;
    assert!(tables.known && !reps.contains(&0));
    assert!(bits.end <= src.len() && span.start <= span.end && span.end <= *room);
    assert!(lits.len() >= span.len() + 64);
    let mut at = At::new(tables, src, bits, span.start, *reps)?;
    while at.out < span.end {
        // SAFETY: the same contract, and `wide` says that the processor has the instructions.
        // `careful` always makes a sequence, 3 bytes or more, or ends the block.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            let good = match (wide, tables.low) {
                (true, false) => run_wide::<false>(tables, job, &mut at),
                (true, true) => run_wide::<true>(tables, job, &mut at),
                (false, false) => run::<Plain, false>(tables, job, &mut at),
                (false, true) => run::<Plain, true>(tables, job, &mut at),
            };
            #[cfg(not(target_arch = "x86_64"))]
            let good = {
                let _ = wide;
                if tables.low {
                    run::<Plain, true>(tables, job, &mut at)
                } else {
                    run::<Plain, false>(tables, job, &mut at)
                }
            };
            if !good || at.out < span.end && !careful(tables, job, &mut at) {
                return None;
            }
        }
    }
    *reps = at.reps;
    (at.out == span.end && at.is_at_end(tables, src, bits.end)).then_some(at.lit)
}

/// The instructions a loop is built with.
trait Isa: Copy {
    /// The last four offsets.
    type Reps: Copy;
    /// The low `n` bits of `x`. `n` is below 64 in its 6 low bits and has no other in its low byte;
    /// those above do not count.
    ///
    /// # Safety
    /// As for all functions here, the processor has the instructions.
    unsafe fn low(x: u64, n: u32) -> u64;
    /// # Safety
    /// None but the instructions.
    unsafe fn reps(list: &[u32; 4]) -> Self::Reps;
    /// # Safety
    /// None but the instructions.
    unsafe fn list(reps: Self::Reps) -> [u32; 4];
    /// Brings the offset of a sequence to the front and returns it. `turn`: 16 times its place in
    /// `SeqTables::turns`. `new`: a new offset, or 0.
    ///
    /// # Safety
    /// `turn` is below 160.
    unsafe fn turn(reps: &mut Self::Reps, tables: *const SeqTables, turn: u32, new: u32) -> u32;
    /// # Safety
    /// 32 bytes can be read at `from` and written at `to`, and these come 32 bytes later or lie
    /// apart.
    unsafe fn copy32(from: *const u8, to: *mut u8);
    /// Copies a match from less than 32 bytes back. May write 128 bytes, or 31 more than `len`.
    ///
    /// # Safety
    /// `1 <= off < 32`, the 32 bytes before `to` are initialized, and `to` can be written as far.
    unsafe fn near(to: *mut u8, off: usize, len: usize);
}

/// AVX2, BMI and LZCNT.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Wide;
/// Whatever the build has.
#[derive(Clone, Copy)]
struct Plain;

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Isa, SeqTables, Wide};
    use core::arch::x86_64::*;

    /// How to repeat the last `off` bytes, for each `off` below 32. The low lane starts from the 16
    /// bytes `off` back, or 16 when that is nearer, the high one from the last 16.
    #[repr(C, align(32))]
    struct Near {
        /// 32 bytes of the pattern, or its `off` first ones when these are 16 or more.
        shuffles: [[u8; 32]; 32],
        /// The most whole patterns that makes, in bytes.
        steps: [u8; 32],
    }
    static NEAR: Near = {
        let mut near = Near { shuffles: [[0; 32]; 32], steps: [32; 32] };
        let mut off = 1;
        while off < 32 {
            let mut i = 0;
            while i < 32 {
                near.shuffles[off][i] = if off < 16 {
                    16 - off + i % off
                } else if i < 16 {
                    i
                } else if i < off {
                    16 + i - off
                } else {
                    0
                } as u8;
                i += 1;
            }
            near.steps[off] = if off < 16 { 32 / off * off } else { off } as u8;
            off += 1;
        }
        near
    };

    impl Isa for Wide {
        type Reps = __m128i;
        #[inline(always)]
        unsafe fn low(x: u64, n: u32) -> u64 {
            // SAFETY: the caller vouches for the instructions, here and below.
            unsafe { _bzhi_u64(x, n) }
        }
        #[inline(always)]
        unsafe fn reps(list: &[u32; 4]) -> __m128i {
            // SAFETY: 16 bytes.
            unsafe { _mm_loadu_si128(list.as_ptr().cast()) }
        }
        #[inline(always)]
        unsafe fn list(reps: __m128i) -> [u32; 4] {
            let mut list = [0; 4];
            // SAFETY: 16 bytes.
            unsafe { _mm_storeu_si128(list.as_mut_ptr().cast(), reps) };
            list
        }
        #[inline(always)]
        unsafe fn turn(reps: &mut __m128i, tables: *const SeqTables, turn: u32, new: u32) -> u32 {
            // SAFETY: `turn` is the place of one of the ten shuffles.
            unsafe {
                let turns = (&raw const (*tables).turns).cast::<u8>();
                let shuffle = _mm_load_si128(turns.add(turn as usize).cast());
                *reps = _mm_or_si128(_mm_shuffle_epi8(*reps, shuffle), _mm_cvtsi32_si128(new as i32));
                _mm_cvtsi128_si32(*reps) as u32
            }
        }
        #[inline(always)]
        unsafe fn copy32(from: *const u8, to: *mut u8) {
            // SAFETY: the caller grants the bytes.
            unsafe { _mm256_storeu_si256(to.cast(), _mm256_loadu_si256(from.cast())) }
        }
        #[inline(always)]
        unsafe fn near(to: *mut u8, off: usize, len: usize) {
            // SAFETY: the loads lie in the 32 bytes before `to`. The last of the four first stores
            // ends 128 bytes after it at most, the others 31 after `len`.
            unsafe {
                let last = _mm_loadu_si128(to.sub(16).cast());
                let first = _mm_loadu_si128(to.sub(off.max(16)).cast());
                let shuffle = _mm256_load_si256((&raw const NEAR.shuffles).cast::<__m256i>().add(off));
                let pattern = _mm256_shuffle_epi8(_mm256_set_m128i(last, first), shuffle);
                let step = usize::from(*(&raw const NEAR.steps).cast::<u8>().add(off));
                for i in 0..4 {
                    _mm256_storeu_si256(to.add(i * step).cast(), pattern);
                }
                let mut i = 4 * step;
                while i < len {
                    _mm256_storeu_si256(to.add(i).cast(), pattern);
                    i += step;
                }
            }
        }
    }
}

impl Isa for Plain {
    type Reps = [u32; 4];
    #[inline(always)]
    unsafe fn low(x: u64, n: u32) -> u64 {
        x & ((1 << (n & 63)) - 1)
    }
    #[inline(always)]
    unsafe fn reps(list: &[u32; 4]) -> [u32; 4] {
        *list
    }
    #[inline(always)]
    unsafe fn list(reps: [u32; 4]) -> [u32; 4] {
        reps
    }
    #[inline(always)]
    unsafe fn turn(reps: &mut [u32; 4], _: *const SeqTables, turn: u32, new: u32) -> u32 {
        use core::hint::select_unpredictable as either;
        // SAFETY: `turn` is below 160.
        let which = unsafe { *TURNS.get_unchecked(turn as usize / 16) };
        let [a, b, c, d] = *reps;
        let off = either(which < 2, either(which == 0, a, b), either(which == 2, c, d));
        let off = either(which == 4, new, off);
        *reps = [off, either(which == 0, b, a), either(which < 2, c, b), either(which < 3, d, c)];
        off
    }
    #[inline(always)]
    unsafe fn copy32(from: *const u8, to: *mut u8) {
        // SAFETY: the caller grants the bytes.
        unsafe {
            for i in [0, 16] {
                let bytes = from.add(i).cast::<[u8; 16]>().read_unaligned();
                to.add(i).cast::<[u8; 16]>().write_unaligned(bytes);
            }
        }
    }
    #[inline(always)]
    unsafe fn near(to: *mut u8, off: usize, len: usize) {
        // SAFETY: each byte is read after it was written, or before `to`; then come 16 at a time,
        // from as many bytes back or more. 15 are written after `len` at most.
        unsafe {
            for i in 0..16 {
                *to.add(i) = *to.add(i).sub(off);
            }
            let back = off * 16usize.div_ceil(off);
            let mut i = 16;
            while i < len {
                let bytes = to.add(i).sub(back).cast::<[u8; 16]>().read_unaligned();
                to.add(i).cast::<[u8; 16]>().write_unaligned(bytes);
                i += 16;
            }
        }
    }
}

/// # Safety
/// That of [`run`], and the processor has the instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn run_wide<const LOW: bool>(tables: &SeqTables, job: &Job, at: &mut At) -> bool {
    // SAFETY: the same contract.
    unsafe { run::<Wide, LOW>(tables, job, at) }
}

/// Decodes sequences until the block ends, or until one comes that [`careful`] must decode: at the
/// start of the output, or close to the end of the output or of the input. Returns `false` when
/// one makes no sense. `LOW`: `tables.low`.
///
/// # Safety
/// That of [`decode`]. `at` is a place in `job` that `decode` or these two functions made.
#[inline(always)]
unsafe fn run<I: Isa, const LOW: bool>(tables: &SeqTables, job: &Job, at: &mut At) -> bool {
    /// Bytes a sequence without raw bits in its lengths may write from its start.
    const SPAN: usize = LL_EXACT - 1 + 128;
    const { assert!(ML_EXACT + MIN_MATCH - 1 <= 64) };

    let end = job.span.end;
    let stop = end.min(job.room.saturating_sub(SPAN));
    // The matches of near offsets read the 32 bytes before them. The second load of a sequence
    // starts 7 bytes after the first at most.
    let Some(last_word) = job.src.len().checked_sub(16) else { return true };
    let last_pos = 8 * last_word;
    if at.out < 32 {
        return true;
    }
    let src = job.src.as_ptr();
    let dst = job.dst;
    let entries = tables.entries.as_ptr().cast::<[u32; 2]>();
    let offsets = tables.offsets[usize::from(LOW)].as_ptr();
    let (mut pos, mut out) = (at.pos, at.out);
    let [mut sl, mut sm, mut so] = at.states;
    let [mut new, mut turn] = at.offset;
    let mut good = true;
    // SAFETY: a state is below the size of its table: the least of the next ones and the bits
    // added to it never go over. The value of an offset brings one of the two pairs of tables for
    // the lengths behind it. Codes are below `ROOM`. The words lie in the input: `pos` is
    // checked. The literals used are at most as many as the bytes made, below `end` less the
    // start: 64 more can be read. The output has room for what a short sequence writes, by
    // `stop`, and it is checked for a long one. Offsets are 1 or more, as a new one has a base,
    // and lie in the output: that is checked. All bytes read were written: 32 of them come 32
    // bytes earlier, and `near` has as many before it.
    unsafe {
        let mut reps = I::reps(&at.reps);
        let mut lits = job.lits.as_ptr().add(at.lit);
        let word = |pos: usize| {
            u64::from_le_bytes(src.add(pos >> 3).cast::<[u8; 8]>().read_unaligned()) >> (pos & 7)
        };
        let lengths = |value: u32| entries.byte_add((value >> TABLES_AT) as usize & TO_AGAIN);
        let next = |bits: u64, entry: u64| (I::low(bits, entry as u32) + (entry >> NEXT_AT)) as usize;
        // The offset in `bits` that has this value in its entry.
        let offset = |bits: u64, value: u32| {
            let raw = I::low(bits, value) as u32;
            let base = *offsets.add((value >> USED_AT) as usize % ROOM);
            (if LOW { raw << LOW_BITS } else { raw }) + base
        };
        let mut row = lengths(turn);
        while out < stop && pos <= last_pos {
            let (l, m, o) = (row.add(sl), row.add(STATES + sm), entries.add(OFFSETS * STATES + so));
            let (l0, m0, o0) = (u64::from((*l)[0]), u64::from((*m)[0]), u64::from((*o)[0]));
            let two = l0 + m0;
            let sum = two + o0;
            let used = (sum >> USED_AT) as usize & 255;
            let bits = word(pos);
            let (l1, m1, o1) = ((*l)[1], (*m)[1], (*o)[1]);
            let place = l1.wrapping_add(turn) >> 24;
            sl = next(bits, l0);
            sm = next(bits >> (l0 & 63), m0);
            if used < LONG as usize {
                let off = I::turn(&mut reps, tables, place, new) as usize;
                so = next(bits >> (two & 63), o0);
                new = offset(bits >> (sum & 63), o1);
                turn = o1;
                row = lengths(o1);
                pos += used;
                let (ll, ml) = (l1 as usize & 0xFF_FFFF, m1 as usize);
                I::copy32(lits, dst.add(out));
                lits = lits.add(ll);
                out += ll;
                if off > out {
                    good = false;
                    break;
                }
                let to = dst.add(out);
                if off >= 32 {
                    let from = to.sub(off);
                    I::copy32(from, to);
                    if ml > 32 {
                        I::copy32(from.add(32), to.add(32));
                    }
                } else {
                    I::near(to, off, ml);
                }
                out += ml;
                continue;
            }

            // Raw bits for one length or both, before those of the offset.
            let raw = |entry: u64| (entry >> USED_AT) as u32 % LONG - (entry & 15) as u32;
            let (ll_bits, ml_bits) = (raw(l0), raw(m0));
            let first = (two & 31) as u32;
            let ml = m1 as usize + I::low(bits >> first, ml_bits) as usize;
            let ll = (l1 as usize & 0xFF_FFFF) + I::low(bits >> (first + ml_bits), ll_bits) as usize;
            let off = I::turn(&mut reps, tables, place, new) as usize;
            if ll + ml > end - out || off > out + ll {
                return false;
            }
            pos += (first + ml_bits + ll_bits) as usize;
            let bits = word(pos);
            so = next(bits, o0);
            new = offset(bits >> (o0 & 15), o1);
            turn = o1;
            row = lengths(o1);
            pos += (o0 & 15) as usize + (o1 & 31) as usize;
            if ll + ml + 128 > job.room - out {
                // A long sequence at the end needs an exact copy. Finish it here so
                // the loop need not keep the previous states for a retry by `careful`.
                let to = dst.add(out);
                to.copy_from_nonoverlapping(lits, ll);
                for i in ll..ll + ml {
                    *to.add(i) = *to.add(i).sub(off);
                }
                lits = lits.add(ll);
                out += ll + ml;
                break;
            }
            let mut i = 0;
            loop {
                I::copy32(lits.add(i), dst.add(out + i));
                I::copy32(lits.add(i + 32), dst.add(out + i + 32));
                i += 64;
                if i >= ll {
                    break;
                }
            }
            lits = lits.add(ll);
            out += ll;
            let to = dst.add(out);
            if off >= 32 {
                let from = to.sub(off);
                let mut i = 0;
                loop {
                    for k in 0..4 {
                        I::copy32(from.add(i + 32 * k), to.add(i + 32 * k));
                    }
                    i += 128;
                    if i >= ml {
                        break;
                    }
                }
            } else {
                I::near(to, off, ml);
            }
            out += ml;
        }
        at.lit = lits.offset_from_unsigned(job.lits.as_ptr());
        at.reps = I::list(reps);
    }
    at.pos = pos;
    at.out = out;
    at.states = [sl, sm, so];
    at.offset = [new, turn];
    good
}

/// Decodes one sequence, byte by byte. Returns `false` when it makes no sense.
///
/// # Safety
/// As for [`run`], with `at.out < job.span.end`.
#[cold]
#[inline(never)]
unsafe fn careful(tables: &SeqTables, job: &Job, at: &mut At) -> bool {
    let (ll, ml, _) = at.read(tables, job.src);
    let off = at.reps[0] as usize;
    if ll + ml > job.span.end - at.out || off > at.out + ll || off == 0 {
        return false;
    }
    let lits = &job.lits[at.lit..at.lit + ll];
    // SAFETY: the sequence lies in the span, and its offset in what is made before the match.
    unsafe {
        let to = job.dst.add(at.out);
        to.copy_from_nonoverlapping(lits.as_ptr(), ll);
        for i in ll..ll + ml {
            *to.add(i) = *to.add(i).sub(off);
        }
    }
    at.lit += ll;
    at.out += ll + ml;
    true
}

#[cfg(test)]
pub(super) mod probe {
    //! What the tests see of the codes.
    use super::*;

    /// Another way to code `seqs`: each table from any of the sources that can code its symbols.
    /// `pick(n)` gives a number below `n`.
    pub fn any_plan(coder: &SeqCoder, seqs: &[Packed], mut pick: impl FnMut(usize) -> usize) -> SeqPlan {
        let counts = SeqCoder::counts(seqs);
        let mut plan = coder.plan(seqs);
        plan.low = pick(2) == 1;
        for table in 0..TABLES {
            let row = row_of(table, plan.low);
            let choice = |source, costs| Choice { source, bits: 0, slots: [0; ROOM], log: LOG, costs };
            let mut choices = vec![choice(Source::Default, coder.default_costs[row])];
            if coder.known && (table != OFFSETS || plan.low == coder.low) {
                choices.push(choice(Source::Last, coder.costs[table]));
            }
            // New ones for these symbols, or for those of all lengths of the kind.
            let mut all = counts[row];
            if table < OFFSETS {
                all.iter_mut().zip(&counts[row + AGAIN]).for_each(|(all, again)| *all += again);
            }
            for counts in [counts[row], all] {
                if counts.iter().any(|&c| c != 0) {
                    choices.push(SeqCoder::new_table(row, &counts));
                }
            }
            if table >= AGAIN {
                let first = &plan.tables[table - AGAIN];
                let costs = match first.source {
                    Source::Default => coder.default_costs[row],
                    Source::Last => coder.costs[table],
                    _ => first.costs,
                };
                choices.push(choice(Source::Same, costs));
            }
            choices.retain(|choice| total(&counts[row], &choice.costs).is_some());
            plan.tables[table] = choices.swap_remove(pick(choices.len()));
        }
        plan
    }

    /// Every length and offset has a code that gives it back, and no code is left out.
    #[test]
    fn codes_cover_every_value() {
        for (codes, of, last) in [
            (&LL[..], ll_code as fn(u32) -> u8, MAX_BLOCK - 1),
            (&ML[..], ml_code as fn(u32) -> u8, MAX_BLOCK - MIN_MATCH),
        ] {
            let mut seen = 0;
            for v in 0..=last as u32 {
                let code = usize::from(of(v));
                let Code { base, bits } = codes[code];
                assert!(base <= v && v - base < 1 << bits, "{v}: code {code}");
                assert!(code == seen || code == seen + 1);
                seen = code;
            }
            assert_eq!(seen, codes.len() - 1);
        }
        for low in [false, true] {
            let mut seen = [false; ROOM];
            let near = 1..5000;
            let far = (12..=27).flat_map(|bits| (0..64).map(move |i| (1u32 << bits) - 32 + i));
            let mid = (12..27).flat_map(|bits| (0..64).map(move |i| (3u32 << (bits - 1)) - 32 + i));
            for off in near.chain(far).chain(mid).filter(|off| (1..=FAR).contains(off)) {
                let [_, _, of] = Packed(Packed::new_offset(off)).codes();
                let code = usize::from(KINDS[usize::from(low)][usize::from(of)]);
                let raw = (off - 1) >> if low { LOW_BITS } else { 0 } & ((1 << of_bits(code, low)) - 1);
                let back = of_base(code, low) + (raw << if low { LOW_BITS } else { 0 });
                assert_eq!(back, off, "code {code}");
                seen[code] = true;
            }
            let codes = if low { LOW_CODES } else { HIGH_CODES };
            assert!(seen[NEW..codes].iter().all(|&seen| seen) && !seen[codes..].contains(&true));
        }
    }
}
