//! The sequences section of a compressed block (RFC 8878
//! section 3.1.1.3.2) and sequence execution (section 3.1.1.4).
//!
//! [`SequenceTables::read_header_on`] parses the sequence count and the three
//! table descriptions, updating the tables that `Repeat_Mode` reuses.
//! [`SequenceTables::execute`] then decodes the interleaved bitstream and
//! executes every sequence as soon as it is decoded: literals are copied to
//! the output, followed by a match copied from the frame's history.
//!
//! Matches may reach before the frame into a dictionary's content, which is
//! kept apart from the output, as the reference's `extDict` segment: such
//! sequences take the cold exact path, so frames without a dictionary run
//! the same loop as before.
//!
//! The loop is the reference's `ZSTD_decompressSequences_body`: each table
//! row carries its baseline and extra-bit count ([`SeqRow`]), the container
//! is refilled once per sequence and once more in the middle when the
//! sequence's extra bits could exhaust it, and sequences with room to spare
//! in both buffers are executed with wildcopies. Any other sequence leaves
//! the loop for a cold path that appends it to an output that can append,
//! zeroes more room for it in an output that grows, or executes it exactly,
//! and then resumes the loop.

use alloc::boxed::Box;

use fearless_simd::Simd;

use super::BlockError;
use super::ahead::prefetch_write;
use super::bits::BitContainer;
use super::block::Target;
use super::copy::{
    INDEX_LIMIT, MatchCopy, WILDCOPY_OVERLENGTH, copy_short, exact_match, idx, wildcopy_literals,
    wildcopy_match,
};
use super::dictionary::DecoderEntropy;
use super::fse::{
    SEQ_SYMBOLS, SEQ_TABLE_LOG_MAX, SEQ_TABLE_SIZE, SeqRow, SeqTable, read_distribution, seq_row,
};
use super::literals::{Literals, encoding_type};
use crate::decompressor::{DecodeLimits, InvalidDataKind};
use crate::shared::format::{
    BLOCK_SIZE_MAX, EncodingType, LL_BITS, LL_DEFAULT_NORM, LL_DEFAULT_NORM_LOG, LL_FSE_LOG,
    LONG_NB_SEQ, MAX_LL, MAX_ML, MAX_OFF, MAX_SEQ, MIN_MATCH, ML_BITS, ML_DEFAULT_NORM,
    ML_DEFAULT_NORM_LOG, ML_FSE_LOG, OF_DEFAULT_NORM, OF_DEFAULT_NORM_LOG, OFF_FSE_LOG, REP_NUM,
};

/// Baselines of a length code alphabet: each code starts where the range of
/// the previous one, `1 << extra_bits` values wide, ends.
const fn baselines<const N: usize>(bits: &[u8; N], first: u32) -> [u32; N] {
    let mut base = [0u32; N];
    let mut value = first;
    let mut code = 0;
    while code < N {
        base[code] = value;
        value += 1 << bits[code];
        code += 1;
    }
    base
}

/// Literal length baselines per code.
const LL_BASE: [u32; MAX_LL as usize + 1] = baselines(&LL_BITS, 0);
/// Match length baselines per code.
const ML_BASE: [u32; MAX_ML as usize + 1] = baselines(&ML_BITS, MIN_MATCH as u32);
/// Offset code `n` reads `n` extra bits.
const OF_BITS: [u8; MAX_OFF as usize + 1] = {
    let mut bits = [0u8; MAX_OFF as usize + 1];
    let mut code = 0;
    while code < bits.len() {
        bits[code] = code as u8;
        code += 1;
    }
    bits
};
/// Offset baselines per code: `(1 << n) - 3` folds the three repeat codes
/// of an offset value into the offset; codes 0 and 1 select repeat offsets
/// and keep the reference's values.
const OF_BASE: [u32; MAX_OFF as usize + 1] = {
    let mut base = [0u32; MAX_OFF as usize + 1];
    base[1] = 1;
    let mut code = 2;
    while code < base.len() {
        base[code] = (1u32 << code) - 3;
        code += 1;
    }
    base
};

// Every sequence symbol fits the `u8` symbols of an FSE table, and every
// table fits a `SeqTable`.
const _: () = assert!(MAX_LL <= MAX_SEQ && MAX_ML <= MAX_SEQ && MAX_OFF <= MAX_SEQ);
const _: () = assert!(
    LL_FSE_LOG <= SEQ_TABLE_LOG_MAX
        && ML_FSE_LOG <= SEQ_TABLE_LOG_MAX
        && OFF_FSE_LOG <= SEQ_TABLE_LOG_MAX
);

// The output is indexed with 32-bit masks (`copy::idx`): a block's offsets
// reach at most a window back, windows are at most `UNBOUNDED_WINDOW_SIZE`
// bytes, and a sequence's lengths come from baselines plus at most 16 extra
// bits, so every index stays below `INDEX_LIMIT`.
const _: () =
    assert!(DecodeLimits::UNBOUNDED_WINDOW_SIZE + 8 * (BLOCK_SIZE_MAX as u64) < INDEX_LIMIT as u64);
const _: () = assert!(
    LL_BASE[MAX_LL as usize] < (1 << 17)
        && ML_BASE[MAX_ML as usize] < (1 << 17)
        && LL_BITS[MAX_LL as usize] <= 16
        && ML_BITS[MAX_ML as usize] <= 16
);

/// Shortest sequence that [`SequenceTables::execute`] appends to an output
/// that can append rather than zeroing room for it first.
const APPEND_MIN: usize = 1024;

/// Most extra bits a sequence can read between two refills without
/// exhausting the container, given the state bits that follow: the
/// reference's `64 - 7 - (LLFSELog + MLFSELog + OffFSELog)`.
const MID_RELOAD_THRESHOLD: u32 = 64 - 7 - (LL_FSE_LOG + ML_FSE_LOG + OFF_FSE_LOG);

/// A table's immutable rows and initial-state width, whether its storage is
/// static, owned by this decoder, or borrowed from a dictionary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TableView<'a> {
    rows: &'a [SeqRow; SEQ_TABLE_SIZE],
    log: u32,
}

impl<'a> From<&'a SeqTable> for TableView<'a> {
    fn from(table: &'a SeqTable) -> Self {
        Self {
            rows: table.rows(),
            log: table.log(),
        }
    }
}

static LL_PREDEFINED: [SeqRow; SEQ_TABLE_SIZE] =
    SeqTable::predefined_rows(&LL_DEFAULT_NORM, LL_DEFAULT_NORM_LOG, &LL_BASE, &LL_BITS);
static OF_PREDEFINED: [SeqRow; SEQ_TABLE_SIZE] =
    SeqTable::predefined_rows(&OF_DEFAULT_NORM, OF_DEFAULT_NORM_LOG, &OF_BASE, &OF_BITS);
static ML_PREDEFINED: [SeqRow; SEQ_TABLE_SIZE] =
    SeqTable::predefined_rows(&ML_DEFAULT_NORM, ML_DEFAULT_NORM_LOG, &ML_BASE, &ML_BITS);

static LL_SYMBOL_ROWS: [SeqRow; SEQ_SYMBOLS] = SeqTable::symbol_rows(&LL_BASE, &LL_BITS);
static OF_SYMBOL_ROWS: [SeqRow; SEQ_SYMBOLS] = SeqTable::symbol_rows(&OF_BASE, &OF_BITS);
static ML_SYMBOL_ROWS: [SeqRow; SEQ_SYMBOLS] = SeqTable::symbol_rows(&ML_BASE, &ML_BITS);

/// Static description of one symbol type's tables.
#[derive(Clone, Copy, Debug)]
struct SymbolKind {
    max_symbol: u32,
    max_log: u32,
    predefined: TableView<'static>,
    symbol_rows: &'static [SeqRow; SEQ_SYMBOLS],
}

const LITERAL_LENGTHS: SymbolKind = SymbolKind {
    max_symbol: MAX_LL,
    max_log: LL_FSE_LOG,
    predefined: TableView {
        rows: &LL_PREDEFINED,
        log: LL_DEFAULT_NORM_LOG,
    },
    symbol_rows: &LL_SYMBOL_ROWS,
};
const OFFSETS: SymbolKind = SymbolKind {
    max_symbol: MAX_OFF,
    max_log: OFF_FSE_LOG,
    predefined: TableView {
        rows: &OF_PREDEFINED,
        log: OF_DEFAULT_NORM_LOG,
    },
    symbol_rows: &OF_SYMBOL_ROWS,
};
const MATCH_LENGTHS: SymbolKind = SymbolKind {
    max_symbol: MAX_ML,
    max_log: ML_FSE_LOG,
    predefined: TableView {
        rows: &ML_PREDEFINED,
        log: ML_DEFAULT_NORM_LOG,
    },
    symbol_rows: &ML_SYMBOL_ROWS,
};

/// Where the history a block may reference starts, its limits, and the
/// dictionary the frame inherits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockContext<'a> {
    /// Index in the output of the frame's first retained byte.
    pub(crate) history_start: usize,
    /// The frame's window size: the largest permitted offset.
    pub(crate) window: u64,
    /// Largest regenerated block size.
    pub(crate) block_max: usize,
    /// Dictionary content that precedes the frame's first byte, which is
    /// then at `history_start`; empty when the block may not reference
    /// one. Offsets reaching into it are not limited by the window.
    pub(crate) dictionary: &'a [u8],
    /// The dictionary's entropy tables, which repeat modes use until the
    /// frame replaces them.
    pub(crate) entropy: Option<&'a DecoderEntropy>,
}

/// What a [`TableSlot`] currently holds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum SlotContent {
    /// Nothing `Repeat_Mode` may reuse.
    #[default]
    Empty,
    /// The predefined distribution, kept while no other table replaces it.
    Predefined,
    /// An RLE or a described distribution.
    Custom,
    /// The dictionary's table, inherited at the frame start; the slot's
    /// own table is not used.
    Dictionary,
}

/// One symbol type's table. Predefined modes borrow static rows; custom
/// tables are allocated on first use and rebuilt in place.
#[derive(Debug, Default)]
struct TableSlot {
    table: Option<Box<SeqTable>>,
    content: SlotContent,
}

impl TableSlot {
    /// The table to rebuild, allocating it on first use.
    fn table_mut(&mut self) -> &mut SeqTable {
        self.table.get_or_insert_with(Box::default)
    }

    /// Replaces the table as `mode` asks, returning the description's size.
    fn update_on<S: Simd>(
        &mut self,
        simd: S,
        mode: EncodingType,
        kind: SymbolKind,
        src: &[u8],
    ) -> Result<usize, InvalidDataKind> {
        match mode {
            EncodingType::Basic => {
                self.content = SlotContent::Predefined;
                Ok(0)
            }
            EncodingType::Rle => {
                let &symbol = src.first().ok_or(InvalidDataKind::SequencesSection)?;
                if u32::from(symbol) > kind.max_symbol {
                    return Err(InvalidDataKind::SequencesSection);
                }
                let symbol = usize::from(symbol);
                let row = kind.symbol_rows[symbol];
                self.table_mut()
                    .fill_rle(row.base(), row.extra_bits() as u8);
                self.content = SlotContent::Custom;
                Ok(1)
            }
            EncodingType::Compressed => {
                let used = fill_described_on(self.table_mut(), simd, kind, src)?;
                self.content = SlotContent::Custom;
                Ok(used)
            }
            EncodingType::Repeat => {
                if self.content == SlotContent::Empty {
                    return Err(InvalidDataKind::SequencesSection);
                }
                Ok(0)
            }
        }
    }

    /// The table `Repeat_Mode` and execution use, if any; `dictionary` is
    /// the dictionary's table of the same symbol type.
    fn get<'a>(
        &'a self,
        predefined: TableView<'static>,
        dictionary: Option<&'a SeqTable>,
    ) -> Option<TableView<'a>> {
        match self.content {
            SlotContent::Empty => None,
            SlotContent::Dictionary => dictionary.map(TableView::from),
            SlotContent::Predefined => Some(predefined),
            SlotContent::Custom => self.table.as_deref().map(TableView::from),
        }
    }

    /// Heap bytes the slot holds.
    fn retained_bytes(&self) -> usize {
        self.table
            .as_ref()
            .map_or(0, |table| table.retained_bytes())
    }
}

/// Rebuilds `table` from the FSE table description at the start of `src`,
/// returning the description's size: `FSE_readNCount` and the accuracy
/// limit of `ZSTD_buildSeqTable` and `ZSTD_loadDEntropy`.
fn fill_described(
    table: &mut SeqTable,
    kind: SymbolKind,
    src: &[u8],
) -> Result<usize, InvalidDataKind> {
    // Dictionary parsing happens outside a codec's block dispatch. Select
    // once for this table; the hot block path passes its existing token.
    fearless_simd::dispatch!(crate::Backend::default().0, simd =>
        fill_described_on(table, simd, kind, src)
    )
}

fn fill_described_on<S: Simd>(
    table: &mut SeqTable,
    simd: S,
    kind: SymbolKind,
    src: &[u8],
) -> Result<usize, InvalidDataKind> {
    let (distribution, used) = read_distribution(src, kind.max_symbol)?;
    if distribution.table_log > kind.max_log {
        return Err(InvalidDataKind::FseTable);
    }
    table.fill_rows_on(
        simd,
        distribution.counts(),
        distribution.table_log,
        kind.symbol_rows,
    );
    Ok(used)
}

/// Reads `Number_of_Sequences` at the start of a sequences section,
/// returning the count and the field's size in bytes.
fn sequence_count(src: &[u8]) -> Result<(usize, usize), InvalidDataKind> {
    let invalid = InvalidDataKind::SequencesSection;
    let &first = src.first().ok_or(invalid)?;
    if first < 128 {
        return Ok((usize::from(first), 1));
    }
    if first < 255 {
        let &second = src.get(1).ok_or(invalid)?;
        return Ok((((usize::from(first) - 0x80) << 8) + usize::from(second), 2));
    }
    let bytes = src.get(1..3).ok_or(invalid)?;
    let value = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    Ok((value + LONG_NB_SEQ, 3))
}

/// The three sequence symbol types.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SymbolType {
    /// Literal lengths.
    LiteralLengths,
    /// Offset codes.
    Offsets,
    /// Match lengths.
    MatchLengths,
}

/// Reads the FSE table description of `symbol` at the start of `src`, as
/// a Zstandard-format dictionary stores it, returning the table and the
/// description's size.
pub(crate) fn read_table(
    symbol: SymbolType,
    src: &[u8],
) -> Result<(SeqTable, usize), InvalidDataKind> {
    let kind = match symbol {
        SymbolType::LiteralLengths => LITERAL_LENGTHS,
        SymbolType::Offsets => OFFSETS,
        SymbolType::MatchLengths => MATCH_LENGTHS,
    };
    let mut table = SeqTable::default();
    let used = fill_described(&mut table, kind, src)?;
    Ok((table, used))
}

/// The decoding tables `Repeat_Mode` refers to, per frame.
#[derive(Debug, Default)]
pub(crate) struct SequenceTables {
    literal_lengths: TableSlot,
    offsets: TableSlot,
    match_lengths: TableSlot,
}

/// A block's sequences: how many, their bitstream, and the literals they
/// copy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SequenceSection<'a> {
    /// Number of sequences.
    pub(crate) count: usize,
    /// The interleaved FSE bitstream.
    pub(crate) stream: &'a [u8],
    /// The block's literals.
    pub(crate) literals: Literals<'a>,
}

/// One decoded sequence.
#[derive(Clone, Copy, Debug, Default)]
struct Sequence {
    literal_length: u32,
    match_length: u32,
    offset: u32,
}

/// Sequences decoded one at a time after [`Executor::run_stretch`]
/// declined one, before the next stretch: the ones that reach into a
/// dictionary come together, and each would end a stretch at once.
const STRETCH_PAUSE: usize = 8;

/// The fewest sequences before a block's last one that are decoded as a
/// stretch ([`Executor::run_stretch`]); fewer do not repay its call.
const STRETCH_MIN: usize = 16;

/// The decoding half of the sequence loop: the bitstream, the three FSE
/// states and the repeat offsets.
struct SequenceDecoder<'a> {
    bits: BitContainer,
    /// Literal length, offset and match length states.
    states: [usize; 3],
    repeat: [u32; REP_NUM],
    /// Literal length, offset and match length rows.
    rows: [&'a [SeqRow; SEQ_TABLE_SIZE]; 3],
    stream: &'a [u8],
}

impl SequenceDecoder<'_> {
    /// Decodes the next sequence; the states advance unless it is the
    /// block's `last`. Fails on a repeat offset of zero.
    #[inline(always)]
    fn decode(&mut self, last: bool) -> Result<Sequence, InvalidDataKind> {
        let mut current = current_rows(self.rows, self.states);
        decode_sequence(
            &mut self.bits,
            (&mut current, &mut self.states),
            &mut self.repeat,
            self.rows,
            self.stream,
            last,
        )
    }
}

/// The rows the `states` stand on, literal length, offset and match
/// length.
#[inline(always)]
fn current_rows(rows: [&[SeqRow; SEQ_TABLE_SIZE]; 3], states: [usize; 3]) -> [&SeqRow; 3] {
    [
        seq_row(rows[0], states[0]),
        seq_row(rows[1], states[1]),
        seq_row(rows[2], states[2]),
    ]
}

/// The states whose rows `current` are: each row's index in its table.
#[inline(always)]
fn states_of(rows: [&[SeqRow; SEQ_TABLE_SIZE]; 3], current: [&SeqRow; 3]) -> [usize; 3] {
    let index = |table: &[SeqRow; SEQ_TABLE_SIZE], row: &SeqRow| {
        let offset = ::core::ptr::from_ref(row)
            .addr()
            .wrapping_sub(table.as_ptr().addr());
        (offset / size_of::<SeqRow>()) & (SEQ_TABLE_SIZE - 1)
    };
    [
        index(rows[0], current[0]),
        index(rows[1], current[1]),
        index(rows[2], current[2]),
    ]
}

/// Decodes the next sequence, the reference's `ZSTD_decodeSequence`, from
/// the rows `state.0`, which a loop carries from one sequence to the next
/// in place of the states: a row is one pointer where a state and its
/// table are two, and the table is then read once, for the next row. The
/// states `state.1` follow, for whoever goes on from them.
/// The block's `last` sequence leaves the states alone. The refills hold
/// no call ([`BitContainer::reload_in_line`]). Fails on a repeat offset of
/// zero.
#[inline(always)]
fn decode_sequence<'t>(
    bits: &mut BitContainer,
    state: (&mut [&'t SeqRow; 3], &mut [usize; 3]),
    repeat: &mut [u32; REP_NUM],
    rows: [&'t [SeqRow; SEQ_TABLE_SIZE]; 3],
    stream: &[u8],
    last: bool,
) -> Result<Sequence, InvalidDataKind> {
    let (current, states) = state;
    let [ll_row, of_row, ml_row] = *current;

    let of_bits = of_row.extra_bits();
    let offset = if of_bits > 1 {
        let offset = of_row.base().wrapping_add(bits.read(of_bits) as u32);
        *repeat = [offset, repeat[0], repeat[1]];
        offset
    } else {
        let ll_zero = ll_row.base() == 0;
        if of_bits == 0 {
            if ll_zero {
                repeat.swap(0, 1);
            }
            repeat[0]
        } else {
            let index = 1 + usize::from(ll_zero) + bits.read(1) as usize;
            let offset = if index == REP_NUM {
                repeat[0].wrapping_sub(1)
            } else {
                repeat[index]
            };
            if offset == 0 {
                return Err(InvalidDataKind::Offset);
            }
            if index != 1 {
                repeat[2] = repeat[1];
            }
            repeat[1] = repeat[0];
            repeat[0] = offset;
            offset
        }
    };
    let ml_bits = ml_row.extra_bits();
    let mut match_length = ml_row.base();
    if ml_bits != 0 {
        match_length = match_length.wrapping_add(bits.read(ml_bits) as u32);
    }
    let ll_bits = ll_row.extra_bits();
    if ll_bits + ml_bits + of_bits > MID_RELOAD_THRESHOLD {
        bits.reload_in_line(stream);
    }
    let mut literal_length = ll_row.base();
    if ll_bits != 0 {
        literal_length = literal_length.wrapping_add(bits.read(ll_bits) as u32);
    }
    if !last {
        // The format's order: literal length, match length, offset.
        let ll_state = ll_row.next_state() + bits.read(ll_row.nb_bits()) as usize;
        let ml_state = ml_row.next_state() + bits.read(ml_row.nb_bits()) as usize;
        let of_state = of_row.next_state() + bits.read(of_row.nb_bits()) as usize;
        *states = [ll_state, of_state, ml_state];
        *current = current_rows(rows, *states);
        bits.reload_in_line(stream);
    }
    Ok(Sequence {
        literal_length,
        match_length,
        offset,
    })
}

/// The executing half of the sequence loop: literals and matches copied
/// into the output, the reference's `ZSTD_execSequence`.
///
/// With `GROW`, the output may grow: a sequence the wildcopies cannot
/// execute stops the loop for the caller's cold path. Without it, such a
/// sequence is executed exactly in place, as the reference does, and the
/// loop runs to the end.
///
/// With `AHEAD`, each sequence also prefetches for writing a block's
/// maximum past its end ([`prefetch_write`]): the caller sets it while
/// the next block's whole room lies in the output, so the hint stays
/// inside it. It is a parameter of the type rather than a field so that
/// the loop keeps a constant distance and no value to hold.
struct Executor<'a, 'b, const GROW: bool, const AHEAD: bool> {
    /// The output, from the lowest byte a match may reach, cut to the
    /// block's maximum and the overlength.
    out: &'a mut [u8],
    op: usize,
    /// The literals and exactly their slack.
    lits: &'b [u8],
    lp: usize,
    block_limit: usize,
    window: usize,
    /// Dictionary content before the output's first byte, read only by the
    /// exact path.
    dictionary: &'b [u8],
}

impl<const GROW: bool, const AHEAD: bool> Executor<'_, '_, GROW, AHEAD> {
    /// Executes `pending`, then decodes and executes the `left` sequences
    /// before the last one, and the last one unless `last` was taken,
    /// until one stops the loop; that sequence is returned unexecuted.
    #[inline(always)]
    fn run<S: Simd>(
        &mut self,
        simd: S,
        copy: MatchCopy,
        decoder: &mut SequenceDecoder<'_>,
        left: &mut usize,
        last: &mut bool,
        pending: Option<Sequence>,
    ) -> Result<Option<Sequence>, BlockError> {
        if let Some(sequence) = pending
            && !self.execute_here(simd, copy, sequence)?
        {
            return Ok(Some(sequence));
        }
        // Sequences to decode one at a time before the next stretch.
        let mut wait = 0usize;
        // The last sequence leaves the states alone; peeling it keeps that
        // test out of the loop.
        while *left != 0 {
            if wait == 0 && *left >= STRETCH_MIN {
                // A stretch of sequences in a loop of its own.
                let Some(sequence) = self.run_stretch(simd, copy, decoder, left)? else {
                    continue;
                };
                // It declined this one, which the copies from a
                // dictionary may still take.
                if !self.execute_here(simd, copy, sequence)? {
                    return Ok(Some(sequence));
                }
                // Sequences that reach into a dictionary come together.
                wait = STRETCH_PAUSE;
                continue;
            }
            wait = wait.saturating_sub(1);
            let sequence = decoder.decode(false)?;
            *left -= 1;
            if !self.execute_here(simd, copy, sequence)? {
                return Ok(Some(sequence));
            }
        }
        if ::core::mem::take(last) {
            let sequence = decoder.decode(true)?;
            if !self.execute_here(simd, copy, sequence)? {
                return Ok(Some(sequence));
            }
        }
        Ok(None)
    }

    /// Decodes and executes the `left` sequences before the block's last
    /// one while the chunked copies can execute them: nearly all of a
    /// block. Returns the sequence that stopped it, decoded, counted and
    /// not executed, or `None` when none is left.
    ///
    /// A function of its own, working on copies of the decoder's state and
    /// of its own positions, and with no call inside:
    ///
    /// - Inlined into [`SequenceTables::execute`], the loop shared its
    ///   registers with everything else there, and what the allocator did
    ///   with it changed with code that never runs in it.
    /// - Through `decoder`, the container and the states were stored for
    ///   every sequence. They share a struct with the repeat offsets, which
    ///   are indexed by a value read from the stream, and an aggregate
    ///   indexed like that stays in memory as a whole. Here the offsets
    ///   are a variable of their own.
    /// - A call in a loop, however cold, leaves what lives across the loop
    ///   only the six registers a call preserves. So the refills hold none,
    ///   near the stream's start either
    ///   ([`BitContainer::reload_in_line`]), and a sequence the copies
    ///   decline ends the loop.
    #[fearless_simd_macros::simd]
    #[inline(never)]
    fn run_stretch<S: Simd>(
        &mut self,
        simd: S,
        copy: MatchCopy,
        decoder: &mut SequenceDecoder<'_>,
        left: &mut usize,
    ) -> Result<Option<Sequence>, BlockError> {
        let mut bits = decoder.bits;
        let mut current = current_rows(decoder.rows, decoder.states);
        // Written by each sequence and never read: the loop carries the
        // rows alone, and the states are taken from them where it ends.
        let mut states = decoder.states;
        let mut repeat = decoder.repeat;
        let (rows, stream) = (decoder.rows, decoder.stream);
        let mut executor = Executor::<true, AHEAD> {
            out: &mut *self.out,
            op: self.op,
            lits: self.lits,
            lp: self.lp,
            block_limit: self.block_limit,
            window: self.window,
            dictionary: self.dictionary,
        };
        let mut remaining = *left;
        let outcome = 'stretch: {
            while remaining != 0 {
                let sequence = match decode_sequence(
                    &mut bits,
                    (&mut current, &mut states),
                    &mut repeat,
                    rows,
                    stream,
                    false,
                ) {
                    Ok(sequence) => sequence,
                    Err(error) => break 'stretch Err(error.into()),
                };
                remaining -= 1;
                match executor.execute(simd, copy, sequence) {
                    Ok(true) => {}
                    Ok(false) => break 'stretch Ok(Some(sequence)),
                    Err(error) => break 'stretch Err(error),
                }
            }
            Ok(None)
        };
        (self.op, self.lp) = (executor.op, executor.lp);
        decoder.bits = bits;
        decoder.states = states_of(rows, current);
        decoder.repeat = repeat;
        *left = remaining;
        outcome
    }

    /// [`Self::execute`] for the loop of [`Self::run`], which also copies
    /// a match out of a dictionary in chunks.
    ///
    /// Apart from `execute` so that the stretch, which declines such a
    /// match, compiles as if this did not exist: with the test inside
    /// `execute` and compiled out of the stretch, the stretch still ran 8%
    /// more instructions.
    #[inline(always)]
    fn execute_here<S: Simd>(
        &mut self,
        simd: S,
        copy: MatchCopy,
        sequence: Sequence,
    ) -> Result<bool, BlockError> {
        if !self.dictionary.is_empty() && self.copy_from_dictionary(sequence) {
            return Ok(true);
        }
        if !GROW && self.copy_at_the_end(sequence) {
            return Ok(true);
        }
        self.execute(simd, copy, sequence)
    }

    /// Executes a sequence that ends within the overlength of the end of
    /// an output that does not grow, as the last sequences of every frame
    /// do, when its match does not overlap what it writes: the bytes
    /// themselves, in line ([`copy_short`]). Returns whether it was one;
    /// any other is left to [`Self::execute`], with nothing written.
    ///
    /// A frame of a hundred bytes has two or three of them, and
    /// `execute_exactly` with its two `memcpy` calls took 130 instructions
    /// for each.
    #[inline(always)]
    fn copy_at_the_end(&mut self, sequence: Sequence) -> bool {
        let literal_length = sequence.literal_length as usize;
        let match_length = sequence.match_length as usize;
        let offset = sequence.offset as usize;
        let (op, lp) = (idx(self.op), idx(self.lp));
        let lit_stop = lp + literal_length;
        let lit_end = op + literal_length;
        let match_end = lit_end + match_length;
        if match_end + WILDCOPY_OVERLENGTH <= self.out.len()
            || match_end > self.out.len()
            || match_end > self.block_limit
            || lit_stop + WILDCOPY_OVERLENGTH > self.lits.len()
            || offset < match_length
        {
            return false;
        }
        if offset > lit_end {
            // All of the match in the dictionary, or not here.
            let before = offset - lit_end;
            if before > self.dictionary.len() || match_length > before {
                return false;
            }
            let from = self.dictionary.len() - before;
            copy_short(&mut self.out[op..lit_end], &self.lits[lp..lit_stop]);
            copy_short(
                &mut self.out[lit_end..match_end],
                &self.dictionary[from..from + match_length],
            );
        } else {
            if offset > self.window {
                return false;
            }
            copy_short(&mut self.out[op..lit_end], &self.lits[lp..lit_stop]);
            let (history, tail) = self.out[..match_end].split_at_mut(lit_end);
            let from = lit_end - offset;
            copy_short(tail, &history[from..from + match_length]);
        }
        self.op = match_end;
        self.lp = lit_stop;
        true
    }

    /// Executes a sequence whose match lies in the dictionary and ends the
    /// overlength short of its end at least, where output and literals
    /// have room for the overlength: chunks from the dictionary, as the
    /// literals are chunks from theirs. Returns whether it was one; any
    /// other is left to [`Self::execute`], with nothing written.
    ///
    /// Small frames with a dictionary hold little else, and the exact
    /// copies took a third of their sequences' time.
    #[inline(always)]
    fn copy_from_dictionary(&mut self, sequence: Sequence) -> bool {
        let literal_length = sequence.literal_length as usize;
        let match_length = sequence.match_length as usize;
        let offset = sequence.offset as usize;
        let (op, lp) = (idx(self.op), idx(self.lp));
        let lit_stop = lp + literal_length;
        let lit_end = op + literal_length;
        let match_end = lit_end + match_length;
        let before = offset.wrapping_sub(lit_end);
        if offset <= lit_end
            || before > self.dictionary.len()
            || match_length + WILDCOPY_OVERLENGTH > before
            || match_end + WILDCOPY_OVERLENGTH > self.out.len()
            || lit_stop + WILDCOPY_OVERLENGTH > self.lits.len()
        {
            return false;
        }
        let from = self.dictionary.len() - before;
        wildcopy_literals(self.out, op, self.lits, lp, literal_length);
        wildcopy_literals(self.out, lit_end, self.dictionary, from, match_length);
        self.op = match_end;
        self.lp = lit_stop;
        true
    }

    /// Executes one sequence, checking it as the reference does. Returns
    /// `false`, having written nothing, when `GROW` is set and the
    /// wildcopies cannot execute it: it lacks room for the overlength, or
    /// its match leaves the output or the window.
    #[inline(always)]
    fn execute<S: Simd>(
        &mut self,
        simd: S,
        copy: MatchCopy,
        sequence: Sequence,
    ) -> Result<bool, BlockError> {
        let literal_length = sequence.literal_length as usize;
        let match_length = sequence.match_length as usize;
        let offset = sequence.offset as usize;
        // Masked operands keep every sum below 2^34, so the compiler knows
        // they do not wrap and can relate the tests below to the copies'
        // own bounds checks.
        let (op, lp) = (idx(self.op), idx(self.lp));
        let lit_stop = lp + literal_length;
        if lit_stop + WILDCOPY_OVERLENGTH > self.lits.len() {
            return Err(InvalidDataKind::LiteralsOverrun.into());
        }
        let lit_end = op + literal_length;
        let match_end = lit_end + match_length;
        if match_end + WILDCOPY_OVERLENGTH <= self.out.len() {
            // Within the block's maximum, with room for the overlength.
            if offset > lit_end || offset > self.window {
                // Into a dictionary, past the window with one, or invalid.
                if GROW {
                    return Ok(false);
                }
                execute_exactly(
                    self.out,
                    self.lits,
                    [op, lit_end, match_end],
                    [lp, lit_stop],
                    offset,
                    [self.block_limit, self.window],
                    self.dictionary,
                )?;
                self.op = match_end;
                self.lp = lit_stop;
                return Ok(true);
            }
            wildcopy_literals(self.out, op, self.lits, lp, literal_length);
            if offset >= 32 {
                // The first chunk here, where the room test above bounds
                // it; most matches need no other.
                // The history ends at the literals' end, so its last
                // `offset` bytes hold the whole chunk.
                let (history, tail) = self.out.split_at_mut(lit_end);
                let source = &history[lit_end - offset..];
                tail[..32].copy_from_slice(&source[..32]);
                if match_length > 32 {
                    wildcopy_match(
                        simd,
                        copy,
                        self.out,
                        lit_end + 32,
                        offset,
                        match_length - 32,
                    );
                }
            } else {
                wildcopy_match(simd, copy, self.out, lit_end, offset, match_length);
            }
            if AHEAD {
                prefetch_write(self.out, match_end + BLOCK_SIZE_MAX);
            }
        } else {
            if GROW {
                return Ok(false);
            }
            execute_exactly(
                self.out,
                self.lits,
                [op, lit_end, match_end],
                [lp, lit_stop],
                offset,
                [self.block_limit, self.window],
                self.dictionary,
            )?;
        }
        self.op = match_end;
        self.lp = lit_stop;
        Ok(true)
    }
}

/// `out` from `base`, the lowest byte a match may reach, cut to
/// [`INDEX_LIMIT`] bytes, which the copies' index masks rely on, and to
/// `room_end`, the block's maximum and the overlength.
#[inline(always)]
fn cut_output(out: &mut [u8], base: usize, room_end: usize) -> &mut [u8] {
    let end = out.len().min(base.saturating_add(INDEX_LIMIT));
    let out = &mut out[base..end];
    let len = out.len().min(room_end);
    &mut out[..len]
}

/// Executes a sequence that ends too close to the end of the output for
/// chunked copies, past the block's maximum, or whose match leaves the
/// frame's output or window: the reference's `ZSTD_execSequenceEnd` and
/// the `extDict` branch of `ZSTD_execSequence`. Out of line and cold, so
/// the main loop keeps its registers. `ends` are the sequence's start,
/// literal end and match end in the output; `lit_range` its literals;
/// `limits` the block's end and the window.
///
/// With `dictionary` content before the output's first byte, an offset may
/// reach `dictionary.len()` bytes before it, whatever the window, as
/// `oLitEnd - virtualStart` bounds it in the reference; a match starting
/// there continues into the output.
#[cold]
#[inline(never)]
fn execute_exactly(
    out: &mut [u8],
    lits: &[u8],
    ends: [usize; 3],
    lit_range: [usize; 2],
    offset: usize,
    limits: [usize; 2],
    dictionary: &[u8],
) -> Result<(), BlockError> {
    let [op, lit_end, match_end] = ends;
    let [block_limit, window] = limits;
    if match_end > block_limit {
        return Err(InvalidDataKind::BlockSize.into());
    }
    let reach = if dictionary.is_empty() {
        lit_end.min(window)
    } else {
        lit_end + dictionary.len()
    };
    if offset > reach {
        return Err(InvalidDataKind::Offset.into());
    }
    if match_end > out.len() {
        return Err(BlockError::OutputFull);
    }
    out[op..lit_end].copy_from_slice(&lits[lit_range[0]..lit_range[1]]);
    let mut start = lit_end;
    if offset > lit_end {
        // The match starts `before` bytes before the output, in the
        // dictionary, and continues from the output's first byte.
        let before = offset - lit_end;
        let from = &dictionary[dictionary.len() - before..];
        let count = from.len().min(match_end - lit_end);
        out[lit_end..lit_end + count].copy_from_slice(&from[..count]);
        start += count;
        if start == match_end {
            return Ok(());
        }
    }
    exact_match(out, start, offset, match_end - start);
    Ok(())
}

impl SequenceTables {
    /// Heap bytes the tables hold.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.literal_lengths.retained_bytes()
            + self.offsets.retained_bytes()
            + self.match_lengths.retained_bytes()
    }

    /// Forgets every table at a frame start, keeping their allocations;
    /// with `dictionary_tables`, repeat modes reuse the dictionary's tables
    /// until the frame replaces them (the reference's `fseEntropy`).
    pub(crate) fn reset(&mut self, dictionary_tables: bool) {
        let content = if dictionary_tables {
            SlotContent::Dictionary
        } else {
            SlotContent::Empty
        };
        for slot in [
            &mut self.literal_lengths,
            &mut self.offsets,
            &mut self.match_lengths,
        ] {
            slot.content = content;
        }
    }

    /// Parses the sequences section header, returning the number of
    /// sequences and the header's size.
    #[cfg(test)]
    pub(crate) fn read_header(&mut self, src: &[u8]) -> Result<(usize, usize), InvalidDataKind> {
        fearless_simd::dispatch!(crate::Backend::default().0, simd => self.read_header_on(simd, src))
    }

    /// Parses the header with the block's existing SIMD token; described
    /// FSE tables are built in that token's feature context.
    ///
    /// Kept out of line: inlined into the block decoder with AVX-512 in the
    /// baseline, it worsened the sequence loop's code around it by 9% of
    /// the instructions per decode (silesia.tar, `--fast=1`), 8-12% of the
    /// time at every level.
    #[inline(never)]
    pub(crate) fn read_header_on<S: Simd>(
        &mut self,
        simd: S,
        src: &[u8],
    ) -> Result<(usize, usize), InvalidDataKind> {
        let invalid = InvalidDataKind::SequencesSection;
        let (count, mut used) = sequence_count(src)?;
        if count == 0 {
            // Nothing may follow an empty sequences section.
            return if used == src.len() {
                Ok((0, used))
            } else {
                Err(invalid)
            };
        }
        let &modes = src.get(used).ok_or(invalid)?;
        if modes & 3 != 0 {
            return Err(invalid);
        }
        used += 1;
        let rest = |used: usize| src.get(used..).unwrap_or(&[]);
        used += self.literal_lengths.update_on(
            simd,
            encoding_type(modes >> 6),
            LITERAL_LENGTHS,
            rest(used),
        )?;
        used += self
            .offsets
            .update_on(simd, encoding_type(modes >> 4), OFFSETS, rest(used))?;
        used += self.match_lengths.update_on(
            simd,
            encoding_type(modes >> 2),
            MATCH_LENGTHS,
            rest(used),
        )?;
        Ok((count, used))
    }

    /// Decodes `count` sequences from `stream` and executes them, writing
    /// the block's output to `target.out[target.op..]`, whose prefix from
    /// `target.context.history_start` is the frame's history. Returns the
    /// end of the block's output.
    ///
    /// `reps` holds the repeat offsets on entry and is updated only when the
    /// whole block succeeds. [`BlockError::OutputFull`] reports that `out`
    /// ends before the block does and cannot grow there.
    ///
    /// An output that grows ([`super::block::BlockOutput`]) is extended only
    /// as sequences reach its end: long sequences are appended, written
    /// once, and others get room zeroed a chunk at a time.
    #[fearless_simd_macros::simd]
    pub(crate) fn execute<S: Simd>(
        &self,
        simd: S,
        copy: MatchCopy,
        section: SequenceSection<'_>,
        reps: &mut [u32; REP_NUM],
        target: Target<'_>,
    ) -> Result<usize, BlockError> {
        let SequenceSection {
            count,
            stream,
            literals,
        } = section;
        let Target {
            out: room,
            op,
            context,
        } = target;
        // Valid matches never reach before `base`: offsets are bounded by
        // the history and by the window. Cutting the buffer there keeps
        // every index below 2^32 (windows are at most 3.75 GiB), which
        // the copies' index masks rely on.
        let window = usize::try_from(context.window).unwrap_or(usize::MAX);
        let base = context.history_start.max(op.saturating_sub(window));
        // The dictionary precedes the history's first byte, so it is out of
        // reach once the window starts after it.
        let dictionary = if base == context.history_start {
            context.dictionary
        } else {
            &[]
        };
        let mut op = op - base;
        let missing = InvalidDataKind::SequencesSection;
        let entropy = context.entropy;
        let ll_table = self
            .literal_lengths
            .get(
                LITERAL_LENGTHS.predefined,
                entropy.map(|tables| &tables.literal_lengths),
            )
            .ok_or(missing)?;
        let of_table = self
            .offsets
            .get(OFFSETS.predefined, entropy.map(|tables| &tables.offsets))
            .ok_or(missing)?;
        let ml_table = self
            .match_lengths
            .get(
                MATCH_LENGTHS.predefined,
                entropy.map(|tables| &tables.match_lengths),
            )
            .ok_or(missing)?;
        let bits = BitContainer::new(stream).ok_or(InvalidDataKind::SequenceStream)?;
        let mut decoder = SequenceDecoder {
            bits,
            states: [0; 3],
            repeat: *reps,
            rows: [ll_table.rows, of_table.rows, ml_table.rows],
            stream,
        };
        decoder.states = [
            decoder.bits.read(ll_table.log) as usize,
            decoder.bits.read(of_table.log) as usize,
            decoder.bits.read(ml_table.log) as usize,
        ];
        decoder.bits.reload(stream);

        // Both buffers are cut so that the fast path's tests are close to
        // the ones the copies' bounds checks make: the literals to exactly
        // their slack, the output to the block's maximum and the
        // overlength, where it is longer.
        let lit_len = literals.len;
        let lits = &literals.bytes[..lit_len + WILDCOPY_OVERLENGTH];
        let block_limit = op + context.block_max;
        let room_end = block_limit + WILDCOPY_OVERLENGTH;
        let mut lp = 0;
        // Callers handle empty sections themselves.
        debug_assert!(count > 0);
        let mut left = count - 1;
        let mut last = true;
        if !room.grows() {
            // A whole room of the largest block after this one's: every
            // address the loop prefetches then lies in the output.
            let ahead = room.ahead().covers(BLOCK_SIZE_MAX);
            macro_rules! fixed {
                ($ahead:literal) => {{
                    let mut executor = Executor::<false, $ahead> {
                        out: cut_output(room.buffer(), base, room_end),
                        op,
                        lits,
                        lp,
                        block_limit,
                        window,
                        dictionary,
                    };
                    executor.run(simd, copy, &mut decoder, &mut left, &mut last, None)?;
                    (executor.op, executor.lp)
                }};
            }
            (op, lp) = if ahead { fixed!(true) } else { fixed!(false) };
        }
        let mut pending = None;
        while left != 0 || last || pending.is_some() {
            let mut executor = Executor::<true, false> {
                out: cut_output(room.buffer(), base, room_end),
                op,
                lits,
                lp,
                block_limit,
                window,
                dictionary,
            };
            let stalled = executor.run(
                simd,
                copy,
                &mut decoder,
                &mut left,
                &mut last,
                pending.take(),
            )?;
            (op, lp) = (executor.op, executor.lp);
            let Some(sequence) = stalled else {
                break;
            };
            let literal_length = sequence.literal_length as usize;
            let match_length = sequence.match_length as usize;
            let offset = sequence.offset as usize;
            let lit_end = op + literal_length;
            let match_end = lit_end + match_length;
            let lit_range = [lp, lp + literal_length];
            if offset <= lit_end && offset <= window && match_end <= block_limit {
                // A long sequence is appended where the output can: written
                // once, with no zeroing.
                if literal_length + match_length >= APPEND_MIN
                    && room.append(
                        base + op,
                        &lits[lit_range[0]..lit_range[1]],
                        offset,
                        match_length,
                    )
                {
                    (op, lp) = (match_end, lit_range[1]);
                    continue;
                }
                // Otherwise zero the output up to the sequence's end, or as
                // far as the block's room goes, and retry it.
                let wanted = match_end + WILDCOPY_OVERLENGTH;
                if room.buffer().len() < base + wanted && room.grow(base + wanted) {
                    pending = Some(sequence);
                    continue;
                }
            }
            // Into a dictionary, at the end of the output, or invalid: room
            // for exactly the sequence, where the output can grow.
            if room.buffer().len() < base + match_end {
                room.grow(base + match_end);
            }
            execute_exactly(
                cut_output(room.buffer(), base, room_end),
                lits,
                [op, lit_end, match_end],
                lit_range,
                offset,
                [block_limit, window],
                dictionary,
            )?;
            (op, lp) = (match_end, lit_range[1]);
        }
        if !decoder.bits.is_exhausted() {
            return Err(InvalidDataKind::SequenceStream.into());
        }
        let rest = lit_len - lp;
        if op + rest > block_limit {
            return Err(InvalidDataKind::BlockSize.into());
        }
        let end = op + rest;
        room.put(base + op, &lits[lp..lit_len])?;
        *reps = decoder.repeat;
        Ok(base + end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Backend;
    use crate::decompressor::core::block::tests::Growing;
    use crate::shared::format::REP_START;
    use alloc::vec::Vec;

    /// Executes `count` sequences after `out` on every backend and copy
    /// mode, into a buffer with room for the block and into outputs that
    /// grow on demand, with and without appends, requiring them all to
    /// agree, and appends the output.
    fn run(
        tables: &SequenceTables,
        count: usize,
        stream: &[u8],
        literals: &[u8],
        reps: &mut [u32; REP_NUM],
        out: &mut Vec<u8>,
        context: BlockContext<'_>,
    ) -> Result<(), InvalidDataKind> {
        let start = out.len();
        let mut bytes = literals.to_vec();
        bytes.resize(literals.len() + WILDCOPY_OVERLENGTH, 0xaa);
        let literals = Literals {
            bytes: &bytes,
            len: literals.len(),
        };
        let mut results = Vec::new();
        for backend in Backend::available() {
            for copy in [MatchCopy::Scalar, MatchCopy::Shuffle] {
                let mut buffer = out.clone();
                buffer.resize(start + context.block_max + WILDCOPY_OVERLENGTH, 0);
                let mut repeat = *reps;
                let target = Target {
                    out: &mut buffer.as_mut_slice(),
                    op: start,
                    context,
                };
                let section = SequenceSection {
                    count,
                    stream,
                    literals,
                };
                let result = fearless_simd::dispatch!(backend.0, simd => tables.execute(
                    simd, copy, section, &mut repeat, target
                ));
                results.push(result.map(|end| (buffer[start..end].to_vec(), repeat)));
                for (step, appends) in [(1, false), (7, true), (4096, true)] {
                    let mut growing = Growing {
                        buffer: out.clone(),
                        limit: start + context.block_max + WILDCOPY_OVERLENGTH,
                        step,
                        appends,
                    };
                    let mut repeat = *reps;
                    let target = Target {
                        out: &mut growing,
                        op: start,
                        context,
                    };
                    let result = fearless_simd::dispatch!(backend.0, simd => tables.execute(
                        simd, copy, section, &mut repeat, target
                    ));
                    results.push(result.map(|end| (growing.buffer[start..end].to_vec(), repeat)));
                }
            }
        }
        assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
        match results.swap_remove(0) {
            Ok((bytes, repeat)) => {
                out.extend_from_slice(&bytes);
                *reps = repeat;
                Ok(())
            }
            Err(BlockError::Invalid(kind)) => Err(kind),
            Err(BlockError::OutputFull) => panic!("the buffer holds a whole block"),
        }
    }

    const CONTEXT: BlockContext<'static> = BlockContext {
        history_start: 0,
        window: 1 << 20,
        block_max: 1 << 17,
        dictionary: &[],
        entropy: None,
    };

    #[test]
    fn baselines_match_the_rfc_tables() {
        // The tables are computed at compile time; recompute them at run
        // time too.
        assert_eq!(baselines(&LL_BITS, 0), LL_BASE);
        assert_eq!(baselines(&ML_BITS, 3), ML_BASE);
        assert_eq!(
            &LL_BASE[..16],
            &::core::array::from_fn::<u32, 16, _>(|i| i as u32)
        );
        assert_eq!(
            &LL_BASE[16..],
            &[
                16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                16384, 32768, 65536
            ]
        );
        assert_eq!(ML_BASE[0], 3);
        assert_eq!(ML_BASE[31], 34);
        assert_eq!(
            &ML_BASE[32..],
            &[
                35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195,
                16387, 32771, 65539
            ]
        );
    }

    #[test]
    fn sequence_counts_use_one_two_or_three_bytes() {
        let mut tables = SequenceTables::default();
        assert_eq!(tables.read_header(&[0]), Ok((0, 1)));
        assert_eq!(
            tables.read_header(&[0, 0]),
            Err(InvalidDataKind::SequencesSection)
        );
        // 0x81 0x02 → 0x102 sequences, predefined modes.
        assert_eq!(tables.read_header(&[0x81, 0x02, 0x00]), Ok((0x102, 3)));
        assert_eq!(
            tables.read_header(&[0xff, 0x01, 0x00, 0x00]),
            Ok((LONG_NB_SEQ + 1, 4))
        );
        assert_eq!(
            tables.read_header(&[0xff, 0x01]),
            Err(InvalidDataKind::SequencesSection)
        );
        assert_eq!(
            tables.read_header(&[0x81]),
            Err(InvalidDataKind::SequencesSection)
        );
        assert_eq!(
            tables.read_header(&[1]),
            Err(InvalidDataKind::SequencesSection)
        );
    }

    #[test]
    fn reserved_mode_bits_and_bad_tables_are_rejected() {
        let mut tables = SequenceTables::default();
        assert_eq!(
            tables.read_header(&[1, 0x01]),
            Err(InvalidDataKind::SequencesSection)
        );
        // Repeat mode before any table.
        assert_eq!(
            tables.read_header(&[1, 0xc0]),
            Err(InvalidDataKind::SequencesSection)
        );
        // RLE literal length symbol above 35, and a missing RLE byte.
        assert_eq!(
            tables.read_header(&[1, 0x40, 36]),
            Err(InvalidDataKind::SequencesSection)
        );
        assert_eq!(
            tables.read_header(&[1, 0x40]),
            Err(InvalidDataKind::SequencesSection)
        );
        // An offset table with accuracy log 9 (above 8): low nibble 4.
        assert_eq!(
            tables.read_header(&[1, 0x20, 0x04, 0, 0, 0]),
            Err(InvalidDataKind::FseTable)
        );
        // Once a block set the tables, repeat mode reuses them.
        assert_eq!(tables.read_header(&[1, 0x54, 1, 2, 3]), Ok((1, 5)));
        assert_eq!(tables.read_header(&[1, 0xfc]), Ok((1, 2)));
    }

    /// Writes a sequence bitstream: fields are listed in the order the
    /// decoder reads them, and the marker bit goes on top.
    fn backward_stream(fields: &[(u64, u32)]) -> Vec<u8> {
        let total: u32 = fields.iter().map(|&(_, width)| width).sum();
        let mut value: u128 = 1;
        for &(field, width) in fields {
            value = (value << width) | u128::from(field);
        }
        let bytes = (total as usize + 1).div_ceil(8);
        (0..bytes).map(|i| (value >> (8 * i)) as u8).collect()
    }

    /// RLE tables: literal length code `ll`, offset code `of`, match length
    /// code `ml`.
    fn rle_tables(ll: u8, of: u8, ml: u8) -> SequenceTables {
        let mut tables = SequenceTables::default();
        tables
            .read_header(&[1, 0x54, ll, of, ml])
            .expect("valid RLE tables");
        tables
    }

    #[test]
    fn a_literal_run_and_an_overlapping_match_execute() {
        // Literal length 3, offset code 2 with extra bits 2 (offset value
        // 4 + 2 = 6, offset 3), match length code 2 (5 bytes).
        let tables = rle_tables(3, 2, 2);
        let stream = backward_stream(&[(2, 2)]);
        let mut reps = REP_START;
        let mut out = Vec::new();
        run(&tables, 1, &stream, b"abcXY", &mut reps, &mut out, CONTEXT).expect("valid");
        assert_eq!(out, b"abcabcabXY");
        assert_eq!(reps, [3, 1, 4]);
    }

    #[test]
    fn long_sequences_execute_alike_however_the_output_grows() {
        // Literal length code 29 (1024 plus ten extra bits), offset code 2
        // with extra bits 2 (offset 3), match length code 46 (1027 plus ten
        // extra bits): sequences long enough to be appended.
        let tables = rle_tables(29, 2, 46);
        let lengths = [(5, 0), (0, 900), (1000, 3)];
        let fields: Vec<(u64, u32)> = lengths
            .iter()
            .flat_map(|&(ll, ml)| [(2, 2), (ml, 10), (ll, 10)])
            .collect();
        let literals: Vec<u8> = (0..4100u32).map(|i| (i % 251) as u8).collect();
        let mut expected = b"history".to_vec();
        let mut lp = 0;
        for &(ll, ml) in &lengths {
            let ll = 1024 + ll as usize;
            expected.extend_from_slice(&literals[lp..lp + ll]);
            lp += ll;
            for _ in 0..1027 + ml {
                expected.push(expected[expected.len() - 3]);
            }
        }
        expected.extend_from_slice(&literals[lp..]);
        let mut reps = REP_START;
        let mut out = b"history".to_vec();
        run(
            &tables,
            lengths.len(),
            &backward_stream(&fields),
            &literals,
            &mut reps,
            &mut out,
            CONTEXT,
        )
        .expect("valid");
        assert_eq!(out, expected);
        // The block's maximum bounds appended sequences too.
        let small = BlockContext {
            block_max: 3000,
            ..CONTEXT
        };
        assert_eq!(
            run(
                &tables,
                lengths.len(),
                &backward_stream(&fields),
                &literals,
                &mut reps,
                &mut b"history".to_vec(),
                small
            ),
            Err(InvalidDataKind::BlockSize)
        );
    }

    /// [`backward_stream`] for a stream of any length.
    fn long_backward_stream(fields: &[(u64, u32)]) -> Vec<u8> {
        // The marker bit first, then every field from its top bit down:
        // the order in which the decoder meets them.
        let mut bits = Vec::from([true]);
        for &(field, width) in fields {
            bits.extend((0..width).rev().map(|bit| (field >> bit) & 1 == 1));
        }
        bits.reverse();
        bits.chunks(8)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |byte, (i, &bit)| byte | (u8::from(bit) << i))
            })
            .collect()
    }

    /// What a byte by byte execution of a [`stretch_case`] writes and
    /// leaves as repeat offsets.
    type Executed = (Vec<u8>, [u32; REP_NUM]);

    /// Sequences of one literal length, offset and match length code each
    /// (RLE tables), `count` of them, with the extra bits drawn from `seed`:
    /// the bitstream, and what a byte by byte execution after `history`
    /// writes for them and leaves as repeat offsets, or `None` when an
    /// offset reaches before `history`.
    fn stretch_case(
        codes: [u8; 3],
        count: usize,
        seed: u64,
        history: &[u8],
        literals: &[u8],
    ) -> (Vec<u8>, Option<Executed>) {
        let [ll_code, of_code, ml_code] = codes.map(usize::from);
        let mut state = seed;
        let mut draw = |width: u8| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) & ((1 << width) - 1)
        };
        let mut fields = Vec::new();
        let mut all = history.to_vec();
        let mut valid = true;
        let mut reps = REP_START;
        let mut lp = 0;
        for _ in 0..count {
            let of_extra = draw(of_code as u8);
            let ml_extra = draw(ML_BITS[ml_code]);
            let ll_extra = draw(LL_BITS[ll_code]);
            fields.extend([
                (of_extra, of_code as u32),
                (ml_extra, u32::from(ML_BITS[ml_code])),
                (ll_extra, u32::from(LL_BITS[ll_code])),
            ]);
            let ll = LL_BASE[ll_code] as usize + ll_extra as usize;
            let ml = ML_BASE[ml_code] as usize + ml_extra as usize;
            let value = (1u32 << of_code) + of_extra as u32;
            let offset = if value > 3 {
                reps = [value - 3, reps[0], reps[1]];
                value - 3
            } else {
                // The cases keep the literal length above zero, where the
                // value is the repeat offset's number.
                let index = value as usize - 1;
                let offset = reps[index];
                reps.copy_within(0..index, 1);
                reps[0] = offset;
                offset
            } as usize;
            if !valid {
                continue;
            }
            all.extend_from_slice(&literals[lp..lp + ll]);
            lp += ll;
            if offset > all.len() {
                valid = false;
                continue;
            }
            for _ in 0..ml {
                all.push(all[all.len() - offset]);
            }
        }
        all.extend_from_slice(&literals[lp..]);
        let expected = valid.then(|| (all[history.len()..].to_vec(), reps));
        (long_backward_stream(&fields), expected)
    }

    #[test]
    fn stretches_of_sequences_execute_like_single_ones() {
        // Blocks of `STRETCH_MIN` sequences and more are decoded in
        // stretches (`Executor::run_stretch`), to the first bytes of their
        // bitstreams, where the refills move less than a word. The outputs
        // that grow leave a stretch for every sequence they have no room
        // for yet.
        let literals: Vec<u8> = (0..40_000u32).map(|i| (i % 249) as u8).collect();
        // Sixteen or seventeen literals and a match of 35 or 36 bytes at
        // offset 1 to 4; three literals and eight bytes at one of the two
        // older repeat offsets; the same at offsets 61 to 124.
        for (codes, count) in [([16, 2, 32], 220), ([3, 1, 5], 900), ([3, 6, 5], 150)] {
            let count = if cfg!(miri) { count / 3 } else { count * 4 };
            let history = b"0123456789abcdef".repeat(8);
            let (stream, expected) = stretch_case(codes, count, 5, &history, &literals);
            assert!(stream.len() >= 32, "{codes:?}: {} bytes", stream.len());
            let (expected, expected_reps) = expected.expect("offsets inside the history");
            let tables = rle_tables(codes[0], codes[1], codes[2]);
            let mut reps = REP_START;
            let mut out = history.clone();
            run(
                &tables, count, &stream, &literals, &mut reps, &mut out, CONTEXT,
            )
            .expect("valid");
            assert!(out[history.len()..] == expected, "{codes:?}");
            assert_eq!(reps, expected_reps, "{codes:?}");
        }
    }

    #[test]
    fn matches_into_a_dictionary_are_copied_in_chunks_or_exactly() {
        // Three literals and an eight-byte match at a time, in a block that
        // the stretch starts and, at the first match that leaves the
        // output, hands back. Offsets of 1021 to 2044 with 2048 bytes of
        // dictionary, in an output that reaches 1650 bytes: matches in the
        // dictionary clear of its end (`Executor::copy_from_dictionary`),
        // within the overlength of its end and across it (the exact copy),
        // and inside the output, in any order. Then offsets of 4093 to 8188
        // with 8192 bytes, to 6600 bytes of output.
        let cases: &[(u8, usize, usize)] = if cfg!(miri) {
            &[(10, 2048, 150)]
        } else {
            &[(10, 2048, 150), (12, 8192, 600)]
        };
        for &(of_code, dictionary_len, count) in cases {
            let dictionary: Vec<u8> = (0..dictionary_len as u32)
                .map(|i| (i * 7 % 253) as u8)
                .collect();
            let literals: Vec<u8> = (0..2_000u32).map(|i| (i % 241) as u8).collect();
            let codes = [3, of_code, 5];
            let (stream, expected) = stretch_case(codes, count, 9, &dictionary, &literals);
            let (expected, expected_reps) = expected.expect("offsets inside the dictionary");
            let tables = rle_tables(codes[0], codes[1], codes[2]);
            let context = BlockContext {
                dictionary: &dictionary,
                ..CONTEXT
            };
            let mut reps = REP_START;
            let mut out = Vec::new();
            run(
                &tables, count, &stream, &literals, &mut reps, &mut out, context,
            )
            .expect("valid");
            assert!(out == expected, "offset code {of_code}");
            assert_eq!(reps, expected_reps, "offset code {of_code}");
        }
    }

    #[test]
    fn sequences_at_the_end_of_a_fixed_output_are_copied_exactly() {
        // One to five sequences in an output that ends where they do, or a
        // few literals after: all of them within the overlength of its
        // end. Literal runs of 1 to 47 bytes and matches of 3 to 46 take
        // `copy_short` through every size it has. Offsets of 1 to 124 put
        // a match inside the output, clear of what it writes or
        // overlapping it; or, with nothing in the output yet, inside a
        // dictionary of 100 bytes, across its end, or before it, which is
        // an error.
        let history: Vec<u8> = (0..100u32).map(|i| (i * 11 % 251) as u8).collect();
        let thin = cfg!(miri);
        let ll_codes: &[u8] = if thin {
            &[2, 22]
        } else {
            &[1, 2, 5, 9, 15, 17, 20, 22, 23]
        };
        let of_codes: &[u8] = if thin {
            &[1, 4, 6]
        } else {
            &[1, 2, 3, 4, 5, 6]
        };
        let ml_codes: &[u8] = if thin {
            &[2, 36]
        } else {
            &[0, 2, 6, 14, 30, 36]
        };
        let counts: &[usize] = if thin { &[2] } else { &[1, 2, 5] };
        let (mut executed, mut refused) = (0, 0);
        for with_dictionary in [false, true] {
            for (&ll, &of, &ml, &count) in ll_codes.iter().flat_map(|ll| {
                of_codes.iter().flat_map(move |of| {
                    ml_codes
                        .iter()
                        .flat_map(move |ml| counts.iter().map(move |count| (ll, of, ml, count)))
                })
            }) {
                let codes = [ll, of, ml];
                let longest = LL_BASE[usize::from(ll)] as usize + (1 << LL_BITS[usize::from(ll)]);
                let literals: Vec<u8> = (0..(count * longest) as u32)
                    .map(|i| (i % 239) as u8 ^ 0x80)
                    .collect();
                let seed = u64::from(ll) * 64 + u64::from(of) * 8 + count as u64;
                let (stream, expected) = stretch_case(codes, count, seed, &history, &literals);
                let tables = rle_tables(ll, of, ml);
                let mut bytes = literals.clone();
                bytes.resize(literals.len() + WILDCOPY_OVERLENGTH, 0xaa);
                let section = SequenceSection {
                    count,
                    stream: &stream,
                    literals: Literals {
                        bytes: &bytes,
                        len: literals.len(),
                    },
                };
                let (start, context) = if with_dictionary {
                    let context = BlockContext {
                        dictionary: &history,
                        ..CONTEXT
                    };
                    (0, context)
                } else {
                    (history.len(), CONTEXT)
                };
                // The output ends with the block; one that failed has room.
                let len = expected.as_ref().map_or(4096, |(bytes, _)| bytes.len());
                for backend in Backend::available() {
                    for copy in [MatchCopy::Scalar, MatchCopy::Shuffle] {
                        let mut buffer = Vec::from(&history[..start]);
                        buffer.resize(start + len, 0x55);
                        let mut repeat = REP_START;
                        let target = Target {
                            out: &mut buffer.as_mut_slice(),
                            op: start,
                            context,
                        };
                        let result = fearless_simd::dispatch!(backend.0, simd => tables.execute(
                            simd, copy, section, &mut repeat, target
                        ));
                        let case = (codes, count, with_dictionary);
                        match &expected {
                            Some((expected, expected_reps)) => {
                                assert_eq!(result, Ok(start + len), "{backend} {case:?}");
                                assert!(buffer[start..] == expected[..], "{backend} {case:?}");
                                assert_eq!(repeat, *expected_reps, "{backend} {case:?}");
                                executed += 1;
                            }
                            None => {
                                assert_eq!(
                                    result,
                                    Err(BlockError::Invalid(InvalidDataKind::Offset)),
                                    "{backend} {case:?}"
                                );
                                refused += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(executed > 0 && refused > 0, "{executed} and {refused}");
    }

    #[test]
    fn stretches_report_bad_offsets_and_missing_literals() {
        let literals: Vec<u8> = (0..4_000u32).map(|i| (i % 241) as u8).collect();
        // The dictionary case without its dictionary: an offset before the
        // output's first byte.
        let codes = [3, 12, 5];
        let (stream, expected) = stretch_case(codes, 300, 9, &[], &literals);
        assert_eq!(expected, None);
        let tables = rle_tables(codes[0], codes[1], codes[2]);
        assert_eq!(
            run(
                &tables,
                300,
                &stream,
                &literals,
                &mut REP_START.clone(),
                &mut Vec::new(),
                CONTEXT,
            ),
            Err(InvalidDataKind::Offset)
        );
        // Offsets of 61 to 124 after 128 bytes of history are fine, but the
        // literals end after 100 of the 300 sequences.
        let codes = [3, 6, 5];
        let history = [7u8; 128];
        let (stream, expected) = stretch_case(codes, 300, 9, &history, &literals);
        assert!(expected.is_some());
        let tables = rle_tables(codes[0], codes[1], codes[2]);
        assert_eq!(
            run(
                &tables,
                300,
                &stream,
                &literals[..300],
                &mut REP_START.clone(),
                &mut history.to_vec(),
                CONTEXT,
            ),
            Err(InvalidDataKind::LiteralsOverrun)
        );
    }

    #[test]
    fn outputs_that_stop_growing_short_of_the_overlength_execute_exactly() {
        // "abc", then a five-byte match at offset 3 and the literals "XY":
        // ten bytes, in an output that may grow to exactly that.
        let tables = rle_tables(3, 2, 2);
        let stream = backward_stream(&[(2, 2)]);
        let mut bytes = b"abcXY".to_vec();
        bytes.resize(5 + WILDCOPY_OVERLENGTH, 0);
        let literals = Literals {
            bytes: &bytes,
            len: 5,
        };
        for (limit, expected) in [(10, Ok(10)), (9, Err(BlockError::OutputFull))] {
            let mut growing = Growing {
                buffer: Vec::new(),
                limit,
                step: 1,
                appends: false,
            };
            let mut reps = REP_START;
            let target = Target {
                out: &mut growing,
                op: 0,
                context: CONTEXT,
            };
            let section = SequenceSection {
                count: 1,
                stream: &stream,
                literals,
            };
            let backend = Backend::default();
            let result = fearless_simd::dispatch!(backend.0, simd => tables.execute(
                simd, MatchCopy::Shuffle, section, &mut reps, target
            ));
            assert_eq!(result, expected);
            if expected.is_ok() {
                assert_eq!(growing.buffer, b"abcabcabXY");
            }
        }
    }

    #[test]
    fn repeat_offsets_follow_the_update_rules() {
        // Offset code 1 reads one bit: index 1 + bit, or 2 + bit when the
        // literal length is zero.
        let mut out = b"0123456789".to_vec();
        let context = BlockContext {
            history_start: 0,
            ..CONTEXT
        };
        // Literal length 1, offset code 1 with bit 1 → Repeated_Offset3 = 8.
        let tables = rle_tables(1, 1, 0);
        let mut reps = REP_START;
        run(
            &tables,
            1,
            &backward_stream(&[(1, 1)]),
            b"z",
            &mut reps,
            &mut out,
            context,
        )
        .expect("valid");
        assert_eq!(reps, [8, 1, 4]);
        // Literal length 0, offset code 0 → Repeated_Offset2.
        let tables = rle_tables(0, 0, 0);
        run(&tables, 1, &[0x01], b"", &mut reps, &mut out, context).expect("valid");
        assert_eq!(reps, [1, 8, 4]);
        // Literal length 0, offset code 1 with bit 1 → Repeated_Offset1 - 1
        // = 0, which is corrupt.
        let tables = rle_tables(0, 1, 0);
        assert_eq!(
            run(
                &tables,
                1,
                &backward_stream(&[(1, 1)]),
                b"",
                &mut reps,
                &mut out,
                context
            ),
            Err(InvalidDataKind::Offset)
        );
        // Literal length 0, offset code 1 with bit 0 → Repeated_Offset3.
        run(
            &tables,
            1,
            &backward_stream(&[(0, 1)]),
            b"",
            &mut reps,
            &mut out,
            context,
        )
        .expect("valid");
        assert_eq!(reps, [4, 1, 8]);
        // Offset code 0 with literals keeps the order.
        let tables = rle_tables(1, 0, 0);
        run(&tables, 1, &[0x01], b"q", &mut reps, &mut out, context).expect("valid");
        assert_eq!(reps, [4, 1, 8]);
    }

    #[test]
    fn invalid_sequences_are_rejected() {
        let mut reps = REP_START;
        let mut out = Vec::new();
        // Offset 3 with no history.
        let tables = rle_tables(0, 2, 0);
        assert_eq!(
            run(
                &tables,
                1,
                &backward_stream(&[(2, 2)]),
                b"",
                &mut reps,
                &mut out,
                CONTEXT
            ),
            Err(InvalidDataKind::Offset)
        );
        // More literals than the section holds.
        let tables = rle_tables(3, 0, 0);
        assert_eq!(
            run(&tables, 1, &[0x01], b"ab", &mut reps, &mut out, CONTEXT),
            Err(InvalidDataKind::LiteralsOverrun)
        );
        // Leftover bits, and a missing end marker.
        assert_eq!(
            run(&tables, 1, &[0x03], b"abc", &mut reps, &mut out, CONTEXT),
            Err(InvalidDataKind::SequenceStream)
        );
        assert_eq!(
            run(&tables, 1, &[0x00], b"abc", &mut reps, &mut out, CONTEXT),
            Err(InvalidDataKind::SequenceStream)
        );
        // A block larger than its maximum.
        let small = BlockContext {
            block_max: 2,
            ..CONTEXT
        };
        assert_eq!(
            run(&tables, 1, &[0x01], b"abc", &mut reps, &mut out, small),
            Err(InvalidDataKind::BlockSize)
        );
        let tables = rle_tables(0, 0, 0);
        assert_eq!(
            run(
                &tables,
                1,
                &[0x01],
                b"abc",
                &mut reps,
                &mut b"x".to_vec(),
                small
            ),
            Err(InvalidDataKind::BlockSize)
        );
        // Offsets beyond the window.
        let narrow = BlockContext {
            window: 0,
            ..CONTEXT
        };
        assert_eq!(
            run(
                &tables,
                1,
                &[0x01],
                b"",
                &mut reps,
                &mut b"abcdef".to_vec(),
                narrow
            ),
            Err(InvalidDataKind::Offset)
        );
        assert_eq!(reps, REP_START);
        // Tables are required.
        assert_eq!(
            run(
                &SequenceTables::default(),
                1,
                &[0x01],
                b"",
                &mut reps,
                &mut out,
                CONTEXT
            ),
            Err(InvalidDataKind::SequencesSection)
        );
    }

    #[test]
    fn matches_reach_into_the_dictionary_before_the_output() {
        let dictionary = b"0123456789";
        let context = BlockContext {
            dictionary,
            ..CONTEXT
        };
        // Literal length 1, match length 5, offset code 3 with extra bits
        // 0b011: offset 8, seven bytes into the dictionary.
        let tables = rle_tables(1, 3, 2);
        let stream = backward_stream(&[(3, 3)]);
        let mut reps = REP_START;
        let mut out = Vec::new();
        run(&tables, 1, &stream, b"z", &mut reps, &mut out, context).expect("valid");
        assert_eq!(out, b"z34567");
        // Match length 10 at offset 3, from two bytes before the output:
        // "89", then on into the output's own bytes.
        let tables = rle_tables(1, 2, 7);
        let mut out = Vec::new();
        run(
            &tables,
            1,
            &backward_stream(&[(2, 2)]),
            b"z",
            &mut reps,
            &mut out,
            context,
        )
        .expect("valid");
        assert_eq!(out, b"z89z89z89z8");
        // A match entirely inside the dictionary.
        let mut out = Vec::new();
        let tables = rle_tables(0, 3, 0);
        run(&tables, 1, &stream, b"", &mut reps, &mut out, context).expect("valid");
        assert_eq!(out, b"234");
        // Offset 12 reaches before the dictionary; 11 is its first byte.
        let tables = rle_tables(1, 3, 0);
        let mut out = Vec::new();
        assert_eq!(
            run(
                &tables,
                1,
                &backward_stream(&[(7, 3)]),
                b"z",
                &mut reps,
                &mut out,
                context
            ),
            Err(InvalidDataKind::Offset)
        );
        run(
            &tables,
            1,
            &backward_stream(&[(6, 3)]),
            b"z",
            &mut reps,
            &mut out,
            context,
        )
        .expect("valid");
        assert_eq!(out, b"z012");
        // With a dictionary, offsets inside the output may pass the window:
        // literal length 3 and offset 10 in a 9-byte window.
        let wide = BlockContext {
            window: 9,
            ..context
        };
        let tables = rle_tables(3, 3, 0);
        let mut out = b"abcdefgh".to_vec();
        run(
            &tables,
            1,
            &backward_stream(&[(5, 3)]),
            b"xyz",
            &mut reps,
            &mut out,
            wide,
        )
        .expect("valid");
        assert_eq!(out, b"abcdefghxyzbcd");
        // Once the window cuts the history short, the dictionary is out of
        // reach and the window limits offsets again.
        let narrow = BlockContext {
            window: 1,
            ..context
        };
        let tables = rle_tables(0, 2, 0);
        assert_eq!(
            run(
                &tables,
                1,
                &backward_stream(&[(3, 2)]),
                b"",
                &mut reps,
                &mut b"abcdefgh".to_vec(),
                narrow,
            ),
            Err(InvalidDataKind::Offset)
        );
    }

    #[test]
    fn dictionary_tables_serve_repeat_modes_until_replaced() {
        let bytes = crate::decompressor::core::test_dictionary([1, 2, 3], b"0123456789");
        let (entropy, _) = crate::decompressor::core::DecoderEntropy::load(&bytes).expect("valid");
        let mut tables = SequenceTables::default();
        tables.reset(true);
        assert_eq!(tables.read_header(&[1, 0xfc]), Ok((1, 2)));
        let context = BlockContext {
            entropy: Some(&entropy),
            ..CONTEXT
        };
        // Fifteen zero state bits; every symbol is code 0: literal length
        // 0, repeat offset 2 (as the literal length is zero), match length
        // 3, all from the history.
        let mut reps = entropy.reps;
        let mut out = b"abcdef".to_vec();
        run(&tables, 1, &[0x00, 0x80], b"", &mut reps, &mut out, context).expect("valid");
        assert_eq!(out, b"abcdefefe");
        assert_eq!(reps, [2, 1, 3]);
        // Without the dictionary's tables there is nothing to execute.
        assert_eq!(
            run(&tables, 1, &[0x00, 0x80], b"", &mut reps, &mut out, CONTEXT),
            Err(InvalidDataKind::SequencesSection)
        );
        // A described table replaces the dictionary's.
        assert_eq!(tables.read_header(&[1, 0x00]), Ok((1, 2)));
        assert!(
            tables
                .literal_lengths
                .get(LITERAL_LENGTHS.predefined, None)
                .is_some()
        );
    }

    #[test]
    fn dictionary_tables_read_like_block_tables() {
        // Accuracy log 5 with all states on symbol 0 (see the dictionary
        // tests), then a log above each type's limit.
        let single = [0xf0, 0x03];
        for symbol in [
            SymbolType::LiteralLengths,
            SymbolType::Offsets,
            SymbolType::MatchLengths,
        ] {
            let (table, used) = read_table(symbol, &single).expect("valid");
            assert_eq!((table.log(), used), (5, 2));
        }
        // Log 9 (nibble 4) is beyond the offsets' limit of 8.
        assert_eq!(
            read_table(SymbolType::Offsets, &[0x04, 0, 0, 0]).map(|_| ()),
            Err(InvalidDataKind::FseTable)
        );
    }

    #[test]
    fn predefined_rows_equal_the_runtime_tables() {
        for (kind, counts, bases, bits) in [
            (
                LITERAL_LENGTHS,
                LL_DEFAULT_NORM.as_slice(),
                LL_BASE.as_slice(),
                LL_BITS.as_slice(),
            ),
            (
                OFFSETS,
                OF_DEFAULT_NORM.as_slice(),
                OF_BASE.as_slice(),
                OF_BITS.as_slice(),
            ),
            (
                MATCH_LENGTHS,
                ML_DEFAULT_NORM.as_slice(),
                ML_BASE.as_slice(),
                ML_BITS.as_slice(),
            ),
        ] {
            let mut table = SeqTable::default();
            table.fill(counts, kind.predefined.log, bases, bits);
            assert_eq!(kind.predefined, TableView::from(&table));
            assert_eq!(
                SeqTable::predefined_rows(
                    core::hint::black_box(counts),
                    kind.predefined.log,
                    bases,
                    bits,
                ),
                *kind.predefined.rows,
            );
            assert_eq!(
                SeqTable::symbol_rows(core::hint::black_box(bases), bits),
                *kind.symbol_rows,
            );
            let mut precomputed = SeqTable::default();
            precomputed.fill_rows(counts, kind.predefined.log, kind.symbol_rows);
            assert_eq!(table, precomputed);
        }
    }

    #[test]
    fn precomputed_alphabets_match_runtime_tables_for_every_symbol() {
        for (kind, bases, bits) in [
            (LITERAL_LENGTHS, LL_BASE.as_slice(), LL_BITS.as_slice()),
            (OFFSETS, OF_BASE.as_slice(), OF_BITS.as_slice()),
            (MATCH_LENGTHS, ML_BASE.as_slice(), ML_BITS.as_slice()),
        ] {
            for log in 5..=kind.max_log {
                for symbol in 0..bases.len() {
                    let mut counts = [0i16; SEQ_SYMBOLS];
                    counts[symbol] = 1;
                    counts[(symbol + 1) % bases.len()] = ((1 << log) - 1) as i16;
                    let counts = &counts[..bases.len()];
                    let mut reference = SeqTable::default();
                    reference.fill(counts, log, bases, bits);
                    let mut precomputed = SeqTable::default();
                    precomputed.fill_rows(counts, log, kind.symbol_rows);
                    assert_eq!(precomputed, reference, "log {log}, symbol {symbol}");
                }
            }
        }
    }

    #[test]
    fn predefined_tables_borrow_static_rows_across_modes_and_frame_starts() {
        let literal_lengths = |tables: &SequenceTables| {
            tables
                .literal_lengths
                .get(LITERAL_LENGTHS.predefined, None)
                .map(|table| (table.log, *table.rows))
        };
        let mut tables = SequenceTables::default();
        tables.read_header(&[1, 0x00]).expect("predefined modes");
        let predefined = literal_lengths(&tables).expect("static rows");
        assert_eq!(tables.retained_bytes(), 0);
        assert!(core::ptr::eq(
            tables
                .literal_lengths
                .get(LITERAL_LENGTHS.predefined, None)
                .expect("static rows")
                .rows,
            &LL_PREDEFINED,
        ));
        tables.read_header(&[1, 0xfc]).expect("repeat static rows");
        assert_eq!(literal_lengths(&tables), Some(predefined));
        // A frame start forgets the repeat mode; the next basic mode
        // selects the static rows again without any allocation.
        tables.reset(false);
        assert!(literal_lengths(&tables).is_none());
        assert_eq!(
            tables.read_header(&[1, 0xfc]),
            Err(InvalidDataKind::SequencesSection),
        );
        tables.read_header(&[1, 0x00]).expect("predefined modes");
        assert_eq!(literal_lengths(&tables), Some(predefined));
        assert_eq!(tables.retained_bytes(), 0);
        // An RLE table owns separate rows; selecting basic mode again
        // keeps that allocation for a later custom table.
        tables.read_header(&[1, 0x54, 0, 0, 0]).expect("RLE modes");
        let custom = literal_lengths(&tables).expect("RLE rows");
        assert_ne!(custom, predefined);
        tables.read_header(&[1, 0xfc]).expect("repeat custom rows");
        assert_eq!(literal_lengths(&tables), Some(custom));
        let retained = tables.retained_bytes();
        assert!(retained > 0);
        tables.reset(false);
        tables.read_header(&[1, 0x00]).expect("predefined modes");
        assert_eq!(literal_lengths(&tables), Some(predefined));
        assert_eq!(tables.retained_bytes(), retained);
        // Described tables also replace static rows and serve repeat mode.
        tables
            .read_header(&[1, 0xa8, 0xf0, 0x03, 0xf0, 0x03, 0xf0, 0x03])
            .expect("described modes");
        let described = literal_lengths(&tables).expect("described rows");
        assert_ne!(described, predefined);
        tables
            .read_header(&[1, 0xfc])
            .expect("repeat described rows");
        assert_eq!(literal_lengths(&tables), Some(described));
        tables.read_header(&[1, 0x00]).expect("predefined modes");
        assert_eq!(literal_lengths(&tables), Some(predefined));
    }

    #[test]
    fn reset_forgets_repeat_tables() {
        let mut tables = rle_tables(0, 0, 0);
        tables.reset(false);
        assert_eq!(
            tables.read_header(&[1, 0xfc]),
            Err(InvalidDataKind::SequencesSection)
        );
    }
}
