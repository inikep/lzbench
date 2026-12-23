// SPDX-License-Identifier: MIT
//! Serialisation of prefix codes: the run-length coded code-length
//! sequence, the code-length code, and the "simple" form for small
//! alphabets (`c/enc/brotli_bit_stream.c` of the pinned reference).

use alloc::vec::Vec;

use super::super::bits::{BitWriter, ByteBuffer};
use super::super::constants::{
    CODE_LENGTH_CODES, INITIAL_REPEATED_CODE_LENGTH, NUM_COMMAND_SYMBOLS,
    REPEAT_PREVIOUS_CODE_LENGTH, REPEAT_ZERO_CODE_LENGTH,
};
use super::super::tables::{
    CODE_LENGTH_HUFFMAN_DEPTHS, CODE_LENGTH_HUFFMAN_SYMBOLS, STORAGE_ORDER,
};
use super::{HuffmanNode, convert_bit_depths_to_symbols, create_huffman_tree};
use crate::cast::{low_u8, usize_to_u64};
use crate::ix;

/// Scratch buffers for the RLE form of a code-length sequence.
struct CodeLengthRuns {
    symbols: [u8; NUM_COMMAND_SYMBOLS],
    extra_bits: [u8; NUM_COMMAND_SYMBOLS],
    len: usize,
}

impl CodeLengthRuns {
    const fn new() -> Self {
        Self {
            symbols: [0; NUM_COMMAND_SYMBOLS],
            extra_bits: [0; NUM_COMMAND_SYMBOLS],
            len: 0,
        }
    }

    fn push(&mut self, symbol: u8, extra: u8) {
        if self.len < NUM_COMMAND_SYMBOLS {
            ix::set(&mut self.symbols, self.len, symbol);
            ix::set(&mut self.extra_bits, self.len, extra);
            self.len = self.len.saturating_add(1);
        }
    }

    fn reverse(&mut self, start: usize) {
        ix::sub_mut(&mut self.symbols, start..self.len).reverse();
        ix::sub_mut(&mut self.extra_bits, start..self.len).reverse();
    }

    /// The run symbols and their extra bits.
    fn entries(&self) -> impl Iterator<Item = (u8, u8)> {
        let symbols = ix::head(&self.symbols, self.len);
        let extra_bits = ix::head(&self.extra_bits, self.len);
        symbols.iter().copied().zip(extra_bits.iter().copied())
    }

    /// Emits `repetitions` copies of a non-zero `value`.
    fn write_repetitions(&mut self, previous_value: u8, value: u8, mut repetitions: usize) {
        if previous_value != value {
            self.push(value, 0);
            repetitions = repetitions.saturating_sub(1);
        }
        if repetitions == 7 {
            self.push(value, 0);
            repetitions = repetitions.saturating_sub(1);
        }
        if repetitions < 3 {
            for _ in 0..repetitions {
                self.push(value, 0);
            }
            return;
        }
        let start = self.len;
        repetitions = repetitions.saturating_sub(3);
        loop {
            self.push(
                low_u8(REPEAT_PREVIOUS_CODE_LENGTH),
                low_u8(repetitions & 0x3),
            );
            repetitions >>= 2;
            if repetitions == 0 {
                break;
            }
            repetitions = repetitions.saturating_sub(1);
        }
        self.reverse(start);
    }

    /// Emits `repetitions` zero code lengths.
    fn write_zero_repetitions(&mut self, mut repetitions: usize) {
        if repetitions == 11 {
            self.push(0, 0);
            repetitions = repetitions.saturating_sub(1);
        }
        if repetitions < 3 {
            for _ in 0..repetitions {
                self.push(0, 0);
            }
            return;
        }
        let start = self.len;
        repetitions = repetitions.saturating_sub(3);
        loop {
            self.push(low_u8(REPEAT_ZERO_CODE_LENGTH), low_u8(repetitions & 0x7));
            repetitions >>= 3;
            if repetitions == 0 {
                break;
            }
            repetitions = repetitions.saturating_sub(1);
        }
        self.reverse(start);
    }
}

/// Decides whether run-length coding pays off for zero and non-zero lengths.
fn decide_over_rle_use(depth: &[u8], length: usize) -> (bool, bool) {
    let depth = ix::head(depth, length);
    let mut total_reps_zero = 0usize;
    let mut total_reps_non_zero = 0usize;
    let mut count_reps_zero = 1usize;
    let mut count_reps_non_zero = 1usize;
    let mut i = 0usize;
    while i < depth.len() {
        let value = ix::at(depth, i);
        // A run in range is at least one long; `max` only guards the loop.
        let reps = super::super::scan::run_end_u8(depth, i)
            .saturating_sub(i)
            .max(1);
        if reps >= 3 && value == 0 {
            total_reps_zero = total_reps_zero.saturating_add(reps);
            count_reps_zero = count_reps_zero.saturating_add(1);
        }
        if reps >= 4 && value != 0 {
            total_reps_non_zero = total_reps_non_zero.saturating_add(reps);
            count_reps_non_zero = count_reps_non_zero.saturating_add(1);
        }
        i = i.saturating_add(reps);
    }
    (
        total_reps_non_zero > count_reps_non_zero.saturating_mul(2),
        total_reps_zero > count_reps_zero.saturating_mul(2),
    )
}

/// Builds the RLE representation of `depth[..length]`.
fn write_huffman_tree(depth: &[u8], length: usize) -> CodeLengthRuns {
    let mut runs = CodeLengthRuns::new();
    let mut previous_value = INITIAL_REPEATED_CODE_LENGTH;

    let depth = ix::head(depth, length);
    let depth = ix::head(depth, super::super::scan::trim_zeros_u8(depth));

    let (use_rle_for_non_zero, use_rle_for_zero) = if length > 50 {
        decide_over_rle_use(depth, depth.len())
    } else {
        (false, false)
    };

    let mut i = 0usize;
    while i < depth.len() {
        let value = ix::at(depth, i);
        let mut reps = 1usize;
        if (value != 0 && use_rle_for_non_zero) || (value == 0 && use_rle_for_zero) {
            // A run in range is at least one long; `max` only guards the loop.
            reps = super::super::scan::run_end_u8(depth, i)
                .saturating_sub(i)
                .max(1);
        }
        if value == 0 {
            runs.write_zero_repetitions(reps);
        } else {
            runs.write_repetitions(previous_value, value, reps);
            previous_value = value;
        }
        i = i.saturating_add(reps);
    }
    runs
}

/// Stores the code that compresses the code-length alphabet itself.
fn store_code_length_code(
    num_codes: i32,
    bitdepth: &[u8; CODE_LENGTH_CODES],
    w: &mut BitWriter<'_, impl ByteBuffer + ?Sized>,
) {
    let codes_to_store = if num_codes > 1 {
        STORAGE_ORDER
            .iter()
            .rposition(|&order| ix::at(bitdepth, order) != 0)
            .map_or(0, |last| last.saturating_add(1))
    } else {
        CODE_LENGTH_CODES
    };
    let mut skip_some = 0usize;
    let [first, second, third, ..] = STORAGE_ORDER;
    if ix::at(bitdepth, first) == 0 && ix::at(bitdepth, second) == 0 {
        skip_some = if ix::at(bitdepth, third) == 0 { 3 } else { 2 };
    }
    w.write(2, usize_to_u64(skip_some));
    for &order in ix::sub(&STORAGE_ORDER, skip_some..codes_to_store) {
        let l = usize::from(ix::at(bitdepth, order));
        w.write(
            u32::from(ix::at(&CODE_LENGTH_HUFFMAN_DEPTHS, l)),
            u64::from(ix::at(&CODE_LENGTH_HUFFMAN_SYMBOLS, l)),
        );
    }
}

/// Serialises `depths[..num]` as a Brotli prefix-code description.
pub(crate) fn store_huffman_tree(
    depths: &[u8],
    num: usize,
    tree: &mut Vec<HuffmanNode>,
    w: &mut BitWriter<'_, impl ByteBuffer + ?Sized>,
) {
    let runs = write_huffman_tree(depths, num);

    let mut histogram = [0u32; CODE_LENGTH_CODES];
    for (symbol, _) in runs.entries() {
        if let Some(count) = histogram.get_mut(usize::from(symbol)) {
            *count = count.saturating_add(1);
        }
    }

    let mut used = histogram
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count != 0)
        .map(|(i, _)| i);
    let first_used = used.next();
    let num_codes: i32 = match (first_used, used.next()) {
        (None, _) => 0,
        (Some(_), None) => 1,
        (Some(_), Some(_)) => 2,
    };
    let code = first_used.unwrap_or(0);

    let mut bitdepth = [0u8; CODE_LENGTH_CODES];
    let mut symbols = [0u16; CODE_LENGTH_CODES];
    create_huffman_tree(&histogram, CODE_LENGTH_CODES, 5, tree, &mut bitdepth);
    convert_bit_depths_to_symbols(&bitdepth, CODE_LENGTH_CODES, &mut symbols);

    store_code_length_code(num_codes, &bitdepth, w);

    if num_codes == 1 {
        ix::set(&mut bitdepth, code, 0);
    }

    for (symbol, extra) in runs.entries() {
        let code_ix = usize::from(symbol);
        w.write(
            u32::from(ix::at(&bitdepth, code_ix)),
            u64::from(ix::at(&symbols, code_ix)),
        );
        if code_ix == REPEAT_PREVIOUS_CODE_LENGTH {
            w.write(2, u64::from(extra));
        } else if code_ix == REPEAT_ZERO_CODE_LENGTH {
            w.write(3, u64::from(extra));
        }
    }
}

/// Stores a "simple" prefix code of up to four symbols.
fn store_simple_code(
    depth: &[u8],
    symbols: &mut [usize; 4],
    count: usize,
    max_bits: u32,
    w: &mut BitWriter<'_, impl ByteBuffer + ?Sized>,
) {
    w.write(2, 1);
    w.write(2, usize_to_u64(count.saturating_sub(1)));
    for i in 0..count {
        for j in i.saturating_add(1)..count {
            let depth_of = |k: usize| ix::at(depth, ix::at(symbols, k));
            if depth_of(j) < depth_of(i)
                && let Some((head, tail)) = symbols.split_at_mut_checked(j)
                && let (Some(left), Some(right)) = (head.get_mut(i), tail.first_mut())
            {
                core::mem::swap(left, right);
            }
        }
    }
    for &symbol in ix::head(symbols, count) {
        w.write(max_bits, usize_to_u64(symbol));
    }
    if count == 4 {
        w.write(1, u64::from(ix::at(depth, symbols[0]) == 1));
    }
}

/// How many histogram entries a code covers, and the alphabet size that
/// sets how many bits a symbol index takes in the simple form.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Alphabet {
    pub(crate) histogram_length: usize,
    pub(crate) alphabet_size: usize,
}

/// Where a built code goes: the depth and the bit pattern of each symbol.
pub(crate) struct CodeTables<'a> {
    pub(crate) depth: &'a mut [u8],
    pub(crate) bits: &'a mut [u16],
}

/// Builds a prefix code from `histogram` and writes its description.
///
/// Mirrors `BuildAndStoreHuffmanTree` from `c/enc/brotli_bit_stream.c`: an
/// alphabet with at most four used symbols gets the compact "simple" form,
/// everything else the run-length coded one. `alphabet.alphabet_size` is only
/// used to work out how many bits a symbol index takes in the simple form,
/// which is why it can differ from `histogram.len()`.
///
/// `code` receives the code, so the caller can then write symbols with it.
pub(crate) fn build_and_store_huffman_tree(
    histogram: &[u32],
    alphabet: Alphabet,
    tree: &mut Vec<HuffmanNode>,
    code: CodeTables<'_>,
    w: &mut BitWriter<'_, impl ByteBuffer + ?Sized>,
) {
    let Alphabet {
        histogram_length,
        alphabet_size,
    } = alphabet;
    let CodeTables { depth, bits } = code;
    let (count, mut symbols) = first_used_symbols(histogram, histogram_length);

    let mut max_bits = 0u32;
    let mut max_bits_counter = alphabet_size.saturating_sub(1);
    while max_bits_counter != 0 {
        max_bits_counter >>= 1;
        max_bits = max_bits.saturating_add(1);
    }

    if count <= 1 {
        w.write(4, 1);
        w.write(max_bits, usize_to_u64(symbols[0]));
        ix::set(depth, symbols[0], 0);
        ix::set(bits, symbols[0], 0);
        return;
    }

    ix::head_mut(depth, histogram_length).fill(0);
    create_huffman_tree(histogram, histogram_length, 15, tree, depth);
    convert_bit_depths_to_symbols(depth, histogram_length, bits);

    if count <= 4 {
        store_simple_code(depth, &mut symbols, count, max_bits, w);
    } else {
        store_huffman_tree(depth, histogram_length, tree, w);
    }
}

/// Counts the used symbols of `histogram[..histogram_length]`, stopping once
/// there are more than five, and returns the count with the first four.
fn first_used_symbols(histogram: &[u32], histogram_length: usize) -> (usize, [usize; 4]) {
    let mut count = 0usize;
    let mut symbols = [0usize; 4];
    for (symbol, &occurrences) in histogram.iter().enumerate().take(histogram_length) {
        if occurrences == 0 {
            continue;
        }
        if count < 4 {
            ix::set(&mut symbols, count, symbol);
        } else if count > 4 {
            break;
        }
        count = count.saturating_add(1);
    }
    (count, symbols)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use super::*;
    use crate::shared::huffman::tree_capacity;

    #[test]
    fn fifty_code_lengths_are_written_without_run_length_codes() {
        // Run-length coding is considered only past fifty lengths.
        let runs = write_huffman_tree(&[7u8; 50], 50);
        assert_eq!(runs.len, 50);
        assert!(runs.symbols[..50].iter().all(|&symbol| symbol == 7));
        let runs = write_huffman_tree(&[7u8; 51], 51);
        assert!(runs.len < 51);
    }

    #[test]
    fn counting_used_symbols_stops_at_five() {
        let histogram = [1u32; 10];
        assert_eq!(first_used_symbols(&histogram, 10), (5, [0, 1, 2, 3]));
        assert_eq!(first_used_symbols(&histogram, 3), (3, [0, 1, 2, 0]));
    }

    #[test]
    fn code_length_runs_collapse_long_stretches() {
        let mut depth = vec![0u8; 256];
        depth[0] = 1;
        depth[255] = 1;
        let runs = write_huffman_tree(&depth, 256);
        assert!(runs.len < 20);
        assert!(runs.symbols[..runs.len].contains(&(REPEAT_ZERO_CODE_LENGTH as u8)));
    }

    #[test]
    fn code_length_runs_use_repeat_previous_for_flat_codes() {
        let depth = vec![8u8; 256];
        let runs = write_huffman_tree(&depth, 256);
        assert!(runs.len < 20);
        assert!(
            runs.symbols[..runs.len].contains(&(REPEAT_PREVIOUS_CODE_LENGTH as u8)),
            "expected a repeat-previous run"
        );
    }

    #[test]
    fn short_alphabets_never_use_run_length_coding() {
        let depth = vec![4u8; 20];
        let runs = write_huffman_tree(&depth, 20);
        assert_eq!(runs.len, 20);
    }

    #[test]
    fn store_huffman_tree_round_trips_a_flat_command_code() {
        let depths = vec![4u8; NUM_COMMAND_SYMBOLS];
        let mut storage = vec![0u8; 4096];
        let mut w = BitWriter::new(&mut storage, 0);
        let mut tree = vec![HuffmanNode::default(); tree_capacity(NUM_COMMAND_SYMBOLS)];
        store_huffman_tree(&depths, NUM_COMMAND_SYMBOLS, &mut tree, &mut w);
        assert!(!w.overflowed());
        assert!(w.position() > 0);
    }

    #[test]
    fn store_huffman_tree_handles_a_single_code_length() {
        let mut depths = vec![0u8; 64];
        depths[3] = 1;
        depths[9] = 1;
        let mut storage = vec![0u8; 1024];
        let mut w = BitWriter::new(&mut storage, 0);
        let mut tree = vec![HuffmanNode::default(); tree_capacity(NUM_COMMAND_SYMBOLS)];
        store_huffman_tree(&depths, 64, &mut tree, &mut w);
        assert!(!w.overflowed());
    }
}
