// SPDX-License-Identifier: MIT
//! Encoding prefix code definitions (RFC 7932 sections 3.4 and 3.5).
//!
//! The run-length tokenization of code lengths is ported from
//! `BrotliWriteHuffmanTree` in `c/enc/entropy_encode.c` of Google Brotli
//! (MIT license). krapfli tries every combination of run-length coding for
//! zero and non-zero lengths, plus the simple form, and keeps the cheapest.

use crate::bit_writer::BitSink;
use crate::ir::PrefixCode;
use crate::prefix::cl_code::{CL_CODE_LENS, ClCode, best_cl_code};
use crate::prefix::memo;
use crate::prefix::read::INITIAL_REPEAT_LEN;
use crate::prefix::rle::{
    FLAT_COSTS, RunCoster, Token, TokenCosts, costs_of, push_chain, token_histogram,
};
use crate::prefix::{CodeEffort, MAX_CODE_LENGTH_CODE_LEN, canonical_codes, optimal_code};
use crate::tables::{CODE_LENGTH_ORDER, NUM_CODE_LENGTH_SYMBOLS, alphabet_bits};

/// Bit patterns (LSB first) of the fixed code for code length code lengths 0..=5.
const CL_CODE_BITS: [u8; 6] = [0, 7, 3, 2, 1, 15];

/// Parse-and-rebuild rounds of the exact code length encoding.
const EXACT_ROUNDS: usize = 4;

/// A concrete encoding of one prefix code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixCodeEncoding {
    /// Simple form: 1 to 4 symbols listed explicitly.
    Simple {
        /// Symbols in stream order (shortest code first).
        symbols: Vec<u16>,
        /// Tree select bit (only for four symbols): lengths 1, 2, 3, 3.
        tree_select: bool,
        /// Total bits of this encoding.
        bits: u64,
    },
    /// Complex form: code length code followed by run-length coded lengths.
    Complex(ComplexEncoding),
}

/// The complex form of a prefix code definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexEncoding {
    hskip: u8,
    /// Last position in [`CODE_LENGTH_ORDER`] that is written.
    last: u8,
    /// Code length code lengths as written.
    cl_lengths: [u8; NUM_CODE_LENGTH_SYMBOLS],
    /// Bits used per code length symbol (0 for a one-symbol code length code).
    cl_bits: [u8; NUM_CODE_LENGTH_SYMBOLS],
    cl_codes: [u16; NUM_CODE_LENGTH_SYMBOLS],
    /// Code length symbols with their extra bits value.
    tokens: Vec<(u8, u8)>,
    bits: u64,
}

impl PrefixCodeEncoding {
    /// Total bits of this encoding.
    #[must_use]
    pub fn bits(&self) -> u64 {
        match self {
            Self::Simple { bits, .. } => *bits,
            Self::Complex(c) => c.bits,
        }
    }

    /// Code length token costs implied by this encoding's code length code.
    pub(crate) fn token_costs(&self) -> TokenCosts {
        match self {
            Self::Simple { .. } => FLAT_COSTS,
            Self::Complex(c) => costs_of(&c.cl_lengths, &c.cl_bits),
        }
    }
}

/// Bits needed to define `code` over an alphabet of `alphabet_size` symbols.
#[must_use]
pub fn encoded_code_cost(code: &PrefixCode, alphabet_size: u32) -> u64 {
    choose_encoding(code, alphabet_size).bits()
}

/// Chooses the cheapest encoding of `code` (which must be a valid code).
#[must_use]
pub fn choose_encoding(code: &PrefixCode, alphabet_size: u32) -> PrefixCodeEncoding {
    let lengths = match code {
        PrefixCode::Single(s) => return simple(Vec::from([*s]), false, alphabet_size),
        PrefixCode::Lengths(l) => l,
    };
    memo::encoding(lengths, alphabet_size, |l| fast_encoding(l, alphabet_size))
}

/// [`choose_encoding`] for a code given by its lengths.
fn fast_encoding(lengths: &[u8], alphabet_size: u32) -> PrefixCodeEncoding {
    let mut best: Option<PrefixCodeEncoding> = simple_from_lengths(lengths, alphabet_size);
    for (rle_nonzero, rle_zero) in [(false, false), (false, true), (true, false), (true, true)] {
        let tokens = tokenize(lengths, rle_nonzero, rle_zero);
        let candidate = PrefixCodeEncoding::Complex(complex(tokens));
        if best.as_ref().is_none_or(|b| candidate.bits() < b.bits()) {
            best = Some(candidate);
        }
    }
    best.unwrap_or_else(|| simple(Vec::from([0]), false, alphabet_size))
}

/// Chooses the cheapest encoding of `code` with the given effort; never
/// more bits than [`choose_encoding`].
#[must_use]
pub fn choose_encoding_with(
    code: &PrefixCode,
    alphabet_size: u32,
    effort: CodeEffort,
) -> PrefixCodeEncoding {
    let lengths = match (code, effort) {
        (_, CodeEffort::Fast) | (PrefixCode::Single(_), _) => {
            return choose_encoding(code, alphabet_size);
        }
        (PrefixCode::Lengths(l), _) => l,
    };
    let complex = PrefixCodeEncoding::Complex(exact_complex(lengths));
    match simple_from_lengths(lengths, alphabet_size) {
        Some(s) if s.bits() <= complex.bits() => s,
        _ => complex,
    }
}

/// Bits of the cheapest complex encoding of `lengths`, as
/// [`choose_encoding_with`] with an exact effort would find it.
#[cfg(test)]
pub(crate) fn exact_complex_bits(lengths: &[u8]) -> u64 {
    exact_complex(lengths).bits
}

/// The cheapest complex encoding found by iterating an optimal run-length
/// parse with an exact code length code, starting from every greedy variant.
fn exact_complex(lengths: &[u8]) -> ComplexEncoding {
    memo::complex(lengths, exact_complex_uncached)
}

fn exact_complex_uncached(lengths: &[u8]) -> ComplexEncoding {
    let mut best = complex_exact(tokenize(lengths, false, false));
    for (rle_nonzero, rle_zero) in [(false, true), (true, false), (true, true)] {
        let candidate = complex_exact(tokenize(lengths, rle_nonzero, rle_zero));
        if candidate.bits < best.bits {
            best = candidate;
        }
    }
    let starts = [costs_of(&best.cl_lengths, &best.cl_bits), FLAT_COSTS];
    for start in starts {
        if let Some(found) = iterate_parse(lengths, start)
            && found.bits < best.bits
        {
            best = found;
        }
    }
    best
}

/// Alternates optimal parsing and code length code choice from `costs`.
fn iterate_parse(lengths: &[u8], mut costs: TokenCosts) -> Option<ComplexEncoding> {
    let mut best: Option<ComplexEncoding> = None;
    for _ in 0..EXACT_ROUNDS {
        let tokens = RunCoster::new(&costs).tokens(lengths);
        let candidate = complex_exact(tokens);
        if best.as_ref().is_some_and(|b| candidate.bits >= b.bits) {
            break;
        }
        costs = costs_of(&candidate.cl_lengths, &candidate.cl_bits);
        best = Some(candidate);
    }
    best
}

/// Builds the complex encoding of `tokens` with the exact best code length code.
fn complex_exact(tokens: Vec<Token>) -> ComplexEncoding {
    match best_cl_code(&token_histogram(&tokens)) {
        Some(cl) => complex_with(tokens, &cl),
        None => complex(tokens),
    }
}

/// The complex encoding of `tokens` with code length code `cl`.
fn complex_with(tokens: Vec<Token>, cl: &ClCode) -> ComplexEncoding {
    let codes = canonical_codes(&cl.bits);
    let mut cl_codes = [0u16; NUM_CODE_LENGTH_SYMBOLS];
    for (dst, &src) in cl_codes.iter_mut().zip(codes.iter()) {
        *dst = src;
    }
    let extra = tokens
        .iter()
        .map(|&(s, _)| u64::from(token_extra_bits(s)))
        .fold(0u64, u64::saturating_add);
    ComplexEncoding {
        hskip: cl.hskip,
        last: cl.last,
        cl_lengths: cl.lengths,
        cl_bits: cl.bits,
        cl_codes,
        tokens,
        bits: cl
            .header_bits
            .saturating_add(cl.data_bits)
            .saturating_add(extra),
    }
}

fn simple(symbols: Vec<u16>, tree_select: bool, alphabet_size: u32) -> PrefixCodeEncoding {
    let n = u64::try_from(symbols.len()).unwrap_or(4);
    let width = u64::from(alphabet_bits(alphabet_size));
    let bits = 4u64
        .saturating_add(n.saturating_mul(width))
        .saturating_add(u64::from(n == 4));
    PrefixCodeEncoding::Simple {
        symbols,
        tree_select,
        bits,
    }
}

/// The simple form of `lengths`, if it has one.
fn simple_from_lengths(lengths: &[u8], alphabet_size: u32) -> Option<PrefixCodeEncoding> {
    let mut used: Vec<(u8, u16)> = Vec::new();
    for (sym, &len) in lengths.iter().enumerate() {
        if len != 0 {
            if used.len() == 4 {
                return None;
            }
            used.push((len, u16::try_from(sym).ok()?));
        }
    }
    used.sort_unstable();
    let shape: Vec<u8> = used.iter().map(|&(l, _)| l).collect();
    let tree_select = match shape.as_slice() {
        [1, 1] | [1, 2, 2] | [2, 2, 2, 2] => false,
        [1, 2, 3, 3] => true,
        _ => return None,
    };
    let symbols = used.iter().map(|&(_, s)| s).collect();
    Some(simple(symbols, tree_select, alphabet_size))
}

/// Run-length tokenization of `lengths` (trailing zeros are dropped).
fn tokenize(lengths: &[u8], rle_nonzero: bool, rle_zero: bool) -> Vec<(u8, u8)> {
    let end = lengths
        .iter()
        .rposition(|&l| l != 0)
        .map_or(0, |p| p.saturating_add(1));
    let body = lengths.get(..end).unwrap_or(&[]);
    let mut out = Vec::new();
    let mut prev = INITIAL_REPEAT_LEN;
    let mut i = 0usize;
    while let Some(&value) = body.get(i) {
        let mut reps = 1usize;
        if (value != 0 && rle_nonzero) || (value == 0 && rle_zero) {
            reps = body
                .get(i..)
                .map_or(1, |rest| rest.iter().take_while(|&&x| x == value).count());
        }
        if value == 0 {
            push_zero_run(&mut out, reps);
        } else {
            push_value_run(&mut out, prev, value, reps);
            prev = value;
        }
        i = i.saturating_add(reps.max(1));
    }
    out
}

/// Emits `reps` copies of non-zero `value` after a previous length `prev`.
fn push_value_run(out: &mut Vec<(u8, u8)>, prev: u8, value: u8, mut reps: usize) {
    if prev != value {
        out.push((value, 0));
        reps = reps.saturating_sub(1);
    }
    if reps == 7 {
        out.push((value, 0));
        reps = reps.saturating_sub(1);
    }
    if reps < 3 {
        out.extend(core::iter::repeat_n((value, 0), reps));
        return;
    }
    push_chain(out, 16, 2, reps);
}

/// Emits a run of `reps` zero lengths.
fn push_zero_run(out: &mut Vec<(u8, u8)>, mut reps: usize) {
    if reps == 11 {
        out.push((0, 0));
        reps = reps.saturating_sub(1);
    }
    if reps < 3 {
        out.extend(core::iter::repeat_n((0, 0), reps));
        return;
    }
    push_chain(out, 17, 3, reps);
}

/// Extra bits carried by a code length symbol.
const fn token_extra_bits(symbol: u8) -> u8 {
    match symbol {
        16 => 2,
        17 => 3,
        _ => 0,
    }
}

/// Builds the complex encoding of a token sequence.
fn complex(tokens: Vec<(u8, u8)>) -> ComplexEncoding {
    let mut histogram = [0u32; NUM_CODE_LENGTH_SYMBOLS];
    for &(sym, _) in &tokens {
        if let Some(h) = histogram.get_mut(usize::from(sym)) {
            *h = h.saturating_add(1);
        }
    }
    let mut cl_lengths = [0u8; NUM_CODE_LENGTH_SYMBOLS];
    let mut cl_bits = [0u8; NUM_CODE_LENGTH_SYMBOLS];
    let single = match optimal_code(&histogram, MAX_CODE_LENGTH_CODE_LEN) {
        Some(PrefixCode::Lengths(l)) => {
            for (dst, &src) in cl_lengths.iter_mut().zip(l.iter()) {
                *dst = src;
            }
            cl_bits = cl_lengths;
            false
        }
        Some(PrefixCode::Single(s)) => {
            // One code length symbol: any non-zero length works and costs
            // zero bits per token; 3 has a 2-bit header encoding.
            if let Some(slot) = cl_lengths.get_mut(usize::from(s)) {
                *slot = 3;
            }
            true
        }
        None => false,
    };
    let codes = canonical_codes(&cl_bits);
    let mut cl_codes = [0u16; NUM_CODE_LENGTH_SYMBOLS];
    for (dst, &src) in cl_codes.iter_mut().zip(codes.iter()) {
        *dst = src;
    }
    let ordered = CODE_LENGTH_ORDER.map(|s| cl_lengths.get(s).copied().unwrap_or(0));
    let hskip: u8 = match ordered {
        [0, 0, 0, ..] => 3,
        [0, 0, ..] => 2,
        _ => 0,
    };
    let last = if single {
        17
    } else {
        ordered.iter().rposition(|&l| l != 0).unwrap_or(17)
    };
    let last = u8::try_from(last).unwrap_or(17);
    let mut bits = 2u64;
    for &len in ordered
        .iter()
        .take(usize::from(last).saturating_add(1))
        .skip(usize::from(hskip))
    {
        bits = bits.saturating_add(u64::from(
            CL_CODE_LENS.get(usize::from(len)).copied().unwrap_or(0),
        ));
    }
    for &(sym, _) in &tokens {
        let per = cl_bits.get(usize::from(sym)).copied().unwrap_or(0);
        bits = bits
            .saturating_add(u64::from(per))
            .saturating_add(u64::from(token_extra_bits(sym)));
    }
    ComplexEncoding {
        hskip,
        last,
        cl_lengths,
        cl_bits,
        cl_codes,
        tokens,
        bits,
    }
}

/// Writes `encoding` for an alphabet of `alphabet_size` symbols.
pub(crate) fn write_encoding<S: BitSink>(
    sink: &mut S,
    encoding: &PrefixCodeEncoding,
    alphabet_size: u32,
) {
    match encoding {
        PrefixCodeEncoding::Simple {
            symbols,
            tree_select,
            ..
        } => {
            sink.put(2, 1);
            let n = u64::try_from(symbols.len()).unwrap_or(1);
            sink.put(2, n.saturating_sub(1));
            let width = alphabet_bits(alphabet_size);
            for &s in symbols {
                sink.put(width, u64::from(s));
            }
            if symbols.len() == 4 {
                sink.put(1, u64::from(*tree_select));
            }
        }
        PrefixCodeEncoding::Complex(c) => write_complex(sink, c),
    }
}

fn write_complex<S: BitSink>(sink: &mut S, c: &ComplexEncoding) {
    sink.put(2, u64::from(c.hskip));
    let positions = usize::from(c.last).saturating_add(1);
    for &sym in CODE_LENGTH_ORDER
        .iter()
        .take(positions)
        .skip(usize::from(c.hskip))
    {
        let len = usize::from(c.cl_lengths.get(sym).copied().unwrap_or(0));
        let nbits = CL_CODE_LENS.get(len).copied().unwrap_or(0);
        let pattern = CL_CODE_BITS.get(len).copied().unwrap_or(0);
        sink.put(u32::from(nbits), u64::from(pattern));
    }
    for &(sym, extra) in &c.tokens {
        let i = usize::from(sym);
        let nbits = c.cl_bits.get(i).copied().unwrap_or(0);
        let code = c.cl_codes.get(i).copied().unwrap_or(0);
        sink.put(u32::from(nbits), u64::from(code));
        let extra_bits = token_extra_bits(sym);
        if extra_bits != 0 {
            sink.put(u32::from(extra_bits), u64::from(extra));
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use crate::bit_reader::BitReader;
    use crate::bit_writer::{BitCounter, BitWriter};
    use crate::error::Budget;
    use crate::prefix::read::read_prefix_code;

    fn round_trip(code: &PrefixCode, alphabet: u32) -> u64 {
        let fast = round_trip_with(code, alphabet, CodeEffort::Fast);
        let exact = round_trip_with(code, alphabet, CodeEffort::Exact);
        assert!(exact <= fast, "exact {exact} > fast {fast}");
        if let PrefixCode::Lengths(l) = code
            && simple_from_lengths(l, alphabet).is_none()
        {
            assert_eq!(exact_complex_bits(l), exact);
        }
        fast
    }

    fn round_trip_with(code: &PrefixCode, alphabet: u32, effort: CodeEffort) -> u64 {
        let enc = choose_encoding_with(code, alphabet, effort);
        let mut w = BitWriter::new();
        write_encoding(&mut w, &enc, alphabet);
        let mut counter = BitCounter::new(0);
        write_encoding(&mut counter, &enc, alphabet);
        assert_eq!(w.bit_len(), enc.bits());
        assert_eq!(counter.bit_len(), enc.bits());
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        let back = read_prefix_code(&mut r, alphabet, &mut Budget::new(usize::MAX)).unwrap();
        assert_eq!(&back, code);
        enc.bits()
    }

    #[test]
    fn simple_forms() {
        assert_eq!(round_trip(&PrefixCode::Single(200), 256), 12);
        let mut l = vec![0u8; 704];
        l[5] = 1;
        l[700] = 1;
        assert_eq!(round_trip(&PrefixCode::Lengths(l.clone()), 704), 24);
        l[5] = 2;
        l[6] = 3;
        l[7] = 3;
        assert_eq!(round_trip(&PrefixCode::Lengths(l), 704), 45);
    }

    #[test]
    fn complex_forms() {
        round_trip(&PrefixCode::Lengths(vec![8; 256]), 256);
        let mut skewed: Vec<u8> = (1..=15).collect();
        skewed.push(15);
        skewed.resize(256, 0);
        round_trip(&PrefixCode::Lengths(skewed), 256);
        let mut sparse = vec![0u8; 704];
        for (i, s) in sparse.iter_mut().enumerate().skip(100).take(64) {
            *s = if i < 164 { 6 } else { 0 };
        }
        round_trip(&PrefixCode::Lengths(sparse), 704);
    }

    fn random_hist(alphabet: usize, next: &mut impl FnMut() -> u32) -> Vec<u32> {
        let mut hist = vec![0u32; alphabet];
        let mut i = 0usize;
        while i < hist.len() {
            let run = (next() % 40) as usize + 1;
            let value = if next().is_multiple_of(3) {
                0
            } else {
                next() % 1000 + 1
            };
            let jitter = u32::from(next().is_multiple_of(4));
            hist.iter_mut()
                .skip(i)
                .take(run)
                .for_each(|h| *h = value + jitter);
            i += run;
        }
        hist
    }

    #[test]
    fn random_histograms_round_trip() {
        let mut seed = 0x1234_5678u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as u32
        };
        for alphabet in [26u32, 64, 256, 704] {
            for _ in 0..60 {
                let hist = random_hist(alphabet as usize, &mut next);
                round_trip(&optimal_code(&hist, 15).unwrap(), alphabet);
            }
        }
    }

    #[test]
    fn tokenize_respects_runs() {
        let t = tokenize(
            &[0; 11].iter().copied().chain([1, 1]).collect::<Vec<_>>(),
            true,
            true,
        );
        assert_eq!(t[0], (0, 0));
        let t = tokenize(&[8, 8, 8, 8, 8, 8, 8], true, false);
        assert!(t.iter().all(|&(s, _)| s == 16 || s == 8));
        assert_eq!(tokenize(&[0, 0], true, true).len(), 0);
        let mut w = BitWriter::new();
        write_encoding(&mut w, &simple(vec![1, 2, 3, 4], true, 8), 8);
        assert_eq!(w.bit_len(), 4 + 12 + 1);
    }

    #[test]
    fn token_costs_of_simple_and_complex_encodings() {
        let simple = choose_encoding(&PrefixCode::Single(3), 8);
        assert!(matches!(simple, PrefixCodeEncoding::Simple { .. }));
        assert_eq!(simple.token_costs(), FLAT_COSTS);
        let lengths: Vec<u8> = (0..64).map(|i| 5 + u8::from(i % 3 == 0)).collect();
        let code = PrefixCode::Lengths(lengths);
        let enc = choose_encoding(&code, 64);
        assert!(matches!(enc, PrefixCodeEncoding::Complex(_)));
        assert_ne!(enc.token_costs(), FLAT_COSTS);
    }

    #[test]
    fn empty_token_sequences_still_produce_a_wellformed_encoding() {
        let enc = complex(Vec::new());
        assert_eq!(enc.tokens.len(), 0);
        assert_eq!(enc.cl_bits, [0; NUM_CODE_LENGTH_SYMBOLS]);
        let exact = complex_exact(Vec::new());
        assert_eq!(exact, enc);
        // A single repeated token needs a one-symbol code length code (zero bits per token).
        let one = complex(Vec::from([(8, 0), (8, 0)]));
        assert_eq!(one.cl_bits, [0; NUM_CODE_LENGTH_SYMBOLS]);
        assert_eq!(
            one.cl_lengths
                .iter()
                .map(|&l| u32::from(l == 3))
                .sum::<u32>(),
            1
        );
        assert_eq!(one.cl_lengths.get(8), Some(&3));
    }
}

#[cfg(test)]
mod pin_tests;
