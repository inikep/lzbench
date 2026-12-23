// SPDX-License-Identifier: MIT
//! Context map encoding (RFC 7932 section 7.3): every useful run-length
//! limit and both move-to-front settings are tried, and the cheapest is kept.

use crate::bit_writer::BitSink;
use crate::checked;
use crate::encode::code_table::CodeTable;
use crate::error::Error;
use crate::prefix::optimize::search_code_within;
use crate::prefix::work::Work;
use crate::prefix::{CodeEffort, MAX_CODE_LEN, optimal_code};

#[cfg(test)]
mod budget_tests;
mod relabel;
mod runs;

/// Largest `RLEMAX` the format allows.
const MAX_RLE: u32 = 16;
/// Parse-and-rebuild rounds when zero runs are chosen by cost.
const MAP_ROUNDS: usize = 4;
/// Best variants refined with the code length search.
const SEARCHED_VARIANTS: usize = 2;

/// A chosen context map encoding (for maps with two or more trees).
#[derive(Debug, Clone)]
pub(crate) struct ContextMapEncoding {
    rle_max: u32,
    imtf: bool,
    /// Symbols with run-length extra bits (`(symbol, extra)`).
    symbols: Vec<(u16, u32)>,
    code: CodeTable,
    bits: u64,
    /// Tree written at each position (empty: trees in their own order).
    order: Vec<usize>,
}

impl ContextMapEncoding {
    /// Bits of the encoding, excluding the `NTREES` field.
    #[cfg(test)]
    pub(crate) fn bits(&self) -> u64 {
        self.bits
    }
}

/// Forward move-to-front transform.
pub(crate) fn move_to_front(values: &[u8]) -> Vec<u8> {
    let mut mtf: [u8; 256] = core::array::from_fn(|i| u8::try_from(i).unwrap_or(0));
    let mut out = checked::with_capacity(values.len());
    for &v in values {
        let index = mtf.iter().position(|&x| x == v).unwrap_or(0);
        out.push(u8::try_from(index).unwrap_or(0));
        checked::move_to_front(&mut mtf, index);
    }
    out
}

/// Tokenizes `values` with zero runs up to code `rle_max`.
fn tokenize(values: &[u8], rle_max: u32) -> Vec<(u16, u32)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while let Some(&v) = values.get(i) {
        if v != 0 {
            let sym = u32::from(v).saturating_add(rle_max);
            out.push((u16::try_from(sym).unwrap_or(0), 0));
            i = i.saturating_add(1);
            continue;
        }
        let run = values
            .get(i..)
            .map_or(0, |r| r.iter().take_while(|&&x| x == 0).count());
        push_zero_run(&mut out, u32::try_from(run).unwrap_or(u32::MAX), rle_max);
        i = i.saturating_add(run);
    }
    out
}

fn push_zero_run(out: &mut Vec<(u16, u32)>, mut run: u32, rle_max: u32) {
    if rle_max == 0 {
        out.extend(core::iter::repeat_n(
            (0, 0),
            usize::try_from(run).unwrap_or(0),
        ));
        return;
    }
    let longest = 2u32.wrapping_shl(rle_max).saturating_sub(1);
    while run >= longest.saturating_add(1) {
        out.push((
            u16::try_from(rle_max).unwrap_or(0),
            1u32.wrapping_shl(rle_max).saturating_sub(1),
        ));
        run = run.saturating_sub(longest);
    }
    if run > 0 {
        let prefix = 31u32.saturating_sub(run.leading_zeros());
        let extra = run.saturating_sub(1u32.wrapping_shl(prefix));
        out.push((u16::try_from(prefix).unwrap_or(0), extra));
    }
}

/// Histogram of `symbols` over `alphabet` and their run-length extra bits.
fn symbol_histogram(
    symbols: &[(u16, u32)],
    alphabet: u32,
    rle_max: u32,
) -> Option<(Vec<u32>, u64)> {
    let mut histogram = checked::filled(usize::try_from(alphabet).ok()?, 0u32)?;
    let mut extra_bits = 0u64;
    for &(sym, _) in symbols {
        let slot = histogram.get_mut(usize::from(sym))?;
        *slot = slot.saturating_add(1);
        if sym != 0 && u32::from(sym) <= rle_max {
            extra_bits = extra_bits.saturating_add(u64::from(sym));
        }
    }
    Some((histogram, extra_bits))
}

/// The code for a context map symbol histogram at `effort`.
fn symbol_code(
    histogram: &[u32],
    alphabet: u32,
    effort: CodeEffort,
    work: &mut Work,
) -> Option<CodeTable> {
    let code = match effort {
        CodeEffort::Search => search_code_within(histogram, alphabet, work)?,
        _ => optimal_code(histogram, MAX_CODE_LEN)?,
    };
    Some(CodeTable::with_effort(code, alphabet, effort))
}

/// Measures `symbols` coded with a code built at `effort`.
fn measured(
    symbols: Vec<(u16, u32)>,
    shape: (u32, u32, bool),
    effort: CodeEffort,
    work: &mut Work,
) -> Option<ContextMapEncoding> {
    let (num_trees, rle_max, imtf) = shape;
    let alphabet = num_trees.saturating_add(rle_max);
    let (histogram, extra_bits) = symbol_histogram(&symbols, alphabet, rle_max)?;
    let code = symbol_code(&histogram, alphabet, effort, work)?;
    let data = code.data_bits(&histogram)?;
    let header = if rle_max == 0 { 1u64 } else { 5 };
    let bits = header
        .saturating_add(code.encoding_bits())
        .saturating_add(data)
        .saturating_add(extra_bits)
        .saturating_add(1);
    Some(ContextMapEncoding {
        rle_max,
        imtf,
        symbols,
        code,
        bits,
        order: Vec::new(),
    })
}

/// Encodes one variant and measures it.
fn variant(values: &[u8], num_trees: u32, rle_max: u32, imtf: bool) -> Option<ContextMapEncoding> {
    let symbols = tokenize(values, rle_max);
    measured(
        symbols,
        (num_trees, rle_max, imtf),
        CodeEffort::Fast,
        &mut Work::unlimited(),
    )
}

/// Re-tokenizes zero runs optimally under the costs of `start`'s code and
/// rebuilds the code at `effort`, while the total shrinks and `work` lasts.
/// Each round costs one work unit per value.
fn refine(
    values: &[u8],
    start: ContextMapEncoding,
    effort: CodeEffort,
    work: &mut Work,
) -> ContextMapEncoding {
    let num_trees = start.code.alphabet().saturating_sub(start.rle_max);
    let shape = (num_trees, start.rle_max, start.imtf);
    let round_units = u64::try_from(values.len()).unwrap_or(u64::MAX);
    let mut best = start;
    if let Some(again) = measured(best.symbols.clone(), shape, effort, work)
        && again.bits < best.bits
    {
        best = again;
    }
    for _ in 0..MAP_ROUNDS {
        if !work.charge(round_units) {
            break;
        }
        let costs = best.code.symbol_costs();
        let Some(symbols) = runs::optimal_tokens(values, best.rle_max, &costs) else {
            break;
        };
        match measured(symbols, shape, effort, work) {
            Some(c) if c.bits < best.bits => best = c,
            _ => break,
        }
    }
    best
}

/// Chooses the cheapest encoding of `map` for `num_trees >= 2` trees; with
/// [`CodeEffort::Search`] the trees may also be renumbered, and the code
/// search spends from `work`.
#[cfg(test)]
pub(crate) fn encode_context_map(
    map: &[u8],
    num_trees: u32,
    effort: CodeEffort,
    work: &mut Work,
) -> Option<ContextMapEncoding> {
    MapEncoder::new(map, num_trees).encode(effort, work)
}

/// The tree written at each position: `order[i]` is the tree of number `i`.
pub(crate) fn tree_order(enc: Option<&ContextMapEncoding>, num_trees: usize) -> Vec<usize> {
    match enc {
        Some(e) if !e.order.is_empty() => e.order.clone(),
        _ => (0..num_trees).collect(),
    }
}

/// Encodes one context map at any effort, sharing the work of
/// [`CodeEffort::Exact`] with [`CodeEffort::Search`].
pub(crate) struct MapEncoder<'m> {
    map: &'m [u8],
    num_trees: u32,
    /// The refined variants of the map itself, once computed.
    plain: Option<Variants>,
}

impl<'m> MapEncoder<'m> {
    /// An encoder for `map` with `num_trees >= 2` trees.
    pub(crate) fn new(map: &'m [u8], num_trees: u32) -> Self {
        Self {
            map,
            num_trees,
            plain: None,
        }
    }

    /// The cheapest encoding found at `effort`; the code search spends from `work`.
    pub(crate) fn encode(
        &mut self,
        effort: CodeEffort,
        work: &mut Work,
    ) -> Option<ContextMapEncoding> {
        match effort {
            CodeEffort::Fast => encode_fast(self.map, self.num_trees),
            CodeEffort::Exact => self.plain()?.refined.first().cloned(),
            CodeEffort::Search => self.search(work),
        }
    }

    /// The refined variants of the map itself, computed once (at the cost
    /// of [`CodeEffort::Exact`], so outside any search budget).
    fn plain(&mut self) -> Option<&Variants> {
        if self.plain.is_none() {
            let mut unmetered = Work::unlimited();
            self.plain = Some(Variants::refined(
                self.map.to_vec(),
                self.num_trees,
                &mut unmetered,
            )?);
        }
        self.plain.as_ref()
    }

    /// The search: the best variants refined with the code search, for the
    /// map itself and for the most promising renumbering of its trees. All
    /// of it beyond the work of [`CodeEffort::Exact`] spends from `work`.
    fn search(&mut self, work: &mut Work) -> Option<ContextMapEncoding> {
        let num_trees = self.num_trees;
        let mut best = self.plain()?.searched(work)?;
        let trees = usize::try_from(num_trees).ok()?;
        let Some(orders) = relabel::candidate_orders(self.map, trees) else {
            return Some(best);
        };
        let mut quick: Option<(u64, Variants, Vec<usize>)> = None;
        for order in orders {
            if work.exhausted() {
                break;
            }
            let values = relabel::relabel(self.map, &order)?;
            let Some(v) = Variants::refined(values, num_trees, work) else {
                continue;
            };
            let bits = v.refined.first().map_or(u64::MAX, |c| c.bits);
            if quick.as_ref().is_none_or(|(q, _, _)| bits < *q) {
                quick = Some((bits, v, order));
            }
        }
        if let Some((_, v, order)) = quick
            && let Some(mut candidate) = v.searched(work)
            && candidate.bits < best.bits
        {
            candidate.order = order;
            best = candidate;
        }
        Some(best)
    }
}

/// The variants of one sequence of context map values at every useful
/// run-length limit, with and without move-to-front, each refined at
/// [`CodeEffort::Exact`]; cheapest first.
struct Variants {
    values: Vec<u8>,
    mtf: Vec<u8>,
    refined: Vec<ContextMapEncoding>,
}

/// Every useful variant of `values` (and of its move-to-front transform
/// `mtf`), measured with fast codes. Run-length limits above the longest
/// zero run cannot shorten any run, so they are not tried.
fn variants(values: &[u8], mtf: &[u8], num_trees: u32) -> Vec<(ContextMapEncoding, bool)> {
    let mut out = Vec::new();
    for (values, imtf) in [(values, false), (mtf, true)] {
        let longest_run = longest_zero_run(values);
        let useful = 31u32
            .saturating_sub(longest_run.max(1).leading_zeros())
            .min(MAX_RLE);
        for rle_max in 0..=useful {
            if let Some(candidate) = variant(values, num_trees, rle_max, imtf) {
                out.push((candidate, imtf));
            }
        }
    }
    out
}

/// The cheapest fast variant (the [`CodeEffort::Fast`] encoding).
fn encode_fast(map: &[u8], num_trees: u32) -> Option<ContextMapEncoding> {
    let mtf = move_to_front(map);
    let mut best: Option<ContextMapEncoding> = None;
    for (candidate, _) in variants(map, &mtf, num_trees) {
        if best.as_ref().is_none_or(|b| candidate.bits < b.bits) {
            best = Some(candidate);
        }
    }
    best
}

impl Variants {
    /// Every variant of `values`, refined at [`CodeEffort::Exact`] while
    /// `work` lasts.
    fn refined(values: Vec<u8>, num_trees: u32, work: &mut Work) -> Option<Self> {
        let mtf = move_to_front(&values);
        let mut refined = Vec::new();
        for (candidate, imtf) in variants(&values, &mtf, num_trees) {
            let source = if imtf {
                mtf.as_slice()
            } else {
                values.as_slice()
            };
            refined.push(refine(source, candidate, CodeEffort::Exact, work));
        }
        checked::sort_by_key(&mut refined, |c| c.bits);
        (!refined.is_empty()).then_some(Self {
            values,
            mtf,
            refined,
        })
    }

    /// The cheapest of the refined variants and of the best ones refined
    /// again with the code search.
    fn searched(&self, work: &mut Work) -> Option<ContextMapEncoding> {
        let mut best = self.refined.first()?.clone();
        for c in self.refined.iter().take(SEARCHED_VARIANTS) {
            if work.exhausted() {
                break;
            }
            let values = if c.imtf { &self.mtf } else { &self.values };
            let candidate = refine(values, c.clone(), CodeEffort::Search, work);
            if candidate.bits < best.bits {
                best = candidate;
            }
        }
        Some(best)
    }
}

fn longest_zero_run(values: &[u8]) -> u32 {
    let mut best = 0u32;
    let mut cur = 0u32;
    for &v in values {
        cur = if v == 0 { cur.saturating_add(1) } else { 0 };
        best = best.max(cur);
    }
    best
}

/// Writes an encoded context map (after the `NTREES` field).
pub(crate) fn write_context_map<S: BitSink>(
    sink: &mut S,
    enc: &ContextMapEncoding,
) -> Result<(), Error> {
    if enc.rle_max == 0 {
        sink.put(1, 0);
    } else {
        sink.put(1, 1);
        sink.put(4, u64::from(enc.rle_max.saturating_sub(1)));
    }
    enc.code.write_definition(sink);
    for &(sym, extra) in &enc.symbols {
        enc.code.write_symbol(sink, usize::from(sym))?;
        if sym != 0 && u32::from(sym) <= enc.rle_max {
            sink.put(u32::from(sym), u64::from(extra));
        }
    }
    sink.put(1, u64::from(enc.imtf));
    Ok(())
}

/// Allows tests to inspect a code.
#[cfg(test)]
pub(crate) fn code_of(enc: &ContextMapEncoding) -> &crate::ir::PrefixCode {
    enc.code.code()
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
    use crate::parse::header::read_context_map;

    fn round_trip(map: &[u8]) {
        let fast = round_trip_with(map, CodeEffort::Fast);
        let exact = round_trip_with(map, CodeEffort::Exact);
        let search = round_trip_with(map, CodeEffort::Search);
        assert!(exact <= fast && search <= exact, "{fast} {exact} {search}");
    }

    fn round_trip_with(map: &[u8], effort: CodeEffort) -> u64 {
        let trees = u32::from(*map.iter().max().unwrap()) + 1;
        let enc = encode_context_map(map, trees, effort, &mut Work::unlimited()).unwrap();
        let _ = code_of(&enc);
        let mut w = BitWriter::new();
        // NTREES field, as the meta-block writer emits it.
        crate::encode::write::write_var_len_u8(&mut w, trees - 1);
        let ntrees_bits = w.bit_len();
        write_context_map(&mut w, &enc).unwrap();
        assert_eq!(w.bit_len() - ntrees_bits, enc.bits());
        let mut c = BitCounter::new(0);
        write_context_map(&mut c, &enc).unwrap();
        assert_eq!(c.bit_len(), enc.bits());
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        let (back, n) = read_context_map(&mut r, map.len(), &mut Budget::new(usize::MAX)).unwrap();
        assert_eq!(n, trees);
        // Renumbered trees: value `i` read back means tree `order[i]`.
        let order = tree_order(Some(&enc), trees as usize);
        let mapped: Vec<u8> = back.iter().map(|&v| order[usize::from(v)] as u8).collect();
        assert_eq!(mapped, map);
        enc.bits()
    }

    #[test]
    fn maps_round_trip() {
        round_trip(&[0, 1]);
        round_trip(&[1, 1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2]);
        let mut big = vec![0u8; 64 * 256];
        for (i, v) in big.iter_mut().enumerate() {
            *v = if i % 97 == 0 { (i % 255) as u8 } else { 0 };
        }
        round_trip(&big);
        let ramp: Vec<u8> = (0..=255u8).cycle().take(1024).collect();
        round_trip(&ramp);
        let mut sparse = vec![0u8; 4000];
        sparse[3999] = 1;
        round_trip(&sparse);
        // Trees numbered against their first appearance and frequency.
        let shuffled: Vec<u8> = (0..640u32)
            .map(|i| [5u8, 5, 3, 0, 5, 1, 4, 2][(i / 9 % 8) as usize])
            .collect();
        round_trip(&shuffled);
    }

    #[test]
    fn mtf() {
        assert_eq!(move_to_front(&[1, 0, 0, 2]), vec![1, 1, 0, 2]);
    }

    #[test]
    fn zero_runs() {
        let t = tokenize(&[0; 40], 2);
        // Runs of up to 7 with RLEMAX 2: 7 * 5 + 5.
        assert_eq!(t.len(), 6);
        assert_eq!(tokenize(&[0, 3], 0), vec![(0, 0), (3, 0)]);
        assert_eq!(tokenize(&[0, 3], 1), vec![(0, 0), (4, 0)]);
        assert_eq!(longest_zero_run(&[0, 0, 1, 0]), 2);
    }
}

#[cfg(test)]
mod pins;
