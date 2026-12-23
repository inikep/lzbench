// SPDX-License-Identifier: MIT
//! A prefix code ready for output: its chosen definition encoding and the
//! canonical codeword of every symbol.

use crate::bit_writer::BitSink;
use crate::error::Error;
use crate::ir::PrefixCode;
use crate::prefix::write::write_encoding;
use crate::prefix::{
    CodeEffort, PrefixCodeEncoding, canonical_codes, choose_encoding_with, symbol_cost,
};

/// Error for a symbol that the prefix code cannot represent.
const NOT_CODED: Error = Error::InvalidIr("symbol has no codeword in its prefix code");

/// A prefix code with precomputed codewords and definition encoding.
#[derive(Debug, Clone)]
pub(crate) struct CodeTable {
    code: PrefixCode,
    alphabet: u32,
    encoding: PrefixCodeEncoding,
    codewords: Vec<u16>,
}

impl CodeTable {
    /// Prepares `code` (which must be valid) over an alphabet of `alphabet` symbols.
    #[cfg(test)]
    pub(crate) fn new(code: PrefixCode, alphabet: u32) -> Self {
        Self::with_effort(code, alphabet, CodeEffort::Fast)
    }

    /// As [`CodeTable::new`], choosing the definition encoding with `effort`.
    pub(crate) fn with_effort(code: PrefixCode, alphabet: u32, effort: CodeEffort) -> Self {
        let encoding = choose_encoding_with(&code, alphabet, effort);
        let codewords = match &code {
            PrefixCode::Single(_) => Vec::new(),
            PrefixCode::Lengths(l) => canonical_codes(l),
        };
        Self {
            code,
            alphabet,
            encoding,
            codewords,
        }
    }

    /// Alphabet size.
    pub(crate) fn alphabet(&self) -> u32 {
        self.alphabet
    }

    /// Estimated bits per symbol: the code length, or for a symbol the code
    /// cannot represent, one more than its longest length.
    pub(crate) fn symbol_costs(&self) -> Vec<u32> {
        let size = usize::try_from(self.alphabet).unwrap_or(0);
        match &self.code {
            PrefixCode::Single(s) => (0..size)
                .map(|i| if i == usize::from(*s) { 0 } else { 2 })
                .collect(),
            PrefixCode::Lengths(l) => {
                let absent = u32::from(l.iter().copied().max().unwrap_or(0)).saturating_add(1);
                l.iter()
                    .map(|&x| if x == 0 { absent } else { u32::from(x) })
                    .collect()
            }
        }
    }

    /// The underlying code.
    pub(crate) fn code(&self) -> &PrefixCode {
        &self.code
    }

    /// Bits of the code definition.
    pub(crate) fn encoding_bits(&self) -> u64 {
        self.encoding.bits()
    }

    /// Definition plus data bits for `histogram` (`u64::MAX` if it cannot code it).
    pub(crate) fn total_bits(&self, histogram: &[u32]) -> u64 {
        self.data_bits(histogram)
            .map_or(u64::MAX, |d| d.saturating_add(self.encoding_bits()))
    }

    /// Bits to code `histogram`, or `None` if a used symbol is not coded.
    pub(crate) fn data_bits(&self, histogram: &[u32]) -> Option<u64> {
        crate::prefix::build::data_cost(histogram, &self.code)
    }

    /// Writes the code definition.
    pub(crate) fn write_definition<S: BitSink>(&self, sink: &mut S) {
        write_encoding(sink, &self.encoding, self.alphabet);
    }

    /// Writes one symbol (nothing for a one-symbol code).
    ///
    /// # Errors
    /// [`Error::InvalidIr`] if the code cannot represent `symbol`.
    pub(crate) fn write_symbol<S: BitSink>(
        &self,
        sink: &mut S,
        symbol: usize,
    ) -> Result<(), Error> {
        let len = symbol_cost(&self.code, symbol).ok_or(NOT_CODED)?;
        if len == 0 {
            return Ok(());
        }
        let word = *self.codewords.get(symbol).ok_or(NOT_CODED)?;
        sink.put(u32::from(len), u64::from(word));
        Ok(())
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
    use crate::bit_writer::BitCounter;

    #[test]
    fn single_symbol_costs_nothing() {
        let t = CodeTable::new(PrefixCode::Single(3), 10);
        let mut c = BitCounter::new(0);
        t.write_symbol(&mut c, 3).unwrap();
        assert_eq!(c.bit_len(), 0);
        assert!(t.write_symbol(&mut c, 2).is_err());
        let two = CodeTable::new(PrefixCode::Lengths(vec![1, 0, 1]), 3);
        assert!(two.write_symbol(&mut c, 1).is_err());
        assert!(two.write_symbol(&mut c, 7).is_err());
        two.write_symbol(&mut c, 2).unwrap();
        assert_eq!(c.bit_len(), 1);
        assert_eq!(t.encoding_bits(), 2 + 2 + 4);
        assert_eq!(t.data_bits(&[0, 0, 0, 9]), Some(0));
        assert_eq!(t.code(), &PrefixCode::Single(3));
    }

    #[test]
    fn alphabet_and_symbol_costs() {
        let t = CodeTable::new(PrefixCode::Single(3), 6);
        assert_eq!(t.alphabet(), 6);
        assert_eq!(t.symbol_costs(), vec![2, 2, 2, 0, 2, 2]);
        // Unused symbols cost one more than the longest length.
        let t = CodeTable::new(PrefixCode::Lengths(vec![1, 0, 2, 0, 2]), 5);
        assert_eq!(t.alphabet(), 5);
        assert_eq!(t.symbol_costs(), vec![1, 3, 2, 3, 2]);
    }

    #[test]
    fn total_bits_adds_the_definition_to_the_data() {
        let t = CodeTable::new(PrefixCode::Lengths(vec![1, 2, 2]), 3);
        let hist = [5u32, 3, 1];
        assert_eq!(t.data_bits(&hist), Some(5 + 6 + 2));
        assert_eq!(t.total_bits(&hist), 13 + t.encoding_bits());
        assert!(t.encoding_bits() > 0);
        // A symbol outside the code cannot be coded at all.
        let gap = CodeTable::new(PrefixCode::Lengths(vec![1, 0, 1]), 3);
        assert_eq!(gap.total_bits(&[1, 1, 1]), u64::MAX);
        assert_eq!(gap.total_bits(&[1, 0, 1]), 2 + gap.encoding_bits());
    }
}
