// SPDX-License-Identifier: MIT
//! Execution primitives shared by the parser and the interpreter: the output
//! buffer with limits, backward copies, and static dictionary references.

use crate::dictionary;
use crate::distance::{DistanceCache, NUM_SHORT_CODES};
use crate::error::{Budget, Error};
use crate::ir::DistSymbol;
use crate::transform::{self, Transformed};

/// Window gap: the maximum backward distance is `2^window_bits - 16`.
pub(crate) const WINDOW_GAP: u32 = 16;

/// Maximum backward distance for a window size.
pub(crate) fn max_backward_distance(window_bits: u8) -> Result<u32, Error> {
    if !(10..=24).contains(&window_bits) {
        return Err(Error::InvalidWindowBits);
    }
    Ok((1u32 << window_bits).saturating_sub(WINDOW_GAP))
}

/// Decompressed output with an enforced size limit and memory budget.
#[derive(Debug)]
pub(crate) struct Output {
    data: Vec<u8>,
    max_len: usize,
}

impl Output {
    /// Creates an empty output limited to `max_len` bytes.
    pub(crate) const fn new(max_len: usize) -> Self {
        Self {
            data: Vec::new(),
            max_len,
        }
    }

    /// Bytes produced so far.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// Consumes the output.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// Number of bytes produced so far.
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }

    /// The last two bytes (most recent first), zero before the stream start.
    pub(crate) fn last_two(&self) -> (u8, u8) {
        let n = self.data.len();
        let p1 = n.checked_sub(1).and_then(|i| self.data.get(i)).copied();
        let p2 = n.checked_sub(2).and_then(|i| self.data.get(i)).copied();
        (p1.unwrap_or(0), p2.unwrap_or(0))
    }

    /// Checks the limit and reserves room for `n` more bytes.
    fn grow(&mut self, n: usize, budget: &mut Budget) -> Result<(), Error> {
        let total = self.data.len().checked_add(n).ok_or(Error::OutputLimit)?;
        if total > self.max_len {
            return Err(Error::OutputLimit);
        }
        budget.reserve(&mut self.data, n)
    }

    /// Appends one byte.
    pub(crate) fn push(&mut self, byte: u8, budget: &mut Budget) -> Result<(), Error> {
        self.grow(1, budget)?;
        self.data.push(byte);
        Ok(())
    }

    /// Appends a slice.
    pub(crate) fn extend(&mut self, bytes: &[u8], budget: &mut Budget) -> Result<(), Error> {
        self.grow(bytes.len(), budget)?;
        self.data.extend_from_slice(bytes);
        Ok(())
    }

    /// Copies `len` bytes starting `distance` bytes back (the regions may overlap).
    pub(crate) fn copy_back(
        &mut self,
        distance: u32,
        len: u32,
        budget: &mut Budget,
    ) -> Result<(), Error> {
        let dist = usize::try_from(distance).map_err(|_| Error::InvalidDistance)?;
        let n = usize::try_from(len).map_err(|_| Error::Overflow)?;
        let start = self
            .data
            .len()
            .checked_sub(dist)
            .ok_or(Error::InvalidDistance)?;
        if dist == 0 {
            return Err(Error::InvalidDistance);
        }
        self.grow(n, budget)?;
        if dist >= n {
            let end = start.checked_add(n).ok_or(Error::Overflow)?;
            if end > self.data.len() {
                return Err(Error::InvalidDistance);
            }
            self.data.extend_from_within(start..end);
            return Ok(());
        }
        for i in 0..n {
            let at = start.checked_add(i).ok_or(Error::Overflow)?;
            let b = self.data.get(at).copied().ok_or(Error::InvalidDistance)?;
            self.data.push(b);
        }
        Ok(())
    }
}

/// Mutable execution state: output, memory budget, and distance cache.
pub(crate) struct ExecState<'b> {
    pub(crate) budget: &'b mut Budget,
    pub(crate) output: &'b mut Output,
    pub(crate) cache: &'b mut DistanceCache,
    pub(crate) max_backward: u32,
}

impl ExecState<'_> {
    /// Largest distance that is a backward reference at the current position.
    pub(crate) fn max_distance(&self) -> u32 {
        let pos = u32::try_from(self.output.len()).unwrap_or(u32::MAX);
        pos.min(self.max_backward)
    }

    /// Executes a backward copy or dictionary reference with at most
    /// `remaining` output bytes; returns the number of bytes produced.
    pub(crate) fn copy(
        &mut self,
        copy_len: u32,
        distance: u32,
        dist_symbol: DistSymbol,
        remaining: u32,
    ) -> Result<u32, Error> {
        let max_distance = self.max_distance();
        let is_dictionary_ref = distance > max_distance;
        let produced = if is_dictionary_ref {
            let word = dictionary_reference(copy_len, distance, max_distance)?;
            let n = u32::try_from(word.bytes().len()).map_err(|_| Error::Overflow)?;
            if n > remaining {
                return Err(Error::BlockLength);
            }
            self.output.extend(word.bytes(), self.budget)?;
            n
        } else {
            if copy_len > remaining {
                return Err(Error::BlockLength);
            }
            self.output.copy_back(distance, copy_len, self.budget)?;
            copy_len
        };
        self.cache
            .update(cache_code(dist_symbol), distance, is_dictionary_ref);
        Ok(produced)
    }
}

/// The distance code that the RFC 7932 section 4 cache update sees: 0 for the
/// implicit last distance, the short code for a cache reference, and
/// [`NUM_SHORT_CODES`] (the first explicit code; any non-zero code behaves
/// the same) for an explicit distance.
fn cache_code(dist_symbol: DistSymbol) -> u32 {
    match dist_symbol {
        DistSymbol::Implicit => 0,
        DistSymbol::Cache(code) => u32::from(code),
        DistSymbol::Explicit => NUM_SHORT_CODES,
    }
}

/// Resolves a static dictionary reference exactly as the reference decoder does.
///
/// `distance > max_distance` must hold. Fails for word lengths outside 4..=24,
/// transform ids of 121 or more, and (matching the reference decoder) empty
/// transformed words when `distance <= 120`.
pub(crate) fn dictionary_reference(
    copy_len: u32,
    distance: u32,
    max_distance: u32,
) -> Result<Transformed, Error> {
    let bits = dictionary::size_bits(copy_len).ok_or(Error::InvalidDictionaryReference)?;
    let offset = distance
        .checked_sub(max_distance)
        .and_then(|x| x.checked_sub(1))
        .ok_or(Error::InvalidDistance)?;
    let word_index = offset & 1u32.wrapping_shl(bits).wrapping_sub(1);
    let transform_id = offset.wrapping_shr(bits);
    if transform_id >= transform::NUM_TRANSFORMS {
        return Err(Error::InvalidTransform);
    }
    let word = dictionary::word(copy_len, word_index).ok_or(Error::InvalidDictionaryReference)?;
    let out = transform::apply(word, transform_id).ok_or(Error::InvalidTransform)?;
    if out.bytes().is_empty() && distance <= 120 {
        return Err(Error::InvalidTransform);
    }
    Ok(out)
}

/// Output length of a dictionary reference without materializing it.
pub(crate) fn dictionary_reference_len(
    copy_len: u32,
    distance: u32,
    max_distance: u32,
) -> Result<usize, Error> {
    dictionary_reference(copy_len, distance, max_distance).map(|t| t.bytes().len())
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

    #[test]
    fn copies_overlap() {
        let mut b = Budget::new(usize::MAX);
        let mut o = Output::new(100);
        o.extend(b"ab", &mut b).unwrap();
        o.copy_back(2, 5, &mut b).unwrap();
        assert_eq!(o.bytes(), b"abababa");
        o.copy_back(7, 3, &mut b).unwrap();
        assert_eq!(o.bytes(), b"abababaaba");
        assert_eq!(o.copy_back(11, 1, &mut b), Err(Error::InvalidDistance));
        assert_eq!(o.copy_back(0, 1, &mut b), Err(Error::InvalidDistance));
        assert_eq!(o.last_two(), (b'a', b'b'));
        assert_eq!(Output::new(1).last_two(), (0, 0));
    }

    #[test]
    fn limits() {
        let mut b = Budget::new(usize::MAX);
        let mut o = Output::new(3);
        o.push(1, &mut b).unwrap();
        assert_eq!(o.extend(&[1, 2, 3], &mut b), Err(Error::OutputLimit));
        assert_eq!(o.copy_back(1, 3, &mut b), Err(Error::OutputLimit));
        o.copy_back(1, 2, &mut b).unwrap();
        assert_eq!(o.push(0, &mut b), Err(Error::OutputLimit));
        assert_eq!(o.len(), 3);
        assert_eq!(o.into_bytes(), vec![1, 1, 1]);
    }

    #[test]
    fn dictionary_refs() {
        // max_distance 0, distance 1 -> word 0 of length 4, transform 0.
        assert_eq!(dictionary_reference(4, 1, 0).unwrap().bytes(), b"time");
        // Transform 1 appends a space: offset = 1 << 10.
        assert_eq!(
            dictionary_reference(4, 1 + 1024, 0).unwrap().bytes(),
            b"time "
        );
        assert_eq!(
            dictionary_reference(3, 1, 0),
            Err(Error::InvalidDictionaryReference)
        );
        assert_eq!(
            dictionary_reference(4, 1 + 121 * 1024, 0),
            Err(Error::InvalidTransform)
        );
        assert_eq!(dictionary_reference(4, 5, 5), Err(Error::InvalidDistance));
        // An omit-first-9 transform empties a 4-byte word.
        let id = (0..121u32)
            .find(|&id| crate::transform::transformed_len(4, id) == Some(0))
            .unwrap();
        assert_eq!(
            dictionary_reference_len(4, 1001 + id * 1024, 1000).unwrap(),
            0
        );
        assert_eq!(max_backward_distance(16).unwrap(), 65520);
        assert_eq!(max_backward_distance(9), Err(Error::InvalidWindowBits));
    }
}
