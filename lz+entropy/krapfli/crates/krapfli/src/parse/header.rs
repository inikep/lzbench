// SPDX-License-Identifier: MIT
//! Stream and meta-block header fields (RFC 7932 sections 9.1 and 9.2) and
//! context map decoding (section 7.3).

use crate::bit_reader::BitReader;
use crate::checked;
use crate::error::{Budget, Error};
use crate::ir::PrefixCode;
use crate::prefix::decode::Decoder;
use crate::prefix::read::read_prefix_code;
use crate::tables::NUM_BLOCK_LENGTH_SYMBOLS;
use krapfli_verified::tables as verified;

/// Reads the `WBITS` field.
pub(crate) fn read_window_bits(r: &mut BitReader<'_>) -> Result<u8, Error> {
    if !r.read_bit()? {
        return Ok(16);
    }
    let n = r.read(3)?;
    if n != 0 {
        return u8::try_from(n.saturating_add(17)).map_err(|_| Error::InvalidWindowBits);
    }
    match r.read(3)? {
        0 => Ok(17),
        1 => Err(Error::InvalidWindowBits),
        m => u8::try_from(m.saturating_add(8)).map_err(|_| Error::InvalidWindowBits),
    }
}

/// The kind of meta-block announced by a header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Header {
    /// `ISLAST` and `ISLASTEMPTY`: the stream ends.
    LastEmpty,
    /// A metadata block of `len` bytes.
    Metadata { len: usize, is_last: bool },
    /// An uncompressed meta-block (never last).
    Uncompressed { len: u32 },
    /// A compressed meta-block.
    Compressed { len: u32, is_last: bool },
}

/// Reads a meta-block header up to (not including) any byte alignment.
pub(crate) fn read_meta_block_header(r: &mut BitReader<'_>) -> Result<Header, Error> {
    let is_last = r.read_bit()?;
    if is_last && r.read_bit()? {
        return Ok(Header::LastEmpty);
    }
    let nibbles = r.read(2)?;
    if nibbles == 3 {
        return read_metadata_header(r, is_last);
    }
    let nibbles = nibbles.saturating_add(4);
    let mut value = 0u32;
    for i in 0..nibbles {
        let nibble = r.read(4)?;
        if i.saturating_add(1) == nibbles && nibbles > 4 && nibble == 0 {
            return Err(Error::ExuberantNibble);
        }
        value |= nibble.wrapping_shl(i.saturating_mul(4));
    }
    let len = value.saturating_add(1);
    if !is_last && r.read_bit()? {
        return Ok(Header::Uncompressed { len });
    }
    Ok(Header::Compressed { len, is_last })
}

fn read_metadata_header(r: &mut BitReader<'_>, is_last: bool) -> Result<Header, Error> {
    if r.read_bit()? {
        return Err(Error::ReservedBit);
    }
    let nbytes = r.read(2)?;
    if nbytes == 0 {
        return Ok(Header::Metadata { len: 0, is_last });
    }
    let mut value = 0u32;
    for i in 0..nbytes {
        let byte = r.read(8)?;
        if i.saturating_add(1) == nbytes && nbytes > 1 && byte == 0 {
            return Err(Error::ExuberantMetaNibble);
        }
        value |= byte.wrapping_shl(i.saturating_mul(8));
    }
    let len = usize::try_from(value.saturating_add(1)).map_err(|_| Error::Overflow)?;
    Ok(Header::Metadata { len, is_last })
}

/// Reads a value 0..=255 in the variable-length code of section 9.2.
pub(crate) fn read_var_len_u8(r: &mut BitReader<'_>) -> Result<u32, Error> {
    if !r.read_bit()? {
        return Ok(0);
    }
    let n = r.read(3)?;
    if n == 0 {
        return Ok(1);
    }
    Ok(r.read(n)?.saturating_add(1u32.wrapping_shl(n)))
}

/// Reads a block count with the given block count code.
pub(crate) fn read_block_length(r: &mut BitReader<'_>, code: &Decoder) -> Result<u32, Error> {
    let sym = code.decode(r)?;
    read_coded_value(
        r,
        &verified::BLOCK_EXTRA,
        verified::block_count_decode,
        u32::from(sym),
    )
}

/// Reads the extra bits of insert length, copy length, or block count code
/// `code` (`extra_bits` is the table's extra-bit counts) and decodes the value
/// with the matching `krapfli_verified::tables` decoder.
///
/// Fails with [`Error::HuffmanSpace`] for a code outside the table, before
/// reading any bits.
pub(crate) fn read_coded_value(
    r: &mut BitReader<'_>,
    extra_bits: &[u32],
    decode: impl Fn(u32, u32) -> u32,
    code: u32,
) -> Result<u32, Error> {
    let index = usize::try_from(code).map_err(|_| Error::Overflow)?;
    let nbits = extra_bits.get(index).copied().ok_or(Error::HuffmanSpace)?;
    let value = decode(code, r.read(nbits)?);
    if value == verified::VALUE_INVALID {
        return Err(Error::HuffmanSpace);
    }
    Ok(value)
}

/// Per-category block switch information from the meta-block header.
pub(crate) struct CategoryHeader {
    /// Number of block types (1..=256).
    pub(crate) num_types: u16,
    /// Block type and block count codes (when `num_types >= 2`).
    pub(crate) codes: Option<(PrefixCode, PrefixCode)>,
    /// Decoders for `codes`.
    pub(crate) decoders: Option<(Decoder, Decoder)>,
    /// Length of the first block.
    pub(crate) first_len: u32,
}

/// Block count of the single block when a category has one block type.
pub(crate) const UNBOUNDED_BLOCK: u32 = 1 << 24;

/// Reads `NBLTYPES` and, if needed, the block switch codes and first block count.
pub(crate) fn read_category(
    r: &mut BitReader<'_>,
    budget: &mut Budget,
) -> Result<CategoryHeader, Error> {
    let num_types = read_var_len_u8(r)?.saturating_add(1);
    let num_types = u16::try_from(num_types).map_err(|_| Error::Overflow)?;
    if num_types < 2 {
        return Ok(CategoryHeader {
            num_types,
            codes: None,
            decoders: None,
            first_len: UNBOUNDED_BLOCK,
        });
    }
    let type_code = read_prefix_code(r, u32::from(num_types).saturating_add(2), budget)?;
    let len_code = read_prefix_code(
        r,
        u32::try_from(NUM_BLOCK_LENGTH_SYMBOLS).unwrap_or(26),
        budget,
    )?;
    let type_dec = Decoder::new(&type_code, budget)?;
    let len_dec = Decoder::new(&len_code, budget)?;
    let first_len = read_block_length(r, &len_dec)?;
    Ok(CategoryHeader {
        num_types,
        codes: Some((type_code, len_code)),
        decoders: Some((type_dec, len_dec)),
        first_len,
    })
}

/// Reads a context map of `size` entries; returns the map and the number of trees.
pub(crate) fn read_context_map(
    r: &mut BitReader<'_>,
    size: usize,
    budget: &mut Budget,
) -> Result<(Vec<u8>, u32), Error> {
    let num_trees = read_var_len_u8(r)?.saturating_add(1);
    let mut map = budget.filled(size, 0u8)?;
    if num_trees < 2 {
        return Ok((map, num_trees));
    }
    let rle_max = if r.read_bit()? {
        r.read(4)?.saturating_add(1)
    } else {
        0
    };
    let code = read_prefix_code(r, num_trees.saturating_add(rle_max), budget)?;
    let decoder = Decoder::new(&code, budget)?;
    let mut i = 0usize;
    while i < size {
        let sym = u32::from(decoder.decode(r)?);
        if sym == 0 || sym > rle_max {
            let value = u8::try_from(sym.saturating_sub(rle_max)).unwrap_or(0);
            *map.get_mut(i).ok_or(Error::ContextMapRepeat)? = if sym == 0 { 0 } else { value };
            i = i.saturating_add(1);
            continue;
        }
        let reps = r.read(sym)?.saturating_add(1u32.wrapping_shl(sym));
        let reps = usize::try_from(reps).map_err(|_| Error::Overflow)?;
        let end = i.checked_add(reps).ok_or(Error::ContextMapRepeat)?;
        map.get_mut(i..end).ok_or(Error::ContextMapRepeat)?.fill(0);
        i = end;
    }
    if r.read_bit()? {
        inverse_move_to_front(&mut map);
    }
    Ok((map, num_trees))
}

/// Inverse move-to-front transform over byte values.
pub(crate) fn inverse_move_to_front(values: &mut [u8]) {
    let mut mtf: [u8; 256] = core::array::from_fn(|i| u8::try_from(i).unwrap_or(0));
    for v in values.iter_mut() {
        let index = usize::from(*v);
        let value = mtf.get(index).copied().unwrap_or(0);
        *v = value;
        checked::move_to_front(&mut mtf, index);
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
    use crate::bit_writer::{BitSink, BitWriter};

    fn bits(pairs: &[(u32, u64)]) -> Vec<u8> {
        let mut w = BitWriter::new();
        for &(n, v) in pairs {
            w.put(n, v);
        }
        w.finish()
    }

    #[test]
    fn window_bits() {
        assert_eq!(
            read_window_bits(&mut BitReader::new(&bits(&[(1, 0)]))),
            Ok(16)
        );
        for w in 18..=24u64 {
            let b = bits(&[(1, 1), (3, w - 17)]);
            assert_eq!(read_window_bits(&mut BitReader::new(&b)), Ok(w as u8));
        }
        assert_eq!(
            read_window_bits(&mut BitReader::new(&bits(&[(1, 1), (3, 0), (3, 0)]))),
            Ok(17)
        );
        for w in 10..=15u64 {
            let b = bits(&[(1, 1), (3, 0), (3, w - 8)]);
            assert_eq!(read_window_bits(&mut BitReader::new(&b)), Ok(w as u8));
        }
        let lw = bits(&[(1, 1), (3, 0), (3, 1)]);
        assert_eq!(
            read_window_bits(&mut BitReader::new(&lw)),
            Err(Error::InvalidWindowBits)
        );
        assert_eq!(
            read_window_bits(&mut BitReader::new(&[])),
            Err(Error::Truncated)
        );
    }

    #[test]
    fn meta_block_headers() {
        let h = |p: &[(u32, u64)]| read_meta_block_header(&mut BitReader::new(&bits(p)));
        assert_eq!(h(&[(1, 1), (1, 1)]), Ok(Header::LastEmpty));
        assert_eq!(
            h(&[(1, 0), (2, 0), (16, 9), (1, 1)]),
            Ok(Header::Uncompressed { len: 10 })
        );
        assert_eq!(
            h(&[(1, 1), (1, 0), (2, 0), (16, 9)]),
            Ok(Header::Compressed {
                len: 10,
                is_last: true
            })
        );
        assert_eq!(
            h(&[(1, 0), (2, 1), (16, 9), (4, 0)]),
            Err(Error::ExuberantNibble)
        );
        assert_eq!(
            h(&[(1, 0), (2, 2), (20, 0), (4, 1), (1, 0)]),
            Ok(Header::Compressed {
                len: (1 << 20) + 1,
                is_last: false
            })
        );
        assert_eq!(h(&[(1, 0), (2, 3), (1, 1)]), Err(Error::ReservedBit));
        assert_eq!(
            h(&[(1, 1), (1, 0), (2, 3), (1, 0), (2, 0)]),
            Ok(Header::Metadata {
                len: 0,
                is_last: true
            })
        );
        assert_eq!(
            h(&[(1, 0), (2, 3), (1, 0), (2, 2), (8, 5), (8, 1)]),
            Ok(Header::Metadata {
                len: 262,
                is_last: false
            })
        );
        assert_eq!(
            h(&[(1, 0), (2, 3), (1, 0), (2, 2), (8, 5), (8, 0)]),
            Err(Error::ExuberantMetaNibble)
        );
    }

    #[test]
    fn var_len() {
        for v in 0..=255u32 {
            let mut w = BitWriter::new();
            if v == 0 {
                w.put(1, 0);
            } else {
                let n = v.ilog2();
                w.put(1, 1);
                w.put(3, u64::from(n));
                w.put(n, u64::from(v - (1 << n)));
            }
            assert_eq!(read_var_len_u8(&mut BitReader::new(&w.finish())), Ok(v));
        }
    }

    #[test]
    fn imtf() {
        let mut v = [1u8, 1, 0, 2];
        inverse_move_to_front(&mut v);
        assert_eq!(v, [1, 0, 0, 2]);
    }

    #[test]
    fn coded_values_reject_invalid_codes_and_invalid_decodes() {
        let data = [0xFFu8; 4];
        let mut r = BitReader::new(&data);
        // A code past the table fails before reading any bit.
        assert_eq!(
            read_coded_value(&mut r, &[0, 1], |_, _| 0, 2),
            Err(Error::HuffmanSpace)
        );
        assert_eq!(r.read(1), Ok(1));
        // The decoder flags an invalid pair.
        let mut r = BitReader::new(&data);
        assert_eq!(
            read_coded_value(&mut r, &[1], |_, _| verified::VALUE_INVALID, 0),
            Err(Error::HuffmanSpace)
        );
        // A valid decode returns the decoder's value and consumes `nbits`.
        let mut r = BitReader::new(&data);
        assert_eq!(
            read_coded_value(&mut r, &[3], |code, extra| code + extra + 10, 0),
            Ok(17)
        );
        assert_eq!(r.read(1), Ok(1));
    }
}
