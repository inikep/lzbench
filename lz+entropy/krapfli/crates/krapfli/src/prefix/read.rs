// SPDX-License-Identifier: MIT
//! Reading prefix code definitions from the bitstream (RFC 7932 section 3.4, 3.5).

use crate::bit_reader::BitReader;
use crate::error::{Budget, Error};
use crate::ir::PrefixCode;
use crate::prefix::decode::Decoder;
use crate::tables::{CODE_LENGTH_ORDER, NUM_CODE_LENGTH_SYMBOLS, alphabet_bits};

/// Code length code values indexed by four peeked bits.
const CL_VALUE: [u8; 16] = [0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5];
/// Code length code bit counts indexed by four peeked bits.
const CL_BITS: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4];

/// Code length that repeat code 16 repeats before any non-zero length is seen.
pub(crate) const INITIAL_REPEAT_LEN: u8 = 8;

/// Reads one prefix code over an alphabet of `alphabet_size` symbols.
pub(crate) fn read_prefix_code(
    reader: &mut BitReader<'_>,
    alphabet_size: u32,
    budget: &mut Budget,
) -> Result<PrefixCode, Error> {
    let hskip = reader.read(2)?;
    if hskip == 1 {
        return read_simple(reader, alphabet_size, budget);
    }
    let cl_code = read_code_length_code(reader, hskip)?;
    let decoder = Decoder::new(&cl_code, budget)?;
    read_symbol_lengths(reader, &decoder, alphabet_size, budget).map(PrefixCode::Lengths)
}

/// Reads a simple prefix code (1 to 4 explicitly listed symbols).
fn read_simple(
    reader: &mut BitReader<'_>,
    alphabet_size: u32,
    budget: &mut Budget,
) -> Result<PrefixCode, Error> {
    let nsym = usize::try_from(reader.read(2)?).map_err(|_| Error::Overflow)?;
    let width = alphabet_bits(alphabet_size);
    let mut symbols = [0u16; 4];
    for slot in symbols.iter_mut().take(nsym.saturating_add(1)) {
        let s = reader.read(width)?;
        if s >= alphabet_size {
            return Err(Error::InvalidSimpleCode);
        }
        *slot = u16::try_from(s).map_err(|_| Error::Overflow)?;
    }
    let used = symbols.get(..=nsym).ok_or(Error::InvalidSimpleCode)?;
    for (i, a) in used.iter().enumerate() {
        if used.iter().skip(i.saturating_add(1)).any(|b| b == a) {
            return Err(Error::InvalidSimpleCode);
        }
    }
    let shape: &[u8] = match nsym {
        0 => return Ok(PrefixCode::Single(symbols[0])),
        1 => &[1, 1],
        2 => &[1, 2, 2],
        _ => {
            if reader.read_bit()? {
                &[1, 2, 3, 3]
            } else {
                &[2, 2, 2, 2]
            }
        }
    };
    let size = usize::try_from(alphabet_size).map_err(|_| Error::Overflow)?;
    let mut lengths = budget.filled(size, 0u8)?;
    for (&sym, &len) in used.iter().zip(shape) {
        let slot = lengths
            .get_mut(usize::from(sym))
            .ok_or(Error::InvalidSimpleCode)?;
        *slot = len;
    }
    Ok(PrefixCode::Lengths(lengths))
}

/// Reads the code length code lengths, starting at order position `hskip`.
fn read_code_length_code(reader: &mut BitReader<'_>, hskip: u32) -> Result<PrefixCode, Error> {
    let mut lengths = [0u8; NUM_CODE_LENGTH_SYMBOLS];
    let mut space: i32 = 32;
    let mut num_codes = 0u32;
    let start = usize::try_from(hskip).map_err(|_| Error::Overflow)?;
    for &symbol in CODE_LENGTH_ORDER.iter().skip(start) {
        let (bits, _) = reader.peek(4);
        let ix = usize::try_from(bits & 15).map_err(|_| Error::Overflow)?;
        let nbits = CL_BITS.get(ix).copied().unwrap_or(4);
        reader.consume(u32::from(nbits))?;
        let value = CL_VALUE.get(ix).copied().unwrap_or(0);
        if let Some(slot) = lengths.get_mut(symbol) {
            *slot = value;
        }
        if value != 0 {
            space = space.saturating_sub(32i32.wrapping_shr(u32::from(value)));
            num_codes = num_codes.saturating_add(1);
            if space <= 0 {
                break;
            }
        }
    }
    if num_codes == 1 {
        let symbol = lengths.iter().position(|&l| l != 0).unwrap_or(0);
        return Ok(PrefixCode::Single(
            u16::try_from(symbol).map_err(|_| Error::Overflow)?,
        ));
    }
    if space != 0 {
        return Err(Error::CodeLengthSpace);
    }
    Ok(PrefixCode::Lengths(lengths.to_vec()))
}

/// State of the code length repeat decoder.
struct RepeatState {
    prev_len: u8,
    repeat: u64,
    repeat_len: u8,
}

/// Reads the symbol code lengths with the given code length decoder.
fn read_symbol_lengths(
    reader: &mut BitReader<'_>,
    decoder: &Decoder,
    alphabet_size: u32,
    budget: &mut Budget,
) -> Result<Vec<u8>, Error> {
    let size = usize::try_from(alphabet_size).map_err(|_| Error::Overflow)?;
    let mut lengths = budget.filled(size, 0u8)?;
    let mut state = RepeatState {
        prev_len: INITIAL_REPEAT_LEN,
        repeat: 0,
        repeat_len: 0,
    };
    let mut symbol = 0usize;
    let mut space: i64 = 32768;
    while symbol < size && space > 0 {
        let code = decoder.decode(reader)?;
        if code < 16 {
            let len = u8::try_from(code).map_err(|_| Error::Overflow)?;
            state.repeat = 0;
            if let Some(slot) = lengths.get_mut(symbol) {
                *slot = len;
            }
            if len != 0 {
                state.prev_len = len;
                space = space.saturating_sub(32768i64.wrapping_shr(u32::from(len)));
            }
            symbol = symbol.saturating_add(1);
        } else {
            let (len, delta) = read_repeat(reader, code, &mut state)?;
            let end = symbol.checked_add(delta).ok_or(Error::RepeatOverflow)?;
            let run = lengths.get_mut(symbol..end).ok_or(Error::RepeatOverflow)?;
            run.fill(len);
            symbol = end;
            if len != 0 {
                let per = 1i64.wrapping_shl(u32::from(15u8.saturating_sub(len)));
                let d = i64::try_from(delta).map_err(|_| Error::Overflow)?;
                space = space.saturating_sub(d.saturating_mul(per));
            }
        }
    }
    if space != 0 {
        return Err(Error::HuffmanSpace);
    }
    Ok(lengths)
}

/// Applies repeat code 16 or 17; returns the repeated length and how many symbols it adds.
fn read_repeat(
    reader: &mut BitReader<'_>,
    code: u16,
    state: &mut RepeatState,
) -> Result<(u8, usize), Error> {
    let (extra_bits, new_len) = if code == 16 {
        (2u32, state.prev_len)
    } else {
        (3u32, 0u8)
    };
    if state.repeat_len != new_len {
        state.repeat = 0;
        state.repeat_len = new_len;
    }
    let old = state.repeat;
    if state.repeat > 0 {
        state.repeat = state
            .repeat
            .saturating_sub(2)
            .checked_shl(extra_bits)
            .ok_or(Error::RepeatOverflow)?;
    }
    let extra = u64::from(reader.read(extra_bits)?);
    state.repeat = state
        .repeat
        .checked_add(extra.saturating_add(3))
        .ok_or(Error::RepeatOverflow)?;
    // Cap growth: any delta beyond the alphabet is rejected by the caller.
    if state.repeat > (1 << 40) {
        return Err(Error::RepeatOverflow);
    }
    let delta = state.repeat.saturating_sub(old);
    let delta = usize::try_from(delta).map_err(|_| Error::RepeatOverflow)?;
    Ok((new_len, delta))
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use crate::bit_writer::{BitSink, BitWriter};

    fn read(bytes: &[u8], alphabet: u32) -> Result<PrefixCode, Error> {
        let mut r = BitReader::new(bytes);
        read_prefix_code(&mut r, alphabet, &mut Budget::new(usize::MAX))
    }

    #[test]
    fn simple_codes() {
        let mut w = BitWriter::new();
        w.put(2, 1);
        w.put(2, 0);
        w.put(8, 65);
        assert_eq!(read(&w.finish(), 256).unwrap(), PrefixCode::Single(65));

        let mut w = BitWriter::new();
        w.put(2, 1);
        w.put(2, 3);
        for s in [7u64, 3, 1, 0] {
            w.put(4, s);
        }
        w.put(1, 1);
        let PrefixCode::Lengths(l) = read(&w.finish(), 10).unwrap() else {
            panic!()
        };
        assert_eq!(&l[..8], &[3, 3, 0, 2, 0, 0, 0, 1]);
    }

    #[test]
    fn simple_code_errors() {
        let mut w = BitWriter::new();
        w.put(2, 1);
        w.put(2, 1);
        w.put(4, 3);
        w.put(4, 3);
        assert_eq!(read(&w.finish(), 10), Err(Error::InvalidSimpleCode));
        let mut w = BitWriter::new();
        w.put(2, 1);
        w.put(2, 0);
        w.put(4, 12);
        assert_eq!(read(&w.finish(), 10), Err(Error::InvalidSimpleCode));
        assert_eq!(read(&[0x01], 256), Err(Error::Truncated));
    }

    #[test]
    fn complex_code_space_errors() {
        // HSKIP 0, then every code length code length is 0: incomplete.
        let mut w = BitWriter::new();
        w.put(2, 0);
        for _ in 0..18 {
            w.put(2, 0);
        }
        assert_eq!(read(&w.finish(), 256), Err(Error::CodeLengthSpace));
    }

    #[test]
    fn repeat_overflow() {
        let mut state = RepeatState {
            prev_len: 8,
            repeat: 1 << 41,
            repeat_len: 0,
        };
        let data = [0xFFu8; 4];
        let mut r = BitReader::new(&data);
        assert_eq!(
            read_repeat(&mut r, 17, &mut state),
            Err(Error::RepeatOverflow)
        );
        let mut state = RepeatState {
            prev_len: 8,
            repeat: u64::MAX,
            repeat_len: 8,
        };
        assert_eq!(
            read_repeat(&mut r, 16, &mut state),
            Err(Error::RepeatOverflow)
        );
    }

    #[test]
    fn incomplete_code_lengths_at_alphabet_end() {
        // Eight zero lengths leave the Kraft space untouched. The reader must stop at the
        // alphabet end and report the space error, not try to read a ninth code.
        let mut budget = Budget::new(usize::MAX);
        let decoder = Decoder::new(&PrefixCode::Lengths(Vec::from([1u8, 1])), &mut budget).unwrap();
        let mut r = BitReader::new(&[0x00]);
        assert_eq!(
            read_symbol_lengths(&mut r, &decoder, 8, &mut budget),
            Err(Error::HuffmanSpace)
        );
    }

    #[test]
    fn repeat_cap_is_inclusive() {
        // (2^38 + 1 - 2) * 4 + 1 + 3 is exactly 2^40, which is still allowed.
        let fresh = || RepeatState {
            prev_len: 5,
            repeat: (1 << 38) + 1,
            repeat_len: 5,
        };
        let mut state = fresh();
        let mut r = BitReader::new(&[0x01]);
        let (len, delta) = read_repeat(&mut r, 16, &mut state).unwrap();
        assert_eq!(len, 5);
        assert_eq!(state.repeat, 1 << 40);
        assert_eq!(delta as u64, (1 << 40) - ((1 << 38) + 1));
        let mut state = fresh();
        let mut r = BitReader::new(&[0x02]);
        assert_eq!(
            read_repeat(&mut r, 16, &mut state),
            Err(Error::RepeatOverflow)
        );
    }
}
