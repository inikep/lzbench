// SPDX-License-Identifier: MIT
//! Emitting meta-blocks through a [`BitSink`].

use crate::bit_writer::{BitSink, Category};
use crate::encode::code_table::CodeTable;
use crate::encode::context_map::{tree_order, write_context_map};
use crate::encode::histogram::num_trees;
use crate::encode::plan::Plan;
use crate::encode::symbols::{Coded, CommandSymbols};
use crate::encode::walk::{MetaBlockEnv, Visitor, walk};
use crate::error::Error;
use crate::ir::CompressedMetaBlock;

/// Writes a value 0..=255 in the variable-length code of section 9.2.
pub(crate) fn write_var_len_u8<S: BitSink>(sink: &mut S, value: u32) {
    if value == 0 {
        sink.put(1, 0);
        return;
    }
    let n = 31u32.saturating_sub(value.leading_zeros());
    sink.put(1, 1);
    sink.put(3, u64::from(n));
    sink.put(n, u64::from(value.saturating_sub(1u32.wrapping_shl(n))));
}

/// Writes the `WBITS` field in its shortest form.
pub(crate) fn write_window_bits<S: BitSink>(sink: &mut S, window_bits: u8) {
    match window_bits {
        16 => sink.put(1, 0),
        17 => sink.put(7, 0b000_0001),
        18..=24 => sink.put(4, u64::from(window_bits.saturating_sub(17)) << 1 | 1),
        _ => sink.put(7, u64::from(window_bits.saturating_sub(8)) << 4 | 1),
    }
}

/// Number of `MLEN` nibbles for a meta-block of `len` (1..=2^24) bytes.
pub(crate) fn mlen_nibbles(len: u32) -> u32 {
    let v = len.saturating_sub(1);
    if v < 1 << 16 {
        4
    } else if v < 1 << 20 {
        5
    } else {
        6
    }
}

/// Writes `ISLAST`, (`ISLASTEMPTY`), `MNIBBLES`, `MLEN - 1`, and (`ISUNCOMPRESSED`).
pub(crate) fn write_header<S: BitSink>(sink: &mut S, len: u32, is_last: bool, uncompressed: bool) {
    sink.put(1, u64::from(is_last));
    if is_last {
        sink.put(1, 0);
    }
    let nibbles = mlen_nibbles(len);
    sink.put(2, u64::from(nibbles.saturating_sub(4)));
    sink.put(nibbles.saturating_mul(4), u64::from(len.saturating_sub(1)));
    if !is_last {
        sink.put(1, u64::from(uncompressed));
    }
}

/// Writes an uncompressed meta-block (never last).
pub(crate) fn write_uncompressed<S: BitSink>(sink: &mut S, bytes: &[u8]) -> Result<(), Error> {
    let len = u32::try_from(bytes.len()).map_err(|_| Error::Overflow)?;
    sink.set_category(Category::Header);
    write_header(sink, len, false, true);
    sink.pad_to_byte();
    sink.set_category(Category::Literals);
    sink.put_bytes(bytes);
    Ok(())
}

/// Emits data symbols with the plan's codes.
struct Emitter<'s, 'p, S> {
    sink: &'s mut S,
    plan: &'p Plan,
}

/// Error for a plan that cannot code what the meta-block contains.
const INCONSISTENT: Error = Error::InvalidIr("plan does not match the meta-block");

impl<S: BitSink> Visitor for Emitter<'_, '_, S> {
    fn switch(&mut self, category: usize, index: usize) -> Result<(), Error> {
        let side = self
            .plan
            .switches
            .get(category)
            .and_then(Option::as_ref)
            .ok_or(INCONSISTENT)?;
        let at = index.checked_sub(1).ok_or(INCONSISTENT)?;
        let &(type_sym, count) = side.plan.switches.get(at).ok_or(INCONSISTENT)?;
        self.sink.set_category(Category::BlockSwitches);
        side.types.write_symbol(self.sink, usize::from(type_sym))?;
        side.counts
            .write_symbol(self.sink, usize::from(count.symbol))?;
        self.sink.put(count.extra_bits, u64::from(count.extra));
        Ok(())
    }

    fn command(&mut self, block_type: u8, s: &CommandSymbols) -> Result<(), Error> {
        self.sink.set_category(Category::Commands);
        let table = self
            .plan
            .command
            .get(usize::from(block_type))
            .ok_or(INCONSISTENT)?;
        table.write_symbol(self.sink, usize::from(s.symbol))?;
        self.sink.set_category(Category::CommandExtra);
        self.sink.put(s.insert.0, u64::from(s.insert.1));
        self.sink.put(s.copy.0, u64::from(s.copy.1));
        Ok(())
    }

    fn literal(&mut self, tree: u8, byte: u8) -> Result<(), Error> {
        self.sink.set_category(Category::Literals);
        let table = self
            .plan
            .literal
            .get(usize::from(tree))
            .ok_or(INCONSISTENT)?;
        table.write_symbol(self.sink, usize::from(byte))
    }

    fn distance(&mut self, tree: u8, coded: &Coded) -> Result<(), Error> {
        self.sink.set_category(Category::Distances);
        let table = self
            .plan
            .distance
            .get(usize::from(tree))
            .ok_or(INCONSISTENT)?;
        table.write_symbol(self.sink, usize::from(coded.symbol))?;
        self.sink.set_category(Category::DistanceExtra);
        self.sink.put(coded.extra_bits, u64::from(coded.extra));
        Ok(())
    }
}

/// Writes the block-type section of the header for the three categories.
fn write_block_types<S: BitSink>(
    sink: &mut S,
    mb: &CompressedMetaBlock,
    plan: &Plan,
) -> Result<(), Error> {
    let types = [
        mb.literal_split.num_types,
        mb.command_split.num_types,
        mb.distance_split.num_types,
    ];
    for (n, side) in types.iter().zip(&plan.switches) {
        sink.set_category(Category::Header);
        write_var_len_u8(sink, u32::from(*n).saturating_sub(1));
        if let Some(side) = side {
            sink.set_category(Category::PrefixCodes);
            side.types.write_definition(sink);
            side.counts.write_definition(sink);
            sink.set_category(Category::Header);
            let first = side.plan.first_count;
            side.counts.write_symbol(sink, usize::from(first.symbol))?;
            sink.put(first.extra_bits, u64::from(first.extra));
        }
    }
    Ok(())
}

fn write_context_maps<S: BitSink>(
    sink: &mut S,
    mb: &CompressedMetaBlock,
    plan: &Plan,
) -> Result<(), Error> {
    sink.set_category(Category::ContextMaps);
    let maps = [
        (&mb.literal_context_map, &plan.literal_map),
        (&mb.distance_context_map, &plan.distance_map),
    ];
    for (map, enc) in maps {
        let trees = u32::try_from(num_trees(map)).map_err(|_| Error::Overflow)?;
        write_var_len_u8(sink, trees.saturating_sub(1));
        if let Some(enc) = enc {
            write_context_map(sink, enc)?;
        }
    }
    Ok(())
}

/// Writes a complete compressed meta-block of `len` output bytes.
pub(crate) fn write_compressed<S: BitSink>(
    sink: &mut S,
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    plan: &Plan,
    is_last: bool,
) -> Result<(), Error> {
    let len = u32::try_from(meta_block_len(mb, env)?).map_err(|_| Error::Overflow)?;
    if len > crate::tables::MAX_META_BLOCK_LEN {
        return Err(Error::InvalidIr("meta-block longer than 2^24 bytes"));
    }
    sink.set_category(Category::Header);
    write_header(sink, len, is_last, false);
    write_block_types(sink, mb, plan)?;
    sink.set_category(Category::Header);
    sink.put(2, u64::from(mb.distance_params.npostfix));
    sink.put(4, u64::from(mb.distance_params.ndirect_field()));
    for mode in &mb.context_modes {
        sink.put(2, u64::from(mode.to_bits()));
    }
    write_context_maps(sink, mb, plan)?;
    sink.set_category(Category::PrefixCodes);
    let literal = tree_order(plan.literal_map.as_ref(), plan.literal.len());
    let distance = tree_order(plan.distance_map.as_ref(), plan.distance.len());
    let literal = ordered(&plan.literal, literal)?;
    let distance = ordered(&plan.distance, distance)?;
    for table in literal.into_iter().chain(&plan.command).chain(distance) {
        table.write_definition(sink);
    }
    walk(mb, env, plan.final_symbol, &mut Emitter { sink, plan })
}

/// The tables of `tables` in the given order.
fn ordered(tables: &[CodeTable], order: Vec<usize>) -> Result<Vec<&CodeTable>, Error> {
    order
        .into_iter()
        .map(|i| tables.get(i).ok_or(INCONSISTENT))
        .collect()
}

/// Output length of a compressed meta-block, from the decoded data.
pub(crate) fn meta_block_len(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
) -> Result<usize, Error> {
    meta_block_end(mb, env).map(|end| end.saturating_sub(env.start))
}

/// Output offset just past the meta-block, computed from command lengths.
fn meta_block_end(mb: &CompressedMetaBlock, env: &MetaBlockEnv<'_>) -> Result<usize, Error> {
    let max_backward = crate::exec::max_backward_distance(env.window_bits)?;
    let mut pos = env.start;
    for cmd in &mb.commands {
        pos = pos
            .checked_add(usize::try_from(cmd.insert_len).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        if cmd.copy_len == 0 {
            continue;
        }
        let max_distance = u32::try_from(pos).unwrap_or(u32::MAX).min(max_backward);
        let produced = if cmd.distance > max_distance {
            crate::exec::dictionary_reference_len(cmd.copy_len, cmd.distance, max_distance)?
        } else {
            usize::try_from(cmd.copy_len).map_err(|_| Error::Overflow)?
        };
        pos = pos.checked_add(produced).ok_or(Error::Overflow)?;
    }
    Ok(pos)
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;
    use crate::bit_reader::BitReader;
    use crate::bit_writer::BitWriter;
    use crate::parse::header::{Header, read_meta_block_header, read_window_bits};

    #[test]
    fn window_bits_round_trip() {
        for w in 10..=24u8 {
            let mut s = BitWriter::new();
            write_window_bits(&mut s, w);
            let bits = s.bit_len();
            let bytes = s.finish();
            assert_eq!(read_window_bits(&mut BitReader::new(&bytes)), Ok(w));
            assert_eq!(
                bits,
                if w == 16 {
                    1
                } else if w >= 18 {
                    4
                } else {
                    7
                }
            );
        }
    }

    #[test]
    fn headers_round_trip() {
        let lens = [1u32, 2, 65536, 65537, 1 << 20, (1 << 20) + 1, 1 << 24];
        let flags = [(false, false), (false, true), (true, false)];
        let cases = lens
            .iter()
            .flat_map(|&l| flags.iter().map(move |&f| (l, f)));
        for (len, (is_last, unc)) in cases {
            let mut s = BitWriter::new();
            write_header(&mut s, len, is_last, unc);
            let bytes = s.finish();
            let h = read_meta_block_header(&mut BitReader::new(&bytes)).unwrap();
            let want = if unc {
                Header::Uncompressed { len }
            } else {
                Header::Compressed { len, is_last }
            };
            assert_eq!(h, want);
        }
    }
}
