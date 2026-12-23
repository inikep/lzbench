// SPDX-License-Identifier: MIT
//! The serializer: IR to RFC 7932 bytes, with exact bit cost accounting.
//!
//! Every bit goes through a [`BitSink`]; costing a meta-block runs the same
//! code with a [`BitCounter`], so reported costs equal written bits exactly.

mod choose;
pub(crate) mod code_table;
pub(crate) mod context_map;
pub mod histogram;
pub(crate) mod plan;
pub(crate) mod symbols;
pub mod walk;
pub(crate) mod write;

use crate::bit_writer::{BitCounter, BitSink, BitWriter, Category};
use crate::checked;
use crate::error::{Error, Limits};
use crate::interpret::{MetaBlockTrace, execute};
use crate::ir::{CompressedMetaBlock, MetaBlock, Stream};
pub use crate::prefix::CodeEffort;
use crate::prefix::work::Work;
pub use histogram::Histograms;
use plan::Planner;
pub use walk::MetaBlockEnv;
use write::{mlen_nibbles, write_compressed, write_uncompressed, write_window_bits};

/// Serializer options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SerializeOptions {
    /// Reuse the prefix codes stored in the IR when they can code the data.
    pub keep_codes: bool,
    /// Store a compressed meta-block uncompressed when that is smaller and
    /// leaves the distance cache unchanged.
    pub allow_uncompressed: bool,
    /// Rounds of re-planning with the previous round's codes (each round
    /// re-chooses free symbols, then rebuilds optimal codes).
    pub refine_rounds: u8,
    /// Effort spent on prefix code lengths and on encoding code lengths,
    /// context maps, and block switches. Above [`CodeEffort::Fast`], the
    /// result is never larger than with `Fast` (both are computed).
    pub code_effort: CodeEffort,
}

impl SerializeOptions {
    /// The strongest (slowest) settings, meant for final serialization.
    #[must_use]
    pub fn strongest() -> Self {
        Self {
            keep_codes: true,
            allow_uncompressed: true,
            refine_rounds: 4,
            code_effort: CodeEffort::Search,
        }
    }
}

impl Default for SerializeOptions {
    fn default() -> Self {
        Self {
            keep_codes: true,
            allow_uncompressed: true,
            refine_rounds: 2,
            code_effort: CodeEffort::Fast,
        }
    }
}

/// Bits of a compressed meta-block by category; `total()` is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CostBreakdown {
    /// Meta-block header, block type counts, first block counts, distance
    /// parameters, and context modes.
    pub header: u64,
    /// Prefix code definitions.
    pub prefix_codes: u64,
    /// Tree counts and context maps.
    pub context_maps: u64,
    /// Block switch commands.
    pub block_switches: u64,
    /// Literal symbols.
    pub literals: u64,
    /// Command symbols.
    pub commands: u64,
    /// Insert and copy length extra bits.
    pub command_extra: u64,
    /// Distance symbols.
    pub distances: u64,
    /// Distance extra bits.
    pub distance_extra: u64,
}

impl CostBreakdown {
    /// Total bits.
    #[must_use]
    pub fn total(&self) -> u64 {
        [
            self.header,
            self.prefix_codes,
            self.context_maps,
            self.block_switches,
            self.literals,
            self.commands,
            self.command_extra,
            self.distances,
            self.distance_extra,
        ]
        .iter()
        .fold(0u64, |a, &b| a.saturating_add(b))
    }

    fn from_counter(c: &BitCounter) -> Self {
        Self {
            header: c.count(Category::Header),
            prefix_codes: c.count(Category::PrefixCodes),
            context_maps: c.count(Category::ContextMaps),
            block_switches: c.count(Category::BlockSwitches),
            literals: c.count(Category::Literals),
            commands: c.count(Category::Commands),
            command_extra: c.count(Category::CommandExtra),
            distances: c.count(Category::Distances),
            distance_extra: c.count(Category::DistanceExtra),
        }
    }
}

/// Exact bit cost of a compressed meta-block, as [`serialize_with`] would write it
/// (if written compressed).
///
/// `env.data` must hold the decoded output up to the end of `mb`.
///
/// # Errors
/// [`Error::InvalidIr`] if `mb` violates a structural invariant.
pub fn meta_block_cost(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    opts: &SerializeOptions,
) -> Result<CostBreakdown, Error> {
    let (_, cost) = Planner::new(mb, *env, Work::unlimited()).choose(*opts)?;
    Ok(CostBreakdown::from_counter(&cost))
}

/// Serializes a stream with default options.
///
/// # Errors
/// [`Error::InvalidIr`] (or a format error) if the stream is invalid.
pub fn serialize(stream: &Stream) -> Result<Vec<u8>, Error> {
    serialize_with(stream, &SerializeOptions::default())
}

/// Serializes a stream.
///
/// # Errors
/// [`Error::InvalidIr`] (or a format error) if the stream is invalid.
pub fn serialize_with(stream: &Stream, opts: &SerializeOptions) -> Result<Vec<u8>, Error> {
    serialize_report(stream, opts).map(|(bytes, _)| bytes)
}

/// How a meta-block of the IR was written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockEncoding {
    /// Written as a compressed meta-block.
    Compressed,
    /// Written as an uncompressed meta-block.
    Uncompressed,
    /// Produced no output and was omitted.
    Omitted,
}

/// What the serializer wrote for one IR meta-block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockReport {
    /// The form it was written in.
    pub encoding: BlockEncoding,
    /// Number of bits written for it.
    pub bits: u64,
}

/// Serializes a stream and reports what was written for each meta-block.
///
/// # Errors
/// As [`serialize_with`].
pub fn serialize_report(
    stream: &Stream,
    opts: &SerializeOptions,
) -> Result<(Vec<u8>, Vec<BlockReport>), Error> {
    serialize_detailed(stream, opts).map(|s| (s.bytes, s.reports))
}

/// The output of [`serialize_detailed`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Serialized {
    /// The stream, as [`serialize_with`] writes it. Its size in bits
    /// ([`stream_bits`]) is eight times its length.
    pub bytes: Vec<u8>,
    /// What was written for each IR meta-block, as [`serialize_report`] reports it.
    pub reports: Vec<BlockReport>,
    /// For each IR meta-block written compressed, its cost by category (as
    /// [`meta_block_cost`] computes it); `None` for the others.
    pub costs: Vec<Option<CostBreakdown>>,
}

/// Serializes a stream and reports its sizes: the bytes, what was written
/// for each meta-block, and the cost breakdown of each compressed one.
///
/// One call plans every meta-block once, while [`serialize_with`],
/// [`stream_bits`], and [`meta_block_cost`] each plan it again, which is
/// costly above [`CodeEffort::Fast`].
///
/// # Errors
/// As [`serialize_with`].
pub fn serialize_detailed(stream: &Stream, opts: &SerializeOptions) -> Result<Serialized, Error> {
    let mut w = BitWriter::new();
    let blocks = emit(&mut w, stream, *opts)?;
    let (reports, costs) = blocks.into_iter().unzip();
    Ok(Serialized {
        bytes: w.finish(),
        reports,
        costs,
    })
}

/// Exact size in bits of [`serialize_with`]'s output, including the final
/// padding (always a multiple of 8).
///
/// # Errors
/// As [`serialize_with`].
pub fn stream_bits(stream: &Stream, opts: &SerializeOptions) -> Result<u64, Error> {
    let mut c = BitCounter::new(0);
    emit(&mut c, stream, *opts)?;
    Ok(c.bit_len())
}

/// Bits of an uncompressed meta-block of `len` bytes written at bit offset `pos`.
fn uncompressed_bits(pos: u64, len: u32) -> u64 {
    let header = 4u64.saturating_add(u64::from(mlen_nibbles(len)).saturating_mul(4));
    let after = pos.saturating_add(header);
    let pad = after.wrapping_neg() & 7;
    header
        .saturating_add(pad)
        .saturating_add(u64::from(len).saturating_mul(8))
}

/// What was written for one IR meta-block, with its cost breakdown if compressed.
type Written = (BlockReport, Option<CostBreakdown>);

fn emit<S: BitSink>(
    sink: &mut S,
    stream: &Stream,
    opts: SerializeOptions,
) -> Result<Vec<Written>, Error> {
    let (data, traces) = execute(stream, &Limits::unlimited())?;
    sink.set_category(Category::Header);
    write_window_bits(sink, stream.window_bits);
    let last = traces.iter().rposition(|t| t.end > t.start);
    let mut closed = false;
    let mut out = checked::with_capacity(traces.len());
    for (i, (block, trace)) in stream.meta_blocks.iter().zip(&traces).enumerate() {
        let before = sink.bit_len();
        if trace.end == trace.start {
            let omitted = BlockReport {
                encoding: BlockEncoding::Omitted,
                bits: 0,
            };
            out.push((omitted, None));
            continue;
        }
        let is_last = Some(i) == last;
        let ctx = EmitContext {
            data: &data,
            window_bits: stream.window_bits,
            opts,
        };
        let (encoding, cost) = match block {
            MetaBlock::Uncompressed(bytes) => {
                write_uncompressed(sink, bytes)?;
                (BlockEncoding::Uncompressed, None)
            }
            MetaBlock::Compressed(mb) => {
                let (encoding, cost) = emit_compressed(sink, mb, trace, is_last, &ctx)?;
                closed = encoding == BlockEncoding::Compressed && is_last;
                (encoding, cost)
            }
        };
        let bits = sink.bit_len().saturating_sub(before);
        out.push((BlockReport { encoding, bits }, cost));
    }
    if !closed {
        sink.set_category(Category::Header);
        sink.put(2, 0b11);
    }
    sink.pad_to_byte();
    Ok(out)
}

/// Stream-wide inputs of meta-block emission.
struct EmitContext<'a> {
    data: &'a [u8],
    window_bits: u8,
    opts: SerializeOptions,
}

/// Writes a compressed IR meta-block compressed or uncompressed, whichever
/// is smaller; returns the form used and, if compressed, its cost. The plan
/// is chosen once and both measured and written from it.
fn emit_compressed<S: BitSink>(
    sink: &mut S,
    mb: &CompressedMetaBlock,
    trace: &MetaBlockTrace,
    is_last: bool,
    ctx: &EmitContext<'_>,
) -> Result<(BlockEncoding, Option<CostBreakdown>), Error> {
    let (data, opts) = (ctx.data, ctx.opts);
    let env = MetaBlockEnv {
        data,
        start: trace.start,
        window_bits: ctx.window_bits,
    };
    let (plan, cost) = Planner::new(mb, env, Work::unlimited()).choose(opts)?;
    let bytes = data
        .get(trace.start..trace.end)
        .ok_or(Error::InvalidIr("meta-block range"))?;
    if opts.allow_uncompressed && trace.cache_before == trace.cache_after {
        let pos = sink.bit_len();
        let compressed = cost.bit_len();
        let len = u32::try_from(bytes.len()).map_err(|_| Error::Overflow)?;
        let raw = uncompressed_bits(pos, len);
        let (end_c, end_u) = if is_last {
            (
                checked::bytes_for_bits(pos.saturating_add(compressed)),
                checked::bytes_for_bits(pos.saturating_add(raw).saturating_add(2)),
            )
        } else {
            (pos.saturating_add(compressed), pos.saturating_add(raw))
        };
        if end_u < end_c {
            write_uncompressed(sink, bytes)?;
            return Ok((BlockEncoding::Uncompressed, None));
        }
    }
    write_compressed(sink, mb, &env, &plan, is_last)?;
    Ok((
        BlockEncoding::Compressed,
        Some(CostBreakdown::from_counter(&cost)),
    ))
}

#[cfg(test)]
mod tests;
