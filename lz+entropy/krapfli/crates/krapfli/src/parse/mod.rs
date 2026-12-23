// SPDX-License-Identifier: MIT
//! Stream parser: RFC 7932 bytes to the IR, decoding the output along the way.
//!
//! The parser rejects every stream the reference decoder (v1.2.1) rejects,
//! including streams with trailing bytes (as the reference command line tool
//! does), and enforces [`Limits`] on output size and memory.

pub(crate) mod body;
pub(crate) mod header;

use crate::bit_reader::BitReader;
use crate::context::ContextMode;
use crate::distance::{DistanceCache, DistanceParams};
use crate::error::{Budget, Error, Limits};
use crate::exec::{ExecState, Output, max_backward_distance};
use crate::ir::{
    BlockSwitchCodes, CompressedMetaBlock, MetaBlock, PrefixCode, PrefixCodes, Stream,
};
use crate::prefix::decode::Decoder;
use crate::prefix::read::read_prefix_code;
use crate::tables::{NUM_COMMAND_SYMBOLS, NUM_LITERAL_SYMBOLS};
use body::{Body, Machine, SplitState, decode_body};
use header::{CategoryHeader, Header, read_category, read_context_map, read_meta_block_header};

/// Parses a Brotli stream into the IR.
///
/// # Errors
/// Any format violation, truncation, trailing data, or exceeded [`Limits`].
pub fn parse(input: &[u8], limits: &Limits) -> Result<Stream, Error> {
    run(input, limits, true).map(|(stream, _)| stream)
}

/// Decodes a Brotli stream.
///
/// # Errors
/// Any format violation, truncation, trailing data, or exceeded [`Limits`].
pub fn decode(input: &[u8], limits: &Limits) -> Result<Vec<u8>, Error> {
    run(input, limits, false).map(|(_, output)| output)
}

/// Parses a stream and also returns its decoded output.
///
/// # Errors
/// As [`parse`].
pub fn parse_with_output(input: &[u8], limits: &Limits) -> Result<(Stream, Vec<u8>), Error> {
    run(input, limits, true)
}

struct State<'a> {
    reader: BitReader<'a>,
    budget: Budget,
    output: Output,
    cache: DistanceCache,
    max_backward: u32,
    record: bool,
}

fn run(input: &[u8], limits: &Limits, record: bool) -> Result<(Stream, Vec<u8>), Error> {
    let mut reader = BitReader::new(input);
    let window_bits = header::read_window_bits(&mut reader)?;
    let mut st = State {
        reader,
        budget: Budget::new(limits.max_memory_bytes),
        output: Output::new(limits.max_output_bytes),
        cache: DistanceCache::default(),
        max_backward: max_backward_distance(window_bits)?,
        record,
    };
    let mut meta_blocks = Vec::new();
    loop {
        let (block, is_last) = next_meta_block(&mut st)?;
        if let Some(b) = block
            && record
        {
            st.budget.push(&mut meta_blocks, b)?;
        }
        if is_last {
            break;
        }
    }
    if !st.reader.align_to_byte()? {
        return Err(Error::InvalidPadding);
    }
    if !st.reader.is_at_end() {
        return Err(Error::TrailingData);
    }
    let stream = Stream {
        window_bits,
        meta_blocks,
    };
    Ok((stream, st.output.into_bytes()))
}

/// Decodes one meta-block; returns its IR (if it carries data) and whether it was last.
fn next_meta_block(st: &mut State<'_>) -> Result<(Option<MetaBlock>, bool), Error> {
    match read_meta_block_header(&mut st.reader)? {
        Header::LastEmpty => Ok((None, true)),
        Header::Metadata { len, is_last } => {
            if !st.reader.align_to_byte()? {
                return Err(Error::InvalidPadding);
            }
            st.reader.read_bytes(len)?;
            Ok((None, is_last))
        }
        Header::Uncompressed { len } => {
            if !st.reader.align_to_byte()? {
                return Err(Error::InvalidPadding);
            }
            let n = usize::try_from(len).map_err(|_| Error::Overflow)?;
            let bytes = st.reader.read_bytes(n)?;
            st.output.extend(bytes, &mut st.budget)?;
            let block = if st.record {
                let mut v = Vec::new();
                st.budget.reserve(&mut v, n)?;
                v.extend_from_slice(bytes);
                Some(MetaBlock::Uncompressed(v))
            } else {
                None
            };
            Ok((block, false))
        }
        Header::Compressed { len, is_last } => {
            let mb = parse_compressed(st, len)?;
            Ok((mb.map(|b| MetaBlock::Compressed(Box::new(b))), is_last))
        }
    }
}

/// Codes read from a compressed meta-block header, kept for the IR.
struct HeaderCodes {
    literal: Vec<PrefixCode>,
    command: Vec<PrefixCode>,
    distance: Vec<PrefixCode>,
}

fn switch_codes(h: &CategoryHeader) -> Option<BlockSwitchCodes> {
    h.codes.as_ref().map(|(t, c)| BlockSwitchCodes {
        types: t.clone(),
        counts: c.clone(),
    })
}

fn parse_compressed(st: &mut State<'_>, len: u32) -> Result<Option<CompressedMetaBlock>, Error> {
    let mark = st.budget.used();
    let lit = read_category(&mut st.reader, &mut st.budget)?;
    let cmd = read_category(&mut st.reader, &mut st.budget)?;
    let dist = read_category(&mut st.reader, &mut st.budget)?;
    let switches = [switch_codes(&lit), switch_codes(&cmd), switch_codes(&dist)];
    let params_bits = st.reader.read(6)?;
    let npostfix = u8::try_from(params_bits & 3).map_err(|_| Error::Overflow)?;
    let ndirect = u8::try_from((params_bits >> 2) << npostfix).map_err(|_| Error::Overflow)?;
    let params = DistanceParams::new(npostfix, ndirect)?;
    let mut modes = Vec::new();
    for _ in 0..lit.num_types {
        let m = ContextMode::from_bits(st.reader.read(2)?);
        st.budget.push(&mut modes, m)?;
    }
    let lit_map_size = usize::from(lit.num_types).saturating_mul(64);
    let (literal_map, lit_trees) = read_context_map(&mut st.reader, lit_map_size, &mut st.budget)?;
    let dist_map_size = usize::from(dist.num_types).saturating_mul(4);
    let (distance_map, dist_trees) =
        read_context_map(&mut st.reader, dist_map_size, &mut st.budget)?;
    let lit_alphabet = u32::try_from(NUM_LITERAL_SYMBOLS).map_err(|_| Error::Overflow)?;
    let cmd_alphabet = u32::try_from(NUM_COMMAND_SYMBOLS).map_err(|_| Error::Overflow)?;
    let literal = read_codes(st, lit_trees, lit_alphabet)?;
    let command = read_codes(st, u32::from(cmd.num_types), cmd_alphabet)?;
    let distance = read_codes(st, dist_trees, params.alphabet_size())?;
    let codes = HeaderCodes {
        literal,
        command,
        distance,
    };
    let decoders_mark = st.budget.used();
    let mut body = Body {
        literal: SplitState::new(lit),
        command: SplitState::new(cmd),
        distance: SplitState::new(dist),
        params,
        modes,
        literal_map,
        distance_map,
        literal_trees: decoders(&codes.literal, &mut st.budget)?,
        command_trees: decoders(&codes.command, &mut st.budget)?,
        distance_trees: decoders(&codes.distance, &mut st.budget)?,
    };
    let decoder_bytes = st.budget.used().saturating_sub(decoders_mark);
    // Everything charged so far belongs to this meta-block's header (codes,
    // context maps, decoders) and is freed when it ends.
    let header_bytes = st.budget.used().saturating_sub(mark);
    let mut machine = Machine {
        reader: &mut st.reader,
        exec: ExecState {
            budget: &mut st.budget,
            output: &mut st.output,
            cache: &mut st.cache,
            max_backward: st.max_backward,
        },
        record: st.record,
    };
    let rec = decode_body(&mut machine, &mut body, len)?;
    if !st.record {
        // Without recording, the header allocations are freed on return (and
        // nothing is allocated before then); releasing them keeps the budget
        // a bound on live memory instead of a sum over all meta-blocks.
        st.budget.release(header_bytes);
        return Ok(None);
    }
    // The decoders are dropped on return; the IR keeps the codes themselves.
    st.budget.release(decoder_bytes);
    let [literal_switch, command_switch, distance_switch] = switches;
    Ok(Some(CompressedMetaBlock {
        commands: rec.commands,
        literals: rec.literals,
        distance_params: params,
        literal_split: body.literal.into_split(),
        command_split: body.command.into_split(),
        distance_split: body.distance.into_split(),
        context_modes: body.modes,
        literal_context_map: body.literal_map,
        distance_context_map: body.distance_map,
        codes: Some(PrefixCodes {
            literal_switch,
            command_switch,
            distance_switch,
            literal: codes.literal,
            command: codes.command,
            distance: codes.distance,
        }),
    }))
}

fn read_codes(st: &mut State<'_>, count: u32, alphabet: u32) -> Result<Vec<PrefixCode>, Error> {
    let mut out = Vec::new();
    for _ in 0..count {
        let code = read_prefix_code(&mut st.reader, alphabet, &mut st.budget)?;
        st.budget.push(&mut out, code)?;
    }
    Ok(out)
}

fn decoders(codes: &[PrefixCode], budget: &mut Budget) -> Result<Vec<Decoder>, Error> {
    let mut out = Vec::new();
    for code in codes {
        let d = Decoder::new(code, budget)?;
        budget.push(&mut out, d)?;
    }
    Ok(out)
}
