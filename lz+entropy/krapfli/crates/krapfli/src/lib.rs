// SPDX-License-Identifier: MIT
//! krapfli: an ultra-high-effort Brotli encoder that emits standard RFC 7932 streams.
//!
//! This crate contains the correctness-critical core: bit I/O, the format
//! tables, prefix codes, a stream parser into an intermediate representation
//! ([`ir`]), an interpreter that executes and validates the IR, and a
//! serializer that turns the IR back into a stream with exact cost accounting.
#![forbid(unsafe_code)]

pub mod bit_reader;
pub mod bit_writer;
mod checked;
pub mod context;
pub mod dictionary;
pub mod distance;
pub mod encode;
pub mod error;
mod exec;
pub mod interpret;
pub mod ir;
pub mod parse;
pub mod prefix;
pub mod tables;
pub mod transform;

pub use encode::{
    BlockEncoding, BlockReport, CodeEffort, CostBreakdown, Histograms, MetaBlockEnv,
    SerializeOptions, Serialized, meta_block_cost, serialize, serialize_detailed, serialize_report,
    serialize_with, stream_bits,
};
pub use error::{Error, Limits};
pub use interpret::interpret;
pub use parse::{decode, parse, parse_with_output};
