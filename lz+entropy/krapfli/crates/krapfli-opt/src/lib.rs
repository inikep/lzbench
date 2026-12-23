// SPDX-License-Identifier: MIT
//! IR-to-IR optimizers for the krapfli Brotli encoder.
//!
//! Every optimizer takes a valid [`krapfli::ir::CompressedMetaBlock`] and
//! leaves a valid meta-block that decodes to the same bytes and whose exact
//! serialized cost is not larger than before. Gains are always measured with
//! [`krapfli::meta_block_cost`], never with estimated entropy alone.

mod budget;
mod checked;
pub mod dict;
pub mod entropy;
pub mod meta;
pub mod parse;
mod pipeline;
mod tier;
mod types;

#[cfg(test)]
mod golden_tests;

pub use budget::{MEMORY_SLACK, memory_need};
pub use pipeline::{optimize_stream, optimize_stream_with_options, tier_chain};
pub use types::{Effort, Error, Optimized, Options, Outcome};
