// SPDX-License-Identifier: MIT
//! C interface to krapfli: one-shot, in-memory compression and decompression.
//!
//! `include/krapfli.h` documents the functions for C callers. The compressed
//! bytes are the ones the `krapfli` command writes for the same effort and
//! window. This file is safe Rust; the raw pointers stay in `abi`.

#[expect(
    unsafe_code,
    reason = "a C interface takes raw pointers; this module only turns them into slices"
)]
mod abi;

pub use abi::{krapfli_compress, krapfli_compress_bound, krapfli_decompress};

use krapfli::Limits;
use krapfli_encoder::pipeline::{self, PipelineConfig};
use krapfli_encoder::seeds;
use krapfli_opt::Effort;

/// Why a call failed. The values are part of the C interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    /// The output was written.
    Ok = 0,
    /// A null pointer, or an effort, window, or thread count out of range.
    BadArgument = 1,
    /// The output buffer is too small.
    OutputTooSmall = 2,
    /// The input to decompress is not a valid Brotli stream.
    InvalidStream = 3,
    /// Compression failed, for example because memory ran out.
    Failed = 4,
}

/// The `--seed` default of the command-line tool.
const SEARCH_SEED: u64 = 0;

/// Compresses `data` and returns the smallest verified stream.
fn compress(data: &[u8], effort: u32, lgwin: u8, threads: usize) -> Result<Vec<u8>, Status> {
    if !(1..=1000).contains(&effort)
        || !(seeds::MIN_LGWIN..=seeds::MAX_LGWIN).contains(&lgwin)
        || !(1..=256).contains(&threads)
    {
        return Err(Status::BadArgument);
    }
    let seeds = seeds::plan(data.len(), effort, lgwin, None);
    let config = PipelineConfig {
        data,
        original: None,
        seeds: &seeds,
        effort: Effort {
            level: effort,
            seed: SEARCH_SEED,
        },
        iterations: pipeline::default_iterations(effort),
        threads,
        deadline: None,
        cancel: None,
        max_memory_bytes: Limits::DEFAULT_MAX_MEMORY,
        optimizer_memory: None,
        stage: None,
    };
    pipeline::run(&config)
        .map(|result| result.best)
        .map_err(|_| Status::Failed)
}

/// Decompresses `stream`, which may expand to at most `capacity` bytes.
fn decompress(stream: &[u8], capacity: usize) -> Result<Vec<u8>, Status> {
    let limits = Limits {
        max_output_bytes: capacity,
        ..Limits::default()
    };
    krapfli::decode(stream, &limits).map_err(|error| match error {
        krapfli::Error::OutputLimit => Status::OutputTooSmall,
        _ => Status::InvalidStream,
    })
}
