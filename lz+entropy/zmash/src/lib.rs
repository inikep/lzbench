//! DEFLATE (RFC 1951), zlib (RFC 1950) and gzip (RFC 1952). The interface can still change before version 1.0.
//!
//! ```
//! use zmash::{Compressor, Decompressor, Format};
//!
//! let data = b"hello hello hello hello";
//! let packed = Compressor::new(6).unwrap().compress_to_vec(Format::Gzip, data);
//! let mut out = [0; 23];
//! let done = Decompressor::new().decompress(Format::Gzip, &packed, &mut out).unwrap();
//! assert_eq!((done.read, done.written), (packed.len(), data.len()));
//! assert_eq!(&out, data);
//! ```
//!
//! These two need all of the input at once, and a buffer for all of the output. [`StreamCompressor`] and
//! [`StreamDecompressor`] take both in pieces, and `CompressWriter` and `DecompressReader` do that for everything that is written
//! or read.
//!
//! # Levels
//!
//! | Level | What it does |
//! |---|---|
//! | 0 | Stores the data as it is |
//! | 1, 2, 3 | Look for matches with the method that is the fastest one on the CPU at hand. Each finds more than the one before |
//! | 4 to 8 | Find the cheapest way to write the data with the matches that they know. Each compares with more of the text before |
//! | 9 | Finds the nearest match of each length up to 16 and a longer one for each position, and then the cheapest way through all of them, twice. Its output is about 1.5% smaller than that of level 8, and it takes 3 to 4 times as long for large inputs |
//! | 10 | Does this with all lengths, and looks for the cheapest way again and again. Its output is nearly always the smallest of all levels, but it takes 30 to 90 times as long as level 8 for large inputs, depending on the CPU, and for small ones, from about 0.2 ms with 64 bytes to about 2 ms with 4 KB on a fast CPU |
//!
//! Level 10 makes the same output everywhere. Levels 4 to 9 make the same output in all 64-bit programs on CPUs with AVX2 or NEON, and in
//! WebAssembly with SIMD. The output of levels 1 to 3 depends on the CPU, and so does that of levels 4 to 9 in other programs and on other
//! CPUs. Without AVX2 or NEON, levels 2 and 3 use the same method, and on x86-64, so do levels 4 to 8. Level 9 works like level 10 there,
//! but only takes half as long. Levels 1 to 8 use faster code for small inputs.
//!
//! Up to 4 KB, level 1 is for speed alone: such an input, or what a stream gets between two flushes, is mostly written with the
//! codes that the format has for all data. With 1 KB, that takes less than half as long as level 2, and the output is about 20%
//! larger.
//!
//! # Unsafe code
//!
//! Unsafe code is denied everywhere except in the modules that say `#[allow(unsafe_code)]` below, and in `inflate::lanes_x86`, which
//! has the inner loop of the decoder in assembly. Each unsafe block there says why it is sound. Those modules are as small as
//! possible, and everything that they offer to the others is safe to call. `prof`, which reads the CPU's clock and only exists for
//! this repository's own tools, has some unsafe code, too.
#![cfg_attr(not(test), no_std)] // The generators in `tests/util` need it.
#![deny(unsafe_code, unsafe_op_in_unsafe_fn, clippy::undocumented_unsafe_blocks)]
#![deny(asm_sub_register)] // Some CPUs with 64-bit registers have systems with 32-bit pointers. Assembly has to say which size it means.
#![warn(missing_docs)]

extern crate alloc;
#[cfg(test)]
extern crate self as zmash;
#[cfg(feature = "std")]
extern crate std; // This is what the generators of the integration tests call it.

#[macro_use]
mod prof;
mod common;
#[allow(unsafe_code)] // calls code for the CPU's features after checking for them
#[macro_use]
mod cpu;
#[allow(unsafe_code)] // SIMD loads and stores, zeroed memory
#[macro_use]
mod mem;
mod checksum;
mod deflate;
mod inflate;

pub use checksum::{adler32, crc32};
#[cfg(feature = "std")]
pub use deflate::CompressWriter;
pub use deflate::{
    CompressError, Compressor, Flush, MAX_LEVEL, MIN_LEVEL, StreamCompressor, compress_bound, free_unused_memory,
};
#[cfg(feature = "std")]
pub use inflate::DecompressReader;
pub use inflate::{DecompressError, Decompressed, Decompressor, StreamDecompressor};

/// What is around the compressed data
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Format {
    /// Nothing: bare DEFLATE data
    Raw,
    /// A zlib header, and an Adler-32 checksum at the end
    Zlib,
    /// A gzip header, and a CRC-32 checksum and the size at the end
    Gzip,
}

/// Why a call for a stream has returned. The numbers are those of the C interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The stream has ended, and all of its output has been written.
    Done = 0,
    /// All input has been read, and everything that has to come out for it has been written. The next call needs more input.
    NeedsInput = 2,
    /// There is more to write than there was room for, so the next call needs more room.
    NeedsOutput = 3,
}

/// What a call for a stream has done
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub struct Progress {
    /// Bytes of the input that have been read. The next call has to go on behind them.
    pub read: usize,
    /// Bytes of output
    pub written: usize,
    /// What the next call needs
    pub status: Status,
}

/// For this repository's own tests and tools. Anything in here can change at any time.
#[doc(hidden)]
pub mod internals {
    pub use crate::cpu::{cpu_features, limit_cpu_features};
    #[cfg(feature = "prof")]
    pub use crate::prof::{Counters, take_counters, tick};
}

/// Tests the examples in the README.
#[cfg(all(doctest, feature = "std"))]
#[doc = include_str!("../README.md")]
struct Readme;
