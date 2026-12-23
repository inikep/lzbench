// SPDX-License-Identifier: MIT
//! Whether a meta-block is worth compressing at all.
//!
//! Ports `ShouldCompress` from `c/enc/encode.c` of the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`).

use crate::cast::{low_u32, u32_to_usize, usize_to_f64};
use crate::shared::histogram::{HistogramLiteral, bits_entropy};
use crate::shared::ringbuffer::Window;

/// Stride the compressibility check samples literals at (`kSampleRate`).
const SAMPLE_RATE: u32 = 13;

/// Bits per byte above which sampled data is stored uncompressed.
const MIN_ENTROPY: f64 = 7.92;

/// Fraction of a block that has to be literals before it is even sampled.
const LITERAL_FRACTION: f64 = 0.99;

/// Decides whether a meta-block is worth compressing at all.
///
/// Mirrors `ShouldCompress`. Even at these qualities the reference refuses to
/// spend a prefix code on data its sample says is noise.
pub(super) fn should_compress(
    window: Window<'_>,
    last_flush_pos: u64,
    bytes: usize,
    num_literals: usize,
    num_commands: usize,
) -> bool {
    if bytes <= 2 {
        return false;
    }
    if num_commands >= (bytes >> 8).saturating_add(2) {
        return true;
    }
    if usize_to_f64(num_literals) <= LITERAL_FRACTION * usize_to_f64(bytes) {
        return true;
    }
    let mut literal_histo = HistogramLiteral::default();
    let bit_cost_threshold = usize_to_f64(bytes) * MIN_ENTROPY / f64::from(SAMPLE_RATE);
    let samples = crate::checked::div_ceil(bytes, u32_to_usize(SAMPLE_RATE));
    let mut pos = low_u32(last_flush_pos);
    for _ in 0..samples {
        literal_histo.add(usize::from(
            window
                .data
                .get(u32_to_usize(pos) & window.mask)
                .copied()
                .unwrap_or(0),
        ));
        pos = pos.wrapping_add(SAMPLE_RATE);
    }
    bits_entropy(&literal_histo.data) <= bit_cost_threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The noise of `random_literals_are_stored_uncompressed`, which the
    /// entropy sample refuses to compress.
    fn noise() -> alloc::vec::Vec<u8> {
        let mut rng = 0x1234_5678u64;
        (0..200_000)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 24) as u8
            })
            .collect()
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "a scalar heuristic over 200 KB, too slow for Miri; it reaches no SIMD kernel"
    )]
    fn enough_commands_compress_even_noise() {
        // One command per 256 bytes, plus two, is enough.
        let data = noise();
        let window = Window {
            data: &data,
            mask: usize::MAX,
        };
        let bytes = data.len();
        assert!(should_compress(window, 0, bytes, bytes, bytes / 256 + 2));
        assert!(!should_compress(window, 0, bytes, bytes, bytes / 256 + 1));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "a scalar heuristic over 200 KB, too slow for Miri; it reaches no SIMD kernel"
    )]
    fn few_enough_literals_compress_even_noise() {
        // At most 99% of the bytes as literals is enough.
        let data = noise();
        let window = Window {
            data: &data,
            mask: usize::MAX,
        };
        assert!(should_compress(window, 0, 200_000, 198_000, 1));
        assert!(!should_compress(window, 0, 200_000, 198_001, 1));
    }

    #[test]
    fn a_tiny_block_is_never_compressed() {
        let window = Window {
            data: &[1, 2],
            mask: usize::MAX,
        };
        assert!(!should_compress(window, 0, 2, 2, 0));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "a scalar heuristic over 200 KB, too slow for Miri; it reaches no SIMD kernel"
    )]
    fn random_literals_are_stored_uncompressed() {
        let mut rng = 0x1234_5678u64;
        let data: Vec<u8> = (0..200_000)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 24) as u8
            })
            .collect();
        let window = Window {
            data: &data,
            mask: usize::MAX,
        };
        assert!(!should_compress(window, 0, data.len(), data.len(), 1));
    }
}
