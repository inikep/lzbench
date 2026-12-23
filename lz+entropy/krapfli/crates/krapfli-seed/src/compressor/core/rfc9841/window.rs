// SPDX-License-Identifier: MIT
//! Resolving a stream's window, from the parameters to the header bits.
//!
//! Ports `EncodeWindowBits` and the window half of `SanitizeParams` from
//! `c/enc/encode.c` and `c/enc/quality.h` of the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`). mbrotli extends this with the
//! RFC 9841 large-window header, which krapfli never uses and this crate
//! dropped.
//!
//! Every encoder family resolves its window through this one module, so the
//! header, the largest backward distance and the amount of history actually
//! kept are always derived from the same decision.

use crate::cast::{u8_to_usize, usize_low_u16};
use crate::compressor::CompressParams;

/// The window a stream was resolved to.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct ResolvedWindow {
    /// Window size written to the stream header, in bits.
    declared_bits: usize,
}

impl ResolvedWindow {
    /// Resolves the window `params` asks for.
    ///
    /// No range check is needed here: `WindowBits` can only be built by a
    /// constructor that already made one.
    pub(crate) const fn new(params: &CompressParams) -> Self {
        Self {
            declared_bits: u8_to_usize(params.lgwin.bits()),
        }
    }

    /// Returns the window the encoder keeps history for, in bits, which is
    /// the declared window.
    pub(crate) const fn encoder_bits(self) -> usize {
        self.declared_bits
    }

    /// Encodes the stream header.
    ///
    /// Returns the bits and how many of them there are, in the reference's
    /// `last_bytes` / `last_bytes_bits` form: the RFC 7932 encoding of one,
    /// four or seven bits.
    pub(crate) const fn header(self) -> (u16, u32) {
        let bits = self.declared_bits;
        if bits == 16 {
            (0, 1)
        } else if bits == 17 {
            (1, 7)
        } else if bits > 17 {
            (usize_low_u16((bits.saturating_sub(17) << 1) | 0x01), 4)
        } else {
            (usize_low_u16((bits.saturating_sub(8) << 4) | 0x01), 7)
        }
    }
}

#[cfg(test)]
mod tests {}
