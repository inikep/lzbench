// SPDX-License-Identifier: MIT
//! Window size lowering.
//!
//! The stream header codes a 16-bit window in 1 bit, 18 to 24 bits in 4, and
//! the others in 7. Lowering the window is valid exactly when the stream
//! still decodes to the same bytes: every backward distance fits the smaller
//! window, and every static dictionary reference keeps its meaning (its
//! distance base `min(position, window)` is unchanged where it occurs).

use krapfli::Limits;
use krapfli::ir::Stream;

/// The window size exponent with the cheapest header.
const CHEAPEST_WINDOW: u8 = 16;

/// `stream` with the cheapest window if that still decodes to `data` and
/// is not already used; else `None`.
pub(super) fn lower(stream: &Stream, data: &[u8]) -> Option<Stream> {
    if stream.window_bits == CHEAPEST_WINDOW {
        return None;
    }
    let candidate = Stream {
        window_bits: CHEAPEST_WINDOW,
        meta_blocks: stream.meta_blocks.clone(),
    };
    let decoded = krapfli::interpret(&candidate, &Limits::unlimited()).ok()?;
    (decoded == data).then_some(candidate)
}
