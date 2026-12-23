// SPDX-License-Identifier: MIT
//! Adopted safe Rust Brotli encoder for krapfli's seed streams.
//!
//! Derived from mbrotli 0.5.23 (itself a port of the Google Brotli reference
//! encoder); see `PROVENANCE.md`.
#![forbid(unsafe_code)]
// Library code is held to the full workspace lint table. Unit test modules may use plain
// arithmetic, casts, indexing, and the panicking std APIs on values they control.
#![cfg_attr(
    test,
    allow(
        clippy::arithmetic_side_effects,
        clippy::indexing_slicing,
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::cast_possible_wrap,
        clippy::disallowed_methods,
        clippy::disallowed_macros,
        clippy::excessive_nesting,
        clippy::too_many_lines,
        clippy::too_many_arguments,
        clippy::cognitive_complexity,
        clippy::float_cmp,
        reason = "test code may use plain arithmetic, casts, indexing, and panicking std APIs"
    )
)]

#[macro_use]
extern crate alloc;

#[cfg(test)]
extern crate std;

mod api;
mod backend;
pub(crate) mod cast;
mod checked;
mod compressor;
pub(crate) mod ix;
mod shared;
mod simd;
mod window;

pub use api::{
    Error, MAX_LGBLOCK, MAX_LGWIN, MAX_NPOSTFIX, MAX_QUALITY, MIN_LGBLOCK, MIN_LGWIN, MIN_QUALITY,
    Mode, Params, REFERENCE_VERSION, VERSION, compress,
};
use backend::Backend;
use window::{ConfigError, Window, WindowEncoding};
