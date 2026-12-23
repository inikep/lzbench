// SPDX-License-Identifier: MIT
//! Formally verified building blocks of the krapfli Brotli encoder.
//!
//! Every function here is written in the Rust subset that Anneal
//! (google/anneal) can capture: no dependencies, no generics, no iterators or
//! closures, no trait-operator calls, no floating point, `while` loops with
//! explicit indexes, and errors returned as values instead of panics. See
//! `docs/development/VERIFICATION.md` at the repository root for what is proven about each
//! function (Anneal against the compiled Rust, a Lean model only, or tests
//! only) and `README.md` in this crate for the lint deviations this requires.
//!
//! The functions mirror the semantics of the existing implementations in the
//! `krapfli` crate; integration tests cross-check them.

#![no_std]
#![forbid(unsafe_code)]

pub mod bits;
pub mod context;
pub mod distance;
pub mod kraft;
pub mod tables;
