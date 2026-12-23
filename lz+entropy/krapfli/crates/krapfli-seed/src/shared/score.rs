// SPDX-License-Identifier: MIT
//! Scoring of backward references.
//!
//! Ports the scoring block of `c/enc/hash.h` from the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`). Every comparison the greedy
//! match finders make goes through these integers, so an "equivalent"
//! floating-point estimate would change which match is chosen and therefore the
//! output.
//!
//! This lives beside the static dictionary rather than inside `core::greedy`
//! because the dictionary probe scores its own candidates, and the dictionary is
//! shared. Qualities ten and eleven never use it: they price candidates in `f32`
//! through [`crate::compressor::core::hq::cost`] instead.

#[cfg(test)]
mod tests {}
