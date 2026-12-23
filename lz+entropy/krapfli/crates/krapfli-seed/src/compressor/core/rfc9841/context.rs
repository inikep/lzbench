// SPDX-License-Identifier: MIT
//! The attached shared dictionary context, removed in krapfli-seed.
//!
//! mbrotli lets a stream consult an RFC 9841 shared dictionary (a prefix or a
//! serialized dictionary) through this type. krapfli never attaches one, so
//! krapfli-seed dropped the dictionary code and keeps this type only as an
//! uninhabited placeholder: every `Option<&SharedContextInner>` the encoder
//! carries is `None`, and the branches that would consult a dictionary are
//! unreachable by construction (`match *context {}`).

/// An attached dictionary context. It has no values.
#[derive(Debug)]
pub(crate) enum SharedContextInner {}

impl SharedContextInner {
    /// The combined size of the attached prefixes (never called: no value of
    /// this type exists).
    pub(crate) const fn total_size(&self) -> usize {
        match *self {}
    }
}
