// SPDX-License-Identifier: MIT
//! The prepared shared dictionary, removed in krapfli-seed.
//!
//! See `core::rfc9841::context`: krapfli never attaches a dictionary, so this
//! type is an uninhabited placeholder and every `Option` of it is `None`.

use super::core::rfc9841::context::SharedContextInner;

/// A prepared dictionary. It has no values.
#[derive(Debug)]
pub(crate) enum PreparedDictionary {}

impl PreparedDictionary {
    /// The attached context (never called: no value of this type exists).
    pub(crate) const fn inner(&self) -> &SharedContextInner {
        match *self {}
    }
}
