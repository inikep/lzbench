// SPDX-License-Identifier: MIT
//! The execution backend. mbrotli selected a SIMD level here at run time;
//! krapfli-seed runs every kernel on the scalar token of [`crate::simd`], so
//! the backend has one value.

/// The one backend: scalar kernels, vectorized by the compiler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Backend;

impl Backend {
    /// The scalar backend, under the name the adopted tests use.
    #[cfg(test)]
    pub(crate) const SCALAR: Self = Self;

    /// Every token a unit test should run a kernel with.
    #[cfg(test)]
    pub(crate) fn levels() -> Vec<crate::simd::Scalar> {
        Vec::from([crate::simd::Scalar])
    }
}
