// SPDX-License-Identifier: MIT
//! The SIMD level a target guarantees, for code outside dispatched entries.
//!
//! Prefix-code construction, histogram shaping and the match finders' cache
//! hints run in ordinary functions, not inside the encoders' per-level
//! `#[target_feature]` entries. Handing them the encoder's detected level
//! would turn every vector operation into an out-of-line call, so they use
//! the level every build of the target already has: SSE2 on x86 and x86-64,
//! NEON on `AArch64`, scalar lanes elsewhere. Selecting it needs no detection;
//! `Level::baseline` is a constant, and the selection folds away. In
//! krapfli-seed there is only the scalar token of [`crate::simd`].

use crate::simd::{Scalar, Simd};

/// A computation that runs at any SIMD level.
pub(crate) trait Kernel {
    /// What the computation returns.
    type Output;

    /// Runs the computation with `simd`.
    fn run<S: Simd>(self, simd: S) -> Self::Output;
}

/// Runs `kernel` with the scalar token (krapfli-seed has no other level).
#[inline]
pub(crate) fn run<K: Kernel>(kernel: K) -> K::Output {
    kernel.run(Scalar)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
mod tests {
    use crate::simd::Lanes;

    use super::*;

    struct LaneCount;

    impl Kernel for LaneCount {
        type Output = usize;

        fn run<S: Simd>(self, simd: S) -> usize {
            crate::simd::u8x16::splat(simd, 1)
                .to_array()
                .iter()
                .map(|&lane| usize::from(lane))
                .sum()
        }
    }

    #[test]
    fn a_kernel_runs_at_the_baseline_level() {
        assert_eq!(run(LaneCount), 16);
    }
}
