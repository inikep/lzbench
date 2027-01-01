//! Unified compression backends for UltraZip v2 (`cl`, `cb`, `cc`, `cm`).
//! Each module is gated by Cargo features so minimal targets such as `uz-sfx` compile only
//! what they need (`cm`).

pub mod budget;
pub mod traits;

// The codecs still have copies of their own. Once they use these, the `allow` goes.
#[allow(dead_code)]
pub(crate) mod util;

#[cfg(feature = "cl")]
pub mod cl;

#[cfg(feature = "cb")]
pub mod cb;

#[cfg(feature = "cc")]
pub mod cc;

#[cfg(feature = "cm")]
pub mod cm;

pub use traits::SegmentCodec;

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
fn worker_count(requested: usize) -> usize {
    if cfg!(feature = "multi-thread") {
        requested.max(1)
    } else {
        1
    }
}

/// Refuses `what` when it needs more than `max_mem_bytes`, and names the ceiling to allow.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn check_ceiling(what: &str, need: usize, max_mem_bytes: usize) -> uz_kernels::Result<()> {
    if need <= max_mem_bytes {
        return Ok(());
    }
    Err(uz_kernels::Error::InvalidInput(format!(
        "{what} needs {need} bytes of memory ({} MiB), more than the ceiling of {max_mem_bytes} bytes",
        need.div_ceil(1 << 20)
    )))
}

/// Most workers, `wanted` at most, whose memory `need(workers)` stays within `max_mem_bytes`.
/// Refuses `what` when one worker already takes more.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
fn workers_within(
    what: &str,
    wanted: usize,
    max_mem_bytes: usize,
    need: impl Fn(usize) -> usize,
) -> uz_kernels::Result<usize> {
    check_ceiling(what, need(1), max_mem_bytes)?;
    Ok((2..=wanted).rev().find(|&w| need(w) <= max_mem_bytes).unwrap_or(1))
}

/// Runs its closure when the thread unwinds. The threads of a pipeline wait for each other on
/// condition variables, and `std::thread::scope` only re-raises a panic once they have all
/// ended: without this, one that panics leaves the others waiting forever.
///
/// Declare it before anything that locks: it then drops last, with no lock held.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
struct EndOnPanic<F: Fn()>(F);

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
impl<F: Fn()> Drop for EndOnPanic<F> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            (self.0)();
        }
    }
}

#[cfg(all(test, any(feature = "cl", feature = "cb", feature = "cc")))]
mod pipeline_tests;

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub use traits::{
    decode_for_tier, decode_for_tier_shared, encode_for_tier, encode_for_tier_owned, encode_for_tier_shared,
    encode_for_tier_shared_owned, trim_payload,
};
#[cfg(feature = "cl")]
pub use traits::{decode_cl_into, decode_cl_to_slice, encode_cl_into};
