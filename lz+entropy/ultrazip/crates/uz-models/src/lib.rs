//! Unified compression backends for UltraZip v2 (`cl`, `cb`, `cc`, `cm`).
//! Each module is gated by Cargo features so minimal targets such as `uz-sfx` compile only
//! what they need (`cm-decode-1t`).

pub mod traits;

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

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub use traits::{
    decode_for_tier, decode_for_tier_shared, encode_for_tier, encode_for_tier_owned, encode_for_tier_shared,
};
