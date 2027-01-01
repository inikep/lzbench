//! The memory that one worker needs, for each codec.
//!
//! With these the container can size the plan of a worker and count the workers that fit under its
//! ceiling, without naming a codec.
//!
//! # Invariants
//! - An answer depends on the arguments alone: not on the machine, not on the threads.
//! - A codec that this build leaves out answers `usize::MAX`, which never fits beside another worker,
//!   or `None`. Only [`encode_target`] has an answer for every tier in every build.
//! - Lengths and levels may come from a damaged archive: any `u32` and any `u8` have an answer.

// Each codec looks at other arguments, and a build may leave any of them out.
#![cfg_attr(
    not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")),
    allow(unused_variables)
)]

use uz_kernels::Tier;
#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
use uz_kernels::{MemoryPlan, StreamKind};

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
use crate::traits::Block;

/// Plan budget of a worker that codes segments of `segment` bytes, before the container holds it to
/// its ceiling. `max_mem` is that ceiling: Turbo and Hutter1T look at it.
///
/// It chooses the model, hence the bytes of the archive, and the decoder computes it again. Never
/// change a value.
pub fn encode_target(tier: Tier, level: i32, segment: usize, max_mem: usize) -> usize {
    let at_least = |base: usize, per_byte: usize| base.max(segment.saturating_mul(per_byte));
    match tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::turbo_worker_budget(level, segment, max_mem),
        // A segment that the container stored needs no codec, but a budget all the same.
        #[cfg(not(feature = "cl"))]
        Tier::Turbo => at_least(64 << 20, 4),
        Tier::Balanced => at_least(if level >= 8 { 64 << 20 } else { 32 << 20 }, 18),
        Tier::High => {
            let base = match level {
                ..=2 => 64 << 20,
                3..=4 => 128 << 20,
                5..=6 => 256 << 20,
                _ => 512 << 20,
            };
            at_least(base, 6)
        }
        Tier::UltraCm => at_least(256 << 20, 6),
        Tier::Extreme => at_least(512 << 20, 6),
        Tier::Hutter1T => max_mem,
    }
}

/// Plan budget of a worker that decodes a segment of `transformed` bytes from an archive cut every
/// `segment` bytes, where it is not the one for coding: only the decoder of Turbo needs far less
/// than its encoders.
pub fn decode_target(tier: Tier, segment: usize, transformed: usize) -> Option<usize> {
    match tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => Some(crate::cl::decode_worker_bytes(segment, transformed)),
        _ => None,
    }
}

/// Most bytes a worker holds while it codes a segment of at most `transformed` bytes in a plan of
/// `budget` bytes, that segment included.
pub fn encode_need(tier: Tier, level: i32, budget: usize, transformed: usize) -> usize {
    match tier {
        #[cfg(feature = "cb")]
        Tier::Balanced => crate::cb::encode_reservation(level, transformed),
        #[cfg(feature = "cc")]
        Tier::High => crate::cc::encode_reservation(budget, level, transformed),
        // The others may fill the plan they get.
        #[cfg(feature = "cl")]
        Tier::Turbo => budget,
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => budget,
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => usize::MAX,
    }
}

/// Most bytes a worker holds while it decodes `payload` bytes to at most `transformed` bytes with the
/// model of `profile` (see [`recorded_profile`]), both included.
///
/// `usize::MAX` for the CM tiers in any build: their payload records how large the model is, and only
/// the plan bounds it.
pub fn decode_need(tier: Tier, profile: i32, transformed: usize, payload: usize) -> usize {
    match tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::decode_worker_bytes(0, transformed.max(payload)),
        #[cfg(feature = "cb")]
        Tier::Balanced => crate::cb::decode_reservation(profile, transformed.max(payload)),
        #[cfg(feature = "cc")]
        Tier::High => crate::cc::decode_bytes(profile, transformed, payload),
        _ => usize::MAX,
    }
}

/// Highest profile, up to `level`, that a plan of `budget` bytes admits for a segment of `len` bytes,
/// or 0 when it can only be stored. A shorter segment needs less, so `len` 1 gives the highest one
/// that any segment can have.
///
/// Turbo and High only. The others answer `level`, which their profiles never exceed.
pub fn max_profile(tier: Tier, level: i32, budget: usize, len: usize) -> i32 {
    match tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => highest_fit::<crate::cl::ClCodec>(level, budget, len),
        #[cfg(feature = "cc")]
        Tier::High => highest_fit::<crate::cc::CcCodec>(level, budget, len),
        _ => level,
    }
}

#[cfg(any(feature = "cl", feature = "cc"))]
fn highest_fit<B: Block>(level: i32, budget: usize, len: usize) -> i32 {
    let plan = MemoryPlan::compute(budget, len, StreamKind::Generic, B::TIER);
    (1..=level.clamp(1, B::MAX_LEVEL)).rev().find(|&l| B::fits(&plan, len, l)).unwrap_or(0)
}

/// Profile that a payload was coded with, 0 for a stored one. An unreadable one counts as the
/// highest: its decoder reports the error.
///
/// High only. The others answer `level`, from the segment header of the container, which their
/// profiles never exceed.
pub fn recorded_profile(tier: Tier, level: u8, payload: &[u8]) -> i32 {
    match tier {
        #[cfg(feature = "cc")]
        Tier::High => {
            let highest = crate::cc::CcCodec::MAX_LEVEL;
            crate::cc::recorded_profile(payload).map_or(highest, |l| l.clamp(0, highest))
        }
        _ => i32::from(level),
    }
}

/// Memory that a worker asks its [`SpareThreads`](uz_kernels::SpareThreads) for with its first helper
/// thread, or `None` when a segment of `segment` bytes has no work for one.
///
/// Turbo only, from level 6. The helpers of Balanced are part of [`encode_need`] and [`decode_need`].
/// High asks for 2.5 MiB, which the container does not plan for.
pub fn helper_need(tier: Tier, level: i32, segment: usize) -> Option<usize> {
    match tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::turbo_helper_bytes(level, segment),
        _ => None,
    }
}

/// Whether Balanced `level` codes segments of `segment_bytes` with the model of levels 8 and 9 while
/// two workers fit under `max_mem_bytes`. Without the room for it, the codec falls back to level 7.
/// `false` for the levels below 8, which have no such model.
pub fn cb_ultra_fits(level: i32, max_mem_bytes: usize, segment_bytes: usize) -> bool {
    #[cfg(feature = "cb")]
    if level >= 8 {
        let budget = encode_target(Tier::Balanced, level, segment_bytes, max_mem_bytes);
        if budget.saturating_mul(2) <= max_mem_bytes {
            // A transform may make a segment longer: this leaves it 1.6 %.
            let len = segment_bytes.saturating_add(segment_bytes / 64);
            let plan = MemoryPlan::compute(budget, len, StreamKind::Generic, Tier::Balanced);
            return crate::cb::CbCodec::fits(&plan, len, level);
        }
    }
    false
}
