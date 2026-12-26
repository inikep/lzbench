//! Common codec interface implemented across Tiers 1..6.

use uz_kernels::{MemoryPlan, Result, SpareThreads, StreamDescriptor, Tier};

/// Per-segment encoding/decoding contract implemented by each model backend.
pub trait SegmentCodec {
    fn tier_supported(&self, tier: Tier) -> bool;

    fn encode_segment(
        &self,
        data: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        threads: usize,
    ) -> Result<Vec<u8>>;

    fn encode_segment_owned(
        &self,
        data: Vec<u8>,
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        threads: usize,
    ) -> Result<Vec<u8>> {
        self.encode_segment(&data, desc, plan, level, threads)
    }

    fn decode_segment(
        &self,
        payload: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        threads: usize,
    ) -> Result<Vec<u8>>;
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
mod bounded {
    use super::*;
    use uz_kernels::{Error, crc32::crc32};

    /// One transformed segment uses one model worker. The caller can schedule independent
    /// segments in parallel. The header records the selected profile, including stored mode.
    pub(crate) trait Block {
        const TIER: Tier;
        const MAX_LEVEL: i32;
        /// Whether the encoder of `level` stays inside `plan` for a `len`-byte segment.
        fn fits(plan: &MemoryPlan, len: usize, level: i32) -> bool;
        /// Whether a segment coded at `level` can be decoded inside `plan`. A codec whose
        /// decoder needs less than its encoder replaces this.
        fn decode_fits(plan: &MemoryPlan, len: usize, level: i32) -> bool {
            Self::fits(plan, len, level)
        }
        fn encode(data: &[u8], level: i32) -> Vec<u8>;
        /// Appends the coded segment to `out`. A codec that sizes its work from the plan,
        /// or writes in place, replaces this.
        fn encode_into(data: &[u8], level: i32, _plan: &MemoryPlan, out: &mut Vec<u8>) {
            out.extend_from_slice(&Self::encode(data, level));
        }
        fn decode(data: &[u8], len: usize, level: i32) -> Result<Vec<u8>>;
        /// Decodes within the plan when the decoder sizes buffers from the stream.
        fn decode_with_plan(data: &[u8], len: usize, level: i32, _plan: &MemoryPlan) -> Result<Vec<u8>> {
            Self::decode(data, len, level)
        }
        /// [`Block::encode_into`] on the calling thread, plus the threads it can take from
        /// `spare`. The bytes must not depend on them; a codec that runs on one thread keeps this.
        fn encode_into_mt(data: &[u8], level: i32, plan: &MemoryPlan, spare: &SpareThreads, out: &mut Vec<u8>) {
            let _ = spare;
            Self::encode_into(data, level, plan, out)
        }
        /// [`Block::decode_with_plan`] on the calling thread, plus the threads it can take
        /// from `spare`.
        fn decode_mt(data: &[u8], len: usize, level: i32, plan: &MemoryPlan, spare: &SpareThreads) -> Result<Vec<u8>> {
            let _ = spare;
            Self::decode_with_plan(data, len, level, plan)
        }
    }

    // Tier, model level (zero means stored), raw length, and CRC32.
    const HEADER: usize = 10;

    /// The rule for a codec with fixed tables and buffers proportional to the input:
    /// `scratch_factor` bounds the variable-size buffers per byte of input.
    #[cfg(feature = "cb")]
    pub(crate) fn linear_fits(plan: &MemoryPlan, len: usize, tables: usize, scratch_factor: usize) -> bool {
        tables <= plan.budget.context_table_bytes
            && len
                .checked_mul(scratch_factor)
                .and_then(|n| n.checked_add(HEADER + tables))
                .is_some_and(|n| n <= plan.budget.max_bytes)
    }

    fn validate<B: Block>(plan: &MemoryPlan, len: usize) -> Result<()> {
        if plan.tier != B::TIER
            || len > plan.budget.block_or_seg_bytes
            || len > i32::MAX as usize
            || len + HEADER > plan.budget.max_bytes
        {
            return Err(Error::InvalidInput(
                "segment exceeds its tier or memory plan".into(),
            ));
        }
        Ok(())
    }

    /// The threads a call that may use `threads` has besides the calling one.
    pub(crate) fn spare_beside_caller(threads: usize) -> SpareThreads {
        SpareThreads::new(crate::worker_count(threads) - 1)
    }

    /// [`SegmentCodec::encode_segment`] with threads shared with other segments.
    pub(crate) fn encode_shared<B: Block>(
        data: &[u8],
        plan: &MemoryPlan,
        level: i32,
        spare: &SpareThreads,
    ) -> Result<Vec<u8>> {
        validate::<B>(plan, data.len())?;
        let profile = (1..=level.clamp(1, B::MAX_LEVEL))
            .rev()
            .find(|&l| !data.is_empty() && B::fits(plan, data.len(), l));
        // The body follows the header in one buffer: no second copy of the payload.
        let mut out = Vec::new();
        out.extend_from_slice(&[B::TIER as u8, 0]);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc32(data).to_le_bytes());
        if let Some(l) = profile {
            B::encode_into_mt(data, l, plan, spare, &mut out);
        }
        match profile {
            Some(l) if out.len() - HEADER < data.len() => out[1] = l as u8,
            _ => {
                out.truncate(HEADER);
                out.extend_from_slice(data);
            }
        }
        // The codec reserved room for its worst case; the caller may hold many payloads.
        out.shrink_to_fit();
        Ok(out)
    }

    /// [`SegmentCodec::decode_segment`] with threads shared with other segments.
    pub(crate) fn decode_shared<B: Block>(payload: &[u8], plan: &MemoryPlan, spare: &SpareThreads) -> Result<Vec<u8>> {
        let Some((hdr, body)) = payload.split_at_checked(HEADER) else {
            return Err(Error::CorruptStream("truncated segment".into()));
        };
        let level = i32::from(hdr[1]);
        if hdr[0] != B::TIER as u8 || level > B::MAX_LEVEL {
            return Err(Error::CorruptStream("unknown segment profile".into()));
        }
        let len = u32::from_le_bytes(hdr[2..6].try_into().unwrap()) as usize;
        validate::<B>(plan, len)?;
        let raw = if level == 0 && len == body.len() {
            body.to_vec()
        } else if level > 0 && body.len() < len {
            if !B::decode_fits(plan, len, level) {
                return Err(Error::InvalidInput(
                    "segment model exceeds the memory plan".into(),
                ));
            }
            B::decode_mt(body, len, level, plan, spare)?
        } else {
            return Err(Error::CorruptStream("invalid segment size".into()));
        };
        if crc32(&raw).to_le_bytes() != hdr[6..10] {
            return Err(Error::CorruptStream("segment checksum mismatch".into()));
        }
        Ok(raw)
    }

    impl<B: Block> SegmentCodec for B {
        fn tier_supported(&self, tier: Tier) -> bool {
            tier == B::TIER
        }

        fn encode_segment(
            &self,
            data: &[u8],
            _: &StreamDescriptor,
            plan: &MemoryPlan,
            level: i32,
            threads: usize,
        ) -> Result<Vec<u8>> {
            encode_shared::<B>(data, plan, level, &spare_beside_caller(threads))
        }

        fn decode_segment(
            &self,
            payload: &[u8],
            _: &StreamDescriptor,
            plan: &MemoryPlan,
            _: i32,
            threads: usize,
        ) -> Result<Vec<u8>> {
            decode_shared::<B>(payload, plan, &spare_beside_caller(threads))
        }
    }
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
pub(crate) use bounded::Block;
#[cfg(feature = "cb")]
pub(crate) use bounded::{linear_fits, spare_beside_caller};

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
#[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
#[cold]
fn unsupported_tier() -> uz_kernels::Error {
    uz_kernels::Error::Unsupported("requested tier is not enabled in this build".into())
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
/// Encodes one already-transformed segment using the tier and limits in the plan.
pub fn encode_for_tier(
    data: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    threads: usize,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::ClCodec.encode_segment(data, desc, plan, level, threads),
        #[cfg(feature = "cb")]
        Tier::Balanced => crate::cb::CbCodec.encode_segment(data, desc, plan, level, threads),
        #[cfg(feature = "cc")]
        Tier::High => crate::cc::CcCodec.encode_segment(data, desc, plan, level, threads),
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            crate::cm::CmCodec.encode_segment(data, desc, plan, level, threads)
        }
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => Err(unsupported_tier()),
    }
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
/// Encodes an owned transformed segment, reusing its allocation as the model history buffer
/// on backends that need a history copy.
pub fn encode_for_tier_owned(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    threads: usize,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::ClCodec.encode_segment_owned(data, desc, plan, level, threads),
        #[cfg(feature = "cb")]
        Tier::Balanced => crate::cb::CbCodec.encode_segment_owned(data, desc, plan, level, threads),
        #[cfg(feature = "cc")]
        Tier::High => crate::cc::CcCodec.encode_segment_owned(data, desc, plan, level, threads),
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            crate::cm::CmCodec.encode_segment_owned(data, desc, plan, level, threads)
        }
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => Err(unsupported_tier()),
    }
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
/// Decodes a segment after checking its recorded model against the supplied plan.
pub fn decode_for_tier(
    payload: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    threads: usize,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => crate::cl::ClCodec.decode_segment(payload, desc, plan, level, threads),
        #[cfg(feature = "cb")]
        Tier::Balanced => crate::cb::CbCodec.decode_segment(payload, desc, plan, level, threads),
        #[cfg(feature = "cc")]
        Tier::High => crate::cc::CcCodec.decode_segment(payload, desc, plan, level, threads),
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            crate::cm::CmCodec.decode_segment(payload, desc, plan, level, threads)
        }
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => Err(unsupported_tier()),
    }
}

/// [`encode_for_tier`] for one of several segments that share the threads of `spare`. The
/// calling thread already counts as busy there. Only Balanced takes more threads than that one;
/// the bytes never depend on them.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn encode_for_tier_shared(
    data: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => bounded::encode_shared::<crate::cl::ClCodec>(data, plan, level, spare),
        #[cfg(feature = "cb")]
        Tier::Balanced => bounded::encode_shared::<crate::cb::CbCodec>(data, plan, level, spare),
        #[cfg(feature = "cc")]
        Tier::High => bounded::encode_shared::<crate::cc::CcCodec>(data, plan, level, spare),
        _ => {
            let _ = spare;
            encode_for_tier(data, desc, plan, level, 1)
        }
    }
}

/// [`decode_for_tier`] for one of several segments that share the threads of `spare`, as
/// [`encode_for_tier_shared`] does.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn decode_for_tier_shared(
    payload: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cb")]
        Tier::Balanced => bounded::decode_shared::<crate::cb::CbCodec>(payload, plan, spare),
        _ => {
            let _ = spare;
            decode_for_tier(payload, desc, plan, level, 1)
        }
    }
}

#[cfg(all(test, feature = "cl", feature = "cb", feature = "cc"))]
mod tests {
    use super::*;
    use uz_kernels::StreamKind;

    #[test]
    fn segment_profiles_and_budget_boundaries() {
        let data = b"repeated text for a compressed segment ".repeat(120);
        let desc = StreamDescriptor::generic(StreamKind::Text);
        for tier in [Tier::Turbo, Tier::Balanced, Tier::High] {
            let mut plan = MemoryPlan::compute(96 << 20, data.len(), desc.kind, tier);
            let empty = encode_for_tier(&[], &desc, &plan, 1, 4).unwrap();
            assert_eq!(
                encode_for_tier_owned(Vec::new(), &desc, &plan, 1, 4).unwrap(),
                empty
            );
            assert!(decode_for_tier(&empty, &desc, &plan, 9, 1).unwrap().is_empty());
            plan.budget.block_or_seg_bytes = data.len();
            let coded = encode_for_tier(&data, &desc, &plan, 1, 4).unwrap();
            assert_eq!(
                encode_for_tier_owned(data.clone(), &desc, &plan, 1, 4).unwrap(),
                coded
            );
            assert!(coded.len() < data.len());
            assert_eq!(decode_for_tier(&coded, &desc, &plan, 9, 1).unwrap(), data);
            let mut corrupt = coded.clone();
            corrupt[6] ^= 1;
            assert!(decode_for_tier(&corrupt, &desc, &plan, 1, 1).is_err());
            plan.budget.block_or_seg_bytes -= 1;
            assert!(encode_for_tier(&data, &desc, &plan, 1, 1).is_err());
            assert!(decode_for_tier(&coded, &desc, &plan, 1, 1).is_err());
            plan.budget.block_or_seg_bytes += 1;
            // A higher requested level must fall back to a model that still fits.
            let limited = encode_for_tier(&data, &desc, &plan, 9, 2).unwrap();
            assert!(limited.len() < data.len());
            assert_eq!(decode_for_tier(&limited, &desc, &plan, 1, 1).unwrap(), data);
            assert_eq!(encode_for_tier(&data, &desc, &plan, 9, 1).unwrap(), limited);
            // No model fits: no table room, and no room beyond the segment itself.
            plan.budget.context_table_bytes = 0;
            plan.budget.max_bytes = data.len() + 64;
            assert!(decode_for_tier(&coded, &desc, &plan, 1, 1).is_err());
            let stored = encode_for_tier(&data, &desc, &plan, 9, 4).unwrap();
            assert_eq!(decode_for_tier(&stored, &desc, &plan, 1, 1).unwrap(), data);
            plan.budget.max_bytes = data.len();
            assert!(encode_for_tier(&data, &desc, &plan, 1, 1).is_err());
            assert!(decode_for_tier(&stored, &desc, &plan, 1, 1).is_err());
        }
    }

    #[test]
    fn worker_count_respects_feature() {
        assert_eq!(crate::worker_count(0), 1);
        assert_eq!(
            crate::worker_count(4),
            if cfg!(feature = "multi-thread") { 4 } else { 1 }
        );
    }
}
