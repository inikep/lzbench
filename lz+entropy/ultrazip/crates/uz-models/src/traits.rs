//! Common codec interface implemented across Tiers 1..6.

#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
use uz_kernels::Tier;
#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
use uz_kernels::{Error, crc32::crc32};
use uz_kernels::{MemoryPlan, Result, SpareThreads, StreamDescriptor};

/// Codes and decodes one transformed segment of up to `plan.budget.block_or_seg_bytes` bytes.
///
/// # Invariants
/// - A payload stands alone: it needs no other segment and no state of the codec.
/// - Its bytes depend on `data`, `desc`, `plan` and `level`, never on the threads.
/// - A segment that does not get smaller is stored, so a payload never exceeds the segment by more
///   than its header: 10 bytes in tiers 1 to 3, 16 in the CM tiers.
/// - Memory stays within `plan.budget.max_bytes`, the segment and the payload included. Only the
///   CM decoder leaves the payload out of the count. Helper threads that need more memory take it
///   from their [`SpareThreads`].
/// - The CM tiers count the segment once: give it away with
///   [`SegmentCodec::encode_segment_owned`], or it exists twice.
///
/// # Errors
/// - `InvalidInput`: the plan has no room for the segment or for the model its payload records, or
///   `desc` is not the one a CM segment was coded with.
/// - `CorruptStream`: the payload is damaged. Decoding accepts any bytes.
/// - `Unsupported`: a CM payload of another format version.
/// - `Io`: a CM codec could not allocate its model.
pub trait SegmentCodec {
    /// Codes `data` on `threads` threads at most. When the plan has no room for the model of
    /// `level`, the best one that fits takes its place.
    fn encode_segment(
        &self,
        data: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        threads: usize,
    ) -> Result<Vec<u8>>;

    /// [`SegmentCodec::encode_segment`] for a caller that gives the segment away: the CM tiers
    /// then use its buffer as their history instead of copying it. Same bytes.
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

    /// [`SegmentCodec::encode_segment`] on the calling thread, plus those it can take from `spare`.
    /// A codec that runs on one thread keeps this.
    fn encode_segment_shared(
        &self,
        data: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        spare: &SpareThreads,
    ) -> Result<Vec<u8>> {
        let _ = spare;
        self.encode_segment(data, desc, plan, level, 1)
    }

    /// Restores a segment on `threads` threads at most. The payload records its own level, so
    /// `level` changes nothing.
    fn decode_segment(
        &self,
        payload: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        threads: usize,
    ) -> Result<Vec<u8>>;

    /// [`SegmentCodec::decode_segment`] on the calling thread, plus those it can take from `spare`.
    /// A codec that runs on one thread keeps this.
    fn decode_segment_shared(
        &self,
        payload: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        spare: &SpareThreads,
    ) -> Result<Vec<u8>> {
        let _ = spare;
        self.decode_segment(payload, desc, plan, level, 1)
    }
}

/// Gives back the room a coded payload reserved and did not use, when that is more than a
/// 64th of it. The allocator may move the payload and hold both copies meanwhile, so nothing
/// happens unless they fit in `room` bytes together.
///
/// The encoders call it with what the plan leaves beside the segment. When a payload of a large
/// segment does not fit there, its owner calls it again once the segment is freed.
pub fn trim_payload(payload: &mut Vec<u8>, room: usize) {
    let (reserved, used) = (payload.capacity(), payload.len());
    if reserved - used > reserved / 64 && reserved.saturating_add(used) <= room {
        payload.shrink_to_fit();
    }
}

/// Header of a Turbo, Balanced or High segment: tier, level (0 means stored), raw length, CRC-32.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
#[derive(Clone, Copy)]
pub(crate) struct SegHeader {
    level: i32,
    raw_len: usize,
    crc: [u8; 4],
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
impl SegHeader {
    pub(crate) const LEN: usize = 10;

    /// Splits `payload` into its header and its body. Refuses another tier, an unknown level and a
    /// raw length the plan excludes.
    fn parse<'a, B: Block>(payload: &'a [u8], plan: &MemoryPlan) -> Result<(Self, &'a [u8])> {
        let Some((header, body)) = payload.split_first_chunk::<{ SegHeader::LEN }>() else {
            return Err(Error::CorruptStream("truncated segment".into()));
        };
        let [tier, level, a, b, c, d, crc @ ..] = *header;
        let level = i32::from(level);
        if tier != B::TIER as u8 || level > B::MAX_LEVEL {
            return Err(Error::CorruptStream("unknown segment profile".into()));
        }
        let raw_len = u32::from_le_bytes([a, b, c, d]) as usize;
        bounded::validate::<B>(plan, raw_len)?;
        Ok((Self { level, raw_len, crc }, body))
    }

    /// Whether `body` is the segment itself. When it is coded, the plan has room for its model.
    fn is_stored<B: Block>(&self, body: &[u8], plan: &MemoryPlan) -> Result<bool> {
        if self.level == 0 && self.raw_len == body.len() {
            return Ok(true);
        }
        if self.level == 0 || body.len() >= self.raw_len {
            return Err(Error::CorruptStream("invalid segment size".into()));
        }
        if !B::decode_fits(plan, self.raw_len, self.level) {
            return Err(Error::InvalidInput(
                "segment model exceeds the memory plan".into(),
            ));
        }
        Ok(false)
    }

    /// Refuses a decoded segment that is not the one that was coded.
    fn check(&self, raw: &[u8]) -> Result<()> {
        self.check_crc(crc32(raw))
    }

    /// [`Self::check`], with the CRC-32 of what was decoded.
    fn check_crc(&self, crc: u32) -> Result<()> {
        if crc.to_le_bytes() != self.crc {
            return Err(Error::CorruptStream("segment checksum mismatch".into()));
        }
        Ok(())
    }
}

#[cfg(any(feature = "cl", feature = "cb", feature = "cc"))]
mod bounded {
    use super::*;

    /// A codec whose segments start with a [`SegHeader`], which records the profile used or that
    /// the segment is stored. Independent segments can run in parallel, and a codec may split one
    /// among the threads it can take from a [`SpareThreads`].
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
        /// [`Block::encode_into_mt`] for a codec that also looks at the transform `desc` names. The
        /// others keep this.
        fn encode_transformed(
            data: &[u8],
            desc: &StreamDescriptor,
            level: i32,
            plan: &MemoryPlan,
            spare: &SpareThreads,
            out: &mut Vec<u8>,
        ) {
            let _ = desc;
            Self::encode_into_mt(data, level, plan, spare, out)
        }
        /// [`Block::decode_with_plan`] on the calling thread, plus the threads it can take
        /// from `spare`.
        fn decode_mt(data: &[u8], len: usize, level: i32, plan: &MemoryPlan, spare: &SpareThreads) -> Result<Vec<u8>> {
            let _ = spare;
            Self::decode_with_plan(data, len, level, plan)
        }
    }

    const HEADER: usize = SegHeader::LEN;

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

    pub(crate) fn validate<B: Block>(plan: &MemoryPlan, len: usize) -> Result<()> {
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

    /// [`SegmentCodec::encode_segment_shared`] of a [`Block`].
    fn encode_shared<B: Block>(
        data: &[u8],
        desc: &StreamDescriptor,
        plan: &MemoryPlan,
        level: i32,
        spare: &SpareThreads,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        encode_with::<B>(data, plan, level, &mut out, |l, out| {
            B::encode_transformed(data, desc, l, plan, spare, out)
        })?;
        // The codec reserved room for its worst case; the caller may hold many payloads.
        trim_payload(&mut out, plan.budget.max_bytes.saturating_sub(data.len()));
        Ok(out)
    }

    /// Makes `out` the payload of `data`, whose body `encode` appends at the profile it is given.
    pub(crate) fn encode_with<B: Block>(
        data: &[u8],
        plan: &MemoryPlan,
        level: i32,
        out: &mut Vec<u8>,
        encode: impl FnOnce(i32, &mut Vec<u8>),
    ) -> Result<()> {
        validate::<B>(plan, data.len())?;
        let profile = (1..=level.clamp(1, B::MAX_LEVEL))
            .rev()
            .find(|&l| !data.is_empty() && B::fits(plan, data.len(), l));
        // The body follows the header in one buffer: no second copy of the payload.
        out.clear();
        out.extend_from_slice(&[B::TIER as u8, 0]);
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&crc32(data).to_le_bytes());
        if let Some(l) = profile {
            encode(l, out);
        }
        match profile {
            Some(l) if out.len() - HEADER < data.len() => out[1] = l as u8,
            _ => {
                out.truncate(HEADER);
                out.extend_from_slice(data);
            }
        }
        Ok(())
    }

    /// [`SegmentCodec::decode_segment_shared`] of a [`Block`].
    fn decode_shared<B: Block>(payload: &[u8], plan: &MemoryPlan, spare: &SpareThreads) -> Result<Vec<u8>> {
        let (header, body) = SegHeader::parse::<B>(payload, plan)?;
        let raw = if header.is_stored::<B>(body, plan)? {
            body.to_vec()
        } else {
            B::decode_mt(body, header.raw_len, header.level, plan, spare)?
        };
        header.check(&raw)?;
        Ok(raw)
    }

    impl<B: Block> SegmentCodec for B {
        fn encode_segment(
            &self,
            data: &[u8],
            desc: &StreamDescriptor,
            plan: &MemoryPlan,
            level: i32,
            threads: usize,
        ) -> Result<Vec<u8>> {
            encode_shared::<B>(data, desc, plan, level, &spare_beside_caller(threads))
        }

        fn encode_segment_shared(
            &self,
            data: &[u8],
            desc: &StreamDescriptor,
            plan: &MemoryPlan,
            level: i32,
            spare: &SpareThreads,
        ) -> Result<Vec<u8>> {
            encode_shared::<B>(data, desc, plan, level, spare)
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

        fn decode_segment_shared(
            &self,
            payload: &[u8],
            _: &StreamDescriptor,
            plan: &MemoryPlan,
            _: i32,
            spare: &SpareThreads,
        ) -> Result<Vec<u8>> {
            decode_shared::<B>(payload, plan, spare)
        }
    }
}

#[cfg(feature = "cl")]
/// Turbo segment encoder writing its payload over a caller-owned reusable buffer and keeping its
/// tables. Same bytes as [`encode_for_tier_shared`].
pub fn encode_cl_into(
    data: &[u8],
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
    out: &mut Vec<u8>,
    scratch: &mut crate::cl::ClEncodeScratch,
) -> Result<()> {
    use crate::cl::ClCodec;
    bounded::encode_with::<ClCodec>(data, plan, level, out, |l, out| {
        ClCodec::encode_into_reusing(data, l, plan, spare, out, scratch);
    })
}

#[cfg(feature = "cl")]
/// Turbo segment decoder writing straight into `out`, whose length must be that of the segment.
/// Returns the CRC-32 of `out`, which it has checked. On an error `out` holds part of the segment.
pub fn decode_cl_to_slice(
    payload: &[u8],
    plan: &MemoryPlan,
    out: &mut [u8],
    scratch: &mut crate::cl::ClDecodeScratch,
) -> Result<u32> {
    use crate::cl::ClCodec;
    let (header, body) = SegHeader::parse::<ClCodec>(payload, plan)?;
    if header.raw_len != out.len() {
        return Err(Error::CorruptStream("segment length mismatch".into()));
    }
    let crc = if header.is_stored::<ClCodec>(body, plan)? {
        out.copy_from_slice(body);
        crc32(out)
    } else {
        ClCodec::decode_with_plan_to_slice(body, plan, out, scratch)?
    };
    header.check_crc(crc)?;
    Ok(crc)
}

#[cfg(feature = "cl")]
/// Turbo segment decoder writing into a caller-owned reusable buffer and keeping stream scratch.
pub fn decode_cl_into(
    payload: &[u8],
    plan: &MemoryPlan,
    out: &mut Vec<u8>,
    scratch: &mut crate::cl::ClDecodeScratch,
) -> Result<()> {
    use crate::cl::ClCodec;
    let (header, body) = SegHeader::parse::<ClCodec>(payload, plan)?;
    let crc = if header.is_stored::<ClCodec>(body, plan)? {
        out.clear();
        if out.capacity() < body.len() {
            out.try_reserve_exact(body.len())
                .map_err(|_| Error::CorruptStream("stored segment allocation failed".into()))?;
        }
        out.extend_from_slice(body);
        crc32(out)
    } else {
        ClCodec::decode_with_plan_into(body, header.raw_len, plan, out, scratch)?
    };
    header.check_crc(crc)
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

/// Runs `$call` with the codec of `$tier`: the only list of codecs and their features.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
macro_rules! with_codec {
    ($tier:expr, |$codec:ident| $call:expr) => {
        match $tier {
            #[cfg(feature = "cl")]
            Tier::Turbo => {
                let $codec = crate::cl::ClCodec;
                $call
            }
            #[cfg(feature = "cb")]
            Tier::Balanced => {
                let $codec = crate::cb::CbCodec;
                $call
            }
            #[cfg(feature = "cc")]
            Tier::High => {
                let $codec = crate::cc::CcCodec;
                $call
            }
            #[cfg(feature = "cm")]
            Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
                let $codec = crate::cm::CmCodec;
                $call
            }
            #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
            _ => Err(unsupported_tier()),
        }
    };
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
    with_codec!(plan.tier, |codec| codec.encode_segment(data, desc, plan, level, threads))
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
    with_codec!(plan.tier, |codec| codec.encode_segment_owned(data, desc, plan, level, threads))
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
    with_codec!(plan.tier, |codec| codec.decode_segment(payload, desc, plan, level, threads))
}

/// [`encode_for_tier`] for one of several segments that share the threads of `spare`. The
/// calling thread already counts as busy there. Turbo, Balanced and High take more at the levels
/// that can split a segment, the CM tiers never do. The bytes never depend on them.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn encode_for_tier_shared(
    data: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    with_codec!(plan.tier, |codec| codec.encode_segment_shared(data, desc, plan, level, spare))
}

/// [`encode_for_tier_shared`] for a caller that gives the segment away: the CM tiers then use its
/// buffer as their history instead of copying it. Same bytes.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn encode_for_tier_shared_owned(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    match plan.tier {
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            crate::cm::CmCodec.encode_segment_owned(data, desc, plan, level, 1)
        }
        _ => encode_for_tier_shared(&data, desc, plan, level, spare),
    }
}

/// [`decode_for_tier`] for one of several segments that share the threads of `spare`, as
/// [`encode_for_tier_shared`] does. Only Balanced takes more than the calling one.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn decode_for_tier_shared(
    payload: &[u8],
    desc: &StreamDescriptor,
    plan: &MemoryPlan,
    level: i32,
    spare: &SpareThreads,
) -> Result<Vec<u8>> {
    with_codec!(plan.tier, |codec| codec.decode_segment_shared(payload, desc, plan, level, spare))
}

/// Whether the encoder for `plan.tier` can compress a `len`-byte transformed segment at `level`
/// under `plan` without falling back to uncompressed raw storage.
///
/// Returns `false` if the tier is disabled in this build or if `len` exceeds the tier's
/// validation/model bounds.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn tier_encode_fits(plan: &MemoryPlan, len: usize, level: i32) -> bool {
    if len == 0 {
        return true;
    }
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => {
            bounded::validate::<crate::cl::ClCodec>(plan, len).is_ok()
                && <crate::cl::ClCodec as Block>::fits(plan, len, level)
        }
        #[cfg(feature = "cb")]
        Tier::Balanced => {
            bounded::validate::<crate::cb::CbCodec>(plan, len).is_ok()
                && <crate::cb::CbCodec as Block>::fits(plan, len, level)
        }
        #[cfg(feature = "cc")]
        Tier::High => {
            bounded::validate::<crate::cc::CcCodec>(plan, len).is_ok()
                && <crate::cc::CcCodec as Block>::fits(plan, len, level)
        }
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            // Mirrors `CmCodec::validate` + `encode_segment_geometry` in `cm/mod.rs`.
            const SEG_HEADER: usize = 16;
            const SEG_CODER_SLACK: usize = 384;
            const SEG_LARGE: usize = 64 << 20;
            if len > plan.budget.block_or_seg_bytes
                || (len as u64) >= 0xFFFF_FFF0
                || !plan.budget.allows_allocation(SEG_HEADER, len)
            {
                return false;
            }
            let stored_size = SEG_HEADER + len;
            let out_budget = if len > SEG_LARGE {
                (len / 4).max(SEG_LARGE).min(stored_size)
            } else {
                stored_size
            };
            let reserve = len.saturating_add(out_budget).saturating_add(SEG_CODER_SLACK);
            let desc = StreamDescriptor::generic(plan.stream_kind);
            crate::cm::config::CmConfig::from_plan(plan, &desc, len, level, reserve).is_some()
        }
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => false,
    }
}

/// Whether the decoder for `plan.tier` accepts a `len`-byte transformed segment coded at `level`
/// under `plan`.
#[cfg(any(feature = "cl", feature = "cb", feature = "cc", feature = "cm"))]
pub fn tier_decode_fits(plan: &MemoryPlan, len: usize, level: i32) -> bool {
    if len == 0 {
        return true;
    }
    match plan.tier {
        #[cfg(feature = "cl")]
        Tier::Turbo => {
            bounded::validate::<crate::cl::ClCodec>(plan, len).is_ok()
                && <crate::cl::ClCodec as Block>::decode_fits(plan, len, level)
        }
        #[cfg(feature = "cb")]
        Tier::Balanced => {
            bounded::validate::<crate::cb::CbCodec>(plan, len).is_ok()
                && <crate::cb::CbCodec as Block>::decode_fits(plan, len, level)
        }
        #[cfg(feature = "cc")]
        Tier::High => {
            bounded::validate::<crate::cc::CcCodec>(plan, len).is_ok()
                && <crate::cc::CcCodec as Block>::decode_fits(plan, len, level)
        }
        #[cfg(feature = "cm")]
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            // CM decode counts `len` beside the model (less than encode's `reserve`), so any
            // geometry admitted by `tier_encode_fits` under the same plan also decodes.
            tier_encode_fits(plan, len, level)
        }
        #[cfg(not(all(feature = "cl", feature = "cb", feature = "cc", feature = "cm")))]
        _ => false,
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
    fn a_payload_is_trimmed_only_when_both_copies_fit() {
        let payload = |used: usize| {
            let mut v = Vec::with_capacity(6400);
            v.resize(used, 7u8);
            v
        };
        let mut v = payload(1000);
        trim_payload(&mut v, 7399);
        assert_eq!(v.capacity(), 6400);
        trim_payload(&mut v, 7400);
        assert_eq!((v.capacity(), v.len()), (1000, 1000));
        // A 64th of spare room is not worth a copy.
        let mut v = payload(6300);
        trim_payload(&mut v, usize::MAX);
        assert_eq!(v.capacity(), 6400);
        let mut v = payload(6299);
        trim_payload(&mut v, usize::MAX);
        assert_eq!(v.capacity(), 6299);
        trim_payload(&mut Vec::new(), 0);
    }

    #[test]
    fn worker_count_respects_feature() {
        assert_eq!(crate::worker_count(0), 1);
        assert_eq!(
            crate::worker_count(4),
            if cfg!(feature = "multi-thread") { 4 } else { 1 }
        );
    }

    #[test]
    fn tier_encode_and_decode_fits_match_codec_bounds() {
        // Balanced L9 at 256 MiB: 64 MiB fails, 14 MiB fits L9, 15 MiB fits L7 only.
        let plan_256 = MemoryPlan::compute(256 << 20, 64 << 20, StreamKind::Generic, Tier::Balanced);
        assert!(!tier_encode_fits(&plan_256, 64 << 20, 9));
        assert!(!tier_encode_fits(&plan_256, 64 << 20, 1));
        assert!(tier_encode_fits(&plan_256, 14 << 20, 9));
        assert!(tier_decode_fits(&plan_256, 14 << 20, 9));
        assert!(!tier_encode_fits(&plan_256, 15 << 20, 9));
        assert!(tier_encode_fits(&plan_256, 15 << 20, 7));

        // High L5 at 256 MiB: 120 MiB fails even L1 (`3 * 120 MiB > 240 MiB`), 40 MiB fits L5.
        let high_256 = MemoryPlan::compute(256 << 20, 120 << 20, StreamKind::Generic, Tier::High);
        assert!(!tier_encode_fits(&high_256, 120 << 20, 5));
        assert!(!tier_encode_fits(&high_256, 120 << 20, 1));
        assert!(tier_encode_fits(&high_256, 40 << 20, 5));
        assert!(tier_decode_fits(&high_256, 40 << 20, 5));

        // Turbo L1 at 8 MiB: 3.75 MiB fails L1, 2 MiB fits L1.
        let turbo_8 = MemoryPlan::compute(8 << 20, 4 << 20, StreamKind::Generic, Tier::Turbo);
        assert!(!tier_encode_fits(&turbo_8, (3 << 20) + (768 << 10), 1));
        assert!(tier_encode_fits(&turbo_8, 2 << 20, 1));
        assert!(tier_decode_fits(&turbo_8, 2 << 20, 1));
    }
}
