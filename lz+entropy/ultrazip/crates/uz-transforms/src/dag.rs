//! Owned transformation DAG producing a transformed byte buffer and a `StreamDescriptor`.
//!
//! `apply_owned` takes the input `Vec` by value and passes the same allocation through every
//! stage, so no stage makes a second full copy of the input. When nothing applies, the caller
//! gets the original allocation back.
//!
//! The descriptor records which transform ran (`repr_id`) and a list of generic structural
//! events (`DocReset`, `ColSwitch`, `RecordStride`) with offsets into the *transformed* bytes.
//! The model layer reacts to these events and never needs to know about tags such as `<title>`.
//!
//! `repr_id` values 0 to 11 are the legacy `repr::REPR_*` ids, 12 is `repr::REPR_PDF` and 13 is `repr::REPR_MP3`.
//! This module adds the ids below.
//!
//! Without the `encode` feature only [`undo_owned`] and the ids are compiled.

use crate::bcj::{self, BcjKind};
use crate::repr::bounded::stage_limit;
use crate::repr::{self, rambot, wiki_pack};
#[cfg(feature = "encode")]
use crate::repr::{biject_v2, reorder, wiki_meta};
#[cfg(feature = "encode")]
use crate::scanner::{self, ScanResult};
use crate::wrt::WrtProfile;
use uz_kernels::{Error, Result, StreamDescriptor};
#[cfg(feature = "encode")]
use uz_kernels::{StreamEvent, StreamKind, Tier};

/// x86 BCJ filter applied in place (`31 + BcjKind::id`).
pub const REPR_BCJ_X86: u8 = 32;
/// ARM64 BCJ filter applied in place.
pub const REPR_BCJ_ARM64: u8 = 33;
/// `WrtProfile::CmAlpha` applied (`33 + WrtProfile::id`).
pub const REPR_WRT_CM_ALPHA: u8 = 34;
/// `WrtProfile::LzRevSuffix` applied.
pub const REPR_WRT_LZ_REV_SUFFIX: u8 = 35;
/// `WrtProfile::FastBwt` applied.
pub const REPR_WRT_FAST_BWT: u8 = 36;
/// MediaWiki article reorder followed by `WrtProfile::CmAlpha` (`R8` default for CM tiers).
pub const REPR_REORDER_WRT_CM: u8 = 37;
/// MediaWiki article reorder + M3 metadata shred followed by `WrtProfile::CmAlpha`.
pub const REPR_WIKI_META_WRT_CM: u8 = 38;
/// As [`REPR_REORDER_WRT_CM`], with `repr::rambot` between the reorder and WRT.
pub const REPR_REORDER_RB_WRT_CM: u8 = 39;
/// As [`REPR_WIKI_META_WRT_CM`], with `repr::rambot` between M3 and WRT.
pub const REPR_WIKI_META_RB_WRT_CM: u8 = 40;
/// MediaWiki article reorder with separated header + `wiki_pack` + `WrtProfile::CmAlpha`.
pub const REPR_REORDER_WP_WRT_CM: u8 = 41;
/// As [`REPR_REORDER_WP_WRT_CM`], with `repr::rambot` between reorder body and `wiki_pack`.
pub const REPR_REORDER_RB_WP_WRT_CM: u8 = 42;

const BCJ_ID_BASE: u8 = 31;
const WRT_ID_BASE: u8 = 33;
/// Upper bound on document events per stream, keeping the descriptor small.
#[cfg(feature = "encode")]
const MAX_DOC_EVENTS: usize = 1 << 22;

/// Output of [`scan_and_prepare`].
#[cfg(feature = "encode")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prepared {
    /// Transformed bytes of the first `recommended_cut` input bytes.
    pub data: Vec<u8>,
    pub desc: StreamDescriptor,
    pub scan: ScanResult,
    /// Input bytes after the cut. Feed them into the next segment.
    pub carry: Vec<u8>,
}

/// Legacy codec id and default level that a tier's representation search should assume.
#[cfg(feature = "encode")]
fn codec_for(tier: Tier) -> (u8, i32) {
    match tier {
        Tier::Turbo => (repr::CODEC_LZ, 6),
        Tier::Balanced => (repr::CODEC_BWT, 5),
        Tier::High => (repr::CODEC_FCM, 6),
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => (repr::CODEC_CM, 9),
    }
}

/// Codec id and level of the representation search for a requested `level`. Turbo searches at
/// the level itself, whose fast end runs a reduced search ([`repr::fast_lz`]); the other tiers
/// search at their default level or above.
#[cfg(feature = "encode")]
fn effective_codec_level(tier: Tier, level: Option<i32>) -> (u8, i32) {
    let (codec, default_level) = codec_for(tier);
    let eff_level = match level {
        Some(lvl) if tier == Tier::Turbo => lvl.clamp(1, 9),
        Some(lvl) => default_level.max(lvl.clamp(1, 9)),
        None => default_level,
    };
    (codec, eff_level)
}

#[cfg(feature = "encode")]
fn wrt_repr_id(p: WrtProfile) -> u8 {
    WRT_ID_BASE + p.id()
}

/// Encodes `input` using owned buffers and returns `(transformed_bytes, descriptor)`.
#[cfg(feature = "encode")]
pub fn apply_owned(input: Vec<u8>, tier: Tier, kind: StreamKind) -> (Vec<u8>, StreamDescriptor) {
    apply_owned_mt(input, tier, kind, 1)
}

/// Same as [`apply_owned`], letting the legacy representation search use `threads` workers.
#[cfg(feature = "encode")]
pub fn apply_owned_mt(input: Vec<u8>, tier: Tier, kind: StreamKind, threads: usize) -> (Vec<u8>, StreamDescriptor) {
    apply_owned_cm_with_meta(input, tier, kind, threads, false)
}

/// Same as [`apply_owned_mt`], forwarding the actual compression `level` (`1..=9`) into
/// representation selection. Tiers other than Turbo search at their baseline level at least.
#[cfg(feature = "encode")]
pub fn apply_owned_mt_level(
    input: Vec<u8>,
    tier: Tier,
    kind: StreamKind,
    threads: usize,
    level: i32,
) -> (Vec<u8>, StreamDescriptor) {
    apply_owned_inner(input, tier, kind, threads, Some(level), false)
}

#[cfg(all(feature = "encode", any(test, feature = "debug-trace")))]
fn uz_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("UZ_TRACE").is_some_and(|v| v == "1"))
}

/// Same as [`apply_owned_mt`], allowing CM tiers to opt into MediaWiki M3 metadata shredding
/// before `WrtProfile::CmAlpha` (`allow_wiki_meta = false` defaults to the Hutter `R8` layout).
#[cfg(feature = "encode")]
pub fn apply_owned_cm_with_meta(
    input: Vec<u8>,
    tier: Tier,
    kind: StreamKind,
    threads: usize,
    allow_wiki_meta: bool,
) -> (Vec<u8>, StreamDescriptor) {
    apply_owned_inner(input, tier, kind, threads, None, allow_wiki_meta)
}

/// True when `(data, desc)` is a non-BCJ `biject_v2` record/image/signal transform stream
/// whose plain (`REPR_NONE`) counterpart may compress smaller.
#[cfg(feature = "encode")]
pub fn is_biject_record_or_image(data: &[u8], desc: &StreamDescriptor) -> bool {
    desc.repr_id == repr::REPR_BIJECT
        && biject_v2::stream_mode(data).is_some_and(biject_v2::Mode::is_record_or_image)
}

/// Builds the plain (`REPR_NONE`) [`StreamDescriptor`] for `plain` bytes, populating
/// structural metadata/events when `is_cm` is true (matching [`apply_owned`]).
#[cfg(feature = "encode")]
pub fn plain_descriptor(plain: &[u8], kind: StreamKind, is_cm: bool) -> StreamDescriptor {
    let mut desc = StreamDescriptor::generic(kind);
    if is_cm {
        fill_events(&mut desc, plain);
    }
    desc
}

/// True for stream transforms whose last layer is `pred_wrt` (a `PW` stream), the ones a shared
/// `pred_wrt` dictionary can replace the word list of.
pub fn is_pw_repr(id: u8) -> bool {
    repr::is_pw_repr(id) || matches!(id, REPR_WRT_LZ_REV_SUFFIX | REPR_WRT_FAST_BWT)
}

/// Output of [`apply_owned_staged`].
#[cfg(feature = "encode")]
pub enum Staged {
    /// Transformed bytes and descriptor, exactly as [`apply_owned_mt_level`] returns them.
    Done(Vec<u8>, StreamDescriptor),
    /// The transform stopped before its `pred_wrt` layer.
    Pw(PwPending),
}

/// A segment whose transform reached its `pred_wrt` layer: the layer's input, with the
/// locally coded `PW` stream already computed.
#[cfg(feature = "encode")]
pub struct PwPending {
    stage: repr::PwStage,
    desc: StreamDescriptor,
    /// The `WrtProfile` path (Balanced `FastBwt`) also sets `desc.wrt_applied`.
    marks_wrt: bool,
    /// The segment goes to `cm`, the only codec that reads structural events.
    is_cm: bool,
}

#[cfg(feature = "encode")]
impl PwPending {
    /// True when [`apply_owned_mt_level`] would select the `pred_wrt` representation.
    pub fn selects_pw(&self) -> bool {
        self.stage.selects_pw()
    }

    /// The bytes the `pred_wrt` layer codes.
    pub fn pre(&self) -> &[u8] {
        self.stage.pre()
    }

    /// The `pred_wrt` configuration of the layer.
    pub fn config(&self) -> &repr::pred_wrt::Config {
        self.stage.config()
    }

    /// Length of the locally coded stream if `pred_wrt` applied, or `None`.
    pub fn local_len(&self) -> Option<usize> {
        self.stage.local_len()
    }

    /// Exactly what [`apply_owned_mt_level`] returns for this segment.
    pub fn finish_local(self) -> (Vec<u8>, StreamDescriptor) {
        let PwPending {
            stage,
            mut desc,
            marks_wrt,
            is_cm,
        } = self;
        let pw_id = stage.pw_repr_id();
        let (id, data) = stage.finish_local();
        desc.repr_id = id;
        if marks_wrt && id == pw_id {
            desc.wrt_applied = true;
        }
        if is_cm {
            fill_events(&mut desc, &data);
        }
        (data, desc)
    }

    /// The dictionary [`repr::pred_wrt::SharedPwDict::build`] chooses under `cfg` for the
    /// inputs ([`Self::pre`]) of `segments` one after the other. It comes from the words the
    /// segments kept of their local encode, or from the joined inputs when that is not enough.
    pub fn build_shared_dict(
        segments: &[&Self],
        cfg: &repr::pred_wrt::Config,
    ) -> Option<repr::pred_wrt::SharedPwDict> {
        let stages: Vec<&repr::PwStage> = segments.iter().map(|p| &p.stage).collect();
        repr::PwStage::build_shared_dict(&stages, cfg)
    }

    /// The segment coded against `dict` (a `PS` stream under the usual `pred_wrt` id), when
    /// [`repr::PwStage::shared_candidate`] accepts it. Decode it with [`undo_owned_shared`].
    pub fn shared_candidate(
        &self,
        dict: &repr::pred_wrt::SharedPwDict,
    ) -> Option<(Vec<u8>, StreamDescriptor)> {
        let data = self.stage.shared_candidate(dict)?;
        let mut desc = self.desc.clone();
        desc.repr_id = self.stage.pw_repr_id();
        if self.marks_wrt {
            desc.wrt_applied = true;
        }
        if self.is_cm {
            fill_events(&mut desc, &data);
        }
        Some((data, desc))
    }

    /// The shared-dictionary result when `dict` is given and accepted, otherwise
    /// [`Self::finish_local`]. The flag says whether `dict` was used.
    pub fn finish(
        self,
        dict: Option<&repr::pred_wrt::SharedPwDict>,
    ) -> (Vec<u8>, StreamDescriptor, bool) {
        if let Some(d) = dict
            && let Some((data, desc)) = self.shared_candidate(d)
        {
            return (data, desc, true);
        }
        let (data, desc) = self.finish_local();
        (data, desc, false)
    }
}

/// [`apply_owned_mt_level`] stopped before its `pred_wrt` layer, if it has one.
/// `Staged::Done` carries the final result; `Staged::Pw` finishes with
/// [`PwPending::finish_local`] (the same result) or [`PwPending::finish`].
#[cfg(feature = "encode")]
pub fn apply_owned_staged(
    input: Vec<u8>,
    tier: Tier,
    kind: StreamKind,
    threads: usize,
    level: i32,
) -> Staged {
    if kind == StreamKind::HighEntropyRaw {
        return Staged::Done(input, StreamDescriptor::generic(kind));
    }
    stage_owned_inner(input, tier, kind, threads, Some(level), false, true).0
}

/// The transform up to its `pred_wrt` layer. Also returns the length right after the
/// representation search, before a CM/Balanced WRT layer (for `UZ_TRACE`; 0 for `Pw`).
/// `keep_tape`: a `pred_wrt` stage keeps its word tape for a shared-dictionary candidate.
#[cfg(feature = "encode")]
fn stage_owned_inner(
    mut input: Vec<u8>,
    tier: Tier,
    kind: StreamKind,
    threads: usize,
    level: Option<i32>,
    allow_wiki_meta: bool,
    keep_tape: bool,
) -> (Staged, usize) {
    let mut desc = StreamDescriptor::generic(kind);
    let (codec, eff_level) = effective_codec_level(tier, level);
    let fast = repr::fast_lz(codec, eff_level);
    let is_cm = codec == repr::CODEC_CM;
    let mut data = if kind == StreamKind::ExecCode {
        // Both filters pay from L1 where they win branch repeats. The fast levels score a sample.
        let best = if fast { bcj::sample(&input).best() } else { bcj::detect(&input) };
        if let Some(k) = best {
            bcj::encode_inplace(k, &mut input);
            desc.repr_id = BCJ_ID_BASE + k.id();
        }
        input
    } else {
        if is_cm {
            let (id, out) =
                repr::auto_repr_encode_owned_cm(input, eff_level, threads.max(1), allow_wiki_meta);
            desc.repr_id = id;
            out
        } else {
            match repr::auto_repr_encode_owned_staged(input, codec, eff_level, threads.max(1), keep_tape) {
                repr::ReprStage::Done(id, out) => {
                    desc.repr_id = id;
                    out
                }
                repr::ReprStage::Pw(stage) => {
                    let pending = PwPending {
                        stage,
                        desc,
                        marks_wrt: false,
                        is_cm,
                    };
                    return (Staged::Pw(pending), 0);
                }
            }
        }
    };
    let after_repr_bytes = data.len();
    // Turbo already tried the LZ word transform inside the representation search.
    let wants_wrt = matches!(kind, StreamKind::Text | StreamKind::Markup) && tier != Tier::Turbo;
    if (is_cm || tier == Tier::Balanced) && matches!(desc.repr_id, repr::REPR_REORDER | repr::REPR_WIKI_META) {
        data = apply_wiki_cm_wrt_for(data, &mut desc, tier);
    } else if desc.repr_id == repr::REPR_NONE && wants_wrt {
        let profile = WrtProfile::recommended_for(tier);
        if let Some(cfg) = profile.pred_wrt_config() {
            let stage = repr::PwStage::new(
                data,
                wrt_repr_id(profile),
                repr::PwFallback::Keep(repr::REPR_NONE),
                cfg,
                keep_tape,
            );
            let pending = PwPending {
                stage,
                desc,
                marks_wrt: true,
                is_cm,
            };
            return (Staged::Pw(pending), after_repr_bytes);
        }
        data = match profile.encode_owned(data) {
            Ok(encoded) => {
                desc.repr_id = wrt_repr_id(profile);
                desc.wrt_applied = true;
                encoded
            }
            Err(original) => original,
        };
    }
    // Only `cm` reads events. The archives of the other tiers would store them for nothing, one per
    // page title or tar entry.
    if is_cm {
        fill_events(&mut desc, &data);
    }
    (Staged::Done(data, desc), after_repr_bytes)
}

#[cfg(feature = "encode")]
fn apply_owned_inner(
    input: Vec<u8>,
    tier: Tier,
    kind: StreamKind,
    threads: usize,
    level: Option<i32>,
    allow_wiki_meta: bool,
) -> (Vec<u8>, StreamDescriptor) {
    #[cfg(any(test, feature = "debug-trace"))]
    let raw_bytes = input.len();
    if kind == StreamKind::HighEntropyRaw {
        return (input, StreamDescriptor::generic(kind));
    }
    let (staged, done_after_repr) = stage_owned_inner(input, tier, kind, threads, level, allow_wiki_meta, false);
    let (data, desc, after_repr_bytes) = match staged {
        Staged::Done(data, desc) => (data, desc, done_after_repr),
        Staged::Pw(pending) => {
            // The Balanced WRT layer runs after the search; Turbo's runs inside it.
            let after = pending.marks_wrt.then(|| pending.pre().len());
            let (data, desc) = pending.finish_local();
            let after = after.unwrap_or(data.len());
            (data, desc, after)
        }
    };
    #[cfg(not(any(test, feature = "debug-trace")))]
    let _ = after_repr_bytes;
    #[cfg(any(test, feature = "debug-trace"))]
    if uz_trace_enabled() {
        let after_wrt_bytes = data.len();
        let ro_hdr_bytes = match desc.repr_id {
            REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM if data.len() >= 4 => {
                u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap_or([0; 4])) as usize
            }
            repr::REPR_REORDER | REPR_REORDER_WRT_CM | REPR_REORDER_RB_WRT_CM => {
                reorder::header_len(&data).unwrap_or(0)
            }
            _ => 0,
        };
        let pages = desc
            .events
            .iter()
            .filter(|e| matches!(e.event, StreamEvent::DocReset { .. }))
            .count();
        eprintln!(
            "[UZ_TRACE] {{\"kind\":\"transform\",\"raw_bytes\":{raw_bytes},\"repr_id\":{},\"after_repr_bytes\":{after_repr_bytes},\"after_wrt_bytes\":{after_wrt_bytes},\"ro_hdr_bytes\":{ro_hdr_bytes},\"pages\":{pages},\"doc_events\":{}}}",
            desc.repr_id,
            desc.events.len(),
        );
    }
    (data, desc)
}

#[cfg(feature = "encode")]
fn apply_wiki_cm_wrt(data: Vec<u8>, desc: &mut StreamDescriptor) -> Vec<u8> {
    let (wrt_id, rb_wrt_id) = if desc.repr_id == repr::REPR_REORDER {
        (REPR_REORDER_WRT_CM, REPR_REORDER_RB_WRT_CM)
    } else {
        (REPR_WIKI_META_WRT_CM, REPR_WIKI_META_RB_WRT_CM)
    };
    let profile = WrtProfile::CmAlpha;
    if let Some(encoded) = rambot::encode(&data).and_then(|(rb, _)| profile.encode_owned(rb).ok()) {
        desc.repr_id = rb_wrt_id;
        desc.wrt_applied = true;
        return encoded;
    }

    match profile.encode_owned(data) {
        Ok(encoded) => {
            desc.repr_id = wrt_id;
            desc.wrt_applied = true;
            encoded
        }
        Err(original) => original,
    }
}

#[cfg(feature = "encode")]
fn apply_wiki_cm_wrt_for(data: Vec<u8>, desc: &mut StreamDescriptor, tier: Tier) -> Vec<u8> {
    if tier == Tier::Hutter1T
        && desc.repr_id == repr::REPR_REORDER
        && let Some(hdr_len) = reorder::header_len(&data)
        && let Ok(hdr_len_u32) = u32::try_from(hdr_len)
    {
        let ro_hdr = data[..hdr_len].to_vec();
        let rb_opt = rambot::encode(&data[hdr_len..]).map(|(rb, _)| rb);
        let (src_owned, used_rb) = if let Some(rb) = rb_opt {
            drop(data);
            (rb, true)
        } else {
            (data, false)
        };
        let src_body = if used_rb { &src_owned[..] } else { &src_owned[hdr_len..] };
        let mut wp = Vec::new();
        if wiki_pack::encode(src_body, &mut wp) && wiki_pack::decodes_to(&wp, src_body) {
            drop(src_owned);
            match WrtProfile::CmAlpha.encode_owned(wp) {
                Ok(mut packed) => {
                    packed.extend_from_slice(&ro_hdr);
                    packed.extend_from_slice(&hdr_len_u32.to_le_bytes());
                    desc.repr_id = if used_rb {
                        REPR_REORDER_RB_WP_WRT_CM
                    } else {
                        REPR_REORDER_WP_WRT_CM
                    };
                    desc.wrt_applied = true;
                    return packed;
                }
                Err(wp_rej) => {
                    let mut body = Vec::new();
                    assert!(wiki_pack::decode(&wp_rej, &mut body), "verified above");
                    drop(wp_rej);
                    if used_rb {
                        body = rambot::decode(&body).expect("verified above");
                    }
                    let mut restored = ro_hdr;
                    restored.extend_from_slice(&body);
                    drop(body);
                    return apply_wiki_cm_wrt(restored, desc);
                }
            }
        }
        let restored = if used_rb {
            // `rambot::encode` only returns what it could decode.
            let rb = rambot::decode(&src_owned).expect("verified above");
            drop(src_owned);
            let mut r = ro_hdr;
            r.extend_from_slice(&rb);
            r
        } else {
            src_owned
        };
        return apply_wiki_cm_wrt(restored, desc);
    }
    apply_wiki_cm_wrt(data, desc)
}

/// Decodes a transformed segment back into original bytes, with no limit on their number. For a
/// segment of an archive from elsewhere, use [`undo_owned_bounded`].
pub fn undo_owned(data: Vec<u8>, desc: &StreamDescriptor) -> Result<Vec<u8>> {
    undo_owned_bounded(data, desc, usize::MAX)
}

/// Refuses a segment stored with its own length when it is longer than `max_out`.
fn checked_len(data: Vec<u8>, max_out: usize) -> Result<Vec<u8>> {
    if data.len() > max_out {
        return Err(Error::CorruptStream("segment longer than announced".into()));
    }
    Ok(data)
}

/// The branch filter that is all the transform `desc` tells of. [`bcj::decode_inplace`] undoes it
/// where the bytes lie.
pub fn branch_filter(desc: &StreamDescriptor) -> Option<BcjKind> {
    desc.repr_id.checked_sub(BCJ_ID_BASE).and_then(BcjKind::from_id)
}

/// Decodes a transformed segment back into original bytes, at most `max_out` of them: the size
/// the container announces for the segment. A stream that asks for more is refused before its
/// output is built. The stages in between are held to [`stage_limit`].
pub fn undo_owned_bounded(mut data: Vec<u8>, desc: &StreamDescriptor, max_out: usize) -> Result<Vec<u8>> {
    let mid_max = stage_limit(max_out);
    match desc.repr_id {
        repr::REPR_NONE => checked_len(data, max_out),
        id @ (REPR_BCJ_X86 | REPR_BCJ_ARM64) => {
            let kind = branch_filter(desc)
                .ok_or_else(|| Error::CorruptStream(format!("unknown BCJ id {id}")))?;
            data = checked_len(data, max_out)?;
            bcj::decode_inplace(kind, &mut data);
            Ok(data)
        }
        id @ REPR_WRT_CM_ALPHA..=REPR_WRT_FAST_BWT => WrtProfile::from_id(id - WRT_ID_BASE)
            .ok_or_else(|| Error::CorruptStream(format!("unknown WRT id {id}")))?
            .decode_owned_bounded(data, max_out),
        REPR_REORDER_WRT_CM => {
            let reordered = WrtProfile::CmAlpha.decode_owned_bounded(data, mid_max)?;
            repr::auto_repr_decode_bounded(repr::REPR_REORDER, reordered, max_out)
        }
        REPR_WIKI_META_WRT_CM => {
            let m3 = WrtProfile::CmAlpha.decode_owned_bounded(data, mid_max)?;
            repr::auto_repr_decode_bounded(repr::REPR_WIKI_META, m3, max_out)
        }
        id @ (REPR_REORDER_RB_WRT_CM | REPR_WIKI_META_RB_WRT_CM) => {
            let rb = WrtProfile::CmAlpha.decode_owned_bounded(data, mid_max)?;
            let inner = rambot::decode_bounded(&rb, mid_max)
                .ok_or_else(|| Error::CorruptStream("malformed rambot stream".into()))?;
            drop(rb);
            let base = if id == REPR_REORDER_RB_WRT_CM { repr::REPR_REORDER } else { repr::REPR_WIKI_META };
            repr::auto_repr_decode_bounded(base, inner, max_out)
        }
        id @ (REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM) => {
            if data.len() < 4 {
                return Err(Error::CorruptStream("truncated wiki_pack reorder stream".into()));
            }
            let hdr_len = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap()) as usize;
            if hdr_len < repr::reorder::HDR || hdr_len > data.len() - 4 {
                return Err(Error::CorruptStream("invalid wiki_pack reorder header length".into()));
            }
            let body_end = data.len() - 4 - hdr_len;
            let mut ro_full = data[body_end..data.len() - 4].to_vec();
            data.truncate(body_end);
            let wp = WrtProfile::CmAlpha.decode_owned_bounded(data, mid_max)?;
            let mut body = Vec::new();
            if !wiki_pack::decode_bounded(&wp, &mut body, mid_max) {
                return Err(Error::CorruptStream("malformed wiki_pack stream".into()));
            }
            drop(wp);
            if id == REPR_REORDER_RB_WP_WRT_CM {
                let rb = rambot::decode_bounded(&body, mid_max)
                    .ok_or_else(|| Error::CorruptStream("malformed rambot stream".into()))?;
                drop(body);
                ro_full.extend_from_slice(&rb);
            } else {
                ro_full.extend_from_slice(&body);
            }
            repr::auto_repr_decode_bounded(repr::REPR_REORDER, ro_full, max_out)
        }
        repr::REPR_PDF => repr::auto_repr_decode_bounded(repr::REPR_PDF, data, max_out),
        repr::REPR_MP3 => repr::auto_repr_decode_bounded(repr::REPR_MP3, data, max_out),
        id if id <= repr::REPR_WAV => repr::auto_repr_decode_bounded(id, data, max_out),
        id => Err(Error::Unsupported(format!("unknown stream transform id {id}"))),
    }
}

/// [`undo_owned`] for a segment whose `pred_wrt` layer may be coded against a shared
/// dictionary. With `dict == None` this is [`undo_owned`]. With a dictionary, `desc.repr_id`
/// must be a `pred_wrt` representation ([`is_pw_repr`]) and `data` a stream made by
/// [`PwPending::shared_candidate`]; anything else fails with a corrupt-stream error.
pub fn undo_owned_shared(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    dict: Option<&repr::pred_wrt::SharedPwDict>,
) -> Result<Vec<u8>> {
    undo_owned_shared_bounded(data, desc, dict, usize::MAX)
}

/// Most bytes the `pred_wrt` layer of transform `id` may give for a segment of `max_out` bytes.
fn pw_limit(id: u8, max_out: usize) -> usize {
    match id {
        repr::REPR_RO_PRED_WRT | repr::REPR_WIKI_META_PW => stage_limit(max_out),
        _ => max_out,
    }
}

/// [`undo_owned_shared`] for at most `max_out` bytes, as [`undo_owned_bounded`].
pub fn undo_owned_shared_bounded(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    dict: Option<&repr::pred_wrt::SharedPwDict>,
    max_out: usize,
) -> Result<Vec<u8>> {
    let Some(dict) = dict else {
        return undo_owned_bounded(data, desc, max_out);
    };
    let id = desc.repr_id;
    if !is_pw_repr(id) {
        return Err(Error::CorruptStream(format!(
            "shared word dictionary flagged on stream transform {id}, which has no pred_wrt layer"
        )));
    }
    let mut mid = Vec::new();
    if !repr::pred_wrt::decode_with_shared_dict_bounded(&data, &mut mid, dict, pw_limit(id, max_out)) {
        return Err(Error::CorruptStream("pred_wrt shared-dictionary decode failed".into()));
    }
    drop(data);
    match id {
        repr::REPR_RO_PRED_WRT => repr::auto_repr_decode_bounded(repr::REPR_REORDER, mid, max_out),
        repr::REPR_WIKI_META_PW => repr::auto_repr_decode_bounded(repr::REPR_WIKI_META, mid, max_out),
        _ => Ok(mid),
    }
}

/// [`undo_owned_shared`] reusing `out_buf` and returning `(decoded, spare_buf)` so callers
/// can recycle both segment buffers across segments without page-faulting fresh allocations.
pub fn undo_owned_shared_into(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    dict: Option<&repr::pred_wrt::SharedPwDict>,
    out_buf: Vec<u8>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    undo_owned_shared_into_bounded(data, desc, dict, out_buf, usize::MAX)
}

/// [`undo_owned_shared_into`] for at most `max_out` bytes, as [`undo_owned_bounded`].
pub fn undo_owned_shared_into_bounded(
    data: Vec<u8>,
    desc: &StreamDescriptor,
    dict: Option<&repr::pred_wrt::SharedPwDict>,
    mut out_buf: Vec<u8>,
    max_out: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if let Some(dict) = dict {
        let id = desc.repr_id;
        if !is_pw_repr(id) {
            return Err(Error::CorruptStream(format!(
                "shared word dictionary flagged on stream transform {id}, which has no pred_wrt layer"
            )));
        }
        out_buf.clear();
        if !repr::pred_wrt::decode_with_shared_dict_bounded(&data, &mut out_buf, dict, pw_limit(id, max_out)) {
            return Err(Error::CorruptStream("pred_wrt shared-dictionary decode failed".into()));
        }
        let decoded = match id {
            repr::REPR_RO_PRED_WRT => repr::auto_repr_decode_bounded(repr::REPR_REORDER, out_buf, max_out)?,
            repr::REPR_WIKI_META_PW => repr::auto_repr_decode_bounded(repr::REPR_WIKI_META, out_buf, max_out)?,
            _ => out_buf,
        };
        return Ok((decoded, data));
    }
    match desc.repr_id {
        repr::REPR_PRED_WRT => {
            out_buf.clear();
            if !repr::pred_wrt::decode_bounded(&data, &mut out_buf, max_out) {
                return Err(Error::CorruptStream("pred_wrt decode failed".into()));
            }
            Ok((out_buf, data))
        }
        _ => Ok((undo_owned_bounded(data, desc, max_out)?, out_buf)),
    }
}

/// Streaming-friendly entry point: classifies the next window of `input`, splits it at the
/// recommended natural boundary, transforms the first part, and returns the rest as `carry`.
#[cfg(feature = "encode")]
pub fn scan_and_prepare(input: Vec<u8>, tier: Tier) -> Prepared {
    scan_and_prepare_windowed(input, tier, scanner::DEFAULT_WINDOW)
}

/// [`scan_and_prepare`] with an explicit scan window size.
#[cfg(feature = "encode")]
pub fn scan_and_prepare_windowed(mut input: Vec<u8>, tier: Tier, window: usize) -> Prepared {
    let scan = scanner::scan_segment_windowed(&input, window);
    let carry = if scan.recommended_cut < input.len() {
        input.split_off(scan.recommended_cut)
    } else {
        Vec::new()
    };
    let (data, desc) = apply_owned(input, tier, scan.kind);
    Prepared { data, desc, scan, carry }
}

// ---------------------------------------------------------------------------------------------
// Structural events
// ---------------------------------------------------------------------------------------------

/// Fills `desc.events` (and the stride and image fields) from the transformed bytes.
/// Events are sorted by offset; events at the same offset keep the order they were added in.
#[cfg(feature = "encode")]
pub(crate) fn fill_events(desc: &mut StreamDescriptor, data: &[u8]) {
    match desc.repr_id {
        repr::REPR_NONE => {
            if desc.kind == StreamKind::StructuredTable
                && let Some(stride) = scanner::detect_record_stride(data)
            {
                desc.record_stride = Some(stride);
                desc.push_event(0, StreamEvent::RecordStride { stride_bytes: stride });
            }
            push_doc_events(desc, data, 0);
        }
        repr::REPR_REORDER
        | REPR_REORDER_WRT_CM
        | REPR_WIKI_META_WRT_CM
        | REPR_REORDER_RB_WRT_CM
        | REPR_WIKI_META_RB_WRT_CM => {
            push_doc_events(desc, data, 0);
        }
        REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM => {
            push_wiki_pack_doc_events(desc, data);
        }
        repr::REPR_WIKI_META => {
            if let Some(cols) = wiki_meta::m3_columns(data) {
                for &(col, off) in &cols.columns {
                    desc.push_event(off, StreamEvent::ColSwitch { col_id: col });
                }
                push_doc_events(desc, &data[..cols.body_end], 0);
            }
        }
        repr::REPR_BIJECT => biject_events(desc, data),
        repr::REPR_TAR => tar_events(desc, data),
        _ => {}
    }
    desc.events.sort_by_key(|e| e.offset);
}

/// Causal byte suffix immediately preceding `<title>` in streams where `DocReset` events can
/// be regenerated by the predictor without storing an explicit event list.
pub fn derived_doc_trigger(repr_id: u8) -> Option<&'static [u8]> {
    match repr_id {
        repr::REPR_REORDER | REPR_REORDER_WRT_CM | REPR_REORDER_RB_WRT_CM => Some(b"  <page>\n    "),
        REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM => {
            Some(const { &[wiki_pack::TOK_PAGE_TITLE] })
        }
        _ => None,
    }
}

/// True when `desc.events` consists solely of sequential `DocReset` events matching every
/// occurrence of [`derived_doc_trigger`] in `data`.
#[cfg(feature = "encode")]
pub fn can_derive_doc_events(data: &[u8], desc: &StreamDescriptor) -> bool {
    let Some(trig) = derived_doc_trigger(desc.repr_id) else {
        return false;
    };
    if desc.events.is_empty() {
        return false;
    }
    let mut from = 0usize;
    let mut idx = 0usize;
    while let Some(p) = reorder::find_subslice(&data[from..], trig) {
        let Some(ev) = desc.events.get(idx) else {
            return false;
        };
        let off = from + p + trig.len();
        if ev.offset != off || ev.event != (StreamEvent::DocReset { doc_id: idx as u32 }) {
            return false;
        }
        idx += 1;
        from += p + 1;
    }
    idx == desc.events.len()
}

/// Document starts: TAR entry headers when the data is a TAR, otherwise each `<title>` tag.
#[cfg(feature = "encode")]
fn push_doc_events(desc: &mut StreamDescriptor, data: &[u8], base: usize) {
    let mut doc_id = 0u32;
    if let Some(offsets) = scanner::tar_header_offsets(data, usize::MAX, MAX_DOC_EVENTS) {
        for off in offsets {
            desc.push_event(base + off, StreamEvent::DocReset { doc_id });
            doc_id += 1;
        }
        return;
    }
    const TITLE: &[u8] = b"<title>";
    let mut from = 0usize;
    while let Some(p) = reorder::find_subslice(&data[from..], TITLE) {
        desc.push_event(base + from + p, StreamEvent::DocReset { doc_id });
        doc_id += 1;
        from += p + TITLE.len();
        if doc_id as usize >= MAX_DOC_EVENTS {
            break;
        }
    }
}

/// Causal document resets emitted right after every `TOK_PAGE_TITLE` byte so `can_derive_doc_events`
/// can reconstruct the exact offset vector without serializing events in the SFX descriptor.
#[cfg(feature = "encode")]
fn push_wiki_pack_doc_events(desc: &mut StreamDescriptor, data: &[u8]) {
    let mut doc_id = 0u32;
    for (pos, &b) in data.iter().enumerate() {
        if b == wiki_pack::TOK_PAGE_TITLE {
            desc.push_event(pos + 1, StreamEvent::DocReset { doc_id });
            doc_id += 1;
            if doc_id as usize >= MAX_DOC_EVENTS {
                break;
            }
        }
    }
}

#[cfg(feature = "encode")]
fn biject_events(desc: &mut StreamDescriptor, data: &[u8]) {
    if data.len() < 3 || !data.starts_with(b"BJ") {
        return;
    }
    let Some((sp, used)) = biject_v2::Spec::deserialize(&data[2..]) else { return };
    let body = 2 + used;
    if body > data.len() {
        return;
    }
    if let Some((width, bpp)) = biject_v2::image_layout(&sp) {
        if width > 0 {
            desc.image_width = Some(width);
            desc.image_bpp = Some(bpp);
        }
        return;
    }
    let k = sp.stride as usize;
    match sp.mode {
        // These keep records in place, so the stride still describes the transformed bytes.
        biject_v2::Mode::XorDelta | biject_v2::Mode::RecDelta if k > 1 => {
            desc.record_stride = Some(sp.stride as u16);
            desc.push_event(body, StreamEvent::RecordStride { stride_bytes: sp.stride as u16 });
        }
        // Band layout stores whole bands one after another; mark each band start.
        biject_v2::Mode::RecBands if (1..=128).contains(&k) => {
            let nrec = (data.len() - body) / k;
            let mut band_cols = [0usize; 4];
            for &band in &sp.col_band[..k] {
                if band >= 4 {
                    return;
                }
                band_cols[band as usize] += 1;
            }
            let mut off = body;
            for (b, &cols) in band_cols.iter().enumerate().take(sp.nbands.min(4) as usize) {
                if cols > 0 && nrec > 0 {
                    desc.push_event(off, StreamEvent::ColSwitch { col_id: b as u8 });
                }
                off += cols * nrec;
            }
        }
        _ => {}
    }
}

#[cfg(feature = "encode")]
fn le32(d: &[u8], pos: usize) -> Option<usize> {
    let b = d.get(pos..pos.checked_add(4)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
}

/// Marks the four content streams of a TAR representation and, where the stream bytes are
/// stored as-is, the start of every entry inside them.
#[cfg(feature = "encode")]
fn tar_events(desc: &mut StreamDescriptor, data: &[u8]) {
    if data.len() < 16 || !data.starts_with(b"TR") {
        return;
    }
    let Some(ne) = le32(data, 10) else { return };
    let (applied_text, applied_exec) = (data[14], data[15]);
    if ne == 0 || ne > (data.len() - 16) / 523 {
        return;
    }
    let recipes = 16usize;
    let perm = recipes + ne * 7;
    let headers = perm + ne * 4;
    let mut pos = headers + ne * 512;
    if pos > data.len() {
        return;
    }
    // Stream start offsets and lengths.
    let mut streams = [(0usize, 0usize); 4];
    for slot in &mut streams {
        let Some(len) = le32(data, pos) else { return };
        let start = pos + 4;
        let Some(end) = start.checked_add(len) else { return };
        if end > data.len() {
            return;
        }
        *slot = (start, len);
        pos = end;
    }
    let mut written = [0usize; 4];
    let stored_as_is = [applied_text == 0, applied_exec == 0, true, true];
    for (c, &(start, len)) in streams.iter().enumerate() {
        if len > 0 {
            desc.push_event(start, StreamEvent::ColSwitch { col_id: c as u8 });
        }
    }
    for i in 0..ne {
        let Some(k) = le32(data, perm + i * 4) else { return };
        if k >= ne {
            return;
        }
        let rec = recipes + k * 7;
        let cls = data[rec] as usize;
        let Some(size) = le32(data, rec + 1) else { return };
        if cls >= 4 || size == 0 || !stored_as_is[cls] {
            continue;
        }
        let (start, len) = streams[cls];
        if written[cls] + size > len {
            return;
        }
        desc.push_event(start + written[cls], StreamEvent::DocReset { doc_id: k as u32 });
        written[cls] += size;
    }
}

/// Undo-path tests that also run in decode-only builds.
#[cfg(test)]
mod undo_tests {
    use super::*;
    use uz_kernels::StreamKind;

    #[test]
    fn rambot_stream_ids_reject_corrupt_payloads() {
        let mut desc = StreamDescriptor::generic(StreamKind::Markup);
        for id in [REPR_REORDER_RB_WRT_CM, REPR_WIKI_META_RB_WRT_CM] {
            desc.repr_id = id;
            assert!(matches!(
                undo_owned(b"not a wrt stream".to_vec(), &desc),
                Err(Error::CorruptStream(_))
            ));
        }
        for id in [REPR_REORDER_WP_WRT_CM, REPR_REORDER_RB_WP_WRT_CM] {
            desc.repr_id = id;
            assert!(matches!(
                undo_owned(vec![1, 2, 3], &desc),
                Err(Error::CorruptStream(_))
            ));
            let mut bad_hdr = b"not a wrt stream".to_vec();
            bad_hdr.extend_from_slice(&4u32.to_le_bytes());
            assert!(matches!(
                undo_owned(bad_hdr, &desc),
                Err(Error::CorruptStream(_))
            ));
        }
    }

    #[test]
    fn corrupt_or_unknown_descriptors_fail_cleanly() {
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.repr_id = 200;
        assert!(matches!(undo_owned(vec![1, 2, 3], &desc), Err(Error::Unsupported(_))));
        for id in [
            repr::REPR_STRUCT_TEXT,
            repr::REPR_XML_SHRED,
            repr::REPR_TAR,
            repr::REPR_WAV,
            repr::REPR_PDF,
            repr::REPR_MP3,
            REPR_WRT_CM_ALPHA,
            REPR_WRT_FAST_BWT,
            REPR_REORDER_WRT_CM,
            REPR_WIKI_META_WRT_CM,
            REPR_REORDER_WP_WRT_CM,
            REPR_REORDER_RB_WP_WRT_CM,
        ] {
            desc.repr_id = id;
            assert!(undo_owned(vec![0xAB; 40], &desc).is_err(), "id {id}");
            assert!(undo_owned(Vec::new(), &desc).is_err(), "id {id} empty");
        }
        desc.repr_id = 10;
        assert!(undo_owned(vec![1, 2, 3], &desc).is_err());
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::bcj::test_data::{fake_arm64, fake_x86, unlinked_x86};
    use crate::repr::tar_repr;
    use crate::scanner::scan_segment;
    use crate::scanner::test_data::{binary_records, csv, random_bytes, tar_bytes, xml_pages};
    use crate::wrt::test_data::english;

    const TIERS: [Tier; 6] = [Tier::Turbo, Tier::Balanced, Tier::High, Tier::UltraCm, Tier::Extreme, Tier::Hutter1T];

    /// 20 TAR entries, alternating prose and random bytes, so no single content class
    /// dominates and the TAR representation accepts the archive.
    fn mixed_tar_entries() -> Vec<(String, Vec<u8>)> {
        (0..20)
            .map(|i| {
                if i % 2 == 0 {
                    (format!("docs/file{i}.txt"), english(2000 + i * 37))
                } else {
                    (format!("docs/blob{i}.bin"), random_bytes(2000 + i * 41, i as u32 + 1))
                }
            })
            .collect()
    }

    fn samples() -> Vec<(&'static str, Vec<u8>)> {
        let tar_entries = mixed_tar_entries();
        let refs: Vec<(&str, Vec<u8>)> = tar_entries.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        vec![
            ("random", random_bytes(20_000, 4)),
            ("english", english(60_000)),
            ("xml", xml_pages(60)),
            ("csv", csv(1500)),
            ("records", binary_records(1500)),
            ("x86", fake_x86(60_000)),
            ("arm64", fake_arm64(60_000)),
            ("tar", tar_bytes(&refs)),
            ("zeros", vec![0u8; 30_000]),
            ("tiny", b"hello".to_vec()),
            ("empty", Vec::new()),
        ]
    }

    #[test]
    fn roundtrip_every_sample_on_every_tier() {
        for (name, input) in samples() {
            let kind = scan_segment(&input).kind;
            for tier in TIERS {
                let (data, desc) = apply_owned(input.clone(), tier, kind);
                let back = undo_owned(data, &desc).unwrap_or_else(|e| panic!("{name} {tier:?}: {e}"));
                assert_eq!(back, input, "{name} {tier:?} kind {kind:?} repr {}", desc.repr_id);
            }
        }
    }

    #[test]
    fn events_are_sorted_and_inside_the_stream() {
        for (name, input) in samples() {
            let kind = scan_segment(&input).kind;
            for tier in TIERS {
                let (data, desc) = apply_owned(input.clone(), tier, kind);
                assert!(desc.events.windows(2).all(|w| w[0].offset <= w[1].offset), "{name} {tier:?}");
                assert!(desc.events.iter().all(|e| e.offset <= data.len()), "{name} {tier:?}");
            }
        }
    }

    #[test]
    fn only_the_cm_tiers_get_structural_events() {
        let mut inputs = samples();
        // Long enough for the wiki transforms.
        inputs.push(("wiki", xml_pages(3600)));
        for (name, input) in inputs {
            let kind = scan_segment(&input).kind;
            for (tier, levels) in [(Tier::Turbo, [4, 9]), (Tier::Balanced, [5, 9]), (Tier::High, [6, 9])] {
                for level in levels {
                    let (data, desc) = apply_owned_mt_level(input.clone(), tier, kind, 1, level);
                    let case = format!("{name} {tier:?} L{level} transform {}", desc.repr_id);
                    let plain = StreamDescriptor {
                        repr_id: desc.repr_id,
                        wrt_applied: desc.wrt_applied,
                        ..StreamDescriptor::generic(kind)
                    };
                    assert_eq!(desc, plain, "{case}");
                    let (staged, staged_desc) = match apply_owned_staged(input.clone(), tier, kind, 1, level) {
                        Staged::Done(data, desc) => (data, desc),
                        Staged::Pw(pending) => pending.finish_local(),
                    };
                    assert!(staged == data && staged_desc == desc, "{case}, staged");
                }
            }
        }
        // `cm` gets them for every kind of data.
        for (kind, pages) in [(StreamKind::Markup, 3600), (StreamKind::ExecCode, 60)] {
            let (_, desc) = apply_owned(xml_pages(pages), Tier::UltraCm, kind);
            assert_eq!(desc.events.len(), pages, "{kind:?}");
        }
    }

    #[test]
    fn untouched_buffers_keep_their_allocation() {
        let raw = random_bytes(20_000, 9);
        let ptr = raw.as_ptr();
        let (data, desc) = apply_owned(raw, Tier::UltraCm, StreamKind::HighEntropyRaw);
        assert_eq!(data.as_ptr(), ptr);
        assert_eq!(desc.repr_id, repr::REPR_NONE);
        assert!(desc.events.is_empty());

        let exe = fake_x86(60_000);
        let ptr = exe.as_ptr();
        let (data, desc) = apply_owned(exe, Tier::High, StreamKind::ExecCode);
        assert_eq!(data.as_ptr(), ptr, "BCJ must run in place");
        assert_eq!(desc.repr_id, REPR_BCJ_X86);

        let zeros = vec![0u8; 30_000];
        let ptr = zeros.as_ptr();
        let (data, desc) = apply_owned(zeros, Tier::Turbo, StreamKind::Generic);
        if desc.repr_id == repr::REPR_NONE {
            assert_eq!(data.as_ptr(), ptr, "nothing applied means no copy");
        }
    }

    #[test]
    fn relocatable_code_and_late_code_get_the_right_filter() {
        let object = unlinked_x86(300_000);
        assert_eq!(scan_segment(&object).kind, StreamKind::ExecCode);
        let mut late = b"\x7fELF".to_vec();
        late.resize(700_000, 0);
        late.extend(fake_x86(300_000));
        assert_eq!(scan_segment(&late).kind, StreamKind::ExecCode);
        for tier in [Tier::Turbo, Tier::Balanced, Tier::High] {
            for level in [1, 3, 6] {
                let (data, desc) = apply_owned_mt_level(object.clone(), tier, StreamKind::ExecCode, 1, level);
                assert_eq!(desc.repr_id, repr::REPR_NONE, "{tier:?} L{level}");
                assert!(data == object, "{tier:?} L{level}");
                let (data, desc) = apply_owned_mt_level(late.clone(), tier, StreamKind::ExecCode, 1, level);
                assert_eq!(desc.repr_id, REPR_BCJ_X86, "{tier:?} L{level}");
                assert!(undo_owned(data, &desc).unwrap() == late, "{tier:?} L{level}");
            }
        }
    }

    #[test]
    fn exec_streams_use_bcj_and_undo_in_place() {
        for (input, id) in [(fake_x86(60_000), REPR_BCJ_X86), (fake_arm64(60_000), REPR_BCJ_ARM64)] {
            let (data, desc) = apply_owned(input.clone(), Tier::Balanced, StreamKind::ExecCode);
            assert_eq!(desc.repr_id, id);
            assert_ne!(data, input);
            assert_eq!(undo_owned(data, &desc).unwrap(), input);
        }
    }

    #[test]
    fn text_tiers_apply_the_matching_wrt_profile() {
        let text = english(60_000);
        for (tier, id) in [(Tier::Balanced, REPR_WRT_FAST_BWT), (Tier::UltraCm, REPR_WRT_CM_ALPHA)] {
            let (data, desc) = apply_owned(text.clone(), tier, StreamKind::Text);
            assert_eq!(desc.repr_id, id, "{tier:?}");
            assert!(desc.wrt_applied);
            assert_eq!(undo_owned(data, &desc).unwrap(), text);
        }
    }

    /// MediaWiki pages with M3-parseable metadata and Rambot-style census numbers.
    fn rambot_pages(pages: usize) -> Vec<u8> {
        use std::io::Write as _;

        let mut out = b"<mediawiki>\n".to_vec();
        for i in 0..pages {
            let total = 50.0 + i as f64 * 0.7;
            let land = total - 1.3;
            let pop = 1_000 + i * 37;
            let d = pop as f64 / land;
            write!(
                out,
                "  <page>\n    <title>Town {i}</title>\n    <id>{}</id>\n    <revision>\n      <id>{}</id>\n      <timestamp>{}</timestamp>\n      <contributor>\n        <username>Editor</username>\n        <id>100</id>\n      </contributor>\n      <text xml:space=\"preserve\">",
                1000 + i,
                50_000 + i,
                1_140_000_000 + i * 60,
            )
            .unwrap();
            out.extend_from_slice(&english(200 + i % 50));
            out.extend_from_slice(
                format!(
                    " The town has a total area of {total:.1} [[square kilometer|km&amp;sup2;]] ({:.1} \
[[square mile|mi&amp;sup2;]]).  {land:.1} km&amp;sup2; ({:.1} mi&amp;sup2;) of it is land and 1.3 \
km&amp;sup2; (0.5 mi&amp;sup2;) of it is water.\n\nThere are {pop} people.  The [[population density]] \
is {d:.1}/km&amp;sup2; ({:.1}/mi&amp;sup2;).  There are {} housing units at an average density of \
{:.1}/km&amp;sup2; ({:.1}/mi&amp;sup2;).\n",
                    total / 2.589988110336,
                    land / 2.589988110336,
                    d * 2.589988110336,
                    pop / 2,
                    d / 2.0,
                    d * 2.589988110336 / 2.0,
                )
                .as_bytes(),
            );
            out.extend_from_slice(b"</text>\n    </revision>\n  </page>\n");
        }
        out.extend_from_slice(b"</mediawiki>\n");
        out
    }

    #[test]
    fn cm_tiers_apply_rambot_between_reorder_and_wrt() {
        let xml = rambot_pages(1600);
        assert!(xml.len() > 1 << 20);
        let (data, desc) = apply_owned(xml.clone(), Tier::Hutter1T, StreamKind::Markup);
        assert_eq!(desc.repr_id, REPR_REORDER_RB_WP_WRT_CM);
        assert!(desc.wrt_applied);
        assert!(desc.events.iter().any(|e| matches!(e.event, StreamEvent::DocReset { .. })));
        assert!(can_derive_doc_events(&data, &desc));
        assert_eq!(undo_owned(data, &desc).unwrap(), xml);
    }

    #[test]
    fn cm_with_wiki_meta_applies_rambot_and_rejects_bad_classes() {
        let xml = rambot_pages(1600);
        let (data, mut desc) =
            apply_owned_cm_with_meta(xml.clone(), Tier::Hutter1T, StreamKind::Markup, 1, true);
        assert_eq!(desc.repr_id, REPR_WIKI_META_RB_WRT_CM);
        assert!(desc.wrt_applied);
        assert_eq!(undo_owned(data.clone(), &desc).unwrap(), xml);

        let profile = WrtProfile::CmAlpha;
        let mut rb = profile.decode_owned(data).unwrap();
        let marker = rb.iter().position(|&b| b == rambot::MARK).unwrap();
        rb[marker + 1] = b'z';
        let corrupt = profile.encode_owned(rb).unwrap();
        for id in [REPR_WIKI_META_RB_WRT_CM, REPR_REORDER_RB_WRT_CM] {
            desc.repr_id = id;
            assert!(matches!(
                undo_owned(corrupt.clone(), &desc),
                Err(Error::CorruptStream(message)) if message == "malformed rambot stream"
            ));
        }
    }

    #[test]
    fn cm_wrt_refusal_after_rambot_retries_the_original_bytes() {
        let mut original = b"conversion measurement 100.0 km&amp;sup2; (38.6 mi&amp;sup2;)\n".repeat(64);
        // The size gate accepts the original but rejects the smaller Rambot output.
        original.resize(1 << 12, b' ');
        let profile = WrtProfile::CmAlpha;
        let (rb, _) = rambot::encode(&original).unwrap();
        assert!(profile.encode_owned(rb).is_err());
        let plain_wrt = profile.encode(&original).unwrap();

        for (base, expected) in [
            (repr::REPR_REORDER, REPR_REORDER_WRT_CM),
            (repr::REPR_WIKI_META, REPR_WIKI_META_WRT_CM),
        ] {
            let mut desc = StreamDescriptor::generic(StreamKind::Markup);
            desc.repr_id = base;
            let data = apply_wiki_cm_wrt(original.clone(), &mut desc);
            assert_eq!(desc.repr_id, expected);
            assert!(desc.wrt_applied);
            assert_eq!(data, plain_wrt);
            assert_eq!(profile.decode_owned(data).unwrap(), original);
        }
    }

    #[test]
    fn title_tags_become_doc_resets() {
        let xml = xml_pages(25);
        let mut desc = StreamDescriptor::generic(StreamKind::Markup);
        fill_events(&mut desc, &xml);
        let expected: Vec<usize> = xml.windows(7).enumerate().filter(|(_, w)| *w == b"<title>").map(|(i, _)| i).collect();
        assert_eq!(expected.len(), 25);
        let got: Vec<(usize, StreamEvent)> = desc.events.iter().map(|e| (e.offset, e.event)).collect();
        for (i, off) in expected.iter().enumerate() {
            assert_eq!(got[i], (*off, StreamEvent::DocReset { doc_id: i as u32 }));
        }
        assert_eq!(got.len(), 25);
    }

    #[test]
    fn tar_entries_become_doc_resets_when_stored_raw() {
        let entries: Vec<(&str, Vec<u8>)> = vec![("a.txt", english(700)), ("b.txt", english(1300)), ("c.txt", english(10))];
        let tar = tar_bytes(&entries);
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        fill_events(&mut desc, &tar);
        let offs: Vec<usize> = desc.events.iter().map(|e| e.offset).collect();
        assert_eq!(offs, vec![0, 512 + 1024, 512 + 1024 + 512 + 1536]);
        assert_eq!(desc.events[2].event, StreamEvent::DocReset { doc_id: 2 });
    }

    #[test]
    fn tar_representation_marks_streams_and_entries() {
        let entries = mixed_tar_entries();
        let refs: Vec<(&str, Vec<u8>)> = entries.iter().map(|(n, b)| (n.as_str(), b.clone())).collect();
        let tar = tar_bytes(&refs);
        let mut out = Vec::new();
        assert!(tar_repr::encode(&tar, &mut out, 0, 0, false, false), "tar_repr should accept this archive");
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.repr_id = repr::REPR_TAR;
        fill_events(&mut desc, &out);
        assert!(desc.events.iter().any(|e| matches!(e.event, StreamEvent::ColSwitch { .. })));
        let docs: Vec<_> = desc
            .events
            .iter()
            .filter_map(|e| match e.event {
                StreamEvent::DocReset { doc_id } => Some((e.offset, doc_id as usize)),
                _ => None,
            })
            .collect();
        assert_eq!(docs.len(), 20);
        for (off, id) in docs {
            assert_eq!(out[off..off + 8], entries[id].1[..8], "entry {id}");
        }
        assert_eq!(undo_owned(out, &desc).unwrap(), tar);
    }

    #[test]
    fn biject_record_stride_and_image_geometry() {
        let input: Vec<u8> = (0..4800u32).map(|i| (i * 7 % 251) as u8).collect();
        let sp = biject_v2::Spec { mode: biject_v2::Mode::XorDelta, stride: 12, ..Default::default() };
        let mut body = Vec::new();
        biject_v2::forward(&input, &mut body, &sp);
        let mut stream = b"BJ".to_vec();
        sp.serialize(&mut stream);
        let header_len = stream.len();
        stream.extend_from_slice(&body);
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.repr_id = repr::REPR_BIJECT;
        fill_events(&mut desc, &stream);
        assert_eq!(desc.record_stride, Some(12));
        assert_eq!(desc.events[0].offset, header_len);
        assert_eq!(desc.events[0].event, StreamEvent::RecordStride { stride_bytes: 12 });
        assert_eq!(undo_owned(stream, &desc).unwrap(), input);

        let img = biject_v2::Spec { mode: biject_v2::Mode::Pred2d16, width2d: 640, ..Default::default() };
        assert_eq!(biject_v2::image_layout(&img), Some((640, 16)));
    }

    #[test]
    fn biject_record_or_image_and_plain_descriptor_helpers() {
        let mut desc = StreamDescriptor::generic(StreamKind::Generic);
        desc.repr_id = repr::REPR_BIJECT;
        assert!(is_biject_record_or_image(b"BJ\x04payload", &desc));
        assert!(is_biject_record_or_image(b"BJ\x05payload", &desc));
        assert!(!is_biject_record_or_image(b"BJ\x00payload", &desc));
        assert!(!is_biject_record_or_image(b"BJ\x08payload", &desc));
        assert!(!is_biject_record_or_image(b"BJ\x09payload", &desc));
        desc.repr_id = repr::REPR_NONE;
        assert!(!is_biject_record_or_image(b"BJ\x04payload", &desc));
        desc.repr_id = REPR_BCJ_X86;
        assert!(!is_biject_record_or_image(b"BJ\x04payload", &desc));

        let xml = xml_pages(10);
        let non_cm = plain_descriptor(&xml, StreamKind::Markup, false);
        assert_eq!(non_cm, StreamDescriptor::generic(StreamKind::Markup));
        let cm = plain_descriptor(&xml, StreamKind::Markup, true);
        assert_eq!(cm.repr_id, repr::REPR_NONE);
        assert!(!cm.wrt_applied && !cm.derived_doc_events);
        assert_eq!(cm.image_width, None);
        assert_eq!(cm.image_bpp, None);
        assert_eq!(cm.events.len(), 10);
    }

    #[test]
    fn m3_columns_become_col_switches() {
        // A real M3 stream needs a full article set; the layout parser has its own test, so here
        // only check that plain data never yields column events.
        let mut desc = StreamDescriptor::generic(StreamKind::Markup);
        desc.repr_id = repr::REPR_WIKI_META;
        fill_events(&mut desc, &xml_pages(5));
        assert!(desc.events.is_empty());
    }

    #[test]
    fn mutated_streams_never_panic() {
        // Corrupt data must come back as an error (or wrong bytes), never a panic or overflow.
        for (_, input) in samples() {
            let kind = scan_segment(&input).kind;
            for tier in [Tier::Turbo, Tier::Balanced, Tier::High, Tier::UltraCm] {
                let (data, desc) = apply_owned(input.clone(), tier, kind);
                if data.is_empty() {
                    continue;
                }
                for step in 0..12usize {
                    let pos = (data.len() - 1) * step / 11;
                    let mut flipped = data.clone();
                    flipped[pos] ^= 0x5A;
                    let _ = undo_owned(flipped, &desc);
                    let _ = undo_owned(data[..pos].to_vec(), &desc);
                }
            }
        }
    }

    #[test]
    fn scan_and_prepare_splits_on_a_boundary_and_roundtrips() {
        let xml = xml_pages(120);
        let window = xml.len() / 3;
        let prepared = scan_and_prepare_windowed(xml.clone(), Tier::High, window);
        assert!(!prepared.carry.is_empty());
        assert!(prepared.scan.recommended_cut <= window + 1);
        let mut restored = undo_owned(prepared.data, &prepared.desc).unwrap();
        assert!(restored.ends_with(b"</page>\n"));
        restored.extend_from_slice(&prepared.carry);
        assert_eq!(restored, xml);

        let small = scan_and_prepare(english(5000), Tier::Turbo);
        assert!(small.carry.is_empty());
        assert_eq!(small.scan.kind, StreamKind::Text);
    }

    #[test]
    fn mediawiki_cm_wrt_r8_and_meta_roundtrip() {
        use std::fmt::Write as _;

        // Plain MediaWiki-like pages without M3-parseable metadata stay on R8+wiki_pack even if
        // `allow_wiki_meta` is requested.
        let plain_xml = xml_pages(3600);
        assert!(plain_xml.len() >= 1_048_576);
        let (plain_r8, plain_r8_desc) =
            apply_owned_cm_with_meta(plain_xml.clone(), Tier::Hutter1T, StreamKind::Markup, 1, false);
        assert!(matches!(
            plain_r8_desc.repr_id,
            REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM
        ));
        assert!(plain_r8_desc.wrt_applied);
        assert!(plain_r8_desc
            .events
            .iter()
            .any(|e| matches!(e.event, StreamEvent::DocReset { .. })));
        assert!(can_derive_doc_events(&plain_r8, &plain_r8_desc));
        assert_eq!(undo_owned(plain_r8, &plain_r8_desc).unwrap(), plain_xml);

        let (plain_meta_fallback, plain_fb_desc) =
            apply_owned_cm_with_meta(plain_xml.clone(), Tier::Hutter1T, StreamKind::Markup, 1, true);
        assert!(matches!(
            plain_fb_desc.repr_id,
            REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM
        ));
        assert!(plain_fb_desc.wrt_applied);
        assert!(can_derive_doc_events(&plain_meta_fallback, &plain_fb_desc));
        assert_eq!(undo_owned(plain_meta_fallback, &plain_fb_desc).unwrap(), plain_xml);

        // Full MediaWiki metadata triggers REPR_WIKI_META_WRT_CM when opted in, while the default
        // path selects wiki_pack over R8.
        let prose = String::from_utf8(english(340)).unwrap();
        let mut wiki = String::with_capacity(1_500_000);
        wiki.push_str("<mediawiki>\n");
        for i in 0..2800usize {
            let body = &prose[..(300 + (i % 40))];
            let u = i % 17;
            let _ = write!(
                wiki,
                "  <page>\n    <title>Article {i}</title>\n    <id>{}</id>\n    <revision>\n      <id>{}</id>\n      <timestamp>{}</timestamp>\n      <contributor>\n        <username>Editor{u}</username>\n        <id>{}</id>\n      </contributor>\n      <text xml:space=\"preserve\">{body}</text>\n    </revision>\n  </page>\n",
                1000 + i,
                50_000 + i,
                1_140_000_000 + i * 60,
                100 + u,
            );
        }
        wiki.push_str("</mediawiki>\n");
        let wiki_bytes = wiki.into_bytes();
        assert!(wiki_bytes.len() >= 1_048_576);

        let (r8_out, r8_desc) = apply_owned(wiki_bytes.clone(), Tier::Hutter1T, StreamKind::Markup);
        assert!(matches!(r8_desc.repr_id, REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM));
        assert!(r8_desc.wrt_applied);
        assert!(r8_desc
            .events
            .iter()
            .any(|e| matches!(e.event, StreamEvent::DocReset { .. })));
        assert!(can_derive_doc_events(&r8_out, &r8_desc));
        assert_eq!(undo_owned(r8_out, &r8_desc).unwrap(), wiki_bytes);

        let (m3_out, m3_desc) =
            apply_owned_cm_with_meta(wiki_bytes.clone(), Tier::Hutter1T, StreamKind::Markup, 1, true);
        assert_eq!(m3_desc.repr_id, REPR_WIKI_META_WRT_CM);
        assert!(m3_desc.wrt_applied);
        assert!(m3_desc
            .events
            .iter()
            .any(|e| matches!(e.event, StreamEvent::DocReset { .. })));
        assert_eq!(undo_owned(m3_out, &m3_desc).unwrap(), wiki_bytes);
    }

    #[test]
    fn wiki_pack_preserves_control_bytes_and_derives_doc_events() {
        use std::fmt::Write as _;

        let base = String::from_utf8(english(320)).unwrap();
        let mut wiki = Vec::with_capacity(1_300_000);
        wiki.extend_from_slice(b"<mediawiki>\n");
        for i in 0..2200usize {
            let body = &base[..(260 + (i % 50))];
            let mut page = String::new();
            let _ = write!(
                page,
                "  <page>\n    <title>Ctrl {i}</title>\n    <id>{}</id>\n    <revision>\n      <id>{}</id>\n      <timestamp>2006-01-01T00:00:00Z</timestamp>\n      <contributor>\n        <username>User{}</username>\n        <id>{}</id>\n      </contributor>\n      <text xml:space=\"preserve\">[[Cat{}:X|Y]] [[Category:Test]] {{Infobox|a=b}} &quot;hi&quot; {body} http://x.org </text>\n    </revision>\n  </page>\n",
                100 + i,
                1000 + i,
                i % 13,
                50 + (i % 13),
                i % 19,
            );
            wiki.extend_from_slice(page.as_bytes());
            if i % 11 == 0 {
                let tail_pos = wiki.len() - b"</text>\n    </revision>\n  </page>\n".len();
                wiki.splice(tail_pos..tail_pos, [0x00, 0x01, 0x02, 0x1B, 0x1D, 0x1F]);
            }
        }
        wiki.extend_from_slice(b"</mediawiki>\n");
        assert!(wiki.len() >= 1_048_576);

        let (out, desc) = apply_owned(wiki.clone(), Tier::Hutter1T, StreamKind::Markup);
        assert!(matches!(desc.repr_id, REPR_REORDER_WP_WRT_CM | REPR_REORDER_RB_WP_WRT_CM));
        assert!(desc.wrt_applied);
        assert!(can_derive_doc_events(&out, &desc));
        assert_eq!(undo_owned(out, &desc).unwrap(), wiki);
    }

    #[test]
    fn effective_codec_level_is_exact_on_turbo_and_clamped_to_a_minimum_elsewhere() {
        for level in 1..=9 {
            assert_eq!(effective_codec_level(Tier::Turbo, Some(level)), (repr::CODEC_LZ, level));
        }
        for (level, want) in [(Some(-5), 1), (Some(0), 1), (Some(99), 9), (None, 6)] {
            assert_eq!(effective_codec_level(Tier::Turbo, level), (repr::CODEC_LZ, want));
        }

        for level in [-5, 0, 1, 2, 3, 4, 5] {
            assert_eq!(effective_codec_level(Tier::Balanced, Some(level)), (repr::CODEC_BWT, 5));
        }
        assert_eq!(effective_codec_level(Tier::Balanced, Some(8)), (repr::CODEC_BWT, 8));
        assert_eq!(effective_codec_level(Tier::Balanced, Some(9)), (repr::CODEC_BWT, 9));

        for level in [1, 5, 6] {
            assert_eq!(effective_codec_level(Tier::High, Some(level)), (repr::CODEC_FCM, 6));
        }
        assert_eq!(effective_codec_level(Tier::High, Some(9)), (repr::CODEC_FCM, 9));

        for tier in [Tier::UltraCm, Tier::Extreme, Tier::Hutter1T] {
            for level in [1, 5, 9] {
                assert_eq!(effective_codec_level(tier, Some(level)), (repr::CODEC_CM, 9));
            }
        }
    }

    #[test]
    fn apply_owned_mt_level_preserves_low_levels_and_unlocks_high_level_mediawiki() {
        let xml = rambot_pages(1600);
        assert!(xml.len() >= 1_048_576);

        let (base_turbo, base_turbo_desc) =
            apply_owned_mt(xml.clone(), Tier::Turbo, StreamKind::Markup, 1);
        for level in [4, 5] {
            let (out, desc) =
                apply_owned_mt_level(xml.clone(), Tier::Turbo, StreamKind::Markup, 1, level);
            assert_eq!(desc.repr_id, repr::REPR_NONE, "Turbo L{level} skips slow markup transforms");
            assert_eq!(undo_owned(out, &desc).unwrap(), xml);
        }
        for level in [6, 7] {
            let (out, desc) =
                apply_owned_mt_level(xml.clone(), Tier::Turbo, StreamKind::Markup, 1, level);
            assert_eq!(desc, base_turbo_desc, "Turbo L{level} must match baseline");
            assert_eq!(out, base_turbo, "Turbo L{level} bytes must match baseline");
        }
        assert_eq!(base_turbo_desc.repr_id, repr::REPR_PRED_WRT);

        for level in [8, 9] {
            let (out_1t, desc_1t) =
                apply_owned_mt_level(xml.clone(), Tier::Turbo, StreamKind::Markup, 1, level);
            let (out_4t, desc_4t) =
                apply_owned_mt_level(xml.clone(), Tier::Turbo, StreamKind::Markup, 4, level);
            assert_eq!(desc_1t.repr_id, repr::REPR_WIKI_META_PW, "Turbo L{level}");
            assert_eq!(desc_1t, desc_4t);
            assert_eq!(out_1t, out_4t);
            assert_eq!(undo_owned(out_1t, &desc_1t).unwrap(), xml);
        }

        let (base_bal, base_bal_desc) =
            apply_owned_mt(xml.clone(), Tier::Balanced, StreamKind::Markup, 1);
        for level in [1, 3, 5] {
            let (out, desc) =
                apply_owned_mt_level(xml.clone(), Tier::Balanced, StreamKind::Markup, 1, level);
            assert_eq!(desc, base_bal_desc, "Balanced L{level} must match baseline");
            assert_eq!(out, base_bal, "Balanced L{level} bytes must match baseline");
        }
        assert_eq!(base_bal_desc.repr_id, REPR_WRT_FAST_BWT);

        let (bal9_out, bal9_desc) =
            apply_owned_mt_level(xml.clone(), Tier::Balanced, StreamKind::Markup, 1, 9);
        assert!(matches!(
            bal9_desc.repr_id,
            REPR_REORDER_WRT_CM | REPR_REORDER_RB_WRT_CM
        ));
        assert!(bal9_desc.wrt_applied);
        assert_eq!(undo_owned(bal9_out, &bal9_desc).unwrap(), xml);
    }

    /// Turbo L1 to L3 leave everything but executables and numeric data alone; L4 and L5 skip
    /// `pred_wrt` and `xml_shred` for fast optimal-block decoding, while L6+ runs the full search.
    #[test]
    fn turbo_fast_levels_keep_to_cheap_transforms() {
        for (name, data) in samples() {
            for kind in [scan_segment(&data).kind, StreamKind::ExecCode] {
                let run = |level| apply_owned_mt_level(data.clone(), Tier::Turbo, kind, 1, level);
                for level in 1..=3 {
                    let (out, desc) = run(level);
                    if kind == StreamKind::ExecCode && matches!(name, "x86" | "arm64") {
                        let id = if name == "x86" { REPR_BCJ_X86 } else { REPR_BCJ_ARM64 };
                        assert_eq!(desc.repr_id, id, "L{level}");
                        assert_ne!(out, data, "L{level}");
                    } else {
                        assert_eq!(desc, StreamDescriptor::generic(kind), "{name} {kind:?} L{level}");
                        assert!(out == data, "{name} {kind:?} L{level}");
                    }
                    assert!(undo_owned(out, &desc).unwrap() == data, "{name} {kind:?} L{level}");
                }
                let l4 = run(4);
                let l5 = run(5);
                assert!(l4 == l5, "{name} {kind:?} L4 vs L5");
                assert!(undo_owned(l4.0, &l4.1).unwrap() == data, "{name} {kind:?} L4");
                assert!(undo_owned(l5.0, &l5.1).unwrap() == data, "{name} {kind:?} L5");
                let l6 = run(6);
                assert!(l6 == apply_owned_mt(data.clone(), Tier::Turbo, kind, 1), "{name} {kind:?}");
            }
        }

        // Without a `pred_wrt` layer there is nothing to share a dictionary with.
        for level in 1..=6 {
            let staged = apply_owned_staged(english(300_000), Tier::Turbo, StreamKind::Text, 1, level);
            assert_eq!(matches!(staged, Staged::Pw(_)), level == 6, "L{level}");
        }
    }

    fn finish_staged(s: Staged) -> (Vec<u8>, StreamDescriptor) {
        match s {
            Staged::Done(d, desc) => (d, desc),
            Staged::Pw(p) => p.finish_local(),
        }
    }

    #[test]
    fn staged_transform_finishes_exactly_like_apply_owned_mt_level() {
        let mut inputs = samples();
        inputs.push(("english_big", english(300_000)));
        inputs.push(("wiki", xml_pages(3500)));
        for (name, data) in &inputs {
            let kind = scan_segment(data).kind;
            for tier in [Tier::Turbo, Tier::Balanced, Tier::High] {
                for level in [5, 9] {
                    let want = apply_owned_mt_level(data.clone(), tier, kind, 1, level);
                    let got = finish_staged(apply_owned_staged(data.clone(), tier, kind, 1, level));
                    assert_eq!(got, want, "{name} {tier:?} L{level}");
                }
            }
        }
    }

    #[test]
    fn shared_dictionary_segments_roundtrip_through_undo_owned_shared() {
        let prose = english(400_000);
        let cases: [(&str, &[u8], Tier, i32, u8); 2] = [
            ("turbo prose", &prose, Tier::Turbo, 6, repr::REPR_PRED_WRT),
            ("balanced prose", &prose, Tier::Balanced, 9, REPR_WRT_FAST_BWT),
        ];
        for (name, data, tier, level, pw_id) in cases {
            let kind = scan_segment(data).kind;
            let Staged::Pw(pending) = apply_owned_staged(data.to_vec(), tier, kind, 1, level) else {
                panic!("{name}: no pred_wrt layer");
            };
            assert!(pending.selects_pw(), "{name}");
            // A dictionary from other text of the same kind (the first half of the input).
            let half = &pending.pre()[..pending.pre().len() / 2];
            let dict = repr::pred_wrt::SharedPwDict::build(half, pending.config()).expect(name);
            let (shared, desc, used) = pending.finish(Some(&dict));
            assert!(used, "{name}: shared dictionary not taken");
            assert_eq!(desc.repr_id, pw_id, "{name}");
            assert!(is_pw_repr(desc.repr_id), "{name}");
            assert_eq!(undo_owned_shared(shared.clone(), &desc, Some(&dict)).unwrap(), data, "{name}");
            // Without the dictionary the stream is rejected, never misdecoded.
            assert!(undo_owned(shared.clone(), &desc).is_err(), "{name}");
            assert!(undo_owned_shared(shared, &desc, None).is_err(), "{name}");
        }
    }

    #[test]
    fn shared_dictionary_of_segments_is_the_one_of_their_joined_inputs() {
        // Cut inside words, with and without a dictionary to find.
        let prose = english(900_000);
        let cuts: [&[usize]; 3] = [&[300_001], &[200_003, 500_002, 700_001], &[450_000, 450_001 + 9000]];
        for (tier, level) in [(Tier::Turbo, 6), (Tier::Balanced, 1), (Tier::Balanced, 9)] {
            for cuts in cuts {
                let mut from = 0;
                let mut segments = Vec::new();
                for &to in cuts.iter().chain([&prose.len()]) {
                    let part = prose[from..to].to_vec();
                    from = to;
                    match apply_owned_staged(part, tier, StreamKind::Text, 1, level) {
                        Staged::Pw(p) => segments.push(p),
                        Staged::Done(..) => panic!("{tier:?} L{level} {cuts:?}: no pred_wrt layer"),
                    }
                }
                let all: Vec<&PwPending> = segments.iter().collect();
                let cfg = all[0].config();
                let joined: Vec<u8> = all.iter().flat_map(|p| p.pre()).copied().collect();
                let want = repr::pred_wrt::SharedPwDict::build(&joined, cfg).expect("dictionary");
                let name = format!("{tier:?} L{level} {cuts:?}");
                // The tapes are still there for the second build and for the candidates.
                for _ in 0..2 {
                    let got = PwPending::build_shared_dict(&all, cfg).expect("dictionary");
                    assert!(got.as_bytes() == want.as_bytes(), "{name}");
                }
                for p in &all {
                    let first = p.shared_candidate(&want);
                    // The first candidate consumes the tape; without it, the same bytes.
                    assert!(first == p.shared_candidate(&want), "{name}");
                }
                let got = PwPending::build_shared_dict(&all, cfg).expect("dictionary");
                assert!(got.as_bytes() == want.as_bytes(), "{name}: without tapes");
            }
        }
    }

    #[test]
    fn shared_dictionary_needs_a_matching_config_and_a_pw_layer() {
        let prose = english(400_000);
        let kind = scan_segment(&prose).kind;
        let Staged::Pw(turbo) = apply_owned_staged(prose.clone(), Tier::Turbo, kind, 1, 6) else {
            panic!("no pred_wrt layer");
        };
        let fast_cfg = WrtProfile::FastBwt.pred_wrt_config().unwrap();
        let other = repr::pred_wrt::SharedPwDict::build(&prose, &fast_cfg).unwrap();
        assert!(turbo.shared_candidate(&other).is_none(), "config mismatch must not share");
        let (local, local_desc) = finish_staged(apply_owned_staged(prose.clone(), Tier::Turbo, kind, 1, 6));
        let (data, desc, used) = turbo.finish(Some(&other));
        assert!(!used);
        assert_eq!((data, desc), (local, local_desc));

        // The flag on a transform without a pred_wrt layer is a corrupt stream.
        let mut desc = StreamDescriptor::generic(StreamKind::Text);
        for id in [repr::REPR_NONE, repr::REPR_REORDER, REPR_WRT_CM_ALPHA, REPR_BCJ_X86] {
            desc.repr_id = id;
            assert!(matches!(
                undo_owned_shared(b"PS\x05\0\0\0\0\0\0\0hello".to_vec(), &desc, Some(&other)),
                Err(Error::CorruptStream(_))
            ));
        }
        desc.repr_id = repr::REPR_PRED_WRT;
        assert!(undo_owned_shared(vec![1, 2, 3], &desc, Some(&other)).is_err());
    }
}
