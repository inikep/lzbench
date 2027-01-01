//! Splits a hard memory ceiling into the shares of one segment's model.
//!
//! The context-mixing tiers (4 to 6) size every table from [`MemoryPlan`]. Turbo, Balanced and High
//! only read `max_bytes`, `block_or_seg_bytes`, `context_table_bytes` and `io_scratch_bytes`: what
//! one of their workers reserves comes from `cl::turbo_worker_budget`, `cb::encode_reservation` and
//! `cc::encode_reservation`.
//!
//! # Invariants
//!
//! - The plan depends on its four inputs and on nothing else: not on the machine, not on threads.
//! - The segment and all shares together never exceed `max_bytes`.
//! - The encoder picks its model from the plan, so changing a share changes the archives written.
//!   The context-mixing tiers record that model, and a reader refuses one that does not fit its own
//!   plan: lowering a share would refuse older archives. The test module `plan_table` pins every
//!   value.

use crate::StreamKind;
#[cfg(test)]
use crate::{Error, Result};

/// Compression speed/ratio tier in UZv2. The number is the one written in archives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Tier {
    /// Tier 1: Fast LZ + Huffman/FSE & rANS (`cl`).
    Turbo = 1,
    /// Tier 2: Block-sorting BWT-QLFC / BWT-CM (`cb`).
    Balanced = 2,
    /// Tier 3: Fast Context Mixing (`cc`).
    High = 3,
    /// Tier 4: Modular CoreCM + domain plugins + TokenNet (no per-byte LSTM).
    UltraCm = 4,
    /// Tier 5: Full Predictor v2 (Multi-Rate Parallel NN + Deferred BPTT) on K segments.
    Extreme = 5,
    /// Tier 6: Single-thread Hutter Prize target (up to 9.6-9.8 GiB under 10 GB cap).
    Hutter1T = 6,
}

impl Tier {
    /// The tier a byte of an archive stands for, `None` when it stands for none.
    pub const fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::Turbo,
            2 => Self::Balanced,
            3 => Self::High,
            4 => Self::UltraCm,
            5 => Self::Extreme,
            6 => Self::Hutter1T,
            _ => return None,
        })
    }
}

/// Breakdown of all major memory allocations bounded under `max_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// The ceiling the plan was made for.
    pub max_bytes: usize,
    /// The longest segment accepted: the length asked for, within 256 MiB (2 GiB for Hutter1T) and
    /// within half of what `io_scratch_bytes` leaves.
    pub block_or_seg_bytes: usize,
    /// Hashed context buckets, those of the current document, and the direct order-2 tables.
    pub context_table_bytes: usize,
    /// Table of runs, in lines of 64 bytes.
    pub run_table_bytes: usize,
    /// Hash lines of the byte PPM.
    pub ppm_bytes: usize,
    /// The three match hash tables, see [`MemoryPlan::cm_match_table_bytes`].
    pub match_table_bytes: usize,
    /// Weights of the mixers.
    pub mixer_bytes: usize,
    /// Tables of all the APM stages.
    pub apm_bytes: usize,
    /// The byte LSTM without its hashed feature tables.
    pub nn_dense_bytes: usize,
    /// Hashed feature tables of the byte LSTM: values and second moments.
    pub nn_sparse_bytes: usize,
    /// All of TokenNet, whatever the WRT dictionary.
    pub token_net_bytes: usize,
    /// Kept out of the model, for what a worker holds beside its codec.
    pub io_scratch_bytes: usize,
}

impl MemoryBudget {
    /// Total planned payload bytes, including the segment buffer.
    /// Saturates for manually constructed budgets whose total exceeds `usize::MAX`.
    #[cfg(test)]
    pub const fn total_planned_bytes(&self) -> usize {
        self.block_or_seg_bytes
            .saturating_add(self.context_table_bytes)
            .saturating_add(self.run_table_bytes)
            .saturating_add(self.ppm_bytes)
            .saturating_add(self.match_table_bytes)
            .saturating_add(self.mixer_bytes)
            .saturating_add(self.apm_bytes)
            .saturating_add(self.nn_dense_bytes)
            .saturating_add(self.nn_sparse_bytes)
            .saturating_add(self.token_net_bytes)
            .saturating_add(self.io_scratch_bytes)
    }

    /// Checks a request against the ceiling using the caller's live allocation total.
    pub const fn allows_allocation(&self, allocated_bytes: usize, requested_bytes: usize) -> bool {
        allocated_bytes <= self.max_bytes && requested_bytes <= self.max_bytes - allocated_bytes
    }

    /// # Errors
    ///
    /// Returns an error when the live total plus the requested bytes exceeds the ceiling.
    #[cfg(test)]
    pub fn validate_allocation(
        &self,
        allocated_bytes: usize,
        requested_bytes: usize,
    ) -> Result<()> {
        if self.allows_allocation(allocated_bytes, requested_bytes) {
            Ok(())
        } else {
            Err(Error::InvalidInput(format!(
                "allocating {requested_bytes} bytes with {allocated_bytes} bytes in use exceeds the {}-byte ceiling",
                self.max_bytes
            )))
        }
    }
}

/// Complete allocation and hyperparameter plan derived from a hard memory ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    /// The tier the plan was made for.
    pub tier: Tier,
    /// Passed on to the codec: no size depends on it.
    pub stream_kind: StreamKind,
    /// How the ceiling is shared.
    pub budget: MemoryBudget,
    /// Row-wise Adam second moments (`vf` per row) enabled to save 50% sparse NN RAM.
    pub compact_nn_moments: bool,
    /// Match hash bit width, scaled to segment size and budget. A zero-byte table is disabled.
    pub match_hash_bits: u8,
    /// Byte-LSTM grave cache capacity.
    pub byte_grave_cap: usize,
    /// TokenNet grave cache capacity.
    pub token_grave_cap: usize,
    /// WNG word n-gram table bits (`14..=20`).
    pub wng_bits: u8,
}

impl MemoryPlan {
    /// Computes a deterministic allocation plan guaranteed to respect `max_bytes`.
    pub fn compute(max_bytes: usize, seg_len: usize, stream_kind: StreamKind, tier: Tier) -> Self {
        let io_scratch_bytes = (max_bytes / 16)
            .clamp(256 << 10, 64 << 20)
            .min(max_bytes / 4);
        let after_io = max_bytes - io_scratch_bytes;
        // Leave capacity for model tables even when the requested segment exceeds the budget.
        let seg_cap = if tier == Tier::Hutter1T {
            2usize << 30
        } else {
            256 << 20
        };
        let seg_bytes = seg_len.min(seg_cap).min(after_io / 2);
        let model_cap = after_io - seg_bytes;

        let compact_nn_moments = model_cap < (1536 << 20);
        let (byte_grave_cap, token_grave_cap, wng_bits) = grave_caps(tier, model_cap);
        let match_cap = model_cap / 5;
        let (match_hash_bits, match_table_bytes) = match tier {
            Tier::Turbo | Tier::Balanced | Tier::High => (18, 0),
            _ => Self::scale_cm_match_bits(seg_bytes, match_cap).unwrap_or((0, 0)),
        };
        let nn_sparse_bytes = sparse_nn_bytes(tier, model_cap, compact_nn_moments);
        let nn_dense_bytes = dense_nn_bytes(tier, model_cap);
        let token_net_bytes = token_net_bytes(tier, model_cap);
        // The context models share what the tables above leave.
        let fixed_sub = match_table_bytes + nn_sparse_bytes + nn_dense_bytes + token_net_bytes;
        let cm = cm_shares(tier, model_cap - fixed_sub);

        Self {
            tier,
            stream_kind,
            budget: MemoryBudget {
                max_bytes,
                block_or_seg_bytes: seg_bytes,
                context_table_bytes: cm.context,
                run_table_bytes: cm.run,
                ppm_bytes: cm.ppm,
                match_table_bytes,
                mixer_bytes: cm.mixer,
                apm_bytes: cm.apm,
                nn_dense_bytes,
                nn_sparse_bytes,
                token_net_bytes,
                io_scratch_bytes,
            },
            compact_nn_moments,
            match_hash_bits,
            byte_grave_cap,
            token_grave_cap,
            wng_bits,
        }
    }

    /// Total bytes of the three CM match hash tables (two at `bits`, one capped at 24).
    pub const fn cm_match_table_bytes(bits: u8) -> usize {
        let capped = if bits < 24 { bits } else { 24 };
        (8usize << bits) + (4usize << capped)
    }

    fn scale_cm_match_bits(seg_bytes: usize, budget_cap: usize) -> Option<(u8, usize)> {
        if budget_cap < Self::cm_match_table_bytes(10) {
            return None;
        }
        let mut max_bits = 10u8;
        let mut b = 11u8;
        while b <= 28 && Self::cm_match_table_bytes(b) <= budget_cap {
            max_bits = b;
            b += 1;
        }
        let mut bits = 16.min(max_bits);
        while bits < max_bits && (2usize << bits) < seg_bytes {
            bits += 1;
        }
        Some((bits, Self::cm_match_table_bytes(bits)))
    }
}

/// True for a model of 4 GiB or more, which gets the largest neural caches.
const fn is_large(model_cap: usize) -> bool {
    model_cap as u64 >= 4 << 30
}

/// Grave cache capacity of the byte LSTM and of TokenNet, and bits of the word n-gram table.
fn grave_caps(tier: Tier, model_cap: usize) -> (usize, usize, u8) {
    let from_1_gib = model_cap >= 1 << 30;
    match tier {
        Tier::Turbo | Tier::Balanced | Tier::High => (0, 0, 14),
        Tier::UltraCm => (0, if from_1_gib { 4096 } else { 2048 }, 18),
        Tier::Extreme | Tier::Hutter1T if is_large(model_cap) => (2048, 8192, 20),
        Tier::Extreme | Tier::Hutter1T => (if from_1_gib { 512 } else { 256 }, 2048, 18),
    }
}

/// Hashed feature tables of the byte LSTM, smaller with `compact` second moments.
fn sparse_nn_bytes(tier: Tier, model_cap: usize, compact: bool) -> usize {
    match tier {
        Tier::Extreme | Tier::Hutter1T => {
            let target = if compact { 240 << 20 } else { 432 << 20 };
            target.min(model_cap / 3)
        }
        _ => 0,
    }
}

/// The rest of the byte LSTM.
fn dense_nn_bytes(tier: Tier, model_cap: usize) -> usize {
    match tier {
        Tier::Extreme | Tier::Hutter1T => (12 << 20).min(model_cap / 20),
        _ => 0,
    }
}

/// TokenNet, which only the context-mixing tiers have.
fn token_net_bytes(tier: Tier, model_cap: usize) -> usize {
    let target = match tier {
        Tier::Turbo | Tier::Balanced | Tier::High => return 0,
        Tier::Hutter1T if is_large(model_cap) => 256 << 20,
        _ if model_cap >= 2 << 30 => 160 << 20,
        _ => 64 << 20,
    };
    target.min(model_cap / 6)
}

/// Shares of the memory left for the context models, in bytes.
#[derive(Default)]
struct CmShares {
    context: usize,
    run: usize,
    ppm: usize,
    mixer: usize,
    apm: usize,
}

/// Divides `pool` between the context models of `tier`.
fn cm_shares(tier: Tier, pool: usize) -> CmShares {
    let split = CmShares {
        context: percent(pool, 48),
        run: percent(pool, 16),
        ppm: percent(pool, 6),
        mixer: percent(pool, 14),
        apm: percent(pool, 16),
    };
    match tier {
        Tier::Turbo => CmShares { context: pool / 2, ..CmShares::default() },
        Tier::Balanced => CmShares { context: percent(pool, 75), ..CmShares::default() },
        Tier::High => split,
        Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
            // What the caps of the mixers and of the APM stages free goes to the hash tables.
            let mixer = split.mixer.min(144 << 20);
            let apm = split.apm.min(208 << 20);
            let extra = (split.mixer - mixer) + (split.apm - apm);
            CmShares {
                context: split.context + percent(extra, 70),
                run: split.run + percent(extra, 20),
                ppm: split.ppm + percent(extra, 10),
                mixer,
                apm,
            }
        }
    }
}

/// `share` percent of `pool`. Divides before multiplying, so it is exact even at `usize::MAX`.
const fn percent(pool: usize, share: usize) -> usize {
    (pool / 100) * share + (pool % 100) * share / 100
}

#[cfg(all(test, target_pointer_width = "64"))]
mod plan_table;

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) const TIERS: [Tier; 6] = [
        Tier::Turbo,
        Tier::Balanced,
        Tier::High,
        Tier::UltraCm,
        Tier::Extreme,
        Tier::Hutter1T,
    ];

    #[test]
    fn every_byte_is_a_tier_or_refused() {
        assert_eq!(TIERS.map(|tier| tier as u8), [1, 2, 3, 4, 5, 6]);
        for v in 0..=u8::MAX {
            let tier = usize::from(v).checked_sub(1).and_then(|i| TIERS.get(i));
            assert_eq!(Tier::from_u8(v), tier.copied(), "{v}");
        }
    }

    #[test]
    fn allocation_validation_accounts_for_live_bytes_without_overflow() {
        let budget =
            MemoryPlan::compute(64 << 20, 32 << 20, StreamKind::Generic, Tier::High).budget;
        let limit = budget.max_bytes;
        assert!(budget.validate_allocation(limit - 16, 16).is_ok());
        assert!(budget.validate_allocation(limit - 16, 17).is_err());
        assert!(!budget.allows_allocation(usize::MAX, 0));
        assert!(!budget.allows_allocation(1, usize::MAX));
    }

    #[test]
    fn plans_respect_all_memory_ceilings() {
        const MIB: usize = 1 << 20;
        let hutter_budget = usize::try_from((96u64 << 30) / 10).unwrap_or(usize::MAX);
        for max_bytes in [
            0,
            1,
            MIB,
            64 * MIB,
            256 * MIB,
            1024 * MIB,
            hutter_budget,
            usize::MAX,
        ] {
            for seg_len in [0, 1, 64 * MIB, 256 * MIB, 1_000_000_000, usize::MAX] {
                for tier in TIERS {
                    let plan = MemoryPlan::compute(max_bytes, seg_len, StreamKind::Text, tier);
                    let budget = plan.budget;
                    let exact_total = [
                        budget.block_or_seg_bytes,
                        budget.context_table_bytes,
                        budget.run_table_bytes,
                        budget.ppm_bytes,
                        budget.match_table_bytes,
                        budget.mixer_bytes,
                        budget.apm_bytes,
                        budget.nn_dense_bytes,
                        budget.nn_sparse_bytes,
                        budget.token_net_bytes,
                        budget.io_scratch_bytes,
                    ]
                    .into_iter()
                    .map(|bytes| bytes as u128)
                    .sum::<u128>();
                    assert_eq!(budget.total_planned_bytes() as u128, exact_total);
                    assert!(budget.block_or_seg_bytes <= seg_len);
                    if budget.match_table_bytes != 0 {
                        assert_eq!(
                            budget.match_table_bytes,
                            MemoryPlan::cm_match_table_bytes(plan.match_hash_bits)
                        );
                    }
                    assert_eq!(budget.max_bytes, max_bytes);
                    assert!(
                        budget.total_planned_bytes() <= max_bytes,
                        "{tier:?} {budget:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn hutter1t_caps_redirect_mixer_and_apm_slack_at_9gb() {
        let plan = MemoryPlan::compute(9200 << 20, 570 << 20, StreamKind::Markup, Tier::Hutter1T);
        let b = plan.budget;
        assert!(b.mixer_bytes <= 144 << 20);
        assert!(b.apm_bytes <= 208 << 20);
        assert_eq!(plan.match_hash_bits, 27);
        assert_eq!(b.token_net_bytes, 256 << 20);
        assert!(b.context_table_bytes > (3500 << 20));
        assert!(b.total_planned_bytes() <= b.max_bytes);
    }
}
