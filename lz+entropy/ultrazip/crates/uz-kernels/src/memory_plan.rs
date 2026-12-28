//! Strict memory budget planner governing 100% of allocations across Tiers 1..6.

use crate::{Error, Result, StreamKind};

/// Compression speed/ratio tier in UZv2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Tier {
    /// Tier 1: Fast LZ-rANS (`cl`).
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

/// Breakdown of all major memory allocations bounded under `max_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    pub max_bytes: usize,
    pub block_or_seg_bytes: usize,
    pub context_table_bytes: usize,
    pub run_table_bytes: usize,
    pub ppm_bytes: usize,
    pub match_table_bytes: usize,
    pub mixer_bytes: usize,
    pub apm_bytes: usize,
    pub nn_dense_bytes: usize,
    pub nn_sparse_bytes: usize,
    pub token_net_bytes: usize,
    pub io_scratch_bytes: usize,
}

impl MemoryBudget {
    /// Total planned payload bytes, including the segment buffer.
    /// Saturates for manually constructed budgets whose total exceeds `usize::MAX`.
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
    pub tier: Tier,
    pub stream_kind: StreamKind,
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
        let large_model = model_cap as u64 >= (4u64 << 30);

        let compact_nn_moments = model_cap < (1536 << 20);
        let (byte_grave_cap, token_grave_cap, wng_bits) = match tier {
            Tier::Turbo | Tier::Balanced | Tier::High => (0, 0, 14),
            Tier::UltraCm => (0, if model_cap >= (1 << 30) { 4096 } else { 2048 }, 18),
            Tier::Extreme | Tier::Hutter1T => {
                let bg = if large_model {
                    2048
                } else if model_cap >= (1 << 30) {
                    512
                } else {
                    256
                };
                let tg = if large_model { 8192 } else { 2048 };
                let wb = if large_model { 20 } else { 18 };
                (bg, tg, wb)
            }
        };

        let match_cap = model_cap / 5;
        let (match_hash_bits, match_table_bytes) = match tier {
            Tier::Turbo | Tier::Balanced | Tier::High => (18, 0),
            _ => Self::scale_cm_match_bits(seg_bytes, match_cap).unwrap_or((0, 0)),
        };
        let nn_sparse_bytes = match tier {
            Tier::Extreme | Tier::Hutter1T => {
                let target = if compact_nn_moments {
                    240 << 20
                } else {
                    432 << 20
                };
                target.min(model_cap / 3)
            }
            _ => 0,
        };
        let nn_dense_bytes = match tier {
            Tier::Extreme | Tier::Hutter1T => (12 << 20).min(model_cap / 20),
            _ => 0,
        };
        let token_net_bytes = match tier {
            Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
                let target = if tier == Tier::Hutter1T && large_model {
                    256 << 20
                } else if model_cap >= (2usize << 30) {
                    160 << 20
                } else {
                    64 << 20
                };
                target.min(model_cap / 6)
            }
            _ => 0,
        };

        let fixed_sub = match_table_bytes + nn_sparse_bytes + nn_dense_bytes + token_net_bytes;
        let cm_pool = model_cap - fixed_sub;

        // Divide before multiplying so every share is exact even at `usize::MAX`.
        let share_of = |pool: usize, share: usize| (pool / 100) * share + (pool % 100) * share / 100;
        let (context_table_bytes, run_table_bytes, ppm_bytes, mixer_bytes, apm_bytes) = match tier {
            Tier::Turbo => (cm_pool / 2, 0, 0, 0, 0),
            Tier::Balanced => (share_of(cm_pool, 75), 0, 0, 0, 0),
            Tier::High => (
                share_of(cm_pool, 48),
                share_of(cm_pool, 16),
                share_of(cm_pool, 6),
                share_of(cm_pool, 14),
                share_of(cm_pool, 16),
            ),
            Tier::UltraCm | Tier::Extreme | Tier::Hutter1T => {
                let raw_mix = share_of(cm_pool, 14);
                let raw_apm = share_of(cm_pool, 16);
                let mix = raw_mix.min(144 << 20);
                let apm = raw_apm.min(208 << 20);
                let extra = (raw_mix - mix) + (raw_apm - apm);
                (
                    share_of(cm_pool, 48) + share_of(extra, 70),
                    share_of(cm_pool, 16) + share_of(extra, 20),
                    share_of(cm_pool, 6) + share_of(extra, 10),
                    mix,
                    apm,
                )
            }
        };

        Self {
            tier,
            stream_kind,
            budget: MemoryBudget {
                max_bytes,
                block_or_seg_bytes: seg_bytes,
                context_table_bytes,
                run_table_bytes,
                ppm_bytes,
                match_table_bytes,
                mixer_bytes,
                apm_bytes,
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

#[cfg(test)]
mod tests {
    use super::*;

    const TIERS: [Tier; 6] = [
        Tier::Turbo,
        Tier::Balanced,
        Tier::High,
        Tier::UltraCm,
        Tier::Extreme,
        Tier::Hutter1T,
    ];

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
