// SPDX-License-Identifier: MIT
//! Cost models: fast entropy estimates for inner loops and near-exact costs
//! (real optimal codes, real header encodings) for comparing candidates.

use super::invalid;
use crate::checked;
use crate::types::Error;
use krapfli::ir::PrefixCode;
use krapfli::prefix::{MAX_CODE_LEN, encoded_code_cost, optimal_code, smooth_for_rle, symbol_cost};
use krapfli::tables::{BLOCK_LENGTH, NUM_BLOCK_LENGTH_SYMBOLS, alphabet_bits, find_code};

/// `x` as `f64` (exact below 2^53).
pub(crate) fn f64_of(x: u64) -> f64 {
    let hi = u32::try_from(x.wrapping_shr(32)).unwrap_or(u32::MAX);
    let lo = u32::try_from(x & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo))
}

/// `x` as `f64`.
pub(super) fn f64_of_usize(x: usize) -> f64 {
    f64_of(u64::try_from(x).unwrap_or(u64::MAX))
}

/// `n * log2(n)` (0 for 0).
fn nlog2n(n: u64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let f = f64_of(n);
    f * f.log2()
}

/// Shannon cost in bits of coding `hist` with its own statistics.
pub(crate) fn entropy_bits(hist: &[u32]) -> f64 {
    let mut total = 0u64;
    let mut sum = 0.0;
    for &c in hist {
        total = total.saturating_add(u64::from(c));
        sum += nlog2n(u64::from(c));
    }
    (nlog2n(total) - sum).max(0.0)
}

/// Estimated bits of a zero run of `run` code lengths.
pub(super) fn zero_run_bits(run: usize) -> f64 {
    if run < 3 {
        return 2.5 * f64_of_usize(run);
    }
    let log8 = f64_of_usize(run.saturating_sub(2)).log2() / 3.0;
    6.0 * log8.ceil().max(1.0)
}

/// Estimated bits of a prefix code definition for `hist` over an alphabet
/// of `hist.len()` symbols.
pub(super) fn header_estimate(hist: &[u32]) -> f64 {
    header_estimate_iter(hist.iter().copied(), hist.len())
}

/// [`header_estimate`] of the counts produced by `counts` (alphabet `len`).
pub(super) fn header_estimate_iter<I: Iterator<Item = u32> + Clone>(counts: I, len: usize) -> f64 {
    let width = f64::from(alphabet_bits(u32::try_from(len).unwrap_or(u32::MAX)));
    let used = counts.clone().filter(|&c| c != 0).count();
    if used <= 4 {
        return 4.0 + f64_of_usize(used.max(1)) * width + if used == 4 { 1.0 } else { 0.0 };
    }
    let mut bits = 16.0;
    let mut run = 0usize;
    for c in counts {
        if c == 0 {
            run = run.saturating_add(1);
            continue;
        }
        bits += zero_run_bits(run) + 3.0;
        run = 0;
    }
    bits
}

/// Fast estimate of a tree's total cost (definition plus data); the
/// reference for [`super::kernel::estimate`].
#[cfg(test)]
pub(super) fn tree_estimate(hist: &[u32]) -> f64 {
    let used = hist.iter().filter(|&&c| c != 0).count();
    if used == 0 {
        return 0.0;
    }
    let data = entropy_bits(hist);
    // Integer code lengths cost a little more than entropy.
    header_estimate(hist) + data * 1.003
}

/// Data bits of `hist` under `code`; `None` if a used symbol is not coded.
pub(super) fn data_bits(hist: &[u32], code: &PrefixCode) -> Option<u64> {
    let mut bits = 0u64;
    for (s, &c) in hist.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let len = symbol_cost(code, s)?;
        bits = bits.saturating_add(u64::from(c).saturating_mul(u64::from(len)));
    }
    Some(bits)
}

/// Exact bits (definition plus data) of the tree the serializer builds for `hist`.
///
/// # Errors
/// [`Error::Core`] if `hist` is too large for a prefix code.
pub(super) fn tree_exact(hist: &[u32]) -> Result<u64, Error> {
    super::memo::tree_cost(hist, tree_exact_uncached)
}

/// [`tree_exact`] without the memo.
fn tree_exact_uncached(hist: &[u32]) -> Result<u64, Error> {
    let alphabet = u32::try_from(hist.len()).map_err(|_| invalid("alphabet"))?;
    let total = |h: &[u32]| -> Result<u64, Error> {
        let code = optimal_code(h, MAX_CODE_LEN).ok_or(invalid("histogram"))?;
        let data = data_bits(hist, &code).ok_or(invalid("code"))?;
        Ok(data.saturating_add(encoded_code_cost(&code, alphabet)))
    };
    let mut best = total(hist)?;
    if let Some(smoothed) = smooth_for_rle(hist) {
        best = best.min(total(&smoothed)?);
    }
    Ok(best)
}

/// Bits of the variable-length code of section 9.2 for `value` (0..=255).
pub(super) fn var_len_bits(value: usize) -> u64 {
    if value == 0 {
        return 1;
    }
    let n = usize::BITS
        .saturating_sub(1)
        .saturating_sub(value.leading_zeros());
    4u64.saturating_add(u64::from(n))
}

pub(super) use super::map_cost::context_map_bits;

/// Near-exact bits of the block switch commands, block type codes, and the
/// `NBLTYPES` field of a split given as runs of (type, length).
pub(super) fn switch_bits(runs: &[(u8, u32)], num_types: usize) -> Result<u64, Error> {
    let header = var_len_bits(num_types.saturating_sub(1));
    if num_types < 2 {
        return Ok(header);
    }
    let n = u32::try_from(num_types).map_err(|_| invalid("types"))?;
    let mut types = checked::filled(num_types.saturating_add(2), 0u32)?;
    let mut counts = checked::filled(NUM_BLOCK_LENGTH_SYMBOLS, 0u32)?;
    let mut extra = 0u64;
    let mut ring = [1u32, 0u32];
    for (i, &(t, len)) in runs.iter().enumerate() {
        let code = find_code(&BLOCK_LENGTH, len.max(1)).ok_or(invalid("block length"))?;
        bump(&mut counts, code);
        let range = BLOCK_LENGTH.get(code).ok_or(invalid("block length"))?;
        extra = extra.saturating_add(u64::from(range.extra_bits));
        if i == 0 {
            continue;
        }
        let t = u32::from(t);
        let sym = if ring[1].saturating_add(1).checked_rem(n) == Some(t) {
            1
        } else if ring[0] == t {
            0
        } else {
            t.saturating_add(2)
        };
        ring = [ring[1], t];
        bump(&mut types, usize::try_from(sym).unwrap_or(0));
    }
    let a = tree_exact(&types)?;
    let b = tree_exact(&counts)?;
    Ok(header
        .saturating_add(a)
        .saturating_add(b)
        .saturating_add(extra))
}

fn bump(hist: &mut [u32], s: usize) {
    if let Some(x) = hist.get_mut(s) {
        *x = x.saturating_add(1);
    }
}

/// Per-symbol cost table (`-log2 p`) of `hist`; unseen symbols cost
/// `log2(total) + 2` as in the reference block splitter.
pub(super) fn bit_table(hist: &[u32], out: &mut [f64]) {
    let total = checked::sum_u64_saturating(hist.iter().map(|&c| u64::from(c)));
    let log_total = if total == 0 {
        0.0
    } else {
        super::kernel::log2(total)
    };
    for (o, &c) in out.iter_mut().zip(hist) {
        *o = if c == 0 {
            log_total + 2.0
        } else {
            log_total - super::kernel::log2(u64::from(c))
        };
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(clippy::arithmetic_side_effects, clippy::float_cmp)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        assert_eq!(f64_of(1 << 40), 1_099_511_627_776.0);
        assert!((entropy_bits(&[1, 1, 2]) - 6.0).abs() < 1e-9);
        assert_eq!(var_len_bits(0), 1);
        assert_eq!(var_len_bits(1), 4);
        assert_eq!(var_len_bits(255), 11);
        assert_eq!(context_map_bits(&[0; 64], 1).unwrap(), 1);
        let mut t = [0.0; 3];
        bit_table(&[2, 2, 0], &mut t);
        assert_eq!(t, [1.0, 1.0, 4.0]);
    }

    #[test]
    fn tree_costs() {
        let mut h = vec![0u32; 256];
        h[3] = 10;
        // One-symbol code: 4 header bits plus an 8-bit symbol, no data bits.
        assert_eq!(tree_exact(&h).unwrap(), 12);
        h[4] = 10;
        assert_eq!(tree_exact(&h).unwrap(), 4 + 16 + 20);
        assert!(tree_estimate(&h) > 20.0);
    }

    #[test]
    fn switches() {
        assert_eq!(switch_bits(&[(0, 5)], 1).unwrap(), 1);
        assert!(switch_bits(&[(0, 5), (1, 7), (0, 3)], 2).unwrap() > 4);
    }
}
