// SPDX-License-Identifier: MIT
//! Exact cost of a context map encoding (RFC 7932 section 7.3): the
//! cheapest of every run-length limit, with and without the inverse
//! move-to-front transform.
//!
//! The values are summarized once (counts of every nonzero value and of
//! every zero run length), so each variant costs time proportional to the
//! alphabet rather than the map. A variant whose Shannon lower bound cannot
//! beat the best variant so far skips building its prefix code; this never
//! changes the result.

use super::cost::{data_bits, f64_of, var_len_bits};
use super::kernel::xlog32;
use crate::checked;
use crate::types::Error;
use krapfli::prefix::{MAX_CODE_LEN, encoded_code_cost, optimal_code};

/// Forward move-to-front transform.
fn move_to_front(values: &[u8]) -> Vec<u8> {
    let mut mtf: [u8; 256] = core::array::from_fn(|i| u8::try_from(i).unwrap_or(0));
    let mut out = checked::with_capacity(values.len());
    for &v in values {
        let index = mtf.iter().position(|&x| x == v).unwrap_or(0);
        out.push(u8::try_from(index).unwrap_or(0));
        if let Some(prefix) = mtf.get_mut(..=index) {
            checked::rotate_right_one(prefix);
        }
    }
    out
}

/// Adds the symbols of `times` zero runs of `run` with `rle_max` to `hist`;
/// returns their extra bits.
fn zero_run_symbols(hist: &mut [u32], run: u32, rle_max: u32, times: u32) -> u64 {
    let bump = |hist: &mut [u32], s: u32, by: u32| {
        if let Some(x) = usize::try_from(s).ok().and_then(|s| hist.get_mut(s)) {
            *x = x.saturating_add(by);
        }
    };
    if rle_max == 0 {
        bump(hist, 0, run.saturating_mul(times));
        return 0;
    }
    if run == 0 {
        return 0;
    }
    // `while run > longest { run -= longest }` runs `(run - 1) / longest`
    // times and leaves `run` in `1..=longest`.
    let longest = 2u32.wrapping_shl(rle_max).saturating_sub(1);
    let steps = run.saturating_sub(1).checked_div(longest).unwrap_or(0);
    let rest = run.saturating_sub(steps.saturating_mul(longest));
    bump(hist, rle_max, steps.saturating_mul(times));
    let prefix = 31u32.saturating_sub(rest.leading_zeros());
    bump(hist, prefix, times);
    u64::from(steps)
        .saturating_mul(u64::from(rle_max))
        .saturating_add(u64::from(prefix))
        .saturating_mul(u64::from(times))
}

/// Counts of the nonzero values and of the maximal zero runs of a map.
struct Shape {
    /// Count of every value (index 0 unused).
    values: Vec<u32>,
    /// (run length, number of runs), by increasing length.
    runs: Vec<(u32, u32)>,
    longest: u32,
}

impl Shape {
    fn of(values: &[u8]) -> Result<Self, Error> {
        let mut counts = checked::filled(256, 0u32)?;
        let mut lens: Vec<u32> = Vec::new();
        let mut run = 0u32;
        for &v in values {
            if v == 0 {
                run = run.saturating_add(1);
                continue;
            }
            if run > 0 {
                lens.push(run);
            }
            run = 0;
            if let Some(c) = counts.get_mut(usize::from(v)) {
                *c = c.saturating_add(1);
            }
        }
        if run > 0 {
            lens.push(run);
        }
        lens.sort_unstable();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for len in lens {
            match runs.last_mut() {
                Some((l, n)) if *l == len => *n = n.saturating_add(1),
                _ => runs.push((len, 1)),
            }
        }
        let longest = runs.last().map_or(0, |&(l, _)| l);
        Ok(Self {
            values: counts,
            runs,
            longest,
        })
    }

    /// Bits of the variant with `rle_max`, or `None` if it cannot be coded
    /// or certainly costs at least `bound`.
    fn variant(&self, trees: u32, rle_max: u32, bound: u64) -> Result<Option<u64>, Error> {
        let alphabet = trees.saturating_add(rle_max);
        let Ok(len) = usize::try_from(alphabet) else {
            return Ok(None);
        };
        let hist = checked::filled(len, 0u32)?;
        Ok(self.variant_with(hist, trees, rle_max, bound))
    }

    /// [`Self::variant`] with the zeroed histogram of `trees + rle_max` symbols.
    fn variant_with(
        &self,
        mut hist: Vec<u32>,
        trees: u32,
        rle_max: u32,
        bound: u64,
    ) -> Option<u64> {
        let alphabet = trees.saturating_add(rle_max);
        for (v, &c) in self.values.iter().enumerate().skip(1) {
            if c == 0 {
                continue;
            }
            let at = v.saturating_add(usize::try_from(rle_max).ok()?);
            let slot = hist.get_mut(at)?;
            *slot = slot.saturating_add(c);
        }
        let mut extra = 0u64;
        for &(len, times) in &self.runs {
            extra = extra.saturating_add(zero_run_symbols(&mut hist, len, rle_max, times));
        }
        let header = if rle_max == 0 { 1u64 } else { 5 };
        let fixed = header.saturating_add(extra).saturating_add(1);
        if f64_of(fixed) + shannon_floor(&hist) >= f64_of(bound) {
            return None;
        }
        let code = optimal_code(&hist, MAX_CODE_LEN)?;
        Some(
            fixed
                .saturating_add(encoded_code_cost(&code, alphabet))
                .saturating_add(data_bits(&hist, &code)?),
        )
    }
}

/// A value at most the Shannon cost of `hist` in bits, which no prefix code
/// beats (with a safety margin for rounding).
fn shannon_floor(hist: &[u32]) -> f64 {
    let mut total = 0u32;
    let mut slog = 0.0;
    for &c in hist {
        total = total.saturating_add(c);
        slog += xlog32(c);
    }
    let bits = (xlog32(total) - slog).max(0.0);
    bits.mul_add(1.0 - 1e-9, -0.5).max(0.0)
}

/// Exact bits of a context map with `trees` trees, including the `NTREES` field.
pub(super) fn context_map_bits(map: &[u8], trees: usize) -> Result<u64, Error> {
    let ntrees = var_len_bits(trees.saturating_sub(1));
    if trees < 2 {
        return Ok(ntrees);
    }
    let n = u32::try_from(trees).unwrap_or(256);
    let mtf = move_to_front(map);
    let mut best = u64::MAX;
    for values in [map, mtf.as_slice()] {
        let shape = Shape::of(values)?;
        let useful = 31u32
            .saturating_sub(shape.longest.max(1).leading_zeros())
            .min(16);
        for rle_max in 0..=useful {
            if let Some(bits) = shape.variant(n, rle_max, best)? {
                best = best.min(bits);
            }
        }
    }
    Ok(ntrees.saturating_add(best))
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "tests build small fixtures with `vec!` and sort and slice them directly"
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::excessive_nesting,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::manual_ilog2
)]
mod tests {
    use super::*;

    /// The direct encoding cost of one variant (reference implementation).
    fn naive_variant(values: &[u8], trees: u32, rle_max: u32) -> Option<u64> {
        let alphabet = trees + rle_max;
        let mut hist = vec![0u32; alphabet as usize];
        let mut extra = 0u64;
        let mut run = 0u32;
        let flush = |hist: &mut Vec<u32>, mut run: u32| -> u64 {
            if rle_max == 0 {
                hist[0] += run;
                return 0;
            }
            let longest = (2u32 << rle_max) - 1;
            let mut extra = 0;
            while run > longest {
                hist[rle_max as usize] += 1;
                extra += u64::from(rle_max);
                run -= longest;
            }
            if run > 0 {
                let prefix = 31 - run.leading_zeros();
                hist[prefix as usize] += 1;
                extra += u64::from(prefix);
            }
            extra
        };
        for &v in values {
            if v == 0 {
                run += 1;
                continue;
            }
            extra += flush(&mut hist, run);
            run = 0;
            *hist.get_mut((u32::from(v) + rle_max) as usize)? += 1;
        }
        extra += flush(&mut hist, run);
        let code = optimal_code(&hist, MAX_CODE_LEN)?;
        let header = if rle_max == 0 { 1 } else { 5 };
        Some(header + encoded_code_cost(&code, alphabet) + data_bits(&hist, &code)? + extra + 1)
    }

    fn naive(map: &[u8], trees: usize) -> u64 {
        let ntrees = var_len_bits(trees - 1);
        if trees < 2 {
            return ntrees;
        }
        let mtf = move_to_front(map);
        let mut best = u64::MAX;
        for values in [map, mtf.as_slice()] {
            let (mut longest, mut cur) = (0u32, 0u32);
            for &v in values {
                cur = if v == 0 { cur + 1 } else { 0 };
                longest = longest.max(cur);
            }
            let useful = (31 - longest.max(1).leading_zeros()).min(16);
            for rle_max in 0..=useful {
                if let Some(b) = naive_variant(values, trees as u32, rle_max) {
                    best = best.min(b);
                }
            }
        }
        ntrees + best
    }

    #[test]
    fn matches_direct_encoding() {
        let mut seed = 99u64;
        let mut next = |m: u64| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) % m
        };
        for trees in [2usize, 3, 7, 40, 200] {
            for zero_pct in [0u64, 30, 70, 95, 100] {
                for len in [4usize, 64, 1000, 5000] {
                    let map: Vec<u8> = (0..len)
                        .map(|_| {
                            if next(100) < zero_pct {
                                0
                            } else {
                                next(trees as u64) as u8
                            }
                        })
                        .collect();
                    assert_eq!(context_map_bits(&map, trees).unwrap(), naive(&map, trees));
                }
            }
        }
    }
}
