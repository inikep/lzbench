// SPDX-License-Identifier: MIT
//! Repairing the short distance codes of a meta-block after the distance cache
//! at its start changed (for example because the previous meta-block was
//! re-parsed).

use super::codes::{pushed, resolve};
use super::layout::{copy_output, max_distance, window_max};
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::ir::{BlockSplit, Command, CompressedMetaBlock, DistSymbol};

/// True when the command reads a distance symbol from the stream.
fn reads_distance(cmd: &Command) -> bool {
    cmd.copy_len != 0 && cmd.dist_symbol != DistSymbol::Implicit
}

/// A pushing symbol for `distance` under `cache`: a short code 1..=15 if one
/// resolves to it, else the explicit code.
fn pushing_symbol(cache: [u32; 4], distance: u32) -> DistSymbol {
    (1..16u8)
        .find(|&k| resolve(cache, k) == Some(distance))
        .map_or(DistSymbol::Explicit, DistSymbol::Cache)
}

/// Adds one symbol at index `at` of `split` (it joins the block that holds
/// the symbol before it).
fn insert_symbol(split: &mut BlockSplit, at: u64) {
    if split.lengths.is_empty() {
        split.types = Vec::from([0]);
        split.lengths = Vec::from([1]);
        return;
    }
    let mut seen = 0u64;
    let last = split.lengths.len().saturating_sub(1);
    for (i, len) in split.lengths.iter_mut().enumerate() {
        seen = seen.saturating_add(u64::from(*len));
        if (at <= seen && (at > 0 || i == 0)) || i == last {
            *len = len.saturating_add(1);
            return;
        }
    }
}

/// Re-derives every short distance code of `mb` for the distance cache
/// `start_cache` at its start, so that it decodes to the same bytes. Codes that
/// still resolve correctly are kept; others become another short code or the
/// explicit code (an implicit distance gains a distance symbol, which joins the
/// distance block of the symbol before it). Returns whether `mb` changed; if
/// so, `codes` is cleared.
///
/// # Errors
/// [`Error::InvariantViolated`] if a distance cannot be coded.
pub fn rebase_start_cache(
    mb: &mut CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    start_cache: [u32; 4],
) -> Result<bool, Error> {
    let window = window_max(env.window_bits)?;
    let mut cache = start_cache;
    let mut pos = 0usize;
    let mut symbols = 0u64;
    let mut changed = false;
    let params = mb.distance_params;
    let mut inserts = Vec::new();
    for cmd in &mut mb.commands {
        pos = pos.saturating_add(usize::try_from(cmd.insert_len).unwrap_or(usize::MAX));
        if cmd.copy_len == 0 {
            continue;
        }
        let d = cmd.distance;
        let ok = match cmd.dist_symbol {
            DistSymbol::Implicit => resolve(cache, 0) == Some(d),
            DistSymbol::Cache(k) => resolve(cache, k) == Some(d),
            DistSymbol::Explicit => true,
        };
        if !ok {
            if cmd.dist_symbol == DistSymbol::Implicit {
                inserts.push(symbols);
            }
            cmd.dist_symbol = pushing_symbol(cache, d);
            if cmd.dist_symbol == DistSymbol::Explicit && params.encode(d).is_none() {
                return Err(Error::InvariantViolated("distance cannot be coded"));
            }
            changed = true;
        }
        if reads_distance(cmd) {
            symbols = symbols.saturating_add(1);
        }
        let is_dict = d > max_distance(env, window, pos);
        if !is_dict && !matches!(cmd.dist_symbol, DistSymbol::Implicit | DistSymbol::Cache(0)) {
            cache = pushed(cache, d);
        }
        pos = pos.saturating_add(copy_output(cmd, env, window, pos)?);
    }
    for at in inserts {
        insert_symbol(&mut mb.distance_split, at);
    }
    if changed {
        mb.codes = None;
    }
    Ok(changed)
}

#[cfg(test)]
#[path = "rebase_tests.rs"]
mod tests;
