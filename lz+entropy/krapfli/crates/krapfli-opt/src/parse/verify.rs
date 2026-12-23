// SPDX-License-Identifier: MIT
//! Independent replay of a parse against the bytes it must produce.

use super::codes::{dictionary_bytes, pushed, resolve};
use super::layout::{max_distance, window_max};
use crate::types::Error;
use krapfli::MetaBlockEnv;
use krapfli::ir::{Command, CompressedMetaBlock, DistSymbol};

const BAD: Error = Error::InvariantViolated("parse does not reproduce the data");

/// Checks that `mb` decodes to `env.data[env.start..env.start + n]` from the
/// distance cache `cache`, and returns the cache after it.
pub(super) fn replay(
    mb: &CompressedMetaBlock,
    env: &MetaBlockEnv<'_>,
    n: usize,
    cache: [u32; 4],
) -> Result<[u32; 4], Error> {
    let window = window_max(env.window_bits)?;
    let mut cache = cache;
    let mut pos = 0usize;
    let mut lit = 0usize;
    for (i, cmd) in mb.commands.iter().enumerate() {
        let ins = usize::try_from(cmd.insert_len).map_err(|_| BAD)?;
        let abs = env.start.saturating_add(pos);
        let want = env.data.get(abs..abs.saturating_add(ins)).ok_or(BAD)?;
        if mb.literals.get(lit..lit.saturating_add(ins)) != Some(want) {
            return Err(BAD);
        }
        lit = lit.saturating_add(ins);
        pos = pos.saturating_add(ins);
        if cmd.copy_len == 0 {
            if i.saturating_add(1) != mb.commands.len() || ins == 0 {
                return Err(BAD);
            }
            continue;
        }
        let (produced, next) = copy(cmd, env, window, pos, cache)?;
        cache = next;
        pos = pos.saturating_add(produced);
    }
    if pos != n || lit != mb.literals.len() {
        return Err(BAD);
    }
    Ok(cache)
}

/// Checks one copy; returns the bytes produced and the new cache.
fn copy(
    cmd: &Command,
    env: &MetaBlockEnv<'_>,
    window: u32,
    pos: usize,
    cache: [u32; 4],
) -> Result<(usize, [u32; 4]), Error> {
    let expected = match cmd.dist_symbol {
        DistSymbol::Implicit => resolve(cache, 0),
        DistSymbol::Cache(k) => resolve(cache, k),
        DistSymbol::Explicit => Some(cmd.distance),
    };
    if cmd.distance == 0 || expected != Some(cmd.distance) {
        return Err(BAD);
    }
    let abs = env.start.saturating_add(pos);
    let max = max_distance(env, window, pos);
    if cmd.distance > max {
        let offset = cmd.distance.saturating_sub(max).saturating_sub(1);
        let word = dictionary_bytes(cmd.copy_len, offset).ok_or(BAD)?;
        // A transform may produce an empty word (for example "omit first 9" of
        // a 4-byte word); that is valid and produces no bytes.
        let len = word.bytes().len();
        if env.data.get(abs..abs.saturating_add(len)) != Some(word.bytes()) {
            return Err(BAD);
        }
        return Ok((len, cache));
    }
    let len = usize::try_from(cmd.copy_len).map_err(|_| BAD)?;
    let dist = usize::try_from(cmd.distance).map_err(|_| BAD)?;
    let src = abs.checked_sub(dist).ok_or(BAD)?;
    for q in 0..len {
        let a = env.data.get(abs.saturating_add(q));
        let b = env.data.get(src.saturating_add(q));
        if a.is_none() || a != b {
            return Err(BAD);
        }
    }
    let next = match cmd.dist_symbol {
        DistSymbol::Implicit | DistSymbol::Cache(0) => cache,
        _ => pushed(cache, cmd.distance),
    };
    Ok((len, next))
}

#[cfg(test)]
#[path = "verify_tests.rs"]
mod tests;
