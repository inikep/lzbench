// SPDX-License-Identifier: MIT
//! Re-parsing every compressed meta-block of a stream in order.

use super::{DictMatcher, ParseConfig, ParseInputs, rebase_start_cache, reparse_with, verify};
use crate::types::{Error, Outcome};
use krapfli::distance::DistanceCache;
use krapfli::interpret::execute;
use krapfli::ir::{MetaBlock, Stream};
use krapfli::{Limits, MetaBlockEnv};
use krapfli_lz::MatchTable;

/// Re-parses every compressed meta-block of `stream` (which decodes to
/// `data`) in stream order with [`reparse_with`], repairing the short distance
/// codes of each meta-block for the cache left by its re-parsed predecessors
/// (see [`rebase_start_cache`]). `table` must cover the positions of the
/// compressed meta-blocks (one table over all of `data` serves every block).
///
/// Returns the summed exact costs of the compressed meta-blocks, before (after
/// repair) and after. The stream stays valid and decodes to `data`.
///
/// # Errors
/// Core errors for an invalid stream, or as [`reparse_with`].
pub fn reparse_stream(
    stream: &mut Stream,
    data: &[u8],
    cfg: &ParseConfig,
    table: &MatchTable,
    dict: Option<&dyn DictMatcher>,
) -> Result<Outcome, Error> {
    let (_, traces) = execute(stream, &Limits::unlimited())?;
    let mut cache = DistanceCache::default().0;
    let mut total = Outcome {
        bits_before: 0,
        bits_after: 0,
    };
    let window_bits = stream.window_bits;
    for (block, tr) in stream.meta_blocks.iter_mut().zip(&traces) {
        let MetaBlock::Compressed(mb) = block else {
            continue;
        };
        let env = MetaBlockEnv {
            data,
            start: tr.start,
            window_bits,
        };
        rebase_start_cache(mb, &env, cache)?;
        let inputs = ParseInputs {
            start_cache: cache,
            matches: table,
            dict,
        };
        let out = reparse_with(mb, &env, cfg, &inputs)?;
        total.bits_before = total.bits_before.saturating_add(out.bits_before);
        total.bits_after = total.bits_after.saturating_add(out.bits_after);
        cache = verify::replay(mb, &env, tr.end.saturating_sub(tr.start), cache)?;
    }
    Ok(total)
}
