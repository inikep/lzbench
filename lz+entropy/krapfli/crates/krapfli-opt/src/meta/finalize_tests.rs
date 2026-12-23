// SPDX-License-Identifier: MIT
//! Tests of how the restructured meta-blocks are written back.
#![allow(
    clippy::unwrap_used,
    reason = "tests unwrap the results of building fixtures"
)]

use super::*;

/// A reference stream of `data` at quality 1, so that optimizing a meta-block
/// again is sure to change it.
fn stream(data: &[u8]) -> Stream {
    let params = krapfli_cref::Params::new(1, 16).unwrap();
    let bytes = krapfli_cref::compress(data, &params).unwrap();
    krapfli::parse(&bytes, &Limits::unlimited()).unwrap()
}

fn first_item(s: &Stream, caches: Option<([u32; 4], [u32; 4])>) -> Item {
    Item {
        block: s.meta_blocks.first().unwrap().clone(),
        start: 0,
        len: 0,
        dirty: false,
        caches,
    }
}

fn finalized(data: &[u8], item: Item, window_bits: u8) -> Stream {
    let effort = Effort { level: 10, seed: 0 };
    let budget = Budget::unlimited();
    let block_ctx = BlockCtx {
        dict: crate::dict::DictIndex::shared().unwrap(),
        budget: &budget,
    };
    let ctx = Ctx {
        data,
        window_bits,
        screen: effort,
        plan: Plan::for_effort(&effort),
    };
    finalize(Vec::from([item]), &ctx, &effort, &block_ctx).unwrap()
}

#[test]
fn an_unchanged_block_keeps_its_parse() {
    let data = crate::golden_tests::sample(7, 3000);
    let s = stream(&data);
    let (_, traces) = krapfli::interpret::execute(&s, &Limits::unlimited()).unwrap();
    let trace = traces.first().unwrap();
    let caches = Some((trace.cache_before.0, trace.cache_after.0));
    let out = finalized(&data, first_item(&s, caches), s.window_bits);
    assert_eq!(out.meta_blocks.first(), s.meta_blocks.first());
}

/// A block whose recorded start cache is not the cache it now starts with is
/// re-coded for the new cache, so it still decodes to the same bytes.
#[test]
fn a_block_after_a_changed_cache_is_recoded() {
    // The copy at distance 100 is coded as "the last distance", which holds
    // for a block that started with 100 in its cache.
    let mut data: Vec<u8> = (0..100).collect();
    data.extend_from_within(..8);
    let command = krapfli::ir::Command {
        insert_len: 100,
        copy_len: 8,
        distance: 100,
        dist_symbol: krapfli::ir::DistSymbol::Cache(0),
    };
    let block = krapfli::ir::CompressedMetaBlock {
        commands: Vec::from([command]),
        literals: data.iter().copied().take(100).collect(),
        distance_params: krapfli::ir::DistanceParams::default(),
        literal_split: krapfli::ir::BlockSplit::single(100),
        command_split: krapfli::ir::BlockSplit::single(1),
        distance_split: krapfli::ir::BlockSplit::single(1),
        context_modes: Vec::from([krapfli::ir::ContextMode::Lsb6]),
        literal_context_map: Vec::from([0; 64]),
        distance_context_map: Vec::from([0; 4]),
        codes: None,
    };
    let item = Item {
        block: MetaBlock::Compressed(Box::new(block)),
        start: 0,
        len: data.len(),
        dirty: false,
        caches: Some(([100, 11, 15, 16], [100, 11, 15, 16])),
    };
    let out = finalized(&data, item, 16);
    assert_eq!(
        krapfli::interpret(&out, &Limits::unlimited()).unwrap(),
        data
    );
}
