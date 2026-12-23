// SPDX-License-Identifier: MIT
//! Exact results of the optimizers on fixed inputs.
//!
//! Every optimizer is deterministic (the output depends only on the input,
//! the effort, and the seed), so these tests pin the exact bits each stage
//! reaches. A change of any number is an output change: it needs the
//! `OUTPUT_EPOCH` bump of `crates/krapfli-cli/src/version.rs` and new
//! numbers here.
#![allow(clippy::unwrap_used)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "test fixtures of small fixed sizes"
)]

use crate::dict::DictIndex;
use crate::entropy::optimize_entropy;
use crate::parse::{MatchSource, ParseConfig, SourcedInputs, build_match_table, reparse_sourced};
use crate::types::{Effort, Options};
use krapfli::ir::{CompressedMetaBlock, MetaBlock, Stream};
use krapfli::{Limits, MetaBlockEnv, SerializeOptions, stream_bits};

/// A deterministic pseudo-random sequence.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((self.0 >> 33) % u64::try_from(n).unwrap()).unwrap()
    }
}

const WORDS: [&str; 24] = [
    "the",
    "of",
    "time",
    "window",
    "people",
    "house",
    "water",
    "between",
    "about",
    "would",
    "there",
    "information",
    "number",
    "little",
    "world",
    "should",
    "because",
    "through",
    "government",
    "different",
    "however",
    "something",
    "children",
    "important",
];

/// Prose from a small vocabulary of dictionary words, then CSV-like records
/// with counters, then a stretch of noise and a repeat of the prose.
pub(crate) fn sample(seed: u64, len: usize) -> Vec<u8> {
    let mut rng = Lcg(seed);
    let mut out = Vec::new();
    while out.len() < len / 3 {
        let w = WORDS.get(rng.below(WORDS.len())).unwrap();
        if rng.below(9) == 0 {
            out.extend_from_slice(b". ");
            out.extend(w.bytes().take(1).map(|b| b.to_ascii_uppercase()));
            out.extend_from_slice(w.as_bytes().get(1..).unwrap());
        } else {
            out.push(b' ');
            out.extend_from_slice(w.as_bytes());
        }
    }
    let mut id = 1000usize;
    while out.len() < 2 * len / 3 {
        id += 1 + rng.below(3);
        let w = WORDS.get(rng.below(8)).unwrap();
        let line = format!(
            "{id},{w},{},{}.{:02}\n",
            rng.below(50),
            rng.below(1000),
            rng.below(100)
        );
        out.extend_from_slice(line.as_bytes());
    }
    for _ in 0..len / 12 {
        out.push(u8::try_from(rng.below(256)).unwrap());
    }
    let prose: Vec<u8> = out[..len / 4].to_vec();
    out.extend_from_slice(&prose);
    out.truncate(len);
    out
}

fn reference(data: &[u8], quality: u8, lgwin: u8) -> Stream {
    let params = krapfli_cref::Params::new(quality, lgwin).unwrap();
    let bytes = krapfli_cref::compress(data, &params).unwrap();
    krapfli::parse(&bytes, &Limits::unlimited()).unwrap()
}

fn compressed(stream: &Stream) -> Vec<&CompressedMetaBlock> {
    stream
        .meta_blocks
        .iter()
        .filter_map(|b| match b {
            MetaBlock::Compressed(mb) => Some(&**mb),
            MetaBlock::Uncompressed(_) => None,
        })
        .collect()
}

fn effort(level: u32) -> Effort {
    Effort { level, seed: 0 }
}

/// The first compressed meta-block of the quality `quality` stream of
/// `data`, with its environment.
fn first_block(data: &[u8], quality: u8) -> (CompressedMetaBlock, Stream) {
    let stream = reference(data, quality, 18);
    let mb = (*compressed(&stream).first().unwrap()).clone();
    (mb, stream)
}

#[test]
fn entropy_results_are_pinned() {
    let mut got = Vec::new();
    for (seed, len, quality) in [(1u64, 6000usize, 9u8), (2, 9000, 5)] {
        let data = sample(seed, len);
        let (mb, stream) = first_block(&data, quality);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: stream.window_bits,
        };
        for level in [1, 5, 50] {
            let mut cand = mb.clone();
            let out = optimize_entropy(&mut cand, &env, &effort(level)).unwrap();
            got.push(out.bits_after);
        }
    }
    assert_eq!(got, [14681, 14681, 14550, 21325, 21296, 21157]);
}

#[test]
fn parse_results_are_pinned() {
    let mut got = Vec::new();
    let dict = DictIndex::shared().unwrap();
    for (seed, len) in [(3u64, 6000usize), (4, 9000)] {
        let data = sample(seed, len);
        let (mb, stream) = first_block(&data, 5);
        let env = MetaBlockEnv {
            data: &data,
            start: 0,
            window_bits: stream.window_bits,
        };
        let n = crate::parse::meta_block_len(&mb, &env).unwrap();
        for level in [1, 10, 100] {
            let config = ParseConfig::from_effort(&effort(level));
            let finder = if level >= 100 {
                krapfli_lz::Config::exact()
            } else {
                krapfli_lz::Config::practical()
            };
            let table = build_match_table(&env, n, finder).unwrap();
            for matches in [MatchSource::Table(&table), MatchSource::Finder(finder)] {
                let inputs = SourcedInputs {
                    start_cache: krapfli::distance::DistanceCache::default().0,
                    matches,
                    dict: Some(dict),
                };
                let mut cand = mb.clone();
                let out = reparse_sourced(&mut cand, &env, &config, &inputs).unwrap();
                got.push(out.bits_after);
            }
        }
    }
    assert_eq!(
        got,
        [
            14766, 14766, 14662, 14662, 14667, 14667, 20860, 20860, 20588, 20588, 20574, 20574
        ]
    );
}

#[test]
fn pipeline_results_are_pinned() {
    let mut got = Vec::new();
    let data = sample(5, 7000);
    let stream = reference(&data, 9, 18);
    for level in [1, 5, 10] {
        let options = Options {
            single_tier: true,
            ..Options::default()
        };
        let out =
            crate::optimize_stream_with_options(&stream, &data, &effort(level), &options).unwrap();
        got.push(stream_bits(&out.stream, &SerializeOptions::default()).unwrap());
    }
    assert_eq!(got, [16184, 15808, 15360]);
}

#[test]
fn segmented_parse_results_are_pinned() {
    // Short segments: most segments start after their root, and some
    // stretches of noise hold no copy within a whole segment.
    let mut got = Vec::new();
    let data = sample(4, 9000);
    let (mb, stream) = first_block(&data, 5);
    let env = MetaBlockEnv {
        data: &data,
        start: 0,
        window_bits: stream.window_bits,
    };
    let inputs = SourcedInputs {
        start_cache: krapfli::distance::DistanceCache::default().0,
        matches: MatchSource::Finder(krapfli_lz::Config::practical()),
        dict: None,
    };
    for segment in [64, 200, 512] {
        for level in [1, 10] {
            let config = ParseConfig {
                segment,
                ..ParseConfig::from_effort(&effort(level))
            };
            let mut cand = mb.clone();
            got.push(
                reparse_sourced(&mut cand, &env, &config, &inputs)
                    .unwrap()
                    .bits_after,
            );
        }
    }
    assert_eq!(got, [22015, 22015, 21309, 21112, 21185, 20990]);
}
