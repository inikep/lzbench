// SPDX-License-Identifier: MIT
//! Candidate seeds: the starting streams that the optimizers improve.
//!
//! The guarantee baseline is the stock `brotli -q 11 FILE` command line: the
//! reference encoder at quality 11 with the window chosen from the input size
//! (smallest window whose backward limit `2^w - 16` covers the input, at most
//! 24) and the input size as the size hint. In recompress mode the input
//! stream itself comes first. The library default (lgwin 22, no size hint) is
//! a second guarantee; higher effort adds more reference parameter choices.
//!
//! # Seeds without a second encoder run
//!
//! At quality 11 the reference encoder ignores the size hint, and for two
//! windows that both cover the input it makes the same choices as long as the
//! stream holds one meta-block: the window only bounds distances (which the
//! input already does), sets the input block size (the whole input is one
//! block below 128 KiB, and 256 KiB blocks from lgwin 18 up), and sets when a
//! meta-block is flushed early (`2^(w-2)` literals or commands, a threshold
//! that only grows with the window, so a stream without an early flush at the
//! smaller window has none at the larger one either). Such a seed is
//! therefore derived from the stock seed by rewriting the window header
//! ([`Derive::Window`]); the pipeline falls back to the encoder (or, at
//! effort 1, skips the seed) when the stock stream has more than one
//! meta-block. The test `derived_windows_match_the_encoder` checks this
//! against the encoder.

use core::num::NonZeroUsize;
use core::slice::Chunks;
use krapfli::Error as CoreError;
use krapfli::ir::{
    BlockSplit, Command, CompressedMetaBlock, ContextMode, DistSymbol, DistanceParams, MetaBlock,
    Stream,
};
/// The encoder behind the reference seeds: krapfli-seed, the safe Rust port
/// whose output is byte-identical to the Google C encoder v1.2.1 at qualities
/// 10 and 11, or with the `cref` feature that C encoder itself. Both crates
/// have the same `Params`, `Mode` and `compress` API.
#[cfg(feature = "cref")]
pub use krapfli_cref as seed_encoder;
#[cfg(all(feature = "seed", not(feature = "cref")))]
pub use krapfli_seed as seed_encoder;

/// Smallest and largest window size exponents.
pub const MIN_LGWIN: u8 = 10;
/// Largest window size exponent.
pub const MAX_LGWIN: u8 = 24;
/// The reference default window size exponent.
pub const DEFAULT_LGWIN: u8 = 22;
/// Maximum symbols in one meta-block.
const MAX_META_BLOCK: NonZeroUsize = match NonZeroUsize::new(1 << 24) {
    Some(n) => n,
    None => NonZeroUsize::MIN,
};

/// `data` in chunks of `size` items (the last may be shorter):
/// `slice::chunks` with a chunk size that cannot be zero.
fn chunks<T>(data: &[T], size: NonZeroUsize) -> Chunks<'_, T> {
    #[allow(
        clippy::disallowed_methods,
        reason = "`size` is a `NonZeroUsize`, so `chunks` cannot panic"
    )]
    data.chunks(size.get())
}

/// How a seed stream is produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeedKind {
    /// The stream given to `--recompress`, unchanged.
    Original,
    /// The reference encoder (see [`seed_encoder`]).
    #[cfg(feature = "seed")]
    Reference(Box<seed_encoder::Params>),
    /// A trivial all-literals stream built by krapfli itself.
    Builtin {
        /// Window size exponent.
        lgwin: u8,
    },
}

impl SeedKind {
    /// The window size exponent the seed declares, if fixed by the plan.
    #[must_use]
    pub fn lgwin(&self) -> Option<u8> {
        match self {
            Self::Original => None,
            #[cfg(feature = "seed")]
            Self::Reference(p) => Some(p.lgwin),
            Self::Builtin { lgwin } => Some(*lgwin),
        }
    }
}

/// Why a seed is in the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The stream given to `--recompress`.
    Original,
    /// Equivalent to `brotli -q 11 FILE` (the guarantee baseline).
    StockCli,
    /// The library default window (lgwin 22, no size hint).
    LibraryDefault,
    /// Any other parameter choice.
    Extra,
}

/// Whether a seed can be produced without running the encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Derive {
    /// Always run the encoder (or build the stream) as `kind` says.
    Never,
    /// Rewrite the window header of the stock seed (valid when that stream
    /// has at most one meta-block; see the module docs); otherwise run the
    /// encoder if `encode` is set, else skip the seed.
    Window {
        /// Run the encoder when the stream cannot be derived.
        encode: bool,
    },
}

/// A named seed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seed {
    /// Human-readable description.
    pub label: String,
    /// How to produce it.
    pub kind: SeedKind,
    /// Why it is in the plan.
    pub role: Role,
    /// Whether the optimizers run on this seed (otherwise it is only a fallback).
    pub optimize: bool,
    /// The lowest effort preset (1, 5, 10, 100, or 1000) whose plan has this
    /// seed. The best screened seed of each group up to the effort gets the
    /// full effort, so a higher effort never loses a lower effort's choice.
    /// Seeds of [`BASIN_GROUP`] are screened whatever their size.
    pub group: u32,
    /// Whether it can be produced without the encoder.
    pub derive: Derive,
}

/// The seed group of the basin seeds: streams of another encoder quality,
/// often larger than the quality 11 seeds, that are screened anyway because
/// they can lead the optimizers to a different (sometimes much better) local
/// optimum. Measured on the dev sample at effort 10: a quality 10 seed won
/// the level-1 screen on 4 of 27 files and took
/// `world-atlas-2.0.2-land-110m.json` from 17,417 to 16,977 bytes; a quality
/// 5 seed (best of all on that file at effort 10) never won the screen.
pub const BASIN_GROUP: u32 = 10;

/// Largest size hint the stock command line passes.
const MAX_SIZE_HINT: u64 = 1 << 30;

/// The size hint the stock command line sets (none for empty input).
#[must_use]
pub fn stock_size_hint(len: usize) -> Option<u64> {
    let len = u64::try_from(len).unwrap_or(u64::MAX);
    (len > 0).then_some(len.min(MAX_SIZE_HINT))
}

/// The parameters that change the stream: the size hint does not at quality
/// 10 and 11 (the reference encoder reads it only below quality 10).
fn same_output(a: &SeedKind, b: &SeedKind) -> bool {
    match (a, b) {
        #[cfg(feature = "seed")]
        (SeedKind::Reference(x), SeedKind::Reference(y)) if x.quality >= 10 => {
            let plain = |p: &seed_encoder::Params| seed_encoder::Params {
                size_hint: None,
                ..(*p).clone()
            };
            plain(x) == plain(y)
        }
        _ => a == b,
    }
}

fn add(seeds: &mut Vec<Seed>, seed: Seed) {
    if !seeds.iter().any(|s| same_output(&s.kind, &seed.kind)) {
        seeds.push(seed);
    }
}

/// Smallest window exponent whose window (`2^w - 16` bytes) covers `len`.
#[must_use]
pub fn covering_lgwin(len: usize) -> u8 {
    (MIN_LGWIN..=MAX_LGWIN)
        .find(|&w| {
            1usize
                .checked_shl(u32::from(w))
                .is_some_and(|size| size.saturating_sub(16) >= len)
        })
        .unwrap_or(MAX_LGWIN)
}

/// Lists the seeds for an input of `len` bytes, in priority order.
///
/// `cap` bounds every window exponent. `original_window` is the window of the
/// stream being recompressed, which is kept as seed 0 if it respects `cap`.
#[must_use]
pub fn plan(len: usize, effort: u32, cap: u8, original_window: Option<u8>) -> Vec<Seed> {
    let mut seeds = Vec::new();
    if original_window.is_some_and(|w| w <= cap) {
        seeds.push(Seed {
            label: "original stream".to_string(),
            kind: SeedKind::Original,
            role: Role::Original,
            optimize: true,
            group: 1,
            derive: Derive::Never,
        });
    }
    #[cfg(feature = "seed")]
    reference::extend(&mut seeds, len, effort, cap);
    #[cfg(not(feature = "seed"))]
    builtin_seeds(&mut seeds, len, effort, cap);
    seeds
}

#[cfg(not(feature = "seed"))]
fn builtin_seeds(seeds: &mut Vec<Seed>, len: usize, effort: u32, cap: u8) {
    let mut windows = Vec::from([
        (covering_lgwin(len), Role::StockCli, 1),
        (DEFAULT_LGWIN, Role::LibraryDefault, 5),
    ]);
    if effort >= 2 {
        windows.push((MAX_LGWIN, Role::Extra, 5));
    }
    for (w, role, group) in windows {
        let lgwin = w.min(cap).max(MIN_LGWIN);
        add(
            seeds,
            Seed {
                label: format!("builtin lgwin{lgwin}"),
                kind: SeedKind::Builtin { lgwin },
                role,
                optimize: effort >= group,
                group,
                derive: Derive::Never,
            },
        );
    }
}

#[cfg(feature = "seed")]
mod reference {
    use super::seed_encoder::{Mode, Params};
    use super::{
        BASIN_GROUP, DEFAULT_LGWIN, Derive, MAX_LGWIN, MIN_LGWIN, Role, Seed, SeedKind, add,
        covering_lgwin, stock_size_hint,
    };

    /// One reference parameter choice: window, mode, block size, size hint.
    type Spec = (u8, Mode, u8, bool);

    fn params(len: usize, spec: Spec, cap: u8) -> Params {
        let (lgwin, mode, lgblock, hint) = spec;
        Params {
            quality: 11,
            lgwin: lgwin.min(cap).max(MIN_LGWIN),
            lgblock,
            mode,
            size_hint: if hint { stock_size_hint(len) } else { None },
            ..Params::default()
        }
    }

    /// How a seed is placed in the plan.
    struct How {
        role: Role,
        optimize: bool,
        group: u32,
        /// Run the encoder when the seed cannot be derived.
        encode: bool,
    }

    fn push(seeds: &mut Vec<Seed>, len: usize, spec: Spec, cap: u8, how: &How) {
        let p = params(len, spec, cap);
        let text = match how.role {
            Role::StockCli => format!("stock cli q11 lgwin{}", p.lgwin),
            Role::LibraryDefault => format!("library default q11 lgwin{}", p.lgwin),
            Role::Original | Role::Extra => label(p.lgwin, spec.1, spec.2, spec.3),
        };
        // Same parameters as the stock command line except a window that
        // also covers the input: derivable from the stock seed.
        let derivable = how.role != Role::StockCli
            && spec.1 == Mode::Generic
            && spec.2 == 0
            && p.lgwin >= covering_lgwin(len).min(cap).max(MIN_LGWIN);
        add(
            seeds,
            Seed {
                label: text,
                kind: SeedKind::Reference(Box::new(p)),
                role: how.role,
                optimize: how.optimize,
                group: how.group,
                derive: if derivable {
                    Derive::Window { encode: how.encode }
                } else {
                    Derive::Never
                },
            },
        );
    }

    pub(super) fn extend(seeds: &mut Vec<Seed>, len: usize, effort: u32, cap: u8) {
        let covering = covering_lgwin(len);
        let stock = How {
            role: Role::StockCli,
            optimize: true,
            group: 1,
            encode: true,
        };
        // The stock command line: size-derived window plus the size hint.
        push(seeds, len, (covering, Mode::Generic, 0, true), cap, &stock);
        // The library default window, so the output is never larger than
        // either definition of "quality 11 default". At effort 1 it is only
        // added when it can be derived without a second encoder run.
        let library = How {
            role: Role::LibraryDefault,
            optimize: effort >= 2,
            group: 5,
            encode: effort >= 2,
        };
        let spec = (DEFAULT_LGWIN, Mode::Generic, 0, false);
        push(seeds, len, spec, cap, &library);
        let mut specs: Vec<(Spec, u32)> = Vec::new();
        if effort >= 2 {
            // Up to 4 MiB this is derived from the stock seed and optimized
            // only once with it; above, the larger window can change where
            // the encoder ends meta-blocks.
            specs.push(((MAX_LGWIN, Mode::Generic, 0, false), 5));
        }
        if effort >= 6 {
            basin(seeds, len, cap);
        }
        if effort >= 11 {
            tier_100(&mut specs, covering);
        }
        if effort >= 101 {
            tier_1000(&mut specs, covering);
        }
        for (spec, group) in specs {
            let extra = How {
                role: Role::Extra,
                optimize: true,
                group,
                encode: true,
            };
            push(seeds, len, spec, cap, &extra);
        }
    }

    /// The basin seed: quality 10 with the stock window.
    fn basin(seeds: &mut Vec<Seed>, len: usize, cap: u8) {
        let p = Params {
            quality: 10,
            ..params(len, (covering_lgwin(len), Mode::Generic, 0, false), cap)
        };
        add(
            seeds,
            Seed {
                label: format!("ref q10 lgwin{}", p.lgwin),
                kind: SeedKind::Reference(Box::new(p)),
                role: Role::Extra,
                optimize: true,
                group: BASIN_GROUP,
                derive: Derive::Never,
            },
        );
    }

    fn label(lgwin: u8, mode: Mode, lgblock: u8, hint: bool) -> String {
        let mode = match mode {
            Mode::Generic => "generic",
            Mode::Text => "text",
            Mode::Font => "font",
        };
        let hint = if hint { " hint" } else { "" };
        format!("ref q11 lgwin{lgwin} {mode} lgblock{lgblock}{hint}")
    }

    const MODES: [Mode; 3] = [Mode::Generic, Mode::Text, Mode::Font];

    fn tier_100(specs: &mut Vec<(Spec, u32)>, covering: u8) {
        for win in [DEFAULT_LGWIN, covering, MAX_LGWIN] {
            specs.extend(MODES.iter().map(|&m| ((win, m, 0, false), 100)));
        }
        specs.extend(
            [16, 18, 20, 22, 24].map(|lb| ((DEFAULT_LGWIN, Mode::Generic, lb, false), 100)),
        );
    }

    fn tier_1000(specs: &mut Vec<(Spec, u32)>, covering: u8) {
        for win in 16..=MAX_LGWIN {
            specs.extend(MODES.iter().map(|&m| ((win, m, 0, false), 1000)));
        }
        for win in [covering, DEFAULT_LGWIN, MAX_LGWIN] {
            for mode in [Mode::Generic, Mode::Text] {
                specs.extend([16, 18, 20, 24].map(|lb| ((win, mode, lb, false), 1000)));
            }
        }
    }
}

/// Builds a trivial valid stream: the whole input as literals of compressed
/// meta-blocks (the serializer stores a block uncompressed if that is smaller).
#[must_use]
pub fn builtin_stream(data: &[u8], lgwin: u8) -> Stream {
    let meta_blocks = chunks(data, MAX_META_BLOCK)
        .map(|chunk| {
            let insert_len = u32::try_from(chunk.len()).unwrap_or(u32::MAX);
            MetaBlock::Compressed(Box::new(CompressedMetaBlock {
                commands: Vec::from([Command {
                    insert_len,
                    copy_len: 0,
                    distance: 0,
                    dist_symbol: DistSymbol::Implicit,
                }]),
                literals: chunk.to_vec(),
                distance_params: DistanceParams::default(),
                literal_split: BlockSplit::single(insert_len),
                command_split: BlockSplit::single(1),
                distance_split: BlockSplit::single(0),
                context_modes: Vec::from([ContextMode::Lsb6]),
                literal_context_map: Vec::from([0; 64]),
                distance_context_map: Vec::from([0; 4]),
                codes: None,
            }))
        })
        .collect();
    Stream {
        window_bits: lgwin.clamp(MIN_LGWIN, MAX_LGWIN),
        meta_blocks,
    }
}

/// Produces the serialized bytes of a seed stream.
///
/// # Errors
///
/// Returns a message if the encoder fails; the text never contains input bytes.
pub fn produce(kind: &SeedKind, data: &[u8], original: Option<&[u8]>) -> Result<Vec<u8>, String> {
    match kind {
        SeedKind::Original => original
            .map(<[u8]>::to_vec)
            .ok_or_else(|| "no original stream".to_string()),
        #[cfg(feature = "seed")]
        SeedKind::Reference(params) => {
            seed_encoder::compress(data, params).map_err(|e| format!("reference encoder: {e}"))
        }
        SeedKind::Builtin { lgwin } => krapfli::serialize(&builtin_stream(data, *lgwin))
            .map_err(|e: CoreError| format!("builtin stream: {e}")),
    }
}

#[cfg(test)]
mod tests;
