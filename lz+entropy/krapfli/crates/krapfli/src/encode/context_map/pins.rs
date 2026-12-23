// SPDX-License-Identifier: MIT
//! Exact sizes of context map encodings on generated maps, at every effort and work limit.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_macros,
    reason = "test code may use panicking and unbounded-allocation std APIs"
)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "small test inputs"
)]

use super::*;

/// A deterministic map of `len` values over `trees` trees; `kind` picks the structure.
fn map_of(kind: u32, len: usize, trees: u32) -> Vec<u8> {
    let mut seed = u64::from(kind) * 7919 + len as u64;
    let mut next = move |m: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 33) % m
    };
    let t = u64::from(trees);
    let mut out = Vec::with_capacity(len);
    let mut cur = 0u64;
    while out.len() < len {
        let run = 1 + match kind % 4 {
            0 => next(3) as usize,
            1 => next(40) as usize,
            2 => next(9) as usize,
            _ => 64 + next(64) as usize,
        };
        cur = match kind % 3 {
            0 => next(t),
            1 => (cur + 1 + next(2)) % t,
            _ => {
                if next(3) == 0 {
                    next(t)
                } else {
                    0
                }
            }
        };
        out.extend(std::iter::repeat_n(cur as u8, run));
    }
    out.truncate(len);
    out
}

/// Digest of everything that defines the written form: run limit, move-to-front, tree order, and
/// the symbols. Equal-size encodings can differ here, which pins how ties are resolved.
fn shape(enc: &ContextMapEncoding) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(enc.rle_max) ^ (u64::from(enc.imtf) << 8);
    let words = enc.order.iter().map(|&o| o as u64).chain([u64::MAX]).chain(
        enc.symbols
            .iter()
            .map(|&(s, e)| u64::from(s) << 32 | u64::from(e)),
    );
    for w in words {
        h = (h ^ w).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn encode(map: &[u8], trees: u32, effort: CodeEffort, limit: u64) -> (u64, u64, u64) {
    let mut work = Work::new(limit);
    let enc = encode_context_map(map, trees, effort, &mut work).unwrap();
    (enc.bits(), work.spent(), shape(&enc))
}

/// Per map: `(bits, work spent, shape digest)` of `Fast`, `Exact`, then `Search` with work limits
/// 2000, 20000 and unlimited. The maps differ in run structure, tree count, and how well their
/// trees are numbered, so move-to-front, run-length limits, renumbering, and the code search all
/// matter. The digest covers the run limit, move-to-front, tree order, symbols, and code lengths,
/// so equal-size alternatives that differ in form are told apart.
const PINS: [[(u64, u64, u64); 5]; 16] = [
    [
        (72, 0, 14_674_425_510_830_748_782),
        (72, 0, 14_674_425_510_830_748_782),
        (72, 2000, 14_674_425_510_830_748_782),
        (72, 20_000, 14_674_425_510_830_748_782),
        (72, 36_608, 14_674_425_510_830_748_782),
    ],
    [
        (89, 0, 9_127_108_216_784_363_797),
        (89, 0, 9_127_108_216_784_363_797),
        (89, 2000, 9_127_108_216_784_363_797),
        (89, 20_000, 9_127_108_216_784_363_797),
        (87, 84_528, 12_708_174_522_985_168_527),
    ],
    [
        (244, 0, 12_331_372_773_379_439_467),
        (244, 0, 12_331_372_773_379_439_467),
        (244, 2000, 12_331_372_773_379_439_467),
        (244, 20_000, 12_331_372_773_379_439_467),
        (242, 139_044, 18_135_278_618_161_416_674),
    ],
    [
        (40, 0, 16_294_001_973_036_716_758),
        (40, 0, 16_294_001_973_036_716_758),
        (40, 2000, 16_294_001_973_036_716_758),
        (40, 20_000, 16_294_001_973_036_716_758),
        (33, 42_112, 367_163_909_043_073_175),
    ],
    [
        (1569, 0, 13_710_249_489_956_947_310),
        (1569, 0, 13_710_249_489_956_947_310),
        (1569, 2000, 13_710_249_489_956_947_310),
        (1566, 20_000, 13_710_249_489_956_947_310),
        (1548, 337_172, 14_935_880_642_650_523_262),
    ],
    [
        (149, 0, 4_612_252_628_891_392_736),
        (149, 0, 4_612_252_628_891_392_736),
        (149, 2000, 4_612_252_628_891_392_736),
        (142, 20_000, 4_612_252_628_891_392_736),
        (126, 193_310, 7_435_804_286_165_615_404),
    ],
    [
        (1030, 0, 12_002_904_481_724_054_703),
        (1029, 0, 8_734_169_948_976_559_725),
        (1029, 2000, 8_734_169_948_976_559_725),
        (1029, 20_000, 8_734_169_948_976_559_725),
        (1029, 139_924, 8_734_169_948_976_559_725),
    ],
    [
        (109, 0, 16_913_812_624_775_110_402),
        (109, 0, 16_913_812_624_775_110_402),
        (109, 2000, 16_913_812_624_775_110_402),
        (102, 20_000, 16_913_812_624_775_110_402),
        (97, 193_626, 9_758_855_558_660_318_362),
    ],
    [
        (429, 0, 10_615_257_088_472_494_760),
        (429, 0, 10_615_257_088_472_494_760),
        (429, 2000, 10_615_257_088_472_494_760),
        (429, 20_000, 10_615_257_088_472_494_760),
        (426, 145_962, 13_455_040_991_664_217_736),
    ],
    [
        (232, 0, 18_073_745_699_712_690_529),
        (232, 0, 18_073_745_699_712_690_529),
        (232, 2000, 18_073_745_699_712_690_529),
        (225, 20_000, 18_073_745_699_712_690_529),
        (219, 296_859, 13_468_119_788_955_239_512),
    ],
    [
        (846, 0, 8_486_658_679_478_909_720),
        (846, 0, 8_486_658_679_478_909_720),
        (846, 2000, 8_486_658_679_478_909_720),
        (846, 20_000, 8_486_658_679_478_909_720),
        (844, 72_196, 9_022_718_646_405_869_464),
    ],
    [
        (6, 0, 8_135_150_278_938_977_358),
        (6, 0, 8_135_150_278_938_977_358),
        (6, 520, 8_135_150_278_938_977_358),
        (6, 520, 8_135_150_278_938_977_358),
        (6, 520, 8_135_150_278_938_977_358),
    ],
    [
        (701, 0, 9_685_614_482_209_514_894),
        (701, 0, 9_685_614_482_209_514_894),
        (701, 2000, 9_685_614_482_209_514_894),
        (701, 20_000, 9_685_614_482_209_514_894),
        (699, 85_972, 8_492_467_674_540_100_500),
    ],
    [
        (376, 0, 4_074_211_167_159_892_131),
        (376, 0, 4_074_211_167_159_892_131),
        (376, 2000, 4_074_211_167_159_892_131),
        (362, 20_000, 4_074_211_167_159_892_131),
        (362, 491_829, 4_074_211_167_159_892_131),
    ],
    [
        (116, 0, 5_208_709_242_551_915_680),
        (116, 0, 5_208_709_242_551_915_680),
        (116, 2000, 5_208_709_242_551_915_680),
        (116, 20_000, 5_208_709_242_551_915_680),
        (116, 56_558, 5_208_709_242_551_915_680),
    ],
    [
        (58, 0, 15_376_913_135_590_441_386),
        (58, 0, 15_376_913_135_590_441_386),
        (58, 2000, 15_376_913_135_590_441_386),
        (58, 20_000, 15_376_913_135_590_441_386),
        (58, 55_124, 15_376_913_135_590_441_386),
    ],
];

#[test]
fn encoding_sizes_and_work_are_pinned() {
    for kind in 0..16u32 {
        let trees = [2u32, 3, 5, 8, 13, 16, 4, 7, 6, 9, 3, 11, 5, 14, 2, 10][kind as usize];
        let len = [
            64usize, 128, 256, 192, 640, 320, 900, 512, 300, 450, 700, 260, 380, 600, 220, 420,
        ][kind as usize];
        let map = map_of(kind, len, trees);
        let used = u32::from(*map.iter().max().unwrap()) + 1;
        let got = [
            (CodeEffort::Fast, u64::MAX),
            (CodeEffort::Exact, u64::MAX),
            (CodeEffort::Search, 2_000),
            (CodeEffort::Search, 20_000),
            (CodeEffort::Search, u64::MAX),
        ]
        .map(|(effort, limit)| encode(&map, used, effort, limit));
        assert_eq!(got, PINS[kind as usize], "map kind {kind}");
    }
}
