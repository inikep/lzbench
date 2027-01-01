//! Fixed-point logistic helpers, integer-only and bit-exact.
//!
//! Logistic squash/stretch convention inspired by Matt Mahoney's ZPAQ (Public Domain);
//! 129-knot SQ table independently computed.

const SQ: [u16; 129] = [
    22, 25, 28, 32, 36, 41, 47, 53, 60, 68, 77, 87, 98, 111, 126, 143, 162, 184, 208, 236, 267,
    302, 342, 387, 439, 497, 562, 636, 720, 815, 922, 1042, 1179, 1333, 1506, 1701, 1921, 2168,
    2446, 2758, 3108, 3500, 3938, 4427, 4971, 5577, 6249, 6992, 7812, 8714, 9702, 10782, 11955,
    13226, 14595, 16062, 17625, 19282, 21025, 22849, 24743, 26695, 28693, 30723, 32768, 34813,
    36843, 38841, 40793, 42687, 44511, 46254, 47911, 49474, 50941, 52310, 53581, 54754, 55834,
    56822, 57724, 58544, 59287, 59959, 60565, 61109, 61598, 62036, 62428, 62778, 63090, 63368,
    63615, 63835, 64030, 64203, 64357, 64494, 64614, 64721, 64816, 64900, 64974, 65039, 65097,
    65149, 65194, 65234, 65269, 65300, 65328, 65352, 65374, 65393, 65410, 65425, 65438, 65449,
    65459, 65468, 65476, 65483, 65489, 65495, 65500, 65504, 65508, 65511, 65514,
];

const fn build_squash16() -> [u16; 4096] {
    let mut t = [0u16; 4096];
    let mut x = 0usize;
    while x < 4096 {
        let i = x >> 5;
        let w = x & 31;
        t[x] = ((SQ[i] as u32 * (32 - w) as u32 + SQ[i + 1] as u32 * w as u32 + 16) >> 5) as u16;
        x += 1;
    }
    t
}

const fn build_stretch(sq: &[u16; 4096]) -> [i16; 4096] {
    let mut t = [0i16; 4096];
    let mut pi = 0usize;
    let mut d = -2047i32;
    while d <= 2047 {
        let v = (sq[(d + 2048) as usize] >> 4) as usize;
        let mut i = pi;
        while i <= v {
            t[i] = d as i16;
            i += 1;
        }
        pi = v + 1;
        d += 1;
    }
    let mut i = pi;
    while i < 4096 {
        t[i] = 2047;
        i += 1;
    }
    t
}

static SQUASH16_T: [u16; 4096] = build_squash16();
static STRETCH_T: [i16; 4096] = build_stretch(&SQUASH16_T);

/// The probability, out of 65536, whose logit `ln(p / (1 - p))` is `d / 256`. `d` is clamped to
/// `-2047..=2047`.
#[inline(always)]
pub fn squash16(d: i32) -> i32 {
    // After the clamp the index is in 1..=4095, so the bounds check is elided.
    SQUASH16_T[(d.clamp(-2047, 2047) + 2048) as usize] as i32
}

/// [`squash16`] out of 4096.
#[inline(always)]
pub fn squash(d: i32) -> i32 {
    squash16(d) >> 4
}

/// Inverse of [`squash`]: the lowest `d` with `squash(d) >= p`, or 2047 when there is none.
/// `p` is a 12-bit probability (`0..4096`); it is masked to 12 bits so the lookup
/// is statically in bounds.
#[inline(always)]
pub fn stretch(p: i32) -> i32 {
    STRETCH_T[(p as usize) & 4095] as i32
}

/// Golden-ratio Fibonacci hash (Donald Knuth, TAOCP Vol. 3).
#[inline(always)]
pub fn hash64(x: u64, bits: i32) -> u32 {
    (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - bits)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_and_stretch_preserve_probability_thresholds() {
        assert_eq!(squash(0), 2048);
        assert_eq!(stretch(2048), 0);
        assert_eq!(squash(i32::MIN), squash(-2047));
        assert_eq!(squash(i32::MAX), squash(2047));
        assert_eq!(stretch(-1), stretch(4095));
        assert_eq!(stretch(4096), stretch(0));

        for d in -2047..2047 {
            assert!(squash(d) <= squash(d + 1));
        }
        for p in 0..4096 {
            let d = stretch(p);
            if p > squash(2047) {
                assert_eq!(d, 2047);
            } else {
                assert!(squash(d) >= p);
                if d > -2047 {
                    assert!(squash(d - 1) < p);
                }
            }
        }
    }
}
