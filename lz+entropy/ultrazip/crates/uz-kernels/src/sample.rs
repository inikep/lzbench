//! Samples of positions that their content picks: both copies of a string are in, or both are out.

/// Bytes at a position that pick it.
pub const PICKED_BY: usize = 8;

/// Odd, and near `2^64` over the golden ratio (Knuth's multiplicative hashing).
const MUL: u64 = 0x9E37_79B9_7F4A_7C15;

/// Whether the top `rate` bits of the hash of these bytes say 1. A run of zeros has 0 there.
#[inline(always)]
fn picks(bytes: [u8; PICKED_BY], rate: u32) -> bool {
    u64::from_le_bytes(bytes).wrapping_mul(MUL) >> (64 - rate) == 1
}

/// Calls `found` with each position of `data` that its [`PICKED_BY`] bytes pick, in order: about
/// one in `1 << rate`. `rate` is 1 to 32.
pub fn content_picks(data: &[u8], rate: u32, mut found: impl FnMut(usize)) {
    assert!((1..=32).contains(&rate));
    let mut at = 0;
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        at = unsafe { picks_avx2(data, rate, &mut found) };
    }
    while let Some(&bytes) = data[at..].first_chunk() {
        if picks(bytes, rate) {
            found(at);
        }
        at += 1;
    }
}

/// [`content_picks`] for the positions up to the one it returns.
///
/// The upper half of the product is all it takes: that of the lower halves, and the lower halves of
/// the two mixed products, which are the lower and the upper four bytes of a position times one half
/// of the factor each.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn picks_avx2(data: &[u8], rate: u32, found: &mut impl FnMut(usize)) -> usize {
    use core::arch::x86_64::*;
    /// Positions at a time: their bytes lie in 16.
    const LANES: usize = 8;

    // The four bytes at the first eight positions, and at those four further on.
    let lower = _mm256_setr_epi8(
        0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6, 4, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10,
    );
    let upper = _mm256_add_epi8(lower, _mm256_set1_epi8(4));
    let mul_lower = _mm256_set1_epi32(MUL as u32 as i32);
    let mul_upper = _mm256_set1_epi32((MUL >> 32) as i32);
    let shift = _mm_cvtsi32_si128(32 - rate as i32);
    let one = _mm256_set1_epi32(1);
    let mut at = 0;
    while let Some(bytes) = data.get(at..at + 16) {
        // SAFETY: `bytes` has 16 bytes, and the load needs no alignment.
        let bytes = _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) });
        let (low, high) = (_mm256_shuffle_epi8(bytes, lower), _mm256_shuffle_epi8(bytes, upper));
        let even = _mm256_srli_epi64::<32>(_mm256_mul_epu32(low, mul_lower));
        let odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(low), mul_lower);
        let carried = _mm256_blend_epi32::<0b1010_1010>(even, odd);
        let mixed = _mm256_add_epi32(_mm256_mullo_epi32(low, mul_upper), _mm256_mullo_epi32(high, mul_lower));
        let top = _mm256_srl_epi32(_mm256_add_epi32(carried, mixed), shift);
        let mut hits = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(top, one))) as u32;
        while hits != 0 {
            found(at + hits.trailing_zeros() as usize);
            hits &= hits - 1;
        }
        at += LANES;
    }
    at
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels agree on every position, at any rate, length and alignment.
    #[test]
    fn all_kernels_pick_the_same_positions() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut bytes: Vec<u8> = (0..60_000)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 56) as u8
            })
            .collect();
        bytes[20_000..30_000].fill(0);
        bytes.copy_within(0..10_000, 40_000);
        for rate in [1, 2, 6, 9, 15, 32] {
            for (from, len) in [(0, bytes.len()), (1, 9_999), (3, 47), (5, 16), (7, 15), (9, 8), (2, 7), (4, 0)] {
                let data = &bytes[from..from + len];
                let want: Vec<usize> = data
                    .windows(PICKED_BY)
                    .enumerate()
                    .filter(|(_, bytes)| picks((*bytes).try_into().unwrap(), rate))
                    .map(|(at, _)| at)
                    .collect();
                let mut got = Vec::new();
                content_picks(data, rate, |at| got.push(at));
                assert_eq!(got, want, "rate {rate}, {len} bytes from {from}");
                if rate == 6 && len == bytes.len() {
                    // Both copies are in or out, and the zeros are out.
                    assert!((500..1_200).contains(&got.len()), "{}", got.len());
                    assert!(got.iter().all(|&at| !(20_000..29_990).contains(&at)));
                    let copy = |from: usize| got.iter().filter_map(move |at| at.checked_sub(from).filter(|&at| at < 9_990));
                    assert!(copy(0).eq(copy(40_000)));
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn a_rate_of_nothing_is_refused() {
        content_picks(&[0; 64], 0, |_| {});
    }
}
