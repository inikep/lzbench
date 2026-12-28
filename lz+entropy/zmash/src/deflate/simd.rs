//! Help for loops that the compiler turns into SIMD code, and the only steps for which it doesn't find the best instructions
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
use crate::cpu::Neon;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::cpu::Sse2;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
use crate::mem::*;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
use core::arch::aarch64::*;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use core::arch::x86_64::*;

/// Whether the compiler makes vectors out of a loop that works with floats. It doesn't for 32-bit ARM, whose vectors don't
/// follow the standard for floats in every detail. Some other CPUs don't even have floats.
pub(super) const VECTORS: bool = cfg!(any(
    target_feature = "sse2",
    target_feature = "simd128",
    all(target_feature = "neon", not(target_arch = "arm"))
));

/// For each 16 counts, there is one more behind them: a bit for each count that isn't 0, and one for each that differs from the next
/// one by more than [`NEAR`]
#[inline(always)]
pub(super) fn masks(counts: &[u32], used: &mut [[u16; 2]], far: &mut [[u16; 2]]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    return masks_sse2(Sse2::get(), counts, used, far);
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    return masks_neon(Neon::get(), counts, used, far);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
    )))]
    masks_in(counts, used, far, |counts| {
        counts.array_windows().rev().fold([0; 2], |[used, far], &[count, next]| {
            [used << 1 | (count != 0) as u16, far << 1 | (count.abs_diff(next) > NEAR as u32) as u16]
        })
    });
}
/// How far apart two counts of the same thing can easily be by chance
pub(crate) const NEAR: u8 = 5;

#[inline(always)]
fn masks_in(counts: &[u32], used: &mut [[u16; 2]], far: &mut [[u16; 2]], masks: impl Fn(&[u32; 17]) -> [u16; 2]) {
    let mut rest = counts;
    for (used, far) in used.as_flattened_mut().iter_mut().zip(far.as_flattened_mut()) {
        let Some(group) = rest.first_chunk() else { break };
        [*used, *far] = masks(group);
        rest = &rest[16..];
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Sse2 = "sse2";
fn masks_sse2(counts: &[u32], used: &mut [[u16; 2]], far: &mut [[u16; 2]]) {
    masks_in(counts, used, far, |counts| {
        let load = |i: usize| load128(counts[i..].first_chunk::<4>().unwrap());
        let eight = |i: usize| _mm_packs_epi32(load(i), load(i + 4));
        let others = |a, b| !_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_packs_epi16(a, b), _mm_setzero_si128())) as u16;
        let far = |i: usize| {
            let differ = |i: usize| _mm_sub_epi32(load(i), load(i + 1));
            let more = _mm_add_epi16(_mm_packs_epi32(differ(i), differ(i + 4)), _mm_set1_epi16(NEAR as i16));
            _mm_subs_epu16(more, _mm_set1_epi16(2 * NEAR as i16))
        };
        [others(eight(0), eight(8)), others(far(0), far(8))]
    });
}}

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
simd_fn! { Neon = "neon";
fn masks_neon(counts: &[u32], used: &mut [[u16; 2]], far: &mut [[u16; 2]]) {
    masks_in(counts, used, far, |counts| {
        let load = |i: usize| load128_32(counts[i..].first_chunk::<4>().unwrap());
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let eight = |i: usize| vqmovn_high_u32(vqmovn_u32(load(i)), load(i + 4));
        let narrow = |a, b| vqmovn_high_u16(vqmovn_u16(a), b);
        let far = |i: usize| {
            let differ = |i: usize| vabdq_u32(load(i), load(i + 1));
            vqmovn_high_u32(vqmovn_u32(differ(i)), differ(i + 4))
        };
        let used = narrow(eight(0), eight(8));
        let far = narrow(far(0), far(8));
        let all = vpaddq_u8(vandq_u8(vtstq_u8(used, used), bits), vandq_u8(vcgtq_u8(far, vdupq_n_u8(NEAR)), bits));
        let all = vpaddq_u8(all, all);
        let all = vreinterpretq_u16_u8(vpaddq_u8(all, all));
        [vgetq_lane_u16::<0>(all), vgetq_lane_u16::<1>(all)]
    });
}}

/// So many literals become tokens at once.
pub(super) const AT_ONCE: usize = 16;

/// Makes a word out of each byte, which gets into its bits from 16 on.
#[inline(always)]
pub(super) fn spread(bytes: &[u8; AT_ONCE], to: &mut [[u8; 4]; AT_ONCE]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    return spread_sse2(Sse2::get(), bytes, to);
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    return spread_neon(Neon::get(), bytes, to);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
    )))]
    for i in 0..AT_ONCE {
        to[i] = ((bytes[i] as u32) << 16).to_le_bytes();
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
simd_fn! { Sse2 = "sse2";
fn spread_sse2(bytes: &[u8; AT_ONCE], to: &mut [[u8; 4]; AT_ONCE]) {
    let ([a, b, c, d], []) = to.as_flattened_mut().as_chunks_mut::<16>() else { unreachable!() };
    let (bytes, zero) = (load128(bytes), _mm_setzero_si128());
    let (low, high) = (_mm_unpacklo_epi8(bytes, zero), _mm_unpackhi_epi8(bytes, zero));
    store128(a, _mm_unpacklo_epi16(zero, low));
    store128(b, _mm_unpackhi_epi16(zero, low));
    store128(c, _mm_unpacklo_epi16(zero, high));
    store128(d, _mm_unpackhi_epi16(zero, high));
}}

/// The same as [`spread`], for functions that need these instructions anyway
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn spread_avx2(bytes: &[u8; AT_ONCE], to: &mut [[u8; 4]; AT_ONCE]) {
    for (bytes, to) in bytes.as_chunks::<8>().0.iter().zip(to.as_flattened_mut().as_chunks_mut::<32>().0) {
        let bytes = _mm_cvtsi64_si128(i64::from_le_bytes(*bytes));
        store256(to, _mm256_slli_epi32::<16>(_mm256_cvtepu8_epi32(bytes)));
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
simd_fn! { Neon = "neon";
fn spread_neon(bytes: &[u8; AT_ONCE], to: &mut [[u8; 4]; AT_ONCE]) {
    let ([a, b, c, d], []) = to.as_flattened_mut().as_chunks_mut::<16>() else { unreachable!() };
    let (bytes, zero) = (load128(bytes), vdupq_n_u16(0));
    let (low, high) = (vmovl_u8(vget_low_u8(bytes)), vmovl_high_u8(bytes));
    store128_16(a, vzip1q_u16(zero, low));
    store128_16(b, vzip2q_u16(zero, low));
    store128_16(c, vzip1q_u16(zero, high));
    store128_16(d, vzip2q_u16(zero, high));
}}

#[cfg(test)]
#[test]
fn masks_of_large_counts() {
    let mut r = super::tests::Random::new(1);
    for _ in 0..if cfg!(miri) { 20 } else { 20_000 } {
        // Around 0, 2^15, 2^16 and larger numbers
        let middle = [0, 1 << 15, 1 << 16, 1 << 20, (1 << 24) - 20][r.below(5)];
        let counts: [u32; 33] = core::array::from_fn(|_| match r.below(8) {
            0 => 0,
            1 => r.below(1 << 24) as u32,
            2 => r.below(1 << 17) as u32,
            _ => (middle + r.below(16)) as u32,
        });
        let (mut used, mut far) = ([[0; 2]; 1], [[0; 2]; 1]);
        masks(&counts, &mut used, &mut far);
        for i in 0..32 {
            assert_eq!(used[0][i / 16] >> (i % 16) & 1 != 0, counts[i] != 0, "{i} {counts:?}");
            assert_eq!(
                far[0][i / 16] >> (i % 16) & 1 != 0,
                counts[i].abs_diff(counts[i + 1]) > NEAR as u32,
                "{i} {counts:?}"
            );
        }
    }
}
