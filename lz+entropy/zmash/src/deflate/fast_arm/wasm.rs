//! What [`neon`](super::neon) takes from NEON, made of WebAssembly's instructions. Vectors have no type of their own there. What has 64
//! bits is in the lower half of one, and the upper half can have anything.
#![allow(non_camel_case_types)]
use core::arch::wasm32::*;

pub(super) type uint8x16_t = v128;
pub(super) type uint16x8_t = v128;
pub(super) type uint32x4_t = v128;
#[derive(Clone, Copy)]
pub(super) struct uint8x16x2_t(pub(super) v128, pub(super) v128);

/// Functions that WebAssembly has under another name
macro_rules! same {
    ($($($name:ident)* = $of:ident;)*) => { $($(
        #[inline(always)]
        pub(super) fn $name(a: v128, b: v128) -> v128 { $of(a, b) }
    )*)* };
}
same! {
    vaddq_u8 = u8x16_add; vaddq_u16 = u16x8_add; vaddq_u32 = u32x4_add;
    vsubq_u8 = u8x16_sub; vsubq_u16 vsub_u16 = u16x8_sub; vsubq_u32 = u32x4_sub;
    vqaddq_u8 = u8x16_add_sat; vqsubq_u8 = u8x16_sub_sat; vqsubq_u16 = u16x8_sub_sat;
    vmaxq_u8 = u8x16_max; vmaxq_u16 = u16x8_max; vminq_u8 = u8x16_min; vminq_u16 vmin_u16 = u16x8_min;
    vmulq_u32 = u32x4_mul; vmull_u8 = u16x8_extmul_low_u8x16;
    vandq_u8 vandq_u16 = v128_and; vorrq_u8 = v128_or; vbicq_u8 vbicq_u16 = v128_andnot;
    vceqq_u8 = u8x16_eq; vceqq_u16 = u16x8_eq; vcgtq_u8 = u8x16_gt; vcgtq_u16 = u16x8_gt; vcgtq_s8 = i8x16_gt;
    vqtbl1q_u8 = u8x16_swizzle;
    vqmovn_high_u32 = u16x8_narrow_i32x4;
}
/// Functions that only change the type. The last one leaves its work to `vqmovn_high_u32`, which always follows. There, numbers from
/// 2^31 on become 0 instead of 65535, and an offset is less than that by 1, so neither of them is one.
macro_rules! nothing {
    ($($name:ident)*) => { $(
        #[inline(always)]
        pub(super) fn $name(x: v128) -> v128 { x }
    )* };
}
nothing! {
    vreinterpretq_u8_u16 vreinterpretq_u8_u32 vreinterpretq_u16_u8 vreinterpretq_u16_u32 vreinterpretq_u32_u8 vreinterpretq_u32_s32
    vreinterpretq_s8_u8 vreinterpretq_s16_u16 vreinterpretq_s32_u32 vreinterpret_u8_u16 vreinterpret_u16_u8
    vget_low_u8 vget_low_u16 vget_low_s16 vqmovn_u32
}

#[inline(always)]
pub(super) fn vdupq_n_u8(x: u8) -> v128 {
    u8x16_splat(x)
}
#[inline(always)]
pub(super) fn vsetq_lane_u8<const N: i32>(x: u8, v: v128) -> v128 {
    const { assert!(N == 15) };
    u8x16_replace_lane::<15>(v, x)
}
#[inline(always)]
pub(super) fn vdup_n_u8(x: u8) -> v128 {
    u8x16_splat(x)
}
#[inline(always)]
pub(super) fn vdupq_n_u16(x: u16) -> v128 {
    u16x8_splat(x)
}
#[inline(always)]
pub(super) fn vdup_n_u16(x: u16) -> v128 {
    u16x8_splat(x)
}
#[inline(always)]
pub(super) fn vdupq_n_u32(x: u32) -> v128 {
    u32x4_splat(x)
}
#[inline(always)]
pub(super) fn vdupq_laneq_u16<const N: usize>(x: v128) -> v128 {
    const { assert!(N == 7) };
    u16x8_shuffle::<7, 7, 7, 7, 7, 7, 7, 7>(x, x)
}
#[inline(always)]
pub(super) fn vget_high_u8(x: v128) -> v128 {
    u64x2_shuffle::<1, 1>(x, x)
}

#[inline(always)]
pub(super) fn vbslq_u8(mask: v128, a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, mask)
}
#[inline(always)]
pub(super) fn vbslq_u16(mask: v128, a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, mask)
}
#[inline(always)]
pub(super) fn vbsl_u8(mask: v128, a: v128, b: v128) -> v128 {
    v128_bitselect(a, b, mask)
}
#[inline(always)]
pub(super) fn vcgezq_s16(x: v128) -> v128 {
    i16x8_ge(x, u16x8_splat(0))
}

#[inline(always)]
pub(super) fn vuzp1q_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b)
}
#[inline(always)]
pub(super) fn vuzp2q_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b)
}
#[inline(always)]
pub(super) fn vzip1q_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)
}
#[inline(always)]
pub(super) fn vzip2q_u8(a: v128, b: v128) -> v128 {
    u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b)
}
#[inline(always)]
pub(super) fn vuzp2q_u16(a: v128, b: v128) -> v128 {
    u16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(a, b)
}
#[inline(always)]
pub(super) fn vextq_u16<const N: usize>(a: v128, b: v128) -> v128 {
    const { assert!(N == 4 || N == 6 || N == 7) };
    match N {
        4 => u16x8_shuffle::<4, 5, 6, 7, 8, 9, 10, 11>(a, b),
        6 => u16x8_shuffle::<6, 7, 8, 9, 10, 11, 12, 13>(a, b),
        _ => u16x8_shuffle::<7, 8, 9, 10, 11, 12, 13, 14>(a, b),
    }
}
#[inline(always)]
pub(super) fn vext_u16<const N: usize>(a: v128, b: v128) -> v128 {
    const { assert!(N == 3) };
    u16x8_shuffle::<3, 8, 9, 10, 3, 8, 9, 10>(a, b)
}
#[inline(always)]
pub(super) fn vqtbl2q_u8(table: uint8x16x2_t, i: v128) -> v128 {
    v128_or(u8x16_swizzle(table.0, i), u8x16_swizzle(table.1, u8x16_sub(i, u8x16_splat(16))))
}

#[inline(always)]
pub(super) fn vshrq_n_u8<const N: u32>(x: v128) -> v128 {
    u8x16_shr(x, N)
}
#[inline(always)]
pub(super) fn vshr_n_u8<const N: u32>(x: v128) -> v128 {
    u8x16_shr(x, N)
}
#[inline(always)]
pub(super) fn vshlq_n_u8<const N: u32>(x: v128) -> v128 {
    u8x16_shl(x, N)
}
/// The same, but what doesn't fit becomes 255.
#[inline(always)]
pub(super) fn vqshlq_n_u8<const N: u32>(x: v128) -> v128 {
    (0..N).fold(x, |x, _| u8x16_add_sat(x, x))
}
#[inline(always)]
pub(super) fn vshrq_n_u16<const N: u32>(x: v128) -> v128 {
    u16x8_shr(x, N)
}
#[inline(always)]
pub(super) fn vsliq_n_u32<const N: i32>(low: v128, high: v128) -> v128 {
    v128_bitselect(low, u32x4_shl(high, N as u32), u32x4_splat((1 << N) - 1))
}
#[inline(always)]
pub(super) fn vsliq_n_u8<const N: i32>(low: v128, high: v128) -> v128 {
    v128_bitselect(low, u8x16_shl(high, N as u32), u8x16_splat((1 << N) - 1))
}

#[inline(always)]
pub(super) fn vmulq_u8(a: v128, b: v128) -> v128 {
    vuzp1q_u8(u16x8_extmul_low_u8x16(a, b), u16x8_extmul_high_u8x16(a, b))
}
#[inline(always)]
pub(super) fn vmul_u8(a: v128, b: v128) -> v128 {
    vmulq_u8(a, b)
}
#[inline(always)]
pub(super) fn vmovl_u8(x: v128) -> v128 {
    u16x8_extend_low_u8x16(x)
}
#[inline(always)]
pub(super) fn vmlaq_u8(sum: v128, a: v128, b: v128) -> v128 {
    u8x16_add(sum, vmulq_u8(a, b))
}
#[inline(always)]
pub(super) fn vmla_u16(sum: v128, a: v128, b: v128) -> v128 {
    u16x8_add(sum, u16x8_mul(a, b))
}
#[inline(always)]
pub(super) fn vaddw_u16(a: v128, b: v128) -> v128 {
    u32x4_add(a, u32x4_extend_low_u16x8(b))
}
#[inline(always)]
pub(super) fn vaddw_high_u16(a: v128, b: v128) -> v128 {
    u32x4_add(a, u32x4_extend_high_u16x8(b))
}
#[inline(always)]
pub(super) fn vsubw_s16(a: v128, b: v128) -> v128 {
    u32x4_sub(a, i32x4_extend_low_i16x8(b))
}
#[inline(always)]
pub(super) fn vsubw_high_s16(a: v128, b: v128) -> v128 {
    u32x4_sub(a, i32x4_extend_high_i16x8(b))
}

#[inline(always)]
pub(super) fn vpminq_u8(a: v128, b: v128) -> v128 {
    u8x16_min(vuzp1q_u8(a, b), vuzp2q_u8(a, b))
}
#[inline(always)]
pub(super) fn vpmin_u8(a: v128, b: v128) -> v128 {
    let both = u64x2_shuffle::<0, 2>(a, b);
    vpminq_u8(both, both)
}
#[inline(always)]
pub(super) fn vminvq_u8(x: v128) -> u8 {
    let x = vpminq_u8(x, x);
    let [a, b, c, d] = u32x4_extract_lane::<0>(vpminq_u8(x, x)).to_le_bytes();
    a.min(b).min(c.min(d))
}
/// The number of zeros in front of the highest one in each byte
#[inline(always)]
pub(super) fn vclz_u8(x: v128) -> v128 {
    let zeros = u8x16(4, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    let high = u8x16_shr(x, 4);
    let low = u8x16_swizzle(zeros, v128_and(x, u8x16_splat(15)));
    u8x16_add(u8x16_swizzle(zeros, high), v128_and(low, u8x16_eq(high, u8x16_splat(0))))
}

/// The bits of those that are all ones, and in the upper byte, how many there are
#[inline(always)]
pub(super) fn bits(v: v128) -> usize {
    let mask = u16x8_bitmask(v) as u32;
    (mask | mask.count_ones() << 8) as usize
}

/// Turns four columns of 8 numbers into 8 rows, two in each vector, as [`store_row`](crate::mem::store_row) wants them.
#[inline(always)]
pub(super) fn uint16x8x4_t(a: v128, b: v128, c: v128, d: v128) -> [v128; 4] {
    let low = |x, y| u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(x, y);
    let high = |x, y| u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(x, y);
    let first = |x, y| u32x4_shuffle::<0, 4, 1, 5>(x, y);
    let last = |x, y| u32x4_shuffle::<2, 6, 3, 7>(x, y);
    let (x, y, z, w) = (low(a, b), low(c, d), high(a, b), high(c, d));
    [first(x, y), last(x, y), first(z, w), last(z, w)]
}
