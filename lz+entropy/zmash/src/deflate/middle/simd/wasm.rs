//! The operations of [`Simd`] in WebAssembly. A table look-up gives 0 for each number from 16 on, like with NEON.
use super::*;
use crate::cpu::Neon;
use crate::mem::*;
use core::arch::wasm32::*;

type V = v128;

#[inline(always)]
fn zipped(x: V, y: V) -> [V; 2] {
    [
        u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(x, y),
        u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(x, y),
    ]
}

/// Which bytes are the same
#[inline(always)]
fn same_16(a: &[u8; 16], b: &[u8; 16]) -> u16 {
    u8x16_bitmask(u8x16_eq(load128(a), load128(b)))
}

/// The least of 8 numbers
#[inline(always)]
fn least(x: V) -> u16 {
    let x = u16x8_min(x, u64x2_shuffle::<1, 0>(x, x));
    let x = u16x8_min(x, u32x4_shuffle::<1, 0, 3, 2>(x, x));
    u16x8_extract_lane::<0>(u16x8_min(x, u16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(x, x)))
}

implement! { Neon = "simd128", 16, V;
fn load(from: &List<u8>, at: usize) -> V { load128::<[u8; 16]>(part(from, at)) }
fn store(to: &mut List<u8>, at: usize, v: V) { store128::<[u8; 16]>(part_mut(to, at), v) }
fn load_16(from: &List<u16>, at: usize) -> [V; 2] {
    let from = part::<_, 16>(from, at).as_chunks::<8>().0;
    [load128(&from[0]), load128(&from[1])]
}
fn store_16(to: &mut List<u16>, at: usize, v: [V; 2]) {
    let to = part_mut::<_, 16>(to, at).as_chunks_mut::<8>().0;
    store128(&mut to[0], v[0]);
    store128(&mut to[1], v[1]);
}
fn row(from: &Row, part: usize) -> V { load128(&from.as_chunks::<16>().0[part % 2]) }
fn set_row(to: &mut Row, part: usize, v: V) { store128(&mut to.as_chunks_mut::<16>().0[part % 2], v) }
fn all(x: u8) -> V { u8x16_splat(x) }
fn all_16(x: u16) -> V { u16x8_splat(x) }
fn numbers() -> V { u16x8(0, 1, 2, 3, 4, 5, 6, 7) }
fn load_bytes(from: &Bytes, at: usize) -> V { load128::<[u8; 16]>(bytes_part(from, at)) }
fn store_bytes(to: &mut Bytes, at: usize, v: V) { store128::<[u8; 16]>(bytes_part_mut(to, at), v) }
fn and(x: V, y: V) -> V { v128_and(x, y) }
fn or(x: V, y: V) -> V { v128_or(x, y) }
fn without(x: V, y: V) -> V { v128_andnot(x, y) }
fn unless(mask: V, x: V) -> V { v128_andnot(x, mask) }
fn choose(mask: V, x: V, y: V) -> V { v128_bitselect(x, y, mask) }
fn max(x: V, y: V) -> V { u8x16_max(x, y) }
fn table(x: &[u8; 16]) -> V { load128(x) }
fn look_up_16(table: V, x: V) -> V { u8x16_swizzle(table, x) }
fn add(x: V, y: V) -> V { u8x16_add(x, y) }
fn plus(x: V, y: V) -> V { u8x16_add_sat(x, y) }
fn minus(x: V, y: V) -> V { u8x16_sub_sat(x, y) }
fn above(x: V, y: V) -> V { i8x16_gt(x, y) }
fn equal(x: V, y: V) -> V { u8x16_eq(x, y) }
fn add_16(x: V, y: V) -> V { u16x8_add(x, y) }
fn sub_16(x: V, y: V) -> V { u16x8_sub(x, y) }
fn equal_16(x: V, y: V) -> V { u16x8_eq(x, y) }
fn times_16(x: V, y: V) -> V { u16x8_mul(x, y) }
fn shifted_16(x: V, by: u32) -> V { u16x8_shr(x, by) }
fn times_32(x: V) -> V { u16x8_shl(x, 5) }
fn top_3(x: V) -> V { u8x16_shr(x, 5) }
fn negative(x: V) -> V { i8x16_lt(x, u8x16_splat(0)) }
fn if_small_16(x: V, by: V) -> V { v128_andnot(x, i16x8_shr(by, 15)) }
fn behind(before: V, x: V) -> V {
    u8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(before, x)
}
fn fours(x: &Fours, at: usize) -> [V; 2] {
    let x = x.as_chunks::<4>().0[at / 16 % (PIECE / 16)].as_chunks::<2>().0;
    [load128(&x[0]), load128(&x[1])]
}
fn packed(x: [V; 2]) -> [V; 2] {
    [
        u8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(x[0], x[1]),
        u8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(x[0], x[1]),
    ]
}
fn in_order(x: V) -> V { x }
fn twice(x: V) -> [V; 2] { zipped(x, x) }
fn low_ones(x: V) -> V { i8x16_popcnt(v128_andnot(x, u8x16_add(x, u8x16_splat(1)))) }
fn symbols(offsets: [V; 2]) -> V {
    // As a float, twice the number plus 1 has the symbol in its highest bits: the exponent, and one bit of the mantissa.
    let [x, y] = offsets.map(|x| {
        let twice = [u32x4_extend_low_u16x8(x), u32x4_extend_high_u16x8(x)].map(|x| u32x4_add(u32x4_add(x, x), u32x4_splat(1)));
        let [low, high] = twice.map(|x| u32x4_shr(f32x4_convert_i32x4(x), 22));
        u16x8_sub(i16x8_narrow_i32x4(low, high), u16x8_splat(2 * 128))
    });
    // For 0, that's less than 0.
    u8x16_narrow_i16x8(x, y)
}
fn look_up_32(table: &[u8; 32], x: V) -> V {
    let table = table.as_chunks::<16>().0;
    v128_or(u8x16_swizzle(load128(&table[0]), x), u8x16_swizzle(load128(&table[1]), u8x16_sub(x, u8x16_splat(16))))
}
fn bits(x: [V; 4]) -> u64 {
    let [a, b, c, d] = x.map(|x| u8x16_bitmask(x) as u32);
    (a | b << 16) as u64 | ((c | d << 16) as u64) << 32
}
fn same(a: [&[u8; 16]; 4], b: [&[u8; 16]; 4]) -> u64 {
    let one = |i: usize| same_16(a[i], b[i]) as u32;
    (one(0) | one(1) << 16) as u64 | ((one(2) | one(3) << 16) as u64) << 32
}
fn same_32(a: &[u8; 32], b: &[u8; 32]) -> u32 {
    let (a, b) = (a.as_chunks().0, b.as_chunks().0);
    same_16(&a[0], &b[0]) as u32 | (same_16(&a[1], &b[1]) as u32) << 16
}
fn look_up(table: [V; 8], x: V) -> V {
    // Each part of the table gives 0 for the numbers of the others.
    let mut i = v128_and(x, u8x16_splat(127));
    let mut both = u8x16_splat(0);
    for part in table {
        both = v128_or(both, u8x16_swizzle(part, i));
        i = u8x16_sub(i, u8x16_splat(16));
    }
    v128_bitselect(u8x16_shr(both, 4), v128_and(both, u8x16_splat(15)), i8x16_lt(x, u8x16_splat(0)))
}
fn turned(from: &Turned, part: usize, row: usize, tile: usize) -> V { load128(&from[part % 2][row][tile]) }
fn set_turned(to: &mut Turned, part: usize, row: usize, tile: usize, v: V) {
    store128(&mut to[part % 2][row][tile], v)
}
fn tiles(from: &Column, part: usize) -> V { load128(&from[part % 16]) }
fn set_tiles(to: &mut Column, part: usize, v: V) { store128(&mut to[part % 16], v) }
fn mixed(x: V, y: V) -> [V; 2] { zipped(x, y) }
fn row_16(from: &[u16; 16], part: usize) -> V { load128(&from.as_chunks::<8>().0[part % 2]) }
fn plus_16(x: V, y: V) -> V { u16x8_add_sat(x, y) }
fn push(table: &mut Table, down: u32, hash: &[u32; 4], first: u32) -> [u16; 4] {
    let mut by = [0; 4];
    for (k, by) in by.iter_mut().enumerate() {
        let set = set_of(table, down, hash[k]);
        let (old, new) = (load128(set), u32x4_splat((hash[k] << PLACE).wrapping_add(first).wrapping_add(k as u32)));
        store128(set, u32x4_shuffle::<0, 4, 5, 6>(new, old));
        let all = u32x4_sub(new, old);
        let all = u32x4_min(all, u32x4_shuffle::<2, 3, 0, 1>(all, all));
        let least = u32x4_extract_lane::<0>(u32x4_min(all, u32x4_shuffle::<1, 0, 3, 2>(all, all)));
        *by = least.wrapping_sub(1).min(0xffff) as u16;
    }
    by
}
fn prices(table: &[u8; 32], x: &[u8; 16]) -> [V; 2] {
    let x = Neon::get().look_up_32(table, load128(x));
    [u16x8_shl(u16x8_extend_low_u8x16(x), 4), u16x8_shl(u16x8_extend_high_u8x16(x), 4)]
}
fn one_16(x: u16) -> V { u16x8_splat(x) }
fn least_16(x: [V; 2]) -> u16 { least(u16x8_min(x[0], x[1])) }
fn pushed_16(x: [V; 2], one: V) -> [V; 2] {
    let pushed = |x, y| u8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(x, y);
    [pushed(one, x[0]), pushed(x[0], x[1])]
}
}
