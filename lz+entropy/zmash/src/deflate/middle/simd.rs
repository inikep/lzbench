//! Work on a register full of bytes at a time, with AVX2, NEON or WebAssembly's SIMD
//!
//! So each step of the middle levels is written only once, and doesn't depend on what the compiler makes of its loops.
use super::find::{Bytes, Fours, List, PIECE};
use super::path::{Column, Turned};
use super::rows::{PLACE, SETS, Table};
use super::{CHUNK, LANES, Row};
#[allow(unused_imports)]
use super::{no_unrolling, offset_symbol};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use crate::cpu::Avx2;
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::cpu::Neon;

/// What the stages work with. In a build, there is never more than one kind, except for tests, which have loops, too. Where there
/// is none, `middle_plain` stands in.
#[derive(Clone, Copy)]
pub(crate) enum Cpu {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx2(Avx2),
    #[cfg(any(
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    Neon(Neon),
    #[cfg(test)]
    Loops,
}

impl Cpu {
    /// Whether that's one of these on every CPU that this is compiled for, so that nobody needs the code for others. Tests do.
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    pub(crate) const ALWAYS: bool = Avx2::ALWAYS && cfg!(not(test));
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    #[allow(dead_code)]
    pub(crate) const ALWAYS: bool = false;

    /// What this CPU can do
    pub(crate) fn get() -> Option<Cpu> {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        return Avx2::get().map(Cpu::Avx2);
        #[cfg(any(
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        return Some(Cpu::Neon(Neon::get()));
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        None
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl From<Avx2> for Cpu {
    #[inline(always)]
    fn from(cpu: Avx2) -> Cpu {
        Cpu::Avx2(cpu)
    }
}
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl From<Neon> for Cpu {
    #[inline(always)]
    fn from(cpu: Neon) -> Cpu {
        Cpu::Neon(cpu)
    }
}

/// Defines a function for each kind of [`Cpu`]. In its body, the first parameter has the functions of [`Simd`], and `S` is its
/// type.
macro_rules! simd {
    ($(#[$m:meta])* $v:vis fn $name:ident($cpu:ident, $($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments, unused_variables)]
        $v fn $name(cpu: Cpu, $($a: $t),*) $(-> $r)? {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn all<S: Simd>($cpu: S, $($a: $t),*) $(-> $r)? $body
            // The functions for one kind of CPU are never a part of others, which would take registers away from them.
            match cpu {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Cpu::Avx2(cpu) => {
                    simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt", inline(never);
                    fn avx2(cpu: crate::cpu::Avx2, $($a: $t),*) $(-> $r)? {
                        all(cpu, $($a),*)
                    } }
                    avx2(cpu, cpu, $($a),*)
                }
                #[cfg(any(
                    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                ))]
                Cpu::Neon(cpu) => {
                    #[inline(never)]
                    #[allow(clippy::too_many_arguments)]
                    fn neon(cpu: crate::cpu::Neon, $($a: $t),*) $(-> $r)? {
                        all(cpu, $($a),*)
                    }
                    neon(cpu, $($a),*)
                }
                #[cfg(test)]
                Cpu::Loops => all(loops::Loops, $($a),*),
            }
        }
    };
}

zeroable! {
    /// Where some bytes of a list are
    pub(super) struct Places {
        /// A bit for each byte
        masks: [u64; CHUNK / 64],
        pub(super) list: List<u16>,
    }
}

simd! {
    /// Lists where the bytes in front of `end` are that aren't 0, and returns how many there are. `end` is a multiple of 64. It's
    /// fastest if there are seldom more than `few` in 64 of them.
    pub(super) fn places(cpu, bytes: &List<u8>, end: usize, few: usize, to: &mut Places) -> usize {
        let masks = &mut to.masks[..end.min(CHUNK) / 64];
        // All masks are there before the CPU guesses how many bits each one has. Then a wrong guess takes less time.
        for (i, mask) in masks.iter_mut().enumerate() {
            let zeros = core::array::from_fn(|part| cpu.equal(cpu.load(bytes, i * 64 + part * S::N % 64), cpu.all(0)));
            *mask = !cpu.bits(zeros);
        }
        let mut count = 0;
        for (i, &(mut mask)) in masks.iter().enumerate() {
            let all = mask.count_ones() as usize;
            let mut next = || {
                let bit = mask.trailing_zeros();
                mask &= mask.wrapping_sub(1);
                bit
            };
            // How many there are can't be predicted, so it's faster to do this for some that don't exist.
            let list = to.list[count.min(CHUNK)..].first_chunk_mut::<64>().unwrap().as_chunks_mut().0;
            for two in &mut list[..all.max(few).div_ceil(2).min(32)] {
                no_unrolling();
                // One store for two
                let both = (next() + (next() << 16)).wrapping_add(0x40_0040 * i as u32);
                *two = [both as u16, (both >> 16) as u16];
            }
            count += all;
        }
        count.min(CHUNK)
    }
}

const _: () = assert!(LANES == size_of::<Row>());

/// The operations on registers of N bytes. A pair of registers holds N numbers of 16 bits.
pub(super) trait Simd: Copy + Into<Cpu> {
    /// 16 or 32
    const N: usize;
    type V: Copy;
    /// N bytes or numbers of a list from `at` on, which is less than [`CHUNK`]
    fn load(self, from: &List<u8>, at: usize) -> Self::V;
    fn store(self, to: &mut List<u8>, at: usize, v: Self::V);
    fn load_16(self, from: &List<u16>, at: usize) -> [Self::V; 2];
    fn store_16(self, to: &mut List<u16>, at: usize, v: [Self::V; 2]);
    /// A row fills one register, or two.
    fn row(self, from: &Row, part: usize) -> Self::V;
    fn set_row(self, to: &mut Row, part: usize, v: Self::V);
    fn all(self, x: u8) -> Self::V;
    fn all_16(self, x: u16) -> Self::V;
    /// 0, 1, 2 and so on, with 16 bits each
    fn numbers(self) -> Self::V;
    /// N bytes from `at` on, which is less than 2 * [`PIECE`]
    fn load_bytes(self, from: &Bytes, at: usize) -> Self::V;
    fn store_bytes(self, to: &mut Bytes, at: usize, v: Self::V);

    fn and(self, a: Self::V, b: Self::V) -> Self::V;
    fn or(self, a: Self::V, b: Self::V) -> Self::V;
    /// The bits of `a` that `b` doesn't have
    fn without(self, a: Self::V, b: Self::V) -> Self::V;
    /// `x` where the mask is 0, and 0 where it's 255
    fn unless(self, mask: Self::V, x: Self::V) -> Self::V;
    /// `a` where the mask is 255, and `b` where it's 0
    fn choose(self, mask: Self::V, a: Self::V, b: Self::V) -> Self::V;
    fn max(self, a: Self::V, b: Self::V) -> Self::V;
    /// A table of 16 bytes for the next function
    fn table(self, x: &[u8; 16]) -> Self::V;
    /// Replaces each number below 16 by the table's entry for it.
    fn look_up_16(self, table: Self::V, x: Self::V) -> Self::V;
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a + b`, but at most 255
    fn plus(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a - b`, but at least 0
    fn minus(self, a: Self::V, b: Self::V) -> Self::V;
    /// 255 where `a` is larger, and 0 elsewhere. Numbers from 128 on count as negative.
    fn above(self, a: Self::V, b: Self::V) -> Self::V;
    /// 255 where they are the same, and 0 elsewhere
    fn equal(self, a: Self::V, b: Self::V) -> Self::V;
    fn add_16(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub_16(self, a: Self::V, b: Self::V) -> Self::V;
    fn equal_16(self, a: Self::V, b: Self::V) -> Self::V;
    /// The lower 16 bits of `a * b`
    fn times_16(self, a: Self::V, b: Self::V) -> Self::V;
    /// Shifts numbers of 16 bits to the right by up to 15.
    fn shifted_16(self, x: Self::V, by: u32) -> Self::V;
    /// 32 times each byte, which is less than 8
    fn times_32(self, x: Self::V) -> Self::V;
    /// The upper 3 bits of each byte as a number
    fn top_3(self, x: Self::V) -> Self::V;
    /// 255 where the highest bit is set, and 0 elsewhere
    fn negative(self, x: Self::V) -> Self::V;
    /// `x` where `by` is less than 2^15, and 0 elsewhere
    fn if_small_16(self, x: Self::V, by: Self::V) -> Self::V;
    /// The last byte of `before`, and all of `x` but its last one
    fn behind(self, before: Self::V, x: Self::V) -> Self::V;

    /// N numbers from `at` on
    fn fours(self, x: &Fours, at: usize) -> [Self::V; 2];
    /// The lower and the upper bytes of N numbers. They come in an order of their own, which the next two know.
    fn packed(self, x: [Self::V; 2]) -> [Self::V; 2];
    /// From the order of [`packed`](Simd::packed) to the usual one, and back
    fn in_order(self, x: Self::V) -> Self::V;
    /// Turns a mask for bytes, in the order of [`packed`](Simd::packed), into one for numbers of 16 bits.
    fn twice(self, x: Self::V) -> [Self::V; 2];
    /// How many ones each byte has from its lowest bit on, up to the first zero
    fn low_ones(self, x: Self::V) -> Self::V;
    /// The symbols of N offsets, which are given minus 1
    fn symbols(self, offsets: [Self::V; 2]) -> Self::V;
    /// Replaces each number below 32 by the table's entry for it.
    fn look_up_32(self, table: &[u8; 32], x: Self::V) -> Self::V;
    /// One bit for each byte of masks that have 64 bytes together. Large registers don't need the last ones.
    fn bits(self, masks: [Self::V; 4]) -> u64;
    /// Which of the bytes are the same, four times
    fn same(self, a: [&[u8; 16]; 4], b: [&[u8; 16]; 4]) -> u64;
    /// Which of the bytes are the same
    fn same_32(self, a: &[u8; 32], b: &[u8; 32]) -> u32;
    /// Replaces each byte by a number below 16 for it. The table has 128 bytes, and the upper halves are for bytes from 128 on.
    fn look_up(self, table: [Self::V; 8], x: Self::V) -> Self::V;

    /// 16 bytes, or those of both parts in a large register
    fn turned(self, from: &Turned, part: usize, row: usize, tile: usize) -> Self::V;
    fn set_turned(self, to: &mut Turned, part: usize, row: usize, tile: usize, v: Self::V);
    /// N bytes of a column. There are [`ROWS`](super::ROWS) / N such parts.
    fn tiles(self, from: &Column, part: usize) -> Self::V;
    fn set_tiles(self, to: &mut Column, part: usize, v: Self::V);
    /// Mixes the bytes of two registers like cards, each half of a large register alone.
    fn mixed(self, a: Self::V, b: Self::V) -> [Self::V; 2];

    /// A row of 16 numbers fills one register, or two.
    fn row_16(self, from: &[u16; 16], part: usize) -> Self::V;
    /// `a + b`, but at most 65535
    fn plus_16(self, a: Self::V, b: Self::V) -> Self::V;

    /// Puts the entries of four neighbors into their sets, one after the other: each in front of the first three, and the last one gets
    /// lost. Returns the least of the differences to all four that were there - 1, or 65535 for more, or if the same entry was there.
    /// Without its upper [`PLACE`] bits, a hash value is an entry, with the position added. The upper bits, moved down so far, say which
    /// set it is.
    fn push(self, table: &mut Table, down: u32, hash: &[u32; 4], first: u32) -> [u16; 4];
    /// Prices from a table for 16 numbers below 32, times 16. There are 16 numbers of 16 bits in one register, or in two.
    fn prices(self, table: &[u8; 32], x: &[u8; 16]) -> [Self::V; 2];
    /// One number of 16 bits. The others are 0 or the same.
    fn one_16(self, x: u16) -> Self::V;
    /// The least of 16 numbers, in one register or in two
    fn least_16(self, x: [Self::V; 2]) -> u16;
    /// Puts one number in front of 16 others. The last one gets lost.
    fn pushed_16(self, x: [Self::V; 2], one: Self::V) -> [Self::V; 2];
}

/// So many entries of a list from `at` on
#[inline(always)]
fn part<T, const M: usize>(list: &List<T>, at: usize) -> &[T; M] {
    const { assert!(M <= 64) };
    list[at % CHUNK..].first_chunk().unwrap()
}
#[inline(always)]
pub(super) fn part_mut<T, const M: usize>(list: &mut List<T>, at: usize) -> &mut [T; M] {
    const { assert!(M <= 64) };
    list[at % CHUNK..].first_chunk_mut().unwrap()
}

/// The same for the bytes of a piece
#[inline(always)]
fn bytes_part<const M: usize>(bytes: &Bytes, at: usize) -> &[u8; M] {
    const { assert!(M <= 32) };
    bytes[at % (2 * PIECE)..].first_chunk().unwrap()
}
#[inline(always)]
fn bytes_part_mut<const M: usize>(bytes: &mut Bytes, at: usize) -> &mut [u8; M] {
    const { assert!(M <= 32) };
    bytes[at % (2 * PIECE)..].first_chunk_mut().unwrap()
}

/// Where a string with a hash value belongs
#[inline(always)]
pub(super) fn set_of(table: &mut Table, down: u32, hash: u32) -> &mut [u32; 4] {
    // Without `hidden`, the compiler would calculate this for four of them in a vector, and then get them out one by one, which takes
    // Intel's CPUs longer.
    &mut table[(crate::cpu::hidden(hash) >> down) as usize % (64 << SETS)]
}

/// Implements [`Simd`] with functions for the CPUs that a type stands for.
#[allow(unused_macros)]
macro_rules! implement {
    ($cpu:ident = $features:literal, $n:literal, $v:ty; $(fn $name:ident($($a:ident: $t:ty),*) $(-> $r:ty)? $body:block)*) => {
        impl Simd for $cpu {
            const N: usize = $n;
            type V = $v;
            $(
                #[inline(always)]
                fn $name(self, $($a: $t),*) $(-> $r)? {
                    simd_fn! { $cpu = $features; fn inner($($a: $t),*) $(-> $r)? $body }
                    inner(self, $($a),*)
                }
            )*
        }
    };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2 {
    use super::*;
    use crate::cpu::Avx2;
    use crate::mem::*;
    use core::arch::x86_64::*;

    type V = __m256i;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn two<T: Plain>(low: &T, high: &T) -> V {
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(load128(low)), load128(high))
    }
    #[inline]
    #[target_feature(enable = "avx2")]
    fn both(x: [i8; 16]) -> V {
        two(&x, &x)
    }
    /// The lesser one of the numbers 0 and 2 of each, and then of the numbers 1 and 3
    #[inline]
    #[target_feature(enable = "avx2")]
    fn lesser(a: __m128i, b: __m128i) -> __m128i {
        _mm_min_epu32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b))
    }

    // Most instructions work on each half of a register alone. So numbers that are far apart come together in the right order,
    // and neighbors get mixed up.
    implement! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt", 32, V;
    fn load(from: &List<u8>, at: usize) -> V { load256::<[u8; 32]>(part(from, at)) }
    fn store(to: &mut List<u8>, at: usize, v: V) { store256::<[u8; 32]>(part_mut(to, at), v) }
    fn load_16(from: &List<u16>, at: usize) -> [V; 2] {
        let from = part::<_, 32>(from, at).as_chunks::<16>().0;
        [load256(&from[0]), load256(&from[1])]
    }
    fn store_16(to: &mut List<u16>, at: usize, v: [V; 2]) {
        let to = part_mut::<_, 32>(to, at).as_chunks_mut::<16>().0;
        store256(&mut to[0], v[0]);
        store256(&mut to[1], v[1]);
    }
    fn row(from: &Row, _part: usize) -> V { load256(from) }
    fn set_row(to: &mut Row, _part: usize, v: V) { store256(to, v) }
    fn all(x: u8) -> V { _mm256_set1_epi8(x as i8) }
    fn all_16(x: u16) -> V { _mm256_set1_epi16(x as i16) }
    fn numbers() -> V { _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) }
    fn load_bytes(from: &Bytes, at: usize) -> V { load256::<[u8; 32]>(bytes_part(from, at)) }
    fn store_bytes(to: &mut Bytes, at: usize, v: V) { store256::<[u8; 32]>(bytes_part_mut(to, at), v) }
    fn and(a: V, b: V) -> V { _mm256_and_si256(a, b) }
    fn or(a: V, b: V) -> V { _mm256_or_si256(a, b) }
    fn without(a: V, b: V) -> V { _mm256_andnot_si256(b, a) }
    // With `andnot`, the compiler would make a constant of each number that is possible here.
    fn unless(mask: V, x: V) -> V { _mm256_subs_epu8(x, mask) }
    fn choose(mask: V, a: V, b: V) -> V { _mm256_blendv_epi8(b, a, mask) }
    fn max(a: V, b: V) -> V { _mm256_max_epu8(a, b) }
    fn table(x: &[u8; 16]) -> V { two(x, x) }
    fn look_up_16(table: V, x: V) -> V { _mm256_shuffle_epi8(table, x) }
    fn add(a: V, b: V) -> V { _mm256_add_epi8(a, b) }
    fn plus(a: V, b: V) -> V { _mm256_adds_epu8(a, b) }
    fn minus(a: V, b: V) -> V { _mm256_subs_epu8(a, b) }
    fn above(a: V, b: V) -> V { _mm256_cmpgt_epi8(a, b) }
    fn equal(a: V, b: V) -> V { _mm256_cmpeq_epi8(a, b) }
    fn add_16(a: V, b: V) -> V { _mm256_add_epi16(a, b) }
    fn sub_16(a: V, b: V) -> V { _mm256_sub_epi16(a, b) }
    fn equal_16(a: V, b: V) -> V { _mm256_cmpeq_epi16(a, b) }
    fn times_16(a: V, b: V) -> V { _mm256_mullo_epi16(a, b) }
    fn shifted_16(x: V, by: u32) -> V { _mm256_srl_epi16(x, _mm_cvtsi32_si128(by as i32)) }
    fn times_32(x: V) -> V { _mm256_slli_epi16::<5>(x) }
    fn top_3(x: V) -> V { _mm256_and_si256(_mm256_srli_epi16::<5>(x), _mm256_set1_epi8(7)) }
    fn negative(x: V) -> V { _mm256_cmpgt_epi8(_mm256_setzero_si256(), x) }
    fn if_small_16(x: V, by: V) -> V { _mm256_andnot_si256(_mm256_srai_epi16::<15>(by), x) }
    fn behind(before: V, x: V) -> V { _mm256_alignr_epi8::<15>(x, _mm256_permute2x128_si256::<0x21>(before, x)) }
    fn fours(x: &Fours, at: usize) -> [V; 2] {
        let x = x.as_chunks::<8>().0[at / 32 % (PIECE / 32)].as_chunks::<4>().0;
        [load256(&x[0]), load256(&x[1])]
    }
    fn packed(x: [V; 2]) -> [V; 2] {
        let (low, [a, b]) = (_mm256_set1_epi16(255), x);
        [
            _mm256_packus_epi16(_mm256_and_si256(a, low), _mm256_and_si256(b, low)),
            _mm256_packus_epi16(_mm256_srli_epi16::<8>(a), _mm256_srli_epi16::<8>(b)),
        ]
    }
    fn in_order(x: V) -> V { _mm256_permute4x64_epi64::<0xd8>(x) }
    fn twice(x: V) -> [V; 2] { [_mm256_unpacklo_epi8(x, x), _mm256_unpackhi_epi8(x, x)] }
    fn low_ones(x: V) -> V {
        // Without the bits above them, it's how many bits each half has.
        let x = _mm256_andnot_si256(_mm256_sub_epi8(x, _mm256_set1_epi8(-1)), x);
        let (bits, half) = (both([0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4]), _mm256_set1_epi8(15));
        let low = _mm256_shuffle_epi8(bits, _mm256_and_si256(x, half));
        let high = _mm256_shuffle_epi8(bits, _mm256_and_si256(_mm256_srli_epi16::<4>(x), half));
        _mm256_add_epi8(low, high)
    }
    fn symbols(offsets: [V; 2]) -> V {
        let mut out = offsets;
        for i in 0..2 {
            // As with SSE2
            let (x, half) = (offsets[i], _mm256_set1_epi16(-0x8000));
            let low = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpacklo_epi16(half, x)));
            let high = _mm256_castps_si256(_mm256_cvtepi32_ps(_mm256_unpackhi_epi16(half, x)));
            let symbols = _mm256_packs_epi32(_mm256_srli_epi32::<22>(low), _mm256_srli_epi32::<22>(high));
            out[i] = _mm256_sub_epi16(symbols, _mm256_set1_epi16(286));
        }
        // For 65535 and others that are too large, that's 255.
        _mm256_min_epu8(_mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(out[0], out[1])), _mm256_set1_epi8(31))
    }
    fn look_up_32(numbers: &[u8; 32], x: V) -> V {
        let numbers = numbers.as_chunks::<16>().0;
        let (low, high) = (two(&numbers[0], &numbers[0]), two(&numbers[1], &numbers[1]));
        // An index with the highest bit gives 0: each half of the table is only for its numbers.
        let low = _mm256_shuffle_epi8(low, _mm256_add_epi8(x, _mm256_set1_epi8(112)));
        let high = _mm256_shuffle_epi8(high, _mm256_sub_epi8(x, _mm256_set1_epi8(16)));
        _mm256_or_si256(low, high)
    }
    fn bits(x: [V; 4]) -> u64 {
        _mm256_movemask_epi8(x[0]) as u32 as u64 | (_mm256_movemask_epi8(x[1]) as u64) << 32
    }
    fn same(a: [&[u8; 16]; 4], b: [&[u8; 16]; 4]) -> u64 {
        let first = _mm256_cmpeq_epi8(two(a[0], a[1]), two(b[0], b[1]));
        let last = _mm256_cmpeq_epi8(two(a[2], a[3]), two(b[2], b[3]));
        _mm256_movemask_epi8(first) as u32 as u64 | (_mm256_movemask_epi8(last) as u64) << 32
    }
    fn same_32(a: &[u8; 32], b: &[u8; 32]) -> u32 { _mm256_movemask_epi8(_mm256_cmpeq_epi8(load256(a), load256(b))) as u32 }
    fn look_up(table: [V; 8], x: V) -> V {
        // Three bits of a byte say which part of the table is the right one, and the highest one which half of the number there.
        let (low, [a, b, c, d, e, f, g, h]) = (_mm256_set1_epi8(15), table);
        let i = _mm256_and_si256(x, low);
        let choose = |shifted, a, b| _mm256_blendv_epi8(_mm256_shuffle_epi8(a, i), _mm256_shuffle_epi8(b, i), shifted);
        let by_16 = _mm256_slli_epi16::<3>(x);
        let (ab, cd, ef, gh) = (choose(by_16, a, b), choose(by_16, c, d), choose(by_16, e, f), choose(by_16, g, h));
        let by_32 = _mm256_slli_epi16::<2>(x);
        let (first, last) = (_mm256_blendv_epi8(ab, cd, by_32), _mm256_blendv_epi8(ef, gh, by_32));
        let both = _mm256_blendv_epi8(first, last, _mm256_slli_epi16::<1>(x));
        _mm256_and_si256(_mm256_blendv_epi8(both, _mm256_srli_epi16::<4>(both), x), low)
    }
    fn turned(from: &Turned, _part: usize, row: usize, tile: usize) -> V {
        two(&from[0][row][tile], &from[1][row][tile])
    }
    fn set_turned(to: &mut Turned, _part: usize, row: usize, tile: usize, v: V) {
        store128(&mut to[0][row][tile], _mm256_castsi256_si128(v));
        store128(&mut to[1][row][tile], _mm256_extracti128_si256::<1>(v));
    }
    fn tiles(from: &Column, part: usize) -> V { load256(&from.as_flattened().as_chunks::<32>().0[part % 8]) }
    fn set_tiles(to: &mut Column, part: usize, v: V) {
        store256(&mut to.as_flattened_mut().as_chunks_mut::<32>().0[part % 8], v)
    }
    fn mixed(a: V, b: V) -> [V; 2] { [_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)] }
    fn row_16(from: &[u16; 16], _part: usize) -> V { load256(from) }
    fn plus_16(a: V, b: V) -> V { _mm256_adds_epu16(a, b) }
    fn push(table: &mut Table, down: u32, hash: &[u32; 4], first: u32) -> [u16; 4] {
        let places = _mm_add_epi32(_mm_set1_epi32(first as i32), _mm_setr_epi32(0, 1, 2, 3));
        let new = _mm_add_epi32(_mm_slli_epi32::<{ PLACE as i32 }>(load128(hash)), places);
        let new = [
            _mm_shuffle_epi32::<0>(new),
            _mm_shuffle_epi32::<0x55>(new),
            _mm_shuffle_epi32::<0xaa>(new),
            _mm_shuffle_epi32::<0xff>(new),
        ];
        let mut by = new;
        for k in 0..4 {
            let set = set_of(table, down, hash[k]);
            let old = load128(set);
            store128(set, _mm_alignr_epi8::<12>(old, new[k]));
            by[k] = _mm_sub_epi32(new[k], old);
        }
        let (a, b) = (lesser(by[0], by[1]), lesser(by[2], by[3]));
        let least = _mm_add_epi32(_mm_min_epu32(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b)), _mm_set1_epi32(-1));
        let least = _mm_cvtsi128_si64(_mm_packus_epi32(_mm_min_epu32(least, _mm_set1_epi32(0xffff)), least));
        core::array::from_fn(|k| (least >> (16 * k)) as u16)
    }
    fn prices(table: &[u8; 32], x: &[u8; 16]) -> [V; 2] {
        let (table, x) = (table.as_chunks::<16>().0, load128(x));
        // An index with the highest bit gives 0: each half of the table is only for its numbers.
        let low = _mm_shuffle_epi8(load128(&table[0]), _mm_add_epi8(x, _mm_set1_epi8(112)));
        let high = _mm_shuffle_epi8(load128(&table[1]), _mm_sub_epi8(x, _mm_set1_epi8(16)));
        [_mm256_slli_epi16::<4>(_mm256_cvtepu8_epi16(_mm_or_si128(low, high))); 2]
    }
    fn one_16(x: u16) -> V { _mm256_zextsi128_si256(_mm_cvtsi32_si128(x as i32)) }
    fn least_16(x: [V; 2]) -> u16 {
        let both = _mm_min_epu16(_mm256_castsi256_si128(x[0]), _mm256_extracti128_si256::<1>(x[0]));
        _mm_cvtsi128_si32(_mm_minpos_epu16(both)) as u16
    }
    fn pushed_16(x: [V; 2], one: V) -> [V; 2] {
        let before = _mm256_permute2x128_si256::<8>(x[0], x[0]);
        [_mm256_or_si256(_mm256_alignr_epi8::<14>(x[0], before), one); 2]
    }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod neon {
    use super::*;
    use crate::cpu::Neon;
    use crate::mem::*;
    use core::arch::aarch64::*;

    type V = uint8x16_t;

    #[inline]
    #[target_feature(enable = "neon")]
    fn u(x: uint8x16_t) -> uint16x8_t {
        vreinterpretq_u16_u8(x)
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn b(x: uint16x8_t) -> uint8x16_t {
        vreinterpretq_u8_u16(x)
    }
    /// A different bit for each of 8 bytes
    #[inline]
    #[target_feature(enable = "neon")]
    fn weights() -> uint8x16_t {
        vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201))
    }
    implement! { Neon = "neon", 16, V;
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
    fn all(x: u8) -> V { vdupq_n_u8(x) }
    fn all_16(x: u16) -> V { b(vdupq_n_u16(x)) }
    fn numbers() -> V { b(vmovl_u8(vcreate_u8(0x0706_0504_0302_0100))) }
    fn load_bytes(from: &Bytes, at: usize) -> V { load128::<[u8; 16]>(bytes_part(from, at)) }
    fn store_bytes(to: &mut Bytes, at: usize, v: V) { store128::<[u8; 16]>(bytes_part_mut(to, at), v) }
    fn and(x: V, y: V) -> V { vandq_u8(x, y) }
    fn or(x: V, y: V) -> V { vorrq_u8(x, y) }
    fn without(x: V, y: V) -> V { vbicq_u8(x, y) }
    fn unless(mask: V, x: V) -> V { vbicq_u8(x, mask) }
    fn choose(mask: V, x: V, y: V) -> V { vbslq_u8(mask, x, y) }
    fn max(x: V, y: V) -> V { vmaxq_u8(x, y) }
    fn table(x: &[u8; 16]) -> V { load128(x) }
    fn look_up_16(table: V, x: V) -> V { vqtbl1q_u8(table, x) }
    fn add(x: V, y: V) -> V { vaddq_u8(x, y) }
    fn plus(x: V, y: V) -> V { vqaddq_u8(x, y) }
    fn minus(x: V, y: V) -> V { vqsubq_u8(x, y) }
    fn above(x: V, y: V) -> V { vcgtq_s8(vreinterpretq_s8_u8(x), vreinterpretq_s8_u8(y)) }
    fn equal(x: V, y: V) -> V { vceqq_u8(x, y) }
    fn add_16(x: V, y: V) -> V { b(vaddq_u16(u(x), u(y))) }
    fn sub_16(x: V, y: V) -> V { b(vsubq_u16(u(x), u(y))) }
    fn equal_16(x: V, y: V) -> V { b(vceqq_u16(u(x), u(y))) }
    fn times_16(x: V, y: V) -> V { b(vmulq_u16(u(x), u(y))) }
    fn shifted_16(x: V, by: u32) -> V { b(vshlq_u16(u(x), vdupq_n_s16(-(by as i16)))) }
    fn times_32(x: V) -> V { vshlq_n_u8::<5>(x) }
    fn top_3(x: V) -> V { vshrq_n_u8::<5>(x) }
    fn negative(x: V) -> V { vcltzq_s8(vreinterpretq_s8_u8(x)) }
    fn if_small_16(x: V, by: V) -> V {
        vbicq_u8(x, vreinterpretq_u8_s16(vshrq_n_s16::<15>(vreinterpretq_s16_u8(by))))
    }
    fn behind(before: V, x: V) -> V { vextq_u8::<15>(before, x) }
    fn fours(x: &Fours, at: usize) -> [V; 2] {
        let x = x.as_chunks::<4>().0[at / 16 % (PIECE / 16)].as_chunks::<2>().0;
        [load128(&x[0]), load128(&x[1])]
    }
    fn packed(x: [V; 2]) -> [V; 2] { [vuzp1q_u8(x[0], x[1]), vuzp2q_u8(x[0], x[1])] }
    fn in_order(x: V) -> V { x }
    fn twice(x: V) -> [V; 2] { [vzip1q_u8(x, x), vzip2q_u8(x, x)] }
    fn low_ones(x: V) -> V { vclzq_u8(vmvnq_u8(vrbitq_u8(x))) }
    fn symbols(offsets: [V; 2]) -> V {
        // The two highest bits, and two for each bit behind them
        let [x, y] = offsets.map(|x| u(x));
        let [i, j] = [x, y].map(|x| vclzq_u16(vorrq_u16(x, vdupq_n_u16(2))));
        let top = |x, zeros| b(vshlq_u16(x, vreinterpretq_s16_u16(zeros)));
        let (top, zeros) = (vuzp2q_u8(top(x, i), top(y, j)), vuzp1q_u8(b(i), b(j)));
        vsraq_n_u8::<6>(vsubq_u8(vsubq_u8(vdupq_n_u8(28), zeros), zeros), top)
    }
    fn look_up_32(table: &[u8; 32], x: V) -> V { vqtbl2q_u8(load256(table), x) }
    fn bits(x: [V; 4]) -> u64 {
        let ([a, b, c, d], weights) = (x, weights());
        let low = vpaddq_u8(vandq_u8(a, weights), vandq_u8(b, weights));
        let sums = vpaddq_u8(low, vpaddq_u8(vandq_u8(c, weights), vandq_u8(d, weights)));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sums, sums)))
    }
    fn same(a: [&[u8; 16]; 4], b: [&[u8; 16]; 4]) -> u64 {
        let one = |i: usize| vandq_u8(vceqq_u8(load128(a[i]), load128(b[i])), weights());
        let sums = vpaddq_u8(vpaddq_u8(one(0), one(1)), vpaddq_u8(one(2), one(3)));
        vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sums, sums)))
    }
    fn same_32(a: &[u8; 32], b: &[u8; 32]) -> u32 {
        let (a, b, weights) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0, weights());
        let low = vandq_u8(vceqq_u8(load128(&a[0]), load128(&b[0])), weights);
        let sums = vpaddq_u8(low, vandq_u8(vceqq_u8(load128(&a[1]), load128(&b[1])), weights));
        let sums = vpaddq_u8(sums, sums);
        vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(sums, sums)))
    }
    fn look_up(table: [V; 8], x: V) -> V {
        let [a, b, c, d, e, f, g, h] = table;
        // Numbers that are too large give 0, or in the second part what there was before.
        let i = vandq_u8(x, vdupq_n_u8(127));
        let low = vqtbl4q_u8(uint8x16x4_t(a, b, c, d), i);
        let both = vqtbx4q_u8(low, uint8x16x4_t(e, f, g, h), veorq_u8(i, vdupq_n_u8(64)));
        let shift = vandq_u8(vcgezq_s8(vreinterpretq_s8_u8(x)), vdupq_n_u8(4));
        vshrq_n_u8::<4>(vshlq_u8(both, vreinterpretq_s8_u8(shift)))
    }
    fn turned(from: &Turned, part: usize, row: usize, tile: usize) -> V { load128(&from[part % 2][row][tile]) }
    fn set_turned(to: &mut Turned, part: usize, row: usize, tile: usize, v: V) {
        store128(&mut to[part % 2][row][tile], v)
    }
    fn tiles(from: &Column, part: usize) -> V { load128(&from[part % 16]) }
    fn set_tiles(to: &mut Column, part: usize, v: V) { store128(&mut to[part % 16], v) }
    fn mixed(x: V, y: V) -> [V; 2] { [vzip1q_u8(x, y), vzip2q_u8(x, y)] }
    fn row_16(from: &[u16; 16], part: usize) -> V { load128(&from.as_chunks::<8>().0[part % 2]) }
    fn plus_16(x: V, y: V) -> V { self::b(vqaddq_u16(u(x), u(y))) }
    fn push(table: &mut Table, down: u32, hash: &[u32; 4], first: u32) -> [u16; 4] {
        // Behind the load of the vector, the compiler would get these out of it, which takes longer than two loads.
        let values = hash.map(crate::cpu::hidden);
        let places = vaddq_u32(vdupq_n_u32(first), load128_32(&[0, 1, 2, 3]));
        let new = vaddq_u32(vshlq_n_u32::<{ PLACE as i32 }>(load128_32(hash)), places);
        let new = [vdupq_laneq_u32::<0>(new), vdupq_laneq_u32::<1>(new), vdupq_laneq_u32::<2>(new), vdupq_laneq_u32::<3>(new)];
        let mut by = new;
        for k in 0..4 {
            let set = set_of(table, down, values[k]);
            let old = load128_32(set);
            store128_32(set, vextq_u32::<3>(new[k], old));
            by[k] = vsubq_u32(new[k], old);
        }
        let mut least = [0; 4];
        let all = vpminq_u32(vpminq_u32(by[0], by[1]), vpminq_u32(by[2], by[3]));
        store64_16(&mut least, vqmovn_u32(vsubq_u32(all, vdupq_n_u32(1))));
        least
    }
    fn prices(table: &[u8; 32], x: &[u8; 16]) -> [V; 2] {
        let x = vqtbl2q_u8(load256(table), load128(x));
        [b(vshll_n_u8::<4>(vget_low_u8(x))), b(vshll_high_n_u8::<4>(x))]
    }
    fn one_16(x: u16) -> V { b(vdupq_n_u16(x)) }
    fn least_16(x: [V; 2]) -> u16 { vminvq_u16(vminq_u16(u(x[0]), u(x[1]))) }
    fn pushed_16(x: [V; 2], one: V) -> [V; 2] {
        [b(vextq_u16::<7>(u(one), u(x[0]))), b(vextq_u16::<7>(u(x[0]), u(x[1])))]
    }
    }
}

/// To compare the others with
#[cfg(test)]
pub(super) mod loops {
    use super::*;

    #[derive(Clone, Copy)]
    pub(crate) struct Loops;

    impl From<Loops> for Cpu {
        fn from(_: Loops) -> Cpu {
            Cpu::Loops
        }
    }

    type V = [u8; 16];

    #[inline(always)]
    fn each(f: impl Fn(usize) -> u8) -> V {
        let mut v = [0; 16];
        for (i, x) in v.iter_mut().enumerate() {
            *x = f(i);
        }
        v
    }
    #[inline(always)]
    fn each_16(f: impl Fn(usize) -> u16) -> V {
        let mut v = [0; 16];
        for (i, x) in v.as_chunks_mut().0.iter_mut().enumerate() {
            *x = f(i).to_ne_bytes();
        }
        v
    }
    #[inline(always)]
    fn get(v: &V, i: usize) -> u16 {
        u16::from_ne_bytes(v.as_chunks().0[i % 8])
    }
    #[inline(always)]
    fn pair(f: impl Fn(usize) -> u16) -> [V; 2] {
        [each_16(&f), each_16(|i| f(i + 8))]
    }

    impl Simd for Loops {
        const N: usize = 16;
        type V = V;
        fn load(self, from: &List<u8>, at: usize) -> V {
            *part(from, at)
        }
        fn store(self, to: &mut List<u8>, at: usize, v: V) {
            *part_mut(to, at) = v;
        }
        fn load_16(self, from: &List<u16>, at: usize) -> [V; 2] {
            let from: &[u16; 16] = part(from, at);
            pair(|i| from[i])
        }
        fn store_16(self, to: &mut List<u16>, at: usize, v: [V; 2]) {
            let to: &mut [u16; 16] = part_mut(to, at);
            for (i, to) in to.iter_mut().enumerate() {
                *to = get(&v[i / 8], i);
            }
        }
        fn row(self, from: &Row, part: usize) -> V {
            from.as_chunks().0[part % 2]
        }
        fn set_row(self, to: &mut Row, part: usize, v: V) {
            to.as_chunks_mut().0[part % 2] = v;
        }
        fn all(self, x: u8) -> V {
            [x; 16]
        }
        fn all_16(self, x: u16) -> V {
            each_16(|_| x)
        }
        fn numbers(self) -> V {
            each_16(|i| i as u16)
        }
        fn load_bytes(self, from: &Bytes, at: usize) -> V {
            let from: &V = bytes_part(from, at);
            each_16(|i| u16::from_le_bytes([from[2 * i], from[2 * i + 1]]))
        }
        fn store_bytes(self, to: &mut Bytes, at: usize, v: V) {
            for (i, to) in bytes_part_mut::<16>(to, at).as_chunks_mut().0.iter_mut().enumerate() {
                *to = get(&v, i).to_le_bytes();
            }
        }
        fn and(self, a: V, b: V) -> V {
            each(|i| a[i] & b[i])
        }
        fn or(self, a: V, b: V) -> V {
            each(|i| a[i] | b[i])
        }
        fn without(self, a: V, b: V) -> V {
            each(|i| a[i] & !b[i])
        }
        fn unless(self, mask: V, x: V) -> V {
            each(|i| x[i] & !mask[i])
        }
        fn choose(self, mask: V, a: V, b: V) -> V {
            each(|i| a[i] & mask[i] | b[i] & !mask[i])
        }
        fn max(self, a: V, b: V) -> V {
            each(|i| a[i].max(b[i]))
        }
        fn table(self, x: &[u8; 16]) -> V {
            *x
        }
        fn look_up_16(self, table: V, x: V) -> V {
            each(|i| table[x[i] as usize % 16])
        }
        fn add(self, a: V, b: V) -> V {
            each(|i| a[i].wrapping_add(b[i]))
        }
        fn plus(self, a: V, b: V) -> V {
            each(|i| a[i].saturating_add(b[i]))
        }
        fn minus(self, a: V, b: V) -> V {
            each(|i| a[i].saturating_sub(b[i]))
        }
        fn above(self, a: V, b: V) -> V {
            each(|i| ((a[i] as i8 > b[i] as i8) as u8).wrapping_neg())
        }
        fn equal(self, a: V, b: V) -> V {
            each(|i| ((a[i] == b[i]) as u8).wrapping_neg())
        }
        fn add_16(self, a: V, b: V) -> V {
            each_16(|i| get(&a, i).wrapping_add(get(&b, i)))
        }
        fn sub_16(self, a: V, b: V) -> V {
            each_16(|i| get(&a, i).wrapping_sub(get(&b, i)))
        }
        fn equal_16(self, a: V, b: V) -> V {
            each_16(|i| ((get(&a, i) == get(&b, i)) as u16).wrapping_neg())
        }
        fn times_16(self, a: V, b: V) -> V {
            each_16(|i| get(&a, i).wrapping_mul(get(&b, i)))
        }
        fn shifted_16(self, x: V, by: u32) -> V {
            each_16(|i| get(&x, i) >> by)
        }
        fn times_32(self, x: V) -> V {
            each(|i| x[i] << 5)
        }
        fn top_3(self, x: V) -> V {
            each(|i| x[i] >> 5)
        }
        fn negative(self, x: V) -> V {
            each(|i| (x[i] >> 7).wrapping_neg())
        }
        fn if_small_16(self, x: V, by: V) -> V {
            each_16(|i| get(&x, i) & !((get(&by, i) as i16 >> 15) as u16))
        }
        fn behind(self, before: V, x: V) -> V {
            each(|i| if i == 0 { before[15] } else { x[i - 1] })
        }
        fn fours(self, x: &Fours, at: usize) -> [V; 2] {
            let x = &x.as_chunks::<4>().0[at / 16 % (PIECE / 16)];
            pair(|i| (x[i / 4] >> (16 * (i % 4))) as u16)
        }
        fn packed(self, x: [V; 2]) -> [V; 2] {
            [each(|i| get(&x[i / 8], i) as u8), each(|i| (get(&x[i / 8], i) >> 8) as u8)]
        }
        fn in_order(self, x: V) -> V {
            x
        }
        fn twice(self, x: V) -> [V; 2] {
            pair(|i| x[i] as u16 * 0x101)
        }
        fn low_ones(self, x: V) -> V {
            each(|i| x[i].trailing_ones() as u8)
        }
        fn symbols(self, offsets: [V; 2]) -> V {
            each(|i| offset_symbol(get(&offsets[i / 8], i) as u32) as u8)
        }
        fn look_up_32(self, table: &[u8; 32], x: V) -> V {
            each(|i| table[x[i] as usize % 32])
        }
        fn bits(self, masks: [V; 4]) -> u64 {
            let bytes = masks.as_flattened().as_chunks().0;
            bytes.iter().rev().fold(0, |all, x| {
                let bits = u64::from_le_bytes(*x) >> 7 & 0x0101_0101_0101_0101;
                all << 8 | bits.wrapping_mul(0x0102_0408_1020_4080) >> 56
            })
        }
        fn same(self, a: [&[u8; 16]; 4], b: [&[u8; 16]; 4]) -> u64 {
            self.bits(core::array::from_fn(|i| self.equal(*a[i], *b[i])))
        }
        fn same_32(self, a: &[u8; 32], b: &[u8; 32]) -> u32 {
            let half = |i: usize| self.equal(a.as_chunks().0[i], b.as_chunks().0[i]);
            self.bits([half(0), half(1), [0; 16], [0; 16]]) as u32
        }
        fn look_up(self, table: [V; 8], x: V) -> V {
            x.map(|x| table[x as usize / 16 % 8][x as usize % 16] >> (x / 128 * 4) & 15)
        }
        fn turned(self, from: &Turned, part: usize, row: usize, tile: usize) -> V {
            from[part % 2][row][tile]
        }
        fn set_turned(self, to: &mut Turned, part: usize, row: usize, tile: usize, v: V) {
            to[part % 2][row][tile] = v;
        }
        fn tiles(self, from: &Column, part: usize) -> V {
            from[part]
        }
        fn set_tiles(self, to: &mut Column, part: usize, v: V) {
            to[part] = v;
        }
        fn mixed(self, a: V, b: V) -> [V; 2] {
            [0, 8].map(|half| each(|i| if i % 2 == 0 { a[half + i / 2] } else { b[half + i / 2] }))
        }
        fn row_16(self, from: &[u16; 16], part: usize) -> V {
            each_16(|i| from[part % 2 * 8 + i])
        }
        fn plus_16(self, a: V, b: V) -> V {
            each_16(|i| get(&a, i).saturating_add(get(&b, i)))
        }
        fn push(self, table: &mut Table, down: u32, hash: &[u32; 4], first: u32) -> [u16; 4] {
            core::array::from_fn(|k| {
                let new = (hash[k] << PLACE).wrapping_add(first).wrapping_add(k as u32);
                let set = set_of(table, down, hash[k]);
                let [a, b, c, d] = *set;
                *set = [new, a, b, c];
                let least = [a, b, c, d].map(|old| new.wrapping_sub(old)).into_iter().min().unwrap();
                least.wrapping_sub(1).min(0xffff) as u16
            })
        }
        fn prices(self, table: &[u8; 32], x: &[u8; 16]) -> [V; 2] {
            pair(|i| table[x[i] as usize % 32] as u16 * 16)
        }
        fn one_16(self, x: u16) -> V {
            each_16(|_| x)
        }
        fn least_16(self, x: [V; 2]) -> u16 {
            (0..16).map(|i| get(&x[i / 8], i)).min().unwrap()
        }
        fn pushed_16(self, x: [V; 2], one: V) -> [V; 2] {
            pair(|i| if i == 0 { get(&one, 0) } else { get(&x[(i - 1) / 8], i - 1) })
        }
    }
}
