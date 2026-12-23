// SPDX-License-Identifier: MIT
//! A scalar stand-in for the small part of `fearless_simd` the adopted
//! encoder used.
//!
//! mbrotli writes its kernels once, generic over a `fearless_simd` token, and
//! dispatches them at run time to NEON, SSE, AVX or a scalar fallback.
//! krapfli-seed keeps those kernels as they were written but runs them on this
//! module instead: fixed-size arrays with per-lane loops, which the compiler
//! vectorizes for the target's baseline instruction set on its own. This
//! removes `fearless_simd`, `fearless_simd_macros` and `branches` (and their
//! `unsafe` intrinsics) from the build. The lane semantics match
//! `fearless_simd` for every operation kept here: integer `+` and `-` wrap,
//! comparisons are lane-wise, and bit `i` of a bitmask is lane `i`.

use core::marker::PhantomData;
use core::ops::{Add, AddAssign, BitAnd, BitXorAssign, Sub};

/// The kernels' instruction-set token. There is one: scalar code.
pub(crate) trait Simd: Copy {}

/// The only token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Scalar;

impl Simd for Scalar {}

/// Runs `$body` with `$simd` bound to the scalar token. `$level` is evaluated
/// and ignored; it remains so the adopted call sites read as they did.
macro_rules! dispatch {
    ($level:expr, $simd:ident => $body:expr) => {{
        let _ = $level;
        let $simd = $crate::simd::Scalar;
        $body
    }};
}
pub(crate) use dispatch;

/// A lane-wise comparison result with `N` lanes (at most 64), held as a
/// bitmask: bit `i` is set where the comparison holds in lane `i`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mask<const N: usize> {
    bits: u64,
}

/// Bit `i` (of 8) is set where byte `i` of `a` equals byte `i` of `b`.
///
/// Exact for every byte value: bit 7 of `nonzero` is set exactly where a byte
/// of `a ^ b` is nonzero (the addition cannot carry across bytes), and the
/// multiply gathers those eight bits into the top byte; it is meant to wrap.
#[inline]
pub(crate) const fn equal_bytes(a: u64, b: u64) -> u64 {
    const HIGH: u64 = 0x8080_8080_8080_8080;
    let diff = a ^ b;
    let nonzero = ((diff & !HIGH).wrapping_add(!HIGH) | diff) & HIGH;
    !(nonzero.wrapping_mul(0x0002_0408_1020_4081) >> 56) & 0xFF
}

/// Lane-wise byte equality of two arrays as a bitmask, eight lanes per word.
#[inline]
fn equal_byte_lanes<const N: usize>(a: &[u8; N], b: &[u8; N]) -> u64 {
    // Every byte vector here has a multiple of eight lanes. Words are taken
    // last first so each shift is by a constant (no checked shift amount).
    let (left, _) = a.as_chunks::<8>();
    let (right, _) = b.as_chunks::<8>();
    left.iter().zip(right).rev().fold(0u64, |bits, (l, r)| {
        (bits << 8) | equal_bytes(u64::from_le_bytes(*l), u64::from_le_bytes(*r))
    })
}

impl<const N: usize> Mask<N> {
    /// Lane `i` of the result is lane `i` of `yes` where this mask is set,
    /// else lane `i` of `no`.
    #[inline]
    pub(crate) fn select<V: Lanes<N>>(self, yes: V, no: V) -> V {
        let (yes, no) = (yes.to_array(), no.to_array());
        let mut out = no;
        let mut bit = 1u64;
        for (slot, &y) in out.iter_mut().zip(&yes) {
            if self.bits & bit != 0 {
                *slot = y;
            }
            bit <<= 1;
        }
        V::from_array(out)
    }

    /// Bit `i` is lane `i`.
    #[inline]
    pub(crate) const fn to_bitmask(self) -> u64 {
        self.bits
    }

    /// Whether any lane is clear.
    #[inline]
    pub(crate) const fn any_false(self) -> bool {
        let full = if N >= 64 {
            u64::MAX
        } else {
            (1u64 << N).wrapping_sub(1)
        };
        self.bits != full
    }
}

impl<const N: usize> BitAnd for Mask<N> {
    type Output = Self;

    #[inline]
    fn bitand(self, other: Self) -> Self {
        Self {
            bits: self.bits & other.bits,
        }
    }
}

/// Conversion between a vector and its lane array, for [`Mask::select`].
pub(crate) trait Lanes<const N: usize>: Copy {
    /// The lane type.
    type Lane: Copy;
    /// The lanes.
    fn to_array(self) -> [Self::Lane; N];
    /// A vector of these lanes.
    fn from_array(lanes: [Self::Lane; N]) -> Self;
}

macro_rules! vector {
    ($name:ident, $lane:ty, $n:literal, $add:expr, $sub:expr, $eq:expr) => {
        #[doc = concat!("`", stringify!($n), "` lanes of `", stringify!($lane), "`.")]
        #[allow(
            non_camel_case_types,
            reason = "keeps the lane type names of fearless_simd (u8x16 and so on)"
        )]
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $name<S> {
            lanes: [$lane; $n],
            token: PhantomData<S>,
        }

        #[allow(
            dead_code,
            reason = "one macro generates the same methods for all three vector types, and each \
                      type calls a different subset; no method is unused by every type"
        )]
        impl<S: Simd> $name<S> {
            /// Every lane set to `value`.
            #[inline(always)]
            pub(crate) fn splat(_simd: S, value: $lane) -> Self {
                Self::from_array([value; $n])
            }

            /// The lanes of `lanes`.
            #[inline(always)]
            pub(crate) fn load_array(_simd: S, lanes: [$lane; $n]) -> Self {
                Self::from_array(lanes)
            }

            /// The lanes of `*lanes`.
            #[inline(always)]
            pub(crate) fn load_array_ref(_simd: S, lanes: &[$lane; $n]) -> Self {
                Self::from_array(*lanes)
            }

            #[inline(always)]
            fn compare(self, other: Self, test: impl Fn($lane, $lane) -> bool) -> Mask<$n> {
                let mut bits = 0u64;
                let mut bit = 1u64;
                for (&a, &b) in self.lanes.iter().zip(&other.lanes) {
                    if test(a, b) {
                        bits |= bit;
                    }
                    bit <<= 1;
                }
                Mask { bits }
            }

            /// Lane-wise `==`.
            #[inline(always)]
            pub(crate) fn simd_eq(self, other: Self) -> Mask<$n> {
                Mask {
                    bits: $eq(&self.lanes, &other.lanes),
                }
            }

            /// Lane-wise wrapping addition (the same as `+`).
            #[inline(always)]
            pub(crate) fn wrapping_add(mut self, other: Self) -> Self {
                for (a, &b) in self.lanes.iter_mut().zip(&other.lanes) {
                    *a = $add(*a, b);
                }
                self
            }

            /// Lane-wise wrapping subtraction (the same as `-`).
            #[inline(always)]
            pub(crate) fn wrapping_sub(mut self, other: Self) -> Self {
                for (a, &b) in self.lanes.iter_mut().zip(&other.lanes) {
                    *a = $sub(*a, b);
                }
                self
            }

            /// Lane-wise `<`.
            #[inline(always)]
            pub(crate) fn simd_lt(self, other: Self) -> Mask<$n> {
                self.compare(other, |a, b| a < b)
            }

            /// Lane-wise `<=`. Only tests use it.
            #[cfg(test)]
            #[inline(always)]
            pub(crate) fn simd_le(self, other: Self) -> Mask<$n> {
                self.compare(other, |a, b| a <= b)
            }

            /// Lane-wise `>=`. Only tests use it.
            #[cfg(test)]
            #[inline(always)]
            pub(crate) fn simd_ge(self, other: Self) -> Mask<$n> {
                self.compare(other, |a, b| a >= b)
            }
        }

        impl<S: Copy> Lanes<$n> for $name<S> {
            type Lane = $lane;

            #[inline(always)]
            fn to_array(self) -> [$lane; $n] {
                self.lanes
            }

            #[inline(always)]
            fn from_array(lanes: [$lane; $n]) -> Self {
                Self {
                    lanes,
                    token: PhantomData,
                }
            }
        }

        impl<S: Copy> Add for $name<S> {
            type Output = Self;

            #[inline(always)]
            fn add(mut self, other: Self) -> Self {
                for (a, &b) in self.lanes.iter_mut().zip(&other.lanes) {
                    *a = $add(*a, b);
                }
                self
            }
        }

        impl<S: Copy> Sub for $name<S> {
            type Output = Self;

            #[inline(always)]
            fn sub(mut self, other: Self) -> Self {
                for (a, &b) in self.lanes.iter_mut().zip(&other.lanes) {
                    *a = $sub(*a, b);
                }
                self
            }
        }

        impl<S: Copy> AddAssign<$lane> for $name<S> {
            #[inline(always)]
            fn add_assign(&mut self, value: $lane) {
                for a in &mut self.lanes {
                    *a = $add(*a, value);
                }
            }
        }
    };
}

vector!(
    u8x16,
    u8,
    16,
    u8::wrapping_add,
    u8::wrapping_sub,
    equal_byte_lanes
);
vector!(
    u8x32,
    u8,
    32,
    u8::wrapping_add,
    u8::wrapping_sub,
    equal_byte_lanes
);
vector!(
    u32x16,
    u32,
    16,
    u32::wrapping_add,
    u32::wrapping_sub,
    lanes_equal
);

/// Lane-wise `==` as a bitmask, one lane at a time.
#[inline]
fn lanes_equal<T: PartialEq, const N: usize>(a: &[T; N], b: &[T; N]) -> u64 {
    let mut bits = 0u64;
    let mut bit = 1u64;
    for (x, y) in a.iter().zip(b) {
        if x == y {
            bits |= bit;
        }
        bit <<= 1;
    }
    bits
}

impl<S: Copy> BitXorAssign for u8x32<S> {
    #[inline]
    fn bitxor_assign(&mut self, other: Self) {
        for (a, &b) in self.lanes.iter_mut().zip(&other.lanes) {
            *a ^= b;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_bit_i_is_lane_i() {
        let mut lanes = [0u8; 16];
        lanes[0] = 1;
        lanes[3] = 1;
        let v = u8x16::load_array(Scalar, lanes);
        assert_eq!(v.simd_eq(u8x16::splat(Scalar, 1)).to_bitmask(), 0b1001);
        assert!(v.simd_eq(u8x16::splat(Scalar, 1)).any_false());
        assert!(!v.simd_eq(v).any_false());
    }

    #[test]
    fn integer_lanes_wrap() {
        let v = u32x16::splat(Scalar, 0) - u32x16::splat(Scalar, 1);
        assert_eq!(v.to_array(), [u32::MAX; 16]);
        let w = u32x16::splat(Scalar, u32::MAX) + u32x16::splat(Scalar, 2);
        assert_eq!(w.to_array(), [1; 16]);
    }

    #[test]
    fn select_and_compare() {
        let a = u32x16::load_array(Scalar, [1, 5, 3, 7, 0, 2, 9, 4, 3, 3, 3, 3, 3, 3, 3, 3]);
        let b = u32x16::splat(Scalar, 3);
        let lt = a.simd_lt(b);
        assert_eq!(lt.to_bitmask(), 0b0011_0001);
        let picked = lt.select(a, b).to_array();
        assert_eq!(picked, [1, 3, 3, 3, 0, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]);
        let ge = a.simd_ge(b) & a.simd_le(u32x16::splat(Scalar, 5));
        assert_eq!(ge.to_bitmask(), 0b1111_1111_1000_0110);
        assert!(ge.any_false());
        let mut x = u8x32::splat(Scalar, 0b1010);
        x ^= u8x32::splat(Scalar, 0b0110);
        assert_eq!(x.to_array(), [0b1100; 32]);
        let mut ids = u32x16::splat(Scalar, 0);
        ids += 8;
        assert_eq!(ids.to_array(), [8; 16]);
    }
}
