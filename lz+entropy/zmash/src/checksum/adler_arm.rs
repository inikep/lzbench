//! Adler-32 on 64-bit ARM, with the dot product instructions or with NEON alone
//!
//! Of n bytes x_0, x_1, ..., a gets the sum, and b gets n times the old a and the sum of (n - i) x_i. That's what the
//! bytes weigh within their block, and the number of bytes after the block. Multiplications add up the first part. For
//! the second one, the sum of all bytes so far goes into another sum before each block, as often as it has to count.
use super::plain::MOD;
use crate::common::{load32, load64, no_unrolling};
use crate::mem::{Fixed128, load128};
use core::arch::aarch64::*;

/// The weights 16 down to 1, then 32 to 17, 48 to 33, and 64 to 49
static WEIGHTS: [Fixed128; 4] = {
    let mut t = [const { Fixed128([0; 2]) }; 4];
    let mut i = 0;
    while i < 64 {
        t[i / 16].0[1 - i / 8 % 2] |= (i as u64 + 1) << (56 - 8 * (i % 8));
        i += 1;
    }
    t
};

#[target_feature(enable = "neon")]
#[inline]
fn weights() -> uint8x16_t {
    vreinterpretq_u8_u64(WEIGHTS[0].load())
}

/// Goes on from a and b with some blocks of N bytes, 128 KB at most: `s` has the sum of the bytes, `before` those before
/// each block, and `p` the products with the weights.
#[target_feature(enable = "neon")]
#[inline]
fn add<const N: usize>(a: u32, b: u32, blocks: usize, s: uint32x4_t, before: uint32x4_t, p: uint32x4_t) -> (u32, u32) {
    // 2^16 is 15 modulo `MOD`. That makes a less than 2^17, from less than 2^26, and b less than 2^30, from less than 2^42.
    let less = |x: u64| (x >> 16) as u32 * 15 + x as u16 as u32;
    let b = b as u64 + N as u64 * (blocks as u64 * a as u64 + vaddlvq_u32(before)) + vaddlvq_u32(p);
    (less(a as u64 + vaddvq_u32(s) as u64), less(b))
}

/// The Adler-32 of a and b
#[inline(always)]
fn both(a: u32, b: u32) -> u32 {
    b % MOD << 16 | a % MOD
}

/// The same as a function, for where a call takes no part of the time that matters
#[inline(never)]
fn join(a: u32, b: u32) -> u32 {
    both(a, b)
}

/// Goes on from a and b with blocks of 128 bytes, to the end of the input. It is a function of its own, so that short
/// inputs don't wait for it to save the registers that it uses.
#[target_feature(enable = "neon,dotprod")]
#[inline(never)]
fn long(mut a: u32, mut b: u32, blocks: &[[u8; 128]]) -> u32 {
    let (zero, ones) = (vdupq_n_u32(0), vdupq_n_u8(1));
    // From the last 16 bytes of a block to the first ones. The first half is 64 more than the second one.
    let mut w = [vdupq_n_u8(64); 8];
    for k in 0..4 {
        w[k] = vreinterpretq_u8_u64(WEIGHTS[k].load());
        w[k + 4] = vaddq_u8(w[k + 4], w[k]);
    }
    // With 1024 blocks, the sums stay below 2^32 in each lane: 32 · 255 · 1023 · 1024 / 2 < 2^32.
    for chunk in blocks.chunks(1024) {
        let (mut s, mut before, mut p) = (zero, zero, [zero; 8]);
        for g in chunk {
            before = vaddq_u32(before, s);
            // No product waits for those of the same block, and only one addition waits for the block before.
            let mut t = zero;
            for ((p, c), w) in p.iter_mut().zip(g.as_chunks::<16>().0).zip(w.iter().rev()) {
                let x = load128(c);
                *p = vdotq_u32(*p, x, *w);
                t = vdotq_u32(t, x, ones);
            }
            s = vaddq_u32(s, t);
        }
        let p = p.iter().fold(zero, |t, p| vaddq_u32(t, *p));
        (a, b) = add::<128>(a, b, chunk.len(), s, before, p);
    }
    join(a, b)
}

/// Starts from `adler` with the first `len` bytes of an input of 16 bytes or more: none, or fewer than 256. They are up to
/// 31 bytes, and then blocks of 32. `dot(p, x, v, y, w)` adds the products of the bytes of x and v and of those of y and w
/// to the four sums p, and `sum(s, x, y)` adds the bytes to s.
#[target_feature(enable = "neon")]
#[inline]
fn start(
    adler: u32,
    data: &[u8],
    len: usize,
    dot: impl Fn(uint32x4_t, uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) -> uint32x4_t,
    sum: impl Fn(uint32x4_t, uint8x16_t, uint8x16_t) -> uint32x4_t,
) -> (u32, u32) {
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    if len == 0 {
        return (a, b);
    }
    let (zero, w) = (vdupq_n_u32(0), weights());
    let (mut p, mut s, mut before) = (zero, zero, zero);
    let (odd, blocks) = data.get(..len).unwrap_or(data).as_rchunks::<32>();
    if !odd.is_empty()
        && let (Some(first), Some(second)) = (data.first_chunk::<16>(), data.as_rchunks::<16>().1.first())
    {
        // The first vector has the bytes that are more than a multiple of 16, and the second one all of its 16, or none.
        let sixteen = vdupq_n_u8(16);
        let (n, i) = (odd.len() as u8, vsubq_u8(sixteen, w));
        let x = vandq_u8(load128(first), vcltq_u8(i, vdupq_n_u8(n % 16)));
        let y = vandq_u8(load128(second), vtstq_u8(vdupq_n_u8(n), sixteen));
        p = dot(p, x, vsubq_u8(vdupq_n_u8(n), i), y, w);
        s = sum(s, x, y);
    }
    let v = vaddq_u8(w, vdupq_n_u8(16));
    for block in blocks {
        let c = block.as_chunks::<16>().0;
        let (x, y) = (load128(&c[0]), load128(&c[1]));
        before = vaddq_u32(before, s);
        p = dot(p, x, v, y, w);
        s = sum(s, x, y);
    }
    b += len as u32 * a + vaddvq_u32(vaddq_u32(p, vshlq_n_u32::<5>(before)));
    a += vaddvq_u32(s);
    (a, b)
}

simd_fn! { Neon = "neon";
/// Continues an Adler-32 with fewer than 16 bytes. They go at the end of a vector, where they have the right weights.
pub(super) fn adler_short(adler: u32, data: &[u8]) -> u32 {
    let n = data.len();
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    if n < 4 {
        for &x in data {
            a += x as u32;
            b += a;
            no_unrolling();
        }
    } else {
        let bits = 8 * n as u32;
        let (first, last) = if n >= 8 {
            // Two shifts, because one by 64 for n = 8 is none.
            (load64(data, 0).wrapping_shl(!bits) << 1, load64(data, n - 8))
        } else {
            (0, (load32(data, 0) as u64).wrapping_shl(bits.wrapping_neg()) | (load32(data, n - 4) as u64) << 32)
        };
        let x = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64(first), vcreate_u64(last)));
        let w = weights();
        b += n as u32 * a + vaddlvq_u16(vmlal_high_u8(vmull_u8(vget_low_u8(x), vget_low_u8(w)), x, w));
        a += vaddlvq_u8(x) as u32;
    }
    join(a, b)
} }

simd_fn! { Dotprod = "neon,dotprod";
/// Continues an Adler-32 of 16 bytes or more with the dot product.
pub(super) fn adler_dotprod(adler: u32, data: &[u8]) -> u32 {
    // With fewer than two blocks, the call takes longer than it saves.
    let len = if data.len() < 256 { data.len() } else { data.len() % 128 };
    let ones = vdupq_n_u8(1);
    let (a, b) = start(
        adler,
        data,
        len,
        |p, x, v, y, w| vdotq_u32(vdotq_u32(p, x, v), y, w),
        |s, x, y| vdotq_u32(vdotq_u32(s, x, ones), y, ones),
    );
    let blocks = data.get(len..).unwrap_or_default().as_chunks().0;
    if blocks.is_empty() { both(a, b) } else { long(a, b, blocks) }
} }

simd_fn! { Neon = "neon";
/// Continues an Adler-32 of 16 bytes or more with NEON alone, which all 64-bit ARM CPUs have.
pub(super) fn adler_neon(adler: u32, data: &[u8]) -> u32 {
    let zero = vdupq_n_u32(0);
    let len = if data.len() < 256 { data.len() } else { data.len() % 64 };
    let (mut a, mut b) = start(
        adler,
        data,
        len,
        |p, x, v, y, w| {
            let t = vmlal_high_u8(vmull_u8(vget_low_u8(x), vget_low_u8(v)), x, v);
            vpadalq_u16(p, vmlal_high_u8(vmlal_u8(t, vget_low_u8(y), vget_low_u8(w)), y, w))
        },
        |s, x, y| vpadalq_u16(s, vpadalq_u8(vpaddlq_u8(x), y)),
    );
    let blocks = data.get(len..).unwrap_or_default().as_chunks::<64>().0;
    // The bytes at each place of a block add up in 16-bit lanes, which stay below 2^16 with 256 blocks.
    for chunk in blocks.chunks(256) {
        let (mut s, mut before, mut places) = (zero, zero, [vdupq_n_u16(0); 8]);
        for g in chunk {
            before = vaddq_u32(before, s);
            let mut t = vdupq_n_u16(0);
            for ([lo, hi], c) in places.as_chunks_mut::<2>().0.iter_mut().zip(g.as_chunks::<16>().0) {
                let x = load128(c);
                *lo = vaddw_u8(*lo, vget_low_u8(x));
                *hi = vaddw_high_u8(*hi, x);
                t = vpadalq_u8(t, x);
            }
            s = vpadalq_u16(s, t);
        }
        let mut p = zero;
        // The last eight places have the weights 8 to 1, and those before them eight more each time.
        let mut w = vmovl_high_u8(weights());
        let eight = vdupq_laneq_u16::<0>(w);
        for x in places.into_iter().rev() {
            p = vmlal_high_u16(vmlal_u16(p, vget_low_u16(x), vget_low_u16(w)), x, w);
            w = vaddq_u16(w, eight);
        }
        (a, b) = add::<64>(a, b, chunk.len(), s, before, p);
    }
    join(a, b)
} }
