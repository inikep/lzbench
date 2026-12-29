//! Adler-32 on x86 with SSSE3, AVX2, AVX-VNNI or AVX-512
//!
//! Of n bytes x_i, a gets the sum, and b gets n a and the sum of (n - i) x_i. In blocks of K bytes, n - i is K for each block
//! after the byte, and its weight K down to 1 within the block. So a block adds the byte sums of all blocks before it to one
//! sum, its own byte sum to another, and the products with the weights to a third. The input ends in whole blocks, and the
//! bytes before them are a block with zeros. So nothing has a tail.
use super::plain::{CHUNK, MOD};
use crate::common::no_unrolling;
use crate::mem::{COUNTDOWN, last4x512, last512, load128, load256, load512, table};
use core::arch::x86_64::*;

/// The most bytes for one call. The sums of all lanes stay below 2^32: 255 times 64 times the number of pairs of blocks,
/// 704 · 703 / 2.
pub(super) const MOST: usize = 704 * 64;

/// A long input in parts of up to `MOST` bytes. From the second on, they start at a multiple of 64 bytes, so that no load
/// takes two cache lines.
#[inline(never)]
pub(super) fn parts(mut adler: u32, mut data: &[u8]) -> u32 {
    while data.len() > MOST {
        let (now, more) = data.split_at(MOST - data.as_ptr().addr() % 64);
        adler = super::adler32(adler, now);
        data = more;
    }
    super::adler32(adler, data)
}

/// Weights from `64 - at` down, with zeros after 1
#[inline(always)]
fn weights<const N: usize>(at: usize) -> &'static [u8; N] {
    table(&COUNTDOWN).0[at..].first_chunk().unwrap()
}

/// The new Adler-32 after n bytes. The sum of the even lanes of `x` is their sum, that of the odd ones is what else they add
/// to b, and both a and b are below 2^32 before the modulo.
#[target_feature(enable = "sse2")]
#[inline]
fn finish(adler: u32, n: usize, x: __m128i) -> u32 {
    join(adler, n as u32, _mm_cvtsi128_si64(_mm_add_epi32(x, _mm_unpackhi_epi64(x, x))) as u64)
}

/// The same with both sums in one number. As a function, it is there only once.
#[inline(never)]
fn join(adler: u32, n: u32, x: u64) -> u32 {
    let (a, b) = (adler & 0xffff, adler >> 16);
    let b = b + n * a + (x >> 32) as u32;
    b % MOD << 16 | (a + x as u32) % MOD
}

simd_fn! { Pclmul = "pclmulqdq,sse4.1";
/// Continues an Adler-32 with 16 bytes or more. This doesn't multiply without carries, but nearly every CPU with SSSE3 can.
pub(super) fn adler_sse(adler: u32, data: &[u8]) -> u32 {
    let n = data.len();
    let Some(first) = data.first_chunk::<16>() else { return adler };
    if n > MOST {
        return parts(adler, data);
    }
    let r = (n - 1) % 16 + 1;
    let zero = _mm_setzero_si128();
    let dot = |x, w| _mm_madd_epi16(_mm_maddubs_epi16(x, w), _mm_set1_epi16(1));
    let w = load128(weights::<16>(64 - r));
    let x = _mm_sign_epi8(load128(first), w);
    let (mut s1, mut s2, mut d) = (_mm_sad_epu8(x, zero), zero, dot(x, w));
    let (v, w) = (load128(weights::<16>(32)), load128(weights::<16>(48)));
    let (single, pairs) = data[r..].as_chunks::<16>().0.as_rchunks::<2>();
    if let Some(x) = single.first() {
        let x = load128(x);
        d = _mm_add_epi32(_mm_add_epi32(d, _mm_slli_epi64::<4>(s1)), dot(x, w));
        s1 = _mm_add_epi64(s1, _mm_sad_epu8(x, zero));
    }
    for [x, y] in pairs {
        let (x, y) = (load128(x), load128(y));
        s2 = _mm_add_epi64(s2, s1);
        s1 = _mm_add_epi64(s1, _mm_add_epi64(_mm_sad_epu8(x, zero), _mm_sad_epu8(y, zero)));
        let products = _mm_add_epi16(_mm_maddubs_epi16(x, v), _mm_maddubs_epi16(y, w));
        d = _mm_add_epi32(d, _mm_madd_epi16(products, _mm_set1_epi16(1)));
    }
    // 2^16 is 15 modulo MOD.
    s2 = _mm_sub_epi64(s2, _mm_mul_epu32(_mm_srli_epi64::<16>(s2), _mm_set1_epi64x(MOD as i64)));
    d = _mm_add_epi32(d, _mm_slli_epi64::<5>(s2));
    finish(adler, n, _mm_add_epi32(_mm_unpacklo_epi32(s1, d), _mm_unpackhi_epi32(s1, d)))
} }

/// `finish` for longer vectors. As a function, it is there only once.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn finish256(adler: u32, n: usize, x: __m256i) -> u32 {
    finish(adler, n, _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x)))
}

/// The weight at `at` everywhere. From the table, it takes less room than a constant of the compiler.
#[target_feature(enable = "avx2")]
#[inline]
fn splat(at: usize) -> __m256i {
    _mm256_set1_epi8(weights::<1>(at)[0] as i8)
}

/// Ones in 16 bits, from the last weight and the zero after it
#[target_feature(enable = "avx2")]
#[inline]
fn ones16() -> __m256i {
    _mm256_set1_epi16(i16::from_le_bytes(*weights::<2>(63)))
}

/// The versions for AVX2 and AVX-VNNI. `dot` gives the products of 32 bytes and their weights in 32-bit lanes, `block` those of
/// `k` bytes with weights that are `e` less than the bytes need, and their sum.
macro_rules! adler_ymm {
    ($cpu:ident = $features:literal; $(#[$m:meta])* $name:ident, $k:literal, $k_bits:literal, $e:literal, $dot:expr, $block:expr) => { simd_fn! { $cpu = $features;
        $(#[$m])*
        pub(super) fn $name(adler: u32, data: &[u8]) -> u32 {
            let n = data.len();
            // Compilers that don't see who calls this learn from it how large `r` can be.
            if n < 16 {
                return adler;
            }
            let zero = _mm256_setzero_si256();
            // The first 16 to 64 bytes, so that whole vectors are left: their last 16, and before those up to 48 in chunks from 0,
            // 16 and 32 on. What is among the last 16, too, gets a zero from `mask`. The weights of the others are 16 more than the
            // numbers there, so they come from 16 places before them in the table.
            let (first, end) = (data.first_chunk::<16>().unwrap(), data.last_chunk::<16>().unwrap());
            let mut rest: &[[u8; 32]] = &[];
            let (r, last) = match data.first_chunk::<64>() {
                Some(b) if n > 64 => {
                    let r = (n - 33) % 32 + 17;
                    rest = data[r + 16..].as_chunks::<32>().0;
                    (r, b[r..].first_chunk::<16>().unwrap())
                }
                _ => (n - 16, end),
            };
            let at = |i: usize| data.get(i..).and_then(|d| d.first_chunk::<16>()).unwrap_or(last);
            let t = &table(&COUNTDOWN).0;
            let (mask, w) = (t[64 - r..].first_chunk::<48>().unwrap(), t[48 - r..].first_chunk::<48>().unwrap());
            let x = _mm256_set_m128i(load128(at(16)), load128(first));
            let x = _mm256_sign_epi8(x, load256(mask.first_chunk::<32>().unwrap()));
            let y = _mm_sign_epi8(load128(at(32)), load128(mask.last_chunk::<16>().unwrap()));
            let y = _mm256_set_m128i(load128(last), y);
            let v = load256(w.first_chunk::<32>().unwrap());
            let w = _mm256_set_m128i(load128(weights::<16>(48)), load128(w.last_chunk::<16>().unwrap()));
            let mut s1 = _mm256_add_epi32(_mm256_sad_epu8(x, zero), _mm256_sad_epu8(y, zero));
            let mut d = _mm256_add_epi32($dot(x, v), $dot(y, w));
            while !rest.len().is_multiple_of($k / 32)
                && let Some((x, more)) = rest.split_first()
            {
                rest = more;
                let x = load256(x);
                d = _mm256_add_epi32(d, _mm256_add_epi32(_mm256_slli_epi32::<5>(s1), $dot(x, load256(weights::<32>(32)))));
                s1 = _mm256_add_epi32(s1, _mm256_sad_epu8(x, zero));
                no_unrolling();
            }
            if !rest.is_empty() {
                if n > MOST {
                    core::hint::cold_path();
                    return parts(adler, data);
                }
                let mut s2 = zero;
                if $e != 0 {
                    d = _mm256_sub_epi32(d, s1);
                }
                while let Some((x, more)) = rest.split_first_chunk::<{ $k / 32 }>() {
                    rest = more;
                    let (p, s) = $block(x);
                    s2 = _mm256_add_epi32(s2, s1);
                    s1 = _mm256_add_epi32(s1, s);
                    d = _mm256_add_epi32(d, p);
                }
                if $e != 0 {
                    d = _mm256_add_epi32(d, s1);
                }
                // 2^16 is 15 modulo MOD.
                let high = _mm256_srli_epi32::<16>(s2);
                s2 = _mm256_add_epi32(_mm256_blend_epi16::<0xaa>(s2, zero), _mm256_sub_epi32(_mm256_slli_epi32::<4>(high), high));
                d = _mm256_add_epi32(d, _mm256_slli_epi32::<{ $k_bits }>(s2));
            }
            finish256(adler, n, _mm256_add_epi32(_mm256_unpacklo_epi32(s1, d), _mm256_unpackhi_epi32(s1, d)))
        }
    } };
}
adler_ymm! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt";
/// Continues an Adler-32 with 16 bytes or more.
adler_avx2, 64, 6, 0,
|x, w| _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones16()),
|x: &[[u8; 32]; 2]| {
    let (x0, x1) = (load256(&x[0]), load256(&x[1]));
    let dot = |x, at| _mm256_madd_epi16(_mm256_maddubs_epi16(x, load256(weights::<32>(at))), ones16());
    let bytes = |x| _mm256_sad_epu8(x, _mm256_setzero_si256());
    (_mm256_add_epi32(dot(x0, 0), dot(x1, 32)), _mm256_add_epi32(bytes(x0), bytes(x1)))
} }
adler_ymm! { Vnni = "avx2,avxvnni,bmi1,bmi2,lzcnt,popcnt";
/// The same with dot products of bytes. Most of the byte sums come from some with ones, because Intel's cores have only one
/// port for PSADBW, which other instructions need, too. The weights of a block are 127 down to 0, as they are signed numbers.
adler_vnni, 128, 7, 1,
|x, w| _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w),
|x: &[[u8; 32]; 4]| {
    let (x0, x1, x2, x3) = (load256(&x[0]), load256(&x[1]), load256(&x[2]), load256(&x[3]));
    let (w0, w1, c, ones) = (load256(weights::<32>(1)), load256(weights::<32>(33)), splat(0), splat(63));
    let (zero, dot) = (_mm256_setzero_si256(), |d, x, w| _mm256_dpbusd_avx_epi32(d, x, w));
    let s = dot(dot(dot(_mm256_sad_epu8(x0, zero), x1, ones), x2, ones), x3, ones);
    let p = dot(dot(dot(dot(zero, x0, _mm256_add_epi8(w0, c)), x1, _mm256_add_epi8(w1, c)), x2, w0), x3, w1);
    (p, s)
} }

/// `finish` for the byte sums and the products in 64-byte vectors
#[target_feature(enable = "avx512f,avx2")]
#[inline]
fn finish512(adler: u32, n: usize, s1: __m512i, d: __m512i) -> u32 {
    let x = _mm512_add_epi32(_mm512_unpacklo_epi32(s1, d), _mm512_unpackhi_epi32(s1, d));
    finish256(adler, n, _mm256_add_epi32(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x)))
}

simd_fn! { Avx512 = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512vnni,avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi1,bmi2,lzcnt,popcnt";
/// Continues an Adler-32.
pub(super) fn adler_avx512(adler: u32, data: &[u8]) -> u32 {
    let n = data.len();
    if n.wrapping_sub(1) < 64 {
        let (zero, x) = (_mm512_setzero_si512(), last512(data));
        let products = _mm512_dpbusd_epi32(zero, x, load512(weights::<64>(0)));
        return finish512(adler, n, _mm512_sad_epu8(x, zero), products);
    }
    long(adler, data)
} }

/// The same for more than 64 bytes, in rounds of 256. The first one has zeros before the first 1 to 256 bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,bmi2")]
#[inline(never)]
fn long(adler: u32, data: &[u8]) -> u32 {
    let n = data.len();
    let Some((first, rounds)) = data.split_at_checked(n.wrapping_sub(1) % 256 + 1) else {
        return super::plain::adler_short(adler, data); // Without data, too, the result is an Adler-32, whatever the start was.
    };
    // The weights of 128 bytes, 127 down to 0, as they are signed numbers. `last4x512` needs the same ones.
    let (t, zero) = (table(&COUNTDOWN), _mm512_setzero_si512());
    let (ones, w) = (_mm512_set1_epi8(t.0[63] as i8), load512(weights::<64>(1)));
    let v = _mm512_add_epi8(w, _mm512_set1_epi8(t.0[0] as i8));
    let dot = |d, x, w| _mm512_dpbusd_epi32(d, x, w);
    let bytes = |x, y| dot(_mm512_sad_epu8(x, zero), y, ones);
    let add = |x, y| _mm512_add_epi32(x, y);
    // For the sums that go on from round to round. The compiler doesn't mix these additions with the others, which would make
    // the way through a round longer. No lane reaches 2^32, so it's the same.
    let go_on = |x, y| _mm512_add_epi64(x, y);

    // `s1` gets the sum of all bytes, `half` that of the first half of each round, and `before` that of all before each round.
    let [x0, x1, x2, x3] = last4x512(first);
    let mut half = bytes(x0, x1);
    let mut s1 = add(half, bytes(x2, x3));
    let (mut d0, mut d2) = (dot(dot(zero, x0, v), x1, w), dot(dot(zero, x2, v), x3, w));
    if n > 256 {
        if n > MOST {
            core::hint::cold_path();
            return parts(adler, data);
        }
        // Four sums of products, because a dot product takes four cycles, and a round as well.
        let (mut before, mut d1, mut d3) = (zero, zero, zero);
        for x in rounds.as_chunks::<256>().0 {
            let [x0, x1, x2, x3] = x.as_chunks::<64>().0 else { continue };
            let [x0, x1, x2, x3] = [load512(x0), load512(x1), load512(x2), load512(x3)];
            before = go_on(before, s1);
            let b = bytes(x0, x1);
            half = go_on(half, b);
            s1 = go_on(s1, add(b, bytes(x2, x3)));
            (d0, d1, d2, d3) = (dot(d0, x0, v), dot(d1, x1, w), dot(d2, x2, v), dot(d3, x3, w));
        }
        (d0, d2) = (add(d0, d1), add(d2, d3));
        half = add(half, add(before, before));
        if n > CHUNK {
            // 2^16 = 15 modulo MOD, and 128 times the sum has to stay below 2^32.
            let high = _mm512_srli_epi32::<16>(half);
            half = _mm512_sub_epi32(half, _mm512_mullo_epi32(high, _mm512_set1_epi32(MOD as i32)));
        }
    }
    finish512(adler, n, s1, go_on(add(d0, d2), add(s1, _mm512_slli_epi32::<7>(half))))
}
