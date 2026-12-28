//! CRC-32 with carry-less multiplication on x86: PCLMULQDQ on 16 bytes at a time, VPCLMULQDQ on 32 or 64
//!
//! The message ends in whole vectors, or pairs of them with AVX2. The bytes before them, up to as many, go onto the first with
//! one multiplication by a power of x for their number, so that no input has a tail. With AVX-512, a load with a mask puts
//! them at the end of a vector instead, and the state moves by itself. Then each vector moves onto the last one with the keys
//! for its own distance, so that none waits for another, and no vector is multiplied more than once. The keys reach for 256
//! bytes, and longer inputs begin with several sums that move on side by side. With AVX2, one pair moves onto the next
//! instead, because the bytes at the front have two vectors, too. The keys for all vector sizes come from the same table. The
//! last vector goes onto its own last eight bytes in the same way, which leaves 96 bits for Barrett's reduction.
use super::keys::{self, MU, P};
use crate::common::{load32, load64, no_unrolling};
use crate::mem::{COUNTDOWN, fetch_ahead, last512, load128, load256, load512, store128, table};
use core::arch::x86_64::*;

/// The last 64 bytes of these, which each input needs, are one cache line.
#[repr(C, align(64))]
struct Keys {
    /// For `barrett`
    ends: [u64; 2],
    /// x^(8 r + 31) mod P for r from -8 to 64: the entries `r + 8` and `r` are the keys that move 16 bytes by `r`.
    near: [u32; 73],
    /// x^(64 j + 31) mod P for j from 32 down to 0. The words for j and j - 1 are the keys that move 16 bytes by 8 j.
    far: [u64; 33],
}
static KEYS: Keys = {
    let mut k = Keys { ends: [MU, P], far: [0; 33], near: [0; 73] };
    let mut j = 0;
    while j <= 32 {
        k.far[32 - j] = keys::xpow(64 * j as i64 + 31) as u64;
        j += 1;
    }
    let mut i = 0;
    while i <= 72 {
        k.near[i] = keys::xpow(8 * i as i64 - 33);
        i += 1;
    }
    k
};
#[inline(always)]
fn keys() -> &'static Keys {
    table(&KEYS)
}

/// The first `SIZE` bytes, how many of them go in front of whole vectors of that size, from 1 to `SIZE`, and these vectors
type Split<'a, const SIZE: usize> = (&'a [u8; SIZE], usize, &'a [[u8; SIZE]]);

#[inline(always)]
fn split<const SIZE: usize>(data: &[u8]) -> Option<Split<'_, SIZE>> {
    let (head, vectors) = data.get(1..)?.as_rchunks::<SIZE>();
    Some((data.first_chunk::<SIZE>()?, head.len() + 1, vectors))
}

/// The keys that move all chunks of a vector by `n` vectors, up to 256 bytes
#[inline(always)]
fn by<const SIZE: usize>(n: usize) -> &'static [u64; 2] {
    keys().far[(256 - SIZE * n) / 8..].first_chunk::<2>().unwrap()
}

/// The CRC from 96 bits that stand for the whole message: the 64 that are left of the last 16 bytes when the
/// first eight have been moved onto them, and 32 bits after the end. As a function, it is there only once.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline(never)]
fn barrett(x: __m128i) -> u32 {
    let k = load128(&keys().ends);
    let t = _mm_clmulepi64_si128::<0x00>(x, k);
    let t = _mm_clmulepi64_si128::<0x10>(t, k);
    !_mm_extract_epi32::<2>(_mm_xor_si128(x, t)) as u32
}

/// Moves the first half of the last chunk `x` onto its second, which leaves 96 bits.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline]
fn last(x: __m128i) -> __m128i {
    _mm_xor_si128(
        _mm_clmulepi64_si128::<0x00>(x, load128(keys().far.last_chunk::<2>().unwrap())),
        _mm_srli_si128::<8>(x),
    )
}

/// Continues a CRC with 4 to 16 bytes, which are put at the end of a chunk, with the state on the first four. Eight bytes or fewer
/// are already the 64 bits that `barrett` takes, with nothing to move onto them.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline]
fn short(crc: u32, data: &[u8]) -> u32 {
    let (n, s) = (data.len(), !crc as u64);
    debug_assert!(n <= 16);
    if n > 8 {
        let x = (load64(data, 0) ^ s) << (128 - 8 * n);
        let y = load64(data, n - 8) ^ s >> 1 >> (8 * n - 65);
        let x =
            _mm_clmulepi64_si128::<0x00>(_mm_cvtsi64_si128(x as i64), load128(keys().far.last_chunk::<2>().unwrap()));
        return barrett(_mm_xor_si128(x, _mm_cvtsi64_si128(y as i64)));
    }
    if n < 4 {
        return crc;
    }
    let m = load32(data, 0) as u64 | (load32(data, n - 4) as u64) << (8 * n - 32);
    barrett(_mm_cvtsi64_si128(((m ^ s) << (64 - 8 * n)) as i64))
}

/// Moves the chunk `x` by the distance of the keys `k` onto `next`.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline]
fn fold(x: __m128i, k: __m128i, next: __m128i) -> __m128i {
    _mm_xor_si128(next, _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x, k), _mm_clmulepi64_si128::<0x11>(x, k)))
}

/// Moves the chunk `x` and those behind it, fewer than 16, onto the last one. Each has the keys for its own distance, so that none
/// waits for another.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline(never)]
fn onto_last(mut x: __m128i, chunks: &[[u8; 16]]) -> __m128i {
    // The remainder is their number, but this way the compiler knows that there are enough keys.
    let n = chunks.len() % 16;
    let keys = &keys().far.as_chunks::<2>().0[16 - n..];
    if let (Some((last, others)), Some((k, keys))) = (chunks[..n].split_last(), keys.split_first()) {
        x = fold(x, load128(k), load128(last));
        for (c, k) in others.iter().zip(keys) {
            x = fold(load128(c), load128(k), x);
            no_unrolling();
        }
    }
    x
}

simd_fn! { Pclmul = "pclmulqdq,sse4.1";
/// Continues a CRC with 4 bytes or more.
pub(super) fn crc_sse(crc: u32, data: &[u8]) -> u32 {
    if data.len() <= 16 {
        return short(crc, data);
    }
    let Some((first, r, chunks)) = split::<16>(data) else { return crc };
    let Some((next, mut chunks)) = chunks.split_first() else { return crc };
    let x = _mm_sign_epi8(load128(first), load128(table(&COUNTDOWN).0[64 - r..].first_chunk::<16>().unwrap()));
    let x = _mm_xor_si128(x, _mm_cvtsi32_si128(!crc as i32));
    let k = |r: usize| _mm_cvtsi32_si128(keys().near[r] as i32);
    let x = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x, k(r + 8)), _mm_clmulepi64_si128::<0x01>(x, k(r)));
    let mut x = _mm_xor_si128(x, load128(next));
    if chunks.len() > 15
        && let Some(([a, b, c, d, e], mut rest)) = chunks.split_first_chunk()
    {
        // Six sums move on by six chunks at a time. This is enough for a multiplier that begins one product per cycle and
        // takes seven for it.
        let mut sums = [x, load128(a), load128(b), load128(c), load128(d), load128(e)];
        let k = load128(by::<16>(6));
        while let Some((group, next)) = rest.split_first_chunk::<6>() {
            rest = next;
            // On a Coffee Lake, inputs that aren't in a cache take 13 to 17% longer if this goes into the first one.
            fetch_ahead::<_MM_HINT_T1>(group, next);
            for (x, c) in sums.iter_mut().zip(group) {
                *x = fold(*x, k, load128(c));
            }
        }
        // The other sums are like the chunks behind the first one.
        let mut others = [[0; 16]; 5];
        for (to, sum) in others.iter_mut().zip(&sums[1..]) {
            store128(to, *sum);
        }
        x = onto_last(sums[0], &others);
        chunks = rest;
    }
    if !chunks.is_empty() {
        x = onto_last(x, chunks);
    }
    barrett(last(x))
} }

/// `fold` for each half of a 32-byte vector
#[target_feature(enable = "avx2,vpclmulqdq")]
#[inline]
fn fold256(x: __m256i, k: __m256i, next: __m256i) -> __m256i {
    _mm256_xor_si256(
        next,
        _mm256_xor_si256(_mm256_clmulepi64_epi128::<0x00>(x, k), _mm256_clmulepi64_epi128::<0x11>(x, k)),
    )
}

/// The CRC from the last 32 bytes
#[target_feature(enable = "avx2,vpclmulqdq,pclmulqdq,sse4.1")]
#[inline]
fn last256(x: __m256i) -> u32 {
    let x = fold256(x, load256(keys().far.last_chunk::<4>().unwrap()), _mm256_setzero_si256());
    barrett(_mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x)))
}

simd_fn! { Vpclmul = "avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi1,bmi2,lzcnt,popcnt";
/// Continues a CRC with more than 32 bytes. Up to 32 of them, or 64 if there are more than that, go onto the ones after them,
/// so that whole blocks are left.
pub(super) fn crc_avx2(crc: u32, data: &[u8]) -> u32 {
    let half = |b: &[u8], i: usize| load256(&b.as_chunks::<32>().0[i]);
    let k = |r: usize| _mm256_srli_epi64::<32>(_mm256_set1_epi32(keys().near[r] as i32));
    let start = |x, r, next| {
        let x = _mm256_xor_si256(
            _mm256_clmulepi64_epi128::<0x00>(x, k(r + 8)),
            _mm256_clmulepi64_epi128::<0x01>(x, k(r)),
        );
        _mm256_xor_si256(x, next)
    };
    let (Some(first), Some(last)) = (data.first_chunk::<32>(), data.last_chunk::<32>()) else { return crc };
    let mut x = _mm256_zextsi128_si256(_mm_cvtsi32_si128(!crc as i32));
    if let Some(first) = data.first_chunk::<65>()
        && let (head, blocks) = data[1..].as_rchunks::<64>()
        && let Some((next, mut blocks)) = blocks.split_first()
    {
        let r = head.len() + 1;
        let w = table(&COUNTDOWN).0[64 - r..].first_chunk::<64>().unwrap();
        x = start(_mm256_xor_si256(x, _mm256_sign_epi8(half(first, 0), half(w, 0))), r, half(next, 0));
        let mut y = start(_mm256_sign_epi8(half(first, 1), half(w, 1)), r, half(next, 1));
        let by = |n| _mm256_broadcastsi128_si256(load128(by::<32>(n)));
        let k = by(2);
        if blocks.len() > 3
            && let Some((next, more)) = blocks.split_first()
        {
            let (mut z, mut w) = (half(next, 0), half(next, 1));
            blocks = more;
            while let Some((pair, next)) = blocks.split_first_chunk::<2>() {
                blocks = next;
                // On an Alder Lake, only the first cache is near enough: with the second, 2 to 8 MB would be slower than without this.
                fetch_ahead::<_MM_HINT_T0>(pair, next);
                let [a, b] = pair;
                let k = by(4);
                x = fold256(x, k, half(a, 0));
                y = fold256(y, k, half(a, 1));
                z = fold256(z, k, half(b, 0));
                w = fold256(w, k, half(b, 1));
            }
            x = fold256(x, k, z);
            y = fold256(y, k, w);
        }
        for b in blocks {
            x = fold256(x, k, half(b, 0));
            y = fold256(y, k, half(b, 1));
            no_unrolling();
        }
        x = fold256(x, by(1), y);
    } else {
        core::hint::cold_path();
        let r = (data.len() - 1) % 32 + 1;
        let w = table(&COUNTDOWN).0[64 - r..].first_chunk::<32>().unwrap();
        x = start(_mm256_xor_si256(x, _mm256_sign_epi8(load256(first), load256(w))), r, load256(last));
    }
    last256(x)
} }

/// `fold` for each quarter of a 64-byte vector
#[target_feature(enable = "avx512f,vpclmulqdq")]
#[inline]
fn fold512(x: __m512i, k: __m512i, next: __m512i) -> __m512i {
    _mm512_ternarylogic_epi64::<0x96>(
        _mm512_clmulepi64_epi128::<0x00>(x, k),
        _mm512_clmulepi64_epi128::<0x11>(x, k),
        next,
    )
}

/// The CRC of the last 64 bytes `x` of a message, from their own, with what the state gives behind them
#[target_feature(enable = "avx512f,avx2,vpclmulqdq,pclmulqdq,sse4.1")]
#[inline]
fn last512_crc(x: __m512i, state: __m128i) -> u32 {
    let k = load512(keys().far.last_chunk::<8>().unwrap());
    let x = _mm512_xor_si512(_mm512_clmulepi64_epi128::<0x00>(x, k), _mm512_clmulepi64_epi128::<0x11>(x, k));
    let x = _mm256_xor_si256(_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x));
    barrett(_mm_xor_si128(state, _mm_xor_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x))))
}

/// Moves the state over the first `r` bytes, to where the last eight of them are.
#[target_feature(enable = "pclmulqdq,sse4.1")]
#[inline]
fn over(crc: u32, r: usize) -> __m128i {
    _mm_clmulepi64_si128::<0x00>(_mm_cvtsi32_si128(!crc as i32), _mm_cvtsi32_si128(keys().near[r] as i32))
}

simd_fn! { Avx512 = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512vnni,avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi1,bmi2,lzcnt,popcnt";
/// Continues a CRC. The first 1 to 64 bytes are at the end of a vector, so that whole ones are left. The state moves by itself
/// for up to 320 bytes, so that a call that waits for the one before doesn't wait for all of this.
pub(super) fn crc_avx512(crc: u32, data: &[u8]) -> u32 {
    let n = data.len();
    if n > 64 {
        return long(crc, data);
    }
    if n < 2 {
        return super::few(crc, data);
    }
    last512_crc(last512(data), over(crc, n))
} }

/// The same for more than 64 bytes. (Within its caller, fewer bytes would take more time.)
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi2")]
#[inline(never)]
fn long(crc: u32, data: &[u8]) -> u32 {
    let (first, rest) = data.split_at(data.len().wrapping_sub(1) % 64 + 1);
    let mut x = last512(first);
    let mut state = over(crc, first.len());
    let mut vectors = rest.as_chunks::<64>().0;
    if let Some(k) = keys().far.as_chunks::<8>().0.get(4usize.wrapping_sub(vectors.len())) {
        state = _mm_clmulepi64_si128::<0x00>(state, _mm_cvtsi64_si128(k[0] as i64));
    } else {
        x = _mm512_xor_si512(x, _mm512_inserti64x2::<3>(_mm512_setzero_si512(), _mm_slli_si128::<8>(state)));
        state = _mm_setzero_si128();
    }
    let key = |k: &[u64; 2]| _mm512_broadcast_i32x4(load128(k));
    if vectors.len() > 3
        && let Some(([a, b, c], mut rest)) = vectors.split_first_chunk()
    {
        // Four sums move on by four vectors at a time.
        let mut sums = [x, load512(a), load512(b), load512(c)];
        let k = key(by::<64>(4));
        while let Some((group, next)) = rest.split_first_chunk::<4>() {
            rest = next;
            for (x, v) in sums.iter_mut().zip(group) {
                *x = fold512(*x, k, load512(v));
            }
        }
        let [x0, x1, x2, x3] = sums;
        x = fold512(x0, key(by::<64>(3)), fold512(x1, key(by::<64>(2)), fold512(x2, key(by::<64>(1)), x3)));
        vectors = rest;
    }
    // Each vector goes onto the last one with the keys for its own distance, so that none waits for another. The remainder
    // is their number, but this way the compiler knows that there are enough keys.
    let n = vectors.len() % 4;
    let mut sum = _mm512_setzero_si512();
    for (v, k) in vectors[..n].iter().zip(&keys().far.as_chunks::<8>().0[4 - n..]) {
        sum = fold512(x, key(k.first_chunk().unwrap()), sum);
        x = load512(v);
        no_unrolling();
    }
    last512_crc(_mm512_xor_si512(sum, x), state)
}
