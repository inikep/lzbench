//! CRC-32 and Adler-32 in plain Rust, for CPUs that have none of the instructions that the other modules use
#![cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    allow(dead_code) // see `crc_small`
)]

use crate::common::no_unrolling;

/// The CRC-32 polynomial x^32 + x^26 + x^23 + ... + 1, reflected: bit 31 - k stands for x^k, so that bit 0 of the first
/// byte is the highest power, as gzip sends it. x^32 itself is left out.
pub(super) const POLY: u32 = 0xedb8_8320;

/// Whether nearly all CPUs that run this library have a faster way for the CRC-32: those with an x86-64 have had one since
/// 2010 or 2011. There, only what is small is used here. On 64-bit ARM, nobody comes here who can find out about a faster one.
const RARE: bool = cfg!(all(target_arch = "x86_64", target_feature = "sse2"));

/// Whether the CPU surely has SIMD instructions. Nothing here is made for these ones, but the compiler finds a use for them in loops
/// over arrays.
const VECTORS: bool = cfg!(any(
    target_feature = "sse2",
    target_feature = "simd128",
    target_feature = "lsx",
    target_feature = "vector",
    all(target_arch = "powerpc64", target_endian = "little"),
));

/// `nibble(j)[v]` is the CRC from the state 0 of the word that has `v` in bits 4 j to 4 j + 3: that word times x^32
/// mod P, one bit at a time.
const fn nibble(j: usize) -> [u32; 16] {
    let mut t = [0; 16];
    let mut v = 0;
    while v < 16 {
        let mut c = (v as u32) << (4 * j);
        let mut bit = 0;
        while bit < 32 {
            c = c >> 1 ^ (c & 1) * POLY;
            bit += 1;
        }
        t[v] = c;
        v += 1;
    }
    t
}

/// The tables for a byte. With `WORD`, they take a word in one step. Tables for each byte would need four lookups instead of
/// eight, but eight times the size.
static BYTE: [[u32; 16]; 2] = [nibble(6), nibble(7)];
static WORD: [[u32; 16]; 6] = [nibble(0), nibble(1), nibble(2), nibble(3), nibble(4), nibble(5)];

/// Continues the CRC state `s` (the complement of the CRC-32) one byte at a time.
#[inline]
pub(super) fn bytes(mut s: u32, data: &[u8]) -> u32 {
    for &b in data {
        let u = (s ^ b as u32) as usize;
        s = s >> 8 ^ BYTE[0][u & 15] ^ BYTE[1][u >> 4 & 15];
        no_unrolling();
    }
    s
}

/// Continues the CRC state `s` four bytes at a time.
#[cfg_attr(not(all(target_arch = "x86_64", target_feature = "sse2")), inline(never))]
fn words(mut s: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if RARE {
        return !super::few(!s, data);
    }
    let (words, rest) = data.as_chunks::<4>();
    for w in words {
        let u = s ^ u32::from_le_bytes(*w);
        s = 0;
        for (j, t) in WORD.iter().chain(&BYTE).enumerate() {
            s ^= t[(u >> (4 * j) & 15) as usize];
        }
    }
    bytes(s, rest)
}

/// Continues the CRC state `s` four bits at a time. This is all that 64-bit ARM has besides the CRC32 instructions, since
/// hardly any of these CPUs lacks them: X-Gene 1, and those of iPhones up to the 6s.
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
pub(super) fn crc_small(mut s: u32, data: &[u8]) -> u32 {
    /// The CRC from the state 0 of the last four bits of a message
    static LAST: [u32; 16] = nibble(7);
    for &b in data {
        s ^= b as u32;
        s = s >> 4 ^ LAST[(s & 15) as usize];
        s = s >> 4 ^ LAST[(s & 15) as usize];
    }
    s
}

/// Continues a CRC. It is a function of its own, so that a call of another way from the same place doesn't need a stack frame.
#[inline(never)]
pub(super) fn crc(crc: u32, data: &[u8]) -> u32 {
    let s = !crc;
    !match data.len() {
        // `fold` needs one word more than it keeps.
        0..48 => words(s, data),
        1024.. if !RARE => far::<{ if VECTORS { 16 } else { WORD_BYTES } }>(s, data),
        _ => fold(s, data),
    }
}

/// What a 64-bit word gets from the folded words five, four, three and two places before it.
///
/// x^300 + x^155 + x^117 + x^89 + 1 is a multiple of P. Adding it to the message at the right place clears one bit and
/// flips the bits 145, 183, 211 and 300 places later, and leaves the CRC as it is. Bit `j` of a word is bit
/// `64 w + j` of the message, so a bit 145 = 2 · 64 + 17 places later is 17 bits higher in the word two places later,
/// or 47 bits lower in the word three places later.
#[inline(always)]
fn carry(w5: u64, w4: u64, w3: u64, w2: u64) -> u64 {
    w2 << 17 ^ w3 >> 47 // 145
        ^ w2 << 55 ^ w3 >> 9 // 183
        ^ w3 << 19 ^ w4 >> 45 // 211
        ^ w4 << 44 ^ w5 >> 20 // 300
}

/// Moves all bits of the message but its last five words (and the bytes after them) forward with [`carry`], so that only
/// those are left for the tables.
#[inline(never)]
fn fold(s: u32, data: &[u8]) -> u32 {
    let (message, rest) = data.as_chunks::<8>();
    let keep = message.len().saturating_sub(5);
    // The last five folded words, oldest first. The state goes into the first word of the message.
    let [mut a, mut b, mut c, mut d, mut e] = [0; 5];
    let mut first = s as u64;
    let mut out = [[0; 8]; 5];
    for (i, x) in message.iter().enumerate() {
        let next = u64::from_le_bytes(*x) ^ first ^ carry(a, b, c, d);
        first = 0;
        // The last five words take what the words before them carry, but carry nothing themselves.
        let carries = match out.get_mut(i.wrapping_sub(keep)) {
            Some(o) => {
                *o = next.to_le_bytes();
                0
            }
            None => next,
        };
        [a, b, c, d, e] = [b, c, d, e, carries];
    }
    words(words(0, out.as_flattened()), rest)
}

/// The distances of `carry`. The same with x^8 for x is a multiple of P as well, for whole bytes.
const TAPS: [usize; 4] = [145, 183, 211, 300];

/// As wide as the registers, so that CPUs with 32-bit ones don't need two for each word
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
type Word = u64;
#[cfg(not(any(target_pointer_width = "64", target_family = "wasm")))]
type Word = u32;
pub(super) const WORD_BYTES: usize = size_of::<Word>();

/// Changes `x` to the exclusive or of both, a word at a time.
#[inline(always)]
fn xor<const N: usize>(x: &mut [u8; N], y: &[u8; N]) {
    for (x, y) in x.as_chunks_mut().0.iter_mut().zip(y.as_chunks().0) {
        *x = (Word::from_ne_bytes(*x) ^ Word::from_ne_bytes(*y)).to_ne_bytes();
    }
}

/// The bytes that [`far`] keeps for [`fold`]: at least as many as the farthest tap
const KEEP: usize = 304;
/// The bytes that [`far`] folds before it moves the last `KEEP` ones to the start of its buffer
const BLOCK: usize = 1024;

/// Like [`fold`], but with the taps of x^2400 + x^1240 + x^936 + x^712 + 1, the multiple of P from x^8 for x. They are
/// whole bytes apart, so that loads from the folded bytes before a word need no shifts. They are kept in a buffer.
///
/// It takes N bytes at once: a word, or 16 if the compiler makes a vector of them. All taps are farther away than that.
#[inline(never)]
pub(super) fn far<const N: usize>(s: u32, data: &[u8]) -> u32 {
    let (message, rest) = data.as_chunks::<N>();
    let Some(count) = message.len().checked_sub(KEEP / N) else { return fold(s, data) };
    let (folded, kept) = message.split_at(count);
    let mut h = [0u8; KEEP + BLOCK];
    // The state goes into the first word of the message, which is the only one that takes these bytes.
    h[KEEP - 300..][..4].copy_from_slice(&s.to_le_bytes());
    let next = |h: &[u8; KEEP + BLOCK], p: usize, x: &[u8; N]| {
        let mut x = *x;
        TAPS.iter().for_each(|d| xor(&mut x, h[p - d..].first_chunk().unwrap()));
        x
    };
    for block in folded.chunks(BLOCK / N) {
        for (t, x) in (0..BLOCK / N).zip(block) {
            let p = KEEP + N * t;
            let x = next(&h, p, x);
            h[p..][..N].copy_from_slice(&x);
        }
        let end = KEEP + N * block.len();
        h.copy_within(end - KEEP..end, 0);
    }
    // The kept bytes carry nothing, as in `fold`.
    let mut out = [0; KEEP];
    for (t, (x, o)) in kept.iter().zip(out.as_chunks_mut().0).enumerate() {
        let p = KEEP + N * t;
        *o = next(&h, p, x);
        h[p..][..N].fill(0);
    }
    words(fold(0, &out), rest)
}

/// The modulus of Adler-32
pub(super) const MOD: u32 = 65521;
/// Bytes per chunk, a multiple of 64: after 5552 bytes or fewer, neither sum can have overflowed from any start below
/// 65536, as 255 n (n + 1) / 2 + (n + 1) · 65535 < 2^32 holds up to n = 5552.
pub(super) const CHUNK: usize = 5504;

/// The even or the odd bytes of a word in 16-bit lanes
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
const LANES: u64 = 0x00ff_00ff_00ff_00ff;
/// Multiplying by `ONES` adds all lanes into the top one; by `ODD` with the weights of the odd bytes of a word, 7 to 1.
/// Those of the even bytes, 8 to 2, are one more.
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
const ONES: u64 = 0x0001_0001_0001_0001;
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
const ODD: u64 = 0x0007_0005_0003_0001;

/// Continues the sums with up to eight words: a gets the sum of the bytes x_i, b n a and the sum of (n - i) x_i. The
/// bytes of the words add up in lanes, `q` adds up the lanes before each word, and the weights within a word come
/// from multiplications at the end. No lane can reach 2^16 with eight words or fewer.
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
#[inline(always)]
fn sums(a: &mut u32, b: &mut u32, words: &[[u8; 8]]) {
    debug_assert!(words.len() <= 8);
    let (mut even, mut odd, mut q) = (0, 0, 0);
    for w in words {
        let w = u64::from_le_bytes(*w);
        q += even + odd;
        even += w & LANES;
        odd += w >> 8 & LANES;
    }
    let sum = (even + odd).wrapping_mul(ONES) >> 48;
    let inner = ((even + odd).wrapping_mul(ODD) >> 48) + (even.wrapping_mul(ONES) >> 48);
    let before = q.wrapping_mul(ONES) >> 48;
    *b += 8 * words.len() as u32 * *a + 8 * before as u32 + inner as u32;
    *a += sum as u32;
}

/// Continues the sums with fewer than eight bytes, which are put at the top of a word, so that the weights 8 - j of
/// their places are the right ones.
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
#[inline(always)]
fn last(a: &mut u32, b: &mut u32, data: &[u8], n: usize) {
    debug_assert!(n < 8 && n <= data.len());
    if n == 0 {
        return;
    }
    let w = match data.last_chunk::<8>() {
        Some(&w) => u64::from_le_bytes(w) >> (64 - 8 * n) << (64 - 8 * n),
        None => small(&data[data.len() - n..]) << (64 - 8 * n),
    };
    let (even, odd) = (w & LANES, w >> 8 & LANES);
    *b += n as u32 * *a + (((even + odd).wrapping_mul(ODD) >> 48) + (even.wrapping_mul(ONES) >> 48)) as u32;
    *a += ((even + odd).wrapping_mul(ONES) >> 48) as u32;
}

/// The bytes of a slice shorter than a word, as the low bytes of one
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
#[inline(always)]
fn small(data: &[u8]) -> u64 {
    use crate::common::load32;
    let n = data.len();
    debug_assert!(n < 8);
    if n >= 4 {
        load32(data, 0) as u64 | (load32(data, n - 4) as u64) << (8 * n - 32)
    } else if let Some(&first) = data.first() {
        (first as u32 | (data[n / 2] as u32) << (8 * (n / 2)) | (data[n - 1] as u32) << (8 * (n - 1))) as u64
    } else {
        0
    }
}

/// Continues an Adler-32 with fewer than 16 bytes. They go at the end of two words, where the weights 16 - j of their
/// places j are the right ones.
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
#[cfg_attr(target_arch = "x86_64", inline(never))] // so that it isn't in the way when `adler32` jumps to the other versions
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub(super) fn adler_short(adler: u32, data: &[u8]) -> u32 {
    use crate::common::load32;
    let n = data.len();
    debug_assert!(n < 16);
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    if n < 4 {
        for &x in data {
            a += x as u32;
            b += a;
            no_unrolling();
        }
    } else {
        let bits = 8 * n as u32;
        let (first, last) = if let (Some(f), Some(l)) = (data.first_chunk(), data.last_chunk()) {
            // Two shifts, because one by 64 for n = 8 is none.
            (u64::from_le_bytes(*f).wrapping_shl(!bits) << 1, u64::from_le_bytes(*l))
        } else {
            (0, (load32(data, 0) as u64).wrapping_shl(bits.wrapping_neg()) | (load32(data, n - 4) as u64) << 32)
        };
        let lanes = |w: u64| (w & LANES, w >> 8 & LANES);
        let ((even1, odd1), (even2, odd2)) = (lanes(first), lanes(last));
        // The weights are those of the odd bytes, 7 to 1, one more for the even ones, and 8 more for the first word.
        let (even, before) = (even1 + even2, even1 + odd1);
        let both = before + (even2 + odd2);
        b += n as u32 * a
            + (both.wrapping_mul(ODD) >> 48) as u32
            + ((8 * before + even).wrapping_mul(ONES) >> 48) as u32;
        a += (both.wrapping_mul(ONES) >> 48) as u32;
    }
    // Both are less than twice MOD now: b was below 2^21, and 2^16 is 15 more than MOD.
    b -= (b >> 16) * MOD;
    let modulo = |x: u32| x.min(x.wrapping_sub(MOD));
    modulo(b) << 16 | modulo(a)
}

/// Continues an Adler-32. The blocks of eight words have a length that the compiler knows, so that it can unroll the
/// loop over their words, and the words after the last block go through the same function.
#[cfg(any(target_pointer_width = "64", target_family = "wasm"))]
pub(super) fn adler_words(adler: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    let (blocks, rest) = data.as_chunks::<64>();
    for chunk in blocks.chunks(CHUNK / 64) {
        for block in chunk {
            sums(&mut a, &mut b, block.as_chunks::<8>().0);
        }
        a %= MOD;
        b %= MOD;
    }
    let (words, rest) = rest.as_chunks::<8>();
    sums(&mut a, &mut b, words);
    last(&mut a, &mut b, data, rest.len());
    b % MOD << 16 | a % MOD
}

/// The plain Adler-32 for CPUs with 32-bit registers, which would need two for each 64-bit word: the same as above with
/// words of four bytes, sixteen to a block.
#[cfg(not(any(target_pointer_width = "64", target_family = "wasm")))]
mod narrow {
    use super::{CHUNK, MOD};

    /// The even or the odd bytes of a word in 16-bit lanes
    const LANES: u32 = 0x00ff_00ff;

    /// The sums of the bytes in the two lanes of `even` and `odd`, and those times the weights 4 - j of their places j
    #[inline(always)]
    fn weigh(even: u32, odd: u32) -> (u32, u32) {
        let (e0, e1, o0, o1) = (even & 0xffff, even >> 16, odd & 0xffff, odd >> 16);
        (e0 + e1 + o0 + o1, 4 * e0 + 2 * e1 + 3 * o0 + o1)
    }

    /// Continues the sums with up to sixteen words, as the `sums` above does with eight words of eight bytes. No lane
    /// can reach 2^16: those of `q` reach at most 2 · 255 · (1 + 2 + ... + 15) = 61200.
    #[inline(always)]
    fn sums(a: &mut u32, b: &mut u32, words: &[[u8; 4]]) {
        debug_assert!(words.len() <= 16);
        let (mut even, mut odd, mut q) = (0, 0, 0);
        for w in words {
            let w = u32::from_le_bytes(*w);
            q += even + odd;
            even += w & LANES;
            odd += w >> 8 & LANES;
        }
        let (sum, inner) = weigh(even, odd);
        *b += 4 * words.len() as u32 * *a + 4 * ((q & 0xffff) + (q >> 16)) + inner;
        *a += sum;
    }

    /// Continues the sums with the last `n < 4` bytes of `data`, which are put at the top of a word.
    #[inline(always)]
    fn last(a: &mut u32, b: &mut u32, data: &[u8], n: usize) {
        debug_assert!(n < 4 && n <= data.len());
        if n == 0 {
            return;
        }
        let w = match data.last_chunk::<4>() {
            Some(&w) => u32::from_le_bytes(w),
            None => {
                let k = data.len();
                (data[0] as u32 | (data[k / 2] as u32) << (8 * (k / 2)) | (data[k - 1] as u32) << (8 * (k - 1)))
                    << (32 - 8 * k)
            }
        } >> (32 - 8 * n)
            << (32 - 8 * n);
        let (sum, inner) = weigh(w & LANES, w >> 8 & LANES);
        *b += n as u32 * *a + inner;
        *a += sum;
    }

    /// Continues an Adler-32. The blocks of up to sixteen words have a length that the compiler doesn't know, so that
    /// it keeps the loop over their words, which needs fewer registers than the unrolled one.
    pub(in super::super) fn adler(adler: u32, data: &[u8]) -> u32 {
        let (mut a, mut b) = (adler & 0xffff, adler >> 16);
        let (words, rest) = data.as_chunks::<4>();
        for chunk in words.chunks(CHUNK / 4) {
            for block in chunk.chunks(16) {
                sums(&mut a, &mut b, block);
            }
            a %= MOD;
            b %= MOD;
        }
        last(&mut a, &mut b, data, rest.len());
        b % MOD << 16 | a % MOD
    }
}
#[cfg(not(any(target_pointer_width = "64", target_family = "wasm")))]
pub(super) use narrow::{adler as adler_short, adler as adler_words};

/// Continues an Adler-32 in rows of 16 bytes, which the compiler makes SIMD instructions of. The bytes of each column add up in 16
/// bits, and so do these sums, before each row. That's enough for 22 rows. In the end, the sums of the columns are like one more row,
/// and those before the rows count 16 times.
///
/// The odd bytes are the first row, with zeros in front of them. So nothing has a tail.
pub(super) fn adler_columns(adler: u32, data: &[u8]) -> u32 {
    const N: usize = 16;
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    let (odd, mut rows) = data.as_rchunks::<N>();
    let (mut sums, mut n) = ([0u16; N], odd.len());
    for (s, &x) in sums.iter_mut().rev().zip(odd.iter().rev()) {
        *s = x as u16;
        no_unrolling();
    }
    loop {
        let (now, more) = rows.split_at(rows.len().min(21));
        let mut before = [0u16; N];
        for row in now {
            for ((s, all), &x) in sums.iter_mut().zip(&mut before).zip(row) {
                *all += *s;
                *s += x as u16;
            }
        }
        // This leaves out the row that is added next. With fewer bytes than that, it is a negative number.
        b = b.wrapping_add(((n + N * now.len()).wrapping_sub(N) as u32).wrapping_mul(a));
        for (&s, &all) in sums.iter().zip(&before) {
            a += s as u32;
            b = b.wrapping_add(a + N as u32 * all as u32);
            no_unrolling();
        }
        (a, b) = (a % MOD, b % MOD);
        if more.is_empty() {
            return b << 16 | a;
        }
        (rows, sums, n) = (more, [0; N], 0);
    }
}

/// Continues an Adler-32 in the best plain way.
pub(super) fn adler(adler: u32, data: &[u8]) -> u32 {
    if VECTORS { adler_columns(adler, data) } else { adler_words(adler, data) }
}
