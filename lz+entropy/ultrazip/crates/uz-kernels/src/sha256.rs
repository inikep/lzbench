//! SHA-256 (FIPS 180-4), one-shot and incremental.
//!
//! Blocks go through the SHA extensions of x86_64 when the CPU has them, else through portable
//! code; the digests are the same. The check is made at run time in every build, because these
//! instructions are not part of `x86-64-v3`. The register layout and the message schedule follow
//! Gulley et al., "Intel SHA Extensions" (Intel White Paper, 2013).

const INITIAL: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
const ROUND: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress_scalar(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for (k, word) in ROUND.into_iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            [a, b, c, d, e, f, g, h] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (prev, next) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *prev = prev.wrapping_add(next);
        }
    }
}

/// `compress_scalar` with the SHA extensions.
///
/// A register of message words holds the oldest word in its lowest lane. The two state registers
/// are named from their highest lane down, as `SHA256RNDS2` takes them: (a, b, e, f) and
/// (c, d, g, h).
///
/// # Safety
///
/// The CPU must have `sha`, `sse4.1` and `ssse3`. Code that does not enable these features itself
/// has to check them first and call this in an `unsafe` block. Nothing else is required.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
fn compress_ni(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_extract_epi32, _mm_loadu_si128, _mm_set_epi32,
        _mm_set_epi64x, _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32,
        _mm_shuffle_epi8, _mm_shuffle_epi32,
    };

    /// Four big-endian words of a block.
    #[inline]
    #[target_feature(enable = "ssse3")]
    fn load_words(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: `bytes` is a valid reference to exactly 16 readable bytes and
        // `_mm_loadu_si128` has no alignment requirement (SSE2 is baseline on x86_64).
        let words = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
        let swap = _mm_set_epi64x(0x0C0D_0E0F_0809_0A0B, 0x0405_0607_0001_0203);
        _mm_shuffle_epi8(words, swap)
    }

    /// Words `t..t + 4` of the schedule from the sixteen before them, `w0` the oldest four:
    /// `W[t] = W[t - 16] + s0(W[t - 15]) + W[t - 7] + s1(W[t - 2])`.
    #[inline]
    #[target_feature(enable = "sha,ssse3")]
    fn next_words(w0: __m128i, w1: __m128i, w2: __m128i, w3: __m128i) -> __m128i {
        let first_two = _mm_sha256msg1_epu32(w0, w1);
        let seven_back = _mm_alignr_epi8::<4>(w3, w2);
        _mm_sha256msg2_epu32(_mm_add_epi32(first_two, seven_back), w3)
    }

    /// Four rounds. After two of them the old (a, b, e, f) are the new (c, d, g, h): one register
    /// is computed, the other only changes its name. Doing that twice puts the names back.
    #[inline]
    #[target_feature(enable = "sha")]
    fn four_rounds(abef: __m128i, cdgh: __m128i, w: __m128i, k: &[u32; 4]) -> (__m128i, __m128i) {
        let [k0, k1, k2, k3] = k.map(|x| x as i32);
        let wk = _mm_add_epi32(w, _mm_set_epi32(k3, k2, k1, k0));
        let cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
        let abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(wk));
        (abef, cdgh)
    }

    let [a, b, c, d, e, f, g, h] = state.map(|x| x as i32);
    let mut abef = _mm_set_epi32(a, b, e, f);
    let mut cdgh = _mm_set_epi32(c, d, g, h);
    for [b0, b1, b2, b3] in blocks.as_flattened().as_chunks::<16>().0.as_chunks::<4>().0 {
        let (abef_before, cdgh_before) = (abef, cdgh);
        let (mut w0, mut w1) = (load_words(b0), load_words(b1));
        let (mut w2, mut w3) = (load_words(b2), load_words(b3));
        let sixteens = ROUND.as_chunks::<4>().0.as_chunks::<4>().0;
        for (i, [k0, k1, k2, k3]) in sixteens.iter().enumerate() {
            if i > 0 {
                w0 = next_words(w0, w1, w2, w3);
                w1 = next_words(w1, w2, w3, w0);
                w2 = next_words(w2, w3, w0, w1);
                w3 = next_words(w3, w0, w1, w2);
            }
            (abef, cdgh) = four_rounds(abef, cdgh, w0, k0);
            (abef, cdgh) = four_rounds(abef, cdgh, w1, k1);
            (abef, cdgh) = four_rounds(abef, cdgh, w2, k2);
            (abef, cdgh) = four_rounds(abef, cdgh, w3, k3);
        }
        abef = _mm_add_epi32(abef, abef_before);
        cdgh = _mm_add_epi32(cdgh, cdgh_before);
    }
    *state = [
        _mm_extract_epi32::<3>(abef),
        _mm_extract_epi32::<2>(abef),
        _mm_extract_epi32::<3>(cdgh),
        _mm_extract_epi32::<2>(cdgh),
        _mm_extract_epi32::<1>(abef),
        _mm_extract_epi32::<0>(abef),
        _mm_extract_epi32::<1>(cdgh),
        _mm_extract_epi32::<0>(cdgh),
    ]
    .map(|x| x as u32);
}

fn compress(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sha")
            && std::is_x86_feature_detected!("sse4.1")
            && std::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: compress_ni's only precondition is CPU support for its target features;
            // sha, sse4.1 and ssse3 were just verified via is_x86_feature_detected!.
            return unsafe { compress_ni(state, blocks) };
        }
    }
    compress_scalar(state, blocks);
}

/// Incremental SHA-256 hasher.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    /// Bytes waiting in `buf`, never a whole block between two calls.
    buf_len: usize,
    total: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Creates a hasher in the FIPS 180-4 initial state.
    pub fn new() -> Self {
        Self {
            state: INITIAL,
            buf: [0; 64],
            buf_len: 0,
            total: 0,
        }
    }

    /// Absorbs `data`.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            compress(&mut self.state, std::slice::from_ref(&self.buf));
            self.buf_len = 0;
        }
        let (blocks, tail) = data.as_chunks::<64>();
        compress(&mut self.state, blocks);
        self.buf[..tail.len()].copy_from_slice(tail);
        self.buf_len = tail.len();
    }

    /// Returns the digest of everything absorbed.
    pub fn finalize(mut self) -> [u8; 32] {
        // A one bit, zeros, and the length in bits at the end of a block: the length takes eight
        // bytes, so it goes to a second block when more than 55 bytes wait.
        let mut last = [[0u8; 64]; 2];
        let blocks = if self.buf_len < 56 { 1 } else { 2 };
        let bytes = last.as_flattened_mut();
        bytes[..self.buf_len].copy_from_slice(&self.buf[..self.buf_len]);
        bytes[self.buf_len] = 0x80;
        bytes[64 * blocks - 8..64 * blocks]
            .copy_from_slice(&self.total.wrapping_mul(8).to_be_bytes());
        compress(&mut self.state, &last[..blocks]);
        digest(self.state)
    }
}

fn digest(state: [u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
        *bytes = word.to_be_bytes();
    }
    out
}

/// SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

/// Lowercase hex of a digest.
pub fn sha256_hex(digest: &[u8; 32]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(64);
    for b in digest {
        let _ = write!(s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64-bit LCG, upper half first.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 32
        }

        fn bytes(&mut self, len: usize) -> Vec<u8> {
            (0..len).map(|_| (self.next() >> 24) as u8).collect()
        }
    }

    /// The digest from the portable code alone, with the padding written out.
    fn portable(data: &[u8]) -> [u8; 32] {
        let mut msg = data.to_vec();
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
        let mut state = INITIAL;
        compress_scalar(&mut state, msg.as_chunks::<64>().0);
        digest(state)
    }

    #[test]
    fn fips_180_4_vectors() {
        let million_a = vec![b'a'; 1_000_000];
        let cases: [(&[u8], &str); 5] = [
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                b"abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn\
                  hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
            (
                &million_a,
                "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
            ),
        ];
        for (msg, want) in cases {
            let len = msg.len();
            assert_eq!(sha256_hex(&sha256(msg)), want, "{len} bytes");
            assert_eq!(sha256_hex(&portable(msg)), want, "portable, {len} bytes");
        }
    }

    /// Every length to 1024 and some longer ones, at four alignments, in one piece and in random
    /// parts. At every cut a clone takes the rest in one piece.
    #[test]
    fn lengths_alignments_splits_and_clones_match_the_portable_code() {
        let mut rng = Lcg(1);
        let data = rng.bytes(10_016);
        for len in (0..=1024).chain([4095, 4096, 4097, 10_000]) {
            for start in [0, 1, 7, 16] {
                let msg = &data[start..start + len];
                let want = portable(msg);
                assert_eq!(sha256(msg), want, "len {len}, start {start}");
                let mut h = Sha256::new();
                let mut rest = msg;
                while !rest.is_empty() {
                    // Empty parts, single bytes, parts around a block and longer runs.
                    let part = match rng.next() % 4 {
                        0 => 0,
                        1 => 1,
                        2 => 60 + rng.next() as usize % 10,
                        _ => rng.next() as usize % 1000,
                    };
                    let (now, later) = rest.split_at(part.min(rest.len()));
                    h.update(now);
                    rest = later;
                    let mut copy = h.clone();
                    copy.update(rest);
                    let copy = copy.finalize();
                    assert_eq!(copy, want, "len {len}, start {start}, clone");
                }
                assert_eq!(h.finalize(), want, "len {len}, start {start}, in parts");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sha_extensions_match_the_portable_code_from_any_state() {
        if !std::is_x86_feature_detected!("sha")
            || !std::is_x86_feature_detected!("sse4.1")
            || !std::is_x86_feature_detected!("ssse3")
        {
            return;
        }
        let mut rng = Lcg(2);
        for blocks in (0..=16).cycle().take(1000) {
            let state: [u32; 8] = std::array::from_fn(|_| rng.next() as u32);
            // One byte in: the blocks are not aligned.
            let bytes = rng.bytes(1 + 64 * blocks);
            let msg = bytes[1..].as_chunks::<64>().0;
            let (mut want, mut got) = (state, state);
            compress_scalar(&mut want, msg);
            // SAFETY: The three required CPU features were detected above.
            unsafe { compress_ni(&mut got, msg) };
            assert_eq!(got, want, "{blocks} blocks");
        }
    }

    #[test]
    #[ignore]
    fn bench_sha256_throughput() {
        use std::time::Instant;
        let data = Lcg(3).bytes(64 << 20);
        for (name, hash) in [
            ("sha256", sha256 as fn(&[u8]) -> [u8; 32]),
            ("portable", portable),
        ] {
            let start = Instant::now();
            std::hint::black_box(hash(std::hint::black_box(&data)));
            let mib_s = 64.0 / start.elapsed().as_secs_f64();
            println!("{name}: {mib_s:.0} MiB/s");
        }
    }
}
