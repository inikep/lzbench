//! Fast IEEE 802.3 CRC-32 (0xEDB8_8320) matching `src/lz/lz.h` and `src/bwt/crc32.h`.
//! Uses 4x128-bit PCLMULQDQ folding + Barrett reduction on x86_64 (when supported),
//! with a compile-time `const fn` slice-by-8 fallback (zero `OnceLock` overhead).

const fn make_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut b = 0;
        while b < 8 {
            c = (c >> 1) ^ (0xEDB8_8320u32 & 0u32.wrapping_sub(c & 1));
            b += 1;
        }
        t[0][i as usize] = c;
        i += 1;
    }
    let mut s = 1usize;
    while s < 8 {
        let mut j = 0usize;
        while j < 256 {
            let prev = t[s - 1][j];
            t[s][j] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            j += 1;
        }
        s += 1;
    }
    t
}

static TABLES: [[u32; 256]; 8] = make_tables();

#[inline]
fn crc32_slice_by_8(mut crc: u32, mut p: &[u8]) -> u32 {
    let t = &TABLES;
    crc = !crc;
    while p.len() >= 8 {
        let lo = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
        let hi = u32::from_le_bytes([p[4], p[5], p[6], p[7]]);
        crc ^= lo;
        crc = t[7][(crc & 0xFF) as usize]
            ^ t[6][((crc >> 8) & 0xFF) as usize]
            ^ t[5][((crc >> 16) & 0xFF) as usize]
            ^ t[4][(crc >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
        p = &p[8..];
    }
    for &b in p {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse4.1")]
fn crc32_pclmul(crc: u32, buf: &[u8]) -> u32 {
    use std::arch::x86_64::{
        __m128i, _mm_and_si128, _mm_clmulepi64_si128, _mm_cvtsi32_si128, _mm_extract_epi32,
        _mm_loadu_si128, _mm_set_epi64x, _mm_srli_si128, _mm_xor_si128,
    };

    // Bit-reflected IEEE 802.3 CRC-32 folding constants (Gopal et al., Intel 2009):
    // K1 = rev32(x^544 mod P) << 1, K2 = rev32(x^480 mod P) << 1
    // K3 = rev32(x^160 mod P) << 1, K4 = rev32(x^96  mod P) << 1
    // K5 = rev32(x^64  mod P) << 1
    // MU = rev33(floor(x^64 / P)),  POLY = rev33(P)
    const K1: i64 = 0x1_5444_2BD4;
    const K2: i64 = 0x1_C6E4_1596;
    const K3: i64 = 0x1_7519_97D0;
    const K4: i64 = 0x0_CCAA_009E;
    const K5: i64 = 0x1_63CD_6124;
    const MU: i64 = 0x1_F701_1641;
    const POLY: i64 = 0x1_DB71_0641;

    #[inline(always)]
    fn load128(b: &[u8; 16]) -> __m128i {
        // SAFETY: `b` is a valid reference to exactly 16 readable bytes and
        // `_mm_loadu_si128` has no alignment requirement (SSE2 is baseline on x86_64).
        unsafe { _mm_loadu_si128(b.as_ptr().cast()) }
    }

    let (blocks, tail) = buf.as_chunks::<16>();
    if blocks.len() < 4 {
        return crc32_slice_by_8(crc, buf);
    }
    let (first, rest) = blocks.split_at(4);

    let mut x0 = load128(&first[0]);
    let mut x1 = load128(&first[1]);
    let mut x2 = load128(&first[2]);
    let mut x3 = load128(&first[3]);

    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128((!crc) as i32));

    let k1k2 = _mm_set_epi64x(K2, K1);

    // 4x128-bit (64-byte) parallel folding loop.
    let (quads, rem_blocks) = rest.as_chunks::<4>();
    for q in quads {
        let (y0, y1, y2, y3) = (load128(&q[0]), load128(&q[1]), load128(&q[2]), load128(&q[3]));

        let t0_lo = _mm_clmulepi64_si128::<0x00>(x0, k1k2);
        let t0_hi = _mm_clmulepi64_si128::<0x11>(x0, k1k2);
        let t1_lo = _mm_clmulepi64_si128::<0x00>(x1, k1k2);
        let t1_hi = _mm_clmulepi64_si128::<0x11>(x1, k1k2);
        let t2_lo = _mm_clmulepi64_si128::<0x00>(x2, k1k2);
        let t2_hi = _mm_clmulepi64_si128::<0x11>(x2, k1k2);
        let t3_lo = _mm_clmulepi64_si128::<0x00>(x3, k1k2);
        let t3_hi = _mm_clmulepi64_si128::<0x11>(x3, k1k2);

        x0 = _mm_xor_si128(_mm_xor_si128(t0_lo, t0_hi), y0);
        x1 = _mm_xor_si128(_mm_xor_si128(t1_lo, t1_hi), y1);
        x2 = _mm_xor_si128(_mm_xor_si128(t2_lo, t2_hi), y2);
        x3 = _mm_xor_si128(_mm_xor_si128(t3_lo, t3_hi), y3);
    }

    // Fold 4x128 -> 1x128 using K3/K4.
    let k3k4 = _mm_set_epi64x(K4, K3);
    x1 = _mm_xor_si128(
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x0, k3k4),
            _mm_clmulepi64_si128::<0x11>(x0, k3k4),
        ),
        x1,
    );
    x2 = _mm_xor_si128(
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x1, k3k4),
            _mm_clmulepi64_si128::<0x11>(x1, k3k4),
        ),
        x2,
    );
    let mut x = _mm_xor_si128(
        _mm_xor_si128(
            _mm_clmulepi64_si128::<0x00>(x2, k3k4),
            _mm_clmulepi64_si128::<0x11>(x2, k3k4),
        ),
        x3,
    );

    // Fold remaining 16-byte chunks.
    for b in rem_blocks {
        let y = load128(b);
        x = _mm_xor_si128(
            _mm_xor_si128(
                _mm_clmulepi64_si128::<0x00>(x, k3k4),
                _mm_clmulepi64_si128::<0x11>(x, k3k4),
            ),
            y,
        );
    }

    // Fold 128-bit -> 64-bit.
    let mask32 = _mm_set_epi64x(0, 0xFFFF_FFFF);
    let k4k5 = _mm_set_epi64x(K5, K4);
    let x_hi = _mm_srli_si128::<8>(x);
    let x96 = _mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x, k4k5), x_hi);
    let x64 = _mm_xor_si128(
        _mm_clmulepi64_si128::<0x10>(_mm_and_si128(x96, mask32), k4k5),
        _mm_srli_si128::<4>(x96),
    );

    // Barrett reduction 64-bit -> 32-bit.
    let mu_poly = _mm_set_epi64x(POLY, MU);
    let q = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(x64, mask32), mu_poly);
    let p = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(q, mask32), mu_poly);
    let res = _mm_xor_si128(x64, p);
    let mut state = !(_mm_extract_epi32::<1>(res) as u32);

    if !tail.is_empty() {
        state = crc32_slice_by_8(state, tail);
    }
    state
}

#[inline]
pub fn crc32_update(crc: u32, p: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if p.len() >= 64
            && std::is_x86_feature_detected!("pclmulqdq")
            && std::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: crc32_pclmul's only precondition is CPU support for its target
            // features; pclmulqdq and sse4.1 were just verified via is_x86_feature_detected!.
            return unsafe { crc32_pclmul(crc, p) };
        }
    }
    crc32_slice_by_8(crc, p)
}

#[inline]
pub fn crc32(p: &[u8]) -> u32 {
    crc32_update(0, p)
}

#[inline]
fn gf2_matrix_times(mat: &[u32; 32], mut vec: u32) -> u32 {
    let mut sum = 0u32;
    let mut i = 0usize;
    while vec != 0 {
        if (vec & 1) != 0 {
            sum ^= mat[i];
        }
        vec >>= 1;
        i += 1;
    }
    sum
}

#[inline]
fn gf2_matrix_square(square: &mut [u32; 32], mat: &[u32; 32]) {
    for (sq, &m) in square.iter_mut().zip(mat) {
        *sq = gf2_matrix_times(mat, m);
    }
}

/// Combine two IEEE 802.3 CRC-32 values: `crc32(A || B) = crc32_combine(crc32(A), crc32(B), B.len())`.
/// Runs in O(log(len2)) time via GF(2) matrix squaring.
pub fn crc32_combine(mut crc1: u32, crc2: u32, mut len2: u64) -> u32 {
    if len2 == 0 {
        return crc1;
    }
    let mut odd = [0u32; 32];
    let mut even = [0u32; 32];
    odd[0] = 0xEDB8_8320;
    for (n, o) in odd.iter_mut().enumerate().skip(1) {
        *o = 1u32 << (n - 1);
    }
    gf2_matrix_square(&mut even, &odd);
    gf2_matrix_square(&mut odd, &even);

    loop {
        gf2_matrix_square(&mut even, &odd);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&even, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
        gf2_matrix_square(&mut odd, &even);
        if (len2 & 1) != 0 {
            crc1 = gf2_matrix_times(&odd, crc1);
        }
        len2 >>= 1;
        if len2 == 0 {
            break;
        }
    }
    crc1 ^ crc2
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_scalar_ref(mut crc: u32, p: &[u8]) -> u32 {
        crc = !crc;
        for &b in p {
            crc ^= b as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & 0u32.wrapping_sub(crc & 1));
            }
        }
        !crc
    }

    #[test]
    fn test_crc32_exact_parity() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_slice_by_8(0, b"123456789"), 0xCBF4_3926);

        // Deterministic PRNG buffer covering 0..257 bytes + misaligned offsets
        let mut buf = vec![0u8; 4096];
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for b in &mut buf {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        for len in 0..=257 {
            let expected = crc32_scalar_ref(0, &buf[..len]);
            assert_eq!(crc32(&buf[..len]), expected, "len={len}");
            assert_eq!(crc32_slice_by_8(0, &buf[..len]), expected, "sb8 len={len}");
            // Also test non-zero initial crc
            let expected2 = crc32_scalar_ref(0x1234_5678, &buf[..len]);
            assert_eq!(crc32_update(0x1234_5678, &buf[..len]), expected2, "init len={len}");
        }
        // Misaligned slices
        for off in 1..32 {
            for len in [64, 65, 79, 80, 127, 128, 129, 255, 513, 1024] {
                let sl = &buf[off..off + len];
                let expected = crc32_scalar_ref(0, sl);
                assert_eq!(crc32(sl), expected, "off={off} len={len}");
            }
        }
        // Random 1 MB + streaming split equivalence
        let mut big = vec![0u8; 1 << 20];
        for b in &mut big {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        let exp_big = crc32_scalar_ref(0, &big);
        assert_eq!(crc32(&big), exp_big);
        assert_eq!(crc32_slice_by_8(0, &big), exp_big);
        let split = crc32_update(crc32(&big[..123_457]), &big[123_457..]);
        assert_eq!(split, exp_big);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pclmul_matches_scalar_at_fold_boundaries() {
        if !std::is_x86_feature_detected!("pclmulqdq")
            || !std::is_x86_feature_detected!("sse4.1")
        {
            return;
        }

        let bytes: [u8; 260] = std::array::from_fn(|i| (i * 193 + 17) as u8);
        for offset in [0, 1, 3] {
            for len in [0, 63, 64, 65, 79, 80, 81, 127, 128, 129, 255, 256, 257] {
                let input = &bytes[offset..offset + len];
                for crc in [0, u32::MAX, 0x1234_5678] {
                    // SAFETY: Both required CPU features were detected above.
                    let folded = unsafe { crc32_pclmul(crc, input) };
                    assert_eq!(folded, crc32_scalar_ref(crc, input), "offset={offset} len={len} crc={crc}");
                }
            }
        }
    }

    #[test]
    fn test_crc32_combine_parity() {
        assert_eq!(crc32_combine(0, 0, 0), 0);
        assert_eq!(crc32_combine(0xCBF4_3926, 0, 0), 0xCBF4_3926);
        assert_eq!(crc32_combine(0, crc32(b"123456789"), 9), 0xCBF4_3926);
        for split in 0..=9 {
            let c1 = crc32(&b"123456789"[..split]);
            let c2 = crc32(&b"123456789"[split..]);
            assert_eq!(
                crc32_combine(c1, c2, (9 - split) as u64),
                0xCBF4_3926,
                "123456789 split={split}"
            );
        }

        // 5 MiB deterministic buffer: test split points including 0, 1, odd sizes, 4 MiB, full length
        let total = (4 << 20) + 123_457;
        let mut buf = vec![0u8; total];
        let mut s = 0xD1B5_4A32_D192_ED03u64;
        for b in &mut buf {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 56) as u8;
        }
        let full = crc32(&buf);
        let splits = [
            0usize,
            1,
            2,
            3,
            7,
            8,
            15,
            16,
            63,
            64,
            65,
            255,
            257,
            4095,
            4096,
            65_537,
            1 << 20,
            total - (4 << 20),
            4 << 20,
            total - 1,
            total,
        ];
        for &sp in &splits {
            let c1 = crc32(&buf[..sp]);
            let c2 = crc32(&buf[sp..]);
            let len2 = (total - sp) as u64;
            assert_eq!(crc32_combine(c1, c2, len2), full, "split={sp} len2={len2}");
        }

        // Multi-chunk combine across uneven chunks
        let mut combined = 0u32;
        let mut off = 0usize;
        for &chunk_len in &[0usize, 1, 13, 64, 4097, 1 << 20, 3 << 20, total] {
            if off >= total {
                break;
            }
            let end = (off + chunk_len).min(total);
            let sub = &buf[off..end];
            combined = crc32_combine(combined, crc32(sub), sub.len() as u64);
            off = end;
        }
        assert_eq!(combined, full);
    }

    #[test]
    fn test_crc32_enwik8_10m() {
        let p = std::path::Path::new(r"C:\Users\dev\Desktop\IA workspace\ultra-zip\corpus\files\enwik8-10M");
        if !p.exists() {
            return;
        }
        let data = std::fs::read(p).expect("read enwik8-10M");
        assert_eq!(crc32(&data), crc32_slice_by_8(0, &data));
    }

    #[test]
    #[ignore]
    fn bench_crc32_throughput() {
        use std::time::Instant;
        let mut buf = vec![0u8; 16 << 20];
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut buf {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 56) as u8;
        }
        let iters = 32usize;
        // Warmup
        let mut acc = 0u32;
        acc ^= crc32_slice_by_8(0, &buf);
        acc ^= crc32(&buf);

        let t0 = Instant::now();
        for _ in 0..iters {
            acc ^= crc32_slice_by_8(0, std::hint::black_box(&buf));
        }
        let dt_sb8 = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..iters {
            acc ^= crc32(std::hint::black_box(&buf));
        }
        let dt_pcl = t1.elapsed().as_secs_f64();

        let total_gb = (buf.len() * iters) as f64 / 1e9;
        println!(
            "CRC32 (16MB x {iters}, acc={acc:08x}): slice-by-8 = {:.2} GB/s ({:.2}ms/16MB) | pclmul = {:.2} GB/s ({:.2}ms/16MB)",
            total_gb / dt_sb8,
            dt_sb8 * 1000.0 / iters as f64,
            total_gb / dt_pcl,
            dt_pcl * 1000.0 / iters as f64,
        );
    }
}
