//! Burrows-Wheeler Transform wrapper backed by [`libsais_rs`] v0.3.0.
//!
//! Preserves UB v3's [`BwtResult`] framing (`num_stripes == 1` on new encodes so no 28-byte
//! stripe table is emitted per block, while still validating legacy `num_stripes == 8` headers
//! and decoding via `libsais_rs` 24/128-way interleaved `biPSI` inverse BWT).

#[derive(Clone, Copy, Debug)]
pub struct BwtResult {
    pub primary: u32,
    pub num_stripes: u8,
    pub stripes: [u32; 7],
}

impl Default for BwtResult {
    fn default() -> Self {
        Self {
            primary: 1,
            num_stripes: 1,
            stripes: [0; 7],
        }
    }
}

/// Single-threaded forward Sentinel-BWT into `L` (`n` bytes) using [`libsais_rs`].
pub fn bwt_forward(t: &[u8]) -> (Vec<u8>, BwtResult) {
    bwt_forward_with_threads(t, 1)
}

/// Forward Sentinel-BWT into `L`, using up to `threads` scoped threads when `threads > 1`.
/// The result is the same at every thread count.
pub fn bwt_forward_with_threads(t: &[u8], threads: usize) -> (Vec<u8>, BwtResult) {
    let n = t.len();
    let mut res = BwtResult::default();
    if n == 0 {
        res.primary = 0;
        return (Vec::new(), res);
    }
    if n == 1 {
        res.primary = 1;
        return (vec![t[0]], res);
    }

    assert!(
        n <= i32::MAX as usize,
        "bwt_forward: block larger than i32::MAX bytes"
    );
    let mut out = vec![0u8; n];
    let mut work = vec![0i32; n];
    let threads = crate::worker_count(threads);
    let coded = if threads > 1 {
        libsais_rs::libsais_bwt_par(t, &mut out, &mut work, None, threads)
    } else {
        libsais_rs::libsais_bwt(t, &mut out, &mut work, None)
    };
    let primary = match coded {
        Ok(p) => p as u32,
        Err(e) => panic!("bwt_forward failed: {e}"),
    };
    res.primary = primary;
    (out, res)
}

/// Single-threaded inverse Sentinel-BWT into `out`.
pub fn bwt_inverse(l: &[u8], info: &BwtResult, out: &mut [u8]) -> bool {
    bwt_inverse_with_threads(l, info, out, 1)
}

/// Inverse Sentinel-BWT into `out`, using up to `threads` scoped threads when `threads > 1`.
pub fn bwt_inverse_with_threads(l: &[u8], info: &BwtResult, out: &mut [u8], threads: usize) -> bool {
    let n = l.len();
    if out.len() != n {
        return false;
    }
    if n == 0 {
        return true;
    }
    if info.primary < 1 || info.primary as usize > n {
        return false;
    }
    if n == 1 {
        out[0] = l[0];
        return true;
    }
    if info.num_stripes == 8 && n >= 1024 {
        for &st in &info.stripes {
            if st < 1 || st as usize > n {
                return false;
            }
        }
    }

    let mut work: Vec<i32> = Vec::new();
    if work.try_reserve_exact(n + 1).is_err() {
        return false;
    }
    work.resize(n + 1, 0);

    let threads = crate::worker_count(threads);
    if threads > 1 {
        libsais_rs::libsais_unbwt_par(l, out, &mut work, None, info.primary as i32, threads)
    } else {
        libsais_rs::libsais_unbwt(l, out, &mut work, None, info.primary as i32)
    }
    .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bwt_roundtrip_edges_1t_and_4t() {
        for &n in &[0usize, 1, 2, 3, 1023, 1024, 1025, 4096, 65_537, 300_000] {
            let mut data = vec![0u8; n];
            let mut s = 0x9E37_79B9u32;
            for b in &mut data {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = ((s >> 24) as u8) & 31;
            }
            let (l, info) = bwt_forward(&data);
            assert_eq!(info.num_stripes, 1);

            let mut out1 = vec![0u8; n];
            assert!(bwt_inverse(&l, &info, &mut out1), "1T inverse failed for n={n}");
            assert_eq!(out1, data, "1T BWT roundtrip mismatch for n={n}");

            let mut out4 = vec![0u8; n];
            assert!(
                bwt_inverse_with_threads(&l, &info, &mut out4, 4),
                "4T inverse failed for n={n}"
            );
            assert_eq!(out4, data, "4T BWT roundtrip mismatch for n={n}");
        }
    }

    #[test]
    fn bwt_forward_is_the_same_at_every_thread_count() {
        for n in [0usize, 1, 2, 1024, 65_537, 300_000, 4 << 20] {
            let mut s = 0x9E37_79B9u32;
            let mut noise = vec![0u8; n];
            for b in &mut noise {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *b = ((s >> 24) as u8) & 31;
            }
            // Long repeats and runs: the reduced problem of the suffix sort recurses.
            let period = noise.iter().take(1000).copied().cycle();
            let repeats = period.enumerate().map(|(i, b)| if i % 5000 < 700 { 0 } else { b }).take(n).collect();
            for data in [noise, repeats] {
                let (l, info) = bwt_forward(&data);
                for threads in [1, 2, 4, 8] {
                    let (l_mt, info_mt) = bwt_forward_with_threads(&data, threads);
                    assert!(l_mt == l, "n={n}, {threads}T: L differs");
                    assert_eq!(info_mt.primary, info.primary, "n={n}, {threads}T");
                    assert_eq!(info_mt.num_stripes, 1, "n={n}, {threads}T");
                }
            }
        }
    }

    #[test]
    fn bwt_inverse_rejects_corrupt_headers() {
        let data = vec![b'a'; 2048];
        let (l, mut info) = bwt_forward(&data);
        let mut out = vec![0u8; data.len()];

        let mut bad_out = vec![0u8; data.len() - 1];
        assert!(!bwt_inverse(&l, &info, &mut bad_out));

        info.primary = 0;
        assert!(!bwt_inverse(&l, &info, &mut out));
        info.primary = (data.len() + 1) as u32;
        assert!(!bwt_inverse(&l, &info, &mut out));

        let (_, valid) = bwt_forward(&data);
        let mut bad_stripes = valid;
        bad_stripes.num_stripes = 8;
        bad_stripes.stripes[0] = 0;
        assert!(!bwt_inverse(&l, &bad_stripes, &mut out));
        bad_stripes.stripes[0] = (data.len() + 1) as u32;
        assert!(!bwt_inverse(&l, &bad_stripes, &mut out));
    }
}
