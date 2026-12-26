//! Fast Deterministic Distributional-Neighborhood Word-Code Clusterer (`sem_cluster.h`).
//! 100% deterministic across platforms/threads, zero wire-format change, zero decoder overhead.

/// Word-id layout and k-means schedule for [`semantic_cluster_2b`].
#[derive(Clone, Copy, Debug)]
pub struct Cluster2bParams {
    /// Number of 1-byte codes (anchor candidates).
    pub n1: usize,
    /// Number of 2-byte codes to permute.
    pub n2: usize,
    pub rev_inside: bool,
    pub balanced: bool,
    pub n_anchors: usize,
    pub n_iters: usize,
}

pub fn semantic_cluster_2b<GetWord, FindCode>(
    p: &[u8],
    params: &Cluster2bParams,
    mut get_word: GetWord,
    mut find_code: FindCode,
) -> Vec<usize>
where
    GetWord: FnMut(usize) -> &'static [u8],
    FindCode: FnMut(&[u8]) -> i32,
{
    semantic_cluster_2b_ref(p, params, |idx| get_word(idx), |w| find_code(w))
}

pub fn semantic_cluster_2b_ref<'a, GetWord, FindCode>(
    p: &[u8],
    params: &Cluster2bParams,
    mut get_word: GetWord,
    mut find_code: FindCode,
) -> Vec<usize>
where
    GetWord: FnMut(usize) -> &'a [u8],
    FindCode: FnMut(&[u8]) -> i32,
{
    let Cluster2bParams { n1, n2, rev_inside, balanced, n_anchors, n_iters } = *params;
    let mut perm_out: Vec<usize> = (0..n2).collect();
    if n2 < 256 || n1 < 16 || n_iters == 0 {
        return perm_out;
    }

    let a_cnt = n_anchors.min(n1);
    let d_dim = 2 * a_cnt + 16;
    let mut feat = vec![0.0f32; n2 * d_dim];

    #[inline]
    fn punct_bin(c: u8) -> usize {
        match c {
            b' ' => 0,
            b',' => 1,
            b'.' => 2,
            b'\n' | b'\r' => 3,
            b'[' | b'(' | b'<' => 4,
            b']' | b')' | b'>' => 5,
            b'=' | b':' | b';' => 6,
            _ => 7,
        }
    }
    #[inline]
    fn is_a(c: u8) -> bool {
        (c | 32).wrapping_sub(b'a') < 26
    }

    let scan_lim = p.len().min(32usize << 20);
    let mut prev_code: i32 = -1;
    let mut prev_sep: u8 = b'\n';
    let mut i = 0usize;
    while i < scan_lim {
        if is_a(p[i]) {
            let mut j = i + 1;
            while j < scan_lim && is_a(p[j]) {
                j += 1;
            }
            let len = j - i;
            let cur_code = if (2..=24).contains(&len) {
                find_code(&p[i..j])
            } else {
                -1
            };
            let next_sep = if j < scan_lim { p[j] } else { b'\n' };
            if cur_code >= n1 as i32 && cur_code < (n1 + n2) as i32 {
                let base = (cur_code as usize - n1) * d_dim;
                if prev_code >= 0 && (prev_code as usize) < a_cnt {
                    feat[base + prev_code as usize] += 1.0;
                }
                feat[base + 2 * a_cnt + punct_bin(prev_sep)] += 0.35;
                feat[base + 2 * a_cnt + 8 + punct_bin(next_sep)] += 0.35;
            }
            if prev_code >= n1 as i32
                && prev_code < (n1 + n2) as i32
                && cur_code >= 0
                && (cur_code as usize) < a_cnt
            {
                let base = (prev_code as usize - n1) * d_dim;
                feat[base + a_cnt + cur_code as usize] += 1.0;
            }
            prev_code = cur_code;
            prev_sep = next_sep;
            i = j;
        } else {
            if p[i] != b' ' {
                prev_code = -1;
            }
            prev_sep = p[i];
            i += 1;
        }
    }

    // Log1p damping + L2 normalization
    for k in 0..n2 {
        let f = &mut feat[k * d_dim..(k + 1) * d_dim];
        let mut norm2 = 1e-6f32;
        for v in f.iter_mut() {
            if *v > 0.0 {
                *v = v.ln_1p();
            }
            norm2 += *v * *v;
        }
        let inv = 1.0f32 / norm2.sqrt();
        for v in f.iter_mut() {
            *v *= inv;
        }
    }

    let k_clusters = n2.div_ceil(128);
    let mut cent = vec![0.0f32; k_clusters * d_dim];
    for c in 0..k_clusters {
        let src = (c * n2) / k_clusters;
        cent[c * d_dim..(c + 1) * d_dim].copy_from_slice(&feat[src * d_dim..(src + 1) * d_dim]);
    }

    let mut assign = vec![0usize; n2];
    let mut new_cent = vec![0.0f32; k_clusters * d_dim];
    let mut cnt = vec![0usize; k_clusters];

    for _ in 0..n_iters {
        new_cent.fill(0.0);
        cnt.fill(0);
        for k in 0..n2 {
            let f = &feat[k * d_dim..(k + 1) * d_dim];
            let mut best_c = 0usize;
            let mut best_dot = -1e9f32;
            for c in 0..k_clusters {
                let ce = &cent[c * d_dim..(c + 1) * d_dim];
                let mut dot = 0.0f32;
                for d in 0..d_dim {
                    dot += f[d] * ce[d];
                }
                if dot > best_dot {
                    best_dot = dot;
                    best_c = c;
                }
            }
            assign[k] = best_c;
            cnt[best_c] += 1;
            let nc = &mut new_cent[best_c * d_dim..(best_c + 1) * d_dim];
            for d in 0..d_dim {
                nc[d] += f[d];
            }
        }
        for c in 0..k_clusters {
            if cnt[c] == 0 {
                continue;
            }
            let nc = &new_cent[c * d_dim..(c + 1) * d_dim];
            let mut norm2 = 1e-6f32;
            for &v in nc {
                norm2 += v * v;
            }
            let inv = 1.0f32 / norm2.sqrt();
            let ce = &mut cent[c * d_dim..(c + 1) * d_dim];
            for d in 0..d_dim {
                ce[d] = nc[d] * inv;
            }
        }
    }

    if balanced {
        cnt.fill(0);
        for k in 0..n2 {
            let f = &feat[k * d_dim..(k + 1) * d_dim];
            let mut best_c = 0usize;
            let mut best_dot = -1e9f32;
            for c in 0..k_clusters {
                if cnt[c] >= 128 {
                    continue;
                }
                let ce = &cent[c * d_dim..(c + 1) * d_dim];
                let mut dot = 0.0f32;
                for d in 0..d_dim {
                    dot += f[d] * ce[d];
                }
                if dot > best_dot {
                    best_dot = dot;
                    best_c = c;
                }
            }
            assign[k] = best_c;
            cnt[best_c] += 1;
        }
    }

    let mut corder = Vec::with_capacity(k_clusters);
    let mut used = vec![false; k_clusters];
    let mut cur = 0usize;
    used[0] = true;
    corder.push(0);
    for _ in 1..k_clusters {
        let mut best_n = 0usize;
        let mut best_d = -1e9f32;
        let cc = &cent[cur * d_dim..(cur + 1) * d_dim];
        for c in 0..k_clusters {
            if used[c] {
                continue;
            }
            let cn = &cent[c * d_dim..(c + 1) * d_dim];
            let mut dot = 0.0f32;
            for d in 0..d_dim {
                dot += cc[d] * cn[d];
            }
            if dot > best_d {
                best_d = dot;
                best_n = c;
            }
        }
        used[best_n] = true;
        corder.push(best_n);
        cur = best_n;
    }
    let mut crank = vec![0usize; k_clusters];
    for (idx, &c) in corder.iter().enumerate() {
        crank[c] = idx;
    }

    perm_out.sort_unstable_by(|&a, &b| {
        let ra = crank[assign[a]];
        let rb = crank[assign[b]];
        if ra != rb {
            return ra.cmp(&rb);
        }
        let wa = get_word(a);
        let wb = get_word(b);
        if rev_inside {
            let ml = wa.len().min(wb.len());
            for k in 1..=ml {
                let ca = wa[wa.len() - k];
                let cb = wb[wb.len() - k];
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            wa.len().cmp(&wb.len())
        } else {
            wa.cmp(wb)
        }
    });

    perm_out
}

mod mdl_detail {
    #[derive(Clone, Copy, Default)]
    pub struct Obs {
        pub ft: u16,
        pub c: u32,
    }

    /// Stores even/odd u64 lane vectors `ev`/`od` as 8 consecutive u64s in natural order.
    ///
    /// # Safety
    /// The CPU must support AVX2 and `dst` must be valid for writes of 8 `u64`s (64 bytes).
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_deinterleaved_u64x8(
        dst: *mut u64,
        ev: std::arch::x86_64::__m256i,
        od: std::arch::x86_64::__m256i,
    ) {
        use std::arch::x86_64::{
            __m256i, _mm256_permute2x128_si256, _mm256_storeu_si256, _mm256_unpackhi_epi64,
            _mm256_unpacklo_epi64,
        };
        let lo = _mm256_unpacklo_epi64(ev, od);
        let hi = _mm256_unpackhi_epi64(ev, od);
        let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
        let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
        // SAFETY: caller guarantees dst has space for 8 u64s (64 bytes).
        unsafe {
            _mm256_storeu_si256(dst as *mut __m256i, out0);
            _mm256_storeu_si256(dst.add(4) as *mut __m256i, out1);
        }
    }

    /// Computes `neg_buf[g] = sum over o of o.c * ln_cnt[o.ft * k_usize + g]` for `g < k_usize`.
    ///
    /// # Safety
    /// The CPU must support AVX2, `neg_buf.len() >= k_usize`, and every `o` in `obs` must
    /// satisfy `(o.ft as usize + 1) * k_usize <= ln_cnt.len()`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    pub unsafe fn accum_neg_avx2(obs: &[Obs], ln_cnt: &[u32], k_usize: usize, neg_buf: &mut [u64]) {
        use std::arch::x86_64::{
            __m256i, _mm256_add_epi64, _mm256_loadu_si256, _mm256_mul_epu32, _mm256_set1_epi32,
            _mm256_setzero_si256, _mm256_srli_epi64, _mm256_storeu_si256,
        };
        let ln_ptr = ln_cnt.as_ptr();
        let neg_ptr = neg_buf.as_mut_ptr();

        if k_usize == 32 {
            // All 32 u64 accumulators stay resident in 8 YMM registers across the entire obs loop.
            let z = _mm256_setzero_si256();
            let (mut a0e, mut a0o, mut a1e, mut a1o) = (z, z, z, z);
            let (mut a2e, mut a2o, mut a3e, mut a3o) = (z, z, z, z);
            for o in obs {
                let vc = _mm256_set1_epi32(o.c as i32);
                let base = (o.ft as usize) * 32;
                // SAFETY: k_usize == 32, so base + 32 = (o.ft + 1) * k_usize <= ln_cnt.len()
                // by this fn's contract; loadu has no alignment requirement.
                let (r0, r1, r2, r3) = unsafe {
                    (
                        _mm256_loadu_si256(ln_ptr.add(base) as *const __m256i),
                        _mm256_loadu_si256(ln_ptr.add(base + 8) as *const __m256i),
                        _mm256_loadu_si256(ln_ptr.add(base + 16) as *const __m256i),
                        _mm256_loadu_si256(ln_ptr.add(base + 24) as *const __m256i),
                    )
                };
                a0e = _mm256_add_epi64(a0e, _mm256_mul_epu32(r0, vc));
                a0o = _mm256_add_epi64(a0o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r0), vc));
                a1e = _mm256_add_epi64(a1e, _mm256_mul_epu32(r1, vc));
                a1o = _mm256_add_epi64(a1o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r1), vc));
                a2e = _mm256_add_epi64(a2e, _mm256_mul_epu32(r2, vc));
                a2o = _mm256_add_epi64(a2o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r2), vc));
                a3e = _mm256_add_epi64(a3e, _mm256_mul_epu32(r3, vc));
                a3o = _mm256_add_epi64(a3o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r3), vc));
            }
            // SAFETY: AVX2 is enabled in this fn; neg_buf.len() >= k_usize == 32 (contract),
            // so the four 8-u64 stores at offsets 0, 8, 16, 24 are in bounds.
            unsafe {
                store_deinterleaved_u64x8(neg_ptr, a0e, a0o);
                store_deinterleaved_u64x8(neg_ptr.add(8), a1e, a1o);
                store_deinterleaved_u64x8(neg_ptr.add(16), a2e, a2o);
                store_deinterleaved_u64x8(neg_ptr.add(24), a3e, a3o);
            }
            return;
        }

        if k_usize == 16 {
            let z = _mm256_setzero_si256();
            let (mut a0e, mut a0o, mut a1e, mut a1o) = (z, z, z, z);
            for o in obs {
                let vc = _mm256_set1_epi32(o.c as i32);
                let base = (o.ft as usize) * 16;
                // SAFETY: k_usize == 16, so base + 16 = (o.ft + 1) * k_usize <= ln_cnt.len()
                // by this fn's contract; loadu has no alignment requirement.
                let (r0, r1) = unsafe {
                    (
                        _mm256_loadu_si256(ln_ptr.add(base) as *const __m256i),
                        _mm256_loadu_si256(ln_ptr.add(base + 8) as *const __m256i),
                    )
                };
                a0e = _mm256_add_epi64(a0e, _mm256_mul_epu32(r0, vc));
                a0o = _mm256_add_epi64(a0o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r0), vc));
                a1e = _mm256_add_epi64(a1e, _mm256_mul_epu32(r1, vc));
                a1o = _mm256_add_epi64(a1o, _mm256_mul_epu32(_mm256_srli_epi64::<32>(r1), vc));
            }
            // SAFETY: AVX2 is enabled in this fn; neg_buf.len() >= k_usize == 16 (contract),
            // so the two 8-u64 stores at offsets 0 and 8 are in bounds.
            unsafe {
                store_deinterleaved_u64x8(neg_ptr, a0e, a0o);
                store_deinterleaved_u64x8(neg_ptr.add(8), a1e, a1o);
            }
            return;
        }

        if k_usize >= 8 && (k_usize & 7) == 0 {
            neg_buf.fill(0);
            for o in obs {
                let vc = _mm256_set1_epi32(o.c as i32);
                let base = (o.ft as usize) * k_usize;
                let mut g = 0usize;
                while g < k_usize {
                    // SAFETY: k_usize % 8 == 0 and g < k_usize, so g + 8 <= k_usize <= neg_buf.len()
                    // and base + g + 8 <= (o.ft + 1) * k_usize <= ln_cnt.len() (contract).
                    unsafe {
                        let r = _mm256_loadu_si256(ln_ptr.add(base + g) as *const __m256i);
                        let ev = _mm256_loadu_si256(neg_ptr.add(g) as *const __m256i);
                        let od = _mm256_loadu_si256(neg_ptr.add(g + 4) as *const __m256i);
                        let ev2 = _mm256_add_epi64(ev, _mm256_mul_epu32(r, vc));
                        let od2 = _mm256_add_epi64(
                            od,
                            _mm256_mul_epu32(_mm256_srli_epi64::<32>(r), vc),
                        );
                        _mm256_storeu_si256(neg_ptr.add(g) as *mut __m256i, ev2);
                        _mm256_storeu_si256(neg_ptr.add(g + 4) as *mut __m256i, od2);
                    }
                    g += 8;
                }
            }
            let mut g = 0usize;
            while g < k_usize {
                // SAFETY: g + 8 <= k_usize <= neg_buf.len() (contract); AVX2 enabled in this fn.
                unsafe {
                    let ev = _mm256_loadu_si256(neg_ptr.add(g) as *const __m256i);
                    let od = _mm256_loadu_si256(neg_ptr.add(g + 4) as *const __m256i);
                    store_deinterleaved_u64x8(neg_ptr.add(g), ev, od);
                }
                g += 8;
            }
            return;
        }

        neg_buf.fill(0);
        for o in obs {
            let c = o.c as u64;
            let base = (o.ft as usize) * k_usize;
            // SAFETY: base + k_usize = (o.ft + 1) * k_usize <= ln_cnt.len() and
            // k_usize <= neg_buf.len(), both by this fn's contract.
            unsafe {
                let row = ln_cnt.get_unchecked(base..base + k_usize);
                for g in 0..k_usize {
                    *neg_buf.get_unchecked_mut(g) += c * (*row.get_unchecked(g) as u64);
                }
            }
        }
    }

    /// Computes `neg_buf[g] = sum over o of o.c * ln_cnt[o.ft * k_usize + g]` for `g < k_usize`.
    ///
    /// # Safety
    /// `neg_buf.len() >= k_usize`, and every `o` in `obs` must satisfy
    /// `(o.ft as usize + 1) * k_usize <= ln_cnt.len()`.
    #[inline]
    pub unsafe fn accum_neg(obs: &[Obs], ln_cnt: &[u32], k_usize: usize, neg_buf: &mut [u64]) {
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            // SAFETY: AVX2 is statically enabled for the crate (cfg target_feature); the
            // buffer preconditions are this fn's own contract, forwarded unchanged.
            unsafe { accum_neg_avx2(obs, ln_cnt, k_usize, neg_buf) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        {
            if k_usize >= 8 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support verified at runtime just above; the buffer
                // preconditions are this fn's own contract, forwarded unchanged.
                unsafe { accum_neg_avx2(obs, ln_cnt, k_usize, neg_buf) };
                return;
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            neg_buf.fill(0);
            for o in obs {
                let c = o.c as u64;
                let base = (o.ft as usize) * k_usize;
                // SAFETY: base + k_usize = (o.ft + 1) * k_usize <= ln_cnt.len() and
                // k_usize <= neg_buf.len(), both by this fn's contract.
                unsafe {
                    let row = ln_cnt.get_unchecked(base..base + k_usize);
                    for g in 0..k_usize {
                        *neg_buf.get_unchecked_mut(g) += c * (*row.get_unchecked(g) as u64);
                    }
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct Slot64 {
        pub key: u64,
        pub val: u32,
    }

    pub struct Map64 {
        pub slots: Vec<Slot64>,
        pub mask: usize,
        pub used: usize,
    }

    impl Map64 {
        pub const EMPTY: u64 = u64::MAX;

        pub fn new() -> Self {
            Self {
                slots: vec![Slot64 { key: Self::EMPTY, val: 0 }; 1 << 14],
                mask: (1 << 14) - 1,
                used: 0,
            }
        }

        #[inline]
        fn slot_of(k: u64) -> usize {
            (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize
        }

        #[inline]
        pub fn inc(&mut self, k: u64) {
            if self.used * 2 > self.mask {
                self.grow();
            }
            let mask = self.mask;
            let mut i = Self::slot_of(k) & mask;
            loop {
                // SAFETY: i = ... & mask and self.slots.len() == mask + 1.
                let s = unsafe { self.slots.get_unchecked_mut(i) };
                if s.key == k {
                    s.val += 1;
                    return;
                }
                if s.key == Self::EMPTY {
                    s.key = k;
                    s.val = 1;
                    self.used += 1;
                    return;
                }
                i = (i + 1) & mask;
            }
        }

        #[cold]
        fn grow(&mut self) {
            let old = std::mem::take(&mut self.slots);
            self.mask = self.mask * 2 + 1;
            self.slots = vec![Slot64 { key: Self::EMPTY, val: 0 }; self.mask + 1];
            let mask = self.mask;
            for s in old {
                if s.key != Self::EMPTY {
                    let mut i = Self::slot_of(s.key) & mask;
                    while self.slots[i].key != Self::EMPTY {
                        i = (i + 1) & mask;
                    }
                    self.slots[i] = s;
                }
            }
        }
    }

    pub struct Log2 {
        t: [u32; 257],
    }

    impl Log2 {
        pub fn new() -> Self {
            let mut t = [0u32; 257];
            for j in 0..256u32 {
                let mut y: u64 = ((256 + j) as u64) << 23;
                let mut r: u32 = 0;
                for _ in 0..16 {
                    y = (y * y) >> 31;
                    r <<= 1;
                    if (y >> 32) != 0 {
                        r |= 1;
                        y >>= 1;
                    }
                }
                t[j as usize] = r;
            }
            t[256] = 65536;
            Self { t }
        }

        #[inline]
        pub fn eval(&self, x: u64) -> i64 {
            let n = if x <= 1 { 0 } else { 63 - x.leading_zeros() as usize };
            let m = if n >= 24 { x >> (n - 24) } else { x << (24 - n) };
            let j = ((m >> 16) & 255) as usize;
            let f = m & 0xffff;
            (n as i64) * 65536
                + self.t[j] as i64
                + (((self.t[j + 1] - self.t[j]) as u64 * f) >> 16) as i64
        }
    }
}

/// Deterministic Integer MDL Hierarchical Binary-Tree Word Clusterer.
pub fn semantic_cluster_mdl<FindRank>(
    p: &[u8],
    nw: usize,
    mut find_rank: FindRank,
    groups: usize,
    gflat: usize,
    max_scan: usize,
    max_rounds: usize,
) -> Vec<u16>
where
    FindRank: FnMut(&[u8]) -> (i32, i32),
{
    let mut grp_out = vec![0u16; nw];
    if nw < 64 {
        return grp_out;
    }

    const R: u32 = 256;
    const FB: u32 = 3;
    const NONE: u32 = 0xffff_ffff;

    let mut kall = (groups.clamp(2, 16384)) as u32;
    let mut k_flat = (gflat.clamp(2, 512)) as u32;
    while (kall & (kall - 1)) != 0 {
        kall += 1;
    }
    while (k_flat & (k_flat - 1)) != 0 {
        k_flat += 1;
    }
    if k_flat > kall {
        k_flat = kall;
    }

    let fa = 256 + R + 2 + k_flat;
    // FT_BOUND invariant (relied on by every unchecked `ft`-indexed access below): each
    // feature id stored in `obs` is < nf. Ids are a byte class (< 256), `fa + form`
    // (< fa + FB), or `fa + FB + wordfeat(k)` with wordfeat(k) <= 256 + R + 2 + grp < fa
    // because every group id is < k_flat.
    let nf = (2 * fa + FB) as usize;
    let fsize: [u32; 3] = [fa, FB, fa];

    let part = |ft: u32| -> usize {
        if ft < fa {
            0
        } else if ft < fa + FB {
            1
        } else {
            2
        }
    };
    let fold = |b: u8| -> u32 {
        if b >= 128 {
            127
        } else if b.is_ascii_digit() {
            b'0' as u32
        } else {
            b as u32
        }
    };
    let is_a = |c: u8| -> bool { (c | 32).wrapping_sub(b'a') < 26 };

    use mdl_detail::Obs;

    let lim = p.len().min(max_scan);
    let mut obs: Vec<Obs> = Vec::new();
    let mut first: Vec<u32> = Vec::new();
    let mut w_part: Vec<[i64; 3]> = vec![[0i64; 3]; nw];

    let mut collect = |bygroup: bool,
                       grp: &[u16],
                       obs: &mut Vec<Obs>,
                       first: &mut Vec<u32>,
                       w_part: &mut [[i64; 3]]| {
        let wordfeat = |k: u32| -> u32 {
            256u32
                + if k == NONE {
                    R + 1
                } else if k < R {
                    k
                } else if bygroup {
                    R + 2 + grp[k as usize] as u32
                } else {
                    R
                }
        };
        let mut seen = mdl_detail::Map64::new();
        let mut prev: u32 = NONE;
        let mut prevend: usize = usize::MAX;
        let mut waiting = false;
        let mut i = 0usize;
        while i < lim {
            if !is_a(p[i]) {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < lim && is_a(p[j]) {
                j += 1;
            }
            let (rk, form) = if j - i >= 2 && j - i <= 24 {
                find_rank(&p[i..j])
            } else {
                (-1, -1)
            };
            let k = if rk >= 0 && (rk as usize) < nw {
                rk as u32
            } else {
                NONE
            };
            if waiting {
                seen.inc(((prev as u64) << 16) | ((fa + FB + wordfeat(k)) as u64));
            }
            waiting = false;
            if k != NONE {
                let mut feat: u32 = b'\n' as u32;
                if i > 0 && p[i - 1] != b' ' {
                    feat = fold(p[i - 1]);
                } else if i > 0 && prevend == i - 1 {
                    feat = wordfeat(prev);
                } else if i >= 2 {
                    feat = 128 + fold(p[i - 2]);
                }
                seen.inc(((k as u64) << 16) | feat as u64);
                let fm = if (0..3).contains(&form) { form as u32 } else { 0 };
                seen.inc(((k as u64) << 16) | (fa + fm) as u64);
                feat = b'\n' as u32;
                if j < lim && p[j] != b' ' {
                    feat = fold(p[j]);
                } else if j + 1 < lim && is_a(p[j + 1]) {
                    waiting = true;
                } else if j + 1 < lim {
                    feat = 128 + fold(p[j + 1]);
                }
                if !waiting {
                    seen.inc(((k as u64) << 16) | ((fa + FB + feat) as u64));
                }
            }
            prev = k;
            prevend = j;
            i = j;
        }
        // O(N) counting-sort scatter into CSR by word k (order of distinct ft within k doesn't matter).
        first.clear();
        first.resize(nw + 1, 0);
        for s in &seen.slots {
            if s.key != mdl_detail::Map64::EMPTY {
                first[((s.key >> 16) as usize) + 1] += 1;
            }
        }
        for k in 0..nw {
            first[k + 1] += first[k];
        }
        obs.clear();
        obs.resize(seen.used, Obs::default());
        w_part.fill([0i64; 3]);
        let mut write_pos = first[..nw].to_vec();
        for s in &seen.slots {
            if s.key != mdl_detail::Map64::EMPTY {
                let k = (s.key >> 16) as usize;
                let ft = (s.key & 0xffff) as u32;
                let p_idx = part(ft);
                let idx = write_pos[k] as usize;
                write_pos[k] += 1;
                obs[idx] = Obs {
                    ft: ft as u16,
                    c: s.val,
                };
                w_part[k][p_idx] += s.val as i64;
            }
        }
    };

    let lg = mdl_detail::Log2::new();
    let mut log_p1 = [0u32; 4096];
    for (idx, slot) in log_p1.iter_mut().enumerate() {
        *slot = lg.eval((idx as u64) + 1) as u32;
    }
    let eval_p1 = |x: u32| -> u32 {
        if (x as usize) < 4096 {
            // SAFETY: x < 4096 == log_p1.len().
            unsafe { *log_p1.get_unchecked(x as usize) }
        } else {
            lg.eval((x as u64) + 1) as u32
        }
    };
    let k_usize = k_flat as usize;
    // Transposed [ft * k_usize + g] layout (u32) so AVX2 _mm256_mul_epu32 evaluates 8 groups/iter.
    let mut n_cnt = vec![0u32; nf * k_usize];
    let mut ln_cnt = vec![0u32; nf * k_usize];
    let mut t_cnt = vec![0u64; k_usize * 3];
    let mut lt_cnt = vec![0i64; k_usize * 3];
    let mut neg_buf = vec![0u64; k_usize];

    let do_move = |k: usize,
                   g: usize,
                   in_flag: bool,
                   first: &[u32],
                   obs: &[Obs],
                   w_part: &[[i64; 3]],
                   n_cnt: &mut [u32],
                   ln_cnt: &mut [u32],
                   t_cnt: &mut [u64],
                   lt_cnt: &mut [i64]| {
        let wp = w_part[k];
        let o0 = first[k] as usize;
        let o1 = first[k + 1] as usize;
        if in_flag {
            for s in 0..3 {
                t_cnt[g * 3 + s] += wp[s] as u64;
                lt_cnt[g * 3 + s] = lg.eval(t_cnt[g * 3 + s] + fsize[s] as u64);
            }
            // SAFETY: o0 <= o1 <= obs.len() (CSR offsets from `collect`); o.ft < nf (FT_BOUND)
            // and g < k_usize, so idx < nf * k_usize == n_cnt.len() == ln_cnt.len().
            unsafe {
                for o in obs.get_unchecked(o0..o1) {
                    let idx = (o.ft as usize) * k_usize + g;
                    let x = n_cnt.get_unchecked_mut(idx);
                    *x += o.c;
                    *ln_cnt.get_unchecked_mut(idx) = eval_p1(*x);
                }
            }
        } else {
            for s in 0..3 {
                t_cnt[g * 3 + s] -= wp[s] as u64;
                lt_cnt[g * 3 + s] = lg.eval(t_cnt[g * 3 + s] + fsize[s] as u64);
            }
            // SAFETY: o0 <= o1 <= obs.len() (CSR offsets from `collect`); o.ft < nf (FT_BOUND)
            // and g < k_usize, so idx < nf * k_usize == n_cnt.len() == ln_cnt.len().
            unsafe {
                for o in obs.get_unchecked(o0..o1) {
                    let idx = (o.ft as usize) * k_usize + g;
                    let x = n_cnt.get_unchecked_mut(idx);
                    *x -= o.c;
                    *ln_cnt.get_unchecked_mut(idx) = eval_p1(*x);
                }
            }
        }
    };

    let settle = |pairs: bool,
                  grp: &mut [u16],
                  first: &[u32],
                  obs: &[Obs],
                  w_part: &[[i64; 3]],
                  n_cnt: &mut [u32],
                  ln_cnt: &mut [u32],
                  t_cnt: &mut [u64],
                  lt_cnt: &mut [i64],
                  neg_buf: &mut [u64]| {
        n_cnt.fill(0);
        ln_cnt.fill(0);
        t_cnt.fill(0);
        for g in 0..k_usize {
            for s in 0..3 {
                lt_cnt[g * 3 + s] = lg.eval(fsize[s] as u64);
            }
        }
        for (k, &g) in grp.iter().enumerate().take(nw) {
            do_move(k, g as usize, true, first, obs, w_part, n_cnt, ln_cnt, t_cnt, lt_cnt);
        }
        for _ in 0..max_rounds {
            let mut moved = 0usize;
            for (k, gk) in grp.iter_mut().enumerate().take(nw) {
                let cur = *gk as usize;
                do_move(k, cur, false, first, obs, w_part, n_cnt, ln_cnt, t_cnt, lt_cnt);
                let wp = w_part[k];
                let o0 = first[k] as usize;
                let o1 = first[k + 1] as usize;
                let best = if pairs {
                    let lo = cur & !1usize;
                    let mut neg0 = 0i64;
                    let mut neg1 = 0i64;
                    // SAFETY: o0 <= o1 <= obs.len() (CSR offsets); o.ft < nf (FT_BOUND) and
                    // lo + 1 < k_usize (pairs mode, k_usize even), so base + 1 < ln_cnt.len().
                    unsafe {
                        for o in obs.get_unchecked(o0..o1) {
                            let base = (o.ft as usize) * k_usize + lo;
                            let c = o.c as i64;
                            neg0 += c * (*ln_cnt.get_unchecked(base) as i64);
                            neg1 += c * (*ln_cnt.get_unchecked(base + 1) as i64);
                        }
                    }
                    let c0 = wp[0] * lt_cnt[lo * 3]
                        + wp[1] * lt_cnt[lo * 3 + 1]
                        + wp[2] * lt_cnt[lo * 3 + 2]
                        - neg0;
                    let c1 = wp[0] * lt_cnt[(lo + 1) * 3]
                        + wp[1] * lt_cnt[(lo + 1) * 3 + 1]
                        + wp[2] * lt_cnt[(lo + 1) * 3 + 2]
                        - neg1;
                    if c0 == c1 {
                        cur
                    } else if c1 < c0 {
                        lo + 1
                    } else {
                        lo
                    }
                } else {
                    // SAFETY: `first` is the CSR prefix sum built by `collect`, so
                    // o0 <= o1 <= first[nw] == obs.len().
                    let obs_k = unsafe { obs.get_unchecked(o0..o1) };
                    // SAFETY: neg_buf.len() == k_usize, ln_cnt.len() == nf * k_usize, and
                    // every o.ft < nf (FT_BOUND invariant), so (o.ft + 1) * k_usize <= ln_cnt.len().
                    unsafe { mdl_detail::accum_neg(obs_k, ln_cnt, k_usize, neg_buf) };
                    let mut best = cur;
                    let mut bestcost = 0i64;
                    for g in 0..k_usize {
                        let cost = wp[0] * lt_cnt[g * 3]
                            + wp[1] * lt_cnt[g * 3 + 1]
                            + wp[2] * lt_cnt[g * 3 + 2]
                            - neg_buf[g] as i64;
                        if g == 0 || cost < bestcost || (cost == bestcost && g == cur) {
                            best = g;
                            bestcost = cost;
                        }
                    }
                    best
                };
                do_move(k, best, true, first, obs, w_part, n_cnt, ln_cnt, t_cnt, lt_cnt);
                *gk = best as u16;
                if best != cur {
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
    };

    collect(false, &grp_out, &mut obs, &mut first, &mut w_part);
    let mut half = vec![0u32; k_usize];
    let mut g_step = 1u32;
    while g_step < k_flat {
        for x in grp_out.iter_mut() {
            let h = &mut half[*x as usize];
            let bit = *h & 1;
            *h += 1;
            *x = (2 * (*x as u32) + bit) as u16;
        }
        half.fill(0);
        settle(
            true,
            &mut grp_out,
            &first,
            &obs,
            &w_part,
            &mut n_cnt,
            &mut ln_cnt,
            &mut t_cnt,
            &mut lt_cnt,
            &mut neg_buf,
        );
        g_step *= 2;
    }
    settle(
        false,
        &mut grp_out,
        &first,
        &obs,
        &w_part,
        &mut n_cnt,
        &mut ln_cnt,
        &mut t_cnt,
        &mut lt_cnt,
        &mut neg_buf,
    );
    collect(true, &grp_out, &mut obs, &mut first, &mut w_part);
    settle(
        false,
        &mut grp_out,
        &first,
        &obs,
        &w_part,
        &mut n_cnt,
        &mut ln_cnt,
        &mut t_cnt,
        &mut lt_cnt,
        &mut neg_buf,
    );

    let mut depth = 0u32;
    while (k_flat << depth) < kall {
        depth += 1;
    }
    if depth == 0 {
        return grp_out;
    }

    let mut byg: Vec<usize> = (0..nw).collect();
    byg.sort_by_key(|&k| grp_out[k]);
    let mut todo: Vec<(usize, usize, u32)> = Vec::new();
    let mut lo = 0usize;
    while lo < nw {
        let mut hi = lo + 1;
        while hi < nw && grp_out[byg[hi]] == grp_out[byg[lo]] {
            hi += 1;
        }
        todo.push((lo, hi, 0));
        lo = hi;
    }

    let mut path = vec![0u16; nw];
    let mut side = vec![0u8; nw];
    let mut n_cnt2 = vec![[0u32; 2]; nf];
    let mut ln_cnt2 = vec![[0u32; 2]; nf];
    let mut left_buf: Vec<usize> = Vec::new();
    let mut right_buf: Vec<usize> = Vec::new();

    let do_move2 = |k: usize,
                    g: usize,
                    in_flag: bool,
                    first: &[u32],
                    obs: &[Obs],
                    w_part: &[[i64; 3]],
                    n_cnt2: &mut [[u32; 2]],
                    ln_cnt2: &mut [[u32; 2]],
                    t_cnt: &mut [u64],
                    lt_cnt: &mut [i64]| {
        let wp = w_part[k];
        let o0 = first[k] as usize;
        let o1 = first[k + 1] as usize;
        if in_flag {
            for s in 0..3 {
                t_cnt[g * 3 + s] += wp[s] as u64;
                lt_cnt[g * 3 + s] = lg.eval(t_cnt[g * 3 + s] + fsize[s] as u64);
            }
            // SAFETY: o0 <= o1 <= obs.len() (CSR offsets from `collect`) and o.ft < nf
            // (FT_BOUND) == n_cnt2.len() == ln_cnt2.len(); g < 2 is checked by [g].
            unsafe {
                for o in obs.get_unchecked(o0..o1) {
                    let ft = o.ft as usize;
                    let x = &mut n_cnt2.get_unchecked_mut(ft)[g];
                    *x += o.c;
                    ln_cnt2.get_unchecked_mut(ft)[g] = eval_p1(*x);
                }
            }
        } else {
            for s in 0..3 {
                t_cnt[g * 3 + s] -= wp[s] as u64;
                lt_cnt[g * 3 + s] = lg.eval(t_cnt[g * 3 + s] + fsize[s] as u64);
            }
            // SAFETY: o0 <= o1 <= obs.len() (CSR offsets from `collect`) and o.ft < nf
            // (FT_BOUND) == n_cnt2.len() == ln_cnt2.len(); g < 2 is checked by [g].
            unsafe {
                for o in obs.get_unchecked(o0..o1) {
                    let ft = o.ft as usize;
                    let x = &mut n_cnt2.get_unchecked_mut(ft)[g];
                    *x -= o.c;
                    ln_cnt2.get_unchecked_mut(ft)[g] = eval_p1(*x);
                }
            }
        }
    };

    while let Some((r_lo, r_hi, r_level)) = todo.pop() {
        if r_level == depth {
            continue;
        }
        if r_hi - r_lo < 2 {
            for &k in &byg[r_lo..r_hi] {
                path[k] <<= depth - r_level;
            }
            continue;
        }
        for s in 0..6 {
            t_cnt[s] = 0;
            lt_cnt[s] = lg.eval(fsize[s % 3] as u64);
        }
        for (rel, &k) in byg[r_lo..r_hi].iter().enumerate() {
            side[k] = (rel & 1) as u8;
            do_move2(
                k,
                side[k] as usize,
                true,
                &first,
                &obs,
                &w_part,
                &mut n_cnt2,
                &mut ln_cnt2,
                &mut t_cnt,
                &mut lt_cnt,
            );
        }
        for _ in 0..max_rounds {
            let mut moved = 0usize;
            for &k in &byg[r_lo..r_hi] {
                let cur = side[k] as usize;
                do_move2(
                    k,
                    cur,
                    false,
                    &first,
                    &obs,
                    &w_part,
                    &mut n_cnt2,
                    &mut ln_cnt2,
                    &mut t_cnt,
                    &mut lt_cnt,
                );
                let wp = w_part[k];
                let o0 = first[k] as usize;
                let o1 = first[k + 1] as usize;
                let mut neg0 = 0i64;
                let mut neg1 = 0i64;
                // SAFETY: o0 <= o1 <= obs.len() (CSR offsets) and o.ft < nf == ln_cnt2.len() (FT_BOUND).
                unsafe {
                    for o in obs.get_unchecked(o0..o1) {
                        let pair = *ln_cnt2.get_unchecked(o.ft as usize);
                        let c = o.c as i64;
                        neg0 += c * (pair[0] as i64);
                        neg1 += c * (pair[1] as i64);
                    }
                }
                let cost0 = wp[0] * lt_cnt[0] + wp[1] * lt_cnt[1] + wp[2] * lt_cnt[2] - neg0;
                let cost1 = wp[0] * lt_cnt[3] + wp[1] * lt_cnt[4] + wp[2] * lt_cnt[5] - neg1;
                let best = if cost0 == cost1 {
                    cur
                } else if cost1 < cost0 {
                    1
                } else {
                    0
                };
                do_move2(
                    k,
                    best,
                    true,
                    &first,
                    &obs,
                    &w_part,
                    &mut n_cnt2,
                    &mut ln_cnt2,
                    &mut t_cnt,
                    &mut lt_cnt,
                );
                side[k] = best as u8;
                if best != cur {
                    moved += 1;
                }
            }
            if moved == 0 {
                break;
            }
        }
        for &k in &byg[r_lo..r_hi] {
            for o in &obs[first[k] as usize..first[k + 1] as usize] {
                let ft = o.ft as usize;
                n_cnt2[ft] = [0, 0];
                ln_cnt2[ft] = [0, 0];
            }
            path[k] = (2 * path[k]).wrapping_add(side[k] as u16);
        }
        // Stable partition byg[r_lo..r_hi] by side[k] == 0
        left_buf.clear();
        right_buf.clear();
        for &k in &byg[r_lo..r_hi] {
            if side[k] == 0 {
                left_buf.push(k);
            } else {
                right_buf.push(k);
            }
        }
        let mid = r_lo + left_buf.len();
        byg[r_lo..mid].copy_from_slice(&left_buf);
        byg[mid..r_hi].copy_from_slice(&right_buf);
        todo.push((mid, r_hi, r_level + 1));
        todo.push((r_lo, mid, r_level + 1));
    }

    for k in 0..nw {
        grp_out[k] = (grp_out[k] << depth) | path[k];
    }
    grp_out
}
