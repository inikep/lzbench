//! Estimated size of one entropy-coded row of counts: a fresh table, the table of the previous
//! block as it is, or that table with a patch, whichever is smallest.
//!
//! The estimates pick modes and tables, so they decide archive bytes. The AVX2 scan returns the
//! bits of the scalar one: every sum of `f64` that rounds adds the same terms in symbol order.

use super::*;

/// `i * log2(i)`: these products dominate the cost of scoring many mostly sparse rows.
pub(super) static COUNT_LOG: std::sync::LazyLock<[f64; 1024]> = std::sync::LazyLock::new(|| {
    core::array::from_fn(|i| if i == 0 { 0.0 } else { i as f64 * (i as f64).log2() })
});

/// Bits of the gap in front of an edit of a gap-coded patch.
const fn gap_bits(nsym: usize) -> f64 {
    if nsym <= 64 { 4.5 } else { 6.0 }
}

/// What the symbols of a row add up to.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct RowScan {
    active: usize,
    /// First and last symbol, when there is any.
    first: usize,
    last: usize,
    /// Symbols whose share takes a second byte in a table, and an escape in a nibble table.
    ge128: usize,
    escapes: usize,
    /// `c * log2(c)`.
    sum_cl: f64,
    /// Symbols below one unit of the table: how many, their counts and `c * log2(c)`.
    s_floor: u32,
    c_floor: u32,
    sum_cl_floor: f64,
    /// Exponents of the frequencies in Exp-Golomb codes of order 0, 1 and 2, less those of
    /// the last symbol.
    sum_b: [usize; 3],
    /// Bits of the gaps between symbols in an Exp-Golomb code of order 1.
    eg_gap1: usize,
    prev: PrevScan,
}

/// The part of a `RowScan` that compares the row with a previous table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PrevScan {
    /// The previous table has every symbol of the row.
    can_reuse: bool,
    /// `c * log2(f)` in the previous table, 0 unless `can_reuse`.
    reuse_sum_cl: f64,
    /// The same in the patched table.
    patch_sum_cl: f64,
    /// Units the edits add to the table.
    delta_sum: i32,
    edits: usize,
    /// Size of the edits in a byte-wise patch, and in bits in a gap-coded one.
    legacy_bytes: usize,
    bits: f64,
}

/// Exponents of a frequency in Exp-Golomb codes of order 0, 1 and 2.
#[inline(always)]
fn freq_exponents(f: u32) -> [usize; 3] {
    [f, (f + 1) >> 1, (f + 3) >> 2].map(|v| (31 - v.leading_zeros()) as usize)
}

/// Bytes a row of counts takes with its table, and the bytes of these lost to symbols rarer
/// than one unit of the table. `tot` is the sum of `cnt`.
pub(super) fn score_row_with_prev_loss<const PROB_BITS: u32, const CLASS: bool>(
    cnt: &[u32],
    tot: u32,
    prev: Option<&[u16]>,
) -> (f64, f64) {
    const { assert!(PROB_BITS >= 7 && PROB_BITS <= 12) };
    if tot == 0 {
        return (1.0, 0.0);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let scan = avx2::scan_row(PROB_BITS, cnt, tot, prev);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    let scan = scan_row_scalar(PROB_BITS, cnt, tot, prev);
    price_scan::<PROB_BITS, CLASS>(&scan, cnt.len(), tot, prev.is_some())
}

/// The scan symbol by symbol: for builds without AVX2, for totals the AVX2 one does not take,
/// and the reference of the tests.
#[inline(never)]
fn scan_row_scalar(prob_bits: u32, cnt: &[u32], tot: u32, prev: Option<&[u16]>) -> RowScan {
    let log = &*COUNT_LOG;
    let m = 1u64 << prob_bits;
    let wide_threshold = u64::from(tot) * 128;
    let tot_f = tot as f64;
    let lambda = tot_f / ((m as f64) * core::f64::consts::LN_2);
    let scale = (m as f64) / tot_f;
    let max_f = (m - 1) as f64;
    let gap_bits = gap_bits(cnt.len());
    let mut last_b = [0usize; 3];
    let mut next_sym = 0usize;
    let mut r = RowScan::default();
    let mut q = PrevScan { can_reuse: prev.is_some(), ..PrevScan::default() };

    for (i, &c) in cnt.iter().enumerate() {
        let cf = f64::from(c);
        if c != 0 {
            if r.active == 0 {
                r.first = i;
            }
            r.last = i;
            r.active += 1;
            let cl = log.get(c as usize).copied().unwrap_or_else(|| cf * cf.log2());
            r.sum_cl += cl;
            if u64::from(c) * m < u64::from(tot) {
                r.s_floor += 1;
                r.c_floor += c;
                r.sum_cl_floor += cl;
            }
            r.escapes += usize::from(u64::from(c) * m >= u64::from(tot) * 13);
            r.ge128 += usize::from(u64::from(c) * m >= wide_threshold);
            let approx_f = (cf * scale).round().clamp(1.0, max_f) as u32;
            last_b = freq_exponents(approx_f);
            for (sum, b) in r.sum_b.iter_mut().zip(last_b) {
                *sum += b;
            }
            r.eg_gap1 += eg_bits((i - next_sym) as u32, 1);
            next_sym = i + 1;
            if let Some(p) = prev {
                let pf = p[i];
                let af = approx_f as u16;
                if pf == 0 {
                    q.can_reuse = false;
                    let zz = 2 * approx_f;
                    q.edits += 1;
                    q.legacy_bytes += 2 + usize::from(af >= 64);
                    q.bits += gap_bits + eg_bits(zz - 1, 0) as f64;
                    q.patch_sum_cl += cf * log2_u16(af);
                    q.delta_sum += approx_f as i32;
                } else {
                    if q.can_reuse {
                        q.reuse_sum_cl += cf * log2_u16(pf);
                    }
                    let d = (approx_f as i32) - i32::from(pf);
                    if d != 0 {
                        let zz = u32::from(((d << 1) ^ (d >> 31)) as u16);
                        let eb_leg = 2 + usize::from(zz >= 128);
                        let eb_bp = gap_bits + eg_bits(zz - 1, 0) as f64;
                        let eb_bits = eb_bp.min((eb_leg * 8) as f64);
                        let direct = cf * (log2_u16(af) - log2_u16(pf));
                        if direct - lambda * (d as f64) > eb_bits {
                            q.edits += 1;
                            q.legacy_bytes += eb_leg;
                            q.bits += eb_bp;
                            q.patch_sum_cl += cf * log2_u16(af);
                            q.delta_sum += d;
                        } else {
                            q.patch_sum_cl += cf * log2_u16(pf);
                        }
                    } else {
                        q.patch_sum_cl += cf * log2_u16(pf);
                    }
                }
            }
        } else if let Some(p) = prev {
            let pf = p[i];
            if pf > 0 {
                let zz = 2 * u32::from(pf) - 1;
                let eb_leg = 2 + usize::from(pf > 64);
                let eb_bp = gap_bits + eg_bits(zz - 1, 0) as f64;
                let eb_bits = eb_bp.min((eb_leg * 8) as f64);
                if lambda * f64::from(pf) > eb_bits {
                    q.edits += 1;
                    q.legacy_bytes += eb_leg;
                    q.bits += eb_bp;
                    q.delta_sum -= i32::from(pf);
                }
            }
        }
    }
    for (sum, b) in r.sum_b.iter_mut().zip(last_b) {
        *sum -= b;
    }
    if !q.can_reuse {
        q.reuse_sum_cl = 0.0;
    }
    r.prev = q;
    r
}

/// The estimate from the sums over the row.
#[inline(always)]
fn price_scan<const PROB_BITS: u32, const CLASS: bool>(
    r: &RowScan,
    nsym: usize,
    tot: u32,
    has_prev: bool,
) -> (f64, f64) {
    let m = 1u64 << PROB_BITS;
    let tot_f = tot as f64;
    let lambda = tot_f / ((m as f64) * core::f64::consts::LN_2);
    let active = r.active;
    if active == 1 {
        return (if CLASS && PROB_BITS == 12 { 4.0 + tot_f * 0.000044 } else { 2.0 }, 0.0);
    }
    let log_tot = tot_f.log2();
    let shannon_bits = tot_f * log_tot - r.sum_cl;
    let floor_loss_bits = if r.s_floor > 0 && r.c_floor < tot && (r.s_floor as u64) < m {
        let cf_tot = f64::from(r.c_floor);
        let c_hi = f64::from(tot - r.c_floor);
        let p_hi = c_hi / tot_f;
        let q_hi = ((m - r.s_floor as u64) as f64) / (m as f64);
        (cf_tot * (f64::from(PROB_BITS) - log_tot) + r.sum_cl_floor + c_hi * (p_hi / q_hi).log2())
            .max(0.0)
    } else {
        0.0
    };
    let floor_loss_bytes = floor_loss_bits * 0.125;
    let ent_bytes = shannon_bits * 0.125;
    let sparse = 2 + active * 2 + r.ge128;
    let dense = 3 + (r.last - r.first + 1) + r.ge128;
    let mut bytes = sparse.min(dense);
    if CLASS && PROB_BITS == 10 && nsym == 256 {
        bytes = bytes.min(33 + active.div_ceil(2) + r.escapes);
    }
    let act1 = active - 1;
    let eg_f0 = 2 * r.sum_b[0] + act1;
    let eg_f1 = 2 * r.sum_b[1] + 2 * act1;
    let eg_f2 = 2 * r.sum_b[2] + 3 * act1;
    let min_eg_f = eg_f0.min(eg_f1).min(eg_f2);
    let m7_bm = 2 + nsym.div_ceil(8) + min_eg_f.div_ceil(8);
    let m7_sp = 3 + (r.eg_gap1 + min_eg_f).div_ceil(8);
    let m7_dn = 4 + ((r.last - r.first - 1) + min_eg_f).div_ceil(8);
    bytes = bytes.min(m7_bm).min(m7_sp).min(m7_dn);
    let fresh = ent_bytes + (bytes as f64) + (active as f64) * 0.05;
    if !has_prev {
        return (fresh, floor_loss_bytes);
    }
    let q = &r.prev;
    let reuse = if q.can_reuse {
        (tot_f * f64::from(PROB_BITS) - q.reuse_sum_cl) * 0.125 + 1.0
    } else {
        f64::INFINITY
    };
    let patch = if q.edits > 0 {
        let legacy_p_bytes = 2 + q.legacy_bytes;
        let bp_p_bytes = if q.edits >= 2 {
            2 + ((2.0 + (q.bits - 2.0).max(0.0)) * 0.125).ceil() as usize
        } else {
            usize::MAX
        };
        let est_p_bytes = legacy_p_bytes.min(bp_p_bytes);
        (tot_f * f64::from(PROB_BITS) - q.patch_sum_cl + lambda * (q.delta_sum as f64)) * 0.125
            + (est_p_bytes as f64)
            + (active as f64) * 0.05
    } else {
        f64::INFINITY
    };
    (fresh.min(reuse).min(patch), floor_loss_bytes)
}

/// `scan_row_scalar`, eight symbols at a time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    pub(super) fn scan_row(
        prob_bits: u32,
        cnt: &[u32],
        tot: u32,
        prev: Option<&[u16]>,
    ) -> RowScan {
        // The kernel compares counts as signed numbers.
        if tot > i32::MAX as u32 {
            return scan_row_scalar(prob_bits, cnt, tot, prev);
        }
        match prev {
            // A table may have more symbols than the row, which do not matter.
            Some(p) => scan::<true>(prob_bits, cnt, tot, &p[..cnt.len()]),
            None => scan::<false>(prob_bits, cnt, tot, &[]),
        }
    }

    /// `prev` is as long as `cnt` if `PREV`.
    #[inline(never)]
    fn scan<const PREV: bool>(
        prob_bits: u32,
        cnt: &[u32],
        tot: u32,
        prev: &[u16],
    ) -> RowScan {
        assert!((7..=12).contains(&prob_bits));
        assert!(cnt.len() <= 256 && (!PREV || prev.len() == cnt.len()));
        debug_assert!(cnt.iter().all(|&c| c <= tot));
        let count_log = &*COUNT_LOG;
        let freq_log = rans::log2_table();
        let m_u64 = 1u64 << prob_bits;
        let m = m_u64 as f64;
        let tot_f = f64::from(tot);
        // The least count with `c << prob_bits >= share * tot`.
        let at_least = |share: u64| ((u64::from(tot) * share + (m_u64 - 1)) >> prob_bits) as i32;

        let mut present = [0u8; 32];
        let mut r = RowScan::default();
        // SAFETY: AVX2 is statically enabled for this build (cfg on the module). The loads of
        // counts and frequencies read eight elements that `cnt` and `prev` have, or a local
        // array of eight. A gather reads below 1024 in `count_log` and up to 4096 in
        // `freq_log`: its indices are clamped. The stores fill local arrays.
        unsafe {
            let zero = _mm256_setzero_si256();
            let int = |v: i32| _mm256_set1_epi32(v);
            let scale = _mm256_set1_pd(m / tot_f);
            let lambda = _mm256_set1_pd(tot_f / (m * core::f64::consts::LN_2));
            let max_f = _mm256_set1_pd(m - 1.0);
            let (floor, escape, wide) = (int(at_least(1)), int(at_least(13) - 1), int(at_least(128) - 1));
            // `gap_bits + 1`, twice that: an integer.
            let edit_bits2 = int((2.0 * gap_bits(cnt.len())) as i32 + 2);

            // Both halves of eight integers.
            let halves = |v: __m256i| (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let to_f64 = |v: __m256i| {
                let (lo, hi) = halves(v);
                (_mm256_cvtepi32_pd(lo), _mm256_cvtepi32_pd(hi))
            };
            // Four masks of 32 bits as masks of 64.
            let mask64 = |v: __m128i| _mm256_castsi256_pd(_mm256_cvtepi32_epi64(v));
            let gather = |table: &[f64], at: __m256i| {
                let (lo, hi) = halves(at);
                let p = table.as_ptr();
                (_mm256_i32gather_pd::<8>(p, lo), _mm256_i32gather_pd::<8>(p, hi))
            };
            // `f64::round` of the scaled count, then the clamp. The addend is the largest
            // number below 0.5: with 0.5, the number below 0.5 would round up.
            let to_freq = |cf: __m256d| {
                let x = _mm256_mul_pd(cf, scale);
                let x = _mm256_add_pd(x, _mm256_set1_pd(0.5f64.next_down()));
                let x = _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(x);
                _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(x, _mm256_set1_pd(1.0)), max_f))
            };
            // `ilog2` of integers from 1 to 2^24, plus 127.
            let exponent =
                |v: __m256i| _mm256_srli_epi32::<23>(_mm256_castps_si256(_mm256_cvtepi32_ps(v)));
            let sum8 = |v: __m256i| {
                let mut lanes = [0i32; 8];
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
                lanes.iter().sum::<i32>()
            };

            // The sums that round: `sum_cl`, `sum_cl_floor`, `reuse_sum_cl`, `patch_sum_cl`.
            let mut acc = _mm256_setzero_pd();
            let (mut n_floor, mut c_floor, mut n_escape, mut n_wide) = (zero, zero, zero, zero);
            let mut exps = [zero; 3];
            let (mut n_edit, mut n_edit3, mut edit_exp, mut delta) = (zero, zero, zero, zero);
            let mut lacking = zero;

            for (g, present) in present.iter_mut().enumerate().take(cnt.len().div_ceil(8)) {
                let (mut cnt8, mut prev8) = ([0u32; 8], [0u16; 8]);
                let (c_ptr, p_ptr) = if let Some(c) = cnt.get(8 * g..8 * g + 8) {
                    (c.as_ptr(), if PREV { prev[8 * g..8 * g + 8].as_ptr() } else { prev8.as_ptr() })
                } else {
                    let rest = cnt.len() - 8 * g;
                    cnt8[..rest].copy_from_slice(&cnt[8 * g..]);
                    if PREV {
                        prev8[..rest].copy_from_slice(&prev[8 * g..]);
                    }
                    (cnt8.as_ptr(), prev8.as_ptr())
                };
                let c = _mm256_loadu_si256(c_ptr.cast());
                let pf = if PREV { _mm256_cvtepu16_epi32(_mm_loadu_si128(p_ptr.cast())) } else { zero };
                let any = _mm256_or_si256(c, pf);
                if _mm256_testz_si256(any, any) != 0 {
                    continue;
                }
                let here = _mm256_xor_si256(_mm256_cmpeq_epi32(c, zero), int(-1));
                let bits = _mm256_movemask_ps(_mm256_castsi256_ps(here)) as u8;
                *present = bits;

                let below = _mm256_and_si256(_mm256_cmpgt_epi32(floor, c), here);
                n_floor = _mm256_sub_epi32(n_floor, below);
                c_floor = _mm256_add_epi32(c_floor, _mm256_and_si256(c, below));
                n_escape = _mm256_sub_epi32(n_escape, _mm256_cmpgt_epi32(c, escape));
                n_wide = _mm256_sub_epi32(n_wide, _mm256_cmpgt_epi32(c, wide));

                let (cf0, cf1) = to_f64(c);
                let af = _mm256_and_si256(_mm256_set_m128i(to_freq(cf1), to_freq(cf0)), here);
                let af1 = _mm256_srli_epi32::<1>(_mm256_add_epi32(af, int(1)));
                let af2 = _mm256_srli_epi32::<2>(_mm256_add_epi32(af, int(3)));
                for (sum, f) in exps.iter_mut().zip([af, af1, af2]) {
                    *sum = _mm256_add_epi32(*sum, _mm256_and_si256(exponent(f), here));
                }

                let (mut cl0, mut cl1) = gather(count_log, _mm256_min_epu32(c, int(1023)));
                let big = _mm256_cmpgt_epi32(c, int(1023));
                if _mm256_testz_si256(big, big) == 0 {
                    let (mut counts, mut cl) = ([0u32; 8], [0f64; 8]);
                    _mm256_storeu_si256(counts.as_mut_ptr().cast(), c);
                    _mm256_storeu_pd(cl.as_mut_ptr(), cl0);
                    _mm256_storeu_pd(cl.as_mut_ptr().add(4), cl1);
                    for (cl, &c) in cl.iter_mut().zip(&counts) {
                        if c > 1023 {
                            *cl = f64::from(c) * f64::from(c).log2();
                        }
                    }
                    cl0 = _mm256_loadu_pd(cl.as_ptr());
                    cl1 = _mm256_loadu_pd(cl.as_ptr().add(4));
                }
                let (below0, below1) = halves(below);
                let fl0 = _mm256_and_pd(cl0, mask64(below0));
                let fl1 = _mm256_and_pd(cl1, mask64(below1));

                // A symbol the row lacks adds zeros. These change no sum: none is negative.
                if !PREV {
                    for (cl, fl, bits) in [(cl0, fl0, bits & 15), (cl1, fl1, bits >> 4)] {
                        if bits != 0 {
                            let (a, b) = (_mm256_unpacklo_pd(cl, fl), _mm256_unpackhi_pd(cl, fl));
                            let mut sum = _mm256_castpd256_pd128(acc);
                            sum = _mm_add_pd(sum, _mm256_castpd256_pd128(a));
                            sum = _mm_add_pd(sum, _mm256_castpd256_pd128(b));
                            sum = _mm_add_pd(sum, _mm256_extractf128_pd::<1>(a));
                            sum = _mm_add_pd(sum, _mm256_extractf128_pd::<1>(b));
                            acc = _mm256_zextpd128_pd256(sum);
                        }
                    }
                    continue;
                }

                // An edit from `pf` to `af`, which is 0 for a symbol the row lacks: the gain
                // is then what giving `pf` back saves.
                let force = _mm256_and_si256(_mm256_cmpeq_epi32(pf, zero), here);
                lacking = _mm256_or_si256(lacking, force);
                let d = _mm256_sub_epi32(af, pf);
                let zz = _mm256_xor_si256(_mm256_add_epi32(d, d), _mm256_srai_epi32::<31>(d));
                // `ilog2(zz)`: `eg_bits(zz - 1, 0)` is one more than twice that.
                let class = _mm256_sub_epi32(exponent(zz), int(127));
                let three = _mm256_cmpgt_epi32(class, int(6));
                let gap_coded = _mm256_add_epi32(edit_bits2, _mm256_slli_epi32::<2>(class));
                let bytewise = _mm256_blendv_epi8(int(2 * 16), int(2 * 24), three);
                let (price0, price1) = to_f64(_mm256_min_epi32(gap_coded, bytewise));

                let (la0, la1) = gather(freq_log, af);
                let (lp0, lp1) = gather(freq_log, _mm256_min_epu32(pf, int(4096)));
                let (d0, d1) = to_f64(d);
                // Without fused operations, which round once less.
                let pays = |cf: __m256d, la: __m256d, lp: __m256d, d: __m256d, price2: __m256d| {
                    let direct = _mm256_mul_pd(cf, _mm256_sub_pd(la, lp));
                    let gain = _mm256_sub_pd(direct, _mm256_mul_pd(lambda, d));
                    let price = _mm256_mul_pd(price2, _mm256_set1_pd(0.5));
                    _mm256_castpd_ps(_mm256_cmp_pd::<_CMP_GT_OQ>(gain, price))
                };
                let (pays0, pays1) = (pays(cf0, la0, lp0, d0, price0), pays(cf1, la1, lp1, d1, price1));
                let pays = _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(pays0, pays1));
                let pays = _mm256_permute4x64_epi64::<0xD8>(pays);
                let edit =
                    _mm256_andnot_si256(_mm256_cmpeq_epi32(d, zero), _mm256_or_si256(pays, force));
                n_edit = _mm256_sub_epi32(n_edit, edit);
                n_edit3 = _mm256_sub_epi32(n_edit3, _mm256_and_si256(edit, three));
                edit_exp = _mm256_add_epi32(edit_exp, _mm256_and_si256(edit, class));
                delta = _mm256_add_epi32(delta, _mm256_and_si256(edit, d));

                let (edit0, edit1) = halves(edit);
                for (cl, fl, cf, la, lp, edit, bits) in [
                    (cl0, fl0, cf0, la0, lp0, edit0, bits & 15),
                    (cl1, fl1, cf1, la1, lp1, edit1, bits >> 4),
                ] {
                    if bits != 0 {
                        let keep = _mm256_mul_pd(cf, lp);
                        let patch = _mm256_blendv_pd(keep, _mm256_mul_pd(cf, la), mask64(edit));
                        let (a, b) = (_mm256_unpacklo_pd(cl, fl), _mm256_unpackhi_pd(cl, fl));
                        let (e, f) = (_mm256_unpacklo_pd(keep, patch), _mm256_unpackhi_pd(keep, patch));
                        acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x20>(a, e));
                        acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x20>(b, f));
                        acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x31>(a, e));
                        acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x31>(b, f));
                    }
                }
            }

            let mut sums = [0f64; 4];
            _mm256_storeu_pd(sums.as_mut_ptr(), acc);
            [r.sum_cl, r.sum_cl_floor, _, _] = sums;
            r.s_floor = sum8(n_floor) as u32;
            r.c_floor = sum8(c_floor) as u32;
            r.escapes = sum8(n_escape) as usize;
            r.ge128 = sum8(n_wide) as usize;
            r.sum_b = exps.map(|e| sum8(e) as usize);
            if PREV {
                let edits = sum8(n_edit);
                let can_reuse = _mm256_testz_si256(lacking, lacking) != 0;
                r.prev = PrevScan {
                    can_reuse,
                    reuse_sum_cl: if can_reuse { sums[2] } else { 0.0 },
                    patch_sum_cl: sums[3],
                    delta_sum: sum8(delta),
                    edits: edits as usize,
                    legacy_bytes: (2 * edits + sum8(n_edit3)) as usize,
                    // A sum of halves of integers, exact in any order.
                    bits: f64::from(edits) * (gap_bits(cnt.len()) + 1.0)
                        + f64::from(2 * sum8(edit_exp)),
                };
            }
        }
        set_shape(&mut r, &present);
        if r.active > 0 {
            let last = (f64::from(cnt[r.last]) * (m / tot_f)).round().clamp(1.0, m - 1.0);
            for (sum, b) in r.sum_b.iter_mut().zip(freq_exponents(last as u32)) {
                *sum -= 127 * r.active + b;
            }
        }
        r
    }

    /// Sets the fields that only depend on which symbols there are: one bit each in `present`.
    fn set_shape(r: &mut RowScan, present: &[u8; 32]) {
        let mut long_gaps = 0usize;
        // One past the last symbol so far: where the next gap starts.
        let mut end = 0usize;
        // The two symbols before the word, the nearer one in bit 1. The first gap has no
        // symbol before it, but one at -1 gives it the same length.
        let mut carry = 0b10u64;
        for (w, word) in present.as_chunks::<8>().0.iter().enumerate() {
            let bits = u64::from_le_bytes(*word);
            if bits != 0 {
                // Symbols after a gap of two or more.
                let mut far = bits & !(bits << 1 | bits << 2 | carry >> 1 | carry);
                while far != 0 {
                    let at = far.trailing_zeros() as usize;
                    let before = bits & ((1 << at) - 1);
                    let start = if before != 0 { 64 * w + 1 + before.ilog2() as usize } else { end };
                    long_gaps += ((64 * w + at - start) / 2 + 1).ilog2() as usize;
                    far &= far - 1;
                }
                if r.active == 0 {
                    r.first = 64 * w + bits.trailing_zeros() as usize;
                }
                r.last = 64 * w + bits.ilog2() as usize;
                r.active += bits.count_ones() as usize;
                end = r.last + 1;
            }
            carry = bits >> 62;
        }
        // `eg_bits(gap, 1)` is 2 for gaps of 0 and 1, and grows by 2 per doubling.
        r.eg_gap1 = 2 * (r.active + long_gaps);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 32) % u64::from(n)) as u32
        }

        /// Counts from 1 to `max` for about `n` symbols of 256.
        fn row(&mut self, n: u32, max: u32) -> Vec<u32> {
            (0..256).map(|_| if self.below(256) < n { 1 + self.below(max) } else { 0 }).collect()
        }
    }

    /// The estimate this module replaced, as it was: one loop, sums and prices together.
    fn reference<const PROB_BITS: u32, const CLASS: bool>(
        cnt: &[u32],
        tot: u32,
        prev: Option<&[u16]>,
    ) -> (f64, f64) {
        if tot == 0 {
            return (1.0, 0.0);
        }
        let log = &*COUNT_LOG;
        let mut escapes = 0usize;
        let m = 1u64 << PROB_BITS;
        let wide_threshold = u64::from(tot) * 128;
        let mut active: usize = 0;
        let mut first: usize = 256;
        let mut last: usize = 0;
        let mut ge128: usize = 0;
        let mut sum_cl: f64 = 0.0;
        let mut s_floor: u32 = 0;
        let mut c_floor: u32 = 0;
        let mut sum_cl_floor: f64 = 0.0;

        let tot_f = tot as f64;
        let lambda = tot_f / ((m as f64) * core::f64::consts::LN_2);
        let scale = (m as f64) / tot_f;
        let max_f = (m - 1) as f64;
        let gap_bits = if cnt.len() <= 64 { 4.5 } else { 6.0 };
        let mut sum_b0 = 0usize;
        let mut sum_b1 = 0usize;
        let mut sum_b2 = 0usize;
        let mut last_b0 = 0usize;
        let mut last_b1 = 0usize;
        let mut last_b2 = 0usize;
        let mut eg_gap1 = 0usize;
        let mut next_sym = 0usize;
        let mut can_reuse = prev.is_some();
        let mut reuse_sum_cl: f64 = 0.0;
        let mut patch_sum_cl: f64 = 0.0;
        let mut patch_delta_sum: i32 = 0;
        let mut patch_edits: usize = 0;
        let mut patch_legacy_bytes: usize = 0;
        let mut patch_bits_acc: f64 = 0.0;

        for (i, &c) in cnt.iter().enumerate() {
            let cf = f64::from(c);
            if c != 0 {
                if first == 256 {
                    first = i;
                }
                last = i;
                active += 1;
                let cl = log.get(c as usize).copied().unwrap_or_else(|| cf * cf.log2());
                sum_cl += cl;
                if u64::from(c) * m < u64::from(tot) {
                    s_floor += 1;
                    c_floor += c;
                    sum_cl_floor += cl;
                }
                if CLASS && PROB_BITS == 10 {
                    escapes += usize::from(u64::from(c) * m >= u64::from(tot) * 13);
                }
                if u64::from(c) * m >= wide_threshold {
                    ge128 += 1;
                }
                let approx_f = (cf * scale).round().clamp(1.0, max_f) as u32;
                let b0 = (31 - approx_f.leading_zeros()) as usize;
                let b1 = (31 - ((approx_f + 1) >> 1).leading_zeros()) as usize;
                let b2 = (31 - ((approx_f + 3) >> 2).leading_zeros()) as usize;
                sum_b0 += b0;
                sum_b1 += b1;
                sum_b2 += b2;
                last_b0 = b0;
                last_b1 = b1;
                last_b2 = b2;
                eg_gap1 += eg_bits((i - next_sym) as u32, 1);
                next_sym = i + 1;
                if let Some(p) = prev {
                    let pf = p[i];
                    let af = approx_f as u16;
                    if pf == 0 {
                        can_reuse = false;
                        let zz = 2 * approx_f;
                        patch_edits += 1;
                        patch_legacy_bytes += 2 + usize::from(af >= 64);
                        patch_bits_acc += gap_bits + eg_bits(zz - 1, 0) as f64;
                        patch_sum_cl += cf * log2_u16(af);
                        patch_delta_sum += approx_f as i32;
                    } else {
                        if can_reuse {
                            reuse_sum_cl += cf * log2_u16(pf);
                        }
                        let d = (approx_f as i32) - i32::from(pf);
                        if d != 0 {
                            let zz = u32::from(((d << 1) ^ (d >> 31)) as u16);
                            let eb_leg = 2 + usize::from(zz >= 128);
                            let eb_bp = gap_bits + eg_bits(zz - 1, 0) as f64;
                            let eb_bits = eb_bp.min((eb_leg * 8) as f64);
                            let direct = cf * (log2_u16(af) - log2_u16(pf));
                            if direct - lambda * (d as f64) > eb_bits {
                                patch_edits += 1;
                                patch_legacy_bytes += eb_leg;
                                patch_bits_acc += eb_bp;
                                patch_sum_cl += cf * log2_u16(af);
                                patch_delta_sum += d;
                            } else {
                                patch_sum_cl += cf * log2_u16(pf);
                            }
                        } else {
                            patch_sum_cl += cf * log2_u16(pf);
                        }
                    }
                }
            } else if let Some(p) = prev {
                let pf = p[i];
                if pf > 0 {
                    let zz = 2 * u32::from(pf) - 1;
                    let eb_leg = 2 + usize::from(pf > 64);
                    let eb_bp = gap_bits + eg_bits(zz - 1, 0) as f64;
                    let eb_bits = eb_bp.min((eb_leg * 8) as f64);
                    if lambda * f64::from(pf) > eb_bits {
                        patch_edits += 1;
                        patch_legacy_bytes += eb_leg;
                        patch_bits_acc += eb_bp;
                        patch_delta_sum -= i32::from(pf);
                    }
                }
            }
        }
        if active == 1 {
            return (if CLASS && PROB_BITS == 12 { 4.0 + tot_f * 0.000044 } else { 2.0 }, 0.0);
        }
        let log_tot = tot_f.log2();
        let shannon_bits = tot_f * log_tot - sum_cl;
        let floor_loss_bits = if s_floor > 0 && c_floor < tot && (s_floor as u64) < m {
            let cf_tot = f64::from(c_floor);
            let c_hi = f64::from(tot - c_floor);
            let p_hi = c_hi / tot_f;
            let q_hi = ((m - s_floor as u64) as f64) / (m as f64);
            (cf_tot * (f64::from(PROB_BITS) - log_tot) + sum_cl_floor + c_hi * (p_hi / q_hi).log2())
                .max(0.0)
        } else {
            0.0
        };
        let floor_loss_bytes = floor_loss_bits * 0.125;
        let ent_bytes = shannon_bits * 0.125;
        let sparse = 2 + active * 2 + ge128;
        let dense = 3 + (last - first + 1) + ge128;
        let mut bytes = sparse.min(dense);
        if CLASS && PROB_BITS == 10 && cnt.len() == 256 {
            bytes = bytes.min(33 + active.div_ceil(2) + escapes);
        }
        let act1 = active - 1;
        let eg_f0 = 2 * (sum_b0 - last_b0) + act1;
        let eg_f1 = 2 * (sum_b1 - last_b1) + 2 * act1;
        let eg_f2 = 2 * (sum_b2 - last_b2) + 3 * act1;
        let min_eg_f = eg_f0.min(eg_f1).min(eg_f2);
        let m7_bm = 2 + cnt.len().div_ceil(8) + min_eg_f.div_ceil(8);
        let m7_sp = 3 + (eg_gap1 + min_eg_f).div_ceil(8);
        let m7_dn = 4 + ((last - first - 1) + min_eg_f).div_ceil(8);
        bytes = bytes.min(m7_bm).min(m7_sp).min(m7_dn);
        let fresh = ent_bytes + (bytes as f64) + (active as f64) * 0.05;
        if prev.is_none() {
            return (fresh, floor_loss_bytes);
        }
        let reuse = if can_reuse {
            (tot_f * f64::from(PROB_BITS) - reuse_sum_cl) * 0.125 + 1.0
        } else {
            f64::INFINITY
        };
        let patch = if patch_edits > 0 {
            let legacy_p_bytes = 2 + patch_legacy_bytes;
            let bp_p_bytes = if patch_edits >= 2 {
                2 + ((2.0 + (patch_bits_acc - 2.0).max(0.0)) * 0.125).ceil() as usize
            } else {
                usize::MAX
            };
            let est_p_bytes = legacy_p_bytes.min(bp_p_bytes);
            (tot_f * f64::from(PROB_BITS) - patch_sum_cl + lambda * (patch_delta_sum as f64)) * 0.125
                + (est_p_bytes as f64)
                + (active as f64) * 0.05
        } else {
            f64::INFINITY
        };
        (fresh.min(reuse).min(patch), floor_loss_bytes)
    }

    fn table<const PROB_BITS: u32>(row: &[u32]) -> Vec<u16> {
        let mut freqs = [0; 256];
        let mut full = [0; 256];
        full[..row.len()].copy_from_slice(row);
        rans::normalize_freqs::<PROB_BITS>(&full, &mut freqs);
        freqs.to_vec()
    }

    #[track_caller]
    fn check<const PROB_BITS: u32>(cnt: &[u32], prev: Option<&[u16]>) {
        let tot: u32 = cnt.iter().sum();
        let bits = |(b, l): (f64, f64)| (b.to_bits(), l.to_bits());
        assert_eq!(
            bits(score_row_with_prev_loss::<PROB_BITS, true>(cnt, tot, prev)),
            bits(reference::<PROB_BITS, true>(cnt, tot, prev)),
            "class row, {PROB_BITS} bits: {cnt:?} after {prev:?}"
        );
        assert_eq!(
            bits(score_row_with_prev_loss::<PROB_BITS, false>(cnt, tot, prev)),
            bits(reference::<PROB_BITS, false>(cnt, tot, prev)),
            "{PROB_BITS} bits: {cnt:?} after {prev:?}"
        );
        // The sums too: the smallest price may hide a wrong one.
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if tot != 0 {
            let got = avx2::scan_row(PROB_BITS, cnt, tot, prev);
            assert_eq!(got, scan_row_scalar(PROB_BITS, cnt, tot, prev), "{cnt:?} after {prev:?}");
        }
    }

    /// Checks `cnt` alone and after tables: its own, close ones, `other`'s, odd ones.
    fn check_tables<const PROB_BITS: u32>(cnt: &[u32], other: &[u32], rng: &mut Rng) {
        check::<PROB_BITS>(cnt, None);
        check::<PROB_BITS>(cnt, Some(&[0; 256]));
        let top = 1u16 << PROB_BITS;
        let mut edges = [0u16; 256];
        edges.iter_mut().zip([1, 63, 64, 65, 127, 128, 129, top - 1, top]).for_each(|(e, f)| *e = f);
        check::<PROB_BITS>(cnt, Some(&edges));
        if other.iter().any(|&c| c != 0) {
            check::<PROB_BITS>(cnt, Some(&table::<PROB_BITS>(other)));
        }
        if cnt.iter().all(|&c| c == 0) {
            return;
        }
        let own = table::<PROB_BITS>(cnt);
        check::<PROB_BITS>(cnt, Some(&own));
        for n in [2, 20, 120] {
            let mut near = own.clone();
            for f in &mut near {
                if rng.below(256) < n {
                    *f = [0, *f / 2, *f + 1, 1 + rng.below(80) as u16][rng.below(4) as usize].min(top);
                }
            }
            check::<PROB_BITS>(cnt, Some(&near));
        }
    }

    #[test]
    fn row_scores_are_the_reference_ones_bit_for_bit() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut rows: Vec<Vec<u32>> = vec![vec![0; 256], vec![1; 256], vec![1023; 256], vec![1024; 256]];
        // One symbol, two, and gaps of every length across words.
        for at in [0, 1, 2, 63, 64, 128, 243, 254, 255] {
            rows.push((0..256).map(|s| if s == at { 77 } else { 0 }).collect());
            rows.push((0..256).map(|s| u32::from(s == at || s == 255 - at / 2)).collect());
            rows.push((0..256).map(|s| u32::from(s % (at + 1) == at) * (s as u32 + 1)).collect());
        }
        // Counts at the thresholds: half a unit, one, 13 and 128 of 1024.
        rows.push((0..256).map(|s| [1, 2, 3, 26, 25, 256, 255, 0][s % 8]).collect());
        let mut head = vec![0u32; 256];
        head[..7].copy_from_slice(&[1, 2, 4, 52, 51, 512, 511]);
        head[200] = 4096 - head.iter().sum::<u32>();
        rows.push(head);
        for max in [1, 4, 60, 1500, 70_000, 4_000_000] {
            for n in [1, 4, 12, 40, 100, 200, 256] {
                rows.extend((0..3).map(|_| rng.row(n, max)));
            }
            let mut skewed = rng.row(200, 3);
            skewed[rng.below(256) as usize] = 300 * max;
            rows.push(skewed);
        }
        for i in 0..rows.len() {
            let other = &rows[(i * 7 + 3) % rows.len()];
            // The alphabets in use: literals, tokens, slots, offset bits.
            for len in [256, 244, 64, 16, 8, 5] {
                let cnt = &rows[i][..len];
                check_tables::<10>(cnt, other, &mut rng);
                check_tables::<11>(cnt, other, &mut rng);
                check_tables::<12>(cnt, other, &mut rng);
            }
        }
    }

    #[test]
    fn totals_past_31_bits_are_scored() {
        let mut row = vec![0u32; 256];
        (row[3], row[90], row[91]) = (3_000_000_000, 7, 1_000_000_000);
        check::<10>(&row, None);
        check::<12>(&row, Some(&table::<12>(&[5; 256])));
    }
}
