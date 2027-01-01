//! Linear-time PLCP and LCP array construction (Kärkkäinen-Manzini-Puglisi).

use crate::Error;
use crate::sais::{prefetch_r, prefetch_w};

/// Prefetch distance of the three passes, in suffixes (C `libsais_compute_phi`,
/// `libsais_compute_plcp` and `libsais_compute_lcp` use 64).
const PD: usize = 64;

/// Computes the Permuted Longest Common Prefix (`PLCP`) array in $O(n)$ time.
///
/// `plcp[i]` equals the LCP of suffix `i` and its lexicographical predecessor in `sa`.
///
/// # Errors
/// Returns [`Error::InvalidInput`] or [`Error::BufferTooSmall`] if lengths mismatch or `sa` contains out-of-range indices.
/// Returns [`Error::InvalidInput`] when `sa` is not a permutation of `0..n` and a slot of `plcp`
/// that no entry of `sa` overwrote holds a value `>= n`; with other stale values the call
/// succeeds and the contents of `plcp` are unspecified.
pub fn libsais_plcp(text: &[u8], sa: &[i32], plcp: &mut [i32]) -> Result<(), Error> {
    let n = text.len();
    if n > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    if sa.len() < n || plcp.len() < n {
        return Err(Error::BufferTooSmall);
    }
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if sa[0] != 0 {
            return Err(Error::InvalidInput);
        }
        plcp[0] = 0;
        return Ok(());
    }

    let mut sp = crate::sysmon::Span::start("plcp");
    sp.num("n", n as u64);

    // Build Phi array in `plcp`: phi[sa[k]] = sa[k - 1], phi[sa[0]] = -1. The scattered stores are
    // prefetched `PD` suffixes ahead (the address is only a hint: it is never dereferenced).
    let mut prev = -1i32;
    for k in 0..n {
        if k + PD < n {
            prefetch_w(plcp.as_ptr().wrapping_add(sa[k + PD] as u32 as usize));
        }
        let cur = sa[k];
        let cu = cur as usize;
        if cur < 0 || cu >= n {
            return Err(Error::InvalidInput);
        }
        plcp[cu] = prev;
        prev = cur;
    }
    sp.phase("phi");

    // Compute PLCP in text order. The text at the predecessor of suffix `i + PD` is prefetched
    // with the current match length (C `libsais_compute_plcp`): that read misses the cache and
    // otherwise waits for the previous comparison to end. Hint only, as above.
    let mut l = 0usize;
    let tptr = text.as_ptr();
    for i in 0..n {
        if i + PD < n {
            prefetch_r(tptr.wrapping_add((plcp[i + PD] as u32 as usize).wrapping_add(l)));
        }
        let slot = &mut plcp[i];
        let j = *slot;
        if j < 0 {
            *slot = 0;
            l = 0;
            continue;
        }
        let ju = j as usize;
        if ju >= n {
            // Only reachable when `sa` is not a permutation (a slot kept the caller's value).
            return Err(Error::InvalidInput);
        }
        let max_l = n - i.max(ju);
        if l > max_l {
            l = max_l;
        }
        // SAFETY: `i < n` and `ju < n`, so `max_l = n - max(i, ju)` keeps both `i + max_l` and
        // `ju + max_l` within `text`: the 8-byte reads end at `l + 8 <= max_l` and the byte
        // reads happen at `l < max_l`.
        unsafe {
            while l + 8 <= max_l {
                let a = (tptr.add(i + l) as *const u64).read_unaligned();
                let b = (tptr.add(ju + l) as *const u64).read_unaligned();
                let diff = a ^ b;
                if diff != 0 {
                    l += (diff.trailing_zeros() >> 3) as usize;
                    break;
                }
                l += 8;
            }
            while l < max_l && *tptr.add(i + l) == *tptr.add(ju + l) {
                l += 1;
            }
        }
        *slot = l as i32;
        l = l.saturating_sub(1);
    }
    sp.phase("plcp");
    sp.finish();
    Ok(())
}

/// Computes the Longest Common Prefix (`LCP`) array from `plcp` and `sa` in $O(n)$ time.
///
/// `lcp[k] = plcp[sa[k]]` for `k in 0..n`.
///
/// # Errors
/// Returns [`Error::BufferTooSmall`] or [`Error::InvalidInput`] on invalid dimensions or indices.
pub fn libsais_lcp(plcp: &[i32], sa: &[i32], lcp: &mut [i32]) -> Result<(), Error> {
    let n = plcp.len();
    if sa.len() < n || lcp.len() < n {
        return Err(Error::BufferTooSmall);
    }
    let mut sp = crate::sysmon::Span::start("lcp");
    sp.num("n", n as u64);
    // The gathered `plcp` entries are prefetched `PD` suffixes ahead (hint only).
    for k in 0..n {
        if k + PD < n {
            prefetch_r(plcp.as_ptr().wrapping_add(sa[k + PD] as u32 as usize));
        }
        let s = sa[k];
        let su = s as usize;
        if s < 0 || su >= n {
            return Err(Error::InvalidInput);
        }
        lcp[k] = plcp[su];
    }
    sp.finish();
    Ok(())
}
