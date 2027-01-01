//! Pure-Rust, zero-dependency, SIMD-accelerated linear-time Suffix Array (SA-IS),
//! Burrows-Wheeler Transform (BWT), inverse BWT (unBWT), and LCP library.
//!
//! Faithful port of the single-threaded algorithms of Ilya Grebnov's `libsais` (v2.12.3),
//! licensed under `Apache-2.0 WITH LLVM-exception`.

#[cfg(target_arch = "x86_64")]
mod classify;
pub mod lcp;
pub mod sais;
mod sais32;
mod sais_par;
mod sysmon;
mod team;
pub mod unbwt;

use std::fmt;

/// Error returned by `libsais-rs` operations on invalid arguments or buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Input exceeds `i32::MAX` elements or contains invalid indices/values.
    InvalidInput,
    /// Provided output or workspace slice is smaller than required.
    BufferTooSmall,
    /// Primary index is out of valid range for inverse BWT.
    InvalidPrimaryIndex,
    /// Auxiliary sampling rate `r` is not a power of two or auxiliary slice is too small.
    InvalidAuxRate,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => f.write_str("invalid input length or index"),
            Self::BufferTooSmall => f.write_str("output or working buffer is too small"),
            Self::InvalidPrimaryIndex => f.write_str("primary index out of range"),
            Self::InvalidAuxRate => f.write_str("invalid auxiliary index rate or buffer"),
        }
    }
}

impl std::error::Error for Error {}

/// Reusable scratch context eliminating heap allocations across repeated `libsais` / `unbwt` calls.
#[derive(Default)]
pub struct Context {
    pub(crate) buckets: Vec<i32>,
    pub(crate) bucket2: Vec<u32>,
    pub(crate) fastbits: Vec<u16>,
    pub(crate) marks: Vec<u32>,
    pub(crate) slack: Vec<u8>,
    pub(crate) links: Vec<u32>,
    /// First-symbol lookup of the symbol-rows inverse BWT (`n <= 8 MiB`).
    pub(crate) first_symbols: Vec<u8>,
    /// Per-thread setup tables of the multi-threaded inverse BWT.
    pub(crate) par_tables: Vec<u32>,
    /// Disables [`advise_huge_pages`] for calls made with this context.
    pub(crate) no_huge_pages: bool,
}

impl Context {
    /// Creates an empty reusable context.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables (default) or disables the transparent-huge-page advice for the `SA` / work buffers
    /// of large inputs (Linux x86-64 only; see the crate README). Disable it if page-fault
    /// latency from huge-page compaction matters more than throughput.
    pub fn set_huge_pages(&mut self, enabled: bool) {
        self.no_huge_pages = !enabled;
    }
}

/// Smallest buffer that receives the huge-page advice (TLB reach of 4 KiB pages is ~8 MiB).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const HUGE_PAGE_MIN_BYTES: usize = 64 << 20;

/// Asks Linux to back the 2 MiB-aligned interior of `buf` with transparent huge pages
/// (`madvise(MADV_HUGEPAGE)`), which removes most TLB misses of the random `SA` / `biPSI`
/// accesses on large inputs. Purely advisory: errors are ignored, contents never change, and only
/// pages that are not faulted in yet are affected. No-op on other targets and small buffers.
#[inline]
pub(crate) fn advise_huge_pages<T>(ctx: &Context, buf: &mut [T]) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        const HUGE: usize = 2 << 20;
        let start = buf.as_mut_ptr() as usize;
        let lo = start.next_multiple_of(HUGE);
        let hi = (start + std::mem::size_of_val(buf)) & !(HUGE - 1);
        if !ctx.no_huge_pages && hi > lo && hi - lo >= HUGE_PAGE_MIN_BYTES {
            // SAFETY: raw `madvise(lo, hi - lo, MADV_HUGEPAGE)` (syscall 28, advice 14) on a
            // page-aligned range inside the exclusively borrowed `buf`; it only changes the paging
            // policy, never memory contents, and the kernel clobbers just `rax`, `rcx` and `r11`.
            unsafe {
                std::arch::asm!(
                    "syscall",
                    inlateout("rax") 28isize => _,
                    in("rdi") lo,
                    in("rsi") hi - lo,
                    in("rdx") 14usize,
                    lateout("rcx") _,
                    lateout("r11") _,
                    options(nostack),
                );
            }
        }
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (ctx, buf);
}

pub use lcp::{libsais_lcp, libsais_plcp};
pub use sais::{
    libsais, libsais_bwt, libsais_bwt_aux, libsais_bwt_aux_with_ctx, libsais_bwt_with_ctx,
    libsais_int, libsais_with_ctx,
};
pub use sais_par::{
    libsais_bwt_aux_par, libsais_bwt_aux_par_with_ctx, libsais_bwt_par, libsais_bwt_par_with_ctx, libsais_par,
    libsais_par_with_ctx,
};
pub use unbwt::{
    libsais_unbwt, libsais_unbwt_aux, libsais_unbwt_par, libsais_unbwt_par_with_ctx, libsais_unbwt_with_ctx,
};

/// Convenience API: computes and returns the suffix array of `text`.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `text.len() > i32::MAX as usize`.
pub fn suffix_array(text: &[u8]) -> Result<Vec<i32>, Error> {
    if text.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut sa = vec![0i32; text.len()];
    libsais(text, &mut sa, None)?;
    Ok(sa)
}

/// Convenience API: computes the forward BWT of `text`, returning `(bwt_bytes, primary_index)`.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `text.len() > i32::MAX as usize`.
pub fn bwt(text: &[u8]) -> Result<(Vec<u8>, i32), Error> {
    if text.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut out = vec![0u8; text.len()];
    let mut work = vec![0i32; text.len()];
    let primary = libsais_bwt(text, &mut out, &mut work, None)?;
    Ok((out, primary))
}

/// Convenience API: computes the suffix array of `text` on up to `threads` threads (`0` = all
/// cores). The result is identical to [`suffix_array`] for every thread count.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `text.len() > i32::MAX as usize`.
pub fn suffix_array_par(text: &[u8], threads: usize) -> Result<Vec<i32>, Error> {
    if text.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut sa = vec![0i32; text.len()];
    libsais_par(text, &mut sa, None, threads)?;
    Ok(sa)
}

/// Convenience API: forward BWT of `text` on up to `threads` threads (`0` = all cores), returning
/// `(bwt_bytes, primary_index)`. The result is identical to [`bwt`] for every thread count.
///
/// # Errors
/// Returns [`Error::InvalidInput`] if `text.len() > i32::MAX as usize`.
pub fn bwt_par(text: &[u8], threads: usize) -> Result<(Vec<u8>, i32), Error> {
    if text.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut out = vec![0u8; text.len()];
    let mut work = vec![0i32; text.len()];
    let primary = libsais_bwt_par(text, &mut out, &mut work, None, threads)?;
    Ok((out, primary))
}

/// Convenience API: computes the inverse BWT of `bwt` using `primary_index`.
///
/// # Errors
/// Returns [`Error::InvalidPrimaryIndex`] or [`Error::InvalidInput`] on malformed input.
pub fn unbwt(bwt: &[u8], primary_index: i32) -> Result<Vec<u8>, Error> {
    if bwt.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut out = vec![0u8; bwt.len()];
    let mut work = vec![0i32; bwt.len() + 1];
    libsais_unbwt(bwt, &mut out, &mut work, None, primary_index)?;
    Ok(out)
}

/// Convenience API: multi-threaded inverse BWT on up to `threads` threads (`0` = all cores).
///
/// # Errors
/// Returns [`Error::InvalidPrimaryIndex`] or [`Error::InvalidInput`] on malformed input.
pub fn unbwt_par(bwt: &[u8], primary_index: i32, threads: usize) -> Result<Vec<u8>, Error> {
    if bwt.len() > i32::MAX as usize {
        return Err(Error::InvalidInput);
    }
    let mut out = vec![0u8; bwt.len()];
    let mut work = vec![0i32; bwt.len() + 1];
    libsais_unbwt_par(bwt, &mut out, &mut work, None, primary_index, threads)?;
    Ok(out)
}
