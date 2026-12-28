//! lzbench-local C interface to zmash, see include/zmash_ffi.h.

use std::panic::catch_unwind;
use zmash::{Compressor, Decompressor, Format};

/// # Safety
/// `p` has to point to `n` bytes that nothing writes to during `'a`. It may be null if `n` is 0.
unsafe fn input<'a>(p: *const u8, n: usize) -> &'a [u8] {
    // SAFETY: the caller promises this.
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

/// # Safety
/// `p` has to point to `n` initialized bytes that nothing else uses during `'a`. It may be null if `n` is 0.
unsafe fn output<'a>(p: *mut u8, n: usize) -> &'a mut [u8] {
    // SAFETY: the caller promises this.
    if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(p, n) } }
}

/// # Safety
/// The pointers and sizes have to describe two buffers that don't overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zmash_ffi_compress(
    from: *const u8,
    from_size: usize,
    to: *mut u8,
    to_size: usize,
    level: i32,
) -> usize {
    catch_unwind(|| {
        // SAFETY: the caller promises this.
        let (from, to) = unsafe { (input(from, from_size), output(to, to_size)) };
        let mut compressor = Compressor::new(u32::try_from(level).ok()?)?;
        compressor.compress(Format::Raw, from, to).ok()
    })
    .ok()
    .flatten()
    .unwrap_or(0)
}

/// # Safety
/// The pointers and sizes have to describe two buffers that don't overlap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zmash_ffi_decompress(from: *const u8, from_size: usize, to: *mut u8, to_size: usize) -> usize {
    catch_unwind(|| {
        // SAFETY: the caller promises this.
        let (from, to) = unsafe { (input(from, from_size), output(to, to_size)) };
        Decompressor::new().decompress(Format::Raw, from, to).ok().map(|done| done.written)
    })
    .ok()
    .flatten()
    .unwrap_or(0)
}
