//! In-memory C interface of the Turbo, Balanced and High tiers, for `lzbench`.
//!
//! A context holds the options of a tier and what one thread reuses from call to call: segment buffers,
//! and the codec tables of Turbo. `lzbench` makes it in the `init` hook of a codec and frees it in
//! `deinit`, so only the first iteration pays for that memory, as with the contexts of `zstd`.
//!
//! The archives are those of `uz` with `--threads 1`, without a footer index.

use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};

use uz_container::{ArchiveOptions, StreamScratch, compress_stream_reusing, decompress_slice};
use uz_kernels::Tier;

/// Options of one codec and the memory its calls share.
pub struct UzContext {
    options: ArchiveOptions,
    scratch: StreamScratch,
}

/// Makes a context for `tier` (`'t'` Turbo, `'b'` Balanced, `'h'` High) with segments of `seg_mb` MiB and
/// a memory ceiling of `mem_mb` MiB. Returns null when an option is out of range.
#[unsafe(no_mangle)]
pub extern "C" fn uz_context_new(tier: u8, level: i32, seg_mb: usize, mem_mb: usize) -> *mut UzContext {
    let tier = match tier {
        b't' => Tier::Turbo,
        b'b' => Tier::Balanced,
        b'h' => Tier::High,
        _ => return std::ptr::null_mut(),
    };
    let (Some(segment_bytes), Some(max_mem_bytes)) = (seg_mb.checked_mul(1 << 20), mem_mb.checked_mul(1 << 20)) else {
        return std::ptr::null_mut();
    };
    let options = ArchiveOptions {
        tier,
        level,
        max_mem_bytes,
        segment_bytes,
        threads: 1,
        write_index: false,
        bypass_high_entropy: true,
    };
    if options.validate().is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(UzContext { options, scratch: StreamScratch::new() }))
}

/// Frees a context. Null is allowed.
///
/// # Safety
///
/// `context` comes from [`uz_context_new`] and is not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uz_context_free(context: *mut UzContext) {
    if !context.is_null() {
        // SAFETY: the caller hands back the box that `uz_context_new` leaked.
        drop(unsafe { Box::from_raw(context) });
    }
}

/// Compresses `insize` bytes at `input` into `output`, which has room for `outsize`. Returns the length of
/// the archive, or 0 on an error.
///
/// # Safety
///
/// `context` comes from [`uz_context_new`] and no other call uses it meanwhile. `input` is readable for
/// `insize` bytes and `output` writable for `outsize`, and they do not overlap. Either pointer may be null
/// if its size is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uz_compress(
    context: *mut UzContext,
    input: *const u8,
    insize: usize,
    output: *mut u8,
    outsize: usize,
) -> i64 {
    // SAFETY: the contract of this function is that of `call`.
    let result = unsafe {
        call(context, input, insize, output, outsize, |context, mut input, output| {
            let mut writer = Cursor::new(output);
            compress_stream_reusing(&mut input, &mut writer, &context.options, &mut context.scratch).ok()?;
            Some(writer.position())
        })
    };
    result.and_then(|n| i64::try_from(n).ok()).unwrap_or(0)
}

/// Restores the archive of `insize` bytes at `input` into `output`, which has room for `outsize`. Returns the
/// length of the content, or 0 on an error.
///
/// # Safety
///
/// As [`uz_compress`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn uz_decompress(
    context: *mut UzContext,
    input: *const u8,
    insize: usize,
    output: *mut u8,
    outsize: usize,
) -> i64 {
    // SAFETY: the contract of this function is that of `call`.
    let result = unsafe {
        call(context, input, insize, output, outsize, |context, input, output| {
            let info = decompress_slice(input, output, context.options.max_mem_bytes, &mut context.scratch).ok()?;
            Some(info.total_orig_bytes)
        })
    };
    result.and_then(|n| i64::try_from(n).ok()).unwrap_or(0)
}

/// Runs `f` on the context and the two buffers. `None` if a pointer is missing or `f` panics: then the
/// scratch, which may be half written, is dropped.
///
/// # Safety
///
/// As [`uz_compress`].
unsafe fn call<T>(
    context: *mut UzContext,
    input: *const u8,
    insize: usize,
    output: *mut u8,
    outsize: usize,
    f: impl FnOnce(&mut UzContext, &[u8], &mut [u8]) -> Option<T>,
) -> Option<T> {
    if (input.is_null() && insize > 0) || (output.is_null() && outsize > 0) {
        return None;
    }
    // SAFETY: null, or a context that this call alone uses.
    let context = unsafe { context.as_mut() }?;
    let input = if insize == 0 {
        &[]
    } else {
        // SAFETY: not null, and the caller vouches for `insize` bytes.
        unsafe { std::slice::from_raw_parts(input, insize) }
    };
    let output = if outsize == 0 {
        &mut []
    } else {
        // SAFETY: not null, and the caller vouches for `outsize` bytes that nothing else uses.
        unsafe { std::slice::from_raw_parts_mut(output, outsize) }
    };
    match catch_unwind(AssertUnwindSafe(|| f(context, input, output))) {
        Ok(result) => result,
        Err(_) => {
            context.scratch = StreamScratch::new();
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut seed = 7u32;
        let mut out = Vec::new();
        while out.len() < 3 << 20 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            out.extend_from_slice(format!("line {} of {}\n", seed >> 20, seed >> 27).as_bytes());
        }
        out
    }

    #[test]
    fn every_tier_round_trips_and_repeats_its_bytes() {
        let data = sample();
        for (tier, level) in [(b't', 1), (b't', 5), (b'b', 6), (b'h', 1)] {
            let context = uz_context_new(tier, level, 1, 512);
            assert!(!context.is_null());
            let mut first = Vec::new();
            for _ in 0..3 {
                let (mut coded, mut out) = (vec![0u8; data.len() + 4096], vec![0u8; data.len()]);
                // SAFETY: the context is live, and the sizes are those of the vectors.
                let n = unsafe { uz_compress(context, data.as_ptr(), data.len(), coded.as_mut_ptr(), coded.len()) };
                assert!(n > 0);
                coded.truncate(n as usize);
                // SAFETY: as above.
                let m = unsafe { uz_decompress(context, coded.as_ptr(), coded.len(), out.as_mut_ptr(), out.len()) };
                assert_eq!(m as usize, data.len());
                assert!(out == data);
                if first.is_empty() {
                    first = coded;
                } else {
                    assert!(first == coded, "a used context changes the archive");
                }
            }
            // SAFETY: made above, and not used again.
            unsafe { uz_context_free(context) };
        }
    }

    #[test]
    fn bad_arguments_return_zero() {
        assert!(uz_context_new(b'x', 5, 4, 256).is_null());
        assert!(uz_context_new(b't', 5, 0, 256).is_null());
        assert!(uz_context_new(b't', 5, usize::MAX, 256).is_null());
        assert!(uz_context_new(b't', 5, 257, 8192).is_null());
        let context = uz_context_new(b't', 1, 4, 256);
        let data = sample();
        let mut small = [0u8; 100];
        // SAFETY: the sizes are those of the buffers, and null pointers come with a refused call.
        unsafe {
            let null = std::ptr::null_mut();
            assert_eq!(uz_compress(null, data.as_ptr(), data.len(), small.as_mut_ptr(), small.len()), 0);
            assert_eq!(uz_compress(context, std::ptr::null(), 5, small.as_mut_ptr(), small.len()), 0);
            assert_eq!(uz_compress(context, data.as_ptr(), data.len(), small.as_mut_ptr(), small.len()), 0);
            assert_eq!(uz_decompress(context, data.as_ptr(), data.len(), small.as_mut_ptr(), small.len()), 0);
            uz_context_free(context);
            uz_context_free(null);
        }
    }
}
