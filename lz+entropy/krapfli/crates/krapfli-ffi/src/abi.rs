// SPDX-License-Identifier: MIT
//! The exported functions. Everything `unsafe` in this crate is here.

use crate::Status;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Largest output of [`krapfli_compress`] for `input_size` bytes, or 0 on overflow.
#[unsafe(no_mangle)]
pub extern "C" fn krapfli_compress_bound(input_size: usize) -> usize {
    // Stored meta-blocks: a few bytes for each started 64 KiB, plus the stream header and end.
    input_size
        .checked_shr(14)
        .and_then(|blocks| blocks.checked_mul(4))
        .and_then(|overhead| overhead.checked_add(input_size))
        .and_then(|size| size.checked_add(64))
        .unwrap_or(0)
}

/// Compresses `input` into `output`. See `krapfli.h`.
///
/// # Safety
///
/// `input` must be valid for reading `input_size` bytes, `output` for writing
/// `*output_size` bytes, and `output_size` for reading and writing. They must
/// not overlap. `input` may be null if `input_size` is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krapfli_compress(
    input: *const u8,
    input_size: usize,
    output: *mut u8,
    output_size: *mut usize,
    effort: u32,
    lgwin: u32,
    threads: u32,
) -> i32 {
    // SAFETY: the caller upholds the contract of `transform`, which is the same.
    unsafe {
        transform(input, input_size, output, output_size, |data, _| {
            let lgwin = u8::try_from(lgwin).map_err(|_| Status::BadArgument)?;
            let threads = usize::try_from(threads).map_err(|_| Status::BadArgument)?;
            crate::compress(data, effort, lgwin, threads)
        })
    }
}

/// Decompresses the Brotli stream `input` into `output`. See `krapfli.h`.
///
/// # Safety
///
/// As for [`krapfli_compress`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn krapfli_decompress(
    input: *const u8,
    input_size: usize,
    output: *mut u8,
    output_size: *mut usize,
) -> i32 {
    // SAFETY: the caller upholds the contract of `transform`, which is the same.
    unsafe { transform(input, input_size, output, output_size, crate::decompress) }
}

/// Runs `work` on the input and the output capacity, and copies its result out.
///
/// # Safety
///
/// As for [`krapfli_compress`].
unsafe fn transform(
    input: *const u8,
    input_size: usize,
    output: *mut u8,
    output_size: *mut usize,
    work: impl FnOnce(&[u8], usize) -> Result<Vec<u8>, Status>,
) -> i32 {
    if output.is_null() || output_size.is_null() || (input.is_null() && input_size != 0) {
        return code(Status::BadArgument);
    }
    if isize::try_from(input_size).is_err() {
        return code(Status::BadArgument);
    }
    let data = if input_size == 0 {
        &[]
    } else {
        // SAFETY: not null, valid for `input_size` bytes by contract, and at most `isize::MAX`.
        unsafe { std::slice::from_raw_parts(input, input_size) }
    };
    // SAFETY: not null, and valid for reading by contract.
    let capacity = unsafe { output_size.read() };
    // A panic must not unwind into C.
    let result = catch_unwind(AssertUnwindSafe(|| work(data, capacity)));
    let bytes = match result {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(status)) => return code(status),
        Err(_) => return code(Status::Failed),
    };
    if bytes.len() > capacity {
        return code(Status::OutputTooSmall);
    }
    // SAFETY: `output` is valid for `capacity` bytes, which is enough, and a new `Vec` cannot
    // overlap it.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), output, bytes.len()) };
    // SAFETY: not null, and valid for writing by contract.
    unsafe { output_size.write(bytes.len()) };
    code(Status::Ok)
}

#[expect(
    clippy::as_conversions,
    reason = "reading the discriminant of a `repr(i32)` enum has no other safe spelling"
)]
const fn code(status: Status) -> i32 {
    status as i32
}
