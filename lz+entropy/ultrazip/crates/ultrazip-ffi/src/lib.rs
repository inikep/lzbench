// SPDX-License-Identifier: Apache-2.0
//! One-shot, in-memory C interface for UltraZip v2 Turbo (`cl`).

use std::io::Cursor;
use std::panic::{AssertUnwindSafe, catch_unwind};
use uz_container::{ArchiveOptions, compress_stream, decompress_stream};
use uz_kernels::Tier;

const DEFAULT_SEG_MB: usize = 64;
const MAX_MEM_BYTES: usize = 2048 << 20;

#[unsafe(no_mangle)]
pub extern "C" fn uz_turbo_compress(
    inbuf: *const u8,
    insize: usize,
    outbuf: *mut u8,
    outsize: usize,
    level: i32,
    seg_mb: usize,
) -> i64 {
    if (insize > 0 && inbuf.is_null()) || (outsize > 0 && outbuf.is_null()) {
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = if insize == 0 {
            &[]
        } else {
            // SAFETY: caller guarantees `inbuf` is valid for `insize` bytes.
            unsafe { std::slice::from_raw_parts(inbuf, insize) }
        };
        let output = if outsize == 0 {
            &mut []
        } else {
            // SAFETY: caller guarantees `outbuf` is exclusively valid for `outsize` bytes.
            unsafe { std::slice::from_raw_parts_mut(outbuf, outsize) }
        };

        let seg = if seg_mb == 0 { DEFAULT_SEG_MB } else { seg_mb };
        let Some(segment_bytes) = seg.checked_shl(20) else {
            return 0;
        };
        let opts = ArchiveOptions {
            tier: Tier::Turbo,
            level: level.clamp(1, 9),
            max_mem_bytes: MAX_MEM_BYTES,
            segment_bytes,
            threads: 1,
            write_index: false,
            bypass_high_entropy: true,
        };

        let mut reader = Cursor::new(input);
        let mut writer = Cursor::new(output);
        match compress_stream(&mut reader, &mut writer, &opts) {
            Ok(_) => i64::try_from(writer.position()).unwrap_or(0),
            Err(_) => 0,
        }
    }));
    result.unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn uz_turbo_decompress(
    inbuf: *const u8,
    insize: usize,
    outbuf: *mut u8,
    outsize: usize,
    _level: i32,
    _seg_mb: usize,
) -> i64 {
    if (insize > 0 && inbuf.is_null()) || (outsize > 0 && outbuf.is_null()) {
        return 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = if insize == 0 {
            &[]
        } else {
            // SAFETY: caller guarantees `inbuf` is valid for `insize` bytes.
            unsafe { std::slice::from_raw_parts(inbuf, insize) }
        };
        let output = if outsize == 0 {
            &mut []
        } else {
            // SAFETY: caller guarantees `outbuf` is exclusively valid for `outsize` bytes.
            unsafe { std::slice::from_raw_parts_mut(outbuf, outsize) }
        };

        let mut reader = Cursor::new(input);
        let mut writer = Cursor::new(output);
        match decompress_stream(&mut reader, &mut writer, MAX_MEM_BYTES, 1) {
            Ok(_) => i64::try_from(writer.position()).unwrap_or(0),
            Err(_) => 0,
        }
    }));
    result.unwrap_or(0)
}
