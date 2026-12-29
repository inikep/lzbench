//! What every module needs: little-endian numbers in byte slices, branch hints, and the constants of the format.
#![allow(dead_code)]
use core::slice::SliceIndex;

/// Whether a check that fails says where that was. In the usual library, it doesn't: a function needs about 20 bytes of code for each place
/// that says so, and only a few for all others together.
const SAYS_WHERE: bool = cfg!(any(debug_assertions, feature = "places"));

/// `&v[i]` or `&v[a..b]`, for what is always there
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn part<T, I: SliceIndex<[T]>>(v: &[T], i: I) -> &I::Output {
    if SAYS_WHERE {
        return &v[i];
    }
    let Some(part) = v.get(i) else { missing() };
    part
}
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn part_mut<T, I: SliceIndex<[T]>>(v: &mut [T], i: I) -> &mut I::Output {
    if SAYS_WHERE {
        return &mut v[i];
    }
    let Some(part) = v.get_mut(i) else { missing() };
    part
}
/// N of them from number `at` on
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn chunk<const N: usize, T>(v: &[T], at: usize) -> &[T; N] {
    if SAYS_WHERE {
        return v[at..].first_chunk().unwrap();
    }
    let Some(part) = v.get(at..).and_then(|v| v.first_chunk()) else { missing() };
    part
}
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn chunk_mut<const N: usize, T>(v: &mut [T], at: usize) -> &mut [T; N] {
    if SAYS_WHERE {
        return v[at..].first_chunk_mut().unwrap();
    }
    let Some(part) = v.get_mut(at..).and_then(|v| v.first_chunk_mut()) else { missing() };
    part
}
/// `x.unwrap()`, for what is always there
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn there<T>(x: Option<T>) -> T {
    if SAYS_WHERE {
        return x.unwrap();
    }
    let Some(x) = x else { missing() };
    x
}
#[cold]
#[inline(never)]
fn missing() -> ! {
    panic!("something isn't there")
}

/// The little-endian number at `s[at..]`
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn load16(s: &[u8], at: usize) -> u32 {
    u16::from_le_bytes(*chunk(s, at)) as u32
}
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn load32(s: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(*chunk(s, at))
}
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn load64(s: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(*chunk(s, at))
}
/// Writes N bytes to `s[at..]`, for example `put(s, at, v.to_le_bytes())`.
#[inline(always)]
#[cfg_attr(any(debug_assertions, feature = "places"), track_caller)]
pub(crate) fn put<const N: usize>(s: &mut [u8], at: usize, bytes: [u8; N]) {
    *chunk_mut(s, at) = bytes;
}

/// Fills this with a byte. That's a function of its own, because where the compiler knows how many bytes there are, up to 512, it
/// writes down all the stores.
#[inline(never)]
pub(crate) fn set_bytes(to: &mut [u8], byte: u8) {
    to.fill(byte);
}

/// Tells the compiler which way a branch usually goes.
#[inline(always)]
pub(crate) fn likely(b: bool) -> bool {
    if !b {
        core::hint::cold_path();
    }
    b
}
#[inline(always)]
pub(crate) fn unlikely(b: bool) -> bool {
    if b {
        core::hint::cold_path();
    }
    b
}

/// In a loop, this keeps the compiler from unrolling it and from working on several rounds at once, which takes a lot of
/// room, for something that doesn't run often. It makes the compiler believe that memory changes here, but that costs
/// nothing where values are in registers or in arrays.
///
/// If the compiler knows that a loop has only a few rounds, it can still write all of them down, even 16 of a short loop.
/// Sometimes it is enough for that if it knows the largest number, for example from the length of an array. Slices that come
/// out of `black_box` hide both.
#[inline(always)]
pub(crate) fn no_unrolling() {
    core::hint::black_box(());
}

/// All bits if this is true. That's for places where an `if` would become a branch that CPUs can't predict.
#[inline(always)]
pub(crate) fn mask(b: bool) -> u32 {
    (b as u32).wrapping_neg()
}

/// Whether registers have 32 bits, or a test wants the code for that. (Those of some other CPUs have 64, although their addresses have
/// 32.)
pub(crate) const NARROW: bool = cfg!(any(
    zmash_narrow,
    not(any(target_pointer_width = "64", target_arch = "aarch64", target_arch = "x86_64", target_family = "wasm"))
));
/// Whether they also have no SIMD that copies 16 bytes at once
pub(crate) const PLAIN_32: bool = NARROW && cfg!(any(zmash_narrow, not(target_feature = "sse2")));

pub(crate) const BLOCK_STORED: u32 = 0;
pub(crate) const BLOCK_STATIC: u32 = 1;
pub(crate) const BLOCK_DYNAMIC: u32 = 2;
pub(crate) const MIN_MATCH: usize = 3;
pub(crate) const MAX_MATCH: usize = 258;
pub(crate) const WINDOW_SIZE: usize = 32768;
pub(crate) const NUM_LITLEN: usize = 288;
pub(crate) const NUM_OFFSET: usize = 32;
pub(crate) const NUM_PRECODE: usize = 19;
pub(crate) const EOB: usize = 256;
pub(crate) const MAX_CODELEN: usize = 15;
pub(crate) const MAX_PRE_CODELEN: usize = 7;

/// Bytes that a zlib or gzip wrapper adds (without optional gzip fields)
pub(crate) const ZLIB_OVERHEAD: usize = 6;
pub(crate) const GZIP_OVERHEAD: usize = 18;
