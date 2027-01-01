// Common primitives for ultrazip fast context mixing (cc / UC):
// 64-byte aligned zeroed buffer, 32-bit binary arithmetic coder,
// logistic tables, and bit-history state tables.
use std::alloc::{self, Layout};
use std::marker::PhantomData;
use std::ptr;
use std::sync::OnceLock;

// RAII 64-byte cache-line-aligned zeroed buffer.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

// SAFETY: `AlignedBuf` exclusively owns its heap allocation (no aliasing handles escape
// except through `&mut self`), so moving it across threads is sound.
unsafe impl Send for AlignedBuf {}
// SAFETY: no `&self` method mutates the buffer; shared access is read-only.
unsafe impl Sync for AlignedBuf {}

/// Placeholder layout for the empty (null) buffer; never passed to the allocator.
const EMPTY_LAYOUT: Layout = Layout::new::<u8>();

/// 64-byte aligned layout covering `bytes` rounded up to a whole cache line.
/// Sizes come from internal level configs, so overflow is a capacity bug (same policy as `Vec`).
fn aligned_layout(bytes: usize) -> Layout {
    match bytes
        .checked_next_multiple_of(64)
        .and_then(|aligned| Layout::from_size_align(aligned, 64).ok())
    {
        Some(layout) => layout,
        None => capacity_overflow(bytes),
    }
}

/// Heap bytes `AlignedBuf::alloc_zeroed(bytes)` requests: `bytes` rounded up to a cache line,
/// none for an empty buffer. Saturates instead of wrapping.
pub const fn aligned_bytes(bytes: usize) -> usize {
    match bytes.checked_next_multiple_of(64) {
        Some(aligned) => aligned,
        None => usize::MAX,
    }
}

#[cold]
#[inline(never)]
fn capacity_overflow(bytes: usize) -> ! {
    panic!("AlignedBuf capacity overflow ({bytes} bytes)")
}

impl AlignedBuf {
    pub fn new() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            layout: EMPTY_LAYOUT,
        }
    }

    pub fn alloc_zeroed(bytes: usize) -> Self {
        if bytes == 0 {
            return Self::new();
        }
        let layout = aligned_layout(bytes);
        // SAFETY: `layout` has non-zero size (`bytes > 0`) and a power-of-two alignment.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            len: bytes,
            layout,
        }
    }

    /// Allocates a 64-byte aligned buffer without zero-initializing it, avoiding
    /// upfront zero-page faults for large output buffers.
    ///
    /// # Safety
    /// The caller must not read uninitialized bytes (e.g., via `as_slice`) and must
    /// only inspect initialized prefixes via `as_slice_prefix`.
    pub unsafe fn alloc_uninit(bytes: usize) -> Self {
        if bytes == 0 {
            return Self::new();
        }
        let layout = aligned_layout(bytes);
        // SAFETY: `layout` has non-zero size (`bytes > 0`) and a power-of-two alignment.
        let ptr = unsafe { alloc::alloc(layout) };
        if ptr.is_null() {
            alloc::handle_alloc_error(layout);
        }
        Self {
            ptr,
            len: bytes,
            layout,
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Returns a slice over the first `n` initialized bytes of the buffer.
    ///
    /// # Safety
    /// `n <= self.len` and the first `n` bytes must be initialized.
    #[inline]
    pub unsafe fn as_slice_prefix(&self, n: usize) -> &[u8] {
        if n == 0 {
            &[]
        } else {
            // SAFETY: caller guarantees `n <= self.len` and bytes `0..n` are initialized.
            unsafe { std::slice::from_raw_parts(self.ptr, n) }
        }
    }

    #[inline]
    pub fn as_mut_slice_u16(&mut self) -> &mut [u16] {
        let n = self.len / 2;
        if n == 0 {
            &mut []
        } else {
            // SAFETY: `ptr` is non-null, 64-byte aligned (>= align_of::<u16>()) and owns
            // `len >= 2 * n` bytes; `&mut self` guarantees exclusive access. Callers only use
            // this on `alloc_zeroed` buffers, so every `u16` is initialized.
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u16, n) }
        }
    }

    #[inline]
    pub fn as_mut_slice_i16(&mut self) -> &mut [i16] {
        let n = self.len / 2;
        if n == 0 {
            &mut []
        } else {
            // SAFETY: same as `as_mut_slice_u16`: aligned, owned, exclusive, zero-initialized.
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut i16, n) }
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: a non-null `ptr` was returned by `alloc`/`alloc_zeroed` with `self.layout`.
            unsafe { alloc::dealloc(self.ptr, self.layout) };
            self.ptr = ptr::null_mut();
            self.len = 0;
        }
    }
}

/// Binary arithmetic coder (carry-less range coder, 32-bit state).
/// Ported from Matt Mahoney's carry-less 32-bit binary arithmetic coder (ZPAQ / `libzpaq`, Public Domain).
/// p1 = P(bit == 1) in [1, 65535]. Direct pointer output for zero push overhead.
pub struct Encoder {
    x1: u32,
    x2: u32,
    base: *mut u8,
    ptr: *mut u8,
    end: *mut u8,
    pub overflow: bool,
}

// SAFETY: Encoder owns exclusive write access to `[base, end)` inside the caller's output buffer
// for its lifetime.
unsafe impl Send for Encoder {}

impl Encoder {
    /// Creates an encoder writing into the raw buffer `dst[0..cap]`.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `cap` bytes (one allocation) for the whole lifetime
    /// of the returned `Encoder`, and must not be accessed through other pointers meanwhile.
    #[inline]
    pub unsafe fn new(dst: *mut u8, cap: usize) -> Self {
        Self {
            x1: 0,
            x2: 0xffff_ffff,
            base: dst,
            ptr: dst,
            // SAFETY: caller guarantees `dst..dst + cap` is one allocation.
            end: unsafe { dst.add(cap) },
            overflow: false,
        }
    }

    #[inline(always)]
    pub fn encode(&mut self, bit: i32, p1: u32) {
        let mut x1 = self.x1;
        let mut x2 = self.x2;
        let xmid = x1.wrapping_add((((x2 - x1) as u64 * p1 as u64) >> 16) as u32);
        if bit != 0 {
            x2 = xmid;
        } else {
            x1 = xmid.wrapping_add(1);
        }
        while ((x1 ^ x2) & 0xff00_0000) == 0 {
            if self.ptr < self.end {
                // SAFETY: `self.ptr < self.end`, so writing 1 byte and advancing by 1 is in bounds.
                unsafe {
                    *self.ptr = (x2 >> 24) as u8;
                    self.ptr = self.ptr.add(1);
                }
            } else {
                self.overflow = true;
            }
            x1 <<= 8;
            x2 = (x2 << 8) | 255;
        }
        self.x1 = x1;
        self.x2 = x2;
    }

    /// Codes the 8 bits of `byte`, the first at the top, with the probabilities `p1`: what
    /// [`Self::encode`] does for each.
    #[inline(always)]
    pub fn encode_byte(&mut self, byte: u8, p1: &[u32; 8]) {
        for (j, &p1) in p1.iter().enumerate() {
            self.encode((byte >> (7 - j)) as i32 & 1, p1);
        }
    }

    #[inline]
    pub fn flush(&mut self) {
        if self.ptr < self.end {
            // SAFETY: `self.ptr < self.end`, so writing 1 byte and advancing by 1 is in bounds.
            unsafe {
                *self.ptr = ((self.x1 >> 24) as u8).wrapping_add(1);
                self.ptr = self.ptr.add(1);
            }
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        // SAFETY: `ptr` only advances from `base` within the same allocation (`<= end`).
        unsafe { self.ptr.offset_from(self.base) as usize }
    }
}

/// Arithmetic decoder reading from a borrowed byte slice (the lifetime ties the raw cursor
/// to `src`, so the decoder cannot outlive its input).
#[derive(Clone)]
pub struct Decoder<'a> {
    x1: u32,
    x2: u32,
    x: u32,
    ptr: *const u8,
    end: *const u8,
    _src: PhantomData<&'a [u8]>,
}

impl<'a> Decoder<'a> {
    #[inline]
    pub fn new(src: &'a [u8]) -> Self {
        let range = src.as_ptr_range();
        let mut d = Self {
            x1: 0,
            x2: 0xffff_ffff,
            x: 0,
            ptr: range.start,
            end: range.end,
            _src: PhantomData,
        };
        for _ in 0..4 {
            d.x = (d.x << 8) | d.next();
        }
        d
    }

    #[inline(always)]
    fn next(&mut self) -> u32 {
        if self.ptr < self.end {
            // SAFETY: `ptr < end` and both lie within the borrowed `src` slice (`'a`).
            let b = unsafe { *self.ptr };
            // SAFETY: `ptr < end`, so `ptr + 1 <= end` stays within (or one past) `src`.
            self.ptr = unsafe { self.ptr.add(1) };
            b as u32
        } else {
            0
        }
    }

    /// The end of the part of a 1 of probability `p1`.
    #[inline(always)]
    fn split(&self, p1: u32) -> u32 {
        self.x1.wrapping_add((((self.x2 - self.x1) as u64 * p1 as u64) >> 16) as u32)
    }

    /// First step of [`Self::decode`]: takes the part of a 1 if the bit is one.
    #[inline(always)]
    pub fn take_one(&mut self, p1: u32) -> bool {
        let xmid = self.split(p1);
        let one = self.x <= xmid;
        if one {
            self.x2 = xmid;
        }
        one
    }

    /// Second step, for a 0.
    #[inline(always)]
    pub fn take_zero(&mut self, p1: u32) {
        self.x1 = self.split(p1).wrapping_add(1);
    }

    /// Last step: drops the leading bytes both ends agree on.
    #[inline(always)]
    pub fn fill(&mut self) {
        while ((self.x1 ^ self.x2) & 0xff00_0000) == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            self.x = (self.x << 8) | self.next();
        }
    }

    #[inline(always)]
    pub fn decode(&mut self, p1: u32) -> i32 {
        let xmid = self
            .x1
            .wrapping_add((((self.x2 - self.x1) as u64 * p1 as u64) >> 16) as u32);
        let y = if self.x <= xmid {
            self.x2 = xmid;
            1
        } else {
            self.x1 = xmid.wrapping_add(1);
            0
        };
        while ((self.x1 ^ self.x2) & 0xff00_0000) == 0 {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            self.x = (self.x << 8) | self.next();
        }
        y
    }
}

/// Fixed-point logistic and bit-history tables (initialized once, read-only across threads).
/// `StateTable` ported to Rust from Matt Mahoney's ZPAQ (`libzpaq.cpp`, Public Domain);
/// 129-knot `squash`/`stretch` table independently computed.
pub struct Tables {
    pub ns: [[u8; 4]; 256], // next state after 0, after 1, n0, n1
    pub rs: [[u8; 256]; 2], // state after n identical bits y
    pub dt: [i32; 1024],    // StateMap learning rate table
}

impl Tables {
    fn num_states(n0: i32, n1: i32) -> i32 {
        const BOUND: [i32; 6] = [20, 48, 15, 8, 6, 5];
        if n0 < n1 {
            return Self::num_states(n1, n0);
        }
        if n0 < 0 || !(0..6).contains(&n1) || n0 > BOUND[n1 as usize] {
            return 0;
        }
        1 + i32::from(n1 > 0 && n0 + n1 <= 17)
    }

    fn discount(n: &mut i32) {
        let v = *n;
        *n = i32::from(v >= 1)
            + i32::from(v >= 2)
            + i32::from(v >= 3)
            + i32::from(v >= 4)
            + i32::from(v >= 5)
            + i32::from(v >= 7)
            + i32::from(v >= 8);
    }

    fn next_state(n0: &mut i32, n1: &mut i32, y: i32) {
        if *n0 < *n1 {
            Self::next_state(n1, n0, 1 - y);
            return;
        }
        if y != 0 {
            *n1 += 1;
            Self::discount(n0);
        } else {
            *n0 += 1;
            Self::discount(n1);
        }
        while Self::num_states(*n0, *n1) == 0 {
            if *n1 < 2 {
                *n0 -= 1;
            } else {
                *n0 = (*n0 * (*n1 - 1) + (*n1 / 2)) / *n1;
                *n1 -= 1;
            }
        }
    }

    fn build() -> Self {
        let mut t = [[[0u8; 2]; 50]; 50];
        let mut ns = [[0u8; 4]; 256];
        let mut state = 0i32;
        for i in 0..50i32 {
            for n1 in 0..=i {
                let n0 = i - n1;
                let n = Self::num_states(n0, n1);
                if n != 0 {
                    t[n0 as usize][n1 as usize][0] = state as u8;
                    t[n0 as usize][n1 as usize][1] = (state + n - 1) as u8;
                    state += n;
                }
            }
        }
        for n0 in 0..50i32 {
            for n1 in 0..50i32 {
                let cnt = Self::num_states(n0, n1);
                for y in 0..cnt {
                    let s = t[n0 as usize][n1 as usize][y as usize] as usize;
                    let (mut a, mut b) = (n0, n1);
                    Self::next_state(&mut a, &mut b, 0);
                    ns[s][0] = t[a as usize][b as usize][0];
                    let (mut a, mut b) = (n0, n1);
                    Self::next_state(&mut a, &mut b, 1);
                    ns[s][1] = t[a as usize][b as usize][1];
                    ns[s][2] = n0 as u8;
                    ns[s][3] = n1 as u8;
                }
            }
        }

        let mut rs = [[0u8; 256]; 2];
        for (y, row) in rs.iter_mut().enumerate() {
            let mut s = 0usize;
            row[0] = 0;
            for slot in &mut row[1..] {
                s = ns[s][y] as usize;
                *slot = s as u8;
            }
        }

        let mut dt = [0i32; 1024];
        for (i, slot) in dt.iter_mut().enumerate() {
            *slot = 131_072 / (2 * i as i32 + 3);
        }

        Self {
            ns,
            rs,
            dt,
        }
    }

    #[inline(always)]
    pub fn squash16(&self, d: i32) -> i32 {
        let clamped = d.clamp(-2047, 2047);
        // `& 4095` is a no-op for the clamped range and lets LLVM drop the bounds check.
        crate::util::SQUASH16_T[((clamped + 2048) as usize) & 4095] as i32
    }

    /// Fast `squash16` when caller guarantees `clamped` is already in `[-2047, 2047]`.
    /// Out-of-contract inputs wrap (memory-safe) instead of reading out of bounds.
    #[inline(always)]
    pub fn squash16_clamped(&self, clamped: i32) -> i32 {
        debug_assert!((-2047..=2047).contains(&clamped));
        crate::util::SQUASH16_T[((clamped + 2048) as usize) & 4095] as i32
    }

    #[inline(always)]
    pub fn squash(&self, d: i32) -> i32 {
        self.squash16(d) >> 4
    }

    /// `p` must be a 12-bit probability in `0..4096`; the mask keeps out-of-contract inputs
    /// memory-safe and is folded away by LLVM for the usual `u16 >> 4` / clamped call sites.
    #[inline(always)]
    pub fn stretch(&self, p: i32) -> i32 {
        debug_assert!((0..4096).contains(&p));
        crate::util::STRETCH_T[(p as usize) & 4095] as i32
    }
}

pub fn tables() -> &'static Tables {
    static TBL: OnceLock<Tables> = OnceLock::new();
    TBL.get_or_init(Tables::build)
}
