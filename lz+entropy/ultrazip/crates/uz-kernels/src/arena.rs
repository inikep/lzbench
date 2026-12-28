//! Aligned buffers and tables that represent their bias with zeroed storage.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::num::NonZeroUsize;
use std::ptr::NonNull;

use crate::{Error, Result};

const LARGE_ALIGNMENT: usize = 2 << 20;

/// A copyable type for which an all-zero byte representation is valid.
///
/// # Safety
///
/// A value made entirely of zero bytes must be valid as this type.
pub unsafe trait Zeroable: Copy {}

macro_rules! zeroable_primitives {
    ($($ty:ty),+ $(,)?) => {
        $(
            // SAFETY: All-zero bytes represent a valid value of the primitive.
            unsafe impl Zeroable for $ty {}
        )+
    };
}

zeroable_primitives!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, bool, char,
);

// SAFETY: Each element of an all-zero array is valid by the element's contract.
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

/// Heap or page-backed buffer aligned to at least 64 bytes.
pub struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    allocation: Option<Allocation>,
}

enum Allocation {
    Heap(Layout),
    #[cfg(any(
        windows,
        all(
            target_os = "linux",
            target_pointer_width = "64",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )
    ))]
    Pages(pages::Allocation),
}

// SAFETY: The buffer is uniquely owned and moving it transfers that ownership.
unsafe impl<T: Send> Send for AlignedBuf<T> {}
// SAFETY: Shared access only gives shared references to its elements.
unsafe impl<T: Sync> Sync for AlignedBuf<T> {}

impl<T: Zeroable> AlignedBuf<T> {
    /// Allocates a zeroed buffer. Payloads of at least 2 MiB receive 2 MiB alignment or better.
    ///
    /// # Panics
    ///
    /// Panics if the layout is invalid or allocation fails.
    pub fn zeroed(len: usize) -> Self {
        Self::try_zeroed(len).unwrap_or_else(|error| panic!("AlignedBuf: {error}"))
    }

    /// Allocates a zeroed buffer, using demand-zero pages for large buffers where supported.
    ///
    /// # Errors
    ///
    /// Returns an error for zero-sized elements, an invalid layout, or allocation failure.
    pub fn try_zeroed(len: usize) -> Result<Self> {
        let invalid_layout = || Error::InvalidInput("invalid aligned buffer layout".into());
        let elem_size = size_of::<T>();
        if elem_size == 0 {
            return Err(invalid_layout());
        }
        let bytes = elem_size.checked_mul(len).ok_or_else(invalid_layout)?;
        let alignment = align_of::<T>().max(if bytes >= LARGE_ALIGNMENT {
            LARGE_ALIGNMENT
        } else {
            64
        });
        let layout = Layout::from_size_align(bytes, alignment).map_err(|_| invalid_layout())?;
        if bytes == 0 {
            return Ok(Self {
                ptr: NonNull::without_provenance(NonZeroUsize::new(alignment).unwrap()),
                len,
                allocation: None,
            });
        }

        #[cfg(any(
            windows,
            all(
                target_os = "linux",
                target_pointer_width = "64",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )
        ))]
        if bytes >= LARGE_ALIGNMENT {
            let (ptr, allocation) = pages::Allocation::new(layout)?;
            return Ok(Self {
                ptr: ptr.cast(),
                len,
                allocation: Some(Allocation::Pages(allocation)),
            });
        }

        // SAFETY: Layout is valid and nonempty. Zeroable guarantees valid elements.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })
            .ok_or_else(out_of_memory)?
            .cast();
        Ok(Self {
            ptr,
            len,
            allocation: Some(Allocation::Heap(layout)),
        })
    }
}

fn out_of_memory() -> Error {
    Error::Io(std::io::ErrorKind::OutOfMemory.into())
}

impl<T> AlignedBuf<T> {
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: The aligned pointer covers len initialized elements, or an empty slice.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: The aligned pointer covers len initialized elements owned by self.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        match self.allocation.take() {
            Some(Allocation::Heap(layout)) => {
                // SAFETY: The heap pointer was allocated with this exact layout.
                unsafe { dealloc(self.ptr.as_ptr().cast(), layout) };
            }
            #[cfg(any(
                windows,
                all(
                    target_os = "linux",
                    target_pointer_width = "64",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )
            ))]
            Some(Allocation::Pages(allocation)) => drop(allocation),
            None => {}
        }
    }
}

#[cfg(any(
    windows,
    all(
        target_os = "linux",
        target_pointer_width = "64",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
mod pages {
    use super::*;
    use std::ffi::c_void;

    pub(super) struct Allocation {
        base: NonNull<u8>,
        #[cfg(target_os = "linux")]
        bytes: usize,
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(address: *mut c_void, size: usize, flags: u32, protect: u32)
        -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, flags: u32) -> i32;
        fn GetLargePageMinimum() -> usize;
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    #[cfg(windows)]
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(
            process_handle: *mut c_void,
            desired_access: u32,
            token_handle: *mut *mut c_void,
        ) -> i32;
        fn LookupPrivilegeValueW(
            system_name: *const u16,
            name: *const u16,
            luid: *mut Luid,
        ) -> i32;
        fn AdjustTokenPrivileges(
            token_handle: *mut c_void,
            disable_all_privileges: i32,
            new_state: *const TokenPrivileges,
            buffer_length: u32,
            previous_state: *mut TokenPrivileges,
            return_length: *mut u32,
        ) -> i32;
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct LuidAndAttributes {
        luid: Luid,
        attributes: u32,
    }

    #[cfg(windows)]
    #[repr(C)]
    struct TokenPrivileges {
        privilege_count: u32,
        privileges: [LuidAndAttributes; 1],
    }

    #[cfg(windows)]
    const _: () = assert!(size_of::<TokenPrivileges>() == 16);

    /// Smallest payload for which a Windows large-page allocation is attempted.
    #[cfg(windows)]
    const LARGE_PAGE_THRESHOLD: usize = 16 << 20;
    #[cfg(windows)]
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    #[cfg(windows)]
    const MEM_RESERVE: u32 = 0x2000;
    #[cfg(windows)]
    const MEM_COMMIT: u32 = 0x1000;
    #[cfg(windows)]
    const MEM_RELEASE: u32 = 0x8000;
    #[cfg(windows)]
    const PAGE_READWRITE: u32 = 0x04;
    #[cfg(windows)]
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    #[cfg(windows)]
    const TOKEN_QUERY: u32 = 0x0008;
    #[cfg(windows)]
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    #[cfg(windows)]
    const ERROR_SUCCESS: u32 = 0;
    #[cfg(windows)]
    const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;

    #[cfg(windows)]
    pub(super) const fn ascii_utf16_nul<const N: usize>(s: &str) -> [u16; N] {
        let bytes = s.as_bytes();
        assert!(bytes.len() + 1 == N);
        let mut out = [0u16; N];
        let mut i = 0;
        while i < bytes.len() {
            assert!(bytes[i] < 128);
            out[i] = bytes[i] as u16;
            i += 1;
        }
        out
    }

    #[cfg(windows)]
    const SE_LOCK_MEMORY_NAME: [u16; 22] = ascii_utf16_nul("SeLockMemoryPrivilege");

    #[cfg(windows)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum PrivilegeStatus {
        Enabled,
        NotAssigned,
        Error(u32),
    }

    #[cfg(windows)]
    pub(super) fn enable_token_privilege(name_utf16_nul: &[u16]) -> PrivilegeStatus {
        debug_assert_eq!(name_utf16_nul.last().copied(), Some(0));
        let mut luid = Luid {
            low_part: 0,
            high_part: 0,
        };
        // SAFETY: `name_utf16_nul` is NUL-terminated UTF-16 and `luid` points to writable stack storage.
        let ok = unsafe {
            LookupPrivilegeValueW(std::ptr::null(), name_utf16_nul.as_ptr(), &raw mut luid)
        };
        if ok == 0 {
            // SAFETY: GetLastError reads the thread's last-error code after LookupPrivilegeValueW failed.
            return PrivilegeStatus::Error(unsafe { GetLastError() });
        }

        let mut token: *mut c_void = std::ptr::null_mut();
        // SAFETY: GetCurrentProcess returns a pseudo-handle; `token` is a valid out-pointer.
        let opened = unsafe {
            OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &raw mut token,
            )
        };
        if opened == 0 {
            // SAFETY: GetLastError reads the thread's last-error code after OpenProcessToken failed.
            return PrivilegeStatus::Error(unsafe { GetLastError() });
        }

        let tp = TokenPrivileges {
            privilege_count: 1,
            privileges: [LuidAndAttributes {
                luid,
                attributes: SE_PRIVILEGE_ENABLED,
            }],
        };
        // SAFETY: `token` is an open process token handle and `tp` points to a 1-entry TOKEN_PRIVILEGES.
        let adjusted = unsafe {
            AdjustTokenPrivileges(
                token,
                0,
                &raw const tp,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        // Read GetLastError before CloseHandle so closing the handle cannot alter LastError.
        // SAFETY: GetLastError reads the thread's last-error code set by AdjustTokenPrivileges.
        let err = unsafe { GetLastError() };
        // SAFETY: `token` was opened by OpenProcessToken and is closed once here.
        unsafe { CloseHandle(token) };

        if adjusted == 0 {
            PrivilegeStatus::Error(err)
        } else if err == ERROR_NOT_ALL_ASSIGNED {
            PrivilegeStatus::NotAssigned
        } else if err == ERROR_SUCCESS {
            PrivilegeStatus::Enabled
        } else {
            PrivilegeStatus::Error(err)
        }
    }

    #[cfg(windows)]
    fn lock_memory_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            matches!(
                enable_token_privilege(&SE_LOCK_MEMORY_NAME),
                PrivilegeStatus::Enabled
            )
        })
    }

    #[cfg(target_os = "linux")]
    unsafe extern "C" {
        fn mmap(
            address: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, length: usize) -> i32;
        fn madvise(address: *mut c_void, length: usize, advice: i32) -> i32;
    }

    #[cfg(target_os = "linux")]
    const MADV_HUGEPAGE: i32 = 14;

    /// Tries to back `layout` with Windows large pages. Enables `SeLockMemoryPrivilege` once per
    /// process when assigned, and caches the result so unprivileged hosts skip doomed syscalls.
    #[cfg(windows)]
    fn large_pages(layout: Layout) -> Option<(NonNull<u8>, Allocation)> {
        if layout.size() < LARGE_PAGE_THRESHOLD || !lock_memory_enabled() {
            return None;
        }
        // SAFETY: GetLargePageMinimum has no preconditions.
        let page = unsafe { GetLargePageMinimum() };
        if page == 0 || !page.is_power_of_two() {
            return None;
        }
        let rounded = layout
            .size()
            .checked_next_multiple_of(page)
            .filter(|&bytes| bytes <= isize::MAX as usize)?;
        // SAFETY: A null address requests a new OS-chosen region; nothing else is touched.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                rounded,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            )
        };
        let base = NonNull::new(base.cast::<u8>())?;
        let allocation = Allocation { base };
        // Large pages are aligned to their own size, which normally covers the layout.
        // Dropping `allocation` releases the region if it does not.
        (base.as_ptr().align_offset(layout.align()) == 0).then_some((base, allocation))
    }

    impl Allocation {
        pub(super) fn new(layout: Layout) -> Result<(NonNull<u8>, Self)> {
            #[cfg(windows)]
            if let Some(found) = large_pages(layout) {
                return Ok(found);
            }
            // Reserve enough address space for an aligned interior payload.
            let bytes = layout
                .size()
                .checked_add(layout.align() - 1)
                .filter(|&bytes| bytes <= isize::MAX as usize)
                .ok_or_else(|| {
                    Error::InvalidInput("aligned page reservation is too large".into())
                })?;
            #[cfg(windows)]
            // SAFETY: A null address requests an OS-chosen reservation of bytes.
            let base =
                unsafe { VirtualAlloc(std::ptr::null_mut(), bytes, MEM_RESERVE, PAGE_READWRITE) };
            #[cfg(target_os = "linux")]
            // SAFETY: This requests anonymous private read/write pages with no file backing.
            let base = unsafe { mmap(std::ptr::null_mut(), bytes, 0x03, 0x22, -1, 0) };
            #[cfg(target_os = "linux")]
            if base.addr() == usize::MAX {
                return Err(out_of_memory());
            }
            let Some(base) = NonNull::new(base.cast::<u8>()) else {
                #[cfg(target_os = "linux")]
                {
                    // SAFETY: mmap succeeded above and returned a mapping at address zero.
                    unsafe { munmap(base, bytes) };
                }
                return Err(out_of_memory());
            };
            let allocation = Self {
                base,
                #[cfg(target_os = "linux")]
                bytes,
            };
            let offset = base.as_ptr().align_offset(layout.align());
            // SAFETY: The offset is at most align - 1, within the OS reservation.
            let ptr = unsafe { base.add(offset) };
            #[cfg(windows)]
            {
                // SAFETY: The page-aligned payload lies entirely within the reserved range.
                // Committing here leaves the alignment padding only reserved.
                let committed = unsafe {
                    VirtualAlloc(
                        ptr.as_ptr().cast(),
                        layout.size(),
                        MEM_COMMIT,
                        PAGE_READWRITE,
                    )
                };
                if committed.is_null() {
                    return Err(out_of_memory());
                }
            }
            #[cfg(target_os = "linux")]
            // SAFETY: The 2 MiB-aligned payload lies inside the mapping. The advice is only a
            // hint for transparent huge pages, so a failure (for example THP disabled) is ignored.
            unsafe {
                madvise(ptr.as_ptr().cast(), layout.size(), MADV_HUGEPAGE);
            }
            Ok((ptr, allocation))
        }
    }

    impl Drop for Allocation {
        fn drop(&mut self) {
            // SAFETY: This allocation owns the original OS reservation at base.
            unsafe {
                #[cfg(windows)]
                VirtualFree(self.base.as_ptr().cast(), 0, MEM_RELEASE);
                #[cfg(target_os = "linux")]
                munmap(self.base.as_ptr().cast(), self.bytes);
            }
        }
    }
}

/// A logical value that can be stored as a zero-initializable delta from a bias.
/// Encoding a value equal to its bias must produce an all-zero delta.
pub trait DeltaValue: Copy {
    type Delta: Zeroable + PartialEq;

    fn encode_delta(self, bias: Self) -> Self::Delta;
    fn decode_delta(bias: Self, delta: Self::Delta) -> Self;
    fn saturating_add_delta(self, delta: i32) -> Self;
}

impl DeltaValue for u16 {
    type Delta = i16;

    #[inline]
    fn encode_delta(self, bias: Self) -> i16 {
        self.wrapping_sub(bias) as i16
    }

    #[inline]
    fn decode_delta(bias: Self, delta: i16) -> Self {
        bias.wrapping_add_signed(delta)
    }

    #[inline]
    fn saturating_add_delta(self, delta: i32) -> Self {
        i32::from(self)
            .saturating_add(delta)
            .clamp(0, i32::from(u16::MAX)) as u16
    }
}

impl DeltaValue for i32 {
    type Delta = i32;

    #[inline]
    fn encode_delta(self, bias: Self) -> i32 {
        self.wrapping_sub(bias)
    }

    #[inline]
    fn decode_delta(bias: Self, delta: i32) -> Self {
        bias.wrapping_add(delta)
    }

    #[inline]
    fn saturating_add_delta(self, delta: i32) -> Self {
        self.saturating_add(delta)
    }
}

/// Stores values as signed deltas so a fresh allocation represents the bias without a fill.
/// Delta encoding wraps to preserve the entire logical range for any bias.
pub struct ZeroDeltaTable<T: DeltaValue = u16> {
    deltas: AlignedBuf<T::Delta>,
    bias: T,
}

impl ZeroDeltaTable<u16> {
    /// Allocates a table of 16-bit unsigned values.
    pub fn new(len: usize, bias: u16) -> Self {
        Self {
            deltas: AlignedBuf::zeroed(len),
            bias,
        }
    }
}

impl ZeroDeltaTable<i32> {
    /// Allocates a table of 32-bit signed values.
    pub fn new_i32(len: usize, bias: i32) -> Self {
        Self {
            deltas: AlignedBuf::zeroed(len),
            bias,
        }
    }
}

impl<T: DeltaValue> ZeroDeltaTable<T> {
    /// # Errors
    ///
    /// Returns an error if the backing allocation is too large or cannot be allocated.
    pub fn try_new(len: usize, bias: T) -> Result<Self> {
        Ok(Self {
            deltas: AlignedBuf::try_zeroed(len)?,
            bias,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.deltas.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> T {
        T::decode_delta(self.bias, self.deltas.as_slice()[idx])
    }

    #[inline]
    pub fn set(&mut self, idx: usize, value: T) {
        self.deltas.as_mut_slice()[idx] = value.encode_delta(self.bias);
    }

    /// Adds a signed adjustment in the logical domain, saturating at its limits.
    #[inline]
    pub fn add_delta(&mut self, idx: usize, delta: i32) {
        let value = self.get(idx).saturating_add_delta(delta);
        self.set(idx, value);
    }

    /// Restores the bias at every index, writing only to entries that have changed.
    pub fn clear_to_bias(&mut self) {
        let zero = self.bias.encode_delta(self.bias);
        for delta in self.deltas.as_mut_slice() {
            if *delta != zero {
                *delta = zero;
            }
        }
    }

    #[inline]
    pub fn bias(&self) -> T {
        self.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_buffer_supports_empty_large_and_invalid_layouts() {
        let empty = AlignedBuf::<u32>::zeroed(0);
        assert!(empty.as_slice().is_empty());
        assert_eq!(empty.as_ptr().addr() % 64, 0);

        let mut buf = AlignedBuf::<u8>::try_zeroed(LARGE_ALIGNMENT + 1).unwrap();
        assert_eq!(buf.as_ptr().addr() % LARGE_ALIGNMENT, 0);
        assert_eq!(buf.as_slice()[0], 0);
        assert_eq!(buf.as_slice()[LARGE_ALIGNMENT], 0);
        buf.as_mut_slice()[LARGE_ALIGNMENT] = 23;
        assert_eq!(buf.as_slice()[LARGE_ALIGNMENT], 23);

        assert!(AlignedBuf::<u8>::try_zeroed(usize::MAX).is_err());
        assert!(AlignedBuf::<u32>::try_zeroed(usize::MAX).is_err());
        assert!(AlignedBuf::<[u8; 0]>::try_zeroed(1).is_err());
    }

    #[test]
    fn large_page_sized_buffers_are_zeroed_writable_and_freed() {
        // Small heap buffers and page-backed buffers above the 16 MiB large-page threshold
        // must behave the same whether or not the process may lock large pages.
        let mut small = AlignedBuf::<u64>::zeroed(100);
        assert_eq!(small.as_ptr().addr() % 64, 0);
        small.as_mut_slice()[99] = 7;
        assert_eq!(small.as_slice().iter().sum::<u64>(), 7);

        for round in 0..3 {
            for bytes in [16 << 20, (16 << 20) + 1, (24 << 20) + 4096] {
                let len = bytes / size_of::<u32>();
                let mut buf = AlignedBuf::<u32>::try_zeroed(len).unwrap();
                assert_eq!(buf.len(), len);
                assert_eq!(buf.as_ptr().addr() % LARGE_ALIGNMENT, 0);
                let slice = buf.as_mut_slice();
                assert_eq!((slice[0], slice[len / 2], slice[len - 1]), (0, 0, 0));
                slice[0] = round;
                slice[len - 1] = u32::MAX - round;
                assert_eq!(buf.as_slice()[0], round);
                assert_eq!(buf.as_slice()[len - 1], u32::MAX - round);
            }
        }
    }

    #[test]
    fn u16_roundtrips_with_any_bias() {
        for bias in [0, 1, 32768, u16::MAX] {
            let mut table = ZeroDeltaTable::new(3, bias);
            assert_eq!(table.deltas.as_slice(), &[0; 3]);
            assert!((0..table.len()).all(|i| table.get(i) == bias));
            table.set(0, 0);
            table.set(1, u16::MAX);
            assert_eq!(table.get(0), 0);
            assert_eq!(table.get(1), u16::MAX);
            assert_eq!(table.get(2), bias);
            table.add_delta(0, i32::MAX);
            table.add_delta(1, i32::MIN);
            assert_eq!(table.get(0), u16::MAX);
            assert_eq!(table.get(1), 0);
            table.clear_to_bias();
            assert_eq!(table.deltas.as_slice(), &[0; 3]);
            assert!((0..table.len()).all(|i| table.get(i) == bias));
        }
    }

    #[test]
    fn i32_deltas_roundtrip_and_saturate() {
        let mut table = ZeroDeltaTable::new_i32(3, i32::MIN);
        assert_eq!(table.deltas.as_slice(), &[0; 3]);
        assert_eq!(table.get(2), i32::MIN);
        table.set(0, i32::MAX);
        table.add_delta(0, 1);
        table.add_delta(1, -1);
        assert_eq!(table.get(0), i32::MAX);
        assert_eq!(table.get(1), i32::MIN);
        table.add_delta(0, i32::MIN);
        assert_eq!(table.get(0), -1);
        table.clear_to_bias();
        assert_eq!(table.deltas.as_slice(), &[0; 3]);
        assert_eq!(table.get(0), i32::MIN);
    }

    #[cfg(windows)]
    #[test]
    fn windows_large_pages_do_not_fail_with_privilege_not_held() {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLastError() -> u32;
            fn SetLastError(err: u32);
        }

        const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
        const SE_CHANGE_NOTIFY_NAME: [u16; 24] =
            super::pages::ascii_utf16_nul("SeChangeNotifyPrivilege");
        const SE_LOCK_MEMORY_NAME: [u16; 22] =
            super::pages::ascii_utf16_nul("SeLockMemoryPrivilege");

        assert_eq!(
            super::pages::enable_token_privilege(&SE_CHANGE_NOTIFY_NAME),
            super::pages::PrivilegeStatus::Enabled
        );
        let lock_status = super::pages::enable_token_privilege(&SE_LOCK_MEMORY_NAME);
        assert!(
            matches!(
                lock_status,
                super::pages::PrivilegeStatus::Enabled
                    | super::pages::PrivilegeStatus::NotAssigned
            ),
            "unexpected SeLockMemoryPrivilege status: {lock_status:?}"
        );

        // Warm up any process-wide initialization before measuring LastError.
        let _warmup = AlignedBuf::<u32>::try_zeroed(4 << 20).unwrap();
        // SAFETY: SetLastError sets the calling thread's error slot.
        unsafe { SetLastError(0) };
        let buf = AlignedBuf::<u32>::try_zeroed(4 << 20).unwrap();
        // SAFETY: GetLastError reads the calling thread's last-error code.
        let last_err = unsafe { GetLastError() };
        assert_eq!(buf.len(), 4 << 20);
        assert_ne!(
            last_err, ERROR_PRIVILEGE_NOT_HELD,
            "large-page VirtualAlloc failed with ERROR_PRIVILEGE_NOT_HELD (1314)"
        );
    }
}
