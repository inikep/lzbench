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

/// Zeroed buffer, aligned to 64 bytes or, when it holds 2 MiB or more, to 2 MiB.
///
/// From that size on, the memory comes straight from the system, already zero:
///
/// - Windows: large pages from 16 MiB on, if the account may lock memory. Otherwise ordinary pages,
///   and only those of the payload are committed.
/// - Linux on 64-bit x86 and ARM: ordinary pages, with a hint that asks for huge ones.
///
/// Smaller buffers, and all of them on other systems, come from the heap. An empty buffer allocates
/// nothing.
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
                ptr: NonNull::without_provenance(NonZeroUsize::new(alignment).ok_or_else(invalid_layout)?),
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
    /// Number of elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer holds no element.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Pointer to the first of [`Self::len`] elements. An empty buffer gives an aligned pointer to
    /// nothing.
    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Same as [`Self::as_ptr`], to write.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// All the elements.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: The aligned pointer covers len initialized elements, or an empty slice.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// All the elements, to write.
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
    #[cfg(windows)]
    use std::{
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        sync::{Mutex, MutexGuard, PoisonError},
    };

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
    const fn ascii_utf16_nul<const N: usize>(s: &str) -> [u16; N] {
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

    /// Why a privilege could not be enabled.
    #[cfg(windows)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PrivilegeError {
        NotAssigned,
        Os(u32),
    }

    #[cfg(windows)]
    fn last_error() -> u32 {
        // SAFETY: GetLastError only reads the last-error code of the calling thread.
        unsafe { GetLastError() }
    }

    /// The number that stands for a privilege until Windows restarts.
    #[cfg(windows)]
    fn privilege_luid(name_utf16_nul: &[u16]) -> std::result::Result<Luid, PrivilegeError> {
        debug_assert_eq!(name_utf16_nul.last().copied(), Some(0));
        let mut luid = Luid {
            low_part: 0,
            high_part: 0,
        };
        // SAFETY: `name_utf16_nul` is NUL-terminated UTF-16 and `luid` points to writable storage.
        let found = unsafe {
            LookupPrivilegeValueW(std::ptr::null(), name_utf16_nul.as_ptr(), &raw mut luid)
        };
        if found == 0 {
            Err(PrivilegeError::Os(last_error()))
        } else {
            Ok(luid)
        }
    }

    /// A privilege enabled in the token of this process. Dropping it restores the state from before:
    /// one that was enabled already stays enabled.
    #[cfg(windows)]
    struct EnabledPrivilege {
        token: OwnedHandle,
        /// What enabling changed: no entry when the privilege was enabled already.
        previous: TokenPrivileges,
    }

    #[cfg(windows)]
    impl EnabledPrivilege {
        fn new(luid: Luid) -> std::result::Result<Self, PrivilegeError> {
            let mut token: *mut c_void = std::ptr::null_mut();
            let access = TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY;
            // SAFETY: GetCurrentProcess returns a pseudo-handle; `token` is a valid out-pointer.
            if unsafe { OpenProcessToken(GetCurrentProcess(), access, &raw mut token) } == 0 {
                return Err(PrivilegeError::Os(last_error()));
            }
            // SAFETY: OpenProcessToken succeeded, so `token` is open and nothing else closes it.
            let token = unsafe { OwnedHandle::from_raw_handle(token) };
            let attributes = SE_PRIVILEGE_ENABLED;
            let privileges = [LuidAndAttributes { luid, attributes }];
            let list = |privilege_count| TokenPrivileges {
                privilege_count,
                privileges,
            };
            let mut enabled = Self {
                token,
                previous: list(0),
            };
            match enabled.adjust(&list(1)) {
                ERROR_SUCCESS => Ok(enabled),
                ERROR_NOT_ALL_ASSIGNED => Err(PrivilegeError::NotAssigned),
                error => Err(PrivilegeError::Os(error)),
            }
        }

        /// Applies `wanted` and keeps what that changed in `previous`. Returns the last-error code,
        /// which this function of Windows sets on success too.
        fn adjust(&mut self, wanted: &TokenPrivileges) -> u32 {
            let mut length = 0u32;
            // SAFETY: the token is open with both rights this needs. `wanted` and `previous` are
            // distinct lists with room for one entry, and only the entry of `wanted` can change.
            unsafe {
                AdjustTokenPrivileges(
                    self.token.as_raw_handle(),
                    0,
                    wanted,
                    size_of::<TokenPrivileges>() as u32,
                    &raw mut self.previous,
                    &raw mut length,
                );
            }
            last_error()
        }
    }

    #[cfg(windows)]
    impl Drop for EnabledPrivilege {
        fn drop(&mut self) {
            let before = TokenPrivileges { ..self.previous };
            self.adjust(&before);
        }
    }

    /// A privilege that is enabled only while somebody uses it. A process has one set of privileges,
    /// so threads that need this one at the same time share it: the first enables it and the last
    /// restores it. The lock is not held in between, so their allocations still run side by side.
    #[cfg(windows)]
    struct SharedPrivilege {
        name_utf16_nul: &'static [u16],
        state: Mutex<PrivilegeState>,
    }

    #[cfg(windows)]
    struct PrivilegeState {
        /// Kept from the first use: Windows asks another process for it, which takes 0.1 ms, and
        /// the rest takes 4 us.
        luid: Option<Luid>,
        users: usize,
        enabled: Option<EnabledPrivilege>,
        /// Set by the first failure, so that unprivileged hosts skip doomed syscalls.
        denied: bool,
    }

    #[cfg(windows)]
    impl PrivilegeState {
        fn enable(&mut self, name_utf16_nul: &[u16]) -> std::result::Result<(), PrivilegeError> {
            let luid = match self.luid {
                Some(luid) => luid,
                None => *self.luid.insert(privilege_luid(name_utf16_nul)?),
            };
            self.enabled = Some(EnabledPrivilege::new(luid)?);
            Ok(())
        }
    }

    #[cfg(windows)]
    impl SharedPrivilege {
        const fn new(name_utf16_nul: &'static [u16]) -> Self {
            let state = PrivilegeState {
                luid: None,
                users: 0,
                enabled: None,
                denied: false,
            };
            Self {
                name_utf16_nul,
                state: Mutex::new(state),
            }
        }

        fn state(&self) -> MutexGuard<'_, PrivilegeState> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        /// Enables the privilege until the result is dropped, or returns `None` if it cannot be.
        fn acquire(&self) -> Option<PrivilegeUse<'_>> {
            let mut state = self.state();
            if state.users == 0 && !state.denied {
                state.denied = state.enable(self.name_utf16_nul).is_err();
            }
            if state.denied {
                return None;
            }
            state.users += 1;
            Some(PrivilegeUse(self))
        }
    }

    /// One use of a [`SharedPrivilege`].
    #[cfg(windows)]
    struct PrivilegeUse<'a>(&'a SharedPrivilege);

    #[cfg(windows)]
    impl Drop for PrivilegeUse<'_> {
        fn drop(&mut self) {
            let mut state = self.0.state();
            state.users -= 1;
            if state.users == 0 {
                // Restored under the lock: a thread that starts now waits, then enables it again.
                state.enabled = None;
            }
        }
    }

    #[cfg(windows)]
    static LOCK_MEMORY: SharedPrivilege = SharedPrivilege::new(&SE_LOCK_MEMORY_NAME);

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

    /// Allocates `bytes` of large pages, or returns the Windows error code.
    #[cfg(windows)]
    fn alloc_large(bytes: usize) -> std::result::Result<NonNull<u8>, u32> {
        // SAFETY: A null address requests a new OS-chosen region; nothing else is touched.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                bytes,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            )
        };
        NonNull::new(base.cast::<u8>()).ok_or_else(last_error)
    }

    /// Tries to back `layout` with Windows large pages. `SeLockMemoryPrivilege` is enabled for the
    /// attempt only: left on, any other code of the host process could lock memory with it.
    #[cfg(windows)]
    fn large_pages(layout: Layout) -> Option<(NonNull<u8>, Allocation)> {
        if layout.size() < LARGE_PAGE_THRESHOLD {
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
        let privilege = LOCK_MEMORY.acquire()?;
        let attempt = alloc_large(rounded);
        drop(privilege);
        let base = attempt.ok()?;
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

    #[cfg(all(test, windows))]
    mod tests {
        use super::*;
        use std::time::{Duration, Instant};

        const ERROR_NO_SUCH_PRIVILEGE: u32 = 1313;
        const ERROR_PRIVILEGE_NOT_HELD: u32 = 1314;
        /// Every account has it, and a process starts with it on.
        const CHANGE_NOTIFY: [u16; 24] = ascii_utf16_nul("SeChangeNotifyPrivilege");
        /// Every account has it. Most processes start with it off, those of the system with it on.
        const WORKING_SET: [u16; 30] = ascii_utf16_nul("SeIncreaseWorkingSetPrivilege");
        /// For the tests that switch `WORKING_SET`, which run in one process.
        static WORKING_SET_TESTS: Mutex<()> = Mutex::new(());

        #[link(name = "advapi32")]
        unsafe extern "system" {
            fn GetTokenInformation(
                token: *mut c_void,
                class: i32,
                info: *mut c_void,
                info_length: u32,
                return_length: *mut u32,
            ) -> i32;
        }

        /// Whether the token of this process has the privilege on, or `None` if it does not hold it.
        /// Only reads the token, so it does not depend on the code under test.
        fn token_state(name_utf16_nul: &[u16]) -> Option<bool> {
            const TOKEN_PRIVILEGES_CLASS: i32 = 3;
            let mut luid = Luid {
                low_part: 0,
                high_part: 0,
            };
            let mut token = std::ptr::null_mut();
            // A count, then three words for each privilege: the LUID and its attributes.
            let mut info = [0u32; 256];
            let mut length = 0;
            // SAFETY: the name ends with NUL, and every pointer is to a local of the size given.
            unsafe {
                assert_ne!(
                    LookupPrivilegeValueW(std::ptr::null(), name_utf16_nul.as_ptr(), &raw mut luid),
                    0
                );
                assert_ne!(
                    OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw mut token),
                    0
                );
                let token = OwnedHandle::from_raw_handle(token);
                let (list, size) = (info.as_mut_ptr().cast(), size_of_val(&info) as u32);
                assert_ne!(
                    GetTokenInformation(
                        token.as_raw_handle(),
                        TOKEN_PRIVILEGES_CLASS,
                        list,
                        size,
                        &raw mut length
                    ),
                    0
                );
            }
            let (entries, _) = info[1..].as_chunks::<3>();
            entries[..info[0] as usize]
                .iter()
                .find(|entry| (entry[0], entry[1] as i32) == (luid.low_part, luid.high_part))
                .map(|entry| entry[2] & SE_PRIVILEGE_ENABLED != 0)
        }

        fn enable(name_utf16_nul: &[u16]) -> std::result::Result<EnabledPrivilege, PrivilegeError> {
            EnabledPrivilege::new(privilege_luid(name_utf16_nul)?)
        }

        fn serial() -> MutexGuard<'static, ()> {
            WORKING_SET_TESTS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        }

        #[test]
        fn dropping_a_privilege_restores_the_state_from_before() {
            let _serial = serial();
            let before = token_state(&WORKING_SET);
            let enabled = enable(&WORKING_SET).unwrap();
            assert_eq!(token_state(&WORKING_SET), Some(true));
            drop(enabled);
            assert_eq!(token_state(&WORKING_SET), before);

            // The host process had this one on, so it keeps it.
            assert_eq!(token_state(&CHANGE_NOTIFY), Some(true));
            drop(enable(&CHANGE_NOTIFY).unwrap());
            assert_eq!(token_state(&CHANGE_NOTIFY), Some(true));
        }

        #[test]
        fn a_missing_privilege_is_refused_and_not_asked_for_again() {
            const SYNC_AGENT: [u16; 21] = ascii_utf16_nul("SeSyncAgentPrivilege");
            const UNKNOWN: [u16; 18] = ascii_utf16_nul("SeNoSuchPrivilege");
            assert_eq!(
                token_state(&SYNC_AGENT),
                None,
                "Windows gives it to no account"
            );
            assert_eq!(enable(&SYNC_AGENT).err(), Some(PrivilegeError::NotAssigned));
            assert_eq!(
                enable(&UNKNOWN).err(),
                Some(PrivilegeError::Os(ERROR_NO_SUCH_PRIVILEGE))
            );
            let shared = SharedPrivilege::new(&SYNC_AGENT);
            for _ in 0..2 {
                assert!(shared.acquire().is_none());
                let state = shared.state();
                assert!(state.denied && state.enabled.is_none() && state.users == 0);
            }
        }

        #[test]
        fn the_last_of_several_uses_restores_the_privilege() {
            let _serial = serial();
            let before = token_state(&WORKING_SET);
            let shared = SharedPrivilege::new(&WORKING_SET);
            for _ in 0..2 {
                let (first, second) = (shared.acquire().unwrap(), shared.acquire().unwrap());
                drop(first);
                assert_eq!(token_state(&WORKING_SET), Some(true), "one use is left");
                drop(second);
                assert_eq!(token_state(&WORKING_SET), before);
            }
        }

        /// A thread that ends its use must not switch the privilege off under another one.
        #[test]
        fn threads_that_overlap_never_lose_the_privilege() {
            let _serial = serial();
            let before = token_state(&WORKING_SET);
            let shared = SharedPrivilege::new(&WORKING_SET);
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        for _ in 0..250 {
                            let _use = shared.acquire().unwrap();
                            assert_eq!(token_state(&WORKING_SET), Some(true));
                        }
                    });
                }
            });
            assert_eq!(token_state(&WORKING_SET), before);
        }

        /// The state of `SeLockMemoryPrivilege` while nothing uses it. Other tests allocate large
        /// buffers at the same time, so this waits for a moment without any.
        fn lock_memory_at_rest() -> Option<bool> {
            let start = Instant::now();
            loop {
                let state = LOCK_MEMORY.state();
                if state.users == 0 {
                    return token_state(&SE_LOCK_MEMORY_NAME);
                }
                drop(state);
                assert!(
                    start.elapsed() < Duration::from_secs(30),
                    "a use of the privilege never ends"
                );
                std::thread::yield_now();
            }
        }

        /// Where the account may lock memory, no attempt lacks the privilege, and none leaves it on.
        #[test]
        fn large_page_attempts_hold_the_privilege_only_while_they_run() {
            let before = lock_memory_at_rest();
            std::thread::scope(|scope| {
                for _ in 0..4 {
                    scope.spawn(|| {
                        for _ in 0..8 {
                            let privilege = LOCK_MEMORY.acquire();
                            assert_eq!(privilege.is_some(), before.is_some());
                            if privilege.is_some() {
                                let attempt =
                                    alloc_large(LARGE_ALIGNMENT).map(|base| Allocation { base });
                                assert_ne!(attempt.err(), Some(ERROR_PRIVILEGE_NOT_HELD));
                            }
                        }
                    });
                }
            });
            assert_eq!(lock_memory_at_rest(), before);
        }
    }
}

/// A logical value that can be stored as a zero-initializable delta from a bias.
/// Encoding a value equal to its bias must produce an all-zero delta.
pub trait DeltaValue: Copy {
    /// What a table stores: the difference between a value and the bias.
    type Delta: Zeroable + PartialEq;

    /// What to store for this value.
    fn encode_delta(self, bias: Self) -> Self::Delta;
    /// The value that a stored difference stands for.
    fn decode_delta(bias: Self, delta: Self::Delta) -> Self;
    /// This value plus `delta`, within the limits of the type.
    #[cfg(test)]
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

    #[cfg(test)]
    #[inline]
    fn saturating_add_delta(self, delta: i32) -> Self {
        i32::from(self)
            .saturating_add(delta)
            .clamp(0, i32::from(u16::MAX)) as u16
    }
}

#[cfg(test)]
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
    ///
    /// # Panics
    ///
    /// Panics if the table cannot be allocated, see [`AlignedBuf::zeroed`].
    pub fn new(len: usize, bias: u16) -> Self {
        Self {
            deltas: AlignedBuf::zeroed(len),
            bias,
        }
    }
}

#[cfg(test)]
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
    /// Number of values.
    #[inline]
    pub fn len(&self) -> usize {
        self.deltas.len()
    }

    /// True when the table holds no value.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }

    /// The value at `idx`, which must be below [`Self::len`].
    #[inline]
    pub fn get(&self, idx: usize) -> T {
        T::decode_delta(self.bias, self.deltas.as_slice()[idx])
    }

    /// Stores `value` at `idx`, which must be below [`Self::len`].
    #[inline]
    pub fn set(&mut self, idx: usize, value: T) {
        self.deltas.as_mut_slice()[idx] = value.encode_delta(self.bias);
    }

    /// Adds a signed adjustment in the logical domain, saturating at its limits.
    #[cfg(test)]
    #[inline]
    pub fn add_delta(&mut self, idx: usize, delta: i32) {
        let value = self.get(idx).saturating_add_delta(delta);
        self.set(idx, value);
    }

    /// Restores the bias at every index, writing only to entries that have changed.
    #[cfg(test)]
    pub fn clear_to_bias(&mut self) {
        let zero = self.bias.encode_delta(self.bias);
        for delta in self.deltas.as_mut_slice() {
            if *delta != zero {
                *delta = zero;
            }
        }
    }

    /// The value every entry starts with.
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
}
