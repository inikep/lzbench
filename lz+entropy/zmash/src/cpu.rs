//! CPU features: those that the compiler may use anyway, and the others found at run time.
//!
//! If the crate is built for one kind of CPU (`-C target-cpu=...`), [`has`] is a constant for the features
//! that all of those have, so that the code for lesser CPUs isn't even part of the program.
//!
//! A function for newer CPUs has a type as its first parameter that only exists on them, so it is safe to call:
//!
//! ```ignore
//! simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt"; pub(crate) fn sum(a: &[u8; 32]) -> u32 { ... } }
//! let s = if let Some(cpu) = Avx2::get() { sum(cpu, a) } else { ... };
//! ```
//!
//! There are targets for these CPUs that forbid SIMD registers, such as those for the kernels of operating systems, and some for
//! big-endian ARM CPUs, whose vectors have their lanes in another order. They count as other CPUs here: they get the plain code.
//! So code for SIMD instructions needs these conditions: `all(target_arch = "x86_64", target_feature = "sse2")` and
//! `all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")`.
//!
//! WebAssembly has SIMD instructions that are nearly those of NEON, and no way to ask for them: a module that has some doesn't load
//! without them. So they are only used with `all(target_arch = "wasm32", target_feature = "simd128")`, and `Neon` stands for them, too.
#![allow(dead_code)]
/// Detection has run.
const READY: u32 = 1;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod features {
    /// BMI1, BMI2, LZCNT, POPCNT
    pub const BMI2: u32 = 1 << 1;
    /// AVX2, and `BMI2`
    pub const AVX2: u32 = 1 << 2;
    /// PCLMULQDQ, SSE4.1
    pub const PCLMUL: u32 = 1 << 3;
    /// 256-bit VPCLMULQDQ, `PCLMUL` and `AVX2`
    pub const VPCLMUL: u32 = 1 << 4;
    /// AVX-512 F, BW, CD, DQ, VL, VBMI, VBMI2, VNNI, VPOPCNTDQ, GFNI, and `VPCLMUL`: Ice Lake, Zen 4 and later
    pub const AVX512: u32 = 1 << 5;
    /// AVX-VNNI (VEX-coded VPDPBUSD) and `AVX2`: Alder Lake, Zen 5 and later
    pub const VNNI: u32 = 1 << 6;
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod features {
    pub const CRC32: u32 = 1 << 1;
    pub const PMULL: u32 = 1 << 2;
    /// EOR3
    pub const SHA3: u32 = 1 << 3;
    pub const DOTPROD: u32 = 1 << 4;
}
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
pub(crate) use features::*;

/// All of them
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const ALL: u32 = BMI2 | AVX2 | PCLMUL | VPCLMUL | AVX512 | VNNI;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
const ALL: u32 = CRC32 | PMULL | SHA3 | DOTPROD;

/// The features that the code may be compiled with anyway
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
const ALWAYS: u32 = {
    let bmi2 = cfg!(all(
        target_feature = "bmi1",
        target_feature = "bmi2",
        target_feature = "lzcnt",
        target_feature = "popcnt"
    ));
    let avx2 = bmi2 && cfg!(target_feature = "avx2");
    let pclmul = cfg!(all(target_feature = "pclmulqdq", target_feature = "sse4.1"));
    let vpclmul = avx2 && pclmul && cfg!(target_feature = "vpclmulqdq");
    let avx512 = vpclmul
        && cfg!(all(
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512cd",
            target_feature = "avx512dq",
            target_feature = "avx512vl",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2",
            target_feature = "avx512vnni",
            target_feature = "avx512vpopcntdq",
            target_feature = "gfni"
        ));
    let vnni = avx2 && cfg!(target_feature = "avxvnni");
    BMI2 * bmi2 as u32
        | AVX2 * avx2 as u32
        | PCLMUL * pclmul as u32
        | VPCLMUL * vpclmul as u32
        | AVX512 * avx512 as u32
        | VNNI * vnni as u32
};
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
const ALWAYS: u32 = CRC32 * cfg!(target_feature = "crc") as u32
    | PMULL * cfg!(target_feature = "aes") as u32
    | SHA3 * cfg!(target_feature = "sha3") as u32
    | DOTPROD * cfg!(target_feature = "dotprod") as u32;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
)))]
const ALWAYS: u32 = 0;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", not(any(miri, target_env = "sgx"))))]
fn detect() -> u32 {
    use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};
    #[target_feature(enable = "xsave")]
    fn xcr0() -> u64 {
        // SAFETY: only called if the operating system has turned XGETBV on
        unsafe { _xgetbv(0) }
    }

    // In a virtual machine, each question can take 5 microseconds, so none is asked twice.
    let l1 = __cpuid(1);
    let (more7, b7, c7) = match __cpuid(0).eax {
        0..7 => (0, 0, 0),
        _ => {
            let l7 = __cpuid_count(7, 0);
            (l7.eax, l7.ebx, l7.ecx)
        }
    };
    let a71 = if more7 > 0 { __cpuid_count(7, 1).eax } else { 0 };
    // All 64-bit CPUs have this one: it also says that they are.
    let c8 = __cpuid(0x8000_0001).ecx;
    // OSXSAVE and AVX; and the operating system has to save the registers.
    // SAFETY: OSXSAVE says that XGETBV can be used
    let saved = if !l1.ecx & (1 << 27 | 1 << 28) == 0 { unsafe { xcr0() as u32 } } else { 0 };

    let mut found = ALL;
    let mut needs = |features: u32, register: u32, bits: &[u32]| {
        if bits.iter().any(|bit| register >> bit & 1 == 0) {
            found &= !features;
        }
    };
    // LZCNT, and then BMI1 and BMI2. Some CPUs without AVX say that they have BMI, but don't (Intel's erratum SKL052).
    needs(ALL & !PCLMUL, c8, &[5]);
    needs(ALL & !PCLMUL, b7, &[3, 8]);
    needs(ALL & !PCLMUL, l1.ecx, &[23, 28]);
    needs(ALL & !PCLMUL & !BMI2, b7, &[5]);
    needs(ALL & !PCLMUL & !BMI2, saved, &[1, 2]);
    needs(PCLMUL | VPCLMUL | AVX512, l1.ecx, &[1, 19]);
    needs(VPCLMUL | AVX512, c7, &[10]);
    // F, DQ, CD, BW, VL; VBMI, VBMI2, GFNI, VNNI, VPOPCNTDQ; and FMA and F16C, which AVX-512 implies for the compiler
    needs(AVX512, b7, &[16, 17, 28, 30, 31]);
    needs(AVX512, c7, &[1, 6, 8, 11, 14]);
    needs(AVX512, l1.ecx, &[12, 29]);
    // On Apple's systems, a thread's mask registers can be wrong after a signal has been handled (up to macOS 12.1). Only a few of their
    // computers have AVX-512, so all of them do without.
    needs(AVX512, if cfg!(target_vendor = "apple") { 0 } else { saved }, &[5, 6, 7]);
    needs(VNNI, a71, &[4]);
    found
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon", feature = "std", not(miri)))]
fn detect() -> u32 {
    use std::arch::is_aarch64_feature_detected as is;
    CRC32 * is!("crc") as u32
        | PMULL * is!("pmull") as u32
        | SHA3 * is!("sha3") as u32
        | DOTPROD * is!("dotprod") as u32
}
/// The same without Rust's standard library: C functions of the operating system know it.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    feature = "libc",
    not(any(feature = "std", miri))
))]
fn detect() -> u32 {
    if ALWAYS == ALL {
        return ALL;
    }
    #[cfg(any(target_os = "linux", target_os = "android", target_os = "freebsd", target_os = "openbsd"))]
    {
        use core::ffi::c_ulong;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        fn hwcap() -> c_ulong {
            // SAFETY: that's its type in C.
            unsafe extern "C" {
                safe fn getauxval(kind: c_ulong) -> c_ulong;
            }
            #[cfg(target_os = "android")]
            if is_exynos9810() {
                return 0;
            }
            getauxval(16)
        }
        /// Only some cores of this one have the features that Android 8 finds.
        #[cfg(target_os = "android")]
        fn is_exynos9810() -> bool {
            use core::ffi::{c_char, c_int};
            // SAFETY: that's its type in C.
            unsafe extern "C" {
                fn __system_property_get(name: *const c_char, value: *mut c_char) -> c_int;
            }
            let mut value = [0u8; 92]; // PROP_VALUE_MAX
            // SAFETY: it writes at most as many bytes as that.
            unsafe { __system_property_get(c"ro.arch".as_ptr(), value.as_mut_ptr().cast()) };
            value.starts_with(b"exynos9810")
        }
        #[cfg(any(target_os = "freebsd", target_os = "openbsd"))]
        fn hwcap() -> c_ulong {
            use core::ffi::{c_int, c_void};
            // SAFETY: that's its type in C.
            unsafe extern "C" {
                fn elf_aux_info(kind: c_int, to: *mut c_void, size: c_int) -> c_int;
            }
            let mut v: c_ulong = 0;
            // SAFETY: it writes a number of this size, or nothing.
            unsafe { elf_aux_info(25, (&raw mut v).cast(), size_of::<c_ulong>() as c_int) };
            v
        }
        let hwcap = hwcap();
        let bit = |n: u32| (hwcap >> n) as u32 & 1;
        // (Without `hidden`, the compiler does this with vectors, and their constants take more room than all of it.)
        hidden(CRC32 * bit(7) | PMULL * bit(4)) | SHA3 * bit(17) | DOTPROD * bit(20)
    }
    #[cfg(windows)]
    {
        // SAFETY: that's its type in C.
        #[link(name = "kernel32")]
        unsafe extern "system" {
            safe fn IsProcessorFeaturePresent(feature: u32) -> i32;
        }
        let is = |n| (IsProcessorFeaturePresent(n) != 0) as u32;
        CRC32 * is(31) | PMULL * is(30) | SHA3 * is(64) | DOTPROD * is(43)
    }
    #[cfg(target_vendor = "apple")]
    {
        use core::ffi::{CStr, c_char, c_int, c_void};
        // SAFETY: that's its type in C.
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                to: *mut c_void,
                size: *mut usize,
                new: *const c_void,
                new_size: usize,
            ) -> c_int;
        }
        let is = |name: &CStr| {
            let (mut v, mut size) = (0 as c_int, size_of::<c_int>());
            // SAFETY: it writes at most as many bytes as it is told, to `v`, and their number to `size`.
            let r = unsafe { sysctlbyname(name.as_ptr(), (&raw mut v).cast(), &raw mut size, core::ptr::null(), 0) };
            (r == 0 && v != 0) as u32
        };
        CRC32 * is(c"hw.optional.armv8_crc32")
            | PMULL * is(c"hw.optional.arm.FEAT_PMULL")
            | SHA3 * is(c"hw.optional.arm.FEAT_SHA3")
            | DOTPROD * is(c"hw.optional.arm.FEAT_DotProd")
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "openbsd",
        windows,
        target_vendor = "apple"
    )))]
    0
}
/// Miri and SGX can't run CPUID. The features that the crate is built with (`-C target-feature`) are known there, too.
#[cfg(any(
    miri,
    all(target_arch = "x86_64", target_feature = "sse2", target_env = "sgx"),
    all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon",
        not(any(feature = "std", feature = "libc"))
    )
))]
fn detect() -> u32 {
    0
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
mod found {
    use super::{ALWAYS, READY, detect};
    use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

    static FEATURES: AtomicU32 = AtomicU32::new(0);
    // Unit tests run in several threads, and each one has a limit of its own.
    #[cfg(test)]
    std::thread_local!(static LIMIT: core::cell::Cell<u32> = const { core::cell::Cell::new(!0) });

    /// Finds out what the CPU can do, and remembers it.
    #[cold]
    #[inline(never)]
    pub(crate) fn detect_now() -> u32 {
        let found = detect();
        // In unit tests, CPU_FEATURES=30 takes all others away, as on a CPU without them.
        #[cfg(test)]
        let found = found & std::env::var("CPU_FEATURES").map_or(!0, |v| v.parse::<u32>().unwrap());
        FEATURES.store(found | ALWAYS | READY, Relaxed);
        known_features()
    }

    /// All features as a bit mask
    #[inline(never)]
    pub fn cpu_features() -> u32 {
        let f = known_features();
        if f != 0 { f } else { detect_now() }
    }

    /// The same, but 0 if nobody has asked for the features before
    #[inline(always)]
    pub(crate) fn known_features() -> u32 {
        if ALWAYS == super::ALL {
            return ALWAYS | READY;
        }
        let f = FEATURES.load(Relaxed);
        #[cfg(test)]
        let f = if f != 0 { f & LIMIT.get() | ALWAYS | READY } else { 0 };
        f
    }

    /// Pretends that the CPU only has those of its features that are also in `mask` (0 = plain code, !0 = everything).
    /// Features that the crate was compiled for can't be taken away.
    pub fn limit_cpu_features(mask: u32) {
        #[cfg(test)]
        LIMIT.set(mask);
        #[cfg(not(test))]
        {
            // Tests do this for every call, and `detect` can take long.
            static ALL: AtomicU32 = AtomicU32::new(0);
            if ALL.load(Relaxed) == 0 {
                ALL.store(detect() | READY, Relaxed);
            }
            FEATURES.store(ALL.load(Relaxed) & mask | ALWAYS | READY, Relaxed);
        }
    }
}
/// There's nothing to find out about other CPUs, and some of them don't even have atomic numbers.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
)))]
mod found {
    /// None of the features that this library knows
    pub fn cpu_features() -> u32 {
        super::READY
    }
    /// Does nothing here.
    pub fn limit_cpu_features(_mask: u32) {}
}
pub use found::*;

/// Whether the CPU has all of these features
#[inline(always)]
pub(crate) fn has(f: u32) -> bool {
    ALWAYS & f == f || cpu_features() & f == f
}

/// The features at one moment, so that a choice among several versions needs one look at them
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
#[derive(Clone, Copy)]
pub(crate) struct Features(u32);

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
impl Features {
    /// None of them if nobody has asked before
    #[inline(always)]
    pub(crate) fn so_far() -> Features {
        Features(known_features())
    }
    /// Whether somebody has asked before
    #[inline(always)]
    pub(crate) fn known(self) -> bool {
        self.0 != 0
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
macro_rules! cpu_types {
    ($($(#[$doc:meta])* $name:ident = $flag:expr, $features:literal;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Copy)]
        pub(crate) struct $name(());
        #[allow(dead_code)]
        impl $name {
            pub(crate) const FEATURES: &str = $features;
            /// Whether all CPUs have the features that this is compiled for. Then nobody needs the code for others.
            pub(crate) const ALWAYS: bool = ALWAYS & $flag == $flag;
            #[inline(always)]
            pub(crate) fn get() -> Option<$name> {
                has($flag).then_some($name(()))
            }
            /// The proof, if `f` has the features
            #[inline(always)]
            pub(crate) fn of(f: Features) -> Option<$name> {
                (ALWAYS & $flag == $flag || f.0 & $flag == $flag).then_some($name(()))
            }
        }
    )*};
}
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
cpu_types! {
    /// Proof that the CPU has the features of [`AVX2`]
    Avx2 = AVX2, "avx2,bmi1,bmi2,lzcnt,popcnt";
    /// Proof that the CPU has the features of [`PCLMUL`]
    Pclmul = PCLMUL, "pclmulqdq,sse4.1";
    /// Proof that the CPU has SSE4.1
    Sse41 = PCLMUL, "sse4.1";
    /// Proof that the CPU has the features of [`VPCLMUL`]
    Vpclmul = VPCLMUL, "avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi1,bmi2,lzcnt,popcnt";
    /// Proof that the CPU has the features of [`AVX512`]
    Avx512 = AVX512, "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,avx512vbmi,avx512vbmi2,avx512vnni,avx512vpopcntdq,gfni,avx2,vpclmulqdq,pclmulqdq,sse4.1,bmi1,bmi2,lzcnt,popcnt";
    /// Proof that the CPU has the features of [`VNNI`]
    Vnni = VNNI, "avx2,avxvnni,bmi1,bmi2,lzcnt,popcnt";
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
cpu_types! {
    /// Proof that the CPU has the CRC32 instructions
    Crc = CRC32, "neon,crc";
    /// Proof that the CPU has PMULL and the CRC32 instructions
    Pmull = PMULL | CRC32, "neon,aes,crc";
    /// Proof that the CPU also has the SHA-3 instructions. These are cores from about 2020 on, which have more vector units.
    Sha3 = SHA3 | PMULL | CRC32, "neon,aes,crc";
    /// Proof that the CPU has the dot product instructions
    Dotprod = DOTPROD, "neon,dotprod";
}

/// Proof that the CPU has SSE2: all have it that this is built for
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[derive(Clone, Copy)]
pub(crate) struct Sse2(());
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
impl Sse2 {
    pub(crate) const FEATURES: &str = "sse2";
    #[inline(always)]
    pub(crate) fn get() -> Sse2 {
        Sse2(())
    }
}

/// Proof that the CPU has NEON, or in WebAssembly SIMD: all have it that this is built for
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[derive(Clone, Copy)]
pub(crate) struct Neon(());
#[cfg(any(
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
impl Neon {
    pub(crate) const FEATURES: &str = "neon";
    #[inline(always)]
    pub(crate) fn get() -> Neon {
        Neon(())
    }
}

/// Whether each feature in the list `some` is also in the list `all`. They are separated by commas.
pub(crate) const fn covers(all: &str, some: &str) -> bool {
    const fn ends(list: &[u8], at: usize) -> bool {
        at == list.len() || list[at] == b','
    }
    let (all, some) = (all.as_bytes(), some.as_bytes());
    let (mut from, mut at) = (0, 0);
    while from < some.len() {
        if at >= all.len() {
            return false;
        }
        let mut len = 0;
        while !ends(some, from + len) && at + len < all.len() && some[from + len] == all[at + len] {
            len += 1;
        }
        if ends(some, from + len) && ends(all, at + len) {
            (from, at) = (from + len + 1, 0);
        } else {
            // On to the next one in `all`
            while !ends(all, at) {
                at += 1;
            }
            at += 1;
        }
    }
    true
}
const _: () = assert!(covers("a,bc,d", "bc,a,d") && covers("a", "a") && !covers("a,bc", "a,b") && !covers("b", "bc"));

/// What [`hidden`] can hide
pub(crate) trait Hide: Copy {
    fn hide(self) -> Self;
}
macro_rules! hide {
    ($($t:ty: $register:ty, $back:expr;)*) => { $(
        impl Hide for $t {
            #[inline(always)]
            fn hide(self) -> $t {
                #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
                {
                    let mut x = self as $register;
                    // SAFETY: there are no instructions in it.
                    unsafe { core::arch::asm!("/* {0:x} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags)) };
                    ($back)(x)
                }
                #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
                core::hint::black_box(self)
            }
        }
    )* };
}
hide! {
    usize: usize, |x| x;
    u64: u64, |x| x;
    u32: u32, |x| x;
    bool: u32, |x| x != 0;
}

/// This also works for vectors. If the compiler knows how one comes from another one, it often makes a constant for it.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
impl Hide for core::arch::aarch64::uint8x16_t {
    #[inline(always)]
    fn hide(self) -> Self {
        #[cfg(not(miri))]
        {
            let mut x = self;
            // SAFETY: there are no instructions in it.
            unsafe { core::arch::asm!("/* {0:q} */", inout(vreg) x, options(pure, nomem, nostack, preserves_flags)) };
            x
        }
        #[cfg(miri)]
        self
    }
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
impl Hide for core::arch::wasm32::v128 {
    #[inline(always)]
    fn hide(self) -> Self {
        self
    }
}

/// The same number, but the compiler doesn't know which one it is, so it can't write down all rounds of a loop with so many.
/// Unlike with `black_box`, it stays in its register.
#[inline(always)]
pub(crate) fn hidden<T: Hide>(x: T) -> T {
    x.hide()
}

/// Defines a function for the CPUs that a type from this module stands for. The features have to be written out, because
/// Rust wants a literal there, and all of them must be among those of the type. An attribute behind them is for the function that has
/// them. What calls it, with a value of the type, is always a part of the caller.
#[cfg(not(target_arch = "wasm32"))]
#[allow(unused_macros)]
macro_rules! simd_fn {
    ($cpu:ident = $features:literal $(, $inner:meta)?; $(#[$m:meta])* $v:vis fn $name:ident $(<$(const $c:ident: $ct:ty),*>)? ($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$m])*
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        $v fn $name $(<$(const $c: $ct),*>)? (_: crate::cpu::$cpu, $($a: $t),*) $(-> $r)? {
            const { assert!(crate::cpu::covers(crate::cpu::$cpu::FEATURES, $features)) };
            $(#[$inner])?
            #[target_feature(enable = $features)]
            #[allow(clippy::too_many_arguments)]
            fn inner $(<$(const $c: $ct),*>)? ($($a: $t),*) $(-> $r)? $body
            // SAFETY: a value of the first parameter's type only exists if the CPU has these features.
            #[allow(unsafe_code)]
            unsafe { inner $(::<$($c),*>)? ($($a),*) }
        }
    };
}

/// In WebAssembly, all functions have the same features.
#[cfg(target_arch = "wasm32")]
#[allow(unused_macros)]
macro_rules! simd_fn {
    ($cpu:ident = $features:literal; $(#[$m:meta])* $v:vis fn $name:ident ($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$m])*
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        $v fn $name(_: crate::cpu::$cpu, $($a: $t),*) $(-> $r)? $body
    };
}

#[cfg(all(test, target_arch = "x86_64", target_feature = "sse2", not(any(miri, target_env = "sgx"))))]
mod tests {
    use super::*;
    use std::is_x86_feature_detected as is;

    #[test]
    fn finds_the_same_as_std() {
        let bmi2 = is!("bmi1") && is!("bmi2") && is!("lzcnt") && is!("popcnt");
        let avx2 = bmi2 && is!("avx2");
        let pclmul = is!("pclmulqdq") && is!("sse4.1");
        let vpclmul = avx2 && pclmul && is!("vpclmulqdq");
        let avx512 = vpclmul
            && !cfg!(target_vendor = "apple")
            && is!("avx512f")
            && is!("avx512bw")
            && is!("avx512cd")
            && is!("avx512dq")
            && is!("avx512vl")
            && is!("avx512vbmi")
            && is!("avx512vbmi2")
            && is!("avx512vnni")
            && is!("avx512vpopcntdq")
            && is!("gfni");
        let want = BMI2 * bmi2 as u32
            | AVX2 * avx2 as u32
            | PCLMUL * pclmul as u32
            | VPCLMUL * vpclmul as u32
            | AVX512 * avx512 as u32
            | VNNI * (avx2 && is!("avxvnni")) as u32;
        assert_eq!(detect(), want);
    }
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon",
    any(feature = "std", feature = "libc"),
    not(miri)
))]
mod tests {
    use super::*;
    use std::arch::is_aarch64_feature_detected as is;

    #[test]
    fn finds_the_same_as_std() {
        let want = CRC32 * is!("crc") as u32
            | PMULL * is!("pmull") as u32
            | SHA3 * is!("sha3") as u32
            | DOTPROD * is!("dotprod") as u32;
        assert_eq!(detect() | ALWAYS, want | ALWAYS);
    }
}
