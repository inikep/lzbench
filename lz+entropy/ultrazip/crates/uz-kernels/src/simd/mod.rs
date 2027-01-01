//! Shared SIMD kernels, bit-exact between their AVX2 and scalar forms on finite inputs.
//! NaN, infinities and, for the quantizers, scaled values outside the `i32` range are outside
//! that contract: `cvtps2dq` and a Rust cast saturate them differently.
//!
//! - [`math`]: deterministic `exp`, `sigmoid`, `tanh`, `rsqrt` (8 lanes and scalar).
//! - [`reduce`]: horizontal sums.
//! - [`dense`]: `f32` dot products and `axpy` families.
//! - [`packed`]: block-packed matrix-vector products, their weight layouts and quantizers.
//! - [`int`]: `i16`/`i8` dot products.
//!
//! `dense`, `packed` and `int` expose safe slice functions and, in a `raw` submodule, the
//! same kernels on pointers for hot loops. They select AVX2+FMA at compile time
//! (`-C target-cpu=x86-64-v3`): [`cpu_runs_this_build`] tells whether the CPU has them.

pub mod dense;
pub mod int;
pub mod math;
pub mod packed;
pub mod reduce;

/// CPUID bits a program needs, by register.
#[cfg(target_arch = "x86_64")]
struct CpuNeeds {
    leaf1_ecx: u32,
    leaf7_ebx: u32,
    /// Leaf `0x8000_0001`.
    ext1_ecx: u32,
}

#[cfg(target_arch = "x86_64")]
impl CpuNeeds {
    const AVX: u32 = 1 << 28;

    /// What the compiler may use anywhere in this build. SSE and SSE2 are part of x86_64.
    const BUILD: Self = {
        const fn bit(enabled: bool, n: u32) -> u32 {
            (enabled as u32) << n
        }
        Self {
            leaf1_ecx: bit(cfg!(target_feature = "sse3"), 0)
                | bit(cfg!(target_feature = "ssse3"), 9)
                | bit(cfg!(target_feature = "fma"), 12)
                | bit(cfg!(target_feature = "cmpxchg16b"), 13)
                | bit(cfg!(target_feature = "sse4.1"), 19)
                | bit(cfg!(target_feature = "sse4.2"), 20)
                | bit(cfg!(target_feature = "movbe"), 22)
                | bit(cfg!(target_feature = "popcnt"), 23)
                // OSXSAVE: without it the OS does not save AVX registers, and XGETBV faults.
                | bit(cfg!(target_feature = "avx"), 27)
                | bit(cfg!(target_feature = "avx"), 28)
                | bit(cfg!(target_feature = "f16c"), 29),
            leaf7_ebx: bit(cfg!(target_feature = "bmi1"), 3)
                | bit(cfg!(target_feature = "avx2"), 5)
                | bit(cfg!(target_feature = "bmi2"), 8),
            ext1_ecx: bit(cfg!(target_feature = "lzcnt"), 5),
        }
    };

    /// Whether the registers `cpuid(leaf)` gives and, for AVX, the state `xcr0()` says the OS
    /// saves cover these needs. `xcr0` is only called when OSXSAVE is set.
    fn met(
        &self,
        cpuid: impl Fn(u32) -> std::arch::x86_64::CpuidResult,
        xcr0: impl Fn() -> u64,
    ) -> bool {
        let has = |register: u32, bits: u32| register & bits == bits;
        if !has(cpuid(1).ecx, self.leaf1_ecx) {
            return false;
        }
        // XCR0 bits 1 (SSE) and 2 (AVX): XMM and YMM registers survive a context switch.
        if self.leaf1_ecx & Self::AVX != 0 && xcr0() & 0b110 != 0b110 {
            return false;
        }
        if self.leaf7_ebx != 0 && (cpuid(0).eax < 7 || !has(cpuid(7).ebx, self.leaf7_ebx)) {
            return false;
        }
        self.ext1_ecx == 0
            || (cpuid(0x8000_0000).eax >= 0x8000_0001 && has(cpuid(0x8000_0001).ecx, self.ext1_ecx))
    }
}

/// Whether this CPU and OS can run the instructions the compiler was allowed to use in this
/// build: those of `x86-64-v3` by default (`.cargo/config.toml`), little more than the x86_64
/// baseline in a portable build. A program asks this before anything else, and keeps its real
/// work out of `main` with `#[inline(never)]`.
///
/// CPUID is read directly: `is_x86_feature_detected!` is `true` at compile time for a feature the
/// build enables, so it could never refuse. What only `-C target-cpu=native` adds past
/// `x86-64-v3` is not checked.
#[inline(never)]
pub fn cpu_runs_this_build() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{__cpuid_count, _xgetbv};
        // SAFETY: `met` calls this only when OSXSAVE is set: XGETBV exists and the OS enabled it.
        CpuNeeds::BUILD.met(|leaf| __cpuid_count(leaf, 0), || unsafe { _xgetbv(0) })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

/// Deterministic inputs for the kernel tests.
#[cfg(test)]
pub(crate) mod testutil {
    pub(crate) struct Rng(pub u64);

    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Uniform in `(-scale, scale)`, with all 24 mantissa bits exercised.
        pub(crate) fn f32(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        }

        pub(crate) fn vec_f32(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32(scale)).collect()
        }

        pub(crate) fn vec_i16(&mut self, n: usize) -> Vec<i16> {
            (0..n).map(|_| self.next() as i16).collect()
        }
    }

    pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_build_runs_here() {
        assert!(cpu_runs_this_build());
    }

    /// The needs of `x86-64-v3`, written out: bit by bit from the Intel SDM (CPUID).
    #[cfg(target_arch = "x86_64")]
    const V3: CpuNeeds = CpuNeeds {
        // SSE3, SSSE3, FMA, CMPXCHG16B, SSE4.1, SSE4.2, MOVBE, POPCNT, OSXSAVE, AVX, F16C.
        leaf1_ecx: 0b0011_1000_1101_1000_0011_0010_0000_0001,
        // BMI1, AVX2, BMI2.
        leaf7_ebx: 0b1_0010_1000,
        // LZCNT.
        ext1_ecx: 0b10_0000,
    };

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "bmi2"
    ))]
    #[test]
    fn a_v3_build_asks_for_every_v3_bit() {
        let build = CpuNeeds::BUILD;
        assert_eq!(build.leaf1_ecx, V3.leaf1_ecx);
        assert_eq!(build.leaf7_ebx, V3.leaf7_ebx);
        assert_eq!(build.ext1_ecx, V3.ext1_ecx);
    }

    /// A portable build must run without AVX2 or anything else of `x86-64-v3`. On Windows the
    /// compiler takes SSE3 and CMPXCHG16B for granted: every CPU that runs Windows 10 has them.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "ssse3")))]
    #[test]
    fn a_portable_build_asks_for_sse3_and_cmpxchg16b_at_most() {
        let build = CpuNeeds::BUILD;
        assert_eq!(build.leaf1_ecx & !0b10_0000_0000_0001, 0);
        assert_eq!(build.leaf7_ebx, 0);
        assert_eq!(build.ext1_ecx, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_startup_check_refuses_a_cpu_that_lacks_any_needed_bit() {
        use std::arch::x86_64::CpuidResult;

        // A made-up CPU: leaves 0, 1, 7, 0x8000_0000 and 0x8000_0001, then XCR0.
        #[derive(Clone, Copy)]
        struct Cpu {
            max_leaf: u32,
            leaf1_ecx: u32,
            leaf7_ebx: u32,
            max_ext: u32,
            ext1_ecx: u32,
            xcr0: Option<u64>,
        }
        let runs = |needs: &CpuNeeds, cpu: Cpu| {
            let regs = |eax, ebx, ecx| CpuidResult {
                eax,
                ebx,
                ecx,
                edx: 0,
            };
            needs.met(
                |leaf| match leaf {
                    0 => regs(cpu.max_leaf, 0, 0),
                    1 => regs(0, 0, cpu.leaf1_ecx),
                    7 => regs(0, cpu.leaf7_ebx, 0),
                    0x8000_0000 => regs(cpu.max_ext, 0, 0),
                    0x8000_0001 => regs(0, 0, cpu.ext1_ecx),
                    other => panic!("leaf {other:#x} is not part of the check"),
                },
                || cpu.xcr0.expect("XGETBV faults on this CPU"),
            )
        };
        let v3 = Cpu {
            max_leaf: 7,
            leaf1_ecx: V3.leaf1_ecx,
            leaf7_ebx: V3.leaf7_ebx,
            max_ext: 0x8000_0001,
            ext1_ecx: V3.ext1_ecx,
            xcr0: Some(0b110),
        };
        assert!(runs(&V3, v3));
        assert!(runs(
            &V3,
            Cpu {
                leaf1_ecx: !0,
                leaf7_ebx: !0,
                ext1_ecx: !0,
                xcr0: Some(!0),
                ..v3
            }
        ));

        for n in 0..32 {
            let without = |bits: u32| bits & !(1 << n);
            for (needed, cpu) in [
                (
                    V3.leaf1_ecx,
                    Cpu {
                        leaf1_ecx: without(!0),
                        ..v3
                    },
                ),
                (
                    V3.leaf7_ebx,
                    Cpu {
                        leaf7_ebx: without(!0),
                        ..v3
                    },
                ),
                (
                    V3.ext1_ecx,
                    Cpu {
                        ext1_ecx: without(!0),
                        ..v3
                    },
                ),
            ] {
                assert_eq!(runs(&V3, cpu), needed & (1 << n) == 0, "bit {n}");
            }
        }
        // The OS saves nothing, only XMM, or only YMM registers.
        for xcr0 in [0, 0b010, 0b100, 0b001] {
            assert!(
                !runs(
                    &V3,
                    Cpu {
                        xcr0: Some(xcr0),
                        ..v3
                    }
                ),
                "XCR0 {xcr0:#b}"
            );
        }
        // Without OSXSAVE the check ends before XGETBV, which would fault.
        assert!(!runs(
            &V3,
            Cpu {
                leaf1_ecx: V3.leaf1_ecx & !(1 << 27),
                xcr0: None,
                ..v3
            }
        ));
        // Leaves past the last one hold data of another leaf.
        assert!(!runs(&V3, Cpu { max_leaf: 6, ..v3 }));
        assert!(!runs(
            &V3,
            Cpu {
                max_ext: 0x8000_0000,
                ..v3
            }
        ));

        // A portable build runs on the first x86_64 CPUs and never asks for XCR0.
        let none = CpuNeeds {
            leaf1_ecx: 0,
            leaf7_ebx: 0,
            ext1_ecx: 0,
        };
        let first = Cpu {
            max_leaf: 1,
            leaf1_ecx: 0,
            leaf7_ebx: 0,
            max_ext: 0,
            ext1_ecx: 0,
            xcr0: None,
        };
        assert!(runs(&none, first));
        assert!(!runs(&V3, first));
    }
}
