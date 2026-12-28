//! CRC-32 (gzip) and Adler-32 (zlib)

#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod adler_arm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod adler_x86;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod crc_arm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod crc_x86;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
mod keys;
mod plain;
#[cfg(test)]
mod tests;

/// Continues a CRC-32. The first `crc` is 0.
#[allow(unreachable_code)] // The plain code is for all other CPUs.
pub fn crc32(crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    {
        use crate::cpu::{Crc, Features, Pmull};
        let f = Features::so_far();
        // Apple's cores all have them, so there is nothing to find out there.
        if let Some(cpu) = Crc::of(f)
            && (!Crc::ALWAYS || cfg!(target_vendor = "apple") && Pmull::ALWAYS || f.known())
        {
            return crc_arm::crc_any(cpu, crc, data, f);
        }
        core::hint::cold_path();
        if !f.known() {
            return first(crc, data, crc32);
        }
        // Without them, nobody finds out what the CPU can do.
        #[cfg(any(feature = "std", feature = "libc"))]
        return !plain::crc_small(!crc, data);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use crate::cpu::{Avx512, Features, Pclmul, Vpclmul};
        let f = Features::so_far();
        if let Some(cpu) = Avx512::of(f) {
            return crc_x86::crc_avx512(cpu, crc, data);
        }
        if !f.known() {
            return first(crc, data, crc32);
        }
        if data.len() < 4 {
            return few(crc, data);
        }
        if data.len() <= 32 {
            if let Some(cpu) = Pclmul::of(f) {
                return crc_x86::crc_sse(cpu, crc, data);
            }
        } else if let Some(cpu) = Vpclmul::of(f) {
            return crc_x86::crc_avx2(cpu, crc, data);
        } else if let Some(cpu) = Pclmul::of(f) {
            return crc_x86::crc_sse(cpu, crc, data);
        }
    }
    plain::crc(crc, data)
}

/// Continues a CRC with one byte after the other, which is the fastest way for up to three, above all if the next call waits
/// for this one. As a function, it is out of the way for all others.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline(never)]
fn few(crc: u32, data: &[u8]) -> u32 {
    !plain::bytes(!crc, data)
}

/// Finds out what the CPU can do, and then calls `f`. The functions that need to know end with this call, as with those of
/// the best code. So they never have to save registers, which takes about as long as a short input.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
#[cold]
#[inline(never)]
fn first(sum: u32, data: &[u8], f: fn(u32, &[u8]) -> u32) -> u32 {
    crate::cpu::detect_now();
    f(sum, data)
}

/// Continues an Adler-32. The first `adler` is 1.
#[allow(unreachable_code)] // The plain code is for all other CPUs.
pub fn adler32(adler: u32, data: &[u8]) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use crate::cpu::{Avx2, Avx512, Features, Pclmul, Vnni};
        let f = Features::so_far();
        if let Some(cpu) = Avx512::of(f) {
            return adler_x86::adler_avx512(cpu, adler, data);
        }
        if !f.known() {
            return first(adler, data, adler32);
        }
        if data.len() >= 16 {
            if let Some(cpu) = Vnni::of(f) {
                return adler_x86::adler_vnni(cpu, adler, data);
            }
            if let Some(cpu) = Avx2::of(f) {
                return adler_x86::adler_avx2(cpu, adler, data);
            }
            if let Some(cpu) = Pclmul::of(f) {
                return adler_x86::adler_sse(cpu, adler, data);
            }
            // CPUs from before 2010
            core::hint::cold_path();
            return data.chunks(15).fold(adler, plain::adler_short);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    {
        use crate::cpu::{Dotprod, Features, Neon};
        if data.len() < 16 {
            return adler_arm::adler_short(Neon::get(), adler, data);
        }
        let f = Features::so_far();
        if let Some(cpu) = Dotprod::of(f) {
            return adler_arm::adler_dotprod(cpu, adler, data);
        }
        if !f.known() {
            return first(adler, data, adler32);
        }
        return adler_arm::adler_neon(Neon::get(), adler, data);
    }
    if data.len() < 16 {
        return plain::adler_short(adler, data);
    }
    plain::adler(adler, data)
}
