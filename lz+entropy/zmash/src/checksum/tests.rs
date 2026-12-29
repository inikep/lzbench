//! Tests against the definitions. `tests/` has more of them, against zlib.
//!
//! `SEED` sets the seed, and `WORK=x` means x times as many random cases.
extern crate std;
use super::{adler32, crc32};
use crate::cpu::{cpu_features, limit_cpu_features};
use std::vec::Vec;

/// CRC-32 one byte at a time. The table has the definition's eight steps for each byte.
fn judge_crc(crc: u32, data: &[u8]) -> u32 {
    static TABLE: [u32; 256] = {
        let mut t = [0; 256];
        let mut i = 0;
        while i < 8 * 256 {
            let c = if i % 8 == 0 { i as u32 / 8 } else { t[i / 8] };
            t[i / 8] = c >> 1 ^ (c & 1) * 0xedb8_8320;
            i += 1;
        }
        t
    };
    !data.iter().fold(!crc, |c, &b| c >> 8 ^ TABLE[(c as u8 ^ b) as usize])
}

/// Adler-32 with the modulo after every byte, as defined
fn judge_adler(adler: u32, data: &[u8]) -> u32 {
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    b << 16 | a
}

fn seed() -> u64 {
    std::env::var("SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

fn work(n: usize) -> usize {
    let w: f64 = std::env::var("WORK").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    (n as f64 * w).ceil() as usize
}

/// SplitMix64
struct Rng(u64);
impl Rng {
    fn new(salt: u64) -> Rng {
        Rng(seed() ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
    /// A valid Adler-32
    fn adler(&mut self) -> u32 {
        let v = self.next();
        (v % 65521) as u32 | (((v >> 32) % 65521) as u32) << 16
    }
}

/// Runs `f` with each set of CPU features that can choose other code: all of them, all but one, and then always one
/// less, the best first.
fn each_variant(mut f: impl FnMut(u32)) {
    limit_cpu_features(!0);
    let all = cpu_features() & !1;
    let mut masks: Vec<u32> = (1..32).filter(|b| all >> b & 1 != 0).map(|b| all & !(1 << b)).collect();
    let mut m = all;
    masks.push(m);
    while m != 0 {
        m &= !(1 << (31 - m.leading_zeros()));
        masks.push(m);
    }
    masks.sort_unstable_by(|a, b| b.cmp(a));
    let mut done = Vec::new();
    for m in masks {
        limit_cpu_features(m);
        // Those that the compiler uses anyway can't be taken away. In Miri and on Apple's CPUs, that's all of them.
        let features = cpu_features();
        if !done.contains(&features) {
            done.push(features);
            f(features);
        }
    }
    limit_cpu_features(!0);
}

/// `n` bytes that start at a multiple of 64 bytes, and a few more
fn aligned(rng: &mut Rng, n: usize) -> (Vec<u8>, usize) {
    let v = rng.bytes(n + 64);
    let at = v.as_ptr().align_offset(64);
    (v, at)
}

#[test]
fn known_values() {
    each_variant(|cpu| {
        assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926, "{cpu:#x}");
        assert_eq!(crc32(0, b""), 0, "{cpu:#x}");
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398, "{cpu:#x}");
        assert_eq!(adler32(1, b""), 1, "{cpu:#x}");
    });
}

/// A start that can't be an Adler-32 counts modulo 65521, with each set of CPU features, and even without data.
#[test]
fn impossible_starts() {
    let data = [0xff; 300];
    each_variant(|cpu| {
        for start in [0xffff_ffff, 0xfff1_0000, 0x0000_fff1, 0xfff0_fff0] {
            let possible = (start >> 16) % 65521 << 16 | (start & 0xffff) % 65521;
            assert_eq!(adler32(start, &[]), possible, "{cpu:#x} {start:#x}");
            for n in 0..=data.len() {
                assert_eq!(adler32(start, &data[..n]), judge_adler(possible, &data[..n]), "{cpu:#x} {start:#x} {n}");
            }
        }
    });
}

/// The first call of all has to find out what the CPU can do. This is the first one if the test has a process of its own.
#[test]
fn first_call() {
    assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
}

/// Every length up to 1000 at every alignment, from random states
#[test]
fn short() {
    let (lens, aligns) = if cfg!(miri) { (100, 4) } else { (1000, 64) };
    let mut rng = Rng::new(2);
    let (data, at) = aligned(&mut rng, lens + 64);
    each_variant(|cpu| {
        for n in 0..=lens {
            for align in 0..aligns {
                let d = &data[at + align..][..n];
                let (c, a) = (rng.next() as u32, rng.adler());
                assert_eq!(crc32(c, d), judge_crc(c, d), "crc32 {cpu:#x} {n} {align} {c:#x} seed {}", seed());
                assert_eq!(adler32(a, d), judge_adler(a, d), "adler32 {cpu:#x} {n} {align} {a:#x} seed {}", seed());
            }
        }
    });
}

/// Long inputs, also of bytes that make the sums of Adler-32 as large as they get
#[test]
fn long() {
    let mut rng = Rng::new(3);
    // Around the ends of chunks and blocks, and some more
    let lens: &[usize] = if cfg!(miri) {
        &[1000, 5553]
    } else {
        &[
            4096,
            5503,
            5504,
            5505,
            16383,
            16384,
            16385,
            32767,
            32832,
            45055,
            45056,
            45057,
            49151,
            65537,
            98305,
            262399,
            300_000,
            1 << 20,
            (2 << 20) - 1,
            2 << 20,
            5 << 20,
        ]
    };
    for &n in lens {
        let (random, at) = aligned(&mut rng, n);
        let ones = std::vec![0xff; n + 64];
        for data in [&random[at..][..n], &ones[7..][..n], &random[at + 3..][..n - 3]] {
            let (c, a) = (rng.next() as u32, rng.adler());
            let want = (judge_crc(c, data), judge_adler(a, data), judge_adler(0xfff0_fff0, data));
            each_variant(|cpu| {
                assert_eq!(crc32(c, data), want.0, "crc32 {cpu:#x} {n} seed {}", seed());
                assert_eq!(adler32(a, data), want.1, "adler32 {cpu:#x} {n} seed {}", seed());
                assert_eq!(adler32(0xfff0_fff0, data), want.2, "adler32 {cpu:#x} {n} seed {}", seed());
            });
        }
    }
}

/// Splits at random places give the same as the whole.
#[test]
fn splits() {
    let mut rng = Rng::new(4);
    let n = if cfg!(miri) { 3000 } else { 1 << 19 };
    let data = rng.bytes(n);
    let want = (judge_crc(0, &data), judge_adler(1, &data));
    let rounds = if cfg!(miri) { 2 } else { work(20) };
    each_variant(|cpu| {
        for _ in 0..rounds {
            let (mut c, mut a, mut at) = (0, 1, 0);
            while at < n {
                // Mostly short pieces, some long ones
                let most = [16, 300, 5000, 100_000][rng.below(4)];
                let len = rng.below(most + 1).min(n - at);
                c = crc32(c, &data[at..][..len]);
                a = adler32(a, &data[at..][..len]);
                at += len;
            }
            assert_eq!((c, a), want, "{cpu:#x} seed {}", seed());
        }
    });
}

/// The plain code, which most targets here only use for short inputs, for all lengths
#[test]
fn plain_code() {
    use super::plain::WORD_BYTES;
    let mut rng = Rng::new(7);
    let short = if cfg!(miri) { 100 } else { 2000 };
    let long = &[5503, 5505, 5504, 11008, 11009, 70000][..if cfg!(miri) { 2 } else { 6 }];
    let longest = long[long.len() - 1];
    let data = rng.bytes(longest);
    for n in (0..=short).chain(long.iter().copied()) {
        let d = &data[..n];
        let (c, a) = (rng.next() as u32, rng.adler());
        assert_eq!(super::plain::crc(c, d), judge_crc(c, d), "crc32 {n} seed {}", seed());
        // Not all targets use these for every length, or at all.
        assert_eq!(!super::plain::bytes(!c, d), judge_crc(c, d), "crc32 {n} seed {}", seed());
        if n >= 48 {
            assert_eq!(!super::plain::far::<16>(!c, d), judge_crc(c, d), "crc32 {n} seed {}", seed());
            assert_eq!(!super::plain::far::<WORD_BYTES>(!c, d), judge_crc(c, d), "crc32 {n} seed {}", seed());
        }
        assert_eq!(super::plain::adler_words(a, d), judge_adler(a, d), "adler32 {n} seed {}", seed());
        assert_eq!(super::plain::adler_columns(a, d), judge_adler(a, d), "adler32 {n} seed {}", seed());
        if n < 16 {
            assert_eq!(super::plain::adler_short(a, d), judge_adler(a, d), "adler32 {n} seed {}", seed());
        }
    }
    let ones = std::vec![0xff; longest];
    for n in [longest, 5552, 352, 351, 336, 15] {
        let (ones, want) = (&ones[..n.min(longest)], judge_adler(0xfff0_fff0, &ones[..n.min(longest)]));
        assert_eq!(super::plain::adler_words(0xfff0_fff0, ones), want, "{n}");
        assert_eq!(super::plain::adler_columns(0xfff0_fff0, ones), want, "{n}");
    }
}

/// Inputs in memory of their own size, so that Miri finds any read before or after them. The last one is longer than what
/// Adler-32 adds up at once.
#[test]
fn edges() {
    let mut rng = Rng::new(5);
    let lens = if cfg!(miri) { 80 } else { 300 };
    each_variant(|cpu| {
        for n in (0..=lens).chain([127, 128, 129, 191, 255, 256, 257, 385, 513, 70_000]) {
            let d = rng.bytes(n).into_boxed_slice();
            let (c, a) = (rng.next() as u32, rng.adler());
            assert_eq!(crc32(c, &d), judge_crc(c, &d), "crc32 {cpu:#x} {n} seed {}", seed());
            assert_eq!(adler32(a, &d), judge_adler(a, &d), "adler32 {cpu:#x} {n} seed {}", seed());
        }
    });
}

/// 64 KiB that can be read between two areas that can't, from the system, as Miri doesn't know all of AVX-512
#[cfg(all(not(miri), target_pointer_width = "64", any(target_os = "linux", target_vendor = "apple")))]
#[allow(unsafe_code)]
mod guarded {
    use core::ffi::{c_int, c_void};
    unsafe extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
    const AREA: usize = 1 << 16;
    const ANONYMOUS: c_int = if cfg!(target_os = "linux") { 0x20 } else { 0x1000 };
    pub(super) struct Guarded(*mut u8);
    impl Guarded {
        pub(super) fn new() -> Guarded {
            // SAFETY: a new private mapping of three areas, all but the middle one then made unreadable
            unsafe {
                let p = mmap(core::ptr::null_mut(), 3 * AREA, 3, 2 | ANONYMOUS, -1, 0);
                assert!(p as isize != -1, "mmap");
                assert_eq!(mprotect(p, AREA, 0), 0);
                assert_eq!(mprotect(p.cast::<u8>().add(2 * AREA).cast(), AREA, 0), 0);
                Guarded(p.cast::<u8>().add(AREA))
            }
        }
        pub(super) fn bytes(&mut self) -> &mut [u8] {
            // SAFETY: the middle area is readable and writable, and only borrowed through `self`.
            unsafe { core::slice::from_raw_parts_mut(self.0, AREA) }
        }
    }
    impl Drop for Guarded {
        fn drop(&mut self) {
            // SAFETY: the mapping that `new` made
            unsafe { munmap(self.0.sub(AREA).cast(), 3 * AREA) };
        }
    }
}

/// Inputs right after and right before memory that can't be read
#[cfg(all(not(miri), target_pointer_width = "64", any(target_os = "linux", target_vendor = "apple")))]
#[test]
fn guarded() {
    let mut rng = Rng::new(6);
    let mut g = guarded::Guarded::new();
    let area = g.bytes();
    area.copy_from_slice(&rng.bytes(area.len()));
    let area = &*area;
    each_variant(|cpu| {
        for n in 0..=300 {
            for d in [&area[..n], &area[area.len() - n..]] {
                let (c, a) = (rng.next() as u32, rng.adler());
                assert_eq!(crc32(c, d), judge_crc(c, d), "crc32 {cpu:#x} {n} seed {}", seed());
                assert_eq!(adler32(a, d), judge_adler(a, d), "adler32 {cpu:#x} {n} seed {}", seed());
            }
        }
    });
}

/// Any start, valid or not, gives a result without a panic, with each set of CPU features and in the plain code.
#[test]
fn any_start() {
    let data = std::vec![0xff; if cfg!(miri) { 300 } else { 9000 }];
    let lens = [0, 1, 15, 16, 17, 31, 64, 65, 100, 129, 256, 257, 300, 1000, 5553, 9000].map(|n| n.min(data.len()));
    let starts = [0, 1, 0xffff, 0xffff_0000, 0xfff1_fff1, !0];
    each_variant(|_| {
        for start in starts {
            for n in lens {
                crc32(start, &data[..n]);
                adler32(start, &data[..n]);
            }
        }
    });
    for start in starts {
        for n in lens {
            super::plain::crc(start, &data[..n]);
            super::plain::adler_words(start, &data[..n]);
            super::plain::adler_columns(start, &data[..n]);
        }
    }
}

/// Every length up to 5000 and from 16 KB on for a while, and longer ones of all magnitudes. In the code for ARM, the length decides
/// what goes through each of several loops, and from 16 KB on, one of them takes 160 bytes at a time.
#[test]
fn lengths() {
    let mut rng = Rng::new(8);
    let (short, rounds, long, most) = if cfg!(miri) { (0, 0, 4, 14) } else { (5000, 160, work(60), 22) };
    let data = rng.bytes((1 << most) + 64);
    let all = (0..=short).chain((16 << 10)..(16 << 10) + rounds);
    let more: Vec<_> = (0..long).map(|_| rng.next() as usize % (1 << most) >> rng.below(most - 11)).collect();
    for n in all.chain(more) {
        let d = &data[rng.below(64)..][..n];
        let (c, a) = (rng.next() as u32, rng.adler());
        let want = (judge_crc(c, d), judge_adler(a, d));
        each_variant(|cpu| {
            assert_eq!(crc32(c, d), want.0, "crc32 {cpu:#x} {n} seed {}", seed());
            assert_eq!(adler32(a, d), want.1, "adler32 {cpu:#x} {n} seed {}", seed());
        });
    }
}

/// Adler-32 with NEON alone, which `adler32` never chooses on Apple's systems. It is for 16 bytes or more.
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
#[test]
fn neon_alone() {
    let neon = |a, d: &[u8]| super::adler_arm::adler_neon(crate::cpu::Neon::get(), a, d);
    let mut rng = Rng::new(9);
    let (short, long) = if cfg!(miri) { (100, 1000) } else { (1000, 40_000) };
    let data = rng.bytes(long);
    for n in (16..=short).chain([long - 100, long]) {
        let (a, d) = (rng.adler(), &data[..n]);
        assert_eq!(neon(a, d), judge_adler(a, d), "{n} seed {}", seed());
    }
    let ones = std::vec![0xff; long];
    assert_eq!(neon(0xfff0_fff0, &ones), judge_adler(0xfff0_fff0, &ones));
}
