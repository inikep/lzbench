//! CPU time of the calling thread and of the whole process, in nanoseconds. Measurement code
//! only: [`super::stage_clock`] and `examples/cb_qlfc_frontier.rs` (which includes this file).
//!
//! Windows updates `GetThreadTimes` once per 15.6 ms tick, too coarse for a stage, so cycle
//! counts are used there. They tick with the time-stamp counter, whose rate is measured once.

#[cfg(all(windows, target_arch = "x86_64"))]
mod imp {
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn GetCurrentProcess() -> isize;
        fn QueryThreadCycleTime(thread: isize, cycles: *mut u64) -> i32;
        fn QueryProcessCycleTime(process: isize, cycles: *mut u64) -> i32;
    }

    fn ns_per_cycle() -> f64 {
        static RATE: OnceLock<f64> = OnceLock::new();
        *RATE.get_or_init(|| {
            // SAFETY: `rdtsc` exists on every x86-64 CPU and touches no memory.
            let tsc = || unsafe { core::arch::x86_64::_rdtsc() };
            let (t, c) = (Instant::now(), tsc());
            while t.elapsed() < Duration::from_millis(5) {
                std::hint::spin_loop();
            }
            let cycles = tsc().wrapping_sub(c);
            t.elapsed().as_nanos() as f64 / cycles.max(1) as f64
        })
    }

    pub(crate) fn thread_ns() -> u64 {
        let rate = ns_per_cycle();
        let mut cycles = 0u64;
        // SAFETY: the pseudo handle of the calling thread is always valid and `cycles` outlives
        // the call.
        let ok = unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut cycles) };
        if ok == 0 { 0 } else { (cycles as f64 * rate) as u64 }
    }

    pub(crate) fn process_ns() -> u64 {
        let rate = ns_per_cycle();
        let mut cycles = 0u64;
        // SAFETY: as in `thread_ns`, with the pseudo handle of this process.
        let ok = unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut cycles) };
        if ok == 0 { 0 } else { (cycles as f64 * rate) as u64 }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod imp {
    #[repr(C)]
    struct Timespec {
        sec: i64,
        nsec: i64,
    }

    unsafe extern "C" {
        fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
    }

    fn read(clock: i32) -> u64 {
        let mut t = Timespec { sec: 0, nsec: 0 };
        // SAFETY: `t` has the layout of `struct timespec` on 64-bit Linux and outlives the call.
        let ok = unsafe { clock_gettime(clock, &mut t) };
        if ok == 0 { t.sec as u64 * 1_000_000_000 + t.nsec as u64 } else { 0 }
    }

    pub(crate) fn thread_ns() -> u64 {
        read(3) // CLOCK_THREAD_CPUTIME_ID
    }

    pub(crate) fn process_ns() -> u64 {
        read(2) // CLOCK_PROCESS_CPUTIME_ID
    }
}

/// No CPU clock on this target: every reading is 0 and only wall times are meaningful.
#[cfg(not(any(
    all(windows, target_arch = "x86_64"),
    all(target_os = "linux", target_pointer_width = "64")
)))]
mod imp {
    pub(crate) fn thread_ns() -> u64 {
        0
    }

    pub(crate) fn process_ns() -> u64 {
        0
    }
}

pub(crate) use imp::{process_ns, thread_ns};
