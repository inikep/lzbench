//! Where the time goes: `prof!(name, expression)` adds up the time that an expression takes and
//! `count!(name, n)` counts something, for examples/profile.rs. Without the feature "prof", there is nothing left of them.
#[cfg(feature = "prof")]
mod counters {
    use core::sync::atomic::{AtomicI64, Ordering::Relaxed};

    macro_rules! counters {
        ($($name:ident)*) => {
            /// Clock ticks and events since the last [`take_counters`]
            #[derive(Clone, Copy, Default, Debug)]
            #[allow(missing_docs)]
            pub struct Counters { $(pub $name: i64),* }
            pub(crate) struct Now { $(pub(crate) $name: AtomicI64),* }
            pub(crate) static NOW: Now = Now { $($name: AtomicI64::new(0)),* };

            /// The counters of all threads since the last call, or since the start
            pub fn take_counters() -> Counters {
                Counters { $($name: NOW.$name.swap(0, Relaxed)),* }
            }
        };
    }
    counters!(tables header scan lanes meet replay single total blocks single_out steps fixes meets failed useful
        rounds segments hash lookup hits last measure choose walk literals lengths codes write select look_up
        check compare extend rate put anchors runs limits encode copy offsets ends price path prices full front
        after_match extended forward back longs matches long_matches search lists prepare count join list roots
        matched begin schedule find trace collect tokens starts);

    /// Not `fetch_add`, which would cost much more. With several threads, some events can get lost.
    #[inline(always)]
    pub(crate) fn add(counter: &AtomicI64, n: i64) {
        counter.store(counter.load(Relaxed) + n, Relaxed);
    }

    /// The clock that the counters use
    #[inline(always)]
    pub fn tick() -> i64 {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: only reads a clock
        #[allow(unsafe_code)]
        return unsafe { core::arch::x86_64::_rdtsc() } as i64;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: only reads a clock
        #[allow(unsafe_code)]
        unsafe {
            let t: i64;
            core::arch::asm!("mrs {}, cntvct_el0", out(reg) t, options(nomem, nostack));
            t
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        0
    }
}
#[cfg(feature = "prof")]
pub use counters::{Counters, take_counters, tick};
#[cfg(feature = "prof")]
#[allow(unused_imports)]
pub(crate) use counters::{NOW, add};

#[cfg(feature = "prof")]
#[allow(unused_macros)]
macro_rules! prof {
    ($name:ident, $e:expr) => {{
        let start = crate::prof::tick();
        let result = $e;
        crate::prof::add(&crate::prof::NOW.$name, crate::prof::tick() - start);
        result
    }};
}
#[cfg(feature = "prof")]
#[allow(unused_macros)]
macro_rules! count {
    ($name:ident, $n:expr) => {
        crate::prof::add(&crate::prof::NOW.$name, $n as i64)
    };
}
#[cfg(not(feature = "prof"))]
#[allow(unused_macros)]
macro_rules! prof {
    ($name:ident, $e:expr) => {
        $e
    };
}
#[cfg(not(feature = "prof"))]
#[allow(unused_macros)]
macro_rules! count {
    ($name:ident, $n:expr) => {};
}
