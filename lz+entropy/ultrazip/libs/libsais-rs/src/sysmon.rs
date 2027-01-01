//! Opt-in phase timing for sysmon traces (the sysmon wrapper of the uz-v2 tracker).
//!
//! With the `sysmon` Cargo feature, a traced call prints one line on stderr when the
//! `UZ_SYSMON` environment variable is set (the sysmon wrapper sets it):
//!
//! ```text
//! [UZ_SYSMON_PHASE] {"lib":"<crate>","op":"bwt","n":10000000,"classify_ms":3.214,...,"total_ms":141.902}
//! ```
//!
//! Without the feature, `Span::start` always returns an empty span and every method is an
//! empty inline function, so default builds compile the call sites away and print nothing.
//!
//! Use: `let mut sp = Span::start("bwt"); sp.num("n", n as u64); ...; sp.phase("classify");
//! ...; sp.finish();`. `phase` records the time since the previous mark (or the start) as
//! `<name>_ms`; `finish` adds `total_ms` and prints the line.
#![allow(dead_code)] // only the instrumented paths call these helpers

#[cfg(feature = "sysmon")]
mod imp {
    use std::fmt::Write as _;
    use std::sync::OnceLock;
    use std::time::Instant;

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("UZ_SYSMON").is_some())
    }

    pub(crate) struct Trace {
        op: &'static str,
        t0: Instant,
        last: Instant,
        fields: String,
    }

    impl Trace {
        pub(crate) fn start(op: &'static str) -> Option<Self> {
            enabled().then(|| {
                let t = Instant::now();
                Trace { op, t0: t, last: t, fields: String::new() }
            })
        }

        pub(crate) fn phase(&mut self, name: &str) {
            let now = Instant::now();
            let ms = (now - self.last).as_secs_f64() * 1e3;
            self.last = now;
            let _ = write!(self.fields, ",\"{name}_ms\":{ms:.3}");
        }

        pub(crate) fn num(&mut self, name: &str, v: u64) {
            let _ = write!(self.fields, ",\"{name}\":{v}");
        }

        pub(crate) fn finish(self) {
            let total = self.t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "[UZ_SYSMON_PHASE] {{\"lib\":\"{}\",\"op\":\"{}\"{},\"total_ms\":{total:.3}}}",
                env!("CARGO_PKG_NAME"),
                self.op,
                self.fields
            );
        }
    }
}

#[cfg(not(feature = "sysmon"))]
mod imp {
    #[inline(always)]
    pub(crate) fn enabled() -> bool {
        false
    }

    pub(crate) struct Trace;

    impl Trace {
        #[inline(always)]
        pub(crate) fn start(_op: &'static str) -> Option<Self> {
            None
        }
        #[inline(always)]
        pub(crate) fn phase(&mut self, _name: &str) {}
        #[inline(always)]
        pub(crate) fn num(&mut self, _name: &str, _v: u64) {}
        #[inline(always)]
        pub(crate) fn finish(self) {}
    }
}

/// True when this build traces and `UZ_SYSMON` is set: guard any extra counting with it.
#[inline(always)]
pub(crate) fn enabled() -> bool {
    imp::enabled()
}

/// One traced call; empty (and free) when tracing is off.
pub(crate) struct Span(Option<imp::Trace>);

impl Span {
    #[inline(always)]
    pub(crate) fn start(op: &'static str) -> Self {
        Span(imp::Trace::start(op))
    }

    /// Records the time since the previous mark as `<name>_ms`.
    #[inline(always)]
    pub(crate) fn phase(&mut self, name: &str) {
        if let Some(t) = &mut self.0 {
            t.phase(name);
        }
    }

    /// Records a named integer (input size, thread count, scratch bytes...).
    #[inline(always)]
    pub(crate) fn num(&mut self, name: &str, v: u64) {
        if let Some(t) = &mut self.0 {
            t.num(name, v);
        }
    }

    /// Adds `total_ms` and prints the line.
    #[inline(always)]
    pub(crate) fn finish(self) {
        if let Some(t) = self.0 {
            t.finish();
        }
    }
}
