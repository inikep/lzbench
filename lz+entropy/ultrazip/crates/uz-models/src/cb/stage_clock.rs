//! Wall and CPU time of every stage of the Balanced blocks a process codes or decodes.
//!
//! Compiled in tests and with the `debug-trace` feature; otherwise every call below is empty.
//! With `UZ_SYSMON` set, the end of each block prints one line on stderr (sizes and times only):
//!
//! ```text
//! [UZ_SYSMON_PHASE] {"lib":"uz-models","op":"cb_encode","blocks":3,"n":51152068,...,
//! "lzp_ms":82.114,"lzp_cpu_ms":82.020,"bwt_ms":...,"bwt_cpu_ms":...,"entropy_ms":...,
//! "entropy_cpu_ms":...,"total_ms":...,"total_cpu_ms":...,"process_cpu_ms":...}
//! ```
//!
//! Every field but `process_cpu_ms` sums the blocks finished so far: the sysmon wrapper keeps the
//! last line of a run, which is then its total, and two successive lines differ by one block.
//! - `<stage>_ms`: wall time of the thread that owns the block. Blocks that overlap add up.
//! - `<stage>_cpu_ms`: CPU time of that thread and of the entropy band workers it started.
//! - `process_cpu_ms`: CPU time of the process so far. What `total_cpu_ms` leaves of it is work
//!   outside the blocks (transforms, scheduling, I/O) and the threads libsais starts for a
//!   multi-threaded inverse BWT. Measure CPU shares with one thread.
//!
//! A stage is closed by [`lap`], which charges it everything since the previous lap, so no time
//! of a block is left unattributed; `other` is what follows the last lap. MTF, modelling and
//! arithmetic coding alternate on every run of the BWT output: they are one stage, `entropy`.

#[cfg(test)]
pub(super) use on::capture;
#[cfg(any(test, feature = "debug-trace"))]
pub(super) use on::{lap, num, start, workers};
#[cfg(not(any(test, feature = "debug-trace")))]
pub(super) use off::{lap, num, start, workers};

#[cfg(not(any(test, feature = "debug-trace")))]
mod off {
    pub(in super::super) struct Block;
    pub(in super::super) struct Workers;

    #[inline(always)]
    pub(in super::super) fn start(_op: &'static str) -> Block {
        Block
    }
    #[inline(always)]
    pub(in super::super) fn lap(_stage: &'static str) {}
    #[inline(always)]
    pub(in super::super) fn num(_name: &'static str, _v: impl FnOnce() -> usize) {}
    #[inline(always)]
    pub(in super::super) fn workers() -> Workers {
        Workers
    }
    impl Workers {
        #[inline(always)]
        pub(in super::super) fn thread_done(&self) {}
    }
}

#[cfg(any(test, feature = "debug-trace"))]
mod on {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Instant;

    use super::super::cpu_time::{process_ns, thread_ns};
    use super::super::lock_mutex;

    /// Sizes and `(stage, wall ns, CPU ns)` of one block, or of all blocks of one kind.
    #[derive(Clone, Default)]
    pub(in super::super) struct Sums {
        blocks: u64,
        nums: Vec<(&'static str, u64)>,
        stages: Vec<(&'static str, u64, u64)>,
    }

    #[cfg(test)]
    impl Sums {
        pub(in super::super) fn size(&self, name: &str) -> u64 {
            self.nums.iter().filter(|x| x.0 == name).map(|x| x.1).sum()
        }

        /// CPU time of one stage, or of the whole block for `""`.
        pub(in super::super) fn cpu_ns(&self, stage: &str) -> u64 {
            self.stages.iter().filter(|x| stage.is_empty() || x.0 == stage).map(|x| x.2).sum()
        }
    }

    impl Sums {
        fn num(&mut self, name: &'static str, v: u64) {
            match self.nums.iter_mut().find(|x| x.0 == name) {
                Some(x) => x.1 += v,
                None => self.nums.push((name, v)),
            }
        }

        fn stage(&mut self, name: &'static str, wall: u64, cpu: u64) {
            match self.stages.iter_mut().find(|x| x.0 == name) {
                Some(x) => (x.1, x.2) = (x.1 + wall, x.2 + cpu),
                None => self.stages.push((name, wall, cpu)),
            }
        }

        fn add(&mut self, block: &Sums) {
            self.blocks += block.blocks;
            block.nums.iter().for_each(|&(name, v)| self.num(name, v));
            block.stages.iter().for_each(|&(name, wall, cpu)| self.stage(name, wall, cpu));
        }

        fn line(&self, op: &str) -> String {
            let ms = |ns: u64| ns as f64 / 1e6;
            let mut s = format!("[UZ_SYSMON_PHASE] {{\"lib\":\"uz-models\",\"op\":\"{op}\",\"blocks\":{}", self.blocks);
            for (name, v) in &self.nums {
                let _ = write!(s, ",\"{name}\":{v}");
            }
            let mut total = (0, 0);
            for &(name, wall, cpu) in &self.stages {
                let _ = write!(s, ",\"{name}_ms\":{:.3},\"{name}_cpu_ms\":{:.3}", ms(wall), ms(cpu));
                total = (total.0 + wall, total.1 + cpu);
            }
            let _ = write!(s, ",\"total_ms\":{:.3},\"total_cpu_ms\":{:.3}", ms(total.0), ms(total.1));
            let _ = write!(s, ",\"process_cpu_ms\":{:.3}}}", ms(process_ns()));
            s
        }
    }

    struct Running {
        sums: Sums,
        last: (Instant, u64),
        workers: Workers,
    }

    thread_local! {
        /// The block this thread works on.
        static RUNNING: RefCell<Option<Running>> = const { RefCell::new(None) };
        /// Test-only: collects the blocks of this thread instead of printing them.
        #[cfg(test)]
        static CAPTURED: RefCell<Option<Vec<(&'static str, Sums)>>> = const { RefCell::new(None) };
    }

    /// Runs `f` and returns the blocks it coded or decoded on this thread, in order.
    #[cfg(test)]
    pub(in super::super) fn capture<T>(f: impl FnOnce() -> T) -> (T, Vec<(&'static str, Sums)>) {
        CAPTURED.set(Some(Vec::new()));
        let out = f();
        (out, CAPTURED.take().unwrap())
    }

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        #[cfg(test)]
        if CAPTURED.with_borrow(Option::is_some) {
            return true;
        }
        *ON.get_or_init(|| std::env::var_os("UZ_SYSMON").is_some())
    }

    /// Ends the block it was created for when dropped.
    pub(in super::super) struct Block(Option<&'static str>);

    /// Starts timing a block on this thread, until the returned guard is dropped.
    pub(in super::super) fn start(op: &'static str) -> Block {
        if !enabled() {
            return Block(None);
        }
        let sums = Sums { blocks: 1, ..Sums::default() };
        RUNNING.set(Some(Running { sums, last: (Instant::now(), thread_ns()), workers: Workers::default() }));
        Block(Some(op))
    }

    impl Drop for Block {
        fn drop(&mut self) {
            static TOTALS: Mutex<BTreeMap<&'static str, Sums>> = Mutex::new(BTreeMap::new());
            let Some(op) = self.0 else { return };
            lap("other");
            let Some(block) = RUNNING.take() else { return };
            #[cfg(test)]
            if CAPTURED.with_borrow_mut(|c| c.as_mut().map(|c| c.push((op, block.sums.clone()))).is_some()) {
                return;
            }
            let mut totals = lock_mutex(&TOTALS);
            let sums = totals.entry(op).or_default();
            sums.add(&block.sums);
            // Printed under the lock: lines of concurrent blocks stay cumulative and in order.
            eprintln!("{}", sums.line(op));
        }
    }

    /// Charges the wall and CPU time since the previous lap (or the start) to `stage`.
    pub(in super::super) fn lap(stage: &'static str) {
        RUNNING.with_borrow_mut(|r| {
            let Some(r) = r else { return };
            let now = (Instant::now(), thread_ns());
            let wall = (now.0 - r.last.0).as_nanos() as u64;
            let cpu = now.1.saturating_sub(r.last.1) + r.workers.0.swap(0, Relaxed);
            r.sums.stage(stage, wall, cpu);
            r.last = now;
        });
    }

    /// Adds a size to the block; `v` only runs when the block is timed.
    pub(in super::super) fn num(name: &'static str, v: impl FnOnce() -> usize) {
        if RUNNING.with_borrow(Option::is_some) {
            let v = v() as u64;
            RUNNING.with_borrow_mut(|r| r.as_mut().map(|r| r.sums.num(name, v)));
        }
    }

    /// CPU time of threads started for the current block; the next lap takes it.
    #[derive(Clone, Default)]
    pub(in super::super) struct Workers(Arc<AtomicU64>);

    pub(in super::super) fn workers() -> Workers {
        RUNNING.with_borrow(|r| r.as_ref().map(|r| r.workers.clone()).unwrap_or_default())
    }

    impl Workers {
        /// Adds all the CPU time of the calling thread: call it once, as the thread ends.
        pub(in super::super) fn thread_done(&self) {
            self.0.fetch_add(thread_ns(), Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::capture;
    use crate::traits::Block as _;

    #[test]
    fn every_stage_is_timed_and_the_bytes_do_not_change() {
        // Random letters in which every 8th chunk repeats the one before it: LZP always applies,
        // and in release the BWT output is long enough for entropy bands.
        let len = if cfg!(debug_assertions) { 256 << 10 } else { 3 << 20 };
        let mut s = 0x51u64;
        let mut data: Vec<u8> = (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                b'0' + (s >> 24) as u8 % 64
            })
            .collect();
        for i in (8..len / 4096).step_by(8) {
            data.copy_within((i - 1) * 4096..i * 4096, i * 4096);
        }

        for threads in [1, 4] {
            let spare = &SpareThreads::new(threads - 1);
            let untimed = encode_segment_block(&data, 9, spare);
            let (coded, enc) = capture(|| encode_segment_block(&data, 9, spare));
            assert!(coded == untimed, "timing changed the block");
            let (raw, dec) = capture(|| decode_segment_block(&coded, data.len(), 9, spare).unwrap());
            assert!(raw == data);

            for (op, blocks) in [("cb_encode", &enc), ("cb_decode", &dec)] {
                assert_eq!(blocks.len(), 1, "{op}");
                let (name, s) = &blocks[0];
                assert_eq!((*name, s.size("n")), (op, data.len() as u64));
                for stage in ["lzp", "bwt", "entropy"] {
                    assert!(s.cpu_ns(stage) > 0, "{op} {threads}T: no CPU time for {stage}");
                }
                // Band workers are charged to the entropy stage, which dominates this input, and
                // less than 5% of the CPU time belongs to no stage.
                let shares = ["lzp", "bwt", "entropy", "other"].map(|x| s.cpu_ns(x));
                let what = format!("{op} {threads}T: {shares:?} of {}", s.cpu_ns(""));
                assert!(s.cpu_ns("entropy") * 2 > s.cpu_ns(""), "{what}");
                assert!(s.cpu_ns("other") * 20 < s.cpu_ns(""), "{what}");
            }
        }
        // Nothing is recorded once the capture is over, and a failed block ends its clock too.
        let (_, none) = capture(|| CbCodec::decode(&[0; 4], 9, 9).is_err());
        assert!(none.is_empty());
    }
}
