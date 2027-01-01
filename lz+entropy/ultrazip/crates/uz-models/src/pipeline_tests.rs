//! What the tests of the `cl`, `cb` and `cc` file pipelines share: a fault that makes a worker
//! panic on a chosen segment, and a watchdog for calls that never return.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, PoisonError, mpsc};
use std::time::Duration;

use uz_kernels::{Error, Result};

/// Input path and segment on which a worker panics. Keyed by path, because the tests of one
/// process run at the same time.
static FAULTS: Mutex<Vec<(String, usize)>> = Mutex::new(Vec::new());

/// Every pipeline worker calls this with the input path and the segment it takes.
pub(crate) fn hit(in_path: &str, segment: usize) {
    let armed = FAULTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .any(|(path, at)| path == in_path && *at == segment);
    assert!(!armed, "injected fault on segment {segment}");
}

/// The result of `f`, or its panic. Fails when `f` is still running after a minute.
fn watched<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> std::thread::Result<T> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || tx.send(catch_unwind(AssertUnwindSafe(f))));
    rx.recv_timeout(Duration::from_secs(60)).expect("the pipeline hangs")
}

/// `watched`, with a worker that panics on `segment` of `in_path`.
fn with_fault<T: Send + 'static>(
    in_path: &str,
    segment: usize,
    f: impl FnOnce() -> T + Send + 'static,
) -> std::thread::Result<T> {
    FAULTS.lock().unwrap_or_else(PoisonError::into_inner).push((in_path.into(), segment));
    let ended = watched(f);
    FAULTS.lock().unwrap_or_else(PoisonError::into_inner).retain(|(path, _)| path != in_path);
    ended
}

/// The bytes that a pipeline read and wrote.
type Sizes = (u64, u64);

/// The file pipelines of one codec, at level 1 for the encoder.
#[derive(Clone, Copy)]
pub(crate) struct Pipelines {
    pub(crate) name: &'static str,
    pub(crate) compress: fn(&str, &str, i32, usize) -> Result<Sizes>,
    pub(crate) decompress: fn(&str, &str, usize) -> Result<Option<Sizes>>,
}

impl Pipelines {
    /// Both pipelines end, with a panic or an error, when a worker panics on the first, a
    /// middle or the last of the `segments` that `data` makes at level 1. `archive` codes
    /// `data` too, in `arc_segments`, and `corrupt` damages one of them: that error comes
    /// back. Without a fault, everything decodes.
    pub(crate) fn check(
        self,
        threads: usize,
        (data, segments): (&[u8], usize),
        (archive, arc_segments): (&[u8], usize),
        corrupt: impl Fn(&mut [u8]),
    ) {
        let Self { name, compress, decompress } = self;
        let dir = std::env::temp_dir()
            .join(format!("ultrazip_{name}_pipelines_{threads}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |file: &str| dir.join(file).to_str().unwrap().to_string();
        let (plain, coded, bad, out) = (path("plain"), path("coded"), path("bad"), path("out"));
        let encode = || {
            let (plain, out) = (plain.clone(), out.clone());
            move || compress(&plain, &out, 1, threads)
        };
        let decode = |from: &str| {
            let (from, out) = (from.to_string(), out.clone());
            move || decompress(&from, &out, threads)
        };
        std::fs::write(&plain, data).unwrap();
        std::fs::write(&coded, archive).unwrap();

        for segment in [0, segments / 2, segments - 1] {
            let ended = with_fault(&plain, segment, encode());
            assert!(!matches!(ended, Ok(Ok(_))), "{name}: the encoder ignored segment {segment}");
        }
        for segment in [0, arc_segments / 2, arc_segments - 1] {
            let ended = with_fault(&coded, segment, decode(&coded));
            assert!(!matches!(ended, Ok(Ok(_))), "{name}: the decoder ignored segment {segment}");
        }

        let mut damaged = archive.to_vec();
        corrupt(&mut damaged);
        std::fs::write(&bad, damaged).unwrap();
        let ended = watched(decode(&bad)).expect("an ordinary error is not a panic");
        assert!(matches!(ended, Err(Error::CorruptStream(_))), "{name}: {ended:?}");

        // Without a fault, the same calls work.
        watched(decode(&coded)).unwrap().unwrap().expect("a streamable archive");
        assert!(std::fs::read(&out).unwrap() == data, "{name}: wrong bytes from the archive");
        watched(encode()).unwrap().unwrap();
        std::fs::rename(&out, &coded).unwrap();
        watched(decode(&coded)).unwrap().unwrap().expect("a streamable archive");
        assert!(std::fs::read(&out).unwrap() == data, "{name}: wrong bytes from the round trip");

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_ceiling_takes_workers_before_it_refuses() {
    // 10 bytes for the archive, 5 for each worker.
    let need = |workers: usize| 10 + 5 * workers;
    let workers = |wanted, max| crate::workers_within("x", wanted, max, need).ok();
    assert_eq!(workers(4, 30), Some(4));
    assert_eq!(workers(4, 29), Some(3));
    assert_eq!(workers(4, 15), Some(1));
    assert_eq!(workers(4, 14), None);
    assert_eq!(workers(0, 15), Some(1), "no thread count means one worker");
    assert_eq!(workers(4, usize::MAX), Some(4));
    let Err(Error::InvalidInput(text)) = crate::workers_within("a test", 4, 14, need) else {
        panic!("one worker needs 15 bytes");
    };
    assert!(text.starts_with("a test needs 15 bytes of memory (1 MiB)"), "{text}");
}
