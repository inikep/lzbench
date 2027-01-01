//! A panic in any thread of a pipeline must end the pipeline. The other threads wait for the segment of
//! the one that is gone, and `thread::scope` passes the panic on only once they have all ended.

use std::sync::{Mutex, PoisonError};

/// CRC-32 of the segments on which a thread panics. The tests of one process run at the same time, so
/// each one that uses this codes text of its own.
static FAULTS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// Whatever codes or decodes a segment calls this first, with the CRC-32 of its original bytes.
pub(crate) fn hit(orig_crc32: u32) {
    let armed = FAULTS.lock().unwrap_or_else(PoisonError::into_inner).contains(&orig_crc32);
    assert!(!armed, "injected fault");
}

#[cfg(all(feature = "cl", feature = "multi-thread"))]
mod pipelines {
    use std::io::{self, Read, Write};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use uz_kernels::crc32::crc32;
    use uz_kernels::{Error, Result, StreamEvent, Tier};
    use uz_models::cl::decode_worker_bytes;

    use super::FAULTS;
    use crate::format::{
        ArchiveInfo, ArchiveOptions, SEGMENT_HEADER_LEN, decode_stream_descriptor, encode_stream_descriptor,
    };
    use crate::reader::tests::join_encodes;
    use crate::reader::{ArchiveReader, ExtractOptions, PositionedRead, lock_unpoison};
    use crate::scheduler::{compress_stream, decompress_stream};

    const THREADS: usize = 4;
    const SEGMENT: usize = 16 << 10;
    /// Far more than the threads and what waits beside them.
    const SEGMENTS: usize = 60;
    const MEM: usize = 256 << 20;

    /// The panic that a scope passes on: this one for the threads it started, that of its own thread as it is.
    const OF_A_WORKER: &str = "a scoped thread panicked";
    const OF_THE_COORDINATOR: &str = "injected fault";

    /// What `f` returns, or the message of its panic. Fails when `f` still runs after a minute.
    fn watched<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> std::result::Result<T, String> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || tx.send(catch_unwind(AssertUnwindSafe(f))));
        let ended = rx.recv_timeout(Duration::from_secs(60)).expect("the pipeline hangs");
        ended.map_err(|panic| {
            let text = panic.downcast_ref::<&str>().map(|s| (*s).to_string());
            text.or_else(|| panic.downcast::<String>().ok().map(|s| *s)).unwrap_or_default()
        })
    }

    /// Lines that start with `name`, about `SEGMENTS` segments of them.
    fn text(name: &str) -> Arc<Vec<u8>> {
        let mut out = Vec::new();
        let mut line = 0u32;
        while out.len() < SEGMENTS * SEGMENT {
            line += 1;
            let hash = line.wrapping_mul(2_654_435_761);
            out.extend(format!("{name} {line}: the pipeline ends whichever thread panics {hash}\n").bytes());
        }
        Arc::new(out)
    }

    fn compress<R: Read, W: Write>(mut input: R, mut out: W) -> Result<ArchiveInfo> {
        let options = ArchiveOptions {
            tier: Tier::Turbo,
            // Levels 4 and up may transform the first segments before the pipeline starts.
            level: 2,
            segment_bytes: SEGMENT,
            threads: THREADS,
            ..ArchiveOptions::default()
        };
        compress_stream(&mut input, &mut out, &options)
    }

    /// The archive of `data`, and the CRC-32 of each of its segments.
    fn archive_of(data: &[u8]) -> (Arc<Vec<u8>>, Vec<u32>) {
        let mut archive = Vec::new();
        let info = compress(data, &mut archive).unwrap();
        assert!(info.segments.len() > 10 * THREADS);
        let crcs =
            info.segments.iter().map(|s| crc32(&data[s.orig_offset as usize..][..s.orig_len as usize]));
        (Arc::new(archive), crcs.collect())
    }

    fn decompress<R: Read, W: Write>(mut input: R, mut out: W, max_mem_bytes: usize) -> Result<()> {
        decompress_stream(&mut input, &mut out, max_mem_bytes, THREADS).map(drop)
    }

    fn extract<R: PositionedRead, W: Write>(input: R, mut out: W, max_mem_bytes: usize) -> Result<()> {
        let reader = ArchiveReader::open(input)?;
        let opts = ExtractOptions { max_mem_bytes, threads: THREADS, ..ExtractOptions::default() };
        reader.extract_range(0, reader.total_orig_bytes(), &mut out, &opts).map(drop)
    }

    /// `run` ends with `panic` when a thread panics on the first, a middle, the last or every segment.
    /// Without a fault it gives `want`.
    fn check_faults(
        panic: &str,
        segments: &[u32],
        want: &[u8],
        run: impl Fn(&mut Vec<u8>) -> Result<()> + Clone + Send + 'static,
    ) {
        let call = || {
            let run = run.clone();
            move || {
                let mut out = Vec::new();
                run(&mut out).map(|()| out)
            }
        };
        let (middle, last) = (segments.len() / 2, segments.len() - 1);
        for faults in [&segments[..1], &segments[middle..=middle], &segments[last..], segments] {
            lock_unpoison(&FAULTS).extend(faults);
            let ended = watched(call());
            lock_unpoison(&FAULTS).retain(|crc| !faults.contains(crc));
            assert_eq!(ended.map(drop), Err(panic.to_string()), "{} faults", faults.len());
        }
        assert!(watched(call()).unwrap().unwrap() == want);
    }

    #[test]
    fn a_panic_in_a_worker_ends_the_encoder() {
        let data = text("encoder");
        let (archive, segments) = archive_of(&data);
        check_faults(OF_A_WORKER, &segments, &archive, move |out| compress(&data[..], out).map(drop));
    }

    #[test]
    fn a_panic_in_a_worker_ends_the_sequential_decoder() {
        let data = text("sequential decoder");
        let (archive, segments) = archive_of(&data);
        check_faults(OF_A_WORKER, &segments, &data, move |out| decompress(&archive[..], out, MEM));
    }

    #[test]
    fn a_panic_in_a_worker_ends_the_random_access_reader() {
        let data = text("random access reader");
        let (archive, segments) = archive_of(&data);
        check_faults(OF_A_WORKER, &segments, &data, move |out| extract(&archive[..], out, MEM));
    }

    #[test]
    fn a_panic_in_a_segment_that_decodes_alone_ends_the_decoders() {
        // One segment is so long that the thread that feeds the workers decodes it, once they are done.
        let data = text("alone");
        let large = 20 * SEGMENT..data.len();
        let mut parts: Vec<_> =
            data[..large.start].chunks(SEGMENT).map(|part| (part, Tier::Turbo, 2)).collect();
        parts.insert(12, (&data[large.clone()], Tier::Turbo, 2));
        let mut archive = join_encodes(&parts, large.len());
        // The header gives the length of the others.
        archive[16..20].copy_from_slice(&(SEGMENT as u32).to_le_bytes());

        let max_mem = THREADS * decode_worker_bytes(SEGMENT, SEGMENT);
        let need = decode_worker_bytes(SEGMENT, large.len());
        assert!(need > max_mem / THREADS && need <= max_mem);
        let want: Vec<u8> = parts.iter().flat_map(|(part, _, _)| part.iter().copied()).collect();
        let (archive, fault) = (Arc::new(archive), [crc32(&data[large])]);
        let input = Arc::clone(&archive);
        check_faults(OF_THE_COORDINATOR, &fault, &want, move |out| decompress(&input[..], out, max_mem));
        check_faults(OF_THE_COORDINATOR, &fault, &want, move |out| extract(&archive[..], out, max_mem));
    }

    /// `archive`, which has no index, with `events` structural events in segment `i`.
    fn with_events(archive: &[u8], i: usize, events: usize) -> Vec<u8> {
        let record = ArchiveReader::open(archive).unwrap().segments()[i].comp_offset as usize;
        // The length of the descriptor ends the header.
        let at = record + 1 + SEGMENT_HEADER_LEN;
        let len = u32::from_le_bytes(archive[at - 4..at].try_into().unwrap()) as usize;
        let mut desc = decode_stream_descriptor(&archive[at..at + len]).unwrap();
        for _ in 0..events {
            desc.push_event(0, StreamEvent::ColSwitch { col_id: 0 });
        }
        let desc = encode_stream_descriptor(&desc).unwrap();
        [&archive[..at - 4], &(desc.len() as u32).to_le_bytes(), &desc, &archive[at + len..]].concat()
    }

    /// The memory of a worker has no room for more events than ordinary data has. Without this rule, each
    /// worker could hold 64 MiB of them beside its share of the ceiling.
    #[test]
    fn a_segment_with_many_events_decodes_alone() {
        let data = text("events");
        let tiers = [
            (Tier::Turbo, 2, true),
            (Tier::Balanced, 3, cfg!(feature = "cb")),
            (Tier::High, 1, cfg!(feature = "cc")),
        ];
        for (tier, level, _) in tiers.into_iter().filter(|&(_, _, enabled)| enabled) {
            let parts: Vec<_> = data.chunks(SEGMENT).take(12).map(|part| (part, tier, level)).collect();
            let plain = join_encodes(&parts, SEGMENT);
            for (events, i, panic) in [
                (1_000, 0, OF_A_WORKER),
                (1_000, 6, OF_A_WORKER),
                (100_000, 0, OF_THE_COORDINATOR),
                (100_000, 6, OF_THE_COORDINATOR),
            ] {
                let archive = Arc::new(with_events(&plain, i, events));
                let (fault, want) = ([crc32(parts[i].0)], &data[..parts.len() * SEGMENT]);
                let input = Arc::clone(&archive);
                check_faults(panic, &fault, want, move |out| decompress(&input[..], out, MEM));
                check_faults(panic, &fault, want, move |out| extract(&archive[..], out, MEM));
            }
        }
    }

    /// An input or an output that works `left` times, then panics.
    struct Breaks<T> {
        inner: T,
        left: Arc<AtomicUsize>,
    }

    impl<T> Breaks<T> {
        fn new(inner: T, left: &Arc<AtomicUsize>) -> Self {
            Self { inner, left: Arc::clone(left) }
        }

        fn tick(&self) {
            assert!(self.left.fetch_sub(1, Relaxed) > 0, "broken");
        }
    }

    impl<T: Read> Read for Breaks<T> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.tick();
            self.inner.read(buf)
        }
    }

    impl<T: Write> Write for Breaks<T> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.tick();
            self.inner.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    impl<T: PositionedRead> PositionedRead for Breaks<T> {
        fn byte_len(&self) -> Result<u64> {
            self.inner.byte_len()
        }

        fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
            self.tick();
            self.inner.read_exact_at(offset, dst)
        }
    }

    /// `run` ends wherever the input or the output it is given breaks.
    fn check_breaks(run: impl Fn(&Arc<AtomicUsize>) -> Result<()> + Clone + Send + 'static) {
        let ended = |left: usize| {
            let (left, run) = (Arc::new(AtomicUsize::new(left)), run.clone());
            let counter = Arc::clone(&left);
            (watched(move || run(&left)), counter.load(Relaxed))
        };
        let (whole, left) = ended(usize::MAX);
        whole.unwrap().unwrap();
        let uses = usize::MAX - left;
        assert!(uses >= SEGMENTS / 2, "{uses} uses");
        for at in [uses / 4, uses / 2, uses - 1] {
            let (broken, _) = ended(at);
            assert_eq!(broken.map(drop), Err("broken".to_string()), "at use {at} of {uses}");
        }
    }

    #[test]
    fn a_panic_of_the_input_or_the_output_ends_the_encoder() {
        let data = text("encoder, input and output");
        let input = Arc::clone(&data);
        // Short reads, as from a pipe: there is one a segment at least.
        check_breaks(move |left| compress(Breaks::new(&input[..], left), io::sink()).map(drop));
        check_breaks(move |left| compress(&data[..], Breaks::new(io::sink(), left)).map(drop));
    }

    #[test]
    fn a_panic_of_the_input_or_the_output_ends_the_decoders() {
        let (archive, _) = archive_of(&text("decoders, input and output"));
        let input = Arc::clone(&archive);
        check_breaks(move |left| decompress(Breaks::new(&input[..], left), io::sink(), MEM));
        let input = Arc::clone(&archive);
        check_breaks(move |left| decompress(&input[..], Breaks::new(io::sink(), left), MEM));
        let input = Arc::clone(&archive);
        check_breaks(move |left| extract(Breaks::new(&input[..], left), io::sink(), MEM));
        check_breaks(move |left| extract(&archive[..], Breaks::new(io::sink(), left), MEM));
    }

    #[test]
    fn an_ordinary_error_is_returned() {
        let (archive, _) = archive_of(&text("ordinary error"));
        let mut archive = Arc::unwrap_or_clone(archive);
        let segments = ArchiveReader::open(&archive[..]).unwrap().segments().to_vec();
        let middle = &segments[segments.len() / 2];
        archive[middle.comp_offset as usize + 30 + middle.stored_len as usize / 2] ^= 0x55;
        let archive = Arc::new(archive);
        let input = Arc::clone(&archive);
        for ended in [
            watched(move || decompress(&input[..], io::sink(), MEM)),
            watched(move || extract(&archive[..], io::sink(), MEM)),
        ] {
            assert!(matches!(ended, Ok(Err(Error::CorruptStream(_)))), "{ended:?}");
        }
    }
}
