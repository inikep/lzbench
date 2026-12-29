# mzstd

**Zstandard (RFC 8878) compression and decompression in safe Rust.**

mzstd is a port of the zstd 1.6.0 encoder that writes the same bytes, plus an
independent Rust decoder. You can:

- reuse working memory between payloads
- integrate directly with `std::io::Read` and `std::io::Write`
- drive either codec incrementally
- select caller-scheduled parallel compression when a workload benefits from it

[![Crates.io](https://img.shields.io/crates/v/mzstd.svg)][crate]
[![docs.rs](https://docs.rs/mzstd/badge.svg)][api]
[![Tests](https://github.com/M-Compressors/mzstd/actions/workflows/ci.yml/badge.svg?branch=main)][ci]
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)
[![hotpath-cloud](https://img.shields.io/endpoint?url=https://hotpath.rs/badge-cloud.json)](https://hotpath.rs/app/repos/M-Compressors/mzstd)

**[Documentation][site]** · [Getting started][start] · [Choose your API][guide] · [Examples][examples] · [Benchmarks](#performance) · [API reference][api] · [Changelog](CHANGELOG.md)

## Quick start

mzstd requires **Rust 1.89 or later**.

```toml
[dependencies]
mzstd = "0.2"
```

```rust
use mzstd::{Compressor, Decompressor, EncoderConfig, Level};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = EncoderConfig::default().with_level(Level::try_from(19)?);
    let mut encoder = Compressor::new(config)?;
    let compressed = encoder.compress(b"hello, hello, hello")?;

    let restored = Decompressor::default().decompress(&compressed)?;
    assert_eq!(restored, b"hello, hello, hello");
    Ok(())
}
```

Before you decode input that you do not control, set limits. The default window
limit is 128 MiB, and the input and output byte budgets are unlimited. See
[decompression and limits][decoder-guide]. [Getting started][start] continues with
memory reuse, streaming and feature selection.

## Why mzstd?

- **Byte-identical encoder.** For the same input and parameters,
  single-threaded compression writes exactly the bytes of zstd 1.6.0.
  One-shot calls match `ZSTD_compress2`. Sessions match
  `ZSTD_compressStream2` driven with the same chunks, output capacities and
  flushes. This identity holds for:
  - levels -131072 to 22 and the explicit compression parameters
  - long distance matching
  - checksums, content sizes, pledged sizes and size hints
  - target compressed block sizes (`ZSTD_c_targetCBlockSize`)
  - dictionaries (raw or Zstandard-format, as `ZSTD_CCtx_loadDictionary` loads
    them)
- **Independent decoder**, written from the format specification. It decodes
  every frame that zstd writes, with or without a dictionary. It has bounded
  window, input and output limits.
- **Parallel compression** with tasks that you run on your own executor. The
  output is valid Zstandard frames that are identical for any task count, but
  they are not byte-identical to zstd's multithreaded mode. mzstd primes each
  segment with the input before it, the way zstd's multithreaded mode primes a
  job.
- **No `unsafe`, no dependencies on zstd.** It runs with `no_std` + `alloc`.
  `mzstd-ffi` provides a C ABI, one-shot and streaming.
- **Sans-I/O sessions.** `Encoder` and `Decoder` sessions work only with the
  buffers that you supply, and they never do I/O themselves. Thus you can drive
  them from blocking code, async runtimes, or your own event loop.

## Choose your API

Compression and decompression expose the same I/O shapes. Pick the one that matches
how your application already moves bytes.

| I/O shape | Compression | Decompression | Guide |
| --- | --- | --- | --- |
| Return a new `Vec<u8>` | `Compressor::compress` | `Decompressor::decompress` | [Getting started][start] |
| Append to a Vec or write into a slice | `compress_into`, `compress_to_slice` | `decompress_into`, `decompress_to_slice` | [Buffers and memory reuse][memory] |
| Pull through `std::io::Read` | `Compressor::reader` | `Decompressor::reader` | [Read / Write I/O][io] |
| Push through `std::io::Write` | `Compressor::writer` | `Decompressor::writer` | [Read / Write I/O][io] |
| Drive buffers yourself, no I/O | `start` → `EncoderSession` | `start` → `DecoderSession` | Sans I/O [compression][sans-io-enc], [decompression][sans-io-dec] |
| Any of the above with a dictionary | `compress_with_dictionary*`, `*_with_dictionary` | `decompress_with_dictionary*`, `*_with_dictionary` | [Dictionaries][dictionaries] |
| Split one input across your threads | `ParallelCompressor` | Ordinary `Decompressor` | [Parallel compression][parallel] |
| Several resources in one seekable container | `FramedCompressor` | `FramedDecompressor` | [Framing containers][frames], `framed` feature |

The [full API table][guide] also lists owned sessions, uninitialized-output calls and
the parallel streaming entry points.

## Performance

### Our benchmarks

Compression writes byte-identical frames to zstd 1.6.0. Measured against
1.5.7 across the comparison corpus, the median compression speed is 1.216× that
of C, and the median decompression speed is 1.521×. These medians include empty
and tiny inputs. Alice text remains slower at some compression levels and at
most decompression levels.

lzbench measures the whole `silesia.tar`. There, compression is within about 2%
of C up to level 8 and faster above it. Decompression is equal to C at the
fastest levels and 3-6% slower from level 1 up.

<details>
<summary>Compression benchmark results and methodology</summary>

![Compression speed and output size relative to zstd 1.5.7 across levels -5 to 22][bench-chart]

**Recorded 2026-11-12 · mzstd 0.2.14 · AMD Ryzen 9 7950X (KVM, host shared with other tenants) · cold one-shot APIs.**
Each value is the median of per-dataset ratios across eight equally weighted datasets,
including empty and tiny inputs. A speed ratio above **1×** is faster than C. Every
frame is byte-identical to zstd's, so the size ratio is **1×** at every level.

The median over all 192 dataset/level pairs is **1.216×**, with lower mean latency
in 174 pairs (2026-11-09: 1.248×, 174 pairs). The 18 slower pairs (0.82–0.999×)
are Alice at nine levels, cyclic Alice at four, structured binary at two and
random data at three. Other tenants load the host. Medians are stable, but single
cells are accurate only to about ±10%.

The benchmark includes compressor construction, allocation, compression, and disposal.
Results apply to the [recorded revision and machine][bench-levels].
[lzbench](#lzbench) covers a whole large archive.

[Per-dataset results and methodology][benchmarks] · [Raw measurements][bench-csv] · [Reproduce the benchmarks][benchmarking]

</details>

<details>
<summary>Decompression benchmark results and methodology</summary>

![Decompression speed relative to zstd 1.5.7 by source level][decoder-bench-chart]

**Recorded 2026-11-12 · mzstd 0.2.14 · AMD Ryzen 9 7950X (KVM, host shared with other tenants) · cold one-shot APIs.**
zstd C and mzstd decode identical C-written frames at source levels **-5 to 22**.
All **384 cases** restore the original bytes. The median over all 192 pairs is
**1.521×** (2026-11-09: 1.517×), and mzstd is faster in 152 pairs. By type of data:

- Empty and tiny frames and random data: much faster.
- Structured binary: 1.44×. Run-length data: 1.58×.
- Compressible text: 0.91× (Alice) and 0.96× (cyclic Alice).

The timed region covers construction, allocation, decode and disposal. C reads the
output capacity from the frame header.

[Per-level and dataset results][decoder-benchmarks] · [Raw measurements][decoder-bench-csv] · [Methodology and limits][decoder-bench-report]

</details>

### External benchmarks

#### lzbench

<details>
<summary>lzbench 2.4.1 results for mzstd 0.2.14 and zstd 1.5.7</summary>

[lzbench](https://github.com/inikep/lzbench) is a long-running open-source
in-memory benchmark. It builds every codec from source into one binary with the
same compiler and flags, and runs them on the same data and machine. This run
used:

- **Program:** lzbench master at [`a6fa8aa`][lzbench-commit] (lzbench 2.4.1,
  gcc 15.2, C and Rust codecs built with `-march=native`). The sources of this
  release replaced the mzstd 0.2.11 that lzbench vendors.
- **Data:** the 211 MB `silesia.tar` of the
  [Silesia corpus](http://sun.aei.polsl.pl/~sdeor/index.php?page=silesia).
- **Host:** one pinned thread of an AMD Ryzen 9 7950X VDS.
- **Schedule:** `-t8,8`, in three rounds on 2026-11-12.

See the [command, raw output of every round and the 0.2.13 run][lzbench-run].

The table compares mzstd 0.2.14 with zstd 1.5.7. Bold marks the faster result.
Ratio is the compressed size as a percentage of the input. It is the same for
both, because every frame is byte-identical.

| Level | Compress mzstd | Compress zstd | Decompress mzstd | Decompress zstd | Ratio, % |
| ----: | -------------: | ------------: | ---------------: | --------------: | -------: |
| -22 | **2.44 MB/s** | 2.17 MB/s | 1524 MB/s | **1628 MB/s** | 24.67 |
| -18 | **4.95 MB/s** | 3.97 MB/s | 1804 MB/s | **1868 MB/s** | 25.15 |
| -15 | **8.71 MB/s** | 8.15 MB/s | 2024 MB/s | **2115 MB/s** | 26.83 |
| -11 | **44.6 MB/s** | 42.5 MB/s | 1975 MB/s | **2059 MB/s** | 27.35 |
| -8 | 102 MB/s | **103 MB/s** | 1941 MB/s | **2043 MB/s** | 28.17 |
| -5 | 205 MB/s | **210 MB/s** | 1806 MB/s | **1872 MB/s** | 29.60 |
| -3 | **379 MB/s** | 375 MB/s | 1812 MB/s | **1896 MB/s** | 31.20 |
| -2 | 536 MB/s | **542 MB/s** | 1872 MB/s | **1977 MB/s** | 32.70 |
| -1 | 640 MB/s | **654 MB/s** | 2039 MB/s | **2132 MB/s** | 34.53 |
| --fast=1 | 718 MB/s | **723 MB/s** | 2678 MB/s | **2712 MB/s** | 41.01 |
| --fast=3 | **819 MB/s** | 817 MB/s | 2862 MB/s | **2868 MB/s** | 44.63 |
| --fast=5 | 886 MB/s | **890 MB/s** | **3062 MB/s** | 3044 MB/s | 48.61 |

**Summary:** the output is byte-identical at every level. Speeds are the fastest
of three rounds, relative to zstd.

| Operation | Levels | mzstd speed |
| --- | --- | --- |
| Compress | 11, 15, 18, 22 | 4.9-24.7% faster |
| Compress | `--fast=3`, `--fast=5`, `--fast=1`, 3, 8 | within about 1% |
| Compress | 1, 2, 5 | 1.1-2.4% slower |
| Decompress | `--fast=5`, `--fast=3` | the same as zstd |
| Decompress | `--fast=1` | 1.3% slower |
| Decompress | from 1 up | 3.4-6.4% slower |

Compression from level 5 up moves by up to 33 points between rounds on this
shared host.

The same rounds also measured 0.2.13. Relative to zstd, 0.2.14 changed as follows:

- Decompression at the `--fast` levels went from 0.92-0.93 to 0.99-1.01. At
  levels 1 to 3 it gained 1.2-1.7 points.
- Compression gained 3.7-4.4 points at the `--fast` levels and 1.6-3.7 points at
  levels 1 to 3.

lzbench compresses the whole archive as one frame, so it measures large-input
throughput. The medians above also give weight to empty and tiny inputs, where
mzstd is much faster.

</details>

#### TurboBench
The results are in the [TurboBench repository](https://github.com/powturbo/TurboBench).

## Compatibility

Single-threaded compression is byte-identical to zstd **1.6.0**. One-shot calls match
`ZSTD_compress2`. Sessions match `ZSTD_compressStream2` driven with the same
chunks, output capacities, flushes and pledged size. Parallel compression writes
valid, deterministic Zstandard frames, but not the bytes of zstd's multithreaded
mode. [Compatibility and validation][validation] states each claim with its oracle.

Framed containers (`features = ["framed"]`) contain only Zstandard frames.
`zstd -d` prints the visible resources concatenated. Everything else is in skippable
frames. The last frame is a seek table in zstd's `contrib/seekable_format`
layout. [architecture/framing.md](architecture/framing.md) specifies the format.

mzstd does not support:

- External sequence producers
- Legacy (v0.x) frames
- Byte identity with zstd's multithreaded mode

## Verification

- **Differential tests** against zstd 1.6.0, which `zstd-ffi` builds from the
  vendored submodule. They cover:
  - every level on a standard corpus
  - thousands of random advanced-parameter configurations
  - streaming schedules with flushes and wrapped windows
  - LDM and short destinations
  - a build mode that forces index overflow correction on both sides
- **Decoder tests:** reference frames through every entry point, upstream's
  golden vectors, truncation and bit-flip corruption, and limits.
- **AFL++ targets** in `fuzz/afl`. The encoder targets are differential, output
  capacity, sessions, lifecycle, parallel and parameter parsing. The decoder
  targets are raw input against the reference decoder, chunked sessions, and
  reference-written frames. ClusterFuzzLite runs the same targets under
  libFuzzer and AddressSanitizer, daily and on pull requests that touch code.
- **Memory checks** on every release tag. Miri runs over the code that reaches
  `unsafe` in dependencies: the `fearless_simd` vector kernels and `borrowed-buf`
  uninitialized output. AddressSanitizer runs over the integration tests.
- **100% function coverage**, checked with `cargo llvm-cov`.
- **[Formal verification](architecture/formal-verification.md)** in Lean 4 of
  parts of the format against RFC 8878 itself, not the C library. Charon and
  Aeneas translate the Rust code. Machine-checked proofs then show that:
  - the frame and block headers and `Number_of_Sequences` follow the RFC
  - the length and offset code tables and the default distributions follow the RFC
  - the repeat offset update and the FSE state transitions follow the RFC
  - the encoder and the decoder agree on all of these parts
  - the translated code cannot panic or overflow on the inputs that the proofs
    cover

[`architecture/`](architecture/README.md) describes how the code is organized
and verified.

## Cargo features

The default features are `std`, `compression`, and `decompression`. Disable the
default features to select one codec or to build for `no_std` with `alloc`:

```toml
[dependencies]
mzstd = { version = "0.2", default-features = false, features = ["no_std", "decompression"] }
```

`framed` enables seekable containers of resources and metadata. See
[Cargo features][features] for every feature and what `no_std` excludes.

## Documentation

| If you want to | Read |
| --- | --- |
| Build a first round trip | [Getting started][start] |
| Find the right entry point | [Choose your API][guide] |
| Tune the level, parameters, or features | [Configuration and features][configuration] |
| Control allocations | [Buffers and memory reuse][memory] |
| Decode untrusted input | [Decompression and limits][decoder-guide] |
| Stream with readers, writers, or sessions | [Streaming and completion][streaming] |
| Use several cores | [Parallel compression][parallel] |
| Use dictionaries or magicless frames | [Dictionaries and extended formats][dictionaries] |
| Package several resources | [Framing containers][frames] |
| Look up a type or method | [API reference on docs.rs][api] |
| Understand the implementation | [Architecture][architecture] |

The same pages live in [`docs/`](docs/README.md) and
[`architecture/`](architecture/README.md) in this repository.

## Contributing

Bug reports, differential test cases, fuzz findings and pull requests are
welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the checks that a change
must pass. Follow the [Code of Conduct](CODE_OF_CONDUCT.md). If compression
output differs from zstd 1.6.0, open an issue with the
[Output differs from zstd][mismatch] template.

Report security vulnerabilities privately, as [SECURITY.md](SECURITY.md)
describes. Do not report them as public issues.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or
  <https://opensource.org/licenses/MIT>)

at your option. The encoder is a port of zstd, used under its BSD license.
See [NOTICE](NOTICE).

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in this work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.

[crate]: https://crates.io/crates/mzstd
[api]: https://docs.rs/mzstd
[ci]: https://github.com/M-Compressors/mzstd/actions/workflows/ci.yml
[mismatch]: https://github.com/M-Compressors/mzstd/issues/new?template=output_mismatch.yml
[benchmarks]: ./docs/benchmarks/README.md
[bench-levels]: ./docs/benchmarks/encoders/README.md
[bench-csv]: ./docs/benchmarks/encoder-comparison.csv
[bench-chart]: ./docs/benchmarks/encoders/charts/overview.svg
[benchmarking]: ./docs/benchmarking.md
[decoder-benchmarks]: ./docs/benchmarks/decoders/README.md
[decoder-bench-csv]: ./docs/benchmarks/decoder-comparison.csv
[decoder-bench-chart]: ./docs/benchmarks/decoders/charts/overview.svg
[decoder-bench-report]: ./docs/benchmarks/decoder-comparison.md
[lzbench-commit]: https://github.com/inikep/lzbench/tree/a6fa8aa758932a02841c0cc68c07e5abf8870951
[lzbench-run]: ./docs/benchmarks/lzbench-2026-11-12.md
[site]: https://m-compressors.github.io/mzstd/
[start]: https://m-compressors.github.io/mzstd/docs/getting-started.html
[guide]: https://m-compressors.github.io/mzstd/docs/
[examples]: https://m-compressors.github.io/mzstd/docs/examples/
[configuration]: https://m-compressors.github.io/mzstd/docs/configuration.html
[features]: https://m-compressors.github.io/mzstd/docs/configuration.html#cargo-features
[memory]: https://m-compressors.github.io/mzstd/docs/memory.html
[decoder-guide]: https://m-compressors.github.io/mzstd/docs/decompression.html
[streaming]: https://m-compressors.github.io/mzstd/docs/streaming.html
[io]: https://m-compressors.github.io/mzstd/docs/io.html
[sans-io-enc]: https://m-compressors.github.io/mzstd/docs/sans-io-compression.html
[sans-io-dec]: https://m-compressors.github.io/mzstd/docs/sans-io-decompression.html
[parallel]: https://m-compressors.github.io/mzstd/docs/parallel.html
[frames]: https://m-compressors.github.io/mzstd/docs/frames.html
[dictionaries]: https://m-compressors.github.io/mzstd/docs/dictionaries.html
[validation]: https://m-compressors.github.io/mzstd/docs/correctness.html
[architecture]: https://m-compressors.github.io/mzstd/architecture/
