# krapfli

[![ci](https://github.com/ymeadows/krapfli/actions/workflows/ci.yml/badge.svg)](https://github.com/ymeadows/krapfli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

krapfli is an ultra-high-effort Brotli encoder written in Rust. It spends far more CPU time
than `brotli -q 11` to produce a smaller file, and its output is a standard RFC 7932 stream
that every existing Brotli decoder (browsers, `brotli -d`, Node, CDNs) reads unchanged. The
idea is the one behind Zopfli for Deflate, although the gain here is smaller because Brotli's
own top quality level is already strong: expect web assets about 2% to 2.5% smaller at the
median, for roughly 4 to 10 times the compression CPU. Decompression speed does not change.

It is meant for assets that are compressed once and served many times: fonts, JavaScript and
CSS bundles, WebAssembly, static JSON.

## Status

Experimental. The encoder works, is deterministic, and has never produced a stream larger
than stock `brotli -q 11` in any benchmark run. See [Results](#results) for measured savings
and [Limitations](#limitations) for what is not done.

## How it works

1. `krapfli-seed`, a safe Rust encoder whose output is byte-identical to the Google C encoder
   v1.2.1 at qualities 10 and 11, produces quality 11 streams at one or more window sizes (and
   a quality 10 stream at higher effort). These are the seeds. It is adopted from mbrotli and
   pruned to what the seeds need; the C encoder itself is vendored only as the oracle that
   tests and fuzzing compare it with.
2. Each seed is parsed into an intermediate representation of the Brotli format: meta-blocks,
   insert-and-copy commands, block splits, context maps, and prefix codes.
3. Optimizers rewrite that representation. Every decision is scored in exact serialized bits,
   not estimated entropy:
   - an optimal LZ77 reparse (forward dynamic program over literals, copies, distance cache
     states, and static dictionary references),
   - a block-split, context-map, context-mode, and distance-parameter search,
   - meta-block merging and splitting, and window size reduction,
   - a header-aware prefix code search at serialization time.
4. Each candidate is decoded by krapfli's own Rust decoder and compared with the input
   before it can be chosen. The smallest verified candidate is written. If nothing beats the seed, the
   seed is written, which is why the output is never larger than the baseline.

The design decision and the experiments behind it are recorded in `docs/development/EXPERIMENTS.md`.

## Install

| With | Command |
| --- | --- |
| Homebrew (macOS, Linux) | `brew install ymeadows/tap/krapfli` |
| npm | `npm install --save-dev krapfli`, or `npx krapfli` to run it once |
| Python | `pipx install krapfli`, or `uvx krapfli` to run it once |
| Cargo | `cargo install --locked krapfli-cli`, or `cargo binstall krapfli-cli` for a prebuilt binary |
| Container | `docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" ghcr.io/ymeadows/krapfli app.js` |
| mise | `mise use github:ymeadows/krapfli` |
| Debian, Ubuntu | download the `.deb` from the [latest release](https://github.com/ymeadows/krapfli/releases/latest), then `sudo apt install ./krapfli_*.deb` |
| Fedora, RHEL | download the `.rpm`, then `sudo dnf install ./krapfli-*.rpm` |
| Alpine | download the `.apk`, then `sudo apk add --allow-untrusted ./krapfli_*.apk` |

All of these except `cargo install`, which compiles from source and needs Rust 1.95 or later,
install the same prebuilt binary for x86-64 or arm64. The Linux binary is static, so it runs on
any distribution. The archives on the release page hold the same binary.

Every file of a release from 0.1.1 on has signed SLSA Build Level 3 provenance. To check that
a download was built from this repository:

```sh
gh attestation verify krapfli-*.tar.gz --repo ymeadows/krapfli \
  --signer-workflow ymeadows/krapfli/.github/workflows/build.yml
```

To build from a checkout:

```sh
cargo build --release -p krapfli-cli
./target/release/krapfli --help
```

Linux and macOS are supported and tested. Windows is not supported yet: it has never been
built or tested, and Windows support is a planned future item. Until then, use WSL.

## Usage

```sh
krapfli app.js                      # writes app.js.br at the default effort (5)
krapfli app.js style.css            # several files, compressed in parallel
krapfli -r --if-smaller dist        # every file under dist; skip files that would not shrink
krapfli --effort 1 -o out.br app.js # fastest preset, chosen output name
krapfli --effort 10 app.js          # about 3x slower, slightly smaller
krapfli --recompress -o new.br old.br   # shrink an existing Brotli stream
krapfli -c app.js > app.js.br       # write to standard output
krapfli --json --quiet -r dist      # one JSON object per file, for scripts and agents
```

Each file gets one line on standard error, such as
`app.js -> app.js.br  184,220 -> 41,873 bytes (77.3% smaller; 1.9% smaller than brotli -q 11)`.
Run `krapfli --help` for every option, or see [`docs/CLI.md`](docs/CLI.md) for the full
reference: options, environment variables, exit codes, the `--json` schema, and advice for
scripts and AI agents.

Useful options:

| Option | Meaning |
| --- | --- |
| `--effort N` | Presets 1, 5, 10, 100, 1000. A higher preset is never larger than a lower one. |
| `-r`, `-j N` | Walk directories; compress N files at once. Output does not depend on N. |
| `-n`, `--if-smaller`, `--min-size SIZE` | Dry run; skip files that would not shrink, or small files. |
| `--json`, `-q` | Newline-delimited JSON on standard output; errors only on standard error. |
| `--threads N` | Threads per file. Output does not depend on the thread count. |
| `--time-limit SECS` | Stop starting new work after this long and keep the best verified result. |
| `--memory-limit SZ` | Memory budget such as `512M` or `2G`. |
| `--lgwin N` | Largest window exponent to use, 10 to 24. |
| `--seed N` | Seed for randomized decisions. Output is deterministic for a given seed. |
| `--stats-json PATH` | Detailed statistics for one file, including which baselines were candidates. |

`KRAPFLI_EFFORT`, `KRAPFLI_THREADS`, `KRAPFLI_JOBS`, and `KRAPFLI_MEMORY_LIMIT` set defaults.
`krapfli --completions bash|zsh|fish` prints a completion script, and
[`docs/krapfli.1`](docs/krapfli.1) is the man page.

## Use it in a build

krapfli can compress a whole directory itself (`krapfli -r --if-smaller dist`). Build tools
drive it through small wrappers that add caching and file selection. They live in [`integrations/`](integrations/) and are documented in
[`docs/integrations/`](docs/integrations/README.md):

| Tool | How |
| --- | --- |
| Vite, and frameworks built on it (Astro, SvelteKit, and others) | `vite-plugin-krapfli` |
| Rollup | the same plugin |
| webpack, Next.js static export | `krapfli-webpack-plugin` |
| esbuild, shell scripts, Makefiles, CI | the `krapfli-dir` command, or `find` with `xargs` |
| Node.js scripts | the `krapfli` npm package |

[`docs/integrations/serving.md`](docs/integrations/serving.md) covers
how to serve the `.br` files from nginx, Caddy, Apache, and object storage.

## Guarantees

As printed by `krapfli --help`:

- The output decodes to the input.
- The output is never larger than stock `brotli -q 11`. With `--recompress`, it is never
  larger than the input stream.
- From effort 2 the output is also never larger than the reference library default
  (quality 11, window 22).
- Output is deterministic for a given `--seed` and independent of `--threads`, except under
  `--time-limit`.
- An interrupted run never leaves a partial output file.

## Results

### Real web assets

The most relevant measurement is on 1,986 files that sites actually serve (385 MB of JavaScript,
CSS, JSON, HTML, SVG, WebAssembly, source maps, and fonts from 414 npm packages and documentation
archives), against stock `brotli -q 11`:

| Effort | Aggregate saving | Median saving | CPU cost (sum) | CPU cost (geometric mean) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.22% | 2.03% | 3.5x | 5.2x |
| 5 (default) | 2.86% | 2.47% | 9.3x | 11.4x |
| 10 | 3.38% | 2.68% | 41.7x | 35.7x |

Every file was strictly smaller than stock, and none failed. Savings come from all 1,982 compared
files at efforts 1 and 5; CPU cost and the effort 10 row come from a 302-file random sample timed
on a quiet machine. By type at effort 5, the median saving is 5.4% for SVG, 3.5% for WebAssembly,
3.3% for JSON, 2.5% for CSS, 2.0% for JavaScript, and 1.9% for HTML. Files under 4 KB gain 4.1%.
Details are in [`bench/reports/WEB.md`](bench/reports/WEB.md).

### Classic compression corpora

Measured against stock `brotli -q 11` (v1.2.1) on an Apple Silicon laptop. "Dev" is a
105-file development corpus (the 100 MB `enwik8` is excluded). "Held-out" is a separate set
of 72 files; see the caveats below for how clean that separation is. Savings are relative to
the stock output size. CPU cost is user plus system time summed over files, relative to
stock `brotli -q 11`. The geometric mean of per-file CPU ratios is lower: about 4x, 10x, and 32x.

| Split | Effort | Aggregate saving | Median saving | CPU cost |
| --- | ---: | ---: | ---: | ---: |
| Dev, all files | 1 | 2.43% | 1.54% | 4.5x |
| Dev, all files | 5 | 3.20% | 1.99% | 12.2x |
| Dev, files up to 4 MiB | 10 | 2.74% | 2.31% | 42.6x |
| Held-out, all files | 1 | 2.80% | 1.42% | 4.3x |
| Held-out, all files | 5 | 3.86% | 1.82% | 11.9x |
| Held-out, files up to 4 MiB | 10 | 7.46% | 1.94% | 40.7x |

These numbers are from experiment E-007 in `docs/development/EXPERIMENTS.md`. In those runs there were zero
failures, zero files larger than stock, and no file grew when the effort was raised. The
held-out aggregate at effort 10 is dominated by one synthetic file (`counter-u32-1m`); without it
the aggregate is 1.96%. The median is the better summary. Effort 5 is the best trade for most uses: effort 10 adds a
few tenths of a point of median at most, for more than three times the CPU.

Caveats found by the adversarial audit in `docs/AUDIT_FINAL.md`:

- The held-out set is not fully clean. One held-out file is a byte-for-byte duplicate of a
  dev file, and 23 held-out files appeared in early tuning runs. Without those 24 files the
  held-out medians were 1.40%, 1.76%, and 1.92% at efforts 1, 5, and 10 in the audit's
  recomputation (against 1.42%, 1.82%, and 1.98% for the full set in that run).
- Effort 10 was not benchmarked on files above 4 MiB, and efforts 100 and 1000 have no
  corpus-wide measurements (`docs/development/EXPERIMENTS.md` E-004 has per-file gains only).
- Large inputs are slow and memory hungry. At effort 5 a 51 MB file took about 15 minutes and
  1.2 GB. At effort 10 a 1.4 MB WebAssembly file took about 4 minutes. Median peak memory is
  3 to 5 times that of stock `brotli -q 11`.

The original goal was a 3% median saving. The measured ceiling for this architecture is
about 2.2% to 2.4% median (E-004 and E-005), because Brotli's quality 11 encoder is already
close to the best that the format allows for a fixed set of matches. Savings vary by file
type: some structured files gain more than 5%, and already-dense files gain well under 1%.

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/krapfli` | Core library: bit reader and writer, decoder, intermediate representation, serializer, prefix codes. |
| `crates/krapfli-lz` | Match finding, including static dictionary matches. |
| `crates/krapfli-opt` | Optimizers: parse, entropy, meta-block, effort tiers, budgets. |
| `crates/krapfli-encoder` | The compression pipeline: seeds, optimization, verification. |
| `crates/krapfli-cli` | The `krapfli` command. |
| `crates/krapfli-ffi` | C interface to the pipeline and the decoder (`include/krapfli.h`). Uses `unsafe` for the caller's pointers. |
| `crates/krapfli-seed` | The seed encoder: safe Rust, quality 10 and 11, byte-identical to the Google C encoder v1.2.1. Adopted from mbrotli; see its `PROVENANCE.md`. |
| `crates/krapfli-cref` | Safe wrapper around the unmodified Google C encoder: the oracle for tests, fuzzing, and benchmarks, and the seed encoder only with the `cref` feature. Uses `unsafe` to call C. |
| `crates/krapfli-verified` | Small functions proven correct in Lean through Anneal. |
| `verification/` | Lean specifications, proofs, and the container script that checks them. |
| `fuzz/` | libFuzzer targets. |
| `bench/` | Benchmark harness, encoder definitions, results. |
| `scripts/` | Quality gate (`check.sh`), coverage, mutation, and upstream fetch scripts. |
| `integrations/` | npm packages for build tools: Node API, Vite plugin, webpack plugin. |
| `docs/` | Command reference, integration guides, quality reports, and design history (`docs/development/`). |

## Safety and verification

- Every crate except `krapfli-cref` and `krapfli-ffi` is `#![forbid(unsafe_code)]`. The default release binary
  contains no C code: `krapfli-cref` is a dev-dependency, and the seeds come from `krapfli-seed`.
- Lints deny indexing, unchecked arithmetic, `as` conversions, `unwrap`, `expect`, and panics.
  Allocation of attacker-influenced sizes is fallible and bounded by explicit limits. This
  holds for `krapfli-seed`, the adopted encoder, too (since December 16, 2026), with a few
  local exceptions that each carry a reason (`crates/krapfli-seed/PROVENANCE.md`). Where its
  original code would have panicked, it now does the nearest harmless thing, and krapfli
  decodes every candidate stream and compares it with the input, so a wrong seed stream is
  rejected (`docs/development/SEED_ENCODER_AUDIT.md`).
- `krapfli-seed` is compared byte for byte with the C encoder on every seed configuration
  krapfli uses: generated inputs, the conformance files, 456 corpus files (61,944 encodings,
  all identical), and a differential fuzz target.
- The decoder that verifies candidates is a separate module from the serializer. Tests and
  fuzzing also cross-check output against the C reference decoder, and a CLI test decodes
  krapfli output with every external decoder it finds (reference binary, Homebrew `brotli`,
  Node).
- Browser check (manual, December 12, 2026): four effort 5 outputs (text, JavaScript, CSS,
  JSON) served over HTTP with `Content-Encoding: br` were fetched in headless Chrome 158, and
  the SHA-256 of each decoded body matched the original file.
- Three functions on the decode path (`update_cache`, `resolve_short_code`, `peek_bits`) are
  proven with Anneal and Lean against compiler output captured from their Rust source on
  Linux. The receipts are marked experimental, and correspondence between that output and
  the shipped binary is not proven. See `docs/development/VERIFICATION.md`.
- `docs/development/SECURITY_ANALYSIS.md` reviews recent Brotli vulnerabilities and how each class is ruled
  out here. `SECURITY.md` describes how to report a problem.

## Development

```sh
scripts/check.sh                 # full quality gate
ONLY="fmt clippy" scripts/check.sh
KRAPFLI_REF_FILTER=alice cargo test --release --workspace   # quick test run
cargo test --release --workspace                            # full reference matrix
scripts/fetch_upstream.sh        # fetch and build the reference CLI for benchmarks
```

Requirements, quality thresholds, and their current status are in `docs/development/PROJECT_REQUIREMENTS.md`
and `docs/QUALITY_BASELINE.md`.

## Limitations

- The 3% median target is not met. See Results.
- Test coverage is 98.2% of lines and 98.6% of functions (hosted run, December 22, 2026). The original goals of 100% of
  functions and of lines in critical modules are not met, mostly because of defensive branches
  that cannot be reached; the enforced floors are 97% and 96%.
- Effort 1 guarantees "never larger than stock `brotli -q 11`" only. It can be a few bytes
  larger than the window 22 library default, mostly on incompressible data of any size. From
  effort 2 the output is never larger than either.
- The named output file is never partial, because the result is written to a hidden temporary
  file (`.krapfli-*.tmp`) and renamed. Ctrl-C, SIGTERM, and SIGHUP remove that file. A hard kill
  (SIGKILL) or a power loss during the final write can still leave it behind.
- Peak memory is several times that of stock `brotli -q 11`. On single meta-block inputs one match
  table (up to 256 MiB) is kept and shared between optimizer passes when the memory budget allows.
- By default krapfli refuses an input file (or standard input) larger than 1 GiB, and with
  `--recompress` a Brotli stream that would decode to more than 1 GiB. `--memory-limit` can lower
  these caps but never raise them above 1 GiB.
- Without `--memory-limit` there is no overall memory cap. The 1 GiB caps bound the data, not the
  working set, which is many times larger. A tiny Brotli stream can expand to a gigabyte, so
  always pass `--memory-limit` when using `--recompress` on untrusted input.
- `--memory-limit` is enforced by charging estimated sizes before allocating, not by measuring
  the process. Allocator overhead and freed memory the system allocator keeps are not charged;
  allow about 10% of the limit for them (see "Memory limit" in `docs/CLI.md`). Under a tight
  limit the output can be larger than without one, and with `--jobs` it can depend on the
  number of jobs, since each job gets an equal share.
- Effort 10 costs about 40 times stock quality 11. The default, effort 5, is the
  better trade for most uses.
- Mutation testing covers every library crate and the CLI. In the hosted run of December 22,
  2026, 99.6% of viable mutants were caught overall and 100% in the correctness-critical
  modules. 27 mutants survive, and 274 are excluded as reviewed equivalents; see
  `docs/QUALITY_BASELINE.md` section 3.
- The lint work on `krapfli-seed` cost about 2% of CPU on English text at quality 11 (none
  measurable on random or binary input); see its `PROVENANCE.md`. Its fuzz target was rerun
  after that work with no findings.
- The seed bytes equal the C encoder built with strict floating point (`-ffp-contract=off`,
  which is also what x86-64 builds do). A C build that contracts multiply-adds (the clang and
  GCC default on arm64) rounds some cost estimates differently and, on rare inputs, produces
  a different stream.
- Windows is not supported yet. Supporting it (build, tests, CI, and a release binary) is a
  planned future item.
- The 3% median saving that the project first aimed for is not met. See decision D-002 in
  `docs/development/EXPERIMENTS.md`.

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the quality gate,
and the coding rules, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for how we work together.
Report security problems privately as described in [SECURITY.md](SECURITY.md). Changes are
listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT. Copyright (c) 2026 Y Meadows. See [LICENSE](LICENSE). Third-party code and data,
including the vendored Google Brotli encoder, are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
