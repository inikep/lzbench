# krapfli-verified

Small building blocks of the krapfli Brotli encoder, written so that they can
be formally verified with [Anneal](https://github.com/google/anneal) and Lean 4.
The crate has no dependencies, is `#![no_std]` and `#![forbid(unsafe_code)]`,
and `krapfli` depends on it: the three Anneal-verified functions and most of
the Lean-modeled ones run on krapfli's decode and serialize paths (section 13
of `docs/development/VERIFICATION.md` lists every call site and the functions that are not
used). `tests/cross_check.rs` checks the functions against krapfli (a
dev-dependency) exhaustively where the input space is small and with proptest
elsewhere; where krapfli now calls the verified function, that comparison is
with itself, and the independent oracles are listed in the same section.

Changing a function here changes krapfli's behavior. Do not edit the
Anneal-verified functions (`distance::update_cache`,
`distance::resolve_short_code`, `bits::peek_bits`) without regenerating their
proofs: each proof restates the compiled code.

| Module | Functions | krapfli counterpart |
| --- | --- | --- |
| `bits` | `write_bits`, `refill_byte`, `peek_bits`, `consume_bits` | `BitWriter`, `BitReader` |
| `distance` | `resolve_short_code`, `update_cache` | `DistanceCache` |
| `context` | `literal_context_id` | `literal_context` |
| `kraft` | `kraft_sum`, `is_complete_code` | `prefix::kraft_sum`, `prefix::is_valid_code` |
| `tables` | `*_encode`, `*_decode` for insert lengths, copy lengths, block counts | `tables::{INSERT_LENGTH, COPY_LENGTH, BLOCK_LENGTH, find_code}` |

What is proven about each function, and at which level, is in the status table
of `docs/development/VERIFICATION.md` at the repository root. The proofs live in
`verification/proofs/`.

## Writing code for this crate

Anneal accepts a subset of Rust. Functions here take and return plain integers,
`bool`, fixed-size arrays, slices, and tuples; they report bad input through a
returned flag or sentinel instead of panicking; and they avoid trait calls
(`From`, `TryFrom`, iterator adapters, `slice::get`), closures, and generics.
A loop is a `while` with an explicit index.

## Lint deviations

`Cargo.toml` cannot use `[lints] workspace = true`, so it replicates every
workspace lint verbatim except for the deviations below, each forced by
Anneal's accepted subset. Keep the two lists in sync when the workspace lints
change.

1. **`clippy::indexing_slicing` is allowed** (crate-wide, only in this crate).
   Anneal refuses `slice::get`, so lookups use `xs[i]`. Every indexing site
   must be covered by an Anneal no-panic proof or be listed in the TODO table
   below. No indexing site is covered by an Anneal proof yet: the three
   Anneal-verified functions (`update_cache`, `resolve_short_code`,
   `peek_bits`) do not index.
2. **`clippy::as_conversions`, `cast_lossless`, `cast_possible_truncation` are
   allowed.** Anneal refuses `From`/`TryFrom` trait calls, so integer
   conversions use `as`. Every cast in the crate is lossless: `u8 as usize`,
   `u8 as u64`, `u32 as i64`, `u32 as usize` (after the `code < NUM_*_CODES`
   check), the constants `NUM_*_CODES as u32` (24 and 26), and a `usize`
   table index below 26 as `u32`.
3. **`clippy::arithmetic_side_effects` is allowed.** Arithmetic uses plain
   operators. Anneal verifies with `overflow_checks = true`, where every `+`,
   `-`, `<<` is an `Assert` that a proof must show can never fire (the three
   Anneal proofs do this); `checked_*` and `wrapping_*` are core library calls
   that Anneal models only partially. The workspace release profile keeps
   `overflow-checks = true`, so an arithmetic bug panics instead of wrapping.

### Indexing sites not yet covered by an Anneal no-panic proof (TODO)

Each site is bounded by the code itself (argument in parentheses) and is
exercised by the exhaustive or property tests, but none is machine-checked
against the compiled Rust yet. The plain Lean models in
`verification/proofs/*/Model.lean` cover the algorithms, not these sites.

| Site | Why it cannot go out of bounds |
| --- | --- |
| `kraft.rs` `kraft_sum`: `lengths[i]` | loop condition `i < lengths.len()` |
| `kraft.rs` `is_complete_code`: `lengths[i]` | loop condition `i < lengths.len()` |
| `context.rs` `literal_context_id`: `LUT0[p1 as usize]`, `LUT1[p2 as usize]`, `LUT2[p1 as usize]`, `LUT2[p2 as usize]` | `u8` index into a 256-entry table |
| `tables.rs` `*_encode`: `*_BASE[code]`, `*_EXTRA[code]` | `code` starts at `len - 1` and only decreases while `code > 0` |
| `tables.rs` `copy_length_encode`, `block_count_encode`: `*_BASE[0]` | constant index into a nonempty table |
| `tables.rs` `*_decode`: `*_EXTRA[c]`, `*_BASE[c]` | early return unless `code < NUM_*_CODES` |

Why these are still TODO: Anneal's bundled symbolic executor does not support
dynamic indexing into a local or constant array (the context tables), and the
loops in `kraft.rs` and `tables.rs` need hand-written loop invariants in Anneal's
MIR semantics, which cost hundreds of Lean lines per loop. See
`docs/development/VERIFICATION.md` for the measured cost and the recommendation.
