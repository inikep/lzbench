//! Turns the records that the lanes leave into output.
//!
//! A lane finds out where symbols are, but not where their output goes, or what was written before. So for every step it
//! only leaves a record:
//! - `entry`: the litlen entry (see `tables.rs`)
//! - `rest`: the next 32 bits of the input after what the entry uses, so from the offset code on
//!
//! Except on x86-64 (see [`HAS_X`]), a record has three parts:
//! - `entry`: the same
//! - `rest`: 32 bits of the input from the start of the step on
//! - `x`: what [`offset_x`] says about the offset, but in bits 0–7 are the bits of the whole step. So the shifts that get the
//!   offset's extra bits out of `rest` are the same.
//!
//! If there is no offset, but the code of another literal in the bits behind the entry, the step has taken that one, too. `x`,
//! or the table `offset_x`, says so.
//!
//! If the tables can't resolve a step, `store.rs` finishes it, with a record for each symbol. The entry says how many bits that uses, up to
//! 48. With `x`, that has the offset and no extra bits, and `rest` is 0. Without, bits 9–12 of the entry are 0, and:
//! - a literal is a match of no bytes: the entry has `LONG` instead of `NO_OFFSET`.
//! - a match has `SPECIAL | LONG`, the length - 3, and in bits 16–31 of `rest` the offset - 1.
//! - the end of the block is the same as in the table, and no valid code [`UNKNOWN`]` | 1`.
use super::single::Output;
use super::store::{GROUP, PARTS, SIZE, STRIDE, step_bits};
use super::tables::*;
use crate::common::*;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
mod groups;
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
mod neon;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
    ))
))]
mod plain;
#[cfg(test)]
mod simple;
#[cfg(test)]
mod tests;

/// What the versions with SIMD instructions work on. If the output is smaller than this, they need a copy of it in such a buffer.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
))]
pub(super) use groups::Window;
/// The plain code can work on any output.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
)))]
pub(super) type Window = [u8; 0];

/// The records of steps that follow each other
pub(super) struct Records<'a> {
    /// All records of the round (see `Store`)
    pub(super) all: &'a mut [u32; SIZE],
    /// Which ones it is about: a multiple of [`GROUP`]
    pub(super) from: usize,
    pub(super) to: usize,
}

impl Records<'_> {
    /// The parts of a group that begins with this one. (The compiler knows how far it is from one part to the next one, so there is only
    /// one address to find out.)
    #[inline(always)]
    pub(super) fn group(&mut self, from: usize) -> [&mut [u32; GROUP]; PARTS] {
        let parts: &mut [u32; (PARTS - 1) * STRIDE + GROUP] = chunk_mut(self.all, from);
        let mut parts = parts.chunks_mut(STRIDE);
        core::array::from_fn(|_| parts.next().unwrap().first_chunk_mut().unwrap())
    }
}

/// Gives these records their usual form if their entry is [`OPEN`]: with the whole length, and the bits of the step. The tables say these
/// for the others.
#[inline(always)]
fn complete<const G: usize>(t: &Large, group: [&mut [u32; G]; PARTS]) {
    for i in 0..G {
        no_unrolling();
        let e = group[0][i];
        if e & OPEN != 0 {
            let rest = group[1][i];
            // The missing extra bits of the length come first behind the entry.
            let (missing, known) = (e >> 16 & 7, e >> 19 & 7);
            let behind = if HAS_X { rest >> LITLEN_BITS } else { rest };
            let more = behind % (1 << missing) << known;
            let bits = step_bits(t, [e, rest, group[PARTS - 1][i]]);
            group[0][i] = (e & 0xff << 24) + (more << 24) | SPECIAL | bits;
            if !HAS_X {
                group[1][i] = rest >> missing;
            }
        }
    }
}

/// Writes the output of the records. Returns how many of them are done: all, or those up to one that is the end of the block or invalid,
/// or that there may be no room for. Something behind the end of the output can change, too. For the versions with SIMD instructions, the
/// buffer has at least the size of [`Window`].
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(super) fn replay(cpu: crate::cpu::Avx2, t: &Large, rows: &Rows, records: Records, out: &mut Output) -> usize {
    avx2::replay(cpu, t, rows, records, out)
}
#[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
pub(super) fn replay(cpu: crate::cpu::Neon, t: &Large, rows: &Rows, records: Records, out: &mut Output) -> usize {
    neon::replay(cpu, t, rows, records, out)
}
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little", target_feature = "neon")
)))]
pub(super) fn replay(_: super::lanes_plain::AnyCpu, t: &Large, _: &Rows, records: Records, out: &mut Output) -> usize {
    plain::replay(t, records, out)
}
