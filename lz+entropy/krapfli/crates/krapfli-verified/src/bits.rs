// SPDX-License-Identifier: MIT
//! Bit accumulator arithmetic for least-significant-bit-first bit I/O
//! (RFC 7932 section 1.5.1).
//!
//! The state of a bit writer or reader is passed explicitly as an
//! accumulator `acc` and a bit count `n_acc`, with the invariant
//! `acc < 2^n_acc`. The bit string represented by the state is the low
//! `n_acc` bits of `acc`, least significant bit first. Functions return their
//! new state instead of mutating, and report broken preconditions through a
//! `bool` instead of panicking.

/// Largest number of bits [`write_bits`] appends at once.
pub const MAX_WRITE_BITS: u32 = 56;
/// Largest number of bits [`peek_bits`] and [`consume_bits`] handle at once.
pub const MAX_READ_BITS: u32 = 32;

/// Result of [`write_bits`]: `(ok, out, n_out, acc, n_acc)`.
///
/// `out` holds `n_out` completed bytes packed little-endian (byte `k` is
/// `(out >> (8 * k)) as u8`); `acc`/`n_acc` is the new pending state.
pub type WriteResult = (bool, u64, u32, u64, u32);

/// Appends the low `n_bits` bits of `bits` to a writer accumulator and
/// extracts every completed byte.
///
/// Preconditions, checked at entry: `n_acc <= 7`, `acc < 2^n_acc`,
/// `n_bits <= 56`, and `bits < 2^n_bits`. If any fails the result is
/// `(false, 0, 0, acc, n_acc)` (nothing written).
///
/// On success, with `c = acc + bits * 2^n_acc` and `t = n_acc + n_bits`:
/// `n_out = t / 8`, the new `n_acc` is `t % 8`, `out = c mod 2^(8 * n_out)`,
/// and the new `acc = c >> (8 * n_out)`. Hence the completed bytes followed by
/// the new pending bits are exactly the old pending bits followed by the new
/// bits (value preservation), and the invariant `acc < 2^n_acc <= 2^7` holds
/// again. Since `t <= 63`, no shift or addition can overflow.
#[must_use]
pub fn write_bits(acc: u64, n_acc: u32, n_bits: u32, bits: u64) -> WriteResult {
    if n_acc > 7 || n_bits > MAX_WRITE_BITS {
        return (false, 0, 0, acc, n_acc);
    }
    if (acc >> n_acc) != 0 || (bits >> n_bits) != 0 {
        return (false, 0, 0, acc, n_acc);
    }
    let combined = acc | (bits << n_acc);
    let total = n_acc + n_bits;
    let n_out = total / 8;
    let out_bits = 8 * n_out;
    let out = combined & ((1u64 << out_bits) - 1);
    (true, out, n_out, combined >> out_bits, total % 8)
}

/// Loads one input byte above the pending bits of a reader accumulator.
///
/// Preconditions, checked at entry: `n_acc <= 56` and `acc < 2^n_acc`. If one
/// fails the result is `(false, acc, n_acc)`. On success the result is
/// `(true, acc + byte * 2^n_acc, n_acc + 8)`: the byte's bits follow the
/// pending bits, and the invariant holds again.
#[must_use]
pub fn refill_byte(acc: u64, n_acc: u32, byte: u8) -> (bool, u64, u32) {
    if n_acc > 56 {
        return (false, acc, n_acc);
    }
    if (acc >> n_acc) != 0 {
        return (false, acc, n_acc);
    }
    (true, acc | ((byte as u64) << n_acc), n_acc + 8)
}

/// The next `n` bits of a reader accumulator as an integer, without
/// consuming them: `acc mod 2^n`. Returns `0` if `n > 32`.
#[must_use]
pub fn peek_bits(acc: u64, n: u32) -> u64 {
    if n > MAX_READ_BITS {
        return 0;
    }
    acc & ((1u64 << n) - 1)
}

/// Consumes `n` bits from a reader accumulator.
///
/// Preconditions, checked at entry: `n <= 32` and `n <= n_acc <= 64`. If one
/// fails the result is `(false, acc, n_acc)`. On success the result is
/// `(true, acc >> n, n_acc - n)`, so that
/// `acc = peek_bits(acc, n) + (acc >> n) * 2^n` (value preservation).
#[must_use]
pub fn consume_bits(acc: u64, n_acc: u32, n: u32) -> (bool, u64, u32) {
    if n > MAX_READ_BITS || n > n_acc || n_acc > 64 {
        return (false, acc, n_acc);
    }
    (true, acc >> n, n_acc - n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_examples() {
        assert_eq!(write_bits(0b1, 1, 3, 0b101), (true, 0, 0, 0b1011, 4));
        assert_eq!(write_bits(0b1011, 4, 4, 0b1111), (true, 0xFB, 1, 0, 0));
        assert_eq!(
            write_bits(0x7F, 7, 56, (1 << 56) - 1),
            (true, (1 << 56) - 1, 7, 0x7F, 7)
        );
        assert!(!write_bits(0, 8, 1, 0).0);
        assert!(!write_bits(0, 0, 57, 0).0);
        assert!(!write_bits(0b10, 1, 1, 0).0);
        assert!(!write_bits(0, 0, 2, 0b100).0);
    }

    #[test]
    fn read_examples() {
        assert_eq!(refill_byte(0b101, 3, 0xFF), (true, 0x7FD, 11));
        assert!(!refill_byte(0, 57, 0).0);
        assert!(!refill_byte(0b1000, 3, 0).0);
        assert_eq!(peek_bits(0x7FD, 4), 0xD);
        assert_eq!(peek_bits(0x7FD, 33), 0);
        assert_eq!(consume_bits(0x7FD, 11, 4), (true, 0x7F, 7));
        assert!(!consume_bits(0x7FD, 3, 4).0);
        assert!(!consume_bits(0, 64, 33).0);
        assert_eq!(
            consume_bits(u64::MAX, 64, 32),
            (true, u64::from(u32::MAX), 32)
        );
    }
}
