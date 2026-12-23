// SPDX-License-Identifier: MIT
//! Commands: one insert-and-copy pair, with its prefix codes precomputed.
//!
//! Ports `c/enc/command.h` and `c/enc/prefix.h` of the pinned reference
//! (`google/brotli` v1.2.0, commit `028fb5a`). A command stores the codes it
//! will be written with rather than the raw lengths, because the meta-block
//! builder histograms the codes long before the bit writer sees them.

use super::distance::{DistanceParams, NUM_DISTANCE_SHORT_CODES};
use super::fast_log::log2_floor_non_zero;
use super::format::{COPY_BASE, COPY_EXTRA, INS_BASE, INS_EXTRA};
use crate::cast::{
    i8_to_i32, u8_to_u32, u16_to_u32, u16_to_usize, u32_low_u16, u32_to_u64, u32_to_usize,
    usize_low_u16, usize_low_u32,
};

/// Mask of the copy length inside [`Command::copy_len`].
const COPY_LEN_MASK: u32 = 0x1FF_FFFF;

/// Shift of the copy-length code delta inside [`Command::copy_len`].
const COPY_LEN_CODE_SHIFT: u32 = 25;

/// Mask of the distance code inside [`Command::dist_prefix`].
const DIST_CODE_MASK: u16 = 0x3FF;

/// Returns the prefix code of an insert length (`GetInsertLengthCode`).
#[inline]
pub(crate) const fn insert_length_code(insertlen: usize) -> u16 {
    // Every branch's code is below 24, so the narrowing casts keep it whole.
    if insertlen < 6 {
        usize_low_u16(insertlen)
    } else if insertlen < 130 {
        let nbits = log2_floor_non_zero(insertlen.saturating_sub(2)).saturating_sub(1);
        let high = usize_low_u32(insertlen)
            .saturating_sub(2)
            .unbounded_shr(nbits);
        u32_low_u16((nbits << 1).saturating_add(high).saturating_add(2))
    } else if insertlen < 2114 {
        u32_low_u16(log2_floor_non_zero(insertlen.saturating_sub(66)).saturating_add(10))
    } else if insertlen < 6210 {
        21
    } else if insertlen < 22594 {
        22
    } else {
        23
    }
}

/// `table[index]` in a const context, or 0 past the end.
const fn const_at(table: &[u32], index: usize) -> u32 {
    if let Some((_, [value, ..])) = table.split_at_checked(index) {
        *value
    } else {
        0
    }
}

/// `table[index] = value` in a const context; does nothing past the end.
const fn const_set_u8(table: &mut [u8], index: usize, value: u8) {
    if let Some((_, [slot, ..])) = table.split_at_mut_checked(index) {
        *slot = value;
    }
}

/// `table[index] = value` in a const context; does nothing past the end.
const fn const_set_u64(table: &mut [u64], index: usize, value: u64) {
    if let Some((_, [slot, ..])) = table.split_at_mut_checked(index) {
        *slot = value;
    }
}

/// Copy-length classes below the final unbounded code. The table removes
/// logarithms from the repeated length-pricing loop in the Zopfli search.
const COPY_LENGTH_CODES: [u8; 2118] = {
    let mut codes = [0; 2118];
    let mut length = 2;
    let mut code: usize = 0;
    while length < codes.len() {
        if length >= u32_to_usize(const_at(&COPY_BASE, code.saturating_add(1))) {
            code = code.saturating_add(1);
        }
        // `code` stays below 24, so it fits a byte.
        const_set_u8(&mut codes, length, crate::cast::low_u8(code));
        length = length.saturating_add(1);
    }
    codes
};

/// Returns the prefix code of a copy length (`GetCopyLengthCode`).
#[inline]
pub(crate) const fn copy_length_code(copylen: usize) -> u16 {
    // Both table branches stay below 24, so the narrowing keeps the value.
    if copylen < 10 {
        usize_low_u16(copylen.saturating_sub(2))
    } else if let Some((_, [code, ..])) = COPY_LENGTH_CODES.split_at_checked(copylen) {
        u16::from_le_bytes([*code, 0])
    } else {
        23
    }
}

/// Folds an insert and a copy code into one command symbol.
///
/// Mirrors `CombineLengthCodes`, magic constant included: the table in RFC 7932
/// section 5 is encoded as a shifted bit pattern rather than spelled out.
#[inline]
pub(crate) const fn combine_length_codes(
    inscode: u16,
    copycode: u16,
    use_last_distance: bool,
) -> u16 {
    let bits64 = (copycode & 0x7) | ((inscode & 0x7) << 3);
    if use_last_distance && inscode < 8 && copycode < 16 {
        if copycode < 8 { bits64 } else { bits64 | 64 }
    } else {
        // Both codes are below 24, so `offset` is at most 16 and no step
        // below can overflow or shift out of range.
        let classes =
            (u16_to_u32(copycode) >> 3).wrapping_add((u16_to_u32(inscode) >> 3).wrapping_mul(3));
        let offset = classes.wrapping_mul(2);
        let offset = (offset << 5)
            .wrapping_add(0x40)
            .wrapping_add(0x52_0D40u32.unbounded_shr(offset) & 0xC0);
        // `offset` is at most 0x2C0 for the 24 x 24 codes, so it fits u16.
        u32_low_u16(offset) | bits64
    }
}

/// Length bases and extra-bit widths indexed by the already computed symbol.
///
/// Bits 0 to 15 hold the insert base, 16 to 31 the copy base, 32 to 36 the insert
/// width and 40 to 45 the total width. All bases fit in u16. Padding the 704
/// valid symbols to a power of two removes a bounds check at the lookup.
/// Constructors and command extension keep the prefix consistent with both
/// lengths; the table reverses their existing `combine_length_codes` result.
const COMMAND_EXTRAS: [u64; 1024] = {
    let mut entries = [0; 1024];
    let mut insert = 0;
    while insert < 24 {
        let mut copy = 0;
        while copy < 24 {
            let width = const_at(&INS_EXTRA, insert).saturating_add(const_at(&COPY_EXTRA, copy));
            let fields = u32_to_u64(const_at(&INS_BASE, insert))
                | (u32_to_u64(const_at(&COPY_BASE, copy)) << 16)
                | (u32_to_u64(const_at(&INS_EXTRA, insert)) << 32)
                | (u32_to_u64(width) << 40);
            // `insert` and `copy` stay below 24, so they fit u16.
            let (ins16, copy16) = (usize_low_u16(insert), usize_low_u16(copy));
            let plain = u16_to_usize(combine_length_codes(ins16, copy16, false));
            let last = u16_to_usize(combine_length_codes(ins16, copy16, true));
            const_set_u64(&mut entries, plain, fields);
            const_set_u64(&mut entries, last, fields);
            copy = copy.saturating_add(1);
        }
        insert = insert.saturating_add(1);
    }
    entries
};

/// Returns the command symbol for an insert and copy length.
#[inline]
pub(crate) const fn length_code(insertlen: usize, copylen: usize, use_last_distance: bool) -> u16 {
    combine_length_codes(
        insert_length_code(insertlen),
        copy_length_code(copylen),
        use_last_distance,
    )
}

/// Splits an intermediate distance code into a prefix code and extra bits.
///
/// Mirrors `PrefixEncodeCopyDistance`. The returned code packs the number of
/// extra bits in its top six bits and the symbol in its low ten.
#[inline]
pub(crate) const fn prefix_encode_copy_distance(
    distance_code: usize,
    num_direct_codes: u32,
    postfix_bits: u32,
) -> (u16, u32) {
    let short_and_direct = u32_to_usize(NUM_DISTANCE_SHORT_CODES.saturating_add(num_direct_codes));
    if distance_code < short_and_direct {
        // Below the short and direct codes, so below the 10-bit symbol range.
        return (usize_low_u16(distance_code), 0);
    }
    let dist = 1usize
        .unbounded_shl(postfix_bits.saturating_add(2))
        .saturating_add(distance_code.saturating_sub(short_and_direct));
    let bucket = log2_floor_non_zero(dist).saturating_sub(1);
    let postfix_mask = 1usize.unbounded_shl(postfix_bits).saturating_sub(1);
    let postfix = dist & postfix_mask;
    let prefix = dist.unbounded_shr(bucket) & 1;
    let offset = prefix.saturating_add(2).unbounded_shl(bucket);
    let nbits = bucket.saturating_sub(postfix_bits);
    let high = u32_to_usize(nbits)
        .saturating_sub(1)
        .saturating_mul(2)
        .saturating_add(prefix)
        .unbounded_shl(postfix_bits);
    let code = (u32_to_usize(nbits) << 10)
        | short_and_direct
            .saturating_add(high)
            .saturating_add(postfix);
    // As in C, the code is stored in 16 bits and the extra bits in 32; valid
    // distances keep both in range, and truncation matches C otherwise.
    (
        usize_low_u16(code),
        usize_low_u32(dist.saturating_sub(offset).unbounded_shr(postfix_bits)),
    )
}

/// One insert-and-copy command, with its prefix codes already resolved.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct Command {
    /// Number of literals inserted before the copy.
    pub(crate) insert_len: u32,
    /// Copy length in the low twenty-five bits, code delta in the top seven.
    pub(crate) copy_len: u32,
    /// Extra bits of the distance code.
    pub(crate) dist_extra: u32,
    /// Command prefix symbol.
    pub(crate) cmd_prefix: u16,
    /// Distance code in the low ten bits, extra-bit count in the top six.
    pub(crate) dist_prefix: u16,
}

impl Command {
    /// Creates a command copying `copylen` bytes from `distance_code`.
    ///
    /// `copylen_code_delta` carries the difference between the length the
    /// decoder will reconstruct and the length actually copied, which only a
    /// static-dictionary match ever sets.
    ///
    /// Mirrors `InitCommand`: the distance prefix is computed as if there were
    /// no postfix or direct codes, and is recomputed later only if the
    /// meta-block ends up using different distance parameters.
    #[inline]
    pub(crate) const fn new(
        dist: &DistanceParams,
        insertlen: usize,
        copylen: usize,
        copylen_code_delta: i32,
        distance_code: usize,
    ) -> Self {
        // The low byte of the two's-complement delta, as C's `(uint8_t)(int8_t)`.
        let [delta_byte, ..] = copylen_code_delta.to_le_bytes();
        let delta = u8_to_u32(delta_byte);
        // Values 32..=63 cannot describe a normal static-word length delta.
        // Reserve them for the absolute base-word length of long RFC 9841
        // transforms, retaining the reference layout for ordinary commands.
        let (dist_prefix, dist_extra) =
            prefix_encode_copy_distance(distance_code, dist.num_direct, dist.postfix_bits);
        let cmd_prefix = length_code(
            insertlen,
            // The i64 sum of C, cut to `usize`: the same bits as this wrapping sum.
            copylen.wrapping_add(crate::cast::i32_to_usize(copylen_code_delta)),
            (dist_prefix & DIST_CODE_MASK) == 0,
        );
        Self {
            // Lengths are bounded by the window, so they fit u32 as in C.
            insert_len: usize_low_u32(insertlen),
            copy_len: usize_low_u32(copylen) | (delta << COPY_LEN_CODE_SHIFT),
            dist_extra,
            cmd_prefix,
            dist_prefix,
        }
    }

    /// Creates the trailing command that only inserts literals.
    ///
    /// Mirrors `InitInsertCommand`: the copy length is zero but the code is
    /// four, and the distance code is the first non-short one so no distance
    /// symbol is ever written.
    #[inline]
    pub(crate) const fn insert_only(insertlen: usize) -> Self {
        Self {
            // Lengths are bounded by the window, so they fit u32 as in C.
            insert_len: usize_low_u32(insertlen),
            copy_len: 4 << COPY_LEN_CODE_SHIFT,
            dist_extra: 0,
            cmd_prefix: length_code(insertlen, 4, false),
            dist_prefix: u32_low_u16(NUM_DISTANCE_SHORT_CODES),
        }
    }

    /// Returns the number of bytes this command copies.
    #[inline]
    pub(crate) const fn copy_len(&self) -> u32 {
        self.copy_len & COPY_LEN_MASK
    }

    /// Returns the copy length the decoder reconstructs.
    #[inline]
    pub(crate) const fn copy_len_code(&self) -> u32 {
        let modifier = self.copy_len >> COPY_LEN_CODE_SHIFT;
        // The low byte reinterpreted as a signed delta, as C's `(int8_t)`.
        let [low, ..] = (modifier | ((modifier & 0x40) << 1)).to_le_bytes();
        let delta = i8_to_i32(i8::from_le_bytes([low]));
        // The masked length is below 2^25, so the i32 sum in C cannot overflow
        // and its bits equal this wrapping sum.
        (self.copy_len & COPY_LEN_MASK).wrapping_add_signed(delta)
    }

    /// Returns the distance code without its extra-bit count.
    #[inline]
    pub(crate) const fn distance_code(&self) -> u16 {
        self.dist_prefix & DIST_CODE_MASK
    }

    /// Returns how many extra bits the distance code carries.
    #[inline]
    pub(crate) const fn distance_extra_bits(&self) -> u32 {
        u16_to_u32(self.dist_prefix >> 10)
    }

    /// Returns whether this command emits a distance symbol at all.
    #[inline]
    pub(crate) const fn has_distance(&self) -> bool {
        self.copy_len() != 0 && self.cmd_prefix >= 128
    }

    /// Returns the context a distance symbol is coded in.
    ///
    /// Mirrors `CommandDistanceContext`: short copies from a fresh distance get
    /// their own context, everything else shares the last one.
    #[inline]
    pub(crate) const fn distance_context(&self) -> usize {
        let r = self.cmd_prefix >> 6;
        let c = self.cmd_prefix & 7;
        if (r == 0 || r == 2 || r == 4 || r == 7) && c <= 2 {
            u16_to_usize(c)
        } else {
            3
        }
    }

    /// Rebuilds the intermediate distance code this command was created from.
    ///
    /// Mirrors `CommandRestoreDistanceCode`, which the meta-block builder needs
    /// when it re-encodes distances under different parameters.
    #[inline]
    pub(crate) const fn restore_distance_code(&self, dist: &DistanceParams) -> u32 {
        let dcode = u16_to_u32(self.dist_prefix & DIST_CODE_MASK);
        let short_and_direct = NUM_DISTANCE_SHORT_CODES.saturating_add(dist.num_direct);
        if dcode < short_and_direct {
            return dcode;
        }
        let nbits = u16_to_u32(self.dist_prefix >> 10);
        let extra = self.dist_extra;
        let postfix_mask = 1u32.unbounded_shl(dist.postfix_bits).saturating_sub(1);
        let base = dcode.saturating_sub(short_and_direct);
        let hcode = base.unbounded_shr(dist.postfix_bits);
        let lcode = base & postfix_mask;
        let offset = (hcode & 1)
            .saturating_add(2)
            .unbounded_shl(nbits)
            .saturating_sub(4);
        offset
            .saturating_add(extra)
            .unbounded_shl(dist.postfix_bits)
            .saturating_add(lcode)
            .saturating_add(short_and_direct)
    }

    /// Writes the extra bits of the insert and copy lengths.
    ///
    /// Mirrors `StoreCommandExtra`; both fields together never exceed the bit
    /// writer's single-call limit. The already resolved command prefix selects
    /// their bases and widths without recomputing the length classes.
    #[inline]
    pub(crate) const fn extra_bits(&self) -> (u32, u64) {
        // Masked below 1024, so the lookup always lands in the table.
        let fields = if let Some((_, [fields, ..])) =
            COMMAND_EXTRAS.split_at_checked(u16_to_usize(self.cmd_prefix) & 1023)
        {
            *fields
        } else {
            0
        };
        let insert_width = crate::cast::low_u32((fields >> 32) & 31);
        let width = crate::cast::low_u32((fields >> 40) & 63);
        let insert_base = u16_to_u32(crate::cast::low_u16(fields));
        let copy_base = u16_to_u32(crate::cast::low_u16(fields >> 16));
        let insert_extra = u32_to_u64(self.insert_len.saturating_sub(insert_base));
        let copy_extra = u32_to_u64(self.copy_len_code().saturating_sub(copy_base));
        (width, copy_extra.unbounded_shl(insert_width) | insert_extra)
    }
}

/// Grows the last command over input that continues its copy.
///
/// Mirrors `ExtendLastCommand` of `c/enc/encode.c`. When a block boundary falls
/// in the middle of a repeat, the bytes after it would otherwise start a fresh
/// command; extending the previous one instead costs nothing and saves a
/// command. Every quality above one does this, so it belongs beside the command
/// rather than in one encoder.
///
/// `span` is the stretch the search is about to process; the bytes absorbed
/// here are removed from its front.
pub(crate) struct CommandExtension<'a> {
    pub(crate) command: &'a mut Command,
    pub(crate) lgwin: usize,
    pub(crate) dist: &'a DistanceParams,
    pub(crate) last_distance: i32,
    pub(crate) window: super::ringbuffer::Window<'a>,
    pub(crate) last_processed_pos: u64,
    pub(crate) span: &'a mut super::ringbuffer::BlockSpan,
}

/// Extends a copy with the retained encoder's selected comparison kernel,
/// (mbrotli ran it inside `simd`'s feature context; here it is scalar).
#[inline]
pub(crate) fn extend_last_command<S: crate::simd::Simd>(simd: S, input: CommandExtension<'_>) {
    let CommandExtension {
        command,
        lgwin,
        dist,
        last_distance,
        window,
        last_processed_pos,
        span,
    } = input;
    let super::ringbuffer::Window {
        data: ringbuffer,
        mask,
    } = window;
    let max_backward_distance = 1u64.unbounded_shl(usize_low_u32(lgwin)).saturating_sub(16);
    let last_copy_len = u64::from(command.copy_len());
    let last_processed_pos = last_processed_pos.saturating_sub(last_copy_len);
    let max_distance = last_processed_pos.min(max_backward_distance);
    let cmd_dist = u64::from(u32::from_le_bytes(last_distance.to_le_bytes()));
    let distance_code = u64::from(command.restore_distance_code(dist));
    let short_codes = u64::from(NUM_DISTANCE_SHORT_CODES);

    // The second test runs only when the code is past the short codes, so the
    // subtraction cannot saturate.
    if distance_code >= short_codes
        && distance_code.saturating_sub(short_codes.saturating_sub(1)) != cmd_dist
    {
        return;
    }
    if cmd_dist <= max_distance {
        while span.bytes != 0 {
            let here = u32_to_usize(span.position) & mask;
            let there =
                crate::cast::u64_low_usize(u64::from(span.position).saturating_sub(cmd_dist))
                    & mask;
            // Bound both contiguous slices at the physical wrap point.
            // Re-entering the loop handles either side wrapping first. Both
            // positions are masked, so each bound is at least one.
            let count = u32_to_usize(span.bytes)
                .min(mask.saturating_sub(here).saturating_add(1))
                .min(mask.saturating_sub(there).saturating_add(1));
            // At most `count`, which is at most `span.bytes`, so it fits.
            let matched = usize_low_u32(super::match_len::find_match_length(
                simd, ringbuffer, here, there, count,
            ));
            command.copy_len = command.copy_len.saturating_add(matched);
            span.bytes = span.bytes.saturating_sub(matched);
            span.position = span.position.saturating_add(matched);
            if u32_to_usize(matched) != count {
                break;
            }
        }
    }
    // Rebuild from the encoded length, including signed dictionary
    // deltas and experimental absolute-length tags, even without growth.
    command.cmd_prefix = length_code(
        u32_to_usize(command.insert_len),
        u32_to_usize(command.copy_len_code()),
        command.distance_code() == 0,
    );
}

#[cfg(test)]
mod tests;
