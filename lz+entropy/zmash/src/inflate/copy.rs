//! Copies matches on CPUs that can make 16 bytes with any period at once.
use super::single::copy_plain;
use super::tables::Rows;
use crate::common::{chunk, chunk_mut};
use crate::mem::{load128, load256, store128, store256};
#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16x2_t, uint8x16x2_t as Part, vaddq_u8 as add, vdupq_n_u8 as splat, vminq_u8 as min, vqtbl1q_u8 as shuffle,
    vsubq_u8 as sub,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256i as Part, _mm_add_epi8 as add, _mm_min_epu8 as min, _mm_set1_epi8 as splat, _mm_shuffle_epi8 as shuffle,
    _mm_sub_epi8 as sub, _mm256_broadcastsi128_si256, _mm256_set_m128i, _mm256_shuffle_epi8,
};

/// What to add to an offset below 16 so that it is the first multiple that is at least 16, or 0 for others (for 0, it is 15)
#[inline(always)]
pub(super) fn up_to_16(rows: &Rows, offset: usize) -> usize {
    15usize.wrapping_sub(rows[offset.min(16)][15] as usize)
}

features! {
    /// The first `offset` of these bytes again and again
    #[inline]
    pub(super) fn repeat(rows: &Rows, mut bytes: [u8; 16], offset: usize) -> [u8; 16] {
        let v = shuffle(load128(&bytes), load128(&rows[offset.min(16)]));
        store128(&mut bytes, v);
        bytes
    }

    /// 32 bytes like that
    #[inline]
    fn repeat_more(rows: &Rows, bytes: &[u8; 16], offset: usize) -> Part {
        let n = offset.min(16);
        let (v, row) = (load128(bytes), &rows[n]);
        let low = load128(row);
        // The next 16 go on where these end. Those that are too large for that are right without n, which makes the others larger.
        let next = add(low, splat((row[15] + 1) as _));
        let high = min(next, sub(next, splat(n as _)));
        #[cfg(target_arch = "x86_64")]
        return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(v), _mm256_set_m128i(high, low));
        #[cfg(target_arch = "aarch64")]
        uint8x16x2_t(shuffle(v, low), shuffle(v, high))
    }

    /// Copies a match, or several of the same offset. Up to [`MATCH_ROOM`](super::single::MATCH_ROOM) bytes can change. If there isn't so much
    /// room, this does the same in another way.
    #[inline(never)]
    pub(super) fn near_match(rows: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) {
        if in_parts(rows, out, to, offset, len).is_none() {
            copy_plain(out, to, offset, len);
        }
    }

    #[inline]
    fn in_parts(rows: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) -> Option<()> {
        let mut rest = out.get_mut(to.checked_sub(offset)?..to + len + 63)?;
        let (offset, len) = (offset as u16 as usize, len as u16 as usize); // So the compiler knows that nothing overflows.
        if offset >= 32 {
            while rest.len() >= offset + 64 {
                for i in [0, 32] {
                    let bytes: [u8; 32] = *chunk(rest, i);
                    *chunk_mut(rest, offset + i) = bytes;
                }
                rest = &mut rest[64..];
            }
            return Some(());
        }
        // This doesn't read what it has just written, because the CPU would have to wait for that. Only the first `step` bytes of a
        // part are right. The next one overwrites the others.
        let (part, step) = if offset > 16 {
            (load256(rest.first_chunk::<32>()?), offset)
        } else {
            // The largest multiple of the offset up to 32: the number has four bits for each offset, which say how much is missing.
            let step = 32 - (0x0246_8a25_0422_0200u64 >> (4 * offset as u32).wrapping_sub(4) % 64 & 15) as usize;
            (repeat_more(rows, rest.first_chunk()?, offset), step)
        };
        // As long as something is missing, there are 32 bytes or more.
        let mut rest = rest.get_mut(offset..offset + len + 31)?;
        while let Some(to) = rest.first_chunk_mut::<32>() {
            store256(to, part);
            rest = &mut rest[step.min(32)..];
        }
        Some(())
    }
}

lanes_fn! {
    /// If `offset` is less than 16, the first 16 bytes become the first `offset` of them again and again.
    pub(super) fn repeat_first(rows: &Rows, bytes: [u8; 32], offset: usize) -> [u8; 32] {
        let mut bytes = bytes;
        let low = repeat(rows, *bytes.first_chunk().unwrap(), offset);
        *bytes.first_chunk_mut().unwrap() = low;
        bytes
    }
}
lanes_fn! {
    /// See [`near_match`].
    pub(super) fn near_match_lanes(rows: &Rows, out: &mut [u8], to: usize, offset: usize, len: usize) {
        near_match(rows, out, to, offset, len);
    }
}
