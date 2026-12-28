//! The replay for AVX2, with groups of 16 records
use super::groups::*;
use super::*;
use crate::cpu::hidden;
use crate::mem::*;
use core::arch::x86_64::*;

const G: usize = 16;

/// A list, and whether a record needs more than one copy of 16 bytes, and more than one of 32, or something else (then these aren't 0). The
/// records are in the order 0, 8, 1, 9, 2, 10 ... 7, 15: this way, two vectors of 32-bit numbers, for records 0 to 7 and 8 to 15, can be
/// split into 16-bit numbers and put together at the least cost.
type Group = (List<G>, [u32; 2]);

/// Where record k is in a list
const fn place(k: usize) -> usize {
    (2 * k + k / 8) % G
}
/// The places of every `step`-th record as hexadecimal digits. The first record has the last digit, so a loop over them only has to shift
/// one number.
const fn places(step: usize) -> u64 {
    let (mut all, mut k) = (0, G);
    while k != 0 {
        k -= step;
        all = all << 4 | place(k) as u64;
    }
    all
}

features! {
    #[inline]
    fn set(v: u32) -> __m256i {
        _mm256_set1_epi16(v as i16)
    }
    /// The same for numbers for which the compiler would put 32 bytes into the library
    #[inline]
    fn make(v: usize) -> __m256i {
        _mm256_set1_epi16(hidden(v) as i16)
    }

    /// The lower halves of all numbers in a and b, taking turns, and the upper ones
    #[inline]
    fn low(a: __m256i, b: __m256i) -> __m256i {
        _mm256_blend_epi16::<0xaa>(a, _mm256_slli_epi32::<16>(b))
    }
    #[inline]
    fn high(a: __m256i, b: __m256i) -> __m256i {
        _mm256_blend_epi16::<0xaa>(_mm256_srli_epi32::<16>(a), b)
    }

    /// Finds out what the records of a group do, whose output starts at `at`. Returns how many bytes that is.
    #[inline]
    fn prepare(offset_x: &[u64; 256], e: &[u32; G], c: &[u32; G], at: u32, (l, special): &mut Group) -> u32 {
        #[rustfmt::skip]
        let second = _mm256_setr_epi8(
            1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1,
            1, -1, -1, -1, 5, -1, -1, -1, 9, -1, -1, -1, 13, -1, -1, -1,
        );
        #[rustfmt::skip]
        let not3 = _mm256_setr_epi8(
            0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        );
        // `offset_x` for both kinds of records: the one for matches, and the one that tells if there is another literal
        let x = |i: usize| f64::from_bits(offset_x[c[i] as u8 as usize]);
        let four = |i: usize| _mm256_castpd_ps(_mm256_setr_pd(x(i), x(i + 1), x(i + 4), x(i + 5)));
        let (a0, a1, b0, b1) = (four(0), four(2), four(8), four(10));
        let first = |a, b| _mm256_castps_si256(_mm256_shuffle_ps::<0x88>(a, b));
        let other = |a, b| _mm256_castps_si256(_mm256_shuffle_ps::<0xdd>(a, b));
        let (x0, x1) = (first(a0, a1), first(b0, b1));
        let third = high(other(a0, a1), other(b0, b1));

        let (e, c) = (e.as_chunks::<8>().0, c.as_chunks::<8>().0);
        let ((e0, e1), (c0, c1)) = ((load256(&e[0]), load256(&e[1])), (load256(&c[0]), load256(&c[1])));
        let (el, eh) = (low(e0, e1), high(e0, e1));

        // The offsets (see `offset_x`)
        let extra = |c, x| {
            let c = _mm256_sllv_epi32(c, _mm256_and_si256(x, _mm256_set1_epi32(0xff)));
            _mm256_srlv_epi32(c, _mm256_shuffle_epi8(x, second))
        };
        let offset = _mm256_add_epi16(low(extra(c0, x0), extra(c1, x1)), high(x0, x1));
        // The number of literals and the length. For a long match, they are 3 and the length - 3,
        let ones = make(1);
        let no_offset = _mm256_and_si256(el, _mm256_slli_epi16::<{ NO_OFFSET.trailing_zeros() as i32 }>(ones));
        let none = _mm256_cmpgt_epi16(no_offset, _mm256_setzero_si256());
        let num = _mm256_and_si256(_mm256_srli_epi16::<6>(el), set(3));
        let more = _mm256_srli_epi16::<8>(_mm256_and_si256(third, no_offset)); // another literal
        let len = _mm256_andnot_si256(none, _mm256_srli_epi16::<8>(eh));
        let size = _mm256_add_epi16(_mm256_add_epi16(num, len), more);
        // which now become 0 and the length.
        let literals = _mm256_add_epi16(_mm256_shuffle_epi8(not3, num), more);
        // Matches that the tables couldn't resolve
        let stuck = _mm256_srai_epi16::<15>(_mm256_slli_epi16::<2>(el));
        let offset = _mm256_blendv_epi8(offset, _mm256_sub_epi16(high(c0, c1), set(0xffff)), stuck);

        // The sums of records 0 to 7 and 8 to 15, both at the same time
        let s = _mm256_add_epi16(size, _mm256_bslli_epi128::<4>(size));
        let s = _mm256_add_epi16(s, _mm256_bslli_epi128::<8>(s));
        let s = _mm256_add_epi16(s, _mm256_shuffle_epi32::<0xff>(_mm256_permute2x128_si256::<0x08>(s, s)));
        // and records 0 to 7 in front of the others
        let half = _mm256_slli_epi32::<16>(_mm256_permutevar8x32_epi32(s, _mm256_set1_epi32(7)));
        let s = _mm256_add_epi16(s, half);
        // (The next group waits for this alone.)
        let sum = _mm_extract_epi16::<7>(_mm256_extracti128_si256::<1>(s)) as u32;
        let start = _mm256_add_epi16(s, _mm256_sub_epi16(_mm256_set1_epi16(at as i16), size));
        let to = _mm256_add_epi16(start, literals);
        // The match comes from the byte below this. 0 if there is no match, or if the offset is too large
        let below = _mm256_andnot_si256(none, _mm256_subs_epu16(_mm256_sub_epi16(to, set(0xffff)), offset));
        let from = _mm256_subs_epu16(below, ones);

        // Matches that are longer than what is copied, or that repeat what they have made themselves. The length is also more than
        // `below` if the offset is too large, and for something that is no match (its size is 3).
        let len = _mm256_sub_epi16(size, literals);
        let most = _mm256_min_epu16(offset, below);
        let longer = |than| _mm256_movemask_epi8(_mm256_cmpgt_epi16(len, _mm256_min_epu16(most, than))) as u32;
        *special = [longer(_mm256_slli_epi16::<4>(ones)), longer(_mm256_slli_epi16::<5>(ones))];

        // Another literal goes behind the one or two of the entry. If there is one, the entry has 0 in the second one's place. (What
        // is behind the last one doesn't matter.)
        let one = _mm256_cmpeq_epi16(num, ones);
        let two = _mm256_or_si256(eh, _mm256_and_si256(_mm256_slli_epi16::<8>(third), one));
        store256(&mut l.start, start);
        store256(&mut l.to, to);
        store256(&mut l.from, from);
        store256(&mut l.len, len);
        store256(&mut l.offset, _mm256_andnot_si256(_mm256_cmpeq_epi16(below, _mm256_setzero_si256()), offset));
        let (a, b) = (_mm256_unpacklo_epi16(two, third), _mm256_unpackhi_epi16(two, third));
        let text = l.text.as_chunks_mut::<4>().0;
        store128(&mut text[0], _mm256_castsi256_si128(a));
        store128(&mut text[1], _mm256_castsi256_si128(b));
        store128(&mut text[2], _mm256_extracti128_si256::<1>(a));
        store128(&mut text[3], _mm256_extracti128_si256::<1>(b));
        sum
    }

    /// One bit for each record, four bits apart and in the right order
    #[inline]
    fn each(v: __m256i) -> u64 {
        let bits = _mm256_movemask_epi8(v) as u32;
        (bits & 0x1111_1111) as u64 | ((bits >> 2 & 0x1111_1111) as u64) << 32
    }

    /// Copies what is behind the first 64 bytes of the matches that need more than two copies of 32 bytes. Then the usual copies can
    /// follow: those of the records in front of a long match don't reach that far, and those behind it overwrite what this writes too
    /// much. Returns `None` if that isn't possible, because a match needs what the group writes itself, or a record is something else.
    #[inline]
    fn ends(w: &mut Window, l: &List<G>) -> Option<()> {
        let (to, len, offset, begin) = (load256(&l.to), load256(&l.len), load256(&l.offset), set(l.start[0] as u32));
        let twice = _mm256_adds_epu16(offset, _mm256_and_si256(offset, make(!31)));
        let long = _mm256_cmpgt_epi16(len, _mm256_min_epu16(twice, make(64)));
        // Where the bytes to copy end. Something else has the offset 0, so that is behind the group's start.
        let end = _mm256_add_epi16(_mm256_sub_epi16(to, offset), len);
        let is_far = _mm256_cmpeq_epi16(_mm256_max_epu16(end, begin), begin);
        if _mm256_testc_si256(is_far, long) == 0 {
            return None;
        }
        // What one of them writes too much has to be overwritten by the next one, so the order counts.
        let mut long = each(long);
        while long != 0 {
            let i = place(long.trailing_zeros() as usize / 4);
            copy_rest(w, l.to[i] as usize, l.from[i] as usize);
            long &= long - 1;
        }
        Some(())
    }

    /// Writes the output of a group, and copies SIZE bytes for every record. Returns how many records are done.
    #[inline]
    fn write<const SIZE: usize>(w: &mut Window, l: &List<G>) -> Option<usize> {
        let mut left = const { places(4) };
        while left != 0 {
            no_unrolling();
            // Four records that follow each other, beginning at place 0, 8, 1 or 9. (With parts of the lists, the compiler has only this
            // one number to work with.)
            let first = left as usize & 9;
            // If a program is built for size, the compiler would make a call of a `map`.
            let (start, to): (&[u16; 7], &[u16; 7]) = (chunk(&l.start, first), chunk(&l.to, first));
            let (from, text): (&[u16; 7], &[u32; 7]) = (chunk(&l.from, first), chunk(&l.text, first));
            macro_rules! write {
                ($($i:literal)*) => {$(
                    *room(w, start[$i] as usize)? = text[$i].to_le_bytes();
                    let bytes = read::<SIZE>(w, from[$i] as usize)?;
                    *room(w, to[$i] as usize)? = bytes;
                )*};
            }
            write!(0 2 4 6);
            left >>= 4;
        }
        Some(G)
    }

    /// The same with 64 bytes for every record
    #[inline]
    fn write_more(w: &mut Window, l: &List<G>) -> Option<usize> {
        let mut left = const { places(1) };
        while left != 0 {
            no_unrolling();
            let i = left as usize % G;
            *room(w, l.start[i] as usize)? = l.text[i].to_le_bytes();
            let (to, from) = (l.to[i] as usize, l.from[i] as usize);
            for part in [0, 32] {
                let bytes = read::<32>(w, from + part)?;
                *room(w, to + part)? = bytes;
            }
            left >>= 4;
        }
        Some(G)
    }

    /// Writes the output of a group for which that isn't possible. Returns how many records are done.
    #[inline(never)]
    fn special(rows: &Rows, w: &mut Window, l: &List<G>) -> usize {
        let (len, offset, zero) = (load256(&l.len), load256(&l.offset), _mm256_setzero_si256());
        let other = _mm256_and_si256(_mm256_cmpeq_epi16(offset, zero), _mm256_cmpgt_epi16(len, zero));
        let count = each(other).trailing_zeros() as usize / 4;
        let longer = _mm256_srli_epi16::<4>(len);
        one_by_one(rows, w, l, place, count, _mm256_testz_si256(longer, longer) != 0).unwrap_or(0)
    }

    /// See [`drive`]. The records of a group get copies of 16 bytes if no match among them is longer, or of 32, or else of 64. It doesn't
    /// matter what is in `lists`.
    #[inline(never)]
    fn work(
        t: &Large,
        rows: &Rows,
        lists: &mut [Group; 2],
        w: &mut Window,
        limit: usize,
        records: &mut Records,
        at: &mut usize,
    ) -> bool {
        let [mut now, mut next] = lists.each_mut();
        let (first, mut i, mut end) = (records.from, records.from, *at);
        loop {
            // First, find out what the next group needs. By the time that the output of the one before is written, it is known how
            // much there is to copy, so that the CPU loses little time if it has guessed wrong.
            let is_last = i >= records.to;
            let mut size = 0;
            if !is_last {
                let [e, c] = records.group(i);
                if e.iter().fold(0, |all, e| all | e) & OPEN != 0 {
                    complete(t, [e, c]);
                }
                size = prepare(&t.offset_x, e, c, end as u32, next) as usize;
            }
            if i != first {
                if end > limit {
                    return true;
                }
                let done = if now.1[0] == 0 {
                    write::<16>(w, &now.0)
                } else if now.1[1] == 0 {
                    write::<32>(w, &now.0)
                } else if ends(w, &now.0).is_some() {
                    write_more(w, &now.0)
                } else {
                    Some(special(rows, w, &now.0))
                };
                let done = done.unwrap_or(0);
                records.from = i + done - G;
                if done != G {
                    *at = now.0.start[place(done)] as usize;
                    return false;
                }
                *at = end;
            }
            if is_last {
                return true;
            }
            (now, next) = (next, now);
            i += G;
            end += size;
        }
    }
}

simd_fn! { Avx2 = "avx2,bmi1,bmi2,lzcnt,popcnt"; pub(super) fn replay(t: &Large, rows: &Rows, records: Records, out: &mut Output) -> usize {
    // (Clearing them only once, and both together, takes less code.)
    let lists = &mut [const { (List::NEW, [0; 2]) }; 2];
    drive(records, out, |w, limit, records, at| work(t, rows, lists, w, limit, records, at))
} }
