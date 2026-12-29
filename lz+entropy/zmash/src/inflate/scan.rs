//! Looks through the records of a lane between the batches. This is a part of a function that `lanes_fn!` makes.

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod kind {
    use crate::mem::load256;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    #[inline]
    pub(in super::super) fn count_same(entries: &[u32], rests: &[u32], entry: u32, rest: u32) -> u32 {
        let (entry, rest) = (_mm256_set1_epi32(entry as i32), _mm256_set1_epi32(rest as i32));
        entries.as_chunks::<8>().0.iter().zip(rests.as_chunks::<8>().0).fold(0, |num, (e, r)| {
            let same = _mm256_and_si256(_mm256_cmpeq_epi32(load256(e), entry), _mm256_cmpeq_epi32(load256(r), rest));
            num + signs(same).count_ones()
        })
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn signs(v: __m256i) -> u32 {
        _mm256_movemask_ps(_mm256_castsi256_ps(v)) as u32
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
mod kind {
    use super::super::store::BATCH;
    use crate::common::part;
    use crate::cpu::hidden;

    pub(in super::super) fn count_same(entries: &[u32], rests: &[u32], entry: u32, rest: u32) -> u32 {
        // There is none like that in front of one that is different, so halving finds the first one. (The compiler would unroll the loop if
        // it knew how often it runs, and the CPU couldn't guess a branch.)
        let (mut first, mut half) = (0, hidden(BATCH / 2));
        while half != 0 {
            let i = (first + half).min(entries.len()) - 1;
            let is_other = (part(entries, i) ^ entry | part(rests, i) ^ rest) != 0;
            first += half * is_other as usize;
            half /= 2;
        }
        (entries.len() - first) as u32
    }
}

/// How many of these records are the same as one with this entry and rest. The number of records is a multiple of 8.
pub(super) use kind::count_same;
