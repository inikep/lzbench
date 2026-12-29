//! The passes in plain code. They say what the fast versions have to do, and the tests compare them.
use super::*;
use alloc::vec::Vec;

/// Looks up some places in the table and puts them there, in their order: of each `step` places the one with the largest third and
/// fourth byte. That picks the same places in another copy of the text most of the time, and prefers letters to spaces at the end.
/// If the result has another offset than the one before, it is written down. Returns how many of those there are.
///
/// In tables of numbers, it only looks at 3 bytes. The hit is then one place earlier, so that the 16th of the bytes that get compared
/// is in the match, as always.
///
/// `base` is the position of the window. This goes on behind `to` until the last 8 slots are done.
///
/// It empties one entry of the table before it begins, and again at the end: the fast version has nothing better to do then.
pub(super) fn find(step: usize, b: &Batch, base: u32, to: usize, table: &mut Table, hits: &mut Hits) -> usize {
    let bytes = |p: usize| b.string(p);
    let (mut n, mut last) = (0, 0);
    table[SPARE] = 0;
    for slot in 0..(to - b.from).div_ceil(8 * step) * 8 {
        let p = b.from + step * slot;
        let at = (p + 1..p + step).fold(p, |best, p| if bytes(p) >> 16 > bytes(best) >> 16 { p } else { best });
        let hash = bytes(at).wrapping_mul(FACTOR);
        let new = hash << POSITION_BITS | base.wrapping_add(at as u32) & ((1 << POSITION_BITS) - 1);
        let old = core::mem::replace(&mut table[((hash & b.hash) >> (32 - HASH_BITS)) as usize], new);
        // The number is only small if both have the same bits of the hash, too.
        let offset = new.wrapping_sub(old);
        let offset = if offset <= WINDOW_SIZE as u32 { offset as u16 } else { 0 };
        if offset != 0 && offset != last {
            hits.here[n] = (p - BACK - (b.strings >> 31) as usize) as u16;
            hits.there[n] = hits.here[n] - offset;
            n += 1;
        }
        last = offset;
    }
    table[SPARE] = 0;
    n
}

/// Compares 32 bytes around each of the first `n` hits.
pub(super) fn compare(w: &Window, step: usize, n: usize, hits: &mut Hits) {
    let mut last = hits.here[0];
    for i in 0..n {
        let (here, there) = (hits.here[i], hits.there[i]);
        let same = |k: &usize| w[here as usize + k] == w[there as usize + k];
        let front = (1..16).rev().take_while(same).count();
        let to = 15 + (16..32).take_while(same).count();
        let slots = ((here - last) as usize / step).min(FAR);
        let cheaper = (((here - there) >> 8) as u8).leading_zeros() as u8 * CHEAPER / 16;
        hits.reach[i] = [16 * slots as u8 + front as u8, 8 * to as u8 + cheaper];
        last = here;
    }
}

/// One way through the first hits of a lane. Its last match is one of those that were worth it.
#[derive(Clone, Copy)]
struct Way {
    /// What it costs more than the best way
    more: u8,
    /// Where its last match ends, in eighths of a literal, from the second one of the bytes on that are compared for the present hit
    reach: u8,
}

/// Goes through the `n` hits of each lane, and finds out which of them are worth it after the best one of three ways up to
/// there. Each time, a new way begins, which is better than all before it.
pub(super) fn choose(hits: &Hits, step: usize, cost: u8, n: usize, rows: &mut Rows) {
    for lane in 0..LANES {
        let mut ways = [Way { more: 0, reach: 0 }, Way { more: 255, reach: 0 }, Way { more: 255, reach: 0 }];
        for row in 0..n {
            let [near, far] = hits.reach[lane * n + row];
            let slots = near / 16;
            let distance = if slots as usize == FAR { 255 } else { (slots * step as u8).saturating_mul(8) };
            ways.iter_mut().for_each(|w| w.reach = w.reach.saturating_sub(distance));
            // The match starts after the end of the way's last one. All bytes up to there are a loss.
            let costs = ways.map(|w| w.reach.max(8 * (15 - near % 16)).saturating_add(w.more));
            let mut best = 0;
            for w in 1..3 {
                if costs[w] < costs[best] {
                    best = w;
                }
            }
            let gain = far.saturating_sub(cost).saturating_sub(costs[best]);
            rows.both[row][0][lane] = if gain != 0 { !0 } else { 0 };
            rows.both[row][1][lane] = (best as u8).wrapping_neg();
            if gain != 0 {
                ways[2] = Way { more: ways[1].more.saturating_add(gain), reach: ways[1].reach };
                ways[1] = Way { more: gain, reach: ways[0].reach };
                ways[0].reach = far & !7;
            }
        }
    }
}

/// Follows the best way of each lane from its end to its start.
pub(super) fn trace(n: usize, rows: &mut Rows) {
    rows.taken[..n / 8].fill([0; LANES]);
    for lane in 0..LANES {
        let mut way = 0;
        for row in (0..n).rev() {
            if rows.both[row][0][lane] != 0 {
                if way == 0 {
                    rows.taken[row / 8][lane] |= 1 << (row % 8);
                    way = rows.both[row][1][lane];
                } else {
                    // Before this hit, it was better by one place.
                    way = way.wrapping_add(1);
                }
            }
        }
    }
}

/// Adds the matches that were chosen to the list. Those that go on behind what was compared are followed until `to`, 32 bytes at
/// a time. If some of them are in one that has been followed, then only the last one can go on behind that. Then each match starts
/// where all before it have ended, if that is later, and is left out if fewer than 3 bytes remain.
pub(super) fn collect(b: &Batch, to: usize, hits: &Hits, n: usize, rows: &Rows, found: &mut Found) {
    let mut chosen = Vec::new();
    for lane in 0..LANES {
        for i in (0..n).filter(|row| rows.taken[row / 8][lane] >> (row % 8) & 1 != 0).map(|row| lane * n + row) {
            let (here, [near, far]) = (hits.here[i] as usize + 1, hits.reach[i]);
            let (start, end) = (here + 15 - near as usize % 16, here + far as usize / 8);
            chosen.push((start, end, (hits.here[i] - hits.there[i]) as usize, far / 8 == 31));
        }
    }
    let mut done = 0;
    for i in 0..chosen.len() {
        let (_, end, offset, long) = chosen[i];
        if !long || chosen[i + 1..].iter().find(|next| next.3).is_some_and(|next| next.1 <= done) {
            continue;
        }
        done = done.max(end);
        while done < to {
            let same = (done..done + 32).take_while(|&p| b.window[p] == b.window[p - offset]).count();
            done += same;
            if same < 32 {
                break;
            }
        }
        chosen[i].1 = done;
    }
    let mut done = b.from;
    for (start, end, offset, _) in chosen {
        let (start, end) = (start.max(done).max(offset + b.floor), end.min(b.limit));
        done = done.max(end);
        if end >= start + 3 {
            found.count += 1;
            let (i, [starts, ends, offsets]) = (found.count, found.parts::<ROOM>());
            (starts[i], ends[i], offsets[i]) = ((start - b.floor) as u32, (end - b.floor) as u32, offset as u32);
        }
    }
}
