//! The passes in plain code. They say what the fast versions have to do, and the tests compare them.
use super::*;

/// Looks up one position of each slot, and puts it there, in their order: the one whose 4 bytes are the largest number. That
/// needs no table, picks the same places in another copy of the text most of the time, and prefers letters to spaces at the
/// end. If the result has another offset than the one before, it is written down. Returns how many of those there are.
///
/// `base` is the position of the window. Goes on after `to` until [`SLOTS`] of them are done.
pub(super) fn find(step: usize, b: &Batch, base: u32, to: usize, table: &mut Table, lists: &mut Lists) -> usize {
    let bytes = |place: usize| b.string(place);
    let (mut n, mut last) = (0, 0);
    for slot in 0..(to - b.from).div_ceil(SLOTS * step) * SLOTS {
        let from = b.from + step * slot;
        let at = (from + 1..from + step).fold(from, |best, p| if bytes(p) > bytes(best) { p } else { best });
        let hash = bytes(at).wrapping_mul(FACTOR) & b.hash;
        let new = (bytes(at) << POSITION_BITS).wrapping_add(base).wrapping_add(at as u32);
        let old = core::mem::replace(&mut table[(hash >> (32 - TABLE_BITS)) as usize], new);
        // The number is only small if both have the same first bits, too.
        let offset = new.wrapping_sub(old);
        let offset = if offset <= WINDOW_SIZE as u32 { offset as u16 } else { 0 };
        if offset != 0 && offset != last {
            lists.start[AHEAD + n] = (from + step - 1 - BACK) as u16;
            lists.offset[n] = lists.start[AHEAD + n] - offset;
            n += 1;
        }
        last = offset;
    }
    n
}

/// Compares the bytes around each of the first `n` hits.
pub(super) fn compare(b: &Batch, n: usize, lists: &mut Lists) {
    let mut last = 0;
    for i in 0..n {
        let (here, there) = (lists.start[AHEAD + i], lists.offset[i]);
        let same = |k: &usize| b.window[here as usize + k] == b.window[there as usize + k];
        // From 7 bytes before the hit
        let from = 7 - (1..8).rev().take_while(same).count();
        let to = 7 + (8..32).take_while(same).count();
        let offset = here - there;
        lists.offset[i] = offset;
        let near = 8 * (here - last).min(31) as u8 + from as u8;
        let far = 8 * to as u8 + NEARER[offset.leading_zeros() as usize];
        lists.both[i] = near as u16 | (far as u16) << 8;
        last = here;
    }
}

/// One way through the first hits of a lane. Its last match is one of those that were worth it.
#[derive(Clone, Copy)]
struct Way {
    /// What it costs more than the best way
    more: u8,
    /// 8 times the bytes from 7 before the present hit to the end of its last match
    reach: u8,
}

/// Goes through the `rows` hits of each lane, and finds out which of them are worth it after the best one of three ways up to
/// there. Each time, a new way begins, which is better than all before it.
pub(super) fn choose(cost: u8, rows: usize, lists: &mut Lists) {
    for lane in 0..LANES {
        let mut ways = [Way { more: 0, reach: 0 }, Way { more: 255, reach: 0 }, Way { more: 255, reach: 0 }];
        for row in 0..rows {
            let both = lists.both[lane * rows + row];
            let (near, far) = (both as u8, (both >> 8) as u8);
            ways.iter_mut().for_each(|w| w.reach = w.reach.saturating_sub(near & !7));
            // The match starts after the end of the way's last one. What it costs, from 7 bytes before the hit to there
            let costs = ways.map(|w| w.reach.max(8 * (near & 7)).saturating_add(w.more));
            let best = (0..3).min_by_key(|&w| costs[w]).unwrap();
            let worth = far.saturating_sub(cost) + far.saturating_sub(LONGER);
            let gain = worth.saturating_sub(costs[best]);
            lists.choice[row][lane] = if gain != 0 { best as u8 } else { 255 };
            if gain != 0 {
                ways = [
                    Way { more: 0, reach: far & !7 },
                    Way { more: gain, reach: ways[0].reach },
                    Way { more: ways[1].more.saturating_add(gain), reach: ways[1].reach },
                ];
            }
        }
    }
}

/// Follows the best way of each lane from its end to its start.
pub(super) fn trace(rows: usize, lists: &mut Lists) {
    lists.chosen[..rows / 8].fill([0; LANES]);
    for lane in 0..LANES {
        let mut way = 0;
        for row in (0..rows).rev() {
            let choice = lists.choice[row][lane];
            if choice == 255 {
            } else if way == 0 {
                lists.chosen[row / 8][lane] |= 1 << (row % 8);
                way = choice;
            } else {
                // Before this hit, it was better by one place.
                way -= 1;
            }
        }
    }
}

/// Adds the matches that were chosen to the list. Each one goes on behind its end as long as the bytes are the same, but not
/// beyond the limit. This looks at 32 bytes at a time, and after the first ones, it leaves out those that belong to an earlier
/// match. A match starts where all before it have ended, if that is later, and is dropped if fewer than 3 bytes remain.
pub(super) fn collect(b: &Batch, rows: usize, lists: &mut Lists, found: &mut Found) -> bool {
    let w = b.window;
    let mut done = b.from as i32;
    let mut long = 0;
    for lane in 0..LANES {
        for row in (0..rows).filter(|row| lists.chosen[row / 8][lane] >> (row % 8) & 1 != 0) {
            let i = lane * rows + row;
            let (at, both, offset) = (lists.start[AHEAD + i] + 1, lists.both[i], lists.offset[i]);
            let start = done.max((at + both % 8) as i32).max((offset as usize + b.floor) as i32);
            let mut end = (at + both / 2048) as usize;
            long += (both / 2048 == 31 && end < b.limit) as usize; // Otherwise it may be behind the end of the segment.
            loop {
                let same = (end..end + 32).take_while(|&p| w[p] == w[p - offset as usize]).count();
                end += same;
                if same != 32 || end >= b.limit {
                    break;
                }
                end = end.max(done as usize);
            }
            done = done.max(end.min(b.limit) as i32);
            if done >= start + MIN_MATCH as i32 {
                found.count += 1;
                let (i, [starts, ends, offsets]) = (found.count, found.parts::<ROOM>());
                let [from, to] = [start, done].map(|at| (at - b.floor as i32) as u32);
                (starts[i], ends[i], offsets[i]) = (from, to, offset as u32);
            }
        }
    }
    are_long(found.count, long)
}
