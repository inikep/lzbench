//! The cheapest way through the candidates
//!
//! It is found from back to front: the best way from a position begins with the step for which the step's loss and the best
//! way from where it ends are the least together. All segments of a chunk do the same at the same time, so a row, that is
//! the same position in each segment, takes a few SIMD instructions for each kind of step, and no branches.
//!
//! Gains are what a way saves compared to the average (see [`Prices`]). So whatever comes after a segment has the gain 0,
//! and they stay small enough for 8 bits, if they get moved to the middle of that range every 16 rows.
use super::find::{Found, List};
use super::long::{Long, Longs};
use super::price::*;
use super::simd::*;
use super::*;
use crate::cpu::hidden;

/// After so many rows, the gains get moved.
pub(super) const TILE: usize = 16;
pub(super) type Tile = [Row; TILE];

/// The largest gain of the rows behind a tile. In the tile, they can fall by 10 for each row, and rise by 4.
const MIDDLE: u8 = 176;

/// Steps are kept in a byte: the length of the match - 1 in its lower half, and in the upper one how many positions behind this
/// one it was found, up to 8. A literal is 0, and this stands for a long match.
const IS_LONG: u8 = 255;
/// What a byte more in front of a match adds to its step
const ONE_MORE: u8 = 0x11;

zeroable! {
    /// The small fields are the first ones, and those that are used together are near each other: then most addresses take only one
    /// instruction. All rows begin at a multiple of their size, so none of them is spread over two lines of the cache.
    #[repr(C, align(64))]
    pub(super) struct Path {
        /// The largest gain in each tile before they were moved
        highest: [Row; ROWS / TILE],
        /// Long matches that become possible in each row of a tile, for the segments of a register: their gains, or 0, their
        /// lengths - 1, and in how many more rows they are possible. Whoever reads them puts zeros there again.
        pub(super) long: [[Row; 4]; TILE],
        /// The number of the first long match that is possible in each tile, for the segments of each half, or else in the ones behind it
        numbers: [[[u16; 16]; LANES / 16]; ROWS / TILE + 1],
        /// For each tile and the end, how many of the next rows a match has already that began in front of them. 255 stands for
        /// all that there are.
        covered: [Row; ROWS / TILE + 1],
        /// How many bytes the best step from each position has - 1, or 255 if it ends behind the segment
        way: [Row; ROWS],
        /// The same steps with where they were found: see [`IS_LONG`]
        codes: [Row; ROWS],
        /// Its gain, compared to that of the best way in the next 16 rows
        gain: [Row; ROWS + TILE],
        /// What literals and matches lose, and the bytes in front of matches: see [`Turned`]
        literal: Turned,
        matches: Turned,
        /// Once the best steps are known, this has the codes of those that are on the way, or 0.
        front: Turned,
    }
}

simd! {
    /// Finds the best way from each position to the end of its segment.
    pub(super) fn find(cpu, work: &mut Middle) {
        let Middle { path, found, longs, matches: known, prices, chunk, .. } = work;
        let Path { way, codes, gain, highest, literal, matches, front: fronts, long: new_long, numbers, .. } = path;
        turn(cpu.into(), chunk.size, turned(&longs.bytes), literal);
        turn(cpu.into(), chunk.size, turned(known), matches);
        turn(cpu.into(), chunk.size, turned(&found.front), fronts);
        // Nobody knows how it goes on behind a segment. Bytes that a match already has are worth what they cost on average.
        for (i, row) in gain[ROWS..].iter_mut().enumerate() {
            no_unrolling();
            *row = [MIDDLE - (15 - i as u8) * prices.above; LANES];
        }
        let (none, one, two, price, middle) = (cpu.all(0), cpu.all(1), cpu.all(2), cpu.all(PRICE), cpu.all(MIDDLE));
        let (best_step, average, one_more) = (cpu.all(prices.best), cpu.all(prices.average), cpu.all(ONE_MORE));
        let (more, nothing, low) = (cpu.table(&prices.more), cpu.all(NOTHING), cpu.all(15));
        let losses = prices.loss.as_chunks::<2>().0.first_chunk::<3>().unwrap().each_ref().map(|loss| cpu.table(loss.as_flattened().first_chunk().unwrap()));
        numbers[ROWS / TILE] = [[u16::MAX; 16]; LANES / 16];
        // With AVX2, a constant that only one place needs takes 32 bytes. This way, it is made in a register.
        let eight = cpu.all(if S::N == LANES { hidden(8u32) as u8 } else { 8 });
        for part in 0..parts(chunk.size, S::N) {
            // The best match with 3 bytes or more: its gain, its step, and which bytes in front of it are the same, too
            let [mut most, mut old, mut front] = [none; 3];
            // The long match that is possible here: its gain, its length - 1, and in how many more rows it is
            let [mut long, mut long_len, mut long_rows] = [none; 3];
            for tile in (0..ROWS / TILE).rev() {
                for i in 0..S::N / 16 {
                    let half = (part + i) % (LANES / 16);
                    numbers[tile][half] = numbers[tile + 1][half];
                }
                longs.events(part, tile, |last, long, number| {
                    let (row, lane) = (last % ROWS, last / ROWS % LANES);
                    let first = &mut numbers[tile].as_flattened_mut()[lane];
                    *first = number.min(*first);
                    let price = known[long.found as usize % CHUNK] & PRICE;
                    let (gain, len) = long_match(last, long, gain, highest, tile, prices, price);
                    let new = new_long[row % TILE].as_flattened_mut();
                    let at = lane % S::N;
                    (new[at], new[S::N + at], new[2 * S::N + at]) =
                        (gain, len, (last - long.start as usize).min(row) as u8);
                });
                let mut top = none;
                for r in (0..TILE).rev() {
                    let gain: &mut [Row; TILE] = gain[tile * TILE + r..].first_chunk_mut().unwrap();
                    // At least 1, so that a gain of 0 can stand for a step that isn't possible.
                    let mut best = cpu.max(cpu.minus(cpu.row(&gain[1], part), cpu.turned(literal, part, r, tile)), one);

                    // All lengths of the match from this position. If none is possible, all gains are 0. Then the last one is
                    // chosen, which has to be the shortest.
                    let new = cpu.turned(matches, part, r, tile);
                    let len = cpu.top_3(new);
                    let len = [len, cpu.or(len, eight)];
                    let gain_with =
                        |i: usize| cpu.minus(cpu.row(&gain[i + 3], part), cpu.look_up_16(losses[i / 2], len[i % 2]));
                    let (mut gain_new, mut kind) = (gain_with(5), none);
                    for i in (0..5).rev() {
                        let gain = gain_with(i);
                        gain_new = cpu.max(gain_new, gain);
                        // How many bytes it has less than the best one
                        kind = cpu.unless(cpu.equal(gain_new, gain), cpu.add(kind, one));
                    }
                    let kind = cpu.add(kind, two);
                    let gain_new = cpu.minus(gain_new, cpu.and(new, price));
                    // The one before has one more byte if that is the same.
                    old = cpu.add(old, one_more);
                    let gain_old = cpu.minus(cpu.plus(most, cpu.look_up_16(more, cpu.and(old, low))), nothing);
                    let gain_old = cpu.and(gain_old, cpu.negative(front));
                    let now = cpu.max(gain_old, gain_new);
                    let is_new = cpu.equal(now, gain_new);
                    best = cpu.max(best, now);
                    let code = cpu.and(cpu.equal(best, now), cpu.choose(is_new, kind, old));

                    // If the one before can't go on, it's of no use any more.
                    let front_old = cpu.add(front, front);
                    let take = cpu.or(is_new, cpu.equal(cpu.negative(front_old), none));
                    most = cpu.choose(take, gain_new, gain_old);
                    old = cpu.choose(take, kind, old);
                    front = cpu.choose(take, cpu.turned(fronts, part, r, tile), front_old);

                    let over = cpu.equal(long_rows, none);
                    let mut news = [none; 3];
                    for (i, new) in news.iter_mut().enumerate() {
                        let (row, part) = (&mut new_long[r][i * S::N / LANES], i % (LANES / S::N));
                        *new = cpu.row(row, part);
                        cpu.set_row(row, part, none);
                    }
                    let [gains, lens, rows] = news;
                    long = cpu.or(cpu.without(cpu.plus(long, average), over), gains);
                    long_len = cpu.or(cpu.without(cpu.plus(long_len, one), over), lens);
                    long_rows = cpu.or(cpu.minus(long_rows, one), rows);
                    best = cpu.max(best, long);
                    let is_long = cpu.equal(best, long);

                    let best = cpu.plus(best, best_step);
                    top = cpu.max(top, best);
                    cpu.set_row(&mut gain[0], part, best);
                    cpu.set_row(&mut way[tile * TILE + r], part, cpu.choose(is_long, long_len, cpu.and(code, low)));
                    cpu.set_row(&mut codes[tile * TILE + r], part, cpu.or(code, is_long));
                }
                // The largest one gets to the middle.
                cpu.set_row(&mut highest[tile], part, top);
                let (up, down) = (cpu.minus(middle, top), cpu.minus(top, middle));
                let moved = |gain| cpu.minus(cpu.plus(gain, up), down);
                (most, long) = (moved(most), moved(long));
                let (gain, mut r) = (&mut gain.as_chunks_mut::<TILE>().0[tile], hidden(TILE));
                loop {
                    r -= 1;
                    let row = &mut gain[r % TILE];
                    let new = moved(cpu.row(row, part));
                    cpu.set_row(row, part, new);
                    if r == 0 {
                        break;
                    }
                }
            }
        }
    }
}

/// The gain of a long match that is possible from position `last` on, and its length - 1 there, or 255 if it ends behind the
/// segment. `price` is that of its offset. The rows of `tile` have no gains yet.
#[inline(always)]
fn long_match(
    last: usize,
    long: Long,
    gain: &[Row; ROWS + TILE],
    highest: &[Row; ROWS / TILE],
    tile: usize,
    prices: &Prices,
    price: u8,
) -> (u8, u8) {
    let (row, lane) = (last % ROWS, last / ROWS % LANES);
    // Only so many bytes count. With all of them, a match that goes far behind the segment would get the highest gain that 8 bits can hold,
    // and so would every way that leads to it: a short match in front of it would seem to cost nothing.
    let len = (long.end as usize - last).min(ROWS + TILE - 1 - row);
    let end = row + len;
    let mut all = gain[end][lane] as i32;
    let mut behind = end / TILE;
    while behind > tile + 1 {
        no_unrolling();
        // The gains in front of these have been moved once more.
        behind -= 1;
        all += MIDDLE as i32 - highest[behind % (ROWS / TILE)][lane] as i32;
    }
    all += len as i32 * prices.average as i32 - prices.long as i32 - price as i32;
    (all.clamp(1, 255) as u8, if end < ROWS { len as u8 - 1 } else { 255 })
}

/// 16 bytes in each tile
pub(super) type Column = [[u8; 16]; ROWS / 16];
pub(super) type Columns = [Column; 16];
/// A byte for each position of a chunk, in the order that the path needs, and also the other way round: the lowest 4 bits of
/// its place have changed places with those that say which of 16 segments it's in. So the same row of 16 neighboring segments
/// is together in memory, and so are 16 positions after each other in what was turned twice.
pub(super) type Turned = [Columns; LANES / 16];

/// The same bytes as such an array
#[inline(always)]
pub(super) fn turned(list: &List<u8>) -> &Turned {
    list.as_chunks().0.as_chunks().0.as_chunks().0.first_chunk().unwrap()
}
#[inline(always)]
fn turned_mut(list: &mut List<u8>) -> &mut Turned {
    list.as_chunks_mut().0.as_chunks_mut().0.as_chunks_mut().0.first_chunk_mut().unwrap()
}

simd! {
    /// Turns columns of 16 bytes into rows. For rows, that's the way back.
    ///
    /// Mixing the two halves of 16 columns like cards makes rows out of them if it's done four times. A large register has the columns
    /// of two neighboring tiles. With small ones, the half that a short chunk doesn't use is left out.
    pub(super) fn turn(cpu, size: usize, from: &Turned, to: &mut Turned) {
        for both in 0..if S::N == LANES { LANES / 16 } else { parts(size, S::N) } * ROWS / S::N {
            let (half, tile) = (both / (ROWS / S::N), both % (ROWS / S::N));
            let (from, to) = (&from[half], &mut to[half]);
            if S::N == LANES {
                // Two of these times for four columns
                let mixed = |[a, b, c, d]: [S::V; 4]| {
                    let ([a, c], [b, d]) = (cpu.mixed(a, c), cpu.mixed(b, d));
                    let ([a, b], [c, d]) = (cpu.mixed(a, b), cpu.mixed(c, d));
                    [a, b, c, d]
                };
                // This CPU has only 16 registers. So first it takes four columns that are 4 from each other, and the results that
                // belong together the second time get next to each other.
                let from: &[[Column; 4]; 4] = from.as_chunks().0.first_chunk().unwrap();
                let to: &mut [[Column; 4]; 4] = to.as_chunks_mut().0.first_chunk_mut().unwrap();
                for i in 0..hidden(4) {
                    let x = mixed(from.each_ref().map(|from| cpu.tiles(&from[i % 4], tile)));
                    for (to, x) in to.iter_mut().zip(x) {
                        cpu.set_tiles(&mut to[i % 4], tile, x);
                    }
                }
                for i in 0..hidden(4) {
                    let to = &mut to[i % 4];
                    let x = mixed(to.each_ref().map(|to| cpu.tiles(to, tile)));
                    for (to, x) in to.iter_mut().zip(x) {
                        cpu.set_tiles(to, tile, x);
                    }
                }
                continue;
            }
            let mut x: [S::V; 16] = core::array::from_fn(|i| cpu.tiles(&from[i], tile));
            for _ in 0..hidden(4usize) {
                let old = x;
                for i in 0..8 {
                    x.as_chunks_mut().0[i] = cpu.mixed(old[i], old[i + 8]);
                }
            }
            for (i, x) in x.into_iter().enumerate() {
                cpu.set_tiles(&mut to[i], tile, x);
            }
        }
    }
}

simd! {
    /// Follows the best way from `at` until it leaves the chunk, and adds its matches to the list. The block begins at `base`,
    /// and the input ends at `end`. Returns where it leaves the chunk.
    pub(super) fn walk(cpu, work: &mut Middle, at: usize, base: usize, end: usize) -> usize {
        let Middle { path, found, longs, lists, chunk, .. } = work;
        let leave = path.sweep(cpu, longs, chunk, at - chunk.from);
        let (first, add) = (lists.count.max(1), chunk.from.wrapping_sub(base));
        path.list(cpu, found, longs, chunk, add as u32, lists);
        lists.cut((end - base) as u32);
        for i in first..if cfg!(debug_assertions) { lists.count + 1 } else { 0 } {
            let [start, end, offset] = lists.parts::<LIST>().map(|list| list[i]);
            let [start, end] = [start as usize, end as usize];
            // It may have begun in the last chunk.
            let [start, end] = [start, end].map(|x| x.wrapping_sub(add) as isize);
            let good =
                end <= 0 || found.is_match(chunk.position, start.max(0) as usize, end as usize, offset as u16 - 1);
            assert!(good, "{start} to {end}, offset {offset}");
        }
        // If a match ends right in front of the chunk's last byte, that one is a literal, and it's done.
        end.min(chunk.from + leave.max(chunk.size))
    }
}

impl Path {
    /// Follows the best way through all segments at the same time.
    ///
    /// At first nobody knows where a segment's way begins, because that depends on the segment in front of it. So this
    /// guesses, and goes over the rows again where that was wrong. Ways that begin at different places soon meet.
    #[inline(always)]
    fn sweep<S: Simd>(&mut self, cpu: S, longs: &Longs, chunk: &Chunk, at: usize) -> usize {
        let (tiles, lanes) = (ROWS / TILE, chunk.end() / ROWS);
        let mut first = [0; LANES];
        let mut again = false;
        loop {
            let mut now = first;
            for tile in 0..tiles {
                no_unrolling();
                if again && self.covered[tile] == now {
                    break;
                }
                self.covered[tile] = now;
                let [way, codes] = [&self.way, &self.codes].map(|rows| &rows.as_chunks().0[tile]);
                follow(cpu, way, codes, &mut now, &mut self.front, tile);
                if tile + 1 == tiles {
                    self.covered[tiles] = now;
                }
            }
            again = true;
            let (mut leave, mut right) = (at, true);
            for (lane, first) in first.iter_mut().enumerate().take(lanes) {
                no_unrolling();
                // A match that ends in the last row counts as if it ended behind it.
                let enter = leave.saturating_sub(lane * ROWS).min(255) as u8;
                right &= enter == *first;
                *first = enter;
                if enter < 255 {
                    leave = (lane + 1) * ROWS + self.behind(longs, lane);
                }
            }
            if right {
                return leave;
            }
        }
    }

    /// How many bytes behind a segment the last match in it has
    #[inline(always)]
    fn behind(&self, longs: &Longs, lane: usize) -> usize {
        let some = self.covered[ROWS / TILE][lane];
        if some < 255 {
            return some as usize;
        }
        // It's a long one. It begins in the last tile that it doesn't have from the first row on.
        let mut tile = hidden(ROWS / TILE - 1);
        while tile > 0 && self.covered[tile % (ROWS / TILE)][lane] == 255 {
            no_unrolling();
            tile -= 1;
        }
        let mut row = TILE - 1;
        while row > 0 && self.front[lane / 16 % 2][row % 16][tile % 16][lane % 16] == 0 {
            no_unrolling();
            row -= 1;
        }
        (self.long_at(longs, lane * ROWS + tile * TILE + row).end as usize).saturating_sub((lane + 1) * ROWS)
    }

    /// The long match that is possible at a position. If there is none, it can be any.
    #[inline(always)]
    fn long_at(&self, longs: &Longs, at: usize) -> Long {
        longs.last_from(self.numbers[at / TILE % (ROWS / TILE)].as_flattened()[at / ROWS % LANES], at)
    }

    /// Lists the matches on the way of a chunk that begins at `at`.
    #[inline(always)]
    #[allow(unused_variables)] // If the target has no `Simd`, the compiler knows that `into` never returns.
    fn list<S: Simd>(&self, cpu: S, found: &Found, longs: &mut Longs, chunk: &Chunk, at: u32, lists: &mut Lists) {
        let Longs { bytes: steps, places: chosen, .. } = longs;
        turn(cpu.into(), chunk.size, &self.front, turned_mut(steps));
        let more = places(cpu.into(), steps, chunk.end(), 10, chosen);
        let from = lists.count + 1;
        let [starts, ends, offsets] = lists.parts::<LIST>();
        // The numbers of the long ones take the place of what has been read.
        let mut long = 0;
        for i in 0..more {
            no_unrolling();
            let to = (from + i) % LIST;
            let place = chosen.list[i % CHUNK];
            let here = place as usize % CHUNK;
            let code = steps[here];
            starts[to] = at.wrapping_add(place as u32);
            ends[to] = starts[to].wrapping_add((code % 16) as u32 + 1);
            offsets[to] = found.offset[here + (code >> 4) as usize] as u32 + 1;
            chosen.list[long % CHUNK] = i as u16;
            long += (code == IS_LONG) as usize;
        }
        for i in 0..long {
            no_unrolling();
            let to = (from + longs.places.list[i % CHUNK] as usize) % LIST;
            let long = self.long_at(longs, starts[to].wrapping_sub(at) as usize);
            (ends[to], offsets[to]) = (at.wrapping_add(long.end as u32), long.offset as u32 + 1);
        }
        lists.count += more;
    }

    /// Where the best step from a position ends, and the offset of the match - 1
    #[cfg(test)]
    pub(super) fn step(&self, found: &Found, longs: &Longs, at: usize) -> (usize, u16) {
        let code = self.codes[at % ROWS][at / ROWS];
        let end = at + (code % 16) as usize + 1;
        match code {
            0 => (end, 0),
            IS_LONG => {
                let long = self.long_at(longs, at);
                (long.end as usize, long.offset)
            }
            code => (end, found.offset[at + (code >> 4) as usize]),
        }
    }
}

/// Follows the way through a tile. `now` says how many of the next rows a match has already.
#[inline(always)]
fn follow<S: Simd>(cpu: S, way: &Tile, codes: &Tile, now: &mut Row, chosen: &mut Turned, tile: usize) {
    let (none, one, all) = (cpu.all(0), cpu.all(1), cpu.all(255 - TILE as u8));
    // All parts of a row are done at once, because the next row has to wait for each of them.
    let mut covered = [cpu.row(now, 0), cpu.row(now, LANES / S::N - 1)];
    for (r, (way, code)) in way.iter().zip(codes).enumerate() {
        for part in 0..LANES / S::N {
            let is_free = cpu.equal(covered[part], none);
            cpu.set_turned(chosen, part, r, tile, cpu.and(cpu.row(code, part), is_free));
            covered[part] = cpu.or(cpu.minus(covered[part], one), cpu.and(cpu.row(way, part), is_free));
        }
    }
    for part in 0..LANES / S::N {
        // What stands for all rows has become less, but no match in the segment has so many left. If it has just begun and ends one
        // row in front of the segment's end, then that row becomes a literal.
        let is_all = cpu.equal(cpu.max(covered[part], all), covered[part]);
        cpu.set_row(now, part, cpu.or(covered[part], is_all));
    }
}
