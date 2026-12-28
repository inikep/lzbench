//! Matches of 9 bytes and more
//!
//! For the candidate at each position, only 8 bytes get compared. The neighboring positions of a longer match mostly have the same
//! candidate, but where a part of it was seen again later on, they have others. So wherever a candidate begins that could be longer,
//! this looks how far it really goes in both directions. Only one of them matters at each position: how good they are compared to
//! each other depends on where they end and on their offsets, so it is the same everywhere. What is left is a list of matches, each
//! of them for the positions from its start to that of the next one.
use super::find::*;
use super::path::TILE;
use super::simd::*;
use super::*;

/// The least number of bytes in a match of the list
const LEAST: usize = 9;
/// Smaller chunks are worth more work. Most of them are short messages.
const SMALL: usize = 1024;
/// So many long matches in a chunk are enough: that's one for each 4 bytes.
const MAX: usize = CHUNK / 4;
/// A match that is possible in several segments counts once for each of them.
const EVENTS: usize = 2 * MAX;

/// Files need fewer steps of [`grow`] than this for a chunk. Without a limit, repeats with many changes would take ten times as
/// long. In unit tests, it is so low that small inputs reach it, too.
pub(super) const STEPS: usize = if cfg!(test) { CHUNK / 64 } else { CHUNK / 2 };

zeroable! {
    /// The long matches of a chunk
    #[repr(C)]
    pub(super) struct Longs {
        /// The number of the last event in each tile + 1, or 0, for the segments of each register
        last: [[u16; ROWS / TILE]; 2],
        /// The last match for each offset, or for one of those that have the same lowest bits: its offset, and where it ends
        newest: [[u8; 4]; 64],
        /// Whether a run of positions begins somewhere that have the same candidate, which could be a long match. Later stages need this
        /// memory for other things: for [`price`], it's the loss of the literal at each position, compared to the best step, and for
        /// [`path`], the codes of the chosen steps, in the order of their positions.
        pub(super) bytes: List<u8>,
        /// Where the runs begin, and then where the matches among the chosen steps are
        pub(super) places: Places,
        /// The matches in the order in which they begin. Those of use come last, and behind them is one that never begins.
        list: [Long; MAX],
        events: [Event; EVENTS],
    }
}

zeroable! {
    /// A match in the chunk, with its offset - 1, and a position where this is the candidate
    #[derive(Clone, Copy)]
    #[repr(align(8))]
    pub(super) struct Long {
        pub(super) start: u16,
        pub(super) end: u16,
        pub(super) offset: u16,
        pub(super) found: u16,
    }
}

zeroable! {
    /// Going back through a segment, a long match becomes possible.
    #[derive(Clone, Copy)]
    #[repr(align(8))]
    struct Event {
        /// The last position where it's possible
        last: u16,
        /// Its number in the list
        long: u16,
        /// The number of the event before this one in the same tile + 1, or 0
        before: u16,
    }
}

simd! {
    /// Finds the long matches of a chunk. `left` is how much of the input there is from its beginning on.
    pub(super) fn find(cpu, work: &mut Middle, left: usize) {
        let Middle { longs, found, chunk, .. } = work;
        let count = longs.find_runs(cpu, found, chunk);
        let count = longs.extend(cpu, found, chunk.position, count, left.min(chunk.size + MAX_MATCH));
        longs.schedule(cpu, count, chunk.size);
    }
}

/// Compares 32 more bytes in each direction. Returns where the match begins and ends as far as known now, and whether it may go
/// on. `from` is the chunk's position in the stream. The match may not begin in front of `min`: its copy would begin before the
/// stream, where the window still has bytes of another one.
#[inline(always)]
fn grow(
    cpu: impl Simd,
    window: &Window,
    from: usize,
    offset: u16,
    [start, end]: [usize; 2],
    [min, max]: [usize; 2],
) -> ([usize; 2], bool) {
    let [before, after] = [start.wrapping_sub(32), end].map(|i| {
        let at = (from.wrapping_add(i) as u16).wrapping_add(FRONT as u16);
        cpu.same_32(bytes_at(window, at), bytes_at(window, at.wrapping_sub(offset).wrapping_sub(1)))
    });
    let start = start.saturating_sub(before.leading_ones() as usize).max(min);
    let end = end + after.trailing_ones() as usize;
    let goes_on = (before == u32::MAX) & (start > min) | (after == u32::MAX) & (end < max);
    ([start, end], goes_on)
}

impl Longs {
    /// Lists where runs of positions begin that have the same candidate, and returns how many there are. All those that could be
    /// part of a longer one are left out where they can't: a position only counts if the 8 bytes in front of it are the same,
    /// too. If the next one has another match, nobody knows yet how far this one goes. Then 2 are enough, or none in a small chunk.
    /// In all of them, that would take 10% longer for 0.5% less output.
    #[inline(always)]
    fn find_runs<S: Simd>(&mut self, cpu: S, found: &Found, chunk: &Chunk) -> usize {
        let end = chunk.end();
        let need = if chunk.size < SMALL { 0 } else { 0xc0 };
        let (eight, all, need) = (cpu.all(8), cpu.all(255), cpu.all(need));
        // Whether the next position belongs to the same run
        let mut before = cpu.all(0);
        for at in every(S::N, end) {
            let front = cpu.load(&found.front, at);
            let (offset, next) = (cpu.load_16(&found.offset, at), cpu.load_16(&found.offset, at + 1));
            let [same, _] = cpu.packed([cpu.equal_16(offset[0], next[0]), cpu.equal_16(offset[1], next[1])]);
            let same = cpu.in_order(same);
            let open = cpu.without(cpu.equal(cpu.max(front, need), front), same);
            let open = cpu.and(open, cpu.equal(cpu.load(&found.len, at), eight));
            let long = cpu.or(cpu.equal(front, all), open);
            let goes_on = cpu.and(long, same);
            cpu.store(&mut self.bytes, at, cpu.without(long, cpu.behind(before, goes_on)));
            before = goes_on;
        }
        places(cpu.into(), &self.bytes, end, 4, &mut self.places)
    }

    /// Finds out how far the matches of the runs go in both directions, but not behind `max`, and lists those that are better
    /// than all before from where they begin on. Returns how many there are.
    #[inline(always)]
    fn extend<S: Simd>(&mut self, cpu: S, found: &Found, from: usize, count: usize, max: usize) -> usize {
        // No match has the offset that they begin with.
        set_bytes(self.newest.as_flattened_mut(), 255);
        let (mut all, mut best, mut steps) = (0, 0, 0);
        for &run in &self.places.list[..count] {
            let run = run as usize % CHUNK;
            let offset = found.offset[run];
            let newest = &mut self.newest[offset as usize % 64];
            let mut long = [run, run + found.len[run] as usize];
            let min = (offset as usize + 1).saturating_sub(from);
            loop {
                let goes_on;
                (long, goes_on) = grow(cpu, &found.window, from, offset, long, [min, max]);
                steps += 1;
                if !goes_on || steps > STEPS {
                    break;
                }
                let last = u32::from_le_bytes(*newest);
                if last as u16 == offset && (last >> 16) as usize >= run {
                    // This is only one more part of a match that is known already.
                    long[1] = (last >> 16) as usize;
                    break;
                }
            }
            *newest = (offset as u32 | (long[1] as u32) << 16).to_le_bytes();
            let (start, end) = (long[0], long[1].min(max));
            // Each byte is worth some bits, and each bit of the offset costs one, again for every 256 bytes or so.
            let bits = 16 - offset.leading_zeros() as usize;
            let score = (1 << 16) + end * 5 - bits * (1 + end.saturating_sub(start) / 256);
            let keep = (score > best) & (end >= start + LEAST) & (all < MAX - 1);
            best = if keep { score } else { best };
            self.list[all % MAX] = Long { start: start as u16, end: end as u16, offset, found: run as u16 };
            all += keep as usize;
        }
        all
    }

    /// Keeps only the matches that begin in front of all later ones, and finds out for each tile what happens in it.
    #[inline(always)]
    fn schedule<S: Simd>(&mut self, _: S, count: usize, size: usize) {
        self.last = [[0; ROWS / TILE]; 2];
        self.list[count % MAX].start = u16::MAX;
        let (mut first, mut next, mut events) = (count, size, 0);
        for i in (0..count).rev() {
            no_unrolling();
            let long = self.list[i % MAX];
            let start = long.start as usize;
            if start >= next {
                continue;
            }
            first -= 1;
            self.list[first % MAX] = long;
            // It is possible up to here, where the next one is better, or too few bytes of it are left, or the tile begins in which
            // it ends: there, nobody knows yet what the way from its end is worth.
            let end = long.end as usize;
            let mut to = next.min(end + 1 - LEAST).min(end / TILE * TILE);
            next = start;
            while to > start {
                no_unrolling();
                let last = to - 1;
                let tile = &mut self.last[last / (S::N * ROWS) % 2][last / TILE % (ROWS / TILE)];
                self.events[events % EVENTS] = Event { last: last as u16, long: first as u16, before: *tile };
                events += 1;
                *tile = events as u16;
                // The same again for the segment in front of this one
                to = last / ROWS * ROWS;
            }
        }
    }

    /// Does something for each match that becomes possible in a tile of the segments of a register: it gets the last position
    /// where it is, the match, and its number.
    #[inline(always)]
    pub(super) fn events(&self, part: usize, tile: usize, mut f: impl FnMut(usize, Long, u16)) {
        let mut next = self.last[part % 2][tile] as usize;
        while next > 0 {
            let event = self.events[(next - 1) % EVENTS];
            f(event.last as usize, self.list[event.long as usize % MAX], event.long);
            next = event.before as usize;
        }
    }

    /// The last match that begins at a position or in front of it, if that isn't one in front of match `i`
    #[inline(always)]
    pub(super) fn last_from(&self, i: u16, at: usize) -> Long {
        let mut i = i as usize;
        while self.list[(i + 1) % MAX].start as usize <= at {
            no_unrolling();
            i += 1;
        }
        self.list[i % MAX]
    }
}
