//! Decoding one block in several places at once.
//!
//! A decoder has to finish one symbol to know where the next one starts, so it mostly waits for its own table lookups.
//! But a decoder that starts at a wrong bit position soon falls into step with the right one, after about 8 steps on
//! average. So here, [`LANES`] decoders start at evenly spaced positions of the block and run side by side.
//!
//! A lane doesn't write any output, as it knows neither where that would go nor whether its first symbols are right. It
//! only leaves a record per step (see `replay/mod.rs`). It runs on into the next lane's part until it comes to a position where
//! that one has started a step, too: from there on, the next lane's records are right. (With most codes that happens soon,
//! but if nearly all symbols have codes of the same length, it can take long, or forever. `Tables::lanes_fit` is false for
//! the obvious cases, and [`run`] notices the others.) The records of the parts that belong together are then
//! turned into output by the replay.
//!
//! One step is a litlen entry (one or two literals, a length, or a literal and a length), and then the offset, or without a
//! length one more literal if its code is short. The lanes take a batch of steps without a branch. One that comes to a step that
//! the tables can't resolve stays there until the batch is over, and the general way of decoding helps it on.
//!
//! Nobody knows in advance where the block ends, so the lanes start with a guess (see [`Parallel::block`]). One of them will then
//! come to the end. The ones behind it have worked for nothing. If the block is longer than expected, more rounds follow.
use super::DecompressError::{self, NoSpace};
use super::header::Codes;
use super::input::Input;
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
use super::lanes_plain::{Cpu, Loop, Window, take_steps};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::lanes_x86::{Cpu, Loop, Window, take_steps};
use super::replay::{self, replay};
use super::single::{self, Output};
use super::step_bits::STEP_MAX;
use super::store::{BATCH, GROUP, PARTS, STRIDE, Store, help, walk};
use super::tables::*;
use crate::common::{PLAIN_32, no_unrolling, part};
use crate::cpu::hidden;
use crate::mem::Reused;

/// 64-bit ARM has enough registers for the state of six lanes, and CPUs that decode few instructions per cycle are faster with five. Only
/// Apple's cores are so wide that ten are worth it, although some of their state goes through memory.
pub(super) const LANES: usize = if cfg!(all(target_arch = "aarch64", not(target_vendor = "apple"))) { 5 } else { 10 };
const ALL_LANES: u32 = (1 << LANES) - 1;
const BATCH_MIN: u32 = 16;
/// The most bits of input for a round: positions in bytes fit in 16 bits.
const ROUND_BITS: u32 = 8 << 16;
const SEGMENTS_MAX: usize = 64;
/// In the place of the last segment is what comes behind all of them.
const NONE: u32 = SEGMENTS_MAX as u32 - 1;
/// The shortest rest of a segment that is worth sharing with another lane, in bits
const SPLIT_MIN: u32 = 1000;
/// After so many steps, a lane is taken at its word if it says that the block has ended. Most of them have fallen into step
/// then, and the end of the block is a rare symbol even for the others.
const IN_STEP: u32 = 32;
/// A round is over when it has cost so many times as much as the steps that it should take. That is less than 1.5 times for most data, and
/// up to 3 for some. If lanes go on for long without meeting the next one, it is over earlier.
const COST_MAX: u32 = 4;
/// Less than this isn't worth it, in bits of the input. (On Neoverse N2, it takes six times as much as elsewhere.)
const INPUT_MIN: u64 = if ARM_SERVER { 48 << 10 } else { 8 << 10 };
/// The same if the input comes in pieces. Then many rounds can be as short as that, and on x86-64, the other loop is 5 to 18% faster there.
const PIECE_MIN: u64 = if cfg!(target_arch = "x86_64") { 10 << 10 } else { INPUT_MIN };
/// Neither are blocks that probably have less bits than this. They start without lanes, which take over if a block turns out to
/// be longer. That is checked whenever there is so much more output.
const BLOCK_MIN: u64 = if ARM_SERVER { 62 << 10 } else { LARGE_MIN << PLAIN_32 as u32 };
const PART: usize = 4096;
/// The shortest round
const ROUND_MIN: u64 = 8 << 10;
/// From so many bits on, a block is worth the larger tables, with two symbols in many entries. On ARM CPUs without lanes and on 32-bit
/// CPUs without SIMD, it has to be twice as long.
const LARGE_MIN: u64 = 12 << 10;
/// A block with less steps isn't worth it, either.
const USEFUL_MIN: u32 = 500;
/// So many steps in vain are all right.
const DEBT_MAX: u32 = 1 << 18;

zeroable! {
    /// Everything that the lanes write
    #[repr(C, align(64))]
    pub(crate) struct Lanes {
        store: Store,
        /// The end of the input, if the loop needs a copy of it
        window: Window,
    }
}

/// A number for each lane. The others aren't used, but so there are no checks for an index that is taken modulo 16.
pub(super) type PerLane = [u32; 16];

/// What the lanes are doing. Positions are in bits from the round's first byte on.
#[repr(C)]
pub(super) struct State {
    /// Where the next step starts
    pub(super) pos: PerLane,
    /// The number of its record
    pub(super) step: PerLane,
    /// Where the next segment starts, or 0 for a lane without work
    goal: PerLane,
    /// The segment that the lane works on, or has worked on last
    segment: PerLane,
    /// Its records start with this one, and there is room for so many, and for [`GROUP`] more.
    pub(super) begin: PerLane,
    pub(super) room: u32,
}

impl State {
    pub(super) const NEW: State =
        State { pos: [0; 16], step: [0; 16], goal: [0; 16], segment: [0; 16], begin: [0; 16], room: 0 };

    /// Each lane gets room for at least `size` records. As many of them as possible share a bank.
    #[inline(always)]
    pub(super) fn spread(&mut self, size: u32) {
        let num = (STRIDE as u32 / size).max(1);
        let size = STRIDE as u32 / num;
        self.room = size - GROUP as u32;
        for k in 0..LANES {
            no_unrolling();
            self.begin[k] = k as u32 / num * (PARTS * STRIDE) as u32 + k as u32 % num * size;
        }
    }

    /// The one of these lanes that has most left until its goal, and how much that is
    #[inline(always)]
    fn slowest(&self, busy: u32) -> (usize, u32) {
        // Both are in one number.
        let left = |k: usize| self.goal[k].saturating_sub(self.pos[k]) << 4 | k as u32;
        let most = Bits(busy).fold(0, |most, k| most.max(left(k)));
        (most as usize % 16, most >> 4)
    }
}

/// A part of the block that one lane decodes. (With 32 bytes, its address takes less code.)
#[derive(Clone, Copy)]
#[repr(align(32))]
struct Segment {
    lane: u32,
    /// Its records are those from number `step` to `last`. They go from bit `pos` to `end`. Once the segment in
    /// front has met this one, `step` and `pos` say where. There is always room for [`GROUP`] more records behind them.
    step: u32,
    last: u32,
    pos: u32,
    end: u32,
    /// The segment behind it, or [`NONE`]
    next: u32,
}

impl Segment {
    /// Whether one of its steps starts at bit `to`. If so, it starts there from now on.
    #[inline(never)]
    fn met(&mut self, w: &Work, store: &Store, to: u32) -> bool {
        count!(meets, 1);
        (self.step, self.pos) = walk(store, w.t, self.step..self.last, self.pos, to);
        self.pos == to
    }
}

/// The numbers of the lanes whose bits are set. (Loops over the lanes use this because the compiler would unroll them otherwise.)
struct Bits(u32);
impl Iterator for Bits {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        let k = self.0.trailing_zeros() as usize % 16;
        self.0 &= self.0.checked_sub(1)?;
        Some(k)
    }
}

/// What a round works on
struct Work<'a> {
    t: &'a Tables<'a>,
    /// The loop, and the input from the round's first byte on
    steps: Loop<'a>,
    /// Steps per bit * 65536
    density: u32,
    /// The most steps in a batch
    batch: u32,
}

impl Work<'_> {
    /// About how many steps there are in so many bits
    fn steps_in(&self, bits: u32) -> u32 {
        (bits as u64 * self.density as u64 >> 16) as u32
    }
}

/// The lanes at work
#[repr(C)]
struct Round {
    /// Bit k says whether lane k has work.
    busy: u32,
    /// The number of segments
    num: u32,
    /// The steps of all lanes, and how many of them needed help
    steps: u32,
    helped: u32,
    lanes: State,
    /// The most that it may cost
    most: u32,
    segments: [Segment; SEGMENTS_MAX],
}

impl Round {
    const NEW: Round = Round {
        busy: 0,
        num: 0,
        steps: 0,
        helped: 0,
        lanes: State::NEW,
        most: 0,
        segments: [Segment { lane: 0, step: 0, last: 0, pos: 0, end: 0, next: 0 }; SEGMENTS_MAX],
    };

    /// Gives a lane something to do: the segment in front of `next`, from bit `pos` on, with records from `step` on. The caller
    /// makes sure that there aren't too many segments.
    fn start(&mut self, lane: u32, step: u32, pos: u32, next: u32) {
        let (k, goal, num) = (lane as usize % 16, self.at(next).pos, self.num);
        *self.at(num) = Segment { lane, step, last: 0, pos, end: 0, next };
        (self.lanes.pos[k], self.lanes.step[k]) = (pos, step);
        (self.lanes.goal[k], self.lanes.segment[k]) = (goal, num);
        self.busy |= 1 << k;
        self.num += 1;
    }

    /// What it has cost so far, in steps. Help takes about as long as 32 of them.
    fn cost(&self) -> u32 {
        self.steps + 32 * self.helped
    }

    fn at(&mut self, segment: u32) -> &mut Segment {
        &mut self.segments[segment as usize % SEGMENTS_MAX]
    }
    /// The segment that lane k works on. Its `last` and `end` are only up to date after [`write_down`](Round::write_down).
    fn of(&mut self, k: usize) -> &mut Segment {
        self.at(self.lanes.segment[k % 16])
    }
    #[inline(never)]
    fn write_down(&mut self, lanes: u32) {
        for k in Bits(self.busy & lanes) {
            let (last, end) = (self.lanes.step[k], self.lanes.pos[k]);
            let s = self.of(k);
            (s.last, s.end) = (last, end);
        }
    }

    /// Segment h isn't needed any more, and neither are its records. Returns the one behind it.
    fn drop(&mut self, h: u32) -> u32 {
        let s = self.at(h);
        (s.last, s.end) = (s.step, s.pos);
        let (lane, next) = (s.lane, s.next);
        if self.lanes.segment[lane as usize % 16] == h {
            self.busy &= !(1 << lane);
        }
        next
    }

    /// Lane k has come to the next segment, or to the end of the block. If it has met that segment, its work is done. If not, it
    /// goes on until it does, or until the end if there is none.
    fn join(&mut self, w: &Work, store: &Store, k: usize, is_end: bool) {
        self.write_down(1 << k);
        let Segment { end, mut next, .. } = *self.of(k);
        while next != NONE {
            // What is behind the end of the block isn't needed. (Without the hint, there would be a copy of the loop for that.)
            if !hidden(is_end) {
                let lane = self.at(next).lane;
                self.write_down(1 << lane);
                if prof!(meet, self.at(next).met(w, store, end)) {
                    break;
                }
                // The two can still meet if the other one is working on it, or if this lane isn't behind its last record.
                let s = *self.at(next);
                let is_done = self.lanes.segment[s.lane as usize % 16] != next || self.busy >> s.lane & 1 == 0;
                if end < if is_done { s.end } else { self.at(s.next).pos } {
                    // With some data, no lane ever meets another. So the whole round may only take half as many steps for every 2048 bits
                    // that this one is behind its goal, and that again after each batch.
                    self.most = self.most.wrapping_shr((end - self.lanes.goal[k % 16]) >> 11);
                    return;
                }
                // It went through all of the next segment without meeting it, so that one isn't needed, either.
                count!(failed, 1);
            }
            next = self.drop(next);
            self.lead_to(k, next);
        }
        self.busy &= !(1 << k);
    }

    /// From now on, lane k goes to segment `next`.
    fn lead_to(&mut self, k: usize, next: u32) {
        self.lanes.goal[k] = self.at(next).pos;
        self.of(k).next = next;
    }
}

lanes_fn! {
    /// Lets the idle lanes take over parts of what the slowest ones have left. Returns how much the slowest one has then.
    fn share(r: &mut Round, w: &Work) -> u32 {
        let mut idle = Bits(ALL_LANES & !r.busy);
        loop {
            let (slowest, left) = r.lanes.slowest(r.busy);
            let Some(k) = idle.next() else { return left };
            // Without work, it stays near the start, where it can read safely, and doesn't touch the records that it has written, or those of
            // others if it hasn't had any work.
            let step = r.of(k).last.max(r.lanes.begin[k]);
            (r.lanes.pos[k], r.lanes.step[k]) = (0, step);
            // It takes half of that. At the start, the first lane has everything, and then all get the same.
            let part = left / (LANES as u32 + 1).saturating_sub(r.num).max(2);
            let step = step + GROUP as u32;
            // There has to be enough room for its records.
            let last = step + w.steps_in(part) * 5 / 4 + 3 * BATCH as u32;
            if part < SPLIT_MIN / 2 || r.num == NONE || last > r.lanes.begin[k] + r.lanes.room {
                continue;
            }
            let (num, pos) = (r.num, r.lanes.goal[slowest] - left + part);
            let next = r.of(slowest).next;
            r.start(k as u32, step, pos, next);
            r.lead_to(slowest, num);
        }
    }
}

lanes_fn! {
    /// Runs the lanes from bit `begin` to `end`, or to the end of the block if that comes first. Then the segments are in order,
    /// starting with segment 0. It is over early if it costs too much: with some codes, lanes practically never meet, for example if
    /// the data is one match after the other with always the same length and offset, and with others, they need help at every step.
    fn run(r: &mut Round, w: &Work, store: &mut Store, begin: u32, end: u32) {
        r.at(NONE).pos = end;
        r.start(0, 0, begin, NONE);
        r.most = COST_MAX * w.steps_in(end - begin);
        while r.busy != 0 && r.cost() <= r.most {
            // Don't go on for longer than it probably takes until all of them have met.
            let enough = w.steps_in(share(w.steps.cpu, r, w)) + BATCH_MIN;
            let (n, stuck) = take_steps(w.steps.cpu, &w.steps, w.t, &mut r.lanes, store, w.batch.min(enough));
            if n == 0 {
                break; // There is no input or no room for records left.
            }
            r.steps += n * LANES as u32;

            let mut ended = 0;
            for k in Bits(stuck & r.busy) {
                r.helped += 1;
                let is_end = help(w.steps.cpu, store, w.t, w.steps.input(), &mut r.lanes, k, n);
                // The first segment starts at the block's real position, so its end is always the real one.
                if is_end && (r.lanes.segment[k] == 0 || r.lanes.step[k] - r.of(k).step > IN_STEP) {
                    ended |= 1 << k;
                }
            }
            for k in Bits(r.busy) {
                let is_end = ended >> k & 1 != 0;
                // One of the others may have found out that it isn't needed.
                if (is_end || r.lanes.pos[k] >= r.lanes.goal[k]) && r.busy >> k & 1 != 0 {
                    r.join(w, store, k, is_end);
                }
            }
        }
        r.write_down(ALL_LANES);
        count!(segments, r.num);
        count!(steps, r.steps);
        count!(fixes, r.helped);
    }
}

/// Decodes the blocks of a stream with lanes, where these are worth it. This is what it has to remember between two of them, or
/// between two parts of a block, if the input comes in pieces.
pub(super) struct Parallel {
    /// How many symbols the last block had (see [`FIRST`]), and the bits of the code for its end
    last: (u32, u32),
    /// How many symbols this block probably has
    symbols: u32,
    /// About how many bits a symbol of this block has, times 1024
    symbol_bits: u32,
    /// The bits of this block so far
    size: u64,
    /// How many bytes of output the last round made from 256 bits
    ratio: u32,
    /// How often lanes needed help in it, for 4096 steps
    helped: u32,
    /// So many rounds in a row were in vain.
    failures: u8,
    /// This block and so many more, less one, are decoded without lanes because of that.
    pause: u8,
    /// What the lanes have done in vain so far, in steps, less what has been decoded in the meantime. While this is more than
    /// [`DEBT_MAX`], there are no lanes. Without that, a stream of blocks for which they are of no use would take up to 20 times as long.
    debt: u32,
}

/// Whether an input of this size can have lanes on this CPU
pub(super) fn are_for(input: &[u8]) -> bool {
    Loop::WORKS && input.len() >= INPUT_MIN as usize / 8 && Loop::cpu().is_some()
}

/// About how many symbols there are in the first block of a stream: as many as in those of zlib and many others. This is taken from the
/// number in [`Parallel::last`], so that a new one is only zeros, which takes the least code.
const FIRST: u32 = 16384;

impl Parallel {
    pub(super) const fn new() -> Parallel {
        Parallel {
            last: (0, 0),
            symbols: 0,
            symbol_bits: 0,
            size: 0,
            ratio: 0,
            helped: 0,
            failures: 0,
            pause: 0,
            debt: 0,
        }
    }

    /// Guesses how many symbols a new block has.
    ///
    /// Nobody knows how long it is. But a compressor makes codes to fit what the block has, and the end comes up once: a code of n
    /// bits for it says that there are about 2^n symbols. There are hardly ever less, and mostly up to four times as many. (If hardly
    /// any other symbol is as rare, it can be a lot more.) Many compressors end a block after always the same number of symbols, so this
    /// one probably has as many as the last one, but not less than its own code says. In front of the first block of a stream, there is no
    /// last one, and many streams are small.
    fn begin(&mut self, codes: &Codes) {
        let end_bits = codes.end_bits;
        self.symbols = self.last.0 ^ FIRST;
        let about = 1 << (end_bits % 16);
        if self.last.1 == 0 {
            self.symbols = self.symbols.min(2 * about);
        }
        if self.last.1 != end_bits {
            self.symbols = self.symbols.max(about);
        }
        self.symbol_bits = 8 << 10; // This is enough to decide.
        self.debt = self.debt.saturating_sub((self.size / 2) as u32); // This is too little for more than 1 GB, which doesn't matter.
        self.size = 0;
        self.pause = self.pause.saturating_sub(1);
    }

    /// So many bits are left, or there probably is room for the output of so many. Without that, whatever is behind the stream would count,
    /// too. If the room is all that there ever is, the rest of the block could take more input than so far, but hardly more than its output.
    /// The second value says whether that is enough for lanes.
    #[inline(never)]
    fn left(&self, s: &Input, out: &Output) -> (u64, bool) {
        let room = out.max.saturating_sub(out.at).min(1 << 23) as u32 * 256;
        let (ratio, min) = if s.more { (self.ratio.max(1), PIECE_MIN) } else { (32, INPUT_MIN) };
        let left = s.end.saturating_sub(s.pos).min((room / ratio) as u64);
        (left, left >= min)
    }

    /// About how many bits this block has
    fn expected(&self) -> u64 {
        self.symbols as u64 * self.symbol_bits as u64 >> 10
    }

    /// Decodes a block whose codes are in `t`, with lanes where these are worth it, or as much of it as the input and the room for
    /// the output allow. The next call then goes on there. `is_new` says that this is the first one for the block.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn block(
        &mut self,
        lanes: &mut Option<Reused<Lanes>>,
        t: &mut Small,
        large: &mut Option<Reused<Large>>,
        mut is_new: bool,
        is_last: bool,
        s: &mut Input,
        out: &mut Output,
    ) -> Result<(), DecompressError> {
        let is_start = is_new;
        if is_start {
            self.begin(&t.codes);
        }
        // Where the block starts. That can be in front of this piece of the input, so differences wrap around.
        let start = s.pos.wrapping_sub(self.size);
        let result = loop {
            let max = out.max;
            let (left, is_enough) = self.left(s, out);
            if is_new || is_enough || t.are_small() {
                let expected = self.expected();
                // No block has more than all of the input, and the last one probably ends with it, unless there is much more. If it comes in
                // pieces, that goes for the one where the block starts, if it is as long as the block has to be. If there is another one,
                // nobody knows.
                let is_all = !s.more || is_start && left >> (t.codes.end_bits & 15) >= 4;
                let is_rest = is_all && left < if is_last { 8 * expected } else { expected };
                let size = if is_rest { left } else { expected.max(s.pos.wrapping_sub(start)) };
                let is_long = size >= BLOCK_MIN;
                let large_min = LARGE_MIN << (PLAIN_32 || ARM_SERVER && Loop::cpu().is_none()) as u32;
                let more = if size >= large_min { Reused::find(large) } else { None };
                if is_new || more.is_some() && t.are_small() {
                    prof!(tables, t.build(more));
                    is_new = false;
                }
                if is_enough {
                    if !is_long {
                        // See first whether it is as short as expected.
                        out.max = max.min(out.at + PART);
                    } else if Loop::WORKS
                        && t.codes.lanes_fit
                        && let (Some(large), Some(cpu)) = (large.as_deref_mut(), Loop::cpu())
                        && self.in_lanes(cpu, lanes, &mut Tables { small: t, more: large }, start, is_rest, s, out)
                    {
                        break Ok(());
                    }
                }
            }
            let result = prof!(single, single::decode(t, large.as_deref(), s, out));
            let is_all = out.max == max;
            out.max = max;
            if is_all || result != Err(NoSpace) {
                break result;
            }
        };
        self.size = s.pos.wrapping_sub(start);
        if result.is_ok() {
            let symbols = self.size.min(1 << 21) * 1024 / self.symbol_bits.max(1) as u64;
            self.last = (symbols as u32 ^ FIRST, t.codes.end_bits);
        }
        result
    }

    /// Decodes the rest of a block for as long as lanes are worth it. The block has started at bit `start`. `is_rest` says that it
    /// probably is all that is left of the input. Returns whether it has ended. If it hasn't, what is left (maybe all of it) has to be
    /// decoded in another way, which also finds out what is wrong with invalid data.
    #[cfg_attr(not(target_arch = "x86_64"), inline(never))] // Which one is smaller depends on the CPU.
    #[allow(clippy::too_many_arguments)]
    fn in_lanes(
        &mut self,
        cpu: Cpu,
        lanes: &mut Option<Reused<Lanes>>,
        t: &mut Tables,
        start: u64,
        is_rest: bool,
        s: &mut Input,
        out: &mut Output,
    ) -> bool {
        // The replay needs an output of a certain size, and whoever comes here behind the end of the room must not get to the end of the
        // block, which would look as if everything had fit.
        if out.at > out.max || out.data.len() < size_of::<replay::Window>() {
            return false;
        }
        loop {
            let (left, is_enough) = self.left(s, out);
            // If a block is mostly long matches, most of the work is copying, which the other loop does with less steps in between.
            if !is_enough || self.pause > 0 || self.debt > DEBT_MAX || t.matches[2] > 1 << 15 {
                return false;
            }
            if !t.is_ready {
                prof!(tables, build_for_lanes(cpu, t));
            }
            self.symbol_bits = t.symbol_bits; // This is more exact.
            let Some(lanes) = Reused::find(lanes) else { return false };
            // Somewhat more than expected: the end then nearly always is in the last lane's part. If the block is longer than that, nobody
            // knows how much, so each round goes on for a part of what has been.
            let done = s.pos.wrapping_sub(start);
            let expected = (self.expected() / 20 * 21).saturating_sub(done).max(done / 2);
            let way = if is_rest { left } else { expected.min(left) };
            if let Some(has_ended) = self.round(cpu, lanes, t, way, s, out) {
                return has_ended;
            }
        }
    }

    /// One round of that, for so many bits. Returns whether the block has ended, or `None` if there should be another round.
    #[cfg_attr(not(target_arch = "aarch64"), inline(never))]
    fn round(
        &mut self,
        cpu: Cpu,
        lanes: &mut Lanes,
        t: &mut Tables,
        way: u64,
        s: &mut Input,
        out: &mut Output,
    ) -> Option<bool> {
        let Lanes { store, window } = lanes;
        // The records have room for a round of this length even if every step is only one symbol. That is rare, so there is
        // some room for local differences, too.
        let round_max = (((STRIDE - 4 * BATCH) * LANES) as u32 / 64 * self.symbol_bits / 16).min(ROUND_BITS / 4 * 3);
        let data = part(s.data, (s.pos >> 3) as usize..);
        let begin = s.pos as u32 & 7; // Positions are in bits from the round's first byte on.
        let base = s.pos - begin as u64;
        let last = (s.end - base).min(ROUND_BITS as u64) as u32 - 64;
        let way = way.max(ROUND_MIN).min(round_max as u64) as u32;
        let end = (begin + way).min(last - BATCH_MIN * STEP_MAX);
        let last = last.min(end + BATCH as u32 * STEP_MAX);
        let Some(steps) = Loop::new(cpu, data, last, window) else { return Some(false) };
        let w = Work {
            t,
            steps,
            density: 65536 * 820 / self.symbol_bits.max(1), // A step has about 1.25 symbols.
            // Short batches cost time between them. In long ones, a lane that is stuck has to wait for longer. This is close to the best
            // length, which is about the square root of 8 * the number of steps for each time that a lane needs help.
            batch: (BATCH as u32).saturating_sub(self.helped).max(BATCH_MIN),
        };

        let mut r = Round::NEW;
        // Even if every step is only one symbol, there is room for some local differences.
        r.lanes.spread(w.steps_in(way) / (LANES as u32 * 4 / 5) + 4 * BATCH as u32);
        count!(rounds, 1);
        prof!(lanes, run(cpu, &mut r, &w, store, begin, end));
        self.helped = (r.helped << 12) / r.steps.max(1);

        // Follow the right track from segment to segment.
        let (mut g, mut useful, first) = (0, 0, out.at);
        let end = loop {
            let v = *r.at(g);
            let records = store.records(v.step..v.last);
            let done = prof!(replay, replay(cpu, t, &t.small.codes.constants.rows, records, out)) as u32;
            useful += done;
            let i = v.step + done;
            if i < v.last {
                // The end of the block belongs to it, but whatever else it was, somebody else has to look at. Nearly always, there
                // is nothing behind it.
                let is_end = store.is_end(i as usize);
                s.pos = base + (v.end - walk(store, t, i + is_end as u32..v.last, 0, u32::MAX).1) as u64;
                break Some(is_end);
            }
            s.pos = base + v.end as u64;
            if v.next == NONE || r.at(v.next).pos != v.end {
                break None;
            }
            g = v.next;
        };
        count!(useful, useful);
        self.ratio = (((out.at - first) as u32) << 8).checked_div((s.pos - base) as u32).unwrap_or_default();
        #[cfg(test)]
        tests::FROM_LANES.set(tests::FROM_LANES.get() + out.at - first);
        let has_ended = end == Some(true);
        // Was most of the work for nothing? Lanes are worse than none if less than an eighth of the steps is useful. If a short
        // block has ended, it has to be half of them, because there was other work, too.
        let least = if has_ended && useful < USEFUL_MIN { 2 } else { 8 };
        let is_in_vain = least * useful <= r.cost();
        self.failures = if is_in_vain { (self.failures + 1).min(6) } else { 0 };
        // Once can be bad luck. If it happens again and again, do without lanes for a while.
        self.pause = 1 << self.failures >> 2;
        // One step of the other loop takes about as long as 8.
        self.debt = (self.debt + r.cost()).saturating_sub(8 * useful);
        end
    }
}

#[cfg(test)]
mod tests {
    use super::super::input::PAD;
    use super::super::input::peek;
    use super::super::store::SIZE;
    use super::*;
    use crate::common::{EOB, WINDOW_SIZE};
    use crate::mem::zeroed;
    use crate::{Compressor, Format};
    use alloc::vec::Vec;
    use core::cell::Cell;

    std::thread_local! {
        /// The bytes of output that lanes have made in this thread
        pub(super) static FROM_LANES: Cell<usize> = const { Cell::new(0) };
    }

    /// Pseudo-random numbers below `n`
    struct Random(u64);
    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(0xd134_2543_de82_ef95).wrapping_add(1);
            ((self.0 >> 32) * n as u64 >> 32) as usize
        }
    }

    /// The code lengths of `used` of `num` symbols: a complete code, more or less skewed, or as flat as possible
    fn code(rng: &mut Random, num: usize, used: usize) -> Vec<u8> {
        let mut leaves = alloc::vec![1u8, 1];
        let skew = rng.below(5);
        while leaves.len() < used {
            let tries = (0..=skew).map(|_| rng.below(leaves.len()));
            let deep = tries.max_by_key(|&i| leaves[i]).unwrap();
            let i = if skew == 4 { (0..leaves.len()).min_by_key(|&i| leaves[i]).unwrap() } else { deep };
            if leaves[i] < 15 {
                leaves[i] += 1;
                leaves.push(leaves[i]);
            }
        }
        let mut lens = alloc::vec![0; num];
        while let Some(&n) = leaves.last() {
            let i = rng.below(num);
            if lens[i] == 0 && !(num == 288 && i > 285) {
                lens[i] = n;
                leaves.pop();
            }
        }
        lens
    }

    /// The memory for the tables of a block
    struct Memory(Box<Small>, Option<Reused<Large>>);
    impl Memory {
        fn new() -> Memory {
            Memory(zeroed().unwrap(), Reused::new())
        }
        fn set(&mut self, mut lens: Vec<u8>, offset: Vec<u8>) {
            lens.extend(offset);
            self.0.codes.set(288, 318, |sym| lens[sym] as usize);
        }
        fn build(&mut self) -> Tables<'_> {
            let Memory(small, large) = self;
            small.build(large.as_deref_mut());
            Tables { small, more: large.as_deref_mut().unwrap() }
        }
    }

    /// Two outputs in which each of the first 32 KB says where it is: in one the low part of that, in the other the high one
    struct Outputs([Vec<u8>; 2]);
    impl Outputs {
        fn new() -> Outputs {
            let size = size_of::<replay::Window>().max(WINDOW_SIZE + 512);
            Outputs([0, 8].map(|shift| (0..size).map(|i| (i >> shift) as u8).collect()))
        }
        /// What a step writes behind them, or `None` if it returns that it is the end of the block, or invalid
        fn after(&mut self, mut step: impl FnMut(&mut [u8], &mut usize) -> bool) -> Option<[Vec<u8>; 2]> {
            let mut is_done = false;
            let new = self.0.each_mut().map(|out| {
                let mut at = WINDOW_SIZE;
                is_done = step(out, &mut at);
                out[WINDOW_SIZE..at].to_vec()
            });
            is_done.then_some(new)
        }
    }

    /// Behind the records of a segment, there is nothing that is left of another one.
    #[test]
    fn behind_a_segment() {
        let mut store: Box<Store> = zeroed().unwrap();
        for n in 1..=2 * GROUP {
            (0..4 * GROUP).for_each(|i| store.set(i, [!0; 3]));
            let replay::Records { from, to, .. } = store.records(5..5 + n as u32);
            assert_eq!((from, to), (5, 5 + n.next_multiple_of(GROUP)));
            assert!((5 + n..to).all(|i| store.get(i) == [0; 3]));
        }
    }

    /// Whether the lanes get their tables for a large block with these codes, if there is so much debt
    fn get_tables(litlen: Vec<u8>, debt: u32) -> Option<bool> {
        let mut memory = Memory::new();
        memory.set(litlen, code(&mut Random(1), 30, 20));
        let mut t = memory.build();
        let (data, mut bytes) = (alloc::vec![0x55; 80_000 + PAD], alloc::vec![0; 1 << 17]);
        let max = bytes.len();
        let (mut s, mut out) = (Input::new(&data, 0, false), Output { data: &mut bytes, at: 0, max });
        let mut p = Parallel { debt, symbols: 20_000, symbol_bits: 8 << 10, ..Parallel::new() };
        p.in_lanes(Loop::cpu()?, &mut None, &mut t, 0, false, &mut s, &mut out);
        Some(t.is_ready)
    }

    /// Without lanes, nobody needs their tables. That is so while the debt is too high, and where most symbols are long matches.
    #[test]
    fn no_tables_without_lanes() {
        let usual = code(&mut Random(1), 288, 200);
        let mut long = alloc::vec![0; 288];
        long[..15].fill(6);
        long[EOB] = 6;
        long[283..286].fill(2);
        if let Some(built) = get_tables(usual.clone(), DEBT_MAX) {
            assert!(built);
            assert_eq!(
                [(usual, DEBT_MAX + 1), (long, 0)].map(|(litlen, debt)| get_tables(litlen, debt)),
                [Some(false); 2]
            );
        }
    }

    /// Lanes that start anywhere in random data, with random codes, leave the records that single steps would.
    #[test]
    fn records_are_right() {
        let (rounds, batches) = if cfg!(miri) { (2, 2) } else { (40, 6) };
        let mut rng = Random(1);
        let mut outputs = Outputs::new();
        let mut memory: Box<Lanes> = zeroed().unwrap();
        let Lanes { store, window, .. } = &mut *memory;
        let mut one: Box<Store> = zeroed().unwrap();
        let mut tables = Memory::new();
        for round in 0..rounds {
            let (litlen, offset) = (2 + rng.below(280), 2 + rng.below(28));
            tables.set(code(&mut rng, 288, litlen), code(&mut rng, 30, offset));
            let mut t = tables.build();
            let Some(cpu) = Loop::cpu() else { return }; // There is none on x86-64 without AVX2.
            build_for_lanes(cpu, &mut t);
            let data: Vec<u8> = (0..5000).map(|_| rng.below(256) as u8).collect();
            let steps = Loop::new(cpu, &data, data.len() as u32 * 8 - 64, window).unwrap();
            let mut sizes: Vec<u32> = (1..batches).map(|_| 8 * (1 + rng.below(BATCH / 8)) as u32).collect();
            sizes.push(BATCH as u32);
            // All lanes share as few banks as possible, or have one each. Every other time, the last records are as far behind as they can be.
            let room = sizes.iter().sum::<u32>();
            let mut lanes = State::NEW;
            lanes.spread([room + GROUP as u32, STRIDE as u32][round / 2 % 2]);
            for k in 0..LANES {
                lanes.pos[k] = rng.below(8000) as u32;
                lanes.step[k] = lanes.begin[k] + [0, lanes.room - room][round % 2];
            }
            for n in sizes {
                let (mut pos, first) = (lanes.pos, lanes.step);
                let (taken, stuck) = take_steps(cpu, &steps, &t, &mut lanes, store, n);
                assert_eq!(taken, n);
                for k in 0..LANES {
                    let at_end = stuck >> k & 1 != 0 && help(cpu, store, &t, &data, &mut lanes, k, n);
                    let (mut end, mut is_one) = (false, false);
                    let (first, last) = (first[k], lanes.step[k]);
                    assert!(last > first && last <= first + n);
                    for i in first..last {
                        let b = peek(&data, pos[k] as u64);
                        let view = t.small.view(Some(t.more));
                        // Where the tables say nothing, the lane was stuck, and got help with the last steps: one symbol each.
                        let e = t.litlen[b as usize % (1 << LITLEN_BITS)];
                        is_one |= t.step_bits[(e & ROW) as usize | (b >> (e & 63)) as u8 as usize].is_multiple_of(64);
                        let step = if is_one { Step::from(view.symbol(b)) } else { view.step(b) };
                        let is_valid = step.len == 0 || step.offset != 0;
                        let mut bits = if is_valid { step.bits } else { 1 };
                        let mut literals = (step.entry >> 16).to_le_bytes()[..step.num_literals].to_vec();
                        // With literals that fit in an entry, there can be another one.
                        if MORE_LITERALS
                            && !is_one
                            && let Step { len: 0, num_literals: 1.., bits: 1..=12, .. } = step
                            && let (e, _) = t.small.codes.litlen().find(LONG, b >> bits)
                            && let (literal, n @ 1..=8, 1) = ((e >> 16) as u8, e & 63, e >> 6 & 3)
                        {
                            literals.push(literal);
                            bits += n;
                        }
                        let expected = outputs.after(|out, at| {
                            if !is_valid {
                                return false;
                            }
                            let start = *at + literals.len();
                            out[*at..start].copy_from_slice(&literals);
                            if start + step.len == *at {
                                return false; // the end of the block
                            }
                            *at = start + step.len;
                            for i in start..*at {
                                out[i] = out[i - step.offset];
                            }
                            true
                        });
                        let found = outputs.after(|out, at| {
                            let max = out.len();
                            let mut o = Output { data: out, at: *at, max };
                            // A copy, because what is behind these records can change.
                            one.set(0, store.get(i as usize));
                            let done = replay(cpu, &t, &t.small.codes.constants.rows, one.records(0..1), &mut o);
                            *at = o.at;
                            done > 0
                        });
                        assert_eq!(found, expected, "round {round}, lane {k}, step {i}");
                        end = i + 1 == last && is_valid && expected.is_none();
                        assert!(!is_valid || end == store.is_end(i as usize));
                        assert_eq!(walk(store, &t, i..i + 1, 0, u32::MAX), (i + 1, bits));
                        pos[k] += bits;
                    }
                    assert_eq!((pos[k], end, is_one), (lanes.pos[k], at_end, stuck >> k & 1 != 0));
                }
            }
        }
    }

    /// However many records a round needs, no two lanes have places in common, and all of them are in the store.
    #[test]
    fn lanes_have_room() {
        for size in 4 * BATCH..=STRIDE + 1 {
            let mut lanes = State::NEW;
            lanes.spread(size as u32);
            let all = lanes.room as usize + GROUP;
            assert!(all >= size.min(STRIDE));
            let mut parts: Vec<_> =
                (0..LANES * PARTS).map(|i| lanes.begin[i / PARTS] as usize + i % PARTS * STRIDE).collect();
            parts.sort_unstable();
            parts.push(SIZE);
            assert!(parts.windows(2).all(|p| p[0] + all <= p[1]), "{size} records");
        }
    }

    /// Idle lanes get work for as long as there is room for another segment. The last place belongs to what is behind all of them.
    #[test]
    fn segments_run_out() {
        let Some(cpu) = Loop::cpu() else { return };
        let mut memory: Box<Lanes> = zeroed().unwrap();
        let mut tables = Memory::new();
        tables.set(alloc::vec![9; 288], alloc::vec![5; 30]);
        let t = tables.build();
        let data = alloc::vec![0; 100];
        let steps = Loop::new(cpu, &data, data.len() as u32 * 8 - 64, &mut memory.window).unwrap();
        let w = Work { t: &t, steps, density: 256, batch: 0 };
        for free in 1..LANES as u32 + 2 {
            let mut r = Round::NEW;
            r.lanes.spread(STRIDE as u32);
            r.at(NONE).pos = ROUND_BITS;
            r.num = NONE - free;
            r.start(0, 0, 0, NONE);
            share(cpu, &mut r, &w);
            assert_eq!((r.num, r.at(NONE).pos), (NONE.min(NONE - free + LANES as u32), ROUND_BITS));
            assert_eq!(r.busy.count_ones(), free.min(LANES as u32));
        }
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Way {
        Single,
        Lanes,
        Any,
    }

    /// Random blocks come out the same as without lanes, even if these meet late or never. With too little room for the output,
    /// that is what the error says.
    #[test]
    fn blocks_are_right() {
        let (blocks, bytes) = if cfg!(miri) { (1, 0) } else { (300, 20000) };
        let mut rng = Random(2);
        let mut tables = Memory::new();
        let mut lanes: Option<Reused<Lanes>> = Reused::new();
        let mut in_vain = 0;
        for block in 0..blocks {
            let (used, offsets) = (2 + rng.below(285), 2 + rng.below(28));
            let (mut litlen, offset) = (code(&mut rng, 288, used), code(&mut rng, 30, offsets));
            // The end of the block should come late.
            let last = (0..288).max_by_key(|&i| litlen[i]).unwrap();
            litlen.swap(EOB, last);
            tables.set(litlen, offset);
            let num = 3000 + rng.below(bytes + 1);
            let mut data: Vec<u8> = (0..num).map(|_| rng.below(256) as u8).collect();
            data.resize(num + PAD, 0);
            // About how many symbols it has. That is wrong, of course.
            let symbols = [0, rng.below(1000), rng.below(20000)][block % 3] as u32;

            // The end of the block or what is wrong with it, the output, and how much of that comes from the lanes
            let mut decode = |way: Way, room: usize| {
                let mut s = Input::new(&data, 0, false);
                let max = WINDOW_SIZE + room;
                let mut out = alloc::vec![7; max.max(size_of::<replay::Window>())];
                let mut o = Output { data: &mut out, at: WINDOW_SIZE, max };
                let mut parallel = Parallel::new();
                let mut result = Err(NoSpace);
                if way == Way::Any {
                    parallel.last = (symbols, tables.0.codes.end_bits);
                    let Memory(small, large) = &mut tables;
                    result = parallel.block(&mut lanes, small, large, true, block % 2 != 0, &mut s, &mut o);
                } else if way == Way::Lanes
                    && let (mut t, Some(cpu)) = (tables.build(), Loop::cpu())
                    && parallel.left(&s, &o).1
                    && parallel.in_lanes(cpu, &mut lanes, &mut t, 0, block % 4 == 0, &mut s, &mut o)
                {
                    result = Ok(());
                }
                let made = o.at - WINDOW_SIZE;
                if result == Err(NoSpace) {
                    result = {
                        let t = tables.build();
                        single::decode(t.small, Some(t.more), &mut s, &mut o)
                    };
                }
                let at = o.at;
                out.truncate(at);
                (result.map(|_| s.pos), out, made)
            };
            let enough = 1 << 19;
            let expected = decode(Way::Single, enough);
            in_vain += (decode(Way::Lanes, enough).2 == 0 && num as u64 * 8 >= INPUT_MIN) as usize;
            let len = expected.1.len() - WINDOW_SIZE;
            let less = rng.below(len + 1);
            for (way, room) in [Way::Lanes, Way::Any].into_iter().flat_map(|w| [(w, enough), (w, less)]) {
                let (result, out, _) = decode(way, room);
                // If the input is also wrong or too short behind what there is room for, either error is right.
                let right = if room < len { [Err(NoSpace), expected.0.and(Err(NoSpace))] } else { [expected.0; 2] };
                assert!(right.contains(&result), "block {block}, {way:?}: {result:?} instead of {right:?}");
                // Before an error is noticed, there can be a few more or less literals.
                let num = if result.is_ok() { len } else { len.min(out.len() - WINDOW_SIZE) };
                assert!(out[WINDOW_SIZE..][..num] == expected.1[WINDOW_SIZE..][..num], "block {block}, {way:?}");
            }
        }
        // If this CPU can't run them, such as in Miri, that's always.
        assert!(!Loop::WORKS || Loop::cpu().is_none() || in_vain < 1 + blocks / 10, "{in_vain}");
    }

    /// A short message at the start of a stream doesn't keep the lanes away from what follows, however it was flushed.
    #[test]
    fn short_message_first() {
        if !Loop::WORKS || Loop::cpu().is_none() || cfg!(miri) {
            return;
        }
        // The bits of a raw stream up to where it stops with `end`, and how much of its output comes from the lanes
        let decode = |stream: &[u8], plain: &[u8], end: Result<(), DecompressError>| {
            let data = [stream, &[0; PAD]].concat();
            let (mut s, mut out) = (Input::new(&data, 0, false), alloc::vec![0; plain.len()]);
            let mut o = Output { data: &mut out, at: 0, max: plain.len() };
            FROM_LANES.set(0);
            let mut place = super::super::Place::new(Format::Raw);
            assert_eq!(super::super::Decompressor::new().engine.run(&mut place, &mut s, &mut o), end);
            assert!(out == plain);
            let bits = 0..s.pos as usize;
            (bits.map(|i| stream[i / 8] >> (i % 8) & 1).collect::<Vec<u8>>(), FROM_LANES.get())
        };
        let mut rng = Random(3);
        let words: Vec<Vec<u8>> =
            (0..1000).map(|_| (0..2 + rng.below(8)).map(|_| b'a' + rng.below(26) as u8).collect()).collect();
        let mut compressor = Compressor::new(6).unwrap();
        let (mut made, mut all) = (0, 0);
        for case in 0..36 {
            let mut plain: Vec<u8> =
                (0..[1, 50, 100, 200, 500, 3000][case % 6]).map(|_| b'0' + rng.below(10) as u8).collect();
            let mut message = compressor.compress_to_vec(Format::Raw, &plain);
            message[0] &= !1; // It isn't the last block.
            let mut stream = decode(&message, &plain, Err(DecompressError::Truncated)).0;
            match case / 6 % 3 {
                0 => {}                                             // Z_BLOCK
                1 => stream.extend([0, 1, 0, 0, 0, 0, 0, 0, 0, 0]), // Z_PARTIAL_FLUSH: an empty static block
                _ => {
                    // Z_SYNC_FLUSH and Z_FULL_FLUSH: an empty stored one
                    stream.extend([0; 3]);
                    stream.resize(stream.len().next_multiple_of(8), 0);
                    stream.extend([0; 16]);
                    stream.extend([1; 16]);
                }
            }
            let mut text = Vec::new();
            while text.len() < 200_000 {
                match rng.below(2) {
                    0 => (0..rng.below(8)).for_each(|_| text.push(b'0' + rng.below(10) as u8)),
                    _ => text.extend(&words[rng.below(words.len()).min(rng.below(words.len()))]),
                }
                text.push(b" ,.:\n"[rng.below(5)]);
            }
            stream.extend(decode(&compressor.compress_to_vec(Format::Raw, &text), &text, Ok(())).0);
            plain.extend(text);
            let bytes: Vec<u8> = stream.chunks(8).map(|b| b.iter().rev().fold(0, |all, bit| all << 1 | bit)).collect();
            made += decode(&bytes, &plain, Ok(())).1;
            all += plain.len();
        }
        // ARM servers begin a block without lanes if it isn't clear that it is a long one.
        assert!(made > all / 10 * if ARM_SERVER { 8 } else { 9 }, "{made} of {all} bytes");
    }
}
