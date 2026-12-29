//! Compares all versions of the replay with the simple one, with records of all kinds.
use super::super::lanes::{LANES, State};
#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
use super::super::lanes_plain::{Loop, Window, take_steps};
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::super::lanes_x86::{Loop, Window, take_steps};
use super::super::store::{BATCH, GROUP, Store, help};
use super::*;
use crate::mem::zeroed;
use alloc::boxed::Box;
use alloc::vec::Vec;

type Replay = fn(&Large, Records, &mut Output) -> usize;
/// No lane has a record in the last place that has all parts in the store.
const LAST: usize = SIZE - (PARTS - 1) * STRIDE - 1;

static ROWS: Rows = {
    let mut rows = [[0; 16]; size_of::<Rows>() / 16];
    let mut i = 16;
    while i < size_of::<Rows>() {
        rows[i / 16][i % 16] = (i % 16 % (i / 16)) as u8;
        i += 1;
    }
    rows
};
#[test]
fn rows() {
    let mut small = zeroed::<Small>().unwrap();
    small.codes.constants.make();
    assert_eq!(small.codes.constants.rows, ROWS);
}

/// All versions that this CPU can run
fn versions() -> Vec<(&'static str, Replay)> {
    #[allow(unused_mut)] // There may be only this one.
    let mut v: Vec<(&'static str, Replay)> = alloc::vec![("plain", plain::replay)];
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if crate::cpu::Avx2::get().is_some() {
        v.push(("AVX2", |t, records, out| avx2::replay(crate::cpu::Avx2::get().unwrap(), t, &ROWS, records, out)));
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little", target_feature = "neon"))]
    v.push(("NEON", |t, records, out| neon::replay(crate::cpu::Neon::get(), t, &ROWS, records, out)));
    v
}

/// Random numbers (xorshift64*)
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    /// From 0 to n - 1
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 32) * n as u64 >> 32) as usize
    }
    /// From 0 to n - 1, small numbers more often
    fn small(&mut self, n: usize) -> usize {
        let bits = self.below(usize::BITS as usize - n.leading_zeros() as usize + 1);
        self.below(n.min(1 << bits))
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    /// The code lengths of a random complete code for some of the symbols, one of which is `must`
    fn code(&mut self, symbols: usize, must: usize) -> Vec<u8> {
        let num = 2 + self.below(symbols - 2);
        let mut leaves = Vec::from([1u8, 1]);
        while leaves.len() < num {
            // Splitting the newest leaves more often makes the lengths more different.
            let i = if self.chance(50) { self.below(leaves.len()) } else { leaves.len() - 1 };
            if leaves[i] < 15 {
                leaves[i] += 1;
                leaves.push(leaves[i]);
            }
        }
        let mut lens = alloc::vec![0; symbols];
        lens[must] = leaves.pop().unwrap();
        while let Some(&l) = leaves.last() {
            let sym = self.below(symbols);
            if lens[sym] == 0 {
                lens[sym] = l;
                leaves.pop();
            }
        }
        lens
    }
}

/// The memory for the tables of a block
struct Memory(Box<Small>, Box<Large>);
impl Memory {
    fn new() -> Memory {
        Memory(zeroed().unwrap(), zeroed().unwrap())
    }
}

/// Everything that a decoder needs for a code, and records of random input with that code
struct Block<'a> {
    tables: Tables<'a>,
    records: Vec<[u32; 3]>,
}

impl<'a> Block<'a> {
    /// `None` if this CPU can't run the lanes.
    fn new(r: &mut Random, memory: &'a mut Memory, litlen: &[u8], offset: &[u8]) -> Option<Block<'a>> {
        let len = |sym: usize| if sym < 288 { litlen.get(sym) } else { offset.get(sym - 288) };
        memory.0.codes.set(288, 288 + 30, |sym| len(sym).map_or(0, |l| *l as usize));
        memory.0.build(Some(&mut memory.1));
        let mut tables = Tables { small: &memory.0, more: &mut memory.1 };
        let cpu = Loop::cpu().filter(|_| Loop::WORKS)?;
        build_for_lanes(cpu, &mut tables);

        let data: Vec<u8> = (0..3000).map(|_| r.next() as u8).collect();
        let (mut store, mut window): (Box<Store>, _) = (zeroed().unwrap(), Vec::from([0; size_of::<Window>()]));
        let steps = Loop::new(cpu, &data, data.len() as u32 * 8 - 64, window.first_chunk_mut().unwrap()).unwrap();
        let mut state = State::NEW;
        state.spread(STRIDE as u32);
        for pos in state.pos.iter_mut().take(LANES) {
            *pos = r.below(8000) as u32;
        }
        state.step = state.begin;
        for _ in 0..3 {
            let (n, stuck) = take_steps(cpu, &steps, &tables, &mut state, &mut store, BATCH as u32);
            for k in (0..LANES).filter(|k| stuck >> k & 1 != 0) {
                help(cpu, &mut store, &tables, &data, &mut state, k, n);
            }
        }
        let steps = |k: usize| state.begin[k] as usize..state.step[k] as usize;
        let records = (0..LANES).flat_map(steps).map(|i| store.get(i)).collect();
        Some(Block { tables, records })
    }

    fn random(r: &mut Random, memory: &'a mut Memory) -> Option<Block<'a>> {
        let (litlen, must) = (r.code(286, 256), r.below(30));
        let offset = r.code(30, must);
        Block::new(r, memory, &litlen, &offset)
    }

    /// One whose tables have all offsets and all literals
    fn flat(r: &mut Random, memory: &'a mut Memory) -> Option<Block<'a>> {
        let mut litlen = [9; 288];
        litlen[..224].fill(8);
        let mut offset = [5; 30];
        offset[..2].fill(4);
        Block::new(r, memory, &litlen, &offset)
    }

    /// The record of a match with up to one literal in front of it, or `None` if this code has no short one for that offset.
    fn match_record(&self, r: &mut Random, literals: usize, len: usize, offset: usize) -> Option<[u32; 3]> {
        let t = &self.tables;
        let (random, n, l, o) = (r.next() as u32, literals as u32, len as u32, offset as u32);
        let entry = if len > SHORT_MATCH { SPECIAL | (l - 3) << 24 } else { n << 6 | l << 24 };
        let entry = entry | (random & 0xff) << 16 | random >> 8 & 63;
        // What is in front of the extra bits, which come last
        let find = |e: u32| {
            let extra = (e & 63) - (e >> 9 & 15);
            (e & LONG == 0 && (e >> 16..(e >> 16) + (1 << extra)).contains(&o)).then_some((e & 63, extra, e >> 16))
        };
        let (total, extra, base) = t.small.offset.iter().copied().find_map(find)?;
        let bits = (o - base) << (total - extra);
        if HAS_X {
            let before = (r.next() as u32) & ((1 << (total - extra)) - 1);
            let more = r.below(33 - total as usize) as u32;
            let rest = (bits | before) << more | (r.next() as u32).checked_shl(total + more).unwrap_or(0);
            return Some([entry, rest, offset_x(base, total + more, extra)]);
        }
        let code = t.small.offset.iter().position(|e| e >> 16 == base).unwrap() as u32 & ((1 << (total - extra)) - 1);
        Some([entry, code | bits | (r.next() as u32) << total, 0])
    }

    /// The same as `store.rs` leaves it for an offset with a long code
    fn stuck_match(len: usize, offset: usize) -> [u32; 3] {
        let (e, o) = (SPECIAL | (len as u32 - 3) << 24, offset as u32);
        if HAS_X { [e, 0, offset_x(o, 9, 0)] } else { [e | LONG | 9, (o - 1) << 16, 0] }
    }

    /// The same for a literal
    fn stuck_literal(r: &mut Random) -> [u32; 3] {
        let e = 1 << 6 | (r.next() as u32 & 0xff) << 16;
        if HAS_X { [e | NO_OFFSET, 0, offset_x(DUMMY_OFFSET as u32, 9, 0)] } else { [e | LONG | 9, 0, 0] }
    }

    /// Two literals at most, and maybe the one behind them
    fn literal_record(&self, r: &mut Random) -> [u32; 3] {
        let (random, n) = (r.next() as u32, 1 + r.below(2) as u32);
        let text = random & if n == 1 { 0xff } else { 0xffff };
        let more = if r.chance(50) { 0x100 | random >> 24 } else { 0 };
        [NO_OFFSET | n << 6 | text << 16 | 4, r.next() as u32, offset_x(DUMMY_OFFSET as u32 | more, 7, 0)]
    }
}

/// Records in the order of the output, as the last ones of the store
struct List(Vec<u32>, usize);
impl List {
    /// Behind these records, there can be some without any output, so that they are whole groups.
    fn new(records: &[[u32; 3]]) -> List {
        let from = LAST - records.len().next_multiple_of(GROUP);
        let mut all = alloc::vec![0; SIZE];
        for (i, record) in records.iter().enumerate() {
            for (part, v) in all[from + i..].iter_mut().step_by(STRIDE).zip(record) {
                *part = *v;
            }
        }
        List(all, from)
    }
    fn records(&mut self) -> Records<'_> {
        Records { all: self.0.first_chunk_mut().unwrap(), from: self.1, to: LAST }
    }
}

/// The output comes behind `before`, and there are `room` bytes for it.
fn compare(t: &Large, records: &[[u32; 3]], before: &[u8], room: usize, what: &str) {
    let max = before.len() + room;
    let mut start = Vec::from(before);
    start.resize(max.max(size_of::<super::Window>()), 0xa5);
    // What the caller of a version sees: how many records are done, and where the output ends
    let run = |replay: Replay, n: usize| {
        let mut data = start.clone();
        let mut out = Output { data: &mut data, at: before.len(), max };
        let n = replay(t, List::new(&records[..n]).records(), &mut out);
        let at = out.at;
        ((n, at), data)
    };
    let all = records.len();
    let (expected, right) = run(simple::replay, all);
    for (name, replay) in versions() {
        let what = || alloc::format!("{name}: {what}, {all} records at {} with {room} bytes", before.len());
        let (got, out) = run(replay, all);
        if name == "plain" || got.0 >= expected.0 {
            assert_eq!(got, expected, "{}", what());
        } else {
            // The others may stop earlier, if the output of the next group and some bytes behind it might not fit.
            let size = |record: &[u32; 3]| simple::fields(t, *record).map_or(4, |(_, n, len, _)| n + len);
            let next: usize = records[got.0..].iter().take(GROUP).map(size).sum();
            let behind = size_of::<super::Window>().saturating_sub(1 << 16);
            assert!(got.1 + next + behind + 1 > max, "{}: stops early, at {got:?}", what());
            assert_eq!(got.1, run(simple::replay, got.0).0.1, "{}", what());
        }
        let wrong = out[..got.1].iter().zip(&right).position(|(a, b)| a != b);
        assert_eq!(wrong, None, "{}", what());
    }
}

/// Seeds and amount of work from the environment
fn setting(name: &str, default: u64) -> u64 {
    #[cfg(feature = "std")]
    if let Ok(v) = std::env::var(name) {
        return v.parse().unwrap();
    }
    let _ = name;
    default
}

#[test]
fn random_records() {
    let (seed, rounds) = (setting("SEED", 1), setting("ROUNDS", if cfg!(miri) { 5 } else { 3000 }));
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    let mut before: Vec<u8> = (0..70000).map(|_| r.next() as u8).collect();
    let mut memory = Memory::new();
    let Some(mut block) = Block::random(&mut r, &mut memory) else { return };
    for round in 0..rounds {
        if r.chance(10) {
            let kind = if r.chance(30) { Block::flat } else { Block::random };
            block = kind(&mut r, &mut memory).unwrap();
        }
        before[round as usize % 70000] = round as u8;
        block.tables.more.matches = [0; 3].map(|_| r.below(8000) as u32);
        // Where the output starts: near the start, near the window's size, or anywhere
        let at = match r.below(4) {
            0 => r.small(3000),
            1 => 32768 - 300 + r.below(600),
            2 => r.below(70000),
            _ => 33000,
        };
        // What the records are like: percentages
        let (real, literals, stuck) = (r.below(101), r.below(101), r.small(100));
        let too_far = if r.chance(20) { 1 } else { 0 };
        let other = if r.chance(20) { 1 } else { 0 };
        let (max_len, max_offset) = (3 + r.small(256), 1 + r.small(32768));
        let mut list = Vec::new();
        let mut size = 0;
        while list.len() < 700 {
            // The end of the block, or something invalid
            if r.chance(other) {
                let e = if r.chance(50) { UNKNOWN | 1 } else { END_OF_BLOCK | 7 };
                let more = if r.chance(50) { 0x100 | r.next() as u32 & 0xff } else { 0 };
                list.push([
                    e,
                    if r.chance(50) { 0 } else { r.next() as u32 },
                    offset_x(DUMMY_OFFSET as u32 | more, 7, 0),
                ]);
                continue;
            }
            let record = if r.below(100) < real {
                block.records[r.below(block.records.len())]
            } else if r.below(100) < literals {
                if r.below(100) < stuck { Block::stuck_literal(&mut r) } else { block.literal_record(&mut r) }
            } else {
                let len = if r.chance(5) { 258 } else { 3 + r.below(max_len - 2) };
                let n = if len > SHORT_MATCH { 0 } else { r.below(2) };
                let offset = if r.chance(5) { 32768 } else { 1 + r.below(max_offset) };
                let offset = if r.chance(too_far) { offset } else { offset.min(at + size + n) };
                if offset == 0 {
                    continue;
                }
                let usual = if r.below(100) < stuck { None } else { block.match_record(&mut r, n, len, offset) };
                usual.unwrap_or_else(|| Block::stuck_match(len, offset))
            };
            // What ends the output only comes now and then here, too.
            match simple::fields(&block.tables, record) {
                Some((_, n, len, offset)) if len == 0 || offset <= at + size + n || r.chance(too_far) => {
                    size += n + len
                }
                None if r.chance(5) => {}
                _ => continue,
            }
            list.push(record);
        }
        list.truncate(r.small(701));
        let mut end = 0;
        list.iter()
            .map_while(|record| simple::fields(&block.tables, *record))
            .for_each(|(_, n, len, _)| end += n + len);
        let room = match r.below(5) {
            0 => end,
            1 => end + r.below(700),
            2 => r.below(end + 1),
            3 => end + 65536 + r.below(300),
            _ => end + r.small(70000),
        };
        compare(&block.tables, &list, &before[..at], room, &alloc::format!("seed {seed}, round {round}"));
    }
}

/// Every length with many offsets, each as the only match among literals and as one of many
#[test]
fn all_lengths() {
    let mut r = Random(1);
    let mut memory = Memory::new();
    let Some(block) = Block::flat(&mut r, &mut memory) else { return };
    let before: Vec<u8> = (0..33000u32).map(|i| (i.wrapping_mul(i) >> 7) as u8).collect();
    let literal = [1 << 6 | NO_OFFSET | 0x41 << 16, 0, offset_x(DUMMY_OFFSET as u32, 0, 0)];
    // Miri would take hours for all of them.
    let steps = if cfg!(miri) { [255, 27] } else { [1, 1] };
    for len in (3..=258).step_by(steps[0]) {
        let far = [47, 48, 49, 63, 64, 65, 127, 128, 129, 255, 256, 257, 258, 259, 1023, 1024, 32767, 32768];
        for offset in (1..=34).chain(far).step_by(steps[1]) {
            for (literals, stuck) in [(0, false), (1, false), (0, true), (1, true)] {
                if literals != 0 && len > SHORT_MATCH {
                    continue;
                }
                let list: Vec<_> = (0..80)
                    .map(|i| match i % 40 == 17 || offset % 3 == 0 && i % 2 == 0 {
                        true if stuck => Block::stuck_match(len, offset),
                        true => block.match_record(&mut r, literals, len, offset).unwrap(),
                        false => literal,
                    })
                    .collect();
                compare(
                    &block.tables,
                    &list,
                    &before,
                    80 * 260 + 65600,
                    &alloc::format!("length {len}, offset {offset}"),
                );
            }
        }
    }
}

/// The end of the output in every place near a match's end
#[test]
fn exact_room() {
    let mut r = Random(2);
    let mut memory = Memory::new();
    let Some(block) = Block::flat(&mut r, &mut memory) else { return };
    let before: Vec<u8> = (0..70000u32).map(|i| (i.wrapping_mul(i) >> 9) as u8).collect();
    for at in [1100, 0, 1, 40000, 70000].into_iter().take(if cfg!(miri) { 1 } else { 5 }) {
        for len in [3, 31, 32, 33, 64, 258] {
            let mut list = Vec::new();
            for i in 0..70 {
                list.push(block.literal_record(&mut r));
                list.push(block.match_record(&mut r, 0, len, 1 + i * 7 % 500.min(at + i * len + 1)).unwrap());
            }
            let fields = |record: &[u32; 3]| simple::fields(&block.tables, *record).unwrap();
            let size: usize = list.iter().map(fields).map(|(_, n, len, _)| n + len).sum();
            for room in (0..300).chain(size - 300..size + 300).step_by(if cfg!(miri) { 97 } else { 1 }) {
                compare(&block.tables, &list, &before[..at], room, "exact room");
            }
        }
    }
}

/// Two long matches at the end of a window, where there is no room to copy more than what they need
#[test]
fn long_ones_at_the_end() {
    let mut r = Random(3);
    let mut memory = Memory::new();
    let Some(block) = Block::flat(&mut r, &mut memory) else { return };
    let before: Vec<u8> = (0..65535u32).map(|i| (i.wrapping_mul(i) >> 9) as u8).collect();
    let lengths: &[usize] = if cfg!(miri) { &[97, 258] } else { &[65, 97, 100, 129, 258] };
    for &a in lengths {
        for &b in lengths {
            let mut list: Vec<_> = (0..64).map(|_| block.literal_record(&mut r)).collect();
            list[62] = block.match_record(&mut r, 0, a, 30000).unwrap();
            // (With the same offset, what is copied too much for the first one would be right for this one.)
            list[63] = block.match_record(&mut r, 0, b, 29000).unwrap();
            let size = |record: &[u32; 3]| simple::fields(&block.tables, *record).map_or(0, |(_, n, len, _)| n + len);
            let size: usize = list.iter().map(size).sum();
            for room in [size, size + 65, size + 64, size + 1000].into_iter().take(if cfg!(miri) { 2 } else { 4 }) {
                compare(&block.tables, &list, &before[..65535 - size], room, &alloc::format!("lengths {a} and {b}"));
            }
        }
    }
}
