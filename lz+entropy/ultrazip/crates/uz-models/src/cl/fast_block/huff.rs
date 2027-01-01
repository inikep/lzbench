//! Prefix codes of a fast block: those of its literals, and the small one that describes tables.
//!
//! All are canonical, and written and read from their lowest bit on. [`in_order`] tells the codes
//! from the number of those of each length: shorter ones come first, then lower symbols. A symbol
//! alone in its table has a code of no bits.

use super::super::rans::log2_q12;
use super::Bits;
use core::hint::select_unpredictable as either;
use core::mem::MaybeUninit;

/// Longest code of a table for all literals.
pub(super) const ONE_BITS: usize = 11;
/// Longest code of a table for one class of literals.
pub(super) const CLASS_BITS: usize = 10;
/// Classes of literals: the three high bits of the one before in the stream, 0 for its first.
pub(super) const CLASSES: usize = 8;
/// Streams of the literals, unless there are few of them.
pub(super) const STREAMS: usize = 8;
/// Longest code of a description.
const TOKEN_BITS: usize = 7;

/// Up to 256 numbers, told by the places of those that are not 0.
pub(super) struct Row {
    /// In order. What both have from `used` on means nothing.
    places: [u8; 256 + Self::STEP],
    numbers: [u16; 256 + Self::STEP],
    used: usize,
}

impl Row {
    /// Numbers written at a time, more than a token repeats.
    const STEP: usize = 16;
    const EMPTY: Self = Self { places: [0; _], numbers: [0; _], used: 0 };

    pub(super) fn new(numbers: &[u16]) -> Self {
        assert!(numbers.len() <= 256);
        let mut row = Self::EMPTY;
        for (at, &n) in numbers.iter().enumerate() {
            (row.places[row.used % 256], row.numbers[row.used % 256]) = (at as u8, n);
            row.used += usize::from(n != 0);
        }
        row
    }

    pub(super) fn places(&self) -> &[u8] {
        &self.places[..self.used]
    }
    pub(super) fn numbers(&self) -> &[u16] {
        &self.numbers[..self.used]
    }
}

/// A prefix code for symbols with given counts.
pub(super) struct Code {
    /// The length of the code of each symbol. A symbol alone has 1, though it takes no bit.
    pub(super) lens: Row,
    /// How many codes have each length.
    num: [u16; 16],
    /// Bits that the symbols take in all.
    pub(super) bits: usize,
}

/// What a table of codes has for a symbol without one. The others are ready to be written: the
/// code in the highest bits, and its length in the lowest.
pub(super) const NO_CODE: u64 = 15;

impl Code {
    /// The shortest code for these counts, 256 or fewer, with `limit` bits at most.
    pub(super) fn new(counts: &[u32], limit: usize) -> Self {
        /// Eight steps per power of two. Symbols that close may come in any order: the code stays
        /// complete, and is longer by next to nothing.
        #[inline(always)]
        fn step(count: u32) -> u8 {
            let top = (count | 8).ilog2() - 3;
            (8 * top + (count >> top)) as u8
        }
        /// More than all counts together.
        const NONE: u32 = 1 << 30;
        assert!(counts.len() <= 256 && limit < 16);
        let mut code = Self { lens: Row::EMPTY, num: [0; 16], bits: 0 };
        let mut n = 0;
        for (s, &c) in counts.iter().enumerate() {
            code.lens.places[n % 256] = s as u8;
            n += usize::from(c != 0);
        }
        code.lens.used = n;
        if n < 2 {
            code.lens.numbers[0] = 1;
            code.num[1] = n as u16;
            return code;
        }
        let used = &code.lens.places[..n];

        // From the rarest to the most frequent.
        let mut steps = [0u8; 256];
        let mut ends = [0u16; 257];
        let mut last = 0;
        for (at, &s) in steps.iter_mut().zip(used) {
            *at = step(counts[usize::from(s)]);
            ends[usize::from(*at) + 1] += 1;
            last = last.max(*at);
        }
        let mut sum = 0;
        for end in &mut ends[..=usize::from(last)] {
            sum += *end;
            *end = sum;
        }
        let mut order = [0u8; 256];
        // Two more than there can be, which end the list.
        let mut weights = [NONE; 258];
        for (i, (&at, &s)) in steps.iter().zip(used).enumerate() {
            let end = &mut ends[usize::from(at)];
            order[usize::from(*end) % 256] = i as u8;
            weights[usize::from(*end) % 256] = counts[usize::from(s)];
            *end += 1;
        }

        // Rare symbols weigh as much as the longest code is good for. The tree then hardly goes
        // below the limit, and the code is 0.01 % longer than the shortest one with this limit, on
        // 200 files. Without this, it is 0.05 to 0.3 % longer.
        let all: u32 = weights[..n].iter().sum();
        let least = (all + all / 8) >> limit;
        let raised = weights.map(|weight| weight.max(least));

        // Each node joins the two lightest of the leaves and nodes left. Both come in order: these
        // are the next two leaves, the next two nodes or one of each.
        let mut nodes = [NONE; 258];
        let mut parent = [0u8; 258];
        let (mut leaf, mut node) = (0, 0);
        for made in 0..n - 1 {
            let [a, b] = [raised[leaf], raised[leaf + 1]];
            let [c, d] = [nodes[node], nodes[node + 1]];
            // Written again when the node is taken: every one but the last is.
            parent[node] = made as u8;
            parent[node + 1] = made as u8;
            nodes[made] = (a + b).min(a + c).min(c + d);
            let leaves = usize::from(a <= d) + usize::from(b <= c);
            leaf += leaves;
            node += 2 - leaves;
        }
        // The later a node was made, the closer it lies to the last one, the root: those of a
        // depth are in a row.
        let mut depth = [0u8; 256];
        let mut first = [n - 2; 16];
        for i in (0..n - 2).rev() {
            depth[i] = (depth[usize::from(parent[i])] + 1).min(limit as u8);
            first[usize::from(depth[i]) % 16] = i;
        }
        // A node above `d` levels has two children there, leaves or nodes.
        let num = &mut code.num;
        let mut nodes_at = 1;
        let mut left = n;
        for d in 1..limit {
            first[d] = first[d].min(first[d - 1]);
            let below = first[d - 1] - first[d];
            num[d] = (2 * nodes_at - below) as u16;
            left -= 2 * nodes_at - below;
            nodes_at = below;
        }
        // Codes that are still longer shrink to the limit. Then a shorter one grows for each place
        // this takes.
        num[limit] = left as u16;
        let mut places: usize = (1..=limit).map(|d| usize::from(num[d]) << (limit - d)).sum();
        while places > 1 << limit {
            let d = (1..limit).rev().find(|&d| num[d] != 0).expect("a code shorter than the limit");
            num[limit] -= 1;
            num[d] -= 1;
            num[d + 1] += 2;
            places -= 1;
        }

        let mut at = 0;
        for d in (1..=limit).rev() {
            let these = at..at + usize::from(num[d]);
            at = these.end;
            code.bits += d * weights[these.clone()].iter().sum::<u32>() as usize;
            for &i in &order[these] {
                code.lens.numbers[usize::from(i)] = d as u16;
            }
        }
        code
    }

    /// Gives each symbol to `put`, with its code as [`NO_CODE`] tells.
    #[inline(always)]
    pub(super) fn each(&self, mut put: impl FnMut(usize, u64)) {
        let (symbols, lens) = (self.lens.places(), self.lens.numbers());
        match symbols {
            [] => return,
            [symbol] => return put(usize::from(*symbol), 0),
            _ => {}
        }
        let codes = in_order(&self.num);
        let mut next = [0usize; 16];
        for d in 2..16 {
            next[d] = next[d - 1] + usize::from(self.num[d - 1]);
        }
        for (&s, &len) in symbols.iter().zip(lens) {
            let next = &mut next[usize::from(len % 16)];
            let code = u64::from(codes[*next % 256]);
            *next += 1;
            put(usize::from(s), code << (64 - len % 16) | u64::from(len));
        }
    }
}

/// The codes of a complete prefix code, 256 or fewer, that has `num[d]` of `d` bits.
///
/// With each bit more, a place that no code has taken yet becomes two: the ones without this bit,
/// then the same with it. The codes of a length take the first of these places.
#[inline(always)]
fn in_order(num: &[u16; 16]) -> [u16; 256 + Row::STEP] {
    let mut list = [0; _];
    // The places left: `free` of them, behind the codes. Each one leads to a code or more.
    let (mut at, mut free) = (0, 1);
    for (d, &n) in num.iter().enumerate().skip(1) {
        for i in (at..at + free).step_by(Row::STEP) {
            let without: [u16; Row::STEP] = core::array::from_fn(|k| list[i + k]);
            let with = without.map(|place| place | 1 << (d - 1));
            list[i + free..][..Row::STEP].copy_from_slice(&with);
        }
        at += usize::from(n);
        free = 2 * free - usize::from(n);
    }
    list
}

/// The symbols of a prefix code by the length of their codes, those of a length in order.
struct ByLength {
    /// What a list has behind its `num` symbols means nothing. The first one is for symbols
    /// without a code.
    symbols: [[u8; 256 + Row::STEP]; 16],
    num: [u16; 16],
}

impl ByLength {
    const fn new() -> Self {
        Self { symbols: [[0; _]; 16], num: [0; 16] }
    }

    /// Adds the `n` symbols from `first` on, [`Row::STEP`] at most, or more without a code.
    #[inline(always)]
    fn add(&mut self, first: usize, n: usize, len: usize) {
        let num = &mut self.num[len % 16];
        // Those above 255 mean nothing, and what they carry goes to one another.
        let places = (first as u64 * 0x0101_0101_0101_0101).wrapping_add(0x0706_0504_0302_0100);
        let more = places.wrapping_add(0x0808_0808_0808_0808);
        let both = u128::from(places) | u128::from(more) << 64;
        self.symbols[len % 16][usize::from(*num)..][..Row::STEP].copy_from_slice(&both.to_le_bytes());
        *num += n as u16;
    }

    /// Fills a decode table, `1 << limit` entries at the next bits of the input. `entry` gets a
    /// symbol and the length of its code. Returns whether the code is complete, as every one the
    /// encoder makes. A table without symbol, for a class no literal has, is one as well.
    #[inline(always)]
    fn table<E: Copy>(&self, limit: usize, table: &mut [E], entry: impl Fn(u8, u16) -> E) -> bool {
        assert!(table.len() == 1 << limit && limit < 16);
        let num = &self.num;
        let used: u16 = num[1..].iter().sum();
        if used <= 1 {
            let alone = if used == 1 { self.symbols[1][0] } else { 0 };
            table.fill(entry(alone, 0));
            return used == num[1];
        }
        let places: usize = (1..=limit).map(|d| usize::from(num[d]) << (limit - d)).sum();
        if places != 1 << limit || num[limit + 1..].iter().any(|&n| n != 0) {
            return false;
        }
        let codes = in_order(num);
        let mut at = 0;
        let shortest = (1..limit).find(|&d| num[d] != 0).unwrap_or(limit);
        for d in shortest..=limit {
            // Codes of `d` bits: the table of `d - 1` bits twice, and theirs over what it has not.
            let half = 1 << (d - 1);
            let (low, high) = table[..2 * half].split_at_mut(half);
            high.copy_from_slice(low);
            let n = usize::from(num[d]);
            for (&s, &code) in self.symbols[d][..n].iter().zip(&codes[at..at + n]) {
                table[usize::from(code) % (2 * half)] = entry(s, d as u16);
            }
            at += n;
        }
        true
    }
}

/// Rows of numbers in the tokens a block describes them with: lengths of codes, 0 to 11, or with
/// `SHARES`, shares of 512 states.
///
/// Tokens 0 to 11 stand for a length, or for a share by its size in bits, which its low bits
/// follow. Then come runs of zeros, short and long, and repeats of the number before.
pub(super) struct Description<const SHARES: bool> {
    /// The tokens, with the bits that follow from bit 4 on. [`HEAD`] starts a row.
    list: Vec<u16>,
    code: Code,
}

const TOKENS: usize = 15;
const ZEROS: usize = 12;
const MANY_ZEROS: usize = 13;
const REPEAT: usize = 14;
/// Not a token: how many numbers a row has, less one, in 8 bits. With shares, 3 bits come before
/// these.
const HEAD: usize = TOKENS;

/// Bits after each token.
const fn bits_after(token: usize, shares: bool) -> u32 {
    match token {
        ZEROS | REPEAT => 3,
        MANY_ZEROS => 7,
        HEAD if shares => 11,
        HEAD => 8,
        2..=11 if shares => token as u32 - 1,
        _ => 0,
    }
}

impl<const SHARES: bool> Description<SHARES> {
    pub(super) fn new() -> Self {
        Self { list: Vec::new(), code: Code::new(&[], 0) }
    }

    pub(super) fn clear(&mut self) {
        self.list.clear();
    }

    /// Adds a row. `before`: what its head has before how many numbers it has.
    pub(super) fn add(&mut self, row: &Row, before: usize) {
        const fn token(token: usize, after: usize) -> u16 {
            (after << 4 | token) as u16
        }
        /// The tokens of up to ten zeros, and how many these are.
        const GAPS: [([u16; 2], usize); 11] = {
            let mut gaps = [([0; 2], 0); 11];
            let mut zeros = 1;
            while zeros < 11 {
                gaps[zeros] = if zeros < 3 { ([0; 2], zeros) } else { ([token(ZEROS, zeros - 3), 0], 1) };
                zeros += 1;
            }
            gaps
        };
        let (places, numbers) = (row.places(), row.numbers());
        let from = self.list.len();
        // The head, a token per number at most, and one that is written without being there.
        self.list.resize(from + 1 + 256 + 1, 0);
        let list = &mut self.list[from..];

        // The row ends with its last number that is not 0.
        let last = places.last().map_or(0, |&at| usize::from(at));
        list[0] = token(HEAD, last << (bits_after(HEAD, SHARES) - 8) | before);
        let mut n = 1;
        // The first place that is not told yet.
        let mut end = 0;
        let mut i = 0;
        while i < places.len() {
            let mut zeros = usize::from(places[i]) - end;
            while zeros >= GAPS.len() {
                let many = zeros.min(138);
                list[n] = token(MANY_ZEROS, many - 11);
                n += 1;
                zeros -= many;
            }
            let (tokens, count) = GAPS[zeros];
            list[n..n + 2].copy_from_slice(&tokens);
            n += count;
            let v = numbers[i];
            list[n] = if SHARES {
                let bits = (v | 1).ilog2();
                token(1 + bits as usize, usize::from(v) - (1 << bits))
            } else {
                token(usize::from(v), 0)
            };
            n += 1;
            end = usize::from(places[i]) + 1;
            i += 1;
            // The same number three times more, or up to ten times.
            while i + 3 <= places.len()
                && (numbers[i..i + 3] == [v; 3]) & (usize::from(places[i + 2]) == end + 2)
            {
                let same = |k: &usize| {
                    numbers.get(i + k) == Some(&v) && usize::from(places[i + k]) == end + k
                };
                let run = 3 + (3..10).take_while(same).count();
                list[n] = token(REPEAT, run - 3);
                n += 1;
                (i, end) = (i + run, end + run);
            }
        }
        // A row of zeros has one of them.
        n += usize::from(places.is_empty());
        self.list.truncate(from + n);
    }

    /// Ends the rows. Returns the bits that all takes.
    pub(super) fn finish(&mut self) -> usize {
        // The same token comes often in a row: its count waits for no other.
        let mut counts = [[0u32; TOKENS + 1]; 4];
        let (fours, rest) = self.list.as_chunks::<4>();
        for tokens in fours.iter().map(|four| &four[..]).chain([rest]) {
            for (counts, token) in counts.iter_mut().zip(tokens) {
                counts[usize::from(token % 16)] += 1;
            }
        }
        let counts: [u32; TOKENS + 1] = core::array::from_fn(|t| counts.iter().map(|c| c[t]).sum());
        self.code = Code::new(&counts[..TOKENS], TOKEN_BITS);
        let after: u32 = counts.iter().enumerate().map(|(t, c)| c * bits_after(t, SHARES)).sum();
        3 * TOKENS + after as usize + self.code.bits
    }

    /// Appends all to `out`, after [`Self::finish`].
    pub(super) fn put(&self, out: &mut Vec<u8>) {
        let mut at = out.len();
        // A token takes 18 bits at most, and the last word goes 8 bytes beyond.
        out.resize(at + 6 + 3 * self.list.len() + 8, 0);
        let (mut acc, mut bits) = (0u64, 0);
        let mut put = |v: u32, n: u32| {
            acc |= u64::from(v) << bits;
            bits += n;
            out[at..at + 8].copy_from_slice(&acc.to_le_bytes());
            at += bits as usize / 8;
            acc >>= bits & !7;
            bits %= 8;
        };
        let mut lens = [0; TOKENS];
        for (&token, &len) in self.code.lens.places().iter().zip(self.code.lens.numbers()) {
            lens[usize::from(token)] = u32::from(len);
        }
        lens.iter().for_each(|&len| put(len, 3));
        // The code of each token, its length, and that with the bits after it.
        let mut codes = core::array::from_fn(|token| (0, 0, bits_after(token, SHARES)));
        let codes: &mut [_; TOKENS + 1] = &mut codes;
        self.code.each(|token, code| {
            let len = code as u32 % 16;
            codes[token].0 = code.checked_shr(64 - len).unwrap_or(0) as u32;
            codes[token].1 = len;
            codes[token].2 += len;
        });
        for &token in &self.list {
            let (code, len, all) = codes[usize::from(token % 16)];
            put(code | u32::from(token >> 4) << len, all);
        }
        let end = at + usize::from(bits != 0);
        out.truncate(end);
    }
}

/// Reads the rows of a [`Description`].
pub(super) struct Rows<const SHARES: bool> {
    /// For the token at the next bits, from bit 0 on: how many bits it takes in all, and from bit
    /// 5 on those of its code; from bit 8 on, how many numbers it stands for, at least; then
    /// [`Self::RUN`] and [`Self::REPEATS`]; from bit 16 on, the number.
    table: [u32; 1 << TOKEN_BITS],
}

impl<const SHARES: bool> Rows<SHARES> {
    /// The bits that follow count numbers. Otherwise they belong to the number.
    const RUN: u32 = 1 << 12;
    /// The number is the one before.
    const REPEATS: u32 = 1 << 13;

    pub(super) fn new(bits: &mut Bits) -> Option<Self> {
        let mut codes = ByLength::new();
        (0..TOKENS).for_each(|token| codes.add(token, 1, bits.take(3) as usize));
        let mut table = [0; 1 << TOKEN_BITS];
        let entry = |token: u8, len: u16| {
            let token = usize::from(token);
            let stands_for = match token {
                ZEROS => 3 << 8 | Self::RUN,
                MANY_ZEROS => 11 << 8 | Self::RUN,
                REPEAT => 3 << 8 | Self::RUN | Self::REPEATS,
                1.. if SHARES => 1 << 8 | 1 << (token + 15),
                _ => 1 << 8 | (token as u32) << 16,
            };
            (u32::from(len) + bits_after(token, SHARES)) | (u32::from(len) << 5) | stands_for
        };
        let some = usize::from(codes.num[0]) < TOKENS;
        (codes.table(TOKEN_BITS, &mut table, entry) && some).then_some(Self { table })
    }

    /// Reads a row of `most` numbers or fewer, and returns how many it has. `put` gets the place of
    /// a number, how many times it comes, and the number: 10 times at most, or up to 138 when it is
    /// 0. `None` when the row has more, or when a run goes on behind its end.
    #[inline(always)]
    pub(super) fn read(
        &self,
        bits: &mut Bits,
        most: usize,
        mut put: impl FnMut(usize, usize, u16),
    ) -> Option<usize> {
        let len = bits.take(8) as usize + 1;
        if len > most {
            return None;
        }
        let (mut at, mut last) = (0, 0);
        while at < len {
            let mut word = bits.word();
            // Three tokens take 51 bits at most.
            for _ in 0..3 {
                let entry = self.table[word as usize % (1 << TOKEN_BITS)];
                let all = entry & 31;
                let after = (word as u32 & ((1 << all) - 1)) >> (entry >> 5 & 7);
                word >>= all;
                bits.skip(all);
                // Which token comes is hard to foresee: no branch depends on it.
                let more = if SHARES { either(entry & Self::RUN != 0, after, 0) } else { after };
                let number = (entry >> 16) as u16 + (after - more) as u16;
                last = either(entry & Self::REPEATS != 0, last, number);
                let run = ((entry >> 8 & 15) + more) as usize;
                put(at, run, last);
                at += run;
                if at >= len {
                    break;
                }
            }
        }
        (at == len).then_some(len)
    }
}

/// Tables that decode literals.
#[repr(C, align(64))]
pub(super) struct LitTables {
    /// One table for all: `symbol << 8 | length` at the next [`ONE_BITS`] bits.
    one: [u16; 1 << ONE_BITS],
    /// One per class. The high three bits of `symbol << 6 | length` already give
    /// the byte offset of the next row (1024 two-byte entries per class).
    classes: [[u16; 1 << CLASS_BITS]; CLASSES],
    /// Which of the two hold tables of this chunk.
    known: [bool; 2],
}

impl LitTables {
    pub(super) const fn new() -> Self {
        Self {
            one: [0; 1 << ONE_BITS],
            classes: [[0; 1 << CLASS_BITS]; CLASSES],
            known: [false; 2],
        }
    }

    /// Forgets the tables: those of the next chunk do not follow from them.
    pub(super) fn forget(&mut self) {
        self.known = [false; 2];
    }

    pub(super) fn knows(&self, by_class: bool) -> bool {
        self.known[usize::from(by_class)]
    }

    /// Reads the tables of one kind.
    pub(super) fn read(&mut self, by_class: bool, bits: &mut Bits) -> Option<()> {
        self.known[usize::from(by_class)] = false;
        let rows = Rows::<false>::new(bits)?;
        let mut codes = ByLength::new();
        let mut read = |codes: &mut ByLength| {
            codes.num = [0; 16];
            rows.read(bits, 256, |at, n, len| codes.add(at, n, usize::from(len)))
        };
        if by_class {
            for table in &mut self.classes {
                let entry = |s: u8, len: u16| u16::from(s) << 6 | len;
                read(&mut codes)?;
                codes.table(CLASS_BITS, table, entry).then_some(())?;
            }
        } else {
            let entry = |s: u8, len: u16| u16::from(s) << 8 | len;
            read(&mut codes)?;
            codes.table(ONE_BITS, &mut self.one, entry).then_some(())?;
        }
        self.known[usize::from(by_class)] = true;
        Some(())
    }

    /// Decodes `out.len()` literals. `src` starts with their streams, one or [`STREAMS`], and may
    /// go on behind them. `ends` has the end of each stream. Returns whether each one held its
    /// literals and nothing else.
    pub(super) fn decode(
        &self,
        by_class: bool,
        src: &[u8],
        ends: &[usize],
        out: &mut [MaybeUninit<u8>],
        wide: bool,
    ) -> bool {
        assert!(self.knows(by_class) && ends.is_sorted() && ends.last().is_some_and(|&e| e <= src.len()));
        macro_rules! run {
            ($streams:literal, $group:literal, $classes:literal) => {{
                let ends = ends.first_chunk().expect("one end per stream");
                #[cfg(target_arch = "x86_64")]
                if wide {
                    // SAFETY: `wide` says that the processor has these instructions.
                    return unsafe { read_wide::<$streams, $group, $classes>(self, src, ends, out) };
                }
                let _ = wide;
                read::<$streams, $group, $classes>(self, src, ends, out)
            }};
        }
        match (by_class, ends.len()) {
            (false, 1) => run!(1, 1, false),
            (false, STREAMS) => run!(8, 8, false),
            (true, STREAMS) => run!(8, 2, true),
            _ => false,
        }
    }
}

/// The 8 bytes at `at`, zeros where `src` has none.
#[inline(always)]
pub(super) fn word_at(src: &[u8], at: usize) -> u64 {
    if let Some(word) = src.get(at..).and_then(|rest| rest.first_chunk()) {
        return u64::from_le_bytes(*word);
    }
    let mut word = [0; 8];
    if let Some(rest) = src.get(at..) {
        word[..rest.len()].copy_from_slice(rest);
    }
    u64::from_le_bytes(word)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
fn read_wide<const S: usize, const G: usize, const BY_CLASS: bool>(
    tables: &LitTables,
    src: &[u8],
    ends: &[usize; S],
    out: &mut [MaybeUninit<u8>],
) -> bool {
    read::<S, G, BY_CLASS>(tables, src, ends, out)
}

/// [`LitTables::decode`] for `S` streams. `G` of them take turns symbol by symbol.
// Cycles per literal on this loop, with BMI2 and without: one table 1.6 and 1.9 with 8 streams in
// turn, 2.4 and 2.5 with 4; by class 2.2 and 2.6 with 8 streams, two at a time.
#[inline(always)]
fn read<const S: usize, const G: usize, const BY_CLASS: bool>(
    tables: &LitTables,
    src: &[u8],
    ends: &[usize; S],
    out: &mut [MaybeUninit<u8>],
) -> bool {
    /// Symbols between two loads: 55 bits at most, in 56 or more that a load leaves.
    const TURN: usize = 5;
    const { assert!(TURN * ONE_BITS <= 56 && TURN * CLASS_BITS <= 56 && S.is_multiple_of(G)) };
    /// Set above the bits of a load: the zeros over it tell how many are gone.
    const MARK: u64 = 1 << 63;

    let first = tables.classes.as_ptr().cast::<u8>();
    let one = tables.one.as_ptr();
    // Takes a symbol off `bits`, which holds a code or more of it. `row`: the table of its class.
    let take = |bits: &mut u64, row: &mut *const u8| -> u8 {
        // SAFETY: the index is as wide as the table. `row` is one of the tables: it starts at the
        // first, and each entry has the place of another.
        unsafe {
            if BY_CLASS {
                let index = *bits as usize & ((1 << CLASS_BITS) - 1);
                const { assert!(CLASS_BITS == 10 && CLASSES == 8) };
                let entry = *row.cast::<u16>().add(index);
                *bits >>= entry & 63;
                *row = first.add(usize::from(entry & 0x3800));
                (entry >> 6) as u8
            } else {
                let entry = *one.add(*bits as usize & ((1 << ONE_BITS) - 1));
                *bits >>= entry & 63;
                (entry >> 8) as u8
            }
        }
    };

    let part = out.len() / S;
    let mut at: [usize; S] = core::array::from_fn(|s| if s == 0 { 0 } else { ends[s - 1] });
    let mut bits = at.map(|at| word_at(src, at) | MARK);
    let mut row = [first; S];
    let mut done = 0;
    // Five symbols take 7 bytes at most off a stream, with the bits of the first one that were
    // gone. The loads of as many turns as this allows stay in `src`.
    while part - done >= TURN {
        let room = at.iter().map(|&at| src.len().saturating_sub(at + 8) / 7).min().unwrap_or(0);
        let turns = room.min((part - done) / TURN);
        if turns == 0 {
            break;
        }
        for _ in 0..turns {
            for group in 0..S / G {
                let of = |s: usize| group * G + s;
                let mut b: [u64; G] = core::array::from_fn(|s| bits[of(s)]);
                let mut r: [*const u8; G] = core::array::from_fn(|s| row[of(s)]);
                for i in 0..TURN {
                    for s in 0..G {
                        let symbol = take(&mut b[s], &mut r[s]);
                        let at = of(s) * part + done + i;
                        // SAFETY: stream `s` fills `part` bytes, and `done + TURN` are at most as
                        // many.
                        unsafe { out.as_mut_ptr().add(at).write(MaybeUninit::new(symbol)) };
                    }
                }
                for s in 0..G {
                    let gone = b[s].leading_zeros() as usize;
                    at[of(s)] += gone / 8;
                    // SAFETY: `at + 8` is at most `src.len()`, by the count of turns.
                    let word = unsafe { src.as_ptr().add(at[of(s)]).cast::<[u8; 8]>().read_unaligned() };
                    bits[of(s)] = (u64::from_le_bytes(word) | MARK) >> (gone % 8);
                    row[of(s)] = r[s];
                }
            }
            done += TURN;
        }
    }

    // The rest of each stream, and all of them close to the end of `src`.
    let mut good = true;
    for s in 0..S {
        let end = if s + 1 == S { out.len() } else { (s + 1) * part };
        let (mut b, mut r, mut at) = (bits[s], row[s], at[s]);
        for five in out[s * part + done..end].chunks_mut(TURN) {
            for symbol in five {
                symbol.write(take(&mut b, &mut r));
            }
            let gone = b.leading_zeros() as usize;
            at += gone / 8;
            b = (word_at(src, at) | MARK) >> (gone % 8);
        }
        // It ends in the byte of its last bit, and the bits after that are zeros.
        let gone = b.leading_zeros() as usize;
        good &= at + usize::from(gone != 0) == ends[s] && b & ((1 << ((8 - gone) % 8)) - 1) == 0;
    }
    good
}

/// The entropy of symbols with these counts, in 1/4096 bit.
pub(super) fn entropy(counts: &[u32; 256]) -> u64 {
    let log = log2_q12(counts.iter().sum());
    counts.iter().map(|&c| u64::from(c) * u64::from(log - log2_q12(c))).sum()
}

/// Literals by symbol and class, for [`STREAMS`] streams of `lits`. `None` for noise: an eighth of
/// them, counted first, tells that no code makes them 1/64 shorter.
pub(super) fn class_counts(lits: &[u8]) -> Option<[[u32; CLASSES]; 256]> {
    /// Literals of a stream in a turn, and how many of them are counted first.
    const TURN: usize = 256;
    const FIRST: usize = TURN / 8;
    type Counts = [u32; 256 * CLASSES];
    // A literal and the one before it, read as one number: `symbol << 3 | before >> 5`.
    let count = |counts: &mut Counts, pair| counts[usize::from(u16::from_le_bytes(pair) >> 5)] += 1;
    let part = lits.len() / STREAMS;
    let pairs = part.saturating_sub(1);
    let count_places = |counts: &mut Counts, from: usize, to: usize| {
        // All streams in turn: the same pair twice in a row waits for its own last count.
        for i in from.min(pairs)..to.min(pairs) {
            for s in 0..STREAMS {
                // SAFETY: the pair lies in stream `s`, which has `part` literals or more.
                let pair = unsafe { lits.as_ptr().add(s * part + i).cast::<[u8; 2]>().read_unaligned() };
                count(counts, pair);
            }
        }
    };
    // Where each turn starts, and those it counts first. They move on from turn to turn, or records
    // of its length would show the same field of theirs each time.
    let turns = (0..pairs).step_by(TURN).enumerate();
    let turns = turns.map(|(i, turn)| (turn, turn + i * FIRST % TURN));
    let mut counts = [0; 256 * CLASSES];
    for (_, first) in turns.clone() {
        count_places(&mut counts, first, first + FIRST);
    }
    if is_noise(counts.as_chunks().0) {
        return None;
    }
    for (turn, first) in turns {
        count_places(&mut counts, turn, first);
        count_places(&mut counts, first + FIRST, turn + TURN);
    }
    // The first literal of each stream, and those left behind the last.
    for i in (0..STREAMS * part).step_by(part.max(1)) {
        count(&mut counts, [0, lits[i]]);
    }
    for i in STREAMS * part..lits.len() {
        count(&mut counts, [if i == 0 { 0 } else { lits[i - 1] }, lits[i]]);
    }
    let (rows, _) = counts.as_chunks();
    Some(core::array::from_fn(|s| rows[s]))
}

/// Whether literals of which these are a sample take 63/64 of their bytes or more in any code.
fn is_noise(by_class: &[[u32; CLASSES]]) -> bool {
    // A sample has less entropy than what it is of, by about 3/4 bit for each symbol in it.
    let least = |counts: &[u32; 256]| {
        entropy(counts) + 3 * 1024 * counts.iter().filter(|&&c| c != 0).count() as u64
    };
    let all: [u32; 256] = core::array::from_fn(|s| by_class[s].iter().sum());
    let most = u64::from(all.iter().sum::<u32>()) * (4096 * 8 / 64 * 63);
    let class = |class: usize| least(&core::array::from_fn(|s| by_class[s][class]));
    least(&all) > most && (0..CLASSES).map(class).sum::<u64>() > most
}

/// Bytes that `n` literals may take in a stream, with the last word behind them.
const fn most_bytes(n: usize) -> usize {
    (n * ONE_BITS).div_ceil(8) + 8
}

/// Writes `lits` in the `S` streams [`LitTables::decode`] reads, after their sizes. `codes` has
/// the code of each symbol, or with `BY_CLASS`, at `symbol << 3 | class`, that of a symbol in a
/// class. All literals have one.
pub(super) fn put_streams<const S: usize, const BY_CLASS: bool>(
    lits: &[u8],
    codes: &[u64],
    out: &mut Vec<u8>,
    wide: bool,
) {
    assert!(codes.len() == if BY_CLASS { 256 * CLASSES } else { 256 });
    let sizes = out.len();
    out.resize(sizes + 2 * S, 0);
    let part = lits.len() / S;
    let stream = |s: usize| match s + 1 {
        next if next < S => &lits[s * part..next * part],
        next if next == S => &lits[s * part..],
        _ => &[],
    };
    for s in (0..S).step_by(2) {
        // Two at a time, the second behind the most the first may take. Then it moves down.
        let two = [stream(s), stream(s + 1)];
        let gap = most_bytes(two[0].len());
        out.reserve(gap + most_bytes(two[1].len()));
        let to = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        // SAFETY: `to` has the room asked for, for both, and `wide` says that the processor has
        // the instructions. `lens` bytes are written at each place.
        unsafe {
            let places = [to, to.add(gap)];
            #[cfg(target_arch = "x86_64")]
            let lens = if wide {
                put_wide::<BY_CLASS>(two, codes, places)
            } else {
                put::<BY_CLASS>(two, codes, places)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let lens = {
                let _ = wide;
                put::<BY_CLASS>(two, codes, places)
            };
            core::ptr::copy(places[1], to.add(lens[0]), lens[1]);
            out.set_len(out.len() + lens[0] + lens[1]);
            for (size, len) in out[sizes + 2 * s..sizes + 2 * S].as_chunks_mut().0.iter_mut().zip(lens) {
                *size = u16::try_from(len).expect("a stream below 64 KiB").to_le_bytes();
            }
        }
    }
}

/// # Safety
/// That of [`put`], and the processor has the instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn put_wide<const BY_CLASS: bool>(
    lits: [&[u8]; 2],
    codes: &[u64],
    to: [*mut u8; 2],
) -> [usize; 2] {
    // SAFETY: the same contract.
    unsafe { put::<BY_CLASS>(lits, codes, to) }
}

/// Writes two streams, symbol by symbol in turn, each at its place in `to`. Returns their sizes.
///
/// # Safety
/// Each place is good for [`most_bytes`] of its literals. `codes` has 256 entries, or 2048 by
/// class.
#[inline(always)]
unsafe fn put<const BY_CLASS: bool>(
    lits: [&[u8]; 2],
    codes: &[u64],
    to: [*mut u8; 2],
) -> [usize; 2] {
    /// Symbols between two words. The bits that wait, less than 8, and theirs stay clear of the
    /// four lowest: the lengths of the codes get there.
    const fn turn(by_class: bool) -> usize {
        (64 - 4 - 7) / if by_class { CLASS_BITS } else { ONE_BITS }
    }
    struct Stream {
        end: *mut u8,
        /// The last bits, from the highest down.
        acc: u64,
        /// How many of them wait, in the low byte.
        bits: u64,
    }
    impl Stream {
        #[inline(always)]
        fn add(&mut self, code: u64) {
            self.acc = self.acc >> (code & 63) | code;
            self.bits = self.bits.wrapping_add(code);
        }
        /// # Safety
        /// 8 bytes can be written at `self.end`.
        #[inline(always)]
        unsafe fn flush(&mut self) {
            let bits = self.bits & 0xFF;
            // SAFETY: the caller grants the 8 bytes, and the end moves by 7 at most.
            unsafe {
                let word = self.acc >> (bits.wrapping_neg() & 63);
                self.end.cast::<[u8; 8]>().write_unaligned(word.to_le_bytes());
                self.end = self.end.add((bits / 8) as usize);
            }
            self.bits = bits % 8;
        }
    }
    let code = |lits: &[u8], i: usize| {
        // SAFETY: `i` is a place in `lits`, after the first by class. The index is below 256, or
        // 2048 by class.
        unsafe {
            let from = lits.as_ptr().add(i);
            *codes.get_unchecked(if BY_CLASS {
                usize::from(u16::from_le_bytes(from.sub(1).cast::<[u8; 2]>().read_unaligned()) >> 5)
            } else {
                usize::from(*from)
            })
        }
    };
    let turn = const { turn(BY_CLASS) };
    let mut streams = to.map(|end| Stream { end, acc: 0, bits: 0 });
    let mut i = 0;
    // SAFETY: the words lie in the room: whole codes come before each.
    unsafe {
        if BY_CLASS {
            for (stream, lits) in streams.iter_mut().zip(lits) {
                if let Some(&first) = lits.first() {
                    stream.add(codes[usize::from(first) << 3]);
                    stream.flush();
                }
            }
            i = 1;
        }
        let [a, b] = &mut streams;
        while i + turn <= lits[0].len().min(lits[1].len()) {
            for k in i..i + turn {
                a.add(code(lits[0], k));
                b.add(code(lits[1], k));
            }
            a.flush();
            b.flush();
            i += turn;
        }
        for (stream, lits) in streams.iter_mut().zip(lits) {
            let mut i = i;
            while i < lits.len() {
                for i in i..lits.len().min(i + turn) {
                    stream.add(code(lits, i));
                }
                stream.flush();
                i += turn;
            }
        }
        core::array::from_fn(|s| {
            streams[s].end.offset_from_unsigned(to[s]) + usize::from(streams[s].bits != 0)
        })
    }
}

/// Bits that literals with these counts take in codes made for others; `None` when a symbol has
/// none.
pub(super) fn cost(counts: &[u32], codes: &[u64]) -> Option<usize> {
    let mut bits = 0u64;
    let mut missing = false;
    for (&c, &code) in counts.iter().zip(codes) {
        missing |= c != 0 && code == NO_CODE;
        bits += u64::from(c) * (code & 15);
    }
    (!missing).then_some(bits as usize)
}

/// Reads the sizes of `streams` streams from the front of `src`. Returns where each one ends behind
/// them, and how many bytes the sizes take.
pub(super) fn stream_ends(src: &[u8], streams: usize) -> Option<([usize; STREAMS], usize)> {
    let (sizes, streams) = src.split_at_checked(2 * streams)?;
    let mut ends = [0; STREAMS];
    let mut end = 0;
    for (e, size) in ends.iter_mut().zip(sizes.as_chunks::<2>().0) {
        end += usize::from(u16::from_le_bytes(*size));
        *e = end;
    }
    (end <= streams.len()).then_some((ends, sizes.len()))
}
