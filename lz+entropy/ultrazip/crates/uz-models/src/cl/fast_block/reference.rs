//! A second decoder of fast blocks, for the tests. It is written after the description of the
//! format, one bit at a time, and shares nothing with the first one but the default tables.

use super::super::get_varint_u32;
use super::seq::DEFAULT;
use std::collections::BTreeSet;

/// Reads bits, the lowest of each byte first, and zeros past the end.
struct Bits<'a> {
    src: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> usize {
        let bit = |at: usize| self.src.get(at / 8).map_or(0, |byte| usize::from(byte >> (at % 8) & 1));
        let bits = (0..n as usize).map(|i| bit(self.at + i) << i).sum();
        self.at += n as usize;
        bits
    }
    /// The byte they end at, when only zeros fill up the last one.
    fn finish(mut self) -> Option<usize> {
        let end = self.at.div_ceil(8);
        (self.take((8 * end - self.at) as u32) == 0 && end <= self.src.len()).then_some(end)
    }
}

/// A prefix code: the symbol of each code, at `1 << length | code`.
#[derive(Clone)]
struct Prefix(Vec<Option<usize>>);

impl Prefix {
    /// From the length of each code. `None` when one has more than `most` bits, or when the code
    /// is not complete.
    fn new(lens: &[usize], most: u32) -> Option<Self> {
        if lens.iter().filter(|&&len| len != 0).count() < 2 {
            // A symbol alone takes no bit. Without any, all that is read is a 0.
            let alone = lens.iter().position(|&len| len != 0).unwrap_or(0);
            return lens.iter().all(|&len| len < 2).then(|| Self(vec![None, Some(alone)]));
        }
        let mut symbols = vec![None; 2 << most];
        let mut places = vec![0];
        for len in 1..=most as usize {
            let with: Vec<_> = places.iter().map(|place| place | 1 << (len - 1)).collect();
            places.extend(with);
            let these: Vec<_> = (0..lens.len()).filter(|&s| lens[s] == len).collect();
            if these.len() > places.len() {
                return None;
            }
            for (&s, code) in these.iter().zip(places.drain(..these.len())) {
                symbols[1 << len | code] = Some(s);
            }
        }
        (places.is_empty() && lens.iter().all(|&len| len <= most as usize)).then_some(Self(symbols))
    }

    fn read(&self, bits: &mut Bits) -> usize {
        let (mut len, mut code) = (0, 0);
        loop {
            if let Some(symbol) = self.0[1 << len | code] {
                return symbol;
            }
            code |= bits.take(1) << len;
            len += 1;
        }
    }
}

/// Reads the code of the tokens of a description.
fn tokens(bits: &mut Bits) -> Option<Prefix> {
    let lens: Vec<_> = (0..15).map(|_| bits.take(3)).collect();
    lens.iter().any(|&len| len != 0).then(|| Prefix::new(&lens, 7))?
}

/// Reads a row of `most` numbers at most, zeros left out at its end: lengths, or shares.
fn row(tokens: &Prefix, bits: &mut Bits, most: usize, shares: bool) -> Option<Vec<usize>> {
    let len = bits.take(8) + 1;
    let mut row = Vec::new();
    while row.len() < len {
        let (times, number) = match tokens.read(bits) {
            12 => (3 + bits.take(3), 0),
            13 => (11 + bits.take(7), 0),
            14 => (3 + bits.take(3), row.last().copied().unwrap_or(0)),
            size @ 1.. if shares => (1, 1 << (size - 1) | bits.take(size as u32 - 1)),
            number => (1, number),
        };
        row.extend(core::iter::repeat_n(number, times));
    }
    (len <= most && row.len() == len).then_some(row)
}

/// For each of 512 states: its code, how many bits the next state takes, and the least of these.
type Table = Vec<(usize, u32, usize)>;

/// The table of codes with these numbers of states, 512 in all.
fn table(shares: &[usize]) -> Table {
    let mut code_of = vec![0; 512];
    let list = shares.iter().enumerate().flat_map(|(code, &n)| core::iter::repeat_n(code, n));
    list.enumerate().for_each(|(i, code)| code_of[i * 323 % 512] = code);
    let mut next = shares.to_vec();
    let state = |code: usize| {
        let bits = 9 - next[code].ilog2();
        next[code] += 1;
        (code, bits, ((next[code] - 1) << bits) - 512)
    };
    code_of.into_iter().map(state).collect()
}

/// The least number of each code of a length and its raw bits: `exact` codes of one number each,
/// then these.
fn lengths(exact: usize, bits: &[u32]) -> Vec<(usize, u32)> {
    let mut next = 0;
    let code = |&bits: &u32| {
        next += 1 << bits;
        (next - (1 << bits), bits)
    };
    core::iter::repeat_n(&0, exact).chain(bits).map(code).collect()
}

/// The least new offset of a code, its raw bits, and how far apart the offsets are.
fn offsets(code: usize, low: bool) -> (usize, u32, usize) {
    match code {
        ..8 => (code - 3, 0, 1),
        _ if low => ((1 << (code / 4)) + code % 4 + 1, code as u32 / 4 - 2, 4),
        _ => (((2 + code % 2) << (code / 2 - 3)) + 1, code as u32 / 2 - 3, 1),
    }
}

#[derive(Default)]
pub(super) struct Reference {
    /// The last table for all literals, and those of the last block that had one for each class.
    lits: [Vec<Prefix>; 2],
    /// The last tables of sequences, and whether the offsets had codes of the second kind.
    seqs: Option<([Table; 5], bool)>,
    /// What the blocks decoded so far had, for the tests to count on.
    pub(super) seen: BTreeSet<String>,
}

impl Reference {
    /// Forgets the tables, at the start of a chunk.
    pub(super) fn forget(&mut self) {
        (self.lits, self.seqs) = Default::default();
    }

    /// Decodes a block of `len` bytes that follows `history`. `None` when it makes no sense.
    pub(super) fn decode(
        &mut self,
        payload: &[u8],
        history: &[u8],
        len: usize,
        reps: &mut [u32; 4],
    ) -> Option<Vec<u8>> {
        let mut at = 1;
        let flags = *payload.first()?;
        let n_lits = get_varint_u32(payload, &mut at)? as usize;
        let last = get_varint_u32(payload, &mut at)? as usize;
        if len > 128 << 10 || flags > 15 || matches!(flags, 4.. if flags & 3 < 2) {
            return None;
        }
        if n_lits > len || last > n_lits || last < len && n_lits + 3 > len {
            return None;
        }
        let lits = self.literals(payload, &mut at, flags, n_lits)?;
        let mut left = &lits[..];
        // Offsets reach into the history: it is there when they do.
        let mut out = Vec::new();
        if last < len {
            self.tables(payload, &mut at)?;
            for (ll, ml, off) in self.sequences(payload, at, len - last, reps)? {
                let (these, others) = left.split_at_checked(ll)?;
                left = others;
                out.extend_from_slice(these);
                for _ in 0..ml {
                    let from = (history.len() + out.len()).checked_sub(off)?;
                    out.push(if from < history.len() { history[from] } else { out[from - history.len()] });
                }
            }
        } else if at != payload.len() {
            return None;
        }
        out.extend_from_slice(left);
        (left.len() == last).then_some(out)
    }

    fn literals(&mut self, payload: &[u8], at: &mut usize, flags: u8, n: usize) -> Option<Vec<u8>> {
        self.seen.insert(format!("literals {flags}"));
        let mut take = |n: usize| {
            let bytes = payload.get(*at..*at + n)?;
            *at += n;
            Some(bytes)
        };
        if flags & 3 < 2 {
            return Some(if flags == 0 { take(n)?.to_vec() } else { vec![take(1)?[0]; n] });
        }
        let by_class = flags & 3 == 3;
        let tables = &mut self.lits[usize::from(by_class)];
        if flags & 4 == 0 {
            let mut bits = Bits { src: payload, at: 8 * *at };
            let tokens = tokens(&mut bits)?;
            let (count, most) = if by_class { (8, 10) } else { (1, 11) };
            tables.clear();
            for _ in 0..count {
                let lens = row(&tokens, &mut bits, 256, false)?;
                tables.push(Prefix::new(&lens, most)?);
                self.seen.extend(lens.iter().map(|len| format!("codes of {len} bits, {count} tables")));
            }
            *at = bits.finish()?;
        }
        let streams = if flags & 8 == 0 { 8 } else { 1 };
        if tables.is_empty() || by_class && streams == 1 {
            return None;
        }
        let mut take = |n: usize| {
            let bytes = payload.get(*at..*at + n)?;
            *at += n;
            Some(bytes)
        };
        let sizes = take(2 * streams)?;
        let mut lits = Vec::new();
        for (i, size) in sizes.chunks(2).enumerate() {
            let size = usize::from(size[0]) | usize::from(size[1]) << 8;
            let mut bits = Bits { src: take(size)?, at: 0 };
            let end = if i + 1 == streams { n } else { n / streams * (i + 1) };
            let mut class = 0;
            while lits.len() < end {
                let lit = tables[class].read(&mut bits);
                class = if by_class { lit >> 5 } else { 0 };
                lits.push(lit as u8);
            }
            if bits.finish()? != size {
                return None;
            }
        }
        Some(lits)
    }

    /// Reads the tables of the sequences.
    fn tables(&mut self, payload: &[u8], at: &mut usize) -> Option<()> {
        let mut byte = || {
            *at += 1;
            payload.get(*at - 1).copied()
        };
        let first = byte()?;
        let more = if first & 0x80 != 0 { byte()? } else { 4 | 4 << 3 };
        let low = first & 0x40 != 0;
        let sources = [first & 3, first >> 2 & 3, first >> 4 & 3, more & 7, more >> 3];
        let codes = [47, 77, if low { 108 } else { 58 }, 47, 77];
        let default = |i: usize| table(&DEFAULT[if i == 2 && low { 5 } else { i }].map(usize::from));
        let old = self.seqs.take();
        if sources[3..].iter().any(|&source| source > 4)
            || sources.contains(&3) && old.is_none()
            || sources[2] == 3 && old.as_ref().is_some_and(|&(_, was_low)| was_low != low)
        {
            return None;
        }
        let mut tables: [Table; 5] = Default::default();
        for i in 0..5 {
            tables[i] = match sources[i] {
                0 => default(i),
                1 => {
                    let mut shares = vec![0; codes[i]];
                    *shares.get_mut(usize::from(byte()?))? = 512;
                    table(&shares)
                }
                3 => old.as_ref()?.0[i].clone(),
                _ => Vec::new(),
            };
        }
        if sources.contains(&2) {
            let mut bits = Bits { src: payload, at: 8 * *at };
            let tokens = tokens(&mut bits)?;
            for i in (0..5).filter(|&i| sources[i] == 2) {
                let sum = 32 << bits.take(3);
                let shares = row(&tokens, &mut bits, codes[i], true)?;
                if sum > 512 || shares.iter().sum::<usize>() != sum {
                    return None;
                }
                self.seen.insert(format!("shares of {sum}"));
                tables[i] = table(&shares.iter().map(|n| n * 512 / sum).collect::<Vec<_>>());
            }
            *at = bits.finish()?;
        }
        for i in (3..5).filter(|&i| sources[i] == 4) {
            tables[i] = match sources[i - 3] {
                0 => default(i),
                3 => old.as_ref()?.0[i].clone(),
                _ => tables[i - 3].clone(),
            };
        }
        for (i, source) in sources.into_iter().enumerate() {
            let of = if source == 4 { format!(" as {}", sources[i - 3]) } else { String::new() };
            self.seen.insert(format!("table {i} source {source}{of}"));
        }
        self.seen.insert(format!("low offsets: {low}"));
        self.seqs = Some((tables, low));
        Some(())
    }

    /// The sequences behind the tables, which make `len` bytes: literals, match and offset.
    fn sequences(
        &mut self,
        payload: &[u8],
        at: usize,
        len: usize,
        reps: &mut [u32; 4],
    ) -> Option<Vec<(usize, usize, usize)>> {
        let ll_codes = lengths(32, &[3, 3, 4, 5, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        let ml_codes = lengths(62, &[3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]);
        let (tables, low) = self.seqs.as_ref()?;
        let mut bits = Bits { src: payload, at: 8 * at };
        // One bit that is set, in the first byte, tells where they start.
        while bits.take(1) == 0 {
            if bits.at == 8 * at + 8 {
                return None;
            }
        }
        let mut states = [0; 3].map(|_| bits.take(9));
        let mut recent = reps.to_vec();
        let mut seqs = Vec::new();
        let mut made = 0;
        while made < len {
            let mut code = |table: usize, bits: &mut Bits| {
                let state = &mut states[table % 3];
                let (code, n, least) = tables[table][*state];
                *state = least + bits.take(n);
                code
            };
            let of = code(2, &mut bits);
            let new = (of > 3).then(|| {
                let (base, n, apart) = offsets(of, *low);
                base + bits.take(n) * apart
            });
            let kind = if new.is_none() { 3 } else { 0 };
            let (ll_base, ll_bits) = ll_codes[code(kind, &mut bits)];
            let (ml_base, ml_bits) = ml_codes[code(kind + 1, &mut bits)];
            let ml = 3 + ml_base + bits.take(ml_bits);
            let ll = ll_base + bits.take(ll_bits);
            let off = match new {
                Some(off) => {
                    recent.pop();
                    off
                }
                // Behind a match, the last offset comes last.
                None => recent.remove(if ll == 0 { (of + 1) % 4 } else { of }) as usize,
            };
            recent.insert(0, off as u32);
            made += ll + ml;
            seqs.push((ll, ml, off));
        }
        reps.copy_from_slice(&recent);
        (made == len && states == [0; 3] && bits.at == 8 * payload.len()).then_some(seqs)
    }
}
