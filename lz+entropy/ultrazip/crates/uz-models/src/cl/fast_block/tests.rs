//! Round trips of literals, sequences and chunks, and damaged blocks. Each block goes through both
//! encoders and both decoders, with the loops for AVX2 and without, and through [`Reference`].

use super::super::audit::{inspect_chunk, BlockBreakdown};
use super::super::tests::{assert_prefixes, chunk, noise, token_records, u32_records, words};
use super::huff::{Row, Rows, CLASS_BITS, ONE_BITS};
use super::reference::Reference;
use super::seq::{probe::any_plan, DEFAULT};
use super::*;
use crate::traits::Block;

/// Many more cases without the checks of a debug build, which make them slow.
const fn cases(debug: usize, release: usize) -> usize {
    if cfg!(debug_assertions) { debug } else { release }
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
    /// 0 to `n - 1`.
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// 0 to `most`, as often with few bits as with many.
    fn size(&mut self, most: usize) -> usize {
        let bits = self.below((most + 1).ilog2() as usize + 2);
        self.below(1 << bits).min(most)
    }
}

/// Makes a literal from random bits and the one before.
type Literal = fn(u64, u8) -> u8;

const ALL: Literal = |bits, _| bits as u8;
const LETTERS: Literal = |bits, _| b'a' + (bits % 26) as u8;
/// Each symbol half as often as the one before: codes of all lengths.
const HALVES: Literal = |bits, _| bits.trailing_zeros() as u8;
/// The same in a class that follows from the literal before.
const CLASSED: Literal =
    |bits, before| (before >> 5).wrapping_add(1) << 5 | bits.trailing_zeros().min(12) as u8;
const SAME_BYTE: Literal = |_, _| 7;
/// Four letters in lines: 2.05 bits each, where a prefix code takes 2.25.
const BASES: Literal = |bits, _| if bits >> 8 & 63 == 0 { b'\n' } else { b"ACGT"[bits as usize % 4] };
const LITERALS: [Literal; 5] = [ALL, LETTERS, HALVES, CLASSED, SAME_BYTE];

fn literals(rng: &mut Rng, literal: Literal, n: usize) -> Vec<u8> {
    let mut before = 0;
    (0..n)
        .map(|_| {
            before = literal(rng.next(), before);
            before
        })
        .collect()
}

/// A sequence: its literals, the length of its match, the number of its offset among the last four,
/// 4 for a new one, and the offset.
type Seq = (usize, usize, u8, u32);

/// What the sequences of a block are like.
struct Shape {
    literal: Literal,
    /// Most literals of a sequence.
    lits: usize,
    shortest: usize,
    longest: usize,
    /// How many of eight repeat an offset.
    again: usize,
    /// The farthest new offset. Most are a multiple of `unit`.
    far: usize,
    unit: usize,
}

impl Shape {
    fn any(rng: &mut Rng) -> Self {
        let longest = 3 + rng.size(200) * if rng.below(8) == 0 { 60 } else { 1 };
        Self {
            literal: LITERALS[rng.below(5)],
            lits: rng.size(40) * if rng.below(8) == 0 { 100 } else { 1 },
            shortest: 3,
            longest,
            again: rng.below(9),
            far: 1 + rng.size(1 << 17),
            unit: 1 << rng.below(4),
        }
    }

    /// Appends a block of `len` bytes to `made`, with matches where they are by construction.
    /// Returns its sequences.
    fn block(&self, rng: &mut Rng, made: &mut Vec<u8>, mut reps: [u32; 4], len: usize) -> Vec<Seq> {
        let end = made.len() + len;
        let most = rng.size(len);
        let mut seqs = Vec::new();
        while seqs.len() < most {
            let ll = rng.size(self.lits);
            let left = (end - made.len()).saturating_sub(ll);
            // Some blocks end with a match.
            let most = if rng.below(4) == 0 { left } else { usize::MAX };
            let ml = (self.shortest + rng.size(self.longest - self.shortest)).min(most);
            let out = made.len() + ll;
            if ml < self.shortest || ml > left || out == 0 {
                break;
            }
            made.extend(literals(rng, self.literal, ll));
            let mut which = if rng.below(8) < self.again { rng.below(4) } else { 4 };
            if which < 4 && reps[which] as usize > out {
                which = 4;
            }
            let off = if which < 4 {
                reps[which] as usize
            } else {
                let off = 1 + rng.size(self.far.min(out) - 1);
                if rng.below(4) == 0 { off } else { off.next_multiple_of(self.unit).min(out) }
            };
            (0..ml).for_each(|_| made.push(made[made.len() - off]));
            apply_rep_update(&mut reps, which as u8, off as u32);
            seqs.push((ll, ml, which as u8, off as u32));
        }
        made.extend(literals(rng, self.literal, end - made.len()));
        seqs
    }
}

/// Gives an encoder the parse of a block. Returns how many literals follow the last match.
fn load(encoder: &mut Encoder, block: &[u8], seqs: &[Seq]) -> usize {
    // The sink copies 16 bytes at a time.
    let raw = [block, &[0; 32]].concat();
    let mut sink = encoder.start(raw.len());
    let mut at = 0;
    for &(ll, ml, which, off) in seqs {
        let new = which == 4;
        let offset = if new { Packed::new_offset(off) } else { Packed::again(which.into(), ll) };
        // SAFETY: the sequences lie in the block, 32 bytes before the end of `raw`.
        unsafe { sink.push(raw[at..].as_ptr(), ll, ml - 2, offset) };
        at += ll + ml;
    }
    sink.finish(&block[at..]);
    block.len() - at
}

/// All that codes and decodes the blocks of a chunk.
struct Rig {
    encoders: Vec<Encoder>,
    /// With the buffer of the literals.
    decoders: Vec<(Box<Decoder>, Vec<u8>)>,
    reference: Reference,
    /// The bytes decoded, and the last offsets.
    made: Vec<u8>,
    reps: [u32; 4],
}

impl Rig {
    fn new() -> Self {
        let loops: &[bool] = if has_wide() { &[false, true] } else { &[false] };
        let decoder = |&wide: &bool| {
            let mut decoder = Decoder::new();
            decoder.wide = wide;
            (decoder, Vec::new())
        };
        Self {
            encoders: loops.iter().map(|&wide| Encoder { wide, ..Encoder::new() }).collect(),
            decoders: loops.iter().map(decoder).collect(),
            reference: Reference::default(),
            made: Vec::new(),
            reps: [1, 4, 8, 16],
        }
    }

    /// Starts a chunk, with `history` as if blocks had made it.
    fn start(&mut self, history: Vec<u8>) {
        self.encoders.iter_mut().for_each(Encoder::forget);
        self.decoders.iter_mut().for_each(|(decoder, _)| decoder.forget());
        self.reference.forget();
        (self.made, self.reps) = (history, [1, 4, 8, 16]);
    }

    /// The payload of a block, with the tables the encoder would choose, or those `rng` picks.
    fn code(&mut self, block: &[u8], seqs: &[Seq], rng: Option<&mut Rng>) -> Vec<u8> {
        let seed = rng.map(|rng| rng.next());
        let mut payloads = self.encoders.iter_mut().map(|encoder| {
            let last = load(encoder, block, seqs);
            let lits = encoder.lit_coder.plan(&encoder.lits);
            let seqs = (!seqs.is_empty()).then(|| match seed.map(Rng) {
                Some(mut rng) => any_plan(&encoder.seq_coder, &encoder.seqs, |n| rng.below(n)),
                None => encoder.seq_coder.plan(&encoder.seqs),
            });
            encoder.code(block, last, &lits, seqs.as_ref());
            encoder.bb.encoded.clone()
        });
        let payload = payloads.next().unwrap();
        assert!(payloads.all(|other| other == payload), "the loops do not write the same");
        payload
    }

    /// Decodes a block of `len` bytes, in a chunk with `behind` bytes after it, and to an output
    /// with room for `spare` more. Returns what all decoders make of it, `None` when all refuse it.
    fn decode(&mut self, payload: &[u8], len: usize, behind: usize, spare: usize) -> Option<Vec<u8>> {
        let mut reps = self.reps;
        let block = self.reference.decode(payload, &self.made, len, &mut reps);
        let src: Box<[u8]> = [&[1, 2, 3], payload, &vec![0xA5; behind]].concat().into();
        let span = self.made.len()..self.made.len() + len;
        let room = span.end + spare;
        // Bytes to watch behind the room, or none, for a build that watches the heap.
        let guard = 64 * (room % 2);
        for (decoder, buf) in &mut self.decoders {
            let mut dst = vec![0x5A; room + guard].into_boxed_slice();
            dst[..span.start].copy_from_slice(&self.made);
            let mut these_reps = self.reps;
            // SAFETY: `dst` has the room, and all of it is initialized.
            let result = unsafe {
                let (body, to, left) = (3..3 + payload.len(), dst.as_mut_ptr(), &mut { usize::MAX });
                decoder.decode(&src, body, to, room, span.clone(), &mut these_reps, buf, left)
            };
            let what = format!("{len} bytes at {}, wide: {}", span.start, decoder.wide);
            match &block {
                Some(block) => {
                    assert!(result.is_ok(), "{what}: refused");
                    assert!(dst[span.clone()] == block[..], "{what}: other bytes");
                    assert_eq!(these_reps, reps, "{what}: offsets");
                }
                None => assert!(result.is_err(), "{what}: not refused"),
            }
            assert!(dst[..span.start] == self.made && dst[room..].iter().all(|&b| b == 0x5A), "{what}");
        }
        if let Some(block) = &block {
            self.made.extend_from_slice(block);
            self.reps = reps;
        }
        block
    }

    /// Codes a block and decodes it again, with few or many bytes behind it.
    fn round_trip(&mut self, block: &[u8], seqs: &[Seq], rng: &mut Rng, any: bool) {
        let payload = self.code(block, seqs, any.then_some(&mut *rng));
        let [behind, spare] = [40, 200].map(|most| rng.below(2) * rng.below(most));
        let decoded = self.decode(&payload, block.len(), behind, spare);
        assert!(decoded.as_deref() == Some(block), "{} sequences", seqs.len());
    }

    /// Whether any block had this.
    fn saw(&self, what: &str) -> bool {
        self.reference.seen.contains(what)
    }
}

#[test]
fn literals_of_any_number_round_trip() {
    let mut rng = Rng(1);
    let mut rig = Rig::new();
    for literal in LITERALS {
        let pool = literals(&mut rng, literal, 2 * 4096);
        let (mut n, mut count) = (0, 0);
        while n <= 4096 {
            if count % 8 == 0 {
                rig.start(vec![0; 40]);
            }
            count += 1;
            let mut block = pool[n..2 * n].to_vec();
            // Alone, or in front of a match.
            rig.round_trip(&block, &[], &mut rng, false);
            let made = [&rig.made[..], &block].concat();
            block.extend_from_slice(&made[made.len() - 40..][..5]);
            rig.round_trip(&block, &[(n, 5, 4, 40)], &mut rng, false);
            n += 1 + n / cases(32, 5000);
        }
    }
    // As they are, one byte for all, one stream and eight with one table, by class, and all that
    // have tables with the last ones too.
    for flags in [0, 1, 2 | 8, 2, 3, 2 | 4 | 8, 2 | 4, 3 | 4] {
        assert!(rig.saw(&format!("literals {flags}")), "flags {flags}");
    }
    for (most, tables) in [(ONE_BITS, 1), (CLASS_BITS, 8)] {
        for len in 1..=most {
            assert!(rig.saw(&format!("codes of {len} bits, {tables} tables")), "{len} bits of {most}");
        }
    }
}

/// Literals are counted in turns, which must not show. Only noise is not counted to its end, and
/// records that have some of it are none.
#[test]
fn literals_are_counted_by_class() {
    // The highest bit is 0 three times of four, or follows from the literal before as often.
    const SKEWED: Literal = |bits, _| bits as u8 & !((bits >> 8) as u8 & 0x80);
    const FOLLOWING: Literal = |bits, before| SKEWED(bits, before) ^ (before & 0x20) << 2;
    let mut rng = Rng(15);
    for (kind, literal) in LITERALS.into_iter().chain([BASES, SKEWED, FOLLOWING]).enumerate() {
        let is_noise = kind == 0;
        let pool = literals(&mut rng, literal, MAX_BLOCK);
        for part in [0, 1, 2, 32, 33, 34, 255, 256, 257, 288, 289, 290, 512, 513, 514, 2500, 4096, 16_383] {
            for lits in [0, 1, 7].map(|more| &pool[..STREAMS * part + more]) {
                let mut counts = [[0; CLASSES]; 256];
                for (i, &lit) in lits.iter().enumerate() {
                    let first = i == 0 || part > 0 && i < STREAMS * part && i % part == 0;
                    let class = if first { 0 } else { lits[i - 1] >> 5 };
                    counts[usize::from(lit)][usize::from(class)] += 1;
                }
                match huff::class_counts(lits) {
                    Some(counted) => assert!(counted == counts, "{} literals", lits.len()),
                    None => assert!(is_noise, "{} literals that are none", lits.len()),
                }
            }
        }
        assert_eq!(huff::class_counts(&pool).is_none(), is_noise);
    }
    for len in [64, 96, 128, 256, 288, 512, 544, 1024, 2048, 2080, 4096] {
        // A field of noise in half of the record or less, and letters.
        for (from, noise) in [(0, len / 2), (0, 32), (len / 2, len / 2), (len - 32, 32), (rng.below(len / 2), len / 2)] {
            let mut lits = literals(&mut rng, LETTERS, MAX_BLOCK);
            for record in lits.chunks_exact_mut(len) {
                record[from..from + noise].fill_with(|| rng.next() as u8);
            }
            assert!(huff::class_counts(&lits).is_some(), "{noise} bytes of noise at {from} of {len}");
        }
    }
}

#[test]
fn a_full_block_of_literals_round_trips() {
    let mut rng = Rng(2);
    let mut rig = Rig::new();
    for literal in LITERALS {
        rig.start(Vec::new());
        for _ in 0..2 {
            let block = literals(&mut rng, literal, MAX_BLOCK);
            rig.round_trip(&block, &[], &mut rng, false);
        }
    }
}

/// The bits of the shortest code with `limit` bits at most, by the package-merge method.
fn shortest(counts: &[u32], limit: usize) -> usize {
    let mut leaves: Vec<usize> = counts.iter().filter(|&&c| c != 0).map(|&c| c as usize).collect();
    leaves.sort_unstable();
    let mut list = leaves.clone();
    for _ in 1..limit {
        let pairs = list.as_chunks::<2>().0.iter().map(|[a, b]| a + b);
        list = pairs.chain(leaves.iter().copied()).collect();
        list.sort_unstable();
    }
    list[..2 * leaves.len() - 2].iter().sum()
}

#[test]
fn prefix_codes_are_complete_and_nearly_the_shortest() {
    let mut rng = Rng(3);
    // The worst of the codes of literals, and of those of descriptions.
    let (mut worst, mut sum) = ([0.0f64; 2], 0.0);
    let total = cases(300, 20_000);
    for _ in 0..total {
        let limit = [7, CLASS_BITS, ONE_BITS][rng.below(3)];
        let symbols = 2 + rng.below(if limit == 7 { 14 } else { 255 });
        let most = 1 + rng.size(100_000);
        let mut counts: Vec<u32> = (0..symbols).map(|_| rng.size(most) as u32).collect();
        counts[0] += 1;
        counts[1] += 1;
        let code = Code::new(&counts, limit);
        let mut places = 0;
        let mut bits = 0;
        for (&s, &len) in code.lens.places().iter().zip(code.lens.numbers()) {
            assert!(counts[usize::from(s)] > 0 && (1..=limit).contains(&usize::from(len)));
            places += 1 << (limit - usize::from(len));
            bits += counts[usize::from(s)] as usize * usize::from(len);
        }
        assert_eq!(code.lens.places().len(), counts.iter().filter(|&&c| c != 0).count());
        assert_eq!((places, bits), (1 << limit, code.bits), "{counts:?}");
        let best = shortest(&counts, limit);
        assert!(bits >= best);
        let longer = bits as f64 / best as f64;
        let worst = &mut worst[usize::from(limit == 7)];
        (*worst, sum) = (worst.max(longer), sum + longer);
    }
    let mean = sum / total as f64;
    println!("{mean:.4} times the shortest, and {worst:.4?} times at most");
    // Few symbols with counts close to each other may come in the wrong order, and 7 bits are few
    // for a dozen rare tokens next to one that is nearly all.
    assert!(mean < 1.002 && worst[0] < 1.04 && worst[1] < 1.1, "{mean:.4}, {worst:.4?} at most");
}

/// Writes rows of numbers and reads them back.
fn describe<const SHARES: bool>(rng: &mut Rng) {
    let most = if SHARES { 128 } else { 256 };
    let rows: Vec<Vec<u16>> = (0..1 + rng.below(8))
        .map(|_| {
            let mut row = Vec::new();
            let len = 1 + rng.below(most);
            while row.len() < len {
                let number = rng.below(2) * if SHARES { 1 + rng.size(511) } else { 1 + rng.below(11) };
                let times = 1 + rng.below(2) * rng.size(if number == 0 { 200 } else { 30 });
                row.extend(core::iter::repeat_n(number as u16, times));
            }
            row.truncate(len);
            // A row ends with its last number that is not 0, and has one or more.
            let used = row.iter().rposition(|&n| n != 0).unwrap_or(0) + 1;
            row.truncate(used);
            row
        })
        .collect();
    let mut text = Description::<SHARES>::new();
    rows.iter().enumerate().for_each(|(i, row)| text.add(&Row::new(row), i % 8 * usize::from(SHARES)));
    let size = text.finish();
    let mut out = vec![9];
    text.put(&mut out);
    assert_eq!(out.len(), 1 + size.div_ceil(8));
    out.push(0xFF);

    let mut bits = Bits::new(&out[1..]);
    let tokens = Rows::<SHARES>::new(&mut bits).expect("a code of the tokens");
    for (i, row) in rows.iter().enumerate() {
        assert!(!SHARES || bits.take(3) as usize == i % 8);
        let mut read = vec![0; most + 200];
        let len = tokens.read(&mut bits, most, |at, times, n| read[at..at + times].fill(n));
        assert_eq!((len, &read[..row.len()]), (Some(row.len()), &row[..]));
    }
    assert_eq!(bits.finish(), Some(size.div_ceil(8)));
}

#[test]
fn descriptions_give_back_their_numbers() {
    let mut rng = Rng(4);
    for _ in 0..cases(1_000, 20_000) {
        describe::<false>(&mut rng);
        describe::<true>(&mut rng);
    }
}

#[test]
fn sequences_of_any_kind_round_trip() {
    let mut rng = Rng(5);
    let mut rig = Rig::new();
    for case in 0..cases(200, 3_000) {
        rig.start(vec![3; rng.below(2) * rng.size(3_000)]);
        for _ in 0..1 + rng.below(4) {
            let shape = Shape::any(&mut rng);
            let len = 1 + if case % 20 == 0 { rng.below(MAX_BLOCK) } else { rng.size(6_000) };
            let mut made = rig.made.clone();
            let seqs = shape.block(&mut rng, &mut made, rig.reps, len);
            let any = rng.below(4) != 0;
            rig.round_trip(&made[rig.made.len()..], &seqs, &mut rng, any);
        }
    }
    // Each table from each source, and of the last two, those that go with each of the first.
    for table in 0..5 {
        for source in 0..4 {
            assert!(rig.saw(&format!("table {table} source {source}")), "table {table}, source {source}");
            let same = format!("table {table} source 4 as {source}");
            assert!(table < 3 || rig.saw(&same), "{same}");
        }
    }
    for sum in [32, 64, 128, 256, 512] {
        assert!(rig.saw(&format!("shares of {sum}")), "shares of {sum}");
    }
    assert!(rig.saw("low offsets: true") && rig.saw("low offsets: false"));
}

#[test]
fn as_many_sequences_as_a_block_can_have_round_trip() {
    let mut rng = Rng(6);
    let mut rig = Rig::new();
    let shape = Shape { literal: ALL, lits: 0, shortest: 3, longest: 3, again: 4, far: 30_000, unit: 1 };
    rig.start(literals(&mut rng, ALL, 40_000));
    let mut made = rig.made.clone();
    let mut seqs = Vec::new();
    let mut reps = rig.reps;
    while seqs.len() < MAX_BLOCK / 3 {
        for seq in shape.block(&mut rng, &mut made, reps, 3) {
            apply_rep_update(&mut reps, seq.2, seq.3);
            seqs.push(seq);
        }
        // Without a sequence, the shape makes three literals.
        made.truncate(40_000 + 3 * seqs.len());
    }
    made.extend([1; MAX_BLOCK % 3]);
    assert_eq!((seqs.len(), made.len()), (43_690, 40_000 + MAX_BLOCK));
    for any in [false, true] {
        rig.start(made[..40_000].to_vec());
        rig.round_trip(&made[40_000..], &seqs, &mut rng, any);
    }
}

/// Matches that overlap what they make, of any length, and at any place before the end.
#[test]
fn matches_of_near_offsets_round_trip() {
    let mut rng = Rng(7);
    let mut rig = Rig::new();
    for off in 1..=40 {
        let mut made = literals(&mut rng, ALL, 50);
        let mut seqs = Vec::new();
        for ml in (3..=140).chain([200, 255, 256, 257, 700]) {
            let ll = rng.below(4) * rng.below(12);
            made.extend(literals(&mut rng, ALL, ll));
            (0..ml).for_each(|_| made.push(made[made.len() - off]));
            seqs.push((ll, ml, 4, off as u32));
        }
        rig.start(made[..50].to_vec());
        rig.round_trip(&made[50..], &seqs, &mut rng, false);
    }
    // Near the end of the output, one sequence after the other is decoded byte by byte.
    let shape = Shape { literal: LETTERS, lits: 40, shortest: 3, longest: 90, again: 2, far: 50, unit: 1 };
    for spare in 0..cases(40, 400) {
        rig.start(Vec::new());
        let mut made = Vec::new();
        let seqs = shape.block(&mut rng, &mut made, rig.reps, 700);
        let payload = rig.code(&made, &seqs, None);
        assert!(rig.decode(&payload, 700, spare % 24, spare).as_deref() == Some(&made[..]));
    }
}

/// Force the wide and scalar loops to read the last long sequence, with room on
/// either side of the wild-copy limit and with a truncated bitstream.
#[test]
fn long_match_at_the_output_boundary() {
    let mut rng = Rng(27);
    let mut rig = Rig::new();
    let history = literals(&mut rng, ALL, 64);
    for off in 1..=33 {
        let mut made = history.clone();
        made.extend(literals(&mut rng, ALL, 35));
        for _ in 0..173 {
            made.push(made[made.len() - off]);
        }
        let block = &made[history.len()..];
        rig.start(history.clone());
        let payload = rig.code(block, &[(35, 173, 4, off as u32)], None);
        for spare in [0, 1, 127, 128, 129] {
            rig.start(history.clone());
            assert_eq!(rig.decode(&payload, block.len(), 16, spare).as_deref(), Some(block));
            rig.start(history.clone());
            assert!(rig.decode(&payload[..payload.len() - 1], block.len(), 16, spare).is_none());
        }
    }
}

#[test]
fn the_farthest_offsets_round_trip() {
    const FAR: usize = 1 << 27;
    let offsets = [FAR, FAR - 1, FAR - 2, FAR - 3, 3 << 25, (3 << 25) + 1, FAR / 2 + 1, FAR / 2, 5_000_001];
    let mut rng = Rng(8);
    let mut rig = Rig::new();
    let block = literals(&mut rng, ALL, 20 * offsets.len());
    let seqs = offsets.map(|off| (3, 17, 4, off as u32));
    // Zeros that no one wrote take no memory.
    let place = |dst: &mut [u8]| {
        for (i, off) in offsets.into_iter().enumerate() {
            let from = 20 * i + 3;
            dst[FAR + from - off..][..17].copy_from_slice(&block[from..][..17]);
        }
    };
    for any in [None, Some(&mut Rng(9)), Some(&mut Rng(10)), Some(&mut Rng(11))] {
        rig.start(Vec::new());
        let payload = rig.code(&block, &seqs, any);
        for (decoder, buf) in &mut rig.decoders {
            let mut dst = vec![0; FAR + block.len()];
            place(&mut dst);
            let (to, room, span) = (dst.as_mut_ptr(), dst.len(), FAR..FAR + block.len());
            let (body, left) = (0..payload.len(), &mut { usize::MAX });
            // SAFETY: `dst` has the room, and all of it is initialized.
            unsafe { decoder.decode(&payload, body, to, room, span, &mut [1; 4], buf, left) }.unwrap();
            assert!(dst[FAR..] == block);
        }
    }
}

/// What the encoder expects a block to take is what it takes, nearly: its choices hang on it.
#[test]
fn plans_tell_the_size() {
    let mut rng = Rng(12);
    let mut encoder = Encoder::new();
    for _ in 0..cases(100, 2_000) {
        let shape = Shape::any(&mut rng);
        let mut made = literals(&mut rng, ALL, 5_000);
        let len = 20_000 + rng.below(MAX_BLOCK - 20_000);
        let seqs = shape.block(&mut rng, &mut made, [1, 4, 8, 16], len);
        encoder.forget();
        load(&mut encoder, &made[5_000..], &seqs);
        let mut out = Vec::new();
        let plan = encoder.lit_coder.plan(&encoder.lits);
        encoder.lit_coder.put(&encoder.lits, &plan, &mut out, encoder.wide);
        assert!(plan.size.abs_diff(out.len()) <= STREAMS, "literals: {} for {}", plan.size, out.len());
        if !seqs.is_empty() {
            out.clear();
            let plan = encoder.seq_coder.plan(&encoder.seqs);
            encoder.seq_coder.put(&encoder.seqs, &plan, &mut out, encoder.wide);
            let most = 24 + out.len() / 1000;
            assert!(plan.size.abs_diff(out.len()) <= most, "sequences: {} for {}", plan.size, out.len());
        }
    }
}

/// A copy of `payload` with a few bytes other than they were, less or more.
fn damaged(rng: &mut Rng, payload: &[u8]) -> Vec<u8> {
    let mut bytes = payload.to_vec();
    for _ in 0..1 + rng.below(3) {
        // The heads and tables come first.
        let most = if rng.below(2) == 0 { 48 } else { usize::MAX };
        let at = rng.below(bytes.len().min(most));
        match rng.below(8) {
            0 => bytes.truncate(at.max(1)),
            1 => bytes.insert(at, rng.next() as u8),
            2 if bytes.len() > 1 => {
                bytes.remove(at);
            }
            3 => bytes[at] = rng.next() as u8,
            _ => bytes[at] ^= 1 << rng.below(8),
        }
    }
    bytes
}

/// The number in a variable of the environment.
fn fuzz_number(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.parse().ok()
}

/// All decoders refuse the same blocks, and make the same bytes of the others.
/// `UZ_FUZZ_CASES` and `UZ_FUZZ_SEED` make this run longer.
#[test]
fn damaged_blocks_are_refused_or_decode_alike() {
    let mut rng = Rng(fuzz_number("UZ_FUZZ_SEED").unwrap_or(13));
    let total = fuzz_number("UZ_FUZZ_CASES").map_or(cases(1_500, 30_000), |n| n as usize);
    let mut rig = Rig::new();
    let mut counts = [0; 3];
    let mut done = 0;
    while done < total {
        // Two blocks that are good, the second one with tables of the first now and then.
        rig.start(Vec::new());
        let mut blocks = Vec::new();
        for _ in 0..2 {
            let shape = Shape::any(&mut rng);
            let len = 1 + rng.size(3_000);
            let mut made = rig.made.clone();
            let seqs = shape.block(&mut rng, &mut made, rig.reps, len);
            let block = &made[rig.made.len()..];
            let payload = rig.code(block, &seqs, Some(&mut rng));
            assert!(rig.decode(&payload, len, 0, 0).as_deref() == Some(block));
            blocks.push((payload, len));
        }
        for _ in 0..16 {
            let [(first, first_len), (payload, len)] = &blocks[..] else { unreachable!() };
            rig.start(Vec::new());
            rig.decode(first, *first_len, 0, 0).expect("a good block");
            let bad = damaged(&mut rng, payload);
            // Another length is damage in the head of the block.
            let len = if rng.below(8) == 0 { 1 + rng.size(4_000) } else { *len };
            let [behind, spare] = [40, 200].map(|most| rng.below(2) * rng.below(most));
            let accepted = rig.decode(&bad, len, behind, spare).is_some();
            counts[if bad == *payload { 2 } else { usize::from(accepted) }] += 1;
        }
        done += 16;
    }
    let [refused, accepted, same] = counts;
    println!("{done} blocks: {refused} refused, {accepted} decoded alike, {same} not damaged");
    assert!(refused > done / 4 && accepted > done / 100);
}

#[test]
fn cut_blocks_are_refused() {
    let mut rng = Rng(14);
    let mut rig = Rig::new();
    for case in 0..cases(10, 100) {
        let shape = Shape::any(&mut rng);
        let len = 1 + rng.size(if case == 0 { 8_000 } else { 1_000 });
        let mut made = Vec::new();
        let seqs = shape.block(&mut rng, &mut made, [1, 4, 8, 16], len);
        rig.start(Vec::new());
        let payload = rig.code(&made, &seqs, Some(&mut rng));
        for cut in 0..payload.len() {
            rig.start(Vec::new());
            assert!(rig.decode(&payload[..cut], len, 0, 0).is_none(), "{cut} of {} bytes", payload.len());
        }
        for more in 1..10 {
            rig.start(Vec::new());
            let longer = [&payload[..], &vec![0; more]].concat();
            assert!(rig.decode(&longer, len, 0, 0).is_none(), "{more} bytes more");
        }
    }
}

#[test]
fn heads_that_make_no_sense_are_refused() {
    let mut rig = Rig::new();
    // Literals as they are, and one sequence with the default tables: 4 literals and 12 bytes.
    rig.start(Vec::new());
    let block = b"abcdabcdabcdabcd";
    let good = rig.code(block, &[(4, 12, 4, 4)], None);
    assert_eq!(good[..7], *b"\x00\x04\x00abcd");
    let sources = good[7];
    let mut decode = |payload: &[u8], len: usize| {
        rig.start(Vec::new());
        rig.decode(payload, len, 0, 0)
    };
    assert!(decode(&good, 16).as_deref() == Some(&block[..]));
    for len in [0, 1, 6, 15, 17, MAX_BLOCK] {
        assert!(decode(&good, len).is_none(), "{len} bytes");
    }
    let bad: &[(usize, u8, &str)] = &[
        (0, 1, "one byte for all"),
        (0, 2, "tables that are not there"),
        (0, 6, "tables of a block before"),
        (0, 7, "tables by class of a block before"),
        (0, 4, "tables without a code"),
        (0, 8, "one stream without a code"),
        (0, 11, "one stream by class"),
        (0, 16, "a flag of its own"),
        (0, 128, "another"),
        (1, 3, "fewer literals"),
        (1, 5, "more literals"),
        (1, 14, "literals without room for a match"),
        (1, 17, "more literals than bytes"),
        (2, 1, "literals behind the last match"),
        (2, 5, "more of these than of all"),
        (2, 16, "all of it behind the last match"),
        (7, sources ^ 1, "one symbol"),
        (7, sources ^ 2, "a table that is not there"),
        (7, sources ^ 3, "a table of a block before"),
        (7, sources ^ 0x80, "a second byte"),
    ];
    for &(at, byte, what) in bad {
        let mut payload = good.clone();
        assert_ne!(core::mem::replace(&mut payload[at], byte), byte, "{what}");
        assert!(decode(&payload, 16).is_none(), "{what}");
    }
    // A block of literals ends with them.
    assert!(decode(b"\x00\x02\x02ab", 2).as_deref() == Some(&b"ab"[..]));
    assert!(decode(b"\x01\x02\x02a", 2).as_deref() == Some(&b"aa"[..]));
    assert!(decode(b"\x00\x02\x02a", 2).is_none());
    assert!(decode(b"\x00\x02\x02abc", 2).is_none());
    assert!(decode(b"\x01\x02\x02", 2).is_none());
    assert!(decode(b"\x01\x02\x02aa", 2).is_none());
    // The codes of lengths end with the longest block.
    let long = [&b"\x01\x81\x80\x08\x81\x80\x08"[..], b"a"].concat();
    assert_eq!(get_varint_u32(&long, &mut 1), Some(MAX_BLOCK as u32 + 1));
    assert!(decode(&long, MAX_BLOCK + 1).is_none());
}

/// Only tables of the same chunk can be used again.
#[test]
fn tables_end_with_their_chunk() {
    let mut rng = Rng(15);
    let mut rig = Rig::new();
    let shape = Shape { literal: HALVES, lits: 12, shortest: 3, longest: 40, again: 3, far: 500, unit: 1 };
    let mut made = Vec::new();
    let seqs = shape.block(&mut rng, &mut made, [1, 4, 8, 16], 30_000);
    rig.start(Vec::new());
    let first = rig.code(&made, &seqs, None);
    let second = rig.code(&made, &seqs, None);
    assert_eq!([first[0] & 4, second[0] & 4], [0, 4], "the literals of the second use the last tables");
    assert!(second.len() < first.len());
    assert!(rig.decode(&first, made.len(), 0, 0).as_deref() == Some(&made[..]));
    // The same sequences go on from the offsets of the first block, not from those of a chunk.
    assert!(rig.decode(&second, made.len(), 0, 0).is_some());
    rig.start(Vec::new());
    assert!(rig.decode(&second, made.len(), 0, 0).is_none());
}

fn mode(block: &BlockBreakdown) -> usize {
    if block.is_raw { 0 } else { 1 + usize::from(block.is_fast) }
}

/// A chunk of 12 blocks in any of the modes, and what it holds.
fn blocks_of_all_modes(rng: &mut Rng, encoder: &mut Encoder) -> (Vec<u8>, Vec<u8>) {
    encoder.forget();
    let (mut out, mut made, mut reps) = (vec![0], Vec::new(), [1, 4, 8, 16]);
    for _ in 0..12 {
        // Noise is stored now and then, and mode 1 is for lines of four letters.
        let kinds: [(Literal, _, _); 3] = [(ALL, 2_000, 30), (BASES, 800, 300), (LETTERS, 30, 30)];
        let (literal, lits, longest) = kinds[rng.below(3)];
        let shape = Shape { literal, lits, shortest: 4, longest, again: 4, far: 5_000, unit: 1 };
        let start = made.len();
        let len = 3_000 + rng.below(10_000);
        let seqs = shape.block(rng, &mut made, reps, len);
        // The parse of a block has no sequence behind this.
        made.extend(literals(rng, literal, FAST_TAIL));
        let last = load(encoder, &made[start..], &seqs);
        if encoder.emit(&made[start..], last, &mut out).with_matches {
            seqs.iter().for_each(|seq| apply_rep_update(&mut reps, seq.2, seq.3));
        }
    }
    (out, made)
}

/// The offsets to repeat go from one block to the next, whatever the modes. Those of a block whose
/// matches are dropped do not count.
#[test]
fn blocks_of_all_modes_hand_the_offsets_on() {
    let mut rng = Rng(16);
    let mut encoder = Encoder::new();
    // Blocks of one mode behind one of another, and those of them that start with an old offset.
    let mut pairs = [[0; 3]; 3];
    let mut again = [[0; 3]; 3];
    for case in 0..cases(20, 300) {
        let (out, made) = blocks_of_all_modes(&mut rng, &mut encoder);
        assert!(ClCodec::decompress_chunk_prefix(&out, made.len()).unwrap() == made, "case {case}");
        for blocks in inspect_chunk(&out, &made).unwrap().blocks.windows(2) {
            let [a, b] = [&blocks[0], &blocks[1]].map(mode);
            pairs[a][b] += 1;
            again[a][b] += usize::from(blocks[1].seqs.first().is_some_and(|seq| seq.otype < 4));
        }
    }
    println!("modes that follow each other: {pairs:?}, with an offset of before: {again:?}");
    assert!(pairs.as_flattened().iter().all(|&n| n > 0), "{pairs:?}");
    assert!(again.iter().all(|after| after[1] > 0 && after[2] > 0), "{again:?}");
}

/// Damage anywhere in a chunk, whatever the modes of its blocks, makes no decoder go astray, nor one
/// that ends early. `UZ_FUZZ_CASES` and `UZ_FUZZ_SEED` as above.
#[test]
fn damaged_chunks_are_refused_or_decode() {
    let mut rng = Rng(fuzz_number("UZ_FUZZ_SEED").unwrap_or(17));
    let total = fuzz_number("UZ_FUZZ_CASES").map_or(cases(60, 6_000), |n| n as usize / 10);
    let mut encoder = Encoder::new();
    let mut counts = [0; 2];
    for _ in 0..total.div_ceil(30) {
        let (good, made) = blocks_of_all_modes(&mut rng, &mut encoder);
        let sizes = inspect_chunk(&good, &made).unwrap().blocks;
        for _ in 0..30 {
            let from = 1 + sizes[..rng.below(12)].iter().map(|block| block.total_bytes).sum::<usize>();
            let bad = [&good[..from], &damaged(&mut rng, &good[from..])].concat();
            let len = if rng.below(2) == 0 { made.len() } else { rng.below(made.len()) };
            let result = ClCodec::decompress_chunk_prefix(&bad, len);
            assert!(result.as_ref().is_ok_and(|dec| dec.len() == len) || result.is_err());
            counts[usize::from(result.is_ok())] += 1;
        }
    }
    println!("{} chunks refused, {} decoded", counts[0], counts[1]);
    assert!(counts.iter().all(|&n| n > total / 20), "{counts:?}");
}

/// A chunk with blocks of all modes at levels 1 to 5.
fn mixed(seed: u64) -> Vec<u8> {
    let mut src = Vec::new();
    for (seed, kind) in (100 * seed..).zip([3, 1, 1, 4, 5, 0, 3, 1, 0, 0, 1, 4]) {
        match kind {
            0 => src.extend(noise(MAX_BLOCK, seed, 0)),
            1 => src.extend(literals(&mut Rng(seed), BASES, MAX_BLOCK)),
            3 => src.extend(words(MAX_BLOCK, seed)),
            4 => src.extend(token_records(MAX_BLOCK, seed)),
            _ => src.extend(u32_records(MAX_BLOCK, seed)),
        }
    }
    src.truncate(src.len() - 50_000);
    src
}

#[test]
fn chunks_and_their_prefixes_round_trip() {
    for seed in 1..=cases(1, 4) as u64 {
        let src = mixed(seed);
        for level in 1..=5 {
            let enc = chunk(&src, level, &mut WorkerEncState::for_level(level));
            assert!(ClCodec::decode(&enc, src.len(), level).unwrap() == src, "level {level}");
            let mut modes = [0; 3];
            inspect_chunk(&enc, &src).unwrap().blocks.iter().for_each(|block| modes[mode(block)] += 1);
            assert!(modes.iter().all(|&n| n > 0), "level {level}: {modes:?}");
            assert_prefixes(&enc, &src, &format!("level {level}"));
        }
    }
}

/// The audit takes blocks apart without decoding them: what it tells must make the same bytes.
#[test]
fn the_audit_tells_what_fast_blocks_have() {
    let src = mixed(5);
    for level in 1..=5 {
        let enc = chunk(&src, level, &mut WorkerEncState::for_level(level));
        let blocks = inspect_chunk(&enc, &src).unwrap().blocks;
        assert_eq!(1 + blocks.iter().map(|b| b.total_bytes).sum::<usize>(), enc.len());
        for block in blocks.iter().filter(|block| block.is_fast) {
            let parts = block.hdr_bytes + block.lit_table_bytes + block.lit_payload_bytes + block.tok_bytes;
            assert_eq!(parts, block.total_bytes);
            let mut at = block.blk_start;
            let mut lits = block.last_ll as usize;
            for seq in &block.seqs {
                assert_eq!(seq.pos as usize, at);
                let to = at + seq.ll as usize;
                (at, lits) = (to + seq.ml as usize, lits + seq.ll as usize);
                assert!((to..at).all(|i| src[i] == src[i - seq.off as usize]), "a match that is none");
            }
            assert_eq!(at + block.last_ll as usize, block.blk_start + block.blk_len);
            assert_eq!((lits, block.seqs.len()), (block.n_lits, block.n_seqs));
        }
    }
}

#[test]
fn every_prefix_of_a_chunk_decodes() {
    let mut src = words(1_500, 1);
    src.extend(noise(300, 2, 0));
    src.extend(token_records(2_000, 3));
    src.extend([7; 200]);
    for level in 1..=5 {
        let enc = chunk(&src, level, &mut WorkerEncState::for_level(level));
        assert_eq!(enc[5], MODE);
        for cut in 0..=src.len() {
            let prefix = ClCodec::decompress_chunk_prefix(&enc, cut).unwrap();
            assert!(prefix == src[..cut], "level {level}, {cut} bytes");
        }
    }
}

/// Archives have chunks like this one, which must decode for ever. It has literals of each kind,
/// tables from each source, both kinds of offsets, each of those that repeat, and long lengths.
#[test]
fn a_chunk_of_the_first_version_decodes() {
    const CHUNK: &str = "\
        0029000000022000000001080007e60800008236010000000202020e8ea7b350e605e00feb4d26a740060500\
        0000020c0000000001010790010200022002000e000000020b0000000000004d00400038cc00040500000002\
        0c00000001020207f71c0002a09a170077000000020e00000000030007070750038086410300981500000002\
        240000000a04034800000000406001001caa2300800000200101006001740088020600060000a00408000000\
        022e000000020100080000008000640500000000000000000000000000000000831200800000000001000800\
        006000000f130004000000020d0000000e0100000094200005460600000e0000000238000000030400110000\
        0020e060060000000000000000000000000000000000000000000000008a04021001000000036419022e0318\
        96a4a7a7010058000000021b00000007521a00000000000000000000000000000000901b07f1290300800100\
        0000021300000006010100000000000000000000000000000000c4000000023b000000000101d7e5230000d3\
        30010080212281e5358b46bc01101b00095a8d9099e7665367e6d72d1dabd0f380398d6f304b89bd1e11142e\
        48eead254000bd02000002d70000000002020000a508000000c0a20100004012b194762aa2b92bacb40b600a\
        004f98a8537756b873bef190ff1c70c513df83695199c8776442fa0ce4326e72ef2cfee8b311b57233c9ff7e\
        ef1fadf169b8bdc732db189921c1343409f6c250f7b0cf266d3f9194bcc47d1b96263274404417d32356fe68\
        8e9300d36ee1382a1b5691838c2cab0d21a5ff73fec10e363d54d01336b933aaa87c0fe46e0687626da70c1e\
        24831c0a5a8ddbc7491e61a302eb359021b5b098317fbc7c20939c9db1a79a7cd5143f01c940282af89c3a51\
        1e00e6adf448ff5d5603\
    ";
    let byte = |at: usize| u8::from_str_radix(&CHUNK[at..at + 2], 16).unwrap();
    let chunk: Vec<u8> = (0..CHUNK.len()).step_by(2).map(byte).collect();
    // FNV-1a.
    let checksum = |bytes: &[u8]| {
        let add = |sum: u64, &byte: &u8| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3);
        bytes.iter().fold(0xCBF2_9CE4_8422_2325, add)
    };
    let made = ClCodec::decode(&chunk, 1217, 1).unwrap();
    assert_eq!(checksum(&made), 0x8306_8232_B278_4534);
    // The default tables are part of the format, and most of what they have is not in this chunk.
    let shares: Vec<u8> = DEFAULT.as_flattened().iter().flat_map(|n| n.to_le_bytes()).collect();
    assert_eq!(checksum(&shares), 0x89EB_F736_1FD5_EF27);
}
