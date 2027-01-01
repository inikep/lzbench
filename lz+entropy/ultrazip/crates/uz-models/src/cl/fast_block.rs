//! Fast blocks, mode 2 of a chunk: what levels 1 to 5 write.
//!
//! Prefix codes for the literals and tANS codes for the sequences: neither side multiplies. The
//! decoder makes all the literals first, eight streams at a time, then copies each sequence as it
//! reads it.
//!
//! ```text
//! block:      length u32 | mode 2 | size of the payload u32 | payload
//! payload:    flags u8 | literals, varint | literals behind the last match, varint |
//!             the literals | the sequences, unless all the block is behind the last match
//! flags:      bits 0-1  the literals: 0 as they are, 1 one byte for all, 2 coded with one table,
//!                       3 with a table for each class, the three high bits of the literal before
//!             bit 2     the tables are those of the last block with this kind of literals
//!             bit 3     one stream instead of eight; only with one table
//!             bits 4-7  zeros
//! literals:   description of the tables, unless bit 2 is set | size of each stream u16 | streams
//! sequences:  sources u8 | with bit 7 of these, more sources u8 | symbols of the tables that have
//!             one, u8 | description of those that have it | bits, up to the end of the payload
//! sources:    bits 0-5  two each for the tables of the literal lengths, the match lengths and the
//!                       offsets: 0 the default one, 1 one symbol, 2 described, 3 that of the last
//!                       block with sequences
//!             bit 6     the offsets have codes of the second kind
//! more:       bits 0-5  three each for the literal and match lengths of sequences that repeat an
//!                       offset. 4: the same table as for those that do not, or when that is a
//!                       default one or the last, their own such one. Both are 4 without this byte
//! ```
//!
//! Streams hold an eighth of the literals each, rounded down; the last one takes the rest. The
//! first literal of each has class 0. Nothing tells the number of sequences: they end where the
//! literals behind the last match start.
//!
//! All bits go from the lowest of a byte to the highest. A description starts with the code of its
//! tokens, three bits for the length of each, then has a row of numbers for each table: 8 bits for
//! how many, less one, and the tokens. The numbers are the lengths of the codes of the literals, or
//! the shares of the states of the sequences, after three bits for their sum: `32 << n` of them
//! stand for all states. The last byte is filled up with zeros. [`huff`] has the tokens and the way
//! from the lengths to the codes, [`seq`] the codes of lengths and offsets, the default tables, the
//! places of the states and the order of the bits.

mod huff;
pub(super) mod prices;
#[cfg(test)]
mod reference;
mod seq;
#[cfg(test)]
mod tests;

use super::*;

use huff::{Code, Description, LitTables, CLASSES, STREAMS};
use seq::{Job, Packed, SeqCoder, SeqPlan, SeqTables, MIN_MATCH};

/// Mode of a fast block.
pub(super) const MODE: u8 = 2;

/// Largest fast block. The codes of lengths end there.
pub(super) const MAX_BLOCK: usize = 128 << 10;

/// Kinds of literals, bits 0 and 1 of the flags.
const RAW: u8 = 0;
const SAME: u8 = 1;
const ONE_TABLE: u8 = 2;
const BY_CLASS: u8 = 3;
/// The other flags.
const AGAIN: u8 = 4;
const ONE_STREAM: u8 = 8;

/// Reads numbers, from the lowest bit of each byte on, and zeros past the end.
struct Bits<'a> {
    src: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, at: 0 }
    }
    /// The next bits, 57 or more.
    #[inline(always)]
    fn word(&self) -> u64 {
        huff::word_at(self.src, self.at / 8) >> (self.at % 8)
    }
    /// The next `n` bits, 16 at most.
    #[inline(always)]
    fn peek(&self, n: u32) -> u32 {
        self.word() as u32 & ((1 << n) - 1)
    }
    #[inline(always)]
    fn skip(&mut self, n: u32) {
        self.at += n as usize;
    }
    #[inline(always)]
    fn take(&mut self, n: u32) -> u32 {
        let bits = self.peek(n);
        self.skip(n);
        bits
    }
    /// How many bytes were read. `None` when there were fewer, or when a bit is set after the last
    /// one read, in its byte.
    fn finish(self) -> Option<usize> {
        let len = self.at.div_ceil(8);
        let rest = self.peek((8 * len - self.at) as u32);
        (len <= self.src.len() && rest == 0).then_some(len)
    }
}

/// Whether the loops for AVX2, BMI and LZCNT can run here.
fn has_wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("bmi1")
            && std::is_x86_feature_detected!("bmi2")
            && std::is_x86_feature_detected!("lzcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// What a payload starts with.
struct Head {
    flags: u8,
    n_lits: usize,
    /// Literals behind the last match.
    last: usize,
    /// Bytes of the head.
    size: usize,
}

impl Head {
    /// Reads that of a block of `len` bytes.
    fn read(payload: &[u8], len: usize) -> Result<Self> {
        let mut size = 1;
        let mut number = || Some(get_varint_u32(payload, &mut size)? as usize);
        let (Some(&flags), Some(n_lits), Some(last)) = (payload.first(), number(), number()) else {
            return dec_err("truncated fast block");
        };
        // Without sequences, all of it is literals. A match makes 3 bytes.
        let fits = last <= n_lits && n_lits <= len && (last == len || n_lits + MIN_MATCH <= len);
        let kind = flags & 3;
        if len > MAX_BLOCK || !fits || flags >= 16 || kind < ONE_TABLE && flags != kind {
            return dec_err("invalid fast block");
        }
        Ok(Self { flags, n_lits, last, size })
    }
}

/// Where the streams of coded literals lie behind the head.
struct Streams {
    /// Bytes of the description of the tables, and all before the first stream.
    tables: usize,
    start: usize,
    /// Where each stream ends, from `start` on, and how many there are.
    ends: [usize; STREAMS],
    count: usize,
}

/// The parts of a block, in bytes.
pub(super) struct Parts {
    /// 0 to 3, as in the flags, and how many literals.
    pub(super) kind: u8,
    pub(super) n_lits: usize,
    /// Literals behind the last match.
    pub(super) last: usize,
    pub(super) head: usize,
    pub(super) lit_tables: usize,
    pub(super) lits: usize,
    /// The sequences with their tables.
    pub(super) seqs: usize,
}

/// What decodes the fast blocks of a chunk.
pub(super) struct Decoder {
    lits: LitTables,
    seqs: SeqTables,
    wide: bool,
}

impl Decoder {
    pub(super) fn new() -> Box<Self> {
        Box::new(Self { lits: LitTables::new(), seqs: SeqTables::new(), wide: has_wide() })
    }

    /// Forgets the tables, at the start of a chunk.
    pub(super) fn forget(&mut self) {
        self.lits.forget();
        self.seqs.forget();
    }

    /// Finds the streams of coded literals at the front of `src`, and reads their tables.
    fn streams(&mut self, flags: u8, src: &[u8]) -> Option<Streams> {
        let by_class = flags & 3 == BY_CLASS;
        let mut tables = 0;
        if flags & AGAIN == 0 {
            let mut bits = Bits::new(src);
            self.lits.read(by_class, &mut bits)?;
            tables = bits.finish()?;
        } else if !self.lits.knows(by_class) {
            return None;
        }
        let count = if flags & ONE_STREAM != 0 { 1 } else { STREAMS };
        let (ends, sizes) = huff::stream_ends(&src[tables..], count)?;
        Some(Streams { tables, start: tables + sizes, ends, count })
    }

    /// Takes apart a block of `len` bytes, one that [`Self::decode`] accepts, after those before it
    /// in its chunk. `each` gets its sequences, as from [`seq::walk`].
    pub(super) fn inspect(
        &mut self,
        payload: &[u8],
        len: usize,
        reps: &mut [u32; 4],
        each: impl FnMut(usize, usize, u8, u32),
    ) -> Result<Parts> {
        let Head { flags, n_lits, last, size: head } = Head::read(payload, len)?;
        let kind = flags & 3;
        let [lit_tables, lits] = match kind {
            RAW => [0, n_lits],
            SAME => [0, 1],
            _ => match self.streams(flags, &payload[head..]) {
                Some(s) => [s.tables, s.start - s.tables + s.ends[s.count - 1]],
                None => return dec_err("corrupt fast block literals"),
            },
        };
        let at = head + lit_tables + lits;
        let used = match payload.get(at..) {
            Some(rest) if last == len => rest.is_empty().then_some(0),
            Some(rest) => self.seqs.read(rest).and_then(|tables| {
                seq::walk(&self.seqs, payload, at + tables..payload.len(), len - last, reps, each)
            }),
            None => None,
        };
        if used.is_none_or(|used| used + last != n_lits) {
            return dec_err("corrupt fast block sequences");
        }
        Ok(Parts { kind, n_lits, last, head, lit_tables, lits, seqs: payload.len() - at })
    }

    /// Decodes the block whose payload is `src[body]` into `span` of the `room` bytes at `dst`.
    /// `reps` has the last four offsets. Literals go through `buf`, which may grow by `left`.
    ///
    /// # Safety
    /// `room` bytes can be written at `dst`, those before `span` are initialized, and `span` lies
    /// in them. The bytes of `span` are initialized when this returns `Ok`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn decode(
        &mut self,
        src: &[u8],
        body: core::ops::Range<usize>,
        dst: *mut u8,
        room: usize,
        span: core::ops::Range<usize>,
        reps: &mut [u32; 4],
        buf: &mut Vec<u8>,
        left: &mut usize,
    ) -> Result<()> {
        let payload = &src[body.clone()];
        let len = span.len();
        let Head { flags, n_lits, last, size: mut at } = Head::read(payload, len)?;

        // The sequences read up to 64 bytes behind the literals they take, and these are at most
        // as many as the bytes they make.
        let reach = len - last + 64;
        // SAFETY: `span` lies in `dst`.
        let to = unsafe { dst.add(span.start) };
        let mut lits = &[][..];
        let kind = flags & 3;
        let in_place = kind == RAW && src.len() - (body.start + at) >= n_lits.max(reach);
        if last < len && !in_place {
            ensure_len(buf, MAX_BLOCK.min(len.next_power_of_two()) + 64, left)?;
        }
        // Where the literals go: to the output when the block has nothing else.
        // SAFETY: `span` has `len` bytes, and `n_lits` are as many without sequences.
        let place: &mut [MaybeUninit<u8>] = if last == len {
            unsafe { core::slice::from_raw_parts_mut(to.cast(), len) }
        } else if in_place {
            &mut []
        } else {
            // SAFETY: only initialized bytes are written there.
            unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast(), n_lits) }
        };
        match kind {
            RAW => {
                let Some(raw) = payload.get(at..at + n_lits) else {
                    return dec_err("truncated fast block literals");
                };
                if in_place && last < len {
                    lits = &src[body.start + at..];
                } else {
                    place.write_copy_of_slice(raw);
                }
                at += n_lits;
            }
            SAME => {
                let Some(&byte) = payload.get(at) else {
                    return dec_err("truncated fast block literals");
                };
                place.fill(MaybeUninit::new(byte));
                at += 1;
            }
            _ => {
                let good = self.streams(flags, &payload[at..]).is_some_and(|streams| {
                    let src = &src[body.start + at + streams.start..];
                    let ends = &streams.ends[..streams.count];
                    at += streams.start + ends[streams.count - 1];
                    self.lits.decode(kind == BY_CLASS, src, ends, place, self.wide)
                });
                if !good {
                    return dec_err("corrupt fast block literals");
                }
            }
        }
        if last == len {
            return if at == payload.len() { Ok(()) } else { dec_err("trailing bytes in fast block") };
        }

        if !in_place {
            lits = buf;
        }
        let used = self.seqs.read(&payload[at..]).and_then(|tables| {
            let job = Job {
                src,
                bits: body.start + at + tables..body.end,
                lits,
                dst,
                room,
                span: span.start..span.end - last,
            };
            // SAFETY: the same contract, and the span of the sequences starts with that of the
            // block.
            unsafe { seq::decode(&self.seqs, &job, reps, self.wide) }
        });
        if used.is_none_or(|used| used + last != n_lits) {
            return dec_err("corrupt fast block sequences");
        }
        // SAFETY: the last literals end with the span, and lie in `lits`.
        unsafe {
            let last_lits = &lits[n_lits - last..n_lits];
            to.add(len - last).copy_from_nonoverlapping(last_lits.as_ptr(), last);
        }
        Ok(())
    }
}

/// How to code the literals of a block.
struct LitPlan {
    /// Kind and flags.
    flags: u8,
    /// Bytes for all, with the tables.
    size: usize,
    /// The new tables, one or one for each class, and what tells them.
    codes: Vec<Code>,
    text: Description<false>,
    /// What the literals would take in a block of mode 1, when that may be much less.
    ans_size: usize,
}

impl LitPlan {
    /// Literals that need no table.
    fn plain(flags: u8, size: usize) -> Self {
        Self { flags, size, codes: Vec::new(), text: Description::new(), ans_size: usize::MAX }
    }
}

/// Fewer literals than this are not coded: the tables take as much as they save.
const MIN_CODED: usize = 24;
/// From this many literals on, they come in eight streams.
const MIN_STREAMS: usize = 1536;
/// From this many on, they may have a table for each class.
const MIN_CLASSES: usize = 2048;
/// Tables by class have to save one byte in so many.
const CLASSES_SAVE: usize = 64;

/// Codes the literals of the blocks of a chunk.
struct LitCoder {
    /// Codes of the last block with one table.
    one: [u64; 256],
    /// Those of the last one with tables by class, at `symbol << 3 | class`.
    classes: [u64; 256 * CLASSES],
    /// Whether the two are of this chunk.
    known: [bool; 2],
}

impl LitCoder {
    /// Finds the shortest coding, or a faster one that is close.
    fn plan(&self, lits: &[u8]) -> LitPlan {
        let n = lits.len();
        let raw = LitPlan::plain(RAW, n);
        if n < MIN_CODED {
            return raw;
        }
        let by_class = if n < MIN_CLASSES {
            None
        } else if let Some(by_class) = huff::class_counts(lits) {
            Some(by_class)
        } else {
            return raw;
        };
        let counts = match &by_class {
            Some(rows) => rows.map(|row| row.iter().sum()),
            None => byte_counts(lits),
        };
        if counts[usize::from(lits[0])] as usize == n {
            return LitPlan::plain(SAME, 1);
        }
        let classes = by_class.as_ref().map(|by_class| {
            let column = |class: usize| core::array::from_fn::<u32, 256, _>(|s| by_class[s][class]);
            let codes = (0..CLASSES).map(|class| Code::new(&column(class), huff::CLASS_BITS));
            self.with_tables(BY_CLASS, codes.collect(), by_class.as_flattened())
        });
        // Tables by class take longer to decode: they are for literals they make smaller.
        let pays = |classes: &LitPlan, one: usize| classes.size < one - one / CLASSES_SAVE;
        let one_stream = if n < MIN_STREAMS { ONE_STREAM } else { 0 };
        let one_table = || {
            let code = Code::new(&counts, huff::ONE_BITS);
            self.with_tables(ONE_TABLE | one_stream, vec![code], &counts)
        };
        let mut plan = match classes {
            // No code for single literals goes under their entropy.
            Some(classes) if pays(&classes, (huff::entropy(&counts) >> 15) as usize) => classes,
            Some(classes) => Some(one_table()).filter(|one| !pays(&classes, one.size)).unwrap_or(classes),
            None => one_table(),
        };
        // A prefix code wastes much of the bits when they are few.
        if let Some(by_class) = by_class.filter(|_| plan.size < n / 2) {
            let columns = counts.map(|c| [c]);
            let bits = score_columns::<10, CLASSES>(&by_class).min(score_columns::<12, 1>(&columns));
            plan.ans_size = (bits >> 15) as usize;
        }
        // Coded, unless there is too little to gain for the time it takes.
        if plan.size > n - n / 64 { raw } else { plan }
    }

    /// Plans literals of this kind with the tables `codes`, made for these counts, or with the
    /// last ones when they are close: that saves the time to make them, on both sides.
    fn with_tables(&self, kind: u8, codes: Vec<Code>, counts: &[u32]) -> LitPlan {
        let mut text = Description::new();
        codes.iter().for_each(|code| text.add(&code.lens, 0));
        let bits = text.finish() + codes.iter().map(|code| code.bits).sum::<usize>();
        // Sizes of the streams, and the half of their last bytes that is lost.
        let streams = if kind & ONE_STREAM != 0 { 1 } else { STREAMS };
        let size = |bits: usize| 2 * streams + streams.div_ceil(2) + bits.div_ceil(8);
        let new = size(bits);
        let last = if kind == BY_CLASS { &self.classes[..] } else { &self.one[..] };
        let known = self.known[usize::from(kind == BY_CLASS)];
        let again = known.then(|| huff::cost(counts, last)).flatten().map(size);
        match again {
            Some(size) if size <= new + new / 256 => LitPlan::plain(kind | AGAIN, size),
            _ => LitPlan { codes, text, ..LitPlan::plain(kind, new) },
        }
    }

    /// Appends the literals to `out`, as planned.
    fn put(&mut self, lits: &[u8], plan: &LitPlan, out: &mut Vec<u8>, wide: bool) {
        let by_class = match plan.flags & 3 {
            RAW => return out.extend_from_slice(lits),
            SAME => return out.push(lits[0]),
            kind => kind == BY_CLASS,
        };
        if plan.flags & AGAIN == 0 {
            plan.text.put(out);
            let table = if by_class { &mut self.classes[..] } else { &mut self.one[..] };
            table.fill(huff::NO_CODE);
            for (class, code) in plan.codes.iter().enumerate() {
                code.each(|s, code| table[if by_class { s << 3 | class } else { s }] = code);
            }
            self.known[usize::from(by_class)] = true;
        }
        match (by_class, plan.flags & ONE_STREAM != 0) {
            (true, _) => huff::put_streams::<STREAMS, true>(lits, &self.classes, out, wide),
            (false, true) => huff::put_streams::<1, false>(lits, &self.one, out, wide),
            (false, false) => huff::put_streams::<STREAMS, false>(lits, &self.one, out, wide),
        }
    }
}

/// What became of a block.
pub(super) struct Coded {
    /// Its sequences were coded. Without them the decoder keeps the offsets it had before.
    pub(super) with_matches: bool,
    /// What a literal of the parse takes, in 16ths of a bit, when there are enough of them to tell.
    pub(super) lit_price: Option<i32>,
}

/// What codes the blocks of a chunk at levels 1 to 5.
pub(super) struct Encoder {
    /// The parse of a block: its literals and its sequences.
    lits: Vec<u8>,
    seqs: Vec<Packed>,
    /// Those of the blocks of mode 1, and the payload of a fast one.
    bb: BlockBuffers,
    lit_coder: LitCoder,
    seq_coder: SeqCoder,
    wide: bool,
}

/// Takes the parse of a block into an [`Encoder`].
///
/// The parse owns the sink and gives it back at the end. Its pointers stay in registers that way,
/// where behind a reference each of them would be stored again after every byte.
pub(super) struct Sink<'a> {
    encoder: &'a mut Encoder,
    lits: *mut u8,
    seqs: *mut Packed,
}

impl Sink<'_> {
    /// Adds `ll` literals, those at `from`, and a match of `ml + 2` bytes, with what [`Packed`] has
    /// for its offset.
    ///
    /// # Safety
    /// The sequences given to the sink follow each other in its block, whose bytes `from` points
    /// to. Each one starts 16 bytes before the end of the block or earlier, and matches have 3
    /// bytes or more.
    #[inline(always)]
    unsafe fn push(&mut self, from: *const u8, ll: usize, ml: usize, offset: u64) {
        // SAFETY: the sequence lies in the block, and so do the 16 bytes at `from`. The literals
        // before it are no more than the bytes they span, so that 16 bytes are left for these too,
        // or `ll`. The sequences span 3 bytes or more per entry, and `Encoder::start` made room
        // for as many as that allows.
        unsafe {
            let copy16 = |at: usize| {
                let bytes = from.add(at).cast::<[u8; 16]>().read_unaligned();
                self.lits.add(at).cast::<[u8; 16]>().write_unaligned(bytes);
            };
            // Most runs of literals are short: 16 bytes are copied whatever the length.
            if ll <= 16 {
                copy16(0);
            } else if ll <= 32 {
                copy16(0);
                copy16(ll - 16);
            } else {
                self.lits.copy_from_nonoverlapping(from, ll);
            }
            self.lits = self.lits.add(ll);
            self.seqs = Packed::put(self.seqs, ll, ml + 2, offset);
        }
    }

    /// Adds a sequence with the new offset `off`.
    ///
    /// # Safety
    /// That of [`Self::push`]. `off` is 1 to `1 << 27`, and the sequence spans 4 bytes or more.
    #[inline(always)]
    pub(super) unsafe fn push_new(&mut self, from: *const u8, ll: usize, ml: usize, off: u32) {
        // SAFETY: the same contract.
        unsafe { self.push(from, ll, ml, Packed::new_offset(off)) }
    }

    /// Adds a sequence that repeats the offset number `off_type`, below [`NEW_OFFSET`].
    ///
    /// # Safety
    /// That of [`Self::push`].
    #[inline(always)]
    pub(super) unsafe fn push_rep(&mut self, from: *const u8, ll: usize, ml: usize, off_type: u32) {
        // SAFETY: the same contract.
        unsafe { self.push(from, ll, ml, Packed::again(off_type, ll)) }
    }

    /// Ends the block with the literals `last`.
    pub(super) fn finish(self, last: &[u8]) {
        let Encoder { lits, seqs, .. } = self.encoder;
        // SAFETY: both ends lie in the buffer they come from, and what is before them is written.
        unsafe {
            let n_lits = self.lits.offset_from_unsigned(lits.as_ptr());
            let n_seqs = self.seqs.offset_from_unsigned(seqs.as_ptr());
            assert!(n_lits <= lits.capacity() && n_seqs <= seqs.capacity());
            lits.set_len(n_lits);
            seqs.set_len(n_seqs);
        }
        lits.extend_from_slice(last);
    }
}

impl Encoder {
    pub(super) fn new() -> Self {
        Self {
            lits: Vec::new(),
            seqs: Vec::new(),
            bb: BlockBuffers::new(),
            lit_coder: LitCoder { one: [0; _], classes: [0; _], known: [false; 2] },
            seq_coder: SeqCoder::new(),
            wide: has_wide(),
        }
    }

    /// Forgets the tables, at the start of a chunk.
    pub(super) fn forget(&mut self) {
        self.bb.hist.clear();
        self.forget_tables();
    }

    fn forget_tables(&mut self) {
        self.lit_coder.known = [false; 2];
        self.seq_coder.forget();
    }

    /// Bytes its buffers take for blocks of `blk` bytes.
    pub(super) const fn bytes(blk: usize) -> usize {
        blk + Self::max_seqs(blk) * size_of::<Packed>() + BlockLimits::fast(blk).bytes()
    }

    /// Bytes its own buffers hold, and those of the blocks of mode 1.
    #[cfg(test)]
    pub(super) fn held(&self) -> (usize, &BlockBuffers) {
        (self.lits.capacity() + self.seqs.capacity() * size_of::<Packed>(), &self.bb)
    }

    /// Entries for the sequences of a block, at most: one per 3 bytes, and two for a long one.
    const fn max_seqs(blk: usize) -> usize {
        blk / MIN_MATCH
    }

    /// Starts a block of `blk` bytes.
    pub(super) fn start(&mut self, blk: usize) -> Sink<'_> {
        self.lits.clear();
        self.seqs.clear();
        reserve_total(&mut self.lits, blk);
        reserve_total(&mut self.seqs, Self::max_seqs(blk));
        reserve_total(&mut self.bb.encoded, BlockLimits::fast(blk).coded + BLOCK_TABLE_ROOM);
        Sink { lits: self.lits.as_mut_ptr(), seqs: self.seqs.as_mut_ptr(), encoder: self }
    }

    /// Codes the block `raw`, whose parse was put here with `last` literals behind its last match,
    /// and appends it to `out`: as a fast block, as one of mode 1 when that is much smaller, or as
    /// it is when neither saves enough.
    pub(super) fn emit(&mut self, raw: &[u8], last: usize, out: &mut Vec<u8>) -> Coded {
        self.emit_or_alone(raw, last, usize::MAX, out)
    }

    /// [`Self::emit`], which also looks at the block without any match where it takes more than
    /// `alone` bytes.
    pub(super) fn emit_or_alone(
        &mut self,
        raw: &[u8],
        last: usize,
        alone: usize,
        out: &mut Vec<u8>,
    ) -> Coded {
        let most = raw.len() - raw.len() / FAST_MIN_SAVING;
        let n_lits = self.lits.len();
        let mut lits = self.lit_coder.plan(&self.lits);
        let lit_price = (n_lits >= 256).then(|| (lits.size * 128 / n_lits).clamp(8, 128) as i32);
        // Noise, and matches that cover next to nothing of it.
        if lits.size >= most {
            Self::store(raw, out);
            return Coded { with_matches: false, lit_price };
        }
        let seqs = (!self.seqs.is_empty()).then(|| self.seq_coder.plan(&self.seqs));
        let head = 9 + 1 + 6;
        let mut size = head + lits.size + seqs.as_ref().map_or(0, |plan| plan.size);
        let mut with_matches = seqs.is_some();

        // The same bytes without any match, kept when smaller.
        if with_matches && (alone < size || matches_may_not_pay(raw, size.min(most), lits.size, n_lits)) {
            let alone = self.lit_coder.plan(raw);
            if head + alone.size < size {
                size = head + alone.size;
                lits = alone;
                with_matches = false;
            }
        }

        // What its literals save in mode 1.
        if lits.ans_size.saturating_add(size / 32) < lits.size {
            self.replay(raw, with_matches);
            let last = if with_matches { last } else { raw.len() };
            with_matches &= emit_block_fast(raw, last as u32, &mut self.bb, out);
            return Coded { with_matches, lit_price };
        }

        if size < most {
            self.code(raw, last, &lits, seqs.as_ref().filter(|_| with_matches));
            let coded = &self.bb.encoded;
            if coded.len() < raw.len() {
                put_u32(out, raw.len() as u32);
                out.push(MODE);
                put_u32(out, coded.len() as u32);
                out.extend_from_slice(coded);
                return Coded { with_matches, lit_price };
            }
            // The decoder does not see the tables of this block.
            self.forget_tables();
        }
        Self::store(raw, out);
        Coded { with_matches: false, lit_price }
    }

    /// How many literals the parse of the last block left.
    pub(super) fn literals(&self) -> usize {
        self.lits.len()
    }

    /// Appends the block `raw` as it is.
    fn store(raw: &[u8], out: &mut Vec<u8>) {
        put_u32(out, raw.len() as u32);
        out.push(0);
        out.extend_from_slice(raw);
    }

    /// Puts the payload of a fast block, as planned, in `bb.encoded`. Without a plan for the
    /// sequences, all of `raw` is literals.
    fn code(&mut self, raw: &[u8], last: usize, lits: &LitPlan, seqs: Option<&SeqPlan>) {
        let coded = &mut self.bb.encoded;
        coded.clear();
        coded.push(lits.flags);
        let (from, last) = if seqs.is_some() { (&self.lits[..], last) } else { (raw, raw.len()) };
        put_varint_u32(coded, from.len() as u32);
        put_varint_u32(coded, last as u32);
        self.lit_coder.put(from, lits, coded, self.wide);
        if let Some(seqs) = seqs {
            self.seq_coder.put(&self.seqs, seqs, coded, self.wide);
        }
    }

    /// Gives the parse to a [`SeqSink`].
    fn replay(&mut self, raw: &[u8], with_matches: bool) {
        let mut sink = SeqSink::new(&mut self.bb, raw.len());
        let mut at = 0;
        let seqs = if with_matches { &self.seqs[..] } else { &[] };
        for (ll, ml, off) in Packed::list(seqs) {
            // SAFETY: the parse kept the same contract: each sequence starts 16 bytes before the
            // end of the block or earlier, and one with a new offset spans 4 bytes or more.
            unsafe {
                let from = raw[at..].as_ptr();
                if off < NEW_OFFSET {
                    sink.push_rep(from, ll, ml - 2, off);
                } else {
                    sink.push_new(from, ll, ml - 2, off - 3);
                }
            }
            at += ll + ml;
        }
        sink.finish(&raw[at..]);
    }
}
