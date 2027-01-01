//! Levels 4 and 5: fast blocks, with the parse that takes least by the prices of the blocks before.
//!
//! The parse goes through a block in stretches. Each position of one is a node. A literal leads to
//! it from the node before, and matches from others behind it: it keeps the cheapest way, which
//! is final once all nodes before it are done. A stretch ends at a node that every way goes
//! through, or with a match of [`NICE`] bytes, which is taken as it is.
//!
//! Most of the time goes to the search for matches, and few nodes need one: where a match already
//! leads on to the next node for little more than this one takes, the nodes behind it mostly find
//! the rest of that match. They only enter the tables. The levels differ in their [`Effort`].

use super::fast_block::prices::{Prices, BIT, LENGTHS};
use super::fast_block::{Encoder, Sink, MAX_BLOCK};
use super::*;
use core::hint::select_unpredictable as either;

/// No match starts in the last bytes of a block: the loads all lie in it that way.
const TAIL: usize = 32;
const _: () = assert!(TAIL >= FAST_TAIL && TAIL >= NICE);

/// A match of so many bytes ends a stretch; remaining hits in the current buckets may extend it.
const NICE: usize = LENGTHS;
/// Most nodes of a stretch.
const STRETCH: usize = 1024;

/// Bits of a position in both tables. Those of the hash above them tell most entries for other
/// bytes. What the position lacks only hides matches: the bytes are compared all the same.
const LONG_POS: u32 = (1 << 27) - 1;
const SHORT_POS: u32 = (1 << 24) - 1;

/// Below it, an offset code is the number of a repeated offset. Above, it is the offset plus 3.
const NEW: u32 = 4;
/// Farthest offset: its code and a length share 32 bits.
const FAR: u32 = (1 << (32 - LEN_BITS)) - NEW;
/// Bits of a length in a link.
const LEN_BITS: u32 = NICE.ilog2();

/// The hashes of the next positions are made this many at a time, once fewer than `EARLY` are
/// left: their entries are in the cache when the parse comes there.
const BATCH: usize = 16;
const EARLY: usize = 8;
const RING: usize = 64;
const _: () = assert!(EARLY + BATCH < RING);

/// The search takes larger steps after so many bytes without a match, and again after as many more.
const PATIENCE: usize = 1024;
/// The same behind a block where matches covered less than one byte in [`COVERED`]. There a few
/// short ones turn up all along. What counts is a long one from far back, and each position that
/// is searched takes the place of an older one in the tables.
const LITTLE_PATIENCE: usize = 128;
const COVERED: usize = 16;

/// What a level spends on the search for matches.
///
/// Both tables have buckets with the last positions of a hash, by four bytes and by eight. Those of
/// eight bytes reach farther back, where a match has to be longer to pay.
trait Effort {
    /// Entries of a bucket by four bytes: 4, 8 or 16.
    const SHORT: usize;
    /// Most buckets of that table, as a power of two.
    const SHORT_BITS: u32;
    /// The same by eight bytes.
    const LONG: usize;
    const LONG_BITS: u32;
    /// A node looks for matches when the next one takes this much more, or has no way yet.
    const MARGIN: u32;
    /// Also looks for the last place of three bytes. It pays where a literal comes before.
    const THREE: bool;
}

struct Level4;
impl Effort for Level4 {
    const SHORT: usize = 4;
    const SHORT_BITS: u32 = 18;
    const LONG: usize = 8;
    const LONG_BITS: u32 = 18;
    const MARGIN: u32 = 11 * BIT / 2;
    const THREE: bool = false;
}

struct Level5;
impl Effort for Level5 {
    const SHORT: usize = 8;
    const SHORT_BITS: u32 = 18;
    const LONG: usize = 16;
    const LONG_BITS: u32 = 20;
    const MARGIN: u32 = BIT / 2;
    const THREE: bool = true;
}

/// Width of the table by three bytes, and the farthest offset it is used for.
const THREE_BITS: u32 = 16;
const THREE_FAR: u32 = 1 << 16;

/// A cache line of entries. No bucket lies in two.
#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct Line([u32; 16]);

/// Widths of the tables by four and by eight bytes for a chunk of `len` bytes: room for each
/// position, up to what the level has. In a `tight` plan the second one is as wide as the first.
fn widths<E: Effort>(len: usize, tight: bool) -> (u32, u32) {
    let width = |ways: usize, most: u32| len.div_ceil(ways).max(16).next_power_of_two().ilog2().min(most);
    let most = if tight { E::SHORT_BITS } else { E::LONG_BITS };
    (width(E::SHORT, E::SHORT_BITS), width(E::LONG, most))
}

/// `table` with `1 << bits` empty buckets.
fn empty_table(table: &mut Vec<Line>, bits: u32, ways: usize) -> *mut u32 {
    table.clear();
    table.resize((ways << bits).div_ceil(16), Line::default());
    table.as_mut_ptr().cast()
}

/// Which of the `ways` entries of `bucket` have the tag `tag` above the bits `pos`, a bit for each.
///
/// # Safety
/// `bucket` has `ways` entries, a multiple of four, and is aligned to 16 bytes.
#[inline(always)]
unsafe fn hits(bucket: *const u32, ways: usize, pos: u32, tag: u32) -> u32 {
    let mut hits = 0;
    for i in (0..ways).step_by(4) {
        // SAFETY: the caller's bucket has these four entries.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            let entries = _mm_load_si128(bucket.add(i).cast());
            let tags = _mm_and_si128(entries, _mm_set1_epi32(!pos as i32));
            let same = _mm_cmpeq_epi32(tags, _mm_set1_epi32(tag as i32));
            hits |= (_mm_movemask_ps(_mm_castsi128_ps(same)) as u32) << i;
        }
        #[cfg(not(target_arch = "x86_64"))]
        for i in i..i + 4 {
            // SAFETY: as above.
            hits |= u32::from(unsafe { *bucket.add(i) } & !pos == tag) << i;
        }
    }
    hits
}

/// Adds an entry in place of the oldest one. The newest is the first.
///
/// # Safety
/// As for [`hits`].
#[inline(always)]
unsafe fn push(bucket: *mut u32, ways: usize, entry: u32) {
    // SAFETY: the caller's bucket has these entries.
    unsafe {
        for i in (4..ways).step_by(4).rev() {
            let moved = bucket.add(i - 1).cast::<[u32; 4]>().read();
            bucket.add(i).cast::<[u32; 4]>().write(moved);
        }
        let [a, b, c, _] = bucket.cast::<[u32; 4]>().read();
        bucket.cast::<[u32; 4]>().write([entry, a, b, c]);
    }
}

struct Nodes {
    /// The cheapest match that ends at each node, [`NONE`] without one: in the high half what the
    /// way through it takes, in the low half its link, that is its offset code and its length.
    by_match: [u64; NODES],
    /// Literals behind the last match, 0 where the way comes by a match.
    run: [u32; NODES],
    /// The repeated offsets, of the nodes that looked for matches.
    rep: [[u32; 4]; NODES],
    /// The hashes of four and of eight bytes at the next positions.
    hashes: [[u32; 2]; RING],
    /// The way back through a stretch: the literals and the link of each match.
    path: [(u32, u32); STRETCH / 3 + 1],
}
/// The matches of the last node that looks for some end here.
const NODES: usize = STRETCH + NICE;
const NONE: u64 = u64::MAX;
/// What the first node of a stretch has. One more literal can take less than nothing.
const FIRST: u32 = 1 << 24;

pub(super) struct FastOptState {
    long: Vec<Line>,
    short: Vec<Line>,
    three: Vec<u32>,
    nodes: Box<Nodes>,
    prices: Box<Prices>,
    pub(super) coder: Encoder,
}

impl FastOptState {
    pub(super) fn new() -> Self {
        Self {
            long: Vec::new(),
            short: Vec::new(),
            three: Vec::new(),
            nodes: Box::new(Nodes {
                by_match: [NONE; _],
                run: [0; _],
                rep: [[0; 4]; _],
                hashes: [[0; 2]; _],
                path: [(0, 0); _],
            }),
            prices: Prices::new(),
            coder: Encoder::new(),
        }
    }

    /// Bytes of the match tables for a chunk of `len` bytes.
    pub(super) fn table_bytes(level: i32, len: usize, tight: bool) -> usize {
        fn of<E: Effort>(len: usize, tight: bool) -> usize {
            let (short, long) = widths::<E>(len, tight);
            let table = |ways: usize, bits: u32| ((4 * ways) << bits).next_multiple_of(size_of::<Line>());
            let three = if E::THREE { 4 << THREE_BITS } else { 0 };
            table(E::SHORT, short) + table(E::LONG, long) + three
        }
        if level == 4 { of::<Level4>(len, tight) } else { of::<Level5>(len, tight) }
    }

    /// Heap bytes of [`Self::new`].
    pub(super) const FIXED_BYTES: usize = size_of::<Nodes>() + size_of::<Prices>();

    /// Heap bytes beside the match tables, for blocks of `blk` bytes.
    pub(super) const fn block_bytes(blk: usize) -> usize {
        Self::FIXED_BYTES + Encoder::bytes(blk)
    }
}

/// Codes a chunk at level 4 or 5, with smaller tables when the plan is `tight`.
pub(super) fn compress_chunk(src: &[u8], level: i32, tight: bool, out: &mut Vec<u8>, st: &mut FastOptState) {
    if level == 4 {
        compress_with::<Level4>(src, tight, out, st);
    } else {
        compress_with::<Level5>(src, tight, out, st);
    }
}

fn compress_with<E: Effort>(src: &[u8], tight: bool, out: &mut Vec<u8>, st: &mut FastOptState) {
    let (short_bits, long_bits) = widths::<E>(src.len(), tight);
    let full = (short_bits, long_bits) == (E::SHORT_BITS, E::LONG_BITS);
    let short = empty_table(&mut st.short, short_bits, E::SHORT);
    let long = empty_table(&mut st.long, long_bits, E::LONG);
    let three = if E::THREE { reset_hash(&mut st.three, THREE_BITS, 0).as_mut_ptr() } else { core::ptr::null_mut() };
    let (nodes, prices, coder) = (&mut *st.nodes, &mut *st.prices, &mut st.coder);
    coder.forget();
    prices.forget();
    let mut reps = [1u32, 4, 8, 16];
    let mut start = 0;
    let mut patience = PATIENCE;
    while start < src.len() {
        let end = src.len().min(start + MAX_BLOCK);
        let saved_reps = reps;
        let mut sink = coder.start(end - start);
        let mut anchor = start;
        if end - start > TAIL {
            prices.prepare(&src[start..end]);
            // SAFETY: the tables have as many buckets as their widths tell, those of the level when
            // they are full. They were cleared for this chunk, and only the parser fills them.
            (sink, anchor) = unsafe {
                if full {
                    let parser = Parser::<E, true> {
                        src: &src[..end], short, long, three, short_bits, long_bits, nodes: &raw mut *nodes, prices,
                        effort: core::marker::PhantomData,
                    };
                    parser.parse(start, &mut reps, sink, patience)
                } else {
                    let parser = Parser::<E, false> {
                        src: &src[..end], short, long, three, short_bits, long_bits, nodes: &raw mut *nodes, prices,
                        effort: core::marker::PhantomData,
                    };
                    parser.parse(start, &mut reps, sink, patience)
                }
            };
        }
        sink.finish(&src[anchor..end]);
        let raw = &src[start..end];
        let covered = raw.len() - coder.literals();
        let block = coder.emit_or_alone(raw, end - anchor, Prices::literals_size(raw), out);
        let worth_it = block.with_matches && covered * COVERED >= raw.len();
        patience = if worth_it { PATIENCE } else { LITTLE_PATIENCE };
        if block.with_matches {
            prices.learn(coder);
        } else {
            // A parse whose matches do not pay must not make the next ones cheaper.
            prices.learn_literals(raw);
            reps = saved_reps;
        }
        start = end;
    }
}

/// Finds the parse of a block.
///
/// The positions its methods take leave [`TAIL`] bytes before the end of the block, and lie
/// behind all those that are in the tables. The nodes are below [`STRETCH`].
struct Parser<'a, E: Effort, const FULL: bool> {
    /// The chunk up to the end of the block.
    src: &'a [u8],
    /// Buckets of positions by four bytes and by eight.
    short: *mut u32,
    long: *mut u32,
    /// The last position by three bytes, if the level looks for them.
    three: *mut u32,
    /// Widths of the first two tables. With `FULL` they are those of the level.
    short_bits: u32,
    long_bits: u32,
    nodes: *mut Nodes,
    prices: &'a Prices,
    effort: core::marker::PhantomData<E>,
}

impl<E: Effort, const FULL: bool> Parser<'_, E, FULL> {
    #[inline(always)]
    unsafe fn at(&self, p: usize) -> *const u8 {
        // SAFETY: the caller's position lies in the source.
        unsafe { self.src.as_ptr().add(p) }
    }

    // SAFETY of these four: the caller's node is below `NODES`. References to the arrays would
    // each take a register, where `nodes` serves them all.
    #[inline(always)]
    unsafe fn by_match(&self, node: usize) -> *mut u64 {
        unsafe { (&raw mut (*self.nodes).by_match).cast::<u64>().add(node) }
    }
    #[inline(always)]
    unsafe fn run(&self, node: usize) -> *mut u32 {
        unsafe { (&raw mut (*self.nodes).run).cast::<u32>().add(node) }
    }
    #[inline(always)]
    unsafe fn rep(&self, node: usize) -> *mut [u32; 4] {
        unsafe { (&raw mut (*self.nodes).rep).cast::<[u32; 4]>().add(node) }
    }
    #[inline(always)]
    unsafe fn hashes(&self, p: usize) -> *mut [u32; 2] {
        unsafe { (&raw mut (*self.nodes).hashes).cast::<[u32; 2]>().add(p % RING) }
    }

    /// The hashes of the four and of the eight bytes at `p`.
    #[inline(always)]
    unsafe fn hash(&self, p: usize) -> [u32; 2] {
        // SAFETY: eight bytes can be read at `p`.
        let eight = unsafe { load_u64_le(self.at(p)) };
        let four = (u64::from(eight as u32).wrapping_mul(0xCF1B_BCDC_B7A5_6463) >> 32) as u32;
        let h8 = (eight.rotate_left(24).wrapping_mul(0xCF1B_BCDC_B7A5_6463) >> 32) as u32;
        [four, h8]
    }

    /// The bucket for a hash of four bytes, and the tag of its entries.
    #[inline(always)]
    unsafe fn short_bucket(&self, hash: u32) -> (*mut u32, u32) {
        let bits = if FULL { E::SHORT_BITS } else { self.short_bits };
        // SAFETY: the table has `1 << bits` buckets.
        (unsafe { self.short.add((hash >> (32 - bits)) as usize * E::SHORT) }, hash << bits & !SHORT_POS)
    }

    /// The bucket for a hash of eight bytes, and the tag of its entries.
    #[inline(always)]
    unsafe fn long_bucket(&self, hash: u32) -> (*mut u32, u32) {
        let bits = if FULL { E::LONG_BITS } else { self.long_bits };
        // SAFETY: the table has `1 << bits` buckets.
        (unsafe { self.long.add((hash >> (32 - bits)) as usize * E::LONG) }, hash << bits & !LONG_POS)
    }

    /// The place for the three bytes at `p` in their table.
    #[inline(always)]
    unsafe fn near(&self, p: usize) -> *mut u32 {
        // SAFETY: four bytes can be read at `p`, and the table has `1 << THREE_BITS` entries.
        unsafe {
            let bytes = load_u32_le(self.at(p)) << 8;
            self.three.add((bytes.wrapping_mul(0x9E37_79B1) >> (32 - THREE_BITS)) as usize)
        }
    }

    /// Has the hashes of `p` ready, and those of the next positions, up to `hashed`.
    #[inline(always)]
    unsafe fn look_ahead(&self, p: usize, hashed: &mut usize) {
        if p + EARLY < *hashed {
            return;
        }
        let from = p.max(*hashed);
        *hashed = from + BATCH;
        for next in from..from + BATCH {
            // The parse does not come to the last ones.
            let next = next.min(self.src.len() - 8);
            // SAFETY: eight bytes can be read there.
            unsafe {
                let [four, eight] = self.hash(next);
                *self.hashes(next) = [four, eight];
                bt_opt::prefetch_t0(self.short_bucket(four).0.cast());
                bt_opt::prefetch_t0(self.long_bucket(eight).0.cast());
            }
        }
    }

    /// Puts `p` in the tables, with its hashes. A long match is found a byte later as well: the nodes
    /// without a search leave out every other position there.
    #[inline(always)]
    unsafe fn enter(&self, p: usize, [four, eight]: [u32; 2], searched: bool) {
        // SAFETY: the places lie in the tables.
        unsafe {
            let (bucket, tag) = self.short_bucket(four);
            push(bucket, E::SHORT, tag | p as u32 & SHORT_POS);
            if searched || p.is_multiple_of(2) {
                let (bucket, tag) = self.long_bucket(eight);
                push(bucket, E::LONG, tag | p as u32 & LONG_POS);
            }
            if E::THREE {
                self.near(p).write(p as u32);
            }
        }
    }

    /// Bytes from `p` on that repeat those `off` before them.
    #[inline(always)]
    unsafe fn same(&self, p: usize, off: u32) -> usize {
        // SAFETY: `off` is `p` at most, and the block goes on for 16 bytes or more.
        unsafe { match_len16(self.at(p - off as usize), self.at(p), self.src.as_ptr_range().end) }
    }

    /// Prices the matches from `node` with the offset `code` that have `lens` bytes. The way up to
    /// the match, with its offset, takes `price`.
    #[inline(always)]
    unsafe fn relax(&self, node: usize, price: u32, code: u32, lens: core::ops::RangeInclusive<usize>) {
        let base = u64::from(price) << 32 | u64::from(code << LEN_BITS);
        let table = self.prices.lengths(code < NEW);
        for len in lens {
            // SAFETY: the lengths are below `NICE`.
            unsafe {
                let to = self.by_match(node + len);
                // Volatile, or this becomes a loop for vectors, which takes longer to set up than
                // the few rounds it mostly has.
                to.write(to.read_volatile().min(base + *table.get_unchecked(len)));
            }
        }
    }

    /// Prices the matches from `node`, at `p`, where `price` leads behind `run` literals. Returns the
    /// longest length, 0 without any, and the offset code when it is a nice one: that match has no
    /// price.
    #[inline(always)]
    unsafe fn search(&self, node: usize, p: usize, price: u32, run: usize) -> (usize, u32) {
        // SAFETY: the hashes are ready, the places lie in the tables, and all offsets are 1 to `p`.
        // The repeated ones are those of earlier matches or the first ones, 16 at most, and `p` is
        // 16 or more. The entries were made at earlier positions, or are 0: the bits that one lacks
        // can only bring it closer, down to `p` itself.
        unsafe {
            let [four, eight] = *self.hashes(p);
            let mut longest = 0;
            let mut nice_code = 0u32;
            // Repeated offsets, from three bytes on.
            let reps = &*self.rep(node);
            let head4 = load_u32_le(self.at(p));
            let mut again = 0;
            for (i, &off) in reps.iter().enumerate() {
                again |= u32::from((load_u32_le(self.at(p - off as usize)) ^ head4) << 8 == 0) << i;
            }
            while again != 0 {
                let which = again.trailing_zeros();
                again &= again - 1;
                let len = self.same(p, reps[which as usize % 4]);
                if len > longest {
                    if len >= NICE {
                        return (len, which);
                    }
                    let price = price.wrapping_add(self.prices.again(which, run));
                    self.relax(node, price, which, longest.max(2) + 1..=len);
                    longest = len;
                }
            }

            let mut priced = longest;
            if E::THREE && run != 0 && longest < 3 {
                let off = p as u32 - *self.near(p);
                if off <= THREE_FAR && (load_u32_le(self.at(p - off as usize)) ^ head4) << 8 == 0 {
                    self.relax(node, price + self.prices.new_offset(off), off + NEW - 1, 3..=3);
                    priced = 3;
                }
            }
            // New ones, from four bytes on. The closest come first: one is of use for the lengths
            // that no closer one has. Most have none, and the four bytes that end where a longer
            // match would tell.
            longest = longest.max(3);
            let mut bytes = load_u32_le(self.at(p + longest - 3));
            let try_new = |off: u32, longest: &mut usize, nice_code: &mut u32, bytes: &mut u32| -> bool {
                if load_u32_le(self.at(p - off as usize + *longest - 3)) != *bytes {
                    return false;
                }
                let len = self.same(p, off);
                if len > *longest && off != 0 {
                    let code = off + NEW - 1;
                    if len >= NICE {
                        *longest = len;
                        *nice_code = code;
                        if p + len >= self.src.len() || len >= 256 {
                            return true;
                        }
                        *bytes = load_u32_le(self.at(p + len - 3));
                    } else {
                        let price = price + self.prices.new_offset(off);
                        self.relax(node, price, code, *longest + 1..=len);
                        *longest = len;
                        *bytes = load_u32_le(self.at(p + len - 3));
                    }
                }
                false
            };

            let (bucket, tag) = self.short_bucket(four);
            let mut found = hits(bucket, E::SHORT, SHORT_POS, tag);
            while found != 0 {
                let entry = *bucket.add(found.trailing_zeros() as usize);
                found &= found - 1;
                let off = (p as u32).wrapping_sub(entry) & SHORT_POS;
                if try_new(off, &mut longest, &mut nice_code, &mut bytes) {
                    return (longest, nice_code);
                }
            }
            let (bucket, tag) = self.long_bucket(eight);
            let mut found = hits(bucket, E::LONG, LONG_POS, tag);
            while found != 0 {
                let entry = *bucket.add(found.trailing_zeros() as usize);
                found &= found - 1;
                let off = (p as u32).wrapping_sub(entry) & LONG_POS;
                if off <= FAR && try_new(off, &mut longest, &mut nice_code, &mut bytes) {
                    return (longest, nice_code);
                }
            }

            if longest >= NICE {
                return (longest, nice_code);
            }
            (if longest > 3 { longest } else { priced }, 0)
        }
    }

    /// Parses the block from `start` on into `sink`. Updates the repeated offsets, and returns the
    /// end of the last match, or `start`.
    ///
    /// # Safety
    /// The tables have as many buckets as their widths tell. All in them are 0, or were made here for
    /// the blocks before in the same source. The block has more than [`TAIL`] bytes, and
    /// `sink` was started for it.
    #[inline(never)]
    unsafe fn parse<'s>(
        &self,
        start: usize,
        reps: &mut [u32; 4],
        mut sink: Sink<'s>,
        patience: usize,
    ) -> (Sink<'s>, usize) {
        /// Positions of a nice match that enter the tables: the first ones, then one in so many.
        const FILL: usize = 8;

        let last_match = self.src.len() - TAIL;
        let mut ip = start;
        if start == 0 {
            // The first repeated offsets reach back so far.
            ip = 16;
            // SAFETY: these bytes are in the block, and 8 more.
            (0..ip).for_each(|p| unsafe { self.enter(p, self.hash(p), false) });
        }
        let mut anchor = start;
        let mut hashed = 0;
        let (mut step, mut next_step) = (1, ip + patience);
        // SAFETY: `ip` is 16 or more, and `last_match` at most where a stretch starts. Nodes look
        // for matches up to `STRETCH - 1`, and up to `last_match` in the block. The sequences lie
        // in the block one behind the other, as the stretches do.
        unsafe {
            while ip <= last_match {
                let mut node = 0;
                // The last node that a match leads to.
                let mut last = 0;
                let mut price = FIRST;
                let mut run = (ip - anchor) as u32;
                let mut rep = *reps;
                self.run(0).write(run);
                let nice = 'nodes: loop {
                    self.rep(node).write(rep);
                    if node == 0 && step > 1 {
                        *self.hashes(ip) = self.hash(ip);
                        hashed = ip + 1;
                    } else {
                        self.look_ahead(ip + node, &mut hashed);
                    }
                    let (len, code) = self.search(node, ip + node, price, run as usize);
                    self.enter(ip + node, *self.hashes(ip + node), true);
                    if len >= NICE {
                        break (len, code);
                    }
                    last = last.max(node + len);
                    // On to the next node that looks for matches.
                    loop {
                        if node == last {
                            break 'nodes (0, 0);
                        }
                        node += 1;
                        let p = ip + node;
                        let (lit, before) = (*self.at(p - 1), *self.at(p - 2));
                        let by_literal =
                            price.wrapping_add(self.prices.literal(lit, before, run as usize));
                        let by_match = (*self.by_match(node) >> 32) as u32;
                        price = by_literal.min(by_match);
                        run = either(by_literal <= by_match, run + 1, 0);
                        self.run(node).write(run);
                        if node == last || node == STRETCH - 1 {
                            break 'nodes (0, 0);
                        }
                        if p > last_match {
                            continue;
                        }
                        if (*self.by_match(node + 1) >> 32) as u32 > price + E::MARGIN {
                            break;
                        }
                        self.look_ahead(p, &mut hashed);
                        self.enter(p, *self.hashes(p), false);
                    }
                    rep = match node - (run as usize).min(node) {
                        0 => *reps,
                        end => {
                            let link = *self.by_match(end) as u32;
                            after(&*self.rep(end - link as usize % NICE), link >> LEN_BITS)
                        }
                    };
                };
                let (nice_len, nice_code) = nice;

                if node + nice_len == 0 {
                    if ip >= next_step {
                        step += 1;
                        next_step += patience;
                    }
                    ip += step;
                    continue;
                }

                // Back along the way, then forward.
                let path = (&raw mut (*self.nodes).path).cast::<(u32, u32)>();
                let mut n = 0;
                let mut at = node - (run as usize).min(node);
                while at != 0 {
                    let link = *self.by_match(at) as u32;
                    at -= link as usize % NICE;
                    let run = *self.run(at);
                    path.add(n).write((run, link));
                    n += 1;
                    at -= (run as usize).min(at);
                }
                let dirty = if nice_len != 0 { last.max(node + NICE - 1) } else { last };
                core::slice::from_raw_parts_mut(self.by_match(0), dirty + 1).fill(NONE);
                let had_matches = n != 0 || nice_len != 0;
                let mut push = |run: usize, len: usize, code: u32| {
                    if code < NEW {
                        sink.push_rep(self.at(anchor), run, len - 2, code);
                    } else {
                        sink.push_new(self.at(anchor), run, len - 2, code - (NEW - 1));
                    }
                    anchor += run + len;
                    *reps = after(reps, code);
                };
                while n != 0 {
                    n -= 1;
                    let (run, link) = *path.add(n);
                    push(run as usize, link as usize % NICE, link >> LEN_BITS);
                }
                ip += node;
                if nice_len != 0 {
                    push(run as usize, nice_len, nice_code);
                    let from = ip + 1;
                    ip += nice_len;
                    let to = ip.min(last_match + 1);
                    let first = from + FILL - 1;
                    for p in (from..to.min(first)).chain((first..to).step_by(FILL)) {
                        self.enter(p, self.hash(p), false);
                    }
                }
                if had_matches {
                    (step, next_step) = (1, ip + patience);
                } else if ip >= next_step {
                    step += 1;
                    next_step += patience;
                }
            }
        }
        (sink, anchor)
    }
}

/// The repeated offsets behind a match with the offset `code`.
#[inline(always)]
fn after(rep: &[u32; 4], code: u32) -> [u32; 4] {
    [
        either(code < NEW, rep[code as usize % 4], code.wrapping_sub(NEW - 1)),
        either(code == 0, rep[1], rep[0]),
        either(code <= 1, rep[2], rep[1]),
        either(code <= 2, rep[3], rep[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::tests::{chunk, noise, words};
    use super::*;

    /// The size of a chunk that was checked to decode to `src`.
    fn coded(src: &[u8], level: i32, tight: bool, st: &mut FastOptState) -> usize {
        // No part went through the x86 filter.
        let mut enc = vec![0];
        compress_chunk(src, level, tight, &mut enc, st);
        let mut dec = vec![MaybeUninit::new(0u8); src.len()];
        decompress_chunk(&enc, &mut dec, &mut DecompressScratch::new()).unwrap();
        // SAFETY: all of it was written, by `new` at least.
        let same = dec.iter().zip(src).all(|(d, s)| unsafe { d.assume_init() } == *s);
        assert!(same, "level {level}, {} bytes", src.len());
        enc.len()
    }

    #[test]
    fn buckets_find_tags_and_keep_the_last_entries() {
        for ways in [4, 8, 16] {
            let mut line = Line::default();
            let bucket = line.0.as_mut_ptr();
            let mut entries = vec![0u32; ways];
            for i in 0..200u32 {
                let entry = (i * i % 3) << 24 | (SHORT_POS - i);
                // SAFETY: a line has 16 entries, and more than the alignment.
                unsafe { push(bucket, ways, entry) };
                entries.insert(0, entry);
                // SAFETY: as above. Nothing else refers to the line.
                assert_eq!(unsafe { core::slice::from_raw_parts(bucket, ways) }, &entries[..ways]);
                for tag in (0..4).map(|tag| tag << 24) {
                    let want = (0..ways).filter(|&i| entries[i] >> 24 == tag >> 24).map(|i| 1 << i).sum::<u32>();
                    // SAFETY: as above.
                    assert_eq!(unsafe { hits(bucket, ways, SHORT_POS, tag) }, want, "{i}: {tag:x}");
                }
            }
        }
    }

    #[test]
    fn offsets_move_as_in_the_decoder() {
        let rep = [70, 60, 50, 40];
        for code in 0..NEW {
            let mut want = rep;
            apply_rep_update(&mut want, code as u8, 0);
            assert_eq!(after(&rep, code), want, "{code}");
        }
        for off in [1, 2, 70, FAR] {
            let mut want = rep;
            apply_rep_update(&mut want, 4, off);
            assert_eq!(after(&rep, off + NEW - 1), want, "{off}");
        }
        assert_eq!(u64::from(FAR + NEW - 1) << LEN_BITS | (NICE as u64 - 1), u64::from(u32::MAX));
    }

    /// A stretch can end in a nice match, at a node no match jumps over, or at the last node. None
    /// of them may leave a match in `Nodes` for the next one to mistake for its own.
    #[test]
    fn a_stretch_leaves_no_match_behind() {
        let mut st = FastOptState::new();
        let mut src = crate::cl::tests::words(200_000, 1);
        for i in 0..2_000 {
            let from = i * 37 % 100_000;
            src.extend_from_within(from..from + 1 + i % (2 * NICE));
        }
        for level in [4, 5] {
            compress_chunk(&src, level, false, &mut Vec::new(), &mut st);
            assert!(st.nodes.by_match.iter().all(|&node| node == NONE), "level {level}");
        }
    }

    /// Matches as long as a node can have, one more, up to the end of the block or not quite, and
    /// blocks too short for a sequence.
    #[test]
    fn matches_of_any_length_round_trip() {
        let mut st = FastOptState::new();
        let text = noise(MAX_BLOCK + 40, 1, 0);
        for level in [4, 5] {
            for n in (0..70).chain([MAX_BLOCK - 1, MAX_BLOCK, MAX_BLOCK + 1, MAX_BLOCK + 17]) {
                coded(&vec![b'x'; n], level, false, &mut st);
                coded(&text[..n], level, false, &mut st);
            }
            for ml in (3..40).chain([NICE - 1, NICE, NICE + 1, 255, 256, 257, STRETCH, 65_535, 65_536, 65_600]) {
                for tail in [0, 1, 15, 16, 17, 33] {
                    let head = &text[..70_000.min(ml + 30)];
                    let src = [head, &text[100_000..100_020], &text[..ml], &text[90_000..][..tail]].concat();
                    let len = coded(&src, level, false, &mut st);
                    assert!(ml < 100 || len < src.len() - ml / 2, "level {level}, {ml} bytes, {tail} behind: {len}");
                }
            }
        }
    }

    /// Three bytes are a match at level 5, near by and behind a literal.
    #[test]
    fn matches_of_three_bytes_pay_at_level_5() {
        let picks = noise(120_000, 3, 0);
        let src: Vec<u8> = picks.as_chunks::<2>().0.iter().flat_map(|p| {
            let n = u32::from(p[0]).wrapping_mul(0x9E37_79B1);
            [p[1], (n >> 8) as u8, (n >> 16) as u8, (n >> 24) as u8]
        }).collect();
        let mut st = FastOptState::new();
        let [four, five] = [4, 5].map(|level| coded(&src, level, false, &mut st));
        assert!(five < four - four / 30, "{five} at level 5, {four} at level 4");
    }

    /// Bytes that barely shrink, with a few short copies that brought the search back to every
    /// position. They filled the tables of level 4, which then lost what lay far back.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "codes 40 MiB: run in release")]
    fn a_copy_from_far_back_is_found_behind_bytes_that_barely_shrink() {
        const COPY: usize = 256 << 10;
        let mut src: Vec<u8> = noise(20 << 20, 3, 0).iter().map(|b| b & 0x7F).collect();
        for at in (1000..src.len() - 20).step_by(4000) {
            src.copy_within(at - 500..at - 484, at);
        }
        let mut st = FastOptState::new();
        let before = coded(&src, 4, false, &mut st);
        src.extend_from_within(..COPY);
        let more = coded(&src, 4, false, &mut st) - before;
        assert!(more < COPY / 8, "{more} bytes for the copy");
    }

    /// More effort makes a chunk smaller, and so do larger tables where it is long.
    #[test]
    fn a_tight_plan_costs_little() {
        let mut st = FastOptState::new();
        let src = words(if cfg!(debug_assertions) { 1 << 20 } else { 12 << 20 }, 9);
        let [four, tight, roomy] =
            [(4, false), (5, true), (5, false)].map(|(level, tight)| coded(&src, level, tight, &mut st));
        assert!(roomy <= tight && tight < four, "{roomy}, {tight} when tight, {four} at level 4");
        assert!(FastOptState::table_bytes(5, 64 << 20, true) < FastOptState::table_bytes(5, 64 << 20, false) / 2);
        assert_eq!(FastOptState::table_bytes(5, 1 << 20, true), FastOptState::table_bytes(5, 1 << 20, false));
        for (level, len, tight) in [(4, 0, false), (4, 100_000, false), (5, 100_000, false), (5, 40 << 20, true)] {
            let (short, long) = if level == 4 { widths::<Level4>(len, tight) } else { widths::<Level5>(len, tight) };
            let ways = if level == 4 { [4, 8] } else { [8, 16] };
            let (mut a, mut b) = (Vec::new(), Vec::new());
            empty_table(&mut a, short, ways[0]);
            empty_table(&mut b, long, ways[1]);
            let three = if level == 5 { 4 << THREE_BITS } else { 0 };
            assert_eq!(FastOptState::table_bytes(level, len, tight), 64 * (a.len() + b.len()) + three, "{level}, {len}");
        }
    }

    /// What a state coded says nothing about the next chunk, whose archive must not depend on the
    /// worker that takes it.
    #[test]
    fn a_used_state_codes_the_same_bytes() {
        let inputs = [words(300_000, 1), noise(150_000, 2, 9), vec![0; 200_000], words(300_000, 1), noise(9, 5, 0)];
        for level in [4, 5] {
            let mut state = WorkerEncState::for_level(level);
            for src in &inputs {
                let fresh = chunk(src, level, &mut WorkerEncState::for_level(level));
                assert!(chunk(src, level, &mut state) == fresh, "level {level}, {} bytes", src.len());
            }
        }
    }

    /// With few bytes to choose from, four of them repeat at short distances all along, and almost
    /// never go on for more: those matches take more than the literals they stand for, and blocks
    /// where matches do not pay must not teach the prices that sequences are common.
    #[test]
    fn short_matches_do_not_feed_themselves() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |end: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) % end
        };
        let mut src = Vec::new();
        while src.len() < 3_000_000 {
            let case = if below(3) == 0 { 0x20 } else { 0 };
            for _ in 0..below(600) {
                src.push(b"AATTACGT"[below(8) as usize] | case);
                if src.len() % 61 == 60 {
                    src.push(b'\n');
                }
            }
            if below(20) == 0 {
                let from = below(src.len() as u64 + 1) as usize;
                src.extend_from_within(from..src.len().min(from + 300));
            }
        }
        let alone = Prices::literals_size(&src);
        for level in [4, 5] {
            let mut out = Vec::new();
            compress_chunk(&src, level, false, &mut out, &mut FastOptState::new());
            assert!(out.len() < alone + alone / 50, "level {level}: {} bytes, {alone} without a match", out.len());
        }
    }

    #[test]
    fn prices_follow_the_blocks() {
        let mut coder = Encoder::new();
        let mut prices = Prices::new();
        let byte = |i: u32| if i % 2 == 0 { b'e' } else { 32 + (i * 7 % 256 / 8) as u8 };
        let raw: Vec<u8> = (0..60_000).map(byte).collect();
        for _ in 0..4 {
            prices.prepare(&raw);
            coder.start(raw.len()).finish(&raw);
            prices.learn(&coder);
        }
        prices.prepare(&raw);
        let price = |lit: u8, before: u8| prices.literal(lit, before, 1 << 16);
        let near = |price: u32, bits: u32| price.abs_diff(bits * BIT) < BIT / 8;
        assert!(near(price(40, b'e'), 5), "{}", price(40, b'e'));
        assert!(price(b'e', 40) == BIT / 2, "{}", price(b'e', 40));
        assert!(price(200, 40) > 10 * BIT, "{}", price(200, 40));
        let far = [1 << 8, 1 << 12, 1 << 20, FAR].map(|off| prices.new_offset(off));
        assert!(far.is_sorted() && prices.again(0, 5) < far[0], "{far:?}");
        for again in [false, true] {
            let lens = prices.lengths(again);
            assert!(lens.iter().enumerate().all(|(len, &price)| price as u32 == len as u32));
        }
    }
}
