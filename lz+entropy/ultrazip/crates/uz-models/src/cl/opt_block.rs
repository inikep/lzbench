//! Block level of the optimal parser (levels 6..=9): block splitting, match collection, the
//! helper thread that finds blocks ahead of the parser, and replay.

use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::Scope;

use uz_kernels::threads::MemSlot;

use super::*;

/// Long-match coverage of one block, counted while its matches are collected: the
/// positions the finder searched (skipped positions excluded) and those whose longest
/// match reaches `LONG_LEN`.
///
/// Where long matches cover much of the searched positions (highly redundant data), the
/// last pass's extra states cost the most time per position and win the fewest bytes per
/// second spent: such a block keeps one state. Measured on the Turbo L9 pilot (nci,
/// mozilla, x-ray, enwik8-10M), see experiment `cl-adaptive-last-pass-k`.
#[derive(Default)]
pub(super) struct LongCover {
    pub(super) searched: u32,
    pub(super) long: u32,
}

impl LongCover {
    /// Longest match the coverage counts.
    pub(super) const LONG_LEN: u32 = 32;
    /// Coverage (`long / searched`, in twentieths) at or above which the last pass keeps
    /// one state, and two.
    const ONE_STATE_20THS: u64 = 6;
    const TWO_STATES_20THS: u64 = 3;
    /// Fewer searched positions than this give no reliable signal: the level's states.
    pub(super) const MIN_SEARCHED: u32 = 4096;
    /// A block whose finder searched fewer than 1/32 of its positions (the rest skipped
    /// inside very long matches) keeps the level's states: there the single-state pass
    /// over the whole block is slower than the windowed multi-state one (x-ray).
    const MIN_SEARCHED_32THS: u64 = 1;

    #[inline(always)]
    pub(super) fn add(&mut self, longest: u32) {
        self.searched += 1;
        self.long += u32::from(longest >= Self::LONG_LEN);
    }

    /// States of the last DP pass of a `blk_len`-byte block: the level's, or fewer on a
    /// block largely covered by long matches. Only a level whose last pass alone keeps
    /// more than two states adapts.
    pub(super) fn last_pass(&self, level: DpStates, blk_len: usize) -> DpStates {
        if level.slots <= 2
            || !level.last_only
            || self.searched < Self::MIN_SEARCHED
            || u64::from(self.searched) * 32 < blk_len as u64 * Self::MIN_SEARCHED_32THS
        {
            return level;
        }
        let cover = u64::from(self.long) * 20;
        let searched = u64::from(self.searched);
        let slots = if cover >= searched * Self::ONE_STATE_20THS {
            1
        } else if cover >= searched * Self::TWO_STATES_20THS {
            2
        } else {
            return level;
        };
        DpStates { slots, last_only: true }
    }
}

#[cfg(test)]
thread_local! {
    /// States each block's last DP pass kept, in coding order (tests).
    pub(super) static LAST_PASS_SLOTS: core::cell::RefCell<Vec<usize>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

pub(super) struct OptWorkerState {
    mf: BTMatchFinder,
    pm: Box<PriceModel>,
    pm_saved: Option<Box<PriceModel>>,
    pub(super) blk_matches: Vec<u32>,
    pub(super) m_start: Vec<u32>,
    pub(super) dp_price: Vec<u32>,
    pub(super) dp: Vec<OptNode>,
    pub(super) seqs: Vec<Seq>,
    pub(super) bb: BlockBuffers,
    hist_saved: Option<Box<TableHistory>>,
    replay_blk_out: Vec<u8>,
    replay_search: OptSearch,
    /// DP states kept per position, if not the level's (`UZ_DP_STATES`, tests).
    pub(super) states: Option<DpStates>,
    /// One dense match-finder tree over the whole window of levels 6, 7 and 9, when the
    /// memory plan holds it (`BTMatchFinder::init_with`).
    pub(super) full_dense: bool,
}

impl OptWorkerState {
    pub(super) fn new() -> Self {
        Self {
            mf: BTMatchFinder::new(),
            pm: PriceModel::new_default(true),
            pm_saved: None,
            blk_matches: Vec::new(),
            m_start: Vec::new(),
            dp_price: Vec::new(),
            dp: Vec::new(),
            seqs: Vec::new(),
            bb: BlockBuffers::new(),
            hist_saved: None,
            replay_blk_out: Vec::new(),
            replay_search: OptSearch::new(0, 0),
            states: DpStates::from_env(),
            full_dense: false,
        }
    }
}

#[inline(always)]
fn mdl_clog2(c: u32, log: &[f64; 1024]) -> f64 {
    if c == 0 {
        0.0
    } else if let Some(&v) = log.get(c as usize) {
        v
    } else {
        let cf = f64::from(c);
        cf * cf.log2()
    }
}

/// Computes `(H(row), H(col | row))` in bytes for a 16x16 prefix difference `[hi - lo]`.
#[inline]
fn mdl_cond16_diff(hi: &[u32; 256], lo: &[u32; 256], total: usize, log: &[f64; 1024]) -> (f64, f64) {
    let mut sum_cl_row = 0.0f64;
    let mut cond_bits = 0.0f64;
    for r in 0..16 {
        let base = r << 4;
        let mut row_sum = 0u32;
        let mut sum_cl_cell = 0.0f64;
        for c in 0..16 {
            let cnt = hi[base + c] - lo[base + c];
            if cnt != 0 {
                row_sum += cnt;
                sum_cl_cell += mdl_clog2(cnt, log);
            }
        }
        if row_sum != 0 {
            let r_log = mdl_clog2(row_sum, log);
            sum_cl_row += r_log;
            cond_bits += r_log - sum_cl_cell;
        }
    }
    let tf = total as f64;
    let row_bytes = if total == 0 { 0.0 } else { (tf * tf.log2() - sum_cl_row) * 0.125 };
    (row_bytes, cond_bits * 0.125)
}

// Adaptive recursive binary MDL block splitter for cl 5..=9: builds Order-0 byte and 16x16
// high-nibble Order-1 prefix histograms in `hs.cnt256` (zero extra heap allocation), then
// recursively shrinks `hi` when `G(V|U) + max(G(U), G(U|U_prev))` exceeds table/header cost.
pub(super) fn choose_adaptive_blk_len(
    src: &[u8],
    blk_pos: usize,
    n: usize,
    max_blk_sz: usize,
    hs: &mut LitModeHistScratch,
) -> usize {
    const MIN_BLK: usize = 64 * 1024;
    const SPLIT_THRESHOLD_BYTES: f64 = 6000.0;
    // At 2 MiB, look for a boundary every 32 KiB. Two cumulative histograms
    // of 65 rows each still fit the 256 rows in the shared scratch.
    const MAX_CHUNKS: usize = 64;

    let avail = max_blk_sz.min(n - blk_pos);
    let sub = (max_blk_sz / MAX_CHUNKS).clamp(16 * 1024, 64 * 1024);
    let min_c = MIN_BLK.div_ceil(sub);
    let m = (avail / sub).min(127);
    if m < 2 * min_c {
        return avail;
    }

    let log = &*COUNT_LOG;
    let used = 2 * (m + 1);
    hs.cnt256[0].fill(0);
    hs.cnt256[m + 1].fill(0);

    let mut u_prev = (src[blk_pos] >> 4) as usize;
    for c in 0..m {
        {
            let (prev, rest) = hs.cnt256.split_at_mut(c + 1);
            rest[0] = prev[c];
        }
        {
            let p1_idx = m + 1 + c;
            let (prev, rest) = hs.cnt256.split_at_mut(p1_idx + 1);
            rest[0] = prev[p1_idx];
        }
        let st = blk_pos + c * sub;
        let en = st + sub;
        let (lo_part, hi_part) = hs.cnt256.split_at_mut(m + 1);
        let p0_cur = &mut lo_part[c + 1];
        let p1_cur = &mut hi_part[c + 1];
        for &b in &src[st..en] {
            let u = (b >> 4) as usize;
            p0_cur[b as usize] += 1;
            p1_cur[(u_prev << 4) | u] += 1;
            u_prev = u;
        }
    }

    let (p0, p1) = hs.cnt256.split_at(m + 1);
    let mut hi = m;
    while hi >= 2 * min_c {
        let tot_n = hi * sub;
        let (tot_u, tot_vu) = mdl_cond16_diff(&p0[hi], &p0[0], tot_n, log);
        let (_, tot_uu) = mdl_cond16_diff(&p1[hi], &p1[0], tot_n, log);

        let mut best_k = 0usize;
        let mut best_gain = SPLIT_THRESHOLD_BYTES;
        for k in min_c..=(hi - min_c) {
            if n - (blk_pos + k * sub) < MIN_BLK {
                break;
            }
            let l_n = k * sub;
            let r_n = (hi - k) * sub;
            let (l_u, l_vu) = mdl_cond16_diff(&p0[k], &p0[0], l_n, log);
            let (_, l_uu) = mdl_cond16_diff(&p1[k], &p1[0], l_n, log);
            let (r_u, r_vu) = mdl_cond16_diff(&p0[hi], &p0[k], r_n, log);
            let (_, r_uu) = mdl_cond16_diff(&p1[hi], &p1[k], r_n, log);

            let g_vu = tot_vu - l_vu - r_vu;
            let g_u = tot_u - l_u - r_u;
            let g_uu = tot_uu - l_uu - r_uu;
            let gain = g_vu + g_u.max(g_uu);
            if gain > best_gain {
                best_gain = gain;
                best_k = k;
            }
        }
        if best_k == 0 {
            break;
        }
        hi = best_k;
    }

    hs.cnt256[..used].fill([0u32; 256]);
    if hi < m { hi * sub } else { avail }
}

/// Search effort of one optimal-parser level (6..=9).
#[derive(Clone, Copy)]
pub(super) struct OptParams {
    pub(super) max_win: u32,
    pub(super) depth: u32,
    pub(super) nice_len: u32,
    dp_passes: usize,
    /// Largest block the level parses and codes in one piece.
    pub(super) blk_sz: usize,
    /// Extend a tiered search past 16 MiB with the denser samples and 128 MiB reach.
    pub(super) ldm: bool,
    /// States the last DP pass keeps per position (`DpStates`).
    pub(super) dp_slots: usize,
}

pub(super) const fn opt_params(level: i32) -> OptParams {
    let (max_win, depth, nice_len, dp_passes, blk_sz, ldm, dp_slots) = match level {
        6 => (1u32 << 24, 20, 64, 1, 256 * 1024, false, 1),
        7 => (1u32 << 25, 32, 64, 2, 256 * 1024, false, 1),
        8 => (1u32 << 26, 64, 192, 2, 1024 * 1024, true, 4),
        _ => (1u32 << 27, 256, 273, 4, 2048 * 1024, true, 4),
    };
    OptParams { max_win, depth, nice_len, dp_passes, blk_sz, ldm, dp_slots }
}

/// Positions inside a match at least this long have no normal match list.
fn skip_threshold(level: i32, nice_len: u32) -> u32 {
    match level {
        6 | 7 => 32,
        _ => nice_len.clamp(64, 128),
    }
}

/// Keep at most 32 words per position, so a full buffer covers at least
/// 1/8 of the requested block. The finder reaches 128 MiB at most. A
/// distance minus one fits in 27 bits, leaving 5 for lengths 2..32 and
/// an escape followed by the full length.
const OPT_WORDS_PER_POS: usize = 4;
pub(super) const OPT_WORDS_PER_CALL: usize = 32;
pub(super) const DIST_BITS: u32 = 27;

#[inline(always)]
pub(super) fn append_matches(words: &mut Vec<u32>, matches: &[Match]) {
    let Some((&last, shorter)) = matches.split_last() else { return };
    let end = words.len() + OPT_WORDS_PER_CALL;
    let reserve_last = 1 + usize::from(last.len > 32);
    for &m in shorter {
        if words.len() + 1 + usize::from(m.len > 32) + reserve_last > end {
            break;
        }
        push_match(words, m);
    }
    push_match(words, last);
}

#[inline(always)]
pub(super) fn push_match(words: &mut Vec<u32>, m: Match) {
    debug_assert!((1..=1 << DIST_BITS).contains(&m.dist) && m.len >= 2);
    words.push((m.dist - 1) | ((m.len - 2).min(31) << DIST_BITS));
    if m.len > 32 {
        words.push(m.len);
    }
}

#[cfg(test)]
pub(super) fn unpack_match(word: u32, words: &mut core::slice::Iter<'_, u32>) -> Match {
    let code = word >> DIST_BITS;
    let len = if code == 31 { *words.next().expect("extended length") } else { code + 2 };
    Match { len, dist: (word & ((1 << DIST_BITS) - 1)) + 1 }
}

const fn opt_match_cap(max_blk: usize) -> usize {
    let cap = OPT_WORDS_PER_POS * max_blk;
    if cap < 2 * OPT_WORDS_PER_CALL { 2 * OPT_WORDS_PER_CALL } else { cap }
}

/// Bytes the optimal parser holds for one block of at most `max_blk` bytes: the match
/// list, three DP arrays, and the block buffers.
pub(super) const fn opt_block_bytes(max_blk: usize) -> usize {
    opt_match_cap(max_blk) * core::mem::size_of::<u32>()
        + (max_blk + 1) * core::mem::size_of::<u32>()
        + BlockLimits::opt(max_blk).bytes()
        + (max_blk + 1) * (size_of::<u32>() + size_of::<OptNode>())
}

/// Bytes a helper thread takes for a worker that codes blocks of at most `max_blk` bytes: a
/// second match list, and 1 MiB for the histograms that split the blocks.
const fn helper_bytes(max_blk: usize) -> usize {
    (opt_match_cap(max_blk) + max_blk + 1) * core::mem::size_of::<u32>() + (1 << 20)
}

/// What a Turbo worker at levels 6..=9 asks [`SpareThreads::try_take_mem`] for, for its first
/// helper thread. No part of `encode_worker_bytes`: the archive must not depend on it.
///
/// `None` below level 6, and where a segment has fewer than four blocks. A helper starts with the
/// second one, so it finds too few of them to count on.
pub fn turbo_helper_bytes(level: i32, segment_bytes: usize) -> Option<usize> {
    let blk_sz = opt_params(level).blk_sz;
    (level >= 6 && segment_bytes / blk_sz >= 4).then(|| helper_bytes(blk_sz))
}

/// Cuts the block that starts at `blk_pos` and lists its matches. Returns its length, whether a
/// split ends it, and what long matches cover of it.
#[allow(clippy::too_many_arguments)]
fn find_opt_block(
    src: &[u8],
    n: usize,
    blk_pos: usize,
    blk_sz: usize,
    adaptive_split: bool,
    nice_len: u32,
    skip_thresh: u32,
    match_cap: usize,
    mf: &mut BTMatchFinder,
    hs: &mut Option<Box<LitModeHistScratch>>,
    tmp_m: &mut [Match; 300],
    m_start: &mut Vec<u32>,
    blk_matches: &mut Vec<u32>,
) -> (usize, bool, LongCover) {
    #[cfg(test)]
    {
        let (start, bad) = (src.as_ptr() as usize, FINDER_PANICS_PAST.load(std::sync::atomic::Ordering::Relaxed));
        assert!(!(start + 1..=start + blk_pos).contains(&bad), "a test wants the finder to panic");
    }
    let max_here = blk_sz.min(n - blk_pos);
    let mut blk_len = if adaptive_split {
        let hs = hs.get_or_insert_with(LitModeHistScratch::new);
        choose_adaptive_blk_len(src, blk_pos, n, blk_sz, hs)
    } else {
        max_here
    };
    let mut next_was_split = adaptive_split && blk_len < max_here;
    enc_prof::lap(enc_prof::SPLIT);
    let blk_end = blk_pos + blk_len;

    blk_matches.clear();
    m_start.resize(blk_len + 1, 0);
    let mut p = blk_pos;
    let mut cover = LongCover::default();
    // Returns the matches of one position after the other, while the walks of the next ones
    // are under way.
    let mut search = mf.search_block(src, blk_pos, blk_end, n, nice_len, skip_thresh, tmp_m);
    while p < blk_end {
        if blk_matches.len() + OPT_WORDS_PER_CALL > match_cap {
            // The buffer is full: this block ends here and the next one starts at `p`,
            // which `search` takes back from the finder if its walk is under way. Matches
            // found so far may run past the new end; the DP clamps every length to the block.
            blk_len = p - blk_pos;
            next_was_split = false;
            break;
        }
        let rel = p - blk_pos;
        m_start[rel] = blk_matches.len() as u32;
        let found = search.matches_at(p);
        let longest = found.last().map_or(0, |m| m.len);
        cover.add(longest);
        // Keep nearest candidates and always retain the longest.
        append_matches(blk_matches, found);
        if longest >= skip_thresh {
            let mut skip = longest as usize;
            if p + skip > blk_end {
                skip = blk_end - p;
            }
            m_start[rel + 1..rel + skip].fill(blk_matches.len() as u32);
            // Index the ends of the skipped match.
            for s in 1..8.min(skip) {
                search.skip_pos(p + s);
            }
            for s in 8.max(skip.saturating_sub(4))..skip {
                search.skip_pos(p + s);
            }
            p += skip;
        } else {
            p += 1;
        }
    }
    drop(search);
    m_start[blk_len] = blk_matches.len() as u32;
    (blk_len, next_was_split, cover)
}

#[cfg(test)]
thread_local! {
    /// Has every block fit prices to its last parse, read or not.
    static FIT_EVERY_BLOCK: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    /// Blocks parsed before another one, and before a split.
    static BLOCKS_BEFORE: core::cell::Cell<[usize; 2]> = const { core::cell::Cell::new([0; 2]) };
    /// Called on the thread that parses, once per block and before its passes.
    static ON_BLOCK: core::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { core::cell::RefCell::new(None) };
}

/// Address of a source byte past which finding a block panics, on any thread (tests).
#[cfg(test)]
static FINDER_PANICS_PAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether anything reads prices fitted to the last parse of a block that ends at `blk_end`:
/// the next block of the chunk does, unless it follows a split and so starts from the default
/// prices.
fn last_prices_are_read(blk_end: usize, n: usize, next_was_split: bool) -> bool {
    #[cfg(test)]
    {
        ON_BLOCK.with_borrow_mut(|call| call.as_mut().map(|call| call()));
        let [blocks, splits] = BLOCKS_BEFORE.get();
        BLOCKS_BEFORE.set([blocks + usize::from(blk_end < n), splits + usize::from(next_was_split)]);
        if FIT_EVERY_BLOCK.get() {
            return true;
        }
    }
    blk_end < n && !next_was_split
}

/// The matches of one block, position after position: those of `i` start at `words[m_start[i]]`.
struct MatchList<'a> {
    m_start: Vec<u32>,
    words: Vec<u32>,
    /// What a list beside the worker's own takes from the memory of the helpers, until it drops.
    _lent: Option<MemSlot<'a>>,
}

/// A block with its matches, ready to parse.
struct FoundBlock<'a> {
    pos: usize,
    len: usize,
    /// A split ends the block before, so this one starts from the default prices.
    after_split: bool,
    /// A split ends this one: no other block reads its last prices.
    before_split: bool,
    cover: LongCover,
    list: MatchList<'a>,
}

/// Cuts a chunk into blocks and lists their matches, in order. It reads nothing the parser
/// writes, so it can run ahead on another thread.
struct BlockFinder<'a> {
    src: &'a [u8],
    mf: &'a mut BTMatchFinder,
    blk_sz: usize,
    adaptive_split: bool,
    nice_len: u32,
    skip_thresh: u32,
    match_cap: usize,
    tmp_m: [Match; 300],
    pos: usize,
    after_split: bool,
}

impl BlockFinder<'_> {
    fn done(&self) -> bool {
        self.pos == self.src.len()
    }

    fn next_block<'l>(
        &mut self,
        mut list: MatchList<'l>,
        hs: &mut Option<Box<LitModeHistScratch>>,
    ) -> FoundBlock<'l> {
        let (pos, after_split) = (self.pos, self.after_split);
        let (len, before_split, cover) = find_opt_block(
            self.src,
            self.src.len(),
            pos,
            self.blk_sz,
            self.adaptive_split,
            self.nice_len,
            self.skip_thresh,
            self.match_cap,
            self.mf,
            hs,
            &mut self.tmp_m,
            &mut list.m_start,
            &mut list.words,
        );
        self.pos += len;
        self.after_split = before_split;
        FoundBlock { pos, len, after_split, before_split, cover, list }
    }
}

/// The blocks of a chunk for the thread that parses them. It finds them itself, until a helper
/// thread can find the next ones while it parses.
///
/// Whether a thread and the memory of a match list are free is asked at every block, since the
/// workers of other segments give theirs back at any time. A block is all there is to wait for:
/// each side sleeps in its channel, and wakes when the other one sends or is gone, also when it
/// panicked.
struct FoundBlocks<'scope, 'env> {
    scope: &'scope Scope<'scope, 'env>,
    spare: Option<&'env SpareThreads>,
    max_blk: usize,
    /// Here until a helper has it.
    finder: Option<BlockFinder<'env>>,
    /// The worker's own list, while it waits for the next block and there is no helper.
    list: Option<MatchList<'env>>,
    /// Free lists for the helper, and what it found.
    helper: Option<(Sender<MatchList<'env>>, Receiver<FoundBlock<'env>>)>,
    lent_lists: usize,
}

impl<'scope, 'env> FoundBlocks<'scope, 'env> {
    /// Lists lent to one chunk at most. The second and third let the helper get ahead where
    /// blocks are quick to find, for those that are not (Turbo L9: 6 to 10 % faster on mozilla,
    /// exe_pe and media_wav, and no more with six, exp cl-mt-event-helper-pool).
    const MAX_LENT: usize = 3;

    /// The next block, or `None` after the last one. The list of the block before must be back
    /// (`reuse`).
    fn next(&mut self, hs: &mut Option<Box<LitModeHistScratch>>) -> Option<FoundBlock<'env>> {
        let Some((lists, blocks)) = &self.helper else {
            let finder = self.finder.as_mut().filter(|finder| !finder.done())?;
            let list = self.list.take().expect("the list of the last block is back");
            let found = finder.next_block(list, hs);
            self.find_helper();
            return Some(found);
        };
        match blocks.try_recv() {
            Err(TryRecvError::Empty) => {
                // The parser is about to wait: one more list, if no other worker needs it.
                if let Some(spare) = self.spare
                    && self.lent_lists < Self::MAX_LENT
                    && let Some(lent) = spare.try_take_surplus_mem(helper_bytes(self.max_blk))
                {
                    self.lent_lists += 1;
                    let _ = lists.send(lent_list(self.max_blk, lent));
                }
                blocks.recv().ok()
            }
            found => found.ok(),
        }
    }

    /// Takes back the list of a parsed block. A helper that has found the last block has no use
    /// for it: then its memory is free for the other workers.
    fn reuse(&mut self, list: MatchList<'env>) {
        match &self.helper {
            Some((lists, _)) => drop(lists.send(list)),
            None => self.list = Some(list),
        }
    }

    /// Leaves the blocks to come to a helper thread, if one is free and memory for its list is.
    fn find_helper(&mut self) {
        let Some(spare) = self.spare.filter(|_| cfg!(feature = "multi-thread")) else { return };
        if self.finder.as_ref().is_none_or(BlockFinder::done) {
            return;
        }
        let Some(lent) = spare.try_take_mem(helper_bytes(self.max_blk)) else { return };
        let Some(thread) = spare.try_take() else { return };
        let Some(mut finder) = self.finder.take() else { return };
        let (lists, free_lists) = mpsc::channel();
        let (found, blocks) = mpsc::channel();
        self.scope.spawn(move || {
            let _thread = thread;
            let mut hs = None;
            for list in free_lists {
                if found.send(finder.next_block(list, &mut hs)).is_err() || finder.done() {
                    break;
                }
            }
        });
        self.lent_lists = 1;
        let _ = lists.send(lent_list(self.max_blk, lent));
        self.helper = Some((lists, blocks));
    }
}

fn lent_list(max_blk: usize, lent: MemSlot<'_>) -> MatchList<'_> {
    MatchList {
        m_start: Vec::with_capacity(max_blk + 1),
        words: Vec::with_capacity(opt_match_cap(max_blk)),
        _lent: Some(lent),
    }
}

/// Calls `f`, whose code stays apart from the caller's.
#[inline(never)]
fn out_of_line<T>(f: impl FnOnce() -> T) -> T {
    f()
}

// Optimal BT4 + iterative DP chunk compressor (levels 6..9).
// Reuses `OptWorkerState` across chunks and performs per-block replay using cached
// `(m_start, blk_matches)` so BT4 is NEVER executed twice when `allow_replay` triggers.
// `blk_sz` is the level's block size or a smaller one chosen to fit a memory plan.
// The bytes do not depend on `spare`, whose free threads and memory only help to find blocks.
pub(super) fn compress_chunk_opt_with_spare(
    src: &[u8],
    level: i32,
    blk_sz: usize,
    allow_replay: bool,
    spare: Option<&SpareThreads>,
    out: &mut Vec<u8>,
    st: &mut OptWorkerState,
) {
    let n = src.len();
    let params = opt_params(level);
    #[cfg(test)]
    let params = {
        let (passes, depth, nice) = OPT_TWEAK.get();
        OptParams {
            dp_passes: if passes > 0 { passes } else { params.dp_passes },
            depth: if depth > 0 { depth } else { params.depth },
            nice_len: if nice > 0 { nice } else { params.nice_len },
            ..params
        }
    };
    let OptParams { max_win, depth, nice_len, dp_passes, ldm: enable_ldm, dp_slots, .. } = params;
    let states = st.states.unwrap_or(DpStates { slots: dp_slots, last_only: true });
    let nice_cap = nice_len.min(273);
    let skip_pass0_la = dp_passes >= 2 || level == 6;

    st.mf.init_with(n, max_win, depth, enable_ldm, st.full_dense);
    st.pm.reset_default(true);
    st.bb.hist.clear();
    // Every per-block buffer is sized once: no block reallocates, and the capacities add
    // up to `opt_block_bytes`.
    let max_blk = blk_sz.min(n);
    let match_cap = opt_match_cap(max_blk);
    reserve_total(&mut st.blk_matches, match_cap);
    reserve_total(&mut st.m_start, max_blk + 1);
    let lim = BlockLimits::opt(max_blk);
    reserve_total(&mut st.dp_price, max_blk + 1);
    reserve_total(&mut st.dp, max_blk + 1);
    reserve_total(&mut st.seqs, lim.seqs);
    st.bb.reserve(&lim);
    if allow_replay {
        st.replay_search.remaining = 128u64 * (n as u64);
        st.replay_search.changed = false;
        st.replay_search.exhausted = false;
        if st.replay_search.ranges.len() != 4096 {
            st.replay_search.ranges.resize(4096, MatchRange::default());
        }
    }

    let skip_thresh = skip_threshold(level, nice_len);
    let finder = BlockFinder {
        src,
        mf: &mut st.mf,
        blk_sz,
        adaptive_split: true,
        nice_len,
        skip_thresh,
        match_cap,
        tmp_m: [Match::default(); 300],
        pos: 0,
        after_split: false,
    };
    let own = MatchList {
        m_start: core::mem::take(&mut st.m_start),
        words: core::mem::take(&mut st.blk_matches),
        _lent: None,
    };
    // The helper thread, if there is one, ends with the scope.
    let own = std::thread::scope(|scope| {
        let mut blocks = FoundBlocks {
            scope,
            spare,
            max_blk,
            finder: Some(finder),
            list: Some(own),
            helper: None,
            lent_lists: 0,
        };
        let mut rep = [1u32, 4, 8, 16];
        let mut normal_search = OptSearch::new(0, 0);
        if level == 6 {
            normal_search.skip_len = skip_thresh;
        }

        while let Some(found) = blocks.next(&mut st.bb.hist_scratch) {
            if found.after_split {
                st.pm.reset_default(true);
            }
            let (blk_pos, blk_len, list) = (found.pos, found.len, found.list);
            let blk_end = blk_pos + blk_len;
            let fit_last = last_prices_are_read(blk_end, n, found.before_split);
            let saved_rep = rep;
            enc_prof::lap(enc_prof::MF);
            #[cfg(test)]
            enc_prof::count(|c| {
                c.blocks += 1;
                c.positions += blk_len as u64;
                c.searched += u64::from(found.cover.searched);
                c.match_words += list.words.len() as u64;
            });
            // An explicit `UZ_DP_STATES` (or a test's) keeps every block's states.
            let blk_states =
                if st.states.is_some() { states } else { found.cover.last_pass(states, blk_len) };
            #[cfg(test)]
            LAST_PASS_SLOTS.with(|v| v.borrow_mut().push(blk_states.slots));

            // Step 2: price the edges and backtrack the best path.
            st.dp_price.resize(blk_len + 1, 0);
            st.dp.resize(blk_len + 1, OptNode::default());
            let can_replay = allow_replay && !st.replay_search.exhausted;
            if can_replay {
                if let Some(ref mut saved) = st.pm_saved {
                    **saved = (*st.pm).clone();
                } else {
                    st.pm_saved = Some(st.pm.clone());
                }
            }

            // The one-pass preset has no prices to inherit after a split.
            // Fit that block once before taking its final path.
            let dp_passes = if level == 6 && (blk_pos == 0 || found.after_split) {
                2
            } else {
                dp_passes
            };
            normal_search.changed = false;
            // Inlined into this loop, its only caller, the passes would be 1.3 % slower at one
            // thread (Turbo L9, ml_bge).
            let (last_ll, end_rep) = out_of_line(|| {
                run_dp_passes::<false>(
                    src,
                    blk_pos,
                    blk_len,
                    blk_end,
                    fit_last,
                    nice_cap,
                    dp_passes,
                    skip_pass0_la,
                    &saved_rep,
                    &st.bb.hist,
                    &mut st.pm,
                    &mut st.bb.hist_scratch,
                    &list.m_start,
                    &list.words,
                    &mut st.dp_price,
                    &mut st.dp,
                    &mut st.seqs,
                    &mut normal_search,
                    blk_states,
                )
            });

            if can_replay {
                **st.hist_saved.get_or_insert_with(TableHistory::new) = (*st.bb.hist).clone();
            }
            let out_start = out.len();
            let norm_rep = if emit_block_v4(
                src,
                blk_pos,
                blk_len as u32,
                &st.seqs,
                last_ll,
                &saved_rep,
                2,
                true,
                fit_last,
                &mut st.bb,
                out,
            ) {
                end_rep
            } else {
                saved_rep
            };
            enc_prof::lap(enc_prof::EMIT);
            #[cfg(test)]
            enc_prof::count(|c| c.seqs += st.seqs.len() as u64);

            // `pm_saved` is always `Some` when `can_replay` (snapshotted above).
            let replay_pm = if can_replay && normal_search.changed {
                st.pm_saved.as_mut()
            } else {
                None
            };
            if let Some(pm_saved) = replay_pm {
                // Replay ONLY the DP passes on the ALREADY-CACHED `(m_start, blk_matches)`!
                core::mem::swap(&mut st.pm, pm_saved);
                core::mem::swap(&mut st.bb.hist, st.hist_saved.as_mut().expect("hist_saved"));
                st.replay_search.ranges.fill(MatchRange::default());
                let (r_last_ll, r_end_rep) = run_dp_passes::<true>(
                    src,
                    blk_pos,
                    blk_len,
                    blk_end,
                    fit_last,
                    nice_cap,
                    dp_passes,
                    false,
                    &saved_rep,
                    &st.bb.hist,
                    &mut st.pm,
                    &mut st.bb.hist_scratch,
                    &list.m_start,
                    &list.words,
                    &mut st.dp_price,
                    &mut st.dp,
                    &mut st.seqs,
                    &mut st.replay_search,
                    blk_states,
                );
                let mut took_replay = false;
                if !st.replay_search.exhausted {
                    st.replay_blk_out.clear();
                    let r_rep = if emit_block_v4(
                        src,
                        blk_pos,
                        blk_len as u32,
                        &st.seqs,
                        r_last_ll,
                        &saved_rep,
                        2,
                        true,
                        fit_last,
                        &mut st.bb,
                        &mut st.replay_blk_out,
                    ) {
                        r_end_rep
                    } else {
                        saved_rep
                    };
                    if st.replay_blk_out.len() < out.len() - out_start {
                        out.truncate(out_start);
                        out.extend_from_slice(&st.replay_blk_out);
                        rep = r_rep;
                        took_replay = true;
                    }
                }
                if !took_replay {
                    core::mem::swap(&mut st.pm, pm_saved);
                    core::mem::swap(&mut st.bb.hist, st.hist_saved.as_mut().expect("hist_saved"));
                    rep = norm_rep;
                }
            } else {
                rep = norm_rep;
            }
            enc_prof::lap(enc_prof::REPLAY);
            blocks.reuse(list);
        }
        blocks.list
    });
    // Without a helper, the next chunk of this worker takes the same list.
    if let Some(own) = own {
        (st.m_start, st.blk_matches) = (own.m_start, own.words);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cl::bt_opt::probe::{self, Mode};

    #[derive(Clone, Copy, Debug)]
    enum Tables {
        /// Those of a level, for a chunk in one dense window.
        Level(i32),
        /// Small ones (`BTMatchFinder::init_small`), which wrap, clash and sample soon.
        Small { win_bits: u32, h4_bits: u32, tiers: bool },
    }

    #[derive(Clone, Copy, Debug)]
    struct Setup {
        tables: Tables,
        depth: u32,
        nice_len: u32,
        blk_sz: usize,
        adaptive_split: bool,
        match_cap: usize,
    }

    impl Setup {
        /// What `compress_chunk_opt_with_spare` uses.
        fn level(level: i32) -> Self {
            let p = opt_params(level);
            Self {
                tables: Tables::Level(level),
                depth: p.depth,
                nice_len: p.nice_len,
                blk_sz: p.blk_sz,
                adaptive_split: true,
                match_cap: opt_match_cap(p.blk_sz),
            }
        }

        fn small(win_bits: u32, h4_bits: u32, tiers: bool, depth: u32, nice_len: u32) -> Self {
            Self {
                tables: Tables::Small { win_bits, h4_bits, tiers },
                depth,
                nice_len,
                blk_sz: 3000,
                adaptive_split: false,
                match_cap: opt_match_cap(3000),
            }
        }

        fn skip_thresh(&self) -> u32 {
            match self.tables {
                Tables::Level(level) => skip_threshold(level, self.nice_len),
                Tables::Small { .. } => self.nice_len.clamp(64, 128),
            }
        }
    }

    /// What `find_opt_block` makes of one block.
    #[derive(PartialEq)]
    struct Found {
        len: usize,
        split: bool,
        cover: (u32, u32),
        m_start: Vec<u32>,
        words: Vec<u32>,
    }

    impl Found {
        fn matches(&self) -> Vec<Match> {
            let mut words = self.words.iter();
            let mut all = Vec::new();
            while let Some(&word) = words.next() {
                all.push(unpack_match(word, &mut words));
            }
            all
        }
    }

    /// Every block of `src`, and the tables of the finder after the last one.
    fn find_all(src: &[u8], s: Setup) -> (Vec<Found>, Vec<u32>) {
        let n = src.len();
        let mut mf = BTMatchFinder::new();
        match s.tables {
            Tables::Level(level) => {
                let p = opt_params(level);
                mf.init_with(n, p.max_win, s.depth, p.ldm, true);
            }
            Tables::Small { win_bits, h4_bits, tiers } => mf.init_small(n, win_bits, h4_bits, s.depth, tiers),
        }
        mf.zero_tree();
        // Whatever is in the scratch space must not matter.
        let (mut hs, mut tmp_m) = (None, [Match { len: 99, dist: 1 }; 300]);
        let (mut blocks, mut pos) = (Vec::new(), 0);
        while pos < n {
            let (mut m_start, mut words) = (Vec::new(), Vec::new());
            let (len, split, cover) = find_opt_block(
                src,
                n,
                pos,
                s.blk_sz,
                s.adaptive_split,
                s.nice_len,
                s.skip_thresh(),
                s.match_cap,
                &mut mf,
                &mut hs,
                &mut tmp_m,
                &mut m_start,
                &mut words,
            );
            blocks.push(Found { len, split, cover: (cover.searched, cover.long), m_start, words });
            pos += len;
        }
        assert_eq!(pos, n);
        (blocks, mf.tables())
    }

    /// Checks that `src` gives the same blocks and leaves the same tables as with one search after
    /// the other, whether walks overlap by the rule, wherever they can or in every other span.
    /// Returns the blocks.
    fn assert_same(src: &[u8], s: Setup) -> Vec<Found> {
        let (expected, expected_tables) = probe::with(Mode::Sequential, || find_all(src, s));
        for mode in [Mode::ByRule, Mode::Overlapped, Mode::Alternating] {
            let (blocks, tables) = probe::with(mode, || find_all(src, s));
            for (i, (a, b)) in blocks.iter().zip(&expected).enumerate() {
                assert!(a.words == b.words, "match words of block {i}, {mode:?}: {s:?}");
                assert!(a.m_start == b.m_start, "`m_start` of block {i}, {mode:?}: {s:?}");
                assert!(a == b, "length, split or cover of block {i}, {mode:?}: {s:?}");
            }
            assert_eq!(blocks.len(), expected.len(), "{mode:?}: {s:?}");
            assert!(tables == expected_tables, "tables after the last block, {mode:?}: {s:?}");
        }
        expected
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 24) as usize % n
        }

        fn pick(&mut self, from: &[usize]) -> usize {
            from[self.below(from.len())]
        }

        fn letters(&mut self, alphabet: usize, n: usize) -> Vec<u8> {
            (0..n).map(|_| b'a' + self.below(alphabet) as u8).collect()
        }

        /// `n` bytes that alternate up to `fresh` letters and a copy: `lens` bytes, or up to
        /// three more, from `dists` bytes back at least and at most.
        fn copies(
            &mut self,
            n: usize,
            alphabet: usize,
            fresh: usize,
            lens: &[usize],
            dists: (usize, usize),
        ) -> Vec<u8> {
            let mut src = self.letters(alphabet, dists.0);
            while src.len() < n {
                let new = self.below(fresh + 1);
                src.extend(self.letters(alphabet, new));
                let dist = dists.0 + self.below(dists.1.min(src.len()) - dists.0 + 1);
                for _ in 0..self.pick(lens) + self.below(4) {
                    src.push(src[src.len() - dist]);
                }
            }
            src.truncate(n);
            src
        }
    }

    /// Four-byte strings of one bucket in an H4 table of `2^h4_bits`.
    fn one_bucket(h4_bits: u32, strings: u32) -> Vec<[u8; 4]> {
        // The inverse of the multiplier of the hash, by Newton's iteration.
        const HASH: u32 = 2_654_435_761;
        let inverse = (0..5).fold(HASH, |x, _| x.wrapping_mul(2u32.wrapping_sub(HASH.wrapping_mul(x))));
        assert_eq!(inverse.wrapping_mul(HASH), 1);
        let shift = 32 - h4_bits;
        (0..strings).map(|low| ((77 << shift) + low * 97).wrapping_mul(inverse).to_le_bytes()).collect()
    }

    #[test]
    fn walks_that_clash_find_the_same_matches() {
        let mut rng = Rng(1);
        probe::take(Mode::Overlapped);
        // Every fourth position in one tree of the tables the levels use.
        let strings = one_bucket(20, 16);
        for level in [6, 9] {
            let src: Vec<u8> = (0..3000).flat_map(|_| strings[rng.below(strings.len())]).collect();
            assert_same(&src, Setup::level(level));
        }
        let counts = probe::take(Mode::Overlapped);
        assert!(counts.clashes > 3000, "{counts:?}");
        // A few trees for all positions.
        for (h4_bits, alphabet) in [(1, 2), (1, 20), (2, 4), (4, 3), (6, 3)] {
            let src = rng.copies(6000, alphabet, 30, &[3, 9, 30], (1, 3000));
            for (depth, nice_len) in [(32, 64), (256, 273)] {
                assert_same(&src, Setup::small(10, h4_bits, false, depth, nice_len));
            }
        }
        let counts = probe::take(Mode::Overlapped);
        assert!(counts.clashes > 20_000, "{counts:?}");
    }

    #[test]
    fn matches_the_parser_skips_undo_the_walks_past_them() {
        let mut rng = Rng(2);
        for (depth, nice_len) in [(32, 64), (64, 128), (128, 192), (256, 273), (20, 32), (40, 50)] {
            let s = Setup::small(11, 12, false, depth, nice_len);
            let (nice, skip) = (nice_len as usize, s.skip_thresh() as usize);
            probe::take(Mode::Overlapped);
            for fresh in [0, 3, 60] {
                // Lengths next to both thresholds; long runs of one byte or a few.
                let lens = [skip - 3, skip - 1, nice - 3, nice, 3 * skip];
                assert_same(&rng.copies(8000, 20, fresh, &lens, (1, 2000)), s);
                assert_same(&rng.copies(4000, 20, fresh, &lens, (1, 5)), s);
            }
            // Several walks past the match at once. (With `nice_len` below the threshold, only
            // the extension of the match past it tells that it will be skipped.)
            let counts = probe::take(Mode::Overlapped);
            assert!(counts.undone > 100 && counts.most_undone > 5, "{s:?}: {counts:?}");
        }
    }

    #[test]
    fn a_long_match_leaves_a_walk_so_many_nodes() {
        // Copies of a phrase, each with a greater number after it. The walk of one more, with
        // the smallest number, meets them all, the last one first, if its depth lets it.
        let mut rng = Rng(8);
        for len in [31, 32, 63, 64, 127, 128] {
            let phrase = rng.letters(26, len);
            let mut src = Vec::new();
            for number in (1..=100u8).chain([0]) {
                src.extend_from_slice(&phrase);
                src.extend([number, b'.']);
            }
            src.extend(rng.letters(26, 500));
            for depth in [15, 16, 17, 33, 66, 256] {
                assert_same(&src, Setup::small(14, 16, false, depth, 273));
            }
        }
    }

    #[test]
    fn a_full_match_list_undoes_the_walks_past_the_cut() {
        let mut rng = Rng(3);
        // Short matches only, in one window: nothing but a cut undoes a walk.
        let src = rng.copies(6000, 4, 5, &[3, 5, 8, 12], (1, 700));
        for match_cap in [64, 65, 90, 200, 1000] {
            let s = Setup { match_cap, ..Setup::small(13, 16, false, 48, 96) };
            probe::take(Mode::Overlapped);
            let blocks = assert_same(&src, s);
            let counts = probe::take(Mode::Overlapped);
            assert!(blocks.len() > 3 * src.len() / match_cap / 4, "{} blocks: {s:?}", blocks.len());
            assert!(counts.undone > 4 * blocks.len() && counts.edges == 0, "{s:?}: {counts:?}");
        }
        // Next to matches the parser skips, in the tables of the levels, and with a tier.
        let src = rng.copies(8000, 20, 9, &[4, 60, 125, 300], (1, 3000));
        for match_cap in [64, 71, 128, 333] {
            for level in [6, 9] {
                assert_same(&src, Setup { match_cap, ..Setup::level(level) });
            }
            assert_same(&src, Setup { match_cap, ..Setup::small(8, 8, true, 32, 64) });
        }
    }

    #[test]
    fn walks_to_the_edge_of_the_window_are_done_again() {
        // Copies from about one window back: the oldest positions still in it, whose slots the
        // youngest ones in flight take over, and the first ones out of it.
        let mut rng = Rng(4);
        for win_bits in [7, 8, 10] {
            let win = 1 << win_bits;
            let src = rng.copies(9000, 25, 3, &[4, 9, 40], (win - 36, win + 4));
            for (depth, nice_len) in [(32, 64), (200, 273)] {
                probe::take(Mode::Overlapped);
                assert_same(&src, Setup::small(win_bits, 14, false, depth, nice_len));
                let counts = probe::take(Mode::Overlapped);
                assert!(counts.edges > 100, "window {win}: {counts:?}");
            }
        }
    }

    #[test]
    fn sampled_tiers_give_the_same_matches_as_plain_lookups() {
        let mut rng = Rng(5);
        for win_bits in [7, 8] {
            let win = 1usize << win_bits;
            for (alphabet, fresh) in [(2, 8), (26, 8), (26, 200)] {
                // From the dense window to past the reach of the far tier.
                let src = rng.copies(24 * win, alphabet, fresh, &[5, 6, 7, 20, 70, 300], (1, 18 * win));
                for (depth, nice_len) in [(16, 64), (64, 273)] {
                    let blocks = assert_same(&src, Setup::small(win_bits, 10, true, depth, nice_len));
                    let far = |w: usize| {
                        let past = |m: &Match| m.dist as usize >= w * win;
                        blocks.iter().map(|b| b.matches().iter().filter(|m| past(m)).count()).sum::<usize>()
                    };
                    assert!(far(1) > 20 && far(4) > 5, "{} and {} tier matches", far(1), far(4));
                }
            }
            // The first bytes of the chunk again: the far tier finds their distance while it is
            // still longer than what lies before the position.
            for dist in 5 * win..5 * win + 32 {
                let mut src = rng.letters(26, 6 * win);
                src.copy_within(..40, dist);
                let blocks = assert_same(&src, Setup::small(win_bits, 10, true, 16, 64));
                let whole = |m: &Match| m.dist as usize == dist && m.len >= 40;
                assert!(blocks.iter().any(|b| b.matches().iter().any(whole)), "{dist} back");
            }
        }
    }

    #[test]
    fn walks_do_not_overlap_where_each_one_repeats_the_one_before() {
        // Bytes with few matches, in deep trees; the same ones with their blocks in another order,
        // each of which makes a run of matches at one distance; and bytes with few matches again.
        const BLOCK: usize = 32;
        const BLOCKS: usize = 288;
        let mut rng = Rng(6);
        let mut src = rng.letters(150, BLOCK * BLOCKS);
        for i in 0..BLOCKS {
            let from = i * 35 % BLOCKS * BLOCK;
            src.extend_from_within(from..from + BLOCK);
        }
        src.extend(rng.letters(150, 9000));
        let s = Setup { blk_sz: src.len(), ..Setup::small(15, 8, false, 256, 273) };
        probe::take(Mode::ByRule);
        assert_same(&src, s);
        let counts = probe::take(Mode::ByRule);
        // The first span of the repeats overlaps, and the first one after them does not.
        let spans = BLOCK * BLOCKS / 1024;
        assert!((spans - 1..=spans + 1).contains(&counts.pauses), "{counts:?}");
        assert!((spans * 1024..(spans + 3) * 1024).contains(&counts.alone), "{counts:?}");
        // It depends on the bytes alone.
        find_all(&src, s);
        assert_eq!(probe::take(Mode::ByRule), counts);
    }

    #[test]
    fn walks_do_not_overlap_where_most_wait_for_another() {
        // Copies of some 25 letters, in two trees.
        let src = Rng(9).copies(30_000, 20, 1, &[24], (1, 20_000));
        let s = Setup { blk_sz: src.len(), ..Setup::small(15, 1, false, 256, 273) };
        probe::take(Mode::ByRule);
        assert_same(&src, s);
        let counts = probe::take(Mode::ByRule);
        assert!(counts.clashes > 20_000 && counts.pauses > 8, "{counts:?}");
    }

    /// A reset leaves nothing of the prices before it: a block before a split need not fit them
    /// to its last parse (`last_prices_are_read`).
    #[test]
    fn a_reset_price_model_is_a_new_one() {
        let new = PriceModel::new_default(true);
        let mut pm = PriceModel::new_default(true);
        pm.lit.as_flattened_mut().fill(9999);
        pm.ctx_map.fill(99);
        pm.o2_ctx_map.fill(99);
        pm.tok_dp.as_flattened_mut().as_flattened_mut().as_flattened_mut().fill(9999);
        pm.short_rep_dp.as_flattened_mut().fill(9999);
        pm.tok_prev_map.fill(99);
        pm.off_slot.as_flattened_mut().fill(9999);
        pm.align4.fill(9999);
        pm.extra_ll.fill(9999);
        pm.extra_ml.fill(9999);
        pm.extra_ml_lut.fill(9999);
        pm.extra_ll_inc.fill(9999);
        (pm.tok_ctx_mode, pm.lit_mode, pm.use_align4) = (2, 5, false);
        (pm.pos_sub_mask, pm.pos_sub_sh, pm.pos_sub_prev_sh) = (99, 99, 99);
        macro_rules! compare {
            ($($field:ident)*) => {
                // Without `..`: a new field has to be listed here, and changed above.
                let PriceModel { $($field: _),* } = &*pm;
                $(assert!(pm.$field != new.$field, "`{}` is still new", stringify!($field));)*
                pm.reset_default(true);
                $(assert!(pm.$field == new.$field, "`{}` is not reset", stringify!($field));)*
            };
        }
        compare!(lit ctx_map o2_ctx_map tok_dp short_rep_dp tok_ctx_mode tok_prev_map off_slot align4 extra_ll
            extra_ml extra_ml_lut extra_ll_inc lit_mode pos_sub_mask pos_sub_sh pos_sub_prev_sh use_align4);
    }

    /// Nor does what the emission takes from the last price update of a block, which only the
    /// blocks fitted to their last parse have.
    #[test]
    fn prices_nothing_reads_change_no_coded_byte() {
        // Text and records in turn, which the encoder splits, and more text, which it does not.
        // Runs of one byte make level 9 parse their blocks again.
        let mut rng = Rng(11);
        let mut src = Vec::new();
        for text in [70_000, 80_000, 300_000] {
            src.extend(rng.copies(text, 26, 12, &[3, 5, 9, 30], (1, 30_000)));
            src.extend([b'-'; 700]);
            for r in 0..text as u32 / 5 {
                src.extend([(r >> 8) as u8, r as u8, rng.below(256) as u8, rng.below(256) as u8, 0xF0]);
            }
            src.extend([0; 700]);
        }
        src.truncate(600_000);
        let mut alone = Vec::new();
        for (level, replay, helper) in [(7, false, false), (6, false, true), (9, true, false), (9, true, true)] {
            let blk_sz = opt_params(level).blk_sz.min(128 << 10);
            let code = |fit_every_block| {
                FIT_EVERY_BLOCK.set(fit_every_block);
                BLOCKS_BEFORE.set([0; 2]);
                let mut st = WorkerEncState::for_level(level);
                let WorkerEncState::Opt(st) = &mut st else { unreachable!() };
                let spare = SpareThreads::with_mem_slack(2, 512 << 20);
                let _this = spare.enter();
                let (mut out, spare) = (Vec::new(), helper.then_some(&spare));
                compress_chunk_opt_with_spare(&src, level, blk_sz, replay, spare, &mut out, st);
                assert!(spare.is_none_or(|s| s.helpers_started() == 1), "level {level}");
                (out, BLOCKS_BEFORE.get())
            };
            let (want, _) = code(true);
            let (out, [blocks, splits]) = code(false);
            assert!(splits > 1 && blocks > splits + 1, "level {level}: {blocks} blocks, {splits} splits");
            assert!(out == want, "level {level}, replay {replay}, helper {helper}");
            if replay && helper {
                assert!(out == alone, "level {level}: the bytes depend on the helper");
            }
            alone = out;
        }
    }

    /// Builds without `debug-trace` leave out the DP kernels that no level reaches: eight states, and
    /// several states in a pass 0 without look-ahead.
    #[test]
    fn levels_only_ask_for_the_dp_kernels_of_a_normal_build() {
        for level in 6..=9 {
            let OptParams { dp_passes, dp_slots, .. } = opt_params(level);
            assert!(matches!(dp_slots, 1 | 4), "level {level}: {dp_slots} states");
            assert!(dp_slots == 1 || dp_passes >= 2, "level {level}: {dp_passes} passes");
        }
    }

    /// Text of some ten blocks of 64 KiB, and its chunk at `level` with the threads of `spare`.
    #[cfg(feature = "multi-thread")]
    fn ten_blocks(level: i32, src: &[u8], spare: Option<&SpareThreads>) -> Vec<u8> {
        let mut st = WorkerEncState::for_level(level);
        let WorkerEncState::Opt(st) = &mut st else { unreachable!() };
        let mut out = Vec::new();
        compress_chunk_opt_with_spare(src, level, 64 << 10, false, spare, &mut out, st);
        out
    }

    /// Regression (exp cl-mt-event-helper-pool): a chunk looked for a helper before its first block
    /// only. One that found no thread, or no memory, coded alone to its end, even when the worker
    /// that held them was done after a few blocks.
    #[cfg(feature = "multi-thread")]
    #[test]
    fn a_chunk_takes_a_helper_that_becomes_free_on_its_way() {
        use std::{cell::Cell, rc::Rc};
        const SLACK: usize = 64 << 20;
        let src = Rng(12).copies(600_000, 26, 12, &[3, 5, 9, 30], (1, 30_000));
        for level in [6, 9] {
            let alone = ten_blocks(level, &src, None);
            let helped = ["thread", "memory"].map(|lacking| {
                let spare: &SpareThreads = Box::leak(Box::new(SpareThreads::with_mem_slack(2, SLACK)));
                let _this = spare.enter();
                let mut thread = (lacking == "thread").then(|| spare.enter());
                let mut memory = (lacking == "memory").then(|| spare.try_take_mem(SLACK).unwrap());
                // Blocks parsed while a helper holds memory.
                let helped = Rc::new(Cell::new(0));
                let (mut block, count) = (0, helped.clone());
                ON_BLOCK.set(Some(Box::new(move || {
                    block += 1;
                    if block == 3 {
                        drop((thread.take(), memory.take()));
                    } else if memory.is_none() && spare.try_take_mem(SLACK).is_none() {
                        assert!(block > 3, "level {level}: a helper without a {lacking}");
                        count.set(count.get() + 1);
                    }
                })));
                let out = ten_blocks(level, &src, Some(spare));
                ON_BLOCK.set(None);
                assert!(out == alone, "level {level}: the bytes depend on the helper");
                assert!(spare.try_take_mem(SLACK).is_some(), "level {level}: memory still lent");
                assert!(spare.try_take().is_some(), "level {level}: thread still lent");
                helped.get() >= 4
            });
            assert_eq!(helped, [true, true], "level {level}: helped once a thread, once memory was free");
        }
    }

    /// Four workers with chunks of different lengths, two threads and three lists for their helpers.
    #[cfg(feature = "multi-thread")]
    #[test]
    fn chunks_that_share_a_few_helpers_code_the_same_bytes() {
        let lists = 3 * helper_bytes(64 << 10);
        let spare = &SpareThreads::with_mem_slack(6, lists);
        std::thread::scope(|scope| {
            for i in 0..4 {
                scope.spawn(move || {
                    let src = Rng(20 + i).copies(200_000 + 70_000 * i as usize, 26, 12, &[3, 5, 9, 30], (1, 30_000));
                    for level in [6 + i as i32, 9, 6] {
                        let shared = {
                            let _worker = spare.enter();
                            ten_blocks(level, &src, Some(spare))
                        };
                        assert!(shared == ten_blocks(level, &src, None), "worker {i}, level {level}");
                    }
                });
            }
        });
        assert!(spare.helpers_started() > 0);
        assert!(spare.try_take_mem(lists).is_some(), "memory still lent");
        let threads: Vec<_> = (0..7).filter_map(|_| spare.try_take()).collect();
        assert_eq!(threads.len(), 6, "threads still lent");
    }

    /// Regression (exp cl-mt-event-helper-pool): when the thread that parses or its helper panicked,
    /// the other one waited for it, and the chunk never ended.
    #[cfg(feature = "multi-thread")]
    #[test]
    fn a_panic_on_either_side_ends_the_chunk() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        for parser in [true, false] {
            let (done, wait) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let src = Rng(13).copies(600_000, 26, 12, &[3, 5, 9, 30], (1, 30_000));
                let spare = SpareThreads::with_mem_slack(2, 64 << 20);
                let _this = spare.enter();
                if parser {
                    let mut block = 0;
                    ON_BLOCK.set(Some(Box::new(move || {
                        block += 1;
                        assert!(block < 4, "a test wants the parser to panic");
                    })));
                } else {
                    FINDER_PANICS_PAST.store(src.as_ptr() as usize + 200_000, std::sync::atomic::Ordering::Relaxed);
                }
                let chunk = catch_unwind(AssertUnwindSafe(|| ten_blocks(5, &src, Some(&spare))));
                FINDER_PANICS_PAST.store(0, std::sync::atomic::Ordering::Relaxed);
                let all_back = spare.try_take_mem(64 << 20).is_some() && spare.try_take().is_some();
                done.send((spare.helpers_started() > 0, chunk.is_err(), all_back)).unwrap();
            });
            let side = if parser { "parser" } else { "helper" };
            let ended = wait.recv_timeout(std::time::Duration::from_secs(30));
            assert_eq!(ended, Ok((true, true, true)), "(helped, panicked, all given back) after the {side} panicked");
        }
    }

    #[test]
    fn overlapped_walks_change_nothing_for_random_inputs_and_limits() {
        let mut rng = Rng(7);
        for _ in 0..120 {
            let win_bits = 7 + rng.below(5) as u32;
            let win = 1 << win_bits;
            let nearest = rng.pick(&[1, 1, 2, 30, win - 40]);
            let n = rng.pick(&[1, 3, 50, 400, 3000, 6000]);
            let (alphabet, fresh) = (rng.pick(&[1, 2, 4, 26]), rng.pick(&[0, 1, 10, 100]));
            let lens: Vec<usize> = (0..3).map(|_| rng.pick(&[1, 4, 6, 15, 31, 47, 63, 64, 100, 127, 200, 280])).collect();
            let farthest = nearest + rng.pick(&[0, 3, 90, 5000]);
            let src = rng.copies(n, alphabet, fresh, &lens, (nearest, farthest));
            let depth = rng.pick(&[1, 2, 5, 16, 17, 33, 70, 256]) as u32;
            let nice_len = rng.pick(&[5, 31, 32, 33, 50, 64, 65, 100, 128, 200, 273]) as u32;
            let tiers = rng.below(3) == 0;
            let s = Setup {
                blk_sz: rng.pick(&[1, 40, 100, 1000, 10_000]),
                adaptive_split: rng.below(2) == 0,
                match_cap: rng.pick(&[64, 77, 400, 40_000]),
                ..Setup::small(win_bits, 1 + rng.below(16) as u32, tiers, depth, nice_len)
            };
            assert_same(&src, s);
        }
    }

    #[test]
    fn overlapped_walks_change_nothing_for_corpus_files() {
        use std::io::{Read, Seek, SeekFrom};
        let corpus = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../corpus");
        for (name, at) in [("nci", 12 << 20), ("xml", 1 << 20), ("dickens", 1 << 20)] {
            let Ok(mut file) = std::fs::File::open(corpus.join(name)) else {
                eprintln!("no {name} in {}: not checked", corpus.display());
                continue;
            };
            let mut src = vec![0; 100_000];
            file.seek(SeekFrom::Start(at)).unwrap();
            file.read_exact(&mut src).unwrap();
            for level in [6, 9] {
                assert_same(&src, Setup::level(level));
            }
            assert_same(&src[..40_000], Setup { match_cap: 200, ..Setup::level(9) });
            assert_same(&src[..40_000], Setup::small(11, 12, true, 64, 128));
        }
    }
}
