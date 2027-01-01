//! One tokenising pass for `pred_wrt` encoding.
//!
//! `encode_ref` reads every word of its input twice: once to count it in a 16 MiB table
//! (`select_words`), once to look it up in the dictionary (`encode_body`), and a stream coded
//! against a shared dictionary reads it a third time. Here one pass finds the words from
//! 64-byte class masks, files each distinct word once, and writes a tape of one `u32` per word:
//! its distinct-word id and its case form. The selection runs on the distinct words, and coding
//! replays the tape with one dictionary probe per distinct word instead of one per occurrence.
//! A stream coded against a shared dictionary replays the same tape.
//!
//! The bytes are those of `encode_ref`:
//! - `select_words` files a word at its first countable occurrence (2 to 24 letters, not mixed
//!   case) in a 2^19-slot open-addressing table, at the FNV-1a hash of its lowercase spelling,
//!   with at most 32 probes and at most 350,000 words, and never removes one. Whether a word is
//!   counted, and in which slot, therefore depends only on the distinct words in order of first
//!   occurrence. [`select`] replays that on an occupancy bitmap and hands `finish_select` the
//!   same candidates in the same slot order, so its unstable sort sees the same input.
//! - [`replay`] takes, word by word and byte by byte, the decisions of `encode_body`.
//!
//! Inputs over [`MAX_TAPE_INPUT`] bytes, and inputs with more than [`MAX_DISTINCT`] distinct
//! words, go to `encode_ref` (the tape would outgrow the 16 MiB table it replaces).

use super::*;

/// Tape entry of a word that is never coded from a dictionary: one letter, more than 24
/// letters, or mixed case.
const NONE: u32 = u32::MAX;
/// Bytes classified per step.
const BLOCK: usize = 64;
/// Bytes scanned per chunk (a multiple of [`BLOCK`]). The boundary buffer holds one chunk.
const CHUNK: usize = 16 << 10;
/// Longest input coded from a tape. The tape takes 4 bytes per word: 0.7 to 0.9 bytes per
/// input byte on text and 2 at most, so 64 MiB at this size (Balanced cuts 24 MiB segments,
/// Turbo 4 MiB ones). Longer inputs keep the fixed tables of `encode_ref`.
const MAX_TAPE_INPUT: usize = 32 << 20;
/// Longest input scanned at all (word boundaries are stored as `u32`).
const MAX_SCAN_INPUT: usize = u32::MAX as usize - 2 * CHUNK;
/// Most distinct words filed. Beyond, `encode_ref` takes over: past 350,000 words the old
/// table stops counting, while the distinct-word tables would keep growing. At this size they
/// hold about 28 MiB, the old table and arena about 32 MiB.
const MAX_DISTINCT: usize = 1 << 19;
/// `select_words` table: 2^19 slots, at most 32 probes and 350,000 words.
const HT_BITS: usize = 19;
const HT_SIZE: usize = 1 << HT_BITS;
const HT_MASK: usize = HT_SIZE - 1;
const HT_PROBES: usize = 32;
const HT_MAX_WORDS: usize = 350_000;
/// Fewest occurrences any word needs to enter the dictionary (`word_entry`).
const MIN_FREQ: u32 = 5;

const H80: u64 = 0x8080_8080_8080_8080;
const L20: u64 = 0x2020_2020_2020_2020;

/// The words of one input in tape form, kept by `encode_keeping_tape` so that coding the same
/// input against a shared dictionary needs no second tokenising pass.
pub(crate) struct WordTape {
    /// Word bytes include bytes >= 0x80 (the `use_multi` switch).
    multi: bool,
    /// Length of the tokenised input.
    input_len: usize,
    /// One entry per word, `id << 2 | form`, or [`NONE`].
    tape: Vec<u32>,
    /// Lowercase spelling of each distinct word (zero past its length) and its length.
    keys: Vec<[u64; 3]>,
    lens: Vec<u8>,
    /// Occurrences of each control byte (< 32) in the input.
    ctl: Box<[u32; 32]>,
}

impl WordTape {
    fn new(multi: bool, input_len: usize, tok: Tokens) -> Self {
        Self {
            multi,
            input_len,
            tape: tok.tape,
            keys: tok.words.keys,
            lens: tok.words.lens,
            ctl: Box::new(tok.ctl),
        }
    }

    /// Heap bytes held.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.tape.capacity() * 4 + self.keys.capacity() * 24 + self.lens.capacity() + size_of_val(&*self.ctl)
    }

    /// The tape trimmed to what it holds, when that takes at most `max_bytes`: the reserve of
    /// [`tokenize`] counts a word per 5 bytes and the tables grow by doubling, while a
    /// lookahead keeps several tapes at once.
    fn trimmed(mut self, max_bytes: usize) -> Option<Self> {
        if self.tape.len() * 4 + self.keys.len() * 24 + self.lens.len() > max_bytes {
            return None;
        }
        self.tape.shrink_to_fit();
        self.keys.shrink_to_fit();
        self.lens.shrink_to_fit();
        (self.heap_bytes() <= max_bytes).then_some(self)
    }
}

// ---------------------------------------------------------------------------------------------
// Word boundaries
// ---------------------------------------------------------------------------------------------

/// Word-byte and control-byte (< 32) masks of the 64 bytes `q`: bit `k` stands for `q[k]`.
/// 64-byte AVX2 bitmask scanning inspired by `simdjson` (Geoff Langdale & Daniel Lemire, 2019).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn class_masks<const MULTI: bool>(q: &[u8; BLOCK]) -> (u64, u64) {
    use core::arch::x86_64::{
        __m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8, _mm256_movemask_epi8,
        _mm256_or_si256, _mm256_set1_epi8, _mm256_sub_epi8,
    };
    let half = |off: usize| -> (u64, u64) {
        // SAFETY: `off` is 0 or 32, so the 32 bytes read lie inside `q`; `_mm256_loadu_si256`
        // has no alignment requirement, and AVX2 is enabled for the crate (cfg above).
        unsafe {
            let c = _mm256_loadu_si256(q.as_ptr().add(off).cast::<__m256i>());
            // ASCII letter: (c | 0x20) - 'a' <= 25 as an unsigned byte.
            let y = _mm256_sub_epi8(_mm256_or_si256(c, _mm256_set1_epi8(0x20)), _mm256_set1_epi8(b'a' as i8));
            let alpha = _mm256_cmpeq_epi8(_mm256_min_epu8(y, _mm256_set1_epi8(25)), y);
            // Multilingual words also take every byte >= 0x80 (its sign bit).
            let word = if MULTI { _mm256_or_si256(alpha, c) } else { alpha };
            let ctl = _mm256_cmpeq_epi8(_mm256_min_epu8(c, _mm256_set1_epi8(31)), c);
            (_mm256_movemask_epi8(word) as u32 as u64, _mm256_movemask_epi8(ctl) as u32 as u64)
        }
    };
    let (w0, c0) = half(0);
    let (w1, c1) = half(32);
    (w0 | w1 << 32, c0 | c1 << 32)
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn class_masks<const MULTI: bool>(q: &[u8; BLOCK]) -> (u64, u64) {
    class_masks_scalar::<MULTI>(q)
}

/// Portable form of [`class_masks`].
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2", not(test)), allow(dead_code))]
fn class_masks_scalar<const MULTI: bool>(q: &[u8; BLOCK]) -> (u64, u64) {
    let tbl: &[bool; 256] = if MULTI { &WORD_MULTI_TBL } else { &WORD_ASCII_TBL };
    let mut word = 0u64;
    let mut ctl = 0u64;
    for (k, &b) in q.iter().enumerate() {
        word |= u64::from(tbl[b as usize]) << k;
        ctl |= u64::from(b < 32) << k;
    }
    (word, ctl)
}

/// Word boundaries of an input, one chunk at a time. After [`Scanner::next`] returns `Some(w)`,
/// word `k < w` spans `word(k)`; a word still open at the end of a chunk comes with the next.
struct Scanner {
    /// Boundaries of the current chunk: start, end, start, end, ...
    pos: Vec<u32>,
    /// Boundaries in `pos`.
    cnt: usize,
    /// Next byte to classify.
    off: usize,
    /// 1 when the byte before `off` is a word byte.
    prev: u64,
}

impl Scanner {
    fn new() -> Self {
        Self {
            // One boundary per byte of a chunk at most, plus a carried start, the end of a
            // word at the end of the input and 7 entries of write slack.
            pos: vec![0; CHUNK + 2 * BLOCK],
            cnt: 0,
            off: 0,
            prev: 0,
        }
    }

    /// True once the whole input has been classified.
    #[inline(always)]
    fn done(&self, n: usize) -> bool {
        self.off >= n
    }

    /// Bytes of `p` classified so far (all of them once [`Self::done`]).
    #[inline(always)]
    fn scanned(&self, n: usize) -> usize {
        self.off.min(n)
    }

    /// Byte range of word `k` of the current chunk.
    #[inline(always)]
    fn word(&self, k: usize) -> (usize, usize) {
        (self.pos[2 * k] as usize, self.pos[2 * k + 1] as usize)
    }

    /// Classifies the next chunk of `p` (adding its control bytes to `ctl` when `CTL`) and
    /// returns how many complete words it holds, or `None` when `p` is done.
    #[inline(always)]
    fn next<const MULTI: bool, const CTL: bool>(&mut self, p: &[u8], ctl: &mut [u32; 32]) -> Option<usize> {
        let n = p.len();
        if self.off >= n {
            return None;
        }
        debug_assert!(n <= MAX_SCAN_INPUT);
        let mut cnt = 0usize;
        if self.cnt & 1 != 0 {
            // The last word of the previous chunk is still open.
            self.pos[0] = self.pos[self.cnt - 1];
            cnt = 1;
        }
        let to = (self.off + CHUNK).min(n);
        let out = self.pos.as_mut_ptr();
        while self.off < to {
            let off = self.off;
            let (word, ctl_bits) = match p.get(off..off + BLOCK) {
                Some(q) => class_masks::<MULTI>(q.try_into().unwrap()),
                None => {
                    // Last block: zeros past the end are not word bytes, so a word running to
                    // the end gets its end boundary at `n`; they are no control bytes either.
                    let mut q = [0u8; BLOCK];
                    q[..n - off].copy_from_slice(&p[off..]);
                    let (w, c) = class_masks::<MULTI>(&q);
                    (w, c & ((1u64 << (n - off)) - 1))
                }
            };
            if CTL {
                let mut c = ctl_bits;
                while c != 0 {
                    ctl[p[off + c.trailing_zeros() as usize] as usize] += 1;
                    c &= c - 1;
                }
            }
            // Boundaries: bytes whose class differs from the byte before.
            let mut e = word ^ (word << 1 | self.prev);
            self.prev = word >> 63;
            let k = e.count_ones() as usize;
            let base = off as u32;
            let mut j = 0usize;
            while j < k {
                for t in 0..8 {
                    // SAFETY: `cnt + k <= CHUNK + 1` (at most one boundary per byte of the
                    // chunk, plus the carried start) and `j + t < k + 8`, so the index stays
                    // below `CHUNK + 9 <= pos.len()`. Entries past `cnt + k` are scratch.
                    unsafe { *out.add(cnt + j + t) = base.wrapping_add(e.trailing_zeros()) };
                    e &= e.wrapping_sub(1);
                }
                j += 8;
            }
            cnt += k;
            self.off += BLOCK;
        }
        if self.off >= n && cnt & 1 != 0 {
            // The input ends inside a word whose end fell on a block edge.
            self.pos[cnt] = n as u32;
            cnt += 1;
        }
        self.cnt = cnt;
        Some(cnt / 2)
    }
}

// ---------------------------------------------------------------------------------------------
// Distinct words
// ---------------------------------------------------------------------------------------------

/// `MASKS[len][k]` keeps the bytes of word `k` (of 8 bytes) that lie within `len`.
const MASKS: [[u64; 3]; 25] = {
    let mut m = [[0u64; 3]; 25];
    let mut len = 0;
    while len < 25 {
        let mut k = 0;
        while k < 3 {
            let r = if len > k * 8 { len - k * 8 } else { 0 };
            m[len][k] = if r >= 8 { u64::MAX } else { (1u64 << (8 * r)) - 1 };
            k += 1;
        }
        len += 1;
    }
    m
};

/// The key of word `p[s..s + len]` (`2 <= len <= 24`): its spelling as `select_words` files it
/// (lowercase when pure ASCII, raw otherwise), as three little-endian words zero past `len`,
/// and its case form as `classify_and_fnv1a` gives it: 0 lowercase, 1 capitalised, 2 all caps,
/// 3 for mixed case (-1 there). Words are letters only, or hold a byte >= 0x80 (form 0).
#[inline(always)]
fn key_of(p: &[u8], s: usize, len: usize) -> ([u64; 3], u32) {
    debug_assert!((2..=24).contains(&len) && s + len <= p.len());
    let mut pad = [0u8; 24];
    let q: &[u8] = match p.get(s..s + 24) {
        Some(q) => q,
        None => {
            pad[..len].copy_from_slice(&p[s..s + len]);
            &pad
        }
    };
    let m = &MASKS[len];
    let rd = |k: usize| u64::from_le_bytes(q[8 * k..8 * k + 8].try_into().unwrap()) & m[k];
    let r = [rd(0), rd(1), rd(2)];
    if (r[0] | r[1] | r[2]) & H80 != 0 {
        return (r, 0);
    }
    // Letters only: bit 5 is clear exactly on the capitals.
    let lo = [L20 & m[0], L20 & m[1], L20 & m[2]];
    let up = [!r[0] & lo[0], !r[1] & lo[1], !r[2] & lo[2]];
    let all_lower = (up[0] | up[1] | up[2]) == 0;
    let capital = ((up[0] ^ 0x20) | up[1] | up[2]) == 0;
    let all_caps = ((up[0] ^ lo[0]) | (up[1] ^ lo[1]) | (up[2] ^ lo[2])) == 0;
    // For len >= 2 at most one holds.
    let form = 3 - 3 * u32::from(all_lower) - 2 * u32::from(capital) - u32::from(all_caps);
    ([r[0] | lo[0], r[1] | lo[1], r[2] | lo[2]], form)
}

/// The spelling bytes of a key.
#[inline(always)]
fn key_bytes(k: &[u64; 3]) -> [u8; 24] {
    let mut b = [0u8; 24];
    b[..8].copy_from_slice(&k[0].to_le_bytes());
    b[8..16].copy_from_slice(&k[1].to_le_bytes());
    b[16..].copy_from_slice(&k[2].to_le_bytes());
    b
}

/// Distinct words of one input, with ids in order of first occurrence and their counts per case
/// form. Keys are zero past the word and words hold no zero byte, so the key alone identifies
/// a word.
struct Distinct {
    keys: Vec<[u64; 3]>,
    lens: Vec<u8>,
    counts: Vec<[u32; 3]>,
    /// Open-addressing index: 0 for an empty slot, else `(id + 1) << 32 | tag`, where the tag
    /// is the high half of the key's hash and its top bits pick the home slot.
    index: Vec<u64>,
    /// `32 - log2(index.len())`.
    shift: u32,
}

impl Distinct {
    const INITIAL_BITS: u32 = 12;

    fn new() -> Self {
        Self {
            keys: Vec::with_capacity(1 << 12),
            lens: Vec::with_capacity(1 << 12),
            counts: Vec::with_capacity(1 << 12),
            index: vec![0; 1 << Self::INITIAL_BITS],
            shift: 32 - Self::INITIAL_BITS,
        }
    }

    #[inline(always)]
    fn tag(k: &[u64; 3]) -> u32 {
        let h = k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ k[1].wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ k[2].wrapping_mul(0x1656_67B1_9E37_79F9);
        (h >> 32) as u32
    }

    #[inline(always)]
    fn home(&self, tag: u32) -> usize {
        (tag >> self.shift) as usize
    }

    /// Id of `key` (a word of `len` bytes), filed now if new; `None` when that would exceed
    /// [`MAX_DISTINCT`].
    #[inline(always)]
    fn id(&mut self, key: &[u64; 3], tag: u32, len: usize) -> Option<u32> {
        let mask = self.index.len() - 1;
        let mut i = self.home(tag);
        loop {
            let e = self.index[i];
            if e == 0 {
                return self.insert(i, key, tag, len);
            }
            if e as u32 == tag {
                let id = (e >> 32) as usize - 1;
                if self.keys[id] == *key {
                    return Some(id as u32);
                }
            }
            i = (i + 1) & mask;
        }
    }

    fn insert(&mut self, slot: usize, key: &[u64; 3], tag: u32, len: usize) -> Option<u32> {
        let id = self.keys.len();
        if id >= MAX_DISTINCT {
            return None;
        }
        self.keys.push(*key);
        self.lens.push(len as u8);
        self.counts.push([0; 3]);
        self.index[slot] = ((id as u64 + 1) << 32) | u64::from(tag);
        if self.keys.len() * 2 > self.index.len() {
            self.grow();
        }
        Some(id as u32)
    }

    #[cold]
    fn grow(&mut self) {
        let bits = 32 - self.shift + 1;
        let mut index = vec![0u64; 1 << bits];
        let shift = 32 - bits;
        let mask = index.len() - 1;
        for &e in &self.index {
            if e != 0 {
                let mut i = ((e as u32) >> shift) as usize;
                while index[i] != 0 {
                    i = (i + 1) & mask;
                }
                index[i] = e;
            }
        }
        self.index = index;
        self.shift = shift;
    }

    /// Hint the slot of `tag` into the cache.
    #[inline(always)]
    fn prefetch(&self, tag: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            let slot = self.index[self.home(tag)..].as_ptr();
            // SAFETY: a prefetch is a hint: it never faults and changes no state; the pointer
            // is in bounds anyway.
            unsafe { core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(slot.cast()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = tag;
    }
}

/// The words of an input: tape (when asked for), distinct words, and control-byte counts.
struct Tokens {
    tape: Vec<u32>,
    words: Distinct,
    ctl: [u32; 32],
}

/// A word between key computation and filing.
#[derive(Clone, Copy, Default)]
struct Pending {
    key: [u64; 3],
    tag: u32,
    /// Case form, or 3 for a word that is never coded from a dictionary.
    form: u32,
    len: u32,
}

/// Tokenises `p` in one pass: distinct words, counts per case form, control-byte counts and,
/// when `TAPE`, one tape entry per word. `None` when `p` holds more than [`MAX_DISTINCT`]
/// countable distinct words.
fn tokenize<const MULTI: bool, const TAPE: bool>(p: &[u8]) -> Option<Tokens> {
    let n = p.len();
    let mut tape: Vec<u32> = if TAPE { Vec::with_capacity(n / 5 + 1024) } else { Vec::new() };
    let mut d = Distinct::new();
    let mut ctl = [0u32; 32];
    let mut sc = Scanner::new();
    // Words are keyed and prefetched 32 at a time, then filed in order.
    const BATCH: usize = 32;
    let mut pend = [Pending::default(); BATCH];
    while let Some(words) = sc.next::<MULTI, true>(p, &mut ctl) {
        if TAPE {
            tape.reserve(words);
        }
        let mut w = 0usize;
        while w < words {
            let m = (words - w).min(BATCH);
            for (j, pe) in pend[..m].iter_mut().enumerate() {
                let (s, e) = sc.word(w + j);
                let len = e - s;
                if (2..=24).contains(&len) {
                    let (key, form) = key_of(p, s, len);
                    let tag = Distinct::tag(&key);
                    d.prefetch(tag);
                    *pe = Pending {
                        key,
                        tag,
                        form,
                        len: len as u32,
                    };
                } else {
                    pe.form = 3;
                }
            }
            for pe in &pend[..m] {
                let t = if pe.form == 3 {
                    NONE
                } else {
                    let id = d.id(&pe.key, pe.tag, pe.len as usize)?;
                    d.counts[id as usize][pe.form as usize] += 1;
                    id << 2 | pe.form
                };
                if TAPE {
                    tape.push(t);
                }
            }
            w += m;
        }
    }
    // The index is only needed to file words.
    d.index = Vec::new();
    Some(Tokens { tape, words: d, ctl })
}

fn tokenize_any<const TAPE: bool>(p: &[u8], multi: bool) -> Option<Tokens> {
    if p.len() > MAX_SCAN_INPUT {
        return None;
    }
    if multi {
        tokenize::<true, TAPE>(p)
    } else {
        tokenize::<false, TAPE>(p)
    }
}

// ---------------------------------------------------------------------------------------------
// Selection
// ---------------------------------------------------------------------------------------------

/// `select_words` from the counts of [`tokenize`]: the same list. Also returns the distinct
/// word id of each member, in ID order.
fn select(p: &[u8], d: &Distinct, cfg: &Config) -> Option<(WordList, Vec<u32>)> {
    // Replay the filing of `select_words`: each distinct word at its first occurrence, in a
    // table where a slot once taken stays taken.
    let mut taken = vec![0u64; HT_SIZE / 64];
    let mut filed = 0usize;
    let mut cand: Vec<(u32, u32)> = Vec::new();
    for (id, key) in d.keys.iter().enumerate() {
        let len = d.lens[id] as usize;
        let mut pos = fnv1a(&key_bytes(key)[..len]) as usize & HT_MASK;
        for _ in 0..HT_PROBES {
            if taken[pos >> 6] >> (pos & 63) & 1 == 0 {
                if filed < HT_MAX_WORDS {
                    taken[pos >> 6] |= 1 << (pos & 63);
                    filed += 1;
                    let c = &d.counts[id];
                    if c[0] + c[1] + c[2] >= MIN_FREQ {
                        cand.push((pos as u32, id as u32));
                    }
                }
                break;
            }
            pos = (pos + 1) & HT_MASK;
        }
    }
    // `select_words` gathers its candidates in slot order.
    cand.sort_unstable();
    let mut arena = Vec::with_capacity(cand.len() * 8);
    let mut offs: Vec<u32> = Vec::with_capacity(cand.len());
    let mut ids: Vec<u32> = Vec::with_capacity(cand.len());
    let mut words = Vec::with_capacity(cand.len());
    for &(_, id) in &cand {
        let key = &d.keys[id as usize];
        let len = d.lens[id as usize];
        let is_ascii = u8::from((key[0] | key[1] | key[2]) & H80 == 0);
        let off = arena.len() as u32;
        if let Some(we) = word_entry(&d.counts[id as usize], len, is_ascii, off, cfg) {
            arena.extend_from_slice(&key_bytes(key)[..len as usize]);
            offs.push(off);
            ids.push(id);
            words.push(we);
        }
    }
    let (list, member_offs) = finish_select(p, cfg, words, &arena)?;
    // `offs` is increasing, so each member's offset finds its id.
    let member_ids = member_offs
        .iter()
        .map(|off| ids[offs.binary_search(off).expect("member comes from the candidates")])
        .collect();
    Some((list, member_ids))
}

/// [`SharedPwDict::build`]'s choice for `stats`: what `analyze` and `select_words` return.
pub(super) fn choose_dictionary(stats: &[u8], cfg: &Config) -> Option<(Params, WordList)> {
    let (use_multi, use_impsp) = sample_modes(stats, cfg)?;
    match tokenize_any::<false>(stats, use_multi) {
        Some(tok) => {
            let params = params_from(use_multi, use_impsp, &tok.ctl);
            let (list, _) = select(stats, &tok.words, cfg)?;
            Some((params, list))
        }
        None => {
            let params = analyze(stats, cfg)?;
            Some((params, select_words(stats, cfg, &params)?))
        }
    }
}

/// The tapes at hand do not determine the dictionary: it has to be chosen from the text.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct NeedsText;

/// [`choose_dictionary`] for the concatenation of `parts`, from the word tape of each part.
///
/// Each part chose its word alphabet (`use_multi`) from its own sample. A tape under another
/// one than the joined text's is replaced: that part alone is tokenised again, and coding it
/// against the dictionary, which needs the same tape, does not have to.
pub(super) fn choose_dictionary_from_tapes(
    parts: &mut [(&[u8], Option<WordTape>)],
    cfg: &Config,
) -> Result<Option<(Params, WordList)>, NeedsText> {
    let n: usize = parts.iter().map(|(p, _)| p.len()).sum();
    // Sort mode 3 also clusters the words by their neighbours in the text.
    if cfg.sort_mode == 3 || n > MAX_SCAN_INPUT || parts.iter().any(|(_, t)| t.is_none()) {
        return Err(NeedsText);
    }
    let Some(range) = sample_range(n) else {
        return Ok(None);
    };
    let mut sample = Vec::with_capacity(range.len());
    let mut at = 0usize;
    for (p, _) in parts.iter() {
        let from = range.start.clamp(at, at + p.len()) - at;
        let to = range.end.clamp(at, at + p.len()) - at;
        sample.extend_from_slice(&p[from..to]);
        at += p.len();
    }
    let Some((use_multi, use_impsp)) = sample_modes_of(&sample, cfg) else {
        return Ok(None);
    };
    for (p, tape) in parts.iter_mut() {
        if tape.as_ref().is_some_and(|t| t.multi != use_multi) {
            // The old tape goes first: the two are never held together.
            *tape = None;
            let tok = tokenize_any::<true>(p, use_multi).ok_or(NeedsText)?;
            *tape = WordTape::new(use_multi, p.len(), tok).trimmed(usize::MAX);
        }
    }
    let taped: Vec<(&[u8], &WordTape)> = parts.iter().filter_map(|(p, t)| Some((*p, t.as_ref()?))).collect();
    let (words, ctl) = merge_tapes(&taped, use_multi).ok_or(NeedsText)?;
    let params = params_from(use_multi, use_impsp, &ctl);
    // The text only matters to sort mode 3.
    Ok(select(&[], &words, cfg).map(|(list, _)| (params, list)))
}

/// What [`tokenize`] finds in the concatenation of `parts`, from their tapes: the same distinct
/// words under the same ids (the order of first occurrence decides the slots in [`select`]),
/// with the same counts, and the control-byte counts.
///
/// A word cut between two parts is in their tapes as two pieces, the last word of one and the
/// first word of the next. Neither piece is counted here; the whole word is, in their place.
///
/// `None` when a tape does not belong to its part or was cut under the other word alphabet,
/// when a word runs through a whole part, or past [`MAX_DISTINCT`] words.
fn merge_tapes(parts: &[(&[u8], &WordTape)], multi: bool) -> Option<(Distinct, [u32; 32])> {
    let tbl: &[bool; 256] = if multi { &WORD_MULTI_TBL } else { &WORD_ASCII_TBL };
    let word = |b: &&u8| tbl[**b as usize];
    // Nothing is cut at an empty part.
    let parts: Vec<_> = parts.iter().filter(|(p, _)| !p.is_empty()).collect();
    let mut d = Distinct::new();
    let mut ctl = [0u32; 32];
    // counts[id << 2 | form] in the current part, without the pieces of cut words.
    let mut counts: Vec<u32> = Vec::new();
    let mut cut_before = false;
    for (i, &&(p, t)) in parts.iter().enumerate() {
        if t.multi != multi || t.input_len != p.len() {
            return None;
        }
        for (sum, c) in ctl.iter_mut().zip(&*t.ctl) {
            *sum += c;
        }
        // Bytes of the word cut at the end of this part: `tail` here and `head` in the next.
        let next: &[u8] = parts.get(i + 1).map_or(&[], |q| q.0);
        let head = next.iter().take_while(word).count();
        let tail = if head == 0 { 0 } else { p.iter().rev().take_while(word).count() };
        // The words that lie whole in this part. When its only word is cut at both ends (it runs
        // through the part), the range is inverted and there is none to get.
        let whole = t.tape.get(usize::from(cut_before)..t.tape.len().checked_sub(usize::from(tail > 0))?)?;

        counts.clear();
        counts.resize(t.keys.len() * 4, 0);
        for &e in whole {
            if e != NONE {
                counts[e as usize] += 1;
            }
        }

        // Ids follow the order of first occurrence. Only the first piece can change it: when
        // it stood for id 0, that word comes at its next occurrence, after ids 1..=`before`.
        let ids = t.keys.len() as u32;
        let mut before = 0u32;
        if cut_before && t.tape[0] != NONE {
            for &e in whole.iter().filter(|&&e| e != NONE) {
                if e >> 2 == 0 {
                    break;
                }
                before = before.max(e >> 2);
            }
        }
        let mut order = (1..before + 1).chain(0..ids.min(1)).chain(before + 1..ids);
        // Words are prefetched 32 at a time, then filed in order.
        let mut batch = [(0usize, 0u32); 32];
        loop {
            let mut m = 0usize;
            for (slot, id) in batch.iter_mut().zip(&mut order) {
                let tag = Distinct::tag(&t.keys[id as usize]);
                d.prefetch(tag);
                *slot = (id as usize, tag);
                m += 1;
            }
            for &(id, tag) in &batch[..m] {
                let c = &counts[4 * id..4 * id + 3];
                // A word seen only as a piece is no word of the joined text.
                if c[0] + c[1] + c[2] != 0 {
                    let g = d.id(&t.keys[id], tag, t.lens[id] as usize)? as usize;
                    for (sum, c) in d.counts[g].iter_mut().zip(c) {
                        *sum += c;
                    }
                }
            }
            if m < batch.len() {
                break;
            }
        }

        let len = tail + head;
        if tail > 0 && (2..=24).contains(&len) {
            let mut w = [0u8; 24];
            w[..tail].copy_from_slice(&p[p.len() - tail..]);
            w[tail..len].copy_from_slice(&next[..head]);
            let (key, form) = key_of(&w, 0, len);
            if form != 3 {
                let g = d.id(&key, Distinct::tag(&key), len)? as usize;
                d.counts[g][form as usize] += 1;
            }
        }
        cut_before = tail > 0;
    }
    Some((d, ctl))
}

// ---------------------------------------------------------------------------------------------
// Coding
// ---------------------------------------------------------------------------------------------

/// Code of the dictionary member `id`: the code bytes in bits 0..24 (first byte lowest), their
/// count in bits 24..26, and the case class in bits 26..28 (the default case of a pure ASCII
/// member, 3 otherwise). Never 0, which stands for "not in the dictionary".
#[inline]
fn code_of(id: usize, def_case: u8, is_ascii: bool, n1_slots: usize, n2_leads: usize) -> u32 {
    let max_2b = n1_slots + n2_leads * 128;
    let (bytes, len) = if id < n1_slots {
        ((128 + id) as u32, 1)
    } else if id < max_2b {
        let r = id - n1_slots;
        ((128 + n1_slots + (r >> 7)) as u32 | ((128 | (r & 127)) as u32) << 8, 2)
    } else {
        let r = id - max_2b;
        (
            (128 + n1_slots + n2_leads + (r >> 14)) as u32
                | ((128 | ((r >> 7) & 127)) as u32) << 8
                | ((128 | (r & 127)) as u32) << 16,
            3,
        )
    };
    let class = if is_ascii { u32::from(def_case) } else { 3 };
    (bytes & 0xff_ffff) | (len as u32) << 24 | class << 26
}

/// `encode_body` from the tape of `p`: `code[id]` is the code of distinct word `id`, or 0.
#[inline(never)]
fn replay<const MULTI: bool, const IMPSP: bool>(
    p: &[u8],
    out: &mut Vec<u8>,
    tape: &[u32],
    code: &[u32],
    pr: &Params,
    sentence_flip: bool,
) {
    let n = p.len();
    let word_tbl: &[bool; 256] = if MULTI { &WORD_MULTI_TBL } else { &WORD_ASCII_TBL };
    let mut special = [false; 256];
    special[128..].fill(true);
    special[pr.esc as usize] = true;
    special[pr.fl_alt1 as usize] = true;
    special[pr.fl_alt2 as usize] = true;
    if IMPSP {
        special[pr.fl_nosp as usize] = true;
        special[pr.fl_expsp as usize] = true;
    }
    // flag[class << 3 | at_start << 2 | form]: the case-flip byte in bits 0..8 and how many
    // bytes it takes (0 or 1) in bits 8..
    let mut flag = [0u32; 32];
    for class in 0..4u8 {
        for at_start in 0..2u8 {
            for form in 0..3i32 {
                let def_case = if class == 3 { 0 } else { class };
                let exp = expected_case(def_case, at_start != 0, sentence_flip, class != 3);
                flag[(class as usize) << 3 | (at_start as usize) << 2 | form as usize] = if form == exp {
                    0
                } else if form == (exp + 1) % 3 {
                    u32::from(pr.fl_alt1) | 1 << 8
                } else {
                    u32::from(pr.fl_alt2) | 1 << 8
                };
            }
        }
    }
    // After a coded word followed by a space and `c`: the space needs the explicit-space byte.
    // After a coded word followed directly by `c`: the no-space byte is needed.
    let mut sp_next = [false; 256];
    let mut no_sp = [false; 256];
    for c in 0..256usize {
        sp_next[c] = !word_tbl[c] && is_nospace_punct(c as u8);
        no_sp[c] = word_tbl[c] || !is_nospace_punct(c as u8);
    }

    let mut sc = Scanner::new();
    let mut unused_ctl = [0u32; 32];
    let mut tk = 0usize; // next tape entry
    let mut i = 0usize; // next input byte to code
    let mut st = SentState::new().state;
    let mut opos = out.len();
    while let Some(words) = sc.next::<MULTI, false>(p, &mut unused_ctl) {
        // This chunk codes the input up to `scanned` at most (word ends and the space after a
        // word lie before the end of the classified bytes). A byte codes to at most 2.5 bytes
        // (a 2-letter word to a flag, 3 code bytes and a space byte), and the stores below
        // write up to 32 bytes at `opos`. The tape of another input can also code a one-letter
        // word: with an escaped byte after it, 7 bytes for 2.
        let scanned = sc.scanned(n);
        // SAFETY: bytes 0..opos are initialized (header, word list, and the writes below).
        unsafe { out.set_len(opos) };
        out.reserve(4 * (scanned - i) + 64);
        let op = out.as_mut_ptr();
        let pp = p.as_ptr();
        macro_rules! gap {
            ($end:expr) => {{
                let end: usize = $end;
                while i < end {
                    let c = p[i];
                    // SAFETY: room reserved above (at most 2 bytes per input byte).
                    unsafe {
                        if special[c as usize] {
                            *op.add(opos) = pr.esc;
                            opos += 1;
                        }
                        *op.add(opos) = c;
                    }
                    opos += 1;
                    st = SENT_TRANS[(st as usize) << 8 | c as usize];
                    i += 1;
                }
            }};
        }
        for k in 0..words {
            let (s, e) = sc.word(k);
            gap!(s);
            let t = tape[tk];
            tk += 1;
            let cd = if t == NONE { 0 } else { code[(t >> 2) as usize] };
            if cd != 0 {
                let f = flag[((cd >> 26) << 3 | u32::from(st & 1) << 2 | (t & 3)) as usize];
                let nf = f >> 8;
                let v = (cd & 0xff_ffff) << (8 * nf) | (f & 0xff);
                // SAFETY: room reserved above; the 4-byte store covers the flag and code bytes
                // (at most 4) and the rest is overwritten later or lies past `len`.
                unsafe { op.add(opos).cast::<u32>().write_unaligned(v) };
                opos += (nf + ((cd >> 24) & 3)) as usize;
                // Word bytes never match sentence-end punctuation, `[` or `=`.
                st = 0;
                i = e;
                if IMPSP {
                    // `p[e]` is no word byte (or `e == n`).
                    let after = if e < n && p[e] == b' ' {
                        i = e + 1;
                        (e + 1 >= n || sp_next[p[e + 1] as usize]).then_some(pr.fl_expsp)
                    } else if e < n {
                        no_sp[p[e] as usize].then_some(pr.fl_nosp)
                    } else {
                        Some(pr.fl_nosp)
                    };
                    if let Some(b) = after {
                        // SAFETY: room reserved above.
                        unsafe { *op.add(opos) = b };
                        opos += 1;
                    }
                }
            } else {
                let len = e - s;
                if !MULTI || p[s..e].iter().all(|&b| b < 0x80) {
                    // SAFETY: the source lies inside `p` (`s + 32 <= n` or `e <= n`) and room
                    // for 32 bytes was reserved; `p` and `out` never alias.
                    unsafe {
                        if len <= 32 && s + 32 <= n {
                            std::ptr::copy_nonoverlapping(pp.add(s), op.add(opos), 32);
                        } else {
                            std::ptr::copy_nonoverlapping(pp.add(s), op.add(opos), len);
                        }
                    }
                    opos += len;
                } else {
                    for &c in &p[s..e] {
                        // SAFETY: room reserved above (at most 2 bytes per input byte).
                        unsafe {
                            if special[c as usize] {
                                *op.add(opos) = pr.esc;
                                opos += 1;
                            }
                            *op.add(opos) = c;
                        }
                        opos += 1;
                    }
                }
                st = 0;
                i = e;
            }
        }
        if sc.done(n) {
            gap!(n);
        }
    }
    assert_eq!(tk, tape.len(), "tape of another input");
    // SAFETY: every byte in 0..opos was written, within the reserved capacity.
    unsafe { out.set_len(opos) };
}

fn replay_any(p: &[u8], out: &mut Vec<u8>, tape: &[u32], code: &[u32], pr: &Params, sentence_flip: bool) {
    match (pr.use_multi, pr.use_impsp) {
        (false, false) => replay::<false, false>(p, out, tape, code, pr, sentence_flip),
        (false, true) => replay::<false, true>(p, out, tape, code, pr, sentence_flip),
        (true, false) => replay::<true, false>(p, out, tape, code, pr, sentence_flip),
        (true, true) => replay::<true, true>(p, out, tape, code, pr, sentence_flip),
    }
}

/// [`super::encode`]; with `keep_max_bytes > 0` also the tape of `p` when it takes at most
/// that many bytes (and the text gate passed).
pub(super) fn encode(p: &[u8], out: &mut Vec<u8>, cfg: &Config, keep_max_bytes: usize) -> (bool, Option<WordTape>) {
    let n = p.len();
    if n > MAX_TAPE_INPUT {
        return (encode_ref(p, out, cfg), None);
    }
    let Some((use_multi, use_impsp)) = sample_modes(p, cfg) else {
        return (false, None);
    };
    let Some(tok) = tokenize_any::<true>(p, use_multi) else {
        return (encode_ref(p, out, cfg), None);
    };
    let params = params_from(use_multi, use_impsp, &tok.ctl);
    let coded = select(p, &tok.words, cfg).filter(|(list, _)| list.words.len() < EMPTY_ID as usize);
    let ok = if let Some((list, ids)) = coded {
        let mut code = vec![0u32; tok.words.keys.len()];
        for (id, (w, &uid)) in list.words.iter().zip(&ids).enumerate() {
            code[uid as usize] = code_of(id, w.def_case, w.is_ascii != 0, cfg.n1_slots, cfg.n2_leads);
        }
        out.clear();
        out.reserve(n + 65536);
        push_pw_header(out, &params, cfg, n, list.words.len());
        list.write_words(out);
        replay_any(p, out, &tok.tape, &code, &params, cfg.sentence_flip);
        out.len() < n * 95 / 100
    } else {
        false
    };
    let tape = WordTape::new(use_multi, n, tok);
    (ok, if keep_max_bytes > 0 { tape.trimmed(keep_max_bytes) } else { None })
}

/// [`super::encode_with_shared_dict`], replaying `kept` when it is the tape of `p` under the
/// dictionary's `use_multi` (word boundaries depend on it), else tokenising `p` again.
pub(super) fn encode_shared(p: &[u8], out: &mut Vec<u8>, dict: &SharedPwDict, kept: Option<&WordTape>) -> bool {
    let n = p.len();
    if text_sample(p).is_none() {
        return false;
    }
    let d = &dict.enc;
    let multi = d.params.use_multi;
    let fresh;
    let t = match kept {
        Some(t) if t.multi == multi && t.input_len == n => t,
        _ => {
            if n > MAX_TAPE_INPUT {
                return encode_with_shared_dict_ref(p, out, dict);
            }
            let Some(tok) = tokenize_any::<true>(p, multi) else {
                return encode_with_shared_dict_ref(p, out, dict);
            };
            fresh = WordTape::new(multi, n, tok);
            &fresh
        }
    };
    let code: Vec<u32> = t
        .keys
        .iter()
        .zip(&t.lens)
        .map(|(key, &len)| {
            let len = len as usize;
            let found = if len <= 8 {
                d.lookup_short(key[0], len)
            } else {
                d.lookup_long(&key_bytes(key)[..len])
            };
            found.map_or(0, |(id, def_case, is_ascii)| code_of(id, def_case, is_ascii, d.n1_slots, d.n2_leads))
        })
        .collect();
    out.clear();
    out.reserve(n + 65536);
    out.extend_from_slice(&SHARED_STREAM_MAGIC);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    replay_any(p, out, &t.tape, &code, &d.params, d.sentence_flip);
    out.len() < n * 95 / 100
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::wrt::test_data::english;

    fn turbo() -> Config {
        Config { implicit_space: true, sort_mode: 2, ..Default::default() }
    }

    /// Every configuration the product uses (Turbo, Balanced, the three TAR text modes), sort
    /// mode 0, and ASCII-only words.
    fn configs() -> Vec<(&'static str, Config)> {
        vec![
            ("turbo", turbo()),
            ("fast_bwt", Config { implicit_space: false, sort_mode: 1, ..Default::default() }),
            (
                "tar_plain",
                Config { pred_case: false, sentence_flip: false, implicit_space: false, sort_mode: 2, ..Default::default() },
            ),
            (
                "tar_mdl",
                Config {
                    pred_case: false,
                    sentence_flip: false,
                    implicit_space: false,
                    sort_mode: 3,
                    n2_leads: 61,
                    n3_leads: 0,
                    ..Default::default()
                },
            ),
            ("unsorted", Config { implicit_space: true, sort_mode: 0, ..Default::default() }),
            ("ascii", Config { implicit_space: true, multilingual: false, sort_mode: 2, ..Default::default() }),
        ]
    }

    /// Deterministic xorshift stream.
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    /// The `k`-th 5-letter lowercase word (base 26, least significant letter first).
    fn word5(mut k: u32) -> [u8; 5] {
        let mut w = [b'a'; 5];
        for c in &mut w {
            *c = b'a' + (k % 26) as u8;
            k /= 26;
        }
        w
    }

    /// The reviewer's case: a vocabulary with exact score ties, one-letter capitals, mixed
    /// case and a 41-letter word, then `unique` distinct 5-letter words (past the 350,000
    /// words `select_words` counts), repeats of words filed before and after that cap, and a
    /// word at the very end.
    fn past_the_cap(unique: u32) -> Vec<u8> {
        let base = [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo",
            "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor",
            "whiskey", "xray", "yankee", "zulu", "apple", "berry", "cherry", "date", "elder", "fig", "grape", "honey",
            "iris", "jade", "kiwi", "lemon", "mango", "nut", "olive", "peach", "quince", "rose", "sage", "thyme",
            "umber", "violet", "willow", "xylem", "yarrow", "zinnia", "A", "I", "aBcDe",
            "SuperLongWordExceedingTwentyFourBytesHere",
        ];
        let mut text = Vec::with_capacity(unique as usize * 6 + 200_000);
        for _ in 0..200 {
            for w in &base {
                text.extend_from_slice(w.as_bytes());
                text.push(b' ');
            }
        }
        for k in 0..unique {
            text.extend_from_slice(&word5(k));
            text.push(b' ');
        }
        for _ in 0..20 {
            text.extend_from_slice(b"aaaaa ");
            text.extend_from_slice(&word5(unique - unique / 20));
            text.push(b' ');
        }
        text.extend_from_slice(b"alpha");
        text
    }

    /// Words whose `select_words` home slots fall in one 16-slot window, so that the later
    /// ones run out of its 32 probes, each repeated often enough to be selected, between
    /// ordinary text.
    fn probe_collisions() -> Vec<u8> {
        let mut crowd: Vec<[u8; 6]> = Vec::new();
        let target = fnv1a(b"window") as usize & HT_MASK;
        let mut k = 0u32;
        while crowd.len() < 48 {
            let mut w = [b'a'; 6];
            let mut x = k;
            for c in &mut w {
                *c = b'a' + (x % 26) as u8;
                x /= 26;
            }
            k += 1;
            if (fnv1a(&w) as usize & HT_MASK).wrapping_sub(target) & HT_MASK < 16 {
                crowd.push(w);
            }
        }
        let prose = english(120_000);
        let mut text = Vec::new();
        for (i, chunk) in prose.chunks(2000).enumerate() {
            text.extend_from_slice(chunk);
            text.push(b' ');
            for (j, w) in crowd.iter().enumerate() {
                if (i + j) % 3 == 0 {
                    // Some capitalised, so their default case and flags matter too.
                    if (i + j) % 7 == 0 {
                        text.push(w[0] - 32);
                        text.extend_from_slice(&w[1..]);
                    } else {
                        text.extend_from_slice(w);
                    }
                    text.push(b' ');
                }
            }
        }
        text
    }

    /// Prose with accented words (bytes >= 0x80 inside words) every 1 KiB.
    fn multilingual(len: usize) -> Vec<u8> {
        let accents = "caf\u{e9} na\u{ef}ve r\u{e9}sum\u{e9} \u{fc}ber stra\u{df}e \u{c9}cole ".as_bytes();
        let mut out = Vec::with_capacity(len + len / 8);
        for chunk in english(len).chunks(1024) {
            out.extend_from_slice(chunk);
            out.extend_from_slice(accents);
        }
        out
    }

    /// Prose with every kind of byte the coder escapes or flags: control bytes (also 0 and the
    /// rarest ones the escapes are drawn from), bytes >= 0x80 next to letters and alone,
    /// mixed case, all caps, one-letter words, sentence starts after `.`, `!`, `?`, `>`, `[[`
    /// and `==`, spaces before punctuation, and letter runs longer than a scanner chunk.
    fn hostile(len: usize) -> Vec<u8> {
        let prose = english(len);
        let mut next = rng(0x5eed);
        let extras: [&[u8]; 20] = [
            b"\x01", b"\x00", b"\x1f", b"\x02\x03", b"\t", b"\r\n", b"\xc3\xa9t\xc3\xa9", b" \xff ", b"McDonald",
            b"NASA", b"I", b"a", b" .", b" ,x", b"! Next", b"? next", b"> Quote", b"[[link]]", b"==Title==", b" '",
        ];
        let mut out = Vec::with_capacity(len + len / 4);
        for (i, chunk) in prose.chunks(97).enumerate() {
            out.extend_from_slice(chunk);
            out.extend_from_slice(extras[(next() % extras.len() as u64) as usize]);
            if i % 400 == 0 {
                out.extend(std::iter::repeat_n(b'q', CHUNK + 100 + i % 64));
                out.push(b' ');
            }
        }
        out
    }

    /// `encode` and `encode_ref` agree on verdict and bytes, and the stream decodes.
    fn assert_same(name: &str, p: &[u8], cfg: &Config) -> Option<WordTape> {
        let mut want = Vec::new();
        let mut got = Vec::new();
        let ok_ref = encode_ref(p, &mut want, cfg);
        let (ok, tape) = encode(p, &mut got, cfg, usize::MAX);
        assert_eq!(ok, ok_ref, "{name}: verdict");
        assert!(got == want, "{name}: {} bytes vs {} from encode_ref", got.len(), want.len());
        if ok {
            let mut back = Vec::new();
            assert!(decode(&got, &mut back) && back == p, "{name}: roundtrip");
            assert!(decodes_to(&got, p), "{name}: self-check");
        }
        tape
    }

    /// `encode_shared` (with the kept tape, and with a fresh one) and the word-at-a-time coder
    /// agree on verdict and bytes.
    fn assert_same_shared(name: &str, p: &[u8], dict: &SharedPwDict, kept: Option<&WordTape>) {
        let mut want = Vec::new();
        let ok_ref = encode_with_shared_dict_ref(p, &mut want, dict);
        let mut fresh = Vec::new();
        assert_eq!(encode_shared(p, &mut fresh, dict, None), ok_ref, "{name}: verdict (fresh tape)");
        assert!(fresh == want, "{name}: fresh tape gives {} bytes vs {}", fresh.len(), want.len());
        let mut replayed = Vec::new();
        assert_eq!(encode_shared(p, &mut replayed, dict, kept), ok_ref, "{name}: verdict (kept tape)");
        assert!(replayed == want, "{name}: kept tape gives {} bytes vs {}", replayed.len(), want.len());
        if ok_ref {
            assert!(decodes_to_with_shared_dict(&want, dict, p), "{name}: shared self-check");
        }
    }

    /// `choose_dictionary` equals `analyze` + `select_words`.
    fn assert_same_dictionary(name: &str, stats: &[u8], cfg: &Config) {
        let bytes = |c: Option<(Params, WordList)>| {
            c.map(|(params, list)| {
                let mut b = params.control_bytes().to_vec();
                b.push(params.pw_flags(cfg));
                list.write_words(&mut b);
                b.extend_from_slice(&list.arena);
                b
            })
        };
        let want = analyze(stats, cfg).and_then(|params| Some((params, select_words(stats, cfg, &params)?)));
        assert_eq!(bytes(choose_dictionary(stats, cfg)), bytes(want), "{name}: dictionary");
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn class_masks_match_the_word_tables_for_every_byte() {
        for rot in 0..4usize {
            for block in 0..4usize {
                let mut q = [0u8; BLOCK];
                for (k, b) in q.iter_mut().enumerate() {
                    *b = ((block * 64 + (k + rot * 17) % 64) % 256) as u8;
                }
                assert_eq!(class_masks::<false>(&q), class_masks_scalar::<false>(&q));
                assert_eq!(class_masks::<true>(&q), class_masks_scalar::<true>(&q));
            }
        }
        for v in 0..=255u8 {
            let k = (v as usize * 7) % 64;
            let mut q = [b' '; BLOCK];
            q[k] = v;
            let (w, c) = class_masks::<true>(&q);
            assert_eq!(w >> k & 1 == 1, WORD_MULTI_TBL[v as usize], "byte {v}");
            assert_eq!(c >> k & 1 == 1, v < 32, "byte {v}");
            let (w, _) = class_masks::<false>(&q);
            assert_eq!(w >> k & 1 == 1, WORD_ASCII_TBL[v as usize], "byte {v}");
        }
    }

    #[test]
    fn key_of_matches_classify_for_every_case_shape() {
        let words: [&[u8]; 14] = [
            b"ab", b"Ab", b"AB", b"aB", b"abcdefgh", b"Abcdefghi", b"ABCDEFGHIJKLMNOPQRSTUVWX", b"abcdefghijklmnopqrstuvwX",
            b"Abcdefghijklmnopqrstuvwx", b"caf\xc3\xa9", b"\xc3\x89cole", b"A\xc3\xa9", b"\xff\xfe", b"zZzZzZzZz",
        ];
        for w in words {
            for tail in [&b""[..], b" and more text after it"] {
                let mut p = w.to_vec();
                p.extend_from_slice(tail);
                let (key, form) = key_of(&p, 0, w.len());
                let mut lower = [0u8; 32];
                let (want_form, _, h, _) = classify_and_fnv1a(w, &mut lower[..w.len()]);
                let want_form = if want_form < 0 { 3 } else { want_form as u32 };
                assert_eq!(form, want_form, "{w:?}");
                if form != 3 {
                    assert_eq!(&key_bytes(&key)[..w.len()], &lower[..w.len()], "{w:?}");
                    assert!(key_bytes(&key)[w.len()..].iter().all(|&b| b == 0), "{w:?}");
                    assert_eq!(fnv1a(&key_bytes(&key)[..w.len()]), h, "{w:?}");
                }
            }
        }
    }

    #[test]
    fn encode_matches_the_two_pass_encoder_on_prose() {
        let inputs: Vec<(&str, Vec<u8>)> = vec![
            ("english 8192", english(8192)),
            ("english 64 KiB", english(65536)),
            ("english 64 KiB + 1", english(65537)),
            ("english 300 KB", english(300_000)),
            ("multilingual", multilingual(200_000)),
            ("hostile", hostile(400_000)),
            ("probe collisions", probe_collisions()),
        ];
        for (name, p) in &inputs {
            for (cname, cfg) in configs() {
                assert_same(&format!("{name} / {cname}"), p, &cfg);
            }
        }
    }

    #[test]
    fn encode_matches_on_inputs_ending_inside_a_word_at_a_block_edge() {
        let prose = english(200_000);
        for len in [16384usize, 16384 * 2 + 64, 65536 + 63, 65536 + 65] {
            let mut p = prose[..len].to_vec();
            p[len - 3..].copy_from_slice(b"xyz");
            assert_same(&format!("cut at {len}"), &p, &turbo());
        }
    }

    #[test]
    fn encode_matches_past_the_350k_word_cap() {
        let p = past_the_cap(380_000);
        for (cname, cfg) in configs() {
            assert_same(&format!("past the cap / {cname}"), &p, &cfg);
        }
    }

    #[test]
    fn too_many_distinct_words_fall_back_to_the_two_pass_encoder() {
        let p = past_the_cap(MAX_DISTINCT as u32 + 1000);
        assert!(tokenize_any::<true>(&p, true).is_none());
        assert!(assert_same("over the distinct-word limit", &p, &turbo()).is_none());
        assert_same_dictionary("over the distinct-word limit", &p, &turbo());
    }

    #[test]
    fn non_text_and_tiny_inputs_give_the_same_verdict() {
        let mut next = rng(7);
        let noise: Vec<u8> = (0..100_000).map(|_| next() as u8).collect();
        let tiny = english(5000);
        let few_words = b"just a few words, repeated. ".repeat(400);
        for (name, p) in [("noise", &noise[..]), ("tiny", &tiny[..]), ("few words", &few_words[..])] {
            for (cname, cfg) in configs() {
                assert_same(&format!("{name} / {cname}"), p, &cfg);
            }
        }
    }

    #[test]
    fn shared_dictionary_choice_matches() {
        let mut stats = english(150_000);
        stats.extend_from_slice(&probe_collisions());
        let multi = multilingual(200_000);
        let capped = past_the_cap(380_000);
        for (cname, cfg) in configs() {
            assert_same_dictionary(&format!("prose / {cname}"), &stats, &cfg);
            assert_same_dictionary(&format!("multilingual / {cname}"), &multi, &cfg);
            assert_same_dictionary(&format!("past the cap / {cname}"), &capped, &cfg);
        }
    }

    #[test]
    fn shared_dictionary_streams_match_with_and_without_the_kept_tape() {
        for (cname, cfg) in configs() {
            let dict = SharedPwDict::build(&english(400_000)[200_000..], &cfg).expect("dict");
            for (name, p) in [("english", english(250_000)), ("hostile", hostile(250_000))] {
                let tape = assert_same(&format!("{name} / {cname}"), &p, &cfg);
                assert_same_shared(&format!("{name} / {cname}"), &p, &dict, tape.as_ref());
            }
        }
    }

    #[test]
    fn shared_dictionary_with_another_word_alphabet_does_not_replay_the_local_tape() {
        let cfg = turbo();
        // Dictionary words may hold bytes >= 0x80 ...
        let multi_dict = SharedPwDict::build(&multilingual(300_000), &cfg).expect("dict");
        assert!(multi_dict.enc.params.use_multi);
        // ... while this input's sample (64 KiB from a quarter in) has none, so its own words
        // are ASCII only. Accented words outside the sample split differently under each rule.
        let mut p = b"caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 na\xc3\xafve ".repeat(50);
        p.extend_from_slice(&english(300_000));
        p.extend_from_slice(&b"\xc3\x89cole caf\xc3\xa9 ".repeat(80));
        let tape = assert_same("ascii input", &p, &cfg).expect("tape");
        assert!(!tape.multi);
        assert_same_shared("ascii input, multilingual dictionary", &p, &multi_dict, Some(&tape));

        // And the other way round.
        let ascii_dict = SharedPwDict::build(&english(300_000), &cfg).expect("dict");
        assert!(!ascii_dict.enc.params.use_multi);
        let p = multilingual(300_000);
        let tape = assert_same("multilingual input", &p, &cfg).expect("tape");
        assert!(tape.multi);
        assert_same_shared("multilingual input, ascii dictionary", &p, &ascii_dict, Some(&tape));
    }

    /// Same length and alphabet, one word more: in release builds too, the replay notices.
    #[test]
    #[should_panic(expected = "tape of another input")]
    fn the_tape_of_another_input_is_noticed() {
        let cfg = turbo();
        let p = english(40_000);
        let mut other = p.clone();
        // Splits the last word of three letters or more.
        let end = p.windows(4).rposition(|w| w.iter().all(u8::is_ascii_lowercase)).expect("word");
        other[end + 1] = b' ';
        let dict = SharedPwDict::build(&p, &cfg).expect("dict");
        let (ok, tape) = encode_keeping_tape(&other, &mut Vec::new(), &cfg, usize::MAX);
        assert!(ok);
        encode_with_shared_dict_tape(&p, &mut Vec::new(), &dict, tape.as_ref());
    }

    #[test]
    fn kept_tape_respects_its_byte_limit() {
        let p = english(300_000);
        let mut out = Vec::new();
        let (ok, tape) = encode(&p, &mut out, &turbo(), usize::MAX);
        assert!(ok);
        let bytes = tape.expect("tape").heap_bytes();
        assert!(encode(&p, &mut out, &turbo(), bytes).1.is_some());
        assert!(encode(&p, &mut out, &turbo(), bytes - 1).1.is_none());
        assert!(encode(&p, &mut out, &turbo(), 0).1.is_none());
    }

    // -----------------------------------------------------------------------------------------
    // Dictionary of several inputs from their tapes
    // -----------------------------------------------------------------------------------------

    fn tapes_of(parts: &[&[u8]], multi: bool) -> Vec<WordTape> {
        parts
            .iter()
            .map(|p| WordTape::new(multi, p.len(), tokenize_any::<true>(p, multi).expect("tape")))
            .collect()
    }

    fn zip_parts<'a>(parts: &[&'a [u8]], tapes: &'a [WordTape]) -> Vec<(&'a [u8], &'a WordTape)> {
        parts.iter().copied().zip(tapes).collect()
    }

    /// The merged tapes hold what a tokenising pass over the joined text finds: the same words
    /// with the same ids and counts, and the same control bytes.
    fn assert_same_merge(name: &str, parts: &[&[u8]], multi: bool) {
        let joined = parts.concat();
        let want = tokenize_any::<false>(&joined, multi).expect("tokens");
        let tapes = tapes_of(parts, multi);
        let (words, ctl) =
            merge_tapes(&zip_parts(parts, &tapes), multi).unwrap_or_else(|| panic!("{name}: tapes declined"));
        let show = |d: &Distinct| -> Vec<(String, [u32; 3])> {
            let spell = |i: usize| String::from_utf8_lossy(&key_bytes(&d.keys[i])[..d.lens[i] as usize]).into_owned();
            (0..d.keys.len()).map(|i| (spell(i), d.counts[i])).collect()
        };
        if words.keys != want.words.keys || words.lens != want.words.lens || words.counts != want.words.counts {
            let (got, want) = (show(&words), show(&want.words));
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
            panic!("{name}: word {at}: {:?} instead of {:?}", got.get(at), want.get(at));
        }
        assert_eq!(ctl, want.ctl, "{name}: control bytes");
    }

    /// `build_from_tapes` gives the bytes of `build` on the joined text, through the tapes when
    /// `from_tapes`, and also without them. Returns whether there is a dictionary.
    fn assert_same_build(name: &str, parts: &[&[u8]], cfg: &Config, from_tapes: bool) -> bool {
        let joined = parts.concat();
        let want = SharedPwDict::build(&joined, cfg).map(|d| d.to_bytes());
        let multi = sample_modes(&joined, cfg).is_some_and(|(multi, _)| multi);
        let tapes = tapes_of(parts, multi);
        let mut given: Vec<_> = parts.iter().copied().zip(tapes.into_iter().map(Some)).collect();
        let used = choose_dictionary_from_tapes(&mut given, cfg).is_ok();
        assert_eq!(used, from_tapes, "{name}: chosen from the tapes");
        let mut build = |what: &str| {
            let got = SharedPwDict::build_from_tapes(&mut given, cfg).map(|d| d.to_bytes());
            assert!(got == want, "{name}: {what}");
            given[0].1 = None;
        };
        build("from the tapes");
        build("one tape missing");
        want.is_some()
    }

    /// `p` cut at the offsets `cuts` (sorted here).
    fn cut_at<'a>(p: &'a [u8], cuts: &[usize]) -> Vec<&'a [u8]> {
        let mut cuts = cuts.to_vec();
        cuts.sort_unstable();
        let mut parts = Vec::new();
        let mut from = 0;
        for c in cuts {
            parts.push(&p[from..c]);
            from = c;
        }
        parts.push(&p[from..]);
        parts
    }

    /// Configurations whose dictionary order does not read the text (`sort_mode` 3 does).
    fn taped_configs() -> impl Iterator<Item = (&'static str, Config)> {
        configs().into_iter().filter(|(_, c)| c.sort_mode != 3)
    }

    /// Every way a cut can split a word: the lengths and cases of both pieces, and whether each
    /// piece and the joined word also occur elsewhere, before or after other words.
    #[test]
    fn merged_tapes_match_for_every_kind_of_cut_word() {
        let long = "abcdefghijklmnopqrstuvwxyz";
        let mut splits: Vec<(String, String)> = [
            ("a", "b"), ("A", "b"), ("A", "B"), ("a", "B"), ("un", "til"), ("Un", "til"), ("UN", "TIL"),
            ("un", "TIL"), ("un", "Til"), ("UN", "til"), ("Un", "Til"), ("iPh", "one"), ("ph", "oNe"),
            ("U", "NTIL"), ("U", "ntil"), ("u", "n"), ("the", "the"), ("caf", "\u{e9}"), ("\u{c9}", "cole"),
            ("NA", "\u{cf}VE"),
        ]
        .iter()
        .map(|&(a, b)| (a.to_string(), b.to_string()))
        .collect();
        for (a, b) in [
            (1, 1), (1, 23), (23, 1), (1, 24), (24, 1), (12, 12), (12, 13), (24, 24), (25, 1), (1, 25), (25, 25), (2, 26),
        ] {
            splits.push((long[..a].to_string(), long[..b].to_string()));
            splits.push((long[..a].to_uppercase(), long[..b].to_uppercase()));
            splits.push((long[..a].to_uppercase(), long[..b].to_string()));
        }
        let fill = " mid one\x01 two, Mid ";
        for (a, b) in &splits {
            let whole = format!("{a}{b}");
            let around =
                [String::new(), format!("{a} "), format!("{b} "), format!("{whole} "), format!("{a} {b} {whole} ")];
            for before in &around {
                for after in &around {
                    // `l` and `r` place other words between the cut and the repeats.
                    for (l, r) in [("", ""), (fill, ""), ("", fill), (fill, fill)] {
                        let left = format!("{before}{l} {a}");
                        let right = format!("{b} {r}{after}");
                        let parts: [&[u8]; 2] = [left.as_bytes(), right.as_bytes()];
                        for multi in [false, true] {
                            assert_same_merge(&format!("{left:?} | {right:?} / {multi}"), &parts, multi);
                        }
                    }
                }
            }
        }
        // A cut inside one UTF-8 character.
        let word = "x caf\u{e9} caf\u{e9}s".as_bytes();
        for at in 0..=word.len() {
            for multi in [false, true] {
                assert_same_merge(&format!("utf-8 cut at {at}"), &cut_at(word, &[at]), multi);
            }
        }
    }

    #[test]
    fn merged_tapes_match_on_random_texts_and_cuts() {
        let mut next = rng(0x360);
        // Few letters, so that pieces and words repeat; separators, control bytes, high bytes.
        let alphabet = b"aaabbAAB  \x01\x00\n.\xc3\xa9";
        let mut declined = 0;
        for round in 0..30_000 {
            let len = 1 + (next() % 90) as usize;
            let text: Vec<u8> = (0..len)
                .flat_map(|_| {
                    let c = alphabet[(next() % alphabet.len() as u64) as usize];
                    // Now and then a run that brings words close to 24 letters.
                    let run = if next() % 40 == 0 { 20 + (next() % 8) as usize } else { 1 };
                    std::iter::repeat_n(c, run)
                })
                .collect();
            let cuts: Vec<usize> = (0..next() % 4).map(|_| (next() % (text.len() as u64 + 1)) as usize).collect();
            let parts: Vec<&[u8]> = cut_at(&text, &cuts);
            for multi in [false, true] {
                let tapes = tapes_of(&parts, multi);
                if merge_tapes(&zip_parts(&parts, &tapes), multi).is_some() {
                    assert_same_merge(&format!("round {round} / {multi}"), &parts, multi);
                } else {
                    // Only allowed for a word running through a whole part.
                    let tbl = if multi { &WORD_MULTI_TBL } else { &WORD_ASCII_TBL };
                    let filled = |p: &&[u8]| !p.is_empty() && p.iter().all(|&b| tbl[b as usize]);
                    assert!(parts.len() > 2 && parts[1..parts.len() - 1].iter().any(filled), "round {round} / {multi}: declined");
                    declined += 1;
                }
            }
        }
        assert!(declined < 15_000, "{declined} of 60000 declined");
    }

    #[test]
    fn dictionary_from_tapes_matches_on_cut_prose() {
        let mut next = rng(0xd1c7);
        let inputs: Vec<(&str, Vec<u8>)> = vec![
            ("english", english(300_000)),
            ("multilingual", multilingual(300_000)),
            ("hostile", hostile(300_000)),
            ("probe collisions", probe_collisions()),
        ];
        for (name, p) in &inputs {
            for (cname, cfg) in configs() {
                for parts in 1..=4usize {
                    for _ in 0..3 {
                        let cuts: Vec<usize> = (1..parts).map(|_| (next() % p.len() as u64) as usize).collect();
                        let name = format!("{name} / {cname} / cuts {cuts:?}");
                        assert!(assert_same_build(&name, &cut_at(p, &cuts), &cfg, cfg.sort_mode != 3), "{name}");
                    }
                }
            }
        }
    }

    /// Words one occurrence short of the dictionary without the cut one, or in it only because
    /// of a piece, among score ties, whose order depends on the slot of every word.
    #[test]
    fn dictionary_from_tapes_matches_when_the_cut_word_decides() {
        let prose = english(30_000);
        let prose = &prose[..=prose.iter().rposition(|&b| b == b' ').unwrap()];
        let cuts = [("zeb", "rafish"), ("Zeb", "rafish"), ("ZEB", "RAFISH"), ("zeBra", "fish"), ("ze", "bu"), ("z", "e")];
        for (a, b) in cuts {
            for repeats in 0..7usize {
                for piece in ["", a, b] {
                    let whole = format!("{a}{b} ").repeat(repeats);
                    let pieces = format!("{piece} ").repeat(4);
                    let left = [prose, whole.as_bytes(), pieces.as_bytes(), a.as_bytes()].concat();
                    let right = [b.as_bytes(), b" ", prose].concat();
                    for (cname, cfg) in taped_configs() {
                        let name = format!("{a}|{b} x{repeats} {piece:?} / {cname}");
                        assert!(assert_same_build(&name, &[&left, &right], &cfg, true), "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn dictionary_from_tapes_matches_past_the_350k_word_cap() {
        let p = past_the_cap(380_000);
        let n = p.len();
        for cuts in [vec![n / 2], vec![n / 3 + 1, n - 100], vec![n / 4 + 2, n / 2 + 1, n - 3]] {
            for (cname, cfg) in taped_configs() {
                let name = format!("past the cap / {cname} / {cuts:?}");
                assert!(assert_same_build(&name, &cut_at(&p, &cuts), &cfg, true), "{name}");
            }
        }
        // Each part is under the distinct-word limit, their union over it.
        let p = past_the_cap(MAX_DISTINCT as u32 + 1000);
        assert_same_build("union over the limit", &cut_at(&p, &[p.len() / 2]), &turbo(), false);
    }

    #[test]
    fn dictionary_from_tapes_joins_the_text_when_the_tapes_do_not_settle_it() {
        let cfg = turbo();
        let p = english(200_000);
        let parts = cut_at(&p, &[100_000]);
        assert!(assert_same_build("plain", &parts, &cfg, true));
        // A tape of another input.
        let tapes = tapes_of(&[parts[0], b"other text"], false).into_iter().map(Some);
        let mut given: Vec<_> = parts.iter().copied().zip(tapes).collect();
        assert!(choose_dictionary_from_tapes(&mut given, &cfg).is_err());
        let got = SharedPwDict::build_from_tapes(&mut given, &cfg).map(|d| d.to_bytes());
        assert!(got.is_some() && got == SharedPwDict::build(&p, &cfg).map(|d| d.to_bytes()));
        // A word running through a whole part.
        let through: [&[u8]; 4] = [&p[..100_000], b"abc", b"def ", &p[100_000..]];
        assert!(assert_same_build("three-part word", &through, &cfg, false));
        // Parts without text, and joined texts too short, not text, or with too few words.
        assert!(assert_same_build("empty parts", &[b"", parts[0], b"", parts[1], b""], &cfg, true));
        assert!(!assert_same_build("nothing", &[b"", b""], &cfg, true));
        assert!(!assert_same_build("tiny", &[&p[..3000], &p[3000..5000]], &cfg, true));
        let mut next = rng(7);
        let noise: Vec<u8> = (0..100_000).map(|_| next() as u8).collect();
        assert!(!assert_same_build("noise", &cut_at(&noise, &[40_000]), &cfg, true));
        let few = b"just a few words, repeated. ".repeat(800);
        assert!(!assert_same_build("few words", &cut_at(&few, &[10_001]), &cfg, true));
        // The gate's 64 KiB sample spread over many parts.
        let small: Vec<&[u8]> = p.chunks(9_001).collect();
        assert!(assert_same_build("many small parts", &small, &cfg, true));
    }

    /// Parts that chose another word alphabet than the joined text: their tapes are replaced by
    /// those of the joined alphabet, which then serve to code the parts.
    #[test]
    fn dictionary_from_tapes_replaces_the_tapes_of_the_other_alphabet() {
        let cfg = turbo();
        let (ascii, multi) = (english(200_000), multilingual(200_000));
        let accents = "caf\u{e9} r\u{e9}sum\u{e9} \u{c9}cole ".repeat(60);
        // ASCII in its sample, accents at both ends.
        let mixed = [accents.as_bytes(), &ascii, accents.as_bytes(), "\u{e9}t".as_bytes()].concat();
        let orders: [&[&[u8]]; 4] =
            [&[&mixed, &multi], &[&multi, &mixed], &[&multi, &mixed, &mixed, &mixed], &[&mixed, &multi, &mixed]];
        let mut replaced = [0usize; 2];
        for (k, parts) in orders.iter().enumerate() {
            let joined = parts.concat();
            let (use_multi, _) = sample_modes(&joined, &cfg).unwrap();
            // The tapes each part keeps from its own encode.
            let mut out = Vec::new();
            let mut given: Vec<_> =
                parts.iter().map(|&p| (p, encode(p, &mut out, &cfg, usize::MAX).1)).collect();
            let other = given.iter().filter(|(_, t)| t.as_ref().unwrap().multi != use_multi).count();
            assert!(other > 0 && other < parts.len(), "order {k}");
            replaced[usize::from(use_multi)] += other;
            let (params, list) = choose_dictionary_from_tapes(&mut given, &cfg).expect("from tapes").expect("choice");
            let got = SharedPwDict::from_choice(&params, &list, &cfg).expect("dictionary");
            let want = SharedPwDict::build(&joined, &cfg).expect("dictionary");
            assert!(got.as_bytes() == want.as_bytes(), "order {k}");
            for (i, (p, t)) in given.iter().enumerate() {
                assert_eq!(t.as_ref().unwrap().multi, use_multi, "order {k}, part {i}");
                assert_same_shared(&format!("order {k}, part {i}"), p, &want, t.as_ref());
            }
        }
        assert!(replaced[0] > 0 && replaced[1] > 0, "both ways: {replaced:?}");
    }

    #[test]
    fn dictionary_from_tapes_matches_on_corpus_segments() {
        for name in ["enwik8", "webster", "dickens"] {
            let Some(p) = super::super::tests::corpus_file(name, 16 << 20) else {
                eprintln!("skipped: no corpus file {name}");
                continue;
            };
            let mut next = rng(p.len() as u64);
            let mut cuts = vec![vec![p.len() / 2]];
            cuts.push((1..4).map(|k| k * (4 << 20)).filter(|&c| c < p.len()).collect());
            cuts.push((0..3).map(|_| (next() % p.len() as u64) as usize).collect());
            for cuts in &cuts {
                for (cname, cfg) in taped_configs() {
                    let name = format!("{name} / {cname} / {cuts:?}");
                    assert!(assert_same_build(&name, &cut_at(&p, cuts), &cfg, true), "{name}");
                }
            }
        }
    }
}
