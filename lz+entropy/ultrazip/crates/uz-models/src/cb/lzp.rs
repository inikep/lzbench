// Fast reversible preprocessors for BWT:
// 1. Order-4 LZP (Lempel-Ziv Prediction, Charles Bloom, DCC 1996) with least-frequent-byte escape.
// 2. Lossless x86 E8/E9 (CALL/JMP) 25-bit relative-to-absolute address filter
//    (inspired by Igor Pavlov's 7-Zip/LZMA BCJ and PAQ8 E8/E9).

// ---- x86 E8/E9 filter (100% bijective on Z / 2^25 Z) -----------------------
pub fn e8e9_detect(p: &[u8]) -> bool {
    let n = p.len();
    if n < 4096 {
        return false;
    }
    let lim = (n - 5).min(524_288);
    let mut hits = 0usize;
    let mut i = 0usize;
    while i < lim {
        let b = p[i];
        if (b == 0xE8 || b == 0xE9) && (p[i + 4] == 0x00 || p[i + 4] == 0xFF) {
            hits += 1;
            i += 5;
        } else {
            i += 1;
        }
    }
    hits * 500 > lim
}

pub fn e8e9_forward(p: &mut [u8]) {
    let n = p.len();
    if n < 5 {
        return;
    }
    let lim = n - 4;
    for i in 0..lim {
        let b = p[i];
        if b == 0xE8 || b == 0xE9 {
            let src = u32::from_le_bytes([p[i + 1], p[i + 2], p[i + 3], p[i + 4]]);
            let top = src >> 24;
            if top == 0x00 || top == 0xFF {
                let mut dest = src.wrapping_add(i as u32);
                if (dest & 0x0100_0000) != 0 {
                    dest |= 0xFF00_0000;
                } else {
                    dest &= 0x00FF_FFFF;
                }
                let bytes = dest.to_le_bytes();
                p[i + 1..i + 5].copy_from_slice(&bytes);
            }
        }
    }
}

pub fn e8e9_inverse(p: &mut [u8]) {
    let n = p.len();
    if n < 5 {
        return;
    }
    let mut i = n - 4;
    while i > 0 {
        i -= 1;
        let b = p[i];
        if b == 0xE8 || b == 0xE9 {
            let dest = u32::from_le_bytes([p[i + 1], p[i + 2], p[i + 3], p[i + 4]]);
            let top = dest >> 24;
            if top == 0x00 || top == 0xFF {
                let mut src = dest.wrapping_sub(i as u32);
                if (src & 0x0100_0000) != 0 {
                    src |= 0xFF00_0000;
                } else {
                    src &= 0x00FF_FFFF;
                }
                let bytes = src.to_le_bytes();
                p[i + 1..i + 5].copy_from_slice(&bytes);
            }
        }
    }
}

// ---- Order-4 LZP pre-pass --------------------------------------------------
/// Order-4 context hash; the result is `< 2^(32 - shift)`, i.e. `< ht.len()` for `ht_size = 2^hash_bits`.
#[inline(always)]
fn lzp_hash_word(w: [u8; 4], shift: u32) -> usize {
    (u32::from_le_bytes(w).wrapping_mul(2_654_435_761u32) >> shift) as usize
}

/// Pointer form of [`lzp_hash_word`] for the encoder's raw-pointer hot loop.
///
/// # Safety
///
/// `p` must point to at least 4 readable bytes.
#[inline(always)]
unsafe fn lzp_hash(p: *const u8, shift: u32) -> usize {
    // SAFETY: the caller guarantees 4 readable bytes at `p`; `read_unaligned` has no alignment needs.
    lzp_hash_word(unsafe { core::ptr::read_unaligned(p as *const [u8; 4]) }, shift)
}

/// Returns `Some((out, esc))` if LZP shrank the input by at least 1.56%.
pub fn lzp_encode(p: &[u8], hash_bits: i32, min_len: u8) -> Option<(Vec<u8>, u8)> {
    let s = lzp_pass::<false>(p, hash_bits, min_len)?;
    s.shrinks(p.len()).then_some((s.out, s.esc))
}

/// [`lzp_encode`] for input that goes to the BWT and the ultra CM. The format is the same, but
/// the pass also tells whether LZP pays, so the caller codes the input once: `None` means that
/// the plain input is expected to code as small. Runs of one byte are left as literals, since the
/// BWT already codes them for almost nothing.
pub fn lzp_encode_segment(p: &[u8], hash_bits: i32, min_len: u8) -> Option<(Vec<u8>, u8)> {
    let s = lzp_pass::<true>(p, hash_bits, min_len)?;
    (s.shrinks(p.len()) && s.score(p.len()) >= MIN_SCORE).then_some((s.out, s.esc))
}

/// Least [`LzpPass::score`] worth an LZP stream. Fitted on the 243 segments of 4 to 256 MiB that
/// LZP shortens in Silesia, enwik8, enwik9 and 15 other public file sets: 10 of them take the
/// larger form, which costs them at most 1.1%. Any value from 6.75 to 7.25 does as well. In 5
/// sets left out of the fit, 1 segment of 58 took the larger form, for 1.8%.
const MIN_SCORE: u64 = 7 << 8;
/// Shortest repeat that counts as a copy of earlier content, taken as a match or not.
const COPY_LEN: usize = 32;
/// Copies are counted per block of `1 << COPY_BLOCK_BITS` input bytes.
const COPY_BLOCK_BITS: u32 = 6;

/// Output and statistics of one LZP pass.
pub(crate) struct LzpPass {
    pub out: Vec<u8>,
    pub esc: u8,
    /// Matches taken.
    pub matches: u64,
    /// Sum over the matches of 256 * changes / sqrt(copies), where `changes` counts the bytes
    /// that differ from the one before and `copies` the earlier copies of the content.
    pub novelty: u64,
    /// Bytes outside the matches whose context was seen before, and how many of them are not the
    /// byte that followed it last time.
    pub literals: u64,
    pub misses: u64,
}

impl LzpPass {
    fn shrinks(&self, n: usize) -> bool {
        self.out.len() + (n >> 6) < n
    }

    /// Bytes of an average match that the BWT stage would not have predicted, in 1/256 byte:
    /// mean(changes / sqrt(copies)) * misses / literals * sqrt(out / n).
    ///
    /// A match costs a token of about 20 bits and saves what that stage would have spent on its
    /// bytes: almost nothing on those equal to the one before, and little where contexts predict
    /// well, which the misses tell. It spends less on each copy of the same content, since the
    /// BWT sorts them together and one more only makes runs longer, and less when most of the
    /// input repeats. The share removed alone tells nothing: near-identical rows shrink by 3/4
    /// with LZP, then code larger.
    pub fn score(&self, n: usize) -> u64 {
        let mean = u128::from(self.novelty / self.matches.max(1));
        let missed = mean * u128::from(self.misses) / u128::from(self.literals.max(1));
        (missed * missed * self.out.len() as u128 / n as u128).isqrt() as u64
    }
}

/// The LZP pass. For a `SEGMENT` (see [`lzp_encode_segment`]) it counts the copies of the content
/// of each match and leaves runs of one byte as literals.
pub(crate) fn lzp_pass<const SEGMENT: bool>(
    p: &[u8],
    hash_bits: i32,
    min_len: u8,
) -> Option<LzpPass> {
    let n = p.len();
    if n < 4096 || !(12..=22).contains(&hash_bits) || min_len < 16 {
        return None;
    }

    // Pick least-frequent byte as escape symbol
    let mut freq = [0u32; 256];
    for &b in p {
        freq[b as usize] += 1;
    }
    let mut esc = 0u8;
    let mut best_f = freq[0];
    for (c, &f) in freq.iter().enumerate().skip(1) {
        if f < best_f {
            best_f = f;
            esc = c as u8;
        }
    }

    let ht_size = 1usize << (hash_bits as u32);
    let shift = (32 - hash_bits) as u32;
    let mut ht = vec![0u32; ht_size];

    // As long as the input: an output that does not fit does not shrink it.
    let mut out = vec![0u8; n];
    out[..4].copy_from_slice(&p[..4]);
    let mut o = 4usize;
    let mut put = |b: u8| -> Option<()> {
        *out.get_mut(o)? = b;
        o += 1;
        Some(())
    };

    let min_l = min_len as usize;
    let pp = p.as_ptr();
    let htp = ht.as_mut_ptr();
    let mut i = 4usize;
    let (mut matches, mut novelty, mut literals, mut misses) = (0u64, 0u64, 0u64, 0u64);
    // Earlier copies of the content of each block: one more than its source had, so a match with
    // an old copy misses those made since. And the end of the last repeat counted.
    let mut copies = vec![0u8; if SEGMENT { (n >> COPY_BLOCK_BITS) + 1 } else { 0 }];
    let mut counted = 0usize;
    // End of the run being coded as literals: no match is looked for before it.
    let mut run_end = 0usize;

    // SAFETY: `pp` reads stay inside `p[..n]` and `htp` accesses inside `ht[..ht_size]`:
    //  - hashes read `p[i+12..i+16]` (guarded by `i + 16 < n`) and `p[i-4..i]` (`4 <= i < n`);
    //    `lzp_hash` returns `< 2^hash_bits == ht_size`;
    //  - `ht` holds only earlier positions, so a candidate satisfies `0 < r < i`;
    //  - 8-byte compares need `i + len + 8 <= n` (loop guard, and `i + min_l <= n` with
    //    `min_l >= 16` for the first one); bytewise tail compares need `i + len < n`; `r < i`
    //    makes every `r`-side read strictly smaller than its `i`-side counterpart.
    unsafe {
        while i < n {
            #[cfg(target_arch = "x86_64")]
            if i + 16 < n {
                let hp = lzp_hash(pp.add(i + 12), shift);
                core::arch::x86_64::_mm_prefetch(
                    htp.add(hp) as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
            let h = lzp_hash(pp.add(i - 4), shift);
            let r = *htp.add(h) as usize;
            *htp.add(h) = i as u32;

            if r > 0 && i >= run_end && i + min_l <= n {
                let a = core::ptr::read_unaligned(pp.add(r) as *const u64).to_le();
                let b = core::ptr::read_unaligned(pp.add(i) as *const u64).to_le();
                if SEGMENT {
                    literals += 1;
                    misses += u64::from(a as u8 != b as u8);
                }
                if a == b {
                    let mut len = 8usize;
                    let max_len = n - i;
                    let mut matched = false;
                    while len + 8 <= max_len {
                        let a2 = core::ptr::read_unaligned(pp.add(r + len) as *const u64).to_le();
                        let b2 = core::ptr::read_unaligned(pp.add(i + len) as *const u64).to_le();
                        if a2 != b2 {
                            len += ((a2 ^ b2).trailing_zeros() >> 3) as usize;
                            matched = true;
                            break;
                        }
                        len += 8;
                    }
                    if !matched {
                        while len < max_len && *pp.add(r + len) == *pp.add(i + len) {
                            len += 1;
                        }
                    }
                    // Bytes of the match that differ from the one before: none in a run.
                    let changes = if SEGMENT && len >= min_l {
                        let pairs = p[i..i + len - 1].iter().zip(&p[i + 1..i + len]);
                        pairs.filter(|(a, b)| a != b).count() as u64
                    } else {
                        1
                    };
                    if changes == 0 {
                        run_end = i + len;
                    } else if SEGMENT && len >= COPY_LEN {
                        let copy = copies[(r + len / 2) >> COPY_BLOCK_BITS].saturating_add(1);
                        // Once per repeat: the positions after a short one find it again.
                        if i >= counted || len >= min_l {
                            for start in [r, i] {
                                let last = (start + len - 1) >> COPY_BLOCK_BITS;
                                for c in &mut copies[start >> COPY_BLOCK_BITS..=last] {
                                    *c = copy.max(*c);
                                }
                            }
                            counted = i + len;
                        }
                        if len >= min_l {
                            novelty += (changes << 16) / u64::from((u32::from(copy) << 16).isqrt());
                        }
                    }
                    if len >= min_l && changes > 0 {
                        matches += 1;
                        // Match-length wire coding (esc / 255 literal / base-254 continuation)
                        // inspired by Ilya Grebnov's `libbsc` (Apache-2.0).
                        put(esc)?;
                        let mut rem = len - min_l;
                        while rem >= 254 {
                            put(254)?;
                            rem -= 254;
                        }
                        put(rem as u8)?;
                        i += len;
                        continue;
                    }
                }
            }

            let c = *pp.add(i);
            i += 1;
            put(c)?;
            if c == esc {
                put(255)?;
            }
        }
    }
    out.truncate(o);

    Some(LzpPass { out, esc, matches, novelty, literals, misses })
}

pub fn lzp_decode(
    inp: &[u8],
    out: &mut [u8],
    hash_bits: i32,
    min_len: u8,
    esc: u8,
) -> bool {
    let orig_size = out.len();
    let in_size = inp.len();
    if orig_size < 4 || in_size < 4 || !(12..=22).contains(&hash_bits) {
        return false;
    }
    let ht_size = 1usize << (hash_bits as u32);
    let shift = (32 - hash_bits) as u32;
    let mut ht = vec![0u32; ht_size];

    out[..4].copy_from_slice(&inp[..4]);
    let mut ip = 4usize;
    let mut op = 4usize;
    while op < orig_size {
        if ip >= in_size {
            return false;
        }
        // `4 <= op < out.len()`, so the context window is in bounds (checks fold into one).
        let h = lzp_hash_word([out[op - 4], out[op - 3], out[op - 2], out[op - 1]], shift);
        // SAFETY: `lzp_hash_word` returns `< 2^hash_bits == ht.len()`.
        let slot = unsafe { ht.get_unchecked_mut(h) };
        let r = *slot as usize;
        *slot = op as u32;

        let c = inp[ip];
        ip += 1;
        if c != esc {
            out[op] = c;
            op += 1;
        } else {
            if ip >= in_size {
                return false;
            }
            let b = inp[ip];
            ip += 1;
            if b == 255 {
                out[op] = esc;
                op += 1;
            } else {
                if r == 0 {
                    return false;
                }
                let mut len = min_len as usize;
                let mut cur = b;
                while cur == 254 {
                    len += 254;
                    if ip >= in_size {
                        return false;
                    }
                    cur = inp[ip];
                    ip += 1;
                }
                len += cur as usize;
                if op + len > orig_size {
                    return false;
                }
                if r + len <= op {
                    out.copy_within(r..r + len, op);
                } else {
                    for k in 0..len {
                        out[op + k] = out[r + k];
                    }
                }
                op += len;
            }
        }
    }
    ip == in_size
}
