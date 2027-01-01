//! Lossless single-byte token packing for MediaWiki XML boilerplate, entities, and markup.
//!
//! Runs after `reorder` (and optional `rambot`) on the text body only (with the binary
//! reorder permutation header stored separately) and BEFORE `c_wrt` (`WrtProfile::CmAlpha`).
//! Literal bytes in `0x00..=0x1F` except `\t`, `\n`, `\r` are escaped as `[ESC, b ^ 0x40]`,
//! leaving `0x00, 0x1D, 0x1E, 0x1F` completely unused so `c_wrt` picks its 3 control bytes from
//! them and passes all 24 `wiki_pack` token bytes (`0x02..=0x1C` excluding `\t/\n/\r`) unescaped.

/// Escape prefix byte for literal control characters in `{0x00..=0x1F} \ {\t, \n, \r}`.
pub const ESC: u8 = 0x01;

/// Token ID for `"  <page>\n    <title>"` (also the causal `DocReset` trigger in `repr 41/42`).
pub const TOK_PAGE_TITLE: u8 = 0x02;
/// Token ID for `"[[Category:"` (enters MediaWiki link target with `Category` namespace).
pub const TOK_CATEGORY_LINK: u8 = 0x0B;
/// Token ID for `"http://"`.
pub const TOK_HTTP: u8 = 0x0C;
/// Token ID for `"[["`.
pub const TOK_LINK_OPEN: u8 = 0x17;
/// Token ID for `"]]"`.
pub const TOK_LINK_CLOSE: u8 = 0x18;
/// Token ID for `"{{"`.
pub const TOK_TPL_OPEN: u8 = 0x19;
/// Token ID for `"}}"`.
pub const TOK_TPL_CLOSE: u8 = 0x1A;

/// Mapping `(token_id, replacement_bytes)` sorted cleanly; longer shared prefixes appear before
/// shorter ones (`TOK_CATEGORY_LINK` before `TOK_LINK_OPEN`, `"'''"` before `"''"`).
const TOKENS: [(u8, &[u8]); 24] = [
    (TOK_PAGE_TITLE, b"  <page>\n    <title>"),
    (0x03, b"</title>\n    <id>"),
    (0x04, b"</id>\n    <revision>\n      <id>"),
    (0x05, b"</id>\n      <timestamp>"),
    (0x06, b"</timestamp>\n      <contributor>\n        <username>"),
    (0x07, b"</username>\n        <id>"),
    (0x08, b"</id>\n      </contributor>\n      "),
    (0x0E, b"<minor />\n      "),
    (0x0F, b"<comment>"),
    (0x10, b"</comment>\n      "),
    (0x11, b"<text xml:space=\"preserve\">"),
    (0x12, b"</text>\n    </revision>\n  </page>\n"),
    (0x13, b"&quot;"),
    (0x14, b"&amp;"),
    (0x15, b"&lt;"),
    (0x16, b"&gt;"),
    (TOK_CATEGORY_LINK, b"[[Category:"),
    (TOK_HTTP, b"http://"),
    (TOK_LINK_OPEN, b"[["),
    (TOK_LINK_CLOSE, b"]]"),
    (TOK_TPL_OPEN, b"{{"),
    (TOK_TPL_CLOSE, b"}}"),
    (0x1B, b"'''"),
    (0x1C, b"''"),
];

/// Entries of the lookup table: the token bytes end at `0x1C`, no byte above it is one.
const TAB_LEN: usize = 0x1C + 1;

const fn build_decode_table() -> [Option<&'static [u8]>; TAB_LEN] {
    let mut tab: [Option<&'static [u8]>; TAB_LEN] = [None; TAB_LEN];
    let mut idx = 0usize;
    while idx < TOKENS.len() {
        let (tok, bytes) = TOKENS[idx];
        assert!(tok >= 0x02 && tok <= 0x1C);
        assert!(tok != b'\t' && tok != b'\n' && tok != b'\r');
        assert!(tab[tok as usize].is_none());
        tab[tok as usize] = Some(bytes);
        idx += 1;
    }
    tab
}

static DECODE_TAB: [Option<&'static [u8]>; TAB_LEN] = build_decode_table();

/// Returns true iff `b` must be escaped when appearing as a literal input byte.
#[inline(always)]
const fn needs_escape(b: u8) -> bool {
    b < 32 && b != b'\t' && b != b'\n' && b != b'\r'
}

/// Returns true iff `b` is one of the 24 single-byte `wiki_pack` tokens.
#[inline(always)]
pub fn is_token(b: u8) -> bool {
    token_bytes(b).is_some()
}

/// Looks up the literal byte expansion of a `wiki_pack` token byte.
#[inline(always)]
pub fn token_bytes(b: u8) -> Option<&'static [u8]> {
    DECODE_TAB.get(b as usize).copied().flatten()
}

trait Sink {
    fn push(&mut self, b: u8) -> bool;
    fn push_slice(&mut self, s: &[u8]) -> bool;
}

/// Appends to `out` up to `max` bytes in total, then stops the decoder.
struct VecSink<'a> {
    out: &'a mut Vec<u8>,
    max: usize,
}

impl Sink for VecSink<'_> {
    #[inline(always)]
    fn push(&mut self, b: u8) -> bool {
        if self.out.len() >= self.max {
            return false;
        }
        self.out.push(b);
        true
    }
    #[inline(always)]
    fn push_slice(&mut self, s: &[u8]) -> bool {
        if s.len() > self.max - self.out.len() {
            return false;
        }
        self.out.extend_from_slice(s);
        true
    }
}

struct VerifySink<'a> {
    want: &'a [u8],
    pos: usize,
}

impl Sink for VerifySink<'_> {
    #[inline(always)]
    fn push(&mut self, b: u8) -> bool {
        if self.want.get(self.pos) != Some(&b) {
            return false;
        }
        self.pos += 1;
        true
    }
    #[inline(always)]
    fn push_slice(&mut self, s: &[u8]) -> bool {
        let end = self.pos + s.len();
        if end > self.want.len() || &self.want[self.pos..end] != s {
            return false;
        }
        self.pos = end;
        true
    }
}

#[inline(always)]
fn match_at(rest: &[u8], first: u8) -> Option<(u8, usize)> {
    match first {
        b' ' => {
            const P: &[u8] = b"  <page>\n    <title>";
            rest.starts_with(P).then_some((TOK_PAGE_TITLE, P.len()))
        }
        b'<' => {
            if rest.len() < 9 {
                return None;
            }
            if rest[1] == b'/' {
                match rest[2] {
                    b't' => {
                        if let Some((tok, seq)) = [
                            (0x03, b"</title>\n    <id>".as_slice()),
                            (0x06, b"</timestamp>\n      <contributor>\n        <username>".as_slice()),
                            (0x12, b"</text>\n    </revision>\n  </page>\n".as_slice()),
                        ]
                        .into_iter()
                        .find(|&(_, s)| rest.starts_with(s))
                        {
                            return Some((tok, seq.len()));
                        }
                    }
                    b'i' => {
                        if let Some((tok, seq)) = [
                            (0x04, b"</id>\n    <revision>\n      <id>".as_slice()),
                            (0x05, b"</id>\n      <timestamp>".as_slice()),
                            (0x08, b"</id>\n      </contributor>\n      ".as_slice()),
                        ]
                        .into_iter()
                        .find(|&(_, s)| rest.starts_with(s))
                        {
                            return Some((tok, seq.len()));
                        }
                    }
                    b'u' => {
                        const P: &[u8] = b"</username>\n        <id>";
                        if rest.starts_with(P) {
                            return Some((0x07, P.len()));
                        }
                    }
                    b'c' => {
                        const P: &[u8] = b"</comment>\n      ";
                        if rest.starts_with(P) {
                            return Some((0x10, P.len()));
                        }
                    }
                    _ => {}
                }
            } else {
                for &(tok, seq) in &[
                    (0x0E, b"<minor />\n      ".as_slice()),
                    (0x0F, b"<comment>".as_slice()),
                    (0x11, b"<text xml:space=\"preserve\">".as_slice()),
                ] {
                    if rest.starts_with(seq) {
                        return Some((tok, seq.len()));
                    }
                }
            }
            None
        }
        b'&' => {
            if rest.len() < 4 {
                return None;
            }
            match rest[1] {
                b'q' if rest.starts_with(b"&quot;") => Some((0x13, 6)),
                b'a' if rest.starts_with(b"&amp;") => Some((0x14, 5)),
                b'l' if rest.starts_with(b"&lt;") => Some((0x15, 4)),
                b'g' if rest.starts_with(b"&gt;") => Some((0x16, 4)),
                _ => None,
            }
        }
        b'[' => {
            if rest.get(1) == Some(&b'[') {
                const CAT: &[u8] = b"[[Category:";
                if rest.starts_with(CAT) {
                    Some((TOK_CATEGORY_LINK, CAT.len()))
                } else {
                    Some((TOK_LINK_OPEN, 2))
                }
            } else {
                None
            }
        }
        b']' if rest.get(1) == Some(&b']') => Some((TOK_LINK_CLOSE, 2)),
        b'{' if rest.get(1) == Some(&b'{') => Some((TOK_TPL_OPEN, 2)),
        b'}' if rest.get(1) == Some(&b'}') => Some((TOK_TPL_CLOSE, 2)),
        b'\'' if rest.get(1) == Some(&b'\'') => {
            if rest.get(2) == Some(&b'\'') {
                Some((0x1B, 3))
            } else {
                Some((0x1C, 2))
            }
        }
        b'h' => {
            const H: &[u8] = b"http://";
            rest.starts_with(H).then_some((TOK_HTTP, H.len()))
        }
        _ => None,
    }
}

/// One greedy encoder step at `i`: emits a token, an escape pair or a literal byte, and returns
/// the next parse position. The parse depends on the position only, so any prefix of the input
/// may be handled by the block scanner and the rest by this step.
#[cfg(feature = "encode")]
#[inline(always)]
fn encode_step(inp: &[u8], i: usize, out: &mut Vec<u8>) -> usize {
    let c = inp[i];
    if let Some((tok, len)) = match_at(&inp[i..], c) {
        out.push(tok);
        return i + len;
    }
    if needs_escape(c) {
        out.push(ESC);
        out.push(c ^ 0x40);
    } else {
        out.push(c);
    }
    i + 1
}

#[cfg(feature = "encode")]
fn encode_scalar_from(inp: &[u8], mut i: usize, out: &mut Vec<u8>) {
    while i < inp.len() {
        i = encode_step(inp, i, out);
    }
}

/// Encodes `inp` with single-byte MediaWiki XML/entity/markup tokens. Returns `true` iff `out`
/// is strictly shorter than `inp`.
#[cfg(feature = "encode")]
pub fn encode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if inp.is_empty() {
        return false;
    }
    out.reserve(inp.len());
    // SAFETY: only compiled when AVX2 is statically enabled for the whole crate, so the
    // executing CPU supports it.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let i = unsafe { avx2::encode_blocks(inp, out) };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    let i = 0usize;
    encode_scalar_from(inp, i, out);
    out.len() < inp.len()
}

/// One decoder step at `i`: returns the next position, or `None` on a corrupt escape or a sink
/// mismatch.
#[inline(always)]
fn decode_step<S: Sink>(inp: &[u8], i: usize, out: &mut S) -> Option<usize> {
    let c = inp[i];
    if c == ESC {
        let &e = inp.get(i + 1)?;
        let orig = e ^ 0x40;
        if !needs_escape(orig) || !out.push(orig) {
            return None;
        }
        Some(i + 2)
    } else if let Some(tok) = token_bytes(c) {
        out.push_slice(tok).then_some(i + 1)
    } else {
        out.push(c).then_some(i + 1)
    }
}

fn decode_scalar_from<S: Sink>(inp: &[u8], mut i: usize, out: &mut S) -> bool {
    while i < inp.len() {
        match decode_step(inp, i, out) {
            Some(next) => i = next,
            None => return false,
        }
    }
    true
}

fn decode_sink<S: Sink>(inp: &[u8], out: &mut S) -> bool {
    // SAFETY: only compiled when AVX2 is statically enabled for the whole crate, so the
    // executing CPU supports it.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let Some(i) = (unsafe { avx2::decode_blocks(inp, out) }) else {
        return false;
    };
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    let i = 0usize;
    decode_scalar_from(inp, i, out)
}

/// 64-byte candidate masks in the style of simdjson stage 1: classify a window with AVX2, then
/// walk only the set bits with the scalar steps above and copy the runs between them whole.
/// A candidate mask is a superset of the positions where the scalar step does anything other
/// than copy one byte, so the output is byte-identical to the scalar loop.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::Sink;
    #[cfg(feature = "encode")]
    use std::arch::x86_64::_mm256_and_si256;
    use std::arch::x86_64::{
        __m256i, _mm256_andnot_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8,
        _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8, _mm256_sub_epi8,
    };

    #[inline(always)]
    fn load(s: &[u8], i: usize) -> __m256i {
        let block = &s[i..i + 32];
        // SAFETY: `block` is exactly 32 in-bounds bytes; `_mm256_loadu_si256` has no
        // alignment requirement.
        unsafe { _mm256_loadu_si256(block.as_ptr().cast::<__m256i>()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn eqb(v: __m256i, b: u8) -> __m256i {
        _mm256_cmpeq_epi8(v, _mm256_set1_epi8(b as i8))
    }

    /// Lanes holding `\t`, `\n` or `\r` (control bytes that are never escaped or tokens).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn tab_lf_cr(v: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_or_si256(eqb(v, b'\t'), eqb(v, b'\n')), eqb(v, b'\r'))
    }

    /// Bit k set iff the encoder may do more than copy the byte at `p + k`: a token can start
    /// there or the byte needs an escape. Reads `inp[p..p + 34]`.
    #[cfg(feature = "encode")]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn encode_candidates32(inp: &[u8], p: usize) -> u32 {
        let v0 = load(inp, p);
        let v1 = load(inp, p + 1);
        let v2 = load(inp, p + 2);
        // Any '<' or '&' may start a token.
        let mut m = _mm256_or_si256(eqb(v0, b'<'), eqb(v0, b'&'));
        // Bytes <= 0x1F other than \t \n \r need an escape.
        let ctrl = _mm256_cmpeq_epi8(_mm256_min_epu8(v0, _mm256_set1_epi8(0x1F)), v0);
        m = _mm256_or_si256(m, _mm256_andnot_si256(tab_lf_cr(v0), ctrl));
        // Doubled openers: "[[" (and "[[Category:"), "]]", "{{", "}}", "''" (and "'''").
        for b in [b'[', b']', b'{', b'}', b'\''] {
            m = _mm256_or_si256(m, _mm256_and_si256(eqb(v0, b), eqb(v1, b)));
        }
        // "  <page>..." needs "  <"; "http://" needs "htt".
        let sp = _mm256_and_si256(
            _mm256_and_si256(eqb(v0, b' '), eqb(v1, b' ')),
            eqb(v2, b'<'),
        );
        let ht = _mm256_and_si256(
            _mm256_and_si256(eqb(v0, b'h'), eqb(v1, b't')),
            eqb(v2, b't'),
        );
        m = _mm256_or_si256(m, _mm256_or_si256(sp, ht));
        _mm256_movemask_epi8(m) as u32
    }

    /// Bit k set iff `inp[p + k]` is `ESC` or a token byte: `0x01..=0x1C` except \t \n \r.
    /// Reads `inp[p..p + 32]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn decode_candidates32(inp: &[u8], p: usize) -> u32 {
        let v = load(inp, p);
        // v - 1 wraps 0x00 to 0xFF, so `v - 1 <= 27` holds exactly for 0x01..=0x1C.
        let t = _mm256_sub_epi8(v, _mm256_set1_epi8(1));
        let in_range = _mm256_cmpeq_epi8(_mm256_min_epu8(t, _mm256_set1_epi8(27)), t);
        _mm256_movemask_epi8(_mm256_andnot_si256(tab_lf_cr(v), in_range)) as u32
    }

    /// Encodes while a 64-byte window and its 2-byte lookahead fit. Returns the parse position:
    /// every byte before it has been emitted, and the bytes from it to the last classified
    /// window are plain literals left for the scalar tail.
    #[cfg(feature = "encode")]
    #[target_feature(enable = "avx2")]
    pub(super) fn encode_blocks(inp: &[u8], out: &mut Vec<u8>) -> usize {
        let mut i = 0usize;
        let mut start = 0usize;
        while start + 66 <= inp.len() {
            let mut m = encode_candidates32(inp, start) as u64
                | (encode_candidates32(inp, start + 32) as u64) << 32;
            while m != 0 {
                let c = start + m.trailing_zeros() as usize;
                out.extend_from_slice(&inp[i..c]);
                i = super::encode_step(inp, c, out);
                let used = i - start;
                m = if used >= 64 { 0 } else { m & (!0u64 << used) };
            }
            start = (start + 64).max(i);
        }
        i
    }

    /// Decodes while a 64-byte window fits. Returns the position up to which everything has
    /// been emitted (the rest of the classified windows are plain literals), or `None` on a
    /// corrupt stream or a sink mismatch.
    #[target_feature(enable = "avx2")]
    pub(super) fn decode_blocks<S: Sink>(inp: &[u8], out: &mut S) -> Option<usize> {
        let mut i = 0usize;
        let mut start = 0usize;
        while start + 64 <= inp.len() {
            let mut m = decode_candidates32(inp, start) as u64
                | (decode_candidates32(inp, start + 32) as u64) << 32;
            while m != 0 {
                let c = start + m.trailing_zeros() as usize;
                if !out.push_slice(&inp[i..c]) {
                    return None;
                }
                i = super::decode_step(inp, c, out)?;
                let used = i - start;
                m = if used >= 64 { 0 } else { m & (!0u64 << used) };
            }
            start = (start + 64).max(i);
        }
        Some(i)
    }
}

/// Decodes a `wiki_pack` stream back into original bytes.
pub fn decode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(inp, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_bounded(inp: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    out.clear();
    out.reserve((inp.len() + inp.len() / 8).min(max_out));
    decode_sink(inp, &mut VecSink { out, max: max_out })
}

/// Verifies in-place that `inp` decodes byte-identically to `want`.
#[cfg(feature = "encode")]
pub fn decodes_to(inp: &[u8], want: &[u8]) -> bool {
    let mut sink = VerifySink { want, pos: 0 };
    decode_sink(inp, &mut sink) && sink.pos == want.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sink of the reference loops below.
    impl Sink for Vec<u8> {
        fn push(&mut self, b: u8) -> bool {
            self.push(b);
            true
        }
        fn push_slice(&mut self, s: &[u8]) -> bool {
            self.extend_from_slice(s);
            true
        }
    }

    #[test]
    fn wiki_pack_roundtrips_real_markup_and_all_control_bytes() {
        let mut src = Vec::new();
        src.extend_from_slice(
            b"  <page>\n    <title>Test &amp; &quot;Quotes&quot;</title>\n    <id>42</id>\n    \
              <revision>\n      <id>99</id>\n      <timestamp>2006-03-01T00:00:00Z</timestamp>\n      \
              <contributor>\n        <username>Bob</username>\n        <id>7</id>\n      </contributor>\n      \
              <minor />\n      <comment>fix &lt;tag&gt; &gt; '''bold''' ''italics''</comment>\n      \
              <text xml:space=\"preserve\">See [[Link|label]] {{tpl|x=1}} http://example.org [[Category:Comp]] '''''both'''''.</text>\n    \
              </revision>\n  </page>\n",
        );
        for b in 0u8..=31 {
            src.push(b);
        }
        let mut enc = Vec::new();
        assert!(encode(&src, &mut enc));
        assert!(enc.len() < src.len());
        for &b in &[0x00u8, 0x1D, 0x1E, 0x1F] {
            assert!(!enc.contains(&b), "reserved byte {b:#x} leaked into output");
        }
        assert!(decodes_to(&enc, &src));
        let mut dec = Vec::new();
        assert!(decode(&enc, &mut dec));
        assert_eq!(dec, src);
    }

    /// The plain per-byte loops, i.e. the encoder and decoder before the block scanner.
    fn encode_ref(inp: &[u8]) -> (bool, Vec<u8>) {
        let mut out = Vec::new();
        encode_scalar_from(inp, 0, &mut out);
        (!inp.is_empty() && out.len() < inp.len(), out)
    }

    fn decode_ref(inp: &[u8]) -> (bool, Vec<u8>) {
        let mut out = Vec::new();
        (decode_scalar_from(inp, 0, &mut out), out)
    }

    /// Byte-identity and throughput of the block scanner against the per-byte loops on a real
    /// file, read in 8 MiB chunks so RAM stays low. Times are the best of 3 per chunk, summed:
    /// `UZ_WIKI_PACK_FILE=<path> cargo test --release -p uz-transforms --lib wiki_pack_file -- --ignored --nocapture`
    #[test]
    #[ignore = "needs UZ_WIKI_PACK_FILE"]
    fn wiki_pack_file_parity_and_speed() {
        use std::hint::black_box;
        use std::io::Read;
        use std::time::Instant;
        fn best(mut f: impl FnMut()) -> f64 {
            (0..3)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min)
        }
        let path = std::env::var("UZ_WIKI_PACK_FILE").expect("set UZ_WIKI_PACK_FILE");
        let mut file = std::fs::File::open(path).unwrap();
        let mut chunk = vec![0u8; 8 << 20];
        let (mut enc, mut dec) = (Vec::new(), Vec::new());
        let (mut total, mut packed) = (0usize, 0usize);
        // encode, decode, decodes_to; each as (per-byte loop, block scanner).
        let mut secs = [[0f64; 2]; 3];
        loop {
            let mut n = 0;
            while n < chunk.len() {
                let got = file.read(&mut chunk[n..]).unwrap();
                if got == 0 {
                    break;
                }
                n += got;
            }
            if n == 0 {
                break;
            }
            let src = &chunk[..n];
            encode(src, &mut enc);
            assert!(
                enc == encode_ref(src).1,
                "encode differs in chunk at {total}"
            );
            assert!(
                decode(&enc, &mut dec) && dec == src,
                "decode differs in chunk at {total}"
            );
            secs[0][0] += best(|| {
                dec.clear();
                dec.reserve(src.len());
                encode_scalar_from(src, 0, &mut dec);
                black_box(&dec);
            });
            secs[0][1] += best(|| {
                encode(src, &mut dec);
                black_box(&dec);
            });
            secs[1][0] += best(|| {
                dec.clear();
                dec.reserve(enc.len() + enc.len() / 8);
                assert!(decode_scalar_from(&enc, 0, &mut dec));
            });
            secs[1][1] += best(|| assert!(decode(&enc, &mut dec)));
            secs[2][0] += best(|| {
                let mut sink = VerifySink { want: src, pos: 0 };
                assert!(decode_scalar_from(&enc, 0, &mut sink) && sink.pos == src.len());
            });
            secs[2][1] += best(|| assert!(decodes_to(&enc, src)));
            total += n;
            packed += enc.len();
        }
        let mb = total as f64 / 1e6;
        println!(
            "bytes {total} -> {packed} ({:.4})",
            packed as f64 / total as f64
        );
        for (name, [old, new]) in ["encode", "decode", "decodes_to"].iter().zip(secs) {
            println!(
                "{name:<10} per-byte {:7.1} ms {:7.1} MB/s | blocks {:7.1} ms {:7.1} MB/s | x{:.2}",
                old * 1e3,
                mb / old,
                new * 1e3,
                mb / new,
                old / new
            );
        }
    }

    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    /// Text dense in token prefixes, near-misses ("[x", "htp", " <"), escapes and the bytes the
    /// candidate masks treat specially, with whole tokens spliced in.
    fn noisy_wiki(rng: &mut XorShift, len: usize) -> Vec<u8> {
        const ALPHA: &[u8] = b" <[]{}'&htp:/ae\t\n\r\x00\x01\x02\x1c\x1d\x1f\x7f\x80\xff";
        let mut v = Vec::with_capacity(len + 64);
        while v.len() < len {
            let r = rng.next();
            if r % 7 == 0 {
                let (_, tok) = TOKENS[(r >> 8) as usize % TOKENS.len()];
                let cut = (r >> 16) as usize % (tok.len() + 1);
                v.extend_from_slice(if (r >> 24) % 3 == 0 { &tok[..cut] } else { tok });
            } else {
                v.push(ALPHA[(r >> 8) as usize % ALPHA.len()]);
            }
        }
        v.truncate(len);
        v
    }

    #[test]
    fn block_scanner_matches_scalar_loops_on_noisy_text() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for round in 0..3000 {
            let len = (rng.next() % 700) as usize;
            let src = noisy_wiki(&mut rng, len);
            let mut enc = Vec::new();
            let shorter = encode(&src, &mut enc);
            assert_eq!(
                (shorter, &enc),
                (encode_ref(&src).0, &encode_ref(&src).1),
                "round {round}"
            );
            let mut dec = Vec::new();
            assert!(decode(&enc, &mut dec), "round {round}");
            assert_eq!(dec, src, "round {round}");
            assert!(decodes_to(&enc, &src), "round {round}");
            // Arbitrary bytes as a packed stream: same verdict and same (partial) output.
            let ok = decode(&src, &mut dec);
            assert_eq!(
                (ok, &dec),
                (decode_ref(&src).0, &decode_ref(&src).1),
                "round {round}"
            );
            assert_eq!(decodes_to(&src, &dec), ok, "round {round}");
        }
    }

    #[test]
    fn block_scanner_matches_scalar_loops_at_every_window_offset() {
        let mut extra: Vec<&[u8]> = TOKENS.iter().map(|&(_, t)| t).collect();
        extra.extend_from_slice(&[b"\x01", b"\x1f", b"'''''", b"[[[", b"  <pag", b"htt", b"&q"]);
        for tok in extra {
            for off in 0..140 {
                for tail in [0usize, 1, 2, 3, 70] {
                    let mut src = vec![b'x'; off];
                    src.extend_from_slice(tok);
                    src.extend(std::iter::repeat_n(b'y', tail));
                    // A later token inside a classified window makes the block scanner flush
                    // the bytes before it itself; without it the scalar tail redoes them.
                    src.extend_from_slice(b"&amp;");
                    src.extend(std::iter::repeat_n(b'z', 70));
                    let mut enc = Vec::new();
                    encode(&src, &mut enc);
                    assert_eq!(enc, encode_ref(&src).1, "tok {tok:?} off {off} tail {tail}");
                    let mut dec = Vec::new();
                    assert!(decode(&enc, &mut dec));
                    assert_eq!(dec, src);
                }
            }
        }
        // Packed streams with a token, a valid escape, a truncated escape or a bad escape at
        // every offset, including the last bytes of a window.
        let probes: [&[u8]; 5] = [
            &[TOK_PAGE_TITLE],
            &[0x1C],
            &[ESC, 0x41],
            &[ESC],
            &[ESC, 0x60],
        ];
        for probe in probes {
            for off in 0..140 {
                for tail in [0usize, 1, 70] {
                    let mut packed = vec![b'x'; off];
                    packed.extend_from_slice(probe);
                    packed.extend(std::iter::repeat_n(b'y', tail));
                    packed.push(0x14);
                    packed.extend(std::iter::repeat_n(b'z', 70));
                    let mut dec = Vec::new();
                    let ok = decode(&packed, &mut dec);
                    let want = decode_ref(&packed);
                    assert_eq!(
                        (ok, &dec),
                        (want.0, &want.1),
                        "probe {probe:?} off {off} tail {tail}"
                    );
                    assert_eq!(ok && decodes_to(&packed, &want.1), ok);
                }
            }
        }
    }

    /// The token of every byte, written out so that the lookup table is checked against values
    /// of its own, not against `TOKENS`.
    #[test]
    fn token_lookup_is_exact_for_every_byte() {
        for b in 0u8..=255 {
            let want: Option<&[u8]> = match b {
                0x02 => Some(b"  <page>\n    <title>"),
                0x03 => Some(b"</title>\n    <id>"),
                0x04 => Some(b"</id>\n    <revision>\n      <id>"),
                0x05 => Some(b"</id>\n      <timestamp>"),
                0x06 => Some(b"</timestamp>\n      <contributor>\n        <username>"),
                0x07 => Some(b"</username>\n        <id>"),
                0x08 => Some(b"</id>\n      </contributor>\n      "),
                0x0B => Some(b"[[Category:"),
                0x0C => Some(b"http://"),
                0x0E => Some(b"<minor />\n      "),
                0x0F => Some(b"<comment>"),
                0x10 => Some(b"</comment>\n      "),
                0x11 => Some(b"<text xml:space=\"preserve\">"),
                0x12 => Some(b"</text>\n    </revision>\n  </page>\n"),
                0x13 => Some(b"&quot;"),
                0x14 => Some(b"&amp;"),
                0x15 => Some(b"&lt;"),
                0x16 => Some(b"&gt;"),
                0x17 => Some(b"[["),
                0x18 => Some(b"]]"),
                0x19 => Some(b"{{"),
                0x1A => Some(b"}}"),
                0x1B => Some(b"'''"),
                0x1C => Some(b"''"),
                _ => None,
            };
            assert_eq!(token_bytes(b), want, "byte {b:#04x}");
            assert_eq!(is_token(b), want.is_some(), "byte {b:#04x}");
            // A lone byte decodes to its token, to itself, or is refused as a cut escape.
            let mut dec = Vec::new();
            assert_eq!(decode(&[b], &mut dec), b != ESC, "byte {b:#04x}");
            if b != ESC {
                assert_eq!(dec, want.map_or_else(|| vec![b], <[u8]>::to_vec), "byte {b:#04x}");
            }
        }
    }

    #[test]
    fn wiki_pack_rejects_corrupt_escapes() {
        let mut dec = Vec::new();
        assert!(!decode(&[ESC], &mut dec));
        assert!(!decode(&[ESC, b'\n' ^ 0x40], &mut dec));
        assert!(!decode(&[ESC, 0x20 ^ 0x40], &mut dec));
    }
}
