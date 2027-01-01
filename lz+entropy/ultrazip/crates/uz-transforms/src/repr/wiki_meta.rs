//! Lossless MediaWiki XML Metadata Columnarizer (`wiki_meta.h`, `wiki_iltitle.h`, `wiki_ilgroup.h`).
//! Supports M3, M5 (interlanguage title elision), and M6 (interlanguage link columns).

use super::bounded::{decode_to, stage_limit};
use super::reorder::{self, MatchSink, Sink};
use super::{find_byte, find_byte2, FastBuildHasher, FastMap};

// ============================================================================
// wiki_iltitle
// ============================================================================
pub mod iltitle {
    #[cfg(test)]
    std::thread_local! {
        static TARGET_BYTES_SCANNED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[inline]
    fn is_lower(c: u8) -> bool {
        c.is_ascii_lowercase()
    }

    #[inline]
    fn parse_lang_prefix(p: &[u8], i: usize) -> Option<usize> {
        let n = p.len();
        let mut j = i + 2;
        let mut run = 0usize;
        while j < n && is_lower(p[j]) && run <= 12 {
            j += 1;
            run += 1;
        }
        if !(2..=12).contains(&run) {
            return None;
        }
        while j < n && p[j] == b'-' {
            let mut k = j + 1;
            let mut r = 0usize;
            while k < n && is_lower(p[k]) && r <= 12 {
                k += 1;
                r += 1;
            }
            if !(1..=12).contains(&r) {
                return None;
            }
            j = k;
        }
        if j >= n || p[j] != b':' {
            return None;
        }
        Some(j + 1)
    }

    #[inline]
    fn find_target_end(p: &[u8], from: usize) -> usize {
        let n = p.len();
        let mut j = from;
        while j < n && p[j] != b']' && p[j] != b'\n' && p[j] != b'<' {
            j += 1;
        }
        #[cfg(test)]
        TARGET_BYTES_SCANNED.with(|c| c.set(c.get() + (j - from) + usize::from(j < n)));
        j
    }

    /// Parses an interlanguage link starting at `i` (where `p[i..i+2] == b"[["`), reusing
    /// `next_term` across monotonically increasing candidate starts so repeated malformed
    /// prefixes (`>[[en:>[[en:...`) scan each byte at most once.
    #[inline]
    fn parse_link_with_cache(
        p: &[u8],
        i: usize,
        next_term: &mut Option<usize>,
    ) -> Option<(usize, usize, usize)> {
        let tb = parse_lang_prefix(p, i)?;
        let te = match *next_term {
            Some(t) if t >= tb => t,
            _ => {
                let t = find_target_end(p, tb);
                *next_term = Some(t);
                t
            }
        };
        if te + 2 >= p.len() || p[te] != b']' || p[te + 1] != b']' {
            return None;
        }
        if p[te + 2] != b'\n' && p[te + 2] != b'<' {
            return None;
        }
        Some((tb, te, te + 2))
    }

    pub fn parse_link(p: &[u8], i: usize) -> Option<(usize, usize, usize)> {
        parse_link_with_cache(p, i, &mut None)
    }

    fn pass(p: &[u8], enc: bool, out: &mut Vec<u8>) -> Option<usize> {
        const T_OPEN: &[u8] = b"<title>";
        const T_CLOSE: &[u8] = b"</title>";
        let n = p.len();
        out.clear();
        out.reserve(if enc { n } else { n + n / 64 });
        let mut cb = 0usize;
        let mut ce = 0usize;
        let mut have = false;
        let mut i = 0usize;
        let mut copied = 0usize;
        let mut changed = 0usize;
        let mut next_term = None;

        while let Some(rel) = super::find_byte2(&p[i..], b'<', b'[') {
            i += rel;
            let c = p[i];
            if c == b'<' && i + 7 <= n && &p[i..i + 7] == T_OPEN {
                if let Some(rel) = super::find_byte(&p[i + 7..], b'<') {
                    let e = i + 7 + rel;
                    if e + 8 <= n && &p[e..e + 8] == T_CLOSE {
                        cb = i + 7;
                        ce = e;
                        have = true;
                        i = e + 8;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            if c == b'['
                && i > 0
                && (p[i - 1] == b'\n' || p[i - 1] == b'>')
                && i + 1 < n
                && p[i + 1] == b'['
                && let Some((tb, te, end)) = parse_link_with_cache(p, i, &mut next_term) {
                    if enc {
                        if te == tb {
                            return None;
                        }
                        if have && te - tb == ce - cb && p[tb..te] == p[cb..ce] {
                            out.extend_from_slice(&p[copied..tb]);
                            copied = te;
                            changed += 1;
                        }
                    } else if te == tb && have {
                        out.extend_from_slice(&p[copied..tb]);
                        out.extend_from_slice(&p[cb..ce]);
                        copied = te;
                        changed += 1;
                    }
                    i = end;
                    continue;
                }
            i += 1;
        }
        out.extend_from_slice(&p[copied..n]);
        Some(changed)
    }

    pub fn encode(p: &[u8], out: &mut Vec<u8>) -> bool {
        matches!(pass(p, true, out), Some(c) if c > 0)
    }

    pub fn decode_into<O: super::Sink>(p: &[u8], out: &mut O) -> usize {
        const T_OPEN: &[u8] = b"<title>";
        const T_CLOSE: &[u8] = b"</title>";
        let n = p.len();
        out.reserve_hint(n + n / 64);
        let mut cb = 0usize;
        let mut ce = 0usize;
        let mut have = false;
        let mut i = 0usize;
        let mut copied = 0usize;
        let mut written = 0usize;
        let mut next_term = None;

        while let Some(rel) = super::find_byte2(&p[i..], b'<', b'[') {
            i += rel;
            let c = p[i];
            if c == b'<' && i + 7 <= n && &p[i..i + 7] == T_OPEN {
                if let Some(rel) = super::find_byte(&p[i + 7..], b'<') {
                    let e = i + 7 + rel;
                    if e + 8 <= n && &p[e..e + 8] == T_CLOSE {
                        cb = i + 7;
                        ce = e;
                        have = true;
                        i = e + 8;
                        continue;
                    }
                }
                i += 1;
                continue;
            }
            if c == b'['
                && i > 0
                && (p[i - 1] == b'\n' || p[i - 1] == b'>')
                && i + 1 < n
                && p[i + 1] == b'['
                && let Some((tb, te, end)) = parse_link_with_cache(p, i, &mut next_term) {
                    if te == tb && have {
                        out.push_slice(&p[copied..tb]);
                        written += tb - copied;
                        out.push_slice(&p[cb..ce]);
                        written += ce - cb;
                        copied = te;
                    }
                    i = end;
                    continue;
                }
            i += 1;
        }
        out.push_slice(&p[copied..n]);
        written + (n - copied)
    }

    pub fn decode(p: &[u8], out: &mut Vec<u8>) {
        out.clear();
        let _ = decode_into(p, out);
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn reset_scanned() {
            TARGET_BYTES_SCANNED.with(|c| c.set(0));
        }

        fn take_scanned() -> usize {
            TARGET_BYTES_SCANNED.with(|c| c.replace(0))
        }

        /// Unmodified original `parse_link`, `encode`, and `decode` retained as an exact oracle.
        fn oracle_parse_link(p: &[u8], i: usize) -> Option<(usize, usize, usize)> {
            let n = p.len();
            let mut j = i + 2;
            let mut run = 0usize;
            while j < n && p[j].is_ascii_lowercase() && run <= 12 {
                j += 1;
                run += 1;
            }
            if !(2..=12).contains(&run) {
                return None;
            }
            while j < n && p[j] == b'-' {
                let mut k = j + 1;
                let mut r = 0usize;
                while k < n && p[k].is_ascii_lowercase() && r <= 12 {
                    k += 1;
                    r += 1;
                }
                if !(1..=12).contains(&r) {
                    return None;
                }
                j = k;
            }
            if j >= n || p[j] != b':' {
                return None;
            }
            j += 1;
            let tb = j;
            while j < n && p[j] != b']' && p[j] != b'\n' && p[j] != b'<' {
                j += 1;
            }
            let te = j;
            if j + 2 >= n || p[j] != b']' || p[j + 1] != b']' {
                return None;
            }
            if p[j + 2] != b'\n' && p[j + 2] != b'<' {
                return None;
            }
            Some((tb, te, j + 2))
        }

        fn oracle_pass(p: &[u8], enc: bool, out: &mut Vec<u8>) -> Option<usize> {
            const T_OPEN: &[u8] = b"<title>";
            const T_CLOSE: &[u8] = b"</title>";
            let n = p.len();
            out.clear();
            let mut cb = 0usize;
            let mut ce = 0usize;
            let mut have = false;
            let mut i = 0usize;
            let mut copied = 0usize;
            let mut changed = 0usize;
            while i < n {
                let c = p[i];
                if c == b'<' && i + 7 <= n && &p[i..i + 7] == T_OPEN {
                    if let Some(rel) = p[i + 7..].iter().position(|&b| b == b'<') {
                        let e = i + 7 + rel;
                        if e + 8 <= n && &p[e..e + 8] == T_CLOSE {
                            cb = i + 7;
                            ce = e;
                            have = true;
                            i = e + 8;
                            continue;
                        }
                    }
                    i += 1;
                    continue;
                }
                if c == b'['
                    && i > 0
                    && (p[i - 1] == b'\n' || p[i - 1] == b'>')
                    && i + 1 < n
                    && p[i + 1] == b'['
                    && let Some((tb, te, end)) = oracle_parse_link(p, i)
                {
                    if enc {
                        if te == tb {
                            return None;
                        }
                        if have && te - tb == ce - cb && p[tb..te] == p[cb..ce] {
                            out.extend_from_slice(&p[copied..tb]);
                            copied = te;
                            changed += 1;
                        }
                    } else if te == tb && have {
                        out.extend_from_slice(&p[copied..tb]);
                        out.extend_from_slice(&p[cb..ce]);
                        copied = te;
                        changed += 1;
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            out.extend_from_slice(&p[copied..n]);
            Some(changed)
        }

        #[test]
        fn iltitle_malformed_nested_prefixes_are_linear() {
            let reps = 20_000usize;
            let mut input = b"<title>Foo</title>".to_vec();
            for _ in 0..reps {
                input.extend_from_slice(b">[[en:");
            }

            let mut enc_out = Vec::new();
            reset_scanned();
            let enc_ok = encode(&input, &mut enc_out);
            let enc_scanned = take_scanned();
            assert!(!enc_ok);
            assert!(
                enc_scanned <= input.len(),
                "encode scanned {enc_scanned} target bytes for {} B input (quadratic!)",
                input.len()
            );

            let mut dec_out = Vec::new();
            reset_scanned();
            decode(&input, &mut dec_out);
            let dec_scanned = take_scanned();
            assert_eq!(dec_out, input);
            assert!(
                dec_scanned <= input.len(),
                "decode scanned {dec_scanned} target bytes for {} B input (quadratic!)",
                input.len()
            );

            // Also verify repeated malformed prefixes terminated by `]]x` (invalid follower)
            // followed by a valid elidable link.
            let mut input2 = b"<title>Bar</title>".to_vec();
            for _ in 0..reps {
                input2.extend_from_slice(b">[[zh-min-nan:");
            }
            input2.extend_from_slice(b"]]x\n[[de:Bar]]\n");

            reset_scanned();
            assert!(encode(&input2, &mut enc_out));
            let enc2_scanned = take_scanned();
            assert!(
                enc2_scanned <= input2.len(),
                "encode(]]x) scanned {enc2_scanned} target bytes for {} B input",
                input2.len()
            );
            reset_scanned();
            decode(&enc_out, &mut dec_out);
            let dec2_scanned = take_scanned();
            assert_eq!(dec_out, input2);
            assert!(
                dec2_scanned <= enc_out.len(),
                "decode(]]x) scanned {dec2_scanned} target bytes for {} B input",
                enc_out.len()
            );
        }

        #[test]
        fn iltitle_differential_oracle_all_edge_cases() {
            let cases: &[&[u8]] = &[
                // Nested malformed prefixes before a valid match (candidate 1 succeeds!).
                b"<title>Foo</title>>[[en:>[[fr:Foo]]\n",
                // Nested malformed prefixes ending in invalid follower `]]x`, then valid match.
                b"<title>Foo</title>>[[en:>[[fr:Foo]]x\n[[de:Foo]]\n",
                // Exact target-end boundary: empty target `]]\n` (enc must reject, dec expands).
                b"<title>Foo</title>\n[[en:]]\n",
                b"<title>Foo</title>>[[fr:>[[en:]]\n",
                b"<title>Foo</title>>[[fr:>[[en:]]x\n[[de:Foo]]\n",
                // Every terminator in target: `]`, `\n`, `<`, `\r` (NOT a terminator!), EOF.
                b"<title>A\rB</title>\n[[en:A\rB]]\n",
                b"<title>Foo</title>\n[[en:Foo]]<tag>\n[[fr:Foo]]\n",
                b"<title>Foo</title>\n[[en:Foo]bar]]\n[[fr:Foo]]\n",
                b"<title>Foo</title>\n[[en:Foo<bar]]\n[[fr:Foo]]\n",
                b"<title>Foo</title>\n[[en:Foo\nbar]]\n[[fr:Foo]]\n",
                // EOF right after `]]` (missing follower byte), right after `]`, mid-target, mid-lang.
                b"<title>Foo</title>\n[[en:Foo]]",
                b"<title>Foo</title>\n[[en:Foo]",
                b"<title>Foo</title>\n[[en:Foo",
                b"<title>Foo</title>\n[[en",
                b"<title>Foo</title>\n[[",
                // Hyphenated language codes (valid and invalid segment lengths).
                b"<title>Alpha</title>\n[[zh-min-nan:Alpha]]\n[[a-b:Alpha]]\n[[ab-:Alpha]]\n[[ab-c:Alpha]]\n[[abcdefghijkl:Alpha]]\n[[abcdefghijklm:Alpha]]\n[[ab-abcdefghijkl:Alpha]]\n[[ab-abcdefghijklm:Alpha]]\n",
                // Links before any `<title>`, multiple `<title>` sections, malformed `<title>`.
                b"\n[[en:Before]]\n<title>One<bad>\n[[en:One]]\n<title>Two</title>\n[[en:Two]]<text>[[fr:Two]]</text>\n[[de:Other]]\n[[es:Two]]<",
                // Preceding byte check: only `\n` and `>` qualify.
                b"<title>Foo</title> [[en:Foo]]\n[[fr:Foo]]\n>[[de:Foo]]<\tx[[es:Foo]]\n",
                // Empty target before `<title>` (enc rejects even when `!have`, dec leaves untouched).
                b"\n[[en:]]\n<title>Foo</title>\n[[fr:Foo]]\n",
                // Back-to-back nested `>[[en:` with `<` and `\n` interleaved.
                b"<title>Z</title>>[[en:>[[fr:a<b\n[[de:>[[es:Z]]\n[[it:Z]]<end>",
            ];

            for (idx, &case) in cases.iter().enumerate() {
                let mut got_enc = Vec::new();
                let got_ok = encode(case, &mut got_enc);
                let mut exp_enc = Vec::new();
                let exp_ok = matches!(oracle_pass(case, true, &mut exp_enc), Some(c) if c > 0);
                assert_eq!(got_ok, exp_ok, "encode bool mismatch on case {idx}");
                if got_ok {
                    assert_eq!(got_enc, exp_enc, "encode output mismatch on case {idx}");
                    let mut got_dec = Vec::new();
                    decode(&got_enc, &mut got_dec);
                    assert_eq!(got_dec, case, "encode->decode roundtrip mismatch on case {idx}");
                }

                // Also test raw `decode` directly against oracle_pass(false) (covers empty targets).
                let mut got_dec = Vec::new();
                decode(case, &mut got_dec);
                let mut exp_dec = Vec::new();
                oracle_pass(case, false, &mut exp_dec);
                assert_eq!(got_dec, exp_dec, "decode mismatch on case {idx}");
            }
        }
    }
}

// ============================================================================
// wiki_ilgroup
// ============================================================================
pub mod ilgroup {
    use super::iltitle;
    use super::reorder::{self, find_subslice, Sink};
    use super::{find_byte, FastBuildHasher, FastMap};

    struct Article<'a> {
        title: &'a [u8],
        text: &'a [u8],
        text_off_in_page: usize,
        text_with_next: &'a [u8], // includes the '<' of </text>
    }

    fn parse_article<'a>(page: &'a [u8]) -> Option<Article<'a>> {
        const TITLE_OPEN: &[u8] = b"    <title>";
        const TITLE_CLOSE: &[u8] = b"</title>\n";
        let mut title_begin = reorder::MARKLEN;
        if page.len() < title_begin + TITLE_OPEN.len()
            || &page[title_begin..title_begin + TITLE_OPEN.len()] != TITLE_OPEN
        {
            return None;
        }
        title_begin += TITLE_OPEN.len();
        let title_end = page[title_begin..]
            .iter()
            .position(|&b| b == b'<' || b == b'\n')
            .map(|r| title_begin + r)?;
        if page.len() < title_end + TITLE_CLOSE.len()
            || &page[title_end..title_end + TITLE_CLOSE.len()] != TITLE_CLOSE
        {
            return None;
        }
        let tag_rel = find_subslice(&page[title_end + TITLE_CLOSE.len()..], b"<text")?;
        let tag = title_end + TITLE_CLOSE.len() + tag_rel;
        if page.len() - tag < 6 || (page[tag + 5] != b' ' && page[tag + 5] != b'>') {
            return None;
        }
        let text_begin_rel = page[tag + 5..]
            .iter()
            .position(|&b| b == b'<' || b == b'>')?;
        let text_begin = tag + 5 + text_begin_rel;
        if page[text_begin] != b'>' {
            return None;
        }
        let text_begin = text_begin + 1;
        let text_end_rel = find_subslice(&page[text_begin..], b"</text>")?;
        let text_end = text_begin + text_end_rel;
        Some(Article {
            title: &page[title_begin..title_end],
            text: &page[text_begin..text_end],
            text_off_in_page: text_begin,
            text_with_next: &page[text_begin..text_end + 1],
        })
    }

    fn push_decimal(out: &mut Vec<u8>, mut v: usize) {
        let mut buf = [0u8; 24];
        let mut k = 0;
        loop {
            buf[k] = b'0' + (v % 10) as u8;
            k += 1;
            v /= 10;
            if v == 0 {
                break;
            }
        }
        while k > 0 {
            k -= 1;
            out.push(buf[k]);
        }
    }

    #[inline]
    fn take<'a>(from: &mut &'a [u8], delim: u8) -> Option<&'a [u8]> {
        let pos = find_byte(from, delim)?;
        let val = &from[..pos];
        *from = &from[pos + 1..];
        Some(val)
    }

    fn parse_usize_exact(s: &[u8]) -> Option<usize> {
        if s.is_empty() {
            return None;
        }
        let mut v = 0usize;
        for &b in s {
            if !b.is_ascii_digit() {
                return None;
            }
            v = v.checked_mul(10)?.checked_add((b - b'0') as usize)?;
        }
        Some(v)
    }

    fn take_number(from: &mut &[u8]) -> Option<usize> {
        let digits = take(from, b' ')?;
        parse_usize_exact(digits)
    }

    struct Link<'a> {
        language: &'a [u8],
        target: &'a [u8],
    }

    fn find_block<'a>(
        text: &'a [u8],
        text_with_next: &'a [u8],
        links: &mut Vec<Link<'a>>,
    ) -> Option<(usize, usize)> {
        links.clear();
        let mut first = 0usize;
        let mut last = 0usize;
        let mut next = 0usize;
        while next < text.len() {
            let line = next;
            let nl = find_byte(&text[line..], b'\n').map(|r| line + r);
            let end = nl.unwrap_or(text.len());
            next = match nl {
                Some(p) => p + 1,
                None => end,
            };
            if end - line < 7 || &text[line..line + 2] != b"[[" {
                continue;
            }
            let (tb, te, link_end) = match iltitle::parse_link(text_with_next, line) {
                Some(v) => v,
                None => continue,
            };
            if te == tb || link_end != end {
                continue;
            }
            if links.is_empty() {
                first = line;
            } else if line != last {
                return None;
            }
            last = next;
            links.push(Link {
                language: &text[line + 2..tb - 1],
                target: &text[tb..te],
            });
        }
        if links.is_empty() {
            None
        } else {
            Some((first, last))
        }
    }

    fn insertion(text: &[u8], mut lines: usize) -> Option<usize> {
        let mut offset = text.len();
        while lines > 0 {
            let nl = if offset == 0 {
                None
            } else {
                text[..offset].iter().rposition(|&b| b == b'\n')
            };
            match nl {
                None => {
                    return if lines == 1 { Some(0) } else { None };
                }
                Some(p) => {
                    offset = p;
                    lines -= 1;
                }
            }
        }
        if offset != text.len() {
            offset += 1;
        }
        Some(offset)
    }

    pub fn encode(body: &[u8], text: &mut Vec<u8>, table: &mut Vec<u8>) -> bool {
        let mut page_opt = find_subslice(body, reorder::MARK);
        let mut i = 0usize;
        let mut prev = 0usize;
        let mut copied = 0usize;
        let mut columns: FastMap<&[u8], Vec<&[u8]>> =
            FastMap::with_capacity_and_hasher(128, FastBuildHasher::default());
        let mut links: Vec<Link<'_>> = Vec::with_capacity(64);
        text.clear();
        table.clear();
        text.reserve(body.len());
        table.reserve(body.len() / 16);

        while let Some(page) = page_opt {
            let next_opt = find_subslice(&body[page + reorder::MARKLEN..], reorder::MARK)
                .map(|r| page + reorder::MARKLEN + r);
            let page_end = next_opt.unwrap_or(body.len());
            if let Some(a) = parse_article(&body[page..page_end])
                && let Some((begin, end)) = find_block(a.text, a.text_with_next, &mut links) {
                    let start = page + a.text_off_in_page;
                    text.extend_from_slice(&body[copied..start + begin]);
                    copied = start + end;
                    let after = if end == a.text.len() && a.text[end - 1] != b'\n' {
                        0
                    } else {
                        1 + a.text[end..].iter().filter(|&&b| b == b'\n').count()
                    };
                    push_decimal(table, i - prev);
                    table.push(b' ');
                    push_decimal(table, after);
                    table.push(b' ');
                    prev = i;
                    for (k, link) in links.iter().enumerate() {
                        if k > 0 {
                            table.push(b',');
                        }
                        table.extend_from_slice(link.language);
                        let entry = if link.target == a.title {
                            &[][..]
                        } else {
                            link.target
                        };
                        columns.entry(link.language).or_default().push(entry);
                    }
                    table.push(b'\n');
                }
            page_opt = next_opt;
            i += 1;
        }
        if columns.is_empty() {
            return false;
        }
        text.extend_from_slice(&body[copied..]);
        table.push(b'\n');
        let mut sorted_cols: Vec<(&[u8], Vec<&[u8]>)> = columns.into_iter().collect();
        sorted_cols.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (lang, targets) in &sorted_cols {
            table.extend_from_slice(lang);
            table.push(b' ');
            push_decimal(table, targets.len());
            table.push(b'\n');
            for &t in targets {
                table.extend_from_slice(t);
                table.push(b'\n');
            }
        }
        true
    }

    pub fn decode_into<O: Sink>(text: &[u8], mut table: &[u8], body_size: usize, body: &mut O) -> bool {
        let split = match find_subslice(table, b"\n\n") {
            Some(p) if p > 0 => p,
            _ => return false,
        };
        if text.len() > body_size {
            return false;
        }
        let mut rows = &table[..split + 1];
        table = &table[split + 2..];
        let mut columns: FastMap<&[u8], &[u8]> =
            FastMap::with_capacity_and_hasher(128, FastBuildHasher::default());
        while !table.is_empty() {
            let name = match take(&mut table, b' ') {
                Some(v) if !v.is_empty() => v,
                _ => return false,
            };
            let count = match take(&mut table, b'\n') {
                Some(v) => v,
                None => return false,
            };
            let entries = match parse_usize_exact(count) {
                Some(v) if v > 0 && v <= table.len() => v,
                _ => return false,
            };
            let targets = table;
            for _ in 0..entries {
                let target = match take(&mut table, b'\n') {
                    Some(v) => v,
                    None => return false,
                };
                if target.iter().any(|&b| b == b']' || b == b'<') {
                    return false;
                }
            }
            let col_slice = &targets[..targets.len() - table.len()];
            if columns.insert(name, col_slice).is_some() {
                return false;
            }
        }

        body.reserve_hint(body_size);
        let mut page_opt = find_subslice(text, reorder::MARK);
        let mut cached_next: Option<Option<usize>> = None;
        let mut copied = 0usize;
        let mut extra = body_size - text.len();
        let mut first = true;

        while !rows.is_empty() {
            let mut delta = match take_number(&mut rows) {
                Some(v) => v,
                None => return false,
            };
            if !first && delta == 0 {
                return false;
            }
            let after = match take_number(&mut rows) {
                Some(v) => v,
                None => return false,
            };
            let mut row = match take(&mut rows, b'\n') {
                Some(v) if !v.is_empty() => v,
                _ => return false,
            };
            first = false;
            if delta > 0
                && let Some(np) = cached_next.take() {
                    page_opt = np;
                    delta -= 1;
                }
            while delta > 0 {
                let p = match page_opt {
                    Some(v) => v,
                    None => return false,
                };
                page_opt = find_subslice(&text[p + reorder::MARKLEN..], reorder::MARK)
                    .map(|r| p + reorder::MARKLEN + r);
                delta -= 1;
            }
            let page = match page_opt {
                Some(v) => v,
                None => return false,
            };
            let next_page = match cached_next {
                Some(np) => np,
                None => {
                    let np = find_subslice(&text[page + reorder::MARKLEN..], reorder::MARK)
                        .map(|r| page + reorder::MARKLEN + r);
                    cached_next = Some(np);
                    np
                }
            };
            let next_end = next_page.unwrap_or(text.len());
            let a = match parse_article(&text[page..next_end]) {
                Some(v) => v,
                None => return false,
            };
            let offset = match insertion(a.text, after) {
                Some(v) => v,
                None => return false,
            };
            let at = page + a.text_off_in_page + offset;
            body.push_slice(&text[copied..at]);
            copied = at;

            loop {
                let (language, more) = match take(&mut row, b',') {
                    Some(l) => (l, true),
                    None => (row, false),
                };
                let col_slice = match columns.get_mut(language) {
                    Some(c) => c,
                    None => return false,
                };
                let mut target = match take(col_slice, b'\n') {
                    Some(t) => t,
                    None => return false,
                };
                if target.is_empty() {
                    target = a.title;
                }
                let overhead = 5 + if more || after > 0 { 1 } else { 0 };
                if language.len() > extra
                    || overhead > extra - language.len()
                    || target.len() > extra - language.len() - overhead
                {
                    return false;
                }
                extra -= language.len() + overhead + target.len();
                body.push_slice(b"[[");
                body.push_slice(language);
                body.push_byte(b':');
                body.push_slice(target);
                body.push_slice(b"]]");
                if more || after > 0 {
                    body.push_byte(b'\n');
                }
                if !more {
                    break;
                }
            }
        }
        if columns.values().any(|v| !v.is_empty()) || extra != 0 {
            return false;
        }
        body.push_slice(&text[copied..]);
        true
    }
}

// ============================================================================
// wiki_meta core
// ============================================================================
#[inline]
fn zz_enc(x: i64) -> u64 {
    ((x as u64) << 1) ^ ((x >> 63) as u64)
}

#[inline]
fn zz_dec(u: u64) -> i64 {
    ((u >> 1) ^ (u & 1).wrapping_neg()) as i64
}

#[inline(never)]
fn put_a16(o: &mut Vec<u8>, mut v: u64) {
    while v >= 16 {
        o.push(b'!' + (v & 15) as u8);
        v >>= 4;
    }
    o.push(b'1' + v as u8);
}

#[inline(never)]
fn get_a16(p: &[u8], pos: &mut usize) -> Option<u64> {
    let mut v = 0u64;
    let mut sh = 0u32;
    while *pos < p.len() && sh < 64 {
        let b = p[*pos];
        *pos += 1;
        if (b'!'..=b'0').contains(&b) {
            v |= ((b - b'!') as u64) << sh;
            sh += 4;
        } else if (b'1'..=b'@').contains(&b) {
            v |= ((b - b'1') as u64) << sh;
            return Some(v);
        } else {
            return None;
        }
    }
    None
}

fn parse_i64(s: &[u8]) -> Option<i64> {
    if s.is_empty() || s.len() > 18 {
        return None;
    }
    let mut i = 0;
    let neg = if s[0] == b'-' {
        i = 1;
        if i == s.len() {
            return None;
        }
        true
    } else {
        false
    };
    if s.len() - i > 1 && s[i] == b'0' {
        return None;
    }
    let mut v = 0u64;
    for &b in &s[i..] {
        if !b.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (b - b'0') as u64;
    }
    if neg && v == 0 {
        return None;
    }
    Some(if neg { -(v as i64) } else { v as i64 })
}

#[derive(Default)]
struct ParsedMeta<'a> {
    page_id: i64,
    rev_id: i64,
    ts_val: i64,
    contrib_kind: u8,
    cname: &'a [u8],
    cid: &'a [u8],
    has_minor: bool,
    has_comment: bool,
    comment: &'a [u8],
}

fn parse_std_meta<'a>(p: &'a [u8]) -> Option<ParsedMeta<'a>> {
    let mut pm = ParsedMeta::default();
    let mut pos = 0usize;
    let expect = |pos: &mut usize, lit: &[u8]| -> bool {
        if *pos + lit.len() > p.len() || &p[*pos..*pos + lit.len()] != lit {
            return false;
        }
        *pos += lit.len();
        true
    };
    let read_until = |pos: &mut usize, close: &[u8]| -> Option<&'a [u8]> {
        let rel = reorder::find_subslice(&p[*pos..], close)?;
        let res = &p[*pos..*pos + rel];
        *pos += rel + close.len();
        Some(res)
    };
    if !expect(&mut pos, b"    <id>") {
        return None;
    }
    let s = read_until(&mut pos, b"</id>\n    <revision>\n      <id>")?;
    pm.page_id = parse_i64(s)?;
    let s = read_until(&mut pos, b"</id>\n      <timestamp>")?;
    pm.rev_id = parse_i64(s)?;
    let s = read_until(&mut pos, b"</timestamp>\n      <contributor>")?;
    pm.ts_val = parse_i64(s)?;
    if expect(&mut pos, b"\n        <username>") {
        pm.contrib_kind = 0;
        let cn = read_until(&mut pos, b"</username>\n        <id>")?;
        let ci = read_until(&mut pos, b"</id>\n      </contributor>\n")?;
        if find_byte(cn, b'\n').is_some() || find_byte(ci, b'\n').is_some() {
            return None;
        }
        pm.cname = cn;
        pm.cid = ci;
    } else if expect(&mut pos, b"\n        <ip>") {
        pm.contrib_kind = 1;
        let cn = read_until(&mut pos, b"</ip>\n      </contributor>\n")?;
        if find_byte(cn, b'\n').is_some() {
            return None;
        }
        pm.cname = cn;
    } else {
        return None;
    }
    if expect(&mut pos, b"      <minor />\n") {
        pm.has_minor = true;
    }
    if expect(&mut pos, b"      <comment>") {
        pm.has_comment = true;
        let cm = read_until(&mut pos, b"</comment>\n")?;
        if find_byte(cm, b'\n').is_some() {
            return None;
        }
        pm.comment = cm;
    }
    if !expect(&mut pos, b"      ") {
        return None;
    }
    if pos == p.len() { Some(pm) } else { None }
}

fn emit_std_meta<O: Sink>(pm: &ParsedMeta<'_>, out: &mut O) {
    out.push_slice(b"    <id>");
    reorder::put_decimal(out, pm.page_id);
    out.push_slice(b"</id>\n    <revision>\n      <id>");
    reorder::put_decimal(out, pm.rev_id);
    out.push_slice(b"</id>\n      <timestamp>");
    reorder::put_decimal(out, pm.ts_val);
    out.push_slice(b"</timestamp>\n      <contributor>");
    if pm.contrib_kind == 0 {
        out.push_slice(b"\n        <username>");
        out.push_slice(pm.cname);
        out.push_slice(b"</username>\n        <id>");
        out.push_slice(pm.cid);
        out.push_slice(b"</id>\n      </contributor>\n");
    } else {
        out.push_slice(b"\n        <ip>");
        out.push_slice(pm.cname);
        out.push_slice(b"</ip>\n      </contributor>\n");
    }
    if pm.has_minor {
        out.push_slice(b"      <minor />\n");
    }
    if pm.has_comment {
        out.push_slice(b"      <comment>");
        out.push_slice(pm.comment);
        out.push_slice(b"</comment>\n");
    }
    out.push_slice(b"      ");
}

#[inline]
fn read_line<'a>(buf: &'a [u8], cur: &mut usize) -> Option<&'a [u8]> {
    let rel = find_byte(&buf[*cur..], b'\n')?;
    let res = &buf[*cur..*cur + rel];
    *cur += rel + 1;
    Some(res)
}

fn trailer_body_end(p: &[u8], kind: u8) -> usize {
    let n = p.len();
    if n < 20 || p[n - 16] != b'M' || p[n - 15] != kind {
        return 0;
    }
    let mut v = 0u64;
    for &b in &p[n - 14..n] {
        if !b.is_ascii_digit() {
            return 0;
        }
        v = v * 10 + (b - b'0') as u64;
    }
    if v < (n - 16) as u64 { v as usize } else { 0 }
}

fn put_trailer<O: Sink>(out: &mut O, kind: u8, mut body_end: usize) {
    let mut buf = [b'0'; 16];
    buf[0] = b'M';
    buf[1] = kind;
    let mut i = 15usize;
    while body_end > 0 && i >= 2 {
        buf[i] = b'0' + (body_end % 10) as u8;
        body_end /= 10;
        i -= 1;
    }
    out.push_slice(&buf);
}

fn find_title_end(buf: &[u8], a: usize, b: usize) -> Option<usize> {
    let lim = b.min(a + 2048);
    reorder::find_subslice(&buf[a..lim], b"</title>\n").map(|r| a + r + 9)
}

/// Split coding of the M3 `rev_id` column (`rw = RW_BASE + w`).
///
/// In enwik9, every revision with `rev_id < 17_732_503` (87 813 pages, 36%) is strictly
/// increasing in original page order, while the remaining revisions are not. The encoder
/// picks the largest threshold `T` with that property and writes, in original page order:
/// `a16(T)`, one class byte per standard page (`0` = below `T`, `1` = at or above), the
/// below-`T` revisions as `a16(rev - previous - 1)`, then the at-or-above-`T` revisions as
/// `w` base-32 digit planes. The section is decoded before the page loop because it is
/// indexed by original order, which the decoder gets from the order column.
mod rev_split {
    use super::{get_a16, put_a16};

    pub const RW_BASE: usize = 8;
    pub const MAX_W: usize = 7;

    /// Largest candidate `T` such that every value below `T` is strictly increasing in `revs`.
    fn threshold(revs: &[i64]) -> i64 {
        let mut cand: Vec<i64> = revs.to_vec();
        cand.sort_unstable();
        cand.dedup();
        cand.push(cand[cand.len() - 1] + 1);
        let monotone_below = |t: i64| {
            let mut last = i64::MIN;
            revs.iter().filter(|&&r| r < t).all(|&r| {
                let ok = r > last;
                last = r;
                ok
            })
        };
        // monotone_below(cand[0]) holds (empty set) and the property is downward-closed.
        let (mut lo, mut hi) = (0usize, cand.len());
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if monotone_below(cand[mid]) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        cand[lo]
    }

    /// `orig[k]` is the original index of reordered page `k`; `rev_k[k]` its revision when the
    /// page has standard metadata. Revisions must be in `0..2^35`. Returns `(w, section)`, or
    /// `None` when too few revisions are monotone for the split to pay.
    pub fn encode(orig: &[u32], rev_k: &[Option<i64>]) -> Option<(usize, Vec<u8>)> {
        let mut by_orig = vec![None; orig.len()];
        for (k, &o) in orig.iter().enumerate() {
            by_orig[o as usize] = rev_k[k];
        }
        let revs: Vec<i64> = by_orig.into_iter().flatten().collect();
        if revs.is_empty() {
            return None;
        }
        let t = threshold(&revs);
        let n_low = revs.iter().filter(|&&r| r < t).count();
        // shortcut: fixed 1/8 floor instead of a size estimate; revisit if other dumps matter.
        if n_low * 8 < revs.len() {
            return None;
        }
        let max_high = revs.iter().copied().filter(|&r| r >= t).max().unwrap_or(0) as u64;
        let mut w = 1usize;
        while w < MAX_W && (max_high >> (5 * w)) != 0 {
            w += 1;
        }
        let mut sec = Vec::with_capacity(revs.len() * (w + 2));
        put_a16(&mut sec, t as u64);
        sec.extend(revs.iter().map(|&r| if r < t { b'0' } else { b'1' }));
        let mut prev = -1i64;
        for &r in revs.iter().filter(|&&r| r < t) {
            put_a16(&mut sec, (r - prev - 1) as u64);
            prev = r;
        }
        for j in (0..w).rev() {
            for &r in revs.iter().filter(|&&r| r >= t) {
                sec.push(b'!' + (((r as u64) >> (5 * j)) & 31) as u8);
            }
        }
        Some((w, sec))
    }

    /// Inverse of [`encode`]: returns the revision of every reordered page `k` (0 for pages
    /// without standard metadata), or `None` on malformed input. Never panics.
    pub fn decode(sec: &[u8], w: usize, orig: &[u32], is_std: &[bool]) -> Option<Vec<i64>> {
        let n = orig.len();
        if w == 0 || w > MAX_W || is_std.len() != n {
            return None;
        }
        let mut pos_of = vec![u32::MAX; n];
        for (k, &o) in orig.iter().enumerate() {
            let slot = pos_of.get_mut(o as usize)?;
            if *slot != u32::MAX {
                return None;
            }
            *slot = k as u32;
        }
        let mut p = 0usize;
        let t = i64::try_from(get_a16(sec, &mut p)?).ok()?;
        let n_std = is_std.iter().filter(|&&s| s).count();
        let cls = sec.get(p..p.checked_add(n_std)?)?;
        p += n_std;
        if cls.iter().any(|&c| c != b'0' && c != b'1') {
            return None;
        }
        let n_high = cls.iter().filter(|&&c| c == b'1').count();
        let mut low = Vec::with_capacity(n_std - n_high);
        let mut prev = -1i64;
        for _ in 0..n_std - n_high {
            let d = i64::try_from(get_a16(sec, &mut p)?).ok()?;
            let r = prev.checked_add(1)?.checked_add(d)?;
            if r >= t {
                return None;
            }
            low.push(r);
            prev = r;
        }
        let planes = &sec[p..];
        if planes.len() != n_high.checked_mul(w)? {
            return None;
        }
        let mut out = vec![0i64; n];
        let (mut ci, mut li, mut hi) = (0usize, 0usize, 0usize);
        for &k in &pos_of {
            let k = k as usize;
            if !is_std[k] {
                continue;
            }
            let r = if cls[ci] == b'0' {
                li += 1;
                low[li - 1]
            } else {
                let mut v = 0u64;
                for col in 0..w {
                    let ch = planes[col * n_high + hi];
                    if !(b'!'..=b'@').contains(&ch) {
                        return None;
                    }
                    v = (v << 5) | (ch - b'!') as u64;
                }
                hi += 1;
                let v = v as i64;
                if v < t {
                    return None;
                }
                v
            };
            ci += 1;
            out[k] = r;
        }
        Some(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Reordered pages 0..6, original order given by `orig`; page 4 has no standard metadata.
        fn sample() -> (Vec<u32>, Vec<Option<i64>>) {
            let orig = vec![3, 0, 5, 1, 4, 2];
            // In original order the revisions are 100, 900, 150, -, 200, 1000: T = 900,
            // low class {100, 150, 200}, high class {900, 1000}.
            let by_orig = [Some(100), Some(900), Some(150), None, Some(200), Some(1000)];
            let rev_k = orig.iter().map(|&o| by_orig[o as usize]).collect();
            (orig, rev_k)
        }

        #[test]
        fn threshold_is_largest_monotone_prefix_value() {
            // 100, 900, 150, 200, 1000: below 900 -> 100,150,200 increasing; below 1000 -> 900 then 150 breaks.
            assert_eq!(threshold(&[100, 900, 150, 200, 1000]), 900);
            assert_eq!(threshold(&[1, 2, 3]), 4);
            assert_eq!(threshold(&[3, 2, 1]), 2);
        }

        #[test]
        fn roundtrip_and_split() {
            let (orig, rev_k) = sample();
            let (w, sec) = encode(&orig, &rev_k).expect("split chosen");
            let is_std: Vec<bool> = rev_k.iter().map(Option::is_some).collect();
            let got = decode(&sec, w, &orig, &is_std).expect("decodes");
            let want: Vec<i64> = rev_k.iter().map(|r| r.unwrap_or(0)).collect();
            assert_eq!(got, want);
        }

        #[test]
        fn rejects_malformed_sections() {
            let (orig, rev_k) = sample();
            let (w, sec) = encode(&orig, &rev_k).unwrap();
            let is_std: Vec<bool> = rev_k.iter().map(Option::is_some).collect();
            for cut in 0..sec.len() {
                assert!(decode(&sec[..cut], w, &orig, &is_std).is_none(), "truncated at {cut}");
            }
            let mut bad = sec.clone();
            let last = bad.len() - 1;
            bad[last] = b'~';
            assert!(decode(&bad, w, &orig, &is_std).is_none());
            assert!(decode(&sec, w, &[0, 0, 1, 2, 3, 4], &is_std).is_none(), "not a permutation");
            assert!(decode(&sec, 0, &orig, &is_std).is_none());
        }
    }
}

pub fn encode_from_reordered_m3(ro_in: &[u8], out: &mut Vec<u8>) -> bool {
    if ro_in.len() < reorder::HDR {
        return false;
    }
    let n = reorder::get32(&ro_in[0..4]) as usize;
    let head = reorder::get32(&ro_in[4..8]) as usize;
    let tail = reorder::get32(&ro_in[8..12]) as usize;
    let fields = (ro_in[12] as u64) & 3;
    let Some((order, body_hdr)) = reorder::decode_order(ro_in) else {
        return false;
    };
    let from = body_hdr + head;
    if n < 32 || from + tail >= ro_in.len() {
        return false;
    }
    let to = ro_in.len() - tail;
    let mut start = Vec::with_capacity(n);
    if !reorder::split(ro_in, from, to, &mut start) || start.len() != n {
        return false;
    }

    let cw: usize = if n <= 32768 { 3 } else if n <= 1_048_576 { 4 } else { 5 };
    let mut sec_order = Vec::with_capacity(n * cw);
    for j in (0..cw).rev() {
        for &o in &order {
            sec_order.push(b'!' + ((o >> (5 * j)) & 31) as u8);
        }
    }

    let mut sec_flags = vec![b'!'; n];
    let mut sec_pid = Vec::with_capacity(n * 4);
    let mut sec_rev = Vec::new();
    let mut sec_ts = Vec::with_capacity(n * 4);
    let mut sec_cname = Vec::with_capacity(n * 12);
    let mut sec_cid = Vec::with_capacity(n * 4);
    let mut sec_comment = Vec::with_capacity(n * 16);
    let mut sec_raw = Vec::new();
    let mut ms = vec![0usize; n];
    let mut me = vec![0usize; n];
    let mut revs: Vec<i64> = Vec::with_capacity(n);
    let mut rev_k: Vec<Option<i64>> = vec![None; n];
    let mut rev_all_u35 = true;
    let mut max_rev = 0u64;
    let mut user_to_id: FastMap<&[u8], &[u8]> =
        FastMap::with_capacity_and_hasher(n / 4 + 16, FastBuildHasher::default());
    let mut n_std = 0usize;

    for k in 0..n {
        let a = start[k];
        let b = if k + 1 < n { start[k + 1] } else { to };
        let lim = b.min(a + 2048);
        let t_end = reorder::find_subslice(&ro_in[a..lim], b"</title>\n").map(|r| a + r + 9);
        let tx_beg = t_end.and_then(|te| reorder::find_subslice(&ro_in[te..lim], b"<text").map(|r| te + r));
        if let (Some(te), Some(tb)) = (t_end, tx_beg)
            && tb > te {
                ms[k] = te;
                me[k] = tb;
                if let Some(pm) = parse_std_meta(&ro_in[te..tb]) {
                    let mut mchk = MatchSink::new(&ro_in[te..tb]);
                    emit_std_meta(&pm, &mut mchk);
                    if mchk.matched() {
                        n_std += 1;
                        let mut fl = 1u8;
                        if pm.contrib_kind == 1 {
                            fl |= 2;
                        }
                        if pm.has_minor {
                            fl |= 4;
                        }
                        if pm.has_comment {
                            fl |= 8;
                        }
                        put_a16(&mut sec_pid, zz_enc(pm.page_id));
                        if pm.rev_id < 0 || pm.rev_id >= (1i64 << 35) {
                            rev_all_u35 = false;
                        } else if (pm.rev_id as u64) > max_rev {
                            max_rev = pm.rev_id as u64;
                        }
                        revs.push(pm.rev_id);
                        rev_k[k] = Some(pm.rev_id);
                        put_a16(&mut sec_ts, zz_enc(pm.ts_val));
                        sec_cname.extend_from_slice(pm.cname);
                        sec_cname.push(b'\n');
                        if pm.contrib_kind == 0 {
                            let need = match user_to_id.get(pm.cname) {
                                Some(&existing) => existing != pm.cid,
                                None => true,
                            };
                            if need {
                                fl |= 16;
                                user_to_id.insert(pm.cname, pm.cid);
                                sec_cid.extend_from_slice(pm.cid);
                                sec_cid.push(b'\n');
                            }
                        }
                        if pm.has_comment {
                            sec_comment.extend_from_slice(pm.comment);
                            sec_comment.push(b'\n');
                        }
                        sec_flags[k] = b'!' + fl;
                        continue;
                    }
                }
                put_a16(&mut sec_raw, (tb - te) as u64);
                sec_raw.extend_from_slice(&ro_in[te..tb]);
                continue;
            }
        put_a16(&mut sec_raw, 0);
    }
    if n_std * 100 < n * 70 {
        return false;
    }

    let mut rw = 0usize;
    let split = if rev_all_u35 { rev_split::encode(&order, &rev_k) } else { None };
    if let Some((w, sec)) = split {
        rw = rev_split::RW_BASE + w;
        sec_rev = sec;
    } else if rev_all_u35 && !revs.is_empty() {
        rw = 1;
        while rw < 7 && (max_rev >> (5 * rw)) != 0 {
            rw += 1;
        }
        sec_rev.reserve(revs.len() * rw);
        for j in (0..rw).rev() {
            for &rv in &revs {
                sec_rev.push(b'!' + (((rv as u64) >> (5 * j)) & 31) as u8);
            }
        }
    } else {
        let mut prev_rev = 0i64;
        for &rv in &revs {
            put_a16(&mut sec_rev, zz_enc(rv - prev_rev));
            prev_rev = rv;
        }
    }

    out.clear();
    out.reserve(ro_in.len() + 128);
    out.extend_from_slice(&ro_in[body_hdr..from]);
    for k in 0..n {
        let a = start[k];
        let b = if k + 1 < n { start[k + 1] } else { to };
        if me[k] > ms[k] {
            out.extend_from_slice(&ro_in[a..ms[k]]);
            out.extend_from_slice(&ro_in[me[k]..b]);
        } else {
            out.extend_from_slice(&ro_in[a..b]);
        }
    }
    out.extend_from_slice(&ro_in[to..]);

    let body_end = out.len();
    put_a16(out, n as u64);
    put_a16(out, head as u64);
    put_a16(out, tail as u64);
    put_a16(out, fields);
    put_a16(out, rw as u64);
    let secs: [&[u8]; 9] = [
        &sec_comment,
        &sec_cname,
        &sec_cid,
        &sec_raw,
        &sec_flags,
        &sec_pid,
        &sec_ts,
        &sec_rev,
        &sec_order,
    ];
    for s in &secs {
        put_a16(out, s.len() as u64);
    }
    for s in &secs {
        out.extend_from_slice(s);
    }
    put_trailer(out, b'3', body_end);
    true
}

pub fn decode_to_reordered_m3_into<O: Sink>(p: &[u8], ro_out: &mut O) -> bool {
    let nbytes = p.len();
    let body_end = trailer_body_end(p, b'3');
    if body_end == 0 {
        return false;
    }
    let tail_slice = &p[..nbytes - 16];
    let mut pos = body_end;
    let n64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    let head64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    let tail64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    let fields64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    let rw64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    if !(1..(1u64 << 24)).contains(&n64)
        || fields64 > 3
        || rw64 > (rev_split::RW_BASE + rev_split::MAX_W) as u64
        || rw64 == rev_split::RW_BASE as u64
        || head64 > body_end as u64
        || tail64 > body_end as u64
    {
        return false;
    }
    let n = n64 as usize;
    let head = head64 as usize;
    let tail = tail64 as usize;
    let rw = rw64 as usize;
    let mut sl = [0usize; 9];
    for s in &mut sl {
        let v = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
        if v > tail_slice.len() as u64 {
            return false;
        }
        *s = v as usize;
    }
    let mut sp: [&[u8]; 9] = [&[]; 9];
    for i in 0..9 {
        if sl[i] > tail_slice.len() - pos {
            return false;
        }
        sp[i] = &tail_slice[pos..pos + sl[i]];
        pos += sl[i];
    }
    if pos != tail_slice.len() {
        return false;
    }

    let cw: usize = if n <= 32768 { 3 } else if n <= 1_048_576 { 4 } else { 5 };
    if sl[8] != n * cw || sl[4] != n || head > body_end || tail >= body_end - head {
        return false;
    }

    let mut n_std = 0usize;
    for &b in sp[4] {
        if !(b'!'..=b'@').contains(&b) {
            return false;
        }
        if ((b - b'!') & 1) != 0 {
            n_std += 1;
        }
    }
    let split_mode = rw > rev_split::RW_BASE;
    if rw > 0 && !split_mode && sl[7] != n_std * rw {
        return false;
    }

    let body = &p[..body_end];
    let from = head;
    let to = body_end - tail;
    let mut start = Vec::with_capacity(n);
    if !reorder::split(body, from, to, &mut start) || start.len() != n {
        return false;
    }

    let mut p_cm = 0usize;
    let mut p_cn = 0usize;
    let mut p_ci = 0usize;
    let mut p_rw = 0usize;
    let mut p_pid = 0usize;
    let mut p_ts = 0usize;
    let mut p_rev = 0usize;
    let mut std_idx = 0usize;
    let mut user_to_id: FastMap<&[u8], &[u8]> =
        FastMap::with_capacity_and_hasher(n / 4 + 16, FastBuildHasher::default());
    let mut prev_rev = 0i64;

    let mut orig = Vec::with_capacity(n);
    for k in 0..n {
        let mut o = 0u32;
        for col in 0..cw {
            let ch = sp[8][col * n + k];
            if !(b'!'..=b'@').contains(&ch) {
                return false;
            }
            o = (o << 5) | (ch - b'!') as u32;
        }
        orig.push(o);
    }
    let split_revs = if split_mode {
        let is_std: Vec<bool> = sp[4].iter().map(|&b| ((b - b'!') & 1) != 0).collect();
        match rev_split::decode(sp[7], rw - rev_split::RW_BASE, &orig, &is_std) {
            Some(v) => v,
            None => return false,
        }
    } else {
        Vec::new()
    };

    let iw = reorder::index_bytes(n as u32);
    ro_out.reserve_hint(body_end + reorder::HDR + n * (iw + 256));
    ro_out.push_slice(&(n as u32).to_le_bytes());
    ro_out.push_slice(&(head as u32).to_le_bytes());
    ro_out.push_slice(&(tail as u32).to_le_bytes());
    ro_out.push_byte(fields64 as u8);
    for &o in &orig {
        for b in 0..iw {
            ro_out.push_byte((o >> (8 * b)) as u8);
        }
    }
    ro_out.push_slice(&body[..from]);
    for k in 0..n {
        let a = start[k];
        let b = if k + 1 < n { start[k + 1] } else { to };
        let fl = sp[4][k] - b'!';
        if (fl & 1) != 0 {
            let t_end = match find_title_end(body, a, b) {
                Some(v) => v,
                None => return false,
            };
            let mut pm = ParsedMeta::default();
            let u = match get_a16(sp[5], &mut p_pid) { Some(v) => v, None => return false };
            pm.page_id = zz_dec(u);
            if split_mode {
                pm.rev_id = split_revs[k];
            } else if rw > 0 {
                let mut rv = 0u64;
                for col in 0..rw {
                    let ch = sp[7][col * n_std + std_idx];
                    if !(b'!'..=b'@').contains(&ch) {
                        return false;
                    }
                    rv = (rv << 5) | (ch - b'!') as u64;
                }
                pm.rev_id = rv as i64;
            } else {
                let u = match get_a16(sp[7], &mut p_rev) { Some(v) => v, None => return false };
                prev_rev = prev_rev.wrapping_add(zz_dec(u));
                pm.rev_id = prev_rev;
            }
            std_idx += 1;
            let u = match get_a16(sp[6], &mut p_ts) { Some(v) => v, None => return false };
            pm.ts_val = zz_dec(u);
            pm.contrib_kind = if (fl & 2) != 0 { 1 } else { 0 };
            pm.has_minor = (fl & 4) != 0;
            pm.has_comment = (fl & 8) != 0;
            pm.cname = match read_line(sp[1], &mut p_cn) { Some(v) => v, None => return false };
            if pm.contrib_kind == 0 {
                if (fl & 16) != 0 {
                    pm.cid = match read_line(sp[2], &mut p_ci) { Some(v) => v, None => return false };
                    user_to_id.insert(pm.cname, pm.cid);
                } else {
                    pm.cid = match user_to_id.get(pm.cname) { Some(&v) => v, None => return false };
                }
            }
            if pm.has_comment {
                pm.comment = match read_line(sp[0], &mut p_cm) { Some(v) => v, None => return false };
            }
            ro_out.push_slice(&body[a..t_end]);
            emit_std_meta(&pm, ro_out);
            ro_out.push_slice(&body[t_end..b]);
        } else {
            let rl64 = match get_a16(sp[3], &mut p_rw) { Some(v) => v, None => return false };
            if rl64 > (sl[3] - p_rw) as u64 {
                return false;
            }
            let rl = rl64 as usize;
            if rl > 0 {
                let t_end = match find_title_end(body, a, b) {
                    Some(v) => v,
                    None => return false,
                };
                ro_out.push_slice(&body[a..t_end]);
                ro_out.push_slice(&sp[3][p_rw..p_rw + rl]);
                ro_out.push_slice(&body[t_end..b]);
                p_rw += rl;
            } else {
                ro_out.push_slice(&body[a..b]);
            }
        }
    }
    ro_out.push_slice(&body[to..]);
    true
}

/// [`decode_to_reordered_m3_into`] for at most `max` bytes.
pub fn decode_to_reordered_m3(p: &[u8], ro_out: &mut Vec<u8>, max: usize) -> bool {
    decode_to(ro_out, max, |out| decode_to_reordered_m3_into(p, out))
}

pub fn encode_m5_from_m3(m3: &[u8], out: &mut Vec<u8>) -> bool {
    let be = trailer_body_end(m3, b'3');
    if be == 0 {
        return false;
    }
    out.clear();
    out.reserve(m3.len() + 64);
    if !iltitle::encode(&m3[..be], out) {
        return false;
    }
    let nb = out.len();
    out.extend_from_slice(&m3[be..m3.len() - 16]);
    put_trailer(out, b'5', nb);
    true
}

pub fn m5_to_m3_into<O: Sink>(p: &[u8], m3: &mut O) -> bool {
    let be = trailer_body_end(p, b'5');
    if be == 0 {
        return false;
    }
    let nb = iltitle::decode_into(&p[..be], m3);
    m3.push_slice(&p[be..p.len() - 16]);
    put_trailer(m3, b'3', nb);
    true
}

/// [`m5_to_m3_into`] for at most `max` bytes.
pub fn m5_to_m3(p: &[u8], m3: &mut Vec<u8>, max: usize) -> bool {
    decode_to(m3, max, |out| m5_to_m3_into(p, out))
}

pub fn encode_m6_from_m3(m3: &[u8], out: &mut Vec<u8>) -> bool {
    let be = trailer_body_end(m3, b'3');
    if be == 0 {
        return false;
    }
    let mut links = Vec::new();
    out.clear();
    out.reserve(m3.len() + 64);
    if !ilgroup::encode(&m3[..be], out, &mut links) {
        return false;
    }
    let nb = out.len();
    put_a16(out, be as u64);
    put_a16(out, links.len() as u64);
    out.extend_from_slice(&links);
    out.extend_from_slice(&m3[be..m3.len() - 16]);
    put_trailer(out, b'6', nb);
    true
}

pub fn m6_to_m3_into<O: Sink>(p: &[u8], m3: &mut O) -> bool {
    let be = trailer_body_end(p, b'6');
    if be == 0 {
        return false;
    }
    let limit = p.len() - 16;
    let tail_slice = &p[..limit];
    let mut pos = be;
    let body_size64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    let link_size64 = match get_a16(tail_slice, &mut pos) { Some(v) => v, None => return false };
    if link_size64 >= (limit - pos) as u64 {
        return false;
    }
    let Ok(body_size) = usize::try_from(body_size64) else {
        return false;
    };
    if body_size > m3.limit() {
        return false;
    }
    let link_size = link_size64 as usize;
    m3.reserve_hint(
        body_size
            .saturating_add(limit - (pos + link_size))
            .saturating_add(16),
    );
    if !ilgroup::decode_into(&p[..be], &p[pos..pos + link_size], body_size, m3) {
        return false;
    }
    m3.push_slice(&p[pos + link_size..limit]);
    put_trailer(m3, b'3', body_size);
    true
}

/// [`m6_to_m3_into`] for at most `max` bytes.
pub fn m6_to_m3(p: &[u8], m3: &mut Vec<u8>, max: usize) -> bool {
    decode_to(m3, max, |out| m6_to_m3_into(p, out))
}

pub fn layout_of(p: &[u8]) -> u8 {
    let n = p.len();
    if n >= 20 && p[n - 16] == b'M' && matches!(p[n - 15], b'6' | b'5' | b'3') {
        return p[n - 15];
    }
    0
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    let max = stage_limit(max_out);
    let mut ro = Vec::new();
    let ok = match layout_of(p) {
        b'6' => {
            let mut m3 = Vec::new();
            m6_to_m3(p, &mut m3, max) && decode_to_reordered_m3(&m3, &mut ro, max)
        }
        b'5' => {
            let mut m3 = Vec::new();
            m5_to_m3(p, &mut m3, max) && decode_to_reordered_m3(&m3, &mut ro, max)
        }
        b'3' => decode_to_reordered_m3(p, &mut ro, max),
        _ => false,
    };
    if !ok {
        return false;
    }
    reorder::decode_bounded(&ro, out, max_out)
}

/// Owned low-RSS decode: drops each intermediate stage (`M6`/`M5` -> `M3` -> `reorder` -> `out`)
/// immediately after the next stage is constructed.
pub fn decode_owned(data: Vec<u8>) -> uz_kernels::Result<Vec<u8>> {
    decode_owned_bounded(data, usize::MAX)
}

/// [`decode_owned`] for at most `max_out` bytes: a stream that gives more is refused.
pub fn decode_owned_bounded(data: Vec<u8>, max_out: usize) -> uz_kernels::Result<Vec<u8>> {
    let max = stage_limit(max_out);
    let mut ro = Vec::new();
    let ok = match layout_of(&data) {
        b'6' => {
            let mut m3 = Vec::new();
            let ok1 = m6_to_m3(&data, &mut m3, max);
            drop(data);
            ok1 && decode_to_reordered_m3(&m3, &mut ro, max)
        }
        b'5' => {
            let mut m3 = Vec::new();
            let ok1 = m5_to_m3(&data, &mut m3, max);
            drop(data);
            ok1 && decode_to_reordered_m3(&m3, &mut ro, max)
        }
        b'3' => {
            let ok = decode_to_reordered_m3(&data, &mut ro, max);
            drop(data);
            ok
        }
        _ => false,
    };
    if !ok {
        return Err(uz_kernels::Error::CorruptStream("wiki_meta decode failed".into()));
    }
    let mut out = Vec::new();
    if reorder::decode_bounded(&ro, &mut out, max_out) {
        drop(ro);
        Ok(out)
    } else {
        Err(uz_kernels::Error::CorruptStream(
            "wiki_meta reorder decode failed".into(),
        ))
    }
}

pub fn m3_gives(m3: &[u8], ro: &[u8]) -> bool {
    if layout_of(m3) != b'3' {
        return false;
    }
    if ro.len() >= reorder::HDR && (ro[12] & 4) != 0 {
        let Some((want_order, ro_hdr_len)) = reorder::decode_order(ro) else {
            return false;
        };
        struct M3CompactRoMatcher<'a> {
            want_prefix12: &'a [u8],
            want_field_byte: u8,
            want_order: &'a [u32],
            iw: usize,
            want_tail: &'a [u8],
            pos: usize,
            tail_pos: usize,
            cur_o: u32,
            ok: bool,
        }
        impl M3CompactRoMatcher<'_> {
            #[inline]
            fn feed_hdr_byte(&mut self, byte: u8) {
                if !self.ok {
                    return;
                }
                if self.pos < 12 {
                    if byte != self.want_prefix12[self.pos] {
                        self.ok = false;
                    }
                    self.pos += 1;
                } else if self.pos == 12 {
                    if byte != self.want_field_byte {
                        self.ok = false;
                    }
                    self.pos += 1;
                } else {
                    let rel = self.pos - reorder::HDR;
                    let k = rel / self.iw;
                    let bidx = rel % self.iw;
                    self.cur_o |= (byte as u32) << (8 * bidx);
                    self.pos += 1;
                    if bidx + 1 == self.iw {
                        if k >= self.want_order.len() || self.cur_o != self.want_order[k] {
                            self.ok = false;
                        }
                        self.cur_o = 0;
                    }
                }
            }
        }
        impl Sink for M3CompactRoMatcher<'_> {
            fn reserve_hint(&mut self, _cap: usize) {}
            fn push_byte(&mut self, b: u8) {
                if !self.ok {
                    return;
                }
                let hdr_end = reorder::HDR + self.want_order.len() * self.iw;
                if self.pos < hdr_end {
                    self.feed_hdr_byte(b);
                } else if self.tail_pos < self.want_tail.len() && self.want_tail[self.tail_pos] == b {
                    self.tail_pos += 1;
                } else {
                    self.ok = false;
                }
            }
            fn push_slice(&mut self, s: &[u8]) {
                if !self.ok || s.is_empty() {
                    return;
                }
                let hdr_end = reorder::HDR + self.want_order.len() * self.iw;
                let mut i = 0usize;
                while self.pos < hdr_end && i < s.len() {
                    self.feed_hdr_byte(s[i]);
                    if !self.ok {
                        return;
                    }
                    i += 1;
                }
                if i < s.len() {
                    let rem = &s[i..];
                    let end = self.tail_pos.saturating_add(rem.len());
                    if end > self.want_tail.len() || &self.want_tail[self.tail_pos..end] != rem {
                        self.ok = false;
                    } else {
                        self.tail_pos = end;
                    }
                }
            }
        }
        let iw = reorder::index_bytes(want_order.len() as u32);
        let mut m = M3CompactRoMatcher {
            want_prefix12: &ro[0..12],
            want_field_byte: ro[12] & 3,
            want_order: &want_order,
            iw,
            want_tail: &ro[ro_hdr_len..],
            pos: 0,
            tail_pos: 0,
            cur_o: 0,
            ok: true,
        };
        return decode_to_reordered_m3_into(m3, &mut m)
            && m.ok
            && m.pos == reorder::HDR + want_order.len() * iw
            && m.tail_pos == m.want_tail.len();
    }
    let mut m = MatchSink::new(ro);
    decode_to_reordered_m3_into(m3, &mut m) && m.matched()
}

pub fn links_layout_gives(lay: &[u8], m3: &[u8]) -> bool {
    let kind = layout_of(lay);
    if kind == b'6' {
        let mut m = MatchSink::new(m3);
        return m6_to_m3_into(lay, &mut m) && m.matched();
    }
    if kind == b'5' {
        let mut m = MatchSink::new(m3);
        return m5_to_m3_into(lay, &mut m) && m.matched();
    }
    false
}


/// Where the logical columns of an `M3` metadata layout start inside the transformed bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct M3Columns {
    /// End of the article body region (it starts at offset 0).
    pub body_end: usize,
    /// `(column id, start offset)` for every non-empty column. Column 0 is the body and the
    /// nine metadata sections follow as columns 1 to 9, in storage order.
    pub columns: Vec<(u8, usize)>,
}

/// Reads the `M3` trailer and returns the column start offsets, or `None` when `p` is not a
/// well-formed `M3` layout. Never panics on malformed input.
pub fn m3_columns(p: &[u8]) -> Option<M3Columns> {
    let body_end = trailer_body_end(p, b'3');
    if body_end == 0 {
        return None;
    }
    let tail_slice = &p[..p.len() - 16];
    let mut pos = body_end;
    for _ in 0..5 {
        get_a16(tail_slice, &mut pos)?;
    }
    let mut lens = [0usize; 9];
    for len in &mut lens {
        let v = get_a16(tail_slice, &mut pos)?;
        if v > tail_slice.len() as u64 {
            return None;
        }
        *len = v as usize;
    }
    let mut columns = vec![(0u8, 0usize)];
    let mut off = pos;
    for (i, &len) in lens.iter().enumerate() {
        let end = off.checked_add(len)?;
        if end > tail_slice.len() {
            return None;
        }
        if len > 0 {
            columns.push((i as u8 + 1, off));
        }
        off = end;
    }
    Some(M3Columns { body_end, columns })
}

#[cfg(test)]
mod m3_columns_tests {
    use super::*;

    fn synthetic_m3(section_lens: [usize; 9]) -> Vec<u8> {
        let body = b"  <page>\n    <title>A</title>\n";
        let mut p = body.to_vec();
        for v in [3u64, 1, 1, 2, 0] {
            put_a16(&mut p, v);
        }
        for len in section_lens {
            put_a16(&mut p, len as u64);
        }
        for len in section_lens {
            p.extend(std::iter::repeat_n(b'x', len));
        }
        let mut trailer = [b'0'; 16];
        trailer[0] = b'M';
        trailer[1] = b'3';
        let digits = body.len().to_string();
        let start = 16 - digits.len();
        trailer[start..].copy_from_slice(digits.as_bytes());
        p.extend_from_slice(&trailer);
        p
    }

    #[test]
    fn finds_non_empty_sections() {
        let p = synthetic_m3([4, 0, 3, 0, 0, 5, 0, 0, 1]);
        let cols = m3_columns(&p).expect("valid M3");
        let ids: Vec<u8> = cols.columns.iter().map(|c| c.0).collect();
        assert_eq!(ids, vec![0, 1, 3, 6, 9]);
        let offs: Vec<usize> = cols.columns.iter().map(|c| c.1).collect();
        assert!(offs.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(offs[2] - offs[1], 4);
        assert_eq!(offs[3] - offs[2], 3);
    }

    #[test]
    fn rejects_garbage_and_truncation() {
        assert!(m3_columns(b"not an m3 layout at all").is_none());
        let p = synthetic_m3([4, 0, 3, 0, 0, 5, 0, 0, 1]);
        for cut in 0..p.len() {
            let _ = m3_columns(&p[..cut]);
        }
    }
}