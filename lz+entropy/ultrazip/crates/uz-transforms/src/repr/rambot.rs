//! Lossless prediction of derived numbers in Rambot (US Census) MediaWiki articles (`rambot`).
//! Inspired by Hutter Prize `enwik9` Rambot preprocessors (`paq8hp`, `phda9`, `StarLIT`, `cmix`, `fx2`).
//!
//! About 36 000 enwik9 articles were generated from census tables, and several printed numbers
//! follow from numbers printed earlier in the same sentence:
//!
//! * `<A> km&amp;sup2; (<B> mi&amp;sup2;)`: `B = R(A / 2.589988110336)`, also with the
//!   `[[...|km&amp;sup2;]]` link form.
//! * `<D>/km&amp;sup2; (<E>/mi&amp;sup2;)`: `E = R(D * 2.589988110336)`; for the housing
//!   density sentence, `E = R(E_pop * housing / population)` instead.
//! * `... of it is land and <W> km&amp;sup2;`: `W = total - land`.
//! * `<H> housing units at an average density of <X>/km&amp;sup2;`:
//!   `X = R(D_pop * H / population)`.
//! * `located at <DMS lat>, <DMS lon> (<lat>, <lon>)`: the DMS pair is rebuilt from the
//!   decimal pair that follows it.
//!
//! `R` rounds half away from zero to the operand's number of decimals. Every rule decides
//! whether it applies from the text before the anchor only (plus, for DMS, the untouched
//! decimal pair after the marker), so the decoder reaches the same decision on the bytes it
//! has already rebuilt. At an applicable anchor the encoder writes `MARK` plus a class byte
//! (`0` exact, `1` one unit above in the last digit, `2` one below, `a..p` DMS layouts) or,
//! when the original text itself starts with `MARK`, `MARK L` before the literal text.
//! Anything else is copied unchanged. `encode` checks its own output with `decode`.

use super::reorder::find_subslice;

/// Marker byte. WRT (`c_wrt`) uses bytes below 32 as controls and 128.. as word codes, so DEL
/// passes through it unchanged.
pub const MARK: u8 = 0x7F;
const ESC: u8 = b'L';

/// Below this many replacements the transform is not worth a stream id.
#[cfg(feature = "encode")]
const MIN_HITS: usize = 64;

const KM: &[u8] = b"km&amp;sup2;";
const LAND: &[u8] = b"of it is land and ";
const HOUSING: &[u8] = b" housing units at an average density of ";
const LOCATED: &[u8] = b"located at ";
const NEEDLES: [&[u8]; 4] = [KM, LAND, HOUSING, LOCATED];

const POP_DENSITY: &[u8] = b"[[population density]] is ";
const PEOPLE: &[u8] = b" people";
const TOTAL_AREA: &[u8] = b"total area of ";
/// km² per mi², times 10^12.
const KM2_PER_MI2_E12: i128 = 2_589_988_110_336;
const E12: i128 = 1_000_000_000_000;
const MAX_DIGITS: usize = 18;

/// Replacement counts per rule, for measurement.
#[cfg(feature = "encode")]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub area: [usize; 2],
    pub density: [usize; 2],
    pub water: [usize; 2],
    pub housing: [usize; 2],
    pub dms: [usize; 2],
}

#[cfg(feature = "encode")]
impl Stats {
    /// Total replacements (index 0 of each pair counts hits, index 1 misses).
    pub fn hits(&self) -> usize {
        self.area[0] + self.density[0] + self.water[0] + self.housing[0] + self.dms[0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Num {
    /// Value times 10^dec.
    mant: i128,
    dec: u32,
}

#[inline]
fn pow10(d: u32) -> i128 {
    10i128.pow(d)
}

/// Rounds `n / d` half away from zero; `d > 0`.
#[inline]
fn div_round(n: i128, d: i128) -> i128 {
    if n >= 0 { (2 * n + d) / (2 * d) } else { -((-2 * n + d) / (2 * d)) }
}

/// Parses an unsigned decimal at `i`: `digits(,ddd)*(.digits)?`, commas only after a 1-3
/// digit head. Returns the value and the end offset.
fn num_after(b: &[u8], i: usize) -> Option<(Num, usize)> {
    let mut j = i;
    let mut mant = 0i128;
    let mut digits = 0usize;
    while j < b.len() && b[j].is_ascii_digit() {
        if digits == MAX_DIGITS {
            return None;
        }
        mant = mant * 10 + (b[j] - b'0') as i128;
        j += 1;
        digits += 1;
    }
    if digits == 0 {
        return None;
    }
    if digits <= 3 {
        while j + 3 < b.len()
            && b[j] == b','
            && b[j + 1..j + 4].iter().all(u8::is_ascii_digit)
            && !b.get(j + 4).is_some_and(u8::is_ascii_digit)
        {
            if digits + 3 > MAX_DIGITS {
                return None;
            }
            for &c in &b[j + 1..j + 4] {
                mant = mant * 10 + (c - b'0') as i128;
            }
            digits += 3;
            j += 4;
        }
    }
    let mut dec = 0u32;
    if j + 1 < b.len() && b[j] == b'.' && b[j + 1].is_ascii_digit() {
        j += 1;
        while j < b.len() && b[j].is_ascii_digit() {
            if digits + dec as usize == MAX_DIGITS {
                return None;
            }
            mant = mant * 10 + (b[j] - b'0') as i128;
            j += 1;
            dec += 1;
        }
    }
    Some((Num { mant, dec }, j))
}

/// Signed variant without thousands separators, for decimal coordinates.
fn signed_after(b: &[u8], i: usize) -> Option<(Num, usize)> {
    let neg = b.get(i) == Some(&b'-');
    let s = i + neg as usize;
    let (n, e) = num_after(b, s)?;
    if b[s..e].contains(&b',') {
        return None;
    }
    Some((Num { mant: if neg { -n.mant } else { n.mant }, dec: n.dec }, e))
}

/// The number that ends exactly at `end`.
fn num_before(b: &[u8], end: usize) -> Option<Num> {
    let mut s = end;
    while s > 0 && end - s < 32 && matches!(b[s - 1], b'0'..=b'9' | b',' | b'.') {
        s -= 1;
    }
    while s < end && !b[s].is_ascii_digit() {
        s += 1;
    }
    match num_after(b, s) {
        Some((n, e)) if e == end => Some(n),
        _ => None,
    }
}

fn rfind(hay: &[u8], needle: &[u8], window: usize) -> Option<usize> {
    let lo = hay.len().saturating_sub(window);
    hay[lo..].windows(needle.len()).rposition(|w| w == needle).map(|p| lo + p)
}

fn fmt_num(out: &mut Vec<u8>, mant: i128, dec: u32) {
    if mant < 0 {
        out.push(b'-');
    }
    let a = mant.unsigned_abs();
    let p = pow10(dec) as u128;
    let int = (a / p).to_string();
    let lead = int.len() % 3;
    for (k, c) in int.bytes().enumerate() {
        if k > 0 && (k + 3 - lead) % 3 == 0 {
            out.push(b',');
        }
        out.push(c);
    }
    if dec > 0 {
        out.push(b'.');
        let frac = (a % p).to_string();
        out.extend(std::iter::repeat_n(b'0', dec as usize - frac.len()));
        out.extend_from_slice(frac.as_bytes());
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Area,
    Density,
    Water,
    Housing,
}

/// Prediction for the number that starts right after `p` (the text before the anchor end).
/// `kind` is the needle index and `m` the needle start inside `p`.
fn predict(p: &[u8], kind: usize, m: usize) -> Option<(Rule, Num)> {
    match kind {
        0 => {
            if p[..m].ends_with(b"/") || p[..m].ends_with(b"/ ") {
                let slash = if p[..m].ends_with(b"/") { m - 1 } else { m - 2 };
                let d = num_before(p, slash)?;
                let housing = rfind(&p[..m], HOUSING, 200);
                if let Some(h_at) = housing {
                    // Housing density in mi²: scale the population density in mi².
                    let h = num_before(p, h_at)?;
                    let (e_pop, pop) = pop_context(&p[..h_at])?;
                    if h.dec != 0 {
                        return None;
                    }
                    return Some((
                        Rule::Density,
                        Num { mant: div_round(e_pop.1.mant * h.mant, pop), dec: e_pop.1.dec },
                    ));
                }
                return Some((
                    Rule::Density,
                    Num { mant: div_round(d.mant * KM2_PER_MI2_E12, E12), dec: d.dec },
                ));
            }
            let num_end = if p[..m].ends_with(b" ") {
                m - 1
            } else if p[..m].ends_with(b"|") {
                let open = rfind(&p[..m], b"[[", 64)?;
                if p[open..m].windows(2).any(|w| w == b"]]") || open == 0 || p[open - 1] != b' ' {
                    return None;
                }
                open - 1
            } else {
                return None;
            };
            let a = num_before(p, num_end)?;
            Some((Rule::Area, Num { mant: div_round(a.mant * E12, KM2_PER_MI2_E12), dec: a.dec }))
        }
        1 => {
            let t_at = rfind(&p[..m], TOTAL_AREA, 400)?;
            let (t, _) = num_after(p, t_at + TOTAL_AREA.len())?;
            let l_km = rfind(&p[..m], b" km&amp;sup2; (", 120)?;
            let l = num_before(p, l_km)?;
            let dec = t.dec.max(l.dec);
            let mant = t.mant * pow10(dec - t.dec) - l.mant * pow10(dec - l.dec);
            Some((Rule::Water, Num { mant, dec }))
        }
        2 => {
            let h = num_before(p, m)?;
            if h.dec != 0 {
                return None;
            }
            let (pd, pop) = pop_context(&p[..m])?;
            Some((Rule::Housing, Num { mant: div_round(pd.0.mant * h.mant, pop), dec: pd.0.dec }))
        }
        _ => None,
    }
}

/// `((density per km², density per mi²), population)` from the census sentence before `p`'s end.
fn pop_context(p: &[u8]) -> Option<((Num, Num), i128)> {
    let d_at = rfind(p, POP_DENSITY, 1500)? + POP_DENSITY.len();
    let (d_km, e) = num_after(p, d_at)?;
    let open = e + find_subslice(&p[e..p.len().min(e + 40)], b"(")? + 1;
    let (d_mi, _) = num_after(p, open)?;
    let people = rfind(&p[..d_at], PEOPLE, 600)?;
    let pop = num_before(p, people)?;
    if pop.dec != 0 || pop.mant <= 0 {
        return None;
    }
    Some(((d_km, d_mi), pop.mant))
}

/// DMS layouts: bit 0 pads minutes to two digits, bit 1 pads seconds, bit 2 truncates the
/// seconds instead of rounding them, bit 3 writes a raw `°` instead of `&amp;deg;`.
const DMS_LAYOUTS: u8 = 16;

/// One DMS axis: `D&amp;deg;M'S&quot; HEMI`.
fn fmt_axis(out: &mut Vec<u8>, x: Num, layout: u8, pos: &[u8], neg: &[u8]) {
    let scaled = x.mant.abs() * 3600;
    let secs = if layout & 4 != 0 { scaled / pow10(x.dec) } else { div_round(scaled, pow10(x.dec)) };
    let pad = |out: &mut Vec<u8>, v: i128, on: bool| {
        if on && v < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(v.to_string().as_bytes());
    };
    out.extend_from_slice((secs / 3600).to_string().as_bytes());
    out.extend_from_slice(if layout & 8 != 0 { "°".as_bytes() } else { b"&amp;deg;" });
    pad(out, (secs / 60) % 60, layout & 1 != 0);
    out.push(b'\'');
    pad(out, secs % 60, layout & 2 != 0);
    out.extend_from_slice(b"&quot; ");
    out.extend_from_slice(if x.mant < 0 { neg } else { pos });
}

fn fmt_dms(lat: Num, lon: Num, layout: u8) -> Vec<u8> {
    let mut s = Vec::with_capacity(64);
    fmt_axis(&mut s, lat, layout, b"North", b"South");
    s.extend_from_slice(b", ");
    fmt_axis(&mut s, lon, layout, b"East", b"West");
    s
}

/// Parses ` (<lat>, <lon>)` at `i`.
fn coord_pair(b: &[u8], i: usize) -> Option<(Num, Num)> {
    if !b[i..].starts_with(b" (") {
        return None;
    }
    let (lat, e) = signed_after(b, i + 2)?;
    if !b[e..].starts_with(b", ") {
        return None;
    }
    let (lon, e) = signed_after(b, e + 2)?;
    (b.get(e) == Some(&b')')).then_some((lat, lon))
}

/// Finds the next anchor at or after `cur` in `src`: `(needle, needle start, anchor end)`.
struct Scanner {
    next: [Option<usize>; 4],
}

impl Scanner {
    fn new(src: &[u8]) -> Self {
        Scanner { next: NEEDLES.map(|n| find_subslice(src, n)) }
    }

    fn next_anchor(&mut self, src: &[u8], cur: usize) -> Option<(usize, usize, usize)> {
        loop {
            for (j, needle) in NEEDLES.iter().enumerate() {
                if let Some(at) = self.next[j]
                    && at < cur
                {
                    self.next[j] = find_subslice(&src[cur..], needle).map(|r| cur + r);
                }
            }
            let (j, m) = self
                .next
                .iter()
                .enumerate()
                .filter_map(|(j, n)| n.map(|m| (j, m)))
                .min_by_key(|&(j, m)| (m, j))?;
            let end = m + NEEDLES[j].len();
            let e = if j == 0 {
                if src[end..].starts_with(b" (") {
                    Some(end + 2)
                } else if src[end..].starts_with(b"]] (") {
                    Some(end + 4)
                } else {
                    None
                }
            } else {
                Some(end)
            };
            // Consume this needle occurrence before returning or skipping it.
            self.next[j] = find_subslice(&src[m + 1..], NEEDLES[j]).map(|r| m + 1 + r);
            if let Some(e) = e {
                return Some((j, m, e));
            }
        }
    }
}

/// Applies the transform. Returns `None` when fewer than `MIN_HITS` numbers are replaced or
/// the self-check fails.
#[cfg(feature = "encode")]
pub fn encode(src: &[u8]) -> Option<(Vec<u8>, Stats)> {
    let mut out = Vec::with_capacity(src.len());
    let mut st = Stats::default();
    let mut sc = Scanner::new(src);
    let mut cur = 0usize;
    while let Some((kind, m, e)) = sc.next_anchor(src, cur) {
        if m < cur {
            continue;
        }
        out.extend_from_slice(&src[cur..e]);
        cur = e;
        if kind == 3 {
            let hit = dms_hit(src, e);
            st.dms[hit.is_none() as usize] += 1;
            if let Some((layout, len)) = hit {
                out.extend_from_slice(&[MARK, b'a' + layout]);
                cur = e + len;
            } else if src.get(e) == Some(&MARK) {
                out.extend_from_slice(&[MARK, ESC]);
            }
            continue;
        }
        let Some((rule, pred)) = predict(&src[..e], kind, m) else { continue };
        let slot = match rule {
            Rule::Area => &mut st.area,
            Rule::Density => &mut st.density,
            Rule::Water => &mut st.water,
            Rule::Housing => &mut st.housing,
        };
        let token = num_after(src, e).map(|(_, end)| &src[e..end]);
        let class = token.and_then(|tok| {
            (0..3u8).find(|&c| {
                let delta = [0, 1, -1][c as usize];
                let mut s = Vec::with_capacity(tok.len());
                fmt_num(&mut s, pred.mant + delta, pred.dec);
                s == tok
            })
        });
        slot[class.is_none() as usize] += 1;
        match (class, token) {
            (Some(c), Some(tok)) => {
                out.extend_from_slice(&[MARK, b'0' + c]);
                cur = e + tok.len();
            }
            _ => {
                if src.get(e) == Some(&MARK) {
                    out.extend_from_slice(&[MARK, ESC]);
                }
            }
        }
    }
    out.extend_from_slice(&src[cur..]);
    if st.hits() < MIN_HITS {
        return None;
    }
    match decode(&out) {
        Some(back) if back == src => Some((out, st)),
        _ => None,
    }
}

/// `(layout, length of the DMS text)` when the DMS pair at `e` is rebuilt exactly.
#[cfg(feature = "encode")]
fn dms_hit(src: &[u8], e: usize) -> Option<(u8, usize)> {
    let lim = src.len().min(e + 120);
    let k = e + find_subslice(&src[e..lim], b" (")?;
    let (lat, lon) = coord_pair(src, k)?;
    (0..DMS_LAYOUTS).find(|&v| fmt_dms(lat, lon, v) == src[e..k]).map(|v| (v, k - e))
}

/// Restores Rambot numbers. Returns `None` on malformed input.
pub fn decode(src: &[u8]) -> Option<Vec<u8>> {
    decode_bounded(src, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: input that gives more counts as malformed.
pub fn decode_bounded(src: &[u8], max_out: usize) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((src.len() + src.len() / 16).min(max_out));
    let mut sc = Scanner::new(src);
    let mut cur = 0usize;
    while let Some((kind, m, e)) = sc.next_anchor(src, cur) {
        if m < cur {
            continue;
        }
        // Needle start in output coordinates (the bytes from `cur` to `e` are copied as is).
        let out_m = out.len() + (m - cur);
        // The number added below is short, and the next copy is checked again.
        if out.len() + (e - cur) > max_out {
            return None;
        }
        out.extend_from_slice(&src[cur..e]);
        cur = e;
        if src.get(e) != Some(&MARK) {
            continue;
        }
        if kind == 3 {
            let class = *src.get(e + 1)?;
            if class == ESC {
                cur = e + 2;
                continue;
            }
            let layout = class.checked_sub(b'a').filter(|&v| v < DMS_LAYOUTS)?;
            let (lat, lon) = coord_pair(src, e + 2)?;
            out.extend_from_slice(&fmt_dms(lat, lon, layout));
            cur = e + 2;
            continue;
        }
        let Some((_, pred)) = predict(&out, kind, out_m) else { continue };
        let class = *src.get(e + 1)?;
        cur = e + 2;
        if class == ESC {
            continue;
        }
        let delta = match class {
            b'0' => 0,
            b'1' => 1,
            b'2' => -1,
            _ => return None,
        };
        fmt_num(&mut out, pred.mant + delta, pred.dec);
    }
    if out.len() + (src.len() - cur) > max_out {
        return None;
    }
    out.extend_from_slice(&src[cur..]);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LONG_INTEGER: &str = "99999999999999999999999999999999999999999999999999";
    const LONG_FRACTION: &str = "1.99999999999999999999999999999999999999999999999999";

    #[test]
    fn overlong_numbers_are_rejected_by_parsers() {
        for number in [
            LONG_INTEGER,
            LONG_FRACTION,
            "1234567890123456789",
            "1.234567890123456789",
            "1,234,567,890,123,456,789",
        ] {
            assert!(num_after(number.as_bytes(), 0).is_none());
            assert!(num_before(number.as_bytes(), number.len()).is_none());
            assert!(signed_after(format!("-{number}").as_bytes(), 0).is_none());
        }
        for number in ["123456789012345678", "1.23456789012345678", "123,456,789,012,345,678"] {
            let (n, end) = num_after(number.as_bytes(), 0).unwrap();
            assert_eq!(end, number.len());
            assert_eq!(num_before(number.as_bytes(), end), Some(n));
        }
    }

    #[test]
    fn decode_handles_overlong_numbers() {
        for number in [LONG_INTEGER, LONG_FRACTION] {
            // The LAND rule parses the total first, and the density rule parses backwards.
            let literal = format!(
                "total area of {number}; 1 km&amp;sup2; (99 mi&amp;sup2;) of it is land and \x7fz\n\
                 {number}/km&amp;sup2; (\x7fz/mi&amp;sup2;)"
            );
            assert_eq!(decode(literal.as_bytes()).as_deref(), Some(literal.as_bytes()));

            let malformed = format!("located at \x7fa ({number}, 0)");
            assert!(decode(malformed.as_bytes()).is_none());
        }
    }

    #[cfg(feature = "encode")]
    #[test]
    fn encode_preserves_overlong_numbers_as_literals() {
        let mut src = corpus(30);
        for number in [LONG_INTEGER, LONG_FRACTION] {
            let literal = format!(
                "total area of {number}; 1 km&amp;sup2; (99 mi&amp;sup2;) of it is land and 1 km&amp;sup2;\n\
                 {number}/km&amp;sup2; (0/mi&amp;sup2;)\n\
                 1 km&amp;sup2; ({number} mi&amp;sup2;)\n\
                 located at unknown ({number}, 0)\n"
            );
            src.extend_from_slice(literal.as_bytes());
        }
        let (encoded, stats) = encode(&src).unwrap();
        assert_eq!(stats.hits(), encode(&corpus(30)).unwrap().1.hits());
        assert_eq!(decode(&encoded).unwrap(), src);
    }

    #[cfg(feature = "encode")]
    const CLAY: &[u8] = b"As of the [[census]] of [[2000]], there are 8,775 people, 3,847 households, \
and 2,727 families residing in the county.  The [[population density]] is 16/km&amp;sup2; \
(41/mi&amp;sup2;).  There are 5,425 housing units at an average density of 10/km&amp;sup2; \
(25/mi&amp;sup2;).\n";

    #[cfg(feature = "encode")]
    const AREA: &[u8] = b"the city has a total area of 669.3 [[square kilometre|km&amp;sup2;]] \
(258.4 [[square mile|mi&amp;sup2;]]).  651.4 km&amp;sup2; (251.5 mi&amp;sup2;) of it is land \
and 17.9 km&amp;sup2; (6.9 mi&amp;sup2;) of it is water.\n";

    #[cfg(feature = "encode")]
    const DMS: &[u8] = b"Austin is located at 30&amp;deg;18'01&quot; North, 97&amp;deg;44'50&quot; \
West (30.300474, -97.747247){{GR|1}}.\n";

    #[cfg(feature = "encode")]
    fn corpus(copies: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for _ in 0..copies {
            v.extend_from_slice(CLAY);
            v.extend_from_slice(AREA);
            v.extend_from_slice(DMS);
        }
        v
    }

    #[test]
    fn number_parsing_and_formatting() {
        assert_eq!(num_after(b"1,961.1 mi", 0), Some((Num { mant: 19611, dec: 1 }, 7)));
        assert_eq!(num_after(b"15. x", 0), Some((Num { mant: 15, dec: 0 }, 2)));
        assert_eq!(num_before(b"area of 5,079.2", 15), Some(Num { mant: 50792, dec: 1 }));
        let mut s = Vec::new();
        fmt_num(&mut s, 1_234_567, 1);
        assert_eq!(s, b"123,456.7");
        s.clear();
        fmt_num(&mut s, 5, 2);
        assert_eq!(s, b"0.05");
    }

    #[cfg(feature = "encode")]
    #[test]
    fn encode_requires_at_least_64_hits() {
        let sample = b"100.0 km&amp;sup2; (38.6 mi&amp;sup2;)\n";
        assert!(encode(&sample.repeat(63)).is_none());
        let src = sample.repeat(64);
        let (encoded, stats) = encode(&src).unwrap();
        assert_eq!(stats.hits(), 64);
        assert_eq!(decode(&encoded).unwrap(), src);
    }

    #[cfg(feature = "encode")]
    #[test]
    fn predicts_every_rambot_field_in_the_samples() {
        let src = corpus(30);
        let (enc, st) = encode(&src).expect("enough hits");
        assert_eq!(decode(&enc).unwrap(), src);
        assert_eq!(st.area, [30 * 3, 0], "{st:?}");
        assert_eq!(st.water, [30, 0], "{st:?}");
        assert_eq!(st.housing, [30, 0], "{st:?}");
        assert_eq!(st.density, [30 * 2, 0], "{st:?}");
        assert_eq!(st.dms, [30, 0], "{st:?}");
        assert!(enc.len() < src.len());
    }

    #[cfg(feature = "encode")]
    #[test]
    fn literal_mark_and_mismatches_survive() {
        let mut src = corpus(40);
        // A mismatching conversion, and a DEL byte right after an anchor.
        src.extend_from_slice(b"x 100 km&amp;sup2; (999 mi&amp;sup2;) and 5 km&amp;sup2; (\x7f2 mi)\n");
        src.extend_from_slice(b"located at \x7fnowhere\n");
        let (enc, _) = encode(&src).unwrap();
        assert_eq!(decode(&enc).unwrap(), src);
    }

    #[cfg(feature = "encode")]
    #[test]
    fn refuses_text_without_rambot_numbers() {
        assert!(encode(b"plain text with no census numbers at all").is_none());
    }

    #[cfg(feature = "encode")]
    #[test]
    fn malformed_input_does_not_panic() {
        let (enc, _) = encode(&corpus(40)).unwrap();
        for cut in [0, 1, enc.len() / 3, enc.len() / 2, enc.len() - 1] {
            let _ = decode(&enc[..cut]);
        }
        let mut bad = enc.clone();
        if let Some(p) = bad.iter().position(|&b| b == MARK) {
            bad[p + 1] = b'z';
            assert!(decode(&bad).is_none());
        }
    }
}
