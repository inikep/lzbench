//! Predictive-Case + Sentence-Start Case-Flip + Multilingual + Space-Swallowing WRT (`pred_wrt.h`).
//! Inspired by Przemysław Skibiński (`WRT`/`XWRT`), StarNT (Kruse & Mukherjee 1997), `phda9`,
//! `StarLIT`, and `cmix`; AVX2 `vpshufb` classification inspired by Wojciech Muła / `simdjson`.

use super::sem_cluster::semantic_cluster_mdl;

mod tape;
pub(crate) use tape::WordTape;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub pred_case: bool,
    pub sentence_flip: bool,
    pub implicit_space: bool,
    pub multilingual: bool,
    pub sort_mode: i32,
    pub n1_slots: usize,
    pub n2_leads: usize,
    pub n3_leads: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            pred_case: true,
            sentence_flip: true,
            implicit_space: false,
            multilingual: true,
            sort_mode: 2,
            n1_slots: 64,
            n2_leads: 56,
            n3_leads: 8,
        }
    }
}

const fn make_word_table(multi: bool) -> [bool; 256] {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let c = i as u8;
        t[i] = c.is_ascii_alphabetic() || (multi && c >= 0x80);
        i += 1;
    }
    t
}

const fn make_nospace_table() -> [bool; 256] {
    let mut t = [false; 256];
    let punct = b".,;:!?)]}><\n\r\t'\"-/_";
    let mut i = 0usize;
    while i < punct.len() {
        t[punct[i] as usize] = true;
        i += 1;
    }
    t
}

const WORD_ASCII_TBL: [bool; 256] = make_word_table(false);
const WORD_MULTI_TBL: [bool; 256] = make_word_table(true);
const NOSPACE_PUNCT_TBL: [bool; 256] = make_nospace_table();

#[inline]
fn is_ascii_upper(c: u8) -> bool {
    c.is_ascii_uppercase()
}

#[inline]
fn is_ascii_lower(c: u8) -> bool {
    c.is_ascii_lowercase()
}

#[inline]
fn is_ascii_alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

#[inline]
fn classify_ascii_word(p: &[u8], lower_out: &mut [u8]) -> i32 {
    let len = p.len();
    let b0 = p[0];
    if b0 >= 0x80 {
        lower_out[..len].copy_from_slice(p);
        return 0;
    }
    let first_up = is_ascii_upper(b0);
    lower_out[0] = if first_up { b0 + 32 } else { b0 };
    let mut any_up = false;
    let mut any_lo = false;
    for i in 1..len {
        let b = p[i];
        if b >= 0x80 {
            lower_out[..len].copy_from_slice(p);
            return 0;
        }
        if is_ascii_upper(b) {
            any_up = true;
            lower_out[i] = b + 32;
        } else {
            any_lo = true;
            lower_out[i] = b;
        }
    }
    if !first_up {
        return if any_up { -1 } else { 0 };
    }
    if !any_up {
        return 1;
    }
    if !any_lo && len >= 2 {
        return 2;
    }
    -1
}

const fn sent_byte_class(c: u8) -> u8 {
    match c {
        b'.' | b'!' | b'?' | b'>' => 1,
        b'[' => 2,
        b'=' => 3,
        _ => 0,
    }
}

const fn make_sent_trans() -> [u8; 2048] {
    let mut t = [0u8; 2048];
    let mut st = 0usize;
    while st < 8 {
        let prev_cls = (st >> 1) as u8;
        let prev_start = (st & 1) as u8;
        let mut c = 0usize;
        while c < 256 {
            let b = c as u8;
            let next_cls = sent_byte_class(b);
            let next_start = if b == b'\n' || b == b'\r' {
                1
            } else if b == b' ' {
                if prev_cls == 1 { 1 } else { prev_start }
            } else if (b == b'[' && prev_cls == 2) || (b == b'=' && prev_cls == 3) {
                1
            } else {
                0
            };
            t[(st << 8) | c] = (next_cls << 1) | next_start;
            c += 1;
        }
        st += 1;
    }
    t
}

const fn make_word_end_state() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut c = 0usize;
    while c < 256 {
        t[c] = sent_byte_class(c as u8) << 1;
        c += 1;
    }
    t
}

const SENT_TRANS: [u8; 2048] = make_sent_trans();
const WORD_END_STATE: [u8; 256] = make_word_end_state();

/// Fused single-pass classify + lowercase + pure_ascii + fnv1a + u64 inline key (when len <= 8).
#[inline]
fn classify_and_fnv1a(p: &[u8], lower_out: &mut [u8]) -> (i32, bool, u32, u64) {
    let len = p.len();
    let b0 = p[0];
    if b0 >= 0x80 {
        lower_out[..len].copy_from_slice(p);
        let key64 = if len <= 8 { pack_u64_le(p) } else { 0 };
        return (0, false, fnv1a(p), key64);
    }
    let first_up = is_ascii_upper(b0);
    let l0 = if first_up { b0 + 32 } else { b0 };
    lower_out[0] = l0;
    let mut h: u32 = (2166136261u32 ^ l0 as u32).wrapping_mul(16777619);
    let mut key64: u64 = l0 as u64;
    let mut any_up = false;
    let mut any_lo = false;
    for i in 1..len {
        let b = p[i];
        if b >= 0x80 {
            lower_out[..len].copy_from_slice(p);
            let k64 = if len <= 8 { pack_u64_le(p) } else { 0 };
            return (0, false, fnv1a(p), k64);
        }
        let lb = if is_ascii_upper(b) {
            any_up = true;
            b + 32
        } else {
            any_lo = true;
            b
        };
        lower_out[i] = lb;
        h = (h ^ lb as u32).wrapping_mul(16777619);
        if i < 8 {
            key64 |= (lb as u64) << (i * 8);
        }
    }
    let form = if !first_up {
        if any_up { -1 } else { 0 }
    } else if !any_up {
        1
    } else if !any_lo && len >= 2 {
        2
    } else {
        -1
    };
    (form, true, if h != 0 { h } else { 1 }, key64)
}

/// Fused single-pass classify + inline u64 pack for short words (len <= 8) in Pass 2.
#[inline]
fn classify_and_pack64(p: &[u8]) -> (i32, u64) {
    let len = p.len();
    let b0 = p[0];
    if b0 >= 0x80 {
        return (0, pack_u64_le(p));
    }
    let first_up = is_ascii_upper(b0);
    let l0 = if first_up { b0 + 32 } else { b0 };
    let mut key64: u64 = l0 as u64;
    let mut any_up = false;
    let mut any_lo = false;
    for i in 1..len {
        let b = p[i];
        if b >= 0x80 {
            return (0, pack_u64_le(p));
        }
        let lb = if is_ascii_upper(b) {
            any_up = true;
            b + 32
        } else {
            any_lo = true;
            b
        };
        key64 |= (lb as u64) << (i * 8);
    }
    let form = if !first_up {
        if any_up { -1 } else { 0 }
    } else if !any_up {
        1
    } else if !any_lo && len >= 2 {
        2
    } else {
        -1
    };
    (form, key64)
}

#[inline]
fn fxhash_bytes64(mut bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = 0u64;
    while bytes.len() >= 8 {
        let w = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        bytes = &bytes[8..];
    }
    let mut tail = 0u64;
    for (idx, &b) in bytes.iter().enumerate() {
        tail |= (b as u64) << (idx * 8);
    }
    (h.rotate_left(5) ^ tail).wrapping_mul(K)
}

#[inline]
fn pack_u64_le(w: &[u8]) -> u64 {
    let mut v = 0u64;
    for (idx, &b) in w.iter().enumerate() {
        v |= (b as u64) << (idx * 8);
    }
    v
}

#[inline]
fn apply_case(p: &mut [u8], form: u8) {
    if form == 0 {
        return;
    }
    if form == 1 {
        if !p.is_empty() && is_ascii_lower(p[0]) {
            p[0] -= 32;
        }
    } else if form == 2 {
        for b in p.iter_mut() {
            if is_ascii_lower(*b) {
                *b -= 32;
            }
        }
    }
}

#[inline]
fn transform_case(p: &mut [u8], from_case: u8, to_case: u8) {
    match (from_case, to_case) {
        (0, 1) => {
            if !p.is_empty() && is_ascii_lower(p[0]) {
                p[0] -= 32;
            }
        }
        (0, 2) => {
            for b in p.iter_mut() {
                if is_ascii_lower(*b) {
                    *b -= 32;
                }
            }
        }
        (1, 0) => {
            if !p.is_empty() && is_ascii_upper(p[0]) {
                p[0] += 32;
            }
        }
        (1, 2) => {
            for b in p.iter_mut().skip(1) {
                if is_ascii_lower(*b) {
                    *b -= 32;
                }
            }
        }
        (2, 0) => {
            for b in p.iter_mut() {
                if is_ascii_upper(*b) {
                    *b += 32;
                }
            }
        }
        (2, 1) => {
            for b in p.iter_mut().skip(1) {
                if is_ascii_upper(*b) {
                    *b += 32;
                }
            }
        }
        (3, to) => {
            for b in p.iter_mut() {
                if is_ascii_upper(*b) {
                    *b += 32;
                }
            }
            apply_case(p, to);
        }
        _ => {}
    }
}

struct SentState {
    state: u8,
}

impl SentState {
    #[inline]
    fn new() -> Self {
        Self { state: 1 }
    }

    #[inline]
    fn at_start(&self) -> bool {
        (self.state & 1) != 0
    }

    #[inline]
    fn feed_byte(&mut self, c: u8) {
        self.state = SENT_TRANS[((self.state as usize) << 8) | (c as usize)];
    }

    #[inline]
    fn finish_word(&mut self, last_byte: u8) {
        self.state = WORD_END_STATE[last_byte as usize];
    }
}

#[inline]
fn expected_case(def_case: u8, at_start: bool, sent_flip: bool, is_pure_ascii: bool) -> i32 {
    if !is_pure_ascii {
        return 0;
    }
    if sent_flip && at_start && def_case == 0 {
        return 1;
    }
    def_case as i32
}

#[inline]
fn fnv1a(p: &[u8]) -> u32 {
    let mut h: u32 = 2166136261;
    for &b in p {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    if h != 0 { h } else { 1 }
}

#[inline]
fn is_nospace_punct(c: u8) -> bool {
    NOSPACE_PUNCT_TBL[c as usize]
}

fn slice_looks_wrt_text(s: &[u8]) -> bool {
    let lim = s.len().min(65536);
    if lim < 4096 {
        return true;
    }
    let mut printable = 0usize;
    let mut alpha = 0usize;
    let mut spaces = 0usize;
    let mut ctrl_bad = 0usize;
    let mut high_bytes = 0usize;
    for &c in &s[..lim] {
        if (32..127).contains(&c) || c == b'\n' || c == b'\r' || c == b'\t' {
            printable += 1;
            if is_ascii_alpha(c) {
                alpha += 1;
            }
            if c == b' ' {
                spaces += 1;
            }
        } else if c >= 0x80 {
            high_bytes += 1;
        } else {
            ctrl_bad += 1;
        }
    }
    ctrl_bad * 100 <= lim * 5
        && (printable + high_bytes) * 100 >= lim * 90
        && alpha * 100 >= lim * 20
        && spaces * 100 >= lim * 2
}

pub(crate) fn prefix_might_match(prefix: &[u8], mid: &[u8], total_len: u64) -> bool {
    if total_len < 8192 {
        return false;
    }
    if slice_looks_wrt_text(prefix) {
        return true;
    }
    if total_len > 131_072 {
        return mid.is_empty() || slice_looks_wrt_text(mid);
    }
    false
}

/// Exact slot exchange: band order for dictionary members whose membership is already fixed.
///
/// `lens[k]` and `freqs[k]` describe member `k` (its spelling length and emitted count), in the
/// order the members were selected. IDs `0..n1` are 1-byte codes, `n1..n2_end` 2-byte codes and
/// the rest 3-byte codes, so moving a member one band up saves exactly `freqs[k]` bytes whatever
/// its length. Length deadlines keep codes shorter than the spelling: a 2-letter member must take
/// a 1-byte ID and a 3-letter member at most a 2-byte ID.
///
/// The result minimises `sum(freqs[k] * code_width(k))`: band 3 takes the lowest-count members
/// of 4+ letters, band 1 takes every 2-letter member plus the highest counts of what is left, and
/// band 2 takes the rest. Within each band members stay in descending count, ties in input order,
/// so an input already in descending count and within the deadlines is returned unchanged.
/// Inputs that break the deadlines (more 2-letter members than 1-byte slots, or too few 4+ letter
/// members for band 3) cannot come from `encode`; they are returned in input order.
fn slot_exchange_order(lens: &[u8], freqs: &[u32], n1: usize, n2_end: usize) -> Vec<usize> {
    let n = lens.len();
    debug_assert_eq!(n, freqs.len());
    debug_assert!(n1 <= n2_end && n2_end <= n);
    let identity = || (0..n).collect::<Vec<usize>>();
    let d1 = lens.iter().filter(|&&l| l == 2).count();
    let d3 = lens.iter().filter(|&&l| l >= 4).count();
    if d1 > n1 || d3 < n - n2_end {
        return identity();
    }

    let mut by_count = identity();
    by_count.sort_by_key(|&k| std::cmp::Reverse(freqs[k])); // stable: ties keep input order

    let mut band = vec![0u8; n];
    let mut need3 = n - n2_end;
    for &k in by_count.iter().rev() {
        if need3 == 0 {
            break;
        }
        if lens[k] >= 4 {
            band[k] = 3;
            need3 -= 1;
        }
    }
    let mut free1 = n1 - d1;
    for &k in &by_count {
        if lens[k] == 2 {
            band[k] = 1;
        } else if band[k] == 0 && free1 > 0 {
            band[k] = 1;
            free1 -= 1;
        }
    }
    let mut order = Vec::with_capacity(n);
    for b in [1u8, 0, 3] {
        order.extend(by_count.iter().copied().filter(|&k| band[k] == b));
    }
    order
}

pub fn encode(p: &[u8], out: &mut Vec<u8>, cfg: &Config) -> bool {
    tape::encode(p, out, cfg, 0).0
}

/// [`encode`] that also returns the word tape of `p` (for
/// [`encode_with_shared_dict_tape`]) when it takes at most `keep_max_bytes`.
pub(crate) fn encode_keeping_tape(
    p: &[u8],
    out: &mut Vec<u8>,
    cfg: &Config,
    keep_max_bytes: usize,
) -> (bool, Option<WordTape>) {
    tape::encode(p, out, cfg, keep_max_bytes)
}

/// The word-at-a-time form of [`encode`]: it tokenises `p` twice (counting, then coding) with
/// a 16 MiB word table. [`encode`] gives the same bytes from one tokenising pass and falls back
/// to this for inputs it does not take.
fn encode_ref(p: &[u8], out: &mut Vec<u8>, cfg: &Config) -> bool {
    let n = p.len();
    let Some(params) = analyze(p, cfg) else {
        return false;
    };
    let Some(list) = select_words(p, cfg, &params) else {
        return false;
    };
    let Some(dict) = EncDict::new(&list, params, cfg) else {
        return false;
    };
    out.clear();
    out.reserve(n + 65536);
    out.push(b'P');
    out.push(b'W');
    out.push(params.pw_flags(cfg));
    out.push(cfg.n1_slots as u8);
    out.push(cfg.n2_leads as u8);
    out.extend_from_slice(&params.control_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(list.words.len() as u32).to_le_bytes());
    list.write_words(out);
    encode_body(p, out, &dict);
    out.len() < n * 95 / 100
}

/// The first 22 bytes of a `PW` stream: magic, flags, band sizes, control bytes, original
/// size and member count.
fn push_pw_header(out: &mut Vec<u8>, params: &Params, cfg: &Config, n: usize, num_words: usize) {
    out.push(b'P');
    out.push(b'W');
    out.push(params.pw_flags(cfg));
    out.push(cfg.n1_slots as u8);
    out.push(cfg.n2_leads as u8);
    out.extend_from_slice(&params.control_bytes());
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(num_words as u32).to_le_bytes());
}

/// Escape/flag bytes and mode switches of one `PW` dictionary, chosen from its statistics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Params {
    use_multi: bool,
    use_impsp: bool,
    esc: u8,
    fl_alt1: u8,
    fl_alt2: u8,
    fl_nosp: u8,
    fl_expsp: u8,
}

impl Params {
    /// The `PW` header flag byte.
    fn pw_flags(&self, cfg: &Config) -> u8 {
        (if cfg.pred_case { 1 } else { 0 })
            | (if cfg.sentence_flip { 2 } else { 0 })
            | (if self.use_impsp { 4 } else { 0 })
            | (if self.use_multi { 8 } else { 0 })
    }

    fn control_bytes(&self) -> [u8; 5] {
        [self.esc, self.fl_alt1, self.fl_alt2, self.fl_nosp, self.fl_expsp]
    }
}

/// The bytes of an input of `n` bytes that the text gate samples: 64 KiB, from `n / 4` when it
/// is larger than 128 KiB. `None` for an input too short for the word transform.
fn sample_range(n: usize) -> Option<std::ops::Range<usize>> {
    if n < 8192 {
        return None;
    }
    let samp_off = if n > 131072 { n / 4 } else { 0 };
    Some(samp_off..samp_off + (n - samp_off).min(65536))
}

/// Text gate on the sample of `p`.
/// Returns `(lim, high_bytes, word_ends, word_space_ends)` when `p` looks like prose.
fn text_sample(p: &[u8]) -> Option<(usize, usize, usize, usize)> {
    text_sample_of(&p[sample_range(p.len())?])
}

/// [`text_sample`] given the sampled bytes ([`sample_range`]).
fn text_sample_of(s: &[u8]) -> Option<(usize, usize, usize, usize)> {
    let lim = s.len();
    let mut printable = 0usize;
    let mut alpha = 0usize;
    let mut spaces = 0usize;
    let mut ctrl_bad = 0usize;
    let mut high_bytes = 0usize;
    let mut word_ends = 0usize;
    let mut word_space_ends = 0usize;
    for i in 0..lim {
        let c = s[i];
        if (32..127).contains(&c) || c == b'\n' || c == b'\r' || c == b'\t' {
            printable += 1;
            if is_ascii_alpha(c) {
                alpha += 1;
                if i + 1 < lim && !is_ascii_alpha(s[i + 1]) {
                    word_ends += 1;
                    if s[i + 1] == b' ' {
                        word_space_ends += 1;
                    }
                }
            }
            if c == b' ' {
                spaces += 1;
            }
        } else if c >= 0x80 {
            high_bytes += 1;
        } else {
            ctrl_bad += 1;
        }
    }
    if ctrl_bad * 100 > lim * 2 {
        return None;
    }
    if (printable + high_bytes) * 100 < lim * 95 {
        return None;
    }
    if alpha * 100 < lim * 30 || spaces * 100 < lim * 4 {
        return None;
    }
    Some((lim, high_bytes, word_ends, word_space_ends))
}

/// The dictionary parameters `encode` derives from the statistics of `p`, or `None` when
/// `p` fails the text gate.
fn analyze(p: &[u8], cfg: &Config) -> Option<Params> {
    let (use_multi, use_impsp) = sample_modes(p, cfg)?;
    let mut ctl_freq = [0u32; 32];
    for &b in p {
        if b < 32 {
            ctl_freq[b as usize] += 1;
        }
    }
    Some(params_from(use_multi, use_impsp, &ctl_freq))
}

/// `(use_multi, use_impsp)` of `p` under `cfg`, from the text gate's sample, or `None` when
/// `p` fails the gate.
fn sample_modes(p: &[u8], cfg: &Config) -> Option<(bool, bool)> {
    sample_modes_of(&p[sample_range(p.len())?], cfg)
}

/// [`sample_modes`] given the sampled bytes ([`sample_range`]).
fn sample_modes_of(sample: &[u8], cfg: &Config) -> Option<(bool, bool)> {
    let (lim, high_bytes, word_ends, word_space_ends) = text_sample_of(sample)?;
    let use_multi = cfg.multilingual && (high_bytes * 1000 >= lim * 5);
    let use_impsp = cfg.implicit_space && word_ends >= 64 && (word_space_ends * 100 >= word_ends * 60);
    Some((use_multi, use_impsp))
}

/// The parameters `analyze` derives from the mode switches and the control-byte counts of
/// the whole input (`ctl_freq[b]` = occurrences of byte `b < 32`): the five rarest control
/// bytes, other than tab, line feed and carriage return, become the escape and flag bytes.
fn params_from(use_multi: bool, use_impsp: bool, ctl_freq: &[u32; 32]) -> Params {
    let mut cands = Vec::with_capacity(29);
    for c in 1u8..32 {
        if c == 9 || c == 10 || c == 13 {
            continue;
        }
        cands.push(c);
    }
    cands.push(0);
    cands.sort_by_key(|&c| ctl_freq[c as usize]);
    let esc = cands[0];
    let fl_alt1 = cands[1];
    let fl_alt2 = cands[2];
    let fl_nosp = cands[3];
    let fl_expsp = cands[4];
    Params {
        use_multi,
        use_impsp,
        esc,
        fl_alt1,
        fl_alt2,
        fl_nosp,
        fl_expsp,
    }
}

/// Dictionary members in ID order: lowercase spellings packed in `arena`.
struct WordList {
    arena: Vec<u8>,
    words: Vec<ListWord>,
}

#[derive(Clone, Copy)]
struct ListWord {
    off: u32,
    len: u8,
    def_case: u8,
    is_ascii: u8,
}

impl WordList {
    fn spelling(&self, w: &ListWord) -> &[u8] {
        &self.arena[w.off as usize..w.off as usize + w.len as usize]
    }

    /// Appends the `PW` word list: each member as `len, bytes` in its default case.
    fn write_words(&self, out: &mut Vec<u8>) {
        let mut wbuf = [0u8; 32];
        for we in &self.words {
            let wl = we.len as usize;
            out.push(we.len);
            wbuf[..wl].copy_from_slice(self.spelling(we));
            if we.is_ascii != 0 && we.def_case > 0 {
                apply_case(&mut wbuf[..wl], we.def_case);
            }
            out.extend_from_slice(&wbuf[..wl]);
        }
    }
}

/// Pass 1 of `encode`: counts the words of `p` and picks, orders and cases the dictionary.
fn select_words(p: &[u8], cfg: &Config, params: &Params) -> Option<WordList> {
    let n = p.len();
    let use_multi = params.use_multi;

    const HT_BITS: usize = 19;
    const HT_SIZE: usize = 1 << HT_BITS;
    const HT_MASK: usize = HT_SIZE - 1;
    #[derive(Clone, Copy, Default)]
    struct Slot {
        inline: u64,
        hash: u32,
        off: u32,
        c: [u32; 3],
        len: u8,
        is_ascii: u8,
    }
    let mut ht = vec![Slot::default(); HT_SIZE];
    let mut arena: Vec<u8> = Vec::with_capacity(1 << 21);
    let mut unique_words: u32 = 0;

    let word_tbl: &[bool; 256] = if use_multi {
        &WORD_MULTI_TBL
    } else {
        &WORD_ASCII_TBL
    };

    let mut lw = [0u8; 32];
    let mut i = 0usize;
    while i < n {
        if !word_tbl[p[i] as usize] {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < n && word_tbl[p[j] as usize] {
            j += 1;
        }
        let len = j - i;
        if (2..=24).contains(&len) {
            let (form, pure_ascii, h, key64) = classify_and_fnv1a(&p[i..j], &mut lw[..len]);
            if form >= 0 {
                let mut pos = (h as usize) & HT_MASK;
                for _ in 0..32 {
                    // SAFETY: pos = ... & HT_MASK and ht.len() == HT_SIZE.
                    let s = unsafe { ht.get_unchecked_mut(pos) };
                    if s.hash == 0 {
                        if unique_words < 350_000 {
                            s.inline = key64;
                            s.hash = h;
                            s.off = arena.len() as u32;
                            s.len = len as u8;
                            s.is_ascii = if pure_ascii { 1 } else { 0 };
                            arena.extend_from_slice(&lw[..len]);
                            s.c[form as usize] = 1;
                            unique_words += 1;
                        }
                        break;
                    }
                    if s.hash == h
                        && s.len as usize == len
                        && (if len <= 8 {
                            s.inline == key64
                        } else {
                            arena[s.off as usize..s.off as usize + len] == lw[..len]
                        })
                    {
                        s.c[form as usize] += 1;
                        break;
                    }
                    pos = (pos + 1) & HT_MASK;
                }
            }
        }
        i = j;
    }

    let mut words: Vec<WordEntry> = Vec::with_capacity((unique_words as usize).min(65536));
    for s in &ht {
        if s.hash == 0 {
            continue;
        }
        if let Some(we) = word_entry(&s.c, s.len, s.is_ascii, s.off, cfg) {
            words.push(we);
        }
    }
    finish_select(p, cfg, words, &arena).map(|(list, _)| list)
}

/// A counted word as the selection sees it. `off` locates its lowercase spelling in the
/// arena of the caller. The size (16 bytes) and the field order are those `select_words` has
/// always sorted: the unstable sort below must see the same type to order ties the same way.
#[derive(Clone, Copy)]
struct WordEntry {
    off: u32,
    score: u32,
    freq: u32,
    len: u8,
    def_case: u8,
    is_ascii: u8,
}

/// The selection entry of a word counted `c[form]` times per case form (lowercase, capital,
/// all caps), or `None` when it is too rare for its length to enter the dictionary.
#[inline]
fn word_entry(c: &[u32; 3], len: u8, is_ascii: u8, off: u32, cfg: &Config) -> Option<WordEntry> {
    let freq = c[0] + c[1] + c[2];
    let mut def_case = 0u8;
    if cfg.pred_case && is_ascii != 0 {
        if c[2] >= c[0] && c[2] >= c[1] && c[2] > 0 {
            def_case = 2;
        } else if (c[1] as u64) * 100 > (c[0] as u64) * 115 && c[1] >= c[2] {
            def_case = 1;
        } else {
            def_case = 0;
        }
    }
    let score = if len == 2 && freq >= 128 {
        freq
    } else if len == 3 && freq >= 8 && freq > (len as u32 + 6) {
        if cfg.sort_mode == 3 { freq } else { freq * 2 }
    } else if len >= 4 && freq >= 5 && freq * (len as u32 - 2) > (len as u32 + 4) {
        if cfg.sort_mode == 3 {
            freq
        } else {
            freq * (len as u32 - 2)
        }
    } else {
        return None;
    };
    Some(WordEntry {
        off,
        score,
        freq,
        len,
        def_case,
        is_ascii,
    })
}

/// The rest of `select_words` once the candidates are gathered (in the slot order of its word
/// table): keeps the best by score, orders and bands them. Returns the list and, for each
/// member in ID order, the `off` it had in `words`.
fn finish_select(p: &[u8], cfg: &Config, mut words: Vec<WordEntry>, arena: &[u8]) -> Option<(WordList, Vec<u32>)> {
    if words.len() < 48 {
        return None;
    }

    let n1_slots = cfg.n1_slots;
    let n2_leads = cfg.n2_leads;
    let max_2b = n1_slots + n2_leads * 128;
    let cap_words = (n1_slots + n2_leads * 128 + cfg.n3_leads * 16384).min(MAX_DICT_WORDS);

    words.sort_unstable_by_key(|w| std::cmp::Reverse(w.score));
    if words.len() > cap_words {
        words.truncate(cap_words);
    }
    if words.len() > n1_slots {
        let mut dst = n1_slots;
        for k in n1_slots..words.len() {
            if words[k].len == 2 {
                continue;
            }
            if dst >= max_2b && words[k].len == 3 {
                continue;
            }
            words[dst] = words[k];
            dst += 1;
        }
        words.truncate(dst);
    }

    let num_words = words.len();
    let n1 = num_words.min(n1_slots);
    let n2_end = num_words.min(max_2b);

    // Membership is fixed above (by score); now place the members in the ID bands by
    // emitted count, since every occurrence saves one byte per band step whatever its length.
    // Band 1 stays in descending count: on CLI Turbo/Balanced it beat both score order and
    // the bands-2/3 sort applied to band 1, except on webster Turbo (pred-wrt-slot-exchange).
    {
        let lens: Vec<u8> = words.iter().map(|w| w.len).collect();
        let freqs: Vec<u32> = words.iter().map(|w| w.freq).collect();
        let order = slot_exchange_order(&lens, &freqs, n1, n2_end);
        words = order.into_iter().map(|k| words[k]).collect();
    }

    if cfg.sort_mode == 1 {
        let cmp_a = |a: &WordEntry, b: &WordEntry| {
            let wa = &arena[a.off as usize..a.off as usize + a.len as usize];
            let wb = &arena[b.off as usize..b.off as usize + b.len as usize];
            wa.cmp(wb)
        };
        if n2_end > n1 {
            words[n1..n2_end].sort_unstable_by(cmp_a);
        }
        if num_words > n2_end {
            words[n2_end..].sort_unstable_by(cmp_a);
        }
    } else if cfg.sort_mode == 2 {
        let pred_case = cfg.pred_case;
        let cmp_rev = |a: &WordEntry, b: &WordEntry| {
            if pred_case && a.def_case != b.def_case {
                return a.def_case.cmp(&b.def_case);
            }
            let wa = &arena[a.off as usize..a.off as usize + a.len as usize];
            let wb = &arena[b.off as usize..b.off as usize + b.len as usize];
            let ml = wa.len().min(wb.len());
            for k in 1..=ml {
                let ca = wa[wa.len() - k];
                let cb = wb[wb.len() - k];
                if ca != cb {
                    return ca.cmp(&cb);
                }
            }
            wa.len().cmp(&wb.len())
        };
        if n2_end > n1 {
            words[n1..n2_end].sort_unstable_by(cmp_rev);
        }
        if num_words > n2_end {
            words[n2_end..].sort_unstable_by(cmp_rev);
        }
    } else if cfg.sort_mode == 3 && n2_end > n1 + 256 {
        let mut th_bits = 14usize;
        while (1usize << th_bits) < num_words * 3 {
            th_bits += 1;
        }
        let th_sz = 1usize << th_bits;
        let th_mask = th_sz - 1;
        let th_shift = 64 - th_bits;
        const EMPTY_TID: u16 = u16::MAX;
        #[derive(Clone, Copy)]
        struct TSlot {
            key: u64,
            off: u32,
            id: u16,
            len: u8,
        }
        let mut th = vec![
            TSlot {
                key: 0,
                off: 0,
                id: EMPTY_TID,
                len: 0,
            };
            th_sz
        ];
        for (id, we) in words.iter().enumerate() {
            let w = &arena[we.off as usize..we.off as usize + we.len as usize];
            let key = if w.len() <= 8 {
                pack_u64_le(w)
            } else {
                fxhash_bytes64(w)
            };
            let mut pos = (key.wrapping_mul(0x517c_c1b7_2722_0a95) >> th_shift) as usize & th_mask;
            while th[pos].id != EMPTY_TID {
                pos = (pos + 1) & th_mask;
            }
            th[pos] = TSlot {
                key,
                off: we.off,
                id: id as u16,
                len: we.len,
            };
        }
        let mut lw_tmp = [0u8; 32];
        let grp = semantic_cluster_mdl(
            p,
            num_words,
            |w| {
                let len = w.len();
                if len <= 8 {
                    let (form, key) = classify_and_pack64(w);
                    if form < 0 {
                        return (-1, form);
                    }
                    let mut pos =
                        (key.wrapping_mul(0x517c_c1b7_2722_0a95) >> th_shift) as usize & th_mask;
                    loop {
                        // SAFETY: pos = ... & th_mask and th.len() == th_sz.
                        let s = unsafe { *th.get_unchecked(pos) };
                        if s.id == EMPTY_TID {
                            return (-1, form);
                        }
                        if s.key == key && s.len as usize == len {
                            return (s.id as i32, form);
                        }
                        pos = (pos + 1) & th_mask;
                    }
                } else {
                    let form = classify_ascii_word(w, &mut lw_tmp[..len]);
                    if form < 0 {
                        return (-1, form);
                    }
                    let key = fxhash_bytes64(&lw_tmp[..len]);
                    let mut pos =
                        (key.wrapping_mul(0x517c_c1b7_2722_0a95) >> th_shift) as usize & th_mask;
                    loop {
                        // SAFETY: pos = ... & th_mask and th.len() == th_sz.
                        let s = unsafe { *th.get_unchecked(pos) };
                        if s.id == EMPTY_TID {
                            return (-1, form);
                        }
                        if s.key == key
                            && s.len as usize == len
                            && arena[s.off as usize..s.off as usize + len] == lw_tmp[..len]
                        {
                            return (s.id as i32, form);
                        }
                        pos = (pos + 1) & th_mask;
                    }
                }
            },
            1024,
            32,
            32usize << 20,
            18,
        );
        let mut ord: Vec<usize> = (0..num_words).collect();
        ord[..n1].sort_unstable_by(|&a, &b| grp[a].cmp(&grp[b]).then_with(|| a.cmp(&b)));
        let cmp_mdl_alpha = |&a: &usize, &b: &usize| {
            grp[a].cmp(&grp[b]).then_with(|| {
                let wa = &arena[words[a].off as usize..words[a].off as usize + words[a].len as usize];
                let wb = &arena[words[b].off as usize..words[b].off as usize + words[b].len as usize];
                wa.cmp(wb)
            })
        };
        if n2_end > n1 {
            ord[n1..n2_end].sort_unstable_by(cmp_mdl_alpha);
        }
        if num_words > n2_end {
            ord[n2_end..].sort_unstable_by(cmp_mdl_alpha);
        }
        let reord: Vec<WordEntry> = ord.into_iter().map(|k| words[k]).collect();
        words = reord;
    }

    let mut list_arena = Vec::with_capacity(words.iter().map(|w| w.len as usize).sum());
    let mut list = Vec::with_capacity(num_words);
    for we in &words {
        let off = list_arena.len() as u32;
        list_arena.extend_from_slice(&arena[we.off as usize..we.off as usize + we.len as usize]);
        list.push(ListWord {
            off,
            len: we.len,
            def_case: we.def_case,
            is_ascii: we.is_ascii,
        });
    }
    Some((
        WordList {
            arena: list_arena,
            words: list,
        },
        words.iter().map(|w| w.off).collect(),
    ))
}

const EMPTY_ID: u16 = u16::MAX;
const DICT_HASH_K: u64 = 0x517c_c1b7_2722_0a95;

/// One slot of the encoder's word lookup table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DEntry {
    key: u64,
    off: u32,
    id: u16,
    len: u8,
    flags: u8, // (def_case << 1) | is_ascii
}

/// Encoder tables of one `PW` dictionary: a compact inline-key lookup hash over the lowercase
/// spellings (single cache line hit for len <= 8), plus the escape bytes and mode switches of
/// the body coder.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EncDict {
    params: Params,
    sentence_flip: bool,
    n1_slots: usize,
    n2_leads: usize,
    dtab: Vec<DEntry>,
    d_mask: usize,
    d_shift: usize,
    arena: Vec<u8>,
}

impl EncDict {
    /// `None` when two members share a spelling (never the case for `select_words`) or when
    /// there are more members than IDs.
    fn new(list: &WordList, params: Params, cfg: &Config) -> Option<Self> {
        let num_words = list.words.len();
        if num_words >= EMPTY_ID as usize {
            return None;
        }
        Some(Self::from_parts(list, params, cfg, list.arena.clone())?)
    }

    fn from_owned(list: WordList, params: Params, cfg: &Config) -> Option<Self> {
        let arena = list.arena;
        let borrowed = WordList { arena: Vec::new(), words: list.words };
        Self::from_parts(&borrowed, params, cfg, arena)
    }

    fn from_parts(list: &WordList, params: Params, cfg: &Config, arena: Vec<u8>) -> Option<Self> {
        let num_words = list.words.len();
        if num_words >= EMPTY_ID as usize {
            return None;
        }
        let mut d_bits = 14usize;
        while (1usize << d_bits) < num_words * 3 {
            d_bits += 1;
        }
        let d_size = 1usize << d_bits;
        let d_mask = d_size - 1;
        let d_shift = 64 - d_bits;
        let mut dtab = vec![
            DEntry {
                key: 0,
                off: 0,
                id: EMPTY_ID,
                len: 0,
                flags: 0,
            };
            d_size
        ];
        let arena_len = arena.len();
        let arena_ptr = arena.as_ptr();
        for (id, we) in list.words.iter().enumerate() {
            let off = we.off as usize;
            let wl = we.len as usize;
            let w = &arena[off..off + wl];
            let key = if wl <= 8 {
                if off + 8 <= arena_len {
                    // SAFETY: off + 8 <= arena_len, so 8 bytes are readable; wl in 1..=8.
                    let raw = unsafe { (arena_ptr.add(off) as *const u64).read_unaligned() };
                    raw & (u64::MAX >> ((8 - wl) * 8))
                } else {
                    pack_u64_le(w)
                }
            } else {
                fxhash_bytes64(w)
            };
            let mut pos = (key.wrapping_mul(DICT_HASH_K) >> d_shift) as usize & d_mask;
            while dtab[pos].id != EMPTY_ID {
                let e = dtab[pos];
                if e.key == key
                    && e.len == we.len
                    && arena[e.off as usize..e.off as usize + e.len as usize] == *w
                {
                    return None;
                }
                pos = (pos + 1) & d_mask;
            }
            dtab[pos] = DEntry {
                key,
                off: we.off,
                id: id as u16,
                len: we.len,
                flags: (we.def_case << 1) | we.is_ascii,
            };
        }
        Some(Self {
            params,
            sentence_flip: cfg.sentence_flip,
            n1_slots: cfg.n1_slots,
            n2_leads: cfg.n2_leads,
            dtab,
            d_mask,
            d_shift,
            arena,
        })
    }

    #[inline(always)]
    fn lookup_short(&self, key: u64, wl: usize) -> Option<(usize, u8, bool)> {
        let mut pos = (key.wrapping_mul(DICT_HASH_K) >> self.d_shift) as usize & self.d_mask;
        loop {
            // SAFETY: pos = ... & d_mask and dtab.len() == d_mask + 1. The table is at least
            // three times larger than the member count, so the probe meets an empty slot.
            let e = unsafe { *self.dtab.get_unchecked(pos) };
            if e.id == EMPTY_ID {
                return None;
            }
            if e.key == key && e.len as usize == wl {
                return Some((e.id as usize, e.flags >> 1, (e.flags & 1) != 0));
            }
            pos = (pos + 1) & self.d_mask;
        }
    }

    #[inline(always)]
    fn lookup_long(&self, w: &[u8]) -> Option<(usize, u8, bool)> {
        let wl = w.len();
        let key = fxhash_bytes64(w);
        let mut pos = (key.wrapping_mul(DICT_HASH_K) >> self.d_shift) as usize & self.d_mask;
        loop {
            // SAFETY: as in `lookup_short`.
            let e = unsafe { *self.dtab.get_unchecked(pos) };
            if e.id == EMPTY_ID {
                return None;
            }
            if e.key == key
                && e.len as usize == wl
                && &self.arena[e.off as usize..e.off as usize + wl] == w
            {
                return Some((e.id as usize, e.flags >> 1, (e.flags & 1) != 0));
            }
            pos = (pos + 1) & self.d_mask;
        }
    }

    fn heap_bytes(&self) -> usize {
        self.dtab.len() * std::mem::size_of::<DEntry>() + self.arena.len()
    }
}

/// Pass 2 of `encode`: appends the coded body of `p` to `out` (header and word list, if
/// any, are already there).
fn encode_body(p: &[u8], out: &mut Vec<u8>, d: &EncDict) {
    let n = p.len();
    let Params {
        use_multi,
        use_impsp,
        esc,
        fl_alt1,
        fl_alt2,
        fl_nosp,
        fl_expsp,
    } = d.params;
    let n1_slots = d.n1_slots;
    let n2_leads = d.n2_leads;
    let max_2b = n1_slots + n2_leads * 128;
    let sentence_flip = d.sentence_flip;
    let word_tbl: &[bool; 256] = if use_multi {
        &WORD_MULTI_TBL
    } else {
        &WORD_ASCII_TBL
    };
    let mut lw = [0u8; 32];
    let lookup_short = |key: u64, wl: usize| d.lookup_short(key, wl);
    let lookup_long = |w: &[u8]| d.lookup_long(w);

    let mut st = SentState::new();
    let mut special_tbl = [false; 256];
    special_tbl[128..].fill(true);
    special_tbl[esc as usize] = true;
    special_tbl[fl_alt1 as usize] = true;
    special_tbl[fl_alt2 as usize] = true;
    if use_impsp {
        special_tbl[fl_nosp as usize] = true;
        special_tbl[fl_expsp as usize] = true;
    }
    let mut plain_lit_tbl = [false; 256];
    for c in 0..256 {
        plain_lit_tbl[c] = !word_tbl[c] && !special_tbl[c];
    }

    #[inline(always)]
    fn ensure_cap(
        out: &mut Vec<u8>,
        out_ptr: &mut *mut u8,
        out_cap: &mut usize,
        opos: usize,
        need: usize,
    ) {
        if need > *out_cap - opos {
            // SAFETY: opos <= capacity and bytes 0..opos have been initialized by the
            // caller's writes through out_ptr, so shrinking len to opos is sound.
            unsafe {
                out.set_len(opos);
            }
            out.reserve(need.max(65536));
            *out_cap = out.capacity();
            *out_ptr = out.as_mut_ptr();
        }
    }

    let mut opos = out.len();
    let mut out_cap = out.capacity();
    let mut out_ptr = out.as_mut_ptr();
    let p_ptr = p.as_ptr();

    let mut i = 0usize;
    while i < n {
        // n == p.len(), so `i < n` lets LLVM elide the bounds check.
        let c0 = p[i];
        if word_tbl[c0 as usize] {
            let mut j = i + 1;
            while j < n && word_tbl[p[j] as usize] {
                j += 1;
            }
            let len = j - i;
            let mut found = None;
            let mut form = -1i32;
            if (2..=8).contains(&len) {
                let (f, k64) = classify_and_pack64(&p[i..j]);
                form = f;
                if form >= 0 {
                    found = lookup_short(k64, len);
                }
            } else if (9..=24).contains(&len) {
                form = classify_ascii_word(&p[i..j], &mut lw[..len]);
                if form >= 0 {
                    found = lookup_long(&lw[..len]);
                }
            }
            if let Some((id, def_case, is_ascii)) = found {
                ensure_cap(out, &mut out_ptr, &mut out_cap, opos, 8);
                // SAFETY: ensure_cap guaranteed opos + 8 <= out_cap (capacity of `out`'s
                // allocation at out_ptr); this block writes at most 1 + 3 + 1 = 5 bytes.
                // Reads of p_ptr.add(i) / add(i + 1) are guarded by i < n / i + 1 < n.
                unsafe {
                    let exp_c = expected_case(def_case, st.at_start(), sentence_flip, is_ascii);
                    if form != exp_c {
                        *out_ptr.add(opos) = if form == (exp_c + 1) % 3 {
                            fl_alt1
                        } else {
                            fl_alt2
                        };
                        opos += 1;
                    }
                    if id < n1_slots {
                        *out_ptr.add(opos) = (128 + id) as u8;
                        opos += 1;
                    } else if id < max_2b {
                        let r = id - n1_slots;
                        *out_ptr.add(opos) = (128 + n1_slots + (r >> 7)) as u8;
                        *out_ptr.add(opos + 1) = (128 | (r & 127)) as u8;
                        opos += 2;
                    } else {
                        let r = id - max_2b;
                        *out_ptr.add(opos) = (128 + n1_slots + n2_leads + (r >> 14)) as u8;
                        *out_ptr.add(opos + 1) = (128 | ((r >> 7) & 127)) as u8;
                        *out_ptr.add(opos + 2) = (128 | (r & 127)) as u8;
                        opos += 3;
                    }
                    st.state = 0; // word bytes never match sentence-end punct/[/= and clear at_start
                    i = j;

                    if use_impsp {
                        if i < n && *p_ptr.add(i) == b' ' {
                            if i + 1 >= n {
                                *out_ptr.add(opos) = fl_expsp;
                                opos += 1;
                            } else {
                                let after_sp = *p_ptr.add(i + 1);
                                if !word_tbl[after_sp as usize] && is_nospace_punct(after_sp) {
                                    *out_ptr.add(opos) = fl_expsp;
                                    opos += 1;
                                }
                            }
                            i += 1;
                        } else if i < n {
                            let nxt = *p_ptr.add(i);
                            if word_tbl[nxt as usize] || !is_nospace_punct(nxt) {
                                *out_ptr.add(opos) = fl_nosp;
                                opos += 1;
                            }
                        } else {
                            *out_ptr.add(opos) = fl_nosp;
                            opos += 1;
                        }
                    }
                }
                continue;
            }
            // Unmatched word: ASCII word bytes are never in special_tbl (esc/fl_* are < 32).
            let pure_ascii_word = !use_multi || p[i..j].iter().all(|&b| b < 0x80);
            if pure_ascii_word {
                ensure_cap(out, &mut out_ptr, &mut out_cap, opos, len);
                // SAFETY: j == i + len <= n, so the source is inside `p`; ensure_cap
                // guaranteed opos + len <= out_cap; `p` and `out` never alias.
                unsafe {
                    std::ptr::copy_nonoverlapping(p_ptr.add(i), out_ptr.add(opos), len);
                }
                opos += len;
            } else {
                ensure_cap(out, &mut out_ptr, &mut out_cap, opos, len * 2);
                // SAFETY: ensure_cap guaranteed opos + len * 2 <= out_cap and the loop
                // writes at most 2 bytes per input byte (escape + byte) for `len` bytes.
                unsafe {
                    for &c in &p[i..j] {
                        if special_tbl[c as usize] {
                            *out_ptr.add(opos) = esc;
                            opos += 1;
                        }
                        *out_ptr.add(opos) = c;
                        opos += 1;
                    }
                }
            }
            st.state = 0;
            i = j;
        } else if plain_lit_tbl[c0 as usize] {
            let start_lit = i;
            let mut st_cur = SENT_TRANS[((st.state as usize) << 8) | (c0 as usize)];
            i += 1;
            while i < n {
                let c = p[i];
                if !plain_lit_tbl[c as usize] {
                    break;
                }
                st_cur = SENT_TRANS[((st_cur as usize) << 8) | (c as usize)];
                i += 1;
            }
            st.state = st_cur;
            let span_len = i - start_lit;
            ensure_cap(out, &mut out_ptr, &mut out_cap, opos, span_len);
            // SAFETY: start_lit + span_len == i <= n, so the source is inside `p`;
            // ensure_cap guaranteed opos + span_len <= out_cap; `p` and `out` never alias.
            unsafe {
                std::ptr::copy_nonoverlapping(p_ptr.add(start_lit), out_ptr.add(opos), span_len);
            }
            opos += span_len;
        } else {
            ensure_cap(out, &mut out_ptr, &mut out_cap, opos, 2);
            // SAFETY: ensure_cap guaranteed opos + 2 <= out_cap.
            unsafe {
                *out_ptr.add(opos) = esc;
                *out_ptr.add(opos + 1) = c0;
            }
            opos += 2;
            st.feed_byte(c0);
            i += 1;
        }
    }

    // SAFETY: opos <= capacity (every write went through ensure_cap) and every byte in
    // 0..opos was written either before the loop (header) or by the loop above.
    unsafe {
        out.set_len(opos);
    }
}

/// Fixed 22-byte `PW` stream header.
struct Header {
    flags: u8,
    n1: usize,
    n2: usize,
    esc: u8,
    fl_alt1: u8,
    fl_alt2: u8,
    fl_nosp: u8,
    fl_expsp: u8,
    orig_size: u64,
    num_words: usize,
}

/// Parses the `PW` header; `None` if `p` is too short, lacks the magic or announces more
/// members than its band sizes can name or [`encode`] keeps.
fn parse_header(p: &[u8]) -> Option<Header> {
    let (hdr, _) = p.split_first_chunk::<22>()?;
    let [m0, m1, flags, n1, n2, esc, fl_alt1, fl_alt2, fl_nosp, fl_expsp, rest @ ..] = *hdr;
    if m0 != b'P' || m1 != b'W' {
        return None;
    }
    let [s0, s1, s2, s3, s4, s5, s6, s7, w0, w1, w2, w3] = rest;
    let (n1, n2) = (n1 as usize, n2 as usize);
    let num_words = u32::from_le_bytes([w0, w1, w2, w3]) as usize;
    // The header has no `n3`: every lead byte from `n1 + n2` up starts a 3-byte code.
    let n3 = 128usize.saturating_sub(n1 + n2);
    if num_words > (n1 + n2 * 128 + n3 * 16384).min(MAX_DICT_WORDS) {
        return None;
    }
    Some(Header {
        flags,
        n1,
        n2,
        esc,
        fl_alt1,
        fl_alt2,
        fl_nosp,
        fl_expsp,
        orig_size: u64::from_le_bytes([s0, s1, s2, s3, s4, s5, s6, s7]),
        num_words,
    })
}

pub fn decode(p: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(p, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes: a stream that announces more is refused.
pub fn decode_bounded(p: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    let n = p.len();
    let Some(h) = parse_header(p) else {
        return false;
    };
    if h.num_words > (n - 22) / 2 || h.orig_size > max_out as u64 {
        return false;
    }
    let mut pos = 22usize;
    let Some((words, max_wl)) = parse_words(p, &mut pos, h.num_words, (h.flags & 1) != 0) else {
        return false;
    };
    decode_body(p, pos, &BodyCfg::of(&h), &words, max_wl, p, h.orig_size, out)
}

/// One dictionary member as the decoder holds it. Members longer than 8 bytes are read from
/// `off` in the word source (the stream itself, or a shared dictionary's bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DecWord {
    inline: [u8; 8],
    off: u32,
    len: u8,
    def_case: u8,
    src_case: u8,
    is_ascii: u8,
}

/// Header fields the body decoder needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BodyCfg {
    flags: u8,
    n1: usize,
    n2: usize,
    esc: u8,
    fl_alt1: u8,
    fl_alt2: u8,
    fl_nosp: u8,
    fl_expsp: u8,
}

impl BodyCfg {
    fn of(h: &Header) -> Self {
        Self {
            flags: h.flags,
            n1: h.n1,
            n2: h.n2,
            esc: h.esc,
            fl_alt1: h.fl_alt1,
            fl_alt2: h.fl_alt2,
            fl_nosp: h.fl_nosp,
            fl_expsp: h.fl_expsp,
        }
    }
}

/// Parses `num_words` word-list entries of `p` from `*pos`. Returns the members and the
/// longest member length.
fn parse_words(p: &[u8], pos: &mut usize, num_words: usize, pred_case: bool) -> Option<(Vec<DecWord>, usize)> {
    let n = p.len();
    let mut words: Vec<DecWord> = Vec::new();
    words.try_reserve_exact(num_words).ok()?;
    let mut max_wl = 0usize;

    for _ in 0..num_words {
        if *pos >= n {
            return None;
        }
        let wl = p[*pos] as usize;
        (*pos) += 1;
        if wl == 0 || wl > 32 || wl > n - *pos {
            return None;
        }
        if wl > max_wl {
            max_wl = wl;
        }
        let w = &p[(*pos)..(*pos) + wl];
        let mut pure_ascii = true;
        let mut first_up = false;
        let mut any_up = false;
        let mut any_lo = false;
        for (idx, &b) in w.iter().enumerate() {
            if b >= 0x80 {
                pure_ascii = false;
                break;
            }
            if idx == 0 {
                first_up = is_ascii_upper(b);
            } else if is_ascii_upper(b) {
                any_up = true;
            } else {
                any_lo = true;
            }
        }
        let form = if !pure_ascii {
            0i32
        } else if !first_up {
            if any_up { -1 } else { 0 }
        } else if !any_up {
            1
        } else if !any_lo && wl >= 2 {
            2
        } else {
            -1
        };
        let copy_n = wl.min(8);
        let inline = if (*pos) + 8 <= n {
            // SAFETY: *pos + 8 <= n == p.len(), and copy_n is in 1..=8 (wl >= 1 checked above).
            let raw = unsafe { (p.as_ptr().add(*pos) as *const u64).read_unaligned() };
            (raw & (u64::MAX >> ((8 - copy_n) * 8))).to_le_bytes()
        } else {
            let mut b = [0u8; 8];
            b[..copy_n].copy_from_slice(&w[..copy_n]);
            b
        };
        let src_case = if !pure_ascii {
            0
        } else if form >= 0 {
            form as u8
        } else {
            3
        };
        let def_case = if pred_case && pure_ascii && form >= 0 {
            form as u8
        } else {
            0
        };
        words.push(DecWord {
            inline,
            off: (*pos) as u32,
            len: wl as u8,
            def_case,
            src_case,
            is_ascii: if pure_ascii { 1 } else { 0 },
        });
        (*pos) += wl;
    }
    Some((words, max_wl))
}

/// Decodes the body of a `PW` stream (`p[pos..]`) with the dictionary `words`, whose long
/// spellings live in `wsrc`. Takes the AVX2 bitmap path ([`fast`]) when the CPU and the
/// header allow it; the result, every rejection included, is the one of
/// [`decode_body_scalar`].
#[allow(clippy::too_many_arguments)]
fn decode_body(
    p: &[u8],
    pos: usize,
    bc: &BodyCfg,
    words: &[DecWord],
    max_wl: usize,
    wsrc: &[u8],
    orig_size_u64: u64,
    out: &mut Vec<u8>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if orig_size_u64 >= fast::KERNEL_ROOM as u64 && fast::usable(bc) {
        return fast::decode_body(p, pos, bc, words, max_wl, wsrc, orig_size_u64, out);
    }
    decode_body_scalar(p, pos, bc, words, max_wl, wsrc, orig_size_u64, out)
}

/// The token-by-token body decoder: the reference for [`fast`], and the path for short
/// outputs, unusual control bytes and CPUs without AVX2.
#[allow(clippy::too_many_arguments)]
fn decode_body_scalar(
    p: &[u8],
    mut pos: usize,
    bc: &BodyCfg,
    words: &[DecWord],
    max_wl: usize,
    wsrc: &[u8],
    orig_size_u64: u64,
    out: &mut Vec<u8>,
) -> bool {
    let n = p.len();
    let BodyCfg { flags, n1, n2, esc, fl_alt1, fl_alt2, fl_nosp, fl_expsp } = *bc;
    let sent_flip = (flags & 2) != 0;
    let imp_space = (flags & 4) != 0;
    let num_words = words.len();
    let max_2b = n1 + n2 * 128;
    let max_possible = ((n - pos) as u64).saturating_mul((max_wl as u64) + 1);
    if orig_size_u64 > max_possible {
        return false;
    }
    let Ok(orig_size) = usize::try_from(orig_size_u64) else {
        return false;
    };

    out.clear();
    if out.try_reserve(orig_size).is_err() {
        return false;
    }
    let out_ptr = out.as_mut_ptr();
    let mut opos = 0usize;
    let mut st = SentState::new();
    let mut pending_alt: i32 = 0;

    // 0 = plain literal, 1 = fl_alt1, 2 = fl_alt2, 3 = esc
    let mut lit_kind = [0u8; 128];
    if (fl_alt2 as usize) < 128 {
        lit_kind[fl_alt2 as usize] = 2;
    }
    if (fl_alt1 as usize) < 128 {
        lit_kind[fl_alt1 as usize] = 1;
    }
    if (esc as usize) < 128 {
        lit_kind[esc as usize] = 3;
    }

    while pos < n {
        let c = p[pos];
        pos += 1;
        if c >= 128 {
            let lead = (c - 128) as usize;
            let id = if lead < n1 {
                lead
            } else if lead < n1 + n2 {
                if pos >= n || p[pos] < 128 {
                    return false;
                }
                let b1 = (p[pos] - 128) as usize;
                pos += 1;
                n1 + ((lead - n1) << 7) + b1
            } else {
                if pos + 1 >= n || p[pos] < 128 || p[pos + 1] < 128 {
                    return false;
                }
                let b1 = (p[pos] - 128) as usize;
                let b2 = (p[pos + 1] - 128) as usize;
                pos += 2;
                max_2b + ((lead - n1 - n2) << 14) + (b1 << 7) + b2
            };
            if id >= num_words {
                return false;
            }
            // SAFETY: id < num_words == words.len().
            let we = unsafe { *words.get_unchecked(id) };
            let wl = we.len as usize;
            if opos + wl > orig_size {
                return false;
            }
            let is_ascii = we.is_ascii != 0;
            let exp_c = expected_case(we.def_case, st.at_start(), sent_flip, is_ascii);
            let form = if is_ascii {
                (exp_c + pending_alt) % 3
            } else {
                0
            };
            pending_alt = 0;

            // SAFETY: out.capacity() >= orig_size (try_reserve above) and
            // opos + wl <= orig_size, so dst..dst+wl is inside the allocation; the
            // 8-byte inline copy is only taken when opos + 8 <= orig_size. The `p` source
            // range off..off+wl was bounds-checked when the dictionary was parsed.
            // `wd` covers exactly the wl bytes just written (wl >= 1, checked at parse),
            // and `out` is not otherwise accessed while `wd` is alive.
            let last_byte = unsafe {
                let dst = out_ptr.add(opos);
                if wl <= 8 {
                    if opos + 8 <= orig_size {
                        std::ptr::copy_nonoverlapping(we.inline.as_ptr(), dst, 8);
                    } else {
                        std::ptr::copy_nonoverlapping(we.inline.as_ptr(), dst, wl);
                    }
                } else {
                    std::ptr::copy_nonoverlapping(wsrc.as_ptr().add(we.off as usize), dst, wl);
                }
                let wd = std::slice::from_raw_parts_mut(dst, wl);
                if is_ascii && form as u8 != we.src_case {
                    transform_case(wd, we.src_case, form as u8);
                }
                wd[wl - 1]
            };
            st.finish_word(last_byte);
            opos += wl;

            if imp_space && pos < n {
                let nxt = p[pos];
                if nxt == fl_nosp {
                    pos += 1;
                } else if nxt == fl_expsp {
                    pos += 1;
                    if opos >= orig_size {
                        return false;
                    }
                    // SAFETY: opos < orig_size <= out.capacity().
                    unsafe {
                        *out_ptr.add(opos) = b' ';
                    }
                    opos += 1;
                    st.feed_byte(b' ');
                } else if nxt >= 128 || !is_nospace_punct(nxt) {
                    if opos >= orig_size {
                        return false;
                    }
                    // SAFETY: opos < orig_size <= out.capacity().
                    unsafe {
                        *out_ptr.add(opos) = b' ';
                    }
                    opos += 1;
                    st.feed_byte(b' ');
                }
            }
        } else {
            let kind = lit_kind[c as usize];
            if kind == 0 {
                if opos >= orig_size {
                    return false;
                }
                // SAFETY: opos < orig_size <= out.capacity().
                unsafe {
                    *out_ptr.add(opos) = c;
                }
                opos += 1;
                st.feed_byte(c);
                pending_alt = 0;
            } else if kind == 3 {
                if pos >= n || opos >= orig_size {
                    return false;
                }
                let lit = p[pos];
                pos += 1;
                // SAFETY: opos < orig_size <= out.capacity().
                unsafe {
                    *out_ptr.add(opos) = lit;
                }
                opos += 1;
                st.feed_byte(lit);
                pending_alt = 0;
            } else {
                pending_alt = kind as i32;
            }
        }
    }

    if opos == orig_size {
        // SAFETY: all orig_size bytes in 0..orig_size have been initialized.
        unsafe {
            out.set_len(orig_size);
        }
        true
    } else {
        false
    }
}

/// Bitmap-driven body decoder (AVX2). Each step classifies 64 input bytes into bit masks:
/// bytes that end a literal run (codes, escape, case flags), the implicit-space decision and
/// the consumed flag after a word, non-spaces, and the bytes after which a sentence starts.
/// Short members and their optional space fit in one 16-byte store. Longer members
/// use the original dictionary without interrupting the window. Only the input and
/// output tails need the token-by-token bounds checks of [`slow_token`].
#[cfg(target_arch = "x86_64")]
mod fast {
    use super::{
        BodyCfg, DecWord, NOSPACE_PUNCT_TBL, SENT_TRANS, WORD_END_STATE, decode_body_scalar, expected_case,
        is_nospace_punct, transform_case,
    };
    use std::arch::x86_64::*;

    /// At most 16 literals, a 32-byte member and a space per step (`16 + 33 = 49 <= 64`).
    pub(super) const KERNEL_ROOM: usize = 64;
    /// Classify 64 bytes. A 16-byte literal load may start as late as offset 56.
    pub(super) const WINDOW: usize = 56 + 16;

    /// A short spelling followed by a space. ASCII spellings are lowercased, other
    /// bytes are verbatim. Longer members use only the metadata. No padding: a single
    /// SIMD load reads the entire entry, including the three initialized fields.
    #[repr(C, align(16))]
    #[derive(Clone, Copy, Debug)]
    struct Fw {
        b: [u8; 13],
        len: u8,
        cls: u8,
        /// Sentence state without a space (low nibble) and with one (high nibble).
        ends: u8,
    }

    /// XOR masks that turn a lowercase alphabetic member into case form 0, 1 or 2.
    static CASEX: [[u8; 16]; 4] = {
        let mut t = [[0u8; 16]; 4];
        t[1][0] = 0x20;
        let mut i = 0;
        while i < 16 {
            t[2][i] = 0x20;
            i += 1;
        }
        t
    };

    /// Byte masks keeping bytes `0..wl` of a 16-byte load for `wl` in `0..=12`.
    static PREFIX_MASK: [[u8; 16]; 13] = {
        let mut t = [[0u8; 16]; 13];
        let mut wl = 0usize;
        while wl < 13 {
            let mut i = 0usize;
            while i < wl {
                t[wl][i] = 0xff;
                i += 1;
            }
            wl += 1;
        }
        t
    };

    const _: () = {
        let mut c = 0usize;
        while c < 256 {
            let end = WORD_END_STATE[c];
            assert!(SENT_TRANS[(end as usize) << 8 | b' ' as usize] == ((end == 2) as u8));
            c += 1;
        }
    };

    /// `true` when the fast path may decode a body with this header on this CPU.
    ///
    /// The control bytes must be bytes `analyze` can pick: below 32 and neither `\n` nor `\r`.
    /// The sentence masks read the byte before a literal run, which may be a consumed control
    /// byte; with these values it is never a sentence byte (`.!?>[=`, newline, space). Any
    /// other header goes to the scalar decoder.
    pub(super) fn usable(bc: &BodyCfg) -> bool {
        let ctl_ok = [bc.esc, bc.fl_alt1, bc.fl_alt2, bc.fl_nosp, bc.fl_expsp]
            .iter()
            .all(|&c| c < 32 && c != b'\n' && c != b'\r');
        ctl_ok && avx2()
    }

    fn avx2() -> bool {
        #[cfg(target_feature = "avx2")]
        {
            true
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            std::is_x86_feature_detected!("avx2")
        }
    }

    /// Reusable per-dictionary tables of the AVX2 kernel (cacheable on [`super::SharedPwDict`]).
    #[derive(Clone, Debug)]
    pub(super) struct DictTab {
        fw: Vec<Fw>,
        /// Per lead byte - 128: base id (bits 0-31), shift of the 14-bit tail (32-36),
        /// required high bits of bytes 1 and 2 (48-63).
        lead: [u64; 128],
        /// Case form by `pend << 3 | cls << 1 | at_start`.
        form: [u8; 64],
        /// Nibble table for `(NOSPACE_PUNCT \ {expsp}) U {nosp}` (`!in_set64` = implicit space).
        nospc_lo: [u8; 16],
        /// Enabled `u64::MAX` when `alt1 != esc && alt2 != esc`, else `0` so `esc` keeps priority.
        alt_mask: u64,
        /// Signed byte thresholds for two- and three-byte codes. High bytes
        /// compare as -128..=-1, so a band past the last lead has threshold 0.
        lim1: i8,
        lim2: i8,
        esc: u8,
        alt1: u8,
        alt2: u8,
        nosp: u8,
        expsp: u8,
        imp: bool,
    }

    impl DictTab {
        pub(super) fn new(bc: &BodyCfg, words: &[DecWord], wsrc: &[u8]) -> Option<Self> {
            if !usable(bc) {
                return None;
            }
            // SAFETY: usable(bc) verified AVX2 support.
            let fw = unsafe { build_fw_vec(words, wsrc)? };
            let (n1, n2) = (bc.n1, bc.n2);
            let max_2b = n1 + n2 * 128;
            let mut lead = [0u64; 128];
            for (l, e) in lead.iter_mut().enumerate() {
                // Same bands as decode_body_scalar, computed in usize: no wrap for any n1, n2.
                *e = if l < n1 {
                    l as u64 | 14 << 32
                } else if l < n1 + n2 {
                    (n1 + ((l - n1) << 7)) as u64 | 7 << 32 | 0x0080 << 48
                } else {
                    (max_2b + ((l - n1 - n2) << 14)) as u64 | 0x8080 << 48
                };
            }
            let sent_flip = bc.flags & 2 != 0;
            let mut form = [0u8; 64];
            for pend in 0..3usize {
                for cls in 0..4u8 {
                    for start in 0..2usize {
                        form[pend << 3 | (cls as usize) << 1 | start] = if cls == 3 {
                            0
                        } else {
                            ((expected_case(cls, start != 0, sent_flip, true) + pend as i32) % 3) as u8
                        };
                    }
                }
            }
            let mut nospc_lo = [0u8; 16];
            for c in 0..128u8 {
                if c == bc.fl_nosp || (c != bc.fl_expsp && NOSPACE_PUNCT_TBL[c as usize]) {
                    nospc_lo[(c & 15) as usize] |= 1 << (c >> 4);
                }
            }
            let alt_mask = if bc.fl_alt1 != bc.esc && bc.fl_alt2 != bc.esc {
                u64::MAX
            } else {
                0
            };
            Some(DictTab {
                fw,
                lead,
                form,
                nospc_lo,
                alt_mask,
                lim1: (n1.min(128) as i16 - 128) as i8,
                lim2: ((n1 + n2).min(128) as i16 - 128) as i8,
                esc: bc.esc,
                alt1: bc.fl_alt1,
                alt2: bc.fl_alt2,
                nosp: bc.fl_nosp,
                expsp: bc.fl_expsp,
                imp: bc.flags & 4 != 0,
            })
        }

        fn for_stream(bc: &BodyCfg, words: &[DecWord], wsrc: &[u8], body_len: usize) -> Option<Self> {
            // Avoid scanning a large dictionary for a tiny body.
            if body_len < WINDOW || body_len < words.len() {
                return None;
            }
            Self::new(bc, words, wsrc)
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn build_fw_vec(words: &[DecWord], wsrc: &[u8]) -> Option<Vec<Fw>> {
        let mut fw: Vec<Fw> = Vec::new();
        fw.try_reserve_exact(words.len()).ok()?;
        let dst = fw.as_mut_ptr();
        let wlen = wsrc.len();
        let wptr = wsrc.as_ptr();
        let shift_a = _mm_set1_epi8((128u8.wrapping_sub(b'A')) as i8);
        let lim_z = _mm_set1_epi8(i8::MIN + 26);
        let bit20 = _mm_set1_epi8(0x20);
        let zero = _mm_setzero_si128();
        for (i, we) in words.iter().enumerate() {
            let wl = we.len as usize;
            let off = we.off as usize;
            let ascii = we.is_ascii != 0;
            let cls = if ascii { we.def_case } else { 3 };
            let last = wsrc[off + wl - 1];
            let end = WORD_END_STATE[last as usize];
            let ends = end | (((end == 2) as u8) << 4);
            // SAFETY: fw has capacity == words.len() and i < words.len().
            let slot = unsafe { dst.add(i) };
            if wl < 13 {
                if off + 16 <= wlen {
                    // SAFETY: off + 16 <= wsrc.len(), slot is 16-byte aligned, wl <= 12.
                    unsafe {
                        let raw = _mm_loadu_si128(wptr.add(off).cast());
                        let v = if ascii {
                            let up = _mm_cmpgt_epi8(lim_z, _mm_add_epi8(raw, shift_a));
                            _mm_or_si128(raw, _mm_and_si128(up, bit20))
                        } else {
                            raw
                        };
                        let m = _mm_loadu_si128(PREFIX_MASK[wl].as_ptr().cast());
                        _mm_store_si128(slot.cast(), _mm_and_si128(v, m));
                        (*slot).b[wl] = b' ';
                        (*slot).len = we.len;
                        (*slot).cls = cls;
                        (*slot).ends = ends;
                    }
                } else {
                    let mut f = Fw { b: [0; 13], len: we.len, cls, ends };
                    f.b[wl] = b' ';
                    f.b[..wl].copy_from_slice(&wsrc[off..off + wl]);
                    if ascii {
                        f.b[..wl].make_ascii_lowercase();
                    }
                    // SAFETY: slot is within reserved capacity.
                    unsafe { slot.write(f) };
                }
            } else {
                // SAFETY: slot is within reserved capacity and 16-byte aligned.
                unsafe {
                    _mm_store_si128(slot.cast(), zero);
                    (*slot).len = we.len;
                    (*slot).cls = cls;
                    (*slot).ends = ends;
                }
            }
        }
        // SAFETY: every element in 0..words.len() was initialized above.
        unsafe { fw.set_len(words.len()) };
        Some(fw)
    }

    /// Kernel state, carried across the slow path.
    #[derive(Clone, Copy)]
    struct St {
        pos: usize,
        opos: usize,
        /// Sentence state (`SentState::state`).
        st: usize,
        /// Pending case flag (0, 1 or 2).
        pend: usize,
    }

    /// Masks of one 64-byte window; bit i is input byte i.
    #[derive(Clone, Copy)]
    struct Win {
        /// Ends a literal run: >= 128, escape or case flag.
        h: u64,
        /// Case flag (`alt1` or `alt2`, not `esc`) immediately followed by a code byte (`>= 128`).
        alt_code: u64,
        /// At code leads only: at least two bytes, or three bytes, respectively.
        wide: u64,
        triple: u64,
        /// Right after a word: an implicit space goes first.
        spc: u64,
        /// Right after a word: the byte is consumed (no-space or explicit-space flag).
        con: u64,
        /// Not a space.
        nsp: u64,
        /// Shifted by one: a sentence starts right after byte i - 1 (newline, `[[`, `==`).
        a: u64,
        /// Shifted by one: byte i - 1 is `.`, `!`, `?` or `>` (start after a space).
        s1: u64,
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn mask64(a: __m256i, b: __m256i) -> u64 {
        (_mm256_movemask_epi8(a) as u32 as u64) | ((_mm256_movemask_epi8(b) as u32 as u64) << 32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eq64(v: [__m256i; 2], c: u8) -> u64 {
        let x = _mm256_set1_epi8(c as i8);
        mask64(_mm256_cmpeq_epi8(v[0], x), _mm256_cmpeq_epi8(v[1], x))
    }

    /// Bytes of `v` in the 7-bit set given by the nibble table `lo` (bit `c >> 4` of
    /// `lo[c & 15]`); bytes >= 128 are never in it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn in_set64(v: [__m256i; 2], lo: &[u8; 16]) -> u64 {
        const HI: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: both tables are 16 readable bytes.
        let (lt, ht) = unsafe { (_mm_loadu_si128(lo.as_ptr().cast()), _mm_loadu_si128(HI.as_ptr().cast())) };
        let (lt, ht) = (_mm256_broadcastsi128_si256(lt), _mm256_broadcastsi128_si256(ht));
        let m0f = _mm256_set1_epi8(0x0f);
        let z = _mm256_setzero_si256();
        let out = |x: __m256i| {
            let hn = _mm256_and_si256(_mm256_srli_epi16::<4>(x), m0f);
            _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(lt, x), _mm256_shuffle_epi8(ht, hn)), z)
        };
        !mask64(out(v[0]), out(v[1]))
    }

    /// Classifies the 64 bytes at `p`.
    ///
    /// # Safety
    /// `p..p + 64` must be readable.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn classify<const IMP: bool>(p: *const u8, t: &DictTab) -> Win {
        // SAFETY: the caller guarantees 64 readable bytes at p.
        let v = unsafe { [_mm256_loadu_si256(p.cast()), _mm256_loadu_si256(p.add(32).cast())] };
        let code = mask64(v[0], v[1]);
        let a1 = _mm256_set1_epi8(t.alt1 as i8);
        let a2 = _mm256_set1_epi8(t.alt2 as i8);
        let esc = _mm256_set1_epi8(t.esc as i8);
        let alt0 = _mm256_or_si256(_mm256_cmpeq_epi8(v[0], a1), _mm256_cmpeq_epi8(v[0], a2));
        let alt1 = _mm256_or_si256(_mm256_cmpeq_epi8(v[1], a1), _mm256_cmpeq_epi8(v[1], a2));
        let h0 = _mm256_or_si256(_mm256_or_si256(v[0], _mm256_cmpeq_epi8(v[0], esc)), alt0);
        let h1 = _mm256_or_si256(_mm256_or_si256(v[1], _mm256_cmpeq_epi8(v[1], esc)), alt1);
        let h = mask64(h0, h1);
        let alt_code = mask64(alt0, alt1) & t.alt_mask & (code >> 1);
        let (spc, con) = if IMP {
            let spc = !in_set64(v, &t.nospc_lo);
            let ns = _mm256_set1_epi8(t.nosp as i8);
            let es = _mm256_set1_epi8(t.expsp as i8);
            let c0 = _mm256_or_si256(_mm256_cmpeq_epi8(v[0], ns), _mm256_cmpeq_epi8(v[0], es));
            let c1 = _mm256_or_si256(_mm256_cmpeq_epi8(v[1], ns), _mm256_cmpeq_epi8(v[1], es));
            (spc, mask64(c0, c1))
        } else {
            (0, 0)
        };
        let nsp = !eq64(v, b' ');
        let newline = |x| {
            _mm256_or_si256(
                _mm256_cmpeq_epi8(x, _mm256_set1_epi8(b'\n' as i8)),
                _mm256_cmpeq_epi8(x, _mm256_set1_epi8(b'\r' as i8)),
            )
        };
        let nl = mask64(newline(v[0]), newline(v[1]));
        let br = _mm256_set1_epi8(b'[' as i8);
        let eqc = _mm256_set1_epi8(b'=' as i8);
        let be = mask64(
            _mm256_or_si256(_mm256_cmpeq_epi8(v[0], br), _mm256_cmpeq_epi8(v[0], eqc)),
            _mm256_or_si256(_mm256_cmpeq_epi8(v[1], br), _mm256_cmpeq_epi8(v[1], eqc)),
        );
        let dbl = if (be & (be << 1)) == 0 {
            0
        } else {
            let b1 = eq64(v, b'[');
            let b2 = eq64(v, b'=');
            (b1 & (b1 << 1)) | (b2 & (b2 << 1))
        };
        let a = nl | dbl;
        // Bit (c >> 4) at index (c & 15) for ! . > ?
        let s1 = in_set64(v, &[0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8]);
        let wider = |limit: i8| {
            let below = |x| _mm256_cmpgt_epi8(_mm256_set1_epi8(limit), x);
            !mask64(below(v[0]), below(v[1]))
        };
        Win { h, alt_code, wide: wider(t.lim1), triple: wider(t.lim2), spc, con, nsp, a: a << 1, s1: s1 << 1 }
    }

    /// Sentence state after the `r` bytes at `p`.
    ///
    /// # Safety
    /// `p..p + r` must be readable.
    #[inline(always)]
    unsafe fn walk(mut st: usize, p: *const u8, r: usize) -> usize {
        for j in 0..r {
            // SAFETY: j < r, readable per the caller.
            let c = unsafe { *p.add(j) } as usize;
            st = SENT_TRANS[(st & 7) << 8 | c] as usize;
        }
        st
    }

    /// Sentence-start bit after the `len` (<= 16) plain literals at window offset `q`, when
    /// the state before them is the neutral state 0 (class 0, not at a start).
    #[inline(always)]
    fn start_after(m: &Win, q: u32, len: u32) -> usize {
        let nz = (m.nsp >> q) & ((1u64 << len) - 1);
        let j = 64 - nz.leading_zeros();
        let at = q + j;
        (((m.a >> at) | ((m.s1 >> at) & (j < len) as u64)) & 1) as usize
    }

    /// Dispatch once per output buffer so explicit-spacing streams need no
    /// implicit-space classification, space stores or consumed-flag dependency.
    ///
    /// # Safety
    /// AVX2 must be available and `dst..dst + olim + KERNEL_ROOM` writable.
    unsafe fn run(
        p: &[u8],
        dst: *mut u8,
        olim: usize,
        t: &DictTab,
        words: &[DecWord],
        wsrc: &[u8],
        s: &mut St,
    ) -> bool {
        // SAFETY: the caller guarantees AVX2 and the output range for either variant.
        unsafe {
            if t.imp {
                kernel::<true>(p, dst, olim, t, words, wsrc, s)
            } else {
                kernel::<false>(p, dst, olim, t, words, wsrc, s)
            }
        }
    }

    /// Returns false on an invalid dictionary code. Leaves the tail to slow_token.
    ///
    /// # Safety
    /// Same as [`run`].
    #[target_feature(enable = "avx2")]
    unsafe fn kernel<const IMP: bool>(
        p: &[u8],
        dst: *mut u8,
        olim: usize,
        t: &DictTab,
        words: &[DecWord],
        wsrc: &[u8],
        s: &mut St,
    ) -> bool {
        debug_assert_eq!(words.len(), t.fw.len());
        let pp = p.as_ptr();
        let St { mut pos, mut opos, mut st, mut pend } = *s;
        // SAFETY (whole loop): pos + WINDOW <= p.len() (WINDOW == 72). The 64-byte classification,
        // 16-byte literal load at q <= 55 and 8-byte read at q2 <= 59 all fit.
        // qc <= 60 and q3 <= 63. At opos <= olim the widest step writes 16 + 32 + 1 bytes.
        while pos + WINDOW <= p.len() && opos <= olim {
            let wp = unsafe { pp.add(pos) };
            let m = unsafe { classify::<IMP>(wp, t) };
            let mut q = 0u32;
            while q <= 55 && opos <= olim {
                let rp = unsafe { wp.add(q as usize) };
                let h = m.h >> q;
                let r = if h & 1 != 0 {
                    0
                } else {
                    unsafe { _mm_storeu_si128(dst.add(opos).cast(), _mm_loadu_si128(rp.cast())) };
                    h.trailing_zeros()
                };
                if r > 16 || q + r > 59 {
                    // Reclassify if the next token or its lookahead may straddle
                    // the window. At q <= 43 this guard implies r > 16.
                    if q > 43 {
                        break;
                    }
                    st = if st == 0 {
                        let last = unsafe { *rp.add(15) };
                        WORD_END_STATE[last as usize] as usize | start_after(&m, q, 16)
                    } else {
                        unsafe { walk(st, rp, 16) }
                    };
                    q += 16;
                    opos += 16;
                    pend = 0;
                    continue;
                }
                let q2 = q + r;
                let step_alt = ((m.alt_code >> q2) & 1) as u32;
                let qc = q2 + step_alt;
                let u = unsafe { (wp.add(q2 as usize) as *const u64).read_unaligned() };
                let w = (u >> (step_alt << 3)) as u32;
                let c = (w & 255) as usize;
                if c < 128 {
                    // r literals, then the escape or a lone case flag (step_alt == 0).
                    if r != 0 {
                        st = if st == 0 {
                            let last = unsafe { *rp.add(r as usize - 1) };
                            WORD_END_STATE[last as usize] as usize | start_after(&m, q, r)
                        } else {
                            unsafe { walk(st, rp, r as usize) }
                        };
                    }
                    opos += r as usize;
                    if c as u8 == t.esc {
                        let l = ((w >> 8) & 255) as usize;
                        unsafe { *dst.add(opos) = l as u8 };
                        opos += 1;
                        st = SENT_TRANS[(st & 7) << 8 | l] as usize;
                        pend = 0;
                        q = q2 + 2;
                    } else {
                        pend = if c as u8 == t.alt1 { 1 } else { 2 };
                        q = q2 + 1;
                    }
                    continue;
                }
                let li = t.lead[(c - 128) & 127];
                let req = (li >> 48) as u32;
                let x = ((w >> 8) & 0x7f) << 7 | ((w >> 16) & 0x7f);
                let id = (li as u32 as usize) + (x >> ((li >> 32) & 31)) as usize;
                let Some(e) = t.fw.get(id) else {
                    return false;
                };
                if (w >> 8) & req != req {
                    return false;
                }
                // Advance independently of the lead-table load and dictionary lookup.
                let q3 = qc + 1 + ((m.wide >> qc) & 1) as u32 + ((m.triple >> qc) & 1) as u32;
                let start = if r == 0 {
                    st & 1
                } else if st == 0 {
                    start_after(&m, q, r)
                } else {
                    (unsafe { walk(st, rp, r as usize) }) & 1
                };
                let p0 = if r > 0 { 0 } else { pend };
                let alt_p = 1 + ((u as u8 != t.alt1) as usize);
                let use_pend = if step_alt != 0 { alt_p } else { p0 };
                let form = t.form[(use_pend << 3 | (e.cls as usize) << 1 | start) & 63] as usize;
                let o2 = opos + r as usize;
                if (e.len as usize) < e.b.len() {
                    let bytes = unsafe { _mm_load_si128((e as *const Fw).cast()) };
                    let case = unsafe { _mm_loadu_si128(CASEX[form & 3].as_ptr().cast()) };
                    // Translate a..z to -128..=-103. Only those bytes may be
                    // flipped: digits, punctuation and the appended space survive.
                    let shifted = _mm_add_epi8(bytes, _mm_set1_epi8((128 - b'a') as i8));
                    let lower = _mm_cmpgt_epi8(_mm_set1_epi8(i8::MIN + 26), shifted);
                    let v = _mm_xor_si128(bytes, _mm_and_si128(case, lower));
                    unsafe { _mm_storeu_si128(dst.add(o2).cast(), v) };
                } else {
                    unsafe { emit_long(words.get_unchecked(id), wsrc, form, dst.add(o2)) };
                    if IMP {
                        unsafe { *dst.add(o2 + e.len as usize) = b' ' };
                    }
                }
                let o3 = o2 + e.len as usize;

                if IMP {
                    let space = ((m.spc >> q3) & 1) as usize;
                    opos = o3 + space;
                    q = q3 + ((m.con >> q3) & 1) as u32;
                    st = ((e.ends >> (space * 4)) & 7) as usize;
                } else {
                    opos = o3;
                    q = q3;
                    st = (e.ends & 7) as usize;
                }
                pend = 0;
            }
            pos += q as usize;
        }
        *s = St { pos, opos, st, pend };
        true
    }

    /// # Safety
    /// `dst` has room for the member and is disjoint from the word source.
    #[cold]
    unsafe fn emit_long(we: &DecWord, wsrc: &[u8], form: usize, dst: *mut u8) {
        let wl = we.len as usize;
        let src = &wsrc[we.off as usize..we.off as usize + wl];
        // SAFETY: the caller provides wl writable bytes disjoint from src.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, wl) };
        if we.is_ascii != 0 && form != we.src_case as usize {
            // SAFETY: the copy initialized all wl bytes and no other access overlaps.
            transform_case(unsafe { std::slice::from_raw_parts_mut(dst, wl) }, we.src_case, form as u8);
        }
    }

    /// One token of [`decode_body_scalar`], with the same checks.
    fn slow_token(
        p: &[u8],
        bc: &BodyCfg,
        words: &[DecWord],
        wsrc: &[u8],
        out_ptr: *mut u8,
        orig_size: usize,
        s: &mut St,
    ) -> bool {
        let n = p.len();
        let BodyCfg { flags, n1, n2, esc, fl_alt1, fl_alt2, fl_nosp, fl_expsp } = *bc;
        let c = p[s.pos];
        s.pos += 1;
        if c >= 128 {
            let lead = (c - 128) as usize;
            let id = if lead < n1 {
                lead
            } else if lead < n1 + n2 {
                if s.pos >= n || p[s.pos] < 128 {
                    return false;
                }
                let b1 = (p[s.pos] - 128) as usize;
                s.pos += 1;
                n1 + ((lead - n1) << 7) + b1
            } else {
                if s.pos + 1 >= n || p[s.pos] < 128 || p[s.pos + 1] < 128 {
                    return false;
                }
                let b1 = (p[s.pos] - 128) as usize;
                let b2 = (p[s.pos + 1] - 128) as usize;
                s.pos += 2;
                n1 + n2 * 128 + ((lead - n1 - n2) << 14) + (b1 << 7) + b2
            };
            let Some(we) = words.get(id) else {
                return false;
            };
            let wl = we.len as usize;
            if s.opos + wl > orig_size {
                return false;
            }
            let is_ascii = we.is_ascii != 0;
            let exp_c = expected_case(we.def_case, s.st & 1 != 0, flags & 2 != 0, is_ascii);
            let form = if is_ascii { (exp_c + s.pend as i32) % 3 } else { 0 };
            s.pend = 0;
            let src = if wl <= 8 {
                Some(&we.inline[..wl])
            } else {
                wsrc.get(we.off as usize..we.off as usize + wl)
            };
            let Some(src) = src else {
                return false;
            };
            // SAFETY: s.opos + wl <= orig_size <= the capacity of the output buffer, which `src`
            // never aliases. The slice covers the `wl` bytes just written, and the buffer is not
            // otherwise accessed while `wd` is alive.
            let wd = unsafe {
                let dst = out_ptr.add(s.opos);
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, wl);
                std::slice::from_raw_parts_mut(dst, wl)
            };
            if is_ascii && form as u8 != we.src_case {
                transform_case(wd, we.src_case, form as u8);
            }
            s.st = WORD_END_STATE[wd[wl - 1] as usize] as usize;
            s.opos += wl;

            if flags & 4 != 0 && s.pos < n {
                let nxt = p[s.pos];
                let space = if nxt == fl_nosp {
                    s.pos += 1;
                    false
                } else if nxt == fl_expsp {
                    s.pos += 1;
                    true
                } else {
                    nxt >= 128 || !is_nospace_punct(nxt)
                };
                if space {
                    if s.opos >= orig_size {
                        return false;
                    }
                    // SAFETY: s.opos < orig_size <= capacity.
                    unsafe { *out_ptr.add(s.opos) = b' ' };
                    s.opos += 1;
                    s.st = SENT_TRANS[(s.st & 7) << 8 | b' ' as usize] as usize;
                }
            }
        } else {
            // Same priority as decode_body_scalar's lit_kind: escape, then flag 1, then 2.
            let lit = if c == esc {
                if s.pos >= n || s.opos >= orig_size {
                    return false;
                }
                s.pos += 1;
                p[s.pos - 1]
            } else if c == fl_alt1 {
                s.pend = 1;
                return true;
            } else if c == fl_alt2 {
                s.pend = 2;
                return true;
            } else {
                if s.opos >= orig_size {
                    return false;
                }
                c
            };
            // SAFETY: s.opos < orig_size <= capacity (checked above).
            unsafe { *out_ptr.add(s.opos) = lit };
            s.opos += 1;
            s.st = SENT_TRANS[(s.st & 7) << 8 | lit as usize] as usize;
            s.pend = 0;
        }
        true
    }

    /// [`decode_body_scalar`] through the kernel using a prebuilt [`DictTab`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_body_with_tab(
        p: &[u8],
        pos: usize,
        bc: &BodyCfg,
        t: &DictTab,
        words: &[DecWord],
        wsrc: &[u8],
        orig_size: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        let n = p.len();
        out.clear();
        if out.try_reserve(orig_size).is_err() {
            return false;
        }
        let out_ptr = out.as_mut_ptr();
        let mut s = St { pos, opos: 0, st: 1, pend: 0 };
        if let Some(olim) = orig_size.checked_sub(KERNEL_ROOM) {
            // SAFETY: DictTab::new checked usable() (AVX2). Capacity >= olim + KERNEL_ROOM.
            if !unsafe { run(p, out_ptr, olim, t, words, wsrc, &mut s) } {
                return false;
            }
        }
        while s.pos < n {
            if !slow_token(p, bc, words, wsrc, out_ptr, orig_size, &mut s) {
                return false;
            }
        }
        if s.opos == orig_size {
            // SAFETY: every byte in 0..orig_size has been written: each step writes its
            // bytes at the current output position before advancing past them.
            unsafe { out.set_len(orig_size) };
            true
        } else {
            false
        }
    }

    /// [`decode_body_scalar`] through the kernel. Only called when [`usable`] holds.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_body(
        p: &[u8],
        pos: usize,
        bc: &BodyCfg,
        words: &[DecWord],
        max_wl: usize,
        wsrc: &[u8],
        orig_size_u64: u64,
        out: &mut Vec<u8>,
    ) -> bool {
        let n = p.len();
        let max_possible = ((n - pos) as u64).saturating_mul((max_wl as u64) + 1);
        if orig_size_u64 > max_possible {
            return false;
        }
        let Ok(orig_size) = usize::try_from(orig_size_u64) else {
            return false;
        };
        let Some(t) = DictTab::for_stream(bc, words, wsrc, n - pos) else {
            return decode_body_scalar(p, pos, bc, words, max_wl, wsrc, orig_size_u64, out);
        };
        decode_body_with_tab(p, pos, bc, &t, words, wsrc, orig_size, out)
    }

    /// Output bytes [`decodes_to_body`] decodes between two comparisons with the wanted text.
    pub(super) const CHECK_CHUNK: usize = 8 << 10;

    /// `decodes_to_body_scalar` through the kernel using a prebuilt [`DictTab`].
    pub(super) fn decodes_to_body_with_tab(
        p: &[u8],
        pos: usize,
        bc: &BodyCfg,
        t: &DictTab,
        words: &[DecWord],
        wsrc: &[u8],
        want: &[u8],
    ) -> bool {
        let n = p.len();
        let mut buf = [0u8; CHECK_CHUNK + KERNEL_ROOM];
        let mut matched = 0usize;
        let mut s = St { pos, opos: 0, st: 1, pend: 0 };
        while s.pos < n {
            if s.opos <= CHECK_CHUNK && s.pos + WINDOW <= n {
                // SAFETY: DictTab::new checked AVX2, and buf has CHECK_CHUNK + KERNEL_ROOM bytes.
                if !unsafe { run(p, buf.as_mut_ptr(), CHECK_CHUNK, t, words, wsrc, &mut s) } {
                    return false;
                }
            }
            if s.opos > CHECK_CHUNK {
                if want.get(matched..matched + s.opos) != Some(&buf[..s.opos]) {
                    return false;
                }
                matched += s.opos;
                s.opos = 0;
                continue;
            }
            if s.pos < n && !slow_token(p, bc, words, wsrc, buf.as_mut_ptr(), buf.len(), &mut s) {
                return false;
            }
        }
        want[matched..] == buf[..s.opos]
    }

    /// `decodes_to_body_scalar` through the kernel: decodes into a small stack buffer and
    /// compares it with `want` each time it fills up, so the check never holds the output.
    /// `None` to use the scalar path for small inputs or allocation failure.
    pub(super) fn decodes_to_body(
        p: &[u8],
        pos: usize,
        bc: &BodyCfg,
        words: &[DecWord],
        wsrc: &[u8],
        want: &[u8],
    ) -> Option<bool> {
        let n = p.len();
        let t = DictTab::for_stream(bc, words, wsrc, n - pos)?;
        Some(decodes_to_body_with_tab(p, pos, bc, &t, words, wsrc, want))
    }
}

/// Streaming verification that `decode(p)` equals `want`, without allocating the output.
pub fn decodes_to(p: &[u8], want: &[u8]) -> bool {
    let n = p.len();
    let Some(h) = parse_header(p) else {
        return false;
    };
    if h.orig_size != want.len() as u64 {
        return false;
    }
    if h.num_words > (n - 22) / 2 {
        return false;
    }
    let mut pos = 22usize;
    let Some((words, _)) = parse_words(p, &mut pos, h.num_words, (h.flags & 1) != 0) else {
        return false;
    };
    decodes_to_body(p, pos, &BodyCfg::of(&h), &words, p, want)
}

/// `true` when the body `p[pos..]` decodes to exactly `want`. Takes the AVX2 path ([`fast`])
/// under the same conditions as [`decode_body`]; the verdict is the one of
/// [`decodes_to_body_scalar`].
fn decodes_to_body(p: &[u8], pos: usize, bc: &BodyCfg, words: &[DecWord], wsrc: &[u8], want: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if want.len() >= fast::KERNEL_ROOM
        && fast::usable(bc)
        && let Some(verdict) = fast::decodes_to_body(p, pos, bc, words, wsrc, want)
    {
        return verdict;
    }
    decodes_to_body_scalar(p, pos, bc, words, wsrc, want)
}

/// [`decode_body_scalar`] that compares with `want` instead of writing: the reference for the
/// kernel check in [`fast`], and the path where that one does not apply.
fn decodes_to_body_scalar(
    p: &[u8],
    mut pos: usize,
    bc: &BodyCfg,
    words: &[DecWord],
    wsrc: &[u8],
    want: &[u8],
) -> bool {
    let n = p.len();
    let BodyCfg { flags, n1, n2, esc, fl_alt1, fl_alt2, fl_nosp, fl_expsp } = *bc;
    let sent_flip = (flags & 2) != 0;
    let imp_space = (flags & 4) != 0;
    let num_words = words.len();
    let max_2b = n1 + n2 * 128;
    let orig_size = want.len();
    let mut opos = 0usize;
    let mut st = SentState::new();
    let mut pending_alt: i32 = 0;
    let mut wbuf = [0u8; 32];

    let mut lit_kind = [0u8; 128];
    if (fl_alt2 as usize) < 128 {
        lit_kind[fl_alt2 as usize] = 2;
    }
    if (fl_alt1 as usize) < 128 {
        lit_kind[fl_alt1 as usize] = 1;
    }
    if (esc as usize) < 128 {
        lit_kind[esc as usize] = 3;
    }

    while pos < n {
        let c = p[pos];
        pos += 1;
        if c >= 128 {
            let lead = (c - 128) as usize;
            let id = if lead < n1 {
                lead
            } else if lead < n1 + n2 {
                if pos >= n || p[pos] < 128 {
                    return false;
                }
                let b1 = (p[pos] - 128) as usize;
                pos += 1;
                n1 + ((lead - n1) << 7) + b1
            } else {
                if pos + 1 >= n || p[pos] < 128 || p[pos + 1] < 128 {
                    return false;
                }
                let b1 = (p[pos] - 128) as usize;
                let b2 = (p[pos + 1] - 128) as usize;
                pos += 2;
                max_2b + ((lead - n1 - n2) << 14) + (b1 << 7) + b2
            };
            if id >= num_words {
                return false;
            }
            // SAFETY: id < num_words == words.len().
            let we = unsafe { *words.get_unchecked(id) };
            let wl = we.len as usize;
            if opos + wl > orig_size {
                return false;
            }
            let is_ascii = we.is_ascii != 0;
            let exp_c = expected_case(we.def_case, st.at_start(), sent_flip, is_ascii);
            let form = if is_ascii {
                (exp_c + pending_alt) % 3
            } else {
                0
            };
            pending_alt = 0;

            let target = &want[opos..opos + wl];
            let last_byte = if is_ascii && form as u8 != we.src_case {
                if wl <= 8 {
                    wbuf[..wl].copy_from_slice(&we.inline[..wl]);
                } else {
                    wbuf[..wl].copy_from_slice(&wsrc[we.off as usize..we.off as usize + wl]);
                }
                transform_case(&mut wbuf[..wl], we.src_case, form as u8);
                if &wbuf[..wl] != target {
                    return false;
                }
                wbuf[wl - 1]
            } else {
                let src_w = if wl <= 8 {
                    &we.inline[..wl]
                } else {
                    &wsrc[we.off as usize..we.off as usize + wl]
                };
                if src_w != target {
                    return false;
                }
                src_w[wl - 1]
            };
            st.finish_word(last_byte);
            opos += wl;

            if imp_space && pos < n {
                let nxt = p[pos];
                if nxt == fl_nosp {
                    pos += 1;
                } else if nxt == fl_expsp {
                    pos += 1;
                    if opos >= orig_size || want[opos] != b' ' {
                        return false;
                    }
                    opos += 1;
                    st.feed_byte(b' ');
                } else if nxt >= 128 || !is_nospace_punct(nxt) {
                    if opos >= orig_size || want[opos] != b' ' {
                        return false;
                    }
                    opos += 1;
                    st.feed_byte(b' ');
                }
            }
        } else {
            let kind = lit_kind[c as usize];
            if kind == 0 {
                if opos >= orig_size || want[opos] != c {
                    return false;
                }
                opos += 1;
                st.feed_byte(c);
                pending_alt = 0;
            } else if kind == 3 {
                if pos >= n || opos >= orig_size {
                    return false;
                }
                let lit = p[pos];
                pos += 1;
                if want[opos] != lit {
                    return false;
                }
                opos += 1;
                st.feed_byte(lit);
                pending_alt = 0;
            } else {
                pending_alt = kind as i32;
            }
        }
    }

    opos == orig_size
}

// ---------------------------------------------------------------------------------------------
// Shared (archive-wide) dictionary
// ---------------------------------------------------------------------------------------------

/// Largest serialized [`SharedPwDict`] that [`SharedPwDict::from_bytes`] accepts (4 MiB).
pub const MAX_SHARED_DICT_BYTES: usize = 4 << 20;
const SHARED_DICT_MAGIC: [u8; 2] = *b"PD";
const SHARED_DICT_VERSION: u8 = 1;
const SHARED_DICT_HEADER_LEN: usize = 18;
const SHARED_STREAM_MAGIC: [u8; 2] = *b"PS";
/// Header of a stream coded against a shared dictionary: `PS` then `orig_size: u64`.
pub const SHARED_STREAM_HEADER_LEN: usize = 10;
/// Most members `encode` ever keeps (`cap_words`).
const MAX_DICT_WORDS: usize = 60000;

fn config_bits(cfg: &Config) -> u8 {
    (if cfg.pred_case { 1 } else { 0 })
        | (if cfg.sentence_flip { 2 } else { 0 })
        | (if cfg.implicit_space { 4 } else { 0 })
        | (if cfg.multilingual { 8 } else { 0 })
}

/// One `PW` dictionary shared by several streams, built once and read-only afterwards.
///
/// It holds the `PW` dictionary of [`encode`] (escape bytes, mode switches and word list,
/// without the per-stream original size) together with the [`Config`] it was chosen under,
/// plus prebuilt encoder and decoder tables, so a stream coded against it skips both the
/// word-counting pass on encode and the word-list parse on decode.
///
/// Serialized form ([`SharedPwDict::to_bytes`]), 18-byte header then the word list:
///
/// | bytes | field |
/// |---|---|
/// | 0..2 | `PD` |
/// | 2 | version (1) |
/// | 3 | config bits: 1 pred_case, 2 sentence_flip, 4 implicit_space, 8 multilingual |
/// | 4 | `sort_mode` |
/// | 5 | `n3_leads` |
/// | 6 | `PW` flags: 1 pred_case, 2 sentence_flip, 4 implicit space used, 8 multilingual used |
/// | 7, 8 | `n1_slots`, `n2_leads` |
/// | 9..14 | escape, case-flip 1, case-flip 2, no-space and explicit-space bytes |
/// | 14..18 | member count (u32 LE) |
/// | 18.. | members in ID order, each `len: u8` then its spelling in its default case |
/// Lazily populated [`EncDict`] so [`SharedPwDict::from_bytes`] on archive decode never
/// allocates or faults in the multi-MiB encoder hash table unless [`encode_with_shared_dict`]
/// is actually called on the deserialized dictionary.
#[derive(Clone, Debug)]
struct LazyEnc {
    cell: std::sync::OnceLock<EncDict>,
    bytes: std::sync::Arc<[u8]>,
    params: Params,
    cfg: Config,
    heap: usize,
}

impl LazyEnc {
    fn build(&self) -> EncDict {
        let mut pos = SHARED_DICT_HEADER_LEN;
        let num_words = u32::from_le_bytes(self.bytes[14..18].try_into().unwrap()) as usize;
        let (words, _) = parse_words(&self.bytes, &mut pos, num_words, self.cfg.pred_case)
            .expect("validated SharedPwDict words");
        let mut arena = Vec::with_capacity(self.bytes.len() - SHARED_DICT_HEADER_LEN - num_words);
        let mut list = Vec::with_capacity(num_words);
        let mut lbuf = [0u8; 24];
        for w in &words {
            let wl = w.len as usize;
            let s = &self.bytes[w.off as usize..w.off as usize + wl];
            let off = arena.len() as u32;
            if w.is_ascii != 0 {
                for (d, &b) in lbuf[..wl].iter_mut().zip(s) {
                    *d = b.to_ascii_lowercase();
                }
                arena.extend_from_slice(&lbuf[..wl]);
            } else {
                arena.extend_from_slice(s);
            }
            list.push(ListWord {
                off,
                len: w.len,
                def_case: w.def_case,
                is_ascii: w.is_ascii,
            });
        }
        let enc = EncDict::from_owned(WordList { arena, words: list }, self.params, &self.cfg)
            .expect("validated SharedPwDict EncDict");
        debug_assert_eq!(enc.heap_bytes(), self.heap);
        enc
    }
}

impl std::ops::Deref for LazyEnc {
    type Target = EncDict;

    #[inline]
    fn deref(&self) -> &EncDict {
        self.cell.get_or_init(|| self.build())
    }
}

#[derive(Clone, Debug)]
pub struct SharedPwDict {
    cfg: Config,
    enc: LazyEnc,
    body: BodyCfg,
    words: Vec<DecWord>,
    max_wl: usize,
    bytes: std::sync::Arc<[u8]>,
    #[cfg(target_arch = "x86_64")]
    fast_tab: std::sync::OnceLock<Option<fast::DictTab>>,
}

impl PartialEq for SharedPwDict {
    fn eq(&self, other: &Self) -> bool {
        self.cfg == other.cfg
            && self.body == other.body
            && self.words == other.words
            && self.max_wl == other.max_wl
            && self.bytes == other.bytes
    }
}

impl Eq for SharedPwDict {}

impl SharedPwDict {
    /// Chooses the dictionary from the statistics of `stats`, exactly as [`encode`] would for
    /// `stats` under `cfg`. `None` when `stats` fails the text gate or yields too few words.
    pub fn build(stats: &[u8], cfg: &Config) -> Option<Self> {
        let (params, list) = tape::choose_dictionary(stats, cfg)?;
        Self::from_choice(&params, &list, cfg)
    }

    /// [`Self::build`] on the concatenation of `parts`, each given with the word tape
    /// [`encode_keeping_tape`] kept: the same dictionary, without joining the text or tokenising
    /// it again. Tapes under another word alphabet than the dictionary's are replaced. When the
    /// tapes do not settle the choice (a missing tape, `sort_mode` 3, a word running through a
    /// whole part, too many distinct words), it is made from the joined text.
    pub(crate) fn build_from_tapes(parts: &mut [(&[u8], Option<WordTape>)], cfg: &Config) -> Option<Self> {
        if let Ok(choice) = tape::choose_dictionary_from_tapes(parts, cfg) {
            let (params, list) = choice?;
            return Self::from_choice(&params, &list, cfg);
        }
        let mut stats = Vec::with_capacity(parts.iter().map(|(p, _)| p.len()).sum());
        for (p, _) in parts.iter() {
            stats.extend_from_slice(p);
        }
        Self::build(&stats, cfg)
    }

    /// Serializes a chosen dictionary and builds its tables.
    fn from_choice(params: &Params, list: &WordList, cfg: &Config) -> Option<Self> {
        let mut bytes = Vec::with_capacity(SHARED_DICT_HEADER_LEN + list.arena.len() + list.words.len());
        bytes.extend_from_slice(&SHARED_DICT_MAGIC);
        bytes.push(SHARED_DICT_VERSION);
        bytes.push(config_bits(cfg));
        bytes.push(u8::try_from(cfg.sort_mode).ok()?);
        bytes.push(u8::try_from(cfg.n3_leads).ok()?);
        bytes.push(params.pw_flags(cfg));
        bytes.push(u8::try_from(cfg.n1_slots).ok()?);
        bytes.push(u8::try_from(cfg.n2_leads).ok()?);
        bytes.extend_from_slice(&params.control_bytes());
        bytes.extend_from_slice(&u32::try_from(list.words.len()).ok()?.to_le_bytes());
        list.write_words(&mut bytes);
        // Rebuilding from the bytes makes the encoder tables exactly what a decoder derives.
        let dict = Self::from_bytes(&bytes)?;
        let _ = &*dict.enc;
        debug_assert!(EncDict::new(list, *params, cfg).is_some_and(|e| e == *dict.enc));
        Some(dict)
    }

    /// Parses and validates a serialized dictionary. Returns `None` on any malformed,
    /// truncated, oversized or inconsistent input; never panics and allocates at most a small
    /// multiple of `bytes.len()`.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() > MAX_SHARED_DICT_BYTES {
            return None;
        }
        let (hdr, _) = bytes.split_first_chunk::<SHARED_DICT_HEADER_LEN>()?;
        let [m0, m1, version, cbits, sort_mode, n3, flags, n1, n2, esc, fl_alt1, fl_alt2, fl_nosp, fl_expsp, w0, w1, w2, w3] =
            *hdr;
        if [m0, m1] != SHARED_DICT_MAGIC
            || version != SHARED_DICT_VERSION
            || cbits & !0x0F != 0
            || sort_mode > 3
            || flags & !0x0F != 0
        {
            return None;
        }
        let cfg = Config {
            pred_case: cbits & 1 != 0,
            sentence_flip: cbits & 2 != 0,
            implicit_space: cbits & 4 != 0,
            multilingual: cbits & 8 != 0,
            sort_mode: i32::from(sort_mode),
            n1_slots: n1 as usize,
            n2_leads: n2 as usize,
            n3_leads: n3 as usize,
        };
        let params = Params {
            use_multi: flags & 8 != 0,
            use_impsp: flags & 4 != 0,
            esc,
            fl_alt1,
            fl_alt2,
            fl_nosp,
            fl_expsp,
        };
        if params.pw_flags(&cfg) != flags
            || (params.use_impsp && !cfg.implicit_space)
            || (params.use_multi && !cfg.multilingual)
        {
            return None;
        }
        // Every lead byte (0x80 + id band) must fit in one byte.
        if cfg.n1_slots == 0 || cfg.n1_slots + cfg.n2_leads + cfg.n3_leads > 128 {
            return None;
        }
        let ctl = params.control_bytes();
        for (i, &c) in ctl.iter().enumerate() {
            if c >= 32 || c == 9 || c == 10 || c == 13 || ctl[..i].contains(&c) {
                return None;
            }
        }
        let num_words = u32::from_le_bytes([w0, w1, w2, w3]) as usize;
        let cap = (cfg.n1_slots + cfg.n2_leads * 128 + cfg.n3_leads * 16384).min(MAX_DICT_WORDS);
        // Each member takes at least 3 bytes (length byte and 2 letters).
        if num_words < 48 || num_words > cap || num_words > (bytes.len() - SHARED_DICT_HEADER_LEN) / 3 {
            return None;
        }
        let mut pos = SHARED_DICT_HEADER_LEN;
        let (words, max_wl) = parse_words(bytes, &mut pos, num_words, cfg.pred_case)?;
        if pos != bytes.len() {
            return None;
        }

        if num_words >= EMPTY_ID as usize {
            return None;
        }
        // Validate every member's length, alphabet, case form and lowercase uniqueness
        // using a compact u16 index table, deferring the multi-MiB EncDict to first encode use.
        let word_tbl: &[bool; 256] = if params.use_multi {
            &WORD_MULTI_TBL
        } else {
            &WORD_ASCII_TBL
        };
        let mut d_bits = 14usize;
        while (1usize << d_bits) < num_words * 3 {
            d_bits += 1;
        }
        let d_size = 1usize << d_bits;
        let d_mask = d_size - 1;
        let d_shift = 64 - d_bits;
        let mut seen = vec![EMPTY_ID; d_size];
        let mut lbuf = [0u8; 24];
        let mut lbuf2 = [0u8; 24];
        for (id, w) in words.iter().enumerate() {
            let wl = w.len as usize;
            if !(2..=24).contains(&wl) {
                return None;
            }
            let s = &bytes[w.off as usize..w.off as usize + wl];
            if w.is_ascii != 0 {
                // Mixed case never enters the dictionary; without predictive case every
                // member is stored lowercase.
                if w.src_case == 3 || (!cfg.pred_case && w.src_case != 0) {
                    return None;
                }
                for (d, &b) in lbuf[..wl].iter_mut().zip(s) {
                    if !word_tbl[b as usize] {
                        return None;
                    }
                    *d = b.to_ascii_lowercase();
                }
            } else {
                if !s.iter().all(|&b| word_tbl[b as usize]) {
                    return None;
                }
                lbuf[..wl].copy_from_slice(s);
            }
            let key = if wl <= 8 {
                pack_u64_le(&lbuf[..wl])
            } else {
                fxhash_bytes64(&lbuf[..wl])
            };
            let mut hpos = (key.wrapping_mul(DICT_HASH_K) >> d_shift) as usize & d_mask;
            loop {
                let prev = seen[hpos];
                if prev == EMPTY_ID {
                    seen[hpos] = id as u16;
                    break;
                }
                let pw = &words[prev as usize];
                if pw.len == w.len {
                    let ps = &bytes[pw.off as usize..pw.off as usize + wl];
                    if pw.is_ascii != 0 {
                        for (d, &b) in lbuf2[..wl].iter_mut().zip(ps) {
                            *d = b.to_ascii_lowercase();
                        }
                        if lbuf2[..wl] == lbuf[..wl] {
                            return None;
                        }
                    } else if ps == &lbuf[..wl] {
                        return None;
                    }
                }
                hpos = (hpos + 1) & d_mask;
            }
        }
        drop(seen);

        let arena_len = bytes.len() - SHARED_DICT_HEADER_LEN - num_words;
        let enc_heap = d_size * std::mem::size_of::<DEntry>() + arena_len;
        let bytes: std::sync::Arc<[u8]> = std::sync::Arc::from(bytes);
        let enc = LazyEnc {
            cell: std::sync::OnceLock::new(),
            bytes: std::sync::Arc::clone(&bytes),
            params,
            cfg: cfg.clone(),
            heap: enc_heap,
        };
        Some(Self {
            body: BodyCfg {
                flags,
                n1: cfg.n1_slots,
                n2: cfg.n2_leads,
                esc,
                fl_alt1,
                fl_alt2,
                fl_nosp,
                fl_expsp,
            },
            cfg,
            enc,
            words,
            max_wl,
            bytes,
            #[cfg(target_arch = "x86_64")]
            fast_tab: std::sync::OnceLock::new(),
        })
    }

    /// The serialized dictionary (see the type documentation).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.bytes.to_vec()
    }

    /// The serialized dictionary, borrowed.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The configuration the dictionary was chosen under. A stream may use the dictionary
    /// only where it would otherwise have been coded with exactly this configuration.
    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Number of dictionary members.
    pub fn num_words(&self) -> usize {
        self.words.len()
    }

    /// Approximate heap footprint (serialized bytes plus both lookup tables).
    pub fn heap_bytes(&self) -> usize {
        self.bytes.len() + self.enc.heap + self.words.len() * std::mem::size_of::<DecWord>()
    }
}

/// Codes `p` against `dict`: a `PS` stream (10-byte header, then the body) that carries no
/// word list. Returns `false` when `p` fails the text gate of [`encode`] or the stream does
/// not save at least 5% of `p`.
pub fn encode_with_shared_dict(p: &[u8], out: &mut Vec<u8>, dict: &SharedPwDict) -> bool {
    tape::encode_shared(p, out, dict, None)
}

/// [`encode_with_shared_dict`] replaying `tape`, the word tape [`encode_keeping_tape`] kept
/// for the same `p`. Same bytes as without the tape. A tape of another input panics when its
/// word count differs, else gives a wrong stream, which the caller's self-check rejects.
pub(crate) fn encode_with_shared_dict_tape(
    p: &[u8],
    out: &mut Vec<u8>,
    dict: &SharedPwDict,
    tape: Option<&WordTape>,
) -> bool {
    tape::encode_shared(p, out, dict, tape)
}

/// The word-at-a-time form of [`encode_with_shared_dict`] (one dictionary probe per word
/// occurrence), and its fallback.
fn encode_with_shared_dict_ref(p: &[u8], out: &mut Vec<u8>, dict: &SharedPwDict) -> bool {
    let n = p.len();
    if text_sample(p).is_none() {
        return false;
    }
    out.clear();
    out.reserve(n + 65536);
    out.extend_from_slice(&SHARED_STREAM_MAGIC);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    encode_body(p, out, &dict.enc);
    out.len() < n * 95 / 100
}

fn parse_shared_header(src: &[u8]) -> Option<u64> {
    let (hdr, _) = src.split_first_chunk::<SHARED_STREAM_HEADER_LEN>()?;
    let [m0, m1, size @ ..] = *hdr;
    ([m0, m1] == SHARED_STREAM_MAGIC).then(|| u64::from_le_bytes(size))
}

/// Decodes a stream made by [`encode_with_shared_dict`] with the same dictionary.
pub fn decode_with_shared_dict(src: &[u8], out: &mut Vec<u8>, dict: &SharedPwDict) -> bool {
    decode_with_shared_dict_bounded(src, out, dict, usize::MAX)
}

/// [`decode_with_shared_dict`] for at most `max_out` bytes: a stream that announces more is
/// refused.
pub fn decode_with_shared_dict_bounded(
    src: &[u8],
    out: &mut Vec<u8>,
    dict: &SharedPwDict,
    max_out: usize,
) -> bool {
    let Some(orig_size) = parse_shared_header(src).filter(|&size| size <= max_out as u64) else {
        return false;
    };
    #[cfg(target_arch = "x86_64")]
    if orig_size >= fast::KERNEL_ROOM as u64 && src.len() >= SHARED_STREAM_HEADER_LEN + fast::WINDOW {
        let body_len = src.len() - SHARED_STREAM_HEADER_LEN;
        let max_possible = (body_len as u64).saturating_mul((dict.max_wl as u64) + 1);
        if orig_size > max_possible {
            return false;
        }
        let Ok(orig_usize) = usize::try_from(orig_size) else {
            return false;
        };
        if let Some(t) = dict
            .fast_tab
            .get_or_init(|| fast::DictTab::new(&dict.body, &dict.words, &dict.bytes))
            .as_ref()
        {
            return fast::decode_body_with_tab(
                src,
                SHARED_STREAM_HEADER_LEN,
                &dict.body,
                t,
                &dict.words,
                &dict.bytes,
                orig_usize,
                out,
            );
        }
    }
    decode_body(
        src,
        SHARED_STREAM_HEADER_LEN,
        &dict.body,
        &dict.words,
        dict.max_wl,
        &dict.bytes,
        orig_size,
        out,
    )
}

/// Check that `decode_with_shared_dict(src, dict)` equals `want`, without allocating the output.
pub fn decodes_to_with_shared_dict(src: &[u8], dict: &SharedPwDict, want: &[u8]) -> bool {
    let Some(orig_size) = parse_shared_header(src) else {
        return false;
    };
    if orig_size != want.len() as u64 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if want.len() >= fast::KERNEL_ROOM
        && src.len() >= SHARED_STREAM_HEADER_LEN + fast::WINDOW
        && let Some(t) = dict
            .fast_tab
            .get_or_init(|| fast::DictTab::new(&dict.body, &dict.words, &dict.bytes))
            .as_ref()
    {
        return fast::decodes_to_body_with_tab(
            src,
            SHARED_STREAM_HEADER_LEN,
            &dict.body,
            t,
            &dict.words,
            &dict.bytes,
            want,
        );
    }
    decodes_to_body(src, SHARED_STREAM_HEADER_LEN, &dict.body, &dict.words, &dict.bytes, want)
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::wrt::test_data::english;
    use std::collections::HashMap;

    fn width(id: usize, n1: usize, n2_end: usize) -> u64 {
        if id < n1 {
            1
        } else if id < n2_end {
            2
        } else {
            3
        }
    }

    fn cost(order: &[usize], freqs: &[u32], n1: usize, n2_end: usize) -> u64 {
        order.iter().enumerate().map(|(id, &k)| freqs[k] as u64 * width(id, n1, n2_end)).sum()
    }

    fn deadlines_ok(order: &[usize], lens: &[u8], n1: usize, n2_end: usize) -> bool {
        order.iter().enumerate().all(|(id, &k)| match lens[k] {
            2 => id < n1,
            3 => id < n2_end,
            _ => true,
        })
    }

    #[test]
    fn higher_count_takes_the_scarce_slot_even_when_shorter() {
        // Member 0 was selected first (score 10 * (12 - 2) = 100) but member 1 is emitted
        // four times as often (score 40 * (4 - 2) = 80): it must own the single 1-byte slot.
        let lens = [12u8, 4];
        let freqs = [10u32, 40];
        let order = slot_exchange_order(&lens, &freqs, 1, 2);
        assert_eq!(order, vec![1, 0]);
        assert!(cost(&order, &freqs, 1, 2) < cost(&[0, 1], &freqs, 1, 2));
    }

    #[test]
    fn length_deadlines_bind() {
        // n1 = 2, n2_end = 4, two 3-byte IDs. Counts favour the long words, but the 2-letter
        // word keeps a 1-byte ID and the 3-letter word keeps at most a 2-byte ID.
        let lens = [2u8, 3, 5, 6, 7, 8];
        let freqs = [1u32, 2, 100, 90, 80, 70];
        let order = slot_exchange_order(&lens, &freqs, 2, 4);
        assert!(deadlines_ok(&order, &lens, 2, 4));
        assert_eq!(order, vec![2, 0, 3, 1, 4, 5]);
    }

    #[test]
    fn band_three_takes_the_lowest_counts_of_long_words() {
        let lens = [4u8, 3, 4, 5, 3];
        let freqs = [50u32, 1, 2, 3, 40];
        // n1 = 1, n2_end = 3: two 3-byte IDs must go to 4+ letter words, the lowest counts.
        let order = slot_exchange_order(&lens, &freqs, 1, 3);
        assert_eq!(order, vec![0, 4, 1, 3, 2]);
    }

    #[test]
    fn count_sorted_feasible_input_is_unchanged() {
        // sort_mode 3 selects by count: its order must stay byte-identical.
        let lens = [2u8, 5, 3, 2, 4, 6, 4, 9];
        let freqs = [90u32, 80, 80, 70, 60, 50, 50, 10];
        assert_eq!(slot_exchange_order(&lens, &freqs, 4, 6), (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn deadline_breaking_input_keeps_input_order() {
        let lens = [2u8, 2, 4];
        assert_eq!(slot_exchange_order(&lens, &[1, 2, 3], 1, 2), vec![0, 1, 2]);
        let lens = [3u8, 3, 3];
        assert_eq!(slot_exchange_order(&lens, &[1, 2, 3], 1, 2), vec![0, 1, 2]);
    }

    #[test]
    fn matches_brute_force_optimum() {
        let mut seed = 0x2545_f491u32;
        let mut rnd = |m: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % m
        };
        let mut checked = 0;
        for _ in 0..3000 {
            let n = 1 + rnd(7) as usize;
            let n2_end = rnd(n as u32 + 1) as usize;
            let n1 = rnd(n2_end as u32 + 1) as usize;
            let lens: Vec<u8> = (0..n).map(|_| 2 + rnd(4) as u8).collect();
            let freqs: Vec<u32> = (0..n).map(|_| rnd(20)).collect();
            // Best feasible assignment over all permutations.
            let mut best: Option<u64> = None;
            let mut perm: Vec<usize> = (0..n).collect();
            permute(&mut perm, 0, &mut |p| {
                if deadlines_ok(p, &lens, n1, n2_end) {
                    let c = cost(p, &freqs, n1, n2_end);
                    best = Some(best.map_or(c, |b| b.min(c)));
                }
            });
            let order = slot_exchange_order(&lens, &freqs, n1, n2_end);
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "not a permutation");
            if let Some(best) = best {
                assert!(deadlines_ok(&order, &lens, n1, n2_end), "{lens:?} {freqs:?} {n1} {n2_end}");
                assert_eq!(cost(&order, &freqs, n1, n2_end), best, "{lens:?} {freqs:?} {n1} {n2_end}");
                checked += 1;
            }
        }
        assert!(checked > 500, "only {checked} feasible cases");
    }

    fn permute(p: &mut Vec<usize>, k: usize, f: &mut impl FnMut(&[usize])) {
        if k == p.len() {
            f(p);
            return;
        }
        for i in k..p.len() {
            p.swap(k, i);
            permute(p, k + 1, f);
            p.swap(k, i);
        }
    }

    /// Lowercased dictionary of an encoded stream, in ID order.
    fn dictionary(enc: &[u8]) -> (Header, Vec<Vec<u8>>) {
        let h = parse_header(enc).expect("header");
        let mut pos = 22;
        let mut words = Vec::with_capacity(h.num_words);
        for _ in 0..h.num_words {
            let l = enc[pos] as usize;
            words.push(enc[pos + 1..pos + 1 + l].to_ascii_lowercase());
            pos += 1 + l;
        }
        (h, words)
    }

    /// Emitted count of every candidate spelling, counted the way `encode` counts them.
    fn counts(text: &[u8]) -> HashMap<Vec<u8>, u32> {
        let mut m = HashMap::new();
        let mut lw = [0u8; 32];
        for w in text.split(|c| !c.is_ascii_alphabetic()) {
            if (2..=24).contains(&w.len()) && classify_ascii_word(w, &mut lw[..w.len()]) >= 0 {
                *m.entry(lw[..w.len()].to_vec()).or_insert(0) += 1;
            }
        }
        m
    }

    fn turbo() -> Config {
        Config { implicit_space: true, sort_mode: 2, ..Default::default() }
    }
    fn fast_bwt() -> Config {
        Config { implicit_space: false, sort_mode: 1, ..Default::default() }
    }
    fn tar_mdl() -> Config {
        Config {
            pred_case: false,
            sentence_flip: false,
            implicit_space: false,
            sort_mode: 3,
            n2_leads: 61,
            n3_leads: 0,
            ..Default::default()
        }
    }

    #[test]
    fn encode_bands_follow_counts_and_roundtrip() {
        let text = english(400_000);
        let cnt = counts(&text);
        // Small bands so all three are populated by a ~1500-word vocabulary.
        let small = |c: Config| Config { n1_slots: 16, n2_leads: 2, n3_leads: 8, ..c };
        for (name, cfg) in [
            ("turbo", turbo()),
            ("fast_bwt", fast_bwt()),
            ("tar_mdl", tar_mdl()),
            ("turbo_small", small(turbo())),
            ("fast_bwt_small", small(fast_bwt())),
        ] {
            let mut enc = Vec::new();
            assert!(encode(&text, &mut enc, &cfg), "{name}: should apply");
            let mut enc2 = Vec::new();
            assert!(encode(&text, &mut enc2, &cfg));
            assert_eq!(enc, enc2, "{name}: not deterministic");
            assert!(decodes_to(&enc, &text), "{name}");
            let mut dec = Vec::new();
            assert!(decode(&enc, &mut dec) && dec == text, "{name}: roundtrip");

            let (h, words) = dictionary(&enc);
            assert_eq!((h.n1, h.n2), (cfg.n1_slots, cfg.n2_leads), "{name}");
            assert_eq!(h.flags & 1 != 0, cfg.pred_case, "{name}");
            assert_eq!(h.flags & 2 != 0, cfg.sentence_flip, "{name}");
            // english() puts a space after every word: implicit spaces turn on when asked.
            assert_eq!(h.flags & 4 != 0, cfg.implicit_space, "{name}");
            let n1 = h.num_words.min(cfg.n1_slots);
            let n2_end = h.num_words.min(cfg.n1_slots + cfg.n2_leads * 128);
            let c: Vec<u32> = words.iter().map(|w| cnt[w]).collect();
            let lens: Vec<u8> = words.iter().map(|w| w.len() as u8).collect();
            let ids: Vec<usize> = (0..words.len()).collect();
            assert!(deadlines_ok(&ids, &lens, n1, n2_end), "{name}: deadline");
            // Exchange optimality: no unforced member outside band 1 outcounts one inside it,
            // and no 4+ letter member in band 3 outcounts one in bands 1-2.
            let min1 = (0..n1).filter(|&k| lens[k] >= 3).map(|k| c[k]).min();
            let max_out1 = (n1..words.len()).map(|k| c[k]).max();
            if let (Some(a), Some(b)) = (min1, max_out1) {
                assert!(b <= a, "{name}: band 1 min {a} < outside max {b}");
            }
            let min12 = (0..n2_end).filter(|&k| lens[k] >= 4).map(|k| c[k]).min();
            let max3 = (n2_end..words.len()).map(|k| c[k]).max();
            if let (Some(a), Some(b)) = (min12, max3) {
                assert!(b <= a, "{name}: bands 1-2 min {a} < band 3 max {b}");
            }
            if name.ends_with("_small") {
                assert!(words.len() > n2_end, "{name}: band 3 should be populated");
            }
            // Within-band order: band 1 by descending count (sort_mode 3 clusters it instead),
            // bands 2 and 3 by the profile's sort.
            if cfg.sort_mode != 3 {
                assert!(c[..n1].windows(2).all(|p| p[0] >= p[1]), "{name}: band 1 order");
            }
            for band in [&words[n1..n2_end], &words[n2_end..]] {
                if cfg.sort_mode == 1 {
                    assert!(band.windows(2).all(|p| p[0] < p[1]), "{name}: alphabetical");
                }
            }
        }
    }

    /// Word list length of a `PW` stream (bytes after the 22-byte header).
    fn word_list_len(enc: &[u8]) -> usize {
        let h = parse_header(enc).expect("header");
        let mut pos = 22;
        for _ in 0..h.num_words {
            pos += 1 + enc[pos] as usize;
        }
        pos - 22
    }

    /// Prose with some UTF-8 words, so the multilingual word table is exercised.
    fn multilingual(len: usize) -> Vec<u8> {
        let mut text = english(len);
        let accents = "caf\u{e9} na\u{ef}ve r\u{e9}sum\u{e9} \u{fc}ber stra\u{df}e ".as_bytes();
        let mut out = Vec::with_capacity(len + len / 8);
        for (i, chunk) in text.chunks(512).enumerate() {
            out.extend_from_slice(chunk);
            if i % 2 == 0 {
                out.extend_from_slice(accents);
            }
        }
        text.clear();
        out
    }

    #[test]
    fn shared_dict_from_own_text_codes_the_same_body_as_encode() {
        for (name, text, cfg) in [
            ("turbo", english(400_000), turbo()),
            ("fast_bwt", english(400_000), fast_bwt()),
            ("tar_mdl", english(300_000), tar_mdl()),
            ("multilingual", multilingual(300_000), turbo()),
        ] {
            let mut local = Vec::new();
            assert!(encode(&text, &mut local, &cfg), "{name}");
            let dict = SharedPwDict::build(&text, &cfg).expect(name);
            assert_eq!(dict.config(), &cfg, "{name}");
            assert_eq!(dict.num_words(), parse_header(&local).unwrap().num_words, "{name}");
            let mut shared = Vec::new();
            assert!(encode_with_shared_dict(&text, &mut shared, &dict), "{name}");
            // Same dictionary, same body: only the header and word list differ.
            let wl = word_list_len(&local);
            assert_eq!(dict.as_bytes().len(), 18 + wl, "{name}");
            assert_eq!(&local[22 + wl..], &shared[SHARED_STREAM_HEADER_LEN..], "{name}");
            assert_eq!(&dict.as_bytes()[18..], &local[22..22 + wl], "{name}");
            let mut out = Vec::new();
            assert!(decode_with_shared_dict(&shared, &mut out, &dict), "{name}");
            assert_eq!(out, text, "{name}");
            assert!(decodes_to_with_shared_dict(&shared, &dict, &text), "{name}");
        }
    }

    #[test]
    fn shared_dict_bytes_roundtrip_and_code_other_segments() {
        let text = english(600_000);
        let (a, b) = text.split_at(250_000);
        for cfg in [turbo(), fast_bwt()] {
            let dict = SharedPwDict::build(a, &cfg).expect("dict");
            let again = SharedPwDict::from_bytes(&dict.to_bytes()).expect("parse");
            assert_eq!(again, dict);
            for seg in [a, b, &text[100_000..180_000]] {
                let mut enc = Vec::new();
                assert!(encode_with_shared_dict(seg, &mut enc, &again));
                let mut out = Vec::new();
                assert!(decode_with_shared_dict(&enc, &mut out, &dict));
                assert_eq!(out, seg);
                // A shared stream is not a `PW` stream, and the other way round.
                assert!(!decode(&enc, &mut out));
                assert!(!decodes_to(&enc, seg));
                let mut plain = Vec::new();
                assert!(encode(seg, &mut plain, &cfg));
                assert!(!decode_with_shared_dict(&plain, &mut out, &dict));
                assert!(!decodes_to_with_shared_dict(&plain, &dict, seg));
            }
            assert!(!decodes_to_with_shared_dict(&{
                let mut e = Vec::new();
                encode_with_shared_dict(b, &mut e, &dict);
                e
            }, &dict, a));
        }
    }

    #[test]
    fn shared_dict_declines_non_text_and_tiny_input() {
        let text = english(300_000);
        let dict = SharedPwDict::build(&text, &turbo()).expect("dict");
        let mut out = Vec::new();
        assert!(!encode_with_shared_dict(&text[..4000], &mut out, &dict));
        let noise: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        assert!(!encode_with_shared_dict(&noise, &mut out, &dict));
        assert!(SharedPwDict::build(&noise, &turbo()).is_none());
        assert!(SharedPwDict::build(&text[..4000], &turbo()).is_none());
    }

    #[test]
    fn shared_dict_rejects_malformed_bytes_without_panicking() {
        let dict = SharedPwDict::build(&english(300_000), &turbo()).expect("dict");
        let good = dict.to_bytes();
        // Every truncation, and one trailing byte.
        for len in 0..good.len() {
            assert!(SharedPwDict::from_bytes(&good[..len]).is_none(), "truncated to {len}");
        }
        let mut longer = good.clone();
        longer.push(b'a');
        assert!(SharedPwDict::from_bytes(&longer).is_none());
        // Header fields out of range.
        let bad = |pos: usize, v: u8| {
            let mut b = good.clone();
            b[pos] = v;
            SharedPwDict::from_bytes(&b)
        };
        assert!(bad(0, b'X').is_none(), "magic");
        assert!(bad(2, 2).is_none(), "version");
        assert!(bad(3, 0x10).is_none(), "config bits");
        assert!(bad(4, 4).is_none(), "sort mode");
        assert!(bad(6, good[6] ^ 1).is_none(), "flags disagree with config");
        assert!(bad(7, 0).is_none(), "n1 = 0");
        assert!(bad(8, 120).is_none(), "lead bytes overflow");
        assert!(bad(9, 10).is_none(), "newline as escape");
        assert!(bad(10, good[9]).is_none(), "duplicate control byte");
        assert!(bad(9, 0x41).is_none(), "printable escape");
        // Member count.
        for nw in [0u32, 47, 60_001, u32::MAX] {
            let mut b = good.clone();
            b[14..18].copy_from_slice(&nw.to_le_bytes());
            assert!(SharedPwDict::from_bytes(&b).is_none(), "num_words {nw}");
        }
        // Member spellings: zero length, too long, non-letters, mixed case, duplicate.
        let first = 18usize;
        let l0 = good[first] as usize;
        assert!(bad(first, 0).is_none());
        assert!(bad(first, 25).is_none());
        assert!(bad(first + 1, b'1').is_none());
        let mut mixed = good.clone();
        mixed[first + 1] = mixed[first + 1].to_ascii_lowercase();
        mixed[first + 2] = mixed[first + 2].to_ascii_uppercase();
        assert!(SharedPwDict::from_bytes(&mixed).is_none());
        let second = first + 1 + l0;
        let l1 = good[second] as usize;
        let mut dup = good[..second].to_vec();
        dup.extend_from_slice(&good[first..first + 1 + l0]);
        dup.extend_from_slice(&good[second + 1 + l1..]);
        assert!(SharedPwDict::from_bytes(&dup).is_none(), "duplicate member");
        // Oversized input.
        assert!(SharedPwDict::from_bytes(&vec![0u8; MAX_SHARED_DICT_BYTES + 1]).is_none());
        // Pseudo-random flips never panic; whatever parses still decodes safely.
        let text = english(50_000);
        let mut enc = Vec::new();
        assert!(encode_with_shared_dict(&text, &mut enc, &dict));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..2000 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let mut b = good.clone();
            let pos = (seed >> 33) as usize % b.len();
            b[pos] ^= 1 << ((seed >> 29) & 7);
            if let Some(d) = SharedPwDict::from_bytes(&b) {
                let mut out = Vec::new();
                let _ = decode_with_shared_dict(&enc, &mut out, &d);
            }
        }
    }

    #[test]
    fn shared_stream_rejects_corrupt_input_without_panicking() {
        let text = english(120_000);
        let dict = SharedPwDict::build(&text, &turbo()).expect("dict");
        let mut enc = Vec::new();
        assert!(encode_with_shared_dict(&text, &mut enc, &dict));
        let mut out = Vec::new();
        for len in [0, 1, 2, 9, 10, 11, enc.len() / 2, enc.len() - 1] {
            assert!(!decode_with_shared_dict(&enc[..len], &mut out, &dict), "len {len}");
            assert!(!decodes_to_with_shared_dict(&enc[..len], &dict, &text), "len {len}");
        }
        // A huge claimed size fails the size bound before any allocation.
        let mut huge = enc.clone();
        huge[2..10].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(!decode_with_shared_dict(&huge, &mut out, &dict));
        let mut seed = 7u64;
        for _ in 0..500 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1442695040888963407);
            let mut b = enc.clone();
            let pos = SHARED_STREAM_HEADER_LEN + (seed >> 33) as usize % (b.len() - SHARED_STREAM_HEADER_LEN);
            b[pos] ^= 1 << ((seed >> 29) & 7);
            let _ = decode_with_shared_dict(&b, &mut out, &dict);
            let _ = decodes_to_with_shared_dict(&b, &dict, &text);
        }
    }

    // ----------------------------------------------------------------- bitmap fast path

    /// `decode` through the scalar body decoder, the reference of the fast path.
    fn decode_scalar(p: &[u8], out: &mut Vec<u8>) -> bool {
        let n = p.len();
        let Some(h) = parse_header(p) else {
            return false;
        };
        if h.num_words > (n - 22) / 2 {
            return false;
        }
        let mut pos = 22usize;
        let Some((words, max_wl)) = parse_words(p, &mut pos, h.num_words, (h.flags & 1) != 0) else {
            return false;
        };
        decode_body_scalar(p, pos, &BodyCfg::of(&h), &words, max_wl, p, h.orig_size, out)
    }

    /// `decode_with_shared_dict` through the scalar body decoder.
    fn decode_shared_scalar(src: &[u8], out: &mut Vec<u8>, dict: &SharedPwDict) -> bool {
        let Some(orig_size) = parse_shared_header(src) else {
            return false;
        };
        decode_body_scalar(src, SHARED_STREAM_HEADER_LEN, &dict.body, &dict.words, dict.max_wl, &dict.bytes, orig_size, out)
    }

    /// `decode` and the scalar reference agree on `p`: same verdict, and the same bytes when
    /// they accept. Returns the verdict.
    fn assert_same_decode(p: &[u8], what: &str) -> bool {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        let ra = decode(p, &mut a);
        let rb = decode_scalar(p, &mut b);
        assert_eq!(ra, rb, "{what}: verdict");
        if ra {
            assert!(a == b, "{what}: output differs from byte {:?}", a.iter().zip(&b).position(|(x, y)| x != y));
        }
        ra
    }

    /// Whether `decode` runs the kernel on `p`.
    fn takes_fast_path(p: &[u8]) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            parse_header(p).is_some_and(|h| h.orig_size >= fast::KERNEL_ROOM as u64 && fast::usable(&BodyCfg::of(&h)))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = p;
            false
        }
    }

    /// A hand-made `PW` stream.
    fn pw_stream(flags: u8, n1: u8, n2: u8, ctl: [u8; 5], words: &[Vec<u8>], body: &[u8], orig: u64) -> Vec<u8> {
        let mut s = b"PW".to_vec();
        s.extend_from_slice(&[flags, n1, n2]);
        s.extend_from_slice(&ctl);
        s.extend_from_slice(&orig.to_le_bytes());
        s.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for w in words {
            s.push(w.len() as u8);
            s.extend_from_slice(w);
        }
        s.extend_from_slice(body);
        s
    }

    /// `n` distinct lowercase alphabetic words of 3 to 9 letters.
    fn alpha_words(n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|i| {
                let mut w = vec![b'a' + (i % 26) as u8, b'a' + (i / 26 % 26) as u8, b'a' + (i / 676 % 26) as u8];
                w.extend(std::iter::repeat_n(b'k', i % 7));
                w
            })
            .collect()
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Flags 0 (no case prediction, no implicit space): the output is the members and
    /// literals in order, so the expected text is known without a decoder.
    fn check_band_stream(n1: u8, n2: u8, codes: &[(Vec<u8>, usize)], words: &[Vec<u8>]) {
        let mut body = Vec::new();
        let mut want = Vec::new();
        for (k, (code, id)) in codes.iter().enumerate() {
            body.extend_from_slice(code);
            want.extend_from_slice(&words[*id]);
            let lit = [b' ', b' ', b',', b' ', b'\n'][k % 5];
            body.push(lit);
            want.push(lit);
        }
        let s = pw_stream(0, n1, n2, [1, 2, 3, 4, 5], words, &body, want.len() as u64);
        assert!(takes_fast_path(&s));
        let mut out = Vec::new();
        assert!(decode(&s, &mut out), "n1 {n1} n2 {n2}: rejected");
        assert!(out == want, "n1 {n1} n2 {n2}: wrong bytes from {:?}", out.iter().zip(&want).position(|(x, y)| x != y));
        assert!(assert_same_decode(&s, "band stream"));
    }

    #[test]
    fn fast_decode_one_byte_band_of_128_or_more() {
        // n1 >= 128: every lead byte is a whole 1-byte code. The prototype computed the
        // 2-byte threshold as (128 + n1) as u8, which wraps to 0 at n1 = 128 and made every
        // byte a 2-byte lead.
        for n1 in [128u8, 200, 255] {
            let words = alpha_words(n1 as usize);
            let codes: Vec<(Vec<u8>, usize)> =
                (0..3000).map(|k| (k * 37 + k / 128) % 128).map(|id| (vec![0x80 + id as u8], id)).collect();
            check_band_stream(n1, 0, &codes, &words);
            check_band_stream(n1, 9, &codes, &words);
        }
    }

    #[test]
    fn fast_decode_header_with_n1_plus_n2_over_128() {
        // n1 + n2 > 128 (no encoder writes it, the parser accepts it): leads n1..127 are
        // 2-byte codes and there is no 3-byte band. The prototype wrapped 128 + n1 + n2 in a
        // u8 and read 1-byte codes as 3-byte ones.
        for (n1, n2) in [(100u8, 100u8), (64, 65), (1, 200), (127, 255)] {
            let (b1, b2) = (n1 as usize, n2 as usize);
            let nw = (b1 + 128 * (128 - b1).min(b2)).min(5000);
            let words = alpha_words(nw);
            // A pool of members from both bands, each used many times.
            let pool: Vec<usize> = (0..40).map(|i| i % b1.max(1)).chain((0..40).map(|i| b1 + (i * 97) % (nw - b1))).collect();
            let mut codes = Vec::new();
            for k in 0..3000usize {
                let id = pool[(k * 7) % pool.len()];
                let code = if id < b1 { vec![0x80 + id as u8] } else { vec![0x80 + (b1 + (id - b1) / 128) as u8, 0x80 + ((id - b1) % 128) as u8] };
                codes.push((code, id));
            }
            check_band_stream(n1, n2, &codes, &words);
        }
    }

    #[test]
    fn fast_decode_custom_control_bytes() {
        // parse_header accepts any control byte; analyze only picks bytes < 32 other than
        // \t, \n and \r. A control byte that is also a sentence byte must not be read as
        // output text: here fl_nosp = '[' is consumed after a member, so the following literal
        // '[' is a single bracket and the next member is not at a sentence start.
        let words = vec![b"hello".to_vec()];
        let mut body = vec![0x80, b'x', 0x80, b'[', b'[', 0x80, b'['];
        body.extend_from_slice(&[b'x'; 100]);
        let mut want = b"Hello xhello[hello".to_vec();
        want.extend_from_slice(&[b'x'; 100]);
        let s = pw_stream(1 | 2 | 4, 64, 56, [1, 2, 3, b'[', 5], &words, &body, want.len() as u64);
        let mut out = Vec::new();
        assert!(decode(&s, &mut out));
        assert!(out == want, "{:?}", String::from_utf8_lossy(&out[..out.len().min(24)]));
        assert!(assert_same_decode(&s, "nosp '['"));

        // The same for every sentence byte in every control slot: the byte after the control
        // is a space (or the same byte, for the doubled `[[` and `==`).
        for c in [b'[', b'=', b'\n', b'\r', b'.', b'!', b'?', b'>', b' ', b'x', 9, 200] {
            for slot in 0..5 {
                let mut ctl = [1, 2, 3, 4, 5];
                ctl[slot] = c;
                let next = if c == b'[' || c == b'=' { c } else { b' ' };
                let mut body = Vec::new();
                for _ in 0..8 {
                    body.extend_from_slice(&[0x80, c, next, 0x80, c, b' ', b'w', b'o', b'r', b'd', b' ']);
                }
                body.extend_from_slice(&[b'x'; 80]);
                for flags in [0u8, 3, 7] {
                    let mut out = Vec::new();
                    let ok = decode_scalar(&pw_stream(flags, 64, 56, ctl, &words, &body, u64::MAX >> 1), &mut out);
                    assert!(!ok);
                    // The true size, found by trying every candidate the stream allows.
                    let found = (0..=body.len() * 6).find(|&len| {
                        decode_scalar(&pw_stream(flags, 64, 56, ctl, &words, &body, len as u64), &mut out)
                    });
                    if let Some(len) = found {
                        assert!(assert_same_decode(&pw_stream(flags, 64, 56, ctl, &words, &body, len as u64), "custom control"));
                    }
                }
            }
        }
    }

    /// Text that exercises every token kind: members in all case forms, long, mixed-case and
    /// non-ASCII words, sentence punctuation, `[[` and `==`, newlines, space runs, control
    /// bytes and stray high bytes.
    fn rich_text(rng: &mut Rng, len: usize) -> Vec<u8> {
        const VOCAB: &[&str] = &[
            "the", "of", "and", "to", "in", "is", "was", "that", "for", "it", "with", "as", "his", "on", "be",
            "at", "by", "had", "this", "which", "from", "or", "but", "not", "are", "were", "she", "her", "they",
            "there", "been", "one", "all", "would", "their", "time", "people", "should", "through", "against",
            "international", "government", "however", "between", "language", "category", "history", "a", "i",
        ];
        let mut t = Vec::with_capacity(len + 64);
        while t.len() < len {
            let k = rng.below(1000);
            let w = VOCAB[rng.below(VOCAB.len())].as_bytes();
            match k {
                0..=599 => t.extend_from_slice(w),
                600..=699 => {
                    t.push(w[0].to_ascii_uppercase());
                    t.extend_from_slice(&w[1..]);
                }
                700..=739 => t.extend(w.iter().map(u8::to_ascii_uppercase)),
                740..=749 => t.extend_from_slice(b"iPhone"),
                750..=754 => t.extend_from_slice(b"antidisestablishmentarianismus"),
                755..=769 => t.extend_from_slice("caf\u{e9} \u{fc}ber na\u{ef}ve".as_bytes()),
                770..=799 => t.extend_from_slice(b". "),
                800..=809 => t.extend_from_slice(b"! "),
                810..=819 => t.extend_from_slice(b"? "),
                820..=829 => t.extend_from_slice(b"\n"),
                830..=834 => t.extend_from_slice(b"\r\n"),
                835..=844 => t.extend_from_slice(b"[["),
                845..=854 => t.extend_from_slice(b"]]"),
                855..=859 => t.extend_from_slice(b"=="),
                860..=869 => t.extend_from_slice(b", "),
                870..=874 => t.extend_from_slice(b"  "),
                875..=879 => t.extend_from_slice(b"<b>"),
                880..=884 => t.extend_from_slice(b"1994"),
                885..=886 => t.push(1 + rng.below(8) as u8),
                887..=888 => t.push(0xa0 + rng.below(32) as u8),
                889..=893 => t.extend_from_slice(b"don't"),
                894..=896 => t.push(b'\t'),
                _ => {}
            }
            if rng.below(3) != 0 {
                t.push(b' ');
            }
        }
        t
    }

    fn rich_configs() -> Vec<Config> {
        let base = [turbo(), fast_bwt(), tar_mdl(), Config::default()];
        let mut v = Vec::new();
        for c in base {
            v.push(c.clone());
            v.push(Config { n1_slots: 128, n2_leads: 0, n3_leads: 0, ..c.clone() });
            v.push(Config { n1_slots: 16, n2_leads: 2, n3_leads: 8, ..c.clone() });
            v.push(Config { multilingual: !c.multilingual, implicit_space: !c.implicit_space, ..c });
        }
        v
    }

    /// Random edits of a valid stream: bit flips, byte values that matter to the decoder,
    /// header fields (bands, flags, control bytes, size), truncation, insertion, deletion.
    fn mutate(rng: &mut Rng, s: &[u8]) -> Vec<u8> {
        let mut b = s.to_vec();
        let body_pos = |rng: &mut Rng, b: &[u8]| 22 + rng.below(b.len() - 22);
        match rng.below(10) {
            0 | 1 => {
                let i = body_pos(rng, &b);
                b[i] ^= 1 << rng.below(8);
            }
            2 => {
                let i = body_pos(rng, &b);
                b[i] = [0x80, 0xff, 0x7f, 0, 1, 2, 3, 4, 5, b' ', b'\n', b'.', b'['][rng.below(13)];
            }
            3 => b[3 + rng.below(2)] = rng.next() as u8,
            4 => b[2] = rng.below(16) as u8,
            5 => b[5 + rng.below(5)] = rng.below(32) as u8,
            6 => {
                let size = u64::from_le_bytes(b[10..18].try_into().unwrap());
                let d = rng.below(5) as u64;
                let size = if rng.below(2) == 0 { size.wrapping_sub(d + 1) } else { size + d + 1 };
                b[10..18].copy_from_slice(&size.to_le_bytes());
            }
            7 => b.truncate(22 + rng.below(b.len() - 22)),
            8 => {
                let i = body_pos(rng, &b);
                b.insert(i, rng.next() as u8);
            }
            _ => {
                let i = body_pos(rng, &b);
                b.remove(i);
            }
        }
        b
    }

    #[test]
    fn fast_decode_matches_scalar_on_random_and_mutated_streams() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut fast_streams = 0;
        for round in 0..24 {
            let text = rich_text(&mut rng, 20_000 + round * 7_000);
            for cfg in rich_configs() {
                let mut enc = Vec::new();
                if !encode(&text, &mut enc, &cfg) {
                    continue;
                }
                fast_streams += takes_fast_path(&enc) as usize;
                assert!(assert_same_decode(&enc, "valid"), "round {round} {cfg:?}");
                let mut out = Vec::new();
                assert!(decode(&enc, &mut out) && out == text);
                for _ in 0..60 {
                    let m = mutate(&mut rng, &enc);
                    assert_same_decode(&m, "mutant");
                }
            }
        }
        assert!(fast_streams > 200, "{fast_streams}");
    }

    #[test]
    fn fast_decode_matches_scalar_with_shared_dict() {
        let mut rng = Rng(77);
        for (text, cfg) in [(english(300_000), turbo()), (multilingual(200_000), fast_bwt()), (rich_text(&mut rng, 150_000), turbo())] {
            let dict = SharedPwDict::build(&text, &cfg).expect("dict");
            for part in [&text[..], &text[1000..61_000], &text[5..200]] {
                let mut enc = Vec::new();
                if !encode_with_shared_dict(part, &mut enc, &dict) {
                    continue;
                }
                let (mut a, mut b) = (Vec::new(), Vec::new());
                assert!(decode_with_shared_dict(&enc, &mut a, &dict) && a == part);
                assert!(decode_shared_scalar(&enc, &mut b, &dict) && b == part);
                for _ in 0..300 {
                    let mut m = enc.clone();
                    let i = SHARED_STREAM_HEADER_LEN + rng.below(m.len() - SHARED_STREAM_HEADER_LEN);
                    m[i] ^= 1 << rng.below(8);
                    let ra = decode_with_shared_dict(&m, &mut a, &dict);
                    let rb = decode_shared_scalar(&m, &mut b, &dict);
                    assert_eq!(ra, rb);
                    assert!(!ra || a == b);
                }
            }
        }
    }

    #[test]
    fn fast_decode_three_byte_window_edges() {
        let words = vec![b"Abc!".to_vec(), b"xYz".to_vec()];
        for offset in 0..64 {
            // With both earlier bands empty, every code needs two high-bit tails.
            let mut body = vec![b'x'; offset];
            body.extend_from_slice(&[128, 128, 128, 5, 128, 128, 129, 4]);
            body.extend_from_slice(&[b'x'; 80]);
            let size = (offset + 88) as u64;
            let make = |b: &[u8]| pw_stream(7, 0, 0, [1, 2, 3, 4, 5], &words, b, size);
            assert!(assert_same_decode(&make(&body), "three-byte code"));
            for i in [1, 2, 5, 6] {
                assert!(!assert_same_decode(&make(&body[..offset + i]), "truncated code"));
                let mut bad = body.clone();
                bad[offset + i] = 0x7f;
                assert!(!assert_same_decode(&make(&bad), "low continuation"));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_body_differential() {
        const RUNS: &[&[u8]] = &[b"", b" ", b"[", b"=", b"\r\n", b".   ", b"==", b"[[", b"!? "];
        let mut rng = Rng(0xa186_f041_3a5e_89d7);
        let mut dict = vec![b"word".to_vec(), b"mIxEd".to_vec(), b"7z-8".to_vec(), b"\xe9A".to_vec()];
        for &c in b".!?>[=\n\r" {
            dict.push(vec![b'A', b'b', c]);
        }
        for len in 1..=32 {
            dict.push(vec![b'X'; len]);
        }
        let ctl = [1, 2, 3, 4, 5];
        for flags in 0..16 {
            let stream = pw_stream(flags, 64, 56, ctl, &dict, &[], 0);
            let mut pos = 22;
            let (words, max_wl) = parse_words(&stream, &mut pos, dict.len(), flags & 1 != 0).unwrap();
            let bc = BodyCfg::of(&parse_header(&stream).unwrap());
            if !fast::usable(&bc) {
                return;
            }
            // Separate word source, as for a shared dictionary. Include short sizes that
            // public decode() normally routes directly to the scalar implementation.
            let check = |body: &[u8], size: u64| {
                let (mut a, mut b) = (Vec::new(), Vec::new());
                let scalar = decode_body_scalar(body, 0, &bc, &words, max_wl, &stream, size, &mut a);
                let simd = fast::decode_body(body, 0, &bc, &words, max_wl, &stream, size, &mut b);
                assert_eq!(scalar, simd, "flags={flags} size={size} body={body:?}");
                assert!(!scalar || a == b, "flags={flags} size={size} body={body:?}");
                scalar
            };
            for n in fast::KERNEL_ROOM - 2..=fast::KERNEL_ROOM + 18 {
                let mut body = vec![2; 65];
                body.extend(std::iter::repeat_n(b'x', n - 4));
                body.push(128);
                assert!(check(&body, n as u64));
            }
            for round in 0..64 {
                let mut body = vec![b' '; round];
                let mut size = round;
                // Vary the window offset, literal run, case, and the state carried from
                // the previous word, including a literal matching a final '[' or '='.
                for i in 0..dict.len() * 2 {
                    let id = (i + round) % dict.len();
                    let run = RUNS[rng.below(RUNS.len())];
                    body.extend_from_slice(run);
                    size += run.len();
                    if rng.below(2) == 1 {
                        body.push(2 + rng.below(2) as u8);
                    }
                    body.push(128 + id as u8);
                    size += dict[id].len();
                    if flags & 4 != 0 {
                        let space = rng.below(2);
                        body.push(4 + space as u8);
                        size += space;
                    }
                }
                assert!(check(&body, size as u64));
                assert!(!check(&body, size as u64 - 1));
                assert!(!check(&body, size as u64 + 1));
                assert!(!check(&body, u64::MAX));
                let cut = rng.below(body.len());
                check(&body[..cut], size as u64);
                for _ in 0..4 {
                    let mut bad = body.clone();
                    let j = rng.below(bad.len());
                    bad[j] = rng.next() as u8;
                    check(&bad, size as u64);
                }
                body.extend_from_slice(&[0xff, 0x80]);
                assert!(!check(&body, size as u64));
            }
        }
    }

    // ------------------------------------------------------------------ fast self-check

    /// `fast::CHECK_CHUNK`, known on every target.
    const CHECK_CHUNK: usize = 8 << 10;
    #[cfg(target_arch = "x86_64")]
    const _: () = assert!(CHECK_CHUNK == fast::CHECK_CHUNK);

    /// `decodes_to` through the scalar body check, the reference of the fast path.
    fn decodes_to_scalar(p: &[u8], want: &[u8]) -> bool {
        let Some(h) = parse_header(p) else {
            return false;
        };
        if h.orig_size != want.len() as u64 || h.num_words > (p.len() - 22) / 2 {
            return false;
        }
        let mut pos = 22usize;
        let Some((words, _)) = parse_words(p, &mut pos, h.num_words, (h.flags & 1) != 0) else {
            return false;
        };
        decodes_to_body_scalar(p, pos, &BodyCfg::of(&h), &words, p, want)
    }

    /// `decodes_to_with_shared_dict` through the scalar body check.
    fn decodes_to_shared_scalar(src: &[u8], dict: &SharedPwDict, want: &[u8]) -> bool {
        parse_shared_header(src) == Some(want.len() as u64)
            && decodes_to_body_scalar(src, SHARED_STREAM_HEADER_LEN, &dict.body, &dict.words, &dict.bytes, want)
    }

    /// `decodes_to` and the scalar check agree on `p` and `want`. Returns the verdict.
    fn assert_same_check(p: &[u8], want: &[u8], what: &str) -> bool {
        let verdict = decodes_to(p, want);
        assert_eq!(verdict, decodes_to_scalar(p, want), "{what}");
        verdict
    }

    /// The same for a shared-dictionary stream.
    fn assert_same_shared_check(src: &[u8], dict: &SharedPwDict, want: &[u8], what: &str) -> bool {
        let verdict = decodes_to_with_shared_dict(src, dict, want);
        assert_eq!(verdict, decodes_to_shared_scalar(src, dict, want), "{what}");
        verdict
    }

    /// Offsets of a `len`-byte text where a wrong byte is most likely missed: both ends, the
    /// middle, and all around the first two chunk boundaries and the last one.
    fn critical_offsets(len: usize) -> Vec<usize> {
        let mut v = vec![0, 1, len / 2, len - 2, len - 1];
        for k in [1, 2, len / CHECK_CHUNK] {
            v.extend((k * CHECK_CHUNK).saturating_sub(4)..k * CHECK_CHUNK + 52);
        }
        v.retain(|&i| i < len);
        v
    }

    /// `prefix` literals, then `count` codes of the only member `word` with implicit spaces
    /// between them (flag 4), and the text they decode to.
    fn spaced_member_stream(prefix: usize, word: &[u8], count: usize) -> (Vec<u8>, Vec<u8>) {
        let mut body = vec![b'x'; prefix];
        body.resize(prefix + count, 0x80);
        let mut want = vec![b'x'; prefix];
        for k in 0..count {
            want.extend_from_slice(word);
            if k + 1 < count {
                want.push(b' ');
            }
        }
        let s = pw_stream(4, 64, 56, [1, 2, 3, 4, 5], &[word.to_vec()], &body, want.len() as u64);
        (s, want)
    }

    #[test]
    fn fast_check_matches_scalar_around_room_and_chunk_sizes() {
        // Every output length around the scalar cut-off and around one and two chunks, as
        // literals only and as members with literals.
        let words = alpha_words(40);
        let sizes = (0..=2 * 64 + 8)
            .chain(CHECK_CHUNK - 72..=CHECK_CHUNK + 72)
            .chain(2 * CHECK_CHUNK - 72..=2 * CHECK_CHUNK + 72);
        for size in sizes {
            for members in [false, true] {
                let (mut body, mut want) = (Vec::new(), Vec::new());
                let mut k = 0usize;
                while want.len() < size {
                    let w = &words[(k * 7) % words.len()];
                    if members && k % 3 != 2 && want.len() + w.len() <= size {
                        body.push(0x80 + ((k * 7) % words.len()) as u8);
                        want.extend_from_slice(w);
                    } else {
                        let lit = [b' ', b'q', b'\n', b'.', b'['][k % 5];
                        body.push(lit);
                        want.push(lit);
                    }
                    k += 1;
                }
                let s = pw_stream(0, 64, 56, [1, 2, 3, 4, 5], &words, &body, size as u64);
                assert!(assert_same_check(&s, &want, "exact"), "size {size} members {members}");
                for at in [0, size / 2, size.wrapping_sub(1)] {
                    if at < size {
                        let mut bad = want.clone();
                        bad[at] ^= 1;
                        assert!(!assert_same_check(&s, &bad, "wrong byte"), "size {size} at {at}");
                    }
                }
                // A body one token longer or shorter than the size the header gives.
                let mut long = s.clone();
                long.push(b'x');
                assert!(!assert_same_check(&long, &want, "one byte too many"), "size {size}");
                if size > 0 {
                    assert!(!assert_same_check(&s[..s.len() - 1], &want, "last token cut"), "size {size}");
                }
            }
        }
    }

    #[test]
    fn fast_check_matches_scalar_when_long_members_cross_chunks() {
        // 28 bytes is the longest member the kernel emits, 29 to 32 always take the slow
        // path. The literal prefix slides every member over the chunk boundaries.
        for wl in [1usize, 15, 16, 17, 27, 28, 29, 31, 32] {
            let word: Vec<u8> = (0..wl).map(|i| b'a' + (i % 26) as u8).collect();
            let count = 3 * CHECK_CHUNK / (wl + 1) + 3;
            for prefix in 0..=wl + 17 {
                let (s, want) = spaced_member_stream(prefix, &word, count);
                assert!(assert_same_check(&s, &want, "exact"), "wl {wl} prefix {prefix}");
                if prefix % 8 == 0 {
                    for at in critical_offsets(want.len()) {
                        let mut bad = want.clone();
                        bad[at] ^= 0x20;
                        assert!(!assert_same_check(&s, &bad, "wrong byte"), "wl {wl} prefix {prefix} at {at}");
                    }
                }
            }
        }
    }

    #[test]
    fn fast_check_matches_scalar_on_cut_and_extended_streams() {
        let mut rng = Rng(0xc0de_2026);
        let text = rich_text(&mut rng, 150_000);
        for cfg in [turbo(), fast_bwt()] {
            let mut enc = Vec::new();
            assert!(encode(&text, &mut enc, &cfg));
            assert!(takes_fast_path(&enc) || !cfg!(target_arch = "x86_64"));
            assert!(assert_same_check(&enc, &text, "valid"));
            let body = 22 + word_list_len(&enc);
            let cuts = (0..64).chain(body - 8..body + 72).chain(enc.len() - 200..enc.len());
            for len in cuts {
                // The last byte may be a flag that writes nothing.
                let same = assert_same_check(&enc[..len], &text, "cut");
                assert!(!same || len + 1 == enc.len(), "cut to {len}");
            }
            // Trailing tokens: literals, codes, an escape with and without its byte, and the
            // two case flags, which write nothing.
            let ctl: [u8; 5] = enc[5..10].try_into().unwrap();
            let tails: [&[u8]; 9] = [
                b"x", b" ", &[0x80], &[0xff, 0xff, 0xff], &[ctl[0]], &[ctl[0], b'x'], &[ctl[1]], &[ctl[2]], &[b'z'; 100],
            ];
            for tail in tails {
                let mut long = enc.clone();
                long.extend_from_slice(tail);
                assert_same_check(&long, &text, "tail");
            }
            // The header size and the text length disagree.
            assert!(!assert_same_check(&enc, &text[..text.len() - 1], "short text"));
        }
    }

    #[test]
    fn fast_check_matches_scalar_on_random_and_mutated_streams() {
        let mut rng = Rng(0x361_361);
        let (mut coded, mut accepted) = (0, 0);
        for round in 0..6 {
            let text = rich_text(&mut rng, 100_000 + round * 9_001);
            for cfg in rich_configs() {
                let mut enc = Vec::new();
                if !encode(&text, &mut enc, &cfg) {
                    continue;
                }
                coded += 1;
                assert!(assert_same_check(&enc, &text, "valid"), "round {round} {cfg:?}");
                for at in critical_offsets(text.len()) {
                    let mut bad = text.clone();
                    bad[at] ^= 1 << rng.below(8);
                    assert!(!assert_same_check(&enc, &bad, "wrong byte"), "round {round} at {at}");
                }
                let mut out = Vec::new();
                for _ in 0..60 {
                    let m = mutate(&mut rng, &enc);
                    assert_same_check(&m, &text, "mutant");
                    // Against what the mutant really decodes to, so that accepting verdicts
                    // are covered as well.
                    if decode_scalar(&m, &mut out) {
                        assert!(assert_same_check(&m, &out, "decoded mutant"));
                        accepted += 1;
                    }
                }
            }
        }
        assert!(coded > 60 && accepted > 60, "{coded} {accepted}");
    }

    #[test]
    fn fast_check_matches_scalar_with_shared_dict() {
        let mut rng = Rng(4242);
        for (text, cfg) in [
            (english(300_000), turbo()),
            (multilingual(200_000), fast_bwt()),
            (rich_text(&mut rng, 150_000), turbo()),
        ] {
            let dict = SharedPwDict::build(&text, &cfg).expect("dict");
            // The same members with two of them swapped: every code is valid, some words differ.
            let mut swapped = dict.clone();
            swapped.words.swap(0, 1);
            for part in [&text[..], &text[1000..61_000], &text[7..7 + CHECK_CHUNK + 1]] {
                let mut enc = Vec::new();
                assert!(encode_with_shared_dict(part, &mut enc, &dict));
                assert!(assert_same_shared_check(&enc, &dict, part, "valid"));
                assert!(!assert_same_shared_check(&enc, &swapped, part, "wrong dictionary"));
                assert_same_shared_check(&enc[..enc.len() - 1], &dict, part, "last byte cut");
                assert!(!assert_same_shared_check(&enc[..enc.len() / 2], &dict, part, "half"));
                let mut long = enc.clone();
                long.push(b'x');
                assert!(!assert_same_shared_check(&long, &dict, part, "tail"));
                for at in critical_offsets(part.len()) {
                    let mut bad = part.to_vec();
                    bad[at] ^= 1 << rng.below(8);
                    assert!(!assert_same_shared_check(&enc, &dict, &bad, "wrong byte"), "at {at}");
                }
                for _ in 0..200 {
                    let mut m = enc.clone();
                    let i = SHARED_STREAM_HEADER_LEN + rng.below(m.len() - SHARED_STREAM_HEADER_LEN);
                    m[i] ^= 1 << rng.below(8);
                    assert_same_shared_check(&m, &dict, part, "mutant");
                }
            }
        }
    }

    #[test]
    fn check_falls_back_to_scalar_on_unusual_control_bytes() {
        // Control bytes the kernel does not take. Flags 0 and a member-free tail keep the
        // expected text known without a decoder.
        let words = alpha_words(8);
        for c in [b'\n', b'\r', b'[', b' ', 200] {
            for slot in 0..5 {
                let mut ctl = [1, 2, 3, 4, 5];
                ctl[slot] = c;
                let (mut body, mut want) = (Vec::new(), Vec::new());
                for k in 0..4000usize {
                    body.extend_from_slice(&[0x80 + (k % 8) as u8, b'y']);
                    want.extend_from_slice(&words[k % 8]);
                    want.push(b'y');
                }
                let s = pw_stream(0, 64, 56, ctl, &words, &body, want.len() as u64);
                assert!(!takes_fast_path(&s));
                assert!(assert_same_check(&s, &want, "unusual control byte"));
                *want.last_mut().unwrap() ^= 1;
                assert!(!assert_same_check(&s, &want, "unusual control byte, wrong end"));
            }
        }
    }

    /// Corpus files are opt-in, as in `repr::tests`: set `UZ_CORPUS_DIR`.
    pub(super) fn corpus_file(name: &str, max: usize) -> Option<Vec<u8>> {
        let dir = std::env::var_os("UZ_CORPUS_DIR")?;
        let mut data = std::fs::read(std::path::Path::new(&dir).join(name)).ok()?;
        data.truncate(max);
        Some(data)
    }

    #[test]
    fn fast_decode_matches_scalar_on_corpus_text() {
        let files = [
            "enwik8-10M",
            "dickens",
            "xml",
            "universal-v2/02_source_code/code_sqlite3.c",
            "universal-v2/01_text_prose/prose_gutenberg_multilingual.txt",
            "universal-v2/01_text_prose/html_whatwg_spec.html",
        ];
        let mut rng = Rng(12345);
        for name in files {
            let Some(data) = corpus_file(name, 4 << 20) else {
                eprintln!("skipped {name}: UZ_CORPUS_DIR unset or file missing");
                continue;
            };
            let mut coded = 0;
            for cfg in rich_configs() {
                let mut enc = Vec::new();
                if !encode(&data, &mut enc, &cfg) {
                    continue;
                }
                coded += 1;
                assert!(takes_fast_path(&enc), "{name}");
                let mut out = Vec::new();
                assert!(decode(&enc, &mut out) && out == data, "{name} {cfg:?}");
                assert!(assert_same_decode(&enc, name));
                assert!(assert_same_check(&enc, &data, name), "{name} {cfg:?}");
            }
            assert!(coded > 0, "{name}: no config coded it");
            // Mutants of a smaller stream.
            let mut enc = Vec::new();
            if encode(&data[..data.len().min(300_000)], &mut enc, &turbo()) {
                for _ in 0..400 {
                    assert_same_decode(&mutate(&mut rng, &enc), name);
                }
            }
        }
    }
}
