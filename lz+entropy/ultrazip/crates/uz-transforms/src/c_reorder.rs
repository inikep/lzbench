// Exact port of src/reorder.h (TF-IDF cosine chain for `c`): MediaWiki article reordering + id/timestamp deltas.
use std::collections::BTreeMap;

const MARK: &[u8] = b"  <page>\n";
const ENDMARK: &[u8] = b"  </page>\n";
const RO_K: usize = 8192;
const RO_DFDIV: u32 = 4;
const RO_MAXDF: u32 = 3000;
const RO_WIN: usize = 7;

const F_ID: u32 = 1;
const F_TIME: u32 = 2;
const FIELDWIN: usize = 2048;
const HDR: usize = 13;
const MINPAGES: usize = 64;
const MINDF: u32 = 2;
const MINWORD: usize = 5;

const T_MIN: i64 = 631_152_000;
const T_MAX: i64 = 4_102_444_800;
const TS_OPEN: &[u8] = b"<timestamp>";
const TS_CLOSE: &[u8] = b"</timestamp>";

#[inline(always)]
fn at(d: &[u8], i: usize, pat: &[u8]) -> bool {
    i + pat.len() <= d.len() && &d[i..i + pat.len()] == pat
}

fn split_pages(d: &[u8], from: usize, to: usize, start: &mut Vec<usize>) -> bool {
    start.clear();
    if from >= to || !at(d, from, MARK) {
        return false;
    }
    let mut i = from;
    while i + MARK.len() <= to {
        if d[i] == b' ' && at(d, i, MARK) {
            start.push(i);
            i += MARK.len();
        } else if let Some(rel) = d[i + 1..to].iter().position(|&b| b == b' ') {
            i += 1 + rel;
        } else {
            break;
        }
    }
    true
}

#[inline(always)]
fn index_bytes(n: u32) -> usize {
    if n <= 256 {
        1
    } else if n <= 65536 {
        2
    } else {
        3
    }
}

#[inline(always)]
fn idf(a: u32, b: u32) -> u32 {
    let mut q = ((a as u64) << 16) / (b as u64);
    let mut r = 0u32;
    while q >= (2u64 << 16) {
        q >>= 1;
        r += 16;
    }
    let mut i = 8u32;
    while i >= 1 {
        q = (q * q) >> 16;
        if q >= (2u64 << 16) {
            q >>= 1;
            r += i;
        }
        i >>= 1;
    }
    r
}

#[inline(always)]
fn isqrt64_ceil(s: u64) -> u64 {
    if s <= 1 {
        return 1;
    }
    let mut x = 1u64 << ((64 - (s - 1).leading_zeros()) / 2 + 1);
    loop {
        let y = (x + s / x) >> 1;
        if y >= x {
            break;
        }
        x = y;
    }
    while x * x < s {
        x += 1;
    }
    x
}

struct FlatMap64 {
    key: Vec<u64>,
    val: Vec<u32>,
    mask: usize,
    used: usize,
}

impl FlatMap64 {
    const EMPTY: u64 = !0u64;

    fn new(cap: usize) -> Self {
        let mut c = 1usize << 14;
        while c < cap {
            c <<= 1;
        }
        Self {
            key: vec![Self::EMPTY; c],
            val: vec![0; c],
            mask: c - 1,
            used: 0,
        }
    }

    #[inline(always)]
    fn slot_of(k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize
    }

    #[inline(always)]
    fn find(&self, k: u64) -> Option<u32> {
        let mut i = Self::slot_of(k) & self.mask;
        loop {
            // SAFETY: `i` is always masked by `mask`, and `key.len() == val.len() == mask + 1`
            // (a power of two) is maintained by `new` and the rehash in `at_mut`.
            let ki = unsafe { *self.key.get_unchecked(i) };
            if ki == k {
                // SAFETY: same masked index as above, `val.len() == key.len()`.
                return Some(unsafe { *self.val.get_unchecked(i) });
            }
            if ki == Self::EMPTY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn at_mut(&mut self, k: u64) -> &mut u32 {
        if self.used * 2 > self.mask {
            let new_len = (self.mask + 1) * 2;
            let new_mask = new_len - 1;
            let mut nk = vec![Self::EMPTY; new_len];
            let mut nv = vec![0u32; new_len];
            for j in 0..self.key.len() {
                let ok = self.key[j];
                if ok != Self::EMPTY {
                    let mut i = Self::slot_of(ok) & new_mask;
                    while nk[i] != Self::EMPTY {
                        i = (i + 1) & new_mask;
                    }
                    nk[i] = ok;
                    nv[i] = self.val[j];
                }
            }
            self.key = nk;
            self.val = nv;
            self.mask = new_mask;
        }
        let mut i = Self::slot_of(k) & self.mask;
        loop {
            if self.key[i] == k {
                return &mut self.val[i];
            }
            if self.key[i] == Self::EMPTY {
                self.key[i] = k;
                self.used += 1;
                return &mut self.val[i];
            }
            i = (i + 1) & self.mask;
        }
    }
}

struct TfidfCsr<'a> {
    pf: &'a [u32],
    pw: &'a [u32],
    poff: &'a [usize],
    norm: &'a [u64],
    inv_off: &'a [usize],
}

fn select_order_tfidf(
    csr: &TfidfCsr<'_>,
    inv_end: &mut [usize],
    inv_data: &mut [u32],
    order: &mut Vec<u32>,
) {
    let TfidfCsr { pf, pw, poff, norm, inv_off } = *csr;
    let n = norm.len();
    const UNTOUCHED: u8 = 0;
    const TOUCHED_ZERO: u8 = 1;
    const TOUCHED_POS: u8 = 2;
    const DONE: u8 = 3;

    let mut state = vec![UNTOUCHED; n];
    // Rolling history sum:
    // - Before iteration `k`'s `cur` scan, `win[j] = H_k(j) = sum_{m=max(0, k-1-RO_WIN)}^{k-2} x_{order[m]}^T x_j`
    //   for every unplaced page `j` (`state[j] != DONE`).
    // - During `cur = order[k-1]`'s scan, live postings add `x_{cur}^T x_j` into `win[j]`,
    //   so `win[j] == S_k(j)` whenever `x_{cur}^T x_j > 0`, and `win[j]` already holds
    //   the incoming `order[k-1]` term for iteration `k + 1`.
    // - At the end of iteration `k` (when `k >= 1 + RO_WIN` and `k + 1 < n`), subtracting
    //   outgoing `order[k - 1 - RO_WIN]` restores `win[j] = H_{k+1}(j)` for all unplaced
    //   pages. Every posting still in `inv_data[inv_off[f]..inv_end[f]]` survived compaction
    //   when `order[k - 1 - RO_WIN]` was `cur`, so it received `+prod` then and cannot
    //   underflow.
    let mut win = vec![0u64; n];
    let mut touched: Vec<u32> = Vec::new();
    order.clear();
    order.reserve(n);
    if n == 0 {
        return;
    }

    let mut cur = 0usize;
    let mut next = 1usize;
    state[0] = DONE;
    order.push(0);

    for k in 1..n {
        touched.clear();
        for i in poff[cur]..poff[cur + 1] {
            let f = pf[i] as usize;
            let wc = pw[i] as u64;
            let prod = wc * wc;
            let mut live = inv_off[f];
            let end_f = inv_end[f];
            // Invariants for the unchecked accesses below: `inv_off[f] <= live <= idx < end_f <=
            // inv_off[f + 1] <= inv_data.len()` (built from prefix sums and only ever shrunk),
            // and every posting's `page < n == state.len() == win.len()`.
            unsafe {
                if prod != 0 {
                    for idx in inv_off[f]..end_f {
                        let qp_u32 = *inv_data.get_unchecked(idx);
                        let qp = qp_u32 as usize;
                        let st = *state.get_unchecked(qp);
                        if st == DONE {
                            continue;
                        }
                        *inv_data.get_unchecked_mut(live) = qp_u32;
                        live += 1;
                        if st != TOUCHED_POS {
                            if st == UNTOUCHED {
                                touched.push(qp_u32);
                            }
                            *state.get_unchecked_mut(qp) = TOUCHED_POS;
                        }
                        *win.get_unchecked_mut(qp) += prod;
                    }
                } else {
                    for idx in inv_off[f]..end_f {
                        let qp_u32 = *inv_data.get_unchecked(idx);
                        let qp = qp_u32 as usize;
                        let st = *state.get_unchecked(qp);
                        if st == DONE {
                            continue;
                        }
                        *inv_data.get_unchecked_mut(live) = qp_u32;
                        live += 1;
                        if st == UNTOUCHED {
                            *state.get_unchecked_mut(qp) = TOUCHED_ZERO;
                            touched.push(qp_u32);
                        }
                    }
                }
            }
            inv_end[f] = live;
        }
        let mut best = n;
        let mut best_score = 0u64;
        let mut best_norm = 1u64;
        for &j in &touched {
            let ju = j as usize;
            let st = state[ju];
            state[ju] = UNTOUCHED;
            let sc = if st == TOUCHED_POS { win[ju] } else { 0 };
            if best == n {
                best = ju;
                best_score = sc;
                best_norm = norm[ju];
            } else {
                let nj = norm[ju];
                let lhs = (sc as u128) * (best_norm as u128);
                let rhs = (best_score as u128) * (nj as u128);
                if lhs > rhs || (lhs == rhs && ju < best) {
                    best = ju;
                    best_score = sc;
                    best_norm = nj;
                }
            }
        }
        if best == n {
            while state[next] == DONE {
                next += 1;
            }
            best = next;
        }
        state[best] = DONE;
        order.push(best as u32);
        cur = best;
        if k > RO_WIN && k + 1 < n {
            let pv = order[k - 1 - RO_WIN] as usize;
            for i in poff[pv]..poff[pv + 1] {
                let wc = pw[i] as u64;
                let prod = wc * wc;
                if prod == 0 {
                    continue;
                }
                let f = pf[i] as usize;
                let s0 = inv_off[f];
                let s1 = inv_end[f];
                // SAFETY: `s0 <= s1 <= inv_data.len()` and every `qp < n == win.len()`.
                unsafe {
                    for &qp_u32 in inv_data.get_unchecked(s0..s1) {
                        let w = win.get_unchecked_mut(qp_u32 as usize);
                        debug_assert!(*w >= prod);
                        *w -= prod;
                    }
                }
            }
        }
    }
}

fn choose_order_tfidf(d: &[u8], start: &[usize], end: usize, order: &mut Vec<u32>) {
    let n = start.len();
    let page_words = |p: usize, w: &mut Vec<u64>| {
        w.clear();
        let a = start[p];
        let b = if p + 1 < n { start[p + 1] } else { end };
        let mut i = a;
        while i < b {
            if (d[i] | 32).wrapping_sub(b'a') >= 26 {
                i += 1;
                continue;
            }
            let mut h = 0u64;
            let mut j = i;
            while j < b && (d[j] | 32).wrapping_sub(b'a') < 26 {
                h = h
                    .wrapping_add((d[j] | 32) as u64)
                    .wrapping_mul(0x2F0B_4C87_D5A9_E3B1);
                j += 1;
            }
            if j - i >= MINWORD {
                w.push(h);
            }
            i = j;
        }
        w.sort_unstable();
    };

    let mut df = FlatMap64::new(1 << 14);
    let mut w = Vec::new();
    for p in 0..n {
        page_words(p, &mut w);
        for i in 0..w.len() {
            if i == 0 || w[i] != w[i - 1] {
                *df.at_mut(w[i]) += 1;
            }
        }
    }

    let maxdf = ((n as u32) / RO_DFDIV).clamp(100, RO_MAXDF);
    // Keep each key's document frequency next to it so no second lookup is needed.
    // Keys are unique, so sorting the pairs yields exactly the key order.
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(df.used);
    for (&k, &v) in df.key.iter().zip(&df.val) {
        if k != FlatMap64::EMPTY && v >= MINDF && v <= maxdf {
            keys.push((k, v));
        }
    }
    keys.sort_unstable();
    let mut fw = vec![0u32; keys.len()];
    let mut fid = FlatMap64::new(keys.len() * 2 + 16);
    for (i, &(k, dfk)) in keys.iter().enumerate() {
        *fid.at_mut(k) = i as u32;
        fw[i] = idf(n as u32, dfk);
    }
    drop(df);
    drop(keys);

    let mut pf: Vec<u32> = Vec::new();
    let mut pw: Vec<u32> = Vec::new();
    let mut poff = vec![0usize; n + 1];
    let mut norm = vec![1u64; n];
    let mut inv_cnt = vec![0u32; fw.len()];
    let mut cand: Vec<(u32, u32)> = Vec::new();

    for p in 0..n {
        page_words(p, &mut w);
        cand.clear();
        let mut i = 0usize;
        while i < w.len() {
            let mut j = i;
            while j < w.len() && w[j] == w[i] {
                j += 1;
            }
            if let Some(id) = fid.find(w[i]) {
                cand.push((fw[id as usize], id));
            }
            i = j;
        }
        cand.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if cand.len() > RO_K {
            cand.truncate(RO_K);
        }
        let mut s = 0u64;
        for &(weight, feat) in &cand {
            pf.push(feat);
            pw.push(weight);
            inv_cnt[feat as usize] += 1;
            s += (weight as u64) * (weight as u64);
        }
        poff[p + 1] = pf.len();
        norm[p] = isqrt64_ceil(s);
    }
    drop(fid);

    let mut inv_off = vec![0usize; fw.len() + 1];
    for f in 0..fw.len() {
        inv_off[f + 1] = inv_off[f] + inv_cnt[f] as usize;
    }
    let mut inv_data = vec![0u32; inv_off[fw.len()]];
    let mut inv_end = inv_off[..fw.len()].to_vec();
    for p in 0..n {
        for &f in &pf[poff[p]..poff[p + 1]] {
            let f = f as usize;
            inv_data[inv_end[f]] = p as u32;
            inv_end[f] += 1;
        }
    }
    drop(inv_cnt);

    let csr = TfidfCsr {
        pf: &pf,
        pw: &pw,
        poff: &poff,
        norm: &norm,
        inv_off: &inv_off,
    };
    select_order_tfidf(&csr, &mut inv_end, &mut inv_data, order);
}

fn find_num(
    d: &[u8],
    from: usize,
    lim: usize,
    open: &[u8],
    close: &[u8],
    sign: bool,
) -> Option<(usize, usize, i64)> {
    let ol = open.len();
    let cl = close.len();
    if from + ol > lim {
        return None;
    }
    for i in from..=lim - ol {
        if d[i] != open[0] || !at(d, i, open) {
            continue;
        }
        let mut j = i + ol;
        let neg = sign && j < lim && d[j] == b'-';
        if neg {
            j += 1;
        }
        let dig = j;
        let mut x = 0i64;
        while j < lim && d[j].is_ascii_digit() && j - dig < 10 {
            x = x * 10 + (d[j] - b'0') as i64;
            j += 1;
        }
        let l = j - dig;
        if l == 0
            || (l > 1 && d[dig] == b'0')
            || (neg && x == 0)
            || j + cl > lim
            || !at(d, j, close)
        {
            return None;
        }
        let pos = i + ol;
        return Some((pos, j - pos, if neg { -x } else { x }));
    }
    None
}

fn put_decimal(o: &mut Vec<u8>, v: i64) {
    let mut t = [0u8; 20];
    let mut k = 0usize;
    let mut u = if v < 0 {
        o.push(b'-');
        (-v) as u64
    } else {
        v as u64
    };
    loop {
        t[k] = b'0' + (u % 10) as u8;
        k += 1;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    while k > 0 {
        k -= 1;
        o.push(t[k]);
    }
}

#[inline(always)]
/// Ported to Rust from Howard Hinnant's civil calendar algorithm (2013, Public Domain).
fn days_from_civil(mut y: i64, m: u32, d: u32) -> i64 {
    if m <= 2 {
        y -= 1;
    }
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe as i64 - 719468
}

#[inline(always)]
fn civil_from_days(mut z: i64) -> (i64, u32, u32) {
    z += 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe as i64 + era * 400 + if m <= 2 { 1 } else { 0 };
    (y, m, d)
}

fn parse_time(d: &[u8], p: usize, lim: usize) -> Option<i64> {
    if p + 20 > lim {
        return None;
    }
    const PAT: &[u8; 20] = b"0000-00-00T00:00:00Z";
    let mut v = [0u32; 6];
    let mut f = 0usize;
    for i in 0..20 {
        let c = d[p + i];
        if PAT[i] == b'0' {
            if !c.is_ascii_digit() {
                return None;
            }
            v[f] = v[f] * 10 + (c - b'0') as u32;
        } else {
            if c != PAT[i] {
                return None;
            }
            f += 1;
        }
    }
    if v[1] < 1 || v[1] > 12 || v[2] < 1 || v[2] > 31 || v[3] > 23 || v[4] > 59 || v[5] > 59 {
        return None;
    }
    let days = days_from_civil(v[0] as i64, v[1], v[2]);
    let (y, m, dd) = civil_from_days(days);
    if y != v[0] as i64 || m != v[1] || dd != v[2] {
        return None;
    }
    let secs = days * 86400 + v[3] as i64 * 3600 + v[4] as i64 * 60 + v[5] as i64;
    if (T_MIN..T_MAX).contains(&secs) {
        Some(secs)
    } else {
        None
    }
}

fn put_time(o: &mut Vec<u8>, secs: i64) {
    let days = secs / 86400;
    let r = secs % 86400;
    let (y, m, d) = civil_from_days(days);
    let v = [
        y as u32,
        m,
        d,
        (r / 3600) as u32,
        ((r / 60) % 60) as u32,
        (r % 60) as u32,
    ];
    const SEP: [u8; 6] = *b"--T::Z";
    for i in 0..6 {
        if i == 0 {
            o.push(b'0' + (v[0] / 1000) as u8);
            o.push(b'0' + ((v[0] / 100) % 10) as u8);
        }
        o.push(b'0' + ((v[i] / 10) % 10) as u8);
        o.push(b'0' + (v[i] % 10) as u8);
        o.push(SEP[i]);
    }
}

fn expected_time(seen: &BTreeMap<u32, i64>, rev: u32) -> i64 {
    let Some((&hi_k, &hi_v)) = seen.range(rev..).next() else {
        // No revision >= `rev`: reuse the latest known time, or T_MIN for an empty map.
        return seen.values().next_back().copied().unwrap_or(T_MIN);
    };
    if hi_k == rev {
        return hi_v;
    }
    let Some((&lo_k, &lo_v)) = seen.range(..rev).next_back() else {
        return hi_v;
    };
    lo_v + (hi_v - lo_v) * (rev - lo_k) as i64 / (hi_k - lo_k) as i64
}

#[derive(Default, Clone, Copy)]
struct Fields {
    idpos: usize,
    idlen: usize,
    tpos: usize,
    tlen: usize,
    id: i64,
    rev: i64,
    tval: i64,
}

fn find_fields(d: &[u8], a: usize, b: usize, want_time: bool, coded: bool) -> Option<Fields> {
    let lim = if b - a > FIELDWIN { a + FIELDWIN } else { b };
    let (idpos, idlen, id) = find_num(d, a, lim, b"<id>", b"</id>", false)?;
    if id > 0xFFFF_FFFF {
        return None;
    }
    let mut f = Fields {
        idpos,
        idlen,
        id,
        ..Default::default()
    };
    if !want_time {
        return Some(f);
    }
    let (rp, rl, rev) = find_num(d, idpos + idlen, lim, b"<id>", b"</id>", false)?;
    if rev >= (1i64 << 31) {
        return None;
    }
    f.rev = rev;
    if coded {
        let (tpos, tlen, tval) = find_num(d, rp + rl, lim, TS_OPEN, TS_CLOSE, true)?;
        f.tpos = tpos;
        f.tlen = tlen;
        f.tval = tval;
        return Some(f);
    }
    if rp + rl + 11 > lim {
        return None;
    }
    for i in rp + rl..=lim - 11 {
        if d[i] != b'<' || !at(d, i, TS_OPEN) {
            continue;
        }
        f.tpos = i + 11;
        f.tlen = 20;
        let tval = parse_time(d, f.tpos, lim)?;
        if f.tpos + 20 + 12 <= lim && at(d, f.tpos + 20, TS_CLOSE) {
            f.tval = tval;
            return Some(f);
        }
        return None;
    }
    None
}

pub fn encode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if inp.len() < 4096 || inp.len() as u64 >= 0xFFFF_FFFF {
        return false;
    }
    let mut first = None;
    for i in 0..=inp.len() - MARK.len() {
        if inp[i] == b' ' && at(inp, i, MARK) {
            first = Some(i);
            break;
        }
    }
    let Some(first) = first else {
        return false;
    };
    let mut tail = 0usize;
    let mut i = inp.len() - ENDMARK.len() + 1;
    while i > first {
        i -= 1;
        if inp[i] == b' ' && at(inp, i, ENDMARK) {
            tail = i + ENDMARK.len();
            break;
        }
    }
    if tail <= first {
        return false;
    }
    let mut start = Vec::new();
    if !split_pages(inp, first, tail, &mut start)
        || start.len() < MINPAGES
        || start.len() >= (1 << 24)
    {
        return false;
    }
    let n = start.len();
    let page_end = |o: usize| if o + 1 < n { start[o + 1] } else { tail };

    let mut fl = vec![Fields::default(); n];
    let mut fields = F_ID | F_TIME;
    for o in 0..n {
        if (fields & F_TIME) == 0 {
            break;
        }
        if let Some(f) = find_fields(inp, start[o], page_end(o), true, false) {
            fl[o] = f;
        } else {
            fields &= !F_TIME;
        }
    }
    if (fields & F_TIME) == 0 {
        for o in 0..n {
            if (fields & F_ID) == 0 {
                break;
            }
            if let Some(f) = find_fields(inp, start[o], page_end(o), false, false) {
                fl[o] = f;
            } else {
                fields &= !F_ID;
            }
        }
    }
    if (fields & F_ID) != 0 {
        for o in 1..n {
            if fl[o].id <= fl[o - 1].id {
                fields &= !F_ID;
                break;
            }
        }
    }

    let mut tdiff = Vec::new();
    if (fields & F_TIME) != 0 {
        tdiff.resize(n, 0i64);
        let mut seen = BTreeMap::new();
        for o in 0..n {
            tdiff[o] = fl[o].tval - expected_time(&seen, fl[o].rev as u32);
            seen.insert(fl[o].rev as u32, fl[o].tval);
        }
    }

    let mut order = Vec::new();
    choose_order_tfidf(inp, &start, tail, &mut order);

    out.reserve(inp.len() + HDR + n * 3);
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(first as u32).to_le_bytes());
    out.extend_from_slice(&((inp.len() - tail) as u32).to_le_bytes());
    out.push(fields as u8);
    let iw = index_bytes(n as u32);
    for &ord in &order {
        for b in 0..iw {
            out.push((ord >> (8 * b)) as u8);
        }
    }
    out.extend_from_slice(&inp[..first]);
    for &ord in &order {
        let o = ord as usize;
        let mut a = start[o];
        let b = page_end(o);
        if (fields & F_ID) != 0 {
            out.extend_from_slice(&inp[a..fl[o].idpos]);
            put_decimal(out, if o > 0 { fl[o].id - fl[o - 1].id } else { fl[o].id });
            a = fl[o].idpos + fl[o].idlen;
        }
        if (fields & F_TIME) != 0 {
            out.extend_from_slice(&inp[a..fl[o].tpos]);
            put_decimal(out, tdiff[o]);
            a = fl[o].tpos + fl[o].tlen;
        }
        out.extend_from_slice(&inp[a..b]);
    }
    out.extend_from_slice(&inp[tail..]);
    true
}

trait DecodeSink {
    fn reserve_hint(&mut self, extra: usize);
    fn extend(&mut self, s: &[u8]) -> bool;
    fn finish(self) -> bool;
}

struct VecSink<'a>(&'a mut Vec<u8>);

impl DecodeSink for VecSink<'_> {
    #[inline(always)]
    fn reserve_hint(&mut self, extra: usize) {
        self.0.reserve(extra);
    }
    #[inline(always)]
    fn extend(&mut self, s: &[u8]) -> bool {
        self.0.extend_from_slice(s);
        true
    }
    #[inline(always)]
    fn finish(self) -> bool {
        true
    }
}

struct VerifySink<'a> {
    expected: &'a [u8],
    pos: usize,
}

impl DecodeSink for VerifySink<'_> {
    #[inline(always)]
    fn reserve_hint(&mut self, _extra: usize) {}
    #[inline(always)]
    fn extend(&mut self, s: &[u8]) -> bool {
        let end = self.pos + s.len();
        if end > self.expected.len() || &self.expected[self.pos..end] != s {
            return false;
        }
        self.pos = end;
        true
    }
    #[inline(always)]
    fn finish(self) -> bool {
        self.pos == self.expected.len()
    }
}

fn decode_into<S: DecodeSink>(inp: &[u8], mut sink: S) -> bool {
    let Some(hdr) = inp.first_chunk::<HDR>() else {
        return false;
    };
    let le32 = |at: usize| {
        u32::from_le_bytes([hdr[at], hdr[at + 1], hdr[at + 2], hdr[at + 3]]) as u64
    };
    let n = le32(0);
    let head = le32(4);
    let tail = le32(8);
    let fields = hdr[12] as u32;
    let iw = index_bytes(n as u32);
    let body = HDR as u64 + n * iw as u64;
    if !(1..(1 << 24)).contains(&n)
        || fields > (F_ID | F_TIME)
        || body + head + tail > inp.len() as u64
    {
        return false;
    }
    let n_u = n as usize;
    let body_u = body as usize;
    let from = (body + head) as usize;
    let to = inp.len() - tail as usize;
    let mut start = Vec::new();
    if !split_pages(inp, from, to, &mut start) || start.len() != n_u {
        return false;
    }
    let mut pos = vec![0xFFFF_FFFFu32; n_u];
    for k in 0..n_u {
        let p = &inp[HDR + k * iw..HDR + (k + 1) * iw];
        let mut o = 0u32;
        for (b, &byte) in p.iter().enumerate() {
            o |= (byte as u32) << (8 * b);
        }
        if (o as usize) >= n_u || pos[o as usize] != 0xFFFF_FFFF {
            return false;
        }
        pos[o as usize] = k as u32;
    }
    sink.reserve_hint(inp.len() - body_u + n_u * 24);
    if !sink.extend(&inp[body_u..from]) {
        return false;
    }
    let mut id = 0i64;
    let mut seen = BTreeMap::new();
    let mut tmp = Vec::with_capacity(32);
    for (o, &po) in pos.iter().enumerate() {
        let po = po as usize;
        let mut a = start[po];
        let b = if po + 1 < n_u { start[po + 1] } else { to };
        let f = if fields != 0 {
            let Some(ff) = find_fields(inp, a, b, (fields & F_TIME) != 0, true) else {
                return false;
            };
            ff
        } else {
            Fields::default()
        };
        if (fields & F_ID) != 0 {
            if o > 0 && f.id == 0 {
                return false;
            }
            id += f.id;
            if id > 0xFFFF_FFFF {
                return false;
            }
            if !sink.extend(&inp[a..f.idpos]) {
                return false;
            }
            tmp.clear();
            put_decimal(&mut tmp, id);
            if !sink.extend(&tmp) {
                return false;
            }
            a = f.idpos + f.idlen;
        }
        if (fields & F_TIME) != 0 {
            let t = expected_time(&seen, f.rev as u32) + f.tval;
            if !(T_MIN..T_MAX).contains(&t) {
                return false;
            }
            seen.insert(f.rev as u32, t);
            if !sink.extend(&inp[a..f.tpos]) {
                return false;
            }
            tmp.clear();
            put_time(&mut tmp, t);
            if !sink.extend(&tmp) {
                return false;
            }
            a = f.tpos + f.tlen;
        }
        if !sink.extend(&inp[a..b]) {
            return false;
        }
    }
    if !sink.extend(&inp[to..]) {
        return false;
    }
    sink.finish()
}

pub fn decode(inp: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    decode_into(inp, VecSink(out))
}

pub fn decodes_to(inp: &[u8], expected: &[u8]) -> bool {
    decode_into(inp, VerifySink { expected, pos: 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn select_order_tfidf_oracle(
        n: usize,
        pf: &[u32],
        pw: &[u32],
        poff: &[usize],
        norm: &[u64],
        inv_off: &[usize],
        inv_end_init: &[usize],
        inv_len: usize,
    ) -> Vec<u32> {
        #[derive(Clone, Copy, Default)]
        struct Post {
            page: u32,
            weight: u32,
        }
        let mut inv_data = vec![Post::default(); inv_len];
        let mut inv_end = inv_off[..inv_end_init.len()].to_vec();
        for p in 0..n {
            for i in poff[p]..poff[p + 1] {
                let f = pf[i] as usize;
                inv_data[inv_end[f]] = Post {
                    page: p as u32,
                    weight: pw[i],
                };
                inv_end[f] += 1;
            }
        }
        assert_eq!(inv_end, inv_end_init);

        let mut done = vec![0u8; n];
        let mut score = vec![0u64; n];
        let mut touched: Vec<u32> = Vec::new();
        let mut order = Vec::with_capacity(n);
        if n == 0 {
            return order;
        }
        let mut cur = 0usize;
        let mut next = 1usize;
        done[0] = 1;
        order.push(0);

        for k in 1..n {
            touched.clear();
            for i in poff[cur]..poff[cur + 1] {
                let f = pf[i] as usize;
                let wc = pw[i] as u64;
                let mut live = inv_off[f];
                let end_f = inv_end[f];
                for idx in inv_off[f]..end_f {
                    let q = inv_data[idx];
                    if done[q.page as usize] != 0 {
                        continue;
                    }
                    inv_data[live] = q;
                    live += 1;
                    let sc = &mut score[q.page as usize];
                    if *sc == 0 {
                        touched.push(q.page);
                    }
                    *sc += wc * q.weight as u64;
                }
                inv_end[f] = live;
            }
            let mut b = 0usize;
            while b < RO_WIN && b + 2 <= k {
                let pv = order[k - 2 - b] as usize;
                for i in poff[pv]..poff[pv + 1] {
                    let f = pf[i] as usize;
                    let wc = pw[i] as u64;
                    for idx in inv_off[f]..inv_end[f] {
                        let q = inv_data[idx];
                        let qp = q.page as usize;
                        if done[qp] == 0 && score[qp] != 0 {
                            score[qp] += wc * q.weight as u64;
                        }
                    }
                }
                b += 1;
            }
            let mut best = n;
            for &j in &touched {
                let ju = j as usize;
                if best == n {
                    best = ju;
                } else {
                    let lhs = (score[ju] as u128) * (norm[best] as u128);
                    let rhs = (score[best] as u128) * (norm[ju] as u128);
                    if lhs > rhs || (lhs == rhs && ju < best) {
                        best = ju;
                    }
                }
            }
            for &j in &touched {
                score[j as usize] = 0;
            }
            if best == n {
                while done[next] != 0 {
                    next += 1;
                }
                best = next;
            }
            done[best] = 1;
            order.push(best as u32);
            cur = best;
        }
        order
    }

    fn check_select_matches_oracle(page_feats: &[Vec<u32>], fw: &[u32], label: &str) {
        let n = page_feats.len();
        let mut pf = Vec::new();
        let mut pw = Vec::new();
        let mut poff = vec![0usize; n + 1];
        let mut norm = vec![1u64; n];
        let mut inv_cnt = vec![0u32; fw.len()];
        for (p, feats) in page_feats.iter().enumerate() {
            let mut s = 0u64;
            for &f in feats {
                let wt = fw[f as usize];
                pf.push(f);
                pw.push(wt);
                inv_cnt[f as usize] += 1;
                s += (wt as u64) * (wt as u64);
            }
            poff[p + 1] = pf.len();
            norm[p] = isqrt64_ceil(s);
        }
        let mut inv_off = vec![0usize; fw.len() + 1];
        for f in 0..fw.len() {
            inv_off[f + 1] = inv_off[f] + inv_cnt[f] as usize;
        }
        let mut inv_data = vec![0u32; inv_off[fw.len()]];
        let mut inv_end = inv_off[..fw.len()].to_vec();
        for p in 0..n {
            for i in poff[p]..poff[p + 1] {
                let f = pf[i] as usize;
                inv_data[inv_end[f]] = p as u32;
                inv_end[f] += 1;
            }
        }
        let csr = TfidfCsr {
            pf: &pf,
            pw: &pw,
            poff: &poff,
            norm: &norm,
            inv_off: &inv_off,
        };
        let expected = select_order_tfidf_oracle(
            n,
            &pf,
            &pw,
            &poff,
            &norm,
            &inv_off,
            &inv_end,
            inv_data.len(),
        );
        let mut got = Vec::new();
        select_order_tfidf(&csr, &mut inv_end, &mut inv_data, &mut got);
        assert_eq!(got, expected, "permutation mismatch on case `{label}`");
    }

    #[test]
    fn tfidf_rolling_history_matches_oracle() {
        check_select_matches_oracle(&vec![vec![0, 1, 2]; 25], &[120, 80, 40], "identical");
        let disjoint: Vec<Vec<u32>> = (0..20).map(|i| vec![i as u32]).collect();
        check_select_matches_oracle(&disjoint, &vec![50; 20], "disjoint");

        let fw_zero = vec![0, 0, 200, 100, 50, 10];
        let zero_cases = vec![
            vec![2, 0],
            vec![2, 3],
            vec![0, 1, 2],
            vec![3, 0, 1],
            vec![5, 0],
            vec![0, 4, 2],
            vec![4, 0, 1],
            vec![1],
            vec![],
            vec![0, 1, 5],
            vec![2, 4, 5],
            vec![0],
        ];
        check_select_matches_oracle(&zero_cases, &fw_zero, "zero_idf_gating");

        for n in [1usize, 2, 7, 8, 9, 10, 11, 16, 18] {
            let mut pages = vec![Vec::new(); n];
            let mut fw = vec![100u32; n + 4];
            for p in 0..n {
                if p + 1 < n {
                    pages[p].push(p as u32 + 1);
                }
                if p > 0 {
                    pages[p].push(p as u32);
                }
            }
            if n >= 2 {
                pages[0].push(0);
                pages[n - 1].push(0);
                let common = (n + 1) as u32;
                fw[common as usize] = 15;
                for p in pages.iter_mut() {
                    p.push(common);
                }
            }
            check_select_matches_oracle(&pages, &fw, &format!("boundary_n_{n}"));
        }

        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for trial in 0..20 {
            let n = 12 + (next_u64() as usize % 80);
            let nf = 8 + (next_u64() as usize % 36);
            let mut fw = vec![0u32; nf];
            for (fi, w) in fw.iter_mut().enumerate() {
                *w = match fi % 7 {
                    0 => 0,
                    1 => 1,
                    2 => 495,
                    _ => (next_u64() as u32) % 360,
                };
            }
            let mut pages = vec![Vec::new(); n];
            for p in &mut pages {
                for f in 0..nf {
                    let prob = if f < 3 { 75 } else { 20 };
                    if (next_u64() % 100) < prob {
                        p.push(f as u32);
                    }
                }
            }
            check_select_matches_oracle(&pages, &fw, &format!("random_trial_{trial}"));
        }
    }
}
