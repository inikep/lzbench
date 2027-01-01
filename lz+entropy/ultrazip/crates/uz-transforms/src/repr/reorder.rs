//! Preprocessing stage for MediaWiki XML dumps: put similar articles next to each other (`reorder.h`).

use std::collections::BTreeMap;

use uz_kernels::coder::{Decoder, Encoder};

use super::bounded::decode_to;
use super::{find_byte, FastBuildHasher, FastMap};

pub const MARK: &[u8] = b"  <page>\n";
pub const ENDMARK: &[u8] = b"  </page>\n";
pub const MARKLEN: usize = 9;
pub const ENDLEN: usize = 10;
pub const HDR: usize = 13;
const MINPAGES: usize = 64;
const MAXFEAT: usize = 8192;
const RO_DFDIV: usize = 4;
const RO_MAXDF: usize = 3000;
const RO_WIN: usize = 7;
const MINDF: u32 = 2;
const MINWORD: usize = 5;
const F_ID: u32 = 1;
const F_TIME: u32 = 2;
const F_PERM_COMPACT: u32 = 4;
const FIELDWIN: usize = 2048;
const T_MIN: i64 = 631_152_000;
const T_MAX: i64 = 4_102_444_800;
const TS_OPEN: &[u8] = b"<timestamp>";
const TS_CLOSE: &[u8] = b"</timestamp>";

pub trait Sink {
    /// Most bytes this sink still accepts. Decoders size their own tables from it.
    fn limit(&self) -> usize {
        usize::MAX
    }
    fn reserve_hint(&mut self, cap: usize);
    fn push_byte(&mut self, b: u8);
    fn push_slice(&mut self, s: &[u8]);
}

impl Sink for Vec<u8> {
    #[inline]
    fn reserve_hint(&mut self, cap: usize) {
        self.reserve(cap);
    }
    #[inline]
    fn push_byte(&mut self, b: u8) {
        self.push(b);
    }
    #[inline]
    fn push_slice(&mut self, s: &[u8]) {
        self.extend_from_slice(s);
    }
}

pub struct MatchSink<'a> {
    want: &'a [u8],
    pos: usize,
    ok: bool,
}

impl<'a> MatchSink<'a> {
    pub fn new(want: &'a [u8]) -> Self {
        Self { want, pos: 0, ok: true }
    }
    pub fn matched(&self) -> bool {
        self.ok && self.pos == self.want.len()
    }
}

impl<'a> Sink for MatchSink<'a> {
    #[inline]
    fn reserve_hint(&mut self, _cap: usize) {}
    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.ok && self.pos < self.want.len() && self.want[self.pos] == b {
            self.pos += 1;
        } else {
            self.ok = false;
        }
    }
    #[inline]
    fn push_slice(&mut self, s: &[u8]) {
        if self.ok && s.len() <= self.want.len() - self.pos && &self.want[self.pos..self.pos + s.len()] == s {
            self.pos += s.len();
        } else {
            self.ok = false;
        }
    }
}

#[inline]
pub fn get32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline]
pub fn put32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn at(d: &[u8], i: usize, s: &[u8]) -> bool {
    i + s.len() <= d.len() && &d[i..i + s.len()] == s
}

/// Two-anchor AVX2 substring scan inspired by Wojciech Muła (2016).
/// AVX2 scan for `needle` using two anchor bytes at `a_off` / `b_off`. Returns
/// `Break(pos)` on a match, or `Continue(i)` with the first candidate offset not yet
/// scanned. Out-of-range offsets scan nothing (`Continue(0)`).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
fn find_anchor_pair_avx2(
    haystack: &[u8],
    needle: &[u8],
    a_off: usize,
    b_off: usize,
) -> std::ops::ControlFlow<usize, usize> {
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8,
        _mm256_set1_epi8,
    };
    use std::ops::ControlFlow;

    let nlen = needle.len();
    if a_off >= nlen || b_off >= nlen || nlen > haystack.len() {
        return ControlFlow::Continue(0);
    }
    let limit = haystack.len() - nlen + 1;
    let ptr = haystack.as_ptr();
    let va = _mm256_set1_epi8(needle[a_off] as i8);
    let vb = _mm256_set1_epi8(needle[b_off] as i8);
    let mut i = 0usize;
    while i + 32 <= limit {
        // SAFETY: for i + 32 <= limit the max offset read is i + 31 + max(a_off, b_off)
        // <= (haystack.len() - nlen + 1 - 32) + 31 + (nlen - 1) = haystack.len() - 1,
        // using a_off, b_off < nlen checked above; loadu has no alignment requirement.
        let (ca, cb) = unsafe {
            (
                _mm256_loadu_si256(ptr.add(i + a_off).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(i + b_off).cast::<__m256i>()),
            )
        };
        let eq = _mm256_and_si256(_mm256_cmpeq_epi8(ca, va), _mm256_cmpeq_epi8(cb, vb));
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let pos = i + mask.trailing_zeros() as usize;
            if &haystack[pos..pos + nlen] == needle {
                return ControlFlow::Break(pos);
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    ControlFlow::Continue(i)
}

#[inline(never)]
pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen > haystack.len() {
        return None;
    }
    if nlen == 1 {
        return find_byte(haystack, needle[0]);
    }

    // Choose two anchor bytes avoiding common leading spaces / trailing newlines.
    let a_off = if needle[0] == b' ' {
        needle.iter().position(|&b| b != b' ').unwrap_or(0)
    } else {
        0
    };
    let mut b_off = if nlen >= 3 && needle[nlen - 1] == b'\n' && needle[nlen - 2] != b' ' {
        nlen - 2
    } else {
        nlen - 1
    };
    if b_off == a_off {
        b_off = nlen - 1;
    }
    let a_byte = needle[a_off];
    let b_byte = needle[b_off];
    let limit = haystack.len() - nlen + 1;
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if limit >= 32 {
        // SAFETY: this code is only compiled when AVX2 is statically enabled for the
        // whole crate (cfg target_feature = "avx2"), so the executing CPU supports it.
        match unsafe { find_anchor_pair_avx2(haystack, needle, a_off, b_off) } {
            std::ops::ControlFlow::Break(pos) => return Some(pos),
            std::ops::ControlFlow::Continue(next) => i = next,
        }
    }

    while i < limit {
        if let Some(rel) = find_byte(&haystack[i + a_off..limit + a_off], a_byte) {
            let pos = i + rel;
            if haystack[pos + b_off] == b_byte && &haystack[pos..pos + nlen] == needle {
                return Some(pos);
            }
            i = pos + 1;
        } else {
            break;
        }
    }
    None
}

pub fn split(d: &[u8], from: usize, to: usize, start: &mut Vec<usize>) -> bool {
    start.clear();
    if from >= to || !at(&d[..to], from, MARK) {
        return false;
    }
    start.push(from);
    let mut i = from + MARKLEN;
    let slice = &d[..to];
    while i + MARKLEN <= to {
        if let Some(rel) = find_subslice(&slice[i..], MARK) {
            let pos = i + rel;
            start.push(pos);
            i = pos + MARKLEN;
        } else {
            break;
        }
    }
    true
}

#[inline]
pub fn index_bytes(n: u32) -> usize {
    if n <= 256 {
        1
    } else if n <= 65536 {
        2
    } else {
        3
    }
}

#[inline]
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

#[inline]
fn hash_norm_wiki(mut p: &[u8], salt: u64) -> u64 {
    while !p.is_empty() && (p[0] == b' ' || p[0] == b'_') {
        p = &p[1..];
    }
    while !p.is_empty() && (p[p.len() - 1] == b' ' || p[p.len() - 1] == b'_') {
        p = &p[..p.len() - 1];
    }
    if p.is_empty() {
        return 0;
    }
    let mut h = salt;
    for &b in p {
        let c = if b.is_ascii_uppercase() {
            b + 32
        } else if b == b'_' {
            b' '
        } else {
            b
        };
        h = h.wrapping_add(c as u64).wrapping_mul(0x2F0B_4C87_D5A9_E3B1);
    }
    if h != 0 { h } else { 1 }
}

#[inline]
fn isqrt64_ceil(s: u64) -> u64 {
    if s <= 1 {
        return 1;
    }
    let shift = (64 - (s - 1).leading_zeros()) / 2 + 1;
    let mut x = if shift >= 64 { u64::MAX } else { 1u64 << shift };
    loop {
        let y = (x + s / x) >> 1;
        if y >= x {
            break;
        }
        x = y;
    }
    while x.saturating_mul(x) < s {
        x += 1;
    }
    x
}

/// Keeps the [`MAXFEAT`] heaviest features of a page, those with the lowest ids among equals.
/// They are (weight, id) pairs by ascending id, and stay in that order.
fn keep_heaviest(cand: &mut Vec<(u32, u32)>) {
    if cand.len() <= MAXFEAT {
        return;
    }
    // Only the weights are sorted: a sort of pairs would add 3 KB of code to the SFX stub.
    let mut weights: Vec<u32> = cand.iter().map(|&(w, _)| w).collect();
    weights.sort_unstable();
    let kept = &weights[cand.len() - MAXFEAT..];
    // Of the features as light as the lightest to keep, only the first ones fit.
    let least = kept[0];
    let mut room = kept.partition_point(|&w| w == least);
    cand.retain(|&(w, _)| {
        let fits = w == least && room > 0;
        room -= usize::from(fits);
        w > least || fits
    });
}

#[derive(Clone, Copy)]
struct Slot64 {
    key: u64,
    val: u32,
}

struct FlatMap64 {
    slots: Vec<Slot64>,
    mask: usize,
    used: usize,
}

impl FlatMap64 {
    const EMPTY: u64 = u64::MAX;

    fn new(cap: usize) -> Self {
        let mut c = 1usize << 14;
        while c < cap {
            c <<= 1;
        }
        Self {
            slots: vec![Slot64 { key: Self::EMPTY, val: 0 }; c],
            mask: c - 1,
            used: 0,
        }
    }

    #[inline]
    fn slot_of(k: u64) -> usize {
        (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 20) as usize
    }

    #[inline]
    fn find(&self, k: u64) -> Option<u32> {
        let mask = self.mask;
        let slots = self.slots.as_slice();
        let mut i = Self::slot_of(k) & mask;
        loop {
            // SAFETY: i = ... & mask and slots.len() == mask + 1.
            let s = unsafe { *slots.get_unchecked(i) };
            if s.key == k {
                return Some(s.val);
            }
            if s.key == Self::EMPTY {
                return None;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn entry_mut(&mut self, k: u64) -> &mut u32 {
        if self.used * 2 > self.mask {
            self.grow();
        }
        let mask = self.mask;
        let mut i = Self::slot_of(k) & mask;
        loop {
            // SAFETY: i = ... & mask and self.slots.len() == mask + 1.
            let sk = unsafe { self.slots.get_unchecked(i).key };
            if sk == k {
                // SAFETY: same index as above, i <= mask < slots.len().
                return unsafe { &mut self.slots.get_unchecked_mut(i).val };
            }
            if sk == Self::EMPTY {
                // SAFETY: same index as above, i <= mask < slots.len().
                let s = unsafe { self.slots.get_unchecked_mut(i) };
                s.key = k;
                self.used += 1;
                return &mut s.val;
            }
            i = (i + 1) & mask;
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old = std::mem::take(&mut self.slots);
        self.mask = self.mask * 2 + 1;
        self.slots = vec![Slot64 { key: Self::EMPTY, val: 0 }; self.mask + 1];
        let mask = self.mask;
        for s in old {
            if s.key != Self::EMPTY {
                let mut i = Self::slot_of(s.key) & mask;
                while self.slots[i].key != Self::EMPTY {
                    i = (i + 1) & mask;
                }
                self.slots[i] = s;
            }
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
) -> Vec<u32> {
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
    let mut touched: Vec<u32> = Vec::with_capacity(n.min(4096));
    let mut order = Vec::with_capacity(n);
    if n == 0 {
        return order;
    }
    let mut cur = 0usize;
    let mut next = 1usize;
    state[0] = DONE;
    order.push(0u32);
    for k in 1..n {
        touched.clear();
        for i in poff[cur]..poff[cur + 1] {
            let f = pf[i] as usize;
            let wc = pw[i] as u64;
            let prod = wc * wc;
            let mut live = inv_off[f];
            let end_f = inv_end[f];
            // SAFETY: all qp < n == state.len() == win.len(),
            // and inv_off[f] <= live <= idx < end_f <= inv_data.len().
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
        for &j_u32 in &touched {
            let j = j_u32 as usize;
            let st = state[j];
            state[j] = UNTOUCHED;
            let sc = if st == TOUCHED_POS { win[j] } else { 0 };
            if best == n {
                best = j;
                best_score = sc;
                best_norm = norm[j];
            } else {
                let nj = norm[j];
                let lhs = (sc as u128) * (best_norm as u128);
                let rhs = (best_score as u128) * (nj as u128);
                if lhs > rhs || (lhs == rhs && j < best) {
                    best = j;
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
                // SAFETY: s0 <= s1 <= inv_data.len() and every qp < n == win.len().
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
    order
}

/// What the link-graph selection reads of the pages: their features and weights, none of them 0,
/// where those of each page start, the norms, and the linked pages.
struct LinkCsr<'a> {
    pf: &'a [u32],
    pw: &'a [u32],
    poff: &'a [usize],
    norm: &'a [u64],
    adj: &'a [Vec<u32>],
}

/// Orders the pages one after another, from the first. After each page `cur` comes the closest of
/// those left that share a feature with it or are linked to it, or the first one left if none is.
///
/// A page scores the products of the weights it shares with `cur` and with the [`RO_WIN`] pages
/// before `cur`, plus 40 times the norm of `cur` if the two are linked. The closest page has the
/// highest score for its norm, and among equals the lowest number.
///
/// `inv_data[inv_range[f][0]..inv_range[f][1]]` holds `(page << 12) | weight` for the pages with
/// feature `f`. The squared weights of a page may not add up to more than 400 million: the products
/// for the 8 pages of the window and the bonus of a link then stay below `u32::MAX`.
///
/// The lists of a page are read once, when it is `cur`. What they add to the scores is kept for as
/// long as the page is in the window, then taken out again.
fn select_order_linkgraph(
    csr: &LinkCsr<'_>,
    inv_range: &mut [[u32; 2]],
    inv_data: &mut [u32],
) -> Vec<u32> {
    const DONE: u32 = u32::MAX;
    let LinkCsr { pf, pw, poff, norm, adj } = *csr;
    let na = norm.len();
    let mut order = Vec::with_capacity(na);
    if na == 0 {
        return order;
    }
    // Products each page shares with `cur` while the lists are read, else 0. DONE once placed.
    let mut score = vec![0u32; na];
    // Products each page shares with all the pages of the window.
    let mut win = vec![0u32; na];
    // What each page of the window added to `win`, as (page, products).
    let mut added: [Vec<[u32; 2]>; RO_WIN + 1] = std::array::from_fn(|_| Vec::new());
    let mut cur = 0usize;
    let mut next = 1usize;
    score[0] = DONE;
    order.push(0u32);
    for k in 1..na {
        // The page placed RO_WIN + 1 steps before `cur` leaves the window.
        let step = &mut added[(k - 1) % (RO_WIN + 1)];
        for &[j, s] in step.iter() {
            win[j as usize] -= s;
        }
        step.clear();

        for i in poff[cur]..poff[cur + 1] {
            let wc = pw[i];
            let range = &mut inv_range[pf[i] as usize];
            let list = &mut inv_data[range[0] as usize..range[1] as usize];
            let (mut idx, mut live) = (0usize, list.len());
            while idx < live {
                // SAFETY: idx < live <= list.len(), and each page q >> 12 is below na, the length
                // of `score`.
                unsafe {
                    let q = *list.get_unchecked(idx);
                    let sc = score.get_unchecked_mut((q >> 12) as usize);
                    let s = *sc;
                    if s == DONE {
                        // The last page takes the place of a placed one. The order of a list does
                        // not matter, and the others need no write.
                        live -= 1;
                        *list.get_unchecked_mut(idx) = *list.get_unchecked(live);
                        continue;
                    }
                    idx += 1;
                    if s == 0 {
                        step.push([q >> 12, 0]);
                    }
                    *sc = s + wc * (q & 0xfff);
                }
            }
            range[1] = range[0] + live as u32;
        }

        // The highest score for its norm wins, then the lowest page.
        let (mut best, mut best_score, mut best_norm) = (na, 0u64, 1u64);
        let mut offer = |j: usize, sc: u32| {
            let (lhs, rhs) = (u64::from(sc) * best_norm, best_score * norm[j]);
            if lhs > rhs || (lhs == rhs && j < best) {
                (best, best_score, best_norm) = (j, u64::from(sc), norm[j]);
            }
        };
        for [j, s] in step.iter_mut() {
            let j = *j as usize;
            *s = std::mem::take(&mut score[j]);
            win[j] += *s;
            offer(j, win[j]);
        }
        // A linked page that shares features was offered above, but scores higher with the bonus.
        let bonus = (40 * norm[cur]) as u32;
        for &nb in &adj[cur] {
            let nb = nb as usize;
            if score[nb] != DONE {
                offer(nb, win[nb] + bonus);
            }
        }
        if best == na {
            while score[next] == DONE {
                next += 1;
            }
            best = next;
        }
        score[best] = DONE;
        order.push(best as u32);
        cur = best;
    }
    order
}

fn choose_order_tfidf(d: &[u8], start: &[usize], end: usize) -> Vec<u32> {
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

    let cache_feats = d.len() <= 150_000_000;
    let mut cached_h: Vec<u64> = Vec::new();
    let mut cached_off: Vec<usize> = if cache_feats { vec![0usize; n + 1] } else { Vec::new() };

    let mut df = FlatMap64::new(1 << 14);
    let mut w = Vec::new();
    for p in 0..n {
        page_words(p, &mut w);
        for i in 0..w.len() {
            if i == 0 || w[i] != w[i - 1] {
                let h = w[i];
                *df.entry_mut(h) += 1;
                if cache_feats {
                    cached_h.push(h);
                }
            }
        }
        if cache_feats {
            cached_off[p + 1] = cached_h.len();
        }
    }
    let maxdf = ((n / RO_DFDIV).clamp(100, RO_MAXDF)) as u32;
    let mut keys: Vec<(u64, u32)> = Vec::with_capacity(df.used);
    for s in &df.slots {
        if s.key != FlatMap64::EMPTY && s.val >= MINDF && s.val <= maxdf {
            keys.push((s.key, s.val));
        }
    }
    drop(df);
    keys.sort_unstable_by_key(|&(k, _)| k);
    let mut fw = vec![0u32; keys.len()];
    let mut fid = FlatMap64::new(keys.len() * 2 + 16);
    for (i, &(k, cnt)) in keys.iter().enumerate() {
        *fid.entry_mut(k) = i as u32;
        fw[i] = idf(n as u32, cnt);
    }
    drop(keys);

    let mut pf: Vec<u32> = Vec::new();
    let mut pw: Vec<u32> = Vec::new();
    let mut poff = vec![0usize; n + 1];
    let mut norm = vec![1u64; n];
    let mut inv_cnt = vec![0u32; fw.len()];
    let mut cand: Vec<(u32, u32)> = Vec::new();
    for p in 0..n {
        cand.clear();
        if cache_feats {
            for &h in &cached_h[cached_off[p]..cached_off[p + 1]] {
                if let Some(id) = fid.find(h) {
                    cand.push((fw[id as usize], id));
                }
            }
        } else {
            page_words(p, &mut w);
            let mut i = 0;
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
        }
        cand.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if cand.len() > MAXFEAT {
            cand.truncate(MAXFEAT);
        }
        let mut s = 0u64;
        for &(wt, f) in &cand {
            pf.push(f);
            pw.push(wt);
            inv_cnt[f as usize] += 1;
            s += (wt as u64) * (wt as u64);
        }
        poff[p + 1] = pf.len();
        norm[p] = isqrt64_ceil(s);
    }
    drop(fid);
    drop(cached_h);
    drop(cached_off);

    let mut inv_off = vec![0usize; fw.len() + 1];
    for f in 0..fw.len() {
        inv_off[f + 1] = inv_off[f] + inv_cnt[f] as usize;
    }
    let mut inv_data = vec![0u32; inv_off[fw.len()]];
    let mut inv_end = inv_off[..fw.len()].to_vec();
    for p in 0..n {
        for &f in &pf[poff[p]..poff[p + 1]] {
            let f = f as usize;
            let pos = inv_end[f];
            inv_end[f] = pos + 1;
            inv_data[pos] = p as u32;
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
    select_order_tfidf(&csr, &mut inv_end, &mut inv_data)
}

#[derive(Clone, Copy)]
struct LgRawFeat {
    h: u64,
    mult: u8,
}

/// Read-only inputs shared by every `extract_linkgraph_feats` call.
#[derive(Clone, Copy)]
struct LgCtx<'a> {
    d: &'a [u8],
    start: &'a [usize],
    end: usize,
    title_hash: &'a [u64],
    title_to_page: &'a FastMap<u64, u32>,
    orig_to_act: &'a [i32],
}

fn extract_linkgraph_feats(
    ctx: &LgCtx<'_>,
    orig_p: usize,
    out_f: &mut Vec<LgRawFeat>,
    mut out_direct: Option<&mut Vec<u32>>,
) {
    let LgCtx { d, start, end, title_hash, title_to_page, orig_to_act } = *ctx;
    const SALT_WORD: u64 = 0x1111_1111_1111_1111;
    const SALT_LINK: u64 = 0x5A3C_7E91_B2D4_F608;
    const SALT_CAT: u64 = 0x9E37_79B9_7F4A_7C15;
    const SALT_TMPL: u64 = 0xC2B2_AE3D_27D4_EB4F;

    let n = start.len();
    out_f.clear();
    if let Some(ref mut od) = out_direct {
        od.clear();
    }
    let a = start[orig_p];
    let b = if orig_p + 1 < n { start[orig_p + 1] } else { end };
    if title_hash[orig_p] != 0 {
        out_f.push(LgRawFeat {
            h: title_hash[orig_p],
            mult: 8,
        });
    }
    let mut i = a;
    while i < b {
        let c = d[i];
        if c == b'[' && i + 2 < b && d[i + 1] == b'[' {
            let ls = i + 2;
            let mut le = ls;
            while le < b
                && d[le] != b']'
                && d[le] != b'|'
                && d[le] != b'#'
                && d[le] != b'\n'
                && le - ls < 100
            {
                le += 1;
            }
            if le > ls && le < b && d[le] != b'\n' {
                let is_cat = le - ls > 9
                    && (d[ls] | 32) == b'c'
                    && (d[ls + 1] | 32) == b'a'
                    && (d[ls + 2] | 32) == b't'
                    && (d[ls + 3] | 32) == b'e'
                    && (d[ls + 4] | 32) == b'g'
                    && (d[ls + 5] | 32) == b'o'
                    && (d[ls + 6] | 32) == b'r'
                    && (d[ls + 7] | 32) == b'y'
                    && d[ls + 8] == b':';
                if is_cat {
                    let ch = hash_norm_wiki(&d[ls + 9..le], SALT_CAT);
                    if ch != 0 {
                        out_f.push(LgRawFeat { h: ch, mult: 6 });
                    }
                } else {
                    let lh = hash_norm_wiki(&d[ls..le], SALT_LINK);
                    if lh != 0 {
                        out_f.push(LgRawFeat { h: lh, mult: 4 });
                        if let Some(ref mut od) = out_direct
                            && let Some(&tp) = title_to_page.get(&lh) {
                                let ta = orig_to_act[tp as usize];
                                if ta >= 0 && ta != orig_to_act[orig_p] {
                                    od.push(ta as u32);
                                }
                            }
                    }
                }
            }
            i += 2;
            continue;
        }
        if c == b'{' && i + 2 < b && d[i + 1] == b'{' {
            let ts = i + 2;
            let mut te = ts;
            while te < b && d[te] != b'}' && d[te] != b'|' && d[te] != b'\n' && te - ts < 60 {
                te += 1;
            }
            if te > ts + 1 && te < b && d[te] != b'\n' {
                let mh = hash_norm_wiki(&d[ts..te], SALT_TMPL);
                if mh != 0 {
                    out_f.push(LgRawFeat { h: mh, mult: 3 });
                }
            }
            i += 2;
            continue;
        }
        if (c | 32).wrapping_sub(b'a') < 26 {
            let mut h = SALT_WORD;
            let mut j = i;
            while j < b && (d[j] | 32).wrapping_sub(b'a') < 26 {
                h = h
                    .wrapping_add((d[j] | 32) as u64)
                    .wrapping_mul(0x2F0B_4C87_D5A9_E3B1);
                j += 1;
            }
            if j - i >= MINWORD {
                out_f.push(LgRawFeat { h, mult: 2 });
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out_f.sort_unstable_by(|x, y| x.h.cmp(&y.h).then_with(|| y.mult.cmp(&x.mult)));
}

fn choose_order_linkgraph(d: &[u8], start: &[usize], end: usize, threads: usize) -> Vec<u32> {
    let n = start.len();
    const SALT_LINK: u64 = 0x5A3C_7E91_B2D4_F608;

    let mut title_hash = vec![0u64; n];
    let mut title_to_page: FastMap<u64, u32> =
        FastMap::with_capacity_and_hasher(n * 2, FastBuildHasher::default());
    let mut is_redir = vec![false; n];
    let mut redir_target_hash = vec![0u64; n];
    let mut redir_target_str: Vec<Vec<u8>> = vec![Vec::new(); n];

    for p in 0..n {
        let a = start[p];
        let b = if p + 1 < n { start[p + 1] } else { end };
        let hlim = if b - a > FIELDWIN { a + FIELDWIN } else { b };
        if let Some(rel) = find_subslice(&d[a..hlim], b"<title>") {
            let ts = a + rel + 7;
            if let Some(te_rel) = find_byte(&d[ts..hlim], b'<') {
                let te = ts + te_rel;
                if te > ts {
                    let th = hash_norm_wiki(&d[ts..te], SALT_LINK);
                    title_hash[p] = th;
                    if th != 0 {
                        title_to_page.entry(th).or_insert(p as u32);
                    }
                }
            }
        }
        if b - a < 2048 {
            let mut i = a;
            while i + 12 < b {
                let rel = match find_byte(&d[i..b - 12], b'#') {
                    Some(r) => r,
                    None => break,
                };
                i += rel;
                const RSTR: &[u8] = b"#redirect";
                let mut m = true;
                for k in 1..9 {
                    if (d[i + k] | 32) != RSTR[k] {
                        m = false;
                        break;
                    }
                }
                if m {
                    let mut j = i + 9;
                    while j + 2 < b && !(d[j] == b'[' && d[j + 1] == b'[') {
                        j += 1;
                    }
                    if j + 2 < b {
                        let ls = j + 2;
                        let mut le = ls;
                        while le < b
                            && d[le] != b']'
                            && d[le] != b'|'
                            && d[le] != b'#'
                            && d[le] != b'\n'
                            && le - ls < 120
                        {
                            le += 1;
                        }
                        if le > ls {
                            is_redir[p] = true;
                            redir_target_hash[p] = hash_norm_wiki(&d[ls..le], SALT_LINK);
                            let mut s1 = ls;
                            let mut s2 = le;
                            while s1 < s2 && (d[s1] == b' ' || d[s1] == b'_') {
                                s1 += 1;
                            }
                            while s2 > s1 && (d[s2 - 1] == b' ' || d[s2 - 1] == b'_') {
                                s2 -= 1;
                            }
                            let mut ns = Vec::with_capacity(s2 - s1);
                            for &bch in &d[s1..s2] {
                                let ch = if bch.is_ascii_uppercase() {
                                    bch + 32
                                } else if bch == b'_' {
                                    b' '
                                } else {
                                    bch
                                };
                                ns.push(ch);
                            }
                            redir_target_str[p] = ns;
                        }
                    }
                    break;
                }
                i += 1;
            }
        }
    }

    let mut attached_redirs: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut orphan_redirs: Vec<u32> = Vec::new();
    let mut active: Vec<u32> = Vec::with_capacity(n);
    for p in 0..n {
        if is_redir[p] {
            if let Some(&tp) = title_to_page.get(&redir_target_hash[p]) {
                if tp as usize != p && !is_redir[tp as usize] {
                    attached_redirs[tp as usize].push(p as u32);
                } else {
                    orphan_redirs.push(p as u32);
                }
            } else {
                orphan_redirs.push(p as u32);
            }
        } else {
            active.push(p as u32);
        }
    }

    let na = active.len();
    let mut orig_to_act = vec![-1i32; n];
    for (ai, &orig_p) in active.iter().enumerate() {
        orig_to_act[orig_p as usize] = ai as i32;
    }

    let lg = LgCtx {
        d,
        start,
        end,
        title_hash: &title_hash,
        title_to_page: &title_to_page,
        orig_to_act: &orig_to_act,
    };

    let cache_feats = d.len() <= 150_000_000;
    let n_threads = threads.clamp(1, 32).min(na / 64).max(1);

    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); na];

    #[derive(Clone, Copy, Default)]
    struct Post {
        page: u32,
        weight: u32,
    }

    let (fw, pf, pw, poff, norm, inv_cnt, has_zero_wt, max_wt, max_s, max_norm) = if n_threads <= 1 {
        let mut cached_h: Vec<u64> = Vec::new();
        let mut cached_m: Vec<u8> = Vec::new();
        let mut cached_off: Vec<usize> = if cache_feats { vec![0usize; na + 1] } else { Vec::new() };

        let mut df = FlatMap64::new(1 << 14);
        let mut rf = Vec::new();
        let mut dtmp = Vec::new();
        for ai in 0..na {
            extract_linkgraph_feats(&lg, active[ai] as usize, &mut rf, Some(&mut dtmp));
            for i in 0..rf.len() {
                if i == 0 || rf[i].h != rf[i - 1].h {
                    let h = rf[i].h;
                    *df.entry_mut(h) += 1;
                    if cache_feats {
                        cached_h.push(h);
                        cached_m.push(rf[i].mult);
                    }
                }
            }
            if cache_feats {
                cached_off[ai + 1] = cached_h.len();
            }
            if !dtmp.is_empty() {
                dtmp.sort_unstable();
                dtmp.dedup();
                for &ta in &dtmp {
                    adj[ai].push(ta);
                    adj[ta as usize].push(ai as u32);
                }
            }
        }
        for a in &mut adj {
            a.sort_unstable();
            a.dedup();
        }

        let maxdf = ((na / RO_DFDIV).clamp(100, RO_MAXDF)) as u32;
        let mut keys: Vec<(u64, u32)> = Vec::with_capacity(df.used);
        for s in &df.slots {
            if s.key != FlatMap64::EMPTY && s.val >= MINDF && s.val <= maxdf {
                keys.push((s.key, s.val));
            }
        }
        drop(df);
        keys.sort_unstable_by_key(|&(k, _)| k);
        let mut fw = vec![0u32; keys.len()];
        let mut fid = FlatMap64::new(keys.len() * 2 + 16);
        for (i, &(k, cnt)) in keys.iter().enumerate() {
            *fid.entry_mut(k) = i as u32;
            fw[i] = idf(na as u32, cnt);
        }
        drop(keys);

        let mut pf: Vec<u32> = Vec::with_capacity(cached_h.len().min(na * 128));
        let mut pw: Vec<u32> = Vec::with_capacity(cached_h.len().min(na * 128));
        let mut poff = vec![0usize; na + 1];
        let mut norm = vec![1u64; na];
        let mut inv_cnt = vec![0u32; fw.len()];
        let mut cand: Vec<(u32, u32)> = Vec::new();
        let mut has_zero_wt = false;
        let mut max_wt = 0u32;
        let mut max_s = 0u64;
        let mut max_norm = 1u64;

        for ai in 0..na {
            cand.clear();
            if cache_feats {
                for idx in cached_off[ai]..cached_off[ai + 1] {
                    if let Some(id) = fid.find(cached_h[idx]) {
                        cand.push(((fw[id as usize] * cached_m[idx] as u32) >> 1, id));
                    }
                }
            } else {
                extract_linkgraph_feats(&lg, active[ai] as usize, &mut rf, None);
                let mut i = 0;
                while i < rf.len() {
                    let mut j = i;
                    let mut best_m = rf[i].mult as u32;
                    while j < rf.len() && rf[j].h == rf[i].h {
                        if (rf[j].mult as u32) > best_m {
                            best_m = rf[j].mult as u32;
                        }
                        j += 1;
                    }
                    if let Some(id) = fid.find(rf[i].h) {
                        cand.push(((fw[id as usize] * best_m) >> 1, id));
                    }
                    i = j;
                }
            }
            keep_heaviest(&mut cand);
            let mut s = 0u64;
            for &(wt, f) in &cand {
                if wt == 0 {
                    has_zero_wt = true;
                }
                if wt > max_wt {
                    max_wt = wt;
                }
                pf.push(f);
                pw.push(wt);
                inv_cnt[f as usize] += 1;
                s += (wt as u64) * (wt as u64);
            }
            if s > max_s {
                max_s = s;
            }
            let nm = isqrt64_ceil(s);
            if nm > max_norm {
                max_norm = nm;
            }
            poff[ai + 1] = pf.len();
            norm[ai] = nm;
        }
        drop(fid);
        drop(cached_h);
        drop(cached_m);
        drop(cached_off);
        (fw, pf, pw, poff, norm, inv_cnt, has_zero_wt, max_wt, max_s, max_norm)
    } else {
        // Partition active pages into byte-balanced contiguous ranges for deterministic merge.
        let mut ranges = Vec::with_capacity(n_threads + 1);
        ranges.push(0usize);
        let mut total_bytes = 0usize;
        for &orig_p in &active {
            let p = orig_p as usize;
            let a = start[p];
            let b = if p + 1 < n { start[p + 1] } else { end };
            total_bytes += b - a;
        }
        let mut acc_bytes = 0usize;
        let mut next_t = 1usize;
        for (ai, &orig_p) in active.iter().enumerate() {
            let p = orig_p as usize;
            let a = start[p];
            let b = if p + 1 < n { start[p + 1] } else { end };
            acc_bytes += b - a;
            while next_t < n_threads && acc_bytes * n_threads >= total_bytes * next_t {
                ranges.push(ai + 1);
                next_t += 1;
            }
        }
        while ranges.len() <= n_threads {
            ranges.push(na);
        }

        struct Pass1Chunk {
            local_df: FlatMap64,
            cached_h: Vec<u64>,
            cached_m: Vec<u8>,
            cached_off: Vec<usize>,
            edges: Vec<(u32, u32)>,
        }

        let active_ref = &active;

        let mut p1_chunks: Vec<Pass1Chunk> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let lo = ranges[t];
                let hi = ranges[t + 1];
                handles.push(sc.spawn(move || {
                    let count = hi - lo;
                    let mut local_df = FlatMap64::new(1 << 13);
                    let mut cached_h = Vec::new();
                    let mut cached_m = Vec::new();
                    let mut cached_off = if cache_feats {
                        vec![0usize; count + 1]
                    } else {
                        Vec::new()
                    };
                    let mut edges = Vec::new();
                    let mut rf = Vec::new();
                    let mut dtmp = Vec::new();
                    for ai in lo..hi {
                        extract_linkgraph_feats(&lg, active_ref[ai] as usize, &mut rf, Some(&mut dtmp));
                        for i in 0..rf.len() {
                            if i == 0 || rf[i].h != rf[i - 1].h {
                                let h = rf[i].h;
                                *local_df.entry_mut(h) += 1;
                                if cache_feats {
                                    cached_h.push(h);
                                    cached_m.push(rf[i].mult);
                                }
                            }
                        }
                        if cache_feats {
                            cached_off[ai - lo + 1] = cached_h.len();
                        }
                        if !dtmp.is_empty() {
                            dtmp.sort_unstable();
                            dtmp.dedup();
                            for &ta in &dtmp {
                                edges.push((ai as u32, ta));
                            }
                        }
                    }
                    Pass1Chunk {
                        local_df,
                        cached_h,
                        cached_m,
                        cached_off,
                        edges,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });

        let mut df = FlatMap64::new(1 << 15);
        for ch in &mut p1_chunks {
            for s in &ch.local_df.slots {
                if s.key != FlatMap64::EMPTY {
                    *df.entry_mut(s.key) += s.val;
                }
            }
            ch.local_df.slots = Vec::new();
            for &(ai_u32, ta) in &ch.edges {
                adj[ai_u32 as usize].push(ta);
                adj[ta as usize].push(ai_u32);
            }
            ch.edges = Vec::new();
        }
        for a in &mut adj {
            a.sort_unstable();
            a.dedup();
        }

        let maxdf = ((na / RO_DFDIV).clamp(100, RO_MAXDF)) as u32;
        let mut keys: Vec<(u64, u32)> = Vec::with_capacity(df.used);
        for s in &df.slots {
            if s.key != FlatMap64::EMPTY && s.val >= MINDF && s.val <= maxdf {
                keys.push((s.key, s.val));
            }
        }
        drop(df);
        keys.sort_unstable_by_key(|&(k, _)| k);
        let mut fw = vec![0u32; keys.len()];
        let mut fid = FlatMap64::new(keys.len() * 2 + 16);
        for (i, &(k, cnt)) in keys.iter().enumerate() {
            *fid.entry_mut(k) = i as u32;
            fw[i] = idf(na as u32, cnt);
        }
        drop(keys);

        struct Pass2Chunk {
            pf: Vec<u32>,
            pw: Vec<u32>,
            lens: Vec<u32>,
            norms: Vec<u64>,
            has_zero_wt: bool,
            max_wt: u32,
            max_s: u64,
            max_norm: u64,
        }

        let fid_ref = &fid;
        let fw_ref = &fw;
        let p1_ref = &p1_chunks;

        let p2_chunks: Vec<Pass2Chunk> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let lo = ranges[t];
                let hi = ranges[t + 1];
                let ch1 = &p1_ref[t];
                handles.push(sc.spawn(move || {
                    let count = hi - lo;
                    let est = ch1.cached_h.len().min(count * 128);
                    let mut pf = Vec::with_capacity(est);
                    let mut pw = Vec::with_capacity(est);
                    let mut lens = Vec::with_capacity(count);
                    let mut norms = Vec::with_capacity(count);
                    let mut cand: Vec<(u32, u32)> = Vec::new();
                    let mut rf = Vec::new();
                    let mut has_zero_wt = false;
                    let mut max_wt = 0u32;
                    let mut max_s = 0u64;
                    let mut max_norm = 1u64;

                    for (local_i, &orig_p) in active_ref[lo..hi].iter().enumerate() {
                        cand.clear();
                        if cache_feats {
                            for idx in ch1.cached_off[local_i]..ch1.cached_off[local_i + 1] {
                                if let Some(id) = fid_ref.find(ch1.cached_h[idx]) {
                                    cand.push((
                                        (fw_ref[id as usize] * ch1.cached_m[idx] as u32) >> 1,
                                        id,
                                    ));
                                }
                            }
                        } else {
                            extract_linkgraph_feats(&lg, orig_p as usize, &mut rf, None);
                            let mut i = 0;
                            while i < rf.len() {
                                let mut j = i;
                                let mut best_m = rf[i].mult as u32;
                                while j < rf.len() && rf[j].h == rf[i].h {
                                    if (rf[j].mult as u32) > best_m {
                                        best_m = rf[j].mult as u32;
                                    }
                                    j += 1;
                                }
                                if let Some(id) = fid_ref.find(rf[i].h) {
                                    cand.push(((fw_ref[id as usize] * best_m) >> 1, id));
                                }
                                i = j;
                            }
                        }
                        keep_heaviest(&mut cand);
                        let mut s = 0u64;
                        for &(wt, f) in &cand {
                            if wt == 0 {
                                has_zero_wt = true;
                            }
                            if wt > max_wt {
                                max_wt = wt;
                            }
                            pf.push(f);
                            pw.push(wt);
                            s += (wt as u64) * (wt as u64);
                        }
                        if s > max_s {
                            max_s = s;
                        }
                        let nm = isqrt64_ceil(s);
                        if nm > max_norm {
                            max_norm = nm;
                        }
                        lens.push(cand.len() as u32);
                        norms.push(nm);
                    }
                    Pass2Chunk {
                        pf,
                        pw,
                        lens,
                        norms,
                        has_zero_wt,
                        max_wt,
                        max_s,
                        max_norm,
                    }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });
        drop(fid);
        drop(p1_chunks);

        let total_pf: usize = p2_chunks.iter().map(|c| c.pf.len()).sum();
        let mut pf = Vec::with_capacity(total_pf);
        let mut pw = Vec::with_capacity(total_pf);
        let mut poff = vec![0usize; na + 1];
        let mut norm = vec![1u64; na];
        let mut inv_cnt = vec![0u32; fw.len()];
        let mut has_zero_wt = false;
        let mut max_wt = 0u32;
        let mut max_s = 0u64;
        let mut max_norm = 1u64;

        let mut ai_cur = 0usize;
        for ch in p2_chunks {
            has_zero_wt |= ch.has_zero_wt;
            if ch.max_wt > max_wt {
                max_wt = ch.max_wt;
            }
            if ch.max_s > max_s {
                max_s = ch.max_s;
            }
            if ch.max_norm > max_norm {
                max_norm = ch.max_norm;
            }
            for &f in &ch.pf {
                inv_cnt[f as usize] += 1;
            }
            let mut off = pf.len();
            pf.extend_from_slice(&ch.pf);
            pw.extend_from_slice(&ch.pw);
            for (len, nm) in ch.lens.into_iter().zip(ch.norms) {
                off += len as usize;
                poff[ai_cur + 1] = off;
                norm[ai_cur] = nm;
                ai_cur += 1;
            }
        }
        (fw, pf, pw, poff, norm, inv_cnt, has_zero_wt, max_wt, max_s, max_norm)
    };

    // Build flat CSR inverted index (single contiguous allocation, or page-sharded for MT NN).
    let mut inv_off = vec![0usize; fw.len() + 1];
    for f in 0..fw.len() {
        inv_off[f + 1] = inv_off[f] + inv_cnt[f] as usize;
    }
    let total_posts = inv_off[fw.len()];
    let mut act_order: Vec<u32> = Vec::with_capacity(na);

    let fits_u32_scores = max_s <= 400_000_000 && max_norm <= 10_000_000;
    let packed_ok = na > 0
        && !has_zero_wt
        && na < (1 << 20)
        && max_wt < (1 << 12)
        && total_posts < u32::MAX as usize;

    if packed_ok && fits_u32_scores && n_threads > 1 && na >= 1024 {
        // Page-sharded parallel greedy NN: each shard owns disjoint pages [lo..hi) with
        // L1D-resident u32 score[] & win[] and an independent CSR slice -> 100% bit-exact.
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

        drop(inv_off);
        drop(inv_cnt);

        let nt = n_threads.min(8).min(na / 256).max(2);
        let chunk = na.div_ceil(nt);
        let nf = fw.len();

        #[repr(align(64))]
        struct StepCmd {
            step_gen: AtomicU32,
            cur: AtomicU32,
            pv_add: AtomicU32,
            pv_sub: AtomicU32,
            mark_done: AtomicU32,
        }

        #[repr(align(64))]
        struct ShardOut {
            done_gen: AtomicU32,
            best_page: AtomicU32,
            best_score: AtomicU32,
            best_norm: AtomicU64,
        }

        struct ShardState {
            lo: usize,
            hi: usize,
            inv_range: Vec<[u32; 2]>, // [start, end] adjacent -> 1 cache line per feature
            inv_data: Vec<u32>,
            score: Vec<u32>,
            win: Vec<u32>,
            touched: Vec<u32>,
        }

        const DONE32: u32 = u32::MAX;

        let build_shard = |t: usize| -> ShardState {
            let lo = (t * chunk).min(na);
            let hi = ((t + 1) * chunk).min(na);
            let len = hi - lo;
            let mut cnt = vec![0u32; nf];
            for ai in lo..hi {
                for &f in &pf[poff[ai]..poff[ai + 1]] {
                    cnt[f as usize] += 1;
                }
            }
            let mut inv_range = vec![[0u32; 2]; nf];
            let mut acc = 0u32;
            for f in 0..nf {
                inv_range[f] = [acc, acc];
                acc += cnt[f];
            }
            let mut s_data = vec![0u32; acc as usize];
            for ai in lo..hi {
                let p_hi = ((ai - lo) as u32) << 12;
                for i in poff[ai]..poff[ai + 1] {
                    let f = pf[i] as usize;
                    let pos = inv_range[f][1] as usize;
                    inv_range[f][1] = (pos + 1) as u32;
                    s_data[pos] = p_hi | pw[i];
                }
            }
            let mut score = vec![0u32; len];
            if lo == 0 && len > 0 {
                score[0] = DONE32;
            }
            ShardState {
                lo,
                hi,
                inv_range,
                inv_data: s_data,
                score,
                win: vec![0u32; len],
                touched: Vec::with_capacity(len.min(4096)),
            }
        };

        let run_shard_step = |sh: &mut ShardState,
                              cur: usize,
                              pv_add: u32,
                              pv_sub: u32,
                              mark_done: u32,
                              poff: &[usize],
                              pf: &[u32],
                              pw: &[u32],
                              adj: &[Vec<u32>],
                              norm: &[u64]|
         -> (u32, u32, u64) {
            let lo = sh.lo;
            let hi = sh.hi;
            if mark_done != u32::MAX {
                let md = mark_done as usize;
                if md >= lo && md < hi {
                    sh.score[md - lo] = DONE32;
                }
            }
            if pv_add != u32::MAX {
                let pv = pv_add as usize;
                // SAFETY: all CSR indices and local page offsets (q >> 12) < hi - lo are in bounds.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let [r0, r1] = *sh.inv_range.get_unchecked(f);
                        if r0 == r1 {
                            continue;
                        }
                        let wc = *pw.get_unchecked(i);
                        for &q in sh.inv_data.get_unchecked(r0 as usize..r1 as usize) {
                            let w = sh.win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_add(wc.wrapping_mul(q & 0xfff));
                        }
                    }
                }
            }
            if pv_sub != u32::MAX {
                let pv = pv_sub as usize;
                // SAFETY: same CSR & local page bounds invariants.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let [r0, r1] = *sh.inv_range.get_unchecked(f);
                        if r0 == r1 {
                            continue;
                        }
                        let wc = *pw.get_unchecked(i);
                        for &q in sh.inv_data.get_unchecked(r0 as usize..r1 as usize) {
                            let w = sh.win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_sub(wc.wrapping_mul(q & 0xfff));
                        }
                    }
                }
            }
            sh.touched.clear();
            // SAFETY: all CSR indices and local page offsets are in bounds.
            unsafe {
                for i in *poff.get_unchecked(cur)..*poff.get_unchecked(cur + 1) {
                    let f = *pf.get_unchecked(i) as usize;
                    let range = sh.inv_range.get_unchecked_mut(f);
                    let start_f = range[0] as usize;
                    let end_f = range[1] as usize;
                    if start_f == end_f {
                        continue;
                    }
                    let wc = *pw.get_unchecked(i);
                    let mut live = start_f;
                    for idx in start_f..end_f {
                        let q = *sh.inv_data.get_unchecked(idx);
                        let qp = (q >> 12) as usize;
                        let sc = sh.score.get_unchecked_mut(qp);
                        let cur_sc = *sc;
                        if cur_sc == DONE32 {
                            continue;
                        }
                        *sh.inv_data.get_unchecked_mut(live) = q;
                        live += 1;
                        if cur_sc == 0 {
                            sh.touched.push(qp as u32);
                        }
                        *sc = cur_sc + wc * (q & 0xfff);
                    }
                    range[1] = live as u32;
                }
            }
            let bval = (40u64 * norm[cur]) as u32;
            for &nb_u32 in &adj[cur] {
                let nb = nb_u32 as usize;
                if nb >= lo && nb < hi {
                    let lp = nb - lo;
                    let cur_sc = sh.score[lp];
                    if cur_sc == DONE32 {
                        continue;
                    }
                    if cur_sc == 0 {
                        sh.touched.push(lp as u32);
                    }
                    sh.score[lp] = cur_sc + bval;
                }
            }
            let mut best = na as u32;
            let mut best_score = 0u32;
            let mut best_norm = 1u64;
            // SAFETY: every lj_u32 in sh.touched is < hi - lo, so lo + lj < na.
            unsafe {
                for &lj_u32 in &sh.touched {
                    let lj = lj_u32 as usize;
                    let sc_slot = sh.score.get_unchecked_mut(lj);
                    let sc = *sc_slot + *sh.win.get_unchecked(lj);
                    *sc_slot = 0;
                    let gj = (lo + lj) as u32;
                    let nj = *norm.get_unchecked(gj as usize);
                    if best == na as u32 {
                        best = gj;
                        best_score = sc;
                        best_norm = nj;
                    } else {
                        let lhs = (sc as u64) * best_norm;
                        let rhs = (best_score as u64) * nj;
                        if lhs > rhs || (lhs == rhs && gj < best) {
                            best = gj;
                            best_score = sc;
                            best_norm = nj;
                        }
                    }
                }
            }
            (best, best_score, best_norm)
        };

        let mut shards: Vec<ShardState> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(nt);
            for t in 0..nt {
                let build_ref = &build_shard;
                handles.push(sc.spawn(move || build_ref(t)));
            }
            handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        });

        let mut shard0 = shards.remove(0);
        let cmd = StepCmd {
            step_gen: AtomicU32::new(0),
            cur: AtomicU32::new(0),
            pv_add: AtomicU32::new(u32::MAX),
            pv_sub: AtomicU32::new(u32::MAX),
            mark_done: AtomicU32::new(u32::MAX),
        };
        let outs: Vec<ShardOut> = (0..nt - 1)
            .map(|_| ShardOut {
                done_gen: AtomicU32::new(0),
                best_page: AtomicU32::new(na as u32),
                best_score: AtomicU32::new(0),
                best_norm: AtomicU64::new(1),
            })
            .collect();

        let poff_ref = &poff;
        let pf_ref = &pf;
        let pw_ref = &pw;
        let adj_ref = &adj;
        let norm_ref = &norm;
        let cmd_ref = &cmd;
        let outs_ref = &outs;
        let run_step_ref = &run_shard_step;

        std::thread::scope(|sc| {
            for (wi, mut sh) in shards.into_iter().enumerate() {
                let out_slot = &outs_ref[wi];
                sc.spawn(move || {
                    let mut expected = 1u32;
                    loop {
                        let mut spins = 0u32;
                        loop {
                            let g = cmd_ref.step_gen.load(Ordering::Acquire);
                            if g == expected {
                                break;
                            }
                            if g == u32::MAX {
                                return;
                            }
                            spins += 1;
                            if spins < 4096 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                        }
                        let cur = cmd_ref.cur.load(Ordering::Relaxed) as usize;
                        let pv_add = cmd_ref.pv_add.load(Ordering::Relaxed);
                        let pv_sub = cmd_ref.pv_sub.load(Ordering::Relaxed);
                        let mark_done = cmd_ref.mark_done.load(Ordering::Relaxed);
                        let (bp, bs, bn) = run_step_ref(
                            &mut sh, cur, pv_add, pv_sub, mark_done, poff_ref, pf_ref, pw_ref,
                            adj_ref, norm_ref,
                        );
                        out_slot.best_page.store(bp, Ordering::Relaxed);
                        out_slot.best_score.store(bs, Ordering::Relaxed);
                        out_slot.best_norm.store(bn, Ordering::Relaxed);
                        out_slot.done_gen.store(expected, Ordering::Release);
                        expected += 1;
                    }
                });
            }

            let mut done_global = vec![false; na];
            done_global[0] = true;
            act_order.push(0);
            let mut cur = 0usize;
            let mut next = 1usize;
            let mut mark_done = u32::MAX;

            for k in 1..na {
                let step = k as u32;
                let pv_add = if k >= 2 { act_order[k - 2] } else { u32::MAX };
                let pv_sub = if k >= 2 + RO_WIN {
                    act_order[k - 2 - RO_WIN]
                } else {
                    u32::MAX
                };
                cmd_ref.cur.store(cur as u32, Ordering::Relaxed);
                cmd_ref.pv_add.store(pv_add, Ordering::Relaxed);
                cmd_ref.pv_sub.store(pv_sub, Ordering::Relaxed);
                cmd_ref.mark_done.store(mark_done, Ordering::Relaxed);
                cmd_ref.step_gen.store(step, Ordering::Release);

                let (mut best, mut best_score, mut best_norm) = run_step_ref(
                    &mut shard0, cur, pv_add, pv_sub, mark_done, poff_ref, pf_ref, pw_ref, adj_ref,
                    norm_ref,
                );

                for out_slot in outs_ref {
                    let mut spins = 0u32;
                    while out_slot.done_gen.load(Ordering::Acquire) != step {
                        spins += 1;
                        if spins < 4096 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                    let bp = out_slot.best_page.load(Ordering::Relaxed);
                    if bp != na as u32 {
                        let bs = out_slot.best_score.load(Ordering::Relaxed);
                        let bn = out_slot.best_norm.load(Ordering::Relaxed);
                        if best == na as u32 {
                            best = bp;
                            best_score = bs;
                            best_norm = bn;
                        } else {
                            let lhs = (bs as u64) * best_norm;
                            let rhs = (best_score as u64) * bn;
                            if lhs > rhs || (lhs == rhs && bp < best) {
                                best = bp;
                                best_score = bs;
                                best_norm = bn;
                            }
                        }
                    }
                }

                let best_usize = if best == na as u32 {
                    while done_global[next] {
                        next += 1;
                    }
                    next
                } else {
                    best as usize
                };
                done_global[best_usize] = true;
                act_order.push(best_usize as u32);
                mark_done = best_usize as u32;
                cur = best_usize;
            }
            cmd_ref.step_gen.store(u32::MAX, Ordering::Release);
        });
    } else if packed_ok && fits_u32_scores {
        // One thread: packed 32-bit lists, u32 sums, and one pass over the lists for each page.
        drop(inv_cnt);
        let mut inv_range: Vec<[u32; 2]> =
            inv_off[..fw.len()].iter().map(|&o| [o as u32; 2]).collect();
        drop(inv_off);
        let mut inv_data = vec![0u32; total_posts];
        for ai in 0..na {
            let p_hi = (ai as u32) << 12;
            for i in poff[ai]..poff[ai + 1] {
                let end = &mut inv_range[pf[i] as usize][1];
                inv_data[*end as usize] = p_hi | pw[i];
                *end += 1;
            }
        }
        let csr = LinkCsr { pf: &pf, pw: &pw, poff: &poff, norm: &norm, adj: &adj };
        act_order = select_order_linkgraph(&csr, &mut inv_range, &mut inv_data);
    } else if packed_ok {
        let mut inv_end = inv_off[..fw.len()].to_vec();
        drop(inv_cnt);
        // Fast packed 32-bit CSR path: (page << 12) | weight halves memory bandwidth,
        // and DONE sentinel inside score[] removes the separate done[] lookup in inner loop.
        let mut inv_data = vec![0u32; total_posts];
        for ai in 0..na {
            let p_hi = (ai as u32) << 12;
            for i in poff[ai]..poff[ai + 1] {
                let f = pf[i] as usize;
                let pos = inv_end[f];
                inv_end[f] = pos + 1;
                inv_data[pos] = p_hi | pw[i];
            }
        }
        const DONE: u64 = u64::MAX;
        let mut score = vec![0u64; na];
        let mut touched: Vec<u32> = Vec::with_capacity(na.min(4096));
        let mut win = vec![0u64; na];
        let mut cur = 0usize;
        let mut next = 1usize;
        score[0] = DONE;
        act_order.push(0);

        for k in 1..na {
            if k >= 2 {
                let pv = act_order[k - 2] as usize;
                // SAFETY: pf[i] < fw.len(), inv_off[f] <= inv_end[f] <= total_posts, (q >> 12) < na.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let wc = *pw.get_unchecked(i) as u64;
                        let s0 = *inv_off.get_unchecked(f);
                        let s1 = *inv_end.get_unchecked(f);
                        for &q in inv_data.get_unchecked(s0..s1) {
                            let w = win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_add(wc * (q & 0xfff) as u64);
                        }
                    }
                }
            }
            if k >= 2 + RO_WIN {
                let pv = act_order[k - 2 - RO_WIN] as usize;
                // SAFETY: same CSR & page bounds invariants.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let wc = *pw.get_unchecked(i) as u64;
                        let s0 = *inv_off.get_unchecked(f);
                        let s1 = *inv_end.get_unchecked(f);
                        for &q in inv_data.get_unchecked(s0..s1) {
                            let w = win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_sub(wc * (q & 0xfff) as u64);
                        }
                    }
                }
            }
            touched.clear();
            for i in poff[cur]..poff[cur + 1] {
                let f = pf[i] as usize;
                let wc = pw[i] as u64;
                let start_f = inv_off[f];
                let end_f = inv_end[f];
                let mut live = start_f;
                // SAFETY: start_f <= live <= idx < end_f <= total_posts and qp < na.
                unsafe {
                    for idx in start_f..end_f {
                        let q = *inv_data.get_unchecked(idx);
                        let qp = (q >> 12) as usize;
                        let sc = score.get_unchecked_mut(qp);
                        let cur_sc = *sc;
                        if cur_sc == DONE {
                            continue;
                        }
                        *inv_data.get_unchecked_mut(live) = q;
                        live += 1;
                        if cur_sc == 0 {
                            touched.push(qp as u32);
                        }
                        *sc = cur_sc + wc * (q & 0xfff) as u64;
                    }
                }
                inv_end[f] = live;
            }
            let bval = 40u64 * norm[cur];
            for &nb_u32 in &adj[cur] {
                let nb = nb_u32 as usize;
                let cur_sc = score[nb];
                if cur_sc == DONE {
                    continue;
                }
                if cur_sc == 0 {
                    touched.push(nb_u32);
                }
                score[nb] = cur_sc + bval;
            }
            let mut best = na;
            let mut best_score = 0u64;
            let mut best_norm = 1u64;
            // SAFETY: every j_u32 in touched is < na and not DONE.
            unsafe {
                for &j_u32 in &touched {
                    let j = j_u32 as usize;
                    let sc_slot = score.get_unchecked_mut(j);
                    let sc = *sc_slot + *win.get_unchecked(j);
                    *sc_slot = 0;
                    let nj = *norm.get_unchecked(j);
                    if best == na {
                        best = j;
                        best_score = sc;
                        best_norm = nj;
                    } else {
                        let lhs = (sc as u128) * (best_norm as u128);
                        let rhs = (best_score as u128) * (nj as u128);
                        if lhs > rhs || (lhs == rhs && j < best) {
                            best = j;
                            best_score = sc;
                            best_norm = nj;
                        }
                    }
                }
            }
            if best == na {
                while score[next] == DONE {
                    next += 1;
                }
                best = next;
            }
            score[best] = DONE;
            act_order.push(best as u32);
            cur = best;
        }
    } else if na > 0 {
        let mut inv_end = inv_off[..fw.len()].to_vec();
        drop(inv_cnt);
        let mut inv_data = vec![Post::default(); total_posts];
        for ai in 0..na {
            for i in poff[ai]..poff[ai + 1] {
                let f = pf[i] as usize;
                let pos = inv_end[f];
                inv_end[f] = pos + 1;
                inv_data[pos] = Post {
                    page: ai as u32,
                    weight: pw[i],
                };
            }
        }
        let mut done = vec![false; na];
        let mut score = vec![0u64; na];
        let mut touched: Vec<u32> = Vec::with_capacity(na.min(4096));
        let mut win = vec![0u64; na];
        let mut voted = vec![false; na];
        let mut cur = 0usize;
        let mut next = 1usize;
        done[0] = true;
        act_order.push(0);
        for k in 1..na {
            if k >= 2 {
                let pv = act_order[k - 2] as usize;
                for i in poff[pv]..poff[pv + 1] {
                    let f = pf[i] as usize;
                    let wc = pw[i] as u64;
                    for q in &inv_data[inv_off[f]..inv_end[f]] {
                        win[q.page as usize] = win[q.page as usize].wrapping_add(wc * q.weight as u64);
                    }
                }
            }
            if k >= 2 + RO_WIN {
                let pv = act_order[k - 2 - RO_WIN] as usize;
                for i in poff[pv]..poff[pv + 1] {
                    let f = pf[i] as usize;
                    let wc = pw[i] as u64;
                    for q in &inv_data[inv_off[f]..inv_end[f]] {
                        win[q.page as usize] = win[q.page as usize].wrapping_sub(wc * q.weight as u64);
                    }
                }
            }
            touched.clear();
            for i in poff[cur]..poff[cur + 1] {
                let f = pf[i] as usize;
                let wc = pw[i] as u64;
                let start_f = inv_off[f];
                let end_f = inv_end[f];
                let mut live = start_f;
                for idx in start_f..end_f {
                    let q = inv_data[idx];
                    let qp = q.page as usize;
                    if done[qp] {
                        continue;
                    }
                    inv_data[live] = q;
                    live += 1;
                    if score[qp] == 0 {
                        touched.push(q.page);
                    }
                    score[qp] += wc * q.weight as u64;
                }
                inv_end[f] = live;
            }
            let bval = 40u64 * norm[cur];
            for &nb_u32 in &adj[cur] {
                let nb = nb_u32 as usize;
                if done[nb] {
                    continue;
                }
                if score[nb] == 0 {
                    touched.push(nb_u32);
                }
                score[nb] += bval;
            }
            for &j_u32 in &touched {
                let j = j_u32 as usize;
                if score[j] != 0 && !voted[j] {
                    voted[j] = true;
                    score[j] += win[j];
                }
            }
            for &j_u32 in &touched {
                voted[j_u32 as usize] = false;
            }
            let mut best = na;
            for &j_u32 in &touched {
                let j = j_u32 as usize;
                if best == na {
                    best = j;
                } else {
                    let lhs = (score[j] as u128) * (norm[best] as u128);
                    let rhs = (score[best] as u128) * (norm[j] as u128);
                    if lhs > rhs || (lhs == rhs && j < best) {
                        best = j;
                    }
                }
            }
            for &j_u32 in &touched {
                score[j_u32 as usize] = 0;
            }
            if best == na {
                while done[next] {
                    next += 1;
                }
                best = next;
            }
            done[best] = true;
            act_order.push(best as u32);
            cur = best;
        }
    }

    let mut order = Vec::with_capacity(n);
    for ai in act_order {
        let orig_p = active[ai as usize];
        order.push(orig_p);
        for &rp in &attached_redirs[orig_p as usize] {
            order.push(rp);
        }
    }
    if !orphan_redirs.is_empty() {
        orphan_redirs.sort_by(|&a, &b| redir_target_str[a as usize].cmp(&redir_target_str[b as usize]));
        for rp in orphan_redirs {
            order.push(rp);
        }
    }
    order
}

#[inline]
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
    let rel = find_subslice(&d[from..lim], open)?;
    let i = from + rel;
    let mut j = i + ol;
    let neg = sign && j < lim && d[j] == b'-';
    if neg {
        j += 1;
    }
    let dig = j;
    let mut x: i64 = 0;
    while j < lim && d[j].is_ascii_digit() && j - dig < 10 {
        x = x * 10 + (d[j] - b'0') as i64;
        j += 1;
    }
    let l = j - dig;
    if l == 0 || (l > 1 && d[dig] == b'0') || (neg && x == 0) || j + cl > lim || !at(&d[..lim], j, close) {
        return None;
    }
    let pos = i + ol;
    let len = j - pos;
    Some((pos, len, if neg { -x } else { x }))
}

#[inline]
pub fn put_decimal<O: Sink>(o: &mut O, v: i64) {
    let mut buf = [0u8; 21];
    let mut pos = 21usize;
    let neg = v < 0;
    let mut u = if neg { v.wrapping_neg() as u64 } else { v as u64 };
    loop {
        pos -= 1;
        buf[pos] = b'0' + (u % 10) as u8;
        u /= 10;
        if u == 0 {
            break;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    o.push_slice(&buf[pos..]);
}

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
    const PAT: &[u8] = b"0000-00-00T00:00:00Z";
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
    let secs = days * 86400 + (v[3] as i64) * 3600 + (v[4] as i64) * 60 + v[5] as i64;
    if (T_MIN..T_MAX).contains(&secs) {
        Some(secs)
    } else {
        None
    }
}

#[inline]
fn put_time<O: Sink>(o: &mut O, secs: i64) {
    let days = secs / 86400;
    let r = secs % 86400;
    let (y, m, d) = civil_from_days(days);
    let y = y as u32;
    let hh = (r / 3600) as u32;
    let mm = ((r / 60) % 60) as u32;
    let ss = (r % 60) as u32;
    let buf: [u8; 20] = [
        b'0' + (y / 1000) as u8,
        b'0' + ((y / 100) % 10) as u8,
        b'0' + ((y / 10) % 10) as u8,
        b'0' + (y % 10) as u8,
        b'-',
        b'0' + (m / 10) as u8,
        b'0' + (m % 10) as u8,
        b'-',
        b'0' + (d / 10) as u8,
        b'0' + (d % 10) as u8,
        b'T',
        b'0' + (hh / 10) as u8,
        b'0' + (hh % 10) as u8,
        b':',
        b'0' + (mm / 10) as u8,
        b'0' + (mm % 10) as u8,
        b':',
        b'0' + (ss / 10) as u8,
        b'0' + (ss % 10) as u8,
        b'Z',
    ];
    o.push_slice(&buf);
}

fn expected_time(seen: &BTreeMap<u32, i64>, rev: u32) -> i64 {
    if seen.is_empty() {
        return T_MIN;
    }
    let hi = seen.range(rev..).next();
    let lo = seen.range(..rev).next_back();
    match (lo, hi) {
        (_, Some((&hk, &hv))) if hk == rev => hv,
        (None, Some((_, &hv))) => hv,
        (Some((_, &lv)), None) => lv,
        (Some((&lk, &lv)), Some((&hk, &hv))) => {
            lv + (hv - lv) * (rev - lk) as i64 / (hk - lk) as i64
        }
        (None, None) => T_MIN,
    }
}

#[derive(Clone, Copy, Default)]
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
    if id > 0xffff_ffff {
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
    let rel = find_subslice(&d[rp + rl..lim], TS_OPEN)?;
    let i = rp + rl + rel;
    f.tpos = i + 11;
    f.tlen = 20;
    let tval = parse_time(d, f.tpos, lim)?;
    if f.tpos + 20 + 12 <= lim && at(&d[..lim], f.tpos + 20, TS_CLOSE) {
        f.tval = tval;
        return Some(f);
    }
    None
}

pub fn encode(input: &[u8], out: &mut Vec<u8>, link_graph: bool) -> bool {
    encode_mt(input, out, link_graph, 1)
}

pub fn encode_mt(input: &[u8], out: &mut Vec<u8>, link_graph: bool, threads: usize) -> bool {
    out.clear();
    if input.len() < 4096 || input.len() as u64 >= 0xffff_ffff {
        return false;
    }
    let first = match find_subslice(input, MARK) {
        Some(pos) => pos,
        None => return false,
    };
    let mut tail = 0usize;
    let mut i = input.len() - ENDLEN + 1;
    while i > first {
        i -= 1;
        if input[i] == b' ' && at(input, i, ENDMARK) {
            tail = i + ENDLEN;
            break;
        }
    }
    if tail <= first {
        return false;
    }
    let mut start = Vec::new();
    if !split(input, first, tail, &mut start) || start.len() < MINPAGES || start.len() >= (1 << 24) {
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
        if let Some(f) = find_fields(input, start[o], page_end(o), true, false) {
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
            if let Some(f) = find_fields(input, start[o], page_end(o), false, false) {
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

    let order = if link_graph {
        choose_order_linkgraph(input, &start, tail, threads)
    } else {
        choose_order_tfidf(input, &start, tail)
    };

    let mut perm_buf = Vec::new();
    let iw = index_bytes(n as u32);
    let compact = encode_perm_compact(&order, &mut perm_buf) && perm_buf.len() + 4 < n * iw;
    if compact {
        fields |= F_PERM_COMPACT;
    }

    out.reserve(input.len() + HDR + if compact { perm_buf.len() + 4 } else { n * 3 });
    put32(out, n as u32);
    put32(out, first as u32);
    put32(out, (input.len() - tail) as u32);
    out.push(fields as u8);
    if compact {
        put32(out, perm_buf.len() as u32);
        out.extend_from_slice(&perm_buf);
    } else {
        for &o in &order {
            for b in 0..iw {
                out.push((o >> (8 * b)) as u8);
            }
        }
    }
    drop(perm_buf);
    out.extend_from_slice(&input[..first]);
    for &o_u32 in &order {
        let o = o_u32 as usize;
        let mut a = start[o];
        let b = page_end(o);
        if (fields & F_ID) != 0 {
            out.extend_from_slice(&input[a..fl[o].idpos]);
            put_decimal(out, if o > 0 { fl[o].id - fl[o - 1].id } else { fl[o].id });
            a = fl[o].idpos + fl[o].idlen;
        }
        if (fields & F_TIME) != 0 {
            out.extend_from_slice(&input[a..fl[o].tpos]);
            put_decimal(out, tdiff[o]);
            a = fl[o].tpos + fl[o].tlen;
        }
        out.extend_from_slice(&input[a..b]);
    }
    out.extend_from_slice(&input[tail..]);
    true
}

/// 1-indexed Fenwick tree over `n` elements supporting O(log n) prefix count and k-th unused lookup.
struct FenwickPerm {
    bit: Vec<u32>,
    used: Vec<bool>,
    top_pow2: usize,
}

impl FenwickPerm {
    fn new(n: usize) -> Self {
        let mut bit = vec![0u32; n + 1];
        for i in 1..=n {
            bit[i] += 1;
            let j = i + (i & i.wrapping_neg());
            if j <= n {
                bit[j] += bit[i];
            }
        }
        let top_pow2 = if n == 0 {
            0
        } else {
            1usize << (usize::BITS - 1 - n.leading_zeros())
        };
        Self {
            bit,
            used: vec![false; n],
            top_pow2,
        }
    }

    #[inline(always)]
    fn mark_used(&mut self, idx: usize) {
        self.used[idx] = true;
        let mut i = idx + 1;
        while i < self.bit.len() {
            self.bit[i] -= 1;
            i += i & i.wrapping_neg();
        }
    }

    #[inline(always)]
    fn prefix_sum(&self, idx: usize) -> usize {
        let mut s = 0u32;
        let mut i = idx;
        while i > 0 {
            s += self.bit[i];
            i -= i & i.wrapping_neg();
        }
        s as usize
    }

    #[inline(always)]
    fn kth_unused(&self, k: usize) -> usize {
        let n = self.used.len();
        let mut pos = 0usize;
        let mut acc = 0usize;
        let mut step = self.top_pow2;
        while step != 0 {
            let nxt = pos + step;
            if nxt <= n {
                let cand = acc + self.bit[nxt] as usize;
                if cand <= k {
                    pos = nxt;
                    acc = cand;
                }
            }
            step >>= 1;
        }
        pos
    }
}

struct NextCtxModel {
    c1: [u32; 4],
    tot: [u32; 4],
    ctx: usize,
}

impl NextCtxModel {
    fn new() -> Self {
        Self {
            c1: [1; 4],
            tot: [2; 4],
            ctx: 0,
        }
    }

    #[inline(always)]
    fn prob(&self) -> u32 {
        let p = ((self.c1[self.ctx] as u64) << 16) / self.tot[self.ctx] as u64;
        (p as u32).clamp(1, 65535)
    }

    #[inline(always)]
    fn update(&mut self, bit: i32) {
        let c = self.ctx;
        if bit != 0 {
            self.c1[c] += 1;
        }
        self.tot[c] += 1;
        if self.tot[c] >= 4096 {
            let c1 = (self.c1[c] >> 1).max(1);
            let c0 = ((self.tot[c] - self.c1[c]) >> 1).max(1);
            self.c1[c] = c1;
            self.tot[c] = c1 + c0;
        }
        self.ctx = ((c << 1) | ((bit != 0) as usize)) & 3;
    }
}

#[inline]
fn encode_uniform(enc: &mut Encoder<'_>, v: usize, range: usize) {
    let mut lo = 0usize;
    let mut hi = range;
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        let p1 = ((((hi - mid) as u64) << 16) / ((hi - lo) as u64)).clamp(1, 65535) as u32;
        let bit = if v >= mid { 1 } else { 0 };
        enc.encode(bit, p1);
        if bit != 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}

#[inline]
fn decode_uniform(dec: &mut Decoder<'_>, range: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = range;
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        let p1 = ((((hi - mid) as u64) << 16) / ((hi - lo) as u64)).clamp(1, 65535) as u32;
        if dec.decode(p1) != 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn encode_perm_compact(order: &[u32], out: &mut Vec<u8>) -> bool {
    out.clear();
    let n = order.len();
    if n == 0 {
        return false;
    }
    let mut fw = FenwickPerm::new(n);
    let mut model = NextCtxModel::new();
    let mut enc = Encoder::new(out);
    let mut prev_o: Option<usize> = None;

    for (k, &o_u32) in order.iter().enumerate() {
        let o = o_u32 as usize;
        if o >= n || fw.used[o] {
            return false;
        }
        let rem = n - k;
        if let Some(p) = prev_o
            && p + 1 < n
            && !fw.used[p + 1]
        {
            let next_o = p + 1;
            let p1 = model.prob();
            let is_next = i32::from(o == next_o);
            enc.encode(is_next, p1);
            model.update(is_next);
            if is_next == 0 {
                let rank = fw.prefix_sum(o);
                let rank_other = rank - usize::from(o > next_o);
                encode_uniform(&mut enc, rank_other, rem - 1);
            }
        } else if rem > 1 {
            let rank = fw.prefix_sum(o);
            encode_uniform(&mut enc, rank, rem);
        }
        fw.mark_used(o);
        prev_o = Some(o);
    }
    enc.flush();
    true
}

fn decode_perm_compact(payload: &[u8], n: usize) -> Option<Vec<u32>> {
    if n == 0 || payload.is_empty() {
        return None;
    }
    let mut fw = FenwickPerm::new(n);
    let mut model = NextCtxModel::new();
    let mut dec = Decoder::new(payload);
    let mut order = Vec::with_capacity(n);
    let mut prev_o: Option<usize> = None;

    for k in 0..n {
        let rem = n - k;
        let o = if let Some(p) = prev_o
            && p + 1 < n
            && !fw.used[p + 1]
        {
            let next_o = p + 1;
            let p1 = model.prob();
            let is_next = dec.decode(p1);
            model.update(is_next);
            if is_next != 0 {
                next_o
            } else {
                let next_rank = fw.prefix_sum(next_o);
                let rank_other = decode_uniform(&mut dec, rem - 1);
                let rank = rank_other + usize::from(rank_other >= next_rank);
                fw.kth_unused(rank)
            }
        } else if rem > 1 {
            let rank = decode_uniform(&mut dec, rem);
            fw.kth_unused(rank)
        } else {
            fw.kth_unused(0)
        };
        if o >= n || fw.used[o] {
            return None;
        }
        fw.mark_used(o);
        order.push(o as u32);
        prev_o = Some(o);
    }
    Some(order)
}

#[inline]
pub fn header_len(input: &[u8]) -> Option<usize> {
    if input.len() < HDR {
        return None;
    }
    let n = get32(&input[0..4]) as u64;
    let head = get32(&input[4..8]) as u64;
    let tail = get32(&input[8..12]) as u64;
    let fields = input[12] as u32;
    if !(1..(1u64 << 24)).contains(&n) || fields > (F_ID | F_TIME | F_PERM_COMPACT) {
        return None;
    }
    let body = if (fields & F_PERM_COMPACT) != 0 {
        if input.len() < HDR + 4 {
            return None;
        }
        let perm_len = get32(&input[HDR..HDR + 4]) as u64;
        if perm_len == 0 {
            return None;
        }
        HDR as u64 + 4 + perm_len
    } else {
        let iw = index_bytes(n as u32) as u64;
        HDR as u64 + n * iw
    };
    if body + head + tail > input.len() as u64 {
        return None;
    }
    Some(body as usize)
}

/// Validates and decodes the reorder header's page permutation `order[0..n]` and total header byte length.
pub fn decode_order(input: &[u8]) -> Option<(Vec<u32>, usize)> {
    let body = header_len(input)?;
    let n = get32(&input[0..4]) as usize;
    // Each page starts with a mark, so a count the bytes cannot hold is refused before its tables.
    let pages = input.len() - body - get32(&input[4..8]) as usize - get32(&input[8..12]) as usize;
    if n > pages / MARKLEN {
        return None;
    }
    let fields = input[12] as u32;
    if (fields & F_PERM_COMPACT) != 0 {
        let perm_len = get32(&input[HDR..HDR + 4]) as usize;
        let order = decode_perm_compact(&input[HDR + 4..HDR + 4 + perm_len], n)?;
        return Some((order, body));
    }
    let iw = index_bytes(n as u32);
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for k in 0..n {
        let p = &input[HDR + k * iw..HDR + (k + 1) * iw];
        let mut o = 0u32;
        for (b, &byte) in p.iter().enumerate() {
            o |= (byte as u32) << (8 * b);
        }
        if o as usize >= n || seen[o as usize] {
            return None;
        }
        seen[o as usize] = true;
        order.push(o);
    }
    Some((order, body))
}

pub fn decode_into<O: Sink>(input: &[u8], out: &mut O) -> bool {
    let Some((order, body)) = decode_order(input) else {
        return false;
    };
    let n = order.len();
    let head = get32(&input[4..8]) as usize;
    let tail = get32(&input[8..12]) as usize;
    let fields = (input[12] as u32) & (F_ID | F_TIME);
    let from = body + head;
    let to = input.len() - tail;
    let mut start = Vec::new();
    if !split(input, from, to, &mut start) || start.len() != n {
        return false;
    }
    let mut pos = vec![0u32; n];
    for (k, &o) in order.iter().enumerate() {
        pos[o as usize] = k as u32;
    }

    out.reserve_hint(input.len() - body + n * 24);
    out.push_slice(&input[body..from]);
    let mut id: i64 = 0;
    let mut seen = BTreeMap::new();
    for (o, &pk) in pos.iter().enumerate() {
        let pk = pk as usize;
        let mut a = start[pk];
        let b = if pk + 1 < n { start[pk + 1] } else { to };
        let f = if fields != 0 {
            match find_fields(input, a, b, (fields & F_TIME) != 0, true) {
                Some(v) => v,
                None => return false,
            }
        } else {
            Fields::default()
        };
        if (fields & F_ID) != 0 {
            if o > 0 && f.id == 0 {
                return false;
            }
            id += f.id;
            if id > 0xffff_ffff {
                return false;
            }
            out.push_slice(&input[a..f.idpos]);
            put_decimal(out, id);
            a = f.idpos + f.idlen;
        }
        if (fields & F_TIME) != 0 {
            let t = expected_time(&seen, f.rev as u32) + f.tval;
            if !(T_MIN..T_MAX).contains(&t) {
                return false;
            }
            seen.insert(f.rev as u32, t);
            out.push_slice(&input[a..f.tpos]);
            put_time(out, t);
            a = f.tpos + f.tlen;
        }
        out.push_slice(&input[a..b]);
    }
    out.push_slice(&input[to..]);
    true
}

pub fn decode(input: &[u8], out: &mut Vec<u8>) -> bool {
    decode_bounded(input, out, usize::MAX)
}

/// [`decode`] for at most `max_out` bytes.
pub fn decode_bounded(input: &[u8], out: &mut Vec<u8>, max_out: usize) -> bool {
    decode_to(out, max_out, |out| decode_into(input, out))
}

pub fn decodes_to(input: &[u8], want: &[u8]) -> bool {
    let mut m = MatchSink::new(want);
    decode_into(input, &mut m) && m.matched()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_perm(order: &[u32]) -> Vec<u8> {
        let mut buf = Vec::new();
        assert!(encode_perm_compact(order, &mut buf));
        let decoded = decode_perm_compact(&buf, order.len()).unwrap();
        assert_eq!(decoded, order);
        buf
    }

    #[test]
    fn compact_perm_roundtrips_various_sizes_and_patterns() {
        for n in [1usize, 2, 16, 1000, 10_000] {
            let ident: Vec<u32> = (0..n as u32).collect();
            let rev: Vec<u32> = (0..n as u32).rev().collect();
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (n as u64);
            let mut rand_perm = ident.clone();
            for i in (1..n).rev() {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let j = (rng as usize) % (i + 1);
                rand_perm.swap(i, j);
            }
            let mut near_sorted = Vec::with_capacity(n);
            let mut blk_start = 0usize;
            while blk_start < n {
                let len = ((blk_start / 5 + 3) % 13 + 1).min(n - blk_start);
                for x in blk_start..blk_start + len {
                    near_sorted.push(x as u32);
                }
                blk_start += len;
            }
            for pat in [&ident, &rev, &rand_perm, &near_sorted] {
                let buf = roundtrip_perm(pat);
                if n == 10_000 {
                    let iw = index_bytes(n as u32);
                    assert!(
                        buf.len() + 4 < n * iw,
                        "compact perm {} B did not beat {} B",
                        buf.len() + 4,
                        n * iw
                    );
                }
            }
        }
    }

    #[test]
    fn compact_perm_and_headers_reject_corrupt_inputs() {
        assert!(decode_perm_compact(&[], 10).is_none());
        assert!(decode_perm_compact(&[0, 1, 2], 0).is_none());
        let mut bad_hdr = vec![0u8; HDR + 8];
        bad_hdr[0..4].copy_from_slice(&10u32.to_le_bytes());
        bad_hdr[12] = F_PERM_COMPACT as u8;
        assert!(header_len(&bad_hdr).is_none());
        assert!(decode_order(&bad_hdr).is_none());
        let mut oversized_len = vec![0u8; HDR + 8];
        oversized_len[0..4].copy_from_slice(&10u32.to_le_bytes());
        oversized_len[12] = F_PERM_COMPACT as u8;
        oversized_len[HDR..HDR + 4].copy_from_slice(&999u32.to_le_bytes());
        assert!(header_len(&oversized_len).is_none());
        let mut out = Vec::new();
        assert!(!decode_into(&oversized_len, &mut out));
    }

    /// Unmodified original greedy TF-IDF selection loop, retained as an exact oracle.
    fn select_order_tfidf_oracle(
        n: usize,
        pf: &[u32],
        pw: &[u32],
        poff: &[usize],
        norm: &[u64],
        inv_off: &[usize],
        inv_end_init: &[usize],
        inv_data_pages: &[u32],
    ) -> Vec<u32> {
        #[derive(Clone, Copy, Default)]
        struct Post {
            page: u32,
            weight: u32,
        }
        let num_feats = inv_end_init.len();
        let mut inv_data = vec![Post::default(); inv_data_pages.len()];
        let mut inv_end = inv_off[..num_feats].to_vec();
        for p in 0..n {
            for i in poff[p]..poff[p + 1] {
                let f = pf[i] as usize;
                let pos = inv_end[f];
                inv_end[f] = pos + 1;
                inv_data[pos] = Post {
                    page: p as u32,
                    weight: pw[i],
                };
            }
        }
        assert_eq!(inv_end, inv_end_init);

        let mut done = vec![false; n];
        let mut score = vec![0u64; n];
        let mut touched: Vec<u32> = Vec::with_capacity(n.min(4096));
        let mut order = Vec::with_capacity(n);
        if n == 0 {
            return order;
        }
        let mut cur = 0usize;
        let mut next = 1usize;
        done[0] = true;
        order.push(0u32);
        for k in 1..n {
            touched.clear();
            for i in poff[cur]..poff[cur + 1] {
                let f = pf[i] as usize;
                let wc = pw[i] as u64;
                let mut live = inv_off[f];
                let end_f = inv_end[f];
                for idx in inv_off[f]..end_f {
                    let q = inv_data[idx];
                    let qp = q.page as usize;
                    if done[qp] {
                        continue;
                    }
                    inv_data[live] = q;
                    live += 1;
                    if score[qp] == 0 {
                        touched.push(q.page);
                    }
                    score[qp] += wc * q.weight as u64;
                }
                inv_end[f] = live;
            }
            for b in 0..RO_WIN {
                if b + 2 > k {
                    break;
                }
                let pv = order[k - 2 - b] as usize;
                for i in poff[pv]..poff[pv + 1] {
                    let f = pf[i] as usize;
                    let wc = pw[i] as u64;
                    for idx in inv_off[f]..inv_end[f] {
                        let q = inv_data[idx];
                        let qp = q.page as usize;
                        if !done[qp] && score[qp] != 0 {
                            score[qp] += wc * q.weight as u64;
                        }
                    }
                }
            }
            let mut best = n;
            let mut best_score = 0u64;
            let mut best_norm = 1u64;
            for &j_u32 in &touched {
                let j = j_u32 as usize;
                let sc = score[j];
                if best == n {
                    best = j;
                    best_score = sc;
                    best_norm = norm[j];
                } else {
                    let nj = norm[j];
                    let lhs = (sc as u128) * (best_norm as u128);
                    let rhs = (best_score as u128) * (nj as u128);
                    if lhs > rhs || (lhs == rhs && j < best) {
                        best = j;
                        best_score = sc;
                        best_norm = nj;
                    }
                }
            }
            for &j_u32 in &touched {
                score[j_u32 as usize] = 0;
            }
            if best == n {
                while done[next] {
                    next += 1;
                }
                best = next;
            }
            done[best] = true;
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
                let pos = inv_end[f];
                inv_end[f] = pos + 1;
                inv_data[pos] = p as u32;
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
            n, &pf, &pw, &poff, &norm, &inv_off, &inv_end, &inv_data,
        );
        let got = select_order_tfidf(&csr, &mut inv_end, &mut inv_data);
        assert_eq!(got, expected, "permutation mismatch on case `{label}`");
    }

    #[test]
    fn tfidf_rolling_history_matches_oracle_edge_cases() {
        // 1. Identical pages (heavy tie-breaking & maximal history accumulation).
        check_select_matches_oracle(&vec![vec![0, 1, 2]; 25], &[120, 80, 40], "identical");

        // 2. Disjoint pages (no overlap -> next fallback ordering).
        let disjoint: Vec<Vec<u32>> = (0..20).map(|i| vec![i as u32]).collect();
        check_select_matches_oracle(&disjoint, &vec![50; 20], "disjoint");

        // 3. Ubiquitous zero-IDF feature: page shares ONLY zero-IDF with cur while sharing
        // high-IDF features with history; must NOT leak win[j] into zero cur-score candidates,
        // and must still enter touched (beating fallback `next`) when no positive match exists.
        let fw_zero = vec![0, 0, 200, 100, 50, 10];
        let zero_cases = vec![
            vec![2, 0],       // p0: high-IDF f2 + zero-IDF f0
            vec![2, 3],       // p1: picked after p0 (shares f2)
            vec![0, 1, 2],    // p2: shares f0,f1 (zero) with p3, and f2 with p0,p1 in history
            vec![3, 0, 1],    // p3: shares f3 with p1, only zero-IDF with p2
            vec![5, 0],       // p4: small positive match
            vec![0, 4, 2],    // p5: zero-IDF first, then positive f4/f2
            vec![4, 0, 1],    // p6: positive f4 first, then zero-IDF f0,f1
            vec![1],          // p7: only zero-IDF f1
            vec![],           // p8: empty page (fallback target)
            vec![0, 1, 5],    // p9: mixed
            vec![2, 4, 5],    // p10
            vec![0],          // p11: only zero-IDF f0
        ];
        check_select_matches_oracle(&zero_cases, &fw_zero, "zero_idf_gating");

        // 4. Exact 7/8/9-page rolling-window expiry boundaries (RO_WIN == 7).
        for n in [1usize, 2, 7, 8, 9, 10, 11, 16, 18] {
            let mut pages = vec![Vec::new(); n];
            let mut fw = vec![100u32; n + 4];
            // Chain p0 -> p1 -> ... -> p_{n-2} with a shared anchor feature f0 on p0 and p_{n-1}
            // so expiry of p0 at step k = 1 + RO_WIN = 8 changes p_{n-1}'s history score.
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
                // Also share a common feature on the tail to force candidate competition at k=7,8,9.
                let common = (n + 1) as u32;
                fw[common as usize] = 15;
                for p in pages.iter_mut() {
                    p.push(common);
                }
            }
            check_select_matches_oracle(&pages, &fw, &format!("boundary_n_{n}"));
        }

        // 5. High-frequency retained features + heavy dead-posting compaction.
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for trial in 0..24 {
            let n = 12 + (next_u64() as usize % 85);
            let nf = 8 + (next_u64() as usize % 40);
            let mut fw = vec![0u32; nf];
            for (fi, w) in fw.iter_mut().enumerate() {
                // Mix zero-IDF, tiny-IDF, and high-IDF weights (up to max possible 495).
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
                    // First 3 features are high-frequency (retained across ~75% of pages).
                    let prob = if f < 3 { 75 } else { 20 };
                    if (next_u64() % 100) < prob {
                        p.push(f as u32);
                    }
                }
            }
            check_select_matches_oracle(&pages, &fw, &format!("random_trial_{trial}"));
        }
    }

    #[test]
    fn tfidf_choose_order_end_to_end_small_corpus_zero_idf() {
        // Build an 80-page dump (< 100 pages so `maxdf == 100` retains ubiquitous words
        // whose `idf(80, 80) == 0`), exercising full `choose_order_tfidf` feature extraction
        // + rolling selection against the oracle.
        let n = 80usize;
        let mut dump = Vec::new();
        let mut start = Vec::new();
        for p in 0..n {
            start.push(dump.len());
            let cluster = p % 10;
            let page = format!(
                "  <page>\n    <title>Page{p}</title>\n    <text>commonword ubiquitous alpha{cluster} beta{} gamma{}</text>\n  </page>\n",
                p / 8,
                (p * 3) % 13,
            );
            dump.extend_from_slice(page.as_bytes());
        }
        let end = dump.len();
        let got = choose_order_tfidf(&dump, &start, end);
        assert_eq!(got.len(), n);
        let mut sorted = got.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as u32).collect::<Vec<_>>());

        // Re-extract features identically and verify against the oracle loop.
        let mut df = FlatMap64::new(1 << 14);
        let mut w = Vec::new();
        let page_words = |p: usize, w: &mut Vec<u64>| {
            w.clear();
            let a = start[p];
            let b = if p + 1 < n { start[p + 1] } else { end };
            let mut i = a;
            while i < b {
                if (dump[i] | 32).wrapping_sub(b'a') >= 26 {
                    i += 1;
                    continue;
                }
                let mut h = 0u64;
                let mut j = i;
                while j < b && (dump[j] | 32).wrapping_sub(b'a') < 26 {
                    h = h
                        .wrapping_add((dump[j] | 32) as u64)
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
        for p in 0..n {
            page_words(p, &mut w);
            for i in 0..w.len() {
                if i == 0 || w[i] != w[i - 1] {
                    *df.entry_mut(w[i]) += 1;
                }
            }
        }
        let maxdf = ((n / RO_DFDIV).clamp(100, RO_MAXDF)) as u32;
        let mut keys: Vec<(u64, u32)> = df
            .slots
            .iter()
            .filter(|s| s.key != FlatMap64::EMPTY && s.val >= MINDF && s.val <= maxdf)
            .map(|s| (s.key, s.val))
            .collect();
        keys.sort_unstable_by_key(|&(k, _)| k);
        let mut fw = vec![0u32; keys.len()];
        let mut fid = FlatMap64::new(keys.len() * 2 + 16);
        for (i, &(k, cnt)) in keys.iter().enumerate() {
            *fid.entry_mut(k) = i as u32;
            fw[i] = idf(n as u32, cnt);
        }
        assert!(fw.contains(&0), "expected at least one zero-IDF ubiquitous word");
        let mut page_feats = vec![Vec::new(); n];
        for (p, feats) in page_feats.iter_mut().enumerate() {
            page_words(p, &mut w);
            let mut cand = Vec::new();
            let mut i = 0;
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
            cand.truncate(MAXFEAT);
            feats.extend(cand.into_iter().map(|(_, f)| f));
        }
        check_select_matches_oracle(&page_feats, &fw, "end_to_end_xml_80");
    }

    /// The packed `u32` selection as it was, with three passes over the lists for each page,
    /// retained as an exact oracle.
    fn select_order_linkgraph_oracle(
        csr: &LinkCsr<'_>,
        inv_off: &[usize],
        mut inv_data: Vec<u32>,
    ) -> Vec<u32> {
        let LinkCsr { pf, pw, poff, norm, adj } = *csr;
        let na = norm.len();
        let mut inv_end = inv_off[1..].to_vec();
        let mut act_order: Vec<u32> = Vec::with_capacity(na);
        const DONE32: u32 = u32::MAX;
        let mut score = vec![0u32; na];
        let mut touched: Vec<u32> = Vec::with_capacity(na.min(4096));
        let mut win = vec![0u32; na];
        let mut cur = 0usize;
        let mut next = 1usize;
        score[0] = DONE32;
        act_order.push(0);

        for k in 1..na {
            if k >= 2 {
                let pv = act_order[k - 2] as usize;
                // SAFETY: pf[i] < fw.len(), inv_off[f] <= inv_end[f] <= total_posts, (q >> 12) < na.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let wc = *pw.get_unchecked(i);
                        let s0 = *inv_off.get_unchecked(f);
                        let s1 = *inv_end.get_unchecked(f);
                        for &q in inv_data.get_unchecked(s0..s1) {
                            let w = win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_add(wc.wrapping_mul(q & 0xfff));
                        }
                    }
                }
            }
            if k >= 2 + RO_WIN {
                let pv = act_order[k - 2 - RO_WIN] as usize;
                // SAFETY: same CSR & page bounds invariants.
                unsafe {
                    for i in *poff.get_unchecked(pv)..*poff.get_unchecked(pv + 1) {
                        let f = *pf.get_unchecked(i) as usize;
                        let wc = *pw.get_unchecked(i);
                        let s0 = *inv_off.get_unchecked(f);
                        let s1 = *inv_end.get_unchecked(f);
                        for &q in inv_data.get_unchecked(s0..s1) {
                            let w = win.get_unchecked_mut((q >> 12) as usize);
                            *w = w.wrapping_sub(wc.wrapping_mul(q & 0xfff));
                        }
                    }
                }
            }
            touched.clear();
            for i in poff[cur]..poff[cur + 1] {
                let f = pf[i] as usize;
                let wc = pw[i];
                let start_f = inv_off[f];
                let end_f = inv_end[f];
                let mut live = start_f;
                // SAFETY: start_f <= live <= idx < end_f <= total_posts and qp < na.
                unsafe {
                    for idx in start_f..end_f {
                        let q = *inv_data.get_unchecked(idx);
                        let qp = (q >> 12) as usize;
                        let sc = score.get_unchecked_mut(qp);
                        let cur_sc = *sc;
                        if cur_sc == DONE32 {
                            continue;
                        }
                        *inv_data.get_unchecked_mut(live) = q;
                        live += 1;
                        if cur_sc == 0 {
                            touched.push(qp as u32);
                        }
                        *sc = cur_sc + wc * (q & 0xfff);
                    }
                }
                inv_end[f] = live;
            }
            let bval = (40u64 * norm[cur]) as u32;
            for &nb_u32 in &adj[cur] {
                let nb = nb_u32 as usize;
                let cur_sc = score[nb];
                if cur_sc == DONE32 {
                    continue;
                }
                if cur_sc == 0 {
                    touched.push(nb_u32);
                }
                score[nb] = cur_sc + bval;
            }
            let mut best = na;
            let mut best_score = 0u32;
            let mut best_norm = 1u64;
            // SAFETY: every j_u32 in touched is < na and not DONE32.
            unsafe {
                for &j_u32 in &touched {
                    let j = j_u32 as usize;
                    let sc_slot = score.get_unchecked_mut(j);
                    let sc = *sc_slot + *win.get_unchecked(j);
                    *sc_slot = 0;
                    let nj = *norm.get_unchecked(j);
                    if best == na {
                        best = j;
                        best_score = sc;
                        best_norm = nj;
                    } else {
                        let lhs = (sc as u64) * best_norm;
                        let rhs = (best_score as u64) * nj;
                        if lhs > rhs || (lhs == rhs && j < best) {
                            best = j;
                            best_score = sc;
                            best_norm = nj;
                        }
                    }
                }
            }
            if best == na {
                while score[next] == DONE32 {
                    next += 1;
                }
                best = next;
            }
            score[best] = DONE32;
            act_order.push(best as u32);
            cur = best;
        }
        act_order
    }

    /// Checks that the selection orders `pages`, each a list of (feature, weight), as the oracle.
    fn check_linkgraph_order(
        pages: &[Vec<(u32, u32)>],
        links: &[(u32, u32)],
        nf: usize,
        label: &str,
    ) {
        let (mut pf, mut pw) = (Vec::new(), Vec::new());
        let (mut poff, mut norm) = (vec![0usize], Vec::new());
        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); nf];
        for (p, feats) in pages.iter().enumerate() {
            let mut s = 0u64;
            for &(f, w) in feats {
                pf.push(f);
                pw.push(w);
                lists[f as usize].push(((p as u32) << 12) | w);
                s += u64::from(w) * u64::from(w);
            }
            assert!(s <= 400_000_000, "{label}: not a case of the u32 path");
            poff.push(pf.len());
            norm.push(isqrt64_ceil(s));
        }
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); pages.len()];
        for &(a, b) in links {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
        }
        for a in &mut adj {
            a.sort_unstable();
            a.dedup();
        }
        let mut inv_off = vec![0usize];
        for l in &lists {
            inv_off.push(inv_off[inv_off.len() - 1] + l.len());
        }
        let mut inv_data = lists.concat();
        let csr = LinkCsr { pf: &pf, pw: &pw, poff: &poff, norm: &norm, adj: &adj };
        let expected = select_order_linkgraph_oracle(&csr, &inv_off, inv_data.clone());
        let mut inv_range: Vec<[u32; 2]> =
            inv_off.windows(2).map(|o| [o[0] as u32, o[1] as u32]).collect();
        let got = select_order_linkgraph(&csr, &mut inv_range, &mut inv_data);
        assert_eq!(got, expected, "{label}");
    }

    #[test]
    fn linkgraph_selection_gives_the_order_of_three_passes() {
        let none = LinkCsr { pf: &[], pw: &[], poff: &[0], norm: &[], adj: &[] };
        assert!(select_order_linkgraph(&none, &mut [], &mut []).is_empty());

        // Sizes around the 8 steps after which a page leaves the window.
        for na in [1usize, 2, 3, 7, 8, 9, 10, 11, 16, 17, 18, 25] {
            let chain: Vec<(u32, u32)> = (1..na as u32).map(|p| (p - 1, p)).collect();
            let same = vec![vec![(0, 120), (1, 80), (2, 40)]; na];
            check_linkgraph_order(&same, &[], 3, "identical pages");
            let apart: Vec<Vec<(u32, u32)>> = (0..na as u32).map(|p| vec![(p, 50)]).collect();
            check_linkgraph_order(&apart, &[], na, "nothing shared");
            check_linkgraph_order(&apart, &chain, na, "links only");
            check_linkgraph_order(&vec![Vec::new(); na], &chain, 1, "empty pages");
            // 23 * 4095^2 = 385.7 million: the sums of the window come close to their limit.
            let full: Vec<(u32, u32)> = (0..23).map(|f| (f, 4095)).collect();
            check_linkgraph_order(&vec![full; na], &chain, 23, "largest sums");
        }

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut below = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) % n
        };
        for trial in 0..400 {
            let (na, nf) = (2 + below(59), 1 + below(60));
            let density = [5, 15, 40, 80][below(4) as usize];
            // Weights of 1 and 2 make ties.
            let top = [1, 2, 5, 400, 4095][below(5) as usize];
            let mut pages = vec![Vec::new(); na as usize];
            for page in &mut pages {
                let mut s = 0u64;
                for f in 0..nf as u32 {
                    let w = 1 + below(top);
                    if below(100) < density && s + w * w <= 400_000_000 {
                        s += w * w;
                        page.push((f, w as u32));
                    }
                }
            }
            let mut links = Vec::new();
            for _ in 0..below(2 * na) {
                let (a, b) = (below(na) as u32, below(na) as u32);
                if a != b {
                    links.push((a, b));
                }
            }
            check_linkgraph_order(&pages, &links, nf as usize, &format!("trial {trial}"));
        }
    }

    #[test]
    fn keep_heaviest_keeps_what_a_full_sort_kept() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for len in [0, 1, MAXFEAT - 1, MAXFEAT, MAXFEAT + 1, 2 * MAXFEAT, 3 * MAXFEAT] {
            // With few weights the cut falls among equal ones, with one all are equal.
            for weights in [1, 2, 5, 4096] {
                let mut cand = Vec::new();
                for id in 0..len as u32 {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    cand.push(((rng >> 40) as u32 % weights, 3 * id));
                }
                let mut sorted = cand.clone();
                sorted.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                sorted.truncate(MAXFEAT);
                sorted.sort_unstable_by_key(|&(_, id)| id);
                keep_heaviest(&mut cand);
                assert!(cand == sorted, "{len} features, {weights} weights");
            }
        }
        // Half of them heavy: the cut falls just between two weights.
        let mut cand: Vec<(u32, u32)> = (0..2 * MAXFEAT as u32).map(|id| (id % 2, id)).collect();
        keep_heaviest(&mut cand);
        assert!(cand.len() == MAXFEAT && cand.iter().all(|&(w, id)| w == 1 && id % 2 == 1));
    }

    #[test]
    fn one_thread_orders_a_linked_dump_like_the_parallel_path() {
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut below = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) % n
        };
        // 1,300 articles, enough for the parallel selection (1,024), and 100 redirects. Some links
        // lead to articles, some to redirects and some to pages that do not exist.
        let (mut dump, mut start) = (Vec::new(), Vec::new());
        for p in 0..1400 {
            start.push(dump.len());
            let mut body = String::new();
            if p % 14 == 13 {
                body = format!("#REDIRECT [[Topic {}]]", below(1500));
            } else {
                for _ in 0..30 {
                    for _ in 0..6 {
                        body.push(char::from(b'a' + below(4) as u8));
                    }
                    body.push_str(&format!(" [[Topic {}]] ", below(1500)));
                }
            }
            let page = format!(
                "  <page>\n    <title>Topic {p}</title>\n    <text>{body}</text>\n  </page>\n"
            );
            dump.extend_from_slice(page.as_bytes());
        }
        let end = dump.len();
        let mut one = choose_order_linkgraph(&dump, &start, end, 1);
        for threads in [2, 4, 8] {
            let many = choose_order_linkgraph(&dump, &start, end, threads);
            assert!(many == one, "{threads} threads");
        }
        one.sort_unstable();
        assert!(one.into_iter().eq(0..start.len() as u32), "every page once");
    }
}
