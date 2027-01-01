//! KL-means clustering of literal contexts, and the relabeling of clusters onto the previous
//! block's table slots.
//!
//! Inspired by Banerjee et al. (JMLR 2005) KL-means and Jyrki Alakuijala & Zoltán Szabadka's
//! Brotli (RFC 7932) literal context clustering.

use super::*;

/// For each set of eight symbols, their numbers in order, a byte each.
static NZ_LISTS: [u64; 256] = {
    let mut lists = [0u64; 256];
    let mut set = 0;
    while set < 256 {
        let (mut bits, mut n) = (set, 0);
        while bits != 0 {
            lists[set] |= (bits.trailing_zeros() as u64) << (8 * n);
            bits &= bits - 1;
            n += 1;
        }
        set += 1;
    }
    lists
};

/// The counts that are not zero, one bit each.
#[inline(always)]
fn nonzero_counts(c: &[u32; 8]) -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: x86_64 has SSE2, and the two loads read the eight counts.
        let zero = unsafe {
            let is_zero = |at: usize| {
                _mm_cmpeq_epi32(_mm_loadu_si128(c.as_ptr().add(at).cast()), _mm_setzero_si128())
            };
            let words = _mm_packs_epi32(is_zero(0), is_zero(4));
            _mm_movemask_epi8(_mm_packs_epi16(words, words)) as u8
        };
        !zero
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        c.iter().rev().fold(0, |bits, &c| bits << 1 | u8::from(c != 0))
    }
}

pub(super) fn prepare_kl_rows(
    cnt256: &[[u32; 256]; 256],
    prev_tot: &[u32; 256],
    nz_sym: &mut [u8; 65536],
    nz_off: &mut [u32; 257],
    order: &mut [usize; 256],
) -> usize {
    let mut n_nz = 0usize;
    let mut n_active = 0usize;
    for p in 0..256 {
        nz_off[p] = n_nz as u32;
        if prev_tot[p] != 0 {
            order[n_active] = p;
            n_active += 1;
            for (g, counts) in cnt256[p].as_chunks::<8>().0.iter().enumerate() {
                let set = nonzero_counts(counts);
                // All eight are stored and the next ones go over the excess. There is room:
                // no more symbols are listed than were looked at.
                let syms = NZ_LISTS[usize::from(set)] + (8 * g as u64) * 0x0101_0101_0101_0101;
                nz_sym[n_nz..n_nz + 8].copy_from_slice(&syms.to_le_bytes());
                n_nz += set.count_ones() as usize;
            }
        }
    }
    nz_off[256] = n_nz as u32;
    order[..n_active].sort_unstable_by(|&a, &b| prev_tot[b].cmp(&prev_tot[a]).then(a.cmp(&b)));
    n_active
}

/// Fills column `col` of `log_q`, rows of `stride`, with the bits each symbol takes in the
/// table of `cnt_row`.
#[inline]
fn fill_kl_col(
    cnt_row: &[u32; 256],
    tot: u32,
    col: usize,
    stride: usize,
    log_q: &mut [f32; 16384],
) {
    // log2(1e-4), for the symbols the table lacks.
    const LOG2_EPS: f64 = -13.287_712_379_549_449;
    let logs = rans::log2_table();
    let log_denom = (f64::from(tot) + 256e-4).log2();
    for (q, &c) in log_q.chunks_exact_mut(stride).zip(cnt_row) {
        let lc = logs.get(c as usize).copied().unwrap_or_else(|| f64::from(c).log2());
        q[col] = (log_denom - if c == 0 { LOG2_EPS } else { lc }) as f32;
    }
}

/// The rows of one clustering, as `prepare_kl_rows` lists them.
#[derive(Clone, Copy)]
struct KlRows<'a> {
    cnt256: &'a [[u32; 256]; 256],
    nz_sym: &'a [u8; 65536],
    nz_off: &'a [u32; 257],
}

impl<'a> KlRows<'a> {
    #[inline(always)]
    fn get(&self, p: usize) -> (&'a [u32; 256], &'a [u8]) {
        (&self.cnt256[p], &self.nz_sym[self.nz_off[p] as usize..self.nz_off[p + 1] as usize])
    }
}

/// The bits each active row takes in the table of each cluster.
struct KlScores {
    /// Row `i` for the `i`th active row. A cluster without rows takes infinitely many.
    bits: Box<[[f32; 64]; 256]>,
    /// The bits of each symbol in the tables at hand, as `fill_kl_col` lays them out.
    log_q: Box<[f32; 16384]>,
}

impl KlScores {
    fn new() -> Self {
        Self {
            bits: vec![[0.0f32; 64]; 256].into_boxed_slice().try_into().expect("256 rows"),
            log_q: vec![0.0f32; 16384].into_boxed_slice().try_into().expect("16384 elements"),
        }
    }

    /// Prices the rows in the tables of `clusters`, which are in rising order. `table` tells
    /// the counts of a cluster and their total.
    fn price<'t>(
        &mut self,
        rows: KlRows,
        active: &[usize],
        clusters: &[u8],
        table: impl Fn(usize) -> (&'t [u32; 256], u32),
    ) {
        let groups = clusters.len().div_ceil(8);
        for (col, &c) in clusters.iter().enumerate() {
            let (counts, tot) = table(usize::from(c));
            fill_kl_col(counts, tot, col, 8 * groups, &mut self.log_q);
        }
        match groups {
            0 => {}
            1 => self.run::<1>(rows, active, clusters),
            2 => self.run::<2>(rows, active, clusters),
            3 => self.run::<3>(rows, active, clusters),
            4 => self.run::<4>(rows, active, clusters),
            5 => self.run::<5>(rows, active, clusters),
            6 => self.run::<6>(rows, active, clusters),
            7 => self.run::<7>(rows, active, clusters),
            _ => self.run::<8>(rows, active, clusters),
        }
    }

    /// Sums the bits of each row in the `8 * G` tables of `log_q`, symbol by symbol in order.
    fn run<const G: usize>(&mut self, rows: KlRows, active: &[usize], clusters: &[u8]) {
        let log_q = self.log_q.as_chunks::<8>().0;
        let n = clusters.len();
        let in_place = usize::from(clusters[n - 1]) < n;
        for (row, &p) in self.bits.iter_mut().zip(active) {
            let (counts, nz) = rows.get(p);
            let mut sums = [[0.0f32; 8]; G];
            for sym in nz.iter().map(|&sym| usize::from(sym)) {
                // Below 2^31, as all counts of a block. Signed numbers convert faster.
                let c = counts[sym] as i32 as f32;
                for g in 0..G {
                    for l in 0..8 {
                        sums[g][l] += c * log_q[sym * G + g][l];
                    }
                }
            }
            let sums = &sums.as_flattened()[..n];
            if in_place {
                row[..n].copy_from_slice(sums);
            } else {
                for (&c, &sum) in clusters.iter().zip(sums) {
                    row[usize::from(c) % 64] = sum;
                }
            }
        }
    }

    /// The cluster below `k` that row `i` takes the fewest bits in: `now` if none beats it,
    /// else the first of the best.
    #[inline]
    fn best(&self, i: usize, k: usize, now: usize) -> usize {
        let row = &self.bits[i][..k];
        let less = |a: f32, b: f32| if b < a { b } else { a };
        let (lanes, rest) = row.as_chunks::<8>();
        let mut least = [f32::INFINITY; 8];
        for lane in lanes {
            least = core::array::from_fn(|l| less(least[l], lane[l]));
        }
        let least = least.iter().chain(rest).fold(row[now], |a, &b| less(a, b));
        if row[now] == least {
            return now;
        }
        row.iter().position(|&bits| bits == least).unwrap_or(now)
    }
}

/// The clusters of a map: the sums of their rows.
struct KlClusters<'a> {
    counts: &'a mut [[u32; 256]; 64],
    tots: [u32; 64],
    members: [usize; 64],
    /// Clusters whose rows changed since they were priced, one bit each.
    stale: u64,
}

/// Symbols from which on adding all 256 counts of a row is faster than adding those listed.
const KL_DENSE_ROW: usize = 40;

impl KlClusters<'_> {
    #[inline]
    fn add(&mut self, c: usize, tot: u32, row: (&[u32; 256], &[u8])) {
        self.members[c] += 1;
        self.tots[c] += tot;
        self.update(c, row, |sum, count| sum + count);
    }

    #[inline]
    fn remove(&mut self, c: usize, tot: u32, row: (&[u32; 256], &[u8])) {
        self.members[c] -= 1;
        self.tots[c] -= tot;
        self.update(c, row, |sum, count| sum - count);
    }

    /// Follows `moved`: rows that `map` puts elsewhere, with the cluster they were in.
    fn follow(&mut self, moved: &[(u8, u8)], map: &[u8; 256], prev_tot: &[u32; 256], rows: KlRows) {
        for &(p, from) in moved {
            let p = usize::from(p);
            self.remove(usize::from(from), prev_tot[p], rows.get(p));
            self.add(usize::from(map[p]), prev_tot[p], rows.get(p));
        }
    }

    #[inline(always)]
    fn update(&mut self, c: usize, (counts, nz): (&[u32; 256], &[u8]), f: impl Fn(u32, u32) -> u32) {
        self.stale |= 1 << c;
        let sums = &mut self.counts[c];
        if nz.len() >= KL_DENSE_ROW {
            for (sum, &count) in sums.iter_mut().zip(counts) {
                *sum = f(*sum, count);
            }
        } else {
            for sym in nz.iter().map(|&sym| usize::from(sym)) {
                sums[sym] = f(sums[sym], counts[sym]);
            }
        }
    }
}

/// The clusters of a set, one bit each, in rising order.
fn list_clusters(mut set: u64, list: &mut [u8; 64]) -> &[u8] {
    let n = set.count_ones() as usize;
    for c in &mut list[..n] {
        *c = set.trailing_zeros() as u8;
        set &= set - 1;
    }
    &list[..n]
}

/// Working memory of the KL clustering, one per `LitModeHistScratch`.
pub(super) struct KlWork {
    scores: KlScores,
    /// The tables of the previous block. Allocated by the first clustering matched to some.
    hist: Option<Box<KlHistory>>,
}

impl KlWork {
    pub(super) fn new() -> Self {
        Self {
            scores: KlScores::new(),
            hist: None,
        }
    }

    /// Makes `(pb, rows)` the history.
    fn set_history(&mut self, pb: &[u8; 64], rows: &[[u16; 256]; 64]) -> &mut KlHistory {
        let hist = self.hist.get_or_insert_with(KlHistory::new);
        hist.set(pb, rows);
        hist
    }
}

/// Clusters the `active` rows of `cnt256` (as `prepare_kl_rows` lists them) into `k` groups by
/// the bits they lose under a common table, from `init_map` or from the heaviest rows. With
/// `prev`, the tables of the previous block, each group gets the slot it codes cheapest in.
/// `ccnt` is scratch.
#[allow(clippy::too_many_arguments)]
pub(super) fn kl_means_prepared(
    cnt256: &[[u32; 256]; 256],
    prev_tot: &[u32; 256],
    active: &[usize],
    nz_sym: &[u8; 65536],
    nz_off: &[u32; 257],
    k: usize,
    max_iters: usize,
    init_map: Option<&[u8; 256]>,
    prev: Option<(&[u8; 64], &[[u16; 256]; 64])>,
    ccnt: &mut [[u32; 256]; 64],
    work: &mut KlWork,
    map_out: &mut [u8; 256],
) {
    debug_assert!((2..=64).contains(&k));
    if active.is_empty() {
        map_out.fill(0);
        return;
    }
    let rows = KlRows { cnt256, nz_sym, nz_off };
    let scores = &mut work.scores;
    let mut map = [0u8; 256];
    if let Some(im) = init_map {
        for p in 0..256 {
            let v = im[p] as usize;
            map[p] = if v < k { v as u8 } else { (v % k) as u8 };
        }
    } else {
        // The heaviest rows are the first clusters. Every other row joins the closest.
        let used_k = k.min(active.len());
        let (seeds, others) = active.split_at(used_k);
        let ids: [u8; 64] = core::array::from_fn(|c| c as u8);
        scores.price(rows, others, &ids[..used_k], |c| (&cnt256[seeds[c]], prev_tot[seeds[c]]));
        for (c, &p) in seeds.iter().enumerate() {
            map[p] = c as u8;
        }
        for (i, &p) in others.iter().enumerate() {
            map[p] = scores.best(i, used_k, 0) as u8;
        }
    }

    for row in &mut ccnt[..k] {
        row.fill(0);
    }
    let mut clusters = KlClusters { counts: ccnt, tots: [0; 64], members: [0; 64], stale: 0 };
    for &p in active {
        clusters.add(usize::from(map[p]), prev_tot[p], rows.get(p));
    }
    // The first round prices every cluster, with or without rows.
    clusters.stale = u64::MAX >> (64 - k);
    // The rows that changed cluster in the last round, with the cluster they left.
    let mut moved = [(0u8, 0u8); 256];
    let mut n_moved = 0usize;
    for _ in 0..max_iters {
        clusters.follow(&moved[..n_moved], &map, prev_tot, rows);
        n_moved = 0;
        if active.len() >= k {
            for c in 0..k {
                if clusters.members[c] == 0 {
                    let donor =
                        active.iter().find(|&&p| clusters.members[usize::from(map[p])] > 1);
                    if let Some(&p) = donor {
                        clusters.remove(usize::from(map[p]), prev_tot[p], rows.get(p));
                        clusters.add(c, prev_tot[p], rows.get(p));
                        map[p] = c as u8;
                    }
                }
            }
        }
        // Only the clusters that changed cost something else than in the last round.
        let used = (0..k).filter(|&c| clusters.tots[c] != 0).fold(0u64, |set, c| set | 1 << c);
        let mut list = [0u8; 64];
        for &c in list_clusters(clusters.stale & !used, &mut list) {
            for bits in &mut scores.bits[..active.len()] {
                bits[usize::from(c)] = f32::INFINITY;
            }
        }
        let stale = list_clusters(clusters.stale & used, &mut list);
        scores.price(rows, active, stale, |c| (&clusters.counts[c], clusters.tots[c]));
        clusters.stale = 0;
        for (i, &p) in active.iter().enumerate() {
            let best = scores.best(i, k, usize::from(map[p])) as u8;
            if best != map[p] {
                moved[n_moved] = (p as u8, map[p]);
                n_moved += 1;
                map[p] = best;
            }
        }
        if n_moved == 0 {
            break;
        }
    }
    if let Some((prev_pb, prev_rows)) = prev {
        clusters.follow(&moved[..n_moved], &map, prev_tot, rows);
        let tots = clusters.tots;
        relabel_kl_clusters(&mut map, ccnt, &tots, k, work.set_history(prev_pb, prev_rows));
    }
    *map_out = map;
}

/// Bytes a relabeling must save over the identity before it is applied. Below this the
/// estimate is noise, and keeping the identity keeps cluster ids stable across blocks.
pub(super) const KL_RELABEL_MIN_GAIN: f64 = 0.5;
/// Tie-breaker added to every off-diagonal cost: among equal-cost bijections the one that
/// moves the fewest clusters wins.
pub(super) const KL_RELABEL_MOVE_PENALTY: f64 = 1e-3;

/// The literal tables of the previous block, as `kl_relabel_costs` reads them.
pub(super) struct KlHistory {
    pb: [u8; 64],
    rows: [[u16; 256]; 64],
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    lanes: avx2::SlotLanes,
}

impl KlHistory {
    fn new() -> Box<Self> {
        Box::new(Self {
            pb: [0; 64],
            rows: [[0; 256]; 64],
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            lanes: avx2::SlotLanes::new(),
        })
    }

    /// The history of the given tables: their precisions, and their frequencies.
    #[cfg(test)]
    pub(super) fn of(pb: &[u8; 64], rows: &[[u16; 256]; 64]) -> Box<Self> {
        let mut hist = Self::new();
        hist.set(pb, rows);
        hist
    }

    /// Takes over the tables.
    fn set(&mut self, pb: &[u8; 64], rows: &[[u16; 256]; 64]) {
        if self.pb == *pb && self.rows == *rows {
            return;
        }
        self.pb = *pb;
        self.rows = *rows;
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        self.lanes.clear();
    }
}

/// Fills `cost[i][j]` with the estimated bytes of coding cluster row `i` in table slot `j`
/// at 10-bit precision, priced as `encode_ctx` codes it (fresh, reuse or patch against the
/// previous table of slot `j`), plus `KL_RELABEL_MOVE_PENALTY` off the diagonal. Returns
/// false when no slot below `k` holds a previous 10-bit table: every bijection then costs
/// the same.
///
/// The AVX2 version returns the bits of the scalar one: it makes the same `f64` operations
/// in the same order, on several slots at a time.
pub(super) fn kl_relabel_costs(
    rows: &[[u32; 256]; 64],
    tots: &[u32; 64],
    k: usize,
    hist: &mut KlHistory,
    cost: &mut [[f64; 64]; 64],
) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        avx2::relabel_costs(rows, tots, k, hist, cost)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        relabel_costs_scalar(rows, tots, k, &hist.pb, &hist.rows, cost)
    }
}

/// `kl_relabel_costs` for `LANES` slots at a time.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use super::*;
    use core::arch::x86_64::*;

    /// Slots priced together: two vectors of four `f64`.
    const LANES: usize = 8;

    /// `LANES` tables of the previous block, symbol by symbol.
    #[repr(C, align(64))]
    struct SlotGroup {
        /// `log2` of the frequencies, minus infinity for a symbol a table lacks.
        log: [[f64; LANES]; 256],
        /// Four times the frequencies.
        freq4: [[f32; LANES]; 256],
        /// The largest frequency of each symbol, or more.
        max: [u16; 256],
    }

    /// The 10-bit tables of a `KlHistory`, one per lane in slot order. They are laid out
    /// once per history, as far as the largest `k` so far needs them.
    pub(super) struct SlotLanes {
        groups: Vec<SlotGroup>,
        /// Slots of the first `n` lanes.
        slots: [u8; 64],
        n: usize,
        /// Slots looked at so far.
        seen: usize,
    }

    impl SlotLanes {
        pub(super) const fn new() -> Self {
            Self { groups: Vec::new(), slots: [0; 64], n: 0, seen: 0 }
        }

        pub(super) fn clear(&mut self) {
            self.n = 0;
            self.seen = 0;
        }

        /// Lays out the slots below `k` that are not in yet. Returns how many lanes these take.
        fn extend_to(&mut self, k: usize, pb: &[u8; 64], rows: &[[u16; 256]; 64]) -> usize {
            for j in self.seen..k {
                if pb[j] == 10 {
                    self.push(j as u8, &rows[j]);
                }
            }
            self.seen = self.seen.max(k);
            self.slots[..self.n].partition_point(|&j| usize::from(j) < k)
        }

        fn push(&mut self, slot: u8, row: &[u16; 256]) {
            let (at, lane) = (self.n / LANES, self.n % LANES);
            if at == self.groups.len() {
                self.groups.reserve_exact(64 / LANES - at);
                self.groups.push(SlotGroup {
                    log: [[0.0; LANES]; 256],
                    freq4: [[0.0; LANES]; 256],
                    max: [0; 256],
                });
            }
            let group = &mut self.groups[at];
            if lane == 0 {
                group.max = [0; 256];
            }
            for (s, &f) in row.iter().enumerate() {
                // The vector kernel sorts edits by a difference of 11 bits.
                debug_assert!(f <= 1024, "not a 10-bit table");
                let log = rans::log2_u16(f);
                group.log[s][lane] = if f == 0 { f64::NEG_INFINITY } else { log };
                group.freq4[s][lane] = 4.0 * f32::from(f);
                group.max[s] = group.max[s].max(f);
            }
            self.slots[self.n] = slot;
            self.n += 1;
        }
    }

    /// One symbol of a row: its count, and the frequency a fresh table gives it.
    #[derive(Clone, Copy, Default)]
    struct RowSym {
        cf: f64,
        log_af: f64,
        /// `cf * log_af`.
        add_cl: f64,
        /// Four times the frequency.
        af4: f64,
        sym: u8,
    }

    /// Sums over the symbols of a row, for each lane of a group.
    #[repr(C, align(32))]
    struct GroupSums {
        /// `cf * log2(pf)`: minus infinity when the table lacks a symbol of the row.
        reuse_cl: [f64; LANES],
        /// The same with the edits made.
        patch_cl: [f64; LANES],
        /// Four times the frequency the edits add.
        delta4: [f64; LANES],
        /// Bits of the edits in a gap-coded patch in the high half, bytes they take in the
        /// byte-wise patch in the low one.
        size: [u32; LANES],
    }

    /// Classes of the zigzag difference `zz` an edit codes: `ilog2(zz)`, 10 at most.
    const CLASSES: usize = 11;

    /// Bits of an edit of class `l` in a gap-coded patch: a gap and `eg_bits(zz - 1, 0)`.
    const fn edit_bits(l: usize) -> u8 {
        7 + 2 * l as u8
    }

    /// Bytes of an edit of class `l` in a byte-wise patch.
    const fn edit_bytes(l: usize) -> u8 {
        if l < 7 { 2 } else { 3 }
    }

    /// Bits an edit of class `l` must save: the cheaper of the two.
    const fn edit_price(l: usize) -> u8 {
        let (bits, bytes) = (edit_bits(l), edit_bytes(l));
        if bits < 8 * bytes { bits } else { 8 * bytes }
    }

    /// Index in the `EDIT_*` tables that no class takes.
    const NO_CLASS: usize = 12;
    /// Byte 2 in the high half of `f64::from(edit_price(l))`. Byte 3 is 0x40 for all of them.
    const EDIT_PRICE: [u8; 16] = {
        let mut t = [0u8; 16];
        let mut l = 0;
        while l < CLASSES {
            let bits = (edit_price(l) as f64).to_bits();
            assert!(bits >> 56 == 0x40 && bits << 16 == 0);
            t[l] = (bits >> 48) as u8;
            l += 1;
        }
        t[NO_CLASS] = 0x40;
        t
    };
    const EDIT_BITS: [u8; 16] = {
        let mut t = [0u8; 16];
        let mut l = 0;
        while l < CLASSES {
            t[l] = edit_bits(l);
            l += 1;
        }
        t
    };
    const EDIT_BYTES: [u8; 16] = {
        let mut t = [0u8; 16];
        let mut l = 0;
        while l < CLASSES {
            t[l] = edit_bytes(l);
            l += 1;
        }
        t
    };

    /// A frequency, 1 or more, below which none is worth deleting at `lambda`.
    fn min_deleted_freq(lambda: f64) -> u16 {
        // Deleting `pf` codes `2 * pf - 1`: class `l` ends at `pf == 1 << l`.
        for l in 0..CLASSES {
            let price = f64::from(edit_price(l));
            if lambda * f64::from(1u16 << l) > price {
                return ((price / lambda) as u16).max(1);
            }
        }
        u16::MAX
    }

    /// The symbols of the row, one bit each.
    fn present(row: &[u32; 256]) -> [u64; 4] {
        core::array::from_fn(|w| {
            (0..8).fold(0, |bits, b| {
                // SAFETY: AVX2 is statically enabled for this build (cfg on the module), and
                // the 32 bytes read start at element `64 * w + 8 * b <= 248` of 256.
                let zero = unsafe {
                    let c = _mm256_loadu_si256(row.as_ptr().add(64 * w + 8 * b).cast());
                    let zero = _mm256_cmpeq_epi32(c, _mm256_setzero_si256());
                    _mm256_movemask_ps(_mm256_castsi256_ps(zero)) as u8
                };
                bits | u64::from(!zero) << (8 * b)
            })
        })
    }

    /// The symbols with `max[s] >= floor`, one bit each.
    fn at_least(max: &[u16; 256], floor: u16) -> [u64; 4] {
        core::array::from_fn(|w| {
            (0..2).fold(0, |bits, h| {
                // SAFETY: AVX2 is statically enabled for this build (cfg on the module), and
                // the 64 bytes read start at element `64 * w + 32 * h <= 224` of 256.
                let ge = unsafe {
                    let floor = _mm256_set1_epi16(floor as i16);
                    let ge = |at: usize| {
                        let v = _mm256_loadu_si256(max.as_ptr().add(64 * w + 32 * h + at).cast());
                        _mm256_cmpeq_epi16(_mm256_max_epu16(v, floor), v)
                    };
                    let bytes = _mm256_packs_epi16(ge(0), ge(16));
                    _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0xD8>(bytes)) as u32
                };
                bits | u64::from(ge) << (32 * h)
            })
        })
    }

    /// Calls `f` with the numbers of the bits set, in order.
    #[inline(always)]
    fn for_each_bit(set: [u64; 4], mut f: impl FnMut(u8)) {
        for (w, mut bits) in set.into_iter().enumerate() {
            while bits != 0 {
                f((64 * w) as u8 + bits.trailing_zeros() as u8);
                bits &= bits - 1;
            }
        }
    }

    pub(super) fn relabel_costs(
        rows: &[[u32; 256]; 64],
        tots: &[u32; 64],
        k: usize,
        hist: &mut KlHistory,
        cost: &mut [[f64; 64]; 64],
    ) -> bool {
        let KlHistory { pb, rows: prev_rows, lanes } = hist;
        let n = lanes.extend_to(k, pb, prev_rows);
        if n == 0 {
            return false;
        }
        let mut syms = [RowSym::default(); 256];
        for i in 0..k {
            let fresh = score_ctx_bytes_loss::<10, true>(&rows[i], tots[i], None).0;
            cost[i][..k].fill(fresh + KL_RELABEL_MOVE_PENALTY);
            cost[i][i] = fresh;
            if tots[i] == 0 {
                continue;
            }
            let tot_f = tots[i] as f64;
            let scale = 1024.0 / tot_f;
            let lambda = tot_f / (1024.0 * core::f64::consts::LN_2);
            let present = present(&rows[i]);
            let mut active = 0usize;
            for_each_bit(present, |sym| {
                let cf = f64::from(rows[i][usize::from(sym)]);
                let af = (cf * scale).round().clamp(1.0, 1023.0);
                let log_af = rans::log2_u16(af as u16);
                syms[active] = RowSym { cf, log_af, add_cl: cf * log_af, af4: 4.0 * af, sym };
                active += 1;
            });
            if active <= 1 {
                continue;
            }
            let floor = min_deleted_freq(lambda);
            let tot_pb = tot_f * 10.0;
            let active_pen = (active as f64) * 0.05;
            for (group, slots) in lanes.groups.iter().zip(lanes.slots[..n].chunks(LANES)) {
                let mut gone = at_least(&group.max, floor);
                for (gone, present) in gone.iter_mut().zip(present) {
                    *gone &= !present;
                }
                let sums = group_sums(&syms[..active], gone, lambda, group);
                for (lane, &slot) in slots.iter().enumerate() {
                    let reuse = (tot_pb - sums.reuse_cl[lane]) * 0.125 + 1.0;
                    let (bits, bytes) = (sums.size[lane] >> 16, sums.size[lane] & 0xFFFF);
                    let patch = if bytes > 0 {
                        // Two edits or more, 4 bytes or more, may be gap-coded.
                        let est = 2 + if bytes >= 4 { bytes.min(bits.div_ceil(8)) } else { bytes };
                        (tot_pb - sums.patch_cl[lane] + lambda * (sums.delta4[lane] * 0.25)) * 0.125
                            + f64::from(est)
                            + active_pen
                    } else {
                        f64::INFINITY
                    };
                    let c = fresh.min(reuse).min(patch);
                    let j = usize::from(slot);
                    cost[i][j] = if i == j { c } else { c + KL_RELABEL_MOVE_PENALTY };
                }
            }
        }
        true
    }

    /// Prices the row `syms` against the tables of `group`. `gone` holds the symbols the row
    /// lacks and a table may be better off without.
    ///
    /// A table without a symbol of the row (`pf == 0`) needs no case of its own: `log2(pf)`
    /// is minus infinity, so the gain of the edit is infinite.
    fn group_sums(syms: &[RowSym], gone: [u64; 4], lambda: f64, group: &SlotGroup) -> GroupSums {
        // SAFETY: AVX2 is statically enabled for this build (cfg on the module). Every load
        // stays in one array: `LANES` elements of a row of `group`, or a table of 16 bytes.
        // The stores fill the fields of `sums`, `LANES` elements each.
        unsafe {
            let zero = _mm256_setzero_pd();
            let lambda4 = _mm256_set1_pd(lambda * 0.25);
            let table = |t: &[u8; 16]| {
                _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast()))
            };
            let (prices, bits, bytes) = (table(&EDIT_PRICE), table(&EDIT_BITS), table(&EDIT_BYTES));
            // Byte 2 takes the class, byte 3 `NO_CLASS`, and the others give zero.
            let index = _mm256_set1_epi32((NO_CLASS as i32) << 24 | 0x8080);

            // Price in bits and size of the edits that add `d / 4` to a frequency.
            let edits = |d0: __m256d, d1: __m256d| {
                // `d` is an integer below 2^13: its high half has the sign, the exponent and
                // every bit of the mantissa. One less there turns -2^e, coded as
                // `zz == 2^(e - 1) - 1`, into the exponent below. That makes the exponent
                // `0x400 + ilog2(zz)`, and 0 for `d == 0`, which never pays (class 0).
                let hi = _mm256_shuffle_ps::<0xDD>(_mm256_castpd_ps(d0), _mm256_castpd_ps(d1));
                let hi = _mm256_castps_si256(hi);
                let hi = _mm256_sub_epi32(hi, _mm256_srli_epi32::<31>(hi));
                let class = _mm256_or_si256(_mm256_srli_epi32::<4>(hi), index);
                let price = _mm256_shuffle_epi8(prices, class);
                let bits = _mm256_shuffle_epi8(bits, class);
                let bytes = _mm256_srli_epi32::<16>(_mm256_shuffle_epi8(bytes, class));
                (
                    _mm256_castsi256_pd(_mm256_unpacklo_epi32(_mm256_setzero_si256(), price)),
                    _mm256_castsi256_pd(_mm256_unpackhi_epi32(_mm256_setzero_si256(), price)),
                    _mm256_or_si256(bits, bytes),
                )
            };
            // The lanes of two masks, in the order `edits` gives the sizes.
            let both = |m0: __m256d, m1: __m256d| {
                let (m0, m1) = (_mm256_castpd_ps(m0), _mm256_castpd_ps(m1));
                _mm256_castps_si256(_mm256_shuffle_ps::<0xDD>(m0, m1))
            };

            let (mut reuse0, mut reuse1) = (zero, zero);
            let (mut patch0, mut patch1) = (zero, zero);
            let (mut delta0, mut delta1) = (zero, zero);
            let mut size = _mm256_setzero_si256();
            for e in syms {
                let log = group.log[usize::from(e.sym)].as_ptr();
                let freq4 = group.freq4[usize::from(e.sym)].as_ptr();
                let (log0, log1) = (_mm256_loadu_pd(log), _mm256_loadu_pd(log.add(4)));
                let (cf, log_af) = (_mm256_set1_pd(e.cf), _mm256_set1_pd(e.log_af));
                let (add_cl, af4) = (_mm256_set1_pd(e.add_cl), _mm256_set1_pd(e.af4));
                let d0 = _mm256_sub_pd(af4, _mm256_cvtps_pd(_mm_loadu_ps(freq4)));
                let d1 = _mm256_sub_pd(af4, _mm256_cvtps_pd(_mm_loadu_ps(freq4.add(4))));
                let (keep0, keep1) = (_mm256_mul_pd(cf, log0), _mm256_mul_pd(cf, log1));
                reuse0 = _mm256_add_pd(reuse0, keep0);
                reuse1 = _mm256_add_pd(reuse1, keep1);
                // cf * (log_af - log2(pf)) - lambda * (af - pf), without fused operations.
                let gain = |log: __m256d, d: __m256d| {
                    let saved = _mm256_mul_pd(cf, _mm256_sub_pd(log_af, log));
                    _mm256_sub_pd(saved, _mm256_mul_pd(lambda4, d))
                };
                let (price0, price1, sizes) = edits(d0, d1);
                let edit0 = _mm256_cmp_pd::<_CMP_GT_OQ>(gain(log0, d0), price0);
                let edit1 = _mm256_cmp_pd::<_CMP_GT_OQ>(gain(log1, d1), price1);
                patch0 = _mm256_add_pd(patch0, _mm256_blendv_pd(keep0, add_cl, edit0));
                patch1 = _mm256_add_pd(patch1, _mm256_blendv_pd(keep1, add_cl, edit1));
                delta0 = _mm256_add_pd(delta0, _mm256_and_pd(d0, edit0));
                delta1 = _mm256_add_pd(delta1, _mm256_and_pd(d1, edit1));
                size = _mm256_add_epi32(size, _mm256_and_si256(sizes, both(edit0, edit1)));
            }
            for_each_bit(gone, |sym| {
                let freq4 = group.freq4[usize::from(sym)].as_ptr();
                let pf0 = _mm256_cvtps_pd(_mm_loadu_ps(freq4));
                let pf1 = _mm256_cvtps_pd(_mm_loadu_ps(freq4.add(4)));
                let (d0, d1) = (_mm256_sub_pd(zero, pf0), _mm256_sub_pd(zero, pf1));
                let (price0, price1, sizes) = edits(d0, d1);
                let edit0 = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_mul_pd(lambda4, pf0), price0);
                let edit1 = _mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_mul_pd(lambda4, pf1), price1);
                delta0 = _mm256_add_pd(delta0, _mm256_and_pd(d0, edit0));
                delta1 = _mm256_add_pd(delta1, _mm256_and_pd(d1, edit1));
                size = _mm256_add_epi32(size, _mm256_and_si256(sizes, both(edit0, edit1)));
            });

            let mut sums = GroupSums {
                reuse_cl: [0.0; LANES],
                patch_cl: [0.0; LANES],
                delta4: [0.0; LANES],
                size: [0; LANES],
            };
            let store = |to: &mut [f64; LANES], v0: __m256d, v1: __m256d| {
                _mm256_storeu_pd(to.as_mut_ptr(), v0);
                _mm256_storeu_pd(to.as_mut_ptr().add(4), v1);
            };
            store(&mut sums.reuse_cl, reuse0, reuse1);
            store(&mut sums.patch_cl, patch0, patch1);
            store(&mut sums.delta4, delta0, delta1);
            // `both` and `edits` order the lanes 0 1 4 5 2 3 6 7.
            let size = _mm256_permute4x64_epi64::<0xD8>(size);
            _mm256_storeu_si256(sums.size.as_mut_ptr().cast(), size);
            sums
        }
    }
}

/// `kl_relabel_costs` slot by slot: for builds without AVX2, and the reference of the tests.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
fn relabel_costs_scalar(
    rows: &[[u32; 256]; 64],
    tots: &[u32; 64],
    k: usize,
    prev_pb: &[u8; 64],
    prev_rows: &[[u16; 256]; 64],
    cost: &mut [[f64; 64]; 64],
) -> bool {
    #[derive(Copy, Clone, Default)]
    struct PrevDel {
        sym: u8,
        del_bp: u8,
        pf: u16,
    }
    #[inline(always)]
    fn prev_del_bits(pf: u16, del_bp: u8) -> u8 {
        del_bp.min(if pf > 64 { 24 } else { 16 })
    }
    #[derive(Copy, Clone, Default)]
    struct RowNz {
        sym: u8,
        add_leg: u8,
        af: u16,
        cf: f64,
        log_af: f64,
        add_cl: f64,
        add_bp: f64,
    }

    let mut avail = [false; 64];
    for j in 0..k {
        avail[j] = prev_pb[j] == 10;
    }
    if !avail[..k].contains(&true) {
        return false;
    }

    let max_tot = tots[..k].iter().copied().max().unwrap_or(0);
    let max_lambda = (max_tot as f64) / (1024.0 * core::f64::consts::LN_2);
    let mut prev_del = [PrevDel::default(); 64 * 256];
    let mut prev_del_off = [0u16; 65];
    let mut n_del = 0usize;
    for j in 0..k {
        prev_del_off[j] = n_del as u16;
        if !avail[j] || max_tot == 0 {
            continue;
        }
        let start = n_del;
        for (s, &pf) in prev_rows[j].iter().enumerate() {
            if pf > 0 {
                let del_bp = (6 + rans::eg_bits(2 * u32::from(pf) - 2, 0)) as u8;
                let del_bits = prev_del_bits(pf, del_bp);
                if max_lambda * f64::from(pf) > f64::from(del_bits) {
                    prev_del[n_del] = PrevDel { sym: s as u8, del_bp, pf };
                    n_del += 1;
                }
            }
        }
        prev_del[start..n_del].sort_unstable_by(|a, b| {
            (u32::from(b.pf) * u32::from(prev_del_bits(a.pf, a.del_bp)))
                .cmp(&(u32::from(a.pf) * u32::from(prev_del_bits(b.pf, b.del_bp))))
        });
    }
    prev_del_off[k] = n_del as u16;

    let mut row_nz = [RowNz::default(); 256];
    for i in 0..k {
        let fresh = score_ctx_bytes_loss::<10, true>(&rows[i], tots[i], None).0;
        if tots[i] == 0 {
            for j in 0..k {
                cost[i][j] = if i == j { fresh } else { fresh + KL_RELABEL_MOVE_PENALTY };
            }
            continue;
        }
        let tot_f = tots[i] as f64;
        let scale = 1024.0 / tot_f;
        let lambda = tot_f / (1024.0 * core::f64::consts::LN_2);
        let mut active = 0usize;
        for (s, &c) in rows[i].iter().enumerate() {
            if c != 0 {
                let cf = f64::from(c);
                let approx_f = (cf * scale).round().clamp(1.0, 1023.0) as u32;
                let af = approx_f as u16;
                let log_af = rans::log2_u16(af);
                row_nz[active] = RowNz {
                    sym: s as u8,
                    add_leg: (2 + usize::from(af >= 64)) as u8,
                    af,
                    cf,
                    log_af,
                    add_cl: cf * log_af,
                    add_bp: 6.0 + rans::eg_bits(2 * approx_f - 1, 0) as f64,
                };
                active += 1;
            }
        }
        if active <= 1 {
            for j in 0..k {
                cost[i][j] = if i == j { fresh } else { fresh + KL_RELABEL_MOVE_PENALTY };
            }
            continue;
        }
        let tot_pb = tot_f * 10.0;
        let active_pen = (active as f64) * 0.05;
        for j in 0..k {
            let c = if !avail[j] {
                fresh
            } else {
                let mut can_reuse = true;
                let mut reuse_sum_cl = 0.0f64;
                let mut patch_sum_cl = 0.0f64;
                let mut patch_delta_sum = 0i32;
                let mut patch_edits = 0usize;
                let mut patch_legacy_bytes = 0usize;
                let mut patch_bits_acc = 0.0f64;
                let prev_row = &prev_rows[j];
                for e in &row_nz[..active] {
                    let pf = prev_row[usize::from(e.sym)];
                    if pf == 0 {
                        can_reuse = false;
                        patch_edits += 1;
                        patch_legacy_bytes += usize::from(e.add_leg);
                        patch_bits_acc += e.add_bp;
                        patch_sum_cl += e.add_cl;
                        patch_delta_sum += i32::from(e.af);
                    } else {
                        let lpf = rans::log2_u16(pf);
                        if can_reuse {
                            reuse_sum_cl += e.cf * lpf;
                        }
                        let d = i32::from(e.af) - i32::from(pf);
                        if d != 0 {
                            let margin = e.cf * (e.log_af - lpf) - lambda * (d as f64);
                            // eb_bits is at least gap_bits (6.0) + min eg_bits (1) = 7.0.
                            if margin > 7.0 {
                                let zz = u32::from(((d << 1) ^ (d >> 31)) as u16);
                                let eb_leg = 2 + usize::from(zz >= 128);
                                let eb_bp = 6.0 + rans::eg_bits(zz - 1, 0) as f64;
                                let eb_bits = eb_bp.min((eb_leg * 8) as f64);
                                if margin > eb_bits {
                                    patch_edits += 1;
                                    patch_legacy_bytes += eb_leg;
                                    patch_bits_acc += eb_bp;
                                    patch_sum_cl += e.add_cl;
                                    patch_delta_sum += d;
                                } else {
                                    patch_sum_cl += e.cf * lpf;
                                }
                            } else {
                                patch_sum_cl += e.cf * lpf;
                            }
                        } else {
                            patch_sum_cl += e.cf * lpf;
                        }
                    }
                }
                let del_slice = &prev_del[prev_del_off[j] as usize..prev_del_off[j + 1] as usize];
                for e in del_slice {
                    let lhs = lambda * f64::from(e.pf);
                    let rhs = f64::from(prev_del_bits(e.pf, e.del_bp));
                    if lhs <= rhs * (1.0 - 1e-12) {
                        break;
                    }
                    if rows[i][usize::from(e.sym)] == 0 && lhs > rhs {
                        patch_edits += 1;
                        patch_legacy_bytes += 2 + usize::from(e.pf > 64);
                        patch_bits_acc += f64::from(e.del_bp);
                        patch_delta_sum -= i32::from(e.pf);
                    }
                }
                let reuse = if can_reuse {
                    (tot_pb - reuse_sum_cl) * 0.125 + 1.0
                } else {
                    f64::INFINITY
                };
                let patch = if patch_edits > 0 {
                    let legacy_p_bytes = 2 + patch_legacy_bytes;
                    let bp_p_bytes = if patch_edits >= 2 {
                        2 + ((2.0 + (patch_bits_acc - 2.0).max(0.0)) * 0.125).ceil() as usize
                    } else {
                        usize::MAX
                    };
                    let est_p_bytes = legacy_p_bytes.min(bp_p_bytes);
                    (tot_pb - patch_sum_cl + lambda * (patch_delta_sum as f64)) * 0.125
                        + (est_p_bytes as f64)
                        + active_pen
                } else {
                    f64::INFINITY
                };
                fresh.min(reuse).min(patch)
            };
            cost[i][j] = if i == j { c } else { c + KL_RELABEL_MOVE_PENALTY };
        }
    }
    true
}

/// Exact minimum-cost assignment of an `n x n` matrix (`n <= 64`, finite costs) by the
/// Hungarian method with potentials (Kuhn-Munkres, shortest augmenting paths): `O(n^3)`,
/// stack arrays only. Writes `assign[i]` = column of row `i`. Ties go to the lowest column
/// index, so the result is deterministic.
pub(super) fn hungarian_min_assign(cost: &[[f64; 64]; 64], n: usize, assign: &mut [u8; 64]) {
    debug_assert!(n <= 64);
    // 1-based rows and columns; column 0 is the virtual root of each augmenting path.
    let mut u = [0.0f64; 65];
    let mut v = [0.0f64; 65];
    let mut row_of = [0usize; 65];
    let mut way = [0usize; 65];
    for i in 1..=n {
        row_of[0] = i;
        let mut j0 = 0usize;
        let mut minv = [f64::INFINITY; 65];
        let mut used = [false; 65];
        loop {
            used[j0] = true;
            let i0 = row_of[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            debug_assert!(j1 != 0, "hungarian_min_assign needs finite costs");
            for j in 0..=n {
                if used[j] {
                    u[row_of[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if row_of[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            row_of[j0] = row_of[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    for j in 1..=n {
        assign[row_of[j] - 1] = (j - 1) as u8;
    }
}

/// Whether the bijection `assign` beats the identity on `cost` by `KL_RELABEL_MIN_GAIN`.
pub(super) fn kl_relabel_beats_identity(cost: &[[f64; 64]; 64], k: usize, assign: &[u8; 64]) -> bool {
    let identity: f64 = (0..k).map(|i| cost[i][i]).sum();
    let best: f64 = (0..k).map(|i| cost[i][usize::from(assign[i])]).sum();
    best < identity - KL_RELABEL_MIN_GAIN
}

/// Renames the `k` clusters of `map` (same partition, new ids) so that each cluster lands
/// on the previous table slot it codes cheapest against, and moves `rows` with them. A
/// fresh context map is always sent whole (128 or 192 bytes), so ids do not change its
/// cost, and the encoder re-aggregates rows from the map, so scoring and coding see the
/// same relabeling. Keeps the identity unless the best bijection saves
/// `KL_RELABEL_MIN_GAIN` bytes. Returns whether it relabeled.
pub(super) fn relabel_kl_clusters(
    map: &mut [u8; 256],
    rows: &mut [[u32; 256]; 64],
    tots: &[u32; 64],
    k: usize,
    hist: &mut KlHistory,
) -> bool {
    let mut cost = [[0.0f64; 64]; 64];
    if !kl_relabel_costs(rows, tots, k, hist, &mut cost) {
        return false;
    }
    let mut max_gain = 0.0f64;
    for i in 0..k {
        let mut rmin = cost[i][0];
        for j in 1..k {
            if cost[i][j] < rmin {
                rmin = cost[i][j];
            }
        }
        max_gain += cost[i][i] - rmin;
    }
    if max_gain <= KL_RELABEL_MIN_GAIN - 1e-6 {
        return false;
    }
    let mut assign = [0u8; 64];
    hungarian_min_assign(&cost, k, &mut assign);
    if !kl_relabel_beats_identity(&cost, k, &assign) {
        return false;
    }
    let mut visited = [false; 64];
    for start in 0..k {
        let dst0 = usize::from(assign[start]);
        if visited[start] || dst0 == start {
            visited[start] = true;
            continue;
        }
        let mut tmp = rows[start];
        let mut cur = start;
        loop {
            visited[cur] = true;
            let next = usize::from(assign[cur]);
            core::mem::swap(&mut tmp, &mut rows[next]);
            cur = next;
            if cur == start {
                break;
            }
        }
    }
    for m in map.iter_mut() {
        // Map entries are below k after kl_means_prepared.
        *m = assign[usize::from(*m)];
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 32) % u64::from(n)) as u32
        }

        /// Counts from 1 to `max` for about `n` symbols, or for all 256.
        fn row(&mut self, n: u32, max: u32) -> [u32; 256] {
            core::array::from_fn(|_| if self.below(256) < n { 1 + self.below(max) } else { 0 })
        }

        /// `row` with about `n` counts changed, some of them from zero or to zero.
        fn near(&mut self, row: &[u32; 256], n: u32) -> [u32; 256] {
            let share = row.iter().sum::<u32>() / 1024 + 1;
            row.map(|c| match self.below(256) {
                x if x >= n => c,
                x if x % 4 == 0 => 0,
                x if x % 4 == 1 => c / 2,
                _ => c + share * (1 + self.below(9)),
            })
        }
    }

    fn table(row: &[u32; 256]) -> [u16; 256] {
        let mut freqs = [0; 256];
        rans::normalize_freqs::<10>(row, &mut freqs);
        freqs
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn relabel_costs_are_the_scalar_ones_bit_for_bit() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        // One history for all: its tables change, and `k` grows and shrinks in between.
        let mut hist = KlHistory::new();
        for trial in 0..16 {
            // From counts too small to pay for an edit to counts that pay for every one.
            let max = [3, 60, 1500, 60_000][trial % 4];
            let mut rows = Box::new([[0u32; 256]; 64]);
            for (i, row) in rows.iter_mut().enumerate() {
                *row = match i % 8 {
                    0 if i % 16 == 0 => [0; 256],
                    0 => rng.row(256, 1),
                    1 => core::array::from_fn(|s| if s == i { max } else { 0 }),
                    2 => core::array::from_fn(|s| u32::from(s % 128 == i) * (1 + rng.below(max))),
                    3 | 4 => rng.row(256, max),
                    5 => rng.row(90, max),
                    6 => rng.row(12, max),
                    _ => {
                        let mut row = rng.row(200, 4);
                        row[i] = 100 * max;
                        row
                    }
                };
            }
            let tots: [u32; 64] = core::array::from_fn(|i| rows[i].iter().sum());

            let mut pb = [10u8; 64];
            let mut prev = Box::new([[0u16; 256]; 64]);
            for j in 0..64 {
                prev[j] = match (j + trial) % 13 {
                    // The table of the row itself or of a neighbor, as it is or after a few
                    // changes, which are worth a patch.
                    0 => table(&rows[j]),
                    1 => table(&rows[j ^ 1]),
                    2 | 3 => table(&rng.near(&rows[j], 6)),
                    4 | 5 => table(&rng.near(&rows[j], 30)),
                    6 => table(&rng.near(&rows[j ^ 1], 15)),
                    7 => table(&rng.near(&rows[j], 100)),
                    // Tables of no row.
                    8 => table(&rng.row(256, 1000)),
                    9 => table(&rng.row(30, 50)),
                    10 => core::array::from_fn(|s| if s == j { 1024 } else { 0 }),
                    11 => core::array::from_fn(|s| if s == 9 { 1023 } else { u16::from(s == j) }),
                    _ => core::array::from_fn(|s| match s {
                        3 => 1,
                        60 => 64,
                        61 => 65,
                        62 => 128,
                        63 => 129,
                        200 => 637,
                        _ => 0,
                    }),
                };
                if (j * 3 + trial) % 11 == 4 {
                    pb[j] = [0, 11, 12][j % 3];
                }
            }
            hist.set(&pb, &prev);

            for k in [5, 64, 1, 17, 2, 31, 8, 3, 9, 16, 33, 4] {
                let mut want = [[f64::NAN; 64]; 64];
                let mut got = want;
                let any = relabel_costs_scalar(&rows, &tots, k, &pb, &prev, &mut want);
                assert_eq!(kl_relabel_costs(&rows, &tots, k, &mut hist, &mut got), any);
                for (i, j) in (0..64).flat_map(|i| (0..64).map(move |j| (i, j))) {
                    assert_eq!(
                        got[i][j].to_bits(),
                        want[i][j].to_bits(),
                        "trial {trial}, k {k}, row {i}, slot {j}: {} for {}",
                        got[i][j],
                        want[i][j]
                    );
                }
            }
        }
    }

    #[test]
    fn workers_code_chunks_as_if_alone() {
        // Three blocks or more. The first ones are coded after a price update of their own.
        let chunks: Vec<Vec<u8>> = (0..3)
            .map(|i| {
                let mut rng = Rng(0xABCD + i);
                let mut prev = 0u32;
                (0..330_000u32)
                    .map(|at| {
                        let kind = prev * (3 + 4 * (at / 165_000) + i as u32) % 61;
                        prev = (kind * 4 + rng.below(40) * rng.below(2)) & 0xFF;
                        prev as u8
                    })
                    .collect()
            })
            .collect();
        for level in [6, 9] {
            let opt_blk = 128 << 10;
            let opts = ChunkOpts { level, allow_replay: false, bcj: false, opt_blk };
            let code = |chunk: &[u8], state: &mut WorkerEncState| {
                let mut out = Vec::new();
                compress_chunk(chunk, opts, &mut out, state, &mut Vec::new());
                out
            };
            let alone: Vec<Vec<u8>> =
                chunks.iter().map(|c| code(c, &mut WorkerEncState::for_level(level))).collect();
            std::thread::scope(|scope| {
                for t in 0..chunks.len() {
                    let (chunks, alone) = (&chunks, &alone);
                    scope.spawn(move || {
                        let mut state = WorkerEncState::for_level(level);
                        for i in [t, (t + 1) % 3, t] {
                            let same = code(&chunks[i], &mut state) == alone[i];
                            assert!(same, "level {level}, chunk {i}");
                        }
                    });
                }
            });
        }
    }

    /// The clustering this module replaced, as it was, up to the relabeling.
    #[allow(clippy::collapsible_if, clippy::needless_range_loop)]
    mod reference {
        use super::*;

        pub(super) fn prepare_kl_rows(
            cnt256: &[[u32; 256]; 256],
            prev_tot: &[u32; 256],
            nz_sym: &mut [u8; 65536],
            nz_off: &mut [u32; 257],
            order: &mut [usize; 256],
        ) -> usize {
            let mut n_nz = 0usize;
            let mut n_active = 0usize;
            for p in 0..256 {
                nz_off[p] = n_nz as u32;
                if prev_tot[p] != 0 {
                    order[n_active] = p;
                    n_active += 1;
                    for (sym, &c) in cnt256[p].iter().enumerate() {
                        if c != 0 {
                            nz_sym[n_nz] = sym as u8;
                            n_nz += 1;
                        }
                    }
                }
            }
            nz_off[256] = n_nz as u32;
            order[..n_active].sort_unstable_by(|&a, &b| prev_tot[b].cmp(&prev_tot[a]).then(a.cmp(&b)));
            n_active
        }

        #[inline]
        fn fill_kl_col(cnt_row: &[u32; 256], tot: u32, col: usize, log_q: &mut [[f32; 64]; 256]) {
            // -log2(1e-4) in bits; avoids calling log2 on zero entries inside the inner loop.
            const NEG_LOG2_EPS: f64 = 13.287_712_379_549_449;
            let log_denom = (f64::from(tot) + 256e-4).log2();
            let zero_v = (log_denom + NEG_LOG2_EPS) as f32;
            for (s, &c) in cnt_row.iter().enumerate() {
                log_q[s][col] = if c == 0 {
                    zero_v
                } else {
                    let lc = if c <= 4096 { log2_u16(c as u16) } else { f64::from(c).log2() };
                    (log_denom - lc) as f32
                };
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn assign_kl_rows<const K: usize>(
            cnt256: &[[u32; 256]; 256],
            active: &[usize],
            nz_sym: &[u8; 65536],
            nz_off: &[u32; 257],
            log_q: &[[f32; 64]; 256],
            ctot: Option<&[u32; 64]>,
            map: &mut [u8; 256],
        ) -> bool {
            let mut changed = false;
            for &p in active {
                let nz = &nz_sym[nz_off[p] as usize..nz_off[p + 1] as usize];
                let row = &cnt256[p];
                let mut scores = [0.0f32; K];
                for &sym in nz {
                    let cf = row[sym as usize] as f32;
                    let q = &log_q[sym as usize][..K];
                    for c in 0..K {
                        scores[c] += cf * q[c];
                    }
                }
                if let Some(ct) = ctot {
                    let mut best_c = map[p] as usize;
                    let mut best_loss = scores[best_c];
                    for c in 0..K {
                        if ct[c] != 0 && scores[c] < best_loss {
                            best_loss = scores[c];
                            best_c = c;
                        }
                    }
                    if best_c != map[p] as usize {
                        map[p] = best_c as u8;
                        changed = true;
                    }
                } else {
                    let mut best_c = 0usize;
                    let mut best_loss = scores[0];
                    for c in 1..K {
                        if scores[c] < best_loss {
                            best_loss = scores[c];
                            best_c = c;
                        }
                    }
                    map[p] = best_c as u8;
                }
            }
            changed
        }

        #[allow(clippy::too_many_arguments)]
        fn assign_kl_rows_dyn(
            cnt256: &[[u32; 256]; 256],
            active: &[usize],
            nz_sym: &[u8; 65536],
            nz_off: &[u32; 257],
            k: usize,
            log_q: &[[f32; 64]; 256],
            ctot: Option<&[u32; 64]>,
            map: &mut [u8; 256],
        ) -> bool {
            let mut changed = false;
            for &p in active {
                let nz = &nz_sym[nz_off[p] as usize..nz_off[p + 1] as usize];
                let row = &cnt256[p];
                let mut scores = [0.0f32; 64];
                for &sym in nz {
                    let cf = row[sym as usize] as f32;
                    let q = &log_q[sym as usize][..k];
                    for c in 0..k {
                        scores[c] += cf * q[c];
                    }
                }
                if let Some(ct) = ctot {
                    let mut best_c = map[p] as usize;
                    let mut best_loss = scores[best_c];
                    for c in 0..k {
                        if ct[c] != 0 && scores[c] < best_loss {
                            best_loss = scores[c];
                            best_c = c;
                        }
                    }
                    if best_c != map[p] as usize {
                        map[p] = best_c as u8;
                        changed = true;
                    }
                } else {
                    let mut best_c = 0usize;
                    let mut best_loss = scores[0];
                    for c in 1..k {
                        if scores[c] < best_loss {
                            best_loss = scores[c];
                            best_c = c;
                        }
                    }
                    map[p] = best_c as u8;
                }
            }
            changed
        }

        #[allow(clippy::too_many_arguments)]
        #[inline]
        fn dispatch_assign_kl(
            cnt256: &[[u32; 256]; 256],
            active: &[usize],
            nz_sym: &[u8; 65536],
            nz_off: &[u32; 257],
            k: usize,
            log_q: &[[f32; 64]; 256],
            ctot: Option<&[u32; 64]>,
            map: &mut [u8; 256],
        ) -> bool {
            match k {
                4 => assign_kl_rows::<4>(cnt256, active, nz_sym, nz_off, log_q, ctot, map),
                8 => assign_kl_rows::<8>(cnt256, active, nz_sym, nz_off, log_q, ctot, map),
                16 => assign_kl_rows::<16>(cnt256, active, nz_sym, nz_off, log_q, ctot, map),
                32 => assign_kl_rows::<32>(cnt256, active, nz_sym, nz_off, log_q, ctot, map),
                64 => assign_kl_rows::<64>(cnt256, active, nz_sym, nz_off, log_q, ctot, map),
                _ => assign_kl_rows_dyn(cnt256, active, nz_sym, nz_off, k, log_q, ctot, map),
            }
        }

        #[allow(clippy::too_many_arguments)]
        pub(super) fn kl_means(
            cnt256: &[[u32; 256]; 256],
            prev_tot: &[u32; 256],
            active: &[usize],
            nz_sym: &[u8; 65536],
            nz_off: &[u32; 257],
            k: usize,
            max_iters: usize,
            init_map: Option<&[u8; 256]>,
            ccnt: &mut [[u32; 256]; 64],
        ) -> ([u8; 256], [u32; 64]) {
            let log_q = &mut *Box::new([[0.0f32; 64]; 256]);
            let mut map = [0u8; 256];
            if let Some(im) = init_map {
                for p in 0..256 {
                    let v = im[p] as usize;
                    map[p] = if v < k { v as u8 } else { (v % k) as u8 };
                }
            } else {
                let used_k = k.min(active.len());
                for (c, &seed_p) in active[..used_k].iter().enumerate() {
                    map[seed_p] = c as u8;
                    fill_kl_col(&cnt256[seed_p], prev_tot[seed_p], c, log_q);
                }
                dispatch_assign_kl(cnt256, &active[used_k..], nz_sym, nz_off, used_k, log_q, None, &mut map);
            }

            let mut ctot = [0u32; 64];
            let mut converged = false;
            for _ in 0..max_iters {
                for row in &mut ccnt[..k] {
                    row.fill(0);
                }
                ctot[..k].fill(0);
                let mut members = [0usize; 64];
                for &p in active {
                    let c = map[p] as usize;
                    members[c] += 1;
                    ctot[c] += prev_tot[p];
                    let nz = &nz_sym[nz_off[p] as usize..nz_off[p + 1] as usize];
                    let src = &cnt256[p];
                    let dst = &mut ccnt[c];
                    for &sym in nz {
                        dst[sym as usize] += src[sym as usize];
                    }
                }
                if active.len() >= k {
                    for c in 0..k {
                        if members[c] == 0 {
                            if let Some(&donor_p) = active.iter().find(|&&p| members[map[p] as usize] > 1) {
                                let old_c = map[donor_p] as usize;
                                members[old_c] -= 1;
                                ctot[old_c] -= prev_tot[donor_p];
                                let nz = &nz_sym[nz_off[donor_p] as usize..nz_off[donor_p + 1] as usize];
                                let src = &cnt256[donor_p];
                                for &sym in nz {
                                    let s = sym as usize;
                                    let cnt = src[s];
                                    ccnt[old_c][s] -= cnt;
                                    ccnt[c][s] += cnt;
                                }
                                map[donor_p] = c as u8;
                                members[c] = 1;
                                ctot[c] = prev_tot[donor_p];
                            }
                        }
                    }
                }
                for c in 0..k {
                    if ctot[c] == 0 {
                        for s in 0..256 {
                            log_q[s][c] = 1e6f32;
                        }
                    } else {
                        fill_kl_col(&ccnt[c], ctot[c], c, log_q);
                    }
                }
                if !dispatch_assign_kl(cnt256, active, nz_sym, nz_off, k, log_q, Some(&ctot), &mut map) {
                    converged = true;
                    break;
                }
            }
            if !converged {
                for row in &mut ccnt[..k] {
                    row.fill(0);
                }
                ctot[..k].fill(0);
                for &p in active {
                    let c = map[p] as usize;
                    ctot[c] += prev_tot[p];
                    let nz = &nz_sym[nz_off[p] as usize..nz_off[p + 1] as usize];
                    let src = &cnt256[p];
                    let dst = &mut ccnt[c];
                    for &sym in nz {
                        dst[sym as usize] += src[sym as usize];
                    }
                }
            }
            (map, ctot)
        }
    }

    /// Runs both clusterings on the same rows and compares the lists, the maps, the counts of
    /// the clusters and their totals. Returns the map before the relabeling.
    fn check_clustering(
        cnt: &[[u32; 256]; 256],
        k: usize,
        max_iters: usize,
        init: Option<&[u8; 256]>,
        work: &mut KlWork,
        name: &str,
    ) -> [u8; 256] {
        let tot: [u32; 256] = core::array::from_fn(|p| cnt[p].iter().sum());
        let (mut nz_sym, mut want_sym) = (Box::new([0u8; 65536]), Box::new([0u8; 65536]));
        let (mut nz_off, mut want_off) = ([0u32; 257], [0u32; 257]);
        let (mut order, mut want_order) = ([0usize; 256], [0usize; 256]);
        let n = prepare_kl_rows(cnt, &tot, &mut nz_sym, &mut nz_off, &mut order);
        let want_n =
            reference::prepare_kl_rows(cnt, &tot, &mut want_sym, &mut want_off, &mut want_order);
        assert_eq!((n, nz_off, order), (want_n, want_off, want_order), "{name}");
        let listed = nz_off[256] as usize;
        assert!(nz_sym[..listed] == want_sym[..listed], "{name}: symbol lists");
        if n == 0 {
            let mut map = [1; 256];
            kl_means_prepared(
                cnt, &tot, &[], &nz_sym, &nz_off, k, max_iters, init, None,
                &mut boxed_zero_2d_u32::<64>(), work, &mut map,
            );
            assert_eq!(map, [0; 256], "{name}");
            return map;
        }

        // Left over from another block.
        let mut want_rows = Box::new([[7u32; 256]; 64]);
        let (want, want_tots) = reference::kl_means(
            cnt, &tot, &order[..n], &nz_sym, &nz_off, k, max_iters, init, &mut want_rows,
        );
        let mut alone = [0u8; 256];
        kl_means_prepared(
            cnt, &tot, &order[..n], &nz_sym, &nz_off, k, max_iters, init, None,
            &mut Box::new([[9u32; 256]; 64]), work, &mut alone,
        );
        assert!(alone == want, "{name}: {alone:?} for {want:?}");

        // With tables, both are relabeled: the counts have to be right for that.
        let mut rng = Rng(k as u64 + 77);
        let pb = [10u8; 64];
        let tables: Box<[[u16; 256]; 64]> = Box::new(core::array::from_fn(|j| {
            let row = &want_rows[(j * 5 + 3) % k];
            if row.iter().all(|&c| c == 0) { [4; 256] } else { table(&rng.near(row, 20)) }
        }));
        let mut want_map = want;
        let mut hist = KlHistory::of(&pb, &tables);
        relabel_kl_clusters(&mut want_map, &mut want_rows, &want_tots, k, &mut hist);
        let mut rows = Box::new([[9u32; 256]; 64]);
        let mut map = [0u8; 256];
        kl_means_prepared(
            cnt, &tot, &order[..n], &nz_sym, &nz_off, k, max_iters, init, Some((&pb, &tables)),
            &mut rows, work, &mut map,
        );
        assert!(map == want_map, "{name}: relabeled {map:?} for {want_map:?}");
        assert!(rows[..k] == want_rows[..k], "{name}: counts of the clusters");
        want
    }

    #[test]
    fn clusterings_are_the_reference_ones() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        type Rows = Box<[[u32; 256]; 256]>;
        let mut sets: Vec<(&str, Rows)> = vec![("empty", boxed_zero_2d_u32::<256>())];
        let mut add = |name, row: &mut dyn FnMut(usize) -> [u32; 256]| {
            let mut rows = boxed_zero_2d_u32::<256>();
            for (p, out) in rows.iter_mut().enumerate() {
                *out = row(p);
            }
            sets.push((name, rows));
        };
        add("sparse", &mut |_| rng.row(6, 9));
        add("dense", &mut |_| rng.row(256, 300));
        add("large counts", &mut |p| rng.row(1 + p as u32, 70_000));
        add("one symbol each", &mut |p| core::array::from_fn(|s| 50 * u32::from(s == p % 90)));
        add("the last symbol only", &mut |_| core::array::from_fn(|s| u32::from(s == 255)));
        add("equal rows", &mut |_| core::array::from_fn(|s| (s % 7) as u32));
        // Rows and their multiples tie, or miss a tie by the rounding.
        add("ties", &mut |p| core::array::from_fn(|s| u32::from((s + p) % 4 == 0) * (1 + p as u32 % 3)));
        add("few rows", &mut |p| if p % 50 == 7 { rng.row(40, 30) } else { [0; 256] });
        add("one row", &mut |p| if p == 200 { rng.row(40, 30) } else { [0; 256] });
        for (name, noise) in [("clear kinds", 2), ("vague kinds", 40)] {
            let kinds: Vec<_> = (0..20).map(|_| rng.row(70, 40)).collect();
            add(name, &mut |p| rng.near(&kinds[p * 7 % 20], noise));
        }

        // One scratch for all: nothing of a clustering may reach the next.
        let mut work = KlWork::new();
        for (i, (name, cnt)) in sets.iter().enumerate() {
            // The `k` in use for every set, and one other for each: all group counts.
            let odd = [2, 7, 47, 40, 9, 3, 23, 33, 17, 31, 56, 57][i];
            for k in [4, 8, 16, 32, 64, odd] {
                for max_iters in [6, 1, 0] {
                    let name = format!("{name}, k {k}, {max_iters} rounds");
                    let cold = check_clustering(cnt, k, max_iters, None, &mut work, &name);
                    if max_iters != 6 {
                        continue;
                    }
                    // A close map, one that leaves clusters empty, one for a larger `k`.
                    let mut near = cold;
                    near.iter_mut().step_by(9).for_each(|c| *c = rng.below(k as u32) as u8);
                    let few = core::array::from_fn(|p| (p % 3) as u8 % k as u8);
                    let wide = core::array::from_fn(|p| p as u8);
                    for init in [&near, &few, &wide] {
                        let name = format!("{name}, warm");
                        check_clustering(cnt, k, max_iters, Some(init), &mut work, &name);
                    }
                }
            }
        }
    }
}
