// SPDX-License-Identifier: BSD-3-Clause
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 *
 */

/**
 * @file zxc_huffman.c
 * @brief Canonical, length-limited Huffman codec in the PivCo layout (SPL
 *        entropy sections, wire values enc 2/3).
 *
 * Covers the whole entropy pipeline for SPL literal sections (level >= 6)
 * and level-7 token sections:
 *  - boundary package-merge -> optimal length-limited code lengths
 *    (<= ZXC_HUF_MAX_CODE_LEN_DENSITY at level 6, <= _ULTRA at level 7);
 *  - 128-byte packed lengths header (4-bit nibbles) pack/unpack + validation;
 *  - exact section sizing for the encoder's space-speed selection
 *    (zxc_huf_calc_size returns SIZE_MAX for unencodable candidates);
 *  - PivCo section encode/decode: the code is classical canonical Huffman,
 *    only the bit LAYOUT differs -- bits are grouped by tree level into
 *    per-node branch runs (see the section banner below and FORMAT.md
 *    section 5.2.1), so decoding runs data-parallel list merges
 *    (NEON TBL / SSSE3 pshufb / AVX-512-VBMI2 vpexpandb kernels, plus flat
 *    subtree unpacking and a leaf-pair fast path) instead of a serial
 *    bit chain.
 *
 * Public declarations live in zxc_internal.h; the shuffle-index tables live
 * in zxc_pivco_tables.c (single TU, shared by all variants); the rest is
 * private to this translation unit.
 */

// Function Multi-Versioning Support
// With ZXC_FUNCTION_SUFFIX defined (e.g. _avx2), each variant TU gets its own
// copy under a unique symbol, which the runtime dispatcher routes to. The
// defines precede zxc_internal.h so the header's prototypes take the same
// suffix as the definitions below.
#ifdef ZXC_FUNCTION_SUFFIX
#define ZXC_CAT_IMPL(x, y) x##y
#define ZXC_CAT(x, y) ZXC_CAT_IMPL(x, y)
#define zxc_huf_build_code_lengths ZXC_CAT(zxc_huf_build_code_lengths, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_pack_lengths ZXC_CAT(zxc_huf_pack_lengths, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_unpack_lengths ZXC_CAT(zxc_huf_unpack_lengths, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_calc_size ZXC_CAT(zxc_huf_calc_size, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_calc_size_dict ZXC_CAT(zxc_huf_calc_size_dict, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_encode_section ZXC_CAT(zxc_huf_encode_section, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_encode_section_dict ZXC_CAT(zxc_huf_encode_section_dict, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_decode_section ZXC_CAT(zxc_huf_decode_section, ZXC_FUNCTION_SUFFIX)
#define zxc_huf_decode_section_dict ZXC_CAT(zxc_huf_decode_section_dict, ZXC_FUNCTION_SUFFIX)
#endif

#include "../../include/zxc_error.h"
#include "zxc_internal.h"
#include "zxc_pivco_tables.h"

// SIMD variants drop the roles bound to _default; the primary copy keeps all.
#if !defined(ZXC_VARIANT_PRIMARY) && defined(ZXC_ENCODER_DEFAULT)
#define ZXC_HUF_NO_ENCODER
#endif
#if !defined(ZXC_VARIANT_PRIMARY) && defined(ZXC_ENTROPY_DECODER_DEFAULT)
#define ZXC_HUF_NO_DECODER
#endif
#if !defined(ZXC_VARIANT_PRIMARY) && defined(ZXC_NO_DICT)
#define ZXC_HUF_NO_DICT_SECTIONS
#endif

// ===========================================================================
// Length-limited Huffman: boundary package-merge
// ===========================================================================
//
// Builds optimal length-limited Huffman code lengths (max length
// ZXC_HUF_MAX_CODE_LEN_ULTRA) on 256-symbol alphabets. Each level merges the N
// leaves with the paired packages of the level below, by weight. Selecting the
// cheapest 2N - 2 items of the top level gives the appearance count of each
// leaf, which is its code length.
//
// Both inputs of a merge are sorted, so any cheapest-items prefix of a level is
// a prefix of the leaves plus a prefix of the packages: the trace-back needs one
// package count per prefix, no item links. Levels do not depend on the cap, so
// one build serves every cap up to its own.

#ifndef ZXC_HUF_NO_ENCODER
typedef zxc_huf_pm_leaf_t pm_leaf_t;

typedef zxc_huf_pm_ws_t pm_ws_t;

/**
 * @brief Sort `pm_leaf_t` array by ascending weight, ties broken by ascending symbol.
 *
 * Bucket sort on `floor(log2(weight))` (32 buckets), with insertion sort
 * inside each bucket. Replaces a libc `qsort` call: the comparator's
 * indirect call dominated, and frequency distributions cluster naturally
 * across ~10-14 magnitude buckets, so intra-bucket lists stay short and
 * insertion sort is branch-friendly. Deterministic tie-break on `sym` is
 * applied inside the insertion sort.
 *
 * Precondition: all weights are > 0 (zero-frequency symbols are filtered
 * by the caller before this runs).
 *
 * @param[in,out] leaves  Leaf array, sorted in place (ascending weight, then
 *                        ascending @c sym on ties).
 * @param[in]     n       Number of leaves; @c n < 2 is effectively a no-op.
 */
static void pm_leaves_sort(pm_leaf_t* RESTRICT leaves, const int n) {
    // One bucket per possible value of floor(log2(weight)) for a 32-bit
    // weight, i.e. 32 buckets.
    enum { NUM_BUCKETS = 32 };
    int count[NUM_BUCKETS];
    int offset[NUM_BUCKETS + 1]; /* +1 sentinel = n, avoids end-of-bucket branch. */
    uint8_t bucket_of[ZXC_HUF_NUM_SYMBOLS];
    pm_leaf_t tmp[ZXC_HUF_NUM_SYMBOLS];

    ZXC_MEMSET(count, 0, sizeof(count));
    for (int i = 0; i < n; i++) {
        const unsigned b = zxc_log2_u32(leaves[i].w);
        bucket_of[i] = (uint8_t)b;
        count[b]++;
    }

    int acc = 0;
    for (int b = 0; b < NUM_BUCKETS; b++) {
        offset[b] = acc;
        acc += count[b];
    }
    offset[NUM_BUCKETS] = n;

    int pos[NUM_BUCKETS];
    ZXC_MEMCPY(pos, offset, sizeof(pos));
    for (int i = 0; i < n; i++) {
        tmp[pos[bucket_of[i]]++] = leaves[i];
    }

    for (int b = 0; b < NUM_BUCKETS; b++) {
        if (count[b] < 2) continue;
        const int s = offset[b];
        const int e = offset[b + 1];
        for (int i = s + 1; i < e; i++) {
            const pm_leaf_t key = tmp[i];
            int j = i - 1;
            while (j >= s && (tmp[j].w > key.w || (tmp[j].w == key.w && tmp[j].sym > key.sym))) {
                tmp[j + 1] = tmp[j];
                j--;
            }
            tmp[j + 1] = key;
        }
    }

    ZXC_MEMCPY(leaves, tmp, (size_t)n * sizeof(pm_leaf_t));
}

/** @brief Collects the live symbols of @p freq, sorted (see ::pm_leaves_sort). */
static int pm_leaves_collect(const uint32_t* RESTRICT freq, pm_leaf_t* RESTRICT leaves) {
    int n = 0;
    for (int i = 0; i < ZXC_HUF_NUM_SYMBOLS; i++) {
        if (freq[i] == 0) continue;
        leaves[n].w = freq[i];
        leaves[n].sym = (int16_t)i;
        n++;
    }
    pm_leaves_sort(leaves, n);
    return n;
}

/**
 * @brief Package-merge levels 0 to @p levels - 1, kept as package counts.
 *
 * Ties go to the leaf. The merge has no data-dependent branch: UINT32_MAX ends
 * the leaves and, as a pair sum, the packages.
 *
 * @param[out] ws     Receives @c packs and @c count.
 * @param[in]  leaves Live symbols, ascending.
 * @param[in]  n      Number of leaves, >= 2.
 * @param[in]  levels Levels to build: the largest cap ::pm_lengths will ask for.
 */
static void pm_levels(pm_ws_t* RESTRICT ws, const pm_leaf_t* RESTRICT leaves, const int n,
                      const int levels) {
    uint32_t* const lw = ws->w[0];
    uint32_t* prev = ws->w[1];
    uint32_t* cur = ws->w[2];
    for (int i = 0; i < n; i++) lw[i] = prev[i] = leaves[i].w;
    lw[n] = UINT32_MAX;
    ZXC_MEMSET(ws->packs[0], 0, sizeof(ws->packs[0]));
    ws->count[0] = n;

    for (int k = 1; k < levels; k++) {
        const int n_packs = ws->count[k - 1] / 2;
        const int n_items = n + n_packs;
        uint16_t* const packs = ws->packs[k];
        prev[2 * n_packs] = UINT32_MAX;
        prev[2 * n_packs + 1] = 0;
        int li = 0;
        packs[0] = 0;
        for (int i = 0; i < n_items; i++) {
            const uint32_t wl = lw[li];
            const uint32_t* const pair = prev + 2 * (i - li);
            const uint32_t wp = pair[0] + pair[1];
            const int leaf = wl <= wp;
            cur[i] = leaf ? wl : wp;
            li += leaf;
            packs[i + 1] = (uint16_t)(i + 1 - li);
        }
        ws->count[k] = n_items;
        uint32_t* const tmp = prev;
        prev = cur;
        cur = tmp;
    }
}

/** @brief Code lengths capped at @p cap, traced back through ::pm_levels' output. */
static void pm_lengths(const pm_ws_t* RESTRICT ws, const pm_leaf_t* RESTRICT leaves, const int n,
                       const int cap, uint8_t* RESTRICT code_len) {
    uint8_t ends[ZXC_HUF_NUM_SYMBOLS + 1] = {0}; /* levels whose leaf prefix is this long */
    int take = 2 * n - 2;
    if (take > ws->count[cap - 1]) take = ws->count[cap - 1];
    for (int k = cap - 1; k >= 0; k--) {
        const int n_packs = ws->packs[k][take];
        ends[take - n_packs]++;
        take = 2 * n_packs;
    }
    ZXC_MEMSET(code_len, 0, ZXC_HUF_NUM_SYMBOLS);
    uint8_t len = 0;
    for (int i = n - 1; i >= 0; i--) {
        len = (uint8_t)(len + ends[i + 1]);
        code_len[leaves[i].sym] = len;
    }
}

/**
 * @brief Build length-limited canonical Huffman code lengths.
 *
 * Runs package-merge capped at @p max_code_len. Symbols with `freq[i] == 0` get
 * `code_len[i] == 0`; every other symbol receives a length in
 * `[1, max_code_len]`. The single-present-symbol case is handled as a
 * degenerate code of length 1.
 */
int zxc_huf_build_code_lengths(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                               void* RESTRICT scratch, const int max_code_len) {
    pm_leaf_t leaves[ZXC_HUF_NUM_SYMBOLS];
    const int n = pm_leaves_collect(freq, leaves);
    if (UNLIKELY(n == 0)) return ZXC_ERROR_CORRUPT_DATA;
    if (n == 1) {
        ZXC_MEMSET(code_len, 0, ZXC_HUF_NUM_SYMBOLS);
        code_len[leaves[0].sym] = 1;
        return ZXC_OK;
    }

    // Callers pass max_code_len >= 8, and n <= 256 <= 2^max_code_len, so the
    // length limit is always feasible (a full 8-bit code covers all 256 symbols).
    pm_ws_t* const ws = scratch ? (pm_ws_t*)scratch : (pm_ws_t*)ZXC_MALLOC(sizeof(*ws));
    if (UNLIKELY(!ws)) return ZXC_ERROR_MEMORY;
    pm_levels(ws, leaves, n, max_code_len);
    pm_lengths(ws, leaves, n, max_code_len, code_len);
    if (!scratch) ZXC_FREE(ws);
    return ZXC_OK;
}

// ===========================================================================
// Encoder-side joint flat/length nudge (idea: pivco-huffman issue #20)
// ===========================================================================
//
// Package-merge minimizes bits alone; the PivCo decoder's cost also depends on
// the SHAPE of the length histogram (pass count = max_depth + 1, and maximal
// complete subtrees collapse into single unpacks -- see the decode section).
// The functions below reshape the class counts toward power-of-two boundaries
// and shallower caps under an adoption guard, trading a bounded ratio loss for
// fewer modeled decode level-touches.
//
// Everything is exact integer arithmetic on the canonical code space. With
// leaves assigned in (length, symbol) ascending order -- the canonical rule of
// zxc_pivco_tree_build -- the depth-l leaves occupy one contiguous ALIGNED run
// [S_{l-1}, S_l) of the code space at 2^-11 slot granularity, where
// S_l = sum_{j<=l} bl_count[j] << (11-j) (each prior term is divisible by
// 2^(12-l), so runs start on even slot boundaries). The maximal dyadic (buddy)
// blocks of each run are EXACTLY the decoder's maximal flat subtrees, so any
// candidate histogram is priced without building a tree.
//
// Compiled once in the primary variant: this is ISA-independent cold encoder
// policy, and a single copy guarantees cross-ISA identical archives. For an
// A/B build without the nudge, set ZXC_HUF_NUDGE_MERGE_Q8 to 0 in
// zxc_internal.h: the guard then rejects every candidate.
#if defined(ZXC_VARIANT_PRIMARY)

/** @brief Modeled cost of one code-length candidate (see zxc_huf_nudge_eval). */
typedef struct {
    uint64_t bits;    /**< Payload bits: sum(len * freq); per-node padding excluded. */
    uint64_t touches; /**< Modeled decode cost: occurrence-weighted level-touches. */
} zxc_huf_nudge_cost_t;

/**
 * @brief Per-length class counts of a code-length vector.
 *
 * @param[in]  code_len Per-symbol code lengths (0 = absent symbol).
 * @param[out] blc      Class counts indexed by length, entries
 *                      `0..ZXC_HUF_MAX_CODE_LEN_ULTRA` (entry 0 stays 0).
 * @return Number of present symbols (nonzero lengths).
 */
static int zxc_huf_nudge_classes(const uint8_t* RESTRICT code_len, uint32_t* RESTRICT blc) {
    ZXC_MEMSET(blc, 0, (ZXC_HUF_MAX_CODE_LEN_ULTRA + 1) * sizeof(uint32_t));
    int n = 0;
    for (int s = 0; s < ZXC_HUF_NUM_SYMBOLS; s++) {
        const int l = code_len[s];
        if (!l) continue;
        blc[l]++;
        n++;
    }
    return n;
}

/**
 * @brief Frequency prefix sums over the leaves in canonical (length, symbol)
 *        order: `pf[i]` = mass of the first `i` leaves of the code space.
 *
 * @param[in]  code_len Per-symbol code lengths.
 * @param[in]  freq     Frequency table indexed by symbol.
 * @param[in]  blc      Class counts of @p code_len (from ::zxc_huf_nudge_classes).
 * @param[out] pf       Prefix sums, `n_present + 1` entries with `pf[0] = 0`.
 */
static void zxc_huf_nudge_pf_canonical(const uint8_t* RESTRICT code_len,
                                       const uint32_t* RESTRICT freq, const uint32_t* RESTRICT blc,
                                       uint64_t* RESTRICT pf) {
    uint32_t pos[ZXC_HUF_MAX_CODE_LEN_ULTRA + 1];
    uint32_t acc = 0;
    for (int l = 1; l <= ZXC_HUF_MAX_CODE_LEN_ULTRA; l++) {
        pos[l] = acc;
        acc += blc[l];
    }
    uint32_t val[ZXC_HUF_NUM_SYMBOLS];
    for (int s = 0; s < ZXC_HUF_NUM_SYMBOLS; s++) {
        const int l = code_len[s];
        if (l) val[pos[l]++] = freq[s];
    }
    pf[0] = 0;
    for (uint32_t i = 0; i < acc; i++) pf[i + 1] = pf[i] + val[i];
}

/**
 * @brief Modeled (bits, level-touches) of one class-count histogram.
 *
 * The buddy decomposition of each same-depth leaf run mirrors
 * zxc_pivco_decode_core row by row: a lone leaf at depth l is memset once and
 * merged l times (l+1 touches); a leaf pair is emitted by its parent's
 * XOR-blend (l touches); a flat root at depth t = l-D is unpacked once and
 * merged t times (t+1 touches, plus a penalty past the SIMD unpackers); each
 * pass adds a fixed overhead term.
 *
 * @param[in]  blc Class counts of the candidate (Kraft-exact by construction).
 * @param[in]  pf  Frequency prefix sums of the leaves in code order
 *                 (`pf[0] = 0`): canonical (length, symbol)-order sums give
 *                 exact costs; frequency-rank sums give the cheap scores used
 *                 inside the walk (bits are identical either way, only the
 *                 within-run mass split differs).
 * @param[out] out Modeled bits and level-touches.
 */
static void zxc_huf_nudge_eval(const uint32_t* RESTRICT blc, const uint64_t* RESTRICT pf,
                               zxc_huf_nudge_cost_t* RESTRICT out) {
    enum { LU = ZXC_HUF_MAX_CODE_LEN_ULTRA };
    uint64_t bits = 0;
    uint64_t touches = 0;
    int max_len = 0;
    uint32_t S = 0;    /* code-space cursor, in 2^-LU slots */
    uint32_t base = 0; /* leaf index where the current run starts */
    for (int l = 1; l <= LU; l++) {
        if (!blc[l]) continue;
        max_len = l;
        bits += (uint64_t)l * (pf[base + blc[l]] - pf[base]);
        const uint32_t w = 1U << (LU - l);
        const uint32_t end = S + blc[l] * w;
        uint32_t x = S;
        while (x < end) {
            const uint32_t wx = x ? (x & (0U - x)) : (1U << LU);
            const uint32_t wr = 1U << zxc_log2_u32(end - x);
            const uint32_t W = wx < wr ? wx : wr;
            const int D = (int)zxc_log2_u32(W) - (LU - l);
            const uint32_t i0 = base + ((x - S) >> (LU - l));
            const uint64_t mass = pf[i0 + (W >> (LU - l))] - pf[i0];
            int t;
            if (D == 0) {
                t = l + 1; /* lone leaf: one memset + merges above */
            } else if (D == 1) {
                t = l; /* leaf pair: parent XOR-blend at depth l-1 */
            } else {
                t = (l - D) + 1; /* flat root: one unpack + merges above */
                if (D > ZXC_PIVCO_UNPACK_FLAT_SIMD_MAX) t += ZXC_HUF_NUDGE_DEEP_FLAT_PENALTY;
            }
            touches += mass * (uint64_t)t;
            x += W;
        }
        S = end;
        base += blc[l];
    }
    touches += (uint64_t)ZXC_HUF_NUDGE_LEVEL_COST * (uint64_t)(max_len + 1);
    out->bits = bits;
    out->touches = touches;
}

/**
 * @brief Candidate cost `J = 256*bits + lambda*touches` (Q8 bit units).
 *
 * @param[in] c Modeled cost from ::zxc_huf_nudge_eval.
 * @return Scalar cost; lower is better.
 */
static ZXC_ALWAYS_INLINE uint64_t zxc_huf_nudge_j(const zxc_huf_nudge_cost_t* c) {
    return 256U * c->bits + (uint64_t)ZXC_HUF_NUDGE_LAMBDA_Q8 * c->touches;
}

/**
 * @brief Clamp a desired class count into the feasible set at one walk level.
 *
 * A count c is feasible iff a Kraft-exact completion within @p cap still
 * exists: either c == n_rem == s (a finishing level fills every slot), or,
 * continuing with i = s - c internal nodes, i >= 1 and
 * 2*i <= n_rem - c <= i << (cap - l). Under the walk invariant
 * (s <= n_rem <= s << (cap - l)) the continuing window
 * [max(0, 2s - n_rem), min(s-1, n_rem-1, (s*M - n_rem)/(M-1))] is nonempty
 * whenever n_rem > s, and n_rem == s forces the finishing count (continuing
 * would need both c >= s and c <= s-1).
 *
 * @param[in] want  Desired class count at this level.
 * @param[in] s     Open slots at level @p l.
 * @param[in] n_rem Symbols left to place (including this level's).
 * @param[in] l     Current level.
 * @param[in] cap   Code-length cap of the walk.
 * @return The nearest feasible count to @p want.
 */
static uint32_t zxc_huf_nudge_clamp(const uint32_t want, const uint32_t s, const uint32_t n_rem,
                                    const int l, const int cap) {
    if (n_rem <= s || l >= cap) return n_rem; /* forced finish */
    const uint32_t m = 1U << (cap - l);
    const uint32_t lo = (2 * s > n_rem) ? 2 * s - n_rem : 0;
    uint32_t hi = s - 1;
    const uint32_t cap_hi = (s * m - n_rem) / (m - 1);
    if (cap_hi < hi) hi = cap_hi;
    const uint32_t c = want < lo ? lo : want;
    return c > hi ? hi : c;
}

/**
 * @brief Baseline-following completion: fill levels `l+1..cap` with the
 *        baseline class counts clamped into feasibility.
 *
 * @param[in,out] blc   Candidate histogram; levels above @p l are written.
 * @param[in]     l     Last level already fixed by the caller.
 * @param[in]     s     Open slots at level `l+1`.
 * @param[in]     n_rem Symbols still to place.
 * @param[in]     blc0  Baseline class counts to follow.
 * @param[in]     cap   Code-length cap of the walk.
 */
static void zxc_huf_nudge_complete(uint32_t* RESTRICT blc, const int l, uint32_t s, uint32_t n_rem,
                                   const uint32_t* RESTRICT blc0, const int cap) {
    for (int j = l + 1; j <= cap && n_rem; j++) {
        const uint32_t c = zxc_huf_nudge_clamp(blc0[j], s, n_rem, j, cap);
        blc[j] = c;
        n_rem -= c;
        s = 2 * (s - c);
    }
}

/**
 * @brief Greedy shallow-to-deep walk over the slot ledger.
 *
 * At each level, up to six feasible class counts are tried: follow the
 * baseline; make the internal-node count the nearest power of two (down/up)
 * or a two-bit value (power-of-two internal-node counts keep the run
 * boundaries aligned, which is what lets deeper runs decompose into large
 * flat blocks); or finish the whole remainder as uniform-depth subtrees.
 * Each count is expanded into a full candidate histogram and scored with the
 * rank-order evaluator; the cheapest count is fixed and the walk descends.
 * Fixed candidate order + strict improvement keeps the result deterministic.
 * A chosen uniform-depth finish needs no lock: at the next level it reappears
 * as the (c = 0, D-1) finish candidate, so the greedy can hold or drop it.
 *
 * @param[in]  blc0    Baseline class counts (package-merge output).
 * @param[in]  pf_rank Frequency-rank prefix sums (rank 0 = most frequent).
 * @param[in]  n       Number of present symbols (>= 4).
 * @param[in]  cap     Code-length cap.
 * @param[out] out_blc Chosen class counts (Kraft-exact by construction).
 */
static void zxc_huf_nudge_walk(const uint32_t* RESTRICT blc0, const uint64_t* RESTRICT pf_rank,
                               const int n, const int cap, uint32_t* RESTRICT out_blc) {
    enum { LU = ZXC_HUF_MAX_CODE_LEN_ULTRA };
    ZXC_MEMSET(out_blc, 0, (LU + 1) * sizeof(uint32_t));
    uint32_t s = 2; /* the root's two slots at level 1 (n >= 4 => root is internal) */
    uint32_t n_rem = (uint32_t)n;
    for (int l = 1; l <= cap && n_rem; l++) {
        struct {
            uint32_t c;
            int flat_d; /* > 0: complete as one uniform run at depth l + flat_d */
        } cand[6];
        int n_cand = 0;
        const uint32_t c_base = zxc_huf_nudge_clamp(blc0[l], s, n_rem, l, cap);
        cand[n_cand].c = c_base;
        cand[n_cand++].flat_d = 0;
        if (c_base < n_rem) {
            // Shape the internal-node count i = s - c toward few set bits.
            const uint32_t i_base = s - c_base;
            const uint32_t i_dn = 1U << zxc_log2_u32(i_base);
            const uint32_t rest = i_base - i_dn;
            const uint32_t shapes[3] = {i_dn, i_dn << 1,
                                        i_dn | (rest ? 1U << zxc_log2_u32(rest) : 0U)};
            for (int k = 0; k < 3; k++) {
                const uint32_t want = s > shapes[k] ? s - shapes[k] : 0;
                const uint32_t c = zxc_huf_nudge_clamp(want, s, n_rem, l, cap);
                int dup = 0;
                for (int p = 0; p < n_cand; p++) dup |= (cand[p].c == c);
                if (!dup) {
                    cand[n_cand].c = c;
                    cand[n_cand++].flat_d = 0;
                }
            }
            // Uniform finish: c leaves here, the rest as i complete depth-D
            // subtrees (c*(2^D - 1) == s*2^D - n_rem must divide exactly).
            for (int d = 1; d <= cap - l && n_cand < 6; d++) {
                const uint32_t den = (1U << d) - 1;
                const int32_t num = (int32_t)(s << d) - (int32_t)n_rem;
                if (num < 0 || (uint32_t)num % den) continue;
                const uint32_t c = (uint32_t)num / den;
                if (c >= s || c >= n_rem) continue; /* need i >= 1 and a remainder */
                cand[n_cand].c = c;
                cand[n_cand++].flat_d = d;
                break; /* the shallowest exact finish is the aggressive one */
            }
        }
        uint64_t best_j = UINT64_MAX;
        uint32_t best_c = c_base;
        for (int k = 0; k < n_cand; k++) {
            uint32_t tmp[LU + 1];
            ZXC_MEMCPY(tmp, out_blc, sizeof(tmp));
            tmp[l] = cand[k].c;
            const uint32_t rem = n_rem - cand[k].c;
            if (rem) {
                if (cand[k].flat_d)
                    tmp[l + cand[k].flat_d] = rem;
                else
                    zxc_huf_nudge_complete(tmp, l, 2 * (s - cand[k].c), rem, blc0, cap);
            }
            zxc_huf_nudge_cost_t cc;
            zxc_huf_nudge_eval(tmp, pf_rank, &cc);
            const uint64_t j = zxc_huf_nudge_j(&cc);
            if (j < best_j) {
                best_j = j;
                best_c = cand[k].c;
            }
        }
        out_blc[l] = best_c;
        n_rem -= best_c;
        s = 2 * (s - best_c);
    }
}

/**
 * @brief Prices the dyadic blocks of one coarse level for the DP.
 *
 * The DP prices in REAL units through a coarse lens: one coarse slot stands
 * for a complete depth-@p g_log2 subtree of 2^g_log2 frequency-adjacent
 * leaves, so a block of 2^j slots is a real block of depth j + g_log2 whose
 * leaves have real length @p lc + g_log2.
 *
 * @param[in]  lc     Coarse level of the blocks.
 * @param[in]  g_log2 Granularity: one coarse slot = 2^g_log2 real leaves.
 * @param[out] price  J per unit of mass (Q8 bits + lambda * touches) of a block,
 *                    indexed by its size in slots, a power of two.
 */
static void zxc_huf_nudge_dp_prices(const int lc, const int g_log2, uint64_t* RESTRICT price) {
    const int lr = lc + g_log2; /* real code length of these leaves */
    for (int j = 0; j <= lc && (1 << j) <= ZXC_HUF_NUDGE_DP_M; j++) {
        const int d = j + g_log2;
        int t;
        if (d == 0) {
            t = lr + 1;
        } else if (d == 1) {
            t = lr;
        } else {
            t = (lr - d) + 1;
            if (d > ZXC_PIVCO_UNPACK_FLAT_SIMD_MAX) t += ZXC_HUF_NUDGE_DEEP_FLAT_PENALTY;
        }
        price[(size_t)1 << j] =
            256U * (uint64_t)lr + (uint64_t)ZXC_HUF_NUDGE_LAMBDA_Q8 * (uint64_t)t;
    }
}

/**
 * @brief Last dyadic block of every run the DP can price.
 *
 * Canonical codes fill the code space left to right, so at level lc a state
 * with s open slots starts its run at slot 2^lc - s. The decoder splits the run
 * into maximal dyadic blocks; the last one is the largest aligned block that
 * ends with the run and fits in it. That depends on (s, c) alone: a run of c
 * slots ends s - c slots before 2^lc.
 *
 * @param[out] last Block size in slots for s = 2 * row and c = column, c in 1 to s.
 * @param[in]  m    Number of coarse symbols.
 */
static void zxc_huf_nudge_dp_blocks(uint8_t (*RESTRICT last)[ZXC_HUF_NUDGE_DP_M + 1], const int m) {
    for (uint32_t s = 2; s <= (uint32_t)m; s += 2) {
        uint8_t* const row = last[s / 2];
        for (uint32_t c = 1; c <= s; c++) {
            const uint32_t after = s - c;
            const uint32_t align = after ? after & (0U - after) : s;
            const uint32_t fit = 1U << zxc_log2_u32(c);
            row[c] = (uint8_t)(align < fit ? align : fit);
        }
    }
}

/**
 * @brief Exact rank-weighted J of every run length from one ledger state.
 *
 * The cost of a run depends only on the level, s, its length and the rank
 * interval, which is what makes the level costs additive and the DP exact for
 * this model. Short of its last block, a run is a shorter one already priced.
 *
 * @param[in]  last  Row of ::zxc_huf_nudge_dp_blocks for the state's open slots.
 * @param[in]  hi    Longest run to price.
 * @param[in]  price Level prices from ::zxc_huf_nudge_dp_prices.
 * @param[in]  pfg   Group-mass prefix sums, from the run's first group on.
 * @param[out] run_j J of the runs of 0 to @p hi slots.
 */
static ZXC_ALWAYS_INLINE void zxc_huf_nudge_dp_runs(const uint8_t* RESTRICT last, const uint32_t hi,
                                                    const uint64_t* RESTRICT price,
                                                    const uint64_t* RESTRICT pfg,
                                                    uint64_t* RESTRICT run_j) {
    run_j[0] = 0;
    for (size_t c = 1; c <= hi; c++) {
        const size_t block = last[c];
        run_j[c] = run_j[c - block] + price[block] * (pfg[c] - pfg[c - block]);
    }
}

/**
 * @brief Slot-ledger dynamic program: optimal class counts for the model.
 *
 * States are (symbols placed, open slots) per level -- the (k, s) plane of
 * pivco-huffman #20 -- relaxed level by level with the exact per-run cost
 * above; a state with s == remaining symbols is a forced finishing level
 * (continuing needs both c >= s and c <= s - 1). The finishing transition
 * adds the pass-loop overhead for the resulting max depth. Backtracking the
 * per-level arrival choices reconstructs the coarse class counts.
 *
 * Iteration order and strict-improvement relaxation are fixed, so the result
 * is deterministic.
 *
 * @param[in]  ws       Workspace for the DP planes.
 * @param[in]  pfg      Group-mass prefix sums in frequency-rank order.
 * @param[in]  m        Number of coarse symbols (groups), >= 2.
 * @param[in]  cap_c    Coarse code-length cap (`real cap - g_log2`).
 * @param[in]  g_log2   Granularity exponent.
 * @param[out] out_cblc Optimal coarse class counts (indexed by coarse level).
 * @return 1 on success; 0 on no feasible finish (callers then simply keep
 *         their other candidates).
 */
static int zxc_huf_nudge_dp_solve(zxc_huf_nudge_ws_t* ws, const uint64_t* RESTRICT pfg, const int m,
                                  const int cap_c, const int g_log2, uint32_t* RESTRICT out_cblc) {
    if (UNLIKELY(m < 2 || m > ZXC_HUF_NUDGE_DP_M || cap_c < 1 ||
                 cap_c > ZXC_HUF_MAX_CODE_LEN_ULTRA))
        return 0;

    // s is even, two slots per internal node above: states are keyed by s / 2.
    const size_t stride = (size_t)m / 2 + 1;
    const size_t plane = (size_t)(m + 1) * stride;
    uint64_t* jcur = ws->jcur;
    uint64_t* jnxt = ws->jnxt;
    uint64_t price[ZXC_HUF_NUDGE_DP_M + 1];
    uint64_t run_j[ZXC_HUF_NUDGE_DP_M + 1];
    zxc_huf_nudge_dp_blocks(ws->last, m);
    ZXC_MEMSET(jcur, 0xFF, plane * sizeof(*jcur)); /* UINT64_MAX */
    jcur[1] = 0;                                   /* k = 0, s = 2 */
    uint64_t best_j = UINT64_MAX;
    int best_l = 0;
    int best_k = 0;
    int best_s = 0;
    for (int lc = 1; lc <= cap_c; lc++) {
        ZXC_MEMSET(jnxt, 0xFF, plane * sizeof(*jnxt)); /* UINT64_MAX */
        uint8_t* const arrive = ws->arrive + (size_t)lc * plane;
        const uint64_t level_j = (uint64_t)ZXC_HUF_NUDGE_LAMBDA_Q8 *
                                 (uint64_t)ZXC_HUF_NUDGE_LEVEL_COST * (uint64_t)(lc + g_log2 + 1);
        const uint64_t min_price =
            256U * (uint64_t)(lc + g_log2) + (uint64_t)ZXC_HUF_NUDGE_LAMBDA_Q8;
        zxc_huf_nudge_dp_prices(lc, g_log2, price);
        for (int k = 0; k < m; k++) {
            const uint32_t n_rem = (uint32_t)(m - k);
            const uint64_t* const run = pfg + k;
            // Cheapest way out of any state here: every group at this level, one touch.
            const uint64_t rest_j = min_price * (pfg[m] - pfg[k]) + level_j;
            for (uint32_t s = 2; s <= n_rem; s += 2) {
                const uint64_t j0 = jcur[(size_t)k * stride + s / 2];
                if (j0 == UINT64_MAX || j0 + rest_j >= best_j) continue;
                const uint8_t* const last = ws->last[s / 2];
                if (s == n_rem) {
                    // Forced finish: fill every slot, close the tree here.
                    uint64_t j = j0 + level_j;
                    for (size_t c = s; c; c -= last[c])
                        j += price[last[c]] * (run[c] - run[c - last[c]]);
                    if (j < best_j) {
                        best_j = j;
                        best_l = lc;
                        best_k = k;
                        best_s = (int)s;
                    }
                    continue;
                }
                if (lc == cap_c) continue; /* must finish at the cap */
                const uint32_t mm = 1U << (cap_c - lc);
                const uint32_t lo = (2 * s > n_rem) ? 2 * s - n_rem : 0;
                uint32_t hi = s - 1;
                const uint32_t cap_hi = (s * mm - n_rem) / (mm - 1);
                if (cap_hi < hi) hi = cap_hi;
                zxc_huf_nudge_dp_runs(last, hi, price, run, run_j);
                // Taking c slots leads to k + c symbols placed, s - c nodes open.
                size_t to = ((size_t)k + lo) * stride + s - lo;
                for (uint32_t c = lo; c <= hi; c++, to += stride - 1) {
                    const uint64_t j = j0 + run_j[c];
                    if (j < jnxt[to]) {
                        jnxt[to] = j;
                        arrive[to] = (uint8_t)c;
                    }
                }
            }
        }
        uint64_t* tmp = jcur;
        jcur = jnxt;
        jnxt = tmp;
    }
    if (best_j == UINT64_MAX) return 0;
    ZXC_MEMSET(out_cblc, 0, (ZXC_HUF_MAX_CODE_LEN_ULTRA + 1) * sizeof(uint32_t));
    out_cblc[best_l] = (uint32_t)best_s;
    int k = best_k;
    int s = best_s;
    for (int lc = best_l - 1; lc >= 1; lc--) {
        const int c = ws->arrive[(size_t)lc * plane + (size_t)k * stride + (size_t)s / 2];
        out_cblc[lc] = (uint32_t)c;
        s = s / 2 + c;
        k -= c;
    }
    return k == 0 && s == 2; /* else a corrupt backtrack: drop the candidate */
}

/**
 * @brief Assign a class-count multiset to symbols: frequency rank r takes the
 *        r-th shortest slot (rearrangement-optimal, deterministic).
 *
 * @param[in]  blc       Class counts to realize (sum = number of ranks).
 * @param[in]  sym_order Symbols by descending frequency (rank 0 first).
 * @param[out] cand_len  Resulting per-symbol code lengths, written in full.
 */
static void zxc_huf_nudge_assign(const uint32_t* RESTRICT blc, const int16_t* RESTRICT sym_order,
                                 uint8_t* RESTRICT cand_len) {
    ZXC_MEMSET(cand_len, 0, ZXC_HUF_NUM_SYMBOLS);
    int r = 0;
    for (int l = 1; l <= ZXC_HUF_MAX_CODE_LEN_ULTRA; l++)
        for (uint32_t k = 0; k < blc[l]; k++) cand_len[sym_order[r++]] = (uint8_t)l;
}

void zxc_huf_nudge_cost(const uint8_t* RESTRICT code_len, const uint32_t* RESTRICT freq,
                        uint64_t* RESTRICT bits, uint64_t* RESTRICT touches) {
    uint32_t blc[ZXC_HUF_MAX_CODE_LEN_ULTRA + 1];
    (void)zxc_huf_nudge_classes(code_len, blc);
    uint64_t pf[ZXC_HUF_NUM_SYMBOLS + 1];
    zxc_huf_nudge_pf_canonical(code_len, freq, blc, pf);
    zxc_huf_nudge_cost_t c;
    zxc_huf_nudge_eval(blc, pf, &c);
    *bits = c.bits;
    *touches = c.touches;
}

int zxc_huf_nudge_code_lengths(const uint32_t* RESTRICT freq, uint8_t* RESTRICT code_len,
                               void* RESTRICT scratch, const size_t scratch_cap,
                               const int max_code_len) {
    enum { LU = ZXC_HUF_MAX_CODE_LEN_ULTRA };
    uint32_t blc0[LU + 1];
    const int n = zxc_huf_nudge_classes(code_len, blc0);
    // Degenerate alphabets have no shape freedom (and n == 1 is format-pinned
    // to code length exactly 1): leave them untouched.
    if (n < 4) return 0;

    // Tables and DP planes live in the scratch when it has the room
    // (opt_scratch does), else in one allocation: no 10 KiB frame.
    const int owned = !scratch || scratch_cap < ZXC_HUF_NUDGE_SCRATCH_SIZE;
    zxc_huf_nudge_ws_t* const ws = (zxc_huf_nudge_ws_t*)(owned ? ZXC_MALLOC(sizeof(*ws)) : scratch);
    if (UNLIKELY(!ws)) return 0;

    // Baseline cost, exact (canonical-order frequency weighting).
    uint64_t* const pf = ws->pf;
    zxc_huf_nudge_pf_canonical(code_len, freq, blc0, pf);
    zxc_huf_nudge_cost_t c0;
    zxc_huf_nudge_eval(blc0, pf, &c0);

    // Frequency-rank order shared by every candidate (rank 0 = most frequent;
    // pm_leaves_sort is ascending, ties on symbol, so read it backwards).
    pm_leaf_t* const leaves = ws->leaves;
    (void)pm_leaves_collect(freq, leaves);
    int16_t* const sym_order = ws->sym_order;
    uint64_t* const pf_rank = ws->pf_rank;
    pf_rank[0] = 0;
    for (int r = 0; r < n; r++) {
        sym_order[r] = leaves[n - 1 - r].sym;
        pf_rank[r + 1] = pf_rank[r] + leaves[n - 1 - r].w;
    }

    // Candidates: the greedy ledger walk, package-merge rebuilt at reduced caps
    // (the pass loop runs max_depth + 1 times, so depth cuts attack the decoder's
    // biggest fixed cost), and the slot-ledger DP below. All Kraft-exact.
    uint8_t (*const cand)[ZXC_HUF_NUM_SYMBOLS] = ws->cand;
    int n_cand = 0;
    {
        uint32_t blc_w[LU + 1];
        zxc_huf_nudge_walk(blc0, pf_rank, n, max_code_len, blc_w);
        zxc_huf_nudge_assign(blc_w, sym_order, cand[n_cand]);
        n_cand++;
    }
    int max_len0 = LU;
    while (max_len0 > 1 && !blc0[max_len0]) max_len0--;
    for (int cut = 1; cut <= 2; cut++) {
        const int cap2 = max_len0 - cut;
        if (((uint32_t)1 << cap2) < (uint32_t)n) break;
        if (cut == 1) pm_levels(&ws->pm, leaves, n, cap2);
        pm_lengths(&ws->pm, leaves, n, cap2, cand[n_cand]);
        n_cand++;
    }

    // Slot-ledger DP: optimal class counts under the rank-weighted model, over
    // groups of 2^G frequency-adjacent symbols (G = 0 is exact; coarser tiers
    // keep the plane cache-resident, bounding the call to a few hundred us).
    // When G does not divide n the lightest group is padded with zero-freq
    // ghost leaves on unused byte values - wire-legal, empty runs, and the
    // evaluator prices the burnt code space like anything else.
    {
        int g_log2 = 0; /* coarsen until the groups fit the DP plane */
        while (((n + (1 << g_log2) - 1) >> g_log2) > ZXC_HUF_NUDGE_DP_M) g_log2++;
        const int g = 1 << g_log2;
        const int m = (n + g - 1) / g;
        const int cap_c = max_code_len - g_log2;
        if (m >= 2 && cap_c >= 1 && m <= (1 << cap_c)) {
            uint64_t* const pfg = ws->pfg;
            for (int j2 = 0; j2 <= m; j2++) {
                int r = j2 * g;
                if (r > n) r = n;
                pfg[j2] = pf_rank[r];
            }
            uint32_t cblc[LU + 1];
            if (zxc_huf_nudge_dp_solve(ws, pfg, m, cap_c, g_log2, cblc)) {
                uint8_t* const cl = cand[n_cand];
                ZXC_MEMSET(cl, 0, ZXC_HUF_NUM_SYMBOLS);
                int r = 0;
                int ghosts = 0;
                uint8_t ghost_len = 0;
                for (int lc = 1; lc <= cap_c; lc++) {
                    for (uint32_t q = 0; q < cblc[lc]; q++) {
                        for (int e = 0; e < g; e++, r++) {
                            if (r < n) {
                                cl[sym_order[r]] = (uint8_t)(lc + g_log2);
                            } else {
                                ghost_len = (uint8_t)(lc + g_log2);
                                ghosts++;
                            }
                        }
                    }
                }
                for (int s = 0; s < ZXC_HUF_NUM_SYMBOLS && ghosts; s++) {
                    if (freq[s] == 0 && cl[s] == 0) {
                        cl[s] = ghost_len;
                        ghosts--;
                    }
                }
                n_cand++;
            }
        }
    }

    // Adopt the cheapest candidate clearing both guard rails and strictly
    // beating the baseline J; otherwise leave code_len byte-for-byte alone, so a
    // rejection never depends on package-merge tie assignment.
    const uint64_t j0 = zxc_huf_nudge_j(&c0);
    uint64_t best_j = j0;
    int best = -1;
    for (int ci = 0; ci < n_cand; ci++) {
        // Every live symbol must keep a code; ghost-padded candidates carry
        // MORE nonzero lengths than n, which is fine.
        int valid = 1;
        for (int s = 0; s < ZXC_HUF_NUM_SYMBOLS; s++) {
            if (freq[s] != 0 && cand[ci][s] == 0) {
                valid = 0;
                break;
            }
        }
        if (!valid) continue;
        uint32_t blc[LU + 1];
        (void)zxc_huf_nudge_classes(cand[ci], blc);
        zxc_huf_nudge_pf_canonical(cand[ci], freq, blc, pf);
        zxc_huf_nudge_cost_t c1;
        zxc_huf_nudge_eval(blc, pf, &c1);
        if (c1.bits * 1000 > c0.bits * ZXC_HUF_NUDGE_BITS_PERMIL) continue;
        if (c1.touches * 256 > c0.touches * ZXC_HUF_NUDGE_MERGE_Q8) continue;
        const uint64_t j = zxc_huf_nudge_j(&c1);
        if (j < best_j) {
            best_j = j;
            best = ci;
        }
    }
    if (best >= 0) ZXC_MEMCPY(code_len, cand[best], ZXC_HUF_NUM_SYMBOLS);
    if (owned) ZXC_FREE(ws);
    return best >= 0;
}
#endif /* ZXC_VARIANT_PRIMARY */
#endif /* !ZXC_HUF_NO_ENCODER */

// ===========================================================================
// 128-byte length header: 256 x 4-bit lengths, low nibble first.
// =========================================================================

#ifndef ZXC_HUF_NO_ENCODER
void zxc_huf_pack_lengths(const uint8_t* RESTRICT code_len, uint8_t* RESTRICT out) {
    for (int i = 0; i < ZXC_HUF_NUM_SYMBOLS; i += 2) {
        const uint8_t lo = code_len[i] & 0x0F;
        const uint8_t hi = code_len[i + 1] & 0x0F;
        out[i >> 1] = (uint8_t)(lo | (hi << 4));
    }
}

#endif /* !ZXC_HUF_NO_ENCODER */

int zxc_huf_unpack_lengths(const uint8_t* RESTRICT in, uint8_t* RESTRICT code_len) {
    int max_len = 0;
    int n_present = 0;
    for (int i = 0; i < ZXC_HUF_NUM_SYMBOLS; i += 2) {
        const uint8_t b = in[i >> 1];
        const uint8_t lo = b & 0x0F;
        const uint8_t hi = (uint8_t)(b >> 4);
        code_len[i] = lo;
        code_len[i + 1] = hi;
        if (lo > max_len) max_len = lo;
        if (hi > max_len) max_len = hi;
        if (lo) n_present++;
        if (hi) n_present++;
    }
    if (UNLIKELY(max_len > ZXC_HUF_MAX_CODE_LEN_ULTRA || n_present == 0))
        return ZXC_ERROR_CORRUPT_DATA;
    return ZXC_OK;
}

// ===========================================================================
// PivCo-Huffman section codec (enc 2/3)
// ===========================================================================
//
// Level-ordered layout and the merge-based decode are from PivCo-Huffman
// by Marcin Zukowski (https://github.com/MarcinZukowski/pivco-huffman).
// Implemented independently here.
//
// Layout: [128-byte packed code lengths (literal sections only)] then, for
// every EMITTING node of the canonical code tree in BFS order, that node's
// run: one branch bit per symbol routed through the node (0 = left child,
// 1 = right), in sequence order -- or, for flat subtree roots, D packed bits
// per symbol (bit j = branch at relative depth j). Runs are LSB-first within
// bytes and byte-padded; descendants of a flat root emit nothing.
//
// The decoder recovers each node's symbol count for free: the root handles
// n symbols, and popcounting a node's bits yields its right child's count.
// Reconstruction runs bottom-up, one level at a time: leaves are runs of a
// single symbol; an internal node MERGES its two children's sequences under
// the control of its bits. Merges are branch-free shuffles (16 outputs per
// step on AArch64 via a two-register TBL, 8 on ARMv7 via VTBL4, 64 on
// AVX-512-VBMI2 via vpexpandb), which is what makes this layout
// decode faster than the serial bit-chain of the classic 4-stream layout on
// any target with a 16-byte shuffle.
//
// Level buffers ping-pong between `scratch` (odd depths) and `dst` (even
// depths, final output at depth 0), so one n-sized scratch suffices. Both
// buffers need read slack past `n` (speculative 16-byte kernel loads):
// ZXC_PAD_SIZE on dst (already true for lit/token buffers), and
// ZXC_PIVCO_SCRATCH_PAD on scratch.

#if !defined(ZXC_HUF_NO_ENCODER) || !defined(ZXC_HUF_NO_DECODER)
static ZXC_ALWAYS_INLINE int zxc_pivco_popcnt32(const uint32_t v) { return (int)ZXC_POPCOUNT32(v); }

static ZXC_ALWAYS_INLINE int zxc_pivco_popcnt64(const uint64_t v) { return (int)ZXC_POPCOUNT64(v); }

/** @brief Leaves at depth @p d. */
static ZXC_ALWAYS_INLINE int zxc_pivco_leaves(const zxc_pivco_tree_t* RESTRICT t, const int d) {
    return t->leaf_base[d + 1] - t->leaf_base[d];
}

/** @brief @c syms index of flat root @p g's first leaf: its prefix, then D zero bits. */
static ZXC_ALWAYS_INLINE int zxc_pivco_flat_leaves(const zxc_pivco_tree_t* RESTRICT t, const int g,
                                                   const int d, const int D) {
    const int e = d + D;
    return t->leaf_base[e] + t->base[e] - t->node_base[e] + ((g - t->base[d]) << D);
}

/** @brief Reorders @p s[0, 2^D) by bit-reversed index (an involution), D <= 8. */
static void zxc_pivco_bitrev_permute(uint8_t* RESTRICT s, const int D) {
    // The first and last entries are their own images.
    for (uint32_t r = 1; r + 1 < 1U << D; r++) {
        // Byte reversal by multiplication, then down to D bits.
        const uint64_t spread = (r * 0x0802ULL & 0x22110ULL) | (r * 0x8020ULL & 0x88440ULL);
        const uint32_t c = (uint32_t)(spread * 0x10101ULL >> 16 & 0xFFU) >> (8 - D);
        if (r < c) {
            const uint8_t x = s[r];
            s[r] = s[c];
            s[c] = x;
        }
    }
}

/**
 * @brief Build the canonical code tree from per-symbol lengths.
 *
 * Accepts Kraft-tight lengths within the ceiling, or a lone length-1 symbol.
 *
 * @param[in]  code_len Per-symbol code lengths (0 = absent).
 * @param[out] t        Tree, over the ranges ::zxc_pivco_tree_t documents.
 * @return 0 on success, -1 on malformed lengths.
 */
static int zxc_pivco_tree_build(const uint8_t* RESTRICT code_len, zxc_pivco_tree_t* RESTRICT t) {
    uint16_t bl_count[UINT8_MAX + 1] = {0}; /* any byte value: checked below */
    int n_seen = 0;
    for (int g = 0; g < ZXC_HUF_NUM_SYMBOLS; g += 8) {
        if (zxc_le64(code_len + g) == 0) continue; /* eight absent symbols */
        for (int s = g; s < g + 8; s++) bl_count[code_len[s]]++;
        n_seen += 8;
    }
    const int n_present = n_seen - bl_count[0];
    bl_count[0] = 0;
    int max_depth = 0;
    int n_valid = 0;
    for (int l = 1; l <= ZXC_HUF_MAX_CODE_LEN_ULTRA; l++) {
        n_valid += bl_count[l];
        if (bl_count[l]) max_depth = l;
    }
    if (UNLIKELY(n_present == 0 || n_valid != n_present)) return -1;
    if (n_present >= 2) {
        uint32_t kraft = 0;
        for (int l = 1; l <= ZXC_HUF_MAX_CODE_LEN_ULTRA; l++)
            kraft += (uint32_t)bl_count[l] << (ZXC_HUF_MAX_CODE_LEN_ULTRA - l);
        if (UNLIKELY(kraft != (1U << ZXC_HUF_MAX_CODE_LEN_ULTRA))) return -1;
    } else if (UNLIKELY(bl_count[1] != 1)) {
        return -1; /* the lone symbol is pinned at length 1 */
    }
    t->max_depth = max_depth;

    // Two children per internal node above, one under the lone symbol's root.
    // The d-bit prefixes start at `first`.
    unsigned width = 1;
    unsigned first = 0;
    t->node_base[0] = 0;
    t->leaf_base[0] = 0;
    for (int d = 0; d <= max_depth; d++) {
        t->base[d] = (int16_t)(t->node_base[d] - (int)first);
        t->node_base[d + 1] = (uint16_t)(t->node_base[d] + width);
        t->leaf_base[d + 1] = (uint16_t)(t->leaf_base[d] + bl_count[d]);
        first = 2 * (first + bl_count[d]);
        width = (d == 0 && n_present == 1) ? 1U : 2 * (width - bl_count[d]);
    }

    // Absent symbols land past the leaves, which spares a branch per symbol.
    uint16_t pos[ZXC_HUF_MAX_CODE_LEN_ULTRA + 1];
    for (int d = 1; d <= max_depth; d++) pos[d] = t->leaf_base[d];
    pos[0] = (uint16_t)n_present;
    for (int g = 0; g < ZXC_HUF_NUM_SYMBOLS; g += 8) {
        if (zxc_le64(code_len + g) == 0) continue;
        for (int s = g; s < g + 8; s++) t->syms[pos[code_len[s]]++] = (uint8_t)s;
    }

    // FORMAT RULE: a flat root is a MAXIMAL complete subtree of depth D >= 2
    // (D = 1 is a leaf pair): a maximal dyadic block of the prefixes of one
    // depth's leaves. Its inner nodes are covered. The wire packs a path LSB
    // first, so leaf r has packed code r bit-reversed: store the leaves in that
    // order.
    ZXC_MEMSET(t->flat_d, 0, (size_t)t->node_base[max_depth + 1] + 1);
    for (int l = 2; l <= max_depth; l++) {
        uint8_t* leaves = t->syms + t->leaf_base[l];
        uint32_t p = (uint32_t)(t->node_base[l] - t->base[l]);
        const uint32_t end = p + bl_count[l];
        while (end - p >= 4) {
            const int fit = (int)zxc_log2_u32(end - p);
            const int align = p ? zxc_ctz32(p) : l;
            const int D = align < fit ? align : fit;
            if (D >= 2) {
                t->flat_d[t->base[l - D] + (int)(p >> D)] = (uint8_t)D;
                for (int h = D - 1; h > 0; h--)
                    ZXC_MEMSET(t->flat_d + t->base[l - h] + (p >> h), ZXC_PIVCO_COVERED,
                               (size_t)1 << (D - h));
                zxc_pivco_bitrev_permute(leaves, D);
            }
            leaves += (size_t)1 << D;
            p += 1U << D;
        }
    }
    return 0;
}
#endif

#ifndef ZXC_HUF_NO_ENCODER
/**
 * @brief Per-node symbol counts from the histogram (encoder / size estimate).
 *
 * Bottom-up; the slot counts 0. Covered nodes are counted too: callers skip
 * them by @c flat_d.
 */
static void zxc_pivco_counts(const zxc_pivco_tree_t* RESTRICT t, const uint32_t* RESTRICT freq,
                             uint32_t* RESTRICT count) {
    count[t->node_base[t->max_depth + 1]] = 0;
    for (int d = t->max_depth; d >= 0; d--) {
        const int L = zxc_pivco_leaves(t, d);
        const int N = t->node_base[d + 1] - t->node_base[d];
        uint32_t* const cnt = count + t->node_base[d];
        const uint32_t* const ccnt = count + t->node_base[d + 1];
        const uint8_t* const sym = t->syms + t->leaf_base[d];
        for (int i = 0; i < L; i++) cnt[i] = freq[sym[i]];
        for (int i = L; i < N; i++) cnt[i] = ccnt[2 * (i - L)] + ccnt[2 * (i - L) + 1];
    }
}

/** @brief Code of every leaf: the prefix of its slot (see ::zxc_pivco_tree_t). */
static void zxc_pivco_codes(const zxc_pivco_tree_t* RESTRICT t, uint32_t* RESTRICT codes) {
    for (int d = 1; d <= t->max_depth; d++)
        for (int i = 0; i < zxc_pivco_leaves(t, d); i++)
            codes[t->syms[t->leaf_base[d] + i]] = (uint32_t)(t->node_base[d] + i - t->base[d]);
}
#endif /* !ZXC_HUF_NO_ENCODER */

#if !defined(ZXC_HUF_NO_ENCODER) || !defined(ZXC_HUF_NO_DECODER)
/**
 * @brief Byte size of one PivCo node's on-wire bit run.
 *
 * A wire-visible node emits one of two run kinds, both bit-packed then rounded
 * up to whole bytes:
 * - @b Flat root (@p flat_d > 0): a complete subtree of depth @p flat_d, storing
 *   @p count packed codes of @p flat_d bits each: `ceil(count * flat_d / 8)`.
 * - @b Merge node (@p flat_d == 0): one partition bit per symbol routed through
 *   the node: `ceil(count / 8)`.
 *
 * This is THE wire run-boundary rule. It is the single definition shared by the
 * size estimator (@ref zxc_huf_calc_size), the encoder (zxc_pivco_encode_core),
 * and the decoder's pass-1 pointer walk (zxc_pivco_decode_core), so the three
 * cannot drift: the encoder asserts bytes-written == estimate, and the decoder
 * advances from run to run by this exact arithmetic.
 *
 * @param[in] count  Number of symbols the node covers (packed codes if flat,
 *                    else partition bits).
 * @param[in] flat_d Flat-subtree depth (bits per packed code), or 0 for a merge
 *                    node.
 * @return Byte length of the node's run (0 when @p count is 0).
 */
static ZXC_ALWAYS_INLINE size_t zxc_pivco_run_bytes(const uint32_t count, const uint8_t flat_d) {
    return flat_d ? ((size_t)count * flat_d + 7) / 8 : ((size_t)count + 7) / 8;
}
#endif

#ifndef ZXC_HUF_NO_ENCODER
/**
 * @brief Payload size, and each run's first bit as a cursor if @p cur is set.
 *
 * Runs: every uncovered internal node, in wire order. Estimator and encoder
 * share this walk, so their sizes cannot drift.
 */
static size_t zxc_pivco_layout(const zxc_pivco_tree_t* RESTRICT t, const uint32_t* RESTRICT count,
                               uint32_t* RESTRICT cur) {
    size_t total = 0;
    for (int d = 0; d < t->max_depth; d++) {
        for (int g = t->node_base[d] + zxc_pivco_leaves(t, d); g < t->node_base[d + 1]; g++) {
            if (t->flat_d[g] == ZXC_PIVCO_COVERED) continue;
            if (cur) cur[g] = (uint32_t)(total << 3);
            total += zxc_pivco_run_bytes(count[g], t->flat_d[g]);
        }
    }
    return total;
}

size_t zxc_huf_calc_size(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                         const int with_header) {
    zxc_pivco_tree_t t;
    if (UNLIKELY(zxc_pivco_tree_build(code_len, &t) != 0)) return SIZE_MAX;
    const size_t body = zxc_huf_calc_size_dict(freq, code_len, &t);
    if (UNLIKELY(body == SIZE_MAX)) return SIZE_MAX;
    return body + (with_header ? (size_t)ZXC_HUF_TABLE_SIZE : 0);
}

/**
 * @brief Sizing core shared with zxc_huf_calc_size: exact payload size of one
 *        PivCo section for a prebuilt tree (tree-at-attach dict sections call
 *        it directly; they carry no inline lengths header).
 */
size_t zxc_huf_calc_size_dict(const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                              const zxc_pivco_tree_t* RESTRICT tree) {
    // Encodability is part of the estimate: a histogram symbol the table has no
    // code for would be silently ignored below and undercount. Report the
    // candidate unencodable instead.
    for (int k = 0; k < ZXC_HUF_NUM_SYMBOLS; k++)
        if (UNLIKELY(freq[k] != 0 && code_len[k] == 0)) return SIZE_MAX;
    uint32_t count[ZXC_PIVCO_NODE_SLOTS];
    zxc_pivco_counts(tree, freq, count);
    return zxc_pivco_layout(tree, count, NULL);
}

/**
 * @brief Shared PivCo section encoder body.
 *
 * Walks each input symbol root-to-leaf once, appending its branch bit to the
 * per-node write cursor; runs land in wire order, byte-aligned. The depth-d
 * node of a code is its d-bit prefix.
 */
static int zxc_pivco_encode_core(const uint8_t* RESTRICT literals, const size_t n_literals,
                                 const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                 const zxc_pivco_tree_t* RESTRICT t, const uint32_t* RESTRICT codes,
                                 uint8_t* RESTRICT dst, const size_t dst_cap,
                                 const int with_header) {
    if (UNLIKELY(n_literals == 0)) return ZXC_ERROR_CORRUPT_DATA;
    // Every literal present in the histogram must have a code (a dict table
    // may lack codes for symbols unseen in training: the caller then falls
    // back to a per-block table, but a direct call must fail loudly).
    for (int k = 0; k < ZXC_HUF_NUM_SYMBOLS; k++)
        if (UNLIKELY(freq[k] != 0 && code_len[k] == 0)) return ZXC_ERROR_CORRUPT_DATA;

    uint32_t count[ZXC_PIVCO_NODE_SLOTS];
    zxc_pivco_counts(t, freq, count);
    uint32_t cur[ZXC_PIVCO_MAX_NODES]; /* per-node write cursor, in payload bits */
    const size_t payload = zxc_pivco_layout(t, count, cur);
    const size_t hdr = with_header ? (size_t)ZXC_HUF_TABLE_SIZE : 0;
    // +2: the packed-code emitter uses a 3-byte read-modify-write that may
    // touch up to 2 bytes past the payload end.
    if (UNLIKELY(hdr + payload + 2 > dst_cap)) return ZXC_ERROR_DST_TOO_SMALL;

    if (with_header) zxc_huf_pack_lengths(code_len, dst);
    uint8_t* const out = dst + hdr;
    ZXC_MEMSET(out, 0, payload + 2);

    // Emit MSB-first while descending. At a flat root, emit the code's last D
    // bits, its packed code, in one shot and stop. Batching the per-bit
    // read-modify-write buys nothing: accumulators would still touch memory
    // once per bit, and flat roots absorb the dense levels.
    for (size_t i = 0; i < n_literals; i++) {
        const uint8_t s = literals[i];
        const uint32_t c = codes[s];
        const int l = code_len[s];
        for (int d = 0; d < l; d++) {
            const int g = t->base[d] + (int)(c >> (l - d));
            const int fd = t->flat_d[g];
            if (fd) {
                const uint32_t p = cur[g];
                cur[g] += (uint32_t)fd;
                uint8_t* q = out + (p >> 3);
                const uint32_t sh = p & 7U;
                uint32_t w = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16);
                w |= (c & ((1U << fd) - 1U)) << sh; /* fd <= 8, sh <= 7: fits 24 bits */
                q[0] = (uint8_t)w;
                q[1] = (uint8_t)(w >> 8);
                q[2] = (uint8_t)(w >> 16);
                break;
            }
            const uint32_t bit = (c >> (l - 1 - d)) & 1U;
            const uint32_t p = cur[g]++;
            out[p >> 3] |= (uint8_t)(bit << (p & 7));
        }
    }
    return (int)(hdr + payload);
}

/**
 * @brief Encode a literal/token section (PivCo layout, inline lengths header).
 *
 * Emits the 128-byte packed code-length header followed by the per-node
 * branch runs. The caller supplies the histogram and code lengths it already
 * built for the selection step.
 *
 * @param[in]  literals   Symbols to encode (n_literals bytes).
 * @param[in]  n_literals Symbol count (> 0).
 * @param[in]  freq       Symbol histogram of @p literals.
 * @param[in]  code_len   Per-symbol code lengths (every symbol with
 *                        freq != 0 must have a code).
 * @param[out] dst        Destination buffer.
 * @param[in]  dst_cap    Destination capacity in bytes.
 * @return Encoded size in bytes, or a negative ZXC_ERROR_* value
 *         (ZXC_ERROR_DST_TOO_SMALL, ZXC_ERROR_CORRUPT_DATA).
 */
int zxc_huf_encode_section(const uint8_t* RESTRICT literals, const size_t n_literals,
                           const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                           uint8_t* RESTRICT dst, const size_t dst_cap) {
    zxc_pivco_tree_t t;
    uint32_t codes[ZXC_HUF_NUM_SYMBOLS];
    if (UNLIKELY(zxc_pivco_tree_build(code_len, &t) != 0)) return ZXC_ERROR_CORRUPT_DATA;
    zxc_pivco_codes(&t, codes);
    return zxc_pivco_encode_core(literals, n_literals, freq, code_len, &t, codes, dst, dst_cap, 1);
}

#ifndef ZXC_HUF_NO_DICT_SECTIONS
/**
 * @brief Encode a literal section against a shared dictionary table.
 *
 * Same payload as @ref zxc_huf_encode_section with the 128-byte lengths
 * header omitted: @p code_len / @p tree / @p codes come from the dictionary's
 * shared literal table, prebuilt ONCE at attach by @ref zxc_huf_dict_tree_build
 * (wire value enc_lit = 3).
 */
int zxc_huf_encode_section_dict(const uint8_t* RESTRICT literals, const size_t n_literals,
                                const uint32_t* RESTRICT freq, const uint8_t* RESTRICT code_len,
                                const zxc_pivco_tree_t* RESTRICT tree,
                                const uint32_t* RESTRICT codes, uint8_t* RESTRICT dst,
                                const size_t dst_cap) {
    return zxc_pivco_encode_core(literals, n_literals, freq, code_len, tree, codes, dst, dst_cap,
                                 0);
}
#endif /* !ZXC_HUF_NO_DICT_SECTIONS */
#endif /* !ZXC_HUF_NO_ENCODER */

// ISA-independent cold dict setup
#if defined(ZXC_VARIANT_PRIMARY)

/**
 * @brief Prebuild a dict table's decode/encode state (tree-at-attach).
 *
 * Unpacks the packed lengths and builds the tree and codes once, for every
 * block to reuse.
 */
int zxc_huf_dict_tree_build(const uint8_t* RESTRICT packed_lengths, zxc_pivco_tree_t* RESTRICT tree,
                            uint32_t* RESTRICT codes, uint8_t* RESTRICT code_len) {
    const int rc = zxc_huf_unpack_lengths(packed_lengths, code_len);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(zxc_pivco_tree_build(code_len, tree) != 0)) return ZXC_ERROR_CORRUPT_DATA;
    zxc_pivco_codes(tree, codes);
    return ZXC_OK;
}
#endif /* ZXC_VARIANT_PRIMARY */

#ifndef ZXC_HUF_NO_DECODER
/**
 * @brief Advances the merge cursors past one fixed-width step.
 *
 * Every fixed-width arm closes the same way: the step took @c pc bytes from the
 * right child and the rest from the left. Operates on the enclosing loop's
 * @c lp, @c rp and @c i, and expands @c pc twice, so pass a named value.
 */
#define ZXC_PIVCO_MERGE_STEP(w, pc) \
    do {                            \
        rp += (size_t)(pc);         \
        lp += (size_t)((w) - (pc)); \
        i += (w);                   \
    } while (0)

#if defined(ZXC_USE_NEON64) && !defined(__ARM_FEATURE_CSSC)
// Before FEAT_CSSC, AArch64 counts bits through a vector register: four
// instructions per byte in the merge loop, against one load from here.
#define ZXC_PC2(n) (n), (n) + 1, (n) + 1, (n) + 2
#define ZXC_PC4(n) ZXC_PC2(n), ZXC_PC2((n) + 1), ZXC_PC2((n) + 1), ZXC_PC2((n) + 2)
#define ZXC_PC6(n) ZXC_PC4(n), ZXC_PC4((n) + 1), ZXC_PC4((n) + 1), ZXC_PC4((n) + 2)
static const uint8_t zxc_pivco_popcnt8_tab[256] = {ZXC_PC6(0), ZXC_PC6(1), ZXC_PC6(1), ZXC_PC6(2)};
#undef ZXC_PC6
#undef ZXC_PC4
#undef ZXC_PC2
#define ZXC_PIVCO_POPCNT8(b) ((int)zxc_pivco_popcnt8_tab[b])
#elif defined(ZXC_USE_NEON64)
#define ZXC_PIVCO_POPCNT8(b) zxc_pivco_popcnt32(b)
#endif

/**
 * @brief Merge two adjacent child sequences under control bits.
 *
 * src[0..nl) is the left sequence, the right one follows it (children are
 * contiguous by construction). Control bits are LSB-first; bit 0 takes the
 * next left element, bit 1 the next right one. Speculative 16-byte loads read
 * up to 15 bytes past each cursor: callers guarantee read slack after the
 * level buffers. Writes stay within out[0..n).
 */
static ZXC_ALWAYS_INLINE void zxc_pivco_merge(uint8_t* RESTRICT out, const uint8_t* RESTRICT src,
                                              const size_t nl, const size_t n,
                                              const uint8_t* RESTRICT bits) {
    const uint8_t* L = src;
    const uint8_t* R = src + nl;
    size_t i = 0;
    size_t lp = 0;
    size_t rp = 0;
#if defined(ZXC_USE_NEON64)
    // 16 outputs per step: two-register TBL over {L[0..15], R[0..15]} with the
    // signed-index tables (see zxc_pivco_tables.h).
    while (i + 16 <= n) {
        const uint8_t b0 = bits[i >> 3];
        const uint8_t b1 = bits[(i >> 3) + 1];
        uint8x16x2_t tb;
        tb.val[0] = vld1q_u8(L + lp);
        tb.val[1] = vld1q_u8(R + rp);
        const size_t pc0 = (size_t)ZXC_PIVCO_POPCNT8(b0);
        const uint8x8_t ia = vld1_u8(zxc_pivco_idxa_u8[b0]);
        const uint8x8_t ib = vld1_u8(zxc_pivco_idxb_pre[pc0][b1]);
        vst1q_u8(out + i, vqtbl2q_u8(tb, vcombine_u8(ia, ib)));
        const size_t pc = pc0 + (size_t)ZXC_PIVCO_POPCNT8(b1);
        ZXC_PIVCO_MERGE_STEP(16, pc);
    }
#else /* x86 tiers */
#if defined(ZXC_USE_AVX512) && defined(__AVX512VBMI2__)
    // 64 outputs per step: the merge IS a pair of byte expands - L's bytes fill
    // the control word's 0-bit lanes, R's the 1-bit lanes. The masked expand
    // loads only touch the bytes they consume, so the speculative reads stay
    // fault-safe without extra buffer slack.
    const __m512i zero = _mm512_setzero_si512();
    while (i + 64 <= n) {
        uint64_t ctrl;
        ZXC_MEMCPY(&ctrl, bits + (i >> 3), 8);
        const __m512i vl =
            _mm512_mask_expandloadu_epi8(zero, (__mmask64)~ctrl, (const void*)(L + lp));
        const __m512i outv =
            _mm512_mask_expandloadu_epi8(vl, (__mmask64)ctrl, (const void*)(R + rp));
        _mm512_storeu_si512((void*)(out + i), outv);
        const int pc = zxc_pivco_popcnt64(ctrl);
        ZXC_PIVCO_MERGE_STEP(64, pc);
    }
#endif
#if defined(ZXC_USE_AVX512) || defined(ZXC_USE_AVX2) || \
    (defined(ZXC_USE_SSE2) && defined(__SSSE3__))
    // 16 outputs/step: pshufb(L, ix+0x70) | pshufb(R, ix-16) selects L[ix] or
    // R[ix-16] (out-of-range lanes zero out); 32/step unrolls it twice.
#if defined(ZXC_USE_AVX2)
    // Same thing at 256 bits, 32 outputs/step. Both selects take the index
    // unbiased: table lanes all sit in [0, 31], so pshufb masks to 4 bits and
    // bit 4 is the L/R selector - shifted into the sign it drives the blend,
    // and both bias vectors go away. L and R stay two 128-bit loads: the
    // second cursor is lp + (16 - pcA), never lp + 16.
    while (i + 32 <= n) {
        const uint8_t* cb = bits + (i >> 3);
        const size_t pcA0 = (size_t)zxc_pivco_popcnt32(cb[0]);
        const size_t pcA = pcA0 + (size_t)zxc_pivco_popcnt32(cb[1]);
        const size_t pcB0 = (size_t)zxc_pivco_popcnt32(cb[2]);
        const size_t pcB = pcB0 + (size_t)zxc_pivco_popcnt32(cb[3]);
        const size_t lpB = lp + (16 - pcA);
        const size_t rpB = rp + pcA;
        const __m256i vl = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(const void*)(L + lp))),
            _mm_loadu_si128((const __m128i*)(const void*)(L + lpB)), 1);
        const __m256i vr = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(const void*)(R + rp))),
            _mm_loadu_si128((const __m128i*)(const void*)(R + rpB)), 1);
        const __m128i ixA = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxa_u8[cb[0]]),
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxb_pre[pcA0][cb[1]]));
        const __m128i ixB = _mm_unpacklo_epi64(
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxa_u8[cb[2]]),
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxb_pre[pcB0][cb[3]]));
        const __m256i ix = _mm256_inserti128_si256(_mm256_castsi128_si256(ixA), ixB, 1);
        _mm256_storeu_si256(
            (__m256i*)(void*)(out + i),
            _mm256_blendv_epi8(_mm256_shuffle_epi8(vl, ix), _mm256_shuffle_epi8(vr, ix),
                               _mm256_slli_epi16(ix, 3)));
        lp = lpB + (16 - pcB);
        rp = rpB + pcB;
        i += 32;
    }
#else
    while (i + 32 <= n) {
        const uint8_t* cb = bits + (i >> 3);
        const size_t pcA0 = (size_t)zxc_pivco_popcnt32(cb[0]);
        const size_t pcA = pcA0 + (size_t)zxc_pivco_popcnt32(cb[1]);
        const size_t pcB0 = (size_t)zxc_pivco_popcnt32(cb[2]);
        const size_t pcB = pcB0 + (size_t)zxc_pivco_popcnt32(cb[3]);
        const size_t lpB = lp + (16 - pcA);
        const size_t rpB = rp + pcA;
        const __m128i vlA = _mm_loadu_si128((const __m128i*)(const void*)(L + lp));
        const __m128i vrA = _mm_loadu_si128((const __m128i*)(const void*)(R + rp));
        const __m128i vlB = _mm_loadu_si128((const __m128i*)(const void*)(L + lpB));
        const __m128i vrB = _mm_loadu_si128((const __m128i*)(const void*)(R + rpB));
        const __m128i iaA = _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxa_u8[cb[0]]);
        const __m128i ibA =
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxb_pre[pcA0][cb[1]]);
        const __m128i iaB = _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxa_u8[cb[2]]);
        const __m128i ibB =
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxb_pre[pcB0][cb[3]]);
        const __m128i ixA = _mm_unpacklo_epi64(iaA, ibA);
        const __m128i ixB = _mm_unpacklo_epi64(iaB, ibB);
        const __m128i selA =
            _mm_or_si128(_mm_shuffle_epi8(vlA, _mm_add_epi8(ixA, _mm_set1_epi8(0x70))),
                         _mm_shuffle_epi8(vrA, _mm_sub_epi8(ixA, _mm_set1_epi8(16))));
        const __m128i selB =
            _mm_or_si128(_mm_shuffle_epi8(vlB, _mm_add_epi8(ixB, _mm_set1_epi8(0x70))),
                         _mm_shuffle_epi8(vrB, _mm_sub_epi8(ixB, _mm_set1_epi8(16))));
        _mm_storeu_si128((__m128i*)(void*)(out + i), selA);
        _mm_storeu_si128((__m128i*)(void*)(out + i + 16), selB);
        lp = lpB + (16 - pcB);
        rp = rpB + pcB;
        i += 32;
    }
#endif
    while (i + 16 <= n) {
        const uint8_t b0 = bits[i >> 3];
        const uint8_t b1 = bits[(i >> 3) + 1];
        const __m128i vl = _mm_loadu_si128((const __m128i*)(const void*)(L + lp));
        const __m128i vr = _mm_loadu_si128((const __m128i*)(const void*)(R + rp));
        const int pc0 = zxc_pivco_popcnt32(b0);
        const __m128i ia = _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxa_u8[b0]);
        const __m128i ib =
            _mm_loadl_epi64((const __m128i*)(const void*)zxc_pivco_idxb_pre[pc0][b1]);
        const __m128i ix = _mm_unpacklo_epi64(ia, ib);
        const __m128i sell = _mm_shuffle_epi8(vl, _mm_add_epi8(ix, _mm_set1_epi8(0x70)));
        const __m128i selr = _mm_shuffle_epi8(vr, _mm_sub_epi8(ix, _mm_set1_epi8(16)));
        _mm_storeu_si128((__m128i*)(void*)(out + i), _mm_or_si128(sell, selr));
        const int pc = pc0 + zxc_pivco_popcnt32(b1);
        ZXC_PIVCO_MERGE_STEP(16, pc);
    }
#elif defined(ZXC_USE_NEON32)
    // 8 outputs per step: four-register VTBL over {L[0..7], -, R[0..7], -}. The
    // shared index tables address a 32-lane view, and an 8-output step only
    // touches lanes 0..7 and 16..23, so the two spare d-registers stay zero.
    while (i + 8 <= n) {
        const uint8_t b = bits[i >> 3];
        uint8x8x4_t tb;
        tb.val[0] = vld1_u8(L + lp);
        tb.val[1] = vdup_n_u8(0);
        tb.val[2] = vld1_u8(R + rp);
        tb.val[3] = vdup_n_u8(0);
        vst1_u8(out + i, vtbl4_u8(tb, vld1_u8(zxc_pivco_idxa_u8[b])));
        const int pc = zxc_pivco_popcnt32(b);
        ZXC_PIVCO_MERGE_STEP(8, pc);
    }
#endif
#endif /* x86 tiers */
    // Portable 8-output path: byte selects from a 24-byte scratch laid out
    // as the low half of the 32-lane view the shared index tables assume
    // (L at offset 0, R at offset 16).
    while (i + 8 <= n) {
        const uint8_t b = bits[i >> 3];
        uint8_t comb[24];
        ZXC_MEMCPY(comb, L + lp, 8);
        ZXC_MEMCPY(comb + 16, R + rp, 8);
        const uint8_t* ix = zxc_pivco_idxa_u8[b];
        for (int j = 0; j < 8; j++) out[i + (size_t)j] = comb[ix[j]];
        const int pc = zxc_pivco_popcnt32(b);
        ZXC_PIVCO_MERGE_STEP(8, pc);
    }
    while (i < n) {
        const int bit = (bits[i >> 3] >> (i & 7)) & 1;
        out[i++] = bit ? R[rp++] : L[lp++];
    }
}

#undef ZXC_PIVCO_MERGE_STEP
#undef ZXC_PIVCO_POPCNT8

/**
 * @brief Decode a flat subtree's packed D-bit code run into symbols.
 *
 * codes are packed LSB-first, D in [2, ZXC_HUF_MAX_CODE_LEN_ULTRA]; c2s maps
 * a packed path to its leaf symbol. SIMD paths cover D = 2..6 (in-register
 * unpack, then one table lookup over the subtree's 2^D entries); the scalar
 * bit-reader handles every D.
 */
static void zxc_pivco_unpack_flat(uint8_t* RESTRICT out, const size_t n, const int D,
                                  const uint8_t* RESTRICT bits, const uint8_t* RESTRICT c2s) {
    size_t i = 0;
#if defined(ZXC_USE_NEON64)
    if (D == 2) {
        uint8_t c2s16[16];
        for (int k = 0; k < 16; k++) c2s16[k] = c2s[k & 3];
        const uint8x16_t vc2s = vld1q_u8(c2s16);
        static const uint8_t rep4[16] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3};
        static const int8_t sh2[16] = {0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6, 0, -2, -4, -6};
        const uint8x16_t vrep = vld1q_u8(rep4);
        const int8x16_t vsh = vld1q_s8(sh2);
        const uint8x16_t vmask = vdupq_n_u8(0x03);
        while (i + 16 <= n) {
            uint8x16_t raw = vdupq_n_u8(0);
            raw = vreinterpretq_u8_u32(
                vsetq_lane_u32(zxc_le32(bits + ((i * 2) >> 3)), vreinterpretq_u32_u8(raw), 0));
            const uint8x16_t rep = vqtbl1q_u8(raw, vrep);
            const uint8x16_t codes = vandq_u8(vshlq_u8(rep, vsh), vmask);
            vst1q_u8(out + i, vqtbl1q_u8(vc2s, codes));
            i += 16;
        }
    } else if (D == 3) {
        // Odd D straddle bytes: build a 16-bit window {byte_j,byte_j+1} per lane
        // (byte_j = Di>>3), right-shift by Di&7, mask D bits. 16/step, two u16x8
        // halves sharing the shift vector. D=3: 6 source bytes.
        uint8_t c2s16[16];
        for (int k = 0; k < 16; k++) c2s16[k] = c2s[k & 7];
        const uint8x16_t vc2s = vld1q_u8(c2s16); /* 8 entries, padded to 16 */
        static const uint8_t idxA[16] = {0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3};
        static const uint8_t idxB[16] = {3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6};
        static const int16_t sh8[8] = {0, -3, -6, -1, -4, -7, -2, -5};
        const uint8x16_t vidxA = vld1q_u8(idxA);
        const uint8x16_t vidxB = vld1q_u8(idxB);
        const int16x8_t vsh = vld1q_s16(sh8);
        const uint16x8_t vmask = vdupq_n_u16(0x07);
        while (i + 16 <= n) {
            const size_t off = (i * 3) >> 3;
            const uint32_t w0 = zxc_le32(bits + off);
            const uint16_t w1 = zxc_le16(bits + off + 4); /* exactly 6 bytes read */
            uint8x16_t raw = vdupq_n_u8(0);
            raw = vreinterpretq_u8_u32(vsetq_lane_u32(w0, vreinterpretq_u32_u8(raw), 0));
            raw = vreinterpretq_u8_u16(vsetq_lane_u16(w1, vreinterpretq_u16_u8(raw), 2));
            const uint16x8_t winA = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxA));
            const uint16x8_t winB = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxB));
            const uint8x8_t cA = vmovn_u16(vandq_u16(vshlq_u16(winA, vsh), vmask));
            const uint8x8_t cB = vmovn_u16(vandq_u16(vshlq_u16(winB, vsh), vmask));
            vst1q_u8(out + i, vqtbl1q_u8(vc2s, vcombine_u8(cA, cB)));
            i += 16;
        }
    } else if (D == 4) {
        const uint8x16_t vc2s = vld1q_u8(c2s); /* 16 entries */
        static const uint8_t rep2[16] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7};
        static const int8_t sh4[16] = {0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4, 0, -4};
        const uint8x16_t vrep = vld1q_u8(rep2);
        const int8x16_t vsh = vld1q_s8(sh4);
        const uint8x16_t vmask = vdupq_n_u8(0x0F);
        while (i + 16 <= n) {
            uint8x16_t raw = vdupq_n_u8(0);
            raw = vreinterpretq_u8_u64(
                vsetq_lane_u64(zxc_le64(bits + ((i * 4) >> 3)), vreinterpretq_u64_u8(raw), 0));
            const uint8x16_t rep = vqtbl1q_u8(raw, vrep);
            const uint8x16_t codes = vandq_u8(vshlq_u8(rep, vsh), vmask);
            vst1q_u8(out + i, vqtbl1q_u8(vc2s, codes));
            i += 16;
        }
    } else if (D == 5) {
        // Same window scheme as D=3; c2s has 32 entries (vqtbl2q). 10 bytes.
        const uint8x16x2_t vc2s = vld1q_u8_x2(c2s);
        static const uint8_t idxA[16] = {0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5};
        static const uint8_t idxB[16] = {5, 6, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 8, 9, 9, 10};
        static const int16_t sh8[8] = {0, -5, -2, -7, -4, -1, -6, -3};
        const uint8x16_t vidxA = vld1q_u8(idxA);
        const uint8x16_t vidxB = vld1q_u8(idxB);
        const int16x8_t vsh = vld1q_s16(sh8);
        const uint16x8_t vmask = vdupq_n_u16(0x1F);
        while (i + 16 <= n) {
            const size_t off = (i * 5) >> 3;
            const uint64_t w0 = zxc_le64(bits + off);
            const uint16_t w1 = zxc_le16(bits + off + 8);
            uint8x16_t raw = vdupq_n_u8(0);
            raw = vreinterpretq_u8_u64(vsetq_lane_u64(w0, vreinterpretq_u64_u8(raw), 0));
            raw = vreinterpretq_u8_u16(vsetq_lane_u16(w1, vreinterpretq_u16_u8(raw), 4));
            const uint16x8_t winA = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxA));
            const uint16x8_t winB = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxB));
            const uint8x8_t cA = vmovn_u16(vandq_u16(vshlq_u16(winA, vsh), vmask));
            const uint8x8_t cB = vmovn_u16(vandq_u16(vshlq_u16(winB, vsh), vmask));
            vst1q_u8(out + i, vqtbl2q_u8(vc2s, vcombine_u8(cA, cB)));
            i += 16;
        }
    } else if (D == 6) {
        // Same window scheme as D=3; c2s has 64 entries (vqtbl4q). 12 bytes.
        const uint8x16x4_t vc2s = vld1q_u8_x4(c2s);
        static const uint8_t idxA[16] = {0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6};
        static const uint8_t idxB[16] = {6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12};
        static const int16_t sh8[8] = {0, -6, -4, -2, 0, -6, -4, -2};
        const uint8x16_t vidxA = vld1q_u8(idxA);
        const uint8x16_t vidxB = vld1q_u8(idxB);
        const int16x8_t vsh = vld1q_s16(sh8);
        const uint16x8_t vmask = vdupq_n_u16(0x3F);
        while (i + 16 <= n) {
            const size_t off = (i * 6) >> 3;
            const uint64_t w0 = zxc_le64(bits + off);
            const uint32_t w1 = zxc_le32(bits + off + 8);
            uint8x16_t raw = vdupq_n_u8(0);
            raw = vreinterpretq_u8_u64(vsetq_lane_u64(w0, vreinterpretq_u64_u8(raw), 0));
            raw = vreinterpretq_u8_u32(vsetq_lane_u32(w1, vreinterpretq_u32_u8(raw), 2));
            const uint16x8_t winA = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxA));
            const uint16x8_t winB = vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidxB));
            const uint8x8_t cA = vmovn_u16(vandq_u16(vshlq_u16(winA, vsh), vmask));
            const uint8x8_t cB = vmovn_u16(vandq_u16(vshlq_u16(winB, vsh), vmask));
            vst1q_u8(out + i, vqtbl4q_u8(vc2s, vcombine_u8(cA, cB)));
            i += 16;
        }
    }
#elif defined(ZXC_USE_NEON32)
    // d-register mirrors of the AArch64 kernels: 8 codes per step, c2s lookup
    // via VTBL (16-entry table = two d-registers).
    if (D == 2) {
        uint8_t c2s8[8];
        for (int k = 0; k < 8; k++) c2s8[k] = c2s[k & 3];
        const uint8x8_t vc2s = vld1_u8(c2s8);
        static const uint8_t rep4[8] = {0, 0, 0, 0, 1, 1, 1, 1};
        static const int8_t sh2[8] = {0, -2, -4, -6, 0, -2, -4, -6};
        const uint8x8_t vrep = vld1_u8(rep4);
        const int8x8_t vsh = vld1_s8(sh2);
        const uint8x8_t vmask = vdup_n_u8(0x03);
        while (i + 8 <= n) {
            const uint16_t w = (uint16_t)((uint16_t)bits[(i * 2) >> 3] |
                                          ((uint16_t)bits[((i * 2) >> 3) + 1] << 8));
            const uint8x8_t raw = vreinterpret_u8_u16(vdup_n_u16(w));
            const uint8x8_t rep = vtbl1_u8(raw, vrep);
            const uint8x8_t codes = vand_u8(vshl_u8(rep, vsh), vmask);
            vst1_u8(out + i, vtbl1_u8(vc2s, codes));
            i += 8;
        }
    } else if (D == 3) {
        // 8 codes/step. 3-bit codes straddle bytes, so build a 16-bit window
        // {byte_j, byte_j+1} per lane via two VTBLs, then extract bits [s,s+3)
        // by multiply-by-2^(13-s) then >>13 - ARMv7 has no per-lane u16 variable
        // shift. 8 codes fit in 3 source bytes.
        const uint8x8_t vc2s = vld1_u8(c2s); /* 8 entries (2^3) */
        static const uint8_t idxlo[8] = {0, 1, 0, 1, 0, 1, 1, 2};
        static const uint8_t idxhi[8] = {1, 2, 1, 2, 2, 3, 2, 3};
        static const uint16_t mul8[8] = {8192, 1024, 128, 4096, 512, 64, 2048, 256};
        const uint8x8_t vidxlo = vld1_u8(idxlo);
        const uint8x8_t vidxhi = vld1_u8(idxhi);
        const uint16x8_t vmul = vld1q_u16(mul8);
        const uint16x8_t vmask = vdupq_n_u16(0x07);
        while (i + 8 <= n) {
            const size_t off = (i * 3) >> 3;
            const uint32_t w = (uint32_t)bits[off] | ((uint32_t)bits[off + 1] << 8) |
                               ((uint32_t)bits[off + 2] << 16); /* exactly 3 bytes */
            const uint8x8_t raw = vreinterpret_u8_u32(vdup_n_u32(w));
            const uint8x8_t wlo = vtbl1_u8(raw, vidxlo);
            const uint8x8_t whi = vtbl1_u8(raw, vidxhi);
            const uint16x8_t win = vreinterpretq_u16_u8(vcombine_u8(wlo, whi));
            const uint16x8_t codes16 = vandq_u16(vshrq_n_u16(vmulq_u16(win, vmul), 13), vmask);
            vst1_u8(out + i, vtbl1_u8(vc2s, vmovn_u16(codes16)));
            i += 8;
        }
    } else if (D == 4) {
        /* Register by register: GCC has no AArch32 vld1_u8_x2/_x4 before 14.
         * Loaded once per call, so the tuple form bought nothing anyway. */
        uint8x8x2_t vc2s;
        vc2s.val[0] = vld1_u8(c2s);
        vc2s.val[1] = vld1_u8(c2s + 8);
        static const uint8_t rep2[8] = {0, 0, 1, 1, 2, 2, 3, 3};
        static const int8_t sh4[8] = {0, -4, 0, -4, 0, -4, 0, -4};
        const uint8x8_t vrep = vld1_u8(rep2);
        const int8x8_t vsh = vld1_s8(sh4);
        const uint8x8_t vmask = vdup_n_u8(0x0F);
        while (i + 8 <= n) {
            const uint32_t w = zxc_le32(bits + ((i * 4) >> 3));
            const uint8x8_t raw = vreinterpret_u8_u32(vdup_n_u32(w));
            const uint8x8_t rep = vtbl1_u8(raw, vrep);
            const uint8x8_t codes = vand_u8(vshl_u8(rep, vsh), vmask);
            vst1_u8(out + i, vtbl2_u8(vc2s, codes));
            i += 8;
        }
    } else if (D == 5) {
        // Same window scheme as D=3; c2s has 32 entries (VTBL4). 5 source bytes.
        // Register by register: see D == 4.
        uint8x8x4_t vc2s;
        vc2s.val[0] = vld1_u8(c2s);
        vc2s.val[1] = vld1_u8(c2s + 8);
        vc2s.val[2] = vld1_u8(c2s + 16);
        vc2s.val[3] = vld1_u8(c2s + 24);
        static const uint8_t idxlo[8] = {0, 1, 0, 1, 1, 2, 1, 2};
        static const uint8_t idxhi[8] = {2, 3, 3, 4, 3, 4, 4, 5};
        static const uint16_t mul8[8] = {2048, 64, 512, 16, 128, 1024, 32, 256};
        const uint8x8_t vidxlo = vld1_u8(idxlo);
        const uint8x8_t vidxhi = vld1_u8(idxhi);
        const uint16x8_t vmul = vld1q_u16(mul8);
        const uint16x8_t vmask = vdupq_n_u16(0x1F);
        while (i + 8 <= n) {
            const size_t off = (i * 5) >> 3;
            const uint64_t w = (uint64_t)zxc_le32(bits + off) |
                               ((uint64_t)bits[off + 4] << 32); /* exactly 5 bytes */
            const uint8x8_t raw = vcreate_u8(w);
            const uint16x8_t win =
                vreinterpretq_u16_u8(vcombine_u8(vtbl1_u8(raw, vidxlo), vtbl1_u8(raw, vidxhi)));
            const uint8x8_t codes =
                vmovn_u16(vandq_u16(vshrq_n_u16(vmulq_u16(win, vmul), 11), vmask));
            vst1_u8(out + i, vtbl4_u8(vc2s, codes));
            i += 8;
        }
    } else if (D == 6) {
        // Same window scheme; c2s has 64 entries: two VTBL4 halves, select by
        // code bit 5. 6 source bytes.
        uint8x8x4_t lo, hi;  // register by register: see D == 4
        lo.val[0] = vld1_u8(c2s);
        lo.val[1] = vld1_u8(c2s + 8);
        lo.val[2] = vld1_u8(c2s + 16);
        lo.val[3] = vld1_u8(c2s + 24);
        hi.val[0] = vld1_u8(c2s + 32);
        hi.val[1] = vld1_u8(c2s + 40);
        hi.val[2] = vld1_u8(c2s + 48);
        hi.val[3] = vld1_u8(c2s + 56);
        static const uint8_t idxlo[8] = {0, 1, 0, 1, 1, 2, 2, 3};
        static const uint8_t idxhi[8] = {3, 4, 3, 4, 4, 5, 5, 6};
        static const uint16_t mul8[8] = {1024, 16, 64, 256, 1024, 16, 64, 256};
        const uint8x8_t vidxlo = vld1_u8(idxlo);
        const uint8x8_t vidxhi = vld1_u8(idxhi);
        const uint16x8_t vmul = vld1q_u16(mul8);
        const uint16x8_t vmask = vdupq_n_u16(0x3F);
        while (i + 8 <= n) {
            const size_t off = (i * 6) >> 3;
            const uint64_t w = (uint64_t)zxc_le32(bits + off) |
                               ((uint64_t)zxc_le16(bits + off + 4) << 32); /* exactly 6 bytes */
            const uint8x8_t raw = vcreate_u8(w);
            const uint16x8_t win =
                vreinterpretq_u16_u8(vcombine_u8(vtbl1_u8(raw, vidxlo), vtbl1_u8(raw, vidxhi)));
            const uint8x8_t codes =
                vmovn_u16(vandq_u16(vshrq_n_u16(vmulq_u16(win, vmul), 10), vmask));
            const uint8x8_t sel =
                vbsl_u8(vcge_u8(codes, vdup_n_u8(32)), vtbl4_u8(hi, vsub_u8(codes, vdup_n_u8(32))),
                        vtbl4_u8(lo, codes));
            vst1_u8(out + i, sel);
            i += 8;
        }
    }
#elif defined(ZXC_USE_AVX512) || defined(ZXC_USE_AVX2) || \
    (defined(ZXC_USE_SSE2) && defined(__SSE4_1__))
#if defined(ZXC_USE_AVX512) && defined(__AVX512VBMI__)
    /* vpmultishiftqb reads an 8-bit field at an arbitrary bit offset: the
     * unaligned D-bit read, in one instruction. Two facts carry the rest -
     * 64 codes are exactly 8*D bytes and byte-aligned, so the tables are the
     * same every step; and only the low D bits of a field survive, so bytes
     * past 8*D are irrelevant and both accesses can be clamped to the run.
     * Clamping the store also ends the run, hence nothing narrower below. */
    if (D >= 2 && D <= 6) {
        uint8_t arr[64];
        uint8_t shf[64];
        for (int k = 0; k < 8; k++) {
            for (int j = 0; j < 8; j++) {
                arr[k * 8 + j] = (uint8_t)(k * D + j);
                shf[k * 8 + j] = (uint8_t)(j * D);
            }
        }
        const __m512i varr = _mm512_loadu_si512((const void*)arr);
        const __m512i vshf = _mm512_loadu_si512((const void*)shf);
        const __m512i vand = _mm512_set1_epi8((char)((1 << D) - 1));
        /* c2s holds 2^D entries and nothing is guaranteed past them. */
        const __mmask64 tm = (D == 6) ? ~(__mmask64)0 : (((__mmask64)1 << (1 << D)) - 1);
        const __m512i vc2s = _mm512_maskz_loadu_epi8(tm, (const void*)c2s);
        const size_t nbytes = zxc_pivco_run_bytes((uint32_t)n, (uint8_t)D);
        while (i < n) {
            const size_t off = ((size_t)i * (size_t)D) >> 3;
            const size_t avail = nbytes - off;
            const size_t left = n - i;
            const __mmask64 lm = (avail >= 64) ? ~(__mmask64)0 : (((__mmask64)1 << avail) - 1);
            const __mmask64 sm = (left >= 64) ? ~(__mmask64)0 : (((__mmask64)1 << left) - 1);
            const __m512i raw = _mm512_maskz_loadu_epi8(lm, (const void*)(bits + off));
            const __m512i q = _mm512_permutexvar_epi8(varr, raw);
            const __m512i codes = _mm512_and_si512(_mm512_multishift_epi64_epi8(vshf, q), vand);
            _mm512_mask_storeu_epi8((void*)(out + i), sm, _mm512_permutexvar_epi8(codes, vc2s));
            i += 64;
        }
        if (i > n) i = n;
    }
#else
#if defined(ZXC_USE_AVX2)
    /* Codes 16..31 start exactly 2*D bytes in, so the upper half runs the same
     * pattern over a shifted source: one shuffle vector serves both, and packus
     * leaves each half's codes in order in its own lane - no cross-lane fixup.
     * The bound keeps both 16-byte reads inside the run; the exact-length
     * 16-wide loops below take the tail. */
    if (D >= 2 && D <= 6) {
        uint8_t sa[16];
        uint8_t sb[16];
        uint16_t mu[8];
        for (int q = 0; q < 8; q++) {
            const int ba = (q * D) >> 3;
            sa[2 * q] = (uint8_t)ba;
            sa[2 * q + 1] = (uint8_t)(ba + 1);
            sb[2 * q] = (uint8_t)(ba + D); /* code q+8 sits D bytes further */
            sb[2 * q + 1] = (uint8_t)(ba + D + 1);
            mu[q] = (uint16_t)(1U << (16 - D - ((q * D) & 7)));
        }
        const __m256i vsa = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)sa));
        const __m256i vsb = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)sb));
        const __m256i vmu = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)mu));
        const __m256i vand = _mm256_set1_epi8((char)((1 << D) - 1));
        uint8_t tab[64];
        for (int e = 0; e < 64; e++) tab[e] = c2s[e & ((1 << D) - 1)];
        const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)tab));
        const __m256i t1 =
            _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)(tab + 16)));
        const __m256i t2 =
            _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)(tab + 32)));
        const __m256i t3 =
            _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(void*)(tab + 48)));
        const size_t nbytes = zxc_pivco_run_bytes((uint32_t)n, (uint8_t)D);
        while (i + 32 <= n && ((size_t)i * (size_t)D >> 3) + (size_t)(2 * D) + 16 <= nbytes) {
            const uint8_t* src = bits + ((size_t)i * (size_t)D >> 3);
            const __m256i raw = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(const void*)src)),
                _mm_loadu_si128((const __m128i*)(const void*)(src + 2 * D)), 1);
            const __m256i ca =
                _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, vsa), vmu), 16 - D);
            const __m256i cb =
                _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, vsb), vmu), 16 - D);
            const __m256i codes = _mm256_and_si256(_mm256_packus_epi16(ca, cb), vand);
            __m256i sym;
            if (D <= 4) {
                sym = _mm256_shuffle_epi8(t0, codes);
            } else {
                const __m256i b4 = _mm256_slli_epi16(codes, 3); /* code bit 4 -> sign */
                const __m256i lo = _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, codes),
                                                      _mm256_shuffle_epi8(t1, codes), b4);
                if (D == 5) {
                    sym = lo;
                } else {
                    const __m256i hi = _mm256_blendv_epi8(_mm256_shuffle_epi8(t2, codes),
                                                          _mm256_shuffle_epi8(t3, codes), b4);
                    sym = _mm256_blendv_epi8(lo, hi, _mm256_slli_epi16(codes, 2));
                }
            }
            _mm256_storeu_si256((__m256i*)(void*)(out + i), sym);
            i += 32;
        }
    }
#endif
    if (D == 4) {
        const __m128i vc2s = _mm_loadu_si128((const __m128i*)(const void*)c2s);
        const __m128i vrep = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        const __m128i vmask = _mm_set1_epi8(0x0F);
        // even lanes keep low nibble, odd lanes take the high nibble: shift the
        // replicated bytes right by 4 via a 16-bit shift + odd-lane select.
        const __m128i vodd = _mm_set1_epi16(0x0F00 - 0x0F00 + (short)0xFF00);
        while (i + 16 <= n) {
            const __m128i raw =
                _mm_loadl_epi64((const __m128i*)(const void*)(bits + ((i * 4) >> 3)));
            const __m128i rep = _mm_shuffle_epi8(raw, vrep);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(rep, 4), _mm_set1_epi8(0x0F));
            const __m128i lo = _mm_and_si128(rep, vmask);
            const __m128i codes = _mm_blendv_epi8(lo, hi, vodd);
            _mm_storeu_si128((__m128i*)(void*)(out + i), _mm_shuffle_epi8(vc2s, codes));
            i += 16;
        }
    } else if (D == 2) {
        // 16 codes from 4 bytes. SSE has no per-lane byte shift, so shift by
        // multiply: (b << (6 - 2j)) >> 6 keeps bits [2j+1:2j]. Bytes spread to
        // u16 lanes, times {64,16,4,1}, shifted, then packed back.
        uint8_t c2s16[16];
        for (int k = 0; k < 16; k++) c2s16[k] = c2s[k & 3];
        const __m128i vc2s = _mm_loadu_si128((const __m128i*)(const void*)c2s16);
        const __m128i vspreadA =
            _mm_setr_epi8(0, (char)0x80, 0, (char)0x80, 0, (char)0x80, 0, (char)0x80, 1, (char)0x80,
                          1, (char)0x80, 1, (char)0x80, 1, (char)0x80);
        const __m128i vspreadB =
            _mm_setr_epi8(2, (char)0x80, 2, (char)0x80, 2, (char)0x80, 2, (char)0x80, 3, (char)0x80,
                          3, (char)0x80, 3, (char)0x80, 3, (char)0x80);
        const __m128i vmul = _mm_setr_epi16(64, 16, 4, 1, 64, 16, 4, 1);
        while (i + 16 <= n) {
            const __m128i raw = _mm_cvtsi32_si128(
                (int)((uint32_t)bits[(i * 2) >> 3] | ((uint32_t)bits[((i * 2) >> 3) + 1] << 8) |
                      ((uint32_t)bits[((i * 2) >> 3) + 2] << 16) |
                      ((uint32_t)bits[((i * 2) >> 3) + 3] << 24)));
            const __m128i a16 =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, vspreadA), vmul), 6);
            const __m128i b16 =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, vspreadB), vmul), 6);
            const __m128i codes = _mm_and_si128(_mm_packus_epi16(a16, b16), _mm_set1_epi8(3));
            _mm_storeu_si128((__m128i*)(void*)(out + i), _mm_shuffle_epi8(vc2s, codes));
            i += 16;
        }
    } else if (D == 3) {
        // 16-bit window {byte_j,byte_j+1} per lane (byte_j = Di>>3); SSE has no
        // per-lane u16 shift, so extract bits [s,s+D) of window w by w*2^(16-D-s)
        // (field lands in the top D bits) then >>(16-D); s_j = Dj&7. D=3: 6 bytes.
        uint8_t c2s16[16];
        for (int k = 0; k < 16; k++) c2s16[k] = c2s[k & 7];
        const __m128i vc2s = _mm_loadu_si128((const __m128i*)(const void*)c2s16);
        const __m128i shufA = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 1, 2, 1, 2, 1, 2, 2, 3, 2, 3);
        const __m128i shufB = _mm_setr_epi8(3, 4, 3, 4, 3, 4, 4, 5, 4, 5, 4, 5, 5, 6, 5, 6);
        const __m128i vmul = _mm_setr_epi16(8192, 1024, 128, 4096, 512, 64, 2048, 256);
        while (i + 16 <= n) {
            const size_t off = (i * 3) >> 3;
            uint32_t w0;
            uint16_t w1;
            ZXC_MEMCPY(&w0, bits + off, 4);
            ZXC_MEMCPY(&w1, bits + off + 4, 2); /* exactly 6 bytes read */
            const __m128i raw = _mm_insert_epi16(_mm_cvtsi32_si128((int)w0), (int16_t)w1, 2);
            const __m128i cA =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufA), vmul), 13);
            const __m128i cB =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufB), vmul), 13);
            const __m128i codes = _mm_and_si128(_mm_packus_epi16(cA, cB), _mm_set1_epi8(7));
            _mm_storeu_si128((__m128i*)(void*)(out + i), _mm_shuffle_epi8(vc2s, codes));
            i += 16;
        }
    } else if (D == 5) {
        // c2s has 32 entries: pshufb does 16, so select lo/hi by code bit 4.
        const __m128i vlo = _mm_loadu_si128((const __m128i*)(const void*)c2s);
        const __m128i vhi = _mm_loadu_si128((const __m128i*)(const void*)(c2s + 16));
        const __m128i shufA = _mm_setr_epi8(0, 1, 0, 1, 1, 2, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5);
        const __m128i shufB = _mm_setr_epi8(5, 6, 5, 6, 6, 7, 6, 7, 7, 8, 8, 9, 8, 9, 9, 10);
        const __m128i vmul = _mm_setr_epi16(2048, 64, 512, 16, 128, 1024, 32, 256);
        while (i + 16 <= n) {
            const size_t off = (i * 5) >> 3;
            uint16_t w1;
            ZXC_MEMCPY(&w1, bits + off + 8, 2); /* 10 source bytes */
            const __m128i raw = _mm_insert_epi16(
                _mm_loadl_epi64((const __m128i*)(const void*)(bits + off)), (int16_t)w1, 4);
            const __m128i cA =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufA), vmul), 11);
            const __m128i cB =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufB), vmul), 11);
            const __m128i codes = _mm_and_si128(_mm_packus_epi16(cA, cB), _mm_set1_epi8(0x1F));
            const __m128i sel =
                _mm_blendv_epi8(_mm_shuffle_epi8(vlo, codes), _mm_shuffle_epi8(vhi, codes),
                                _mm_slli_epi16(codes, 3));
            _mm_storeu_si128((__m128i*)(void*)(out + i), sel);
            i += 16;
        }
    } else if (D == 6) {
        // c2s has 64 entries: 4 pshufb sub-tables, select by code bits 4-5.
        const __m128i t0 = _mm_loadu_si128((const __m128i*)(const void*)c2s);
        const __m128i t1 = _mm_loadu_si128((const __m128i*)(const void*)(c2s + 16));
        const __m128i t2 = _mm_loadu_si128((const __m128i*)(const void*)(c2s + 32));
        const __m128i t3 = _mm_loadu_si128((const __m128i*)(const void*)(c2s + 48));
        const __m128i shufA = _mm_setr_epi8(0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6);
        const __m128i shufB = _mm_setr_epi8(6, 7, 6, 7, 7, 8, 8, 9, 9, 10, 9, 10, 10, 11, 11, 12);
        const __m128i vmul = _mm_setr_epi16(1024, 16, 64, 256, 1024, 16, 64, 256);
        while (i + 16 <= n) {
            const size_t off = (i * 6) >> 3;
            uint32_t w1;
            ZXC_MEMCPY(&w1, bits + off + 8, 4); /* 12 source bytes */
            const __m128i raw = _mm_insert_epi32(
                _mm_loadl_epi64((const __m128i*)(const void*)(bits + off)), (int)w1, 2);
            const __m128i cA =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufA), vmul), 10);
            const __m128i cB =
                _mm_srli_epi16(_mm_mullo_epi16(_mm_shuffle_epi8(raw, shufB), vmul), 10);
            const __m128i codes = _mm_and_si128(_mm_packus_epi16(cA, cB), _mm_set1_epi8(0x3F));
            const __m128i m4 = _mm_slli_epi16(codes, 3);
            const __m128i lo =
                _mm_blendv_epi8(_mm_shuffle_epi8(t0, codes), _mm_shuffle_epi8(t1, codes), m4);
            const __m128i hi =
                _mm_blendv_epi8(_mm_shuffle_epi8(t2, codes), _mm_shuffle_epi8(t3, codes), m4);
            _mm_storeu_si128((__m128i*)(void*)(out + i),
                             _mm_blendv_epi8(lo, hi, _mm_slli_epi16(codes, 2)));
            i += 16;
        }
    }
#endif /* AVX-512 VBMI, else AVX2 + SSE */
#endif
    // Generic scalar bit-reader (any D).
    {
        uint64_t bitpos = i * (uint64_t)D;
        const uint32_t m = (1U << D) - 1U;
        const size_t fbytes = (size_t)(((uint64_t)n * (uint64_t)D + 7U) >> 3);
        while (i < n) {
            const size_t byte = (size_t)(bitpos >> 3);
            uint32_t w = bits[byte];
            if (byte + 1 < fbytes) w |= (uint32_t)bits[byte + 1] << 8;
            if (D > 8 && byte + 2 < fbytes) w |= (uint32_t)bits[byte + 2] << 16;
            out[i++] = c2s[(w >> (bitpos & 7U)) & m];
            bitpos += (uint64_t)D;
        }
    }
}

/**
 * @brief Direct emission for a node whose two children are BOTH leaves.
 *
 * out[k] = bit_k ? sym1 : sym0, i.e. sym0 ^ (delta & mask(bit_k)). Skips
 * materialising the two child runs entirely (idea from the PivCo reference
 * implementation: sequential stores + bit-test/XOR-blend beat a table merge
 * of two constant runs by 2-3x).
 */
static ZXC_ALWAYS_INLINE void zxc_pivco_emit_leaf_pair(uint8_t* RESTRICT out, const size_t n,
                                                       const uint8_t sym0, const uint8_t sym1,
                                                       const uint8_t* RESTRICT bits) {
    size_t i = 0;
#if defined(ZXC_USE_NEON64)
    const uint8x16_t vsym0 = vdupq_n_u8(sym0);
    const uint8x16_t vdelta = vdupq_n_u8((uint8_t)(sym0 ^ sym1));
    static const uint8_t rep_idx[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const uint8_t bit_sel[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t vrep = vld1q_u8(rep_idx);
    const uint8x16_t vsel = vld1q_u8(bit_sel);
    while (i + 16 <= n) {
        uint8x16_t ctrl = vdupq_n_u8(0);
        ctrl = vsetq_lane_u8(bits[i >> 3], ctrl, 0);
        ctrl = vsetq_lane_u8(bits[(i >> 3) + 1], ctrl, 1);
        const uint8x16_t rep = vqtbl1q_u8(ctrl, vrep);
        const uint8x16_t mask = vtstq_u8(rep, vsel);
        vst1q_u8(out + i, veorq_u8(vsym0, vandq_u8(vdelta, mask)));
        i += 16;
    }
#elif defined(ZXC_USE_NEON32)
    const uint8x8_t vsym0 = vdup_n_u8(sym0);
    const uint8x8_t vdelta = vdup_n_u8((uint8_t)(sym0 ^ sym1));
    static const uint8_t bit_sel8[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x8_t vsel = vld1_u8(bit_sel8);
    while (i + 8 <= n) {
        const uint8x8_t mask = vtst_u8(vdup_n_u8(bits[i >> 3]), vsel);
        vst1_u8(out + i, veor_u8(vsym0, vand_u8(vdelta, mask)));
        i += 8;
    }
#elif defined(ZXC_USE_AVX512) || defined(ZXC_USE_AVX2) || \
    (defined(ZXC_USE_SSE2) && defined(__SSSE3__))
#if defined(ZXC_USE_AVX512)
    /* The control word is already the blend mask; the masked store takes the
     * tail, hence nothing narrower below. */
    {
        const __m512i z0 = _mm512_set1_epi8((char)sym0);
        const __m512i z1 = _mm512_set1_epi8((char)sym1);
        while (i < n) {
            const size_t left = n - i;
            const size_t cb = (left + 7) >> 3;
            uint64_t ctrl = 0;
            ZXC_MEMCPY(&ctrl, bits + (i >> 3), cb < 8 ? cb : 8); /* not past the run */
            const __mmask64 sm = (left >= 64) ? ~(__mmask64)0 : (((__mmask64)1 << left) - 1);
            _mm512_mask_storeu_epi8((void*)(out + i), sm,
                                    _mm512_mask_blend_epi8((__mmask64)ctrl, z0, z1));
            i += 64;
        }
        if (i > n) i = n;
    }
#else
#if defined(ZXC_USE_AVX2)
    /* Broadcasting the control dword lets each 128-bit half pick its own two
     * bytes out of it. */
    {
        const __m256i y0 = _mm256_set1_epi8((char)sym0);
        const __m256i ydelta = _mm256_set1_epi8((char)(uint8_t)(sym0 ^ sym1));
        const __m256i yrep = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
                                              2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i ysel =
            _mm256_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128,
                             1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
        while (i + 32 <= n) {
            uint32_t c4;
            ZXC_MEMCPY(&c4, bits + (i >> 3), 4);
            const __m256i rep = _mm256_shuffle_epi8(_mm256_set1_epi32((int)c4), yrep);
            const __m256i mask = _mm256_cmpeq_epi8(_mm256_and_si256(rep, ysel), ysel);
            _mm256_storeu_si256((__m256i*)(void*)(out + i),
                                _mm256_xor_si256(y0, _mm256_and_si256(ydelta, mask)));
            i += 32;
        }
    }
#endif
    const __m128i vsym0 = _mm_set1_epi8((char)sym0);
    const __m128i vdelta = _mm_set1_epi8((char)(uint8_t)(sym0 ^ sym1));
    const __m128i vrep = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i vsel =
        _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    while (i + 16 <= n) {
        const __m128i ctrl = _mm_cvtsi32_si128(bits[i >> 3] | ((int)bits[(i >> 3) + 1] << 8));
        const __m128i rep = _mm_shuffle_epi8(ctrl, vrep);
        // lanes where the selected bit is set -> 0xFF
        const __m128i mask = _mm_cmpeq_epi8(_mm_and_si128(rep, vsel), vsel);
        _mm_storeu_si128((__m128i*)(void*)(out + i),
                         _mm_xor_si128(vsym0, _mm_and_si128(vdelta, mask)));
        i += 16;
    }
#endif /* AVX-512, else AVX2 + SSE */
#endif
    while (i < n) {
        const int bit = (bits[i >> 3] >> (i & 7)) & 1;
        out[i++] = bit ? sym1 : sym0;
    }
}

/**
 * @brief Symbols to emit for a node of @p count: whole SIMD steps if possible.
 *
 * The kernels finish a partial step one symbol at a time. Emitting the garbage
 * that completes it is harmless: nodes of a level are written left to right, so
 * the next one overwrites it, and the level buffers have 16 bytes of slack.
 * The bits past the run must still be in the payload, @p avail bytes from it.
 */
static ZXC_ALWAYS_INLINE size_t zxc_pivco_whole_steps(const uint32_t count, const uint8_t flat_d,
                                                      const size_t avail) {
#if defined(ZXC_USE_NEON64) || defined(ZXC_USE_NEON32) || defined(ZXC_USE_AVX512) || \
    defined(ZXC_USE_AVX2) || (defined(ZXC_USE_SSE2) && defined(__SSSE3__))
    const uint32_t whole = (count + 15U) & ~15U;
    if (flat_d <= ZXC_PIVCO_UNPACK_FLAT_SIMD_MAX && zxc_pivco_run_bytes(whole, flat_d) <= avail)
        return whole;
#else
    (void)flat_d;
    (void)avail;
#endif
    return count;
}

/**
 * @brief Shared PivCo section decoder body (code lengths already unpacked).
 *
 * Pass 1 (sizing) walks the wire order once: each internal node's bit run is
 * located, bounds-checked and popcounted, which yields both children's symbol
 * counts. Pass 2 rebuilds sequences bottom-up, one level at a time,
 * ping-ponging between dst (even depths, depth 0 = final output) and scratch
 * (odd depths); a level's writes never alias its reads. A flat root's leaves,
 * stored in packed-code order, are its code -> symbol table.
 */
static int zxc_pivco_decode_core(const uint8_t* RESTRICT payload, const size_t payload_size,
                                 uint8_t* RESTRICT dst, const size_t n,
                                 const zxc_pivco_tree_t* RESTRICT t, uint8_t* RESTRICT scratch) {
    // No symbol means no run to read; the caller has validated the table.
    if (UNLIKELY(n == 0)) return ZXC_OK;

    // Pass 1, in wire order: node counts from the partition bits, and where
    // each depth's runs start. Leaf-pair children (emitted by their parent) and
    // a flat root's inside get count 0: empty runs, nothing to flag.
    uint32_t count[ZXC_PIVCO_NODE_SLOTS];
    const uint8_t* lvl_run[ZXC_HUF_MAX_CODE_LEN_ULTRA];
    const int slot = t->node_base[t->max_depth + 1];
    count[0] = (uint32_t)n;
    count[slot] = 0;
    const uint8_t* p = payload;
    const uint8_t* const pend = payload + payload_size;
    for (int d = 0; d < t->max_depth; d++) {
        lvl_run[d] = p;
        const int L = zxc_pivco_leaves(t, d);
        const int N = t->node_base[d + 1] - t->node_base[d];
        const int Lc = zxc_pivco_leaves(t, d + 1);
        const uint32_t* const cnt = count + t->node_base[d];
        uint32_t* const ccnt = count + t->node_base[d + 1];
        const uint8_t* const fd = t->flat_d + t->node_base[d];
        for (int i = L; i < N; i++) {
            const uint32_t c = cnt[i];
            const int k2 = 2 * (i - L); /* first child */
            if (fd[i]) {
                // Packed-code run: no partition below, nothing to popcount.
                const size_t fbytes = zxc_pivco_run_bytes(c, fd[i]);
                if (UNLIKELY((size_t)(pend - p) < fbytes)) return ZXC_ERROR_CORRUPT_DATA;
                p += fbytes;
                ccnt[k2] = 0;
                ccnt[k2 + 1] = 0;
                continue;
            }
            const size_t nbytes = zxc_pivco_run_bytes(c, 0); /* merge node: c partition bits */
            if (UNLIKELY((size_t)(pend - p) < nbytes)) return ZXC_ERROR_CORRUPT_DATA;
            // popcount of the c valid bits = the right child's count. The last
            // word drops what follows the run: padding bits would inflate `ones`.
            uint32_t ones = 0;
            const uint8_t* q = p;
            for (uint32_t left = c >> 6; left; left--, q += 8)
                ones += (uint32_t)zxc_pivco_popcnt64(zxc_le64(q));
            if (c & 63U) {
                uint8_t last[8] = {0};
                if (UNLIKELY(pend - q < 8)) {
                    ZXC_MEMCPY(last, q, (size_t)(pend - q));
                    q = last;
                }
                ones += (uint32_t)zxc_pivco_popcnt64(zxc_le64(q) & ((1ULL << (c & 63U)) - 1U));
            }
            p += nbytes;
            if (UNLIKELY(ones > c)) return ZXC_ERROR_CORRUPT_DATA;
            const int leaf_pair = k2 + 1 < Lc;
            ccnt[k2] = leaf_pair ? 0 : c - ones;
            ccnt[k2 + 1] = leaf_pair ? 0 : ones;
        }
    }
    // The slot stands for the lone-symbol root's missing child: no 1 bits.
    if (UNLIKELY(count[slot] != 0)) return ZXC_ERROR_CORRUPT_DATA;

    // Pass 2, bottom-up. Runs and children follow position order, so two
    // running offsets replace per-node tables.
    for (int d = t->max_depth; d >= 0; d--) {
        uint8_t* const buf_d = (d & 1) ? scratch : dst;
        const uint8_t* const buf_c = (d & 1) ? dst : scratch; /* children at d+1 (read-only) */
        const int L = zxc_pivco_leaves(t, d);
        const int N = t->node_base[d + 1] - t->node_base[d];
        const uint32_t* const cnt = count + t->node_base[d];
        const uint8_t* const sym = t->syms + t->leaf_base[d];
        size_t off = 0;
        for (int i = 0; i < L; i++) {
            if (cnt[i]) ZXC_MEMSET(buf_d + off, sym[i], cnt[i]);
            off += cnt[i];
        }
        if (d == t->max_depth) continue; /* leaves only, as in pass 1 */
        const uint8_t* run = lvl_run[d];
        const uint32_t* const ccnt = count + t->node_base[d + 1];
        const uint8_t* const csym = t->syms + t->leaf_base[d + 1];
        const int Lc = zxc_pivco_leaves(t, d + 1);
        const uint8_t* const fd = t->flat_d + t->node_base[d];
        size_t coff = 0;
        for (int i = L; i < N; i++) {
            const uint32_t c = cnt[i];
            const int k2 = 2 * (i - L);
            if (c) {
                const size_t w = zxc_pivco_whole_steps(c, fd[i], (size_t)(pend - run));
                if (fd[i]) {
                    const int D = fd[i];
                    const int leaves = zxc_pivco_flat_leaves(t, t->node_base[d] + i, d, D);
                    zxc_pivco_unpack_flat(buf_d + off, w, D, run, t->syms + leaves);
                } else if (k2 + 1 < Lc) {
                    zxc_pivco_emit_leaf_pair(buf_d + off, w, csym[k2], csym[k2 + 1], run);
                } else {
                    // MSan keeps the shadow of the bytes a shuffle loads but never selects.
                    ZXC_MSAN_UNPOISON(buf_c + coff + c, w - c + 16);
                    zxc_pivco_merge(buf_d + off, buf_c + coff, ccnt[k2], w, run);
                }
            }
            run += zxc_pivco_run_bytes(c, fd[i]);
            off += c;
            coff += ccnt[k2] + ccnt[k2 + 1];
        }
    }
    return ZXC_OK;
}

/**
 * @brief Decode a literal/token section (PivCo layout, inline lengths header).
 *
 * Unpacks and validates the 128-byte code-length header, then runs the
 * bottom-up merge decoder.
 *
 * @param[in]  payload      Section bytes (header + node runs).
 * @param[in]  payload_size Section size in bytes.
 * @param[out] dst          Receives the @p n decoded symbols; needs
 *                          ZXC_PAD_SIZE bytes of write slack past @p n.
 * @param[in]  n            Expected symbol count.
 * @param[in]  scratch      Level ping-pong buffer with at least
 *                          n + ZXC_PIVCO_SCRATCH_PAD bytes.
 * @return ZXC_OK or ZXC_ERROR_CORRUPT_DATA.
 */
int zxc_huf_decode_section(const uint8_t* RESTRICT payload, const size_t payload_size,
                           uint8_t* RESTRICT dst, const size_t n, uint8_t* RESTRICT scratch) {
    if (UNLIKELY(payload_size < (size_t)ZXC_HUF_TABLE_SIZE)) return ZXC_ERROR_CORRUPT_DATA;
    uint8_t code_len[ZXC_HUF_NUM_SYMBOLS];
    const int rc = zxc_huf_unpack_lengths(payload, code_len);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    zxc_pivco_tree_t t;
    if (UNLIKELY(zxc_pivco_tree_build(code_len, &t) != 0)) return ZXC_ERROR_CORRUPT_DATA;
    return zxc_pivco_decode_core(payload + ZXC_HUF_TABLE_SIZE, payload_size - ZXC_HUF_TABLE_SIZE,
                                 dst, n, &t, scratch);
}

#ifndef ZXC_HUF_NO_DICT_SECTIONS
/**
 * @brief Decode a shared-dictionary literal section (no inline header).
 *
 * Same as @ref zxc_huf_decode_section, but against the dictionary's PivCo
 * @p tree, prebuilt ONCE at attach time by @ref zxc_huf_dict_tree_build (wire
 * value enc_lit = 3): no per-block unpack or tree rebuild.
 */
int zxc_huf_decode_section_dict(const uint8_t* RESTRICT payload, const size_t payload_size,
                                uint8_t* RESTRICT dst, const size_t n,
                                const zxc_pivco_tree_t* RESTRICT tree, uint8_t* RESTRICT scratch) {
    return zxc_pivco_decode_core(payload, payload_size, dst, n, tree, scratch);
}
#endif /* !ZXC_HUF_NO_DICT_SECTIONS */
#endif /* !ZXC_HUF_NO_DECODER */
