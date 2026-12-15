// SPDX-License-Identifier: BSD-3-Clause
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 */

/**
 * @file zxc_seekable.c
 * @brief Seekable archive reader (random-access decompression) and seek table writer.
 *
 * The seek table is a standard ZXC block (type = ZXC_BLOCK_SEK) appended
 * between the EOF block and the file footer. It records where every block
 * starts, so a byte range costs one small table read plus the blocks it
 * covers; no table stays resident and opening costs two reads per frame, plus one
 * for the last frame's EOF and SEK headers.
 *
 * On-disk layout of a SEK block, for N blocks in G = ceil(N / 64) groups:
 *
 *   [Block Header (8B)]   block_type=SEK, block_flags=0, comp_size=(u32)(T ^ T >> 32),
 *                         T = G*8 + N*4 the table's byte size
 *   G x group:
 *     [Anchor (8B)]       byte offset (u64 LE) of the group's first block
 *     [<= 64 x Size (4B)] on-disk size (u32 LE) of each of its blocks
 *
 * Anchor + sizes lands on the next anchor (the EOF block for the last group); the
 * reader checks each group alone. N comes from the footer: the header's 32-bit
 * field does not bound it.
 *
 * Detection from the end, frame by frame:
 *   1. Parse the footer back from its last byte => total_decompressed_size and
 *      the frame's compressed size, so where its header starts
 *   2. The header: block_size, and HAS_SEEK_TABLE, without which the archive
 *      is not seekable
 *   3. Derive num_blocks = ceil(total_decomp / block_size)
 *   4. Groups are read and checked on access, with the EOF and SEK block
 *      headers ahead of them
 */

#include "../../include/zxc_seekable.h"

#include "../../include/zxc_dict.h"
#include "../../include/zxc_error.h"
#include "zxc_internal.h"
#include "zxc_threads.h"

// =========================================================================
// Seekable Reader (Opaque Handle)
// =========================================================================

/**
 * @struct zxc_seek_frame_t
 * @brief One frame of the archive: where it lies, in bytes and in blocks.
 */
typedef struct {
    uint64_t base;         /* archive offset of its file header */
    uint64_t decomp_base;  /* decompressed offset of its first byte */
    uint64_t block_base;   /* archive-wide index of its first block */
    uint64_t num_blocks;   /* ceil(total_decomp / block_size) */
    uint64_t total_decomp; /* from its footer */
    uint64_t table_off;    /* first table entry, absolute */
    uint64_t eof_off;      /* EOF block header, relative to base like the anchors */
    uint64_t entry_max;    /* largest legal block on disk: header + block_size + checksum */
    uint32_t block_size;   /* a power of 2 in [4 KB, 2 MB] */
    uint32_t dict_id;      /* meaningful when has_dict */
    int has_dict;
    int has_checksums;
} zxc_seek_frame_t;

/** Most frames a handle indexes: bounds the reads and memory of an open. */
#define ZXC_SEEK_MAX_FRAMES (1U << 20)

/** EOF and SEK block headers, ahead of a frame's table: checked when it is read. */
#define ZXC_SEEK_TAIL_HDRS (2 * ZXC_BLOCK_HEADER_SIZE)

/** @brief An installed dictionary, owned copy. */
typedef struct {
    uint8_t* data;
    size_t size;
    uint32_t id;
    int has_huf;
    uint8_t huf[ZXC_HUF_TABLE_SIZE]; /* shared literal table, when has_huf */
} zxc_seek_dict_t;

/** @brief A decoder's state: context, the dictionary it holds, block scratch. */
typedef struct {
    zxc_cctx_t dctx;             /* sized for the handle's largest block and dictionary */
    const zxc_seek_dict_t* held; /* the dictionary dctx holds, NULL for none */
    uint8_t* buf;                /* compressed-block scratch, a reader's only */
    size_t cap;                  /* capacity of buf */
    int ready;                   /* dctx is carved */
} zxc_seek_reader_t;

struct zxc_seekable_s {
    // Source - exactly one of {src, reader.read_at} is set. The FILE* variant
    // wraps pread() in its own reader ctx, indistinguishable from here.
    const uint8_t* src;
    uint64_t src_size;
    zxc_reader_t reader; /* user-supplied callback reader; read_at == NULL when unused */

    // Reader context owned by the handle and freed in zxc_seekable_free, set by
    // the thin wrappers. NULL when the caller owns reader.ctx itself.
    void* owned_reader_ctx;

    // Frames in archive order; their tables stay on disk.
    zxc_seek_frame_t* frames;
    size_t num_frames;
    uint64_t num_blocks;     /* over every frame */
    uint64_t total_decomp;   /* over every frame */
    uint32_t max_block_size; /* sizes the decoding contexts */

    int verify_checksums; /* caller's switch; needs the frame's checksums too */

    // Reusable decoder state, for one call at a time: state_busy, under
    // state_lock, says one holds it. An overlapping call decodes on a state of
    // its own instead of waiting.
    pthread_mutex_t state_lock;
    int state_busy;
    zxc_seek_reader_t state;

    // Dictionaries installed by zxc_seekable_set_dict, one per id.
    zxc_seek_dict_t* dicts;
    size_t num_dicts;
    size_t max_dict_size; /* sizes the contexts' [dict | decode] buffers */
};

/**
 * @struct zxc_seek_source_t
 * @brief Where the archive bytes come from during parsing.
 *
 * The two public entry points differ only in this: @ref zxc_seekable_open holds
 * the whole archive in memory, @ref zxc_seekable_open_reader reaches it through
 * a positioned callback. Everything after the first read is common, so the
 * parser below takes a source instead of being written twice.
 */
typedef struct {
    const uint8_t* data;     /* in-memory archive, NULL in callback mode */
    const zxc_reader_t* rdr; /* callback mode, NULL in buffer mode */
    uint64_t size;           /* archive size, both modes */
} zxc_seek_source_t;

/**
 * @brief Reads a byte range from the archive, whatever backs it: the one bounds
 *        check every parsed offset goes through, written so it cannot wrap.
 * @return ZXC_OK; @ref ZXC_ERROR_SRC_TOO_SMALL outside the archive; the reader's
 *         code, or @ref ZXC_ERROR_IO, on a short read.
 */
static int zxc_seek_source_read(const zxc_seek_source_t* src, void* dst, const size_t len,
                                const uint64_t off) {
    if (UNLIKELY(off > src->size || (uint64_t)len > src->size - off))
        return ZXC_ERROR_SRC_TOO_SMALL;
    if (src->data) {
        ZXC_MEMCPY(dst, src->data + off, len);
        return ZXC_OK;
    }
    const int64_t r = src->rdr->read_at(src->rdr->ctx, dst, len, off);
    // A code outside int would truncate, possibly to ZXC_OK.
    if (UNLIKELY(r != (int64_t)len)) return (r < 0 && r >= INT_MIN) ? (int)r : ZXC_ERROR_IO;
    return ZXC_OK;
}

/**
 * @brief The handle's archive as a read source, for the per-block readers.
 */
static zxc_seek_source_t zxc_seek_source_of(const zxc_seekable* s) {
    const zxc_seek_source_t src = {s->src, s->src ? NULL : &s->reader, s->src_size};
    return src;
}

/** @brief @ref zxc_scan_src_t over a @c zxc_seek_source_t. */
static int zxc_seek_scan_read(const zxc_scan_src_t* scan, const uint64_t off, void* dst,
                              const size_t len) {
    return zxc_seek_source_read((const zxc_seek_source_t*)scan->ctx, dst, len, off);
}

/**
 * @brief Validates the seekable frame that ends at @p end, in two reads: header and
 *        footer as zxc_get_last_frame_info() does. Its EOF and SEK headers are
 *        checked with its table, on access (@ref zxc_seek_load_spans).
 *
 * @param[in]  src The archive.
 * @param[in]  end Offset just past the frame.
 * @param[out] f   The frame; its decompressed and block bases are left to the caller.
 * @return 1 for a seekable frame, 0 otherwise.
 */
static int zxc_seek_parse_frame(zxc_seek_source_t* src, const uint64_t end, zxc_seek_frame_t* f) {
    const zxc_scan_src_t scan = {zxc_seek_scan_read, NULL, src, end};
    zxc_frame_info_t fi;
    uint64_t start = 0;
    size_t footer_len = 0;
    int has_dict = 0;
    if (UNLIKELY(zxc_scan_frame(&scan, end, &start, &fi, &footer_len, &has_dict) != ZXC_OK ||
                 !fi.has_seek_table))
        return 0;
    const uint64_t frame = end - start;
    const uint32_t block_size = (uint32_t)fi.block_size;
    const uint64_t num_blocks = zxc_seek_block_count(fi.decompressed_size, block_size);

    // Layout: [header 16][data blocks][EOF 8][SEK block][footer], in 64 bits:
    // the SEK header's field only holds the table size modulo 2^32.
    const uint64_t seek_block_total = ZXC_BLOCK_HEADER_SIZE + zxc_seek_table_bytes(num_blocks);
    if (UNLIKELY(seek_block_total + footer_len >
                 frame - ZXC_FILE_HEADER_SIZE - ZXC_BLOCK_HEADER_SIZE))
        return 0;
    const uint64_t eof_off = frame - footer_len - seek_block_total - ZXC_BLOCK_HEADER_SIZE;

    // Geometry only, no table read: num_blocks blocks of [header, entry_max] bytes
    // must fit the data area. Groups are checked on access.
    const uint64_t entry_max = (uint64_t)ZXC_BLOCK_HEADER_SIZE + block_size +
                               (fi.has_checksum ? ZXC_BLOCK_CHECKSUM_SIZE : 0U);
    const uint64_t data_area = eof_off - ZXC_FILE_HEADER_SIZE;
    const uint64_t min_span = num_blocks * ZXC_BLOCK_HEADER_SIZE;
    const uint64_t max_span =
        num_blocks > UINT64_MAX / entry_max ? UINT64_MAX : num_blocks * entry_max;
    if (UNLIKELY(data_area < min_span || data_area > max_span)) return 0;

    f->base = start;
    f->num_blocks = num_blocks;
    f->total_decomp = fi.decompressed_size;
    f->table_off = start + eof_off + 2 * ZXC_BLOCK_HEADER_SIZE;
    f->eof_off = eof_off;
    f->entry_max = entry_max;
    f->block_size = block_size;
    f->has_checksums = fi.has_checksum;
    f->dict_id = fi.dict_id;
    f->has_dict = has_dict;
    return 1;
}

/**
 * @brief Walks the frames back from the end through @ref zxc_seek_parse_frame,
 *        then numbers their bytes and blocks. NULL unless every frame is seekable.
 */
static zxc_seekable* zxc_seekable_parse(const zxc_seek_source_t* source) {
    zxc_seek_source_t src = *source;
    zxc_seek_frame_t* frames = NULL;
    size_t n = 0;
    size_t cap = 0;
    uint64_t end = src.size;
    do {
        if (UNLIKELY(n == ZXC_SEEK_MAX_FRAMES)) goto fail;
        if (n == cap) {
            cap = cap ? 2 * cap : 4;
            zxc_seek_frame_t* const grown =
                (zxc_seek_frame_t*)ZXC_REALLOC(frames, cap * sizeof(*frames));
            if (UNLIKELY(!grown)) goto fail;  // LCOV_EXCL_LINE
            frames = grown;
        }
        if (UNLIKELY(!zxc_seek_parse_frame(&src, end, &frames[n]))) goto fail;
        // The last frame's EOF/SEK headers (a plain archive's only frame) now: a
        // lying seek flag fails the open.
        if (n == 0) {
            uint8_t hdrs[ZXC_SEEK_TAIL_HDRS];
            const zxc_seek_frame_t* const f = &frames[0];
            if (UNLIKELY(zxc_seek_source_read(&src, hdrs, sizeof(hdrs),
                                              f->table_off - ZXC_SEEK_TAIL_HDRS) != ZXC_OK ||
                         zxc_check_eof_header(hdrs) != ZXC_OK ||
                         zxc_check_seek_header(hdrs + ZXC_BLOCK_HEADER_SIZE, ZXC_BLOCK_HEADER_SIZE,
                                               f->total_decomp, f->block_size, NULL) != ZXC_OK))
                goto fail;
        }
        end = frames[n++].base;
    } while (end > 0);

    // Walked back: archive order, then running bytes and blocks.
    uint64_t decomp = 0;
    uint64_t blocks = 0;
    uint32_t max_block_size = 0;
    for (size_t i = 0; i < n / 2; i++) {
        const zxc_seek_frame_t t = frames[i];
        frames[i] = frames[n - 1 - i];
        frames[n - 1 - i] = t;
    }
    for (size_t i = 0; i < n; i++) {
        zxc_seek_frame_t* const f = &frames[i];
        if (UNLIKELY(f->total_decomp > UINT64_MAX - decomp)) goto fail;
        f->decomp_base = decomp;
        f->block_base = blocks;
        decomp += f->total_decomp;
        blocks += f->num_blocks;  // no wrap: each frame holds at least 8 bytes per block
        if (f->block_size > max_block_size) max_block_size = f->block_size;
    }

    zxc_seekable* const s = (zxc_seekable*)ZXC_CALLOC(1, sizeof(zxc_seekable));
    if (UNLIKELY(!s)) goto fail;  // LCOV_EXCL_LINE
    if (src.rdr) s->reader = *src.rdr;
    s->src = src.data;
    s->src_size = src.size;
    s->frames = frames;
    s->num_frames = n;
    s->num_blocks = blocks;
    s->total_decomp = decomp;
    s->max_block_size = max_block_size;
    s->verify_checksums = 0; /* opt-in, see zxc_seekable_set_checksum */
    pthread_mutex_init(&s->state_lock, NULL);
    return s;

fail:
    ZXC_FREE(frames);
    return NULL;
}

/** @brief The frame holding archive-wide block @p idx, below the block count. */
static const zxc_seek_frame_t* zxc_seek_frame_of_block(const zxc_seekable* s, const uint64_t idx) {
    size_t lo = 0;
    size_t hi = s->num_frames;
    while (lo < hi) {  // the first frame starting past idx; the one before holds it
        const size_t mid = lo + (hi - lo) / 2;
        if (s->frames[mid].block_base <= idx)
            lo = mid + 1;
        else
            hi = mid;
    }
    return &s->frames[lo - 1];
}

/** @brief Archive-wide index of the block holding decompressed @p offset, below the size. */
static uint64_t zxc_seek_block_of_offset(const zxc_seekable* s, const uint64_t offset) {
    size_t lo = 0;
    size_t hi = s->num_frames;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (s->frames[mid].decomp_base <= offset)
            lo = mid + 1;
        else
            hi = mid;
    }
    const zxc_seek_frame_t* const f = &s->frames[lo - 1];
    return f->block_base + ((offset - f->decomp_base) >> zxc_ctz32(f->block_size));
}

/** @brief Scratch bound for @ref zxc_seek_load_spans(): the groups blocks [@p first,
 *  @p first + @p n) touch. */
static size_t zxc_seek_spans_raw_max(const uint64_t first, const uint32_t n) {
    const uint64_t groups = (first + n - 1) / ZXC_SEEK_GROUP - first / ZXC_SEEK_GROUP + 1;
    return ZXC_SEEK_TAIL_HDRS + (size_t)groups * ZXC_SEEK_GROUP_BYTES;
}

/**
 * @brief Loads where each block of [@p first, @p first + @p n) starts and its on-disk
 *        size, both taken from the block's own group.
 *
 * One read of the groups the range touches, plus the frame's EOF/SEK headers: in
 * the same read from group 0, in a 16-byte read of their own past it. Each group
 * is checked alone: anchor in the data area, sizes in [header, entry_max], end
 * within the data area and, for the last group, on the EOF block. The next anchor
 * is not read, so a bad one costs only its own group. A block's size is its own
 * entry, never the gap to the next anchor, so a range spanning groups gets the
 * verdict each group gives alone.
 *
 * @param[in]  s       Handle.
 * @param[in]  f       Frame of the blocks; @p first + @p n must not exceed its block count.
 * @param[in]  first   First block index within @p f.
 * @param[in]  n       Block count, at least 1.
 * @param[out] starts  Room for @p n archive offsets.
 * @param[out] sizes   Room for @p n sizes, each in [header, entry_max].
 * @param[out] raw     Scratch of @ref zxc_seek_spans_raw_max bytes.
 * @return ZXC_OK, @ref ZXC_ERROR_IO (short read), @ref ZXC_ERROR_CORRUPT_DATA.
 */
static int zxc_seek_load_spans(const zxc_seekable* s, const zxc_seek_frame_t* f,
                               const uint64_t first, const uint32_t n, uint64_t* RESTRICT starts,
                               uint32_t* RESTRICT sizes, uint8_t* RESTRICT raw) {
    const uint64_t last_group = zxc_seek_group_count(f->num_blocks) - 1;
    const uint64_t g0 = first / ZXC_SEEK_GROUP;
    const uint64_t g1 = (first + n - 1) / ZXC_SEEK_GROUP;

    size_t need = 0;
    for (uint64_t g = g0; g <= g1; g++)
        need += ZXC_SEEK_ANCHOR_SIZE +
                (size_t)zxc_seek_group_len(f->num_blocks, g) * ZXC_SEEK_SIZE_ENTRY;
    // The EOF/SEK headers, checked on each access rather than kept as state; read
    // with group 0 when it is wanted.
    const zxc_seek_source_t src = zxc_seek_source_of(s);
    const uint64_t at = f->table_off + g0 * ZXC_SEEK_GROUP_BYTES;
    int rc = g0 == 0 ? zxc_seek_source_read(&src, raw, ZXC_SEEK_TAIL_HDRS + need,
                                            at - ZXC_SEEK_TAIL_HDRS)
                     : zxc_seek_source_read(&src, raw, ZXC_SEEK_TAIL_HDRS,
                                            f->table_off - ZXC_SEEK_TAIL_HDRS);
    if (rc == ZXC_OK && g0 != 0)
        rc = zxc_seek_source_read(&src, raw + ZXC_SEEK_TAIL_HDRS, need, at);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    if (UNLIKELY(zxc_check_eof_header(raw) != ZXC_OK ||
                 zxc_check_seek_header(raw + ZXC_BLOCK_HEADER_SIZE, ZXC_BLOCK_HEADER_SIZE,
                                       f->total_decomp, f->block_size, NULL) != ZXC_OK))
        return ZXC_ERROR_CORRUPT_DATA;

    const uint8_t* p = raw + ZXC_SEEK_TAIL_HDRS;
    for (uint64_t g = g0; g <= g1; g++) {
        uint64_t pos = zxc_le64(p);
        p += ZXC_SEEK_ANCHOR_SIZE;
        if (UNLIKELY(g == 0 ? pos != ZXC_FILE_HEADER_SIZE
                            : pos < ZXC_FILE_HEADER_SIZE || pos > f->eof_off))
            return ZXC_ERROR_CORRUPT_DATA;

        const uint32_t cnt = zxc_seek_group_len(f->num_blocks, g);
        for (uint32_t k = 0; k < cnt; k++, p += ZXC_SEEK_SIZE_ENTRY) {
            const uint32_t sz = zxc_le32(p);
            if (UNLIKELY(sz < ZXC_BLOCK_HEADER_SIZE || sz > f->entry_max))
                return ZXC_ERROR_CORRUPT_DATA;
            const uint64_t idx = g * ZXC_SEEK_GROUP + k;
            if (idx >= first && idx < first + n) {
                starts[idx - first] = f->base + pos;
                sizes[idx - first] = sz;
            }
            pos += sz;  // no wrap: at most ZXC_SEEK_GROUP sizes of at most entry_max
        }
        // Within the data area; the last group, exactly on the EOF block.
        if (UNLIKELY(pos > f->eof_off || (g == last_group && pos != f->eof_off)))
            return ZXC_ERROR_CORRUPT_DATA;
    }
    return ZXC_OK;
}

/**
 * @brief Opens a seekable archive held entirely in a memory buffer.
 *
 * Public API; see @c zxc_seekable.h. Thin guard around
 * @ref zxc_seekable_parse, which detects and validates the trailing seek table.
 */
zxc_seekable* zxc_seekable_open(const void* src, const size_t src_size) {
    if (UNLIKELY(!src || src_size == 0)) return NULL;
    const zxc_seek_source_t source = {(const uint8_t*)src, NULL, (uint64_t)src_size};
    return zxc_seekable_parse(&source);
}

// zxc_seekable_open_file lives elsewhere: it builds a zxc_reader_t over pread()
// and delegates below, keeping this TU free of <stdio.h>.

/**
 * @brief Opens a seekable archive over a caller-supplied random-access reader.
 *
 * Public API; see @c zxc_seekable.h. Reads the file header, footer and the
 * EOF/SEK block headers through @p r->read_at (the FILE* variant wraps @c pread
 * this way). The archive is never mapped whole; entries are read as blocks are
 * accessed.
 */
zxc_seekable* zxc_seekable_open_reader(const zxc_reader_t* r) {
    if (UNLIKELY(!r || !r->read_at || r->size == 0)) return NULL;
    const zxc_seek_source_t source = {NULL, r, r->size};
    return zxc_seekable_parse(&source);
}

/**
 * @brief Number of blocks in the archive.
 */
uint64_t zxc_seekable_get_num_blocks(const zxc_seekable* s) { return s ? s->num_blocks : 0; }

/**
 * @brief Total decompressed size of the archive.
 */
uint64_t zxc_seekable_get_decompressed_size(const zxc_seekable* s) {
    return s ? s->total_decomp : 0;
}

/**
 * @brief Compressed byte size of a given block, from its seek table entry.
 */
uint32_t zxc_seekable_get_block_comp_size(const zxc_seekable* s, const uint64_t block_idx) {
    if (UNLIKELY(!s || block_idx >= s->num_blocks)) return 0;
    const zxc_seek_frame_t* const f = zxc_seek_frame_of_block(s, block_idx);
    uint64_t start = 0;
    uint32_t size = 0;
    uint8_t raw[ZXC_SEEK_TAIL_HDRS + ZXC_SEEK_GROUP_BYTES];
    if (UNLIKELY(zxc_seek_load_spans(s, f, block_idx - f->block_base, 1, &start, &size, raw) !=
                 ZXC_OK))
        return 0;
    return size;
}

/**
 * @brief Decompressed size of block @p idx (O(1)).
 *
 * Returns @p block_size for every block except the last, which holds the
 * remainder of @p total_decomp.
 *
 * @param[in] block_size    Fixed decompressed block size.
 * @param[in] total_decomp  Total decompressed archive size.
 * @param[in] idx           Zero-based block index.
 * @return Decompressed byte size of block @p idx.
 */
static uint32_t zxc_seek_decomp_size(const uint32_t block_size, const uint64_t total_decomp,
                                     const uint64_t idx) {
    const uint64_t start = idx * (uint64_t)block_size;
    const uint64_t remaining = total_decomp - start;
    return (remaining >= (uint64_t)block_size) ? block_size : (uint32_t)remaining;
}

/** @brief Decompressed byte size of a given block. */
uint32_t zxc_seekable_get_block_decomp_size(const zxc_seekable* s, const uint64_t block_idx) {
    if (UNLIKELY(!s || block_idx >= s->num_blocks)) return 0;
    const zxc_seek_frame_t* const f = zxc_seek_frame_of_block(s, block_idx);
    return zxc_seek_decomp_size(f->block_size, f->total_decomp, block_idx - f->block_base);
}

// =========================================================================
// Random-Access Decompression
// =========================================================================

/**
 * @brief Gives @p ctx frame @p f's dictionary, copied in unless @p *held, the one
 *        it holds, is already that one.
 *
 * @return ZXC_OK, or @ref ZXC_ERROR_DICT_REQUIRED when it is not installed
 *         (@ref ZXC_ERROR_DICT_UNSUPPORTED without dictionary support), or
 *         @ref ZXC_ERROR_CORRUPT_DATA when its table is invalid: @p ctx then holds none.
 */
static int zxc_seek_use_dict(const zxc_seekable* s, zxc_cctx_t* ctx, const zxc_seek_dict_t** held,
                             const zxc_seek_frame_t* f) {
#ifdef ZXC_NO_DICT
    if (UNLIKELY(f->has_dict)) return ZXC_ERROR_DICT_UNSUPPORTED;
#endif
    const zxc_seek_dict_t* d = NULL;
    for (size_t i = 0; f->has_dict && i < s->num_dicts && !d; i++)
        if (s->dicts[i].id == f->dict_id) d = &s->dicts[i];
    if (UNLIKELY(f->has_dict && !d)) return ZXC_ERROR_DICT_REQUIRED;
    if (d != *held) {
        *held = NULL;  // a failed attach leaves ctx with d's prefix and no tree
        if (d) ZXC_MEMCPY(ctx->dict_buffer, d->data, d->size);
        if (UNLIKELY(zxc_cctx_attach_dict_huf(ctx, d && d->has_huf ? d->huf : NULL) != ZXC_OK))
            return ZXC_ERROR_CORRUPT_DATA;
        *held = d;
    }
    ctx->dict_size = d ? d->size : 0;
    return ZXC_OK;
}

// A block decodes into a capacity of its own, never the caller's: running out
// of it is corruption.
static int zxc_seek_decode_error(const int res) {
    return (res == ZXC_ERROR_DST_TOO_SMALL || res == ZXC_ERROR_OVERFLOW) ? ZXC_ERROR_CORRUPT_DATA
                                                                         : res;
}

/**
 * @brief Fetches a compressed block from the memory buffer or reader.
 *
 * A memory archive is not copied: @p *blk points into it.
 *
 * @p off and @p csz come from @ref zxc_seek_load_spans. What @p off points at must parse
 * as a block header, checksum included, and agree with @p csz. An entry pointing into a
 * block is refused; one moved onto a block of the same size is not, and only the
 * position-seeded checksum catches that.
 *
 * @param[in]  s        Seekable handle.
 * @param[in]  off      Byte offset of the block in the archive.
 * @param[in]  csz      On-disk size of the block, at least a header.
 * @param[in]  has_cs   Its frame carries block checksums.
 * @param[out] buf      Scratch for a reader; unused (may be NULL) on a memory archive.
 * @param[in]  buf_cap  Capacity of @p buf in bytes.
 * @param[out] blk      The block, in the archive or in @p buf.
 * @return @p csz, or a negative @ref zxc_error_t (@ref ZXC_ERROR_DST_TOO_SMALL,
 *         @ref ZXC_ERROR_SRC_TOO_SMALL, @ref ZXC_ERROR_IO, @ref ZXC_ERROR_BAD_HEADER,
 *         @ref ZXC_ERROR_CORRUPT_DATA).
 */
static int zxc_seek_read_block(const zxc_seekable* s, const uint64_t off, const uint32_t csz,
                               const int has_cs, uint8_t* buf, const size_t buf_cap,
                               const uint8_t** blk) {
    if (s->src) {
        if (UNLIKELY(off > s->src_size || (uint64_t)csz > s->src_size - off))
            return ZXC_ERROR_SRC_TOO_SMALL;
        *blk = s->src + off;
    } else {
        if (UNLIKELY(csz > buf_cap)) return ZXC_ERROR_DST_TOO_SMALL;
        const zxc_seek_source_t src = zxc_seek_source_of(s);
        const int rc = zxc_seek_source_read(&src, buf, csz, off);
        if (UNLIKELY(rc != ZXC_OK)) return rc;
        *blk = buf;
    }

    zxc_block_header_t bh;
    const int hdr_res = zxc_read_block_header(*blk, csz, &bh);
    if (UNLIKELY(hdr_res != ZXC_OK)) return hdr_res;
    const uint64_t on_disk =
        (uint64_t)ZXC_BLOCK_HEADER_SIZE + bh.comp_size + (has_cs ? ZXC_BLOCK_CHECKSUM_SIZE : 0U);
    if (UNLIKELY(on_disk != csz)) return ZXC_ERROR_CORRUPT_DATA;
    return (int)csz;
}

/** @brief Carves @p r's context on first use. @return 1 when it is ready. */
static int zxc_seek_reader_ready(const zxc_seekable* s, zxc_seek_reader_t* r) {
    if (!r->ready &&
        zxc_cctx_init(&r->dctx, (size_t)s->max_block_size, 0, 0, 0, s->max_dict_size) == ZXC_OK) {
        r->ready = 1;
        r->held = NULL;
    }
    return r->ready;
}

/** @brief Grows @p r's block scratch to @p need bytes. */
static int zxc_seek_reader_reserve(zxc_seek_reader_t* r, const size_t need) {
    if (r->cap >= need) return ZXC_OK;
    uint8_t* const nb = (uint8_t*)ZXC_REALLOC(r->buf, need);
    if (UNLIKELY(!nb)) return ZXC_ERROR_MEMORY;  // LCOV_EXCL_LINE
    r->buf = nb;
    r->cap = need;
    return ZXC_OK;
}

/** @brief Frees what @p r holds; it can be readied again. */
static void zxc_seek_reader_free(zxc_seek_reader_t* r) {
    if (r->ready) zxc_cctx_free(&r->dctx);
    ZXC_FREE(r->buf);
    ZXC_MEMSET(r, 0, sizeof(*r));
}

/** @brief Gives @p r frame @p f's dictionary, block size and checksum flag. */
static int zxc_seek_reader_frame(const zxc_seekable* s, zxc_seek_reader_t* r,
                                 const zxc_seek_frame_t* f) {
    const int rc = zxc_seek_use_dict(s, &r->dctx, &r->held, f);
    if (UNLIKELY(rc != ZXC_OK)) return rc;
    r->dctx.chunk_size = f->block_size;
    r->dctx.checksum_enabled = f->has_checksums && s->verify_checksums;
    return ZXC_OK;
}

/** @brief Where a block decodes aside: behind the dict prefix, if any, for back-references. */
static uint8_t* zxc_seek_aside(const zxc_cctx_t* dctx) {
    return dctx->dict_buffer ? dctx->dict_buffer + dctx->dict_size : dctx->work_buf;
}

/** @brief Decodes block @p lb of @p blk_sz bytes, which must give @p dec_sz bytes. */
static int zxc_seek_decode(const zxc_cctx_t* dctx, const uint8_t* blk, const int blk_sz,
                           uint8_t* dst, const size_t cap, const uint64_t lb,
                           const uint32_t dec_sz) {
    const int res = zxc_decompress_chunk_wrapper(dctx, blk, (size_t)blk_sz, dst, cap, lb);
    if (UNLIKELY(res < 0)) return zxc_seek_decode_error(res);
    return UNLIKELY((uint32_t)res != dec_sz) ? ZXC_ERROR_CORRUPT_DATA : ZXC_OK;
}

/**
 * @brief Single-threaded range read through the decoder state given.
 *
 * Maps the range to its blocks (a frame lookup, then a division), decodes each
 * and copies out only the requested sub-range. Writes nothing to the handle:
 * @ref zxc_seek_range_any passes the handle's reusable state, or a call's own.
 * The range is the caller's to validate.
 *
 * @param[in]     s      Seekable handle.
 * @param[in,out] r      Decoder state, ready; its block scratch grows as needed.
 * @param[out]    dst    Destination buffer, of @p len bytes or more.
 * @param[in]     offset Byte offset into the original uncompressed data.
 * @param[in]     len    Number of bytes to decompress, not 0.
 * @return @p len, or a negative @ref zxc_error_t.
 */
static int64_t zxc_seek_range(const zxc_seekable* s, zxc_seek_reader_t* r, void* dst,
                              const uint64_t offset, const size_t len) {
    const zxc_cctx_t* const dctx = &r->dctx;
    const uint64_t blk_start = zxc_seek_block_of_offset(s, offset);
    const uint64_t blk_end = zxc_seek_block_of_offset(s, offset + len - 1);
    const zxc_seek_frame_t* f = zxc_seek_frame_of_block(s, blk_start);

    uint8_t* out = (uint8_t*)dst;
    size_t remaining = len;

    // One slice, and one read, per table group of a frame.
    uint64_t starts[ZXC_SEEK_GROUP] = {0};
    uint32_t sizes[ZXC_SEEK_GROUP] = {0};
    uint8_t raw[ZXC_SEEK_TAIL_HDRS + ZXC_SEEK_GROUP_BYTES];
    uint64_t bi = blk_start;
    while (bi <= blk_end) {
        while (bi >= f->block_base + f->num_blocks) f++;  // past this frame, empty ones too
        const uint64_t local = bi - f->block_base;
        const uint64_t left = blk_end - bi + 1;
        const uint64_t in_frame = f->num_blocks - local;
        const uint32_t to_group_end = ZXC_SEEK_GROUP - (uint32_t)(local % ZXC_SEEK_GROUP);
        uint32_t n = left < to_group_end ? (uint32_t)left : to_group_end;
        if (in_frame < n) n = (uint32_t)in_frame;
        const int span_res = zxc_seek_load_spans(s, f, local, n, starts, sizes, raw);
        if (UNLIKELY(span_res < 0)) return span_res;

        // A reader's block scratch, sized to the slice's largest block, not entry_max.
        if (!s->src) {
            uint64_t need = 0;
            for (uint32_t k = 0; k < n; k++)
                if (sizes[k] > need) need = sizes[k];
            const int grow_res = zxc_seek_reader_reserve(r, (size_t)need + ZXC_PAD_SIZE);
            if (UNLIKELY(grow_res != ZXC_OK)) return grow_res;  // LCOV_EXCL_LINE
        }

        // The frame's geometry and dictionary: the context is sized for the largest.
        const int frame_res = zxc_seek_reader_frame(s, r, f);
        if (UNLIKELY(frame_res != ZXC_OK)) return frame_res;
        const size_t work_sz = (size_t)f->block_size + ZXC_DECOMPRESS_TAIL_PAD;

        for (uint32_t k = 0; k < n; k++, bi++) {
            const uint64_t lb = local + k;  // position in the frame: the checksum seed
            const uint8_t* blk = NULL;
            const int read_res =
                zxc_seek_read_block(s, starts[k], sizes[k], f->has_checksums, r->buf, r->cap, &blk);
            if (UNLIKELY(read_res < 0)) return read_res;

            // The wanted part of the block
            const uint32_t dec_sz = zxc_seek_decomp_size(f->block_size, f->total_decomp, lb);
            const uint64_t blk_decomp_start = f->decomp_base + lb * f->block_size;
            const size_t skip =
                (offset > blk_decomp_start) ? (size_t)(offset - blk_decomp_start) : 0;
            const size_t avail = (size_t)dec_sz - skip;
            const size_t copy = (avail < remaining) ? avail : remaining;

            // A whole block decodes in place if the fast decoder's margin stays in
            // the range (the next blocks overwrite it); otherwise aside, behind the
            // dict prefix if any, then copied.
            const int direct =
                !dctx->dict_size && skip == 0 && remaining - copy >= ZXC_DECOMPRESS_TAIL_PAD;
            uint8_t* const aside = zxc_seek_aside(dctx);
            uint8_t* const dec_dst = direct ? out : aside;
            const size_t dec_cap = direct ? (size_t)dec_sz + ZXC_DECOMPRESS_TAIL_PAD : work_sz;
            const int dec_res = zxc_seek_decode(dctx, blk, read_res, dec_dst, dec_cap, lb, dec_sz);
            if (UNLIKELY(dec_res != ZXC_OK)) return dec_res;

            if (!direct) ZXC_MEMCPY(out, aside + skip, copy);
            out += copy;
            remaining -= copy;
        }
    }

    if (UNLIKELY(remaining != 0)) return ZXC_ERROR_CORRUPT_DATA;
    return (int64_t)len;
}

/**
 * @brief Runs @ref zxc_seek_range on the handle's context when no other call
 *        holds it, else on a context of this call's own.
 *
 * The lock is never held while decoding, so neither across the caller's
 * @c read_at nor recursively (Windows critical sections are reentrant).
 */
static int64_t zxc_seek_range_any(zxc_seekable* s, void* dst, const uint64_t offset,
                                  const size_t len) {
    pthread_mutex_lock(&s->state_lock);
    const int mine = !s->state_busy;
    s->state_busy = 1;
    pthread_mutex_unlock(&s->state_lock);

    zxc_seek_reader_t own = {0};
    zxc_seek_reader_t* const r = mine ? &s->state : &own;
    int64_t res = ZXC_ERROR_MEMORY;
    if (LIKELY(zxc_seek_reader_ready(s, r))) res = zxc_seek_range(s, r, dst, offset, len);
    if (!mine) {
        zxc_seek_reader_free(&own);
        return res;
    }
    pthread_mutex_lock(&s->state_lock);
    s->state_busy = 0;
    pthread_mutex_unlock(&s->state_lock);
    return res;
}

/**
 * @brief Decompresses the byte range [@p offset, @p offset + @p len) into @p dst.
 *
 * Public API; full contract in @c zxc_seekable.h. Decodes through the handle's
 * reusable, lazily-initialised, dictionary-aware context (@ref zxc_seek_range_any).
 * Single-threaded; see @ref zxc_seekable_decompress_range_mt for the parallel
 * variant.
 */
int64_t zxc_seekable_decompress_range(zxc_seekable* s, void* dst, const size_t dst_capacity,
                                      const uint64_t offset, const size_t len) {
    if (UNLIKELY(len == 0)) return 0;
    if (UNLIKELY(!s || !dst)) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(dst_capacity < len)) return ZXC_ERROR_DST_TOO_SMALL;
    if (UNLIKELY(offset > s->total_decomp || len > s->total_decomp - offset))
        return ZXC_ERROR_SRC_TOO_SMALL;
    return zxc_seek_range_any(s, dst, offset, len);
}

// =========================================================================
// Multi-Threaded Random-Access Decompression (Fork-Join)
// =========================================================================

/**
 * @brief Per-block job descriptor for multi-threaded decompression.
 *
 * Run by the worker that claims it (@ref zxc_seek_mt_job); the main thread
 * reads @c result after join.
 */
typedef struct {
    uint64_t block_idx; /* position in its frame: the checksum seed */
    uint64_t off;       /* where it starts in the archive (validated span) */
    size_t dst_off;     /* output offset from the caller's buffer start */
    size_t skip;        /* bytes to skip at start of decompressed block */
    size_t copy_len;    /* bytes to copy out */
    uint32_t csz;       /* its on-disk size */
    uint32_t decomp_sz; /* what it decodes to */
    const zxc_seek_frame_t* frame;
    int result; /* 0 = OK, < 0 = error; starts negative, see the launch loop */
} zxc_seek_mt_job_t;

/**
 * @struct zxc_seek_mt_shared_t
 * @brief State shared by every worker of one multi-threaded range read.
 *
 * Workers claim batches of consecutive jobs, about @ref ZXC_MT_BATCH_BYTES of
 * output as in the FILE* engine, so the faster cores take more, and reuse one
 * context, dictionary copy and read buffer. Jobs are disjoint: no
 * synchronisation beyond the claim and the join.
 *
 * Lives on the caller's stack: the caller's output pointer therefore never
 * reaches heap memory (jobs carry offsets into it), and there is no per-thread
 * array to size for @c ZXC_MAX_THREADS.
 */
typedef struct {
    const zxc_seekable* s;   /* handle being read (read-only) */
    zxc_seek_mt_job_t* jobs; /* job array; each worker touches only the jobs it claimed */
    uint8_t* dst_base;       /* start of the caller's output buffer */
    uint32_t num_jobs;       /* job count */
    uint32_t batch;          /* jobs per claim, the last one may be shorter */
    uint32_t max_csz;        /* largest on-disk block: sizes a reader's scratch */
    uint32_t next;           /* first job of the next batch, under lock */
    int failed;              /* a job failed: no further claims, under lock */
    pthread_mutex_t lock;    /* guards next and failed */
} zxc_seek_mt_shared_t;

/**
 * @brief Reads one job's block, decodes it and copies the requested part out.
 *
 * Decodes into the worker's buffer, not in place: a batch's last block would
 * reach another worker's output, and in place measured slower once memory
 * bandwidth binds (-20 % at 8 threads, M3).
 *
 * @param[in]     sh  Shared state.
 * @param[in,out] job The claimed job; its @c result is set.
 * @param[in,out] r   The worker's decoder state.
 * @return ZXC_OK, or a negative @ref zxc_error_t.
 */
static int zxc_seek_mt_job(const zxc_seek_mt_shared_t* sh, zxc_seek_mt_job_t* job,
                           zxc_seek_reader_t* r) {
    const zxc_seekable* const s = sh->s;
    const zxc_seek_frame_t* const f = job->frame;

    const uint8_t* blk = NULL;
    const int read_res =
        zxc_seek_read_block(s, job->off, job->csz, f->has_checksums, r->buf, r->cap, &blk);
    if (UNLIKELY(read_res < 0)) return job->result = read_res;

    const int frame_res = zxc_seek_reader_frame(s, r, f);
    if (UNLIKELY(frame_res != ZXC_OK)) return job->result = frame_res;

    uint8_t* const dec_dst = zxc_seek_aside(&r->dctx);
    const int dec_res = zxc_seek_decode(&r->dctx, blk, read_res, dec_dst,
                                        (size_t)f->block_size + ZXC_DECOMPRESS_TAIL_PAD,
                                        job->block_idx, job->decomp_sz);
    if (UNLIKELY(dec_res != ZXC_OK)) return job->result = dec_res;

    ZXC_MEMCPY(sh->dst_base + job->dst_off, dec_dst + job->skip, job->copy_len);
    return job->result = ZXC_OK;
}

/**
 * @brief Worker thread entry point for multi-threaded seekable decompression.
 *
 * Sets up its context, dictionary copy and read buffer once, then claims
 * batches in order (@ref zxc_seek_mt_job). The dict prefix survives across
 * blocks: the decoder never writes below its dst.
 *
 * A failed job stops every worker's claims; the unclaimed jobs come after it
 * and stay negative. A worker that cannot set up leaves the jobs to the others.
 *
 * @param[in,out] arg  Pointer to the read's `zxc_seek_mt_shared_t`.
 * @return Always NULL (result codes are reported via the jobs).
 */
static void* zxc_seek_mt_worker(void* arg) {
    zxc_seek_mt_shared_t* const sh = (zxc_seek_mt_shared_t*)arg;
    const zxc_seekable* const s = sh->s;

    // Thread-local decoder state; block scratch for a reader only.
    zxc_seek_reader_t r = {0};
    if (UNLIKELY(!zxc_seek_reader_ready(s, &r) ||
                 (!s->src &&
                  zxc_seek_reader_reserve(&r, (size_t)sh->max_csz + ZXC_PAD_SIZE) != ZXC_OK))) {
        // LCOV_EXCL_START
        zxc_seek_reader_free(&r);
        return NULL;
        // LCOV_EXCL_STOP
    }

    int rc = ZXC_OK;
    while (rc == ZXC_OK) {
        pthread_mutex_lock(&sh->lock);
        const uint32_t first = sh->failed ? sh->num_jobs : sh->next;
        const uint32_t last = sh->num_jobs - first > sh->batch ? first + sh->batch : sh->num_jobs;
        sh->next = last;
        pthread_mutex_unlock(&sh->lock);
        if (first == last) break;

        for (uint32_t i = first; i < last && rc == ZXC_OK; i++)
            rc = zxc_seek_mt_job(sh, &sh->jobs[i], &r);
    }
    if (UNLIKELY(rc != ZXC_OK)) {
        pthread_mutex_lock(&sh->lock);
        sh->failed = 1;
        pthread_mutex_unlock(&sh->lock);
    }

    zxc_seek_reader_free(&r);
    return NULL;
}

/**
 * @brief Multi-threaded variant of @ref zxc_seekable_decompress_range.
 *
 * Public API; full contract in @c zxc_seekable.h. Plans one job per covered
 * block and runs them fork-join on up to @p n_threads workers, each with its
 * own context, claiming batches of consecutive blocks. Falls back to the
 * single-threaded path for trivial spans. @p n_threads == 0 auto-detects the
 * core count.
 */
int64_t zxc_seekable_decompress_range_mt(zxc_seekable* s, void* dst, const size_t dst_capacity,
                                         const uint64_t offset, const size_t len, int n_threads) {
    if (UNLIKELY(len == 0)) return 0;
    if (UNLIKELY(!s || !dst)) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(dst_capacity < len)) return ZXC_ERROR_DST_TOO_SMALL;
    if (UNLIKELY(offset > s->total_decomp || len > s->total_decomp - offset))
        return ZXC_ERROR_SRC_TOO_SMALL;

    const uint64_t blk_start = zxc_seek_block_of_offset(s, offset);
    const uint64_t blk_end = zxc_seek_block_of_offset(s, offset + len - 1);
    const uint64_t jobs_64 = blk_end - blk_start + 1;

    // Auto-detect thread count (0 = use all available cores)
    if (n_threads == 0) n_threads = zxc_num_procs();

    // Fallback to single-threaded path for trivial cases, and for a range holding
    // more blocks than one job table can index (4 G blocks is 16 TiB of dst).
    if (n_threads <= 1 || jobs_64 <= 1 || jobs_64 > UINT32_MAX)
        return zxc_seek_range_any(s, dst, offset, len);
    const uint32_t num_jobs = (uint32_t)jobs_64;

    // About ZXC_MT_BATCH_BYTES of output per batch, less if that would idle
    // threads; no more threads than batches (two or more: batch <= ceil(jobs/2)).
    if (n_threads > ZXC_MAX_THREADS) n_threads = ZXC_MAX_THREADS;
    const uint32_t share = (num_jobs - 1) / (uint32_t)n_threads + 1;
    uint32_t batch = s->max_block_size < ZXC_MT_BATCH_BYTES
                         ? (uint32_t)(ZXC_MT_BATCH_BYTES / s->max_block_size)
                         : 1;
    if (batch > share) batch = share;
    if (UNLIKELY(batch == 0)) batch = 1;
    const uint32_t num_batches = num_jobs / batch + (num_jobs % batch != 0);
    if ((uint32_t)n_threads > num_batches) n_threads = (int)num_batches;

    zxc_seek_mt_job_t* const jobs =
        (zxc_seek_mt_job_t*)ZXC_CALLOC(num_jobs, sizeof(zxc_seek_mt_job_t));
    uint64_t* const starts = (uint64_t*)ZXC_CALLOC(num_jobs, sizeof(uint64_t));
    uint32_t* const sizes = (uint32_t*)ZXC_CALLOC(num_jobs, sizeof(uint32_t));
    if (UNLIKELY(!jobs || !starts || !sizes)) {
        // LCOV_EXCL_START
        ZXC_FREE(jobs);
        ZXC_FREE(starts);
        ZXC_FREE(sizes);
        return ZXC_ERROR_MEMORY;
        // LCOV_EXCL_STOP
    }

    // Plan jobs frame by frame, each frame's table groups in one read.
    const zxc_seek_frame_t* f = zxc_seek_frame_of_block(s, blk_start);
    size_t out_off = 0;
    size_t remaining = len;
    uint32_t max_csz = 0;
    int plan_res = ZXC_OK;
    for (uint32_t i = 0; i < num_jobs && plan_res == ZXC_OK;) {
        const uint64_t bi = blk_start + i;
        while (bi >= f->block_base + f->num_blocks) f++;  // past this frame, empty ones too
        const uint64_t local = bi - f->block_base;
        const uint64_t in_frame = f->num_blocks - local;
        const uint32_t n = in_frame < num_jobs - i ? (uint32_t)in_frame : num_jobs - i;
        uint8_t* const raw = (uint8_t*)ZXC_MALLOC(zxc_seek_spans_raw_max(local, n));
        plan_res = raw ? zxc_seek_load_spans(s, f, local, n, starts + i, sizes + i, raw)
                       : ZXC_ERROR_MEMORY;  // LCOV_EXCL_LINE
        ZXC_FREE(raw);
        for (uint32_t k = 0; k < n && plan_res == ZXC_OK; k++, i++) {
            const uint64_t lb = local + k;
            const uint64_t blk_decomp_start = f->decomp_base + lb * f->block_size;
            const size_t skip =
                (offset > blk_decomp_start) ? (size_t)(offset - blk_decomp_start) : 0;
            const uint32_t blk_decomp_sz = zxc_seek_decomp_size(f->block_size, f->total_decomp, lb);
            const size_t avail = blk_decomp_sz - skip;
            const size_t copy = (avail < remaining) ? avail : remaining;

            jobs[i].block_idx = lb;
            jobs[i].off = starts[i];
            jobs[i].csz = sizes[i];
            jobs[i].frame = f;
            jobs[i].decomp_sz = blk_decomp_sz;
            jobs[i].dst_off = out_off;
            jobs[i].skip = skip;
            jobs[i].copy_len = copy;
            // Negative until done: a job nobody took reports itself.
            jobs[i].result = ZXC_ERROR_MEMORY;
            if (sizes[i] > max_csz) max_csz = sizes[i];

            out_off += copy;
            remaining -= copy;
        }
    }
    ZXC_FREE(starts);
    ZXC_FREE(sizes);
    if (UNLIKELY(plan_res != ZXC_OK)) {
        ZXC_FREE(jobs);
        return plan_res;
    }

    // Launch one persistent worker per thread
    pthread_t* const threads = (pthread_t*)ZXC_MALLOC((size_t)n_threads * sizeof(pthread_t));
    if (UNLIKELY(!threads)) {
        // LCOV_EXCL_START
        ZXC_FREE(jobs);
        return ZXC_ERROR_MEMORY;
        // LCOV_EXCL_STOP
    }

    zxc_seek_mt_shared_t sh;
    sh.s = s;
    sh.jobs = jobs;
    sh.dst_base = (uint8_t*)dst;
    sh.num_jobs = num_jobs;
    sh.batch = batch;
    sh.max_csz = max_csz;
    sh.next = 0;
    sh.failed = 0;
    pthread_mutex_init(&sh.lock, NULL);

    int launched = 0;
    for (int t = 0; t < n_threads; t++) {
        // A failed start leaves its jobs to the others; with none, all stay negative.
        if (UNLIKELY(pthread_create(&threads[launched], NULL, zxc_seek_mt_worker, &sh) != 0))
            continue;  // LCOV_EXCL_LINE
        launched++;
    }

    // Join phase
    for (int t = 0; t < launched; t++) pthread_join(threads[t], NULL);

    pthread_mutex_destroy(&sh.lock);
    ZXC_FREE(threads);

    // Report the first error in job order, if any.
    int64_t result = (int64_t)len;
    for (uint32_t i = 0; i < num_jobs; i++) {
        if (jobs[i].result < 0) {
            result = (int64_t)jobs[i].result;
            break;
        }
    }

    ZXC_FREE(jobs);
    return result;
}

/**
 * @brief Releases a seekable handle and every resource it owns.
 *
 * Public API; see @c zxc_seekable.h. Tears down the reusable context, the
 * owned dictionary copy and any attached reader context. NULL-safe.
 */
void zxc_seekable_free(zxc_seekable* s) {
    if (UNLIKELY(!s)) return;
    zxc_seek_reader_free(&s->state);
    pthread_mutex_destroy(&s->state_lock);
    ZXC_FREE(s->frames);
    for (size_t i = 0; i < s->num_dicts; i++) ZXC_FREE(s->dicts[i].data);
    ZXC_FREE(s->dicts);
    ZXC_FREE(s->owned_reader_ctx);
    ZXC_FREE(s);
}

/**
 * @brief Turns per-block checksum verification on or off.
 *
 * Public API; see @c zxc_seekable.h. Only records the wish; the decode path
 * pushes it into the context on every call, like @c dict_size.
 */
int zxc_seekable_set_checksum(zxc_seekable* s, const int enabled) {
    if (UNLIKELY(!s)) return ZXC_ERROR_NULL_INPUT;
    s->verify_checksums = enabled ? 1 : 0;
    return ZXC_OK;
}

/**
 * @brief Installs the dictionary needed to decode a dict-compressed archive.
 *
 * Public API; full contract in @c zxc_seekable.h. Validates the dict_id against
 * the file header, then takes an owned copy of @p dict (and the optional shared
 * literal Huffman table @p dict_huf). Drops any context already built so the
 * [dict | decode] bounce buffer is re-carved on the next decompress.
 */
int zxc_seekable_set_dict(zxc_seekable* s, const void* dict, const size_t dict_size,
                          const void* dict_huf) {
    if (UNLIKELY(!s || !dict || dict_size == 0)) return ZXC_ERROR_NULL_INPUT;
#ifdef ZXC_NO_DICT
    // No dictionary support, as zxc_dctx_set_dict().
    (void)dict_huf;
    return ZXC_ERROR_DICT_UNSUPPORTED;
#else
    if (UNLIKELY(dict_size > ZXC_DICT_SIZE_MAX)) return ZXC_ERROR_DICT_TOO_LARGE;
    const uint32_t id = zxc_dict_compute_id(dict, dict_size, (const uint8_t*)dict_huf);
    int used = 0;
    int any = 0;
    for (size_t i = 0; i < s->num_frames && !used; i++) {
        used = s->frames[i].has_dict && s->frames[i].dict_id == id;
        any |= s->frames[i].has_dict;
    }
    // No frame needs a dictionary: ignore it, as before. Otherwise one must use it.
    if (!any) return ZXC_OK;
    if (UNLIKELY(!used)) return ZXC_ERROR_DICT_MISMATCH;

    zxc_seek_dict_t* d = NULL;
    for (size_t i = 0; i < s->num_dicts && !d; i++)
        if (s->dicts[i].id == id) d = &s->dicts[i];
    if (!d) {
        zxc_seek_dict_t* const grown =
            (zxc_seek_dict_t*)ZXC_REALLOC(s->dicts, (s->num_dicts + 1) * sizeof(*s->dicts));
        if (UNLIKELY(!grown)) return ZXC_ERROR_MEMORY;  // LCOV_EXCL_LINE
        s->dicts = grown;
        d = &s->dicts[s->num_dicts];
        ZXC_MEMSET(d, 0, sizeof(*d));
    }
    uint8_t* const copy = (uint8_t*)ZXC_MALLOC(dict_size);
    if (UNLIKELY(!copy)) return ZXC_ERROR_MEMORY;  // LCOV_EXCL_LINE
    ZXC_MEMCPY(copy, dict, dict_size);
    if (d == &s->dicts[s->num_dicts]) s->num_dicts++;
    ZXC_FREE(d->data);
    d->data = copy;
    d->size = dict_size;
    d->id = id;
    d->has_huf = dict_huf != NULL;
    if (dict_huf) ZXC_MEMCPY(d->huf, dict_huf, ZXC_HUF_TABLE_SIZE);
    if (dict_size > s->max_dict_size) s->max_dict_size = dict_size;

    // The context's [dict | decode] buffer and the table it holds are re-carved
    // and reloaded on the next decompress.
    zxc_seek_reader_free(&s->state);
    return ZXC_OK;
#endif  // ZXC_NO_DICT
}

/**
 * @brief Transfers ownership of a heap reader context to the handle.
 *
 * Cross-TU hook (declared in @c zxc_internal.h): @p ctx is released via
 * @c ZXC_FREE when @ref zxc_seekable_free runs. Used by
 * @ref zxc_seekable_open_file so its allocated reader state outlives the open
 * call. NULL-safe on @p s.
 */
void zxc_seekable_attach_owned_ctx(zxc_seekable* s, void* ctx) {
    if (s) s->owned_reader_ctx = ctx;
}
