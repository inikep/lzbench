// SPDX-License-Identifier: BSD-3-Clause
/*
 * ZXC - High-performance lossless compression
 *
 * Copyright (c) Bertrand Lebonnois and contributors.
 */

/**
 * @file zxc_pstream.c
 * @brief Push-based, single-threaded streaming driver implementation.
 *
 * See zxc_pstream.h for the public contract.  The implementation drives the
 * internal block codec (zxc_compress_block_at, zxc_decompress_chunk_wrapper and
 * their context) with the sans-IO layout helpers of zxc_internal.h: the header,
 * footer and block-header readers and writers, the seek-table and footer
 * sizes, the digest fold.
 *
 * Both compression and decompression are structured as resumable state
 * machines driven by caller-provided input/output buffers
 * (@ref zxc_inbuf_t / @ref zxc_outbuf_t).  Each call advances as much as
 * possible without blocking and returns a status indicating whether the
 * caller should drain @p out, supply more @p in, or finalise the stream.
 */

#include "../../include/zxc_pstream.h"

#include "../../include/zxc_buffer.h"
#include "../../include/zxc_constants.h"
#include "../../include/zxc_error.h"
#include "zxc_internal.h"

// =====================================================================
// Compression
// =====================================================================

/**
 * @enum cstream_state_t
 * @brief Lifecycle states of the push compression stream.
 *
 * The compression state machine alternates between *staging* a chunk of
 * output bytes into the @c pending buffer and *draining* those bytes into
 * the caller's @ref zxc_outbuf_t.  Forward progress is therefore always
 * either consuming from @c in or producing into @c out.
 *
 * @var cstream_state_t::CS_INIT
 *      Initial state; nothing has been emitted yet.
 * @var cstream_state_t::CS_DRAIN_HEADER
 *      File header staged in @c pending; draining to @p out, then transitions
 *      to @c CS_ACCUMULATE.
 * @var cstream_state_t::CS_ACCUMULATE
 *      Copying input bytes into the internal block accumulator until it is
 *      full (or the stream is finalised).
 * @var cstream_state_t::CS_DRAIN_BLOCK
 *      A full data block was just compressed; draining it to @p out, then
 *      back to @c CS_ACCUMULATE.
 * @var cstream_state_t::CS_DRAIN_LAST
 *      Draining the final partial block produced inside @ref zxc_cstream_end;
 *      transitions to @c CS_DRAIN_EOF.
 * @var cstream_state_t::CS_DRAIN_EOF
 *      Draining the EOF block; transitions to @c CS_DRAIN_FOOTER.
 * @var cstream_state_t::CS_DRAIN_FOOTER
 *      Draining the file footer; transitions to @c CS_DONE.
 * @var cstream_state_t::CS_DONE
 *      Finalisation complete; further @c _compress / @c _end calls are
 *      rejected.
 * @var cstream_state_t::CS_ERRORED
 *      Sticky error state; subsequent calls return the latched error code.
 */
typedef enum {
    CS_INIT = 0,
    CS_DRAIN_HEADER,
    CS_ACCUMULATE,
    CS_DRAIN_BLOCK,
    CS_DRAIN_LAST,
    CS_DRAIN_EOF,
    CS_DRAIN_FOOTER,
    CS_DONE,
    CS_ERRORED
} cstream_state_t;

/**
 * @struct zxc_cstream_s
 * @brief Internal state of a push compression stream.
 *
 * Owns three buffers: a fixed-size input accumulator (@c in_block, sized
 * to one block), a variable-size output staging area (@c pending, holding
 * the file header, one compressed block, the EOF block, or the file
 * footer), and the underlying compression context (@c cctx).
 *
 * @var zxc_cstream_s::opts
 *      Compression options (copied from the caller at creation time).
 * @var zxc_cstream_s::cctx
 *      Underlying single-block compression context.
 * @var zxc_cstream_s::block_size
 *      Target block size in bytes; cached from @c opts.block_size.
 * @var zxc_cstream_s::in_block
 *      Heap buffer of capacity @c block_size used to accumulate one full
 *      uncompressed block before invoking the block compressor.
 * @var zxc_cstream_s::in_used
 *      Number of valid bytes currently held in @c in_block (in
 *      [0, @c block_size]).
 * @var zxc_cstream_s::pending
 *      Heap buffer holding the next chunk of output bytes to emit
 *      (header, compressed block, EOF marker or footer).
 * @var zxc_cstream_s::pending_cap
 *      Allocated capacity of @c pending.
 * @var zxc_cstream_s::pending_len
 *      Total valid bytes currently staged in @c pending.
 * @var zxc_cstream_s::pending_pos
 *      Bytes already copied from @c pending to the caller's output buffer.
 *      Drain is complete when @c pending_pos == @c pending_len.
 * @var zxc_cstream_s::block_index
 *      Frame position of the next block: seeds its checksum.
 * @var zxc_cstream_s::total_in
 *      Running count of uncompressed bytes consumed; written into the file
 *      footer.
 * @var zxc_cstream_s::total_out
 *      Bytes of the frame staged so far; place the footer and its compressed size.
 * @var zxc_cstream_s::state
 *      Current state machine position (see @ref cstream_state_t).
 * @var zxc_cstream_s::error_code
 *      Sticky error code; valid only when @c state is @c CS_ERRORED.
 */
struct zxc_cstream_s {
    zxc_cparams_t opts;
    zxc_cctx* cctx;
    size_t block_size;

    uint8_t* in_block;
    size_t in_used;

    uint8_t* pending;
    size_t pending_cap;
    size_t pending_len;
    size_t pending_pos;

    uint64_t block_index;
    uint64_t total_in;
    uint64_t total_out;
    uint64_t digest;

    cstream_state_t state;
    int error_code;
};

/**
 * @brief Latches a sticky error on the compression stream.
 *
 * Stores @p code in @c cs->error_code, transitions @c cs->state to
 * @c CS_ERRORED, and returns @p code.  Once errored, subsequent
 * @ref zxc_cstream_compress / @ref zxc_cstream_end calls return the same
 * code without performing further work.
 *
 * @param[in,out] cs   Compression stream.
 * @param[in]     code Negative @ref zxc_error_t value to latch.
 * @return @p code (always negative).
 */
static int cs_set_error(zxc_cstream* cs, const int code) {
    cs->error_code = code;
    cs->state = CS_ERRORED;
    return code;
}

/**
 * @brief Compresses one block from @p src into @c cs->pending.
 *
 * Grows @c pending to @ref zxc_compress_block_bound if needed and updates
 * bookkeeping (@c block_index, @c total_in).
 * @p src is either the @c in_block accumulator (via
 * @ref cs_compress_one_block) or the caller's input buffer directly (the
 * full-block fast path in @ref zxc_cstream_compress, which skips the
 * staging memcpy).
 *
 * @pre @c len > 0.
 *
 * @param[in,out] cs  Compression stream.
 * @param[in]     src Block bytes to compress (only [src, src+len) is read).
 * @param[in]     len Block length in bytes.
 * @return @ref ZXC_OK on success, negative @ref zxc_error_t on failure.
 */
static int cs_compress_block_from(zxc_cstream* cs, const uint8_t* RESTRICT src, const size_t len) {
    const size_t bound = zxc_compress_block_bound(len);
    // LCOV_EXCL_START
    if (UNLIKELY(bound == 0)) return ZXC_ERROR_OVERFLOW;
    if (UNLIKELY(bound > cs->pending_cap)) {
        uint8_t* nb = (uint8_t*)ZXC_REALLOC(cs->pending, bound);
        if (UNLIKELY(!nb)) return ZXC_ERROR_MEMORY;
        cs->pending = nb;
        cs->pending_cap = bound;
    }
    // LCOV_EXCL_STOP
    const int64_t csize = zxc_compress_block_at(cs->cctx, src, len, cs->pending, cs->pending_cap,
                                                &cs->opts, cs->block_index);
    if (UNLIKELY(csize < 0)) return (int)csize;  // LCOV_EXCL_LINE
    cs->block_index++;

    cs->pending_len = (size_t)csize;
    cs->pending_pos = 0;
    cs->total_in += len;
    cs->total_out += (uint64_t)csize;
    if (cs->opts.checksum_enabled && cs->pending_len >= ZXC_BLOCK_CHECKSUM_SIZE)
        cs->digest = zxc_digest_combine(
            cs->digest, zxc_le32(cs->pending + cs->pending_len - ZXC_BLOCK_CHECKSUM_SIZE));
    return ZXC_OK;
}

/**
 * @brief Compresses the accumulated (full or partial) block.
 *
 * Convenience wrapper around @ref cs_compress_block_from for the staging
 * path: compresses @c cs->in_block[0..in_used) into @c cs->pending and, on
 * success, resets @c in_used to 0 so the accumulator is ready for the next
 * block.  On failure the accumulator is left untouched.
 *
 * @pre @c cs->in_used > 0.
 *
 * @param[in,out] cs Compression stream.
 * @return @ref ZXC_OK on success, negative @ref zxc_error_t on failure.
 */
static int cs_compress_one_block(zxc_cstream* cs) {
    const int rc = cs_compress_block_from(cs, cs->in_block, cs->in_used);
    if (LIKELY(rc == ZXC_OK)) cs->in_used = 0;
    return rc;
}

/**
 * @brief Copies what fits of a staged buffer into the caller's output.
 *
 * The single output pump: the compressor's pending buffer and the
 * decompressor's decoded block both drain through it. Returns the byte count.
 */
static size_t zxc_outbuf_push(zxc_outbuf_t* out, const uint8_t* RESTRICT src, size_t* RESTRICT pos,
                              const size_t len) {
    const size_t avail_out = out->size - out->pos;
    const size_t avail_src = len - *pos;
    const size_t n = avail_out < avail_src ? avail_out : avail_src;
    if (n) {
        ZXC_MEMCPY((uint8_t*)out->dst + out->pos, src + *pos, n);
        out->pos += n;
        *pos += n;
    }
    return n;
}

/** @brief Flushes the pending staging buffer; 1 once fully drained. */
static int cs_drain_pending(zxc_cstream* cs, zxc_outbuf_t* out) {
    zxc_outbuf_push(out, cs->pending, &cs->pending_pos, cs->pending_len);
    return cs->pending_pos == cs->pending_len;
}

/**
 * @brief Allocates and initialises a push compression stream.
 *
 * Copies the parameters of @p cfg (NULL = library defaults): level, block
 * size and checksum.  Forces single-threaded operation and disables progress
 * callbacks and seekable framing (those modes belong to the @c FILE*-based
 * pipeline).  A dictionary attached to @p cfg is REJECTED (the push-stream
 * format carries no dict_id, so a dictionary would produce undecodable
 * archives): the call returns @c NULL rather than silently dropping it.
 * Pre-sizes the @c pending buffer so that the file header / footer paths
 * never need a realloc.
 */
zxc_cstream* zxc_cstream_create(const zxc_cctx* cfg) {
    zxc_cstream* cs = (zxc_cstream*)ZXC_CALLOC(1, sizeof(*cs));
    if (UNLIKELY(!cs)) return NULL;  // LCOV_EXCL_LINE

    if (cfg) cs->opts = *zxc_cctx_params(cfg);

    // Push streams take no dictionary yet (deferred until a need arises): the
    // header never flags one, so a dictionary here would produce archives that
    // decode wrong elsewhere.
    if (UNLIKELY(cs->opts.dict || cs->opts.dict_size || cs->opts.dict_huf)) {
        ZXC_FREE(cs);
        return NULL;
    }

    cs->opts.level = ZXC_OPTS_LEVEL(&cs->opts, ZXC_LEVEL_DEFAULT);
    cs->opts.block_size = ZXC_OPTS_BLOCK_SIZE(&cs->opts, ZXC_BLOCK_SIZE_DEFAULT);
    // n_threads is ignored on this single-threaded path.
    cs->opts.n_threads = 0;
    cs->opts.progress_cb = NULL;
    cs->opts.user_data = NULL;
    cs->opts.seekable = 0;
    cs->block_size = cs->opts.block_size;

    // The block encoder reads its parameters from cs->opts on every call;
    // the context only needs to exist.
    cs->cctx = zxc_create_cctx();
    // LCOV_EXCL_START
    if (UNLIKELY(!cs->cctx)) {
        ZXC_FREE(cs);
        return NULL;
    }
    cs->in_block = (uint8_t*)ZXC_MALLOC(cs->block_size);
    if (UNLIKELY(!cs->in_block)) {
        zxc_free_cctx(cs->cctx);
        ZXC_FREE(cs);
        return NULL;
    }
    // LCOV_EXCL_STOP
    // Pre-size pending so the file header and footer paths never need realloc.
    cs->pending_cap = ZXC_FILE_HEADER_SIZE > ZXC_FOOTER_MAX_SIZE_WITH_DIGEST
                          ? ZXC_FILE_HEADER_SIZE
                          : ZXC_FOOTER_MAX_SIZE_WITH_DIGEST;
    cs->pending = (uint8_t*)ZXC_MALLOC(cs->pending_cap);
    // LCOV_EXCL_START
    if (UNLIKELY(!cs->pending)) {
        ZXC_FREE(cs->in_block);
        zxc_free_cctx(cs->cctx);
        ZXC_FREE(cs);
        return NULL;
    }
    // LCOV_EXCL_STOP
    cs->state = CS_INIT;
    return cs;
}

/**
 * @brief Stages the 16-byte file header into the @c pending buffer.
 *
 * @param[in,out] cs Compression stream.
 * @return @ref ZXC_OK on success, negative @ref zxc_error_t on failure.
 */
static int cs_stage_file_header(zxc_cstream* cs) {
    const int w = zxc_write_file_header(cs->pending, cs->pending_cap, cs->block_size,
                                        cs->opts.checksum_enabled, 0, 0, 0);
    if (UNLIKELY(w < 0)) return w;  // LCOV_EXCL_LINE
    cs->pending_len = (size_t)w;
    cs->pending_pos = 0;
    cs->total_out = (uint64_t)w;
    return ZXC_OK;
}

/**
 * @brief Stages the 8-byte EOF block into the @c pending buffer.
 *
 * The EOF block is a regular block header with @c block_type set to
 * `ZXC_BLOCK_EOF` and @c comp_size = 0; it carries no payload.
 *
 * @param[in,out] cs Compression stream.
 * @return @ref ZXC_OK on success, negative @ref zxc_error_t on failure.
 */
static int cs_stage_eof(zxc_cstream* cs) {
    // LCOV_EXCL_START
    if (UNLIKELY(ZXC_BLOCK_HEADER_SIZE > cs->pending_cap)) {
        uint8_t* nb = (uint8_t*)ZXC_REALLOC(cs->pending, ZXC_BLOCK_HEADER_SIZE);
        if (UNLIKELY(!nb)) return ZXC_ERROR_MEMORY;
        cs->pending = nb;
        cs->pending_cap = ZXC_BLOCK_HEADER_SIZE;
    }
    // LCOV_EXCL_STOP
    const zxc_block_header_t eof = {
        .block_type = (uint8_t)ZXC_BLOCK_EOF,
        .block_flags = 0,
        .reserved = 0,
        .header_checksum = 0,
        .comp_size = 0,
    };
    const int w = zxc_write_block_header(cs->pending, cs->pending_cap, &eof);
    if (UNLIKELY(w < 0)) return w;  // LCOV_EXCL_LINE
    cs->pending_len = (size_t)w;
    cs->pending_pos = 0;
    cs->total_out += (uint64_t)w;
    return ZXC_OK;
}

/**
 * @brief Stages the file footer into the @c pending buffer.
 *
 * The footer carries the input size and the compressed size; @c pending holds the
 * largest one from creation.
 *
 * @param[in,out] cs Compression stream.
 * @return @ref ZXC_OK on success, negative @ref zxc_error_t on failure.
 */
static int cs_stage_footer(zxc_cstream* cs) {
    const int w = zxc_write_file_footer(cs->pending, cs->pending_cap, cs->total_out, cs->total_in,
                                        cs->digest, cs->opts.checksum_enabled);
    if (UNLIKELY(w < 0)) return w;  // LCOV_EXCL_LINE
    cs->pending_len = (size_t)w;
    cs->pending_pos = 0;
    return ZXC_OK;
}

void zxc_cstream_free(zxc_cstream* cs) {
    if (!cs) return;
    ZXC_FREE(cs->pending);
    ZXC_FREE(cs->in_block);
    zxc_free_cctx(cs->cctx);
    ZXC_FREE(cs);
}

/**
 * @brief Returns the suggested input chunk size (configured block size).
 */
size_t zxc_cstream_in_size(const zxc_cstream* cs) { return cs ? cs->block_size : 0; }

/**
 * @brief Returns the suggested output chunk size.
 *
 * Sized to hold one full compressed block plus framing overhead, i.e.
 * @ref zxc_compress_block_bound applied to the configured block size.
 * Falls back to @c block_size when the bound is 0 (unusable block size).
 */
size_t zxc_cstream_out_size(const zxc_cstream* cs) {
    if (UNLIKELY(!cs)) return 0;  // LCOV_EXCL_LINE
    const size_t b = zxc_compress_block_bound(cs->block_size);
    return b == 0 ? cs->block_size : b;
}

/**
 * @brief Push-side entry point: feeds input and drains compressed output.
 *
 * Drives the @ref cstream_state_t machine: emits the file header on the
 * first call, then accumulates input until a block is full, compresses it,
 * and drains the result into @p out.  Each call makes as much progress as
 * either buffer allows; the function is fully reentrant.  See the public
 * contract in @ref zxc_cstream_compress for full semantics.
 *
 * The terminal states (@c CS_DRAIN_LAST, @c CS_DRAIN_EOF, @c CS_DRAIN_FOOTER,
 * @c CS_DONE, @c CS_ERRORED) are owned by @ref zxc_cstream_end; reaching
 * them here yields @ref ZXC_ERROR_NULL_INPUT.
 */
int64_t zxc_cstream_compress(zxc_cstream* cs, zxc_outbuf_t* out, zxc_inbuf_t* in) {
    if (UNLIKELY(!cs || !out || !in || in->pos > in->size || out->pos > out->size ||
                 (in->size > in->pos && !in->src) || (out->size > out->pos && !out->dst) ||
                 cs->state == CS_DONE)) {
        return ZXC_ERROR_NULL_INPUT;
    }
    if (UNLIKELY(cs->state == CS_ERRORED)) return cs->error_code;

    for (;;) {
        switch (cs->state) {
            case CS_INIT: {
                const int rc = cs_stage_file_header(cs);
                if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                cs->state = CS_DRAIN_HEADER;
                break;
            }

            case CS_DRAIN_HEADER:
            case CS_DRAIN_BLOCK: {
                if (!cs_drain_pending(cs, out)) return (int64_t)(cs->pending_len - cs->pending_pos);
                cs->state = CS_ACCUMULATE;
                break;
            }

            case CS_ACCUMULATE: {
                const size_t avail_in = in->size - in->pos;
                if (cs->in_used == 0 && avail_in >= cs->block_size) {
                    const int rc = cs_compress_block_from(cs, (const uint8_t*)in->src + in->pos,
                                                          cs->block_size);
                    if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                    in->pos += cs->block_size;
                    cs->state = CS_DRAIN_BLOCK;
                    break;
                }

                const size_t room = cs->block_size - cs->in_used;
                const size_t n = avail_in < room ? avail_in : room;
                if (n) {
                    ZXC_MEMCPY(cs->in_block + cs->in_used, (const uint8_t*)in->src + in->pos, n);
                    in->pos += n;
                    cs->in_used += n;
                }

                if (cs->in_used == cs->block_size) {
                    const int rc = cs_compress_one_block(cs);
                    if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                    cs->state = CS_DRAIN_BLOCK;
                    break;
                }
                // Block not yet full either in is empty or we made no progress.
                return 0;
            }

            case CS_DRAIN_LAST:
            case CS_DRAIN_EOF:
            case CS_DRAIN_FOOTER:
            case CS_DONE:
            case CS_ERRORED:
                // These states are owned by _end().
                return ZXC_ERROR_NULL_INPUT;
        }
    }
}

/**
 * @brief Finalises the stream: residual block (if any), EOF, and footer.
 *
 * Continues the same state machine as @ref zxc_cstream_compress through the
 * terminal states (@c CS_DRAIN_LAST -> @c CS_DRAIN_EOF -> @c CS_DRAIN_FOOTER
 * -> @c CS_DONE).  Reentrant: when @p out fills mid-drain, returns the
 * number of bytes still pending and resumes from where it left off on the
 * next call.  See the public contract in @ref zxc_cstream_end.
 */
int64_t zxc_cstream_end(zxc_cstream* cs, zxc_outbuf_t* out) {
    if (UNLIKELY(!cs || !out || cs->state == CS_DONE)) return ZXC_ERROR_NULL_INPUT;
    if (UNLIKELY(cs->state == CS_ERRORED)) return cs->error_code;

    for (;;) {
        switch (cs->state) {
            case CS_INIT: {
                // _end before any input, still need to emit file header.
                const int rc = cs_stage_file_header(cs);
                if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                cs->state = CS_DRAIN_HEADER;
                break;
            }

            case CS_DRAIN_HEADER:
            case CS_DRAIN_BLOCK: {
                if (!cs_drain_pending(cs, out)) return (int64_t)(cs->pending_len - cs->pending_pos);
                cs->state = CS_ACCUMULATE;
                break;
            }

            case CS_ACCUMULATE: {
                // Compress the residual partial block (if any), then EOF + footer.
                if (cs->in_used > 0) {
                    const int rc = cs_compress_one_block(cs);
                    if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                    cs->state = CS_DRAIN_LAST;
                    break;
                }
                // No residual data: go straight to EOF.
                {
                    const int rc = cs_stage_eof(cs);
                    if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                    cs->state = CS_DRAIN_EOF;
                    break;
                }
            }

            case CS_DRAIN_LAST: {
                if (!cs_drain_pending(cs, out)) return (int64_t)(cs->pending_len - cs->pending_pos);
                // After last data block -> EOF.
                const int rc = cs_stage_eof(cs);
                if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                cs->state = CS_DRAIN_EOF;
                break;
            }

            case CS_DRAIN_EOF: {
                if (!cs_drain_pending(cs, out)) return (int64_t)(cs->pending_len - cs->pending_pos);
                const int rc = cs_stage_footer(cs);
                if (UNLIKELY(rc < 0)) return cs_set_error(cs, rc);  // LCOV_EXCL_LINE
                cs->state = CS_DRAIN_FOOTER;
                break;
            }

            case CS_DRAIN_FOOTER: {
                if (!cs_drain_pending(cs, out)) return (int64_t)(cs->pending_len - cs->pending_pos);
                cs->state = CS_DONE;
                return 0;
            }

            case CS_DONE:
            case CS_ERRORED:
                return cs->state == CS_ERRORED ? cs->error_code : 0;  // LCOV_EXCL_LINE
        }
    }
}

// =====================================================================
// Decompression
// =====================================================================

/**
 * @enum dstream_state_t
 * @brief Lifecycle states of the push decompression stream.
 *
 * The decompressor implements a frame-aware parser: file header -> N
 * (data block header + payload [+ optional checksum]) -> EOF block ->
 * optional SEK index block -> file footer.  The states alternate between
 * *pulling* fixed- or variable-sized chunks from the caller's input, and
 * *emitting* the corresponding decoded output.
 *
 * @var dstream_state_t::DS_NEED_FILE_HEADER
 *      Pulling the 16-byte file header into @c scratch.
 * @var dstream_state_t::DS_NEED_BLOCK_HEADER
 *      Pulling an 8-byte block header into @c scratch.
 * @var dstream_state_t::DS_NEED_BLOCK_PAYLOAD
 *      Pulling a data block payload (and optional checksum) into @c payload.
 * @var dstream_state_t::DS_DECODE_BLOCK
 *      Calling the underlying block decoder on the accumulated payload.
 * @var dstream_state_t::DS_EMIT_DECODED
 *      Draining decoded bytes from @c decoded into @p out.
 * @var dstream_state_t::DS_NEED_SEK_HEADER
 *      Just past the EOF block of an archive whose header announced a seek
 *      table: pulling and validating its SEK block header.
 * @var dstream_state_t::DS_DRAIN_SEK_PAYLOAD
 *      Skipping the SEK payload bytes.
 * @var dstream_state_t::DS_NEED_FOOTER
 *      Pulling the file footer.
 * @var dstream_state_t::DS_VALIDATE_FOOTER
 *      Validating @c total_out.
 * @var dstream_state_t::DS_DONE
 *      A frame fully consumed and validated; a call with more input starts the next one.
 * @var dstream_state_t::DS_ERRORED
 *      Sticky error state; subsequent calls return the latched code.
 */
typedef enum {
    DS_NEED_FILE_HEADER = 0,
    DS_NEED_BLOCK_HEADER,
    DS_NEED_BLOCK_PAYLOAD,
    DS_DECODE_BLOCK,
    DS_EMIT_DECODED,
    DS_NEED_SEK_HEADER,
    DS_DRAIN_SEK_PAYLOAD,
    DS_NEED_FOOTER,
    DS_VALIDATE_FOOTER,
    DS_DONE,
    DS_ERRORED
} dstream_state_t;

/**
 * @struct zxc_dstream_s
 * @brief Internal state of a push decompression stream.
 *
 * Owns three accumulator regions: a fixed-size on-stack-style @c scratch
 * buffer for headers/footers/peeks, a heap @c payload buffer for variable
 * block payloads, and a heap @c decoded buffer that holds one decompressed
 * block before it is emitted to the caller.
 *
 * @var zxc_dstream_s::opts
 *      Decompression options (copied at creation time).
 * @var zxc_dstream_s::inner
 *      Underlying single-block decompression context.
 * @var zxc_dstream_s::inner_initialized
 *      Non-zero once @c inner has been initialised; gates the matching
 *      @ref zxc_cctx_free call at teardown.
 * @var zxc_dstream_s::block_size
 *      Block size declared by the file header; 0 until the header is parsed.
 * @var zxc_dstream_s::file_has_checksum
 *      File-level checksum flag declared by the file header.
 * @var zxc_dstream_s::file_has_seek
 *      Seek-table flag declared by the file header.
 * @var zxc_dstream_s::scratch
 *      Generic 32-byte accumulator for the file header, block headers and the
 *      footer; must hold the largest, a footer of @ref ZXC_FOOTER_MAX_SIZE_WITH_DIGEST (25).
 * @var zxc_dstream_s::scratch_used
 *      Number of bytes currently held in @c scratch.
 * @var zxc_dstream_s::scratch_need
 *      Target number of bytes for the current accumulation phase.
 * @var zxc_dstream_s::payload
 *      Heap buffer holding one block: header + compressed payload + optional
 *      checksum.
 * @var zxc_dstream_s::payload_cap
 *      Allocated capacity of @c payload.
 * @var zxc_dstream_s::payload_used
 *      Number of valid bytes currently in @c payload.
 * @var zxc_dstream_s::payload_need
 *      Target byte count for the current payload phase
 *      (= header size + comp_size + checksum size).
 * @var zxc_dstream_s::decoded
 *      Heap buffer holding the decoded output of one block (sized for the
 *      wild-copy fast path: @c block_size + @ref ZXC_DECOMPRESS_TAIL_PAD).
 * @var zxc_dstream_s::decoded_cap
 *      Allocated capacity of @c decoded.
 * @var zxc_dstream_s::decoded_size
 *      Real number of decoded bytes in @c decoded after the last decode.
 * @var zxc_dstream_s::decoded_pos
 *      Bytes already emitted from @c decoded; drain complete when
 *      @c decoded_pos == @c decoded_size.
 * @var zxc_dstream_s::cur_bh
 *      Parsed block header for the block currently being processed.
 * @var zxc_dstream_s::sek_remaining
 *      Bytes left to skip from a SEK block payload (only used in
 *      @c DS_DRAIN_SEK_PAYLOAD).
 * @var zxc_dstream_s::block_index
 *      Frame position of the next data block: seeds its checksum.
 * @var zxc_dstream_s::total_out
 *      Cumulative decompressed output size; cross-checked against the
 *      file footer.
 * @var zxc_dstream_s::frame_in
 *      Bytes of the frame consumed so far; place the footer.
 * @var zxc_dstream_s::after_frame
 *      Set once a frame is done: a header that follows must open with the magic word.
 * @var zxc_dstream_s::alloc_block_size
 *      Block size the @c payload, @c decoded and @c inner buffers were sized for,
 *      the largest seen so far: a frame keeps them unless it declares a larger one.
 * @var zxc_dstream_s::state
 *      Current state machine position (see @ref dstream_state_t).
 * @var zxc_dstream_s::error_code
 *      Sticky error code; valid only when @c state is @c DS_ERRORED.
 */
struct zxc_dstream_s {
    zxc_dparams_t opts;
    zxc_cctx_t inner;
    int inner_initialized;
    size_t block_size;
    int file_has_checksum;
    int file_has_seek;

    uint8_t scratch[32];
    size_t scratch_used;
    size_t scratch_need;

    uint8_t* payload;
    size_t payload_cap;
    size_t payload_used;
    size_t payload_need;

    uint8_t* decoded;
    size_t decoded_cap;
    size_t decoded_size;
    size_t decoded_pos;

    zxc_block_header_t cur_bh;
    uint64_t sek_remaining;

    uint64_t block_index;
    uint64_t total_out;
    uint64_t frame_in;
    uint64_t digest;
    int after_frame;
    size_t alloc_block_size;

    dstream_state_t state;
    int error_code;
};

/**
 * @brief Latches a sticky error on the decompression stream.
 *
 * Stores @p code in @c ds->error_code, transitions @c ds->state to
 * @c DS_ERRORED, and returns @p code.  Once errored, subsequent
 * @ref zxc_dstream_decompress calls return the same code without
 * performing further work.
 *
 * @param[in,out] ds   Decompression stream.
 * @param[in]     code Negative @ref zxc_error_t value to latch.
 * @return @p code (always negative).
 */
static int ds_set_error(zxc_dstream* ds, const int code) {
    ds->error_code = code;
    ds->state = DS_ERRORED;
    return code;
}

/**
 * @brief Accumulates caller input into a buffer until it holds the wanted size.
 *
 * The single input pump: the fixed-size frame accumulator (headers, footer, EOF
 * peek) and the variable-size block payload differ only in the buffer they
 * fill. Returns 1 once the target size is reached, 0 if more input is needed.
 */
static int ds_pull(uint8_t* RESTRICT dst, size_t* RESTRICT used, const size_t need,
                   zxc_inbuf_t* in) {
    const size_t want = need - *used;
    const size_t avail = in->size - in->pos;
    const size_t n = want < avail ? want : avail;
    if (n) {
        ZXC_MEMCPY(dst + *used, (const uint8_t*)in->src + in->pos, n);
        in->pos += n;
        *used += n;
    }
    return *used == need;
}

/** @brief Releases the per-frame buffers; the next header allocates them anew. */
static void ds_free_buffers(zxc_dstream* ds) {
    ZXC_FREE(ds->payload);
    ZXC_FREE(ds->decoded);
    if (ds->inner_initialized) zxc_cctx_free(&ds->inner);
    ds->payload = NULL;
    ds->decoded = NULL;
    ds->payload_cap = ds->decoded_cap = 0;
    ds->inner_initialized = 0;
    ds->alloc_block_size = 0;
}

/** @brief Puts @p ds at the start of a frame, its buffers kept for reuse. */
static void ds_start_frame(zxc_dstream* ds) {
    ds->state = DS_NEED_FILE_HEADER;
    ds->scratch_used = 0;
    ds->scratch_need = ZXC_FILE_HEADER_SIZE;
    ds->payload_used = ds->payload_need = 0;
    ds->decoded_size = ds->decoded_pos = 0;
    ds->sek_remaining = 0;
    ds->block_index = 0;
    ds->total_out = 0;
    ds->frame_in = 0;
    ds->digest = 0;
}

/**
 * @brief Allocates and initialises a push decompression stream.
 *
 * Copies the parameters of @p cfg (NULL = library defaults): only the
 * checksum setting matters here.  Multi-threading and the progress callback
 * are forced off (those modes belong to the @c FILE*-based pipeline), and a
 * dictionary attached to @p cfg makes the call return @c NULL.
 * @c block_size, @c file_has_checksum,
 * and the @c payload / @c decoded buffers are filled in lazily once the
 * file header is parsed.
 */
zxc_dstream* zxc_dstream_create(const zxc_dctx* cfg) {
    zxc_dstream* ds = (zxc_dstream*)ZXC_CALLOC(1, sizeof(*ds));
    if (UNLIKELY(!ds)) return NULL;  // LCOV_EXCL_LINE
    if (cfg) ds->opts = *zxc_dctx_params(cfg);
    if (UNLIKELY(ds->opts.dict || ds->opts.dict_size || ds->opts.dict_huf)) {
        ZXC_FREE(ds);
        return NULL;
    }
    ds->opts.n_threads = 0;
    ds->opts.progress_cb = NULL;
    ds->opts.user_data = NULL;
    ds_start_frame(ds);
    return ds;
}

/**
 * @brief Releases a decompression stream and all internal buffers.
 *
 * Safe to call with @c NULL.
 */
void zxc_dstream_free(zxc_dstream* ds) {
    if (UNLIKELY(!ds)) return;  // LCOV_EXCL_LINE
    ds_free_buffers(ds);
    ZXC_FREE(ds);
}

/**
 * @brief Returns 1 iff the stream has reached @c DS_DONE.
 */
int zxc_dstream_finished(const zxc_dstream* ds) { return (ds && ds->state == DS_DONE) ? 1 : 0; }

/**
 * @brief Returns the suggested input chunk size for the decompressor.
 *
 * Before the file header is parsed the call returns
 * @ref ZXC_BLOCK_SIZE_DEFAULT; afterwards it returns the maximal compressed
 * block size derived from the negotiated @c block_size.
 */
size_t zxc_dstream_in_size(const zxc_dstream* ds) {
    if (UNLIKELY(!ds)) return 0;  // LCOV_EXCL_LINE
    if (ds->block_size == 0) return ZXC_BLOCK_SIZE_DEFAULT;
    const size_t b = zxc_compress_block_bound(ds->block_size);
    return b == 0 ? ds->block_size : b;
}

/**
 * @brief Returns the suggested output chunk size for the decompressor.
 *
 * Equals the negotiated @c block_size; before the file header is parsed,
 * returns @ref ZXC_BLOCK_SIZE_DEFAULT.
 */
size_t zxc_dstream_out_size(const zxc_dstream* ds) {
    if (UNLIKELY(!ds)) return 0;  // LCOV_EXCL_LINE
    return ds->block_size == 0 ? ZXC_BLOCK_SIZE_DEFAULT : ds->block_size;
}

/** @brief Flushes the decoded block; 1 once fully drained. `produced` is optional. */
static int ds_drain_decoded(zxc_dstream* ds, zxc_outbuf_t* out, size_t* produced) {
    const size_t n = zxc_outbuf_push(out, ds->decoded, &ds->decoded_pos, ds->decoded_size);
    ds->total_out += n;
    if (produced) *produced += n;
    return ds->decoded_pos == ds->decoded_size;
}

/**
 * @brief Handles the @c DS_NEED_FILE_HEADER state.
 *
 * Pulls the 16-byte file header into @c scratch, parses it via
 * @ref zxc_read_file_header, and lazily allocates the @c payload and
 * @c decoded buffers (sized from the negotiated @c block_size).  The
 * @c decoded buffer is over-allocated by @ref ZXC_DECOMPRESS_TAIL_PAD bytes to
 * absorb wild-copy overflow and give the decoder's 4x ML bounds checks their
 * required tail headroom.  Initialises the underlying
 * decompression context and transitions to @c DS_NEED_BLOCK_HEADER.
 *
 * @param[in,out] ds Decompression stream.
 * @param[in,out] in Caller input buffer.
 * @return @c 1 if more input is needed, @c 0 to continue the outer loop,
 *         negative @ref zxc_error_t on validation/allocation failure.
 */
static int ds_handle_need_file_header(zxc_dstream* ds, zxc_inbuf_t* in) {
    const int full = ds_pull(ds->scratch, &ds->scratch_used, ds->scratch_need, in);
    // After a frame, bytes that open no other are corrupt, checked as they arrive.
    if (UNLIKELY(ds->after_frame && !zxc_magic_prefix_ok(ds->scratch, ds->scratch_used)))
        return ds_set_error(ds, ZXC_ERROR_CORRUPT_DATA);
    if (!full) return 1;

    size_t bs = 0;
    int has_csum = 0;
    int has_seek = 0;
    int has_dict = 0;
    const int rc = zxc_read_file_header(ds->scratch, ds->scratch_used, &bs, &has_csum, &has_dict,
                                        NULL, &has_seek);
    if (UNLIKELY(rc != ZXC_OK)) return ds_set_error(ds, rc);  // LCOV_EXCL_LINE
    // Push streams take no dictionary yet, so an archive requiring one is refused.
    if (UNLIKELY(has_dict)) return ds_set_error(ds, ZXC_ERROR_DICT_REQUIRED);
    ds->block_size = bs;
    ds->file_has_checksum = has_csum;
    ds->file_has_seek = has_seek;

    // Payload + decoded buffers sized from block_size, grow only: frames
    // alternating block sizes would otherwise reallocate them at every header.
    if (ds->alloc_block_size < ds->block_size) {
        ds_free_buffers(ds);
        const size_t pb = zxc_compress_block_bound(ds->block_size);
        // LCOV_EXCL_START
        if (UNLIKELY(pb == 0)) return ds_set_error(ds, ZXC_ERROR_OVERFLOW);
        // LCOV_EXCL_STOP
        ds->payload_cap = pb;
        ds->payload = (uint8_t*)ZXC_MALLOC(ds->payload_cap);

        ds->decoded_cap = ds->block_size + ZXC_DECOMPRESS_TAIL_PAD;
        ds->decoded = (uint8_t*)ZXC_MALLOC(ds->decoded_cap);
        // LCOV_EXCL_START
        if (UNLIKELY(!ds->payload || !ds->decoded)) return ds_set_error(ds, ZXC_ERROR_MEMORY);
        if (UNLIKELY(zxc_cctx_init(&ds->inner, ds->block_size, 0, 0, 0, 0) != ZXC_OK))
            return ds_set_error(ds, ZXC_ERROR_MEMORY);
        // LCOV_EXCL_STOP
        ds->inner_initialized = 1;
        ds->alloc_block_size = ds->block_size;
    }
    // The frame's geometry: the context may be sized for a larger block.
    ds->inner.chunk_size = ds->block_size;
    ds->inner.checksum_enabled = ds->file_has_checksum && ds->opts.checksum_enabled;

    ds->frame_in = ZXC_FILE_HEADER_SIZE;
    ds->state = DS_NEED_BLOCK_HEADER;
    ds->scratch_used = 0;
    ds->scratch_need = ZXC_BLOCK_HEADER_SIZE;
    return 0;
}

/**
 * @brief Handles the @c DS_NEED_BLOCK_HEADER state.
 *
 * Pulls 8 bytes into @c scratch and parses them as a block header.  If the
 * block is an EOF block, transitions to @c DS_NEED_SEK_HEADER or
 * @c DS_NEED_FOOTER, as the file header's seek-table flag says.  Otherwise, validates
 * the announced @c comp_size against the @c payload buffer capacity, copies
 * the parsed header into @c payload (the underlying decoder expects header
 * + body + optional checksum as a single contiguous frame), and transitions
 * to @c DS_NEED_BLOCK_PAYLOAD.
 *
 * @param[in,out] ds Decompression stream.
 * @param[in,out] in Caller input buffer.
 * @return @c 1 if more input is needed, @c 0 to continue the outer loop,
 *         negative @ref zxc_error_t on validation/allocation failure.
 */
static int ds_handle_need_block_header(zxc_dstream* ds, zxc_inbuf_t* in) {
    if (!ds_pull(ds->scratch, &ds->scratch_used, ds->scratch_need, in)) return 1;

    const int rc = zxc_read_block_header(ds->scratch, ds->scratch_used, &ds->cur_bh);
    if (UNLIKELY(rc != ZXC_OK)) return ds_set_error(ds, rc);  // LCOV_EXCL_LINE
    ds->frame_in += ZXC_BLOCK_HEADER_SIZE;

    if (ds->cur_bh.block_type == (uint8_t)ZXC_BLOCK_EOF) {
        // EOF block: one valid header, no payload, no checksum.
        if (UNLIKELY(zxc_check_eof_header(ds->scratch) != ZXC_OK))
            return ds_set_error(ds, ZXC_ERROR_BAD_HEADER);
        ds->state = ds->file_has_seek ? DS_NEED_SEK_HEADER : DS_NEED_FOOTER;
        ds->scratch_used = 0;
        ds->scratch_need =
            ds->file_has_seek
                ? ZXC_BLOCK_HEADER_SIZE
                : zxc_footer_layout(ds->frame_in, ds->total_out, ds->file_has_checksum).len;
        return 0;
    }

    // Data block: validate comp_size against the block_size negotiated in the file header.
    if (UNLIKELY((uint64_t)ds->cur_bh.comp_size > (uint64_t)ds->block_size))
        return ds_set_error(ds, ZXC_ERROR_BAD_BLOCK_SIZE);

    // Read comp_size [+ ZXC_BLOCK_CHECKSUM_SIZE if file-level checksums].
    const uint64_t need = (uint64_t)ds->cur_bh.comp_size +
                          (ds->file_has_checksum ? (uint64_t)ZXC_BLOCK_CHECKSUM_SIZE : 0U);
    if (UNLIKELY(need > ds->payload_cap)) return ds_set_error(ds, ZXC_ERROR_BAD_BLOCK_SIZE);

    // Feed the full block (header + payload + opt csum) to zxc_decompress_block,
    // so prefix with the 8-byte header we just parsed.
    ZXC_MEMCPY(ds->payload, ds->scratch, ZXC_BLOCK_HEADER_SIZE);
    ds->payload_used = ZXC_BLOCK_HEADER_SIZE;
    ds->payload_need = (size_t)need + ZXC_BLOCK_HEADER_SIZE;
    // LCOV_EXCL_START
    if (UNLIKELY(ds->payload_need > ds->payload_cap)) {
        // grow
        uint8_t* nb = (uint8_t*)ZXC_REALLOC(ds->payload, ds->payload_need);
        if (UNLIKELY(!nb)) return ds_set_error(ds, ZXC_ERROR_MEMORY);
        ds->payload = nb;
        ds->payload_cap = ds->payload_need;
    }
    // LCOV_EXCL_STOP
    ds->state = DS_NEED_BLOCK_PAYLOAD;
    return 0;
}

/**
 * @brief Push-side entry point: feeds compressed input and drains decoded output.
 *
 * Drives the @ref dstream_state_t machine: file header, then per-block
 * (header + payload + optional checksum) -> decode -> emit, repeated until
 * the EOF block, optional SEK index block, and file footer have been parsed
 * and validated.  Each call makes as much progress as @p in and @p out
 * allow; the function is fully reentrant.  See the public contract in
 * @ref zxc_dstream_decompress for full semantics.
 *
 * @par End of stream
 * Once @c DS_VALIDATE_FOOTER succeeds, the stream is in @c DS_DONE and the call
 * returns, @c in->pos just past the frame. A later call with input starts the
 * next frame; without, it returns @c 0.
 *
 * @par Errors
 * On any negative return the stream becomes errored (sticky); subsequent
 * calls keep returning the same code until @ref zxc_dstream_free.
 */
int64_t zxc_dstream_decompress(zxc_dstream* ds, zxc_outbuf_t* out, zxc_inbuf_t* in) {
    if (UNLIKELY(!ds || !out || !in || in->pos > in->size || out->pos > out->size ||
                 (in->size > in->pos && !in->src) || (out->size > out->pos && !out->dst))) {
        return ZXC_ERROR_NULL_INPUT;
    }
    if (UNLIKELY(ds->state == DS_ERRORED)) return ds->error_code;
    if (ds->state == DS_DONE) {
        if (in->pos == in->size) return 0;
        ds_start_frame(ds);  // concatenated archives: what follows is another frame
    }

    size_t produced = 0;

    for (;;) {
        switch (ds->state) {
            case DS_NEED_FILE_HEADER: {
                const int rc = ds_handle_need_file_header(ds, in);
                if (rc == 1) return (int64_t)produced;
                if (UNLIKELY(rc < 0)) return rc;
                break;
            }

            case DS_NEED_BLOCK_HEADER: {
                const int rc = ds_handle_need_block_header(ds, in);
                if (rc == 1) return (int64_t)produced;
                if (UNLIKELY(rc < 0)) return rc;
                break;
            }

            case DS_NEED_BLOCK_PAYLOAD: {
                if (!ds_pull(ds->payload, &ds->payload_used, ds->payload_need, in))
                    return (int64_t)produced;
                ds->frame_in += ds->payload_need - ZXC_BLOCK_HEADER_SIZE;
                ds->state = DS_DECODE_BLOCK;
                break;
            }

            case DS_DECODE_BLOCK: {
                // The frame's block plus margin: the kept buffers may be larger.
                const size_t work_sz = ds->block_size + ZXC_DECOMPRESS_TAIL_PAD;
                const int direct = (out->size - out->pos) >= work_sz;
                uint8_t* const ddst = direct ? (uint8_t*)out->dst + out->pos : ds->decoded;
                const int dsz = zxc_decompress_chunk_wrapper(
                    &ds->inner, ds->payload, ds->payload_used, ddst, work_sz, ds->block_index);
                if (UNLIKELY(dsz < 0)) return ds_set_error(ds, dsz);
                ds->block_index++;
                // Folded only when DS_VALIDATE_FOOTER will compare it.
                if (ds->file_has_checksum && ds->opts.checksum_enabled)
                    ds->digest = zxc_digest_combine(
                        ds->digest,
                        zxc_le32(ds->payload + ds->payload_used - ZXC_BLOCK_CHECKSUM_SIZE));

                if (direct) {
                    out->pos += (size_t)dsz;
                    produced += (size_t)dsz;
                    ds->total_out += (uint64_t)dsz;
                    ds->decoded_size = 0;
                    ds->decoded_pos = 0;
                    ds->state = DS_NEED_BLOCK_HEADER;
                    ds->scratch_used = 0;
                    ds->scratch_need = ZXC_BLOCK_HEADER_SIZE;
                    break;
                }

                ds->decoded_size = (size_t)dsz;
                ds->decoded_pos = 0;
                ds->state = DS_EMIT_DECODED;
                break;
            }

            case DS_EMIT_DECODED: {
                const int done = ds_drain_decoded(ds, out, &produced);
                if (!done) return (int64_t)produced;
                ds->state = DS_NEED_BLOCK_HEADER;
                ds->scratch_used = 0;
                ds->scratch_need = ZXC_BLOCK_HEADER_SIZE;
                break;
            }

            case DS_NEED_SEK_HEADER: {
                // Checked as bytes arrive: a wrong header fails without waiting.
                const int full = ds_pull(ds->scratch, &ds->scratch_used, ds->scratch_need, in);
                const int rc = zxc_check_seek_header(ds->scratch, ds->scratch_used, ds->total_out,
                                                     ds->block_size, &ds->sek_remaining);
                if (UNLIKELY(rc == ZXC_ERROR_CORRUPT_DATA)) return ds_set_error(ds, rc);
                if (!full) return (int64_t)produced;
                ds->frame_in += ZXC_BLOCK_HEADER_SIZE + ds->sek_remaining;
                ds->state = DS_DRAIN_SEK_PAYLOAD;
                break;
            }

            case DS_DRAIN_SEK_PAYLOAD: {
                const size_t avail = in->size - in->pos;
                const size_t n =
                    (uint64_t)avail < ds->sek_remaining ? avail : (size_t)ds->sek_remaining;
                in->pos += n;
                ds->sek_remaining -= n;
                if (ds->sek_remaining > 0) return (int64_t)produced;
                ds->state = DS_NEED_FOOTER;
                ds->scratch_used = 0;
                ds->scratch_need =
                    zxc_footer_layout(ds->frame_in, ds->total_out, ds->file_has_checksum).len;
                break;
            }

            case DS_NEED_FOOTER: {
                // Checked as bytes arrive, like the SEK header.
                const int full = ds_pull(ds->scratch, &ds->scratch_used, ds->scratch_need, in);
                const zxc_footer_layout_t fl =
                    zxc_footer_layout(ds->frame_in, ds->total_out, ds->file_has_checksum);
                const int rc =
                    zxc_check_file_footer(ds->scratch, ds->scratch_used, &fl, ds->total_out, NULL);
                if (UNLIKELY(rc == ZXC_ERROR_CORRUPT_DATA)) return ds_set_error(ds, rc);
                if (!full) return (int64_t)produced;
                ds->state = DS_VALIDATE_FOOTER;
                break;
            }

            case DS_VALIDATE_FOOTER: {
                const uint64_t stored_digest = ds->file_has_checksum ? zxc_le64(ds->scratch) : 0;
                if (ds->file_has_checksum && ds->opts.checksum_enabled &&
                    UNLIKELY(stored_digest != ds->digest))
                    return ds_set_error(ds, ZXC_ERROR_BAD_CHECKSUM);
                // The call ends with the frame, its output handed over before
                // anything that follows is looked at.
                ds->after_frame = 1;
                ds->state = DS_DONE;
                return (int64_t)produced;
            }

            case DS_DONE:
                return (int64_t)produced;  // LCOV_EXCL_LINE

            case DS_ERRORED:
                return ds->error_code;
        }
    }
}
