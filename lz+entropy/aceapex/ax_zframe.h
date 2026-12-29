/* ax_zframe.h - zstd frame check before every decompression of archive bytes (2.6.5, SEC-ZSTD-1). C99 and C++.
 * One identical copy in src/, c/ and python/csrc/ (claim head_python_csrc_in_sync).
 *
 * ZSTD_decompress and ZSTD_decompressDCtx decode every frame of their input in turn, and a libzstd built with
 * ZSTD_LEGACY_SUPPORT (the system libzstd of Debian and Ubuntu: formats v0.5-v0.7; zstd < 1.6.0 builds by default)
 * hands a legacy frame to its v0.x decoder. ACEAPEX archives hold only zstd v1 frames, so each frame is checked
 * before libzstd sees the bytes: magic 0xFD2FB528 at its start, its size from ZSTD_findFrameCompressedSize (which
 * parses only the v1 header and block headers of a v1 frame). A legacy or skippable frame anywhere in the input, or a
 * truncated frame, fails the check; checking the first frame alone would let a legacy frame behind a valid one through.
 */
#ifndef AX_ZFRAME_H
#define AX_ZFRAME_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <zstd.h>

/* 1 when src[0..n) is one zstd v1 frame (2.6.7; until 2.6.6 a sequence of them), 0 otherwise. n == 0: no frame, 1
   (decoding nothing gives 0 bytes) */
static inline int ax_zframes_ok(const void* src, size_t n) {
#ifdef AX_ZFRAME_NO_CHECK   /* negative control of verify/repro/zstd_legacy only: no check, every frame reaches libzstd */
    (void)src; (void)n; return 1;
#else
    const unsigned char* p = (const unsigned char*)src;
    size_t pos = 0;
    while (pos < n) {
        size_t sz;
        if (n - pos < 4 || p[pos] != 0x28 || p[pos + 1] != 0xB5 || p[pos + 2] != 0x2F || p[pos + 3] != 0xFD) return 0;
        sz = ZSTD_findFrameCompressedSize(p + pos, n - pos);
        if (ZSTD_isError(sz) || sz == 0 || sz > n - pos) return 0;
        pos += sz;
#ifndef AX_ZFRAME_MULTI_NO_CHECK
        /* SPEC-VAL-1 (2.6.7, D8): FORMAT_ACEPX2 3 - a chunk is a single zstd frame. Every release encoder writes one
           (ZSTD_compress / ZSTD_compress2); until 2.6.6 the CPU decoders let libzstd decode a chain of v1 frames, the GPU
           plan refused it. AX_ZFRAME_MULTI_NO_CHECK: negative control of verify/repro/zstd_multi only. */
        if (pos < n) return 0;
#endif
    }
    return 1;
#endif
}

/* LZ-TINY-1 (2.7.1). A chunk's buffer is sized from its table entry before its bytes are decoded; until 2.7.0 the only
 * bound was the stream's decoded size (<= orig, <= 4 x orig + 1 MiB), and orig grows by 64 MiB per 64-byte block entry:
 * 284 B - 6.5 KB archives asked for 268 MiB - 6.7 GB (verify/repro/tiny_alloc). Now a chunk stored as zstd must be able
 * to hold its output: RFC 8878 - a frame header takes at least 6 bytes, every block a 3-byte header and at most 128 KiB
 * of output (Block_Maximum_Size). Every frame libzstd writes obeys it, so no archive of a release encoder is refused.
 * ax_zframe_max(n): the most bytes one zstd frame stored in n bytes can decode to (0 below 9 bytes). */
static inline uint64_t ax_zframe_max(uint64_t n) {
#ifdef AX_TINY_NO_CHECK   /* negative control of verify/repro/tiny_alloc only */
    (void)n; return UINT64_MAX;
#else
    if (n < 9) return 0;
    if (n > ((uint64_t)1 << 40)) return UINT64_MAX;
    return (n - 6) / 3 * (uint64_t)131072;
#endif
}
/* The same for a tagged literal chunk (FORMAT 3.2.3) of n stored bytes starting at p (n >= 1): mode 0 and the reserved
 * modes - one frame after the mode byte; mode 1 (DNA pack) - the seq frame (ceil(raw/4) bytes) after the mode byte and
 * the 20-byte header; modes 2 and 3 (open, rANS pieces) - no bound by bytes: a rANS piece of ~166 bytes decodes any
 * length (a valid chunk of one repeated symbol), bounded by the stream size and ACEAPEX_LZ_MEM_LIMIT only. */
static inline uint64_t ax_lit_tagged_max(const unsigned char* p, uint64_t n) {
    uint64_t m;
    if (n < 1) return 0;
    if (p[0] == 2 || p[0] == 3) return UINT64_MAX;
    if (p[0] != 1) return ax_zframe_max(n - 1);
    if (n < 21) return 0;
    m = ax_zframe_max(n - 21);
    return m > UINT64_MAX / 4 ? UINT64_MAX : 4 * m;
}
/* ACEAPEX_LZ_MEM_LIMIT (2.7.1, opt-in, unset = no limit): the largest buffer an LZ decoder (version 2) may size from
 * archive fields - a decoded stream, a chunk, a slice window, a block - in bytes, with an optional K, M or G suffix
 * (binary). An archive that needs more is refused before the allocation, as corrupt or unsupported (ACEAPEX_ERR_DATA, as
 * the CM profile's memory limit), not as out of memory. Read with getenv in every build, also a library
 * built without ACEAPEX_ENV_TUNING: it can only refuse, never change archive bytes or output. Read once per process. */
static inline uint64_t ax_lz_mem_limit(void) {
    static int ready = 0; static uint64_t lim = 0;
    if (!ready) {
        const char* e = getenv("ACEAPEX_LZ_MEM_LIMIT"); uint64_t v = 0;
        if (e && *e) {
            char* end = 0; unsigned long long x = strtoull(e, &end, 10); v = (uint64_t)x;
            if (end && (*end == 'K' || *end == 'k')) v = x > (UINT64_MAX >> 10) ? UINT64_MAX : (uint64_t)x << 10;
            else if (end && (*end == 'M' || *end == 'm')) v = x > (UINT64_MAX >> 20) ? UINT64_MAX : (uint64_t)x << 20;
            else if (end && (*end == 'G' || *end == 'g')) v = x > (UINT64_MAX >> 30) ? UINT64_MAX : (uint64_t)x << 30;
            if (!v) v = 1;   /* a value of 0 or garbage: the strictest limit, not none */
        }
        lim = v; ready = 1;
    }
    return lim;
}
/* 1 when a buffer of n bytes sized from archive fields is allowed */
static inline int ax_lz_mem_ok(uint64_t n) { const uint64_t l = ax_lz_mem_limit(); return !l || n <= l; }
#endif
