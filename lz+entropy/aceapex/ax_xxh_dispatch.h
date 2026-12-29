/* ax_xxh_dispatch.h - XXH3-64 with the SIMD path chosen at run time (2.9.3, XXHD-293). One identical copy in src/, c/ and
 * python/csrc/ (scripts/cdec_test.sh checks that they are byte for byte the same).
 *
 * The release builds target x86-64-v2, so xxHash compiles its SSE2 kernel; on CPUs with AVX2 the AVX2 kernel is about
 * twice as fast (CHK293: the whole-output check at level 1 costs +47 % of the decode with SSE2, +28 % with AVX2). Here the
 * AVX2 kernel is compiled beside the default one with a target attribute and picked once per process from
 * __builtin_cpu_supports("avx2") - the scheme of xxHash's own xxh_x86dispatch.c, but static: no global XXH* symbol
 * (lzbench #366). Every path gives the same 64-bit value (XXH3 is defined on bytes, not on the SIMD width), so archives
 * and checks do not change. aarch64 builds already use NEON (compile time); other targets: xxHash's default.
 *
 * Use: include this file in place of xxhash.h (with XXH_INLINE_ALL defined, as every aceapex reader does). It turns the
 * dispatch on only when xxhash.h has not been included yet in this unit, on x86-64 with GCC or Clang; otherwise the
 * functions below are plain XXH3 (a host's own xxHash, ACEAPEX_NO_XXH; MSVC; other targets).
 *   ax_xxh3_64(p, n)            = XXH3_64bits(p, n)
 *   ax_xxh3_update(state, p, n) = XXH3_64bits_update(state, p, n)
 * AX_XXH_NO_AVX2: never take the AVX2 path (the other half of head_xxh_dispatch). AX_XXH_BAD_AVX2: negative control of
 * head_xxh_dispatch only - the AVX2 one-shot path returns a wrong value. */
#ifndef AX_XXH_DISPATCH_H
#define AX_XXH_DISPATCH_H

#if defined(XXH_INLINE_ALL) && !defined(XXHASH_H_5627135585666179) && !defined(AX_XXH_NO_AVX2) \
    && (defined(__x86_64__) || defined(__amd64__)) && (defined(__GNUC__) || defined(__clang__))
#define XXH_X86DISPATCH                                   /* xxhash.h compiles its SSE2 and AVX2 kernels side by side */
#define XXH_DISPATCH_AVX2 1
#define XXH_TARGET_SSE2   __attribute__((target("sse2")))
#define XXH_TARGET_AVX2   __attribute__((target("avx2")))
#include <immintrin.h>                             /* the AVX2 types for the target-attribute kernel, as in xxh_x86dispatch.c */
#endif
#include "xxhash.h"

#if defined(XXH_X86DISPATCH) && defined(XXH_INLINE_ALL) && !defined(AX_XXH_NO_AVX2)
#define AX_XXH_HAVE_AVX2 1
/* libgcc / compiler-rt fill the CPU model before main (it also checks that the OS saves the YMM state); reading it is a
   load from a table that never changes afterwards - no cache here, no race between threads */
static inline int ax_xxh_avx2(void) { return __builtin_cpu_supports("avx2") ? 1 : 0; }
XXH_TARGET_AVX2 static inline XXH64_hash_t ax_xxh3_long_avx2(const void* p, size_t n) {
    XXH64_hash_t h = XXH3_hashLong_64b_internal(p, n, XXH3_kSecret, sizeof(XXH3_kSecret), XXH3_accumulate_avx2, XXH3_scrambleAcc_avx2);
#ifdef AX_XXH_BAD_AVX2
    h ^= 1;
#endif
    return h; }
XXH_TARGET_AVX2 static inline XXH_errorcode ax_xxh3_update_avx2(XXH3_state_t* s, const void* p, size_t n) {
    return XXH3_update(s, (const xxh_u8*)p, n, XXH3_accumulate_avx2, XXH3_scrambleAcc_avx2); }
#endif

static inline XXH64_hash_t ax_xxh3_64(const void* p, size_t n) {
#ifdef AX_XXH_HAVE_AVX2
    if (n > XXH3_MIDSIZE_MAX && ax_xxh_avx2()) return ax_xxh3_long_avx2(p, n);
#endif
    return XXH3_64bits(p, n); }
static inline XXH_errorcode ax_xxh3_update(XXH3_state_t* s, const void* p, size_t n) {
#ifdef AX_XXH_HAVE_AVX2
    if (ax_xxh_avx2()) return ax_xxh3_update_avx2(s, p, n);
#endif
    return XXH3_64bits_update(s, p, n); }
/* 1 when this build takes the AVX2 path on this CPU (for the claim's report) */
static inline int ax_xxh3_path_avx2(void) {
#ifdef AX_XXH_HAVE_AVX2
    return ax_xxh_avx2();
#else
    return 0;
#endif
}
#endif
