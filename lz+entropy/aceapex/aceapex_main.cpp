#include "ax_bwt_cfg.h"  // first: AX_BWT / AX_BWT_EMBED (the BWT codec and libsais in this build, TB22MAC-1) before any header tests it
#include "aceapex.h"
#include "ax_align.h"
#include "ax_env.h"      // ax_getenv: tuning knobs only with ACEAPEX_ENV_TUNING (lzbench #336)
#include "ax_fast.h"     // axf_le32/64: little-endian fields (the fast profile and the empty archive are endian-safe, 2.6.1)
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <stdint.h>
#include <string>
#include <memory>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#ifndef _WIN32
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif
#endif
#ifndef _WIN32
#include <sys/stat.h>
#if defined(__linux__)
#include <sys/vfs.h>   // fstatfs: tmpfs detection (CLI-MT-1)
#include <sys/syscall.h>   // SYS_memfd_create (2.9.1: the raw call, so the CLI builds on glibc 2.17)
#endif
#ifndef _WIN32
#include <signal.h>
#endif
#include <sys/types.h>
#endif
#ifdef _WIN32
#include <process.h>
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << MAP_HUGE_SHIFT)
#endif
#include <pthread.h>
#include <atomic>
#include <new>
#include <thread>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <zstd.h>
#include <zstd_errors.h>   // ZSTD_getErrorCode: out of memory told from a corrupt frame (2.6.3)
// 2.10 (ZCHKD-210): every zstd frame the writer makes carries its content checksum (XXH64; FORMAT_ACEPX2 5). A reader's libzstd
// checks it, so a damaged byte inside a frame is refused, also by a region read (ZCHK-210: no silent damage left in default
// archives at levels 11-14, text and genomes). +4 B per frame. The format is unchanged: readers of 2.9 read these archives.
// AX_ZSTD_NO_CHECKSUM: negative control of head_zstd_checksum only (the frames of 2.9). AX_ZSTD_CHECKSUM=0 (builds with
// ACEAPEX_ENV_TUNING only, like AX_ENC=chain): the 2.9 frames, so the cross-version fixtures written before 2.10 stay
// re-encodable byte for byte (head_fixture_encode_determinism, cross_matrix det). Release builds ignore it (ax_getenv).
static inline int ax_zstd_chk() {
#ifdef AX_ZSTD_NO_CHECKSUM
    return 0;
#else
    const char* e = ax_getenv("AX_ZSTD_CHECKSUM"); return !(e && e[0] == '0' && !e[1]);
#endif
}
static size_t ax_zstd_compress(void* dst, size_t cap, const void* src, size_t n, int level) {
    ZSTD_CCtx* x = ZSTD_createCCtx(); if (!x) return (size_t)-ZSTD_error_memory_allocation;
    ZSTD_CCtx_setParameter(x, ZSTD_c_compressionLevel, level);
    if (ax_zstd_chk()) ZSTD_CCtx_setParameter(x, ZSTD_c_checksumFlag, 1);
    const size_t r = ZSTD_compress2(x, dst, cap, src, n); ZSTD_freeCCtx(x); return r; }
#define ZSTD_compress ax_zstd_compress   /* the writer's one-shot zstd calls (token chunks, DNA pack frames, lit_fse.cpp) */
#define AX_ZSTD_CHECKSUM(ctx) do { if (ax_zstd_chk()) ZSTD_CCtx_setParameter(ctx, ZSTD_c_checksumFlag, 1); } while (0)
#define XXH_STATIC_LINKING_ONLY
#if !defined(ACEAPEX_NO_XXH) && !defined(XXH_INLINE_ALL)
#define XXH_INLINE_ALL      // xxHash private to aceapex (static): no global XXH* to clash with a host's copy (lzbench #366)
#endif
#include "ax_xxh_dispatch.h"   // xxhash.h with the AVX2 kernel chosen at run time on x86-64 (2.9.3, XXHD-293); same values
#define OUR_CHECKSUM(buf,sz) ax_xxh3_64(buf,sz)
#include "ax_zframe.h"   // 2.6.5: only zstd v1 frames reach libzstd (no legacy v0.x decoder on archive bytes)
// 2.8.0 (TurboBench #78): the public level numbers swap 1..10 and 11..20 - 1-8 the fast profile, 11-14 the default
// profile - and 0 or below is 12 (= 2.7.x level 2, the bytes of a call that sets no level); 21 (CM) and above unchanged.
// Every encoder keeps the 2.7.x numbers inside; aceapex_compress and the CLI convert once at their entry. The same map
// as TurboBench's `(lev + 10) % 20` (powturbo, #78), so a plugin that drops that line writes the same bytes.
static inline int ax_level_internal(int level) { if (level <= 0) return 2; if (level <= 10) return level + 10; if (level <= 20) return level - 10; return level; }
#include "lit_fse.cpp"
#include "ax_rans.h"
#include "ax_lit_open.h"

 
#define HASH_SIZE    0xFFFF
#define MAX_DIST     (128 * 1024 * 1024)
#define BLOCK_SIZE   (1 * 1024 * 1024)
// Per-call state is thread-local (30.09: two library calls at once - lzbench -T2 - shared the block
// size, the decode error flag and the DNA hint, and 2 of 4569 files came back as errors; 2.1.0 gave
// wrong bytes on 22). A thread started inside a call inherits its caller's state through AxThreads::spawn.
static thread_local size_t g_block_size = BLOCK_SIZE; // runtime adaptive, set in encode_file
// 2.10 (ARCH-GPU-1C, Yakiv 18.12): the region-access mode of the default profile (aceapex_compress_ra, CLI --ra) - set on
// the calling thread for one compress call and handed to the encoder's threads (AxSpawn). It only supplies encoder
// parameters the environment could already give in tuning builds: 64 KiB blocks, 64 KiB literal chunks, 4 KiB token
// chunks (ax_cfg). The format is unchanged; without it every byte is as before (claim head_ra_profile).
// g_ra = 2 (aceapex_compress_ra_gpu, CLI --ra-gpu; Yakiv 18.12, ARCH-GPU-1 step 3): the same plus the open profile of v2
// (AX_PROFILE=open: no zstd frame - the GPU reads a 4 KiB region in 0.62 ms on an L4, 0.76 ms on a T4; chr1 +4.9 %).
static thread_local int g_ra = 0;
static const char* ax_cfg(const char* name) {
    const char* e = ax_getenv(name);
    if (e || !g_ra) return e;
    if (!strcmp(name, "ACEAPEX_BS") || !strcmp(name, "LIT_CHUNK")) return "65536";
    if (!strcmp(name, "FSE_CHUNK")) return "4096";
    if (!strcmp(name, "AX_PROFILE") && g_ra == 2) return "open";
    return nullptr; }
extern thread_local int g_input_is_dna;
extern thread_local int g_enc_level;
static thread_local std::atomic<int> t_dec_err_own{0};
static thread_local std::atomic<int>* t_dec_err = nullptr;
static inline std::atomic<int>& ax_dec_err(){ return t_dec_err ? *t_dec_err : t_dec_err_own; }
#define g_dec_err (ax_dec_err())
// 2.6.3: an allocation that fails inside an API call ends that call with ACEAPEX_ERR_MEMORY; no exception leaves the
// library and none reaches the end of a thread (std::terminate: lzbench aborted on 32-bit, aceapex,1 then aceapex_fast,1
// on silesia.tar). The public functions (aceapex_api.cpp, ax_api) set t_oom to their call's flag; threads inherit it.
// ax_nomem marks the call failed (and g_dec_err, which stops the decode paths); ax_guard / ax_guarded run work that may
// throw on a thread or between a spawn and its join. Outside an API call (t_oom null: the CLI) exceptions go on as before.
static thread_local std::atomic<int>* t_oom = nullptr;
static inline void ax_nomem(){ if (t_oom) t_oom->store(1); g_dec_err = 1; }
static inline bool ax_oom(){ return t_oom && t_oom->load(); }
static void* ax_guard(void* (*fn)(void*), void* arg){
    try { return fn(arg); } catch (...) { if (!t_oom) throw; ax_nomem(); return nullptr; } }
template <class F> static void ax_guarded(F&& f){ try { f(); } catch (...) { if (!t_oom) throw; ax_nomem(); } }
struct AxSpawn { void* (*fn)(void*); void* arg; std::atomic<int>* err; std::atomic<int>* oom; size_t bs; int dna, lvl, ra; };
static void* ax_tramp(void* p){ AxSpawn s=*(AxSpawn*)p; delete (AxSpawn*)p;
    t_dec_err=s.err; t_oom=s.oom; g_block_size=s.bs; g_input_is_dna=s.dna; g_enc_level=s.lvl; g_ra=s.ra; return ax_guard(s.fn,s.arg); }
static std::atomic<long> g_ax_spawned{0};             // threads started by the codec (claim head_enc_threads)
// The threads of one parallel step: spawn(i, ...) starts thread i, join() (or the destructor) joins those started. The
// table is allocated without throwing; a thread that cannot be started (no memory for the table or its AxSpawn,
// pthread_create failing) marks the call ACEAPEX_ERR_MEMORY, its work left undone (CLI: done on the caller).
struct AxThreads {
    struct T { pthread_t t; bool ok; };
    T* p; size_t n;
    explicit AxThreads(size_t k) : p(k ? new (std::nothrow) T[k]() : nullptr), n(p ? k : 0) {}
    AxThreads(const AxThreads&) = delete; AxThreads& operator=(const AxThreads&) = delete;
    ~AxThreads() { join(); delete[] p; }
    void spawn(size_t i, void* (*fn)(void*), void* arg) {
        AxSpawn* s = i < n ? new (std::nothrow) AxSpawn{fn,arg,&ax_dec_err(),t_oom,g_block_size,g_input_is_dna,g_enc_level,g_ra} : nullptr;
        if (s && pthread_create(&p[i].t, nullptr, ax_tramp, s) == 0) { p[i].ok = true; g_ax_spawned.fetch_add(1); return; }
        delete s;
        if (t_oom) ax_nomem(); else fn(arg);
    }
    void join() { for (size_t i = 0; i < n; i++) if (p[i].ok) { pthread_join(p[i].t, nullptr); p[i].ok = false; } }
};
// Encoder thread budget of the current call (2.2.1): encode_file sets it from its `threads`; the entropy
// stage (literal lanes, the three token streams) keeps to it. Before 2.2.1 that stage started up to
// 3 + CPU-count threads whatever the budget (lzbench -I1: 146 % CPU). 0 = not set (no cap).
static thread_local int g_enc_threads = 0;
static inline int ax_enc_budget(int want){ return g_enc_threads > 0 ? std::max(1, std::min(want, g_enc_threads)) : std::max(1, want); }
// run a pool-style worker on n threads: n-1 started, one is the caller (n <= 1: no thread at all)
static void ax_run_pool(int n, void* (*fn)(void*), void* arg){
    if (n <= 1) { ax_guard(fn, arg); return; }
    AxThreads t((size_t)n-1);
    for (int i = 0; i < n-1; i++) t.spawn((size_t)i, fn, arg);
    ax_guard(fn, arg);
    t.join();
}
#define MAX_THREADS  16
#define BLOCK_MARKER 0xFF
#define ZSTD_LEVEL   22
 
struct BlockResult {
    uint8_t* lit_buf; uint8_t* off_buf;
    uint8_t* len_buf; uint8_t* cmd_buf;
    size_t   lit_size, off_size, len_size, cmd_size;
    int      overflow;
};
 
struct PoolState {
    const uint8_t* src; size_t src_size;
    size_t num_blocks; BlockResult* results;
    std::atomic<size_t> next_block;
};
 
// A worker's buffers for one block at the worst case (literals 2 x block + 1 KiB, offsets and lengths 6 x that, commands
// 1.25 x): one set per worker for the whole call. A block's result is then copied out at its real size (2.6.4, MEM:
// until 2.6.3 every block kept its worst-case buffers until the streams were joined, about 28.5 x the block in address
// space, so level 1 on silesia reserved the whole 4 GiB of a 32-bit process; the archive bytes are the same).
struct BlockScratch { uint8_t *lit, *off, *len, *cmd; size_t cap; };
struct WorkerArgs {
    int thread_id;
    struct ThreadHashTable* htab;
    PoolState* pool;
    BlockScratch scratch;
};
 
// Positions in the tables are relative to the block start (matches never leave the
// block), stored as uint32: pos/epoch 4+4 bytes per slot, chain 4 bytes per block
// position instead of 8, and the chain is reset per block so a stale link can never
// look like a valid relative position. Halves the per-thread working set; the
// candidate sequence and the archive bytes are unchanged.
#define AX_NOPOS 0xFFFFFFFFu
struct ThreadHashTable {
    uint32_t* pos;
    uint32_t* epoch;
    uint32_t* chain;
    uint32_t  cur_epoch;
    uint32_t  hash_mask;
    uint32_t  chain_mask;
    int       max_attempts;
    int       l1;          // l1 encoder (ADR-020): 8K-slot head table (64 KB with epochs), no chain
    int       noflat;      // no offset flattening (l1)
    uint32_t  minl;        // shortest match taken (l1: 32; 0 = any)
    uint32_t  skip;        // literal-run skip shift (l1: 4; 0 = off)
    int       h16;         // AX_HASH12 (tuning builds): head table keyed by 12 bytes, not 4 (DNA: a 4-byte key holds 256
                           // values, its latest position is rarely the copy; results/reality-2026-10-02.log T1, AX_REFSEG)
};
// head-table slot of position p: 4 bytes (default) or, AX_HASH12 in tuning builds, 12 bytes (the callers stay 12
// bytes before the block end: pos + 12 < bend)
static inline uint32_t ax_hslot(const ThreadHashTable* ht, const uint8_t* p) {
#ifdef ACEAPEX_ENV_TUNING
    if (ht->h16) { const uint64_t a = AX_read64(p); const uint32_t b = AX_read32(p + 8);
        return (uint32_t)(((a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)b * 0xC2B2AE3D27D4EB4Full)) >> 42) & ht->hash_mask; }
#endif
    return ((AX_read32(p)*0x9E3779B1u)>>10)&ht->hash_mask;
}
 
struct BlockOffsets {
    uint64_t lit_off, off_off, len_off, cmd_off;
    uint64_t lit_sz,  off_sz,  len_sz,  cmd_sz;
};


 
static inline void wv(uint8_t* buf, size_t& ptr, uint32_t val,
                      size_t limit, int& ov, int sid) {
    while (val >= 0x80) {
        if (ptr >= limit) { ov=sid; return; }
        buf[ptr++] = (uint8_t)((val & 0x7F) | 0x80); val >>= 7;
    }
    if (ptr >= limit) { ov=sid; return; }
    buf[ptr++] = (uint8_t)val;
}
 
static inline uint32_t min_match_len(uint32_t dist) {
    if (dist < 128)     return 6;
    if (dist < 16384)   return 8;
    if (dist < 2097152) return 10;
    return 12;
}
 

// Match length from l on, capped at min(maxl, 65535): 8 bytes per step (XOR + ctz)
// instead of byte by byte. Same result as the byte loop it replaces.
static inline uint32_t ax_ext(const uint8_t* a, const uint8_t* b, uint32_t l, uint32_t maxl) {
    uint32_t cap = maxl < 65535 ? maxl : 65535;
    while (l + 8 <= cap) {
        uint64_t x = AX_read64(a + l) ^ AX_read64(b + l);
        if (x) return l + (uint32_t)(__builtin_ctzll(x) >> 3);
        l += 8;
    }
    while (l < cap && a[l] == b[l]) l++;
    return l;
}
struct Match { uint32_t len, off; int rep; };
// AX_MAXDIST (experiment, builds with ACEAPEX_ENV_TUNING only): matches farther back than this many bytes are not taken
// (density against match reach; default MAX_DIST - every match lies inside its block anyway, see find_matches)
static inline uint32_t ax_max_dist() {
    static const uint32_t v = [] { const char* e = ax_getenv("AX_MAXDIST"); const unsigned long long x = e ? strtoull(e, 0, 10) : 0;
        return (x > 0 && x < MAX_DIST) ? (uint32_t)x : (uint32_t)MAX_DIST; }();
    return v;
}
// bstart here is the window's low end: the block start, or (AX_REFSEG, tuning builds) the start of the reference prefix
static inline int find_matches(const uint8_t* src, size_t pos, size_t bstart, size_t bend,
                                ThreadHashTable* ht, uint32_t* rep, Match* out, int maxout) {
    int max_attempts = ht->max_attempts;
    int n = 0;
    uint32_t maxl = (uint32_t)(bend - pos);
    for (int i = 0; i < 4 && n < maxout; i++) {
        uint32_t d = rep[i]; if (pos < bstart+d) continue;
        if (AX_read32(src+pos)!=AX_read32(src+pos-d)) continue;
        uint32_t l=ax_ext(src+pos,src+pos-d,4,maxl);
        if (l>=6) out[n++]={l,d,i};
    }
    uint32_t h=ax_hslot(ht,src+pos);
    uint32_t rp=(uint32_t)(pos-bstart);
    uint32_t hr=(ht->epoch[h]==ht->cur_epoch)?ht->pos[h]:AX_NOPOS;
    ht->pos[h]=rp; ht->epoch[h]=ht->cur_epoch;
    if (hr!=AX_NOPOS && !ht->l1) ht->chain[rp & ht->chain_mask]=hr;
    int64_t cur=(hr==AX_NOPOS)?-1:(int64_t)bstart+hr; int attempts=max_attempts;
    while(cur>=(int64_t)bstart && attempts-->0 && n<maxout) {
        uint32_t dist=(uint32_t)(pos-cur); if(dist>=ax_max_dist()) break;
        bool is_rep=false; for(int r=0;r<4;r++) if(dist==rep[r]){is_rep=true;break;}
        if(!is_rep){
            uint32_t mlen=min_match_len(dist);
            if(pos+8<=bend&&AX_read64(src+pos)==AX_read64(src+cur)){
                uint32_t l=ax_ext(src+pos,src+cur,8,maxl);
                if(l>=mlen) out[n++]={l,dist,-1};
            } else if((pos+8>bend || mlen<8) && AX_read32(src+pos)==AX_read32(src+cur)){
                // GEMFIX-1 B1: with 8 bytes compared and different the match is < 8 bytes - it can pass only mlen 6 (dist < 128)
                uint32_t l=ax_ext(src+pos,src+cur,4,maxl);
                if(l>=mlen) out[n++]={l,dist,-1};
            }
        }
        if (ht->l1) break;
        uint32_t nr=ht->chain[(uint32_t)(cur-bstart) & ht->chain_mask];
        if(nr==AX_NOPOS) break; int64_t nxt=(int64_t)bstart+nr;
        if(nxt>=cur) break; cur=nxt;
    }
    return n;
}
// The origin table of compress_block, one per thread, freed when the thread ends. A pthread key, not a thread_local
// unique_ptr (2.6.3): glibc ends the process when it cannot allocate the record of a C++ thread_local destructor ("failed
// to register TLS destructor: out of memory"), which is exactly when memory runs out. nullptr: no memory.
static pthread_key_t ax_origin_key; static bool ax_origin_key_ok = false; static pthread_once_t ax_origin_once = PTHREAD_ONCE_INIT;
static thread_local uint32_t* t_origin = nullptr;
static uint32_t* ax_origin_table() {
    if (t_origin) return t_origin;
    pthread_once(&ax_origin_once, [] { ax_origin_key_ok = pthread_key_create(&ax_origin_key, free) == 0; });
    uint32_t* p = ax_origin_key_ok ? (uint32_t*)malloc((size_t)1048576 * sizeof(uint32_t)) : nullptr;
    if (!p || pthread_setspecific(ax_origin_key, p) != 0) { free(p); return nullptr; }
    return t_origin = p;
}
// wlo < bstart (AX_REFSEG, tuning builds): the bytes [wlo, bstart) are a history the block may copy from (a reference
// segment put before it): entered into the head table first, matches may reach back to wlo. Default wlo = bstart.
static bool ax_scratch_init(BlockScratch& w, size_t block_size) {
    const size_t cap = block_size * 2 + 1024;
    w.cap = cap; w.lit = (uint8_t*)malloc(cap); w.off = (uint8_t*)malloc(cap * 6); w.len = (uint8_t*)malloc(cap * 6);
    w.cmd = (uint8_t*)malloc(cap + cap / 4 + 4);
    return w.lit && w.off && w.len && w.cmd;
}
static void ax_scratch_free(BlockScratch& w) { free(w.lit); free(w.off); free(w.len); free(w.cmd); w = BlockScratch{}; }
static void compress_block_into(const uint8_t* src, size_t src_size, size_t bstart, size_t bend,
                                ThreadHashTable* ht, BlockResult* res, size_t wlo, const BlockScratch& w);
// The block into the worker's scratch, then its four streams copied out at their real sizes (2.6.4, MEM). res->overflow
// 99: no memory (encode_file fails the call).
static void compress_block(const uint8_t* src, size_t src_size,
                            size_t bstart, size_t bend,
                            ThreadHashTable* ht, BlockResult* res, const BlockScratch& w, size_t wlo = (size_t)-1) {
    res->lit_buf = res->off_buf = res->len_buf = res->cmd_buf = nullptr;
    if (bend - bstart > (w.cap - 1024) / 2) { res->overflow = 99; return; }   // a block larger than the scratch was sized for
    compress_block_into(src, src_size, bstart, bend, ht, res, wlo, w);
    if (res->overflow == 99) return;
    auto out = [](const uint8_t* from, size_t n) { uint8_t* q = (uint8_t*)malloc(n ? n : 1); if (q && n) memcpy(q, from, n); return q; };
    res->lit_buf = out(w.lit, res->lit_size); res->off_buf = out(w.off, res->off_size);
    res->len_buf = out(w.len, res->len_size); res->cmd_buf = out(w.cmd, res->cmd_size);
    if (!res->lit_buf || !res->off_buf || !res->len_buf || !res->cmd_buf) res->overflow = 99;
}
// without a worker (research tools, src/encode_streaming.cpp, src/acepx3.cpp): a scratch for this one block
static void compress_block(const uint8_t* src, size_t src_size, size_t bstart, size_t bend,
                           ThreadHashTable* ht, BlockResult* res, size_t wlo = (size_t)-1) {
    BlockScratch w{};
    if (!ax_scratch_init(w, bend - bstart)) { ax_scratch_free(w); res->lit_buf = res->off_buf = res->len_buf = res->cmd_buf = nullptr; res->overflow = 99; return; }
    compress_block(src, src_size, bstart, bend, ht, res, w, wlo); ax_scratch_free(w);
}
static void compress_block_into(const uint8_t* src, size_t src_size,
                                size_t bstart, size_t bend,
                                ThreadHashTable* ht, BlockResult* res_out, size_t wlo, const BlockScratch& w) {
    if (wlo > bstart) wlo = bstart;
    size_t bsz = bend - bstart;
    const size_t cap = bsz * 2 + 1024;
    // the streams are written into the scratch through a local result; the caller copies them out
    BlockResult rs{w.lit, w.off, w.len, w.cmd, 0, 0, 0, 0, 0}; BlockResult* const res = &rs;
    struct Out { BlockResult* to; const BlockResult* from; ~Out() { to->lit_size = from->lit_size; to->off_size = from->off_size;
        to->len_size = from->len_size; to->cmd_size = from->cmd_size; to->overflow = from->overflow; } } out_guard{res_out, res};
    size_t lit_cap=cap, off_cap=cap*6, len_cap=cap*6, cmd_cap=cap+cap/4+4;
 
    ht->cur_epoch++;
    if (ht->cur_epoch == 0) {
        memset(ht->epoch, 0, (ht->hash_mask+1)*sizeof(uint32_t)); ht->cur_epoch = 1;
    }
    if (!ht->l1) { size_t n = bsz < (size_t)ht->chain_mask + 1 ? bsz : (size_t)ht->chain_mask + 1;
      memset(ht->chain, 0xFF, n * sizeof(uint32_t)); }        // no stale links from earlier blocks
    for (size_t p = wlo; p + 16 <= bstart; p++) {             // AX_REFSEG: the prefix into the head table (l1: no chain)
        const uint32_t hh = ax_hslot(ht, src + p); ht->pos[hh] = (uint32_t)(p - wlo); ht->epoch[hh] = ht->cur_epoch; }
 
    size_t lit_i=0, off_i=0, len_i=0, cmd_i=0, pos=bstart;
    uint32_t rep[4]={1,2,4,8}, lit_run=0, miss=0;
    int ov=0;
    res->cmd_buf[cmd_i++] = BLOCK_MARKER;

    // ULTRA: Chain flattening origin table
    // origin[local_pos] = original literal source position (local)
    // heap, on the thread's first encode: as a thread_local array (4 MiB of TLS) every thread of a process linking the
    // library paid 4 MiB of RSS at creation, including decode-only threads (16 stream threads: +64 MiB, found 02.10)
    uint32_t* const origin = ax_origin_table();
    if (!origin) { res->overflow = 99; return; }                // no memory: encode_file fails the call
    size_t flat_pos = 0; // track which positions are initialized
    auto init_origin = [&](size_t from, size_t to) {
        for (size_t i = from; i < to && i < 1048576; i++) origin[i] = (uint32_t)i;
    };
    // AX_ENC=l1 (enc-l1, not default; changes archive bytes, format unchanged): no offset
    // flattening, only matches >= 32 bytes (shorter repeats stay literals, zstd/rANS of the
    // literal stream takes them), literal runs skipped 1 + miss>>4 bytes at a time.
    // AX_NOFLAT / AX_MINL / AX_SKIP override each knob.
    const int noflat = ht->noflat;
    const uint32_t l1_minl = ht->minl, l1_skip = ht->skip;
    // GEMFIX-1 B2: origin[i] = i is written lazily - only below the position of a flattened match (the only reads), and a
    // flattened match's own range is written by the flattening itself; the values read are those of the full init (same bytes)
 
    auto flush_lit = [&]() {
        while (lit_run > 0 && !ov) {
            uint32_t chunk = (lit_run > 128) ? 128 : lit_run;
            if (cmd_i >= cmd_cap) { ov=4; return; }
            res->cmd_buf[cmd_i++] = (uint8_t)(chunk-1);
            lit_run -= chunk;
        }
    };
 
    while (pos + 12 < bend && !ov) {
        uint32_t c_len=0, c_off=0; int c_rep=-1;
        Match matches[36]; int nm=find_matches(src,pos,wlo,bend,ht,rep,matches,36);
        for(int mi=0;mi<nm;mi++) if(matches[mi].len>c_len){c_len=matches[mi].len;c_off=matches[mi].off;c_rep=matches[mi].rep;}
        if (c_len >= 6 && c_len < 64 && pos+13 < bend) {
            uint32_t h1=ax_hslot(ht,src+pos+1);
            int64_t mp1=(ht->epoch[h1]==ht->cur_epoch)?(int64_t)wlo+ht->pos[h1]:-1;
            if (mp1>=0 && (size_t)mp1>=wlo && (size_t)mp1<pos+1) {
                uint32_t dist1=(uint32_t)(pos+1-mp1);
                if (dist1<ax_max_dist() && dist1!=rep[0]) {
                    uint32_t mlen1=min_match_len(dist1);
                    uint32_t maxl1=(uint32_t)(bend-pos-1);
                    if (pos+9<=bend && AX_read64(src+pos+1)==AX_read64(src+mp1)) {
                        uint32_t l1=8;
                        l1=ax_ext(src+pos+1,src+mp1,l1,maxl1);
                        if (l1 >= mlen1 && l1 > c_len + 1) {
                            if (lit_i < lit_cap) {
                                res->lit_buf[lit_i++]=src[pos]; lit_run++; miss++;
                                pos++;
                                c_len=l1; c_off=dist1; c_rep=-1;
                            }
                        }
                    }
                }
            }
            // Lazy check pos+2
            if (c_len >= 6 && c_len < 64 && pos+14 < bend) {
                uint32_t h2=ax_hslot(ht,src+pos+2);
                int64_t mp2=(ht->epoch[h2]==ht->cur_epoch)?(int64_t)wlo+ht->pos[h2]:-1;
                if (mp2>=0 && (size_t)mp2>=wlo && (size_t)mp2<pos+2) {
                    uint32_t dist2=(uint32_t)(pos+2-mp2);
                    if (dist2<ax_max_dist() && dist2!=rep[0]) {
                        uint32_t maxl2=(uint32_t)(bend-pos-2);
                        if (pos+10<=bend && AX_read64(src+pos+2)==AX_read64(src+mp2)) {
                            uint32_t l2=8;
                            l2=ax_ext(src+pos+2,src+mp2,l2,maxl2);
                            if (l2 >= 6 && l2 > c_len + 2 && lit_i+1 < lit_cap) {
                                res->lit_buf[lit_i++]=src[pos]; lit_run++; miss++;
                                res->lit_buf[lit_i++]=src[pos+1]; lit_run++;
                                pos+=2;
                                c_len=l2; c_off=dist2; c_rep=-1;
                            }
                        }
                    }
                }
            }
        }
        if (c_len >= 6 && c_len < l1_minl) c_len = 0;       // l1: short matches stay literals for zstd
        if (c_len >= 6) {
            flush_lit(); if (ov) break; miss=0;
            uint32_t lv=c_len-6;
            if (c_rep != -1) {
                if (cmd_i>=cmd_cap) { ov=4; break; }
                if (lv<15) { res->cmd_buf[cmd_i++]=(uint8_t)(0x80|(c_rep<<4)|lv); }
                else { res->cmd_buf[cmd_i++]=(uint8_t)(0x80|(c_rep<<4)|0x0F);
                       wv(res->len_buf,len_i,lv-15,len_cap,ov,3); if(ov) break; }
                uint32_t rd=rep[c_rep];
                for (int i=c_rep;i>0;i--) rep[i]=rep[i-1]; rep[0]=rd;
            } else {
                if (cmd_i>=cmd_cap) { ov=4; break; }
                if (lv<62) { res->cmd_buf[cmd_i++]=(uint8_t)(0xC0|lv); }
                else { res->cmd_buf[cmd_i++]=0xFE;
                       wv(res->len_buf,len_i,lv,len_cap,ov,3); if(ov) break; }
                // ULTRA: Chain flattening with validation
                size_t local_pos = pos - bstart;
                uint32_t flat_off = c_off;
                if (!noflat && c_off <= local_pos && local_pos < 1048576) {
                    if (flat_pos < local_pos) { init_origin(flat_pos, local_pos); flat_pos = local_pos; }
                    size_t src_local = local_pos - c_off;
                    uint32_t orig_src = origin[src_local];
                    if (orig_src != src_local) {
                        uint32_t candidate = (uint32_t)(local_pos - orig_src);
                        // Validate ALL bytes
                        bool valid = (candidate <= local_pos && candidate < 8388608u);
                        for (size_t fi = 0; fi < c_len && valid; fi++) {
                            if (src[bstart + local_pos - candidate + fi] !=
                                src[bstart + local_pos - c_off + fi])
                                valid = false;
                        }
                        if (valid) flat_off = candidate;
                    }
                    for (size_t fi = 0; fi < c_len && local_pos+fi < 1048576 && src_local+fi < 1048576; fi++)
                        origin[local_pos + fi] = origin[src_local + fi];
                    const size_t wend = local_pos + c_len < 1048576 ? local_pos + c_len : 1048576;
                    if (flat_pos < wend) flat_pos = wend;
                }
                wv(res->off_buf,off_i,flat_off,off_cap,ov,2); if(ov) break;
                rep[3]=rep[2]; rep[2]=rep[1]; rep[1]=rep[0]; rep[0]=flat_off;
            }
            // Insert intermediate positions for short matches only
            // Insert intermediate positions for short matches only
            if (c_len < 32) {
              uint32_t step=1+(c_len>>3);
              for(size_t ii=1;ii<c_len&&pos+ii+(ht->h16?12:4)<bend;ii+=step){
                uint32_t hh=ax_hslot(ht,src+pos+ii);
                if (!ht->l1) ht->chain[(uint32_t)(pos+ii-wlo)&ht->chain_mask]=(ht->epoch[hh]==ht->cur_epoch)?ht->pos[hh]:AX_NOPOS;
                ht->pos[hh]=(uint32_t)(pos+ii-wlo); ht->epoch[hh]=ht->cur_epoch;
              }
            }
            pos+=c_len; continue;
        }
        if (lit_i>=lit_cap) { ov=1; break; }
        res->lit_buf[lit_i++]=src[pos++]; lit_run++; miss++;
        if (miss>=1 && pos+12<bend) {
            uint32_t hh=ax_hslot(ht,src+pos);
            if(hh<=ht->hash_mask) { ht->pos[hh]=(uint32_t)(pos-wlo); ht->epoch[hh]=ht->cur_epoch; }
            if (lit_i>=lit_cap) { ov=1; break; }
            res->lit_buf[lit_i++]=src[pos++]; lit_run++;
            // l1: skip faster through literal runs (LZ4-style): 1 + miss>>l1_skip extra bytes
            if (l1_skip) { size_t k = miss >> l1_skip; if (k > 64) k = 64;
                if (k && pos + k + 12 < bend && lit_i + k <= lit_cap) {
                    memcpy(res->lit_buf + lit_i, src + pos, k); lit_i += k; lit_run += (uint32_t)k; pos += k; } }
        }
    }
    if (!ov) {
        while (pos<bend) {
            if (lit_i>=lit_cap) { ov=1; break; }
            res->lit_buf[lit_i++]=src[pos++]; lit_run++;
        }
        flush_lit();
    }
    res->lit_size=lit_i; res->off_size=off_i;
    res->len_size=len_i; res->cmd_size=cmd_i; res->overflow=ov;
}
 
#ifdef ACEAPEX_ENV_TUNING
// AX_REFSEG prototype (scripts/refseg.cpp, tuning builds only; not a format): the tool supplies a block's reference
// prefix (bytes of another assembly, or their reverse complement); the block is parsed after it with matches allowed
// into it. Null (the default and every library call) = blocks alone, as always.
typedef size_t (*AxRefFn)(void* ctx, size_t block, const uint8_t** prefix);
static AxRefFn g_ax_ref_fn = nullptr; static void* g_ax_ref_ctx = nullptr;
#endif
static void* worker_func(void* arg) {
    WorkerArgs* wa=(WorkerArgs*)arg;
    PoolState*  ps=wa->pool;
    while (true) {
        size_t bid=ps->next_block.fetch_add(1);
        if (bid>=ps->num_blocks) break;
        size_t bstart=bid*g_block_size, bend=bstart+g_block_size;
        if (bend>ps->src_size) bend=ps->src_size;
#ifdef ACEAPEX_ENV_TUNING
        if (g_ax_ref_fn) { const uint8_t* pre = nullptr; const size_t pl = g_ax_ref_fn(g_ax_ref_ctx, bid, &pre);
            if (pl) { static thread_local std::vector<uint8_t> V; const size_t n = bend - bstart; V.resize(pl + n + 64);
                memcpy(V.data(), pre, pl); memcpy(V.data() + pl, ps->src + bstart, n); memset(V.data() + pl + n, 0, 64);
                compress_block(V.data(), pl + n, pl, pl + n, wa->htab, &ps->results[bid], wa->scratch, 0); continue; } }
#endif
        compress_block(ps->src,ps->src_size,bstart,bend,wa->htab,&ps->results[bid],wa->scratch);
    }
    return nullptr;
}
 
static inline void copy_match(uint8_t* dst, size_t out_ptr, uint32_t dist, uint32_t len) {
    uint8_t* d = dst + out_ptr;
    const uint8_t* s = dst + out_ptr - dist;
    if (__builtin_expect(dist >= len, 1)) { memcpy(d, s, len); return; }
    if (dist == 1) { memset(d, s[0], len); return; }
    uint32_t done = 0;
    while (done + dist <= len) { memcpy(d + done, s, dist); done += dist; }
    if (done < len) memcpy(d + done, s, len - done);
}
 
// SPEC-VAL-1 (2.6.7, D9): FORMAT_ACEPX2 2 - a varint is at most 5 bytes, inside its slice, of at most 31 bits. A varint cut
// by the slice end, longer than 5 bytes or above 31 bits reads as AX_VARINT_BAD: as a distance it is > out, as a length
// (lv + 6, or 15 + lv + 6, no u32 wrap) it writes past the block (block_size <= 64 MiB) - the checks of the match loop
// refuse the block. Until 2.6.6 the partial value was used (a cut varint) and lv + 6 could wrap to a short match. Only
// the slow path changes: the 1- and 2-byte varints of the fast path are complete by construction. AX_VARINT_NO_CHECK:
// negative control of verify/repro/varint only.
#define AX_VARINT_BAD 0x7FFFFFFFu
static inline uint32_t read_varint(const uint8_t* buf, size_t& ptr, size_t limit) {
    if (__builtin_expect(ptr < limit, 1)) {
        uint8_t b0 = buf[ptr];
        if (__builtin_expect(!(b0 & 0x80), 1)) { ptr++; return b0; }
        if (__builtin_expect(ptr + 1 < limit, 1)) {
            uint8_t b1 = buf[ptr+1];
            if (__builtin_expect(!(b1 & 0x80), 1)) {
                ptr += 2;
                return (uint32_t)(b0 & 0x7F) | ((uint32_t)b1 << 7);
            }
        }
    }
    uint32_t val=0, shift=0;
    while (ptr<limit && shift<=28) {                 // a valid varint has <= 5 bytes; a corrupt one must not shift past 31 (UBSan)
        uint8_t b=buf[ptr++];
#ifndef AX_VARINT_NO_CHECK
        if (shift==28 && (b&0xF8)) return AX_VARINT_BAD;   // a 5th byte with more than 3 value bits or a continuation
#endif
        val|=(uint32_t)(b&0x7F)<<shift;
        if (!(b&0x80)) return val; shift+=7;
    }
#ifndef AX_VARINT_NO_CHECK
    return AX_VARINT_BAD;                             // cut by the slice end (FORMAT 2: "reading past the slice end is an error")
#else
    return val;
#endif
}
 

// ULTRA: D=1 depth analyzer
// Checks if ALL match sources are in literal-only zones (never in match-written zones)
// If true: two-phase decode is provably correct
static void analyze_depth(
    size_t dst_size,
    const uint8_t* off, size_t off_sz,
    const uint8_t* len, size_t len_sz,
    const uint8_t* cmd, size_t cmd_sz, size_t block_id)
{
    // First pass: collect all ops with positions
    struct Op { uint32_t dst; uint32_t src; uint32_t len; uint8_t is_lit; };
    static Op ops[131072];
    size_t n=0;
    size_t op=0,np=0,cp=0,out=0;
    uint32_t rep[4]={1,2,4,8};
    while(out<dst_size && cp<cmd_sz && n<131072) {
        uint8_t c=cmd[cp++];
        if(c==0xFF){rep[0]=1;rep[1]=2;rep[2]=4;rep[3]=8;continue;}
        if(c<0x80) {
            uint32_t l=c+1;
            ops[n++]={(uint32_t)out,(uint32_t)0,l,1};
            out+=l;
        } else if((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3,lv=c&0x0F;
            if(lv==0x0F)lv+=read_varint(len,np,len_sz);
            uint32_t l=lv+6,dist=rep[ri];
            if(ri>0){for(int i=ri;i>0;i--)rep[i]=rep[i-1];rep[0]=dist;}
            if(!dist||out+l>dst_size)break;
            ops[n++]={(uint32_t)out,(uint32_t)(out-dist),l,0};
            out+=l;
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np,len_sz):(uint32_t)(c&0x3F);
            uint32_t l=lv+6,dist=read_varint(off,op,off_sz);
            rep[3]=rep[2];rep[2]=rep[1];rep[1]=rep[0];rep[0]=dist;
            if(!dist||out+l>dst_size)break;
            ops[n++]={(uint32_t)out,(uint32_t)(out-dist),l,0};
            out+=l;
        }
    }

    // Second pass: for each match, check if src overlaps any MATCH dst
    // Build match dst ranges first
    size_t d1_safe=0, d2_dep=0;
    for(size_t i=0;i<n;i++) {
        if(ops[i].is_lit) continue;
        uint32_t src_start=ops[i].src;
        uint32_t src_end=ops[i].src+ops[i].len;
        bool has_match_dep=false;
        // Check all previous match destinations
        for(size_t j=0;j<i;j++) {
            if(ops[j].is_lit) continue; // skip literals
            uint32_t mdst_start=ops[j].dst;
            uint32_t mdst_end=ops[j].dst+ops[j].len;
            // Does our src overlap this match's dst?
            if(src_start < mdst_end && src_end > mdst_start) {
                has_match_dep=true;
                break;
            }
        }
        if(has_match_dep) d2_dep++;
        else d1_safe++;
    }
    fprintf(stderr, "block %zu: matches=%zu D1_safe=%.1f%% D2_dep=%.1f%%\n",
        block_id, d1_safe+d2_dep,
        (d1_safe+d2_dep)?100.0*d1_safe/(d1_safe+d2_dep):0,
        (d1_safe+d2_dep)?100.0*d2_dep/(d1_safe+d2_dep):0);
}

// 16-byte wild copies (the zstd/LZ4 way): a run or match is written in 16-byte steps
// that may run past its end, so the caller guarantees 16 bytes of slack inside the
// block and, for literals, inside the block's literal slice. A match closer than 16
// bytes is first expanded byte-wise to a period P = dist*ceil(16/dist) >= 16, after
// which 16-byte steps from d-P read only bytes already written (self-overlap as
// period; a known technique, see ZSTD_overlapCopy8 / LZ4).
static inline void ax_copy16(uint8_t* d, const uint8_t* s) { memcpy(d, s, 16); }
static inline void ax_wild_copy(uint8_t* d, const uint8_t* s, uint32_t len) {
    uint8_t* e = d + len;
    do { ax_copy16(d, s); d += 16; s += 16; } while (d < e);
}
static inline void ax_wild_copy32(uint8_t* d, const uint8_t* s, uint32_t len) {   // needs 32 bytes of slack, s <= d - 32 or s disjoint
    uint8_t* e = d + len;
    do { memcpy(d, s, 32); d += 32; s += 32; } while (d < e);
}
// Close matches without a byte loop: dist 1 is a run of one byte (16-byte stores of that byte); dist 2..15 builds
// the 16-byte pattern with one pshufb (lane i takes byte i mod dist of the source) and stores it every P bytes,
// P = the largest multiple of dist <= 16, so each store continues the period; dist >= 16 never overlaps a
// 16-byte step. Same bytes as the byte loop; 16 bytes of slack as the wild copies. Without SSSE3: period expansion.
#if defined(__SSSE3__)
alignas(16) static const uint8_t ax_pat_mask[16][16] = {
    {0},{0},{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1},{0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0},{0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3},
    {0,1,2,3,4,0,1,2,3,4,0,1,2,3,4,0},{0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3},{0,1,2,3,4,5,6,0,1,2,3,4,5,6,0,1},
    {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7},{0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6},{0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5},
    {0,1,2,3,4,5,6,7,8,9,10,0,1,2,3,4},{0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3},{0,1,2,3,4,5,6,7,8,9,10,11,12,0,1,2},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,1},{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0}};
#endif
static inline void ax_match_fast(uint8_t* d, uint32_t dist, uint32_t len) {
    if (dist >= 32) { ax_wild_copy32(d, d - dist, len); return; }
    if (dist >= 16) { ax_wild_copy(d, d - dist, len); return; }
    uint8_t* e = d + len;
#if defined(__SSSE3__)
    __m128i v;
    uint32_t P;
    if (dist == 1) { v = _mm_set1_epi8((char)d[-1]); P = 16; }
    else { v = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(d - dist)), _mm_load_si128((const __m128i*)ax_pat_mask[dist])); P = 16 - 16 % dist; }
    do { _mm_storeu_si128((__m128i*)d, v); d += P; } while (d < e);
#else
    uint32_t P = dist * ((16 + dist - 1) / dist);          // smallest multiple of dist >= 16
    uint32_t head = P < len ? P : len;
    const uint8_t* s = d - dist;
    for (uint32_t i = 0; i < head; i++) d[i] = s[i];
    if (len > head) ax_wild_copy(d + head, d + head - P, len - head);
#endif
}

// Three zones per block. Fast: while the block and the literal slice both have room for the longest literal
// run (128) plus 16 bytes of slack, literal runs are copied with 16-byte steps without any size check and matches
// check only their own length. Checked: the wild copies where the slack allows, exact copies otherwise. The checks
// and their order are those of the checked zone, so a corrupt block stops at the same token with the same bytes.
// out0 > 0 (AX_REFSEG prototype only): dst[0, out0) already holds the block's reference prefix, the block is written
// after it and its matches may reach into it; the bounds checks stay (dist <= out, out + l <= dst_size).
// Returns true only when the block decoded to exactly dst_size bytes (SEC-DEC-2, 27.11: a bad token or a command
// stream that ran out used to end the block silently - its tail was left unwritten and the call reported success, so the
// output carried the old bytes of the caller's buffer or, through region / ranges, uninitialized heap; the C99 decoder
// and the GPU match kernel already refused such a block). Every caller turns false into an error.
#ifdef AX_SHORT_BLOCK_NO_CHECK   /* negative control of verify/repro/short_block only: a short block reported as whole */
#define AX_BLOCK_DONE(ok) return true
#else
#define AX_BLOCK_DONE(ok) return (ok)
#endif
static bool decompress_streams(
    uint8_t* dst, size_t dst_size,
    const uint8_t* lit, size_t lit_sz,
    const uint8_t* off, size_t off_sz,
    const uint8_t* len, size_t len_sz,
    const uint8_t* cmd, size_t cmd_sz, size_t out0 = 0)
{
    size_t lp=0, op=0, np=0, cp=0, out=out0;
    uint32_t rep[4]={1,2,4,8};
    const size_t SL = 32;                                    // slack for wild copies
    const size_t FZ = 128 + SL;                              // fast zone: room for any literal run + slack
    while (cp<cmd_sz && out+FZ<=dst_size && lp+FZ<=lit_sz) {
        uint8_t c=cmd[cp++];
        if (c<0x80) {
            uint32_t l=c+1;
            ax_wild_copy32(dst+out,lit+lp,l);
            out+=l; lp+=l;
            continue;
        }
        if (c==0xFF) { rep[0]=1;rep[1]=2;rep[2]=4;rep[3]=8; continue; }
        uint32_t l, dist;
        if ((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3, lv=c&0x0F;
            if (lv==0x0F) lv+=read_varint(len,np,len_sz);
            l=lv+6; dist=rep[ri];
            if (ri>0) { for(int i=ri;i>0;i--) rep[i]=rep[i-1]; rep[0]=dist; }
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np,len_sz):(uint32_t)(c&0x3F);
            l=lv+6; dist=read_varint(off,op,off_sz);
            rep[3]=rep[2];rep[2]=rep[1];rep[1]=rep[0];rep[0]=dist;
        }
        if (!dist||dist>out||out+l>dst_size) AX_BLOCK_DONE(false);
        if (out+l+SL<=dst_size) ax_match_fast(dst+out,dist,l); else copy_match(dst,out,dist,l);
        out+=l;
    }
    while (out<dst_size && cp<cmd_sz) {
        uint8_t c=cmd[cp++];
        if (c==0xFF) { rep[0]=1;rep[1]=2;rep[2]=4;rep[3]=8; continue; }
        if (c<0x80) {
            uint32_t l=c+1;
            if (lp+l>lit_sz||out+l>dst_size) break;
            if (out+l+SL<=dst_size && lp+l+SL<=lit_sz) ax_wild_copy(dst+out,lit+lp,l);
            else memcpy(dst+out,lit+lp,l);
            out+=l; lp+=l;
        } else if ((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3, lv=c&0x0F;
            if (lv==0x0F) lv+=read_varint(len,np,len_sz);
            uint32_t l=lv+6, dist=rep[ri];
            if (ri>0) { for(int i=ri;i>0;i--) rep[i]=rep[i-1]; rep[0]=dist; }
            // dist>out would read before the start of the block buffer.
            // A corrupted offset made this read arbitrary memory -> SIGSEGV.
            if (!dist||dist>out||out+l>dst_size) break;
            if (out+l+SL<=dst_size) ax_match_fast(dst+out,dist,l); else copy_match(dst,out,dist,l);
            out+=l;
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np,len_sz):(uint32_t)(c&0x3F);
            uint32_t l=lv+6, dist=read_varint(off,op,off_sz);
            rep[3]=rep[2];rep[2]=rep[1];rep[1]=rep[0];rep[0]=dist;
            // Same guard: a corrupted offset varint yields a huge dist, and
            // copy_match would then read from dst+out-dist, far before the buffer.
            if (!dist||dist>out||out+l>dst_size) break;
            if (out+l+SL<=dst_size) ax_match_fast(dst+out,dist,l); else copy_match(dst,out,dist,l);
            out+=l;
        }
    }
    AX_BLOCK_DONE(out==dst_size);
}
 

// ULTRA: Adaptive parallel decoder
// Checks true source-readiness (not just self-overlap)
static void decompress_adaptive(
    uint8_t* dst, size_t dst_size,
    const uint8_t* lit, size_t lit_sz,
    const uint8_t* off, size_t off_sz,
    const uint8_t* len, size_t len_sz,
    const uint8_t* cmd, size_t cmd_sz)
{
    // Pass 1: decode all literals first into dst
    // This makes all literal bytes "source-ready"
    size_t lp=0, op=0, np=0, cp=0, out=0;
    uint32_t rep[4]={1,2,4,8};
    
    // First pass: literals only
    size_t cp1=0, lp1=0, out1=0;
    uint32_t rep1[4]={1,2,4,8};
    size_t np1=0, op1=0;
    while (out1<dst_size && cp1<cmd_sz) {
        uint8_t c=cmd[cp1++];
        if (c==0xFF){rep1[0]=1;rep1[1]=2;rep1[2]=4;rep1[3]=8;continue;}
        if (c<0x80) {
            uint32_t l=c+1;
            if (lp1+l>lit_sz||out1+l>dst_size) break;
            memcpy(dst+out1, lit+lp1, l);
            out1+=l; lp1+=l;
        } else if ((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3,lv=c&0x0F;
            if(lv==0x0F) lv+=read_varint(len,np1,len_sz);
            uint32_t l=lv+6,dist=rep1[ri];
            if(ri>0){for(int i=ri;i>0;i--)rep1[i]=rep1[i-1];rep1[0]=dist;}
            out1+=l; // skip match for now
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np1,len_sz):(uint32_t)(c&0x3F);
            uint32_t l=lv+6; read_varint(off,op1,off_sz);
            rep1[3]=rep1[2];rep1[2]=rep1[1];rep1[1]=rep1[0];
            out1+=l; // skip match for now
        }
    }
    size_t lit_ready_end = out1; // all literal positions are ready

    // Second pass: matches only, using lit_ready_end as source-readiness threshold
    size_t cp2=0, lp2=0, out2=0, op2=0, np2=0;
    uint32_t rep2[4]={1,2,4,8};
    while (out2<dst_size && cp2<cmd_sz) {
        uint8_t c=cmd[cp2++];
        if (c==0xFF){rep2[0]=1;rep2[1]=2;rep2[2]=4;rep2[3]=8;continue;}
        if (c<0x80) {
            uint32_t l=c+1; out2+=l; lp2+=l; // already done
        } else if ((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3,lv=c&0x0F;
            if(lv==0x0F) lv+=read_varint(len,np2,len_sz);
            uint32_t l=lv+6,dist=rep2[ri];
            if(ri>0){for(int i=ri;i>0;i--)rep2[i]=rep2[i-1];rep2[0]=dist;}
            if(!dist||out2+l>dst_size) break;
            // Source-ready check: src fully before lit_ready_end
            if (out2-dist+l <= lit_ready_end) {
                memcpy(dst+out2, dst+out2-dist, l); // safe parallel copy
            } else {
                copy_match(dst,out2,dist,l); // fallback
            }
            out2+=l;
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np2,len_sz):(uint32_t)(c&0x3F);
            uint32_t l=lv+6,dist=read_varint(off,op2,off_sz);
            rep2[3]=rep2[2];rep2[2]=rep2[1];rep2[1]=rep2[0];rep2[0]=dist;
            if(!dist||out2+l>dst_size) break;
            if (out2-dist+l <= lit_ready_end) {
                memcpy(dst+out2, dst+out2-dist, l);
            } else {
                copy_match(dst,out2,dist,l);
            }
            out2+=l;
        }
    }
}


struct DecOp {
    uint32_t src_off;
    uint32_t dst_off;
    uint32_t len;
    uint8_t  is_lit;
};

// ULTRA: True parallel decoder using Bernstein conditions
// Step 1: Sequential literals (creates ready zone)
// Step 2: Parallel matches where src is in ready zone
static void decompress_parallel(
    uint8_t* dst, size_t dst_size,
    const uint8_t* lit, size_t lit_sz,
    const uint8_t* off, size_t off_sz,
    const uint8_t* len, size_t len_sz,
    const uint8_t* cmd, size_t cmd_sz)
{
    // Build ops list first
    static thread_local std::unique_ptr<DecOp[]> ops_p; if (!ops_p) ops_p.reset(new DecOp[131072]); DecOp* const ops_buf = ops_p.get();   // heap, not TLS (see origin)
    size_t ops_cnt = 0;
    size_t lp=0, op=0, np=0, cp=0, out=0;
    uint32_t rep[4]={1,2,4,8};
    while (out<dst_size && cp<cmd_sz) {
        uint8_t c=cmd[cp++];
        if (c==0xFF){rep[0]=1;rep[1]=2;rep[2]=4;rep[3]=8;continue;}
        if (c<0x80) {
            uint32_t l=c+1;
            if (lp+l>lit_sz||out+l>dst_size) break;
            ops_buf[ops_cnt++]={(uint32_t)lp,(uint32_t)out,l,1};
            out+=l; lp+=l;
        } else if ((c&0xC0)==0x80) {
            uint32_t ri=(c>>4)&3,lv=c&0x0F;
            if(lv==0x0F) lv+=read_varint(len,np,len_sz);
            uint32_t l=lv+6,dist=rep[ri];
            if(ri>0){for(int i=ri;i>0;i--)rep[i]=rep[i-1];rep[0]=dist;}
            if(!dist||out+l>dst_size) break;
            ops_buf[ops_cnt++]={(uint32_t)(out-dist),(uint32_t)out,l,0};
            out+=l;
        } else {
            uint32_t lv=(c==0xFE)?read_varint(len,np,len_sz):(uint32_t)(c&0x3F);
            uint32_t l=lv+6,dist=read_varint(off,op,off_sz);
            rep[3]=rep[2];rep[2]=rep[1];rep[1]=rep[0];rep[0]=dist;
            if(!dist||out+l>dst_size) break;
            ops_buf[ops_cnt++]={(uint32_t)(out-dist),(uint32_t)out,l,0};
            out+=l;
        }
    }

    // Step 1: Sequential literals — creates ready zone
    size_t ready_end = 0;
    for (size_t i = 0; i < ops_cnt; i++) {
        if (ops_buf[i].is_lit) {
            memcpy(dst+ops_buf[i].dst_off, lit+ops_buf[i].src_off, ops_buf[i].len);
            size_t end = ops_buf[i].dst_off + ops_buf[i].len;
            if (end > ready_end) ready_end = end;
        }
    }

    // Step 2: Parallel matches where src+len <= ready_end (Bernstein safe)
    // Split into parallel and sequential
    static thread_local std::unique_ptr<size_t[]> par_p, seq_p; if (!par_p) { par_p.reset(new size_t[131072]); seq_p.reset(new size_t[131072]); }
    size_t* const par_idx = par_p.get(); size_t* const seq_idx = seq_p.get();
    size_t par_cnt=0, seq_cnt=0;
    for (size_t i = 0; i < ops_cnt; i++) {
        if (!ops_buf[i].is_lit) {
            const DecOp& o = ops_buf[i];
            if (o.src_off + o.len <= ready_end && o.len <= (o.dst_off - o.src_off)) {
                par_idx[par_cnt++] = i;
            } else {
                seq_idx[seq_cnt++] = i;
            }
        }
    }

    // Parallel copies — Bernstein conditions verified
    #pragma omp parallel for schedule(static) num_threads(2)
    for (size_t i = 0; i < par_cnt; i++) {
        const DecOp& o = ops_buf[par_idx[i]];
        memcpy(dst+o.dst_off, dst+o.src_off, o.len);
    }

    // Sequential fallback for dependent copies
    for (size_t i = 0; i < seq_cnt; i++) {
        const DecOp& o = ops_buf[seq_idx[i]];
        copy_match(dst, o.dst_off, o.dst_off-o.src_off, o.len);
    }
}

static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};
 
static void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                   0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto ror=[](uint32_t x,int n){ return (x>>n)|(x<<(32-n)); };
    size_t total=(len+9+63)&~63ULL;
    uint8_t* buf=(uint8_t*)calloc(total,1);
    if(!buf) return;
    memcpy(buf,data,len); buf[len]=0x80;
    uint64_t bits=(uint64_t)len*8;
    for(int i=0;i<8;i++) buf[total-1-i]=(uint8_t)(bits>>(i*8));
    for(size_t off=0;off<total;off+=64) {
        uint32_t w[64];
        for(int i=0;i<16;i++)
            w[i]=((uint32_t)buf[off+i*4]<<24)|((uint32_t)buf[off+i*4+1]<<16)|
                 ((uint32_t)buf[off+i*4+2]<<8)|(uint32_t)buf[off+i*4+3];
        for(int i=16;i<64;i++) {
            uint32_t s0=ror(w[i-15],7)^ror(w[i-15],18)^(w[i-15]>>3);
            uint32_t s1=ror(w[i-2],17)^ror(w[i-2],19)^(w[i-2]>>10);
            w[i]=w[i-16]+s0+w[i-7]+s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
        for(int i=0;i<64;i++) {
            uint32_t S1=ror(e,6)^ror(e,11)^ror(e,25);
            uint32_t ch=(e&f)^(~e&g);
            uint32_t t1=hh+S1+ch+K256[i]+w[i];
            uint32_t S0=ror(a,2)^ror(a,13)^ror(a,22);
            uint32_t maj=(a&b)^(a&c)^(b&c);
            uint32_t t2=S0+maj;
            hh=g;g=f;f=e;e=d+t1;d=c;c=b;b=a;a=t1+t2;
        }
        h[0]+=a;h[1]+=b;h[2]+=c;h[3]+=d;h[4]+=e;h[5]+=f;h[6]+=g;h[7]+=hh;
    }
    free(buf);
    for(int i=0;i<8;i++) {
        out[i*4+0]=(uint8_t)(h[i]>>24); out[i*4+1]=(uint8_t)(h[i]>>16);
        out[i*4+2]=(uint8_t)(h[i]>>8);  out[i*4+3]=(uint8_t)(h[i]);
    }
}
 
static void sha256_hex(const uint8_t* data, size_t len, char out[65]) {
    uint8_t d[32]; sha256(data,len,d);
    for(int i=0;i<32;i++) sprintf(out+i*2,"%02x",d[i]); out[64]=0;
}
 
static uint8_t* zstd_comp(const uint8_t* src, size_t sz, size_t& out_sz, int lv) {
    size_t b=ZSTD_compressBound(sz); uint8_t* buf=(uint8_t*)malloc(b);
    if(!buf){out_sz=0;return nullptr;}
    out_sz=ZSTD_compress(buf,b,src,sz,lv);
    if (ZSTD_isError(out_sz)) { free(buf); out_sz=0; return nullptr; }
    return buf;
}
 
#pragma pack(push,1)
struct AetHeader {
    char     magic[8];
    uint32_t version;
    uint64_t orig_size;
    uint32_t block_size;
    uint32_t num_blocks;
    uint8_t  xxhash[8];  // XXH3_64bits
    uint64_t zlit_sz, zoff_sz, zlen_sz, zcmd_sz;
};

// ---- Shared archive validation. Called from BOTH decode paths (CLI do_decompress
// and the aceapex_decompress API), so they cannot drift apart again.
// A single corrupted byte in the header or the BlockOffsets table used to send stream
// pointers into arbitrary memory (SIGSEGV). Absolute offsets make this cheap: every
// bound is a constant known before decoding starts, so all of this runs once per
// archive and costs nothing in the hot loop.
// Empty archive (28.09): an empty input is a valid archive of exactly one header,
// num_blocks == 0, orig_size == 0, all four stream sizes 0, block_size nonzero
// (encoders write 65536). Before this the API returned 0 bytes for an empty input,
// which is "no archive" - a caller could not round-trip it (lzbench CI, tiny inputs).
static inline void ax_empty_header(AetHeader& h) {
    // little-endian fields: the empty archive (written for an empty input at every level, fast ones included) is the
    // same bytes on every host (2.6.1); its zero fields read the same either way
    memset(&h, 0, sizeof(h)); memcpy(h.magic, "ACEPX2\0\0", 8); h.version = axf_le32(2); h.block_size = axf_le32(65536);
    uint64_t hv = axf_le64(OUR_CHECKSUM(nullptr, 0)); memcpy(h.xxhash, &hv, 8);
}
// Largest block_size a version-2 archive may declare (bytes; 0 = no limit). Encoders write at most 64 MiB (the release
// encoders at most 1 MiB) and a decoder may refuse larger blocks (FORMAT_ACEPX2.md): a block is decoded whole, so a
// region read of a crafted archive with one huge block would need that much memory. 2.6.4, as the C99 decoder; raise it
// by building with -DACEAPEX_MAX_BLOCK=<bytes> (an API parameter: MEM).
#ifndef ACEAPEX_MAX_BLOCK
#define ACEAPEX_MAX_BLOCK ((uint64_t)64 << 20)
#endif
static inline bool ax_block_size_ok(uint64_t bs) { return bs != 0 && (!ACEAPEX_MAX_BLOCK || bs <= (uint64_t)ACEAPEX_MAX_BLOCK); }
// The one header check of a version-2 archive of src_size bytes (2.6.4: every decode path; until 2.6.3 region, ranges
// and the CLI summed the four u64 stream sizes, which a crafted archive made wrap): the blocks cover orig_size exactly
// (the last one not empty), block_size within the bound, header + table + each stream size against the bytes left.
// Header version (2.6.6, J3 of the 2.6.6 gates): this path reads version 2 only - the fast profile (version 3) is taken
// before it, and a version the library does not know is refused, as the CLI and the C99 decoder do (until 2.6.5 the C++
// library read any version other than 3 as version 2). AX_HDR_VERSION_NO_CHECK: negative control of verify/repro/hdr_version.
static inline bool ax_version_ok(uint32_t v_le) {
#ifdef AX_HDR_VERSION_NO_CHECK
    (void)v_le; return true;
#else
    return axf_le32(v_le) == 2;
#endif
}
// Empty archive (definition above ax_empty_header). SPEC-VAL-1 (2.6.7, D1, D2): it is a version-2 header too, and its
// block_size has the bound of every other: until 2.6.6 the in-memory paths returned 0 for an empty archive of any version
// (ax_header_ok was not reached) and with any block_size (the C99 decoder refused both). AX_EMPTY_HDR_NO_CHECK: negative
// control of verify/repro/empty_hdr only.
static inline bool ax_is_empty_archive(const AetHeader& h) {
    return h.num_blocks == 0 && h.orig_size == 0 && h.block_size != 0 &&
#ifndef AX_EMPTY_HDR_NO_CHECK
           ax_version_ok(h.version) && ax_block_size_ok(h.block_size) &&
#endif
           h.zlit_sz == 0 && h.zoff_sz == 0 && h.zlen_sz == 0 && h.zcmd_sz == 0;
}
static bool ax_header_ok(const AetHeader& h, uint64_t src_size) {
    if (src_size < sizeof(AetHeader)) return false;
    if (!ax_version_ok(h.version)) return false;
    if (h.num_blocks == 0) return ax_is_empty_archive(h);
    if (!ax_block_size_ok(h.block_size)) return false;
    if ((uint64_t)h.num_blocks * h.block_size < h.orig_size || (uint64_t)(h.num_blocks - 1) * h.block_size >= h.orig_size) return false;
    uint64_t need = (uint64_t)sizeof(AetHeader) + (uint64_t)h.num_blocks * sizeof(BlockOffsets);
    if (need > src_size) return false;
    for (uint64_t z : {h.zlit_sz, h.zoff_sz, h.zlen_sz, h.zcmd_sz}) { if (z > src_size - need) return false; need += z; }
    return true;
}

// Token stream bounds (2.6.4, FORMAT_ACEPX2.md): a decoder may refuse a token chunk above 16 MiB (no encoder writes one:
// the release encoders write 512 KiB and never above 16 MiB) and a block's slice of a token stream above
// 4 x block_size + 4 KiB (a block's offsets, lengths and commands are about 1.25 x the block at most). The streaming
// decoder's memory then follows block_size, not the stream sizes an archive declares (a 33.5 KB archive took 2.1 GB).
#define AX_TOK_CHUNK_MAX ((size_t)16 << 20)
static inline bool ax_tok_slice_ok(uint64_t sz, uint64_t bs) { return sz <= 4 * bs + 4096; }
// 2.6.6 (J3-K of the 2.6.6 gates): block b's slices start where block b-1's end, block 0's at 0 - every encoder writes
// the running sums (encode_file). Until 2.6.5 a damaged offset (one entry zeroed) made a block decode another block's
// slices: success with wrong bytes on decompress / mt / stream / CLI --out -. AX_BOFFS_CONTIG_NO_CHECK: negative control
// of verify/repro/boffs_contig only. Region and ranges check the span and its two neighbours (ax_span_ok).
static inline bool ax_bo_next(const BlockOffsets& o, uint64_t ex[4]) {
#ifndef AX_BOFFS_CONTIG_NO_CHECK
    if (o.lit_off != ex[0] || o.off_off != ex[1] || o.len_off != ex[2] || o.cmd_off != ex[3]) return false;
#endif
    ex[0] = o.lit_off + o.lit_sz; ex[1] = o.off_off + o.off_sz; ex[2] = o.len_off + o.len_sz; ex[3] = o.cmd_off + o.cmd_sz;
    return true;
}
static bool ax_boffs_ok(const BlockOffsets* b, uint64_t nb,
                        uint64_t ls, uint64_t os, uint64_t ns, uint64_t cs, uint64_t bs) {
    uint64_t ex[4] = {0, 0, 0, 0};
    for (uint64_t i = 0; i < nb; i++) {
        const BlockOffsets& o = b[i];
        if (!ax_tok_slice_ok(o.off_sz, bs) || !ax_tok_slice_ok(o.len_sz, bs) || !ax_tok_slice_ok(o.cmd_sz, bs)) return false;
        if (o.lit_off > ls || o.lit_sz > ls - o.lit_off) return false;
        if (o.off_off > os || o.off_sz > os - o.off_off) return false;
        if (o.len_off > ns || o.len_sz > ns - o.len_off) return false;
        if (o.cmd_off > cs || o.cmd_sz > cs - o.cmd_off) return false;
        if (!ax_bo_next(o, ex)) return false;   // after the bounds: the sums cannot wrap
    }
    return true;
}
#pragma pack(pop)
 
static double now_sec() {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec + t.tv_nsec*1e-9;
}
 
struct DecArgs {
    const uint8_t* lit; const uint8_t* off;
    const uint8_t* len; const uint8_t* cmd;
    const BlockOffsets* boffs;
    uint8_t* dst; size_t dst_size;
    size_t bid_start; size_t bid_end;
    size_t block_size;
    bool nt;                                     // AX_NT for this decode
};
 
// Physical cores (Linux: distinct core_cpus_list in sysfs; elsewhere the hardware threads), read once.
static int ax_phys_cores() {
    static const int n = [] {
        int hw = (int)std::thread::hardware_concurrency(); if (hw < 1) hw = 8;
#ifdef __linux__
        std::vector<std::string> seen;
        for (int c = 0; c < 4096; c++) {
            char p[96]; snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/topology/core_cpus_list", c);
            FILE* f = fopen(p, "r"); if (!f) { if (c >= hw) break; continue; }
            char b[64] = {0}; if (fgets(b, sizeof b, f)) { std::string s(b); if (std::find(seen.begin(), seen.end(), s) == seen.end()) seen.push_back(s); }
            fclose(f);
        }
        if (!seen.empty() && (int)seen.size() <= hw) return (int)seen.size();
#endif
        return hw; }();
    return n;
}
// Default decode budget (threads <= 0): the physical cores; outputs of 1 GiB and more on every hardware thread.
// ace-core (8 cores / 16 threads): chr1 8 vs 16 threads 0.028 vs 0.034 s, silesia 0.038 vs 0.042, T2T 0.238 vs 0.209.
static int ax_decode_budget(int threads, uint64_t out_bytes) {
    if (threads > 0) return threads;
    if (out_bytes >= ((uint64_t)1 << 30)) { const int hw = (int)std::thread::hardware_concurrency(); return hw > 0 ? hw : 8; }
    return ax_phys_cores();
}

// AX_NT (non-temporal output, default 1): a block is decoded into a per-thread buffer that stays in L1/L2 (its matches
// read it there) and then streamed to the output with non-temporal stores: no read-for-ownership of the output lines and
// no eviction of the literal tiles. Applied to blocks whose literal share is >= AX_NT_LIT (default 0.9), outputs of at
// least AX_NT_MIN bytes (default 64 MiB) and budgets of at least AX_NT_THREADS (default 4). sfence once a thread is
// done, before its blocks are published (thread join). Measured on ace-core (8 threads, with AX_LIT_TILE): T2T open
// 0.241 -> 0.228 s, chr1 -2 %, silesia.open -1.5 %; on 1 thread it cost up to 2.5 % (a core not bound by memory).
struct AxNt { bool on; double lit; size_t min; int threads; };
static const AxNt& ax_nt() {
    static const AxNt v = [] { AxNt r; const char* e = ax_getenv("AX_NT"); r.on = e ? atoi(e) != 0 : true;
        e = ax_getenv("AX_NT_LIT"); r.lit = e ? atof(e) : 0.9; e = ax_getenv("AX_NT_MIN"); r.min = e ? strtoull(e, 0, 10) : ((size_t)64 << 20);
        e = ax_getenv("AX_NT_THREADS"); r.threads = e ? atoi(e) : 4; return r; }();
    return v;
}
static inline void ax_nt_copy(uint8_t* d, const uint8_t* s, size_t n) {
#if defined(__SSE2__)
    size_t h = (16 - ((uintptr_t)d & 15)) & 15; if (h > n) h = n;
    memcpy(d, s, h); d += h; s += h; n -= h;
    for (; n >= 64; n -= 64, d += 64, s += 64) {
        const __m128i a = _mm_loadu_si128((const __m128i*)s), b = _mm_loadu_si128((const __m128i*)(s + 16)),
                      c = _mm_loadu_si128((const __m128i*)(s + 32)), e = _mm_loadu_si128((const __m128i*)(s + 48));
        _mm_stream_si128((__m128i*)d, a); _mm_stream_si128((__m128i*)(d + 16), b); _mm_stream_si128((__m128i*)(d + 32), c); _mm_stream_si128((__m128i*)(d + 48), e); }
    memcpy(d, s, n);
#else
    memcpy(d, s, n);
#endif
}
static inline void ax_nt_fence() {
#if defined(__SSE2__)
    _mm_sfence();
#endif
}
// whether a decode with this budget and output size streams its literal blocks (AX_NT)
static inline bool ax_nt_for(int budget, size_t dst_size) { const AxNt& nt = ax_nt(); return nt.on && budget >= nt.threads && dst_size >= nt.min; }
// one block into dst (bstart, bsize): directly, or through the thread's buffer with a non-temporal copy (ntok: AX_NT)
#ifdef ACEAPEX_ENV_TUNING
// AX_LINEMODEL (src/ax_linemodel.h, tuning builds): a decoded block goes to this sink instead of dst + bstart (the sink
// puts the line ends back while the block is in cache); null = as always
typedef void (*AxOutSink)(void* ctx, size_t bstart, const uint8_t* p, size_t n);
static AxOutSink g_ax_out_sink = nullptr; static void* g_ax_out_ctx = nullptr;
#endif
static inline void ax_block_out(uint8_t* dst, size_t bstart, size_t bsize, const BlockOffsets& bo, const uint8_t* lit,
                                const uint8_t* off, const uint8_t* len, const uint8_t* cmd, std::vector<uint8_t>& nbuf, bool ntok) {
#ifdef ACEAPEX_ENV_TUNING
    if (g_ax_out_sink) { if (nbuf.size() < bsize + 64) nbuf.resize(bsize + 64);
        if (!decompress_streams(nbuf.data(), bsize, lit, bo.lit_sz, off + bo.off_off, bo.off_sz, len + bo.len_off, bo.len_sz, cmd + bo.cmd_off, bo.cmd_sz)) g_dec_err = 1;
        g_ax_out_sink(g_ax_out_ctx, bstart, nbuf.data(), bsize); return; }
#endif
    if (ntok && (double)bo.lit_sz >= ax_nt().lit * (double)bsize) {
        if (nbuf.size() < bsize + 64) nbuf.resize(bsize + 64);
        if (!decompress_streams(nbuf.data(), bsize, lit, bo.lit_sz, off + bo.off_off, bo.off_sz, len + bo.len_off, bo.len_sz, cmd + bo.cmd_off, bo.cmd_sz)) g_dec_err = 1;
        ax_nt_copy(dst + bstart, nbuf.data(), bsize);
    } else if (!decompress_streams(dst + bstart, bsize, lit, bo.lit_sz, off + bo.off_off, bo.off_sz, len + bo.len_off, bo.len_sz, cmd + bo.cmd_off, bo.cmd_sz))
        g_dec_err = 1;
}

static void* dec_worker(void* arg) {
    DecArgs* a = (DecArgs*)arg;
    std::vector<uint8_t> nbuf;
#ifdef ACEAPEX_ENV_TUNING
    // AX_LINEMODEL's sink takes every block: chunked literals above the tile limit (W5's 1 MiB chunks, or LIT_CHUNK
    // >= 512 KiB) decode here, not on the tile path, and the direct loop below wrote them to dst + bstart
    if (a->nt || g_ax_out_sink) {
#else
    if (a->nt) {
#endif
        for (size_t b = a->bid_start; b < a->bid_end; b++) {
            const BlockOffsets& bo = a->boffs[b]; const size_t bstart = b * a->block_size;
            const size_t bsize = a->dst_size > bstart ? std::min<size_t>((size_t)a->block_size, a->dst_size - bstart) : 0;
            if (bsize) ax_block_out(a->dst, bstart, bsize, bo, a->lit + bo.lit_off, a->off, a->len, a->cmd, nbuf, true);
        }
        ax_nt_fence(); return nullptr;
    }
    for (size_t b = a->bid_start; b < a->bid_end; b++) {
        const BlockOffsets& bo = a->boffs[b];
        size_t bstart = b * a->block_size;
        size_t bsize  = a->dst_size > bstart ?
                        std::min<size_t>((size_t)a->block_size, a->dst_size - bstart) : 0;
        if (bsize > 0) {
#ifdef ANALYZE_DEPS
            analyze_depth(bsize,
                a->off + bo.off_off, bo.off_sz,
                a->len + bo.len_off, bo.len_sz,
                a->cmd + bo.cmd_off, bo.cmd_sz, b);
#endif
            if (!decompress_streams(
                a->dst + bstart, bsize,
                a->lit + bo.lit_off, bo.lit_sz,
                a->off + bo.off_off, bo.off_sz,
                a->len + bo.len_off, bo.len_sz,
                a->cmd + bo.cmd_off, bo.cmd_sz)) g_dec_err = 1;
        }
    }
    return nullptr;
}
 
static size_t compute_block_size(size_t src_size, int threads) {
    { const char* _e=ax_cfg("ACEAPEX_BS"); if(_e){ size_t _v=strtoull(_e,0,10); if(_v>=4096 && _v<=(size_t)ACEAPEX_MAX_BLOCK) return _v; } }   // never above the decoders' bound (2.6.4)
    const size_t MIN_BS = 256*1024, MAX_BS = 1*1024*1024;
    if (threads < 1) threads = 1;
    size_t want_blocks = (size_t)threads * 4;
    size_t blocks_at_max = (src_size + MAX_BS - 1) / MAX_BS;
    if (blocks_at_max >= want_blocks) return MAX_BS; // 1MB enough -> best ratio, exact baseline
    size_t bs = (src_size + want_blocks - 1) / want_blocks;
    if (bs > MAX_BS) bs = MAX_BS;
    bs &= ~((size_t)65536 - 1); // round to 64KB
    if (bs < MIN_BS) bs = MIN_BS;
    return bs;
}

// Объявлены до encode_file: определения ниже (dna_worth ~910, флаг ~1040).
static bool dna_worth(const uint8_t* s, size_t n);

static bool encode_file(const uint8_t* src, size_t src_size, int threads, int level,
    std::vector<BlockOffsets>& boffs,
    uint8_t*& raw_lit, size_t& total_lit,
    uint8_t*& raw_off, size_t& total_off,
    uint8_t*& raw_len, size_t& total_len,
    uint8_t*& raw_cmd, size_t& total_cmd,
    size_t& num_blocks)
{
    g_enc_threads = threads > 0 ? threads : 1;              // entropy stage keeps to this (2.2.1)
    g_block_size = compute_block_size(src_size, threads);
    g_enc_level = level;                                    // lit_chunk_size(): W5 only for levels 1-2 (2.6.2)
    // Подсказка для lit_chunk_size(): проверяем сам вход, не литералы.
    if(!ax_cfg("LIT_CHUNK"))
        g_input_is_dna = dna_worth(src, src_size < (1u<<22) ? src_size : (1u<<22)) ? 1 : -1;
    num_blocks = (src_size + g_block_size - 1) / g_block_size;
    boffs.resize(num_blocks);
 
    // Adaptive hash size
    uint32_t hash_log = (src_size < 16*1024*1024) ? 13 :
                        (src_size < 128*1024*1024) ? 15 : 17;
    // Encoder (ADR-020): l1 for DNA by default, the chain matcher for everything else.
    // AX_ENC=l1 / AX_ENC=chain force one; the probe is the same 4 MiB dna_worth sample.
    const char* ax_enc=ax_getenv("AX_ENC");
    // level 3 asks for l1 on any input (the lzbench level of the l1 encoder).
    int l1 = ax_enc ? !strcmp(ax_enc,"l1")
                    : level == 3 || dna_worth(src, src_size < (1u<<22) ? src_size : (1u<<22));
    if (l1) hash_log = 13;
    { const char* e=ax_getenv("AX_HLOG"); if(e&&atoi(e)>=8&&atoi(e)<=24) hash_log=(uint32_t)atoi(e); }
    uint32_t hash_mask = (1u << hash_log) - 1;
    size_t ht_sz = (hash_mask+1);
    uint32_t chain_mask = 1; while ((size_t)chain_mask + 1 < g_block_size) chain_mask = chain_mask * 2 + 1;   // one link per block position
    // 2.6.3: every failure goes through fail(), which frees what was allocated (until 2.6.2 the hash tables, the block
    // buffers - about the whole input - and the worker arrays stayed allocated: on 32-bit the next call ran out of memory)
    ThreadHashTable** htabs=nullptr; BlockResult* results=nullptr; WorkerArgs* wargs=nullptr;
    raw_lit=raw_off=raw_len=raw_cmd=nullptr;
    auto release=[&](){
        if(results) for(size_t b=0;b<num_blocks;b++) {
            free(results[b].lit_buf); free(results[b].off_buf); free(results[b].len_buf); free(results[b].cmd_buf); }
        if(htabs) for(int i=0;i<threads;i++) if(htabs[i]) {
            free(htabs[i]->pos); free(htabs[i]->epoch); free(htabs[i]->chain); free(htabs[i]); }
        if(wargs) for(int i=0;i<threads;i++) ax_scratch_free(wargs[i].scratch);
        free(htabs); free(results); free(wargs); };
    auto fail=[&](){ release(); free(raw_lit); free(raw_off); free(raw_len); free(raw_cmd);
        raw_lit=raw_off=raw_len=raw_cmd=nullptr; return false; };
    htabs=(ThreadHashTable**)calloc(threads,sizeof(ThreadHashTable*));
    if(!htabs) return fail();
    for(int i=0;i<threads;i++) {
        htabs[i]=(ThreadHashTable*)calloc(1,sizeof(ThreadHashTable));
        if(!htabs[i]) return fail();
        htabs[i]->pos  =(uint32_t*)calloc(ht_sz,sizeof(uint32_t));
        htabs[i]->epoch=(uint32_t*)calloc(ht_sz,sizeof(uint32_t));
        htabs[i]->chain=(uint32_t*)malloc(((size_t)chain_mask+1)*sizeof(uint32_t));
        if(!htabs[i]->pos||!htabs[i]->epoch||!htabs[i]->chain) return fail();
        memset(htabs[i]->chain,0xFF,((size_t)chain_mask+1)*sizeof(uint32_t));
        htabs[i]->cur_epoch=0;
        htabs[i]->hash_mask=hash_mask;
        htabs[i]->chain_mask=chain_mask;
        htabs[i]->max_attempts=(level>=2)?32:4;
        htabs[i]->l1=l1; if (l1) htabs[i]->max_attempts=1;
        // l1 knobs; AX_NOFLAT / AX_MINL / AX_SKIP override (measurement only)
        { const char* e=ax_getenv("AX_NOFLAT"); htabs[i]->noflat = e ? atoi(e) : l1; }
        { const char* e=ax_getenv("AX_MINL"); htabs[i]->minl = !l1 ? 0 : e ? (uint32_t)atoi(e) : 32; }
        { const char* e=ax_getenv("AX_SKIP"); htabs[i]->skip = !l1 ? 0 : e ? (uint32_t)atoi(e) : 4; }
        { const char* e=ax_getenv("AX_ATT"); if(e) htabs[i]->max_attempts=atoi(e); }
        { const char* e=ax_getenv("AX_HASH12"); htabs[i]->h16 = e ? atoi(e) : 0; }
    }
    results=(BlockResult*)calloc(num_blocks,sizeof(BlockResult));
    if(!results) return fail();
    PoolState pool;
    pool.src=src; pool.src_size=src_size;
    pool.num_blocks=num_blocks; pool.results=results;
    pool.next_block.store(0);
    wargs=(WorkerArgs*)calloc(threads,sizeof(WorkerArgs));
    if(!wargs) return fail();
    for(int i=0;i<threads;i++) { wargs[i].thread_id=i; wargs[i].htab=htabs[i]; wargs[i].pool=&pool;
        if(!ax_scratch_init(wargs[i].scratch, g_block_size)) return fail(); }
    { AxThreads pts(threads>1 ? (size_t)threads-1 : 0);
      for(int i=1;i<threads;i++) pts.spawn((size_t)i-1,worker_func,&wargs[i]);   // worker 0 is the caller
      ax_guard(worker_func,&wargs[0]); }
    if(ax_oom()) return fail();

    total_lit=0; total_off=0; total_len=0; total_cmd=0;
    for(size_t b=0;b<num_blocks;b++) {
        if(results[b].overflow==99) return fail();
        boffs[b].lit_off=total_lit; boffs[b].lit_sz=results[b].lit_size;
        boffs[b].off_off=total_off; boffs[b].off_sz=results[b].off_size;
        boffs[b].len_off=total_len; boffs[b].len_sz=results[b].len_size;
        boffs[b].cmd_off=total_cmd; boffs[b].cmd_sz=results[b].cmd_size;
        total_lit+=results[b].lit_size; total_off+=results[b].off_size;
        total_len+=results[b].len_size; total_cmd+=results[b].cmd_size;
    }

    // at least 1 byte: an empty stream (zeros, tiny input) must not look like a failed malloc(0)
    raw_lit=(uint8_t*)malloc(total_lit?total_lit:1);
    raw_off=(uint8_t*)malloc(total_off?total_off:1);
    raw_len=(uint8_t*)malloc(total_len?total_len:1);
    raw_cmd=(uint8_t*)malloc(total_cmd?total_cmd:1);
    if(!raw_lit||!raw_off||!raw_len||!raw_cmd) return fail();

    size_t li=0,oi=0,ni=0,ci=0;
    for(size_t b=0;b<num_blocks;b++) {
        memcpy(raw_lit+li,results[b].lit_buf,results[b].lit_size); li+=results[b].lit_size;
        memcpy(raw_off+oi,results[b].off_buf,results[b].off_size); oi+=results[b].off_size;
        memcpy(raw_len+ni,results[b].len_buf,results[b].len_size); ni+=results[b].len_size;
        memcpy(raw_cmd+ci,results[b].cmd_buf,results[b].cmd_size); ci+=results[b].cmd_size;
    }
    release();
    return true;
}
 
// Fail-closed decode: every zstd frame must decode without error and to exactly the
// expected size. Parallel paths raise g_dec_err, which entry points reset and check;
// the serial range paths return nullptr. Before this an error left malloc garbage in
// the output and the call reported success (region on a legacy archive, 21.09).
// 2.6.3: ZSTD_decompress allocates its context; out of memory is not a corrupt frame (ax_nomem: ACEAPEX_ERR_MEMORY)
static inline bool zdec_ok(void* dst,size_t raw,const void* src,size_t csz){
    if(!ax_zframes_ok(src,csz)) return false;   // 2.6.5: a legacy or skippable frame is a corrupt archive (ax_zframe.h)
    size_t r=ZSTD_decompress(dst,raw,src,csz);
    if(ZSTD_isError(r)&&ZSTD_getErrorCode(r)==ZSTD_error_memory_allocation) ax_nomem();
    return !ZSTD_isError(r)&&r==raw; }

static void parallel_decode(
    const uint8_t* lit, const uint8_t* off,
    const uint8_t* len, const uint8_t* cmd,
    const BlockOffsets* boffs, size_t num_blocks,
    uint8_t* dst, size_t dst_size, size_t block_size,
    int nthreads = 0)
{
    if (nthreads <= 0) { nthreads = (int)std::thread::hardware_concurrency(); if (nthreads < 1) nthreads = 8; }
    size_t nt = std::min<size_t>((size_t)nthreads, num_blocks);
    std::vector<DecArgs> dargs(nt);
    size_t blocks_per_thread = (num_blocks + nt - 1) / nt;
    for(size_t t=0;t<nt;t++) {
        size_t bstart = t * blocks_per_thread;
        size_t bend   = std::min<size_t>(bstart + blocks_per_thread, num_blocks);
        dargs[t]={lit,off,len,cmd,boffs,dst,dst_size,bstart,bend,block_size,ax_nt_for(nthreads,dst_size)};
    }
    if (nt == 1) { dec_worker(&dargs[0]); return; }   // threads=1: nothing is spawned
    // the caller decodes the last range itself: nt threads in all, not nt spawned + the caller waiting (2.6.1, lzbench #357)
    AxThreads dpts(nt-1);
    for(size_t t=0;t+1<nt;t++) dpts.spawn(t,dec_worker,&dargs[t]);
    ax_guard(dec_worker,&dargs[nt-1]);
    dpts.join();
}
 
// Helper: chunked FSE decompress a stream
// Format: [8:orig_sz][nc*8:csizes][chunks...]
// Chunk entry: bits 0..47 stored size, bit 63 = stored raw, bit 62 = 32-lane rANS chunk
// (ax_rans.h, the zstd-free "rANS token profile", ADR-018). Bits 48..61 are reserved: a
// set bit, or 62 and 63 together, is a corrupt archive.
// Chunk tables live at arbitrary offsets inside the archive: read them byte-wise.
struct AxU64s { const uint8_t* p; uint64_t operator[](size_t i) const { uint64_t v; memcpy(&v, p + 8 * i, 8); return v; } };
static inline size_t ax_ce_size(uint64_t e){ return (size_t)(e & (((uint64_t)1<<48)-1)); }
static inline bool   ax_ce_raw (uint64_t e){ return (e >> 63) != 0; }
static inline bool   ax_ce_rans(uint64_t e){ return ((e >> 62) & 1) != 0; }
static inline bool   ax_ce_bad (uint64_t e){ return ((e >> 48) & 0x3FFF) != 0 || (ax_ce_raw(e) && ax_ce_rans(e)); }
static inline bool   ax_profile_open(){ const char* e=ax_cfg("AX_PROFILE"); return e && !strcmp(e,"open"); }
static inline bool   ax_tok_rans(){ const char* e=ax_getenv("AX_TOK"); return (e && !strcmp(e,"rans")) || ax_profile_open(); }
// zstd-free literal chunks (ax_lit_open.h, ADR-019): mode 2 open DNA pack, mode 3 open plain
static inline bool   ax_lit_open(){ const char* e=ax_getenv("AX_LIT"); return (e && !strcmp(e,"open")) || ax_profile_open(); }
// decode one token chunk of any kind; false on any error
static inline bool ax_tok_chunk(uint64_t e, uint8_t* dst, size_t raw, const uint8_t* p, size_t z){
    if (ax_ce_bad(e)) return false;
    if (ax_ce_raw(e)) { memcpy(dst, p, raw); return true; }
    if (ax_ce_rans(e)) return axr_decode(p, z, dst, raw) == 0;
    return zdec_ok(dst, raw, p, z);
}
static size_t fse_chunk_size(){
    const char* e=ax_cfg("FSE_CHUNK");
    if(e){ size_t v=strtoull(e,0,10); if(v>=4096){ v&=~(size_t)4095; if(v>((size_t)16<<20)) v=(size_t)16<<20; return v; } }
    return 512*1024;
}
// The first word of an FSE stream carries the stream's own size in bits 0..47 and
// the chunk size, as CHUNK/4096, in bits 48..62; bit 63 stays a flag. The chunk
// size therefore travels IN THE ARCHIVE: a reader no longer has to be told it
// through the environment, which is the same rule LIT_CHUNK already follows.
// Zero in the chunk field is an archive written before the field existed, and it
// decodes with the environment value exactly as it did.
// A 48-bit size caps one stream at 256 TB, far above any input the format takes.
static inline size_t fse_stream_size(const uint8_t* src){
    uint64_t h; memcpy(&h,src,8); return (size_t)(h & (((uint64_t)1<<48)-1));
}
static inline size_t fse_stream_chunk(const uint8_t* src){
    uint64_t h; memcpy(&h,src,8);
    size_t c=(size_t)((h>>48) & 0x7FFF);
    return c ? (c<<12) : fse_chunk_size();
}

// Validate a stored token stream against its stored length before anything reads it:
// the chunk table must fit, every entry must be well-formed, and the chunks must end
// inside the stream. A stream shorter than 8 bytes is the empty stream. Without this a
// corrupted (or future-format) chunk size sent the readers past the buffer.
static bool ax_fse_check(const uint8_t* z, size_t zsz, size_t* orig) {
    if (zsz < 8) { *orig = 0; return true; }
    size_t S = fse_stream_size(z), CH = fse_stream_chunk(z);
    uint64_t h; memcpy(&h, z, 8); if (h >> 63) return false;
    if (!CH || CH > AX_TOK_CHUNK_MAX) return false;                 // 2.6.4: token chunks of at most 16 MiB
    size_t nc = (S + CH - 1) / CH;
    if (nc > (zsz - 8) / 8) return false;
    uint64_t sum = 8 + (uint64_t)nc * 8;
    for (size_t i = 0; i < nc; i++) {
        uint64_t e; memcpy(&e, z + 8 + 8 * i, 8);
        if (ax_ce_bad(e)) return false;
        size_t raw = std::min<size_t>(CH, S - i * CH);
        // LZ-TINY-1 (2.7.1): a zstd chunk's output within what its stored bytes can hold (ax_zframe.h), before any buffer
        if (!ax_ce_raw(e) && !ax_ce_rans(e) && raw && raw > ax_zframe_max(ax_ce_size(e))) return false;
        sum += ax_ce_raw(e) ? raw : ax_ce_size(e);
        if (sum > zsz) return false;
    }
    *orig = S; return true;
}

static void fse_chunked_decomp(const uint8_t* src, size_t orig_sz, uint8_t* dst) {
    const size_t CHUNK=fse_stream_chunk(src);
    const AxU64s cs{src + 8};
    size_t nc = (orig_sz + CHUNK - 1) / CHUNK;
    size_t p_off = 8 + nc * 8;
    for (size_t i = 0; i < nc; i++) {
        size_t raw = std::min<size_t>(CHUNK, orig_sz - i * CHUNK);
        const uint8_t* p = src + p_off;
        size_t z = ax_ce_raw(cs[i]) ? raw : ax_ce_size(cs[i]);
        if (!ax_tok_chunk(cs[i], dst + i * CHUNK, raw, p, z)) g_dec_err=1;
        p_off += z;
    }
}

// Several FSE streams through one pool of `threads` workers: every chunk of every
// stream is one job, taken dynamically, so the largest stream no longer sets the
// floor of the entropy phase. `#pragma omp` here was dead code (no -fopenmp) and
// with -fopenmp it oversubscribed the cores (one pool per stream): measured 42 ms
// against 32 ms sequential on 8 threads, silesia. Each job is a whole chunk
// (4 KiB..512 KiB decoded), so the atomic counter costs nothing next to zstd.
struct AxTokJob { const uint8_t* p; uint8_t* d; size_t raw; size_t z; uint64_t e; };
struct FseStream { const uint8_t* s; size_t orig; uint8_t* d; };
static void fse_multi_decomp(const FseStream* st, int n, int threads) {
    std::vector<AxTokJob> jobs;
    for (int k = 0; k < n; k++) {
        if (st[k].orig == 0) continue;
        const size_t CHUNK=fse_stream_chunk(st[k].s);
        const AxU64s cs{st[k].s + 8};
        size_t nc = (st[k].orig + CHUNK - 1) / CHUNK, p_off = 8 + nc * 8;
        for (size_t i = 0; i < nc; i++) {
            AxTokJob j; j.raw = std::min<size_t>(CHUNK, st[k].orig - i * CHUNK);
            j.p = st[k].s + p_off; j.d = st[k].d + i * CHUNK; j.e = cs[i];
            j.z = ax_ce_raw(cs[i]) ? j.raw : ax_ce_size(cs[i]);
            p_off += j.z; jobs.push_back(j);
        }
    }
    if (jobs.empty()) return;
    if (threads < 1) threads = 1;
    if ((size_t)threads > jobs.size()) threads = (int)jobs.size();
    struct Pool { std::vector<AxTokJob>* jobs; std::atomic<size_t> next; };
    Pool pool{&jobs, {0}};
    auto fn=[](void* a)->void* { Pool* q=(Pool*)a; size_t n=q->jobs->size();
        for (size_t i; (i = q->next.fetch_add(1)) < n; ) { const AxTokJob& j=(*q->jobs)[i];
            if (!ax_tok_chunk(j.e, j.d, j.raw, j.p, j.z)) g_dec_err=1; }
        return nullptr; };
    AxThreads pts((size_t)threads - 1);
    for (int t = 0; t < threads - 1; t++) pts.spawn((size_t)t, fn, &pool);
    ax_guard(fn, &pool);
    pts.join();
}

// Split an entropy thread budget between the literal stream and the token streams
// by DECODED bytes (zstd decode time follows output, not input); each side gets at
// least one thread.
static size_t ax_lit_decoded_size(const uint8_t* zlit, size_t zlit_sz) {
    if (!zlit || zlit_sz < 8) return 0;
    uint64_t h; memcpy(&h, zlit, 8);
    return (size_t)(h & ~((uint64_t(1)<<62)|(uint64_t(1)<<61)|(uint64_t(1)<<60)));
}
static void ax_entropy_split(size_t zlit, size_t ztok, int budget, int& lit_t, int& tok_t) {
    if (budget < 2) { lit_t = tok_t = 1; return; }
    double f = (zlit + ztok) ? (double)ztok / (double)(zlit + ztok) : 0.5;
    tok_t = (int)(budget * f + 0.5); if (tok_t < 1) tok_t = 1; if (tok_t > budget - 1) tok_t = budget - 1;
    lit_t = budget - tok_t;
    // token streams under half a thread's share (DNA: < 1 % of the bytes) keep their one thread, taken from the
    // literals: lit_t + tok_t == budget (2.6.1; until 2.6.0 they got one thread on top of the budget, lzbench #357)
}

// Parallel entropy encode — 4 streams simultaneously
static int lit_lanes(){
    const char* e=ax_getenv("LIT_LANES");
    if(e){ int v=atoi(e); if(v>0) return v; }
    unsigned n=std::thread::hardware_concurrency();     // online CPUs (sysconf is not on Windows)
    return n>0 ? (int)n : 8;
}

static int lit_level(){
    const char* e=ax_getenv("LIT_LEVEL");
    if(e){ int v=atoi(e); if(v>=-5 && v<=19 && v!=0) return v; }
    return 3;
}

static bool dna_worth(const uint8_t* s, size_t n){
    if(n < 4096) return false;
    size_t step = n>65536 ? n/65536 : 1, bad=0, cnt=0;
    for(size_t i=0;i<n;i+=step){ uint8_t u=s[i]&0xDF;
        if(u!='A'&&u!='C'&&u!='G'&&u!='T') bad++;
        cnt++; }
    return cnt && (double)bad/(double)cnt < 0.10;
}

static uint8_t* dna_compress(const uint8_t* s, size_t n, size_t& out_sz){
    size_t np=(n+3)/4, nc=(n+7)/8, nexc=0;
    for(size_t i=0;i<n;i++){ uint8_t u=s[i]&0xDF;
        if(u!='A'&&u!='C'&&u!='G'&&u!='T') nexc++; }
    uint8_t* seq=(uint8_t*)calloc(np?np:1,1);
    uint8_t* cse=(uint8_t*)calloc(nc?nc:1,1);
    uint32_t* gap=(uint32_t*)malloc((nexc?nexc:1)*4);
    uint8_t*  val=(uint8_t*)malloc(nexc?nexc:1);
    if(!seq||!cse||!gap||!val){free(seq);free(cse);free(gap);free(val);out_sz=0;return nullptr;}
    size_t e=0, prev=0;
    for(size_t i=0;i<n;i++){
        uint8_t b=s[i], u=b&0xDF, code=0;
        if(u=='A') code=0; else if(u=='C') code=1;
        else if(u=='G') code=2; else if(u=='T') code=3;
        else { gap[e]=(uint32_t)(i-prev); prev=i; val[e]=b; e++; }
        seq[i>>2] |= (uint8_t)(code << (6-2*(i&3)));
        if(b>=0x61 && b<=0x7a) cse[i>>3] |= (uint8_t)(0x80>>(i&7));
    }
    size_t c1=ZSTD_compressBound(np)+8, c2=ZSTD_compressBound(nc)+8;
    size_t c3=ZSTD_compressBound(nexc*4)+8, c4=ZSTD_compressBound(nexc)+8;
    uint8_t* buf=(uint8_t*)malloc(20+c1+c2+c3+c4);
    if(!buf){free(seq);free(cse);free(gap);free(val);out_sz=0;return nullptr;}
    uint8_t* p=buf+20;
    int L=lit_level();
    // a zstd error (out of memory) is not a size: no DNA chunk, the caller keeps plain zstd (2.6.3)
    size_t s1=ZSTD_compress(p,c1,seq,np,L), s2=0, s3=0, s4=0; bool bad=ZSTD_isError(s1); if(!bad) p+=s1;
    if(!bad){ s2=ZSTD_compress(p,c2,cse,nc,L); bad=ZSTD_isError(s2); if(!bad) p+=s2; }
    if(!bad&&nexc){ s3=ZSTD_compress(p,c3,gap,nexc*4,L); bad=ZSTD_isError(s3); if(!bad) p+=s3; }
    if(!bad&&nexc){ s4=ZSTD_compress(p,c4,val,nexc,L); bad=ZSTD_isError(s4); if(!bad) p+=s4; }
    free(seq);free(cse);free(gap);free(val);
    if(bad){ free(buf); out_sz=0; return nullptr; }
    uint32_t h[5]={(uint32_t)nexc,(uint32_t)s1,(uint32_t)s2,(uint32_t)s3,(uint32_t)s4};
    memcpy(buf,h,20);
    out_sz=20+s1+s2+s3+s4;
    return buf;
}

// DNA-ALIGN (2.9.1): the two hot loops of the DNA decode live in their own small functions, not inlined and aligned to 64 B,
// so their machine code depends only on their own bodies. In one translation unit the register allocation and the inlining
// inside dna_decompress followed unrelated code: 2.8.0 -> 2.9.0 left the same instruction count and cost +12 % cycles on
// chr1 level 12 (J5 of 2.9.0, GATES_290), after +17 % from another unrelated change on 03.10 (fixed then by aligned(64)).
// 2 bits per base -> 'A'/'C'/'G'/'T', four bases per table store
__attribute__((noinline, aligned(64))) static void dna_unpack4(const uint8_t* seq, size_t n, uint8_t* dst, const uint32_t* T4){
    const size_t full=n>>2;
    for(size_t k=0;k<full;k++) memcpy(dst+4*k,&T4[seq[k]],4);
    static const uint8_t B2[4]={'A','C','G','T'};
    for(size_t i=full<<2;i<n;i++) dst[i]=B2[(seq[i>>2] >> (6-2*(i&3))) & 3];
}
// case mask: a set bit lowers the base (| 0x20), bit 7 = the first of 8 positions. Branch-free for whole groups of 8: one
// 64-bit OR with the mask byte spread to 8 bytes (table in the host byte order); the same bytes as the
// bit loop it replaces (DNA-ALIGN: that loop's speed followed the compiler's unrolling, i.e. unrelated code).
__attribute__((noinline, aligned(64))) static void dna_case(const uint8_t* cse, size_t n, uint8_t* dst){
    // built at compile time (no first-use race between decode threads); position j sits in the byte that memcpy loads from
    // dst+j: bits 8j..8j+7 on little-endian hosts, bits 8(7-j).. on big-endian ones
    struct X8T { uint64_t v[256]; constexpr X8T() : v{} { for (int m = 0; m < 256; m++) { uint64_t x = 0;
        for (int j = 0; j < 8; j++) if (m & (0x80 >> j)) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
            x |= (uint64_t)0x20 << (8 * (7 - j));
#else
            x |= (uint64_t)0x20 << (8 * j);
#endif
        }
        v[m] = x; } } };
    static constexpr X8T X8T_{}; const uint64_t* X8 = X8T_.v;
    const size_t full=n>>3;
    for(size_t k=0;k<full;k++){
        const uint8_t m=cse[k];
        if(!m) continue;
        uint64_t v; memcpy(&v,dst+(k<<3),8); v|=X8[m]; memcpy(dst+(k<<3),&v,8);
    }
    if(n&7){ const uint8_t m=cse[full]; const size_t base=full<<3; for(size_t j=0;j<(n&7);j++) if(m & (0x80>>j)) dst[base+j]|=0x20; }
}
// Aligned to 64 B: its unpack loops are sensitive to where the function lands; an unrelated 300-byte change elsewhere in
// this file moved it and cost +17 % on the default chr1 decode, 1 thread (perf gate, 03.10); aligned, 0.137 s either way.
__attribute__((aligned(64))) static void dna_decompress(const uint8_t* src, size_t src_sz, uint8_t* dst, size_t n){
    // framing checked before any read: 20-byte header, sub-frames inside the chunk, nexc <= n
    if(src_sz<20){ g_dec_err=1; return; }
    uint32_t h[5]; memcpy(h,src,20);
    if((uint64_t)20+h[1]+h[2]+h[3]+h[4]>src_sz || h[0]>n){ g_dec_err=1; return; }
    // 2.6.6 (J3-K of the 2.6.6 gates): exceptions need both their frames (FORMAT_ACEPX2 3.3: h3 = h4 = 0 only when nexc = 0;
    // the GPU plan already refused it). Until 2.6.5 nexc > 0 with h3 or h4 = 0 left gap / val unwritten: exception positions
    // and bytes came from uninitialized heap. AX_DNA_EXC_NO_CHECK: negative control of verify/repro/dna_exc only.
#ifndef AX_DNA_EXC_NO_CHECK
    if(h[0] && (!h[3] || !h[4])){ g_dec_err=1; return; }
#endif
#ifndef AX_DNA_NOEXC_NO_CHECK
    // SPEC-VAL-1 (2.6.7, D18): FORMAT 3.3 - h3 = h4 = 0 when nexc = 0 (no encoder writes frames for no exceptions; until
    // 2.6.6 no decoder refused them). AX_DNA_NOEXC_NO_CHECK: negative control of verify/repro/dna_noexc only.
    if(!h[0] && (h[3] || h[4])){ g_dec_err=1; return; }
#endif
    size_t nexc=h[0], np=(n+3)/4, nc=(n+7)/8;
    const uint8_t* p=src+20;
    uint8_t* seq=(uint8_t*)malloc(np?np:1);
    uint8_t* cse=(uint8_t*)malloc(nc?nc:1);
    uint32_t* gap=(uint32_t*)malloc((nexc?nexc:1)*4);
    uint8_t*  val=(uint8_t*)malloc(nexc?nexc:1);
    if(!seq||!cse||!gap||!val){ free(seq);free(cse);free(gap);free(val); ax_nomem(); return; }   // 2.6.3: was read unchecked
    if(!zdec_ok(seq,np,p,h[1])) g_dec_err=1; p+=h[1];
    if(!zdec_ok(cse,nc,p,h[2])) g_dec_err=1; p+=h[2];
    if(h[3]&&!zdec_ok(gap,nexc*4,p,h[3])) g_dec_err=1; p+=h[3];
    if(h[4]&&!zdec_ok(val,nexc,p,h[4])) g_dec_err=1;
    // Таблица на 256 входов: один упакованный байт разворачивается в четыре
    // основания одним 32-битным store вместо четырёх сдвигов с условием.
    static uint32_t T4[256]; static bool T4_ready=false;
    if(!T4_ready){
        static const uint8_t B[4]={'A','C','G','T'};
        for(int v=0;v<256;v++){
            uint8_t q[4]={B[(v>>6)&3],B[(v>>4)&3],B[(v>>2)&3],B[v&3]};
            memcpy(&T4[v],q,4);
        }
        T4_ready=true;
    }
    dna_unpack4(seq, n, dst, T4);
    // Регистр: байты, где бит маски выставлен, получают 0x20 (dna_case).
    dna_case(cse, n, dst);
    size_t pos=0;
    for(size_t k=0;k<nexc;k++){ pos+=gap[k]; if(pos<n) dst[pos]=val[k]; }
    free(seq);free(cse);free(gap);free(val);
}


static uint8_t* lit_compress_legacy(const uint8_t* src, size_t sz, size_t& out_sz) {
    const int NW=4; size_t csz=(sz+NW-1)/NW;
    struct ZW{const uint8_t*in;size_t isz;uint8_t*out;size_t osz;size_t cap;};
    ZW zws[NW];
    for(int t=0;t<NW;t++){
        // Unsigned-underflow guard: the last worker's offset 3*ceil(sz/4) exceeds
        // sz for sz in {1,2,5,...}, so sz-off wrapped to ~2^64 -> ZSTD_compressBound
        // huge -> malloc failed -> the literal stream was SILENTLY DROPPED and decode
        // produced garbage. (lzbench issue #2, reported by inikep.)
        size_t off=(size_t)t*csz; if(off>sz) off=sz;
        size_t isz=(t<NW-1)?((off+csz<=sz)?csz:(sz-off)):(sz-off);
        zws[t]={src+off,isz,nullptr,0,ZSTD_compressBound(isz)+8};
        zws[t].out=(uint8_t*)malloc(zws[t].cap);
        if(!zws[t].out){for(int u=0;u<t;u++) free(zws[u].out); out_sz=0;return nullptr;}}
    // bad: a part not compressed (no zstd context, or zstd out of memory) - the stream is not written (2.6.3: until 2.6.2
    // a missing context left a part of 0 bytes and a zstd error code was taken for a size)
    struct LPool{ ZW* w; std::atomic<int> next, bad; };
    LPool lp{zws,{0},{0}};
    auto zfn=[](void*a)->void*{LPool*q=(LPool*)a;
        for(int i; (i=q->next.fetch_add(1))<NW;){ ZW*z=&q->w[i];
            ZSTD_CCtx*ctx=ZSTD_createCCtx();
            if(!ctx){z->osz=0; q->bad=1; continue;}
            ZSTD_CCtx_setParameter(ctx,ZSTD_c_compressionLevel,3);
            AX_ZSTD_CHECKSUM(ctx);
            z->osz=ZSTD_compress2(ctx,z->out,z->cap,z->in,z->isz);
            if(ZSTD_isError(z->osz)){z->osz=0; q->bad=1;}
            ZSTD_freeCCtx(ctx); }
        return nullptr;};
    ax_run_pool(ax_enc_budget(NW),zfn,&lp);
    size_t hdrsz=8+NW*8,totalsz=hdrsz;
    for(int t=0;t<NW;t++) totalsz+=zws[t].osz;
    uint8_t* res=(lp.bad||ax_oom()) ? nullptr : (uint8_t*)malloc(totalsz);
    if(!res){for(int t=0;t<NW;t++) free(zws[t].out); out_sz=0;return nullptr;}
    AX_write64(res, sz|(uint64_t(1)<<62));
    uint64_t* zsz=(uint64_t*)(res+8); uint8_t* p=res+hdrsz;
    for(int t=0;t<NW;t++){zsz[t]=zws[t].osz;memcpy(p,zws[t].out,zws[t].osz);p+=zws[t].osz;free(zws[t].out);}
    out_sz=totalsz; return res;
}

// Literals are cut into fixed-size chunks instead of NW equal shares, which makes
// unpacking partial: a region needs one chunk rather than a quarter of the file.
// Opt-in through LIT_CHUNK; without it the previous layout is used unchanged.
// Bit 61 of the stream header marks the new scheme, the chunk count follows it.
// Выставляется один раз в encode_file по выборке из входа.
// 0 = не проверяли, 1 = входные данные проходят dna_worth, -1 = нет.
thread_local int g_input_is_dna = 0;
// Level of the encode_file call on this thread (2.6.2): non-DNA literals of levels 1-2 go in 1 MiB chunks, which the
// decoder reads in parallel (W5: decode -I8 x1.19-1.24 on Zen 4 and Zen 5 at +0.40..+0.63 % size, results/w5-2026-11-12.txt);
// levels 3-4 keep the 4-part layout (level 3: +1.35..+1.67 % size, speed not measured).
thread_local int g_enc_level = 0;

static size_t lit_chunk_size(){
    const char* e=ax_cfg("LIT_CHUNK");
    if(e){ size_t v=strtoull(e,0,10); return v<(1u<<16) ? 0 : v; }
    // Дефолт по данным (11.09). Чанкование литералов стоит таблиц zstd на кусок,
    // но открывает DNA-трансформ, который на чистой ДНК с лихвой окупает:
    //   chr1 3.18065 -> 3.70807 (+16.6%), FASTQ 3.96476 -> 3.85914 (-2.7%),
    //   enwik8 2.63791 -> 2.42272 (-8.2%), silesia 3.00457 -> 2.80984 (-6.5%).
    // FASTQ геномный, но наполовину строки качества — трансформ не срабатывает,
    // а цена чанкования остаётся. Порог по доле ACGT разделяет верно.
    // Профили (--profile) задают LIT_CHUNK явно и эту ветку не используют:
    // для регионального доступа чанкование обязательно на любых данных
    // (без него seek 46 мс против 0.082).
    // the open literal profile has no 4-part zstd layout: it always writes tagged chunks
    if (g_input_is_dna == 1 || ax_lit_open()) return 65536;
    return g_input_is_dna == -1 && (g_enc_level == 1 || g_enc_level == 2) ? 1048576 : 0;
}
#define LIT_CHUNK lit_chunk_size()

static uint8_t* lit_compress(const uint8_t* src, size_t sz, size_t& out_sz) {
    const size_t CH = LIT_CHUNK;
    if (CH == 0) return lit_compress_legacy(src, sz, out_sz);
    const int NW = (int)((sz + CH - 1) / CH);
    // no cap on the chunk count below 2^30 (64 TiB of literals): until 2.3 the encoder fell back to the legacy layout
    // above 65535 chunks (~4 GiB of literals: no DNA transform, no streaming); every decoder derives the count from the
    // stream size (results/litcap-2026-10-02.log: archives above the old cap read by the 2.2.2 decoders)
    if (NW < 1 || NW > (1 << 30)) return lit_compress_legacy(src, sz, out_sz);
    size_t csz = CH;
    struct ZW{const uint8_t*in;size_t isz;uint8_t*out;size_t osz;size_t cap;};
    std::vector<ZW> zws(NW);
    for(int t=0;t<NW;t++){
        size_t off=(size_t)t*csz; if(off>sz) off=sz;
        size_t isz=(off+csz<=sz)?csz:(sz-off);
        zws[t]={src+off,isz,nullptr,0,std::max(ZSTD_compressBound(isz),axo_piece_bound(isz))+8};  // a piece writes rANS before choosing raw
        zws[t].out=(uint8_t*)malloc(zws[t].cap);
        if(!zws[t].out){for(int u=0;u<t;u++) free(zws[u].out); out_sz=0;return nullptr;}}
    struct CPool{ ZW* w; int n; std::atomic<int> next, bad; };   // bad: as in lit_compress_legacy (2.6.3)
    CPool cpool{zws.data(),NW,{0},{0}};
    auto zfn=[](void*a)->void*{
        CPool* p=(CPool*)a;
        ZSTD_CCtx* ctx=ZSTD_createCCtx();
        if(!ctx){ p->bad=1; return nullptr; }
        ZSTD_CCtx_setParameter(ctx,ZSTD_c_compressionLevel,lit_level());
        AX_ZSTD_CHECKSUM(ctx);
        for(;;){ int i=p->next.fetch_add(1); if(i>=p->n) break;
            ZW& z=p->w[i];
            // Байт режима перед данными: 0 = обычный zstd, 1 = DNA-трансформ.
            // Считаем оба и берём меньший, поэтому режим не может ухудшить размер.
            if(ax_lit_open()){                              // zstd-free: mode 3 plain, or mode 2 when smaller
                std::vector<uint16_t> scr(z.isz+2*AXR_LANES);
                size_t ps=axo_piece_encode(z.in,z.isz,z.out+1,scr.data()); z.out[0]=3; z.osz=ps+1;
                if(dna_worth(z.in,z.isz)){
                    std::vector<uint8_t> db(axo_dna_bound(z.isz));
                    size_t ds=axo_dna_encode(z.in,z.isz,db.data());
                    if(ds && ds<ps){ z.out[0]=2; memcpy(z.out+1,db.data(),ds); z.osz=ds+1; }
                }
                continue;
            }
            size_t zs=ZSTD_compress2(ctx,z.out+1,z.cap-1,z.in,z.isz);
            if(ZSTD_isError(zs)){ z.osz=0; p->bad=1; continue; }
            uint8_t* db=nullptr; size_t dsz=0;
            if(dna_worth(z.in,z.isz)) db=dna_compress(z.in,z.isz,dsz);
            if(db && dsz && dsz<zs){
                z.out[0]=1; memcpy(z.out+1,db,dsz); z.osz=dsz+1;
            } else {
                z.out[0]=0; z.osz=zs+1;
            }
            free(db);
        }
        ZSTD_freeCCtx(ctx); return nullptr;};
    ax_run_pool(ax_enc_budget(std::min(lit_lanes(),NW)),zfn,&cpool);
    size_t hdrsz=8+8+(size_t)NW*8,totalsz=hdrsz;
    for(int t=0;t<NW;t++) totalsz+=zws[t].osz;
    uint8_t* res=(cpool.bad||ax_oom()) ? nullptr : (uint8_t*)malloc(totalsz);
    if(!res){for(int t=0;t<NW;t++) free(zws[t].out); out_sz=0;return nullptr;}
    AX_write64(res, sz|(uint64_t(1)<<62)|(uint64_t(1)<<61)|(uint64_t(1)<<60));
    AX_write64(res+8, (uint64_t)CH);   // размер чанка, а не их число
    uint64_t* zsz=(uint64_t*)(res+16); uint8_t* p=res+hdrsz;
    for(int t=0;t<NW;t++){zsz[t]=zws[t].osz;memcpy(p,zws[t].out,zws[t].osz);p+=zws[t].osz;free(zws[t].out);}
    out_sz=totalsz; return res;
}
// SPEC-VAL-1 (2.6.7, D6, D7, D12): the chunked literal layout (FORMAT 3.2.2) - CH a multiple of 4096 and at least 65536,
// at most 65535 chunks; every release encoder writes so (2 613 stored archives: 0 outside). Until 2.6.6 only the streaming
// decoder refused CH % 4096 != 0, none refused a smaller CH or more chunks. AX_LITCH_NO_CHECK: negative control of
// verify/repro/lit_chunk only.
#define AX_LIT_NW_MAX 65535u
static inline bool ax_lit_ch_ok(uint64_t ch) { return ch >= 65536 && ch % 4096 == 0; }
// Literal chunk table (spec 3.2.1/3.2.2) checked against the stored stream before use: chunk
// size > 0, table inside the stream, every chunk inside the stream. Returns NW, or -1.
static long long lit_table_check(const uint8_t* src, size_t src_sz, bool chunked, uint64_t orig_sz, size_t& csz){
    const size_t hdr = chunked ? 16 : 8;
    if(src_sz < hdr) return -1;
    if(chunked){ uint64_t c; memcpy(&c,src+8,8); if(!c) return -1;
#ifndef AX_LITCH_NO_CHECK
        if(!ax_lit_ch_ok(c)) return -1;   // SPEC-VAL-1 (2.6.7, D6, D7): CH a multiple of 4096, >= 65536 (FORMAT 3.2.2)
#endif
        csz=(size_t)c; }
    else csz=(size_t)((orig_sz+3)/4);
    const uint64_t NW = chunked ? (csz ? (orig_sz+csz-1)/csz : 0) : 4;
    if(NW > (src_sz-hdr)/8) return -1;
#ifndef AX_LITCH_NO_CHECK
    if(NW > AX_LIT_NW_MAX) return -1;     // SPEC-VAL-1 (2.6.7, D12): encoders fall back to 4 parts above 65535 chunks
#endif
    const uint64_t rest = src_sz-hdr-8*NW;
    // Every prefix of the chunk sizes must fit in `rest` <=> their sum does (no wrap): sizes checked <= rest and summed
    // in runs of 4096 (4096 * 2^48 < 2^64), the run total added to a checked running sum. A region call walks this table
    // every time (T2T: 12 800 literal chunks); the old one-by-one subtraction was a serial chain, ~1/5 of a region read.
    if(rest >= (uint64_t(1)<<48)){                                                      // huge streams: the serial check
        uint64_t r=rest; for(uint64_t t=0;t<NW;t++){ uint64_t z; memcpy(&z,src+hdr+8*t,8); if(z>r) return -1; r-=z; }
        return (long long)NW; }
    uint64_t sum=0;
    for(uint64_t t0=0;t0<NW;t0+=4096){ const uint64_t t1=std::min<uint64_t>(NW,t0+4096); uint64_t mx=0, s=0;
        for(uint64_t t=t0;t<t1;t++){ uint64_t z; memcpy(&z,src+hdr+8*t,8); mx=z>mx?z:mx; s+=z; }
        if(mx>rest || s>rest-sum) return -1; sum+=s; }
    return (long long)NW;
}
// Decode-side buffers of 64 MiB and more: 2 MiB aligned and marked for transparent huge pages (AX_HUGE, default 1),
// so first touch costs one fault per 2 MiB instead of per 4 KiB (T2T: ~1.3 M faults and ~30 % system time per decode
// before). Freed with free(); elsewhere (no Linux, AX_HUGE=0) plain malloc.
static uint8_t* ax_big_malloc(size_t n) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    static const bool huge = [] { const char* e = ax_getenv("AX_HUGE"); return e ? atoi(e) != 0 : true; }();
    if (huge && n >= ((size_t)64 << 20)) {
        const size_t H = (size_t)2 << 20, r = (n + H - 1) & ~(H - 1);
        void* p = aligned_alloc(H, r);
        if (p) { madvise(p, r, MADV_HUGEPAGE); return (uint8_t*)p; }
    }
#endif
    return (uint8_t*)malloc(n ? n : 1);
}

// Fault a big buffer in on `threads` threads, each touching its own 2 MiB pages, before the decode writes it: with
// huge pages the first writer of a page zeroes all 2 MiB while the other chunks of that page wait; spread over the
// threads the zeroing runs in parallel and the decode itself takes no fault (AX_PREFAULT, default 1)
static void ax_prefault(uint8_t* p, size_t n, int threads) {
    static const bool on = [] { const char* e = ax_getenv("AX_PREFAULT"); return e ? atoi(e) != 0 : true; }();
    // measured on ace-core (8 cores / 16 threads): T2T (3.1 GB) prefault helps at 16 lanes (0.729 -> 0.609 s) and costs
    // at 2-8 (8: 0.568 -> 0.625 s); chr1 (235 MB) at 16 it costs (0.058 -> 0.069 s): only for >= 1 GiB and when the
    // lanes run on SMT siblings (more lanes than half the hardware threads)
    const int hw = (int)std::thread::hardware_concurrency();
    if (!on || threads < 2 || threads <= hw / 2 || n < ((size_t)1 << 30)) return;
    const size_t H = (size_t)2 << 20, pages = (n + H - 1) / H;
    struct A { uint8_t* p; size_t n, pages, t, T; };
    auto fn = [](void* v) -> void* { A* a = (A*)v; for (size_t k = a->t; k < a->pages; k += a->T) { volatile uint8_t* q = a->p + k * ((size_t)2 << 20); *q = 0; } return nullptr; };
    std::vector<A> args((size_t)threads); AxThreads th((size_t)threads - 1);
    for (int t = 0; t < threads; t++) args[(size_t)t] = {p, n, pages, (size_t)t, (size_t)threads};
    for (int t = 1; t < threads; t++) th.spawn((size_t)t - 1, fn, &args[(size_t)t]);
    fn(&args[0]);
    th.join();
}

// One chunk of the literal stream (FSE layout, spec 3.2): where its bytes go (offset in the stream), how many, the
// compressed body and whether it is tagged. ax_lit_chunks parses the table; ax_lit_chunk_decode decodes one chunk
// into out (the decoders of lit_decompress, also used by the tiled decode of aceapex_decompress_mt, AX_LIT_TILE).
struct AxLitChunk { size_t off, raw; const uint8_t* in; size_t isz; bool tg; };
// LZ-TINY-1 (2.7.1): a literal chunk / part of raw > 0 bytes stored in n bytes at p can hold its output - one zstd frame
// (untagged, 4-part) or by its mode (tagged; modes 2 and 3 are not bounded by bytes, ax_zframe.h). Checked before the
// buffer that receives it is sized; every archive of a release encoder passes.
static inline bool ax_lit_chunk_fits(const uint8_t* p, size_t n, size_t raw, bool tagged) {
    return raw <= (tagged ? (n ? ax_lit_tagged_max(p, n) : 0) : ax_zframe_max(n)); }
// 1: chunk list in v (csz = chunk size); 0: no FSE layout (legacy stream, lit_decompress decodes it whole); -1: corrupt
static int ax_lit_chunks(const uint8_t* src, size_t src_sz, size_t& orig_sz, size_t& csz, std::vector<AxLitChunk>& v) {
    v.clear(); csz=0;
    if (!src || src_sz < 8) { orig_sz = 0; return 1; }
    uint64_t h; memcpy(&h, src, 8);
    const bool chunked=(h & (uint64_t(1)<<61))!=0, tagged=(h & (uint64_t(1)<<60))!=0;
    if((h>>63) || (tagged && !chunked)){ orig_sz=0; return -1; }
    orig_sz=h & ~((uint64_t(1)<<62)|(uint64_t(1)<<61)|(uint64_t(1)<<60));
    if(!(h & (uint64_t(1)<<62))) {   // legacy layout = a token-stream layout: its chunk table checked against the stream (2.6.4)
        size_t S=0; if(!ax_fse_check(src,src_sz,&S) || S!=orig_sz){ orig_sz=0; return -1; } return 0; }
    const long long nwc=lit_table_check(src,src_sz,chunked,orig_sz,csz);
    if(nwc<0 || nwc>INT32_MAX){ orig_sz=0; return -1; }
    const int NW=(int)nwc;
    const AxU64s zsz{src+(chunked?16:8)};
    const uint8_t* p=src+(chunked?16:8)+(size_t)NW*8;
    v.resize((size_t)NW);
    for(int t=0;t<NW;t++){
        size_t off=(size_t)t*csz; if(off>orig_sz) off=orig_sz;
        size_t raw=(off+csz<=orig_sz)?csz:(orig_sz-off);
        if(raw && !ax_lit_chunk_fits(p,(size_t)zsz[t],raw,tagged)){ orig_sz=0; return -1; }   // LZ-TINY-1 (2.7.1)
        v[(size_t)t]={off,raw,p,(size_t)zsz[t],tagged}; p+=(size_t)zsz[t]; }
    return 1;
}
static bool ax_lit_chunk_decode(const AxLitChunk& d, uint8_t* out) {
    if(!d.isz) return !d.raw;                                      // a chunk with bytes needs a body
    if(!d.tg) return zdec_ok(out,d.raw,d.in,d.isz);
    if(d.in[0]==1){ dna_decompress(d.in+1,d.isz-1,out,d.raw); return !g_dec_err; }   // dna_decompress reports through g_dec_err
    if(d.in[0]==2) return axo_dna_decode(d.in+1,d.isz-1,out,d.raw)==0;
    if(d.in[0]==3) return axo_piece_decode(d.in+1,d.isz-1,out,d.raw)==0;
    return zdec_ok(out,d.raw,d.in+1,d.isz-1);
}

static uint8_t* lit_decompress(const uint8_t* src, size_t src_sz, size_t& orig_sz, int lanes_req = 0) {
    // An empty or truncated literal stream must not be read as an 8-byte header.
    // Tiny inputs give zlit_sz==0; the out-of-bounds read corrupted heap metadata
    // and surfaced as a double-free thousands of calls later. (lzbench issue #2.)
    if (!src || src_sz < 8) { orig_sz = 0; return (uint8_t*)malloc(1); }
    size_t csz=0; std::vector<AxLitChunk> ch;
    const int k=ax_lit_chunks(src,src_sz,orig_sz,csz,ch);
    if(k<0){ g_dec_err=1; return nullptr; }
    if(!ax_lz_mem_ok(orig_sz)){ g_dec_err=1; return nullptr; }   // LZ-TINY-1 (2.7.1): opt-in limit (the API checks it first, as corrupt)
    uint8_t* out=ax_big_malloc(orig_sz);
    if(!out) return nullptr;
    if(k==0){ fse_chunked_decomp(src,orig_sz,out); return out; }
    struct Pool{ const AxLitChunk* w; uint8_t* out; int n; std::atomic<int> next; };
    Pool pool{ch.data(),out,(int)ch.size(),{0}};
    auto dfn=[](void*a)->void*{
        Pool* p=(Pool*)a;
        for(;;){ int i=p->next.fetch_add(1); if(i>=p->n) break;
            if(!ax_lit_chunk_decode(p->w[i],p->out+p->w[i].off)) g_dec_err=1; }
        return nullptr;};
    // LANES был жёстко 8; на машинах с бо́льшим числом ядер половина простаивала.
    // Чанки независимы как кадры zstd, пул динамический — берём по числу ядер.
    int hw=(int)std::thread::hardware_concurrency(); if(hw<1) hw=8;
    if(lanes_req>0) hw=lanes_req;
    const char* le=ax_getenv("LIT_LANES_DEC"); if(le) hw=atoi(le);
    if(hw<1) hw=1;
    const int LANES=std::min(hw,(int)ch.size());
    if(LANES<=1){ dfn(&pool); return out; }          // lanes=1: decode inline, spawn nothing
    ax_guarded([&]{ ax_prefault(out,orig_sz,LANES); });   // its table may not fit: out must still be returned (2.6.3)
    AxThreads pts((size_t)LANES-1);
    for(int t=0;t<LANES-1;t++) pts.spawn((size_t)t,dfn,&pool);
    ax_guard(dfn,&pool);
    pts.join();
    return out;
}
// Partial stream unpacking for region reads: touch only the compressed chunks
// covering [from,to). Buffers are allocated at full stream size; bytes outside
// the requested span are left zero and are never read by the block decoder.
static uint8_t* fse_range(const uint8_t* src, size_t orig_sz, size_t from, size_t to,
                          size_t* base_off=nullptr) {
    // Пустой диапазон: поток len не нужен 29% регионов (7478 блоков chr1 из 15 499
    // имеют len_sz=0, медиана 1 байт при таблице 16 байт на блок). Вызов ради нуля
    // байт стоит ~12 us по закону амплификации.
    if(to<=from){ if(base_off) *base_off=from; uint8_t* e=(uint8_t*)calloc(1,1); if(!e) ax_nomem(); return e; }   // base = from: an empty slice at 'from' points into the buffer (2.6.4)
    // the stream header is read only for a non-empty slice: an empty stream (0 bytes, the last one of the archive) has
    // none, and its 8 "header" bytes were read past the archive (2.6.4, ASan on cpp_alloc)
    const size_t CHUNK=fse_stream_chunk(src);
    const AxU64s cs{src+8};
    size_t nc=(orig_sz+CHUNK-1)/CHUNK;
    size_t c0=from/CHUNK, c1=(to?to-1:0)/CHUNK;
    if(c1>=nc) c1=nc?nc-1:0;
    size_t win_lo=c0*CHUNK, win_hi=std::min(orig_sz,(c1+1)*CHUNK);
    if(base_off) *base_off=win_lo;
    if(!ax_lz_mem_ok((uint64_t)(win_hi-win_lo))) return nullptr;   // LZ-TINY-1 (2.7.1): opt-in limit (a refusal, not out of memory)
    // malloc, не calloc: распакованные чанки перезаписывают окно целиком, а вне
    // запрошенного диапазона декодер блоков не читает. Зануление 130 KB на вызов
    // было самой дорогой операцией профиля (memset_avx512, 9.75%).
    uint8_t* out=(uint8_t*)malloc(win_hi>win_lo?win_hi-win_lo:1);
    if(!out){ ax_nomem(); return nullptr; }                     // the call reports ACEAPEX_ERR_MEMORY, not a corrupt archive
    size_t p_off=8+nc*8;
    for(size_t i=0;i<nc;i++){
        size_t d_off=i*CHUNK;
        size_t raw=std::min<size_t>(CHUNK,orig_sz-d_off);
        size_t csz=ax_ce_raw(cs[i])?raw:ax_ce_size(cs[i]);
        if(d_off<to && d_off+raw>from){
            uint8_t* dst=out+(d_off-win_lo);
            if(!ax_tok_chunk(cs[i],dst,raw,src+p_off,csz)){ free(out); return nullptr; }
        }
        p_off+=csz;
    }
    return out;
}

// Литеральный поток: новая схема — чанки LIT_CHUNK, старая — NW равных долей.
static uint8_t* lit_range(const uint8_t* src, size_t src_sz, size_t& orig_sz,
                          size_t from, size_t to, size_t* base_off=nullptr) {
    if(!src||src_sz<8){orig_sz=0; if(base_off) *base_off=from; uint8_t* e=(uint8_t*)malloc(1); if(!e) ax_nomem(); return e;}
    uint64_t h; memcpy(&h,src,8);
    const bool chunked=(h&(uint64_t(1)<<61))!=0;
    const bool tagged=(h&(uint64_t(1)<<60))!=0;
    if((h>>63) || (tagged && !chunked)){ orig_sz=0; return nullptr; }   // spec 3.2 reserved combinations
    orig_sz=h&~((uint64_t(1)<<62)|(uint64_t(1)<<61)|(uint64_t(1)<<60));
    if(!(h&(uint64_t(1)<<62))) {   // legacy layout: table checked against the stream as in ax_lit_chunks (2.6.4)
        size_t S=0; if(!ax_fse_check(src,src_sz,&S) || S!=orig_sz){ orig_sz=0; return nullptr; }
        return fse_range(src,orig_sz,from,to,base_off); }
    size_t csz=0; const long long nwc=lit_table_check(src,src_sz,chunked,orig_sz,csz);
    if(nwc<0 || nwc>INT32_MAX){ orig_sz=0; return nullptr; }
    // an empty slice, or a stream of no bytes (4-part layout with orig 0: csz = 0, the divisions below were by zero)
    if(to<=from || !csz){ if(base_off) *base_off=from; uint8_t* e=(uint8_t*)calloc(1,1); if(!e) ax_nomem(); return e; }
    const int NW=(int)nwc;
    const AxU64s zsz{src+(chunked?16:8)};
    const uint8_t* p=src+(chunked?16:8)+(size_t)NW*8;
    size_t win_lo=(from/csz)*csz;
    size_t win_hi=std::min(orig_sz,((to?to-1:0)/csz+1)*csz);
    if(win_hi<win_lo) win_hi=win_lo;
    if(base_off) *base_off=win_lo;
    // Only the chunks of [from,to) are visited: the body of the first one starts at the sum of the sizes before it
    // (a straight sum, vectorised; the table was checked above, so it stays inside the stream).
    const int t_lo=(int)std::min<size_t>((size_t)NW,from/csz);
    { uint64_t s=0; for(int t=0;t<t_lo;t++) s+=zsz[t]; p+=s; }
    // LZ-TINY-1 (2.7.1): before the window is sized, each chunk it spans must be able to hold its output in its bytes
    // (until 2.7.0 a 6.5 KB archive had a 6.7 GB window allocated, then failed on a 1-byte chunk), and the window is
    // checked against the opt-in ACEAPEX_LZ_MEM_LIMIT
    { const uint8_t* q=p;
      for(int t=t_lo;t<NW;t++){ size_t off=(size_t)t*csz; if(off>orig_sz) off=orig_sz; if(off>=to) break;
          size_t raw=(off+csz<=orig_sz)?csz:(orig_sz-off);
          if(raw && !ax_lit_chunk_fits(q,(size_t)zsz[t],raw,tagged)){ orig_sz=0; return nullptr; }
          q+=(size_t)zsz[t]; } }
    if(!ax_lz_mem_ok((uint64_t)(win_hi-win_lo))){ orig_sz=0; return nullptr; }
    // malloc, не calloc: распакованные чанки перезаписывают окно целиком, а вне
    // запрошенного диапазона декодер блоков не читает. Зануление 130 KB на вызов
    // было самой дорогой операцией профиля (memset_avx512, 9.75%).
    uint8_t* out=(uint8_t*)malloc(win_hi>win_lo?win_hi-win_lo:1);
    if(!out){ ax_nomem(); return nullptr; }
    for(int t=t_lo;t<NW;t++){
        size_t off=(size_t)t*csz; if(off>orig_sz) off=orig_sz;
        if(off>=to) break;
        // Правило то же, что в кодере и в lit_decompress: кусок равен csz,
        // кроме последнего. Старая формула с (t<NW-1) на чанках расходилась.
        size_t raw=(off+csz<=orig_sz)?csz:(orig_sz-off);
        if(off<to && off+raw>from){
            uint8_t* d2=out+(off-win_lo);
            if(!zsz[t]){ free(out); return nullptr; }                      // a chunk with bytes needs a body
            if(!tagged)        { if(!zdec_ok(d2,raw,p,(size_t)zsz[t])){ free(out); return nullptr; } }
            else if(p[0]==1)   { dna_decompress(p+1,(size_t)zsz[t]-1,d2,raw); if(g_dec_err){ free(out); return nullptr; } }
            else if(p[0]==2)   { if(axo_dna_decode(p+1,(size_t)zsz[t]-1,d2,raw)){ free(out); return nullptr; } }
            else if(p[0]==3)   { if(axo_piece_decode(p+1,(size_t)zsz[t]-1,d2,raw)){ free(out); return nullptr; } }
            else               { if(!zdec_ok(d2,raw,p+1,(size_t)zsz[t]-1)){ free(out); return nullptr; } }
        }
        p+=(size_t)zsz[t];
    }
    return out;
}

static void entropy_encode(
    const uint8_t* raw_lit, size_t total_lit,
    const uint8_t* raw_off, size_t total_off,
    const uint8_t* raw_len, size_t total_len,
    const uint8_t* raw_cmd, size_t total_cmd,
    uint8_t*& zlit, size_t& zlit_sz,
    uint8_t*& zoff, size_t& zoff_sz,
    uint8_t*& zlen, size_t& zlen_sz,
    uint8_t*& zcmd, size_t& zcmd_sz)
{
    struct EA{const uint8_t*in;size_t isz;uint8_t**out;size_t*osz;};
    auto ew=[](void*a)->void*{
        EA*e=(EA*)a;
        const bool rans=ax_tok_rans();
        // rANS profile: 64 KiB chunks unless FSE_CHUNK says otherwise (4 KiB chunks
        // carry a 32-lane state block and a table each: +5-6 % on chr1 tokens). The open profile: 16 KiB
        // (02.10, the user's decision): a region decodes 3 token chunks, one rANS chunk is sequential (32 lanes,
        // one warp on the GPU) - 16 KiB chunks cut the region path 4x for +452 B on T2T
        // (results/th3-phases-2026-10-02.log); archives with 64 KiB chunks decode as before (the size is in the stream)
        const size_t CHUNK=ax_cfg("FSE_CHUNK") ? fse_chunk_size() : ax_profile_open() ? (size_t)16384 : rans ? (size_t)65536 : fse_chunk_size();
        size_t nc=(e->isz+CHUNK-1)/CHUNK;
        size_t hdrsz=8+nc*8;
        size_t cap=hdrsz+e->isz+nc*(64+axr_bound(0));
        std::vector<uint16_t> rw(rans ? CHUNK+2*AXR_LANES : 0);
        std::vector<uint8_t>  rb(rans ? axr_bound(CHUNK) : 0);
        *e->out=(uint8_t*)malloc(cap);
        if(!*e->out) return nullptr;
        AX_write64(*e->out, (uint64_t)e->isz|((uint64_t)(CHUNK>>12)<<48));
        uint64_t* csizes=(uint64_t*)(*e->out+8);
        uint8_t* p=*e->out+hdrsz;
        size_t total=hdrsz;
        for(size_t i=0;i<nc;i++){
            size_t off=i*CHUNK;
            size_t isz=std::min<size_t>(CHUNK,e->isz-off);
            if(rans){
                size_t r=axr_encode(e->in+off,isz,rb.data(),rw.data());
                if(!r||r>=isz){memcpy(p,e->in+off,isz);csizes[i]=isz|(uint64_t(1)<<63);total+=isz;p+=isz;}
                else{memcpy(p,rb.data(),r);csizes[i]=r|(uint64_t(1)<<62);total+=r;p+=r;}
                continue;
            }
            size_t b=ZSTD_compressBound(isz)+4;
            size_t r=ZSTD_compress(p,b,e->in+off,isz,1);
            if(!r||ZSTD_isError(r)){memcpy(p,e->in+off,isz);csizes[i]=isz|(uint64_t(1)<<63);total+=isz;p+=isz;}
            else{csizes[i]=r;total+=r;p+=r;}
        }
        *e->osz=total;
        return nullptr;
    };
    EA ea[3]={
        {raw_off,total_off,&zoff,&zoff_sz},
        {raw_len,total_len,&zlen,&zlen_sz},
        {raw_cmd,total_cmd,&zcmd,&zcmd_sz}
    };
    struct EPool{ EA* a; std::atomic<int> next; void* (*fn)(void*); };
    EPool ep{ea,{0},ew};
    ax_run_pool(ax_enc_budget(3),[](void* x)->void*{ EPool* q=(EPool*)x;
        for(int i; (i=q->next.fetch_add(1))<3;) q->fn(&q->a[i]);
        return nullptr; },&ep);
}
 
#ifdef ACEAPEX_ENV_TUNING
// AX_LINEMODEL (experiment, src/ax_linemodel.h): the CLI goes through the library calls, which write / read AXLINE01
static std::vector<uint8_t> ax_cli_slurp(const char* p, bool& ok) { std::vector<uint8_t> v; ok = false; FILE* f = fopen(p, "rb"); if (!f) return v;
    fseek(f, 0, SEEK_END); v.resize((size_t)ftell(f)); fseek(f, 0, SEEK_SET); ok = fread(v.data(), 1, v.size(), f) == v.size(); fclose(f); return v; }
static int ax_cli_lm_compress(const char* in, const char* out, int threads, int level) {
    bool ok; std::vector<uint8_t> s = ax_cli_slurp(in, ok); if (!ok) { fprintf(stderr, "Cannot read: %s\n", in); return 1; }
    std::vector<uint8_t> z(aceapex_compress_bound(s.size()) + 4096); const double t0 = now_sec();
    const int64_t n = aceapex_compress(s.data(), s.size(), z.data(), z.size(), ax_level_internal(level), threads);   // internal number -> public (the map is its own inverse)
    if (n <= 0) { fprintf(stderr, "compress failed (%lld)\n", (long long)n); return 1; }
    FILE* f = fopen(out, "wb"); if (!f || fwrite(z.data(), 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "Cannot write: %s\n", out); if (f) fclose(f); return 1; } if (fclose(f)) { fprintf(stderr, "Cannot write: %s\n", out); return 1; }
    fprintf(stderr, "  AX_LINEMODEL: %zu -> %lld bytes (ratio %.4f) in %.2f s\n", s.size(), (long long)n, (double)s.size() / n, now_sec() - t0); return 0; }
static int ax_cli_lm_decompress(const char* in, const char* out, int threads) {
    bool ok; std::vector<uint8_t> z = ax_cli_slurp(in, ok); if (!ok || z.size() < 16) { fprintf(stderr, "Cannot read: %s\n", in); return 1; }
    uint64_t orig; memcpy(&orig, z.data() + 8, 8); std::vector<uint8_t> o(orig + 64); const double t0 = now_sec();
    const int64_t n = aceapex_decompress_mt(z.data(), z.size(), o.data(), o.size(), threads);
    if (n != (int64_t)orig) { fprintf(stderr, "decode failed (%lld)\n", (long long)n); return 1; }
    uint64_t want; memcpy(&want, z.data() + 16, 8); const bool h = ax_xxh3_64(o.data(), orig) == want;
    FILE* f = strcmp(out, "-") ? fopen(out, "wb") : stdout; if (!f || fwrite(o.data(), 1, orig, f) != orig) { fprintf(stderr, "Cannot write: %s\n", out); if (f && f != stdout) fclose(f); return 1; } if (f != stdout ? fclose(f) != 0 : fflush(f) != 0) { fprintf(stderr, "Cannot write: %s\n", out); return 1; }
    fprintf(stderr, "  AX_LINEMODEL: %llu bytes in %.2f s, hash %s\n", (unsigned long long)orig, now_sec() - t0, h ? "OK" : "MISMATCH"); return h ? 0 : 1; }
#endif
// `--in -` or `--in /dev/stdin` from a pipe: the whole of stdin goes to an anonymous in-memory file (memfd; a
// tmpfile elsewhere) and its /proc/self/fd path replaces the input, so compress and decompress take their usual
// path (mmap, pread, seek). An empty pipe or a read error is an error (rc 1), never an empty archive. A regular file
// redirected to stdin is read in place. CLI only (a library build such as lzbench's never compiles it, lzbench #357).
// 2.9.1: memfd_create is the raw system call (Linux 3.17+), not glibc's wrapper (glibc 2.27+), so the CLI builds against the
// glibc 2.17 sysroot of conda-forge; older kernel headers lack the number, it is given per architecture. A kernel without the
// call (ENOSYS) gets an unlinked temporary file instead - the same path as other systems.
#if !defined(_WIN32) && (!defined(ACEAPEX_NO_MAIN) || defined(ACEAPEX_CLI))
#if defined(__linux__) && !defined(SYS_memfd_create)
#if defined(__x86_64__)
#define SYS_memfd_create 319
#elif defined(__aarch64__)
#define SYS_memfd_create 279
#elif defined(__powerpc64__)
#define SYS_memfd_create 360
#elif defined(__i386__)
#define SYS_memfd_create 356
#elif defined(__arm__)
#define SYS_memfd_create 385
#endif
#endif
static int ax_tmpfile_fd() { FILE* tf = tmpfile(); const int fd = tf ? dup(fileno(tf)) : -1; if (tf) fclose(tf); return fd; }
static char g_stdin_path[64];
static int ax_cli_stdin(const char*& in) {
    if (strcmp(in, "-") && strcmp(in, "/dev/stdin")) return 0;
    struct stat st;
    if (fstat(0, &st) == 0 && S_ISREG(st.st_mode)) { in = "/dev/stdin"; return 0; }
#if defined(__linux__) && defined(SYS_memfd_create)
    int fd = (int)syscall(SYS_memfd_create, "aceapex-stdin", 0u);
    if (fd < 0 && errno == ENOSYS) fd = ax_tmpfile_fd();   // kernel before 3.17
#else
    int fd = ax_tmpfile_fd();
#endif
    if (fd < 0) { fprintf(stderr, "Cannot buffer stdin: %s\n", strerror(errno)); return 1; }
    std::vector<uint8_t> b(1 << 20); uint64_t total = 0;
    for (;;) {
        const ssize_t r = read(0, b.data(), b.size());
        if (r < 0) { if (errno == EINTR) continue; fprintf(stderr, "Cannot read stdin: %s\n", strerror(errno)); close(fd); return 1; }
        if (r == 0) break;
        for (ssize_t o = 0; o < r; ) { const ssize_t w = write(fd, b.data() + o, (size_t)(r - o));
            if (w <= 0) { fprintf(stderr, "Cannot buffer stdin: %s\n", strerror(errno)); close(fd); return 1; } o += w; }
        total += (uint64_t)r;
    }
    if (total == 0) { fprintf(stderr, "Empty input on stdin: nothing to read (no archive written)\n"); close(fd); return 1; }
    // MAC-STDIN-1 (2.6.7): back to the start of the buffer. Outside Linux the input becomes /dev/fd/N, and opening it is
    // dup() on macOS (and the BSDs): the new descriptor shares this one's offset, which stood at the end of the buffer -
    // the whole-file decoder (fopen + fread, the path of an unchunked literal stream) read nothing. On Linux
    // /proc/self/fd/N reopens the file at offset 0 and the rewind changes nothing. Claim head_cli_stdin_rewind.
    if (lseek(fd, 0, SEEK_SET) != 0) { fprintf(stderr, "Cannot rewind the stdin buffer: %s\n", strerror(errno)); close(fd); return 1; }
    snprintf(g_stdin_path, sizeof g_stdin_path, "/proc/self/fd/%d", fd);
#ifndef __linux__
    snprintf(g_stdin_path, sizeof g_stdin_path, "/dev/fd/%d", fd);
#endif
    in = g_stdin_path; return 0;
}
#endif
// `--out -`: the archive goes to stdout
static FILE* ax_cli_open_out(const char* out_path) { return strcmp(out_path, "-") ? fopen(out_path, "wb") : stdout; }
static int ax_cli_close_out(FILE* f, const char* out_path) {
    const bool bad = ferror(f) != 0; const int c = f == stdout ? fflush(f) : fclose(f);
    if (bad || c) { fprintf(stderr, "Cannot write: %s\n", out_path); return 1; } return 0; }
#include "ax_fast_glue.h"   // FAST profile (header version 3): levels 11..18, ax_fast_* (2.4.0)
#include "ax_cm.h"          // CM profile (header version 4): level 21, ax_cm_* (2.7.0, docs/CM-1.md)
#include "ax_bwt.h"         // BWT profile (header version 5): level 22, ax_bwt_* (2.8.0, docs/FORMAT_BWT.md; codec only with AX_BWT)
#include "ax_fastq.h"       // FASTQ record-block profile (header version 6): ax_fastq_* (FQPROF-1, docs/FORMAT_FASTQ.md)
#include "ax_dense.h"       // DENSE profile (header version 9): level 27, ax_dense_* (docs/FORMAT_DENSE.md; codec only with AX_BWT)
#include "ax_fast8.h"       // fast profile, header version 8: level 26, absolute-source commands + block digests (FASTP7-EMBED-1, docs/FORMAT_FAST.md 7)
static inline bool ax_fast8_level(int level) { return level == AX_FAST8_LEVEL; }
// level 26 in the CLI: src -> archive file
static int ax_cli_fast8_compress(const char* out_path, const uint8_t* src, size_t src_size, int threads) {
    const double t0 = now_sec(); int pol = 0;
    std::vector<uint8_t> arc(ax_fast8_bound(src_size));
    const int64_t total = ax_fast8_compress(src, src_size, threads, arc.data(), arc.size(), &pol);
    if (total < 0 || ax_oom()) { fprintf(stderr, "level 26: encode failed\n"); return 1; }
    const double t_enc = now_sec() - t0;
    FILE* fout = ax_cli_open_out(out_path); if (!fout) { fprintf(stderr, "Cannot write: %s\n", out_path); return 1; }
    fwrite(arc.data(), 1, (size_t)total, fout); if (ax_cli_close_out(fout, out_path)) return 1;
    fprintf(stderr, "  Profile:    fast, header version 8 (level 26: level 9 parse, absolute sources, drop policy %d, block digests), %u blocks of %u\n", pol, axf_rd32(arc.data() + 24), axf_rd32(arc.data() + 20));
    fprintf(stderr, "  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx\n", src_size, (long long)total, (double)src_size / (double)total);
    fprintf(stderr, "  Encode: %.2f MB/s  (%.3fs, %d threads)\n  XXH3:   %016llx\n", src_size / t_enc / 1e6, t_enc, threads, (unsigned long long)axf_rd64(arc.data() + 28));
    return 0;
}
// the fast profile in the CLI: src -> archive file; level 11..18
static int ax_cli_fast_compress(const char* in_path, const char* out_path, const uint8_t* src, size_t src_size, int threads, int level) {
    const double t0 = now_sec();
    std::vector<std::vector<uint8_t>> blocks; axf::Params P; uint32_t bs;
    if (!ax_fast_encode(src, src_size, ax_fast_level(level), threads, blocks, P, bs)) { fprintf(stderr, "bad level %d (fast level 10 needs a build with libsais, AX_BWT)\n", ax_level_internal(level)); return 1; }
    const double t_enc = now_sec() - t0;
    std::vector<uint8_t> arc(axf::archive_size(blocks));
    const int64_t total = ax_fast_assemble(blocks, P, bs, src, src_size, arc.data(), arc.size());
    if (total < 0) { fprintf(stderr, "assemble failed\n"); return 1; }
    FILE* fout = ax_cli_open_out(out_path); if (!fout) { fprintf(stderr, "Cannot write: %s\n", out_path); return 1; }
    fwrite(arc.data(), 1, (size_t)total, fout); if (ax_cli_close_out(fout, out_path)) return 1;
    uint64_t hv; memcpy(&hv, arc.data() + 28, 8);
    fprintf(stderr, "  Profile:    fast level %d (min match %u, %s parse), %zu blocks of %u\n", ax_fast_level(level), P.mm, P.p1 ? "PARSE-1 optimal" : P.p4 ? "distance-tier optimal" : P.optimal ? "optimal" : P.mm == 16 ? "sparse-probe" : "greedy/lazy", blocks.size(), bs);
    fprintf(stderr, "  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx\n", src_size, (long long)total, (double)src_size / (double)total);
    fprintf(stderr, "  Encode: %.2f MB/s  (%.3fs, %d threads)\n  XXH3:   %016llx\n", src_size / t_enc / 1e6, t_enc, threads, (unsigned long long)hv);
    return 0;
}
static bool g_cli_fastq = false;   // CLI --profile fastq (FQPROF-1): header version 6, ax_fastq_compress
static int do_compress(const char* in_path, const char* out_path, int threads, int level=2) {
#ifdef ACEAPEX_ENV_TUNING
    if (ax_getenv("AX_LINEMODEL") && atoi(ax_getenv("AX_LINEMODEL"))) return ax_cli_lm_compress(in_path, out_path, threads, level);
#endif
    double t_fread=now_sec();
#ifdef _WIN32
    FILE* fin_w=fopen(in_path,"rb");
    if(!fin_w){fprintf(stderr,"Cannot open: %s\n",in_path);return 1;}
    fseek(fin_w,0,SEEK_END); size_t src_size=(size_t)ftell(fin_w); fseek(fin_w,0,SEEK_SET);
    uint8_t* src=(uint8_t*)malloc(src_size);
    if(!src){fprintf(stderr,"malloc failed\n");fclose(fin_w);return 1;}
    if(fread(src,1,src_size,fin_w)!=src_size){fprintf(stderr,"Cannot read: %s\n",in_path);free(src);fclose(fin_w);return 1;}
    fclose(fin_w);
    bool src_is_mmap=false;
#else
    int fin_fd=open(in_path,O_RDONLY);
    if (fin_fd<0) { fprintf(stderr,"Cannot open: %s\n",in_path); return 1; }
    struct stat fin_st; fstat(fin_fd,&fin_st);
    size_t src_size=(size_t)fin_st.st_size;
    if (src_size == 0) {                               // empty input -> empty archive (one header)
        close(fin_fd); AetHeader eh; ax_empty_header(eh);
        FILE* fo=ax_cli_open_out(out_path); if(!fo){ fprintf(stderr,"Cannot write: %s\n",out_path); return 1; }
        fwrite(&eh,sizeof(eh),1,fo); if (ax_cli_close_out(fo,out_path)) return 1;
        fprintf(stderr,"[*] Compress: %s (0 bytes) -> empty archive, %zu bytes\n",in_path,sizeof(eh)); return 0; }
    uint8_t* src=(uint8_t*)mmap(nullptr,src_size,PROT_READ,MAP_SHARED|MAP_POPULATE,fin_fd,0);
    close(fin_fd);
    if (src==MAP_FAILED) { fprintf(stderr,"mmap failed\n"); return 1; }
    bool src_is_mmap=true;
#endif
    t_fread=now_sec()-t_fread;

    fprintf(stderr,"[*] Compress: %s (%.2f MB) threads=%d\n",in_path,src_size/1e6,threads);
    if (g_cli_fastq) {                                // FASTQ record-block profile (header version 6, FQPROF-1)
        const double t0 = now_sec(); std::vector<uint8_t> arc(aceapex_compress_bound(src_size));
        const int64_t total = ax_fastq_compress(src, src_size, arc.data(), arc.size(), threads); const double t_enc = now_sec() - t0;
        int rc = 1;
        if (total < 0) fprintf(stderr, "FASTQ encode failed (%lld)\n", (long long)total);
        else { FILE* fout = ax_cli_open_out(out_path);
            if (!fout) fprintf(stderr, "Cannot write: %s\n", out_path);
            else { fwrite(arc.data(), 1, (size_t)total, fout); rc = ax_cli_close_out(fout, out_path);
                uint32_t raw = 0; const uint32_t nb = axq::rd32(arc.data() + 24); const uint8_t* pay = arc.data() + 68 + 8 * (size_t)nb;
                for (uint32_t b = 0, po = 0; b < nb; b++) { if (pay[po] == 1) raw++; po += axq::rd32(arc.data() + 68 + 8 * (size_t)b + 4); }
                fprintf(stderr, "  Profile:    FASTQ, %u blocks (%u raw: not FASTQ records)%s\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx\n  Encode: %.2f MB/s  (%.3fs, %d threads)\n",
                        nb, raw, raw == nb ? " - the input is not FASTQ, no gain from this profile" : "", src_size, (long long)total, (double)src_size / (double)total, src_size / t_enc / 1e6, t_enc, threads); } }
#ifdef _WIN32
        free((void*)src);
#else
        if (src_is_mmap) munmap((void*)src, src_size); else free((void*)src);
#endif
        return rc;
    }
    if (ax_bwt_level(level)) {                        // BWT profile (header version 5, 2.8.0): blocks of 8 MiB on the pool
        const double t0 = now_sec(); std::vector<uint8_t> arc(ax_bwt_bound(src_size));
        const int64_t total = ax_bwt_compress(src, src_size, arc.data(), arc.size(), threads); const double t_enc = now_sec() - t0;
        int rc = 1;
        if (total < 0) fprintf(stderr, "BWT encode failed (%lld)%s\n", (long long)total, total == -2 ? " - this build has no BWT codec (AX_BWT) or the input is refused" : "");
        else { FILE* fout = ax_cli_open_out(out_path);
            if (!fout) fprintf(stderr, "Cannot write: %s\n", out_path);
            else { fwrite(arc.data(), 1, (size_t)total, fout); rc = ax_cli_close_out(fout, out_path);
                fprintf(stderr, "  Profile:    BWT, blocks of %u\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs, %d threads)\n",
                        axb::rd32(arc.data() + 20), src_size, (long long)total, (double)src_size / (double)total, total * 8.0 / src_size, src_size / t_enc / 1e6, t_enc, threads); } }
#ifdef _WIN32
        free((void*)src);
#else
        if (src_is_mmap) munmap((void*)src, src_size); else free((void*)src);
#endif
        return rc;
    }
    if (ax_dense_level(level)) {                         // DENSE profile (header version 9): blocks of 16 MiB on the pool
        const double t0 = now_sec(); std::vector<uint8_t> arc(ax_dense_bound(src_size));
        const int64_t total = ax_dense_compress(src, src_size, arc.data(), arc.size(), threads); const double t_enc = now_sec() - t0;
        int rc = 1;
        if (total < 0) fprintf(stderr, "DENSE encode failed (%lld)%s\n", (long long)total, total == -2 ? " - this build has no DENSE codec (AX_BWT)" : "");
        else { FILE* fout = ax_cli_open_out(out_path);
            if (!fout) fprintf(stderr, "Cannot write: %s\n", out_path);
            else { fwrite(arc.data(), 1, (size_t)total, fout); rc = ax_cli_close_out(fout, out_path);
                fprintf(stderr, "  Profile:    DENSE, blocks of %u\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs, %d threads)\n",
                        axd::rd32(arc.data() + 20), src_size, (long long)total, (double)src_size / (double)total, total * 8.0 / src_size, src_size / t_enc / 1e6, t_enc, threads); } }
#ifdef _WIN32
        free((void*)src);
#else
        if (src_is_mmap) munmap((void*)src, src_size); else free((void*)src);
#endif
        return rc;
    }
    if (ax_cm_level(level)) {                         // CM profile (header version 4, 2.7.0): blocks of 8 MiB on the pool
        const double t0 = now_sec(); std::vector<uint8_t> arc(ax_cm_bound(src_size));
        const int64_t total = ax_cm_compress(src, src_size, arc.data(), arc.size(), threads, level); const double t_enc = now_sec() - t0;
        int rc = 1;
        if (total < 0) fprintf(stderr, "CM encode failed (%lld)\n", (long long)total);
        else { FILE* fout = ax_cli_open_out(out_path);
            if (!fout) fprintf(stderr, "Cannot write: %s\n", out_path);
            else { fwrite(arc.data(), 1, (size_t)total, fout); rc = ax_cli_close_out(fout, out_path);
                fprintf(stderr, "  Profile:    CM model v%u (%s), blocks of %u\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs, %d threads)\n",
                        (unsigned)axc::write_model_for(level)->version, axc::write_model_for(level)->snapshot, axc::rd32(arc.data() + 20), src_size, (long long)total, (double)src_size / (double)total, total * 8.0 / src_size, src_size / t_enc / 1e6, t_enc, threads); } }
#ifdef _WIN32
        free((void*)src);
#else
        if (src_is_mmap) munmap((void*)src, src_size); else free((void*)src);
#endif
        return rc;
    }
    if (ax_fast_level(level) || ax_fast8_level(level)) {
        const int rc = ax_fast8_level(level) ? ax_cli_fast8_compress(out_path, src, src_size, threads) : ax_cli_fast_compress(in_path, out_path, src, src_size, threads, level);
#ifdef _WIN32
        free((void*)src);
#else
        if (src_is_mmap) munmap((void*)src, src_size); else free((void*)src);
#endif
        return rc;
    }
    double t_total_c=now_sec();

    std::vector<BlockOffsets> boffs;
    uint8_t *raw_lit,*raw_off,*raw_len,*raw_cmd;
    size_t total_lit,total_off,total_len,total_cmd,num_blocks;
    double t0=now_sec();
    encode_file(src,src_size,threads,level,boffs,
                raw_lit,total_lit,raw_off,total_off,
                raw_len,total_len,raw_cmd,total_cmd,
                num_blocks);
    double enc_time=now_sec()-t0;
 
    size_t zlit_sz,zoff_sz,zlen_sz,zcmd_sz;
    uint8_t *zlit,*zoff,*zlen,*zcmd;
    double t_lz=enc_time;
    double t1=now_sec();
    zlit=lit_compress(raw_lit,total_lit,zlit_sz);
    double t_lit=now_sec()-t1;
    double t2=now_sec();
    entropy_encode(raw_lit,total_lit,raw_off,total_off,raw_len,total_len,raw_cmd,total_cmd,
                   zlit,zlit_sz,zoff,zoff_sz,zlen,zlen_sz,zcmd,zcmd_sz);
    double t_fse=now_sec()-t2;
 
    size_t total_z=zlit_sz+zoff_sz+zlen_sz+zcmd_sz;
 
    AetHeader hdr;
    memcpy(hdr.magic,"ACEPX2\0\0",8);
    hdr.version=2; hdr.orig_size=(uint64_t)src_size;
    hdr.block_size=(uint32_t)g_block_size; hdr.num_blocks=(uint32_t)num_blocks;
    double t_sha256=now_sec();
    uint64_t hv=OUR_CHECKSUM(src,src_size);
    memcpy(hdr.xxhash,&hv,8);
    t_sha256=now_sec()-t_sha256;
    char sha_hex[17];
    uint64_t hv2; memcpy(&hv2,hdr.xxhash,8);
    sprintf(sha_hex,"%016llx",(unsigned long long)hv2);
    hdr.zlit_sz=zlit_sz; hdr.zoff_sz=zoff_sz;
    hdr.zlen_sz=zlen_sz; hdr.zcmd_sz=zcmd_sz;
 
    FILE* fout=ax_cli_open_out(out_path);
    if (!fout) { fprintf(stderr,"Cannot write: %s\n",out_path); return 1; }
    fwrite(&hdr,sizeof(hdr),1,fout);
    fwrite(boffs.data(),sizeof(BlockOffsets),num_blocks,fout);
    fwrite(zlit,1,zlit_sz,fout); fwrite(zoff,1,zoff_sz,fout);
    fwrite(zlen,1,zlen_sz,fout); fwrite(zcmd,1,zcmd_sz,fout);
    if (ax_cli_close_out(fout,out_path)) return 1;
    fprintf(stderr,"  Original:   %14zu bytes\n",src_size);
    fprintf(stderr,"  Compressed: %14zu bytes\n",total_z);
    fprintf(stderr,"  Ratio:  %.5fx\n",(double)src_size/total_z);
    double t3=now_sec();
    (void)(t3-t_total_c-t_lz-t_lit-t_fse);
    double real_enc=now_sec()-t_total_c;
    fprintf(stderr,"  Phase LZ77:    %.3fs\n",t_lz);
    fprintf(stderr,"  Phase lit/zstd:%.3fs\n",t_lit);
    fprintf(stderr,"  Phase FSE:     %.3fs\n",t_fse);
    fprintf(stderr,"  Phase fread:   %.3fs\n",t_fread);
    fprintf(stderr,"  Phase sha256:  %.3fs\n",t_sha256);
    fprintf(stderr,"  Phase other:   %.3fs\n",real_enc-t_lz-t_lit-t_fse-t_fread-t_sha256);
    fprintf(stderr,"  Encode: %.2f MB/s  (%.3fs)\n",src_size/real_enc/1e6,real_enc);
    fprintf(stderr,"  XXH3:   %s\n",sha_hex);
 
    #ifdef _WIN32
    free((void*)src);
#else
    if(src_is_mmap) munmap((void*)src,src_size); else free((void*)src);
#endif
    free(raw_lit); free(raw_off); free(raw_len); free(raw_cmd);
    free(zlit); free(zoff); free(zlen); free(zcmd);
    return 0;
}
 
// `aceapex d --in f.aet --out -` (or -c): the streaming decoder (aceapex_decompress_stream) into stdout, XXH3 checked
#include <fcntl.h>
// Positional read for the CLI's streaming paths. POSIX pread; on Windows (MinGW has no pread) ReadFile with an
// OVERLAPPED offset on the descriptor's handle, which reads at the offset without moving a shared file pointer
// (lzbench #355: the MinGW jobs failed on pread). Files are opened with O_BINARY there (no CRLF translation).
#ifndef O_BINARY
#define O_BINARY 0
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
static int64_t ax_pread(int fd, void* buf, size_t n, uint64_t off) {
    HANDLE h = (HANDLE)_get_osfhandle(fd); if (h == INVALID_HANDLE_VALUE) return -1;
    if (n > 0x7fffffffu) n = 0x7fffffffu;
    OVERLAPPED o; memset(&o, 0, sizeof o); o.Offset = (DWORD)off; o.OffsetHigh = (DWORD)(off >> 32);
    DWORD got = 0;
    if (!ReadFile(h, buf, (DWORD)n, &got, &o)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
    return (int64_t)got;
}
#else
static inline int64_t ax_pread(int fd, void* buf, size_t n, uint64_t off) { return (int64_t)pread(fd, buf, n, (off_t)off); }
#endif
static int64_t ax_cli_pread(void* c, uint64_t off, void* b, size_t n) { return ax_pread(*(int*)c, b, n, off); }
static int ax_cli_write(void* c, const void* b, size_t n) { const uint8_t* p = (const uint8_t*)b;
    while (n) { const ssize_t w = write(*(int*)c, p, n); if (w <= 0) return 1; p += w; n -= (size_t)w; } return 0; }
static int do_decompress(const char* in_path, const char* out_path, int threads);
// --max-out N (2.7.1, LZ-TINY-1; default: no limit): `d` refuses an archive whose declared original (the header's
// orig_size, offset 12 in every profile) is above N bytes before anything is allocated or written. The size is the
// archive's own claim: 64 bytes of block table can declare 64 MiB.
static uint64_t g_max_out = 0;
static bool g_out_regular = false;   // set by ax_cli_decompress_file: out_path is our temporary regular file
static bool ax_cli_out_ok(uint64_t orig) {
    if (!g_max_out || orig <= g_max_out) return true;
    fprintf(stderr, "Declared size %llu B above --max-out %llu B: not decoded\n", (unsigned long long)orig, (unsigned long long)g_max_out);
    return false; }
static int do_decompress_stream(const char* in_path, int threads) {
    int fd = open(in_path, O_RDONLY | O_BINARY); if (fd < 0) { fprintf(stderr, "Cannot open: %s\n", in_path); return 1; }
    if (g_max_out) { uint8_t h[20]; uint64_t o = 0;
        if (ax_pread(fd, h, sizeof h, 0) == (ssize_t)sizeof h && !memcmp(h, "ACEPX2\0\0", 8)) memcpy(&o, h + 12, 8);
        if (!ax_cli_out_ok(o)) { close(fd); return 1; } }
#ifdef ACEAPEX_ENV_TUNING
    { char m[8] = {0}; if (ax_pread(fd, m, 8, 0) == 8 && !memcmp(m, "AXLINE01", 8)) { close(fd); return ax_cli_lm_decompress(in_path, "-", threads); } }
#endif
    {   // a literal stream without the chunked layout (text in the default profile; DNA archives above ~4 GiB of
        // literals written before 2.3) is not streamed: the whole-file decoder writes to stdout
        AetHeader h; uint64_t w = 0;
        if (ax_pread(fd, &h, sizeof h, 0) == (ssize_t)sizeof h && !memcmp(h.magic, "ACEPX2\0\0", 8) && axf_le32(h.version) == 2 && h.num_blocks && h.zlit_sz >= 8 &&
            ax_pread(fd, &w, 8, sizeof h + (uint64_t)h.num_blocks * sizeof(BlockOffsets)) == 8 && !(((w >> 62) & 1) && ((w >> 61) & 1))) {
            close(fd); fprintf(stderr, "  literal stream not chunked: whole-file decode to stdout (memory = archive + output)\n");
            return do_decompress(in_path, "/dev/stdout", threads); } }
    int out = 1; const double t0 = now_sec();
    const int64_t n = aceapex_decompress_stream(ax_cli_pread, &fd, ax_cli_write, &out, threads, ACEAPEX_STREAM_VERIFY);
    close(fd);
    if (n < 0) { fprintf(stderr, "Stream decode failed (%lld): %s\n", (long long)n, n == ACEAPEX_ERR_DATA ? "corrupt archive, hash mismatch or a literal layout the stream decoder does not take (use --out <file>)" : "write error"); return 1; }
    fprintf(stderr, "  Stream: %lld bytes to stdout in %.3f s (%.2f GB/s), hash OK\n", (long long)n, now_sec() - t0, (double)n / (now_sec() - t0) / 1e9);
    return 0;
}
static int do_decompress(const char* in_path, const char* out_path, int threads=8);
// `d --out FILE` (FREEZE-4): the original goes to a temporary file next to FILE and is renamed to FILE only when the
// decode succeeded and its XXH3 matches the header (every do_decompress path returns 0 only then); otherwise the
// temporary file is removed, FILE is not created (an existing FILE is left as it was) and the exit status is 1. A FILE
// that exists and is not a regular file (/dev/null, a FIFO, /dev/stdout) is written directly, as before.
#if !defined(ACEAPEX_NO_MAIN) || defined(ACEAPEX_CLI)
static int ax_cli_decompress_file(const char* in_path, const char* out_path, int threads) {
#ifndef _WIN32
    struct stat st;
    if (::stat(out_path, &st) == 0 && !S_ISREG(st.st_mode)) return do_decompress(in_path, out_path, threads);
    const long pid = (long)getpid();
#else
    const long pid = (long)_getpid();
#endif
    char tmp[4096];
    if (snprintf(tmp, sizeof tmp, "%s.aceapex-tmp.%ld", out_path, pid) >= (int)sizeof tmp) { fprintf(stderr,"Output path too long: %s\n",out_path); return 1; }
    g_out_regular = true; const int rc = do_decompress(in_path, tmp, threads); g_out_regular = false;
    if (rc == 0) {
#ifdef _WIN32
        remove(out_path);                                    // rename() does not replace an existing file there
#endif
        if (rename(tmp, out_path) == 0) return 0;
        fprintf(stderr,"Cannot rename %s to %s: %s\n", tmp, out_path, strerror(errno));
    }
    remove(tmp);
    fprintf(stderr,"  %s not written (decode failed or XXH3 mismatch)\n", out_path);
    return 1;
}
#endif
// ---- file -> file at several threads (CLI-MT-1, 2.8.x) ---------------------------------------------------------------
// The archive is mapped read-only instead of read by one fread (a copy on one thread before the decode starts). With 2 or
// more decode threads the original is decoded straight into a shared mapping of the output file (the temporary file of
// ax_cli_decompress_file): the page-cache pages are filled by the decode threads in parallel, no buffer and no fwrite on one
// thread after it. pwrite of block ranges from the threads was measured first and does not scale: tmpfs and ext4 serialise
// buffered writes to one file on the inode lock (ace-core 09.12: 212 MB from 1/4/16 threads 56/57/63 ms on tmpfs, against
// 116/39/26 ms through a shared mapping; yasha-context ACEAPEX/climt/). One thread keeps malloc + fwrite (a 4-KiB fault per
// page of a fresh shared mapping costs more than the copy). The space is reserved with posix_fallocate before the mapping is
// touched, so a full disk is an error code, not a SIGBUS; any failure (no space, a file-size limit, a filesystem without
// fallocate, Windows, an output that is not a regular file) falls back to malloc + fwrite with its checks (CLI-WRITE-1).
// The file is still renamed into place only after the XXH3 of the mapped bytes matched the header.
struct AxInMap { const uint8_t* p = nullptr; size_t n = 0; void* map = nullptr; uint8_t* heap = nullptr; };
// the whole input file: mapped when possible, else (unless map_only) read into a heap buffer; false when it cannot be read
static bool ax_in_load(const char* path, AxInMap& m, bool map_only = false) {
#ifndef _WIN32
    { int fd = open(path, O_RDONLY | O_BINARY); struct stat st;
      if (fd >= 0 && fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
          void* q = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
          if (q != MAP_FAILED) { close(fd); m.map = q; m.p = (const uint8_t*)q; m.n = (size_t)st.st_size; return true; } }
      if (fd >= 0) close(fd); }
#endif
    if (map_only) return false;
    FILE* f = fopen(path, "rb"); if (!f) return false;
    fseek(f, 0, SEEK_END); const long fsz = ftell(f); fseek(f, 0, SEEK_SET);
    if (fsz < 0) { fclose(f); return false; }
    m.heap = (uint8_t*)malloc(fsz ? (size_t)fsz : 1); m.n = (size_t)fsz;
    const bool ok = m.heap && fread(m.heap, 1, m.n, f) == m.n; fclose(f);
    if (!ok) { free(m.heap); m.heap = nullptr; return false; }
    m.p = m.heap; return true;
}
static void ax_in_free(AxInMap& m) {
#ifndef _WIN32
    if (m.map) munmap(m.map, m.n);
#endif
    free(m.heap); m = AxInMap();
}
// the output: a shared mapping of out_path (T >= 2, a regular temporary file, space reserved) or nullptr (use a buffer + fwrite).
// Space: posix_fallocate, except on tmpfs, where it allocates and zeroes every page on one thread (212 MB: 42 ms on ace-core,
// most of the gain; ext4 0.1 ms) - there ftruncate only. While the mapping is in use a SIGBUS (tmpfs full under the decode,
// the archive file truncated under its mapping) ends the process with a message, the temporary file removed and exit 1
// (async-signal-safe: write, unlink, _exit) - an error code, never a renamed partial file.
struct AxOutMap { uint8_t* p = nullptr; size_t n = 0; int fd = -1; };
#if defined(__linux__)   /* posix_fallocate, fstatfs; macOS and Windows keep the buffer + fwrite path */
static char g_map_tmp[4096];
static struct sigaction g_map_old_bus;
static void ax_map_sigbus(int) {
    static const char m[] = "aceapex: SIGBUS while writing the mapped output (no space on the target, or the archive changed): not written\n";
    if (write(2, m, sizeof m - 1) < 0) {}
    if (g_map_tmp[0]) unlink(g_map_tmp);
    _exit(1);
}
#endif
static uint8_t* ax_out_map(const char* path, size_t n, int T, AxOutMap& o) {
#if defined(__linux__)   /* posix_fallocate, fstatfs; macOS and Windows keep the buffer + fwrite path */
    if (T < 2 || n == 0 || !g_out_regular || ax_getenv("ACEAPEX_NO_OUT_MAP") || strlen(path) >= sizeof g_map_tmp) return nullptr;
    const int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_BINARY, 0644); if (fd < 0) return nullptr;
    bool tmpfs = false;
#if defined(__linux__)
    { struct statfs sf; tmpfs = fstatfs(fd, &sf) == 0 && (unsigned long)sf.f_type == 0x01021994UL; }   // TMPFS_MAGIC
#endif
    if (tmpfs ? ftruncate(fd, (off_t)n) != 0 : posix_fallocate(fd, 0, (off_t)n) != 0) { if (ftruncate(fd, 0) != 0) {} close(fd); return nullptr; }
    void* q = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (q == MAP_FAILED) { if (ftruncate(fd, 0) != 0) {} close(fd); return nullptr; }
    memcpy(g_map_tmp, path, strlen(path) + 1);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = ax_map_sigbus; sigemptyset(&sa.sa_mask); sigaction(SIGBUS, &sa, &g_map_old_bus);
    o.p = (uint8_t*)q; o.n = n; o.fd = fd; return o.p;
#else
    (void)path; (void)n; (void)T; (void)o; return nullptr;
#endif
}
// unmap and close; false when the close reports an error (the caller then fails the decode)
static bool ax_out_unmap(AxOutMap& o) {
#if defined(__linux__)   /* posix_fallocate, fstatfs; macOS and Windows keep the buffer + fwrite path */
    bool ok = true;
    if (o.p && munmap(o.p, o.n) != 0) ok = false;
    if (o.fd >= 0 && close(o.fd) != 0) ok = false;
    if (o.p) { sigaction(SIGBUS, &g_map_old_bus, nullptr); g_map_tmp[0] = 0; }
    o = AxOutMap(); return ok;
#else
    (void)o; return true;
#endif
}
static int do_decompress(const char* in_path, const char* out_path, int threads) {
    g_dec_err=0;
    double t_wall=now_sec();
    FILE* fin=fopen(in_path,"rb");
    if (!fin) { fprintf(stderr,"Cannot open: %s\n",in_path); return 1; }
    AetHeader hdr;
    if (fread(&hdr,sizeof(hdr),1,fin)!=1) { fprintf(stderr,"Cannot read: %s (shorter than the header)\n",in_path); fclose(fin); return 1; }
#ifdef ACEAPEX_ENV_TUNING
    if (!memcmp(hdr.magic, "AXLINE01", 8)) { fclose(fin); return ax_cli_lm_decompress(in_path, out_path, threads); }
#endif
    if (memcmp(hdr.magic,"ACEPX2\0\0",8)!=0) { fprintf(stderr,"Bad magic\n"); return 1; }
    // Версия писалась с первого дня и не проверялась ни разу. Архив, созданный
    // более новым кодером, старый декодер читал как валидный и выдавал мусор:
    // при интерпретации новых битов orig_size получалось 3.4 эксабайта.
    if (axf_is_v3((const uint8_t*)&hdr, sizeof hdr)) {   // FAST profile (2.4.0): the archive mapped, blocks on the pool
        fprintf(stderr,"[*] Decompress: %s -> %s (fast profile)\n",in_path,out_path);
        fclose(fin);
        AxInMap in; if (!ax_in_load(in_path, in) || in.n < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); ax_in_free(in); return 1; }
        axf_arc_t a; if (axf_open(in.p, in.n, &a) != 0) { fprintf(stderr,"Corrupt archive (header or block table)\n"); ax_in_free(in); return 1; }
        if (!ax_cli_out_ok(a.orig)) { ax_in_free(in); return 1; }
        const int T = ax_decode_budget(threads, a.orig);
        AxOutMap om; uint8_t* const mapped = ax_out_map(out_path, (size_t)a.orig, T, om);   // CLI-MT-1: decode into the file
        uint8_t* dst = mapped ? mapped : ax_big_malloc((size_t)a.orig); if (!dst) { ax_in_free(in); return 1; }
        const double t0 = now_sec(); const bool ok_dec = ax_fast_decode_blocks(a, 0, a.nb, dst, T); const double dec_time = now_sec() - t0;
        const uint64_t dv = OUR_CHECKSUM(dst, (size_t)a.orig), hv3 = axf_rd64(hdr.xxhash); bool ok = ok_dec && dv == hv3;
        ax_in_free(in);
        if (mapped) { if (!ax_out_unmap(om) && ok) { fprintf(stderr,"Cannot write: %s\n",out_path); ok = false; } }
        // 2.7.1: only a decoded, checked original. 2.8.x (CLI-WRITE-1): a failed open, short write or failed close is an error
        // (exit 1, the temporary file removed by ax_cli_decompress_file) - until 2.8.0 it was ignored: exit 0 and, on a full
        // disk, a truncated FILE renamed into place
        else if (ok) { FILE* fout = fopen(out_path, "wb"); bool wok = fout && fwrite(dst, 1, (size_t)a.orig, fout) == (size_t)a.orig;
                  if (fout && fclose(fout) != 0) wok = false;
                  if (!wok) { fprintf(stderr,"Cannot write: %s\n",out_path); ok = false; } }
        fprintf(stderr,"  Profile: fast (min match %u), %u blocks of %u, %d threads%s\n  Decode: %.2f MB/s  (%.3fs, algorithmic)\n  Decode wall: %.2f MB/s  (%.3fs, wall clock)\n",
                a.mm, a.nb, a.bs, T, mapped ? ", into the mapped file" : "", a.orig / dec_time / 1e6, dec_time, a.orig / (now_sec() - t_wall) / 1e6, now_sec() - t_wall);
        if (!ok_dec) fprintf(stderr,"  Status: ❌ DECODE ERROR (corrupt block)\n"); else if (dv != hv3) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
        if (!mapped) free(dst);
        return ok ? 0 : 1;
    }
    if (axf_is_v8((const uint8_t*)&hdr, sizeof hdr)) {   // fast profile, header version 8 (FASTP7-EMBED-1): as version 3; every block checked against its digest
        fprintf(stderr,"[*] Decompress: %s -> %s (fast profile, header version 8)\n",in_path,out_path);
        fclose(fin);
        AxInMap in; if (!ax_in_load(in_path, in) || in.n < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); ax_in_free(in); return 1; }
        axf8_arc_t a; if (axf8_open(in.p, in.n, &a) != 0) { fprintf(stderr,"Corrupt archive (header or block tables)\n"); ax_in_free(in); return 1; }
        if (!ax_cli_out_ok(a.orig)) { ax_in_free(in); return 1; }
        const int T = ax_decode_budget(threads, a.orig);
        AxOutMap om; uint8_t* const mapped = ax_out_map(out_path, (size_t)a.orig, T, om);
        uint8_t* dst = mapped ? mapped : ax_big_malloc((size_t)a.orig); if (!dst) { ax_in_free(in); return 1; }
        const double t0 = now_sec(); bool ok = ax_fast8_decode_blocks(a, 0, a.nb, dst, T, true); const double dec_time = now_sec() - t0;
        const bool ok_dec = ok; const uint32_t nb8 = a.nb, bs8 = a.bs; const uint64_t orig8 = a.orig;
        ax_in_free(in);
        if (mapped) { if (!ax_out_unmap(om) && ok) { fprintf(stderr,"Cannot write: %s\n",out_path); ok = false; } }
        else if (ok) { FILE* fout = fopen(out_path, "wb"); bool wok = fout && fwrite(dst, 1, (size_t)orig8, fout) == (size_t)orig8;
                  if (fout && fclose(fout) != 0) wok = false;
                  if (!wok) { fprintf(stderr,"Cannot write: %s\n",out_path); ok = false; } }
        fprintf(stderr,"  Profile: fast, header version 8, %u blocks of %u, %d threads%s, block digests checked\n  Decode: %.2f MB/s  (%.3fs, algorithmic, digests included)\n  Decode wall: %.2f MB/s  (%.3fs, wall clock)\n",
                nb8, bs8, T, mapped ? ", into the mapped file" : "", orig8 / dec_time / 1e6, dec_time, orig8 / (now_sec() - t_wall) / 1e6, now_sec() - t_wall);
        if (!ok_dec) fprintf(stderr,"  Status: ❌ DECODE ERROR (corrupt block or block digest mismatch)\n");
        if (!mapped) free(dst);
        return ok ? 0 : 1;
    }
    if (axq::is_v6((const uint8_t*)&hdr, sizeof hdr)) {   // FASTQ profile (FQPROF-1, header version 6): the whole file in memory, blocks on
        // the pool, then the XXH3 of the original. 2.11 candidate gate: until this branch the CLI refused its own FASTQ archives
        // ("Unsupported format version 6") - the library, region and stream paths already read them
        fprintf(stderr,"[*] Decompress: %s -> %s (FASTQ profile)\n",in_path,out_path);
        fseek(fin, 0, SEEK_END); const long fsz = ftell(fin); fseek(fin, 0, SEEK_SET);
        if (fsz < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        const size_t ssz = (size_t)fsz; std::vector<uint8_t> arc(ssz);
        if (fread(arc.data(), 1, ssz, fin) != ssz) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        fclose(fin);
        axq::Arc a; if (axq::open(arc.data(), ssz, a) != 0) { fprintf(stderr,"Corrupt archive (header or block table)\n"); return 1; }
        if (!ax_cli_out_ok(a.orig)) return 1;
        uint8_t* dst = ax_big_malloc((size_t)a.orig); if (!dst) return 1;
        const int T = ax_decode_budget(threads, a.orig);
        const double t0 = now_sec(); const int dr = ax_fastq_decode_blocks(a, 0, a.nb, dst, T); const double dec_time = now_sec() - t0;
        const bool ok = dr == 0 && OUR_CHECKSUM(dst, (size_t)a.orig) == a.xxh;
        if (ok) { FILE* fout = fopen(out_path, "wb"); if (!fout || fwrite(dst, 1, (size_t)a.orig, fout) != (size_t)a.orig) { fprintf(stderr,"Cannot write: %s\n",out_path); if (fout) fclose(fout); free(dst); return 1; } if (fclose(fout)) { free(dst); return 1; } }
        fprintf(stderr,"  Profile: FASTQ, %u blocks, %d threads\n  Decode: %.2f MB/s  (%.3fs)\n", a.nb, T, a.orig / dec_time / 1e6, dec_time);
        if (dr) fprintf(stderr,"  Status: ❌ DECODE ERROR (%s)\n", dr == -3 ? "out of memory" : "corrupt block"); else if (!ok) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
        free(dst); return ok ? 0 : 1;
    }
    if (axb::is_bwt((const uint8_t*)&hdr, sizeof hdr)) {   // BWT profile (2.8.0; version 7: BWT-TAR-1): the whole file in memory, blocks on the pool
        fprintf(stderr,"[*] Decompress: %s -> %s (BWT profile)\n",in_path,out_path);
        fseek(fin, 0, SEEK_END); const long fsz = ftell(fin); fseek(fin, 0, SEEK_SET);
        if (fsz < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        const size_t ssz = (size_t)fsz; std::vector<uint8_t> arc(ssz);
        if (fread(arc.data(), 1, ssz, fin) != ssz) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        fclose(fin);
        axb::Arc a; if (axb::open(arc.data(), ssz, a) != 0) { fprintf(stderr,"Corrupt archive (header, block table or memory over the limit), or this build has no BWT codec\n"); return 1; }
        if (!ax_cli_out_ok(a.orig)) return 1;
        uint8_t* dst = ax_big_malloc((size_t)a.orig); if (!dst) return 1;
        const int T = ax_decode_budget(threads, a.orig);
        const double t0 = now_sec(); const int dr = ax_bwt_decode_blocks(a, 0, a.nb, dst, T); const double dec_time = now_sec() - t0;
        const bool ok = dr == 0 && OUR_CHECKSUM(dst, (size_t)a.orig) == a.xxh;
        if (ok) { FILE* fout = fopen(out_path, "wb"); if (!fout || fwrite(dst, 1, (size_t)a.orig, fout) != (size_t)a.orig) { fprintf(stderr,"Cannot write: %s\n",out_path); if (fout) fclose(fout); free(dst); return 1; } if (fclose(fout)) { free(dst); return 1; } }
        fprintf(stderr,"  Profile: BWT (version %u), %u blocks of %s%u, %d threads\n  Decode: %.2f MB/s  (%.3fs)\n", a.ver, a.nb, a.ver == axb::VERSION7 ? "up to " : "", a.bs, T, a.orig / dec_time / 1e6, dec_time);
        if (dr) fprintf(stderr,"  Status: ❌ DECODE ERROR (%s)\n", dr == -3 ? "out of memory" : "corrupt block"); else if (!ok) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
        free(dst); return ok ? 0 : 1;
    }
    if (axd::is_v9((const uint8_t*)&hdr, sizeof hdr)) {   // DENSE profile (header version 9): the whole file in memory, blocks on the pool
        fprintf(stderr,"[*] Decompress: %s -> %s (DENSE profile)\n",in_path,out_path);
        fseek(fin, 0, SEEK_END); const long fsz = ftell(fin); fseek(fin, 0, SEEK_SET);
        if (fsz < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        const size_t ssz = (size_t)fsz; std::vector<uint8_t> arc(ssz);
        if (fread(arc.data(), 1, ssz, fin) != ssz) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        fclose(fin);
        axd::Arc a; if (axd::open(arc.data(), ssz, a) != 0) { fprintf(stderr,"Corrupt archive (header, block table or memory over the limit), or this build has no DENSE codec\n"); return 1; }
        if (!ax_cli_out_ok(a.orig)) return 1;
        uint8_t* dst = ax_big_malloc((size_t)a.orig); if (!dst) return 1;
        const int T = ax_decode_budget(threads, a.orig);
        const double t0 = now_sec(); const int dr = ax_dense_decode_blocks(a, 0, a.nb, dst, T); const double dec_time = now_sec() - t0;
        const bool ok = dr == 0 && OUR_CHECKSUM(dst, (size_t)a.orig) == a.xxh;
        if (ok) { FILE* fout = fopen(out_path, "wb"); if (!fout || fwrite(dst, 1, (size_t)a.orig, fout) != (size_t)a.orig) { fprintf(stderr,"Cannot write: %s\n",out_path); if (fout) fclose(fout); free(dst); return 1; } if (fclose(fout)) { free(dst); return 1; } }
        fprintf(stderr,"  Profile: DENSE, %u blocks of up to %u, %d threads\n  Decode: %.2f MB/s  (%.3fs)\n", a.nb, a.bs, T, a.orig / dec_time / 1e6, dec_time);
        if (dr) fprintf(stderr,"  Status: ❌ DECODE ERROR (%s)\n", dr == -3 ? "out of memory" : "corrupt block"); else if (!ok) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
        free(dst); return ok ? 0 : 1;
    }
    if (axc::is_v4((const uint8_t*)&hdr, sizeof hdr)) {   // CM profile (2.7.0): the whole file in memory, blocks on the pool
        fprintf(stderr,"[*] Decompress: %s -> %s (CM profile)\n",in_path,out_path);
        fseek(fin, 0, SEEK_END); const long fsz = ftell(fin); fseek(fin, 0, SEEK_SET);
        if (fsz < 68) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        const size_t ssz = (size_t)fsz; std::vector<uint8_t> arc(ssz);
        if (fread(arc.data(), 1, ssz, fin) != ssz) { fprintf(stderr,"Cannot read: %s\n",in_path); fclose(fin); return 1; }
        fclose(fin);
        axc::Arc a; if (axc::open(arc.data(), ssz, a) != 0) { fprintf(stderr,"Corrupt archive (header, block table or model memory over the limit)\n"); return 1; }
        if (!ax_cli_out_ok(a.orig)) return 1;
        uint8_t* dst = ax_big_malloc((size_t)a.orig); if (!dst) return 1;
        const int T = ax_decode_budget(threads, a.orig);
        const double t0 = now_sec(); const int dr = ax_cm_decode_blocks(a, 0, a.nb, dst, T); const double dec_time = now_sec() - t0;
        const bool ok = dr == 0 && OUR_CHECKSUM(dst, (size_t)a.orig) == a.xxh;
        if (ok) { FILE* fout = fopen(out_path, "wb"); if (!fout || fwrite(dst, 1, (size_t)a.orig, fout) != (size_t)a.orig) { fprintf(stderr,"Cannot write: %s\n",out_path); if (fout) fclose(fout); free(dst); return 1; } if (fclose(fout)) { free(dst); return 1; } }
        fprintf(stderr,"  Profile: CM model v%u, %u blocks of %u, %d threads\n  Decode: %.2f MB/s  (%.3fs)\n", (unsigned)a.md->version, a.nb, a.bs, T, a.orig / dec_time / 1e6, dec_time);
        if (dr) fprintf(stderr,"  Status: ❌ DECODE ERROR (%s)\n", dr == -3 ? "out of memory" : "corrupt block"); else if (!ok) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
        free(dst); return ok ? 0 : 1;
    }
    if (axf_le32(hdr.version) != 2) {
        fprintf(stderr,"Unsupported format version %u (this build reads 2 to 9)\n", axf_le32(hdr.version));
        return 1;
    }
    fprintf(stderr,"[*] Decompress: %s -> %s\n",in_path,out_path);

    { // archive-level sanity before we trust any offset from the file
      fseek(fin,0,SEEK_END); long fsz=ftell(fin); fseek(fin,sizeof(hdr),SEEK_SET);
      if (fsz < 0 || !ax_header_ok(hdr,(uint64_t)fsz)) {
          fprintf(stderr,"Corrupt archive (header)\n"); fclose(fin); return 1; }
      if (!ax_cli_out_ok(hdr.orig_size)) { fclose(fin); return 1; } }
    if (hdr.num_blocks == 0) {                        // empty archive: one header, no blocks
        fclose(fin); FILE* fo=fopen(out_path,"wb"); if(!fo){ fprintf(stderr,"Cannot write: %s\n",out_path); return 1; }
        fclose(fo); const uint64_t dv=OUR_CHECKSUM(nullptr,0), hv3=axf_rd64(hdr.xxhash);
        fprintf(stderr,"  Empty archive: 0 bytes written, %s\n", dv==hv3?"hash OK":"HASH MISMATCH"); return dv==hv3?0:1; }

    uint32_t nb=hdr.num_blocks;
    std::vector<BlockOffsets> boffs(nb);
    if (fread(boffs.data(),sizeof(BlockOffsets),nb,fin)!=nb) { fprintf(stderr,"Cannot read: %s (block table)\n",in_path); fclose(fin); return 1; }
 
    // CLI-MT-1: the four streams point into the mapped archive (no fread copy) when the file maps; else read as before
    uint8_t *zlit=nullptr, *zoff=nullptr, *zlen=nullptr, *zcmd=nullptr; AxInMap zin;
    const uint64_t zat = (uint64_t)sizeof(hdr) + (uint64_t)nb * sizeof(BlockOffsets);
    const bool zmap = ax_in_load(in_path, zin, true) && zat <= zin.n &&
                      (uint64_t)hdr.zlit_sz + hdr.zoff_sz + hdr.zlen_sz + hdr.zcmd_sz <= zin.n - zat;
    auto zfree = [&] { if (zmap) ax_in_free(zin); else { free(zlit); free(zoff); free(zlen); free(zcmd); } zlit = zoff = zlen = zcmd = nullptr; };
    if (zmap) { uint8_t* b = (uint8_t*)zin.p + zat; zlit = b; zoff = zlit + hdr.zlit_sz; zlen = zoff + hdr.zoff_sz; zcmd = zlen + hdr.zlen_sz; }
    else {
    ax_in_free(zin);
    zlit=(uint8_t*)malloc(hdr.zlit_sz);
    zoff=(uint8_t*)malloc(hdr.zoff_sz);
    zlen=(uint8_t*)malloc(hdr.zlen_sz);
    zcmd=(uint8_t*)malloc(hdr.zcmd_sz);
    if(!zlit||!zoff||!zlen||!zcmd){zfree();fclose(fin);return 1;}
    if (fread(zlit,1,hdr.zlit_sz,fin)!=hdr.zlit_sz || fread(zoff,1,hdr.zoff_sz,fin)!=hdr.zoff_sz ||
        fread(zlen,1,hdr.zlen_sz,fin)!=hdr.zlen_sz || fread(zcmd,1,hdr.zcmd_sz,fin)!=hdr.zcmd_sz) {
        fprintf(stderr,"Cannot read: %s (streams)\n",in_path); zfree(); fclose(fin); return 1; }
    }
    fclose(fin);
 
    // Stream headers come from the file: a corrupted length would malloc() garbage.
    // Bound them by orig_size, which the header check already validated.
    // A stream shorter than its 8-byte size header can only be an EMPTY stream
    // (tiny inputs legitimately produce these), not a corrupt one: treat it as 0.
    size_t off_sz=0, len_sz=0, cmd_sz=0;
    if (!ax_fse_check(zoff,hdr.zoff_sz,&off_sz) || !ax_fse_check(zlen,hdr.zlen_sz,&len_sz) ||
        !ax_fse_check(zcmd,hdr.zcmd_sz,&cmd_sz)) {
        fprintf(stderr,"Corrupt archive (token stream table)\n");
        zfree(); return 1; }
    // Bound decoded stream sizes. NOT by orig_size: on tiny inputs the command
    // stream legitimately exceeds the payload (format overhead > data). Bound by a
    // generous multiple of orig_size plus a floor, which still rejects the garbage
    // lengths a corrupted byte produces (those are astronomically large).
    {
        uint64_t cap = hdr.orig_size * 4 + ((uint64_t)1 << 20);
        if (off_sz > cap || len_sz > cap || cmd_sz > cap) {
            fprintf(stderr,"Corrupt archive (stream size)\n");
            zfree(); return 1; }
        // the literal stream decodes to at most the original (as the API, 2.6.4; until 2.6.3 the CLI allocated what the
        // literal header declared)
        if (ax_lit_decoded_size(zlit,hdr.zlit_sz) > hdr.orig_size) {
            fprintf(stderr,"Corrupt archive (literal stream size)\n");
            zfree(); return 1; }
        // the block slices before the streams are allocated (2.6.4; checked again after decoding)
        if (!ax_boffs_ok(boffs.data(), nb, ax_lit_decoded_size(zlit,hdr.zlit_sz), off_sz, len_sz, cmd_sz, hdr.block_size)) {
            fprintf(stderr,"Corrupt archive (block offsets)\n");
            zfree(); return 1; }
    }
 
    double dec_time=now_sec();
    double t_lit=now_sec();
    // Run lit + fse decompress in parallel
    size_t lit_sz=0; uint8_t* lit=nullptr;
    uint8_t* off=(uint8_t*)malloc(off_sz);
    uint8_t* len=(uint8_t*)malloc(len_sz);
    uint8_t* cmd=(uint8_t*)malloc(cmd_sz);
    if(!off||!len||!cmd){free(off);free(len);free(cmd);zfree();return 1;}
    // One thread budget for the whole entropy phase: the literal stream gets lit_t
    // lanes, the three token streams share one pool of tok_t workers (ADR-014).
    int lit_t, tok_t; ax_entropy_split(ax_lit_decoded_size(zlit,hdr.zlit_sz), off_sz+len_sz+cmd_sz, threads>0?threads:8, lit_t, tok_t);
    struct LitArg{const uint8_t*s;size_t sz;uint8_t**out;size_t*osz;int lanes;};
    LitArg larg={zlit,(size_t)hdr.zlit_sz,&lit,&lit_sz,lit_t};
    auto litfn=[](void*a)->void*{LitArg*l=(LitArg*)a;
        *l->out=lit_decompress(l->s,l->sz,*l->osz,l->lanes); return nullptr;};
    FseStream fst[3]={{zoff,off_sz,off},{zlen,len_sz,len},{zcmd,cmd_sz,cmd}};
    if (threads == 1) { litfn(&larg); fse_multi_decomp(fst,3,1); }
    else { AxThreads lt(1); lt.spawn(0,litfn,&larg);
           fse_multi_decomp(fst,3,tok_t); lt.join(); }
    if(!lit){free(off);free(len);free(cmd);zfree();return 1;}
    // Четыре потока формата (lit, off, len, cmd) распаковываются одновременно
    // в pthread выше; раздельного времени у них нет, и печатать две одинаковые
    // строки — вводить в заблуждение. Одно число: время самого долгого.
    double t_fse=now_sec()-t_lit;
    zfree();
    // Выходной буфер большой, и его первое касание внутри parallel_decode
    // даёт 156 000 page fault на 254 MB. Просим huge pages: 94 000 вместо
    // 156 000, и главное — разброс wall падает со 182 до 9 единиц.
    // THP на этой машине в режиме madvise, поэтому просить обязательно.
    uint8_t* dst=nullptr;
    AxOutMap om; uint8_t* const mapped = ax_out_map(out_path, (size_t)hdr.orig_size, threads, om);   // CLI-MT-1: decode into the file
    if (mapped) dst = mapped;
    else {
        size_t align = 2u<<20, sz = (hdr.orig_size + align - 1) & ~(align - 1);
#ifndef _WIN32
        if (posix_memalign((void**)&dst, align, sz) != 0) dst = nullptr;
#endif
#ifdef MADV_HUGEPAGE
        if (dst) madvise(dst, sz, MADV_HUGEPAGE);
#endif
        if (!dst) dst = (uint8_t*)malloc(hdr.orig_size);
    }
    if(!dst){free(lit);free(off);free(len);free(cmd);return 1;}
    // Last barrier: every block's slice must lie inside its decoded stream.
    if (!ax_boffs_ok(boffs.data(), nb, lit_sz, off_sz, len_sz, cmd_sz, hdr.block_size)) {
        fprintf(stderr,"Corrupt archive (block offsets)\n");
        free(lit);free(off);free(len);free(cmd); if (mapped) ax_out_unmap(om); else free(dst); return 1; }
    // ACEAPEX_DUMP=1: write streams.bin (header, block table, decoded lit/off/len/cmd) for
    // the GPU harnesses (e2e_full.cu and kin); same layout the depth tool has written since v2.
    if(ax_getenv("ACEAPEX_DUMP")){
        FILE* fs=fopen("streams.bin","wb");
        if(fs){ fwrite(&hdr,sizeof(hdr),1,fs); fwrite(boffs.data(),sizeof(BlockOffsets),nb,fs);
            fwrite(lit,1,lit_sz,fs); fwrite(off,1,off_sz,fs); fwrite(len,1,len_sz,fs); fwrite(cmd,1,cmd_sz,fs);
            fclose(fs); fprintf(stderr,"Dumped streams.bin (%u blocks)\n",(unsigned)nb); }
    }
    double t_lz=now_sec(); parallel_decode(lit,off,len,cmd,boffs.data(),nb,dst,hdr.orig_size,hdr.block_size,threads); t_lz=now_sec()-t_lz;
    dec_time=now_sec()-dec_time;
    fprintf(stderr,"  Phase entropy (4 streams in parallel): %.3fs\n  Phase lz77: %.3fs\n",t_fse,t_lz);
 
    uint64_t dv=OUR_CHECKSUM(dst,hdr.orig_size);
    uint64_t hv3; memcpy(&hv3,hdr.xxhash,8);
    bool ok=(dv==hv3) && !g_dec_err;
    // 2.7.1 (LZ-TINY-1): written only when every block decoded and the hash matched - until 2.7.0 the output went to the
    // file first (a 6.5 KB archive of failed blocks wrote 6.7 GB to the temporary file, then removed it)
    if (mapped) { if (!ax_out_unmap(om) && ok) { fprintf(stderr,"Cannot write: %s\n",out_path); ok=false; } }
    else if (ok) { FILE* fout=fopen(out_path,"wb");
        if (!fout || fwrite(dst,1,hdr.orig_size,fout)!=hdr.orig_size) { fprintf(stderr,"Cannot write: %s\n",out_path); ok=false; }
        if (fout && fclose(fout) != 0 && ok) { fprintf(stderr,"Cannot write: %s (close)\n",out_path); ok=false; } }   // 2.8.x (CLI-WRITE-1): a failed close (delayed write error) is an error
    double wall=now_sec()-t_wall;
    fprintf(stderr,"  Decode: %.2f MB/s  (%.3fs, algorithmic)\n",hdr.orig_size/dec_time/1e6,dec_time);
    fprintf(stderr,"  Decode wall: %.2f MB/s  (%.3fs, wall clock)\n",hdr.orig_size/wall/1e6,wall);
    if(g_dec_err){ ok=false; fprintf(stderr,"  Status: ❌ DECODE ERROR (zstd frame)\n"); }
    else if(!ok) fprintf(stderr,"  Status: ❌ HASH MISMATCH\n");
 
    free(lit); free(off); free(len); free(cmd); if (!mapped) free(dst);
    return ok?0:1;
}
 
static int do_test(const char* in_path, int threads, int level=2) {
    g_dec_err=0;
    FILE* fin=fopen(in_path,"rb");
    if (!fin) { fprintf(stderr,"Cannot open: %s\n",in_path); return 1; }
    fseek(fin,0,SEEK_END); size_t src_size=(size_t)ftell(fin); fseek(fin,0,SEEK_SET);
    uint8_t* src=(uint8_t*)malloc(src_size);
    if(!src){fclose(fin);return 1;}
    if(fread(src,1,src_size,fin)!=src_size){fprintf(stderr,"Cannot read: %s\n",in_path);free(src);fclose(fin);return 1;}
    fclose(fin);
    fprintf(stderr,"[*] Test: %s (%.2f MB) threads=%d\n",in_path,src_size/1e6,threads);
    double t_total_t=now_sec();
    if (ax_bwt_level(level)) {                        // BWT profile: encode to memory, decode, compare
        std::vector<uint8_t> arc(ax_bwt_bound(src_size ? src_size : 1)); const int64_t total = src_size ? ax_bwt_compress(src, src_size, arc.data(), arc.size(), threads) : -2;
        const double t_enc = now_sec() - t_total_t; std::vector<uint8_t> dst(src_size ? src_size : 1);
        const double t0 = now_sec(); const int64_t r = total > 0 ? ax_bwt_decompress(arc.data(), (size_t)total, dst.data(), dst.size(), threads) : -2; const double t_dec = now_sec() - t0;
        const bool ok = r == (int64_t)src_size && std::equal(src, src + src_size, dst.data());   // (memcmp here: a gcc -Wstringop-overread false positive)
        fprintf(stderr,"\n  ACEAPEX BWT PROFILE TEST\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs)\n  Decode: %.2f MB/s  (%.3fs, %d threads)\n  Status: %s\n",
                src_size, (long long)total, total > 0 ? (double)src_size / (double)total : 0.0, total > 0 ? total * 8.0 / src_size : 0.0, src_size / t_enc / 1e6, t_enc, src_size / t_dec / 1e6, t_dec, threads, ok ? "✅ BIT-PERFECT" : "❌ MISMATCH");
        free(src); return ok ? 0 : 1;
    }
    if (ax_dense_level(level)) {                        // DENSE profile: encode to memory, decode, compare
        std::vector<uint8_t> arc(ax_dense_bound(src_size ? src_size : 1)); const int64_t total = src_size ? ax_dense_compress(src, src_size, arc.data(), arc.size(), threads) : -2;
        const double t_enc = now_sec() - t_total_t; std::vector<uint8_t> dst(src_size ? src_size : 1);
        const double t0 = now_sec(); const int64_t r = total > 0 ? ax_dense_decompress(arc.data(), (size_t)total, dst.data(), dst.size(), threads) : -2; const double t_dec = now_sec() - t0;
        const bool ok = r == (int64_t)src_size && std::equal(src, src + src_size, dst.data());   // (memcmp here: a gcc -Wstringop-overread false positive)
        fprintf(stderr,"\n  ACEAPEX DENSE PROFILE TEST\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs)\n  Decode: %.2f MB/s  (%.3fs, %d threads)\n  Status: %s\n",
                src_size, (long long)total, total > 0 ? (double)src_size / (double)total : 0.0, total > 0 ? total * 8.0 / src_size : 0.0, src_size / t_enc / 1e6, t_enc, src_size / t_dec / 1e6, t_dec, threads, ok ? "✅ BIT-PERFECT" : "❌ MISMATCH");
        free(src); return ok ? 0 : 1;
    }
    if (ax_cm_level(level)) {                         // CM profile: encode to memory, decode, compare
        std::vector<uint8_t> arc(ax_cm_bound(src_size)); const int64_t total = ax_cm_compress(src, src_size, arc.data(), arc.size(), threads, level);
        const double t_enc = now_sec() - t_total_t; std::vector<uint8_t> dst(src_size ? src_size : 1);
        const double t0 = now_sec(); const int64_t r = total > 0 ? ax_cm_decompress(arc.data(), (size_t)total, dst.data(), dst.size(), threads) : -2; const double t_dec = now_sec() - t0;
        const bool ok = r == (int64_t)src_size && memcmp(dst.data(), src, src_size) == 0;
        fprintf(stderr,"\n  ACEAPEX CM PROFILE TEST: model v%u (%s)\n  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n  Encode: %.2f MB/s  (%.3fs)\n  Decode: %.2f MB/s  (%.3fs, %d threads)\n  Status: %s\n",
                (unsigned)axc::write_model_for(level)->version, axc::write_model_for(level)->snapshot, src_size, (long long)total, total > 0 ? (double)src_size / (double)total : 0.0, total > 0 ? total * 8.0 / src_size : 0.0, src_size / t_enc / 1e6, t_enc, src_size / t_dec / 1e6, t_dec, threads, ok ? "✅ BIT-PERFECT" : "❌ MISMATCH");
        free(src); return ok ? 0 : 1;
    }
    if (ax_fast8_level(level)) {                      // level 26 (header version 8): encode to memory, decode with the block digests, compare
        std::vector<uint8_t> arc(ax_fast8_bound(src_size)); int pol = 0;
        const int64_t total = ax_fast8_compress(src, src_size, threads, arc.data(), arc.size(), &pol);
        const double t_enc = now_sec() - t_total_t;
        std::vector<uint8_t> dst(src_size ? src_size : 1);
        int reps = 7; { const char* e = ax_getenv("AX_REPS"); if (e && atoi(e) > 0) reps = atoi(e); }
        std::vector<double> ts, tv; bool ok = total > 0;
        for (int i = 0; i < 2 * reps && ok; i++) {   // even runs: structure checks only (aceapex_decompress_mt); odd runs: with the block digests
            memset(dst.data(), 0, dst.size()); const double t0 = now_sec();
            const int64_t r = ax_fast8_decompress(arc.data(), (size_t)total, dst.data(), dst.size(), threads, (i & 1) != 0);
            ((i & 1) ? tv : ts).push_back(now_sec() - t0);
            ok = r == (int64_t)src_size && memcmp(dst.data(), src, src_size) == 0;
        }
        std::sort(ts.begin(), ts.end()); std::sort(tv.begin(), tv.end());
        const double t_dec = ts.empty() ? 1 : ts[ts.size() / 2], t_ver = tv.empty() ? 1 : tv[tv.size() / 2];
        fprintf(stderr,"\n  ====================================================\n  ACEAPEX FAST PROFILE TEST REPORT (header version 8)\n  ====================================================\n");
        fprintf(stderr,"  Profile:    level 26 (level 9 parse, absolute sources, drop policy %d, block digests)\n", pol);
        fprintf(stderr,"  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n", src_size, (long long)total, total > 0 ? (double)src_size / (double)total : 0.0, total > 0 ? total * 8.0 / src_size : 0.0);
        fprintf(stderr,"  Encode: %.2f MB/s  (%.3fs)\n  Decode: %.2f MB/s  (%.4fs median of %d, %d threads)\n  Decode with block digests: %.2f MB/s  (%.4fs median of %d)\n", src_size / t_enc / 1e6, t_enc, src_size / t_dec / 1e6, t_dec, reps, ax_decode_budget(threads, src_size), src_size / t_ver / 1e6, t_ver, reps);
        fprintf(stderr,"  Status: %s\n  ====================================================\n", ok ? "✅ BIT-PERFECT" : "❌ MISMATCH");
        free(src); return ok ? 0 : 1;
    }
    if (ax_fast_level(level)) {                       // fast profile: encode to memory, decode, compare
        std::vector<std::vector<uint8_t>> blocks; axf::Params P; uint32_t bs;
        if (!ax_fast_encode(src, src_size, ax_fast_level(level), threads, blocks, P, bs)) { free(src); return 1; }
        std::vector<uint8_t> arc(axf::archive_size(blocks));
        const int64_t total = ax_fast_assemble(blocks, P, bs, src, src_size, arc.data(), arc.size());
        const double t_enc = now_sec() - t_total_t;
        std::vector<uint8_t> dst(src_size ? src_size : 1);
        // decode timed over AX_REPS runs (default 7; tuning builds), the median reported; every run compared
        int reps = 7; { const char* e = ax_getenv("AX_REPS"); if (e && atoi(e) > 0) reps = atoi(e); }
        std::vector<double> ts; bool ok = total > 0;
        for (int i = 0; i < reps && ok; i++) {
            memset(dst.data(), 0, dst.size()); const double t0 = now_sec();
            const int64_t r = ax_fast_decompress(arc.data(), (size_t)total, dst.data(), dst.size(), threads);
            ts.push_back(now_sec() - t0);
            ok = r == (int64_t)src_size && memcmp(dst.data(), src, src_size) == 0;
        }
        std::sort(ts.begin(), ts.end()); const double t_dec = ts.empty() ? 1 : ts[ts.size() / 2];
        fprintf(stderr,"\n  ====================================================\n  ACEAPEX FAST PROFILE TEST REPORT\n  ====================================================\n");
        fprintf(stderr,"  Profile:    fast level %d (min match %u, %s parse), %zu blocks of %u\n", ax_fast_level(level), P.mm, P.p1 ? "PARSE-1 optimal" : P.p4 ? "distance-tier optimal" : P.optimal ? "optimal" : P.mm == 16 ? "sparse-probe" : "greedy/lazy", blocks.size(), bs);
        fprintf(stderr,"  Original:   %14zu bytes\n  Compressed: %14lld bytes\n  Ratio:  %.5fx   BPB: %.4f\n", src_size, (long long)total, (double)src_size / (double)total, total * 8.0 / src_size);
        fprintf(stderr,"  Encode: %.2f MB/s  (%.3fs)\n  Decode: %.2f MB/s  (%.4fs median of %d, min %.4fs, %d threads)\n", src_size / t_enc / 1e6, t_enc, src_size / t_dec / 1e6, t_dec, reps, ts.empty() ? 0.0 : ts[0], ax_decode_budget(threads, src_size));
        fprintf(stderr,"  Status: %s\n  ====================================================\n", ok ? "✅ BIT-PERFECT" : "❌ MISMATCH");
        free(src); return ok ? 0 : 1;
    }

    std::vector<BlockOffsets> boffs;
    uint8_t *raw_lit,*raw_off,*raw_len,*raw_cmd;
    size_t total_lit,total_off,total_len,total_cmd,num_blocks;
    encode_file(src,src_size,threads,level,boffs,
                raw_lit,total_lit,raw_off,total_off,
                raw_len,total_len,raw_cmd,total_cmd,
                num_blocks);
 
    size_t zlit_sz,zoff_sz,zlen_sz,zcmd_sz;
    uint8_t *zlit,*zoff,*zlen,*zcmd;
    zlit=lit_compress(raw_lit,total_lit,zlit_sz);
    entropy_encode(raw_lit,total_lit,raw_off,total_off,raw_len,total_len,raw_cmd,total_cmd,
                   zlit,zlit_sz,zoff,zoff_sz,zlen,zlen_sz,zcmd,zcmd_sz);
 
    size_t total_z=zlit_sz+zoff_sz+zlen_sz+zcmd_sz;
 
    size_t off_sz=fse_stream_size(zoff);
    size_t len_sz=fse_stream_size(zlen);
    size_t cmd_sz=fse_stream_size(zcmd);
 
    size_t lit_sz=0; uint8_t* lit=lit_decompress(zlit,zlit_sz,lit_sz);
    if(!lit) return 1;
    uint8_t* off=(uint8_t*)malloc(off_sz);
    uint8_t* len=(uint8_t*)malloc(len_sz);
    uint8_t* cmd=(uint8_t*)malloc(cmd_sz);
    uint8_t* dst=(uint8_t*)malloc(src_size);
    if(!off||!len||!cmd||!dst){free(lit);free(off);free(len);free(cmd);free(dst);return ACEAPEX_ERR_MEMORY;}
    fse_chunked_decomp(zoff,off_sz,off);
    fse_chunked_decomp(zlen,len_sz,len);
    fse_chunked_decomp(zcmd,cmd_sz,cmd);
    parallel_decode(lit,off,len,cmd,boffs.data(),num_blocks,
                    dst,src_size,g_block_size);
 
    uint8_t digest_orig[32], digest_dec[32];
    sha256(src,src_size,digest_orig); sha256(dst,src_size,digest_dec);
    bool ok=(memcmp(digest_orig,digest_dec,32)==0);
    char sha_hex[65]; sha256_hex(src,src_size,sha_hex);
 
    fprintf(stderr,"\n  ====================================================\n");
    fprintf(stderr,"  ACEAPEX v3 FSE TEST REPORT\n");
    fprintf(stderr,"  ====================================================\n");
    fprintf(stderr,"  Original:   %14zu bytes\n",src_size);
    fprintf(stderr,"  Compressed: %14zu bytes\n",total_z);
    fprintf(stderr,"  Ratio:  %.5fx   BPB: %.4f\n",(double)src_size/total_z,total_z*8.0/src_size);
    double real_enc_t=now_sec()-t_total_t;
    fprintf(stderr,"  Encode: %.2f MB/s  (%.3fs)\n",src_size/real_enc_t/1e6,real_enc_t);
    fprintf(stderr,"  Decode: n/a (timing removed from library)\n");
    fprintf(stderr,"  SHA256: %.16s...\n",sha_hex);
    if(g_dec_err) ok=false;
    fprintf(stderr,"  Status: %s\n",ok?"✅ BIT-PERFECT":g_dec_err?"❌ DECODE ERROR (zstd frame)":"❌ HASH MISMATCH");
    fprintf(stderr,"  ====================================================\n");
 
    free(src); free(dst);
    free(raw_lit); free(raw_off); free(raw_len); free(raw_cmd);
    free(zlit); free(zoff); free(zlen); free(zcmd);
    free(lit); free(off); free(len); free(cmd);
    return ok?0:1;
}
 
#if !defined(ACEAPEX_NO_MAIN) || defined(ACEAPEX_CLI)
#ifdef ACEAPEX_CLI
// r: one region of the original through the public library entry point. The archive
// is mapped read-only and advised random: the kernel pages in only the size tables
// and the chunks the region touches, not the whole file.
static int do_region_cli(const char* in_path,const char* out_path,uint64_t off,uint64_t len) {
    int fd=open(in_path,O_RDONLY);
    if(fd<0){fprintf(stderr,"Cannot open: %s\n",in_path);return 1;}
    struct stat st;
    if(fstat(fd,&st)!=0||st.st_size<=0){fprintf(stderr,"Cannot stat: %s\n",in_path);close(fd);return 1;}
    void* map=mmap(nullptr,(size_t)st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
    if(map==MAP_FAILED){fprintf(stderr,"mmap failed\n");close(fd);return 1;}
    madvise(map,(size_t)st.st_size,MADV_RANDOM);
    uint8_t* dst=(uint8_t*)malloc(len);
    if(!dst){fprintf(stderr,"out of memory\n");munmap(map,(size_t)st.st_size);close(fd);return 1;}
    int64_t r=aceapex_decompress_region(map,(size_t)st.st_size,dst,(size_t)len,off,len);
    munmap(map,(size_t)st.st_size); close(fd);
    if(r<0){fprintf(stderr,"region decode failed (%lld)\n",(long long)r);free(dst);return 1;}
    if((uint64_t)r!=len){fprintf(stderr,"region beyond end: %lld of %llu bytes\n",(long long)r,(unsigned long long)len);free(dst);return 1;}
    FILE* fo=fopen(out_path,"wb");
    if(!fo){fprintf(stderr,"Cannot create: %s\n",out_path);free(dst);return 1;}
    size_t w=fwrite(dst,1,(size_t)len,fo); const int ce=fclose(fo); free(dst);
    if(w!=(size_t)len||ce!=0){fprintf(stderr,"short write: %s\n",out_path);return 1;}   // 2.8.x (CLI-WRITE-1): a failed close too
    return 0;
}
#endif
// `aceapex faidx <archive.aet> [-n W] [-r regions.txt] [region ...]` - regions by name and 1-based coordinates
// (name, name:start, name:start-end; commas allowed), printed as samtools faidx prints them: ">region" as given, then
// the bases at W (60) per line; an end past the record is cut (stderr note), a start past it gives the header alone,
// an unknown name or start > end gives the header and exit status 1. The FASTA index of the original sits next to the
// archive as <archive>.fai (samtools' format: name, length, offset, line bases, line width); without regions, or when
// it is missing, it is built by one streaming decode. The bytes come from aceapex_decompress_region on the mapped archive.
#include <sys/mman.h>
struct AxFai { std::string name; uint64_t len, off, lb, lw; };
struct AxFaiBuild { std::vector<AxFai> v; uint64_t pos = 0; int state = 0; std::string hdr; uint64_t line = 0; bool bad = false; uint64_t last = 0, nlines = 0; };
static void ax_fai_feed(AxFaiBuild& B, const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; i++, B.pos++) { const uint8_t c = p[i];
        if (B.state == 1) { if (c == '\n') { B.state = 2; AxFai f; f.name = B.hdr.substr(0, B.hdr.find_first_of(" \t")); f.len = 0; f.off = B.pos + 1; f.lb = 0; f.lw = 0; B.v.push_back(f); B.line = 0; B.nlines = 0; } else B.hdr += (char)c; continue; }
        if (c == '>' && B.line == 0) { if (!B.v.empty() && B.nlines > 1 && B.last > B.v.back().lb) B.bad = true; B.state = 1; B.hdr.clear(); continue; }
        if (B.v.empty()) continue;
        if (c == '\n') { AxFai& f = B.v.back(); if (!f.lb && B.line) { f.lb = B.line; f.lw = B.line + 1; }
            else if (B.line && f.lb && B.last != f.lb && B.nlines > 0) B.bad = true;   // a short line before the last one
            if (B.line) { B.last = B.line; B.nlines++; } B.line = 0; continue; }
        if (c == '\r') { B.bad = true; continue; }
        B.v.back().len++; B.line++; }
}
static int ax_fai_build(const char* arc, std::vector<AxFai>& out) {
    AxFaiBuild B; int fd = open(arc, O_RDONLY | O_BINARY); if (fd < 0) return 1;
    struct Ctx { AxFaiBuild* B; } cx{&B};
    const int64_t n = aceapex_decompress_stream(ax_cli_pread, &fd, [](void* c, const void* b, size_t m) -> int { ax_fai_feed(*((Ctx*)c)->B, (const uint8_t*)b, m); return 0; }, &cx, 0, ACEAPEX_STREAM_VERIFY);
    if (n < 0) {                                              // not streamable (AXLINE01, pre-2.1 literals): whole decode
        struct stat st; fstat(fd, &st); std::vector<uint8_t> z((size_t)st.st_size); if (ax_pread(fd, z.data(), z.size(), 0) != (ssize_t)z.size()) { close(fd); return 1; }
        if (z.size() < sizeof(AetHeader)) { close(fd); return 1; }
        AetHeader h; memcpy(&h, z.data(), sizeof h); uint64_t orig = h.orig_size; const bool lm = !memcmp(z.data(), "AXLINE01", 8); if (lm) memcpy(&orig, z.data() + 8, 8);
        // 2.6.4: the header is checked before orig_size sizes the buffer, and a failed allocation is an error, not std::terminate
        if (!lm && !ax_header_ok(h, z.size())) { close(fd); return 1; }
        if (!lm && h.num_blocks) {   // and the stream tables (token chunks, sizes) before orig_size sizes the buffer (2.6.4)
            const uint8_t* zl = z.data() + sizeof(AetHeader) + (size_t)h.num_blocks * sizeof(BlockOffsets);
            // 2.7.1 (LZ-TINY-1): the whole decode is only for what the stream decoder does not take (AXLINE01, the pre-FSE
            // literal layout); a streamable archive that failed to stream is corrupt - until 2.7.0 it was decoded again
            // whole, its declared original allocated first (6.7 GB for a 6.5 KB archive)
            { uint64_t w = 0; if (h.zlit_sz >= 8) memcpy(&w, zl, 8);
              if (h.zlit_sz < 8 || ((w >> 62) & 1)) { close(fd); return 1; } }   // no literals for a non-empty original: corrupt
            const uint8_t *zo = zl + h.zlit_sz, *zn = zo + h.zoff_sz, *zc = zn + h.zlen_sz; size_t a = 0, b = 0, c = 0;
            const uint64_t cap = orig * 4 + ((uint64_t)1 << 20);
            if (!ax_fse_check(zo, h.zoff_sz, &a) || !ax_fse_check(zn, h.zlen_sz, &b) || !ax_fse_check(zc, h.zcmd_sz, &c) ||
                a > cap || b > cap || c > cap || ax_lit_decoded_size(zl, h.zlit_sz) > orig) { close(fd); return 1; } }
        if (orig > (uint64_t)SIZE_MAX - 64) { close(fd); return 1; }
        std::vector<uint8_t> o; try { o.resize((size_t)orig + 64); } catch (const std::bad_alloc&) { close(fd); return 1; }
        if (aceapex_decompress_mt(z.data(), z.size(), o.data(), o.size(), 0) != (int64_t)orig) { close(fd); return 1; }
        B = AxFaiBuild(); ax_fai_feed(B, o.data(), orig); }
    close(fd);
    if (B.bad) { fprintf(stderr, "[faidx] lines of different lengths inside a record (or CR): no index, as samtools\n"); return 1; }
    for (AxFai& f : B.v) if (f.len && !f.lb) { f.lb = f.len; f.lw = f.len; }   // one line without a newline at the end (lb 0 divided by zero, 2.6.4)
    out = B.v; std::string fp = std::string(arc) + ".fai"; FILE* f = fopen(fp.c_str(), "w"); if (!f) return 1;
    for (auto& x : out) fprintf(f, "%s\t%llu\t%llu\t%llu\t%llu\n", x.name.c_str(), (unsigned long long)x.len, (unsigned long long)x.off, (unsigned long long)x.lb, (unsigned long long)x.lw);
    fclose(f); return 0;
}
static int do_faidx(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s faidx <archive.aet> [-n width] [-r regions.txt] [region ...]\n", argv[0]); return 1; }
    const char* arc = argv[2]; int W = 60; std::vector<std::string> regs; bool build_only = true;
    for (int i = 3; i < argc; i++) { if (!strcmp(argv[i], "-n") && i + 1 < argc) W = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-r") && i + 1 < argc) { FILE* f = fopen(argv[++i], "r"); if (!f) { fprintf(stderr, "Cannot open: %s\n", argv[i]); return 1; }
            char ln[4096]; while (fgets(ln, sizeof ln, f)) { std::string r(ln); while (!r.empty() && (r.back() == '\n' || r.back() == '\r')) r.pop_back(); if (!r.empty()) regs.push_back(r); } fclose(f); build_only = false; }
        else { regs.push_back(argv[i]); build_only = false; } }
    if (W <= 0) W = 60;
    std::vector<AxFai> fai; std::string fp = std::string(arc) + ".fai";
    if (FILE* f = build_only ? nullptr : fopen(fp.c_str(), "r")) { char nm[4096]; unsigned long long a, b, c, d;
        while (fscanf(f, "%4095s %llu %llu %llu %llu", nm, &a, &b, &c, &d) == 5) {
            // 2.6.4: a row with bases needs line bases > 0 and line bytes >= line bases (lb = 0 divided by zero below)
            if (a && (!c || d < c)) { fprintf(stderr, "[faidx] bad .fai row for %s (line bases %llu, line bytes %llu)\n", nm, c, d); fclose(f); return 1; }
            fai.push_back({nm, a, b, c, d}); }
        fclose(f); }
    else if (ax_fai_build(arc, fai)) { fprintf(stderr, "[faidx] cannot index %s\n", arc); return 1; }
    if (build_only) return 0;
    int fd = open(arc, O_RDONLY); if (fd < 0) { fprintf(stderr, "Cannot open: %s\n", arc); return 1; }
    struct stat st; fstat(fd, &st); const size_t zn = (size_t)st.st_size;
    const uint8_t* z = (const uint8_t*)mmap(nullptr, zn, PROT_READ, MAP_PRIVATE, fd, 0); if (z == MAP_FAILED) { close(fd); return 1; }
    std::unordered_map<std::string, size_t> by; for (size_t i = 0; i < fai.size(); i++) by.emplace(fai[i].name, i);
    std::string out; std::vector<uint8_t> buf; int rc = 0;
    for (const std::string& r : regs) {
        out += '>'; out += r; out += '\n';
        std::string nm = r; uint64_t s = 1, e = UINT64_MAX; bool range = false;
        const size_t col = r.rfind(':');
        if (col != std::string::npos && !by.count(r)) { std::string q; for (char c : r.substr(col + 1)) if (c != ',') q += c;
            const size_t dash = q.find('-'); char* end = nullptr;
            if (!q.empty() && isdigit((unsigned char)q[0])) { s = strtoull(q.c_str(), &end, 10); if (dash != std::string::npos && dash + 1 < q.size()) e = strtoull(q.c_str() + dash + 1, nullptr, 10); nm = r.substr(0, col); range = true; } }
        auto it = by.find(nm); if (it == by.end()) { fprintf(stderr, "[faidx] Failed to fetch sequence in %s\n", r.c_str()); rc = 1; continue; }
        const AxFai& f = fai[it->second]; if (s == 0) s = 1;
        if (range && e < s) { fprintf(stderr, "[faidx] Failed to fetch sequence in %s\n", r.c_str()); rc = 1; continue; }
        if (e > f.len) { if (range && e != UINT64_MAX) fprintf(stderr, "[faidx] Truncated sequence: %s\n", r.c_str()); e = f.len; }
        if (s > e) { if (range) fprintf(stderr, "[faidx] Zero length sequence: %s\n", r.c_str()); continue; }
        auto bo = [&](uint64_t x) { return f.off + x / f.lb * f.lw + x % f.lb; };       // 0-based base -> byte
        const uint64_t lo = bo(s - 1), hi = bo(e - 1) + 1;
        // 2.6.4: the bytes asked for lie inside the archive's original before the buffer is sized from a .fai row
        uint64_t orig = 0; if (zn >= 20) memcpy(&orig, z + (memcmp(z, "AXLINE01", 8) ? 12 : 8), 8);   // orig_size: offset 12 in ACEPX2 v2/v3, 8 in AXLINE01
        if (lo >= hi || hi > orig) { fprintf(stderr, "[faidx] region outside the archive for %s\n", r.c_str()); rc = 1; continue; }
        buf.resize((size_t)(hi - lo) + 64);
        const int64_t got = aceapex_decompress_region(z, zn, buf.data(), buf.size(), lo, hi - lo);
        if (got != (int64_t)(hi - lo)) { fprintf(stderr, "[faidx] region decode failed (%lld) for %s\n", (long long)got, r.c_str()); rc = 1; continue; }
        // bases without line ends, then cut at W: runs copied whole (a char at a time was ~1/16 of a region read)
        uint64_t nb = 0; const uint8_t* q = buf.data(); const uint8_t* const qe = q + (hi - lo);
        while (q < qe) { const uint8_t* nl = (const uint8_t*)memchr(q, '\n', (size_t)(qe - q)); const uint8_t* le = nl ? nl : qe;
            if (memchr(q, '\r', (size_t)(le - q))) { for (const uint8_t* x = q; x < le; x++) if (*x != '\r') buf[nb++] = *x; }   // CR dropped as before
            else { memmove(buf.data() + nb, q, (size_t)(le - q)); nb += (uint64_t)(le - q); }
            q = nl ? nl + 1 : qe; }
        const size_t o0 = out.size(); out.resize(o0 + nb + nb / (uint64_t)W + 1); char* w = &out[o0];
        for (uint64_t i = 0; i < nb; i += (uint64_t)W) { const size_t k = (size_t)std::min<uint64_t>((uint64_t)W, nb - i); memcpy(w, buf.data() + i, k); w += k; *w++ = '\n'; }
        out.resize((size_t)(w - out.data()));
        if (out.size() > ((size_t)8 << 20)) { fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
    }
    fwrite(out.data(), 1, out.size(), stdout); munmap((void*)z, zn); close(fd);
    return rc;
}

#ifndef ACEAPEX_BUILD_ID
#define ACEAPEX_BUILD_ID ACEAPEX_VERSION_STRING "-dev"   /* scripts/package_linux.sh passes the release id */
#endif
int main(int argc, char** argv) {
    if (argc >= 2 && !strcmp(argv[1], "faidx")) return do_faidx(argc, argv);
    if (argc >= 2 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "version"))) {
        printf("aceapex %s (format ACEPX2, libzstd %s)\n", ACEAPEX_BUILD_ID, ZSTD_versionString()); return 0; }
    if (argc < 2) {
        fprintf(stderr,"ACEAPEX v3 FSE — Global FSE + Parallel decode\n\n"
            "Usage:\n  %s c --in <f> --out <f.aet> [--threads N]   (--in -: stdin, --out -: stdout)\n"
            "  %s d --in <f.aet> --out <f> [--max-out BYTES]   (--in -: stdin; --out - or -c: streaming decode to stdout)\n  %s t --in <f> [--threads N]\n"
            "  %s r --in <f.aet> --out <f> --region OFFSET LENGTH   (bytes of the original)\n"
            "  %s faidx <f.aet> [-n W] [-r regions.txt] [chr:start-end ...]   (as samtools faidx; index <f.aet>.fai)\n"
            "  c, t: --level N (1-9 fast, 11-14 default, 21 CM, 22 BWT, 26 fast with block digests, 27 DENSE; none = 12) or --profile fast|default|cm|bwt|dense [--level k]\n"
            "        --ra: region access (default profile only): 64 KiB blocks for fast reads of small regions, same format\n"
            "        --ra-gpu: --ra with the open profile (no zstd frame) for region reads on the GPU, same format\n",
            argv[0],argv[0],argv[0],argv[0],argv[0]);
        return 1;
    }
    const char* cmd=argv[1]; const char* in=nullptr; const char* out=nullptr; int thr=8; int level=0; bool fast=false, cm=false, bwt=false, dense=false, dflt=false, lvset=false, fq=false; int ra=0;
    uint64_t reg_off=0,reg_len=0;
    for(int i=2;i<argc;i++) {
        if (!strcmp(argv[i],"--in")&&i+1<argc) in=argv[++i];
        else if (!strcmp(argv[i],"--out")&&i+1<argc) out=argv[++i];
        else if (!strcmp(argv[i],"-c")) out="-";
        else if (!strcmp(argv[i],"--threads")&&i+1<argc) thr=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--max-out")&&i+1<argc) g_max_out=strtoull(argv[++i],nullptr,10);   // 2.7.1: d refuses a larger declared original
        else if (!strcmp(argv[i],"--level")&&i+1<argc) { level=atoi(argv[++i]); lvset=true; }
        else if (!strcmp(argv[i],"--fast")) { level=11; lvset=true; }
        else if (!strcmp(argv[i],"--ra")) ra=1;   // 2.10 (ARCH-GPU-1C): aceapex_compress_ra
        else if (!strcmp(argv[i],"--ra-gpu")) ra=2;   // 2.10: aceapex_compress_ra_gpu (open profile + 64 KiB blocks)   // the default profile's fast level (2.7.x level 1)
        else if (!strcmp(argv[i],"--profile")&&i+1<argc) { const char* p=argv[++i]; if (!strcmp(p,"fast")) fast=true; else if (!strcmp(p,"cm")) cm=true; else if (!strcmp(p,"bwt")) bwt=true; else if (!strcmp(p,"dense")) dense=true; else if (!strcmp(p,"fastq")) fq=true; else if (!strcmp(p,"default")) dflt=true; else { fprintf(stderr,"unknown profile %s (default, fast, cm, bwt, dense, fastq)\n",p); return 1; } }
        else if (!strcmp(argv[i],"--region")&&i+2<argc) { reg_off=strtoull(argv[++i],nullptr,10); reg_len=strtoull(argv[++i],nullptr,10); }
    }
    // 2.8.0 level numbers (TurboBench #78; ax_level_internal in ax_fast_glue.h): --level N is the library's level - 1..9 the
    // fast profile, 11..14 the default profile, 21 CM, none = 12. With --profile, --level k is the profile's k-th level:
    // fast 1..9 (= library 1..9), default 1..4 (= library 11..14), cm 1 (= 21), bwt 1 (= 22). AX_PROFILE=fast (tuning builds) = --profile fast.
    { const char* e = ax_getenv("AX_PROFILE"); if (e && !strcmp(e,"fast")) fast=true; }
    if (fast) { if (!lvset || level == 0) level = 1; if (level < 1 || level > 9) { fprintf(stderr,"--profile fast has levels 1..9\n"); return 1; } }
    else if (dflt) { if (!lvset || level == 0) level = 12; else if (level >= 1 && level <= 4) level += 10; else if (level < 11 || level > 14) { fprintf(stderr,"--profile default has levels 1..4\n"); return 1; } }
    else if (cm) { if (level == 0 || level == 1) level = 21; else if (level == 2) level = 23; else if (level != 21 && level != 23) { fprintf(stderr,"--profile cm has levels 1 (= 21) and 2 (= 23)\n"); return 1; } }   // 2.9.0: cm 2 = library 23 (model 4)
    else if (bwt) { if (level == 0 || level == 1) level = 22; else if (level != 22) { fprintf(stderr,"--profile bwt has level 1 only\n"); return 1; } }   // BWT (2.8.0) = library level 22
    else if (dense) { if (level == 0 || level == 1) level = 27; else if (level != 27) { fprintf(stderr,"--profile dense has level 1 only\n"); return 1; } }   // DENSE = library level 27
    level = ax_level_internal(level);   // the encoders keep the 2.7.x numbers (0 -> 2.7.x level 2 = library 12)
    if (ra) { if (ax_fast_level(level) || ax_fast8_level(level) || ax_cm_level(level) || ax_bwt_level(level) || ax_dense_level(level)) { fprintf(stderr,"--ra / --ra-gpu: default profile levels only (11-14)\n"); return 1; }
              g_ra = ra; }   // this thread and the encoder threads it starts (AxSpawn)
    if (!in) { fprintf(stderr,"--in required\n"); return 1; }
#ifndef _WIN32
    if ((!strcmp(cmd,"c") || !strcmp(cmd,"d")) && ax_cli_stdin(in)) return 1;
#endif
    if (fq && (fast || cm || bwt || dense || ra || lvset)) { fprintf(stderr,"--profile fastq takes no level and no --ra\n"); return 1; }
    g_cli_fastq = fq;
    if (!strcmp(cmd,"c")) { if (!out) { fprintf(stderr,"--out required\n"); return 1; } return do_compress(in,out,thr,level); }
    if (!strcmp(cmd,"d")) { if (!out) { fprintf(stderr,"--out required (or - for stdout)\n"); return 1; } return strcmp(out,"-") ? ax_cli_decompress_file(in,out,thr) : do_decompress_stream(in,thr); }
    if (!strcmp(cmd,"t")) return do_test(in,thr,level);
    if (!strcmp(cmd,"r")) {
        if (!out) { fprintf(stderr,"--out required\n"); return 1; }
        if (reg_len==0) { fprintf(stderr,"--region OFFSET LENGTH required\n"); return 1; }
#ifdef ACEAPEX_CLI
        return do_region_cli(in,out,reg_off,reg_len);
#else
        fprintf(stderr,"r needs the library build (make); this binary was built from aceapex_main.cpp alone\n"); return 1;
#endif
    }
    return 1;
}
#endif // ACEAPEX_NO_MAIN
