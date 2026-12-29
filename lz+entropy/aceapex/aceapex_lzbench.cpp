// ACEAPEX lzbench integration — clean C API
#include "../../bench/codecs.h"
#include "aceapex.h"
#include "aceapex_api.cpp"
#include <stdlib.h>
#include <string.h>

struct AcepxState { int threads; int level; };

// level is the level of aceapex_compress (aceapex.h)
static char* aceapex_state(int level, size_t threads) {
    AcepxState* s = (AcepxState*)malloc(sizeof(AcepxState));
    if (!s) return nullptr;
    s->threads = threads > 0 ? (int)threads : 1;
    s->level   = level;
    return (char*)s;
}

// aceapex: the default profile (header version 2), levels 1..4 = aceapex_compress levels 11..14
// (the numbering of aceapex 2.8.0; until 2.7.x they were its levels 1..4)
char* lzbench_aceapex_init(size_t insize, size_t level, size_t threads) {
    return aceapex_state((level > 0 ? (int)level : 2) + 10, threads);
}

void lzbench_aceapex_deinit(char* workmem) { free(workmem); }

int64_t lzbench_aceapex_compress(char* inbuf, size_t insize,
                                  char* outbuf, size_t outsize,
                                  codec_options_t* opts) {
    AcepxState* s = (AcepxState*)opts->work_mem;
    if (!s) return -1;
    int thr = opts->threads > 0 ? opts->threads : s->threads;
    int64_t r = aceapex_compress(inbuf, insize, outbuf, outsize, s->level, thr);
    return r >= 0 ? r : -1;
}

int64_t lzbench_aceapex_decompress(char* inbuf, size_t insize,
                                    char* outbuf, size_t outsize,
                                    codec_options_t* opts) {
    AcepxState* s = (AcepxState*)opts->work_mem;
    // thr == 1 (lzbench -T: one codec copy per pool thread) decodes on the calling
    // thread and spawns nothing; -I# gives the codec its own budget.
    int thr = opts->threads > 0 ? opts->threads : (s ? s->threads : 1);
    int64_t r = aceapex_decompress_mt(inbuf, insize, outbuf, outsize, thr);
    return r >= 0 ? r : -1;
}

// aceapex_fast: the FAST profile (aceapex 2.4.0, header version 3), levels 1..9 = aceapex_compress levels 1..9
// (the numbering of aceapex 2.8.0; until 2.7.x levels 1..8 were its levels 11..18). Level 9 (2.8.x) is the parse
// of level 8 solved again for decoding speed, with matches of at most 32 bytes.
char* lzbench_aceapex_fast_init(size_t insize, size_t level, size_t threads) {
    return aceapex_state(level > 0 ? (int)level : 1, threads);
}

// aceapex_cm: the CM profile (aceapex 2.7.0, context mixing), levels 1..2 = aceapex_compress levels 23 and 21:
// 23 is model 4 (2.9.0: smaller tables, faster decoding), 21 is model 3
char* lzbench_aceapex_cm_init(size_t insize, size_t level, size_t threads) {
    return aceapex_state(level == 2 ? 21 : 23, threads);
}
