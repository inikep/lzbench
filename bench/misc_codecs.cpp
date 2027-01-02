/*
 * Copyright (c) Przemyslaw Skibinski <inikep@gmail.com>
 * All rights reserved.
 *
 * This source code is dual-licensed under the GPLv2 and GPLv3 licenses.
 * For additional details, refer to the LICENSE file located in the root
 * directory of this source tree.
 *
 * misc_codecs.cpp: codecs that are neither LZ, BWT nor PPM/CM (glza, skim), and cudaMemcpy
 */

#include "codecs.h"
#include <stdio.h> // FILE


#ifdef BENCH_HAS_CUDA
#include <cuda_runtime.h>

char* lzbench_cuda_init(size_t insize, size_t, size_t)
{
    char* workmem = NULL;
    // Report failure (no CUDA device, out of device memory) so that lzbench skips
    // the codec. Without this the cudaMemcpy calls below silently do nothing and
    // the codec is reported as a decompression ERROR.
    if (cudaMalloc(& workmem, insize) != cudaSuccess) return NULL;
    return workmem;
}

void lzbench_cuda_deinit(char* workmem)
{
    cudaFree(workmem);
}

int64_t lzbench_cuda_memcpy(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    cudaMemcpy(codec_options->work_mem, inbuf, insize, cudaMemcpyHostToDevice);
    cudaMemcpy(outbuf, codec_options->work_mem, insize, cudaMemcpyDeviceToHost);
    return insize;
}

#endif // BENCH_HAS_CUDA



#ifndef BENCH_REMOVE_GLZA
#include "misc/glza/GLZAcomp.h"
#include "misc/glza/GLZAdecode.h"

// GLZAmodel.c counts the base symbols of a stream in this global and never sets it back to 0.
// The GLZA tool runs once per process; lzbench calls the coder many times, so it resets the
// count itself before each call.
extern "C" uint8_t NumBaseSymbols;

int64_t lzbench_glza_compress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    NumBaseSymbols = 0;
    if (GLZAcomp(insize, (uint8_t *)inbuf, &outsize, (uint8_t *)outbuf, (FILE *)0, NULL) == 0) return(0);
    return outsize;
}

int64_t lzbench_glza_decompress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    NumBaseSymbols = 0;
    if (GLZAdecode(insize, (uint8_t *)inbuf, &outsize, (uint8_t *)outbuf, (FILE *)0, NULL) == 0) return(0);
    return outsize;
}

#endif // BENCH_REMOVE_GLZA



#ifndef BENCH_REMOVE_PMX
#include "misc/pmx/pmx.h"

int64_t lzbench_pmx_compress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    return pmx_compress(inbuf, insize, outbuf, outsize, codec_options->threads > 0 ? codec_options->threads : 1);
}

int64_t lzbench_pmx_decompress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    return pmx_decompress(inbuf, insize, outbuf, outsize, codec_options->threads > 0 ? codec_options->threads : 1);
}

#endif // BENCH_REMOVE_PMX

#ifndef BENCH_REMOVE_SKIM
extern "C" {
#include "misc/skim/skim.h"
}

struct lzbench_skim_state {
    skim_encoder_t* encoder;
    skim_decoder_t* decoder;
};

char* lzbench_skim_init(size_t insize, size_t level, size_t)
{
    lzbench_skim_state* state = (lzbench_skim_state*)malloc(sizeof(lzbench_skim_state));
    if (!state) return NULL;
    
    state->encoder = skim_encoder_create();
    state->decoder = skim_decoder_create();
    return (char*)state;
}

void lzbench_skim_deinit(char* workmem)
{
    lzbench_skim_state* state = (lzbench_skim_state*)workmem;
    if (state) {
        if (state->encoder) skim_encoder_destroy(state->encoder);
        if (state->decoder) skim_decoder_destroy(state->decoder);
        free(state);
    }
}

int64_t lzbench_skim_compress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    lzbench_skim_state* state = (lzbench_skim_state*)codec_options->work_mem;
    if (!state || !state->encoder) return 0;
    
    skim_encoder_reset(state->encoder);
    
    return skim_encoder_compress(state->encoder, (const uint8_t*)inbuf, insize, (uint8_t*)outbuf);
}

int64_t lzbench_skim_decompress(char *inbuf, size_t insize, char *outbuf, size_t outsize, codec_options_t *codec_options)
{
    lzbench_skim_state* state = (lzbench_skim_state*)codec_options->work_mem;
    if (!state || !state->decoder) return 0;

    skim_decoder_reset(state->decoder);
    
    size_t consumed = skim_decoder_decompress(state->decoder, (const uint8_t*)inbuf, insize, (uint8_t*)outbuf, outsize);
    if (consumed == 0) return 0;

    return skim_decoder_exact_output_length((const uint8_t*)inbuf, insize);
}
#endif // BENCH_REMOVE_SKIM
