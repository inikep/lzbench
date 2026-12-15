/*
	Kitten Red Compression Library
    Internal common definitions
	Copyright (C) 2025-2026 Nazar Fedorenko

	Licensed under the BSD 2-Clause License.

	Redistribution and use in source and binary forms, with or without modification, are permitted 
	provided that the following conditions are met:

	1. Redistributions of source code must retain the above copyright notice, this list of conditions 
	and the following disclaimer.

	2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions 
	and the following disclaimer in the documentation and/or other materials provided with the distribution.

	THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED 
	WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A 
	PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR 
	ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT 
	LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS 
	INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR 
	TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
	ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#pragma once

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
	#include <x86intrin.h>
#endif

// Large file (over 4 GB) support
#define __USE_LARGEFILE64
#define _LARGEFILE_SOURCE
#define _LARGEFILE64_SOURCE

#include <sys/stat.h>

#ifndef _WIN32
	#define _stat64 stat64
#endif

#define KITTEN_RED_MAX_LITERAL_LENGTH 63
#define KITTEN_RED_MAX_MATCH_LENGTH 255
#define KITTEN_RED_MIN_MATCH_LENGTH 4
#define KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD 19

#define KITTEN_RED_SAFE_DISTANCE 1024
#define KITTEN_RED_INNER_SAFE_DISTANCE 70000

#define KITTEN_RED_TOKEN_LITERAL 0
#define KITTEN_RED_TOKEN_MATCH_8BIT 1
#define KITTEN_RED_TOKEN_MATCH_16BIT 2
#define KITTEN_RED_TOKEN_MATCH_24BIT 3

#define KITTEN_RED_MAX_8BIT_OFFSET 255
#define KITTEN_RED_MAX_16BIT_OFFSET 65535
#define KITTEN_RED_MAX_24BIT_OFFSET 16777215

#define KITTEN_RED_MIN_MATCH_OFFSET 0

#define KITTEN_RED_PACKED_TOKENS_LENGTH 256 

#define KITTEN_RED_TOKEN_TYPES 4
static const uint32_t KITTEN_RED_OFFSET_MASKS[KITTEN_RED_TOKEN_TYPES] = 
    { 0, 255, 65535, 16777215 };

#define KITTEN_RED_FILE_IO_CHUNK_SIZE 4194304

// Branch prediction optimization
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

#define DO_PRAGMA_(x) _Pragma(#x)
#define DO_PRAGMA(x) DO_PRAGMA_(x)

#if defined(__clang__)
    #define UNROLL_COUNT(n) DO_PRAGMA(clang loop unroll_count(n))
    #define UNROLL_FULL DO_PRAGMA(unroll)
#elif defined(__GNUC__)
    #define UNROLL_COUNT(n) DO_PRAGMA(GCC unroll n)
    #define UNROLL_FULL DO_PRAGMA(GCC unroll 4) // 4 works best for GCC
#else
    #define UNROLL_COUNT(n)
    #define UNROLL_FULL
#endif

// File format related

#define KITTEN_RED_SIGNATURE_SIZE 9
#define KITTEN_RED_VERSION_OFFSET KITTEN_RED_SIGNATURE_SIZE
#define KITTEN_RED_DATA_SIZE_OFFSET 16
#define KITTEN_RED_FILE_HEADER_SIZE 24

static const unsigned char KITTEN_RED_SIGNATURE[KITTEN_RED_SIGNATURE_SIZE] =
    { 'k', 'i', 't', 't', 'e', 'n', 0xFF, 0x00, 0x00 };
static const uint16_t KITTEN_RED_BYTESTREAM_VERSION = 0;

#define KITTEN_RED_UNCOMPRESSED_BLOCK_MARKER 0
#define KITTEN_RED_UNCOMPRESSED_BLOCK_HEADER_SIZE (1 + sizeof(uint32_t))
#define KITTEN_RED_MAX_UNCOMPRESSED_BLOCK_LENGTH UINT32_MAX

// Custom vectorized memory copy functions that copy data in batches of 64

__attribute__((target("sse2")))
static inline void KittenRed_MemCopy64x_SSE2(unsigned char* dst, const unsigned char* src, uint64_t size)
{
    for (uint64_t offset = 0; offset < size; offset += 64)
    {
        __m128i data1 = _mm_loadu_si128((const __m128i_u*)(src + offset));
        __m128i data2 = _mm_loadu_si128((const __m128i_u*)(src + offset + 16));
        __m128i data3 = _mm_loadu_si128((const __m128i_u*)(src + offset + 32));
        __m128i data4 = _mm_loadu_si128((const __m128i_u*)(src + offset + 48));
        _mm_storeu_si128((__m128i_u*)(dst + offset), data1);
        _mm_storeu_si128((__m128i_u*)(dst + offset + 16), data2);
        _mm_storeu_si128((__m128i_u*)(dst + offset + 32), data3);
        _mm_storeu_si128((__m128i_u*)(dst + offset + 48), data4);
    }
}

__attribute__((target("avx")))
static inline void KittenRed_MemCopy64x_AVX(unsigned char* dst, const unsigned char* src, uint64_t size)
{
    for (uint64_t offset = 0; offset < size; offset += 64)
    {
        __m256i data1 = _mm256_lddqu_si256((const __m256i_u*)(src + offset));
        __m256i data2 = _mm256_lddqu_si256((const __m256i_u*)(src + offset + 32));
        _mm256_storeu_si256((__m256i_u*)(dst + offset), data1);
        _mm256_storeu_si256((__m256i_u*)(dst + offset + 32), data2);
    }
}

// Custom vectorized memory copy functions capable of copying up to 256 bytes

__attribute__((target("avx")))
static inline void KittenRed_MemCopy256_AVX(unsigned char* dst, unsigned char* src, unsigned short size)
{
    _mm256_storeu_si256((__m256i_u*)dst, _mm256_lddqu_si256((const __m256i_u*)src));
    if (size <= 32) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 32), _mm256_lddqu_si256((const __m256i_u*)(src + 32)));
    if (size <= 64) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 64), _mm256_lddqu_si256((const __m256i_u*)(src + 64)));
    if (size <= 96) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 96), _mm256_lddqu_si256((const __m256i_u*)(src + 96)));
    if (size <= 128) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 128), _mm256_lddqu_si256((const __m256i_u*)(src + 128)));
    if (size <= 160) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 160), _mm256_lddqu_si256((const __m256i_u*)(src + 160)));
    if (size <= 192) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 192), _mm256_lddqu_si256((const __m256i_u*)(src + 192)));
    if (size <= 224) return;
    _mm256_storeu_si256((__m256i_u*)(dst + 224), _mm256_lddqu_si256((const __m256i_u*)(src + 224)));
}

__attribute__((target("sse2")))
static inline void KittenRed_MemCopy256_SSE2(unsigned char* dst, unsigned char* src, unsigned short size)
{
    __m128i data1 = _mm_loadu_si128((const __m128i_u*)src);
    _mm_storeu_si128((__m128i_u*)dst, data1);

    if (LIKELY(size <= 16)) return;

    __m128i data2 = _mm_loadu_si128((const __m128i_u*)(src + 16));
    __m128i data3 = _mm_loadu_si128((const __m128i_u*)(src + 32));
    __m128i data4 = _mm_loadu_si128((const __m128i_u*)(src + 48));
    _mm_storeu_si128((__m128i_u*)(dst + 16), data2);
    _mm_storeu_si128((__m128i_u*)(dst + 32), data3);
    _mm_storeu_si128((__m128i_u*)(dst + 48), data4);

    if (LIKELY(size <= 64)) return;
    _mm_storeu_si128((__m128i_u*)(dst + 64), _mm_loadu_si128((const __m128i_u*)(src + 64)));
    _mm_storeu_si128((__m128i_u*)(dst + 80), _mm_loadu_si128((const __m128i_u*)(src + 80)));

    if (size <= 96) return;
    _mm_storeu_si128((__m128i_u*)(dst + 96), _mm_loadu_si128((const __m128i_u*)(src + 96)));
    _mm_storeu_si128((__m128i_u*)(dst + 112), _mm_loadu_si128((const __m128i_u*)(src + 112)));

    if (size <= 128) return;
    _mm_storeu_si128((__m128i_u*)(dst + 128), _mm_loadu_si128((const __m128i_u*)(src + 128)));
    _mm_storeu_si128((__m128i_u*)(dst + 144), _mm_loadu_si128((const __m128i_u*)(src + 144)));

    if (size <= 160) return;
    _mm_storeu_si128((__m128i_u*)(dst + 160), _mm_loadu_si128((const __m128i_u*)(src + 160)));
    _mm_storeu_si128((__m128i_u*)(dst + 176), _mm_loadu_si128((const __m128i_u*)(src + 176)));

    if (size <= 192) return;
    _mm_storeu_si128((__m128i_u*)(dst + 192), _mm_loadu_si128((const __m128i_u*)(src + 192)));
    _mm_storeu_si128((__m128i_u*)(dst + 208), _mm_loadu_si128((const __m128i_u*)(src + 208)));

    if (size <= 224) return;
    _mm_storeu_si128((__m128i_u*)(dst + 224), _mm_loadu_si128((const __m128i_u*)(src + 224)));
    _mm_storeu_si128((__m128i_u*)(dst + 240), _mm_loadu_si128((const __m128i_u*)(src + 240)));
}

static inline void KittenRed_MemCopy256(unsigned char* dst, unsigned char* src, unsigned short size)
{
    #if defined(__AVX__)
        KittenRed_MemCopy256_AVX(dst, src, size);
    #elif defined(__SSE__)
        KittenRed_MemCopy256_SSE2(dst, src, size);
    #else
        memcpy(dst, src, size);
    #endif
}

// Custom memory compare function that compares data up to 255 bytes

#define KITTEN_RED_MEM_COMPARE_SPAN (KITTEN_RED_MAX_MATCH_LENGTH + 1)

static inline uint32_t KittenRed_MemCompare(const unsigned char* src1, const unsigned char* src2)
{
    #if defined(__AVX2__)
        for (uint32_t offset = 0; offset < KITTEN_RED_MEM_COMPARE_SPAN; offset += 32)
        {
            uint32_t diffMask = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                _mm256_loadu_si256((const __m256i_u*)(src1 + offset)),
                _mm256_loadu_si256((const __m256i_u*)(src2 + offset))));

            if (diffMask != 0)
                return offset + __builtin_ctz(diffMask); // Bit scan forward
        }
    #elif defined(__SSE2__)
        for (uint32_t offset = 0; offset < KITTEN_RED_MEM_COMPARE_SPAN; offset += 16)
        {
            uint32_t diffMask = (~(uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(
                _mm_loadu_si128((const __m128i_u*)(src1 + offset)),
                _mm_loadu_si128((const __m128i_u*)(src2 + offset))))) & 0xFFFF;

            if (diffMask != 0)
                return offset + __builtin_ctz(diffMask); // Bit scan forward
        }
    #else
        for (uint32_t offset = 0; offset < KITTEN_RED_MEM_COMPARE_SPAN; offset += 8)
        {
            uint64_t a, b;
            memcpy(&a, src1 + offset, sizeof(a));
            memcpy(&b, src2 + offset, sizeof(b));

            // XOR compare
            uint64_t diff = a ^ b;
            if (diff != 0)
                return offset + (__builtin_ctzll(diff) >> 3); // Bit scan forward
        }
    #endif

    // All 255 bytes are equal
    return KITTEN_RED_MAX_MATCH_LENGTH;
}

/*
    Returns true if a buffer of this size can be allocated: on 32-bit platforms
    malloc() takes a 32-bit size_t, which would truncate a 64-bit size
*/
static inline bool KittenRed_FitsSizeT(uint64_t size)
{
    #if SIZE_MAX < UINT64_MAX
        return size <= SIZE_MAX;
    #else
        (void)size;
        return true;
    #endif
}

static inline bool KittenRed_WriteFile(unsigned char* buffer, uint64_t bufferSize, FILE* file)
{
	uint64_t wholeChunks = bufferSize / KITTEN_RED_FILE_IO_CHUNK_SIZE;
	
	// Write whole chunks
	for (uint64_t curChunk = 0; curChunk < wholeChunks; curChunk++)
	{
		if (fwrite(buffer, 1, KITTEN_RED_FILE_IO_CHUNK_SIZE, file) < KITTEN_RED_FILE_IO_CHUNK_SIZE)
			return false;
		
		buffer += KITTEN_RED_FILE_IO_CHUNK_SIZE;
	}
	
	// Write remainder
	uint64_t remainder = bufferSize % KITTEN_RED_FILE_IO_CHUNK_SIZE;
	if (remainder != 0)
	{
		if (fwrite(buffer, 1, remainder, file) < remainder)
			return false;
	}
	
	return true;
}