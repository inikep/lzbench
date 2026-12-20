/*
	Kitten Red Compression Library
    AVX2-based decompressor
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

#include "KittenRed/decompressor_avx2.h"

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <memory.h>
#include <x86intrin.h>

#include "common_internal.h"
#include "offset_decode_defs_internal.h"
#include "extra_len_byte_decode_defs_internal.h"
#include "KittenRed/errors.h"

/*
	Checks for an uncompressed block at the current input position and copies it.
	Returns 0 if there's no uncompressed block, 1 if it was decoded, -1 on error.
*/
static inline int KittenRed_DecodeUncompressedBlock(const unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize, uint64_t* inputDataPos, uint64_t* outputDataPos)
{
    if (LIKELY(inputData[*inputDataPos] != KITTEN_RED_UNCOMPRESSED_BLOCK_MARKER))
        return 0;

    if (UNLIKELY(inputDataSize - *inputDataPos < KITTEN_RED_UNCOMPRESSED_BLOCK_HEADER_SIZE))
        return -1;

    uint32_t blockLength = *(const uint32_t*)(&inputData[*inputDataPos + 1]);
    *inputDataPos += KITTEN_RED_UNCOMPRESSED_BLOCK_HEADER_SIZE;

    if (UNLIKELY(blockLength > inputDataSize - *inputDataPos ||
        blockLength > outputDataSize - *outputDataPos))
        return -1;

    KittenRed_MemCopy64x_AVX(&outputData[*outputDataPos], &inputData[*inputDataPos], blockLength);
    *inputDataPos += blockLength;
    *outputDataPos += blockLength;

    return 1;
}

__attribute__((noinline, cold))
static bool KittenRed_CheckBlockDistances(const uint32_t* distances, const uint8_t* dataSliceLengths,
    uint64_t outputDataPos)
{
    for (int curToken = 0; curToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curToken++)
    {
        if (distances[curToken] > outputDataPos)
            return false;
        outputDataPos += dataSliceLengths[curToken];
    }

    return true;
}

// Returns the copy source of a token
static inline unsigned char* KittenRed_SelectSource(uint64_t inputPosShift, unsigned char* outPtr,
    uint64_t matchDistance, unsigned char* inPtr)
{
    uintptr_t matchMask = (uintptr_t)0 - (uintptr_t)(inputPosShift == 0);
    uintptr_t matchSource = (uintptr_t)outPtr - (uintptr_t)matchDistance;
    return (unsigned char*)((uintptr_t)inPtr + ((matchSource - (uintptr_t)inPtr) & matchMask));
}

static const uint8_t KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[KITTEN_RED_PACKED_TOKENS_LENGTH / 4] = {
    0, 4, 8, 12, 16, 20, 24, 28,
    1, 5, 9, 13, 17, 21, 25, 29,
    2, 6, 10, 14, 18, 22, 26, 30,
    3, 7, 11, 15, 19, 23, 27, 31,

    32, 36, 40, 44, 48, 52, 56, 60,
    33, 37, 41, 45, 49, 53, 57, 61,
    34, 38, 42, 46, 50, 54, 58, 62,
    35, 39, 43, 47, 51, 55, 59, 63,
};

// These functions are always inlined because of the GCC bug 54412 on 64-bit Windows

__attribute__((target("avx2"), always_inline))
static inline __m256i KittenRed_PackTokenTypesIntoBytes(__m256i tokenTypes)
{	
    // This approach is slightly faster on AMD CPUs, because VPMULLD instruction
    // is significantly faster there than on Intel ones, so I left it commented out:

    // __m256i packed = _mm256_mullo_epi32(tokenTypes, _mm256_set1_epi32(0x01041040));
    // return _mm256_srli_epi32(packed, 24);

    __m256i shifted1 = _mm256_srli_epi32(tokenTypes, 6);
    __m256i shifted2 = _mm256_srli_epi32(tokenTypes, 12);
    __m256i shifted3 = _mm256_srli_epi32(tokenTypes, 18);

    __m256i or1 = _mm256_or_si256(tokenTypes, shifted1);
    __m256i or2 = _mm256_or_si256(shifted2, shifted3);
    __m256i or3 = _mm256_or_si256(or1, or2);

    return _mm256_and_si256(or3, _mm256_set1_epi32(0xFF));
}

__attribute__((target("avx2"), always_inline))
static inline __m256i KittenRed_GetTokenTypeFromPackedTokens(__m256i tokens, __m256i tokenTypeMasks)
{
    __m256i shifted = _mm256_srli_epi16(tokens, 6);
    return _mm256_and_si256(shifted, tokenTypeMasks);
}

__attribute__((target("avx2"), always_inline))
static inline __m256i KittenRed_GetLowOffsetBitsFromPackedTokens(__m256i tokens, __m256i lowOffsetBitsMasks)
{
    __m256i shifted = _mm256_srli_epi16(tokens, 4);
    return _mm256_and_si256(shifted, lowOffsetBitsMasks);
}

__attribute__((target("avx2"), always_inline))
static inline void KittenRed_GenerateInputPosShiftMask(__m256i dataSliceLengths, uint8_t* maskAddr, __m256i matchMask)
{
    __m256i mask = _mm256_andnot_si256(matchMask, dataSliceLengths);
    _mm256_store_si256((__m256i*)maskAddr, mask);
}

/*
    Decompresses data from an input buffer and writes it to an output buffer.

    Returns KITTEN_RED_SUCCESS after writing exactly outputDataSize bytes.
    Possible error: KITTEN_RED_DECOMPRESSION_ERROR.
*/
__attribute__((target("avx2")))
int KittenRed_Decompress_AVX2(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize)
{
    uint64_t inputDataPos = 0, outputDataPos = 0;

    __attribute__((aligned(32))) uint8_t dataSliceLengths[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(32))) uint8_t inputPosShiftMask[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(32))) uint32_t offsets[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(32))) uint8_t lowOffsetBits[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(32))) uint8_t packedTokenTypes[KITTEN_RED_PACKED_TOKENS_LENGTH / 4];
    uint8_t longMatchMasks[KITTEN_RED_PACKED_TOKENS_LENGTH / 8];

    const __m256i matchDataSliceLengthMasks = _mm256_set1_epi8(0xF);
    const __m256i literalDataSliceLengthMasks = _mm256_set1_epi8(0x3F);
    const __m256i tokenTypeAndLowOffsetBitsMasks = _mm256_set1_epi8(0x3);
    const __m256i minMatchLengths = _mm256_set1_epi8(0x4);
    const __m256i lowOffsetBitsShuffleMask = _mm256_setr_epi32(
        0xFFFFFF00, 0xFFFFFF01, 0xFFFFFF02, 0xFFFFFF03,
        0xFFFFFF00, 0xFFFFFF01, 0xFFFFFF02, 0xFFFFFF03
    );
    const __m256i lowOffsetBitsPermuteMask = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m256i longMatchCountShuffleMask = _mm256_setr_epi64x(
        0xFFFFFFFFFFFFFFFF, 0x0000000000000000,
        0xFFFFFFFFFFFFFFFF, 0x0101010101010101
    );
    const __m256i maxExtraByteLengths = _mm256_set1_epi8((char)(KITTEN_RED_MAX_MATCH_LENGTH - KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD + 1));
    const __m256i zeros = _mm256_setzero_si256();

    __m256i errorRegister = _mm256_setzero_si256();

    const uint64_t inputInnerSafeDistanceStart = (inputDataSize < KITTEN_RED_INNER_SAFE_DISTANCE) ? 0 : inputDataSize - KITTEN_RED_INNER_SAFE_DISTANCE;
    const uint64_t outputInnerSafeDistanceStart = (outputDataSize < KITTEN_RED_INNER_SAFE_DISTANCE) ? 0 : outputDataSize - KITTEN_RED_INNER_SAFE_DISTANCE;

    while (LIKELY(outputDataPos < outputDataSize && inputDataPos < inputDataSize))
    {
        // Uncompressed data block
        int uncompressedBlock = KittenRed_DecodeUncompressedBlock(inputData, outputData,
            inputDataSize, outputDataSize, &inputDataPos, &outputDataPos);
        if (UNLIKELY(uncompressedBlock != 0))
        {
            if (uncompressedBlock < 0) return KITTEN_RED_DECOMPRESSION_ERROR;
            continue;
        }

        // Decode tokens
        int decodedDataOffset = 0;
        int curPackedTokenTypesOffset = 0;
        UNROLL_FULL
        while (LIKELY(decodedDataOffset < KITTEN_RED_PACKED_TOKENS_LENGTH))
        {
            __m256i packedTokenTypesVec;
            __builtin_prefetch(&inputData[inputDataPos]);
            UNROLL_FULL
            for (int curPackedTokenTypeVecIndex = 0; curPackedTokenTypeVecIndex < 4; curPackedTokenTypeVecIndex++)
            {
                __m256i packedTokens = _mm256_loadu_si256((const __m256i*)(&inputData[inputDataPos]));
                __m256i tokenTypesVec = KittenRed_GetTokenTypeFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
                __m256i matchMask = _mm256_cmpgt_epi8(tokenTypesVec, zeros);

                __m256i lowOffsetBitsVec = KittenRed_GetLowOffsetBitsFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
                lowOffsetBitsVec = _mm256_permutevar8x32_epi32(_mm256_and_si256(lowOffsetBitsVec, matchMask), lowOffsetBitsPermuteMask);
                _mm256_store_si256((__m256i*)(lowOffsetBits + decodedDataOffset), lowOffsetBitsVec);

                __m256i dataSliceLengthsVec = _mm256_and_si256(packedTokens, matchDataSliceLengthMasks);
                __m256i matchDataSliceLengthsVec = _mm256_and_si256(dataSliceLengthsVec, matchMask);

                __m256i longMatchMask = _mm256_cmpeq_epi8(matchDataSliceLengthsVec, matchDataSliceLengthMasks);
                *((uint32_t*)(&longMatchMasks[decodedDataOffset / 8])) = _mm256_movemask_epi8(longMatchMask);
                
                matchDataSliceLengthsVec = _mm256_add_epi8(matchDataSliceLengthsVec, minMatchLengths);

                dataSliceLengthsVec = _mm256_blendv_epi8(_mm256_and_si256(packedTokens, literalDataSliceLengthMasks),
                    matchDataSliceLengthsVec, matchMask);

                KittenRed_GenerateInputPosShiftMask(dataSliceLengthsVec, inputPosShiftMask + decodedDataOffset, matchMask);

                _mm256_store_si256((__m256i*)(dataSliceLengths + decodedDataOffset), dataSliceLengthsVec);

                // We need packed token types to decode offsets later
                switch (curPackedTokenTypeVecIndex)
                {
                    case 0:
                        packedTokenTypesVec = KittenRed_PackTokenTypesIntoBytes(tokenTypesVec);
                        break;
                    case 1:
                        packedTokenTypesVec = _mm256_or_si256(packedTokenTypesVec, 
                            _mm256_slli_si256(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 1));
                        break;
                    case 2:
                        packedTokenTypesVec = _mm256_or_si256(packedTokenTypesVec, 
                            _mm256_slli_si256(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 2));
                        break;
                    case 3:
                        packedTokenTypesVec = _mm256_or_si256(packedTokenTypesVec, 
                            _mm256_slli_si256(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 3));
                        break;
                }

                decodedDataOffset += 32;
                inputDataPos += 32;
            }

            _mm256_store_si256((__m256i*)(packedTokenTypes + curPackedTokenTypesOffset), packedTokenTypesVec);
            curPackedTokenTypesOffset += 32;
        }

        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        __builtin_prefetch(&inputData[inputDataPos]);

        // Decode extra length bytes
        UNROLL_FULL
        for (int i = 0; i < KITTEN_RED_PACKED_TOKENS_LENGTH / 8; i += 4)
        {
            uint32_t matchCount1 = __builtin_popcount(longMatchMasks[i]);
            uint32_t matchCount2 = __builtin_popcount(*((uint16_t*)(&longMatchMasks[i])));
            uint32_t matchCount3 = __builtin_popcount(longMatchMasks[i + 2]);
            uint32_t matchCount4 = __builtin_popcount(*((uint16_t*)(&longMatchMasks[i + 2])));
            
            __m128i extraLenBytesVecLow = _mm_loadu_si128((const __m128i_u*)(&inputData[inputDataPos]));
            __m128i extraLenBytesVecHigh = _mm_loadu_si128((const __m128i_u*)(&inputData[inputDataPos + matchCount2]));
            __m256i extraLenBytesVec = _mm256_set_m128i(extraLenBytesVecHigh, extraLenBytesVecLow);
           
            __m256i extraLenByteShuffleMask = _mm256_setr_epi64x(
                *((uint64_t*)(KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i]])),
                *((uint64_t*)(KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i + 1]])),
                *((uint64_t*)(KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i + 2]])),
                *((uint64_t*)(KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i + 3]]))
            );
            __m256i extraLenByteShuffleMaskAdjust = _mm256_shuffle_epi8(_mm256_set1_epi16((matchCount3 << 8) | matchCount1),
                longMatchCountShuffleMask);
            extraLenByteShuffleMask = _mm256_add_epi8(extraLenByteShuffleMask, extraLenByteShuffleMaskAdjust);

            extraLenBytesVec = _mm256_shuffle_epi8(extraLenBytesVec, extraLenByteShuffleMask);
            errorRegister = _mm256_or_si256(errorRegister, _mm256_cmpeq_epi8(
                _mm256_max_epu8(extraLenBytesVec, maxExtraByteLengths), extraLenBytesVec));

            __m256i dataSliceLengthsVec = _mm256_load_si256((const __m256i*)(&dataSliceLengths[i * 8]));
            dataSliceLengthsVec = _mm256_add_epi8(dataSliceLengthsVec, extraLenBytesVec);
            _mm256_store_si256((__m256i*)(&dataSliceLengths[i * 8]), dataSliceLengthsVec);

            inputDataPos += matchCount2 + matchCount4;
        }

        if (UNLIKELY(!_mm256_testz_si256(errorRegister, errorRegister))) return KITTEN_RED_DECOMPRESSION_ERROR;
        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        __builtin_prefetch(&inputData[inputDataPos]);

        // Decode offsets
        __m256i lowOffsetBitsVec = _mm256_undefined_si256();
        __m256i maxDistanceVec = _mm256_setzero_si256();
        UNROLL_FULL
        for (int i = 0; i < (KITTEN_RED_PACKED_TOKENS_LENGTH / 4); i += 2)
        {
            __m256i shuffleMask = _mm256_set_m128i(
                _mm_load_si128((const __m128i*)KITTEN_RED_OFFSET_DECODE_SHUFFLE_MASKS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i + 1]]]),
                _mm_load_si128((const __m128i*)KITTEN_RED_OFFSET_DECODE_SHUFFLE_MASKS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i]]])
            );
            
            __m256i decodedOffsets = _mm256_set_m128i(
                _mm_loadu_si128((const __m128i_u*)(&inputData[inputDataPos + 
                    KITTEN_RED_PACKED_OFFSETS_LENGTHS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i]]]])),
                _mm_loadu_si128((const __m128i_u*)(&inputData[inputDataPos]))
            );

            decodedOffsets = _mm256_slli_epi32(_mm256_shuffle_epi8(decodedOffsets, shuffleMask), 2);

            if (i % 8 == 0)
                lowOffsetBitsVec = _mm256_load_si256((const __m256i*)(&lowOffsetBits[i * 4]));
            else
                lowOffsetBitsVec = _mm256_srli_si256(lowOffsetBitsVec, 4);

            decodedOffsets = _mm256_or_si256(_mm256_shuffle_epi8(lowOffsetBitsVec, lowOffsetBitsShuffleMask), decodedOffsets);
            
            // Match distance from the end of the match
            __m256i tokenLengths = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(&dataSliceLengths[i * 4])));
            __m256i tokenShifts = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(&inputPosShiftMask[i * 4])));
            decodedOffsets = _mm256_sub_epi32(_mm256_add_epi32(decodedOffsets, tokenLengths), tokenShifts);
            _mm256_store_si256((__m256i*)(&offsets[i * 4]), decodedOffsets);
            maxDistanceVec = _mm256_max_epu32(maxDistanceVec, decodedOffsets);

            inputDataPos += KITTEN_RED_PACKED_OFFSETS_LENGTHS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i]]] + 
                KITTEN_RED_PACKED_OFFSETS_LENGTHS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i + 1]]];
        }

        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        // Decode data
        if (LIKELY(inputDataPos < inputInnerSafeDistanceStart && outputDataPos < outputInnerSafeDistanceStart))
        {
            // Every token starts at or after outputDataPos, so if the block's largest distance
            // fits there, all of its matches do
            __m128i maxDistance128 = _mm_max_epu32(_mm256_castsi256_si128(maxDistanceVec),
                _mm256_extracti128_si256(maxDistanceVec, 1));
            maxDistance128 = _mm_max_epu32(maxDistance128, _mm_shuffle_epi32(maxDistance128, _MM_SHUFFLE(1, 0, 3, 2)));
            maxDistance128 = _mm_max_epu32(maxDistance128, _mm_shuffle_epi32(maxDistance128, _MM_SHUFFLE(2, 3, 0, 1)));

            if (UNLIKELY((uint32_t)_mm_cvtsi128_si32(maxDistance128) > outputDataPos) &&
                !KittenRed_CheckBlockDistances(offsets, dataSliceLengths, outputDataPos))
                return KITTEN_RED_DECOMPRESSION_ERROR;

            unsigned char* inPtr = inputData + inputDataPos;
            unsigned char* outPtr = outputData + outputDataPos;

            uint64_t dataSliceLength = dataSliceLengths[0];
            uint64_t inputPosShift = inputPosShiftMask[0];
            uint64_t matchDistance = offsets[0];

            unsigned char* curSourcePtr = KittenRed_SelectSource(inputPosShift, outPtr, matchDistance, inPtr);

            UNROLL_COUNT(16)
            for (int curPackedToken = 1; curPackedToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curPackedToken++)
            {
                uint64_t nextDataSliceLength = dataSliceLengths[curPackedToken];
                uint64_t nextInputPosShift = inputPosShiftMask[curPackedToken];
                matchDistance = offsets[curPackedToken];

                unsigned char* nextOutPtr = outPtr + dataSliceLength;
                unsigned char* nextInPtr = inPtr + inputPosShift;

                unsigned char* nextSourcePtr = KittenRed_SelectSource(nextInputPosShift, nextOutPtr, matchDistance, nextInPtr);
                KittenRed_MemCopy256_AVX(outPtr, curSourcePtr, dataSliceLength);

                curSourcePtr = nextSourcePtr;
                dataSliceLength = nextDataSliceLength;
                inputPosShift = nextInputPosShift;
                inPtr = nextInPtr;
                outPtr = nextOutPtr;
            }

            KittenRed_MemCopy256_AVX(outPtr, curSourcePtr, dataSliceLength);
            inputDataPos = (uint64_t)(inPtr - inputData) + inputPosShift;
            outputDataPos = (uint64_t)(outPtr - outputData) + dataSliceLength;
        }
        else
        {
            UNROLL_COUNT(4)
            for (int curPackedToken = 0; curPackedToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curPackedToken++)
            {
                if (inputDataPos > inputDataSize || outputDataPos > outputDataSize) return KITTEN_RED_DECOMPRESSION_ERROR;
                
                uint8_t dataSliceLength = dataSliceLengths[curPackedToken];
                uint32_t matchOffset = offsets[curPackedToken];
                bool isMatch = inputPosShiftMask[curPackedToken] == 0;

                if (UNLIKELY(matchOffset > outputDataPos)) return KITTEN_RED_DECOMPRESSION_ERROR;

                KittenRed_MemCopy256_AVX(&outputData[outputDataPos], (isMatch) ? &outputData[outputDataPos] -
                    matchOffset : &inputData[inputDataPos], dataSliceLength);

                inputDataPos += inputPosShiftMask[curPackedToken];
                outputDataPos += dataSliceLength;
            }
        }
    }

    if (inputDataPos != inputDataSize || outputDataPos != outputDataSize)
        return KITTEN_RED_DECOMPRESSION_ERROR;

    return KITTEN_RED_SUCCESS;
}
