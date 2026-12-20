/*
	Kitten Red Compression Library
    SSSE3-based decompressor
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

#include "KittenRed/decompressor_ssse3.h"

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

    KittenRed_MemCopy64x_SSE2(&outputData[*outputDataPos], &inputData[*inputDataPos], blockLength);
    *inputDataPos += blockLength;
    *outputDataPos += blockLength;

    return 1;
}

__attribute__((noinline, cold))
static bool KittenRed_CheckBlockOffsets(const uint32_t* offsets, const uint8_t* dataSliceLengths,
    const uint8_t* inputPosShifts, uint64_t outputDataPos)
{
    for (int curToken = 0; curToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curToken++)
    {
        if ((uint64_t)offsets[curToken] + dataSliceLengths[curToken] > outputDataPos + inputPosShifts[curToken])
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
    0, 4, 8, 12,
    1, 5, 9, 13,
    2, 6, 10, 14,
    3, 7, 11, 15,

    16, 20, 24, 28,
    17, 21, 25, 29,
    18, 22, 26, 30,
    19, 23, 27, 31,

    32, 36, 40, 44,
    33, 37, 41, 45,
    34, 38, 42, 46,
    35, 39, 43, 47,

    48, 52, 56, 60,
    49, 53, 57, 61,
    50, 54, 58, 62,
    51, 55, 59, 63,
};

__attribute__((target("ssse3")))
static inline __m128i KittenRed_PackTokenTypesIntoBytes(__m128i tokenTypes)
{	
    __m128i shifted1 = _mm_srli_epi32(tokenTypes, 6);
    __m128i shifted2 = _mm_srli_epi32(tokenTypes, 12);
    __m128i shifted3 = _mm_srli_epi32(tokenTypes, 18);

    __m128i or1 = _mm_or_si128(tokenTypes, shifted1);
    __m128i or2 = _mm_or_si128(shifted2, shifted3);
    __m128i or3 = _mm_or_si128(or1, or2);

    return _mm_and_si128(or3, _mm_set1_epi32(0xFF));
}

__attribute__((target("ssse3")))
static inline __m128i KittenRed_GetTokenTypeFromPackedTokens(__m128i tokens, __m128i tokenTypeMasks)
{
    __m128i shifted = _mm_srli_epi16(tokens, 6);
    return _mm_and_si128(shifted, tokenTypeMasks);
}

__attribute__((target("ssse3")))
static inline __m128i KittenRed_GetLowOffsetBitsFromPackedTokens(__m128i tokens, __m128i lowOffsetBitsMasks)
{
    __m128i shifted = _mm_srli_epi16(tokens, 4);
    return _mm_and_si128(shifted, lowOffsetBitsMasks);
}

__attribute__((target("ssse3")))
static inline void KittenRed_GenerateInputPosShiftMask(__m128i dataSliceLengths, uint8_t* maskAddr, __m128i matchMask)
{
    __m128i mask = _mm_andnot_si128(matchMask, dataSliceLengths);
    _mm_store_si128((__m128i*)maskAddr, mask);
}

__attribute__((target("ssse3")))
static inline __m128i KittenRed_Max32_SSE2(__m128i a, __m128i b)
{
    __m128i bGreater = _mm_cmpgt_epi32(b, a);
    return _mm_xor_si128(a, _mm_and_si128(_mm_xor_si128(a, b), bGreater));
}

/*
    Decompresses data from an input buffer and writes it to an output buffer.

    Returns KITTEN_RED_SUCCESS after writing exactly outputDataSize bytes.
    Possible error: KITTEN_RED_DECOMPRESSION_ERROR.
*/
__attribute__((target("ssse3")))
int KittenRed_Decompress_SSSE3(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize)
{
    uint64_t inputDataPos = 0, outputDataPos = 0;

    __attribute__((aligned(16))) uint8_t dataSliceLengths[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t inputPosShiftMask[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t lowOffsetBits[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint32_t offsets[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t packedTokenTypes[KITTEN_RED_PACKED_TOKENS_LENGTH / 4];
    uint8_t longMatchMasks[KITTEN_RED_PACKED_TOKENS_LENGTH / 8];

    const __m128i matchDataSliceLengthMasks = _mm_set1_epi8(0xF);
    const __m128i literalDataSliceLengthMasks = _mm_set1_epi8(0x3F);
    const __m128i tokenTypeAndLowOffsetBitsMasks = _mm_set1_epi8(0x3);
    const __m128i minMatchLengths = _mm_set1_epi8(KITTEN_RED_MIN_MATCH_LENGTH);
    const __m128i lowOffsetBitsShuffleMask = _mm_setr_epi32(0xFFFFFF00, 0xFFFFFF01, 0xFFFFFF02, 0xFFFFFF03);
    const __m128i maxExtraByteLengths = _mm_set1_epi8((char)(KITTEN_RED_MAX_MATCH_LENGTH - KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD + 1));
    const __m128i zeros = _mm_setzero_si128();

    __m128i errorRegister = _mm_setzero_si128();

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
            __m128i packedTokenTypesVec;
            __builtin_prefetch(&inputData[inputDataPos]);
            UNROLL_FULL
            for (int curPackedTokenTypeVecIndex = 0; curPackedTokenTypeVecIndex < 4; curPackedTokenTypeVecIndex++)
            {
                __m128i packedTokens = _mm_loadu_si128((const __m128i*)(&inputData[inputDataPos]));
                __m128i tokenTypesVec = KittenRed_GetTokenTypeFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
                __m128i matchMask = _mm_cmpgt_epi8(tokenTypesVec, zeros);

                __m128i lowOffsetBitsVec = KittenRed_GetLowOffsetBitsFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
                _mm_store_si128((__m128i*)(lowOffsetBits + decodedDataOffset), _mm_and_si128(lowOffsetBitsVec, matchMask));

                __m128i dataSliceLengthsVec = _mm_and_si128(packedTokens, matchDataSliceLengthMasks);
                __m128i matchDataSliceLengthsVec = _mm_and_si128(dataSliceLengthsVec, matchMask);

                __m128i longMatchMask = _mm_cmpeq_epi8(matchDataSliceLengthsVec, matchDataSliceLengthMasks);
                *((uint16_t*)(&longMatchMasks[decodedDataOffset / 8])) = _mm_movemask_epi8(longMatchMask);
                matchDataSliceLengthsVec = _mm_add_epi8(matchDataSliceLengthsVec, minMatchLengths);

                __m128i literalLengths = _mm_andnot_si128(matchMask, _mm_and_si128(packedTokens, literalDataSliceLengthMasks));
                dataSliceLengthsVec = _mm_or_si128(literalLengths, _mm_and_si128(matchDataSliceLengthsVec, matchMask));

                KittenRed_GenerateInputPosShiftMask(dataSliceLengthsVec, inputPosShiftMask + decodedDataOffset, matchMask);

                _mm_store_si128((__m128i*)(dataSliceLengths + decodedDataOffset), dataSliceLengthsVec);

                // We need packed token types to decode offsets later
                switch (curPackedTokenTypeVecIndex)
                {
                    case 0:
                        packedTokenTypesVec = KittenRed_PackTokenTypesIntoBytes(tokenTypesVec);
                        break;
                    case 1:
                        packedTokenTypesVec = _mm_or_si128(packedTokenTypesVec, 
                            _mm_slli_si128(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 1));
                        break;
                    case 2:
                        packedTokenTypesVec = _mm_or_si128(packedTokenTypesVec, 
                            _mm_slli_si128(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 2));
                        break;
                    case 3:
                        packedTokenTypesVec = _mm_or_si128(packedTokenTypesVec, 
                            _mm_slli_si128(KittenRed_PackTokenTypesIntoBytes(tokenTypesVec), 3));
                        break;
                }

                decodedDataOffset += 16;
                inputDataPos += 16;
            }

            _mm_store_si128((__m128i*)(packedTokenTypes + curPackedTokenTypesOffset), packedTokenTypesVec);
            curPackedTokenTypesOffset += 16;
        }

        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        __builtin_prefetch(&inputData[inputDataPos]);

        // Decode extra length bytes
        UNROLL_FULL
        for (int i = 0; i < KITTEN_RED_PACKED_TOKENS_LENGTH / 8; i += 2)
        {
            __m128i extraLenByteShuffleMaskLow = _mm_loadl_epi64((const __m128i*)
                (KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i]]));
            __m128i extraLenByteShuffleMaskHigh = _mm_loadl_epi64((const __m128i*)
                (KITTEN_RED_EXTRA_LEN_BYTES_SHUFFLE_MASKS[longMatchMasks[i + 1]]));
            extraLenByteShuffleMaskHigh = _mm_add_epi8(extraLenByteShuffleMaskHigh, 
                _mm_set1_epi8(KITTEN_RED_EXTRA_LEN_BYTES_BATCH_SIZES[longMatchMasks[i]]));
            __m128i extraLenByteShuffleMask = _mm_unpacklo_epi64(extraLenByteShuffleMaskLow, extraLenByteShuffleMaskHigh);
            
            __m128i extraLenBytesVec = _mm_loadu_si128((const __m128i_u*)(&inputData[inputDataPos]));
            extraLenBytesVec = _mm_shuffle_epi8(extraLenBytesVec, extraLenByteShuffleMask);
            errorRegister = _mm_or_si128(errorRegister, _mm_cmpeq_epi8(
                _mm_max_epu8(extraLenBytesVec, maxExtraByteLengths), extraLenBytesVec));

            __m128i dataSliceLengthsVec = _mm_load_si128((const __m128i*)(&dataSliceLengths[i * 8]));
            _mm_store_si128((__m128i*)(&dataSliceLengths[i * 8]), _mm_add_epi8(dataSliceLengthsVec, extraLenBytesVec));

            inputDataPos += KITTEN_RED_EXTRA_LEN_BYTES_BATCH_SIZES[longMatchMasks[i]] +
                KITTEN_RED_EXTRA_LEN_BYTES_BATCH_SIZES[longMatchMasks[i + 1]];
        }

        if (UNLIKELY(_mm_movemask_epi8(errorRegister) != 0)) return KITTEN_RED_DECOMPRESSION_ERROR;
        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        __builtin_prefetch(&inputData[inputDataPos]);

        // Decode offsets
        __m128i lowOffsetBitsVec = _mm_undefined_si128();
        __m128i maxOffsetVec = _mm_setzero_si128();
        UNROLL_FULL
        for (int i = 0; i < (KITTEN_RED_PACKED_TOKENS_LENGTH / 4); i++)
        {
            __m128i shuffleMask = _mm_load_si128((const __m128i*)(KITTEN_RED_OFFSET_DECODE_SHUFFLE_MASKS[
                packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i]]]));
            __m128i offsetBytes = _mm_loadu_si128((const __m128i*)(&inputData[inputDataPos]));
            
            __m128i decodedOffsets = _mm_slli_epi32(_mm_shuffle_epi8(offsetBytes, shuffleMask), 2);

            if (i % 4 == 0)
                lowOffsetBitsVec = _mm_load_si128((const __m128i*)(&lowOffsetBits[i * 4]));
            else
                lowOffsetBitsVec = _mm_srli_si128(lowOffsetBitsVec, 4);

            decodedOffsets = _mm_or_si128(_mm_shuffle_epi8(lowOffsetBitsVec, lowOffsetBitsShuffleMask), decodedOffsets);

            _mm_store_si128((__m128i*)(&offsets[i * 4]), decodedOffsets);
            maxOffsetVec = KittenRed_Max32_SSE2(maxOffsetVec, decodedOffsets);

            inputDataPos += KITTEN_RED_PACKED_OFFSETS_LENGTHS[packedTokenTypes[KITTEN_RED_PACKED_TOKEN_TYPES_INDICES[i]]];
        }

        if (UNLIKELY(inputDataPos > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        // Decode data
        if (LIKELY(inputDataPos < inputInnerSafeDistanceStart && outputDataPos < outputInnerSafeDistanceStart))
        {
            // Every token starts at or after outputDataPos and is at most 255 bytes long, so if the
            // block's largest offset + 255 fits there, all of its matches do
            maxOffsetVec = KittenRed_Max32_SSE2(maxOffsetVec, _mm_shuffle_epi32(maxOffsetVec, _MM_SHUFFLE(1, 0, 3, 2)));
            maxOffsetVec = KittenRed_Max32_SSE2(maxOffsetVec, _mm_shuffle_epi32(maxOffsetVec, _MM_SHUFFLE(2, 3, 0, 1)));

            if (UNLIKELY((uint64_t)(uint32_t)_mm_cvtsi128_si32(maxOffsetVec) + 255 > outputDataPos) &&
                !KittenRed_CheckBlockOffsets(offsets, dataSliceLengths, inputPosShiftMask, outputDataPos))
                return KITTEN_RED_DECOMPRESSION_ERROR;

            unsigned char* inPtr = inputData + inputDataPos;
            unsigned char* outPtr = outputData + outputDataPos;
            unsigned char* nextInPtr;
            unsigned char* nextOutPtr;
            unsigned char* nextSourcePtr;
            uint8_t nextDataSliceLength, nextInputPosShift;

            uint8_t dataSliceLength = dataSliceLengths[0];
            uint8_t inputPosShift = inputPosShiftMask[0];
            uint32_t matchOffset = offsets[0] + dataSliceLength;

            unsigned char* curSourcePtr = KittenRed_SelectSource(inputPosShift, outPtr, matchOffset, inPtr);

            UNROLL_COUNT(16)
            for (int curPackedToken = 1; curPackedToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curPackedToken++)
            {
                nextDataSliceLength = dataSliceLengths[curPackedToken];
                matchOffset = offsets[curPackedToken] + nextDataSliceLength;
                nextInputPosShift = inputPosShiftMask[curPackedToken];

                nextOutPtr = outPtr + dataSliceLength;
                nextInPtr = inPtr + inputPosShift;

                nextSourcePtr = KittenRed_SelectSource(nextInputPosShift, nextOutPtr, matchOffset, nextInPtr);
                KittenRed_MemCopy256_SSE2(outPtr, curSourcePtr, dataSliceLength);

                curSourcePtr = nextSourcePtr;
                dataSliceLength = nextDataSliceLength;
                inputPosShift = nextInputPosShift;
                inPtr = nextInPtr;
                outPtr = nextOutPtr;
            }

            KittenRed_MemCopy256_SSE2(outPtr, curSourcePtr, dataSliceLength);
            inputDataPos = (uint64_t)(inPtr - inputData) + inputPosShift;
            outputDataPos = (uint64_t)(outPtr - outputData) + dataSliceLength;
        }
        else
        {
            UNROLL_COUNT(4)
            for (int curPackedToken = 0; curPackedToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curPackedToken++)
            {   
                uint8_t dataSliceLength = dataSliceLengths[curPackedToken];
                uint32_t matchOffset = offsets[curPackedToken] + dataSliceLength;
                bool isMatch = inputPosShiftMask[curPackedToken] == 0;

                if (inputDataPos > inputDataSize || outputDataPos > outputDataSize) return KITTEN_RED_DECOMPRESSION_ERROR;
                if (UNLIKELY(matchOffset > outputDataPos + inputPosShiftMask[curPackedToken])) return KITTEN_RED_DECOMPRESSION_ERROR;

                KittenRed_MemCopy256_SSE2(&outputData[outputDataPos], (isMatch) ? &outputData[outputDataPos] -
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
