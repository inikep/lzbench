/*
	Kitten Red Compression Library
    SSE2-based decompressor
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

#include "KittenRed/decompressor_sse2.h"

#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <memory.h>
#include <x86intrin.h>

#include "common_internal.h"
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

__attribute__((target("sse2")))
static inline __m128i KittenRed_GetTokenTypeFromPackedTokens(__m128i tokens, __m128i tokenTypeMasks)
{
    __m128i shifted = _mm_srli_epi16(tokens, 6);
    return _mm_and_si128(shifted, tokenTypeMasks);
}

__attribute__((target("sse2")))
static inline __m128i KittenRed_GetLowOffsetBitsFromPackedTokens(__m128i tokens, __m128i lowOffsetBitsMasks)
{
    __m128i shifted = _mm_srli_epi16(tokens, 4);
    return _mm_and_si128(shifted, lowOffsetBitsMasks);
}

__attribute__((target("sse2")))
static inline void KittenRed_GenerateInputPosShiftMask(__m128i dataSliceLengths, uint8_t* maskAddr, __m128i matchMask)
{
    __m128i mask = _mm_andnot_si128(matchMask, dataSliceLengths);
    _mm_store_si128((__m128i*)maskAddr, mask);
}

/*
    Decompresses data from an input buffer and writes it to an output buffer.

    Returns KITTEN_RED_SUCCESS after writing exactly outputDataSize bytes.
    Possible error: KITTEN_RED_DECOMPRESSION_ERROR.
*/
__attribute__((target("sse2")))
int KittenRed_Decompress_SSE2(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize)
{
    uint64_t inputDataPos = 0, outputDataPos = 0;

    __attribute__((aligned(16))) uint8_t tokenTypes[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t dataSliceLengths[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t inputPosShiftMask[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t lowOffsetBits[KITTEN_RED_PACKED_TOKENS_LENGTH];
    __attribute__((aligned(16))) uint8_t longMatchFlags[KITTEN_RED_PACKED_TOKENS_LENGTH];

    const __m128i matchDataSliceLengthMasks = _mm_set1_epi8(0xF);
    const __m128i literalDataSliceLengthMasks = _mm_set1_epi8(0x3F);
    const __m128i tokenTypeAndLowOffsetBitsMasks = _mm_set1_epi8(0x3);
    const __m128i minMatchLengths = _mm_set1_epi8(KITTEN_RED_MIN_MATCH_LENGTH);
    const __m128i zeros = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi8(1);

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
        __m128i offsetLengthAccumulatorVec = _mm_setzero_si128();
        __m128i extraLengthByteAccumulatorVec = _mm_setzero_si128();
        UNROLL_FULL
        while (LIKELY(decodedDataOffset < KITTEN_RED_PACKED_TOKENS_LENGTH))
        {
            __m128i packedTokens = _mm_loadu_si128((const __m128i*)(&inputData[inputDataPos]));
            __m128i tokenTypesVec = KittenRed_GetTokenTypeFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
            _mm_store_si128((__m128i*)(tokenTypes + decodedDataOffset), tokenTypesVec);
            __m128i matchMask = _mm_cmpgt_epi8(tokenTypesVec, zeros);

            __m128i lowOffsetBitsVec = KittenRed_GetLowOffsetBitsFromPackedTokens(packedTokens, tokenTypeAndLowOffsetBitsMasks);
            _mm_store_si128((__m128i*)(lowOffsetBits + decodedDataOffset), _mm_and_si128(lowOffsetBitsVec, matchMask));

            __m128i dataSliceLengthsVec = _mm_and_si128(packedTokens, matchDataSliceLengthMasks);
            __m128i matchDataSliceLengthsVec = _mm_and_si128(dataSliceLengthsVec, matchMask);
            __m128i longMatchMask = _mm_cmpeq_epi8(matchDataSliceLengthsVec, matchDataSliceLengthMasks);
            matchDataSliceLengthsVec = _mm_add_epi8(matchDataSliceLengthsVec, minMatchLengths);
            __m128i literalLengths = _mm_andnot_si128(matchMask, _mm_and_si128(packedTokens, literalDataSliceLengthMasks));
            dataSliceLengthsVec = _mm_or_si128(literalLengths, _mm_and_si128(matchDataSliceLengthsVec, matchMask));

            __m128i longMatchFlagsVec = _mm_and_si128(ones, longMatchMask);
            offsetLengthAccumulatorVec = _mm_add_epi8(offsetLengthAccumulatorVec, tokenTypesVec);
            extraLengthByteAccumulatorVec = _mm_add_epi8(extraLengthByteAccumulatorVec, longMatchFlagsVec);
            _mm_store_si128((__m128i*)(longMatchFlags + decodedDataOffset), longMatchFlagsVec);

            KittenRed_GenerateInputPosShiftMask(dataSliceLengthsVec, inputPosShiftMask + decodedDataOffset, matchMask);

            _mm_store_si128((__m128i*)(dataSliceLengths + decodedDataOffset), dataSliceLengthsVec);

            decodedDataOffset += 16;
            inputDataPos += 16;
        }

        offsetLengthAccumulatorVec = _mm_sad_epu8(offsetLengthAccumulatorVec, zeros);
		uint32_t offsetBytesCount = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(offsetLengthAccumulatorVec,
			_mm_srli_si128(offsetLengthAccumulatorVec, 8)));
        extraLengthByteAccumulatorVec = _mm_sad_epu8(extraLengthByteAccumulatorVec, zeros);
		uint32_t extraLenBytesCount = (uint32_t)_mm_cvtsi128_si32(_mm_add_epi64(extraLengthByteAccumulatorVec,
			_mm_srli_si128(extraLengthByteAccumulatorVec, 8)));
		uint32_t offsetToLiterals = extraLenBytesCount + offsetBytesCount;
		if (UNLIKELY(inputDataPos + offsetToLiterals > inputDataSize)) return KITTEN_RED_DECOMPRESSION_ERROR;

        uint64_t extraLenBytesPos = inputDataPos;
		uint64_t offsetBytesPos = inputDataPos + extraLenBytesCount;
		inputDataPos += offsetToLiterals;

        // Decode data
        if (LIKELY(inputDataPos < inputInnerSafeDistanceStart && outputDataPos < outputInnerSafeDistanceStart))
        {
            // Validate the block's extra length bytes
            const __m128i maxExtraByteLengths = _mm_set1_epi8((char)(KITTEN_RED_MAX_MATCH_LENGTH - KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD + 1));
            const __m128i laneIndices = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            for (uint32_t i = 0; i < extraLenBytesCount; i += 16)
            {
                __m128i extraLenBytesVec = _mm_loadu_si128((const __m128i_u*)(&inputData[extraLenBytesPos + i]));
                uint32_t remaining = extraLenBytesCount - i;
                __m128i validLanes = _mm_cmplt_epi8(laneIndices, _mm_set1_epi8((char)(remaining < 16 ? remaining : 16)));
                __m128i invalidBytes = _mm_cmpeq_epi8(_mm_max_epu8(extraLenBytesVec, maxExtraByteLengths), extraLenBytesVec);
                errorRegister = _mm_or_si128(errorRegister, _mm_and_si128(invalidBytes, validLanes));
            }
            if (UNLIKELY(_mm_movemask_epi8(errorRegister) != 0)) return KITTEN_RED_DECOMPRESSION_ERROR;

            unsigned char* inPtr = inputData + inputDataPos;
            unsigned char* outPtr = outputData + outputDataPos;
            const unsigned char* extraLenBytesPtr = inputData + extraLenBytesPos;
            const unsigned char* offsetBytesPtr = inputData + offsetBytesPos;
            unsigned char* nextInPtr;
            unsigned char* nextOutPtr;
            unsigned char* nextSourcePtr;
            uint8_t nextTokenType, nextDataSliceLength, nextInputPosShift, longMatchFlag, extraLenByte;

            uint8_t tokenType = tokenTypes[0];
            uint8_t inputPosShift = inputPosShiftMask[0];
            bool isMatch = inputPosShift == 0;

            longMatchFlag = longMatchFlags[0];
            extraLenByte = *extraLenBytesPtr & (uint8_t)(-longMatchFlag);
            extraLenBytesPtr += longMatchFlag;

            uint8_t dataSliceLength = dataSliceLengths[0] + extraLenByte;

            uint32_t matchOffset = (((((*(const uint32_t*)offsetBytesPtr)) & KITTEN_RED_OFFSET_MASKS[tokenType]) << 2) |
                lowOffsetBits[0]) + dataSliceLength;

            if (UNLIKELY(matchOffset > outputDataPos + inputPosShift)) return KITTEN_RED_DECOMPRESSION_ERROR;

            unsigned char* curSourcePtr = (isMatch) ? outPtr - matchOffset : inPtr;

            offsetBytesPtr += tokenType;

            UNROLL_COUNT(16)
            for (int curPackedToken = 1; curPackedToken < KITTEN_RED_PACKED_TOKENS_LENGTH; curPackedToken++)
            {
                nextTokenType = tokenTypes[curPackedToken];
                nextInputPosShift = inputPosShiftMask[curPackedToken];
                isMatch = nextInputPosShift == 0;

                longMatchFlag = longMatchFlags[curPackedToken];
                extraLenByte = *extraLenBytesPtr & (uint8_t)(-longMatchFlag);
                extraLenBytesPtr += longMatchFlag;

                nextDataSliceLength = dataSliceLengths[curPackedToken] + extraLenByte;

                matchOffset = (((((*(const uint32_t*)offsetBytesPtr)) & KITTEN_RED_OFFSET_MASKS[nextTokenType]) << 2) |
                    lowOffsetBits[curPackedToken]) + nextDataSliceLength;

                nextOutPtr = outPtr + dataSliceLength;
                nextInPtr = inPtr + inputPosShift;
                offsetBytesPtr += nextTokenType;

                if (UNLIKELY(matchOffset > (uint64_t)(nextOutPtr - outputData) + nextInputPosShift))
                    return KITTEN_RED_DECOMPRESSION_ERROR;

                nextSourcePtr = (isMatch) ? nextOutPtr - matchOffset : nextInPtr;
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
                uint8_t tokenType = tokenTypes[curPackedToken];
                bool isMatch = inputPosShiftMask[curPackedToken] == 0;

                uint8_t dataSliceLength = dataSliceLengths[curPackedToken];
                if (longMatchFlags[curPackedToken])
                {
                    uint8_t extraLenByte = inputData[extraLenBytesPos++];
                    if (UNLIKELY(extraLenByte > KITTEN_RED_MAX_MATCH_LENGTH - KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD))
                        return KITTEN_RED_DECOMPRESSION_ERROR;
                    dataSliceLength += extraLenByte;
                }

                uint32_t matchOffset = (((((*(uint32_t*)(&inputData[offsetBytesPos]))) & KITTEN_RED_OFFSET_MASKS[tokenType]) << 2) |
                    lowOffsetBits[curPackedToken]) + dataSliceLength;

                if (inputDataPos > inputDataSize || outputDataPos > outputDataSize) return KITTEN_RED_DECOMPRESSION_ERROR;
                if (UNLIKELY(matchOffset > outputDataPos + inputPosShiftMask[curPackedToken])) return KITTEN_RED_DECOMPRESSION_ERROR;

                KittenRed_MemCopy256_SSE2(&outputData[outputDataPos], (isMatch) ? &outputData[outputDataPos] -
                    matchOffset : &inputData[inputDataPos], dataSliceLength);

                inputDataPos += inputPosShiftMask[curPackedToken];
                outputDataPos += dataSliceLength;
                offsetBytesPos += tokenType;
            }
        }
    }

    if (inputDataPos != inputDataSize || outputDataPos != outputDataSize)
        return KITTEN_RED_DECOMPRESSION_ERROR;

    return KITTEN_RED_SUCCESS;
}
