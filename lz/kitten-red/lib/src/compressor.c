/*
	Kitten Red Compression Library
	Copyright (C) 2025-2026 Nazar Fedorenko
    Compressor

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

#include "KittenRed/compressor.h"

#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>

#define KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET 1023
#define KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET 262143

#define KITTEN_RED_COST_LITERAL_HEADER 1
#define KITTEN_RED_COST_MATCH_8BIT 2
#define KITTEN_RED_COST_MATCH_16BIT 3
#define KITTEN_RED_COST_MATCH_24BIT 4

#define KITTEN_RED_MIN_TYPE3_MATCH_LENGTH 5

#define KITTEN_RED_MIN_ENCODABLE_OFFSET 4

#define KITTEN_RED_SHORT_OFFSET_THRESHOLD 64
#define KITTEN_RED_SHORT_OFFSET_SLOT KITTEN_RED_TOKEN_TYPES
#define KITTEN_RED_MATCH_SLOTS (KITTEN_RED_TOKEN_TYPES + 1)

// Short-offset match redirection (see KittenRed_RedirectShortOffsets())
#define KITTEN_RED_REDIRECT_HISTORY 64 // Power of 2, >= KITTEN_RED_SHORT_OFFSET_THRESHOLD
#define KITTEN_RED_MAX_REDIRECT_HOPS 4

#define KITTEN_RED_DP_BLOCK_SIZE 262144
#define KITTEN_RED_DEQUE_CAPACITY 128
#define KITTEN_RED_DEQUE_MASK (KITTEN_RED_DEQUE_CAPACITY - 1)

#define KITTEN_RED_GOOD_MATCH_LENGTH 160
#define KITTEN_RED_LONG_MATCH_THRESHOLD 128
#define KITTEN_RED_CHAIN_DEPTH_EXTENSION 32

#define KITTEN_RED_DEFAULT_CHAIN_LIMIT_BASE 32
#define KITTEN_RED_DEFAULT_CHAIN_LIMIT_STEP 128

#define KITTEN_RED_HASH_HEAD_BASE_BITS 17
#define KITTEN_RED_HASH_HEAD_MIN_BITS 14
#define KITTEN_RED_HASH_HEAD_MAX_BITS 22

#define KITTEN_RED_MAX_SEGMENT_EXPANSION 256

#define KITTEN_RED_COMPRESSOR_WRITE_MARGIN 128

#include "common_internal.h"

const uint32_t KITTEN_RED_MAX_OFFSETS[KITTEN_RED_COMPRESSION_LEVELS] =
{
    65536 * 2,
    65536 * 4,
    65536 * 8,
    65536 * 16,
    65536 * 24,
    65536 * 32,
    65536 * 40,
    65536 * 48,
    65536 * 56,
    65536 * 64,
    65536 * 80,
    65536 * 96,
    65536 * 112,
    65536 * 128,
	65536 * 144,
    65536 * 160,
	65536 * 176,
    65536 * 192,
	65536 * 208,
    65536 * 224,
	65536 * 240,
    65536 * 256 - 1
};

typedef struct KittenRed_Token
{
    uint64_t pos;
    uint32_t offset;
    uint16_t length;
    uint8_t type;
} KittenRed_Token;

typedef struct KittenRed_DequeElem
{
    uint32_t index;
    int64_t value;
} KittenRed_DequeElem;

typedef struct KittenRed_DPBuffer
{
    uint32_t* cost;
    uint32_t* from;
    uint32_t* matchOffset;
    uint8_t* tokenType;
    KittenRed_Token* tokens;
} KittenRed_DPBuffer;

typedef struct KittenRed_HashTableNode
{
    // Input positions relative to the base (see KittenRed_RebaseHashTable) + 1 (0 - empty)
    uint32_t* head;
    uint32_t* prev;
    uint32_t hashMask;
    uint32_t windowMask;
} KittenRed_HashTableNode;

typedef struct KittenRed_SequenceState
{
    uint8_t* queuedLiteralPtrs[KITTEN_RED_PACKED_TOKENS_LENGTH];
    uint32_t queuedProcessedOffsets[KITTEN_RED_PACKED_TOKENS_LENGTH];
    uint8_t queuedLiteralLengths[KITTEN_RED_PACKED_TOKENS_LENGTH];
    uint8_t queuedProcessedOffsetsLengths[KITTEN_RED_PACKED_TOKENS_LENGTH];

    uint16_t queuedLiteralCount;
    uint16_t queuedOffsetCount;

    uint64_t queuedDataSize;

    uint8_t* tokenBlockPtr;
    uint16_t tokenCount; // 0 - no token block is reserved yet

    // Segment (data between two uncompressed block checks)
    uint64_t segmentInputStart;
    uint64_t segmentOutputStart;
    uint64_t encodedInputEnd; // Input position right after the last emitted token

    // Last uncompressed block; it can be extended while no compressed data follows it
    bool canExtendUncompressedBlock;
    uint64_t uncompressedBlockLengthPos;
    uint32_t uncompressedBlockLength;

    // Settings
    uint32_t minUncompressedBlockSize;
    uint32_t uncompressedBlockMargin;
} KittenRed_SequenceState;

typedef struct KittenRed_MatchFinderParams
{
    uint32_t maxOffset;
    uint32_t minOffset;
    uint32_t chainLimit;
    uint8_t minMatchLength;
    bool cacheMissOptimization;
    uint32_t shortOffsetPenalty;
} KittenRed_MatchFinderParams;

// Recently emitted tokens; used to redirect short offsets
typedef struct KittenRed_RedirectState
{
    KittenRed_Token history[KITTEN_RED_REDIRECT_HISTORY];
    uint64_t tokenCount;
} KittenRed_RedirectState;

static inline uint32_t KittenRed_FNV1aHash(const unsigned char* p, uint32_t mask, uint8_t minMatchLength)
{
    uint32_t hash = 2166136261;

    for (uint8_t i = 0; i < minMatchLength; i++)
    {
        hash ^= p[i];
		hash *= 16777619;
    }

    return hash & mask;
}

static inline void KittenRed_FindMatches(
    const unsigned char* inputData,
    uint64_t inputDataSize,
    uint32_t pos,
    const KittenRed_MatchFinderParams* params,
    const KittenRed_HashTableNode* hashTable,
    uint32_t bestLength[KITTEN_RED_MATCH_SLOTS],
    uint32_t bestOffset[KITTEN_RED_MATCH_SLOTS])
{
    const uint32_t maxOffset = params->maxOffset;
    const uint32_t minOffset = params->minOffset;
    const uint8_t minMatchLength = params->minMatchLength;
    const bool cacheMissOptimization = params->cacheMissOptimization;

    bestLength[KITTEN_RED_TOKEN_LITERAL] = 0;
    bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] = 0;
    bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] = 0;
    bestLength[KITTEN_RED_TOKEN_MATCH_24BIT] = 0;

    bestOffset[KITTEN_RED_TOKEN_LITERAL] = 0;
    bestOffset[KITTEN_RED_TOKEN_MATCH_8BIT] = 0;
    bestOffset[KITTEN_RED_TOKEN_MATCH_16BIT] = 0;
    bestOffset[KITTEN_RED_TOKEN_MATCH_24BIT] = 0;

    bestLength[KITTEN_RED_SHORT_OFFSET_SLOT] = 0;
    bestOffset[KITTEN_RED_SHORT_OFFSET_SLOT] = 0;

    uint32_t h = KittenRed_FNV1aHash(inputData + pos, hashTable->hashMask, minMatchLength);
    uint32_t candCode = hashTable->head[h];
    uint32_t chainDepth = 0;
    uint32_t localChainLimit = params->chainLimit;

    while (candCode != 0 && chainDepth < localChainLimit)
    {
        uint32_t cand = candCode - 1;
        if (cand >= pos)
            break;
        uint32_t offset = pos - cand;
        if (offset > maxOffset)
            break;

        chainDepth++;

        if (offset < minOffset)
        {
            candCode = hashTable->prev[cand & hashTable->windowMask];
            continue;
        }

        // Short offsets go to their own slot, so the 8-bit slot keeps looking for a farther copy of the data
        if (offset < KITTEN_RED_SHORT_OFFSET_THRESHOLD)
        {
            uint32_t minUsefulShort = minMatchLength;
            if (bestLength[KITTEN_RED_SHORT_OFFSET_SLOT] + 1 > minUsefulShort)
                minUsefulShort = bestLength[KITTEN_RED_SHORT_OFFSET_SLOT] + 1;

            uint32_t maxPossibleShort = offset;
            if ((uint64_t)pos + maxPossibleShort > inputDataSize)
                maxPossibleShort = (uint32_t)(inputDataSize - pos);

            if (maxPossibleShort >= minUsefulShort &&
                inputData[pos + minUsefulShort - 1] == inputData[cand + minUsefulShort - 1] &&
                inputData[pos] == inputData[cand])
            {
                uint32_t matchLength = KittenRed_MemCompare(inputData + pos, inputData + cand);
                if (matchLength > maxPossibleShort) matchLength = maxPossibleShort;

                if (matchLength >= minUsefulShort)
                {
                    bestLength[KITTEN_RED_SHORT_OFFSET_SLOT] = matchLength;
                    bestOffset[KITTEN_RED_SHORT_OFFSET_SLOT] = offset;
                }
            }

            candCode = hashTable->prev[cand & hashTable->windowMask];
            continue;
        }

        uint32_t baseEncOff = offset - minMatchLength;
        uint32_t candType = (baseEncOff <= KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_8BIT
                          : ((baseEncOff <= KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_16BIT
                          : KITTEN_RED_TOKEN_MATCH_24BIT);

        uint32_t minUseful = minMatchLength;
        if (candType == KITTEN_RED_TOKEN_MATCH_24BIT && minUseful < KITTEN_RED_MIN_TYPE3_MATCH_LENGTH)
            minUseful = KITTEN_RED_MIN_TYPE3_MATCH_LENGTH;

        if (candType == KITTEN_RED_TOKEN_MATCH_16BIT)
        {
            if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= minMatchLength &&
                bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1 > minUseful)
                minUseful = bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1;
        }
        else if (candType == KITTEN_RED_TOKEN_MATCH_24BIT)
        {
            if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= minMatchLength &&
                bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1 > minUseful)
                minUseful = bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1;
            if (bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] >= minMatchLength &&
                bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] + 1 > minUseful)
                minUseful = bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] + 1;
        }

        if (bestLength[candType] + 1 > minUseful)
            minUseful = bestLength[candType] + 1;

        if (minUseful > KITTEN_RED_MAX_MATCH_LENGTH)
        {
            candCode = hashTable->prev[cand & hashTable->windowMask];
            continue;
        }

        uint32_t maxPossible = KITTEN_RED_MAX_MATCH_LENGTH;
        if (maxPossible > offset) maxPossible = offset;
        if ((uint64_t)pos + maxPossible > inputDataSize)
            maxPossible = (uint32_t)(inputDataSize - pos);

        if (maxPossible < minUseful)
        {
            candCode = hashTable->prev[cand & hashTable->windowMask];
            continue;
        }

        uint32_t checkIdx = minUseful - 1;
        if (inputData[pos + checkIdx] != inputData[cand + checkIdx] ||
            inputData[pos] != inputData[cand])
        {
            candCode = hashTable->prev[cand & hashTable->windowMask];
            continue;
        }

        uint32_t matchLength = KittenRed_MemCompare(inputData + pos, inputData + cand);
        if (matchLength > maxPossible) matchLength = maxPossible;

        if (matchLength >= minUseful)
        {
            if (cacheMissOptimization &&
                ((matchLength <= 10 && offset > (65535 * 8)) ||
                (matchLength <= 8 && offset > (65535 * 4)) ||
                (matchLength <= 6 && offset > 32768)))
            {
                candCode = hashTable->prev[cand & hashTable->windowMask];
                continue;
            }

            bestLength[candType] = matchLength;
            bestOffset[candType] = offset;

            if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= KITTEN_RED_GOOD_MATCH_LENGTH) break;
            if (bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] >= KITTEN_RED_GOOD_MATCH_LENGTH && offset >
                (uint32_t)(KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET + minMatchLength)) break;
            if (bestLength[KITTEN_RED_TOKEN_MATCH_24BIT] == KITTEN_RED_MAX_MATCH_LENGTH && offset >
                (uint32_t)(KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET + minMatchLength)) break;

            if (matchLength >= KITTEN_RED_LONG_MATCH_THRESHOLD)
            {
                uint32_t maxSteps = chainDepth + KITTEN_RED_CHAIN_DEPTH_EXTENSION;
                if (localChainLimit > maxSteps) localChainLimit = maxSteps;
            }
        }

        candCode = hashTable->prev[cand & hashTable->windowMask];
    }
}

static inline void KittenRed_RelaxMatches(
    uint32_t i,
    uint32_t blockSize,
    uint8_t minMatchLength,
    uint32_t shortOffsetPenalty,
    const uint32_t bestLength[KITTEN_RED_MATCH_SLOTS],
    const uint32_t bestOffset[KITTEN_RED_MATCH_SLOTS],
    KittenRed_DPBuffer* dp)
{
    // Type 1: 8-bit offset payload
    if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= minMatchLength)
    {
        uint32_t offset = bestOffset[KITTEN_RED_TOKEN_MATCH_8BIT];
        uint32_t maxLength = bestLength[KITTEN_RED_TOKEN_MATCH_8BIT];
        if (i + maxLength > blockSize) maxLength = blockSize - i;
        for (uint32_t curLength = minMatchLength; curLength <= maxLength; curLength++)
        {
            uint32_t encOffset = offset - curLength;
            uint32_t candType = (encOffset <= KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_8BIT
                              : ((encOffset <= KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_16BIT
                              : KITTEN_RED_TOKEN_MATCH_24BIT);
            uint32_t costCandidate = dp->cost[i] + 1 + candType + (curLength >= 
                KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD ? 1 : 0);
            uint32_t j = i + curLength;
            if (costCandidate < dp->cost[j])
            {
                dp->cost[j] = costCandidate;
                dp->from[j] = i;
                dp->tokenType[j] = (uint8_t)candType;
                dp->matchOffset[j] = offset;
            }
        }
    }

    // Type 2: 16-bit offset payload
    uint32_t startLen2 = minMatchLength;
    if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= minMatchLength &&
        bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1 > startLen2)
        startLen2 = bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1;

    if (bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] >= startLen2)
    {
        uint32_t offset = bestOffset[KITTEN_RED_TOKEN_MATCH_16BIT];
        uint32_t maxLength = bestLength[KITTEN_RED_TOKEN_MATCH_16BIT];
        if (i + maxLength > blockSize) maxLength = blockSize - i;
        for (uint32_t curLength = startLen2; curLength <= maxLength; curLength++)
        {
            uint32_t encOffset = offset - curLength;
            uint32_t candType = (encOffset <= KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_8BIT
                              : ((encOffset <= KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_16BIT
                              : KITTEN_RED_TOKEN_MATCH_24BIT);
            uint32_t costCandidate = dp->cost[i] + 1 + candType + (curLength >= 
                KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD ? 1 : 0);
            uint32_t j = i + curLength;
            if (costCandidate < dp->cost[j])
            {
                dp->cost[j] = costCandidate;
                dp->from[j] = i;
                dp->tokenType[j] = (uint8_t)candType;
                dp->matchOffset[j] = offset;
            }
        }
    }

    // Type 3: 24-bit offset payload
    uint32_t startLen3 = (minMatchLength < KITTEN_RED_MIN_TYPE3_MATCH_LENGTH) ?
        KITTEN_RED_MIN_TYPE3_MATCH_LENGTH : minMatchLength;
    if (bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] >= minMatchLength &&
        bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1 > startLen3)
        startLen3 = bestLength[KITTEN_RED_TOKEN_MATCH_8BIT] + 1;
    if (bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] >= minMatchLength &&
        bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] + 1 > startLen3)
        startLen3 = bestLength[KITTEN_RED_TOKEN_MATCH_16BIT] + 1;

    if (bestLength[KITTEN_RED_TOKEN_MATCH_24BIT] >= startLen3)
    {
        uint32_t offset = bestOffset[KITTEN_RED_TOKEN_MATCH_24BIT];
        uint32_t maxLength = bestLength[KITTEN_RED_TOKEN_MATCH_24BIT];
        if (i + maxLength > blockSize) maxLength = blockSize - i;
        for (uint32_t curLength = startLen3; curLength <= maxLength; curLength++)
        {
            uint32_t encOffset = offset - curLength;
            uint32_t candType = (encOffset <= KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_8BIT
                              : ((encOffset <= KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_16BIT
                              : KITTEN_RED_TOKEN_MATCH_24BIT);
            uint32_t costCandidate = dp->cost[i] + 1 + candType + (curLength >= 
                KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD ? 1 : 0);
            uint32_t j = i + curLength;
            if (costCandidate < dp->cost[j])
            {
                dp->cost[j] = costCandidate;
                dp->from[j] = i;
                dp->tokenType[j] = (uint8_t)candType;
                dp->matchOffset[j] = offset;
            }
        }
    }

    if (bestLength[KITTEN_RED_SHORT_OFFSET_SLOT] >= minMatchLength)
    {
        uint32_t offset = bestOffset[KITTEN_RED_SHORT_OFFSET_SLOT];
        uint32_t maxLength = bestLength[KITTEN_RED_SHORT_OFFSET_SLOT];
        if (i + maxLength > blockSize) maxLength = blockSize - i;
        for (uint32_t curLength = minMatchLength; curLength <= maxLength; curLength++)
        {
            uint32_t costCandidate = dp->cost[i] + 1 + KITTEN_RED_TOKEN_MATCH_8BIT +
                (curLength >= KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD ? 1 : 0) + shortOffsetPenalty;
            uint32_t j = i + curLength;
            if (costCandidate < dp->cost[j])
            {
                dp->cost[j] = costCandidate;
                dp->from[j] = i;
                dp->tokenType[j] = KITTEN_RED_TOKEN_MATCH_8BIT;
                dp->matchOffset[j] = offset;
            }
        }
    }
}

static inline uint32_t KittenRed_TracebackTokens(
    const KittenRed_DPBuffer* dp,
    uint32_t blockSize,
    uint64_t blockStartPos)
{
    uint32_t curr = blockSize;
    uint32_t numTokens = 0;
    while (curr > 0)
    {
        uint32_t prevPos = dp->from[curr];
        uint32_t tokenLen = curr - prevPos;
        dp->tokens[numTokens].pos = blockStartPos + prevPos;
        dp->tokens[numTokens].length = (uint16_t)tokenLen;
        dp->tokens[numTokens].type = dp->tokenType[curr];
        dp->tokens[numTokens].offset = dp->matchOffset[curr];
        numTokens++;
        curr = prevPos;
    }
    return numTokens;
}

static inline uint8_t KittenRed_GetMatchTokenType(uint32_t encOffset)
{
    return (encOffset <= KITTEN_RED_MAX_TYPE1_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_8BIT
        : ((encOffset <= KITTEN_RED_MAX_TYPE2_ENCODED_OFFSET) ? KITTEN_RED_TOKEN_MATCH_16BIT
        : KITTEN_RED_TOKEN_MATCH_24BIT);
}

/*
	Redirects matches with very short offsets to farther copies of the same data.
*/
static inline void KittenRed_RedirectShortOffsets(
    KittenRed_Token* tokens,
    uint32_t numTokens,
    const unsigned char* inputData,
    uint32_t maxExtraBytes,
    KittenRed_RedirectState* state)
{
    for (int64_t curToken = (int64_t)numTokens - 1; curToken >= 0; curToken--)
    {
        KittenRed_Token* token = &tokens[curToken];

        if (token->type != KITTEN_RED_TOKEN_LITERAL && token->offset < KITTEN_RED_SHORT_OFFSET_THRESHOLD)
        {
            uint32_t offset = token->offset;

            for (int hop = 0; hop < KITTEN_RED_MAX_REDIRECT_HOPS && offset < KITTEN_RED_SHORT_OFFSET_THRESHOLD; hop++)
            {
                // Find the token containing the source start
                uint64_t sourcePos = token->pos - offset;
                const KittenRed_Token* sourceToken = NULL;

                for (uint64_t back = 1; back <= state->tokenCount && back <= KITTEN_RED_REDIRECT_HISTORY; back++)
                {
                    const KittenRed_Token* prevToken =
                        &state->history[(state->tokenCount - back) & (KITTEN_RED_REDIRECT_HISTORY - 1)];
                    if (prevToken->pos <= sourcePos)
                    {
                        sourceToken = prevToken;
                        break;
                    }
                }

                // The source must lie within one match token
                if (sourceToken == NULL || sourceToken->type == KITTEN_RED_TOKEN_LITERAL ||
                    sourcePos + token->length > sourceToken->pos + sourceToken->length)
                    break;

                uint64_t newOffset = (uint64_t)offset + sourceToken->offset;
                if (newOffset > KITTEN_RED_MAX_CUSTOM_MAX_OFFSET ||
                    KittenRed_GetMatchTokenType((uint32_t)newOffset - token->length) > token->type + maxExtraBytes)
                    break;

                if (memcmp(inputData + token->pos, inputData + token->pos - newOffset, token->length) != 0)
                    break;

                offset = (uint32_t)newOffset;
            }

            if (offset != token->offset)
            {
                token->offset = offset;
                token->type = KittenRed_GetMatchTokenType(offset - token->length);
            }
        }

        state->history[state->tokenCount & (KITTEN_RED_REDIRECT_HISTORY - 1)] = *token;
        state->tokenCount++;
    }
}

static inline bool KittenRed_FlushQueues(
    unsigned char* outputData,
    uint64_t* outputDataPos,
    uint64_t maxOutputPos,
    KittenRed_SequenceState* sequenceState)
{
    if (*outputDataPos >= maxOutputPos)
        return false;

    // Encode offsets
    for (int curOffset = 0; curOffset < sequenceState->queuedOffsetCount; curOffset++)
    {
        memcpy(&outputData[*outputDataPos], &(sequenceState->queuedProcessedOffsets[curOffset]), 4);
        (*outputDataPos) += sequenceState->queuedProcessedOffsetsLengths[curOffset];
        if (*outputDataPos >= maxOutputPos)
            return false;
    }

    // Encode literals
    for (int curLiteral = 0; curLiteral < sequenceState->queuedLiteralCount; curLiteral++)
    {
        KittenRed_MemCopy256(&outputData[*outputDataPos], sequenceState->queuedLiteralPtrs[curLiteral],
            sequenceState->queuedLiteralLengths[curLiteral]);
        (*outputDataPos) += sequenceState->queuedLiteralLengths[curLiteral];
        if (*outputDataPos >= maxOutputPos)
            return false;
    }

    sequenceState->queuedLiteralCount = 0;
    sequenceState->queuedOffsetCount = 0;
    sequenceState->tokenCount = 0;

    return true;
}

static inline bool KittenRed_EndSegment(
    const unsigned char* inputData,
    unsigned char* outputData,
    uint64_t* outputDataPos,
    uint64_t maxOutputPos,
    KittenRed_SequenceState* sequenceState,
    bool force)
{
    uint64_t segmentInputSize = sequenceState->encodedInputEnd - sequenceState->segmentInputStart;
    uint64_t segmentOutputSize = *outputDataPos - sequenceState->segmentOutputStart;

    if (segmentInputSize == 0)
        return true;

    if (!force && segmentInputSize < sequenceState->minUncompressedBlockSize &&
        segmentOutputSize < sequenceState->minUncompressedBlockSize &&
        segmentOutputSize <= segmentInputSize + KITTEN_RED_MAX_SEGMENT_EXPANSION)
        return true;

    bool extendBlock = sequenceState->canExtendUncompressedBlock &&
        (uint64_t)sequenceState->uncompressedBlockLength + segmentInputSize <= KITTEN_RED_MAX_UNCOMPRESSED_BLOCK_LENGTH;
    uint64_t uncompressedSize = segmentInputSize + (extendBlock ? 0 : KITTEN_RED_UNCOMPRESSED_BLOCK_HEADER_SIZE);

    if (segmentOutputSize + sequenceState->uncompressedBlockMargin <= uncompressedSize &&
        *outputDataPos <= sequenceState->encodedInputEnd)
    {
        // Keep compressed data
        sequenceState->canExtendUncompressedBlock = false;
    }
    else
    {
        // Overwrite the segment's compressed data with uncompressed data
        uint64_t pos = sequenceState->segmentOutputStart;

        if (!extendBlock)
        {
            if (segmentInputSize > KITTEN_RED_MAX_UNCOMPRESSED_BLOCK_LENGTH)
                return false;

            outputData[pos] = KITTEN_RED_UNCOMPRESSED_BLOCK_MARKER;
            sequenceState->uncompressedBlockLengthPos = pos + 1;
            sequenceState->uncompressedBlockLength = 0;
            sequenceState->canExtendUncompressedBlock = true;
            pos += KITTEN_RED_UNCOMPRESSED_BLOCK_HEADER_SIZE;
        }

        if (pos + segmentInputSize > maxOutputPos)
            return false;

        sequenceState->uncompressedBlockLength += (uint32_t)segmentInputSize;
        memcpy(&outputData[sequenceState->uncompressedBlockLengthPos],
            &sequenceState->uncompressedBlockLength, sizeof(uint32_t));

        memcpy(&outputData[pos], &inputData[sequenceState->segmentInputStart], segmentInputSize);
        *outputDataPos = pos + segmentInputSize;
    }

    sequenceState->segmentInputStart = sequenceState->encodedInputEnd;
    sequenceState->segmentOutputStart = *outputDataPos;

    return true;
}

static inline bool KittenRed_EmitTokens(
    const KittenRed_Token* tokens,
    uint32_t numTokens,
    const unsigned char* inputData,
    unsigned char* outputData,
    uint64_t* outputDataPos,
    uint64_t maxOutputPos,
    KittenRed_SequenceState* sequenceState)
{
    for (int64_t curToken = (int64_t)numTokens - 1; curToken >= 0; curToken--)
    {
        if (sequenceState->tokenCount == 0)
        {
            if (*outputDataPos + KITTEN_RED_PACKED_TOKENS_LENGTH >= maxOutputPos)
                return false;

            sequenceState->tokenBlockPtr = &outputData[*outputDataPos];
            memset(sequenceState->tokenBlockPtr, 0, KITTEN_RED_PACKED_TOKENS_LENGTH);
            (*outputDataPos) += KITTEN_RED_PACKED_TOKENS_LENGTH;
        }

        if (*outputDataPos >= maxOutputPos)
            return false;

        uint8_t tokenType = tokens[curToken].type;
        uint16_t tokenLen = tokens[curToken].length;

        if (tokenType == KITTEN_RED_TOKEN_LITERAL)
        {
            sequenceState->tokenBlockPtr[sequenceState->tokenCount++] = (uint8_t)tokenLen;
            sequenceState->queuedLiteralPtrs[sequenceState->queuedLiteralCount] = (unsigned char*)
                (&inputData[tokens[curToken].pos]);
            sequenceState->queuedLiteralLengths[sequenceState->queuedLiteralCount] = tokenLen;
            sequenceState->queuedLiteralCount++;
        }
        else
        {
            uint32_t offset = tokens[curToken].offset;
            uint32_t encOffset = offset - tokenLen;
            uint32_t processedOffset = encOffset >> 2;

            uint8_t encLenField;
            uint8_t extraLenByte = 0;

            if (tokenLen < KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD)
            {
                encLenField = (uint8_t)(tokenLen - KITTEN_RED_MIN_MATCH_LENGTH);
            }
            else
            {
                encLenField = 0xF;
                extraLenByte = (uint8_t)(tokenLen - KITTEN_RED_EXTRA_LENGTH_BYTE_THRESHOLD);
                // Encode extra length byte directly
                outputData[(*outputDataPos)++] = extraLenByte;
            }

            uint8_t tokenByte = (uint8_t)((tokenType << 6) | ((encOffset & 3) << 4) | (encLenField & 0xF));
            sequenceState->tokenBlockPtr[sequenceState->tokenCount++] = tokenByte;
            sequenceState->queuedProcessedOffsets[sequenceState->queuedOffsetCount] = processedOffset;
            sequenceState->queuedProcessedOffsetsLengths[sequenceState->queuedOffsetCount] = tokenType;
            sequenceState->queuedOffsetCount++;
        }

        sequenceState->encodedInputEnd = (uint64_t)tokens[curToken].pos + tokenLen;

        if (sequenceState->tokenCount >= KITTEN_RED_PACKED_TOKENS_LENGTH)
        {
            if (!KittenRed_FlushQueues(outputData, outputDataPos, maxOutputPos, sequenceState))
                return false;

            if (!KittenRed_EndSegment(inputData, outputData, outputDataPos, maxOutputPos, sequenceState, false))
                return false;
        }
    }
    return true;
}

/* 
    Hash table positions are 32-bit offsets from a base input position. Once a block starts
	more than REBASE_THRESHOLD bytes past the base, the base moves forward by REBASE_STEP.
*/
#define KITTEN_RED_HASH_TABLE_REBASE_STEP (1ull << 31)
#define KITTEN_RED_HASH_TABLE_REBASE_THRESHOLD (3ull << 30)

static void KittenRed_RebaseHashTable(KittenRed_HashTableNode* hashTable)
{
    const uint32_t step = (uint32_t)KITTEN_RED_HASH_TABLE_REBASE_STEP;

    for (uint32_t i = 0; i <= hashTable->hashMask; i++)
        hashTable->head[i] = (hashTable->head[i] > step) ? hashTable->head[i] - step : 0;
    for (uint32_t i = 0; i <= hashTable->windowMask; i++)
        hashTable->prev[i] = (hashTable->prev[i] > step) ? hashTable->prev[i] - step : 0;
}

// inputData, inputDataSize and blockStartPos are relative to the hash table base
static inline void KittenRed_ParseBlock(
    const unsigned char* inputData,
    uint64_t inputDataSize,
    uint32_t blockStartPos,
    uint32_t blockSize,
    const KittenRed_MatchFinderParams* params,
    KittenRed_HashTableNode* hashTable,
    KittenRed_DPBuffer* dp)
{
    const uint8_t minMatchLength = params->minMatchLength;

    for (uint32_t i = 0; i <= blockSize; i++)
        dp->cost[i] = UINT32_MAX;
    dp->cost[0] = 0;

    KittenRed_DequeElem deque[KITTEN_RED_DEQUE_CAPACITY];
    uint32_t dequeHead = 0;
    uint32_t dequeTail = 0;
    deque[0].index = 0;
    deque[0].value = (int64_t)KITTEN_RED_COST_LITERAL_HEADER;
    dequeTail = 1;

    for (uint32_t i = 0; i <= blockSize; i++)
    {
        uint32_t pos = blockStartPos + i;

        // Literal transition from monotonic deque
        if (i > 0)
        {
            while (dequeHead < dequeTail && i - deque[dequeHead & KITTEN_RED_DEQUE_MASK].index > 
                KITTEN_RED_MAX_LITERAL_LENGTH)
            {
                dequeHead++;
            }
            if (dequeHead < dequeTail)
            {
                uint32_t bestIdx = deque[dequeHead & KITTEN_RED_DEQUE_MASK].index;
                int64_t bestVal = deque[dequeHead & KITTEN_RED_DEQUE_MASK].value;
                uint32_t litCost = (uint32_t)(bestVal + (int64_t)i);
                if (litCost < dp->cost[i])
                {
                    dp->cost[i] = litCost;
                    dp->from[i] = bestIdx;
                    dp->tokenType[i] = KITTEN_RED_TOKEN_LITERAL;
                    dp->matchOffset[i] = 0;
                }
            }
        }

        // Push position i to monotonic deque
        if (dp->cost[i] != UINT32_MAX)
        {
            int64_t val = (int64_t)dp->cost[i] - (int64_t)i + KITTEN_RED_COST_LITERAL_HEADER;
            while (dequeTail > dequeHead && deque[(dequeTail - 1) & KITTEN_RED_DEQUE_MASK].value >= val)
            {
                dequeTail--;
            }
            deque[dequeTail & KITTEN_RED_DEQUE_MASK].index = i;
            deque[dequeTail & KITTEN_RED_DEQUE_MASK].value = val;
            dequeTail++;
        }

        if (i == blockSize)
            break;

        // Match search and edge relaxation
        if (dp->cost[i] != UINT32_MAX && (uint64_t)pos + minMatchLength <= inputDataSize)
        {
            uint32_t bestLen[KITTEN_RED_MATCH_SLOTS];
            uint32_t bestOffset[KITTEN_RED_MATCH_SLOTS];

            KittenRed_FindMatches(inputData, inputDataSize, pos, params, hashTable, bestLen, bestOffset);

            KittenRed_RelaxMatches(i, blockSize, minMatchLength, params->shortOffsetPenalty,
                bestLen, bestOffset, dp);
        }

        // Insert position pos into hashtable
        if ((uint64_t)pos + minMatchLength <= inputDataSize)
        {
            uint32_t h = KittenRed_FNV1aHash(inputData + pos, hashTable->hashMask, minMatchLength);
            hashTable->prev[pos & hashTable->windowMask] = hashTable->head[h];
            hashTable->head[h] = pos + 1;
        }
    }
}

static inline void KittenRed_FreeBuffers(KittenRed_HashTableNode* hashTable, KittenRed_DPBuffer* dp)
{
    if (dp->cost != NULL) free(dp->cost);
    if (dp->from != NULL) free(dp->from);
    if (dp->matchOffset != NULL) free(dp->matchOffset);
    if (dp->tokenType != NULL) free(dp->tokenType);
    if (dp->tokens != NULL) free(dp->tokens);
    if (hashTable->prev != NULL) free(hashTable->prev);
    if (hashTable->head != NULL) free(hashTable->head);
}

/*
	Fills the compressor settings struct with default values.
*/
void KittenRed_InitCompressorSettings(KittenRed_CompressorSettings* settings)
{
    if (settings == NULL) return;

    settings->memoryUsageLevel = KITTEN_RED_DEFAULT_MEMORY_USAGE_LEVEL;
    settings->minMatchLength = KITTEN_RED_DEFAULT_MIN_MATCH_LENGTH;
    settings->hashTableChainLimit = KITTEN_RED_DEFAULT_HASH_TABLE_CHAIN_LIMIT;
    settings->cacheMissOptimization = KITTEN_RED_DEFAULT_CACHE_MISS_OPTIMIZATION;
    settings->minMatchOffset = KITTEN_RED_DEFAULT_MIN_MATCH_OFFSET;
    settings->minUncompressedBlockSize = KITTEN_RED_DEFAULT_MIN_UNCOMPRESSED_BLOCK_SIZE;
    settings->uncompressedBlockMargin = KITTEN_RED_DEFAULT_UNCOMPRESSED_BLOCK_MARGIN;
    settings->shortOffsetPenalty = KITTEN_RED_DEFAULT_SHORT_OFFSET_PENALTY;
    settings->progressCallback = NULL;
    settings->progressUserData = NULL;
}

/*
	Compresses data from an input buffer to an output buffer.

	Both buffers must be allocated with KittenRed_BufferSize(inputDataSize)
	bytes (the compressor may read past the end of the input data).
	
	Data that can't be compressed is stored in uncompressed blocks, so the
	output is at most a few bytes larger than the input. Any input size,
	including 0, is accepted.

	Compression levels: 1-22. You can also use compLevel argument
	to specify custom max. offset value (8192-16777215).

	You can supply additional compressor settings (see KittenRed_CompressorSettings).
	Pass NULL to use the defaults.

	compressedSize: receives the size of the compressed data. Must not be NULL.

	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_PARAMETER_ERROR,
	KITTEN_RED_MEMORY_ERROR, KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR.
*/
int KittenRed_Compress(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint32_t comprLevel,
    const KittenRed_CompressorSettings* settings, uint64_t* compressedSize)
{
    KittenRed_CompressorSettings defaultSettings;
    if (settings == NULL)
    {
        KittenRed_InitCompressorSettings(&defaultSettings);
        settings = &defaultSettings;
    }

    if (compressedSize == NULL)
        return KITTEN_RED_PARAMETER_ERROR;

    const uint8_t memoryUsageLevel = settings->memoryUsageLevel;
    const uint8_t minMatchLength = settings->minMatchLength;

    if (memoryUsageLevel >= KITTEN_RED_COMPRESSOR_MEMORY_USAGE_LEVELS)
        return KITTEN_RED_PARAMETER_ERROR;

    if (minMatchLength < KITTEN_RED_MIN_CUSTOM_MATCH_LENGTH ||
        minMatchLength > KITTEN_RED_MAX_CUSTOM_MATCH_LENGTH)
        return KITTEN_RED_PARAMETER_ERROR;

    if (settings->hashTableChainLimit > KITTEN_RED_MAX_CUSTOM_HASH_TABLE_CHAIN_LIMIT)
        return KITTEN_RED_PARAMETER_ERROR;

    if (settings->minMatchOffset > KITTEN_RED_MAX_CUSTOM_MIN_MATCH_OFFSET)
        return KITTEN_RED_PARAMETER_ERROR;

    if (settings->minUncompressedBlockSize < KITTEN_RED_MIN_CUSTOM_MIN_UNCOMPRESSED_BLOCK_SIZE ||
        settings->minUncompressedBlockSize > KITTEN_RED_MAX_CUSTOM_MIN_UNCOMPRESSED_BLOCK_SIZE ||
        settings->uncompressedBlockMargin > settings->minUncompressedBlockSize / 2)
        return KITTEN_RED_PARAMETER_ERROR;

    if (settings->shortOffsetPenalty > KITTEN_RED_MAX_CUSTOM_SHORT_OFFSET_PENALTY)
        return KITTEN_RED_PARAMETER_ERROR;

    uint32_t maxOffset;
    uint32_t defaultChainLimitLevel;
    if (comprLevel > 0 && comprLevel <= KITTEN_RED_COMPRESSION_LEVELS)
    {
        maxOffset = KITTEN_RED_MAX_OFFSETS[comprLevel - 1];
        defaultChainLimitLevel = comprLevel;
    }
    else if (comprLevel >= KITTEN_RED_MIN_CUSTOM_MAX_OFFSET &&
        comprLevel <= KITTEN_RED_MAX_CUSTOM_MAX_OFFSET)
    {
        maxOffset = comprLevel;

        // Custom max. offset: use the chain limit of the lowest level covering it
        defaultChainLimitLevel = 1;
        while (defaultChainLimitLevel < KITTEN_RED_COMPRESSION_LEVELS &&
            KITTEN_RED_MAX_OFFSETS[defaultChainLimitLevel - 1] < maxOffset)
            defaultChainLimitLevel++;
    }
    else
        return KITTEN_RED_PARAMETER_ERROR;

    // Window size (power of 2 > maxOffset)
    uint32_t windowSize = 1;
    while (windowSize <= maxOffset)
    {
        windowSize <<= 1;
        if (windowSize == 0)
        {
            windowSize = 1 << 24;
            break;
        }
    }

    // Hash table size based on memoryUsageLevel
    uint32_t headBits = KITTEN_RED_HASH_HEAD_BASE_BITS + memoryUsageLevel;
    uint32_t maxOffsetBits = (uint32_t)ceil(log2((double)maxOffset));
    if (headBits > maxOffsetBits + memoryUsageLevel)
        headBits = maxOffsetBits + memoryUsageLevel;
    if (headBits < KITTEN_RED_HASH_HEAD_MIN_BITS) headBits = KITTEN_RED_HASH_HEAD_MIN_BITS;
    if (headBits > KITTEN_RED_HASH_HEAD_MAX_BITS) headBits = KITTEN_RED_HASH_HEAD_MAX_BITS;

    uint32_t headSize = 1 << headBits;

    uint32_t defaultChainLimit = KITTEN_RED_DEFAULT_CHAIN_LIMIT_BASE +
        defaultChainLimitLevel * KITTEN_RED_DEFAULT_CHAIN_LIMIT_STEP;

    KittenRed_MatchFinderParams params;
    params.maxOffset = maxOffset;
    params.minOffset = (settings->minMatchOffset > KITTEN_RED_MIN_ENCODABLE_OFFSET) ?
        settings->minMatchOffset : KITTEN_RED_MIN_ENCODABLE_OFFSET;
    params.chainLimit = (settings->hashTableChainLimit != KITTEN_RED_DEFAULT_HASH_TABLE_CHAIN_LIMIT) ?
        settings->hashTableChainLimit : defaultChainLimit;
    params.minMatchLength = minMatchLength;
    params.cacheMissOptimization = settings->cacheMissOptimization;
    params.shortOffsetPenalty = settings->shortOffsetPenalty;

    // Redirects may add as many offset bytes as the penalty (at most 2: 8-bit -> 24-bit offset)
    uint32_t maxRedirectExtraBytes = (settings->shortOffsetPenalty < 2) ? settings->shortOffsetPenalty : 2;
    KittenRed_RedirectState redirectState;
    redirectState.tokenCount = 0;

    KittenRed_HashTableNode hashTable;
    hashTable.windowMask = windowSize - 1;
    hashTable.hashMask = headSize - 1;
    hashTable.prev = (uint32_t*)malloc(windowSize * sizeof(uint32_t));
    hashTable.head = (uint32_t*)calloc(headSize, sizeof(uint32_t));
    uint64_t hashTableBase = 0;

    if (hashTable.prev == NULL || hashTable.head == NULL)
    {
        if (hashTable.prev != NULL) free(hashTable.prev);
        if (hashTable.head != NULL) free(hashTable.head);
        return KITTEN_RED_MEMORY_ERROR;
    }

    // Allocate DP buffers for block-based parsing
    uint32_t maxBlockSize = KITTEN_RED_DP_BLOCK_SIZE;
    if ((uint64_t)maxBlockSize > inputDataSize)
        maxBlockSize = (uint32_t)inputDataSize;

    uint32_t dpCapacity = maxBlockSize + 1;

    KittenRed_DPBuffer dp;
    dp.cost = (uint32_t*)malloc(dpCapacity * sizeof(uint32_t));
    dp.from = (uint32_t*)malloc(dpCapacity * sizeof(uint32_t));
    dp.matchOffset = (uint32_t*)malloc(dpCapacity * sizeof(uint32_t));
    dp.tokenType = (uint8_t*)malloc(dpCapacity * sizeof(uint8_t));
    dp.tokens = (KittenRed_Token*)malloc(dpCapacity * sizeof(KittenRed_Token));

    if (dp.cost == NULL || dp.from == NULL || dp.matchOffset == NULL ||
        dp.tokenType == NULL || dp.tokens == NULL)
    {
        KittenRed_FreeBuffers(&hashTable, &dp);
        return KITTEN_RED_MEMORY_ERROR;
    }

    uint64_t inputDataPos = 0;
    uint64_t outputDataPos = 0;

    uint64_t maxOutputPos = KittenRed_BufferSize(inputDataSize) - KITTEN_RED_COMPRESSOR_WRITE_MARGIN;

    KittenRed_SequenceState sequenceState;
    sequenceState.queuedLiteralCount = 0;
    sequenceState.queuedOffsetCount = 0;
    sequenceState.tokenCount = 0;
    sequenceState.tokenBlockPtr = NULL;
    sequenceState.segmentInputStart = 0;
    sequenceState.segmentOutputStart = 0;
    sequenceState.encodedInputEnd = 0;
    sequenceState.canExtendUncompressedBlock = false;
    sequenceState.uncompressedBlockLengthPos = 0;
    sequenceState.uncompressedBlockLength = 0;
    sequenceState.minUncompressedBlockSize = settings->minUncompressedBlockSize;
    sequenceState.uncompressedBlockMargin = settings->uncompressedBlockMargin;

    while (inputDataPos < inputDataSize)
    {
        uint64_t blockStartPos = inputDataPos;
        uint32_t blockSize = maxBlockSize;
        if (blockStartPos + blockSize > inputDataSize)
            blockSize = (uint32_t)(inputDataSize - blockStartPos);

        if (settings->progressCallback != NULL)
            settings->progressCallback(inputDataPos, outputDataPos, settings->progressUserData);

        if (blockStartPos - hashTableBase > KITTEN_RED_HASH_TABLE_REBASE_THRESHOLD)
        {
            KittenRed_RebaseHashTable(&hashTable);
            hashTableBase += KITTEN_RED_HASH_TABLE_REBASE_STEP;
        }

        KittenRed_ParseBlock(inputData + hashTableBase, inputDataSize - hashTableBase,
            (uint32_t)(blockStartPos - hashTableBase), blockSize, &params, &hashTable, &dp);

        uint32_t numTokens = KittenRed_TracebackTokens(&dp, blockSize, blockStartPos);

        KittenRed_RedirectShortOffsets(dp.tokens, numTokens, inputData, maxRedirectExtraBytes, &redirectState);

        if (!KittenRed_EmitTokens(dp.tokens, numTokens, inputData, outputData, &outputDataPos, maxOutputPos, &sequenceState))
        {
            KittenRed_FreeBuffers(&hashTable, &dp);
            return KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR;
        }

        inputDataPos += blockSize;
    }

    // Flush the last (partial) token block and check the last segment regardless of its size
    if ((sequenceState.tokenCount > 0 &&
        !KittenRed_FlushQueues(outputData, &outputDataPos, maxOutputPos, &sequenceState)) ||
        !KittenRed_EndSegment(inputData, outputData, &outputDataPos, maxOutputPos, &sequenceState, true))
    {
        KittenRed_FreeBuffers(&hashTable, &dp);
        return KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR;
    }

    KittenRed_FreeBuffers(&hashTable, &dp);
    *compressedSize = outputDataPos;
    return KITTEN_RED_SUCCESS;
}

/*
	Compresses a file and writes it to a new file.

	Compression levels: 1-22. You can also use compLevel argument
	to specify custom max. offset value (8192-16777215).

	settings: additional compressor settings (see KittenRed_CompressorSettings).
	Pass NULL to use the defaults.

	compressedSize: receives the size of the compressed data (without the
	file header). Must not be NULL.

	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_PARAMETER_ERROR,
	KITTEN_RED_MEMORY_ERROR, KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR,
	KITTEN_RED_FILE_READ_ERROR, KITTEN_RED_FILE_WRITE_ERROR.
*/
int KittenRed_CompressFile(const char* inFile, const char* outFile,
    uint32_t comprLevel, const KittenRed_CompressorSettings* settings,
    uint64_t* compressedSize)
{
    if (compressedSize == NULL)
        return KITTEN_RED_PARAMETER_ERROR;

    FILE* uncompressedFile = fopen(inFile, "rb");
    if (uncompressedFile == NULL) return KITTEN_RED_FILE_READ_ERROR;

    // Get input file size
	
	struct _stat64 fileStat;
	int statResult = _stat64(inFile, &fileStat);
	
	if (statResult < 0)
	{
		fclose(uncompressedFile);
        return KITTEN_RED_FILE_READ_ERROR;
	}
	
	uint64_t inputDataSize = fileStat.st_size;

    if (!KittenRed_FitsSizeT(KITTEN_RED_FILE_HEADER_SIZE + KittenRed_BufferSize(inputDataSize)))
    {
        fclose(uncompressedFile);
        return KITTEN_RED_MEMORY_ERROR;
    }

    unsigned char* inputData = (unsigned char*)malloc(KittenRed_BufferSize(inputDataSize));
    if (inputData == NULL)
    {
        fclose(uncompressedFile);
        return KITTEN_RED_MEMORY_ERROR;
    }

	// Read the file into memory

    if (fread(inputData, 1, inputDataSize, uncompressedFile) < inputDataSize)
    {
        fclose(uncompressedFile);
        free(inputData);
        return KITTEN_RED_FILE_READ_ERROR;
    }

    fclose(uncompressedFile);

    unsigned char* outputData = (unsigned char*)malloc(KITTEN_RED_FILE_HEADER_SIZE +
        KittenRed_BufferSize(inputDataSize));
    if (outputData == NULL)
    {
        free(inputData);
        return KITTEN_RED_MEMORY_ERROR;
    }

	// Write file header (the reserved bytes stay zero)
    memset(outputData, 0, KITTEN_RED_FILE_HEADER_SIZE);
    memcpy(outputData, KITTEN_RED_SIGNATURE, KITTEN_RED_SIGNATURE_SIZE);
    memcpy(outputData + KITTEN_RED_VERSION_OFFSET, &KITTEN_RED_BYTESTREAM_VERSION,
        sizeof(KITTEN_RED_BYTESTREAM_VERSION));
    memcpy(outputData + KITTEN_RED_DATA_SIZE_OFFSET, &inputDataSize,
        sizeof(inputDataSize));

    uint64_t outputDataSize;
    int result = KittenRed_Compress(inputData, outputData + KITTEN_RED_FILE_HEADER_SIZE,
        inputDataSize, comprLevel, settings, &outputDataSize);

    free(inputData);

    if (result != KITTEN_RED_SUCCESS)
    {
        free(outputData);
        return result;
    }

	// Write to a new file

    FILE* compressedFile = fopen(outFile, "wb");
    if (compressedFile == NULL)
    {
        free(outputData);
        return KITTEN_RED_FILE_WRITE_ERROR;
    }

    if (!KittenRed_WriteFile(outputData, KITTEN_RED_FILE_HEADER_SIZE + outputDataSize, compressedFile))
    {
        fclose(compressedFile);
        free(outputData);
        return KITTEN_RED_FILE_WRITE_ERROR;
    }

    free(outputData);

    if (fclose(compressedFile) != 0)
        return KITTEN_RED_FILE_WRITE_ERROR;

    *compressedSize = outputDataSize;
    return KITTEN_RED_SUCCESS;
}
