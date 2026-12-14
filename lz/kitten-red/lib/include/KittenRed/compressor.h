/*
	Kitten Red Compression Library
    Compressor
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

#include "common.h"
#include "errors.h"

#define KITTEN_RED_MIN_CUSTOM_MAX_OFFSET 8192
#define KITTEN_RED_MAX_CUSTOM_MAX_OFFSET 16777215

#define KITTEN_RED_MIN_CUSTOM_MATCH_LENGTH 4
#define KITTEN_RED_MAX_CUSTOM_MATCH_LENGTH 254
#define KITTEN_RED_MAX_CUSTOM_HASH_TABLE_CHAIN_LIMIT 16777215
#define KITTEN_RED_MAX_CUSTOM_MIN_MATCH_OFFSET 256
#define KITTEN_RED_MAX_CUSTOM_SHORT_OFFSET_PENALTY 32

#define KITTEN_RED_MIN_CUSTOM_MIN_UNCOMPRESSED_BLOCK_SIZE 1024
#define KITTEN_RED_MAX_CUSTOM_MIN_UNCOMPRESSED_BLOCK_SIZE 16777216
#define KITTEN_RED_MAX_CUSTOM_UNCOMPRESSED_BLOCK_MARGIN (KITTEN_RED_MAX_CUSTOM_MIN_UNCOMPRESSED_BLOCK_SIZE / 2)

#define KITTEN_RED_DEFAULT_MIN_MATCH_LENGTH 4
#define KITTEN_RED_DEFAULT_MEMORY_USAGE_LEVEL 3
#define KITTEN_RED_DEFAULT_HASH_TABLE_CHAIN_LIMIT 0
#define KITTEN_RED_DEFAULT_CACHE_MISS_OPTIMIZATION false
#define KITTEN_RED_DEFAULT_MIN_MATCH_OFFSET 0
#define KITTEN_RED_DEFAULT_MIN_UNCOMPRESSED_BLOCK_SIZE 8192
#define KITTEN_RED_DEFAULT_UNCOMPRESSED_BLOCK_MARGIN 128
#define KITTEN_RED_DEFAULT_SHORT_OFFSET_PENALTY 0

#define KITTEN_RED_COMPRESSION_LEVELS 22

#define KITTEN_RED_COMPRESSOR_MEMORY_USAGE_LEVELS 5

/*
	Additional compressor settings. Initialize with
	KittenRed_InitCompressorSettings() before changing individual fields.

	memoryUsageLevel: 0-4. Higher value decreases compression times but
	increases RAM consumption. Default (KITTEN_RED_DEFAULT_MEMORY_USAGE_LEVEL
	constant) is 3.

	minMatchLength: 4-254. Default (KITTEN_RED_DEFAULT_MIN_MATCH_LENGTH
	constant) is 4. Higher value decreases compression times but
	degrades compression ratio.

	hashTableChainLimit: 1-16777215. Zero (KITTEN_RED_DEFAULT_HASH_TABLE_CHAIN_LIMIT
	constant) selects the default limit for the compression level.
	Lower value decreases compression times but degrades compression ratio.

	cacheMissOptimization: if enabled, short matches with far offsets are
	rejected, which reduces cache misses during decompression (faster
	decompression) at the cost of compression ratio. Default
	(KITTEN_RED_DEFAULT_CACHE_MISS_OPTIMIZATION constant) is false.

	minMatchOffset: 0-256. Matches with a smaller offset are rejected.
	Default (KITTEN_RED_DEFAULT_MIN_MATCH_OFFSET constant) is 0 (no limit;
	offsets below 4 are never used by the format anyway).

	minUncompressedBlockSize: 1024-16777216. The compressor checks whether
	compressed data should be replaced with an uncompressed block once a
	segment's input or output reaches this size (segments that expand the
	data are checked earlier). Smaller values catch incompressible regions more
	precisely but add more block headers. Default
	(KITTEN_RED_DEFAULT_MIN_UNCOMPRESSED_BLOCK_SIZE constant) is 8192.

	uncompressedBlockMargin: 0 to half of minUncompressedBlockSize. A segment
	is stored uncompressed unless its compressed output is smaller than the
	uncompressed block by at least this many bytes. Higher value stores more
	barely compressible data uncompressed (faster decompression, slightly worse
	compression ratio). Default (KITTEN_RED_DEFAULT_UNCOMPRESSED_BLOCK_MARGIN
	constant) is 128.

	shortOffsetPenalty: 0-32. Matches with offsets below 64 are slow to
	decompress, because they read data the decompressor has just written.
	The compressor always prefers an equally good alternative to them (a farther
	copy of the same data); this value is the extra cost (in bytes) it assigns
	to matches like that, so they are only used if they save more than that.
	Higher value speeds up decompression but degrades compression ratio.
	Default (KITTEN_RED_DEFAULT_SHORT_OFFSET_PENALTY constant) is 0 (no
	compression ratio loss).

	progressCallback: called at the start of every parsing block (256 KB of
	input) with the current input and output data positions. Can be used to show
	the progress and the current compression ratio. The output position may
	lag slightly behind, because the compressor buffers up to one token
	block of output. Default is NULL (not called).

	progressUserData: passed to progressCallback unchanged. Default is NULL.
*/
typedef void (*KittenRed_ProgressCallback)(uint64_t inputDataPos,
	uint64_t outputDataPos, void* userData);

typedef struct KittenRed_CompressorSettings
{
	uint8_t memoryUsageLevel;
	uint8_t minMatchLength;
	uint32_t hashTableChainLimit;
	bool cacheMissOptimization;
	uint16_t minMatchOffset;
	uint32_t minUncompressedBlockSize;
	uint32_t uncompressedBlockMargin;
	uint8_t shortOffsetPenalty;
	KittenRed_ProgressCallback progressCallback;
	void* progressUserData;
} KittenRed_CompressorSettings;

/*
	Fills the compressor settings struct with default values.
*/
void KittenRed_InitCompressorSettings(KittenRed_CompressorSettings* settings);

/*
	Compresses data from an input buffer to an output buffer.

	Both buffers must be allocated with KittenRed_BufferSize(inputDataSize)
	bytes (the compressor may read past the end of the input data).
	
	Data that can't be compressed is stored in uncompressed blocks, so the
	output is at most a few bytes larger than the input. Any input size,
	including 0, is accepted.

	Compression levels: 1-22. You can also use compLevel argument
	to specify custom max. offset value (8192-16777215).

	settings: additional compressor settings (see KittenRed_CompressorSettings).
	Pass NULL to use the defaults.

	compressedSize: receives the size of the compressed data. Must not be NULL.

	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_PARAMETER_ERROR,
	KITTEN_RED_MEMORY_ERROR, KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR.
*/
int KittenRed_Compress(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint32_t comprLevel,
    const KittenRed_CompressorSettings* settings, uint64_t* compressedSize);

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
    uint64_t* compressedSize);
