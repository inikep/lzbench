/*
	Kitten Red Compression Library
    Decompressor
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

#include "KittenRed/decompressor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "KittenRed/errors.h"
#include "KittenRed/common.h"
#include "common_internal.h"

#define KITTEN_RED_MAX_EXPANSION_RATIO (KITTEN_RED_MAX_MATCH_LENGTH / 3)

#if defined(__x86_64__) || defined(__i386__)

#include "KittenRed/decompressor_avx2.h"
#include "KittenRed/decompressor_avx.h"
#include "KittenRed/decompressor_ssse3.h"
#include "KittenRed/decompressor_sse2.h"

#include "cpuid_internal.h"

#endif

/*
	Decompresses data from an input buffer and writes it to an output buffer.
	
	Returns KITTEN_RED_SUCCESS after writing exactly outputDataSize bytes.
	Possible error: KITTEN_RED_DECOMPRESSION_ERROR.
*/
int KittenRed_Decompress(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize)
{
    #if defined(__x86_64__) || defined(__i386__)
        uint32_t features = KittenRed_GetCPUFeatures();

        if (features & KITTEN_RED_CPU_AVX2)
            return KittenRed_Decompress_AVX2(inputData, outputData, inputDataSize, outputDataSize);
        else if (features & KITTEN_RED_CPU_AVX)
            return KittenRed_Decompress_AVX(inputData, outputData, inputDataSize, outputDataSize);
        else if (features & KITTEN_RED_CPU_SSSE3)
            return KittenRed_Decompress_SSSE3(inputData, outputData, inputDataSize, outputDataSize);
        else if (features & KITTEN_RED_CPU_SSE2)
            return KittenRed_Decompress_SSE2(inputData, outputData, inputDataSize, outputDataSize);
    #endif

	return KITTEN_RED_DECOMPRESSION_ERROR;
}

/*
	Decompresses data from a file and writes it to an output buffer.
	
	This function allocates an output buffer internally and stores a
	pointer to it in *outputData (NULL on error). Use KittenRed_Deallocate()
	or free() to deallocate that memory.
	
	decompressedSize: receives the size of the decompressed data. Can be NULL.
	
	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_DECOMPRESSION_ERROR,
	KITTEN_RED_FILE_READ_ERROR, KITTEN_RED_MEMORY_ERROR, KITTEN_RED_SIGNATURE_ERROR,
	KITTEN_RED_PARAMETER_ERROR (outputData is NULL).
*/
int KittenRed_DecompressFileToMemory(const char* inFile,
    unsigned char** outputData, uint64_t* decompressedSize)
{
    if (outputData == NULL) return KITTEN_RED_PARAMETER_ERROR;
    *outputData = NULL;

    FILE* compressedFile = fopen(inFile, "rb");
    if (compressedFile == NULL) return KITTEN_RED_FILE_READ_ERROR;

    // Get input file size
	
	struct _stat64 fileStat;
	int statResult = _stat64(inFile, &fileStat);
	
	if (statResult < 0)
	{
		fclose(compressedFile);
		return KITTEN_RED_FILE_READ_ERROR;
	}
	
	uint64_t inputDataSize = fileStat.st_size;

    if (inputDataSize < KITTEN_RED_FILE_HEADER_SIZE)
    {
        fclose(compressedFile);
        return KITTEN_RED_DECOMPRESSION_ERROR;
    }

    if (!KittenRed_FitsSizeT(KittenRed_BufferSize(inputDataSize)))
    {
        fclose(compressedFile);
        return KITTEN_RED_MEMORY_ERROR;
    }

    unsigned char* inputData = (unsigned char*)malloc(sizeof(unsigned char) *
        (KittenRed_BufferSize(inputDataSize)));
    if (inputData == NULL)
    {
        fclose(compressedFile);
        return KITTEN_RED_MEMORY_ERROR;
    }
	
	// Read the file into memory

    if (fread(inputData, 1, inputDataSize, compressedFile) < inputDataSize)
    {
        fclose(compressedFile);
        free(inputData);
        return KITTEN_RED_FILE_READ_ERROR;
    }

    fclose(compressedFile);

    // Check signature and version (the reserved header bytes are ignored)
    uint16_t version;
    memcpy(&version, inputData + KITTEN_RED_VERSION_OFFSET, sizeof(version));

    if (memcmp(inputData, KITTEN_RED_SIGNATURE, KITTEN_RED_SIGNATURE_SIZE) ||
        version != KITTEN_RED_BYTESTREAM_VERSION)
    {
        free(inputData);
        return KITTEN_RED_SIGNATURE_ERROR;
    }

    // Get uncompressed data size

    uint64_t outputDataSize;
    memcpy(&outputDataSize, inputData + KITTEN_RED_DATA_SIZE_OFFSET, sizeof(outputDataSize));

    uint64_t compressedDataSize = inputDataSize - KITTEN_RED_FILE_HEADER_SIZE;
    uint64_t minCompressedDataSize = outputDataSize / KITTEN_RED_MAX_EXPANSION_RATIO +
        (outputDataSize % KITTEN_RED_MAX_EXPANSION_RATIO != 0);

    if (outputDataSize > UINT64_MAX - KITTEN_RED_SAFE_DISTANCE || minCompressedDataSize > compressedDataSize)
    {
        free(inputData);
        return KITTEN_RED_DECOMPRESSION_ERROR;
    }

    if (!KittenRed_FitsSizeT(KittenRed_BufferSize(outputDataSize)))
    {
        free(inputData);
        return KITTEN_RED_MEMORY_ERROR;
    }

    unsigned char* decompressedData = (unsigned char*)malloc(sizeof(unsigned char) *
        (KittenRed_BufferSize(outputDataSize)));
    if (decompressedData == NULL)
    {
        free(inputData);
        return KITTEN_RED_MEMORY_ERROR;
    }

    int result = KittenRed_Decompress(inputData + KITTEN_RED_FILE_HEADER_SIZE,
        decompressedData, inputDataSize - KITTEN_RED_FILE_HEADER_SIZE, outputDataSize);

    free(inputData);

    if (result != KITTEN_RED_SUCCESS)
    {
        free(decompressedData);
        return result;
    }

    *outputData = decompressedData;
    if (decompressedSize != NULL) *decompressedSize = outputDataSize;
    return KITTEN_RED_SUCCESS;
}

/*
	Decompresses data from a file and writes it to a new file.
	
	decompressedSize receives the size of the decompressed data. Can be NULL.
	
	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_DECOMPRESSION_ERROR,
	KITTEN_RED_FILE_READ_ERROR, KITTEN_RED_FILE_WRITE_ERROR, KITTEN_RED_MEMORY_ERROR,
	KITTEN_RED_SIGNATURE_ERROR.
*/
int KittenRed_DecompressFile(const char* inFile, const char* outFile, uint64_t* decompressedSize)
{
    unsigned char* outputData;
    uint64_t outputDataSize;
    int result = KittenRed_DecompressFileToMemory(inFile, &outputData, &outputDataSize);

    if (result != KITTEN_RED_SUCCESS) return result;

    FILE* decompressedFile = fopen(outFile, "wb");
    if (decompressedFile == NULL)
    {
        KittenRed_Deallocate(outputData);
        return KITTEN_RED_FILE_WRITE_ERROR;
    }
	
    if (!KittenRed_WriteFile(outputData, outputDataSize, decompressedFile))
    {
        fclose(decompressedFile);
        KittenRed_Deallocate(outputData);
        return KITTEN_RED_FILE_WRITE_ERROR;
    }

    if (fclose(decompressedFile) != 0)
    {
        KittenRed_Deallocate(outputData);
        return KITTEN_RED_FILE_WRITE_ERROR;
    }

    KittenRed_Deallocate(outputData);

    if (decompressedSize != NULL) *decompressedSize = outputDataSize;
    return KITTEN_RED_SUCCESS;
}