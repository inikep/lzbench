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

#pragma once

#include <stdint.h>

/*
	Decompresses data from an input buffer and writes it to an output buffer.
	
	Returns KITTEN_RED_SUCCESS after writing exactly outputDataSize bytes.
	Possible error: KITTEN_RED_DECOMPRESSION_ERROR.
*/
int KittenRed_Decompress(unsigned char* inputData, unsigned char* outputData,
    uint64_t inputDataSize, uint64_t outputDataSize);

/*
	Decompresses data from a file and writes it to a new file.
	
	decompressedSize: receives the size of the decompressed data. Can be NULL.
	
	Returns KITTEN_RED_SUCCESS. Possible errors: KITTEN_RED_DECOMPRESSION_ERROR,
	KITTEN_RED_FILE_READ_ERROR, KITTEN_RED_FILE_WRITE_ERROR, KITTEN_RED_MEMORY_ERROR,
	KITTEN_RED_SIGNATURE_ERROR.
*/
int KittenRed_DecompressFile(const char* inFile, const char* outFile, uint64_t* decompressedSize);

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
    unsigned char** outputData, uint64_t* decompressedSize);
