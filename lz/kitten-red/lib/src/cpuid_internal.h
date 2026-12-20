/*
	Kitten Red Compression Library
    Internal CPU feature detection functions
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

#define KITTEN_RED_CPU_SSE2  (1u << 0)
#define KITTEN_RED_CPU_SSSE3 (1u << 1)
#define KITTEN_RED_CPU_AVX   (1u << 2)
#define KITTEN_RED_CPU_AVX2  (1u << 3)

#if defined(__x86_64__) || defined(__i386__)

#include <stddef.h>
#include <cpuid.h>

#define KITTEN_RED_CPU_DETECTED (1u << 31)

static inline uint32_t KittenRed_DetectCPUFeatures(void)
{
	uint32_t features = KITTEN_RED_CPU_DETECTED;
	unsigned int eax, ebx, ecx, edx;

	if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx))
		return features;

	if (edx & bit_SSE2)  features |= KITTEN_RED_CPU_SSE2;
	if (ecx & bit_SSSE3) features |= KITTEN_RED_CPU_SSSE3;

	// AVX also requires OS support for saving YMM registers (OSXSAVE + XCR0 bits 1 and 2)
	if ((ecx & bit_AVX) && (ecx & bit_OSXSAVE))
	{
		uint32_t xcr0Low, xcr0High;
		__asm__ volatile ("xgetbv" : "=a"(xcr0Low), "=d"(xcr0High) : "c"(0));

		if ((xcr0Low & 0x6) == 0x6)
		{
			features |= KITTEN_RED_CPU_AVX;

			if (__get_cpuid_max(0, NULL) >= 7)
			{
				__cpuid_count(7, 0, eax, ebx, ecx, edx);
				if (ebx & bit_AVX2) features |= KITTEN_RED_CPU_AVX2;
			}
		}
	}

	return features;
}

/*
	Returns a bitmask of KITTEN_RED_CPU_* flags supported by the CPU and the OS.
	Detection runs once; the result is cached (per source file that includes this header).
*/
static inline uint32_t KittenRed_GetCPUFeatures(void)
{
	// A race between threads only causes a redundant detection
	static volatile uint32_t cachedFeatures = 0;

	uint32_t features = cachedFeatures;
	if (features == 0)
	{
		features = KittenRed_DetectCPUFeatures();
		cachedFeatures = features;
	}

	return features;
}

#else

static inline uint32_t KittenRed_GetCPUFeatures(void)
{
	return 0;
}

#endif
