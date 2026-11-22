#pragma once

#ifdef LIBRAPIDARCHIVE_ENABLE_KERNEL_OVERRIDE
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string_view>
#endif


/* The translation unit stays on the baseline ISA. The SIMD kernels are compiled with function target
 * attributes and selected at runtime, so the same binary also runs on CPUs without AVX2 or AVX-512. */
#if ( defined( __GNUC__ ) || defined( __clang__ ) ) && ( defined( __x86_64__ ) || defined( __i386__ ) )
    #include <immintrin.h>
    #define LIBRAPIDARCHIVE_COMPILE_X86_SIMD_KERNELS 1
#else
    #define LIBRAPIDARCHIVE_COMPILE_X86_SIMD_KERNELS 0
#endif

/* Some kernels are only compiled for 64-bit x86. */
#if LIBRAPIDARCHIVE_COMPILE_X86_SIMD_KERNELS && defined( __x86_64__ )
    #define LIBRAPIDARCHIVE_COMPILE_X86_64_SIMD_KERNELS 1
#else
    #define LIBRAPIDARCHIVE_COMPILE_X86_64_SIMD_KERNELS 0
#endif

/* NEON is available on AArch64 and on ARMv7 builds that enable it. */
#if defined( __ARM_NEON ) || defined( __aarch64__ )
    #include <arm_neon.h>
    #define LIBRAPIDARCHIVE_HAS_NEON 1
#else
    #define LIBRAPIDARCHIVE_HAS_NEON 0
#endif

/* The bzip2 symbol and newline kernels need the AArch64 byte/table instructions. ARMv7 keeps the portable
 * kernels but can still use the NEON Move-to-Front helper, which has its own endian guard. */
#if LIBRAPIDARCHIVE_HAS_NEON && defined( __aarch64__ )
    #define LIBRAPIDARCHIVE_COMPILE_NEON_KERNELS 1
#else
    #define LIBRAPIDARCHIVE_COMPILE_NEON_KERNELS 0
#endif

/* Kernels that reinterpret packed uint64_t data as bytes only match the little-endian layout. Keep this
 * separate so the endian-independent NEON kernels remain available on big-endian targets. */
#if LIBRAPIDARCHIVE_COMPILE_NEON_KERNELS \
    && defined( __BYTE_ORDER__ ) && ( __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ )
    #define LIBRAPIDARCHIVE_COMPILE_NEON_LITTLE_ENDIAN_KERNELS 1
#else
    #define LIBRAPIDARCHIVE_COMPILE_NEON_LITTLE_ENDIAN_KERNELS 0
#endif

/* SSE2 is baseline on x86_64 and on 32-bit MSVC with /arch:SSE2. On 32-bit GCC/Clang it requires -msse2.
 * ARM64EC defines _M_X64/_M_AMD64 but is an ARM64 target and must not take the x86 SSE2 path. */
#if ( defined( __SSE2__ ) || ( defined( _M_IX86_FP ) && ( _M_IX86_FP >= 2 ) ) \
    || defined( _M_AMD64 ) || defined( _M_X64 ) ) && !defined( _M_ARM64EC )
    #include <emmintrin.h>

    #define LIBRAPIDARCHIVE_HAS_SSE2 1
#else
    #define LIBRAPIDARCHIVE_HAS_SSE2 0
#endif


namespace rapidgzip
{
namespace simd
{
/**
 * Runtime-selectable SIMD implementations shared by the dispatch points in the library. Individual
 * components may not implement every variant, so they combine this with their own isSupported().
 */
enum class SimdKernel
{
    AUTOMATIC,
    PORTABLE,
    SSE2,
    SSE41,
    AVX2,
    AVX512,
    NEON,
};


[[nodiscard]] constexpr const char*
toString( const SimdKernel kernel ) noexcept
{
    switch ( kernel )
    {
    case SimdKernel::AUTOMATIC:
        return "automatic";
    case SimdKernel::PORTABLE:
        return "portable";
    case SimdKernel::SSE2:
        return "sse2";
    case SimdKernel::SSE41:
        return "sse4.1";
    case SimdKernel::AVX2:
        return "avx2";
    case SimdKernel::AVX512:
        return "avx512";
    case SimdKernel::NEON:
        return "neon";
    }
    return "unknown";
}


#ifdef LIBRAPIDARCHIVE_ENABLE_KERNEL_OVERRIDE
/**
 * Returns the candidate named by the environment variable. The caller still has to check whether its
 * component implements that kernel.
 */
template<typename Kernel>
[[nodiscard]] inline std::optional<Kernel>
kernelFromEnvironment( const char* const             environmentVariable,
                       std::initializer_list<Kernel> candidates ) noexcept
{
    const auto* const value = std::getenv( environmentVariable );
    if ( value == nullptr ) {
        return std::nullopt;
    }

    const std::string_view name{ value };
    for ( const auto candidate : candidates ) {
        if ( name == toString( candidate ) ) {
            return candidate;
        }
    }
    return std::nullopt;
}
#endif
}  // namespace simd
}  // namespace rapidgzip
