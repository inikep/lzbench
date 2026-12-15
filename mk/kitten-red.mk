# kitten-red: x86 only, 32-bit and 64-bit (SSE2-, SSSE3-, AVX-, AVX2-decoders
# selected at runtime), little-endian only
CODECS += KITTEN_RED
KITTEN_RED_UPSTREAM := git-tags https://github.com/FedNazar/KittenRed

ifeq (,$(filter x86_64% amd64% i386% i486% i586% i686%,$(TARGET_ARCH)))
    DONT_BUILD_KITTEN_RED ?= 1
endif

ifeq ($(TARGET_BIG_ENDIAN),1)
    DONT_BUILD_KITTEN_RED ?= 1
endif

# The slowest decoder needs SSE2
ifneq ($(shell echo|$(CC) $(CODE_FLAGS) -dM -E - -march=native 2>/dev/null|grep -c '__SSE2__'), 1)
    DONT_BUILD_KITTEN_RED ?= 1
endif

KITTEN_RED_OBJS  := $(addprefix lz/kitten-red/lib/src/, common.o compressor.o decompressor.o \
    decompressor_sse2.o decompressor_ssse3.o decompressor_avx.o decompressor_avx2.o)
KITTEN_RED_FLAGS := -I$(SRC)lz/kitten-red/lib/include
