# aceapex
CODECS += ACEAPEX
ACEAPEX_UPSTREAM := gh-release yasha1971-coder/aceapex

# aceapex assumes a little-endian CPU: its round trip fails on s390x
ifeq ($(TARGET_BIG_ENDIAN),1)
    DONT_BUILD_ACEAPEX ?= 1
endif

# AX_NO_BWT: without the BWT block codec and libsais (upstream's src/bwt, src/dense and
# third_party/libsais are not vendored), so the library refuses its levels 10, 22 and 27,
# which lzbench does not use, and ax_bwt_cfg.h does not look for those files
ACEAPEX_OBJS  := lz+entropy/aceapex/aceapex_lzbench.o
ACEAPEX_FLAGS := -I$(SRC)lz+entropy/aceapex -I$(SRC)bench -I$(SRC)lz+entropy/zstd/lib -DAX_NO_BWT
ACEAPEX_NEEDS := ZSTD

# Optional CUDA decoder for the aceapex format (make ENABLE_CUDA=1). It is not
# switched off by DONT_BUILD_ACEAPEX.
ifeq ($(HAVE_CUDA),1)
    OBJ_GROUPS += ACEAPEX_CUDA
    ACEAPEX_CUDA_OBJS := lz+entropy/aceapex/cuda/aceapex_cuda.cu.o lz+entropy/aceapex/cuda/aceapex_cuda_lzbench.o
endif
