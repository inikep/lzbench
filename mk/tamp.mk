# tamp
CODECS += TAMP
TAMP_UPSTREAM := git-tags https://github.com/BrianPugh/tamp
TAMP_OBJS  := lz/tamp/common.o lz/tamp/compressor.o lz/tamp/decompressor.o
TAMP_FLAGS := -std=gnu99
# The hash-chain match index of the 64-bit desktop match finder (tamp 2.4.0+): the same output,
# faster compression. bench/lz_codecs.cpp provides its buffer, so the macro is set for all files.
ifneq ($(DONT_BUILD_TAMP),1)
    ifneq (,$(filter x86_64% amd64% arm64% aarch64%,$(TARGET_ARCH)))
        ifneq ($(BUILD_ARCH),32-bit)
            DEFINES += -DTAMP_MATCH_INDEX=1
        endif
    endif
endif
# The macro changes the layout of TampCompressor: rebuild its users when this file changes, so
# that a build tree made before the macro was added does not link old objects with new ones
$(TAMP_OBJS) bench/lz_codecs.o: $(SOURCE_PATH)mk/tamp.mk
