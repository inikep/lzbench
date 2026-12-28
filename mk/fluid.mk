# fluid (FluidCompressor codec, cold: no memory)
CODECS += FLUID
FLUID_UPSTREAM := git-tags https://github.com/devkancheti4-design/fluidcompressor
FLUID_OBJS  := misc/fluid/fluid_codec.o
# -fwrapv is required: the codec's integer laws assume 32-bit two's-complement wraparound.
FLUID_FLAGS := -I$(SRC)misc/fluid -std=gnu11 -fwrapv -w -DLOOP_LAW -DSHZX_NO_MAIN
