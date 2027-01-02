# PMX uses POSIX threads and file I/O.
CODECS += PMX
PMX_UPSTREAM := git-tags https://github.com/ChetanChekuri/pmx
PMX_OBJS := misc/pmx/pmx.o
PMX_FLAGS := -std=c++17 -DPMX_NO_MAIN -pthread
ifneq ($(TARGET_ARCH):$(findstring linux,$(TARGET_MACHINE)),x86_64:linux)
    DONT_BUILD_PMX ?= 1
endif
ifeq ($(BUILD_ARCH),32-bit)
    DONT_BUILD_PMX ?= 1
endif
