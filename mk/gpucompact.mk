# GPUCompact: CUDA only (make ENABLE_CUDA=1)
ifeq ($(HAVE_CUDA),1)
    CODECS += GPUCOMPACT
    GPUCOMPACT_UPSTREAM := git-tags https://github.com/UDPSendToFailed/gpucompact
    GPUCOMPACT_OBJS := $(addprefix bwt/gpucompact/, kernels.cu.o context.cu.o gpucompact_lzbench.o)
    # kernels.cu uses __match_any_sync, which needs compute capability 7.0 (Volta)
    $(GPUCOMPACT_OBJS): override CUDA_ARCH := $(filter-out 50 52 60 61,$(CUDA_ARCH))
endif
