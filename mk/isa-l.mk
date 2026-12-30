# isa-l: only igzip (DEFLATE), and all of crc, whose dispatcher it uses for the gzip CRC
CODECS += ISA_L
ISA_L_UPSTREAM := git-tags https://github.com/intel/isa-l

ISA_L_DIR := lz+entropy/isa-l
ISA_L_OBJS := $(addprefix $(ISA_L_DIR)/, \
    $(addprefix igzip/, adler32_base.o encode_df.o flatten_ll.o huff_codes.o hufftables_c.o igzip.o \
    igzip_base.o igzip_icf_base.o igzip_icf_body.o igzip_inflate.o) \
    crc/crc_base.o crc/crc64_base.o)
# upstream also includes "igzip/....h" from its top directory
ISA_L_FLAGS := -DNDEBUG $(addprefix -I$(SRC)$(ISA_L_DIR)/,./ include/ igzip/ crc/)

# x86_64 and AArch64 use upstream's assembly, everything else its portable C.
# The x86_64 assembly needs NASM: without it isa-l is left out, rather than
# benchmarked as the much slower C code under the same name.
NASM ?= nasm
ifneq ($(BUILD_ARCH),32-bit)
    ifneq (,$(filter x86_64 amd64,$(TARGET_ARCH)))
        ISA_L_ASM := x86_64
    else ifneq (,$(filter aarch64 arm64,$(TARGET_ARCH)))
        ifneq ($(TARGET_WINDOWS),1)
            ISA_L_ASM := aarch64
        endif
    endif
endif

ifeq ($(ISA_L_ASM),x86_64)
    ifneq ($(DONT_BUILD_ISA_L),1)
        ifeq ($(shell $(NASM) -v 2>/dev/null),)
            $(info $(NASM) not found, disabling isa-l)
            DONT_BUILD_ISA_L := 1
        endif
    endif
    ifeq ($(TARGET_WINDOWS),1)
        ISA_L_NASMFLAGS := -f win64
    else ifeq ($(detected_OS),Darwin)
        ISA_L_NASMFLAGS := -f macho64 --prefix=_
    else
        ISA_L_NASMFLAGS := -f elf64
    endif
    ISA_L_OBJS += $(addprefix $(ISA_L_DIR)/, \
        $(addprefix igzip/, adler32_avx2_4.o adler32_sse.o encode_df_04.o encode_df_06.o \
        igzip_body.o igzip_decode_block_stateless_01.o igzip_decode_block_stateless_04.o \
        igzip_deflate_hash.o igzip_finish.o igzip_gen_icf_map_lh1_04.o igzip_gen_icf_map_lh1_06.o \
        igzip_icf_body_h1_gr_bt.o igzip_icf_finish.o igzip_inflate_multibinary.o igzip_multibinary.o \
        igzip_set_long_icf_fg_04.o igzip_set_long_icf_fg_06.o igzip_update_histogram_01.o \
        igzip_update_histogram_04.o proc_heap.o rfc1951_lookup.o) \
        $(addprefix crc/, crc_const.o crc16_t10dif_01.o crc16_t10dif_avx2.o crc16_t10dif_by16_10.o \
        crc16_t10dif_copy_by4.o crc16_t10dif_copy_by4_02.o crc32_ieee_01.o crc32_ieee_avx2.o \
        crc32_ieee_by16_10.o crc32_iscsi_01.o crc32_iscsi_by8_02.o crc32_iscsi_by16_10.o \
        crc32_iscsi_avx2.o crc_multibinary.o crc64_ecma_refl_by8.o crc64_ecma_refl_avx2.o \
        crc64_ecma_refl_by16_10.o crc64_ecma_norm_by8.o crc64_ecma_norm_avx2.o \
        crc64_ecma_norm_by16_10.o crc64_iso_refl_by8.o crc64_iso_refl_avx2.o \
        crc64_iso_refl_by16_10.o crc64_iso_norm_by8.o crc64_iso_norm_avx2.o \
        crc64_iso_norm_by16_10.o crc64_jones_refl_by8.o crc64_jones_refl_avx2.o \
        crc64_jones_refl_by16_10.o crc64_jones_norm_by8.o crc64_jones_norm_avx2.o \
        crc64_jones_norm_by16_10.o crc64_rocksoft_refl_by8.o crc64_rocksoft_refl_avx2.o \
        crc64_rocksoft_refl_by16_10.o crc64_rocksoft_norm_by8.o crc64_rocksoft_norm_avx2.o \
        crc64_rocksoft_norm_by16_10.o crc32_gzip_refl_by8.o crc32_gzip_refl_avx2.o \
        crc32_gzip_refl_by16_10.o))
else ifeq ($(ISA_L_ASM),aarch64)
    ISA_L_OBJS += $(addprefix $(ISA_L_DIR)/, \
        igzip/proc_heap_base.o \
        $(addprefix igzip/aarch64/, encode_df.o gen_icf_map.o igzip_decode_huffman_code_block_aarch64.o \
        igzip_deflate_body_aarch64.o igzip_deflate_finish_aarch64.o igzip_deflate_hash_aarch64.o \
        igzip_inflate_multibinary_arm64.o igzip_isal_adler32_neon.o \
        igzip_multibinary_aarch64_dispatcher.o igzip_multibinary_arm64.o igzip_set_long_icf_fg.o \
        isal_deflate_icf_body_hash_hist.o isal_deflate_icf_finish_hash_hist.o isal_update_histogram.o) \
        $(addprefix crc/aarch64/, crc_multibinary_arm.o crc16_t10dif_pmull.o crc16_t10dif_copy_pmull.o \
        crc32_ieee_norm_pmull.o crc64_ecma_refl_pmull.o crc64_ecma_norm_pmull.o \
        crc64_iso_refl_pmull.o crc64_iso_norm_pmull.o crc64_jones_refl_pmull.o \
        crc64_jones_norm_pmull.o crc64_rocksoft_refl_pmull.o crc64_rocksoft_norm_pmull.o \
        crc32_iscsi_refl_pmull.o crc32_gzip_refl_pmull.o crc32_iscsi_3crc_fold.o \
        crc32_gzip_refl_3crc_fold.o crc32_iscsi_crc_ext.o crc32_gzip_refl_crc_ext.o \
        crc32_mix_default.o crc32c_mix_default.o crc32_mix_neoverse_n1.o crc32c_mix_neoverse_n1.o \
        crc_aarch64_dispatcher.o))
else
    ISA_L_OBJS += $(addprefix $(ISA_L_DIR)/, \
        igzip/igzip_base_aliases.o igzip/proc_heap_base.o crc/crc_base_aliases.o)
endif

vpath %.asm $(SOURCE_PATH)

# The .asm files include each other and NASM's -MD does not list the included
# ones, so every assembly object depends on all of them
ISA_L_ASM_SRCS := $(wildcard $(addprefix $(SRC)$(ISA_L_DIR)/,igzip/*.asm crc/*.asm include/*.asm))

$(ISA_L_DIR)/%.o: $(ISA_L_DIR)/%.asm $(ISA_L_ASM_SRCS)
	@$(MKDIR) $(dir $@)
	$(NASM) $(ISA_L_NASMFLAGS) $(CODEC_FLAGS) $< -o $@

$(ISA_L_DIR)/%.o: $(ISA_L_DIR)/%.S
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(CODEC_FLAGS) -D__ASSEMBLY__ $< -c -o $@
