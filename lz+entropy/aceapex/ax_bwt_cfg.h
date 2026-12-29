// ax_bwt_cfg.h - does this build have the BWT block codec (level 22, header version 5) and libsais (fast level 10)? (TB22MAC-1, 2.9.1)
//  - AX_BWT given (the Makefile, CMake, the package): src/bwt and libsais are separate units of the build.
//  - Neither AX_BWT nor AX_NO_BWT, a 64-bit target (x86-64, AArch64, RISC-V 64), and the tree beside this file holds src/bwt and
//    third_party/libsais with src on the include path - TurboBench builds src/aceapex_api.cpp alone with -I<aceapex>/src: the
//    library's unit compiles them in itself (AX_BWT_EMBED, src/ax_bwt_embed.inc). libsais's external names get the prefix ax_,
//    so a program that links another libsais (TurboBench links two) sees no duplicate symbol. Levels 22 and 10 write the same
//    bytes as in the separate build (claim head_bwt_embed). In 2.8.0 - 2.9.0 such a build refused level 22: TurboBench's
//    table showed "?aceapex 22 | 100 %" (macOS, 13.12.2026).
//  - AX_NO_BWT (Makefile AX_BWT=0, CMake -DACEAPEX_BWT=OFF), another target, or the files absent (lzbench copies the library's
//    flat sources only): level 22, header version 5 and level 10 are refused with an error code, never another encoder.
#pragma once
#if !defined(AX_BWT) && !defined(AX_NO_BWT) && !defined(__CUDACC__) && defined(__has_include) \
    && (defined(__x86_64__) || defined(_M_X64) || defined(__aarch64__) || defined(_M_ARM64) || (defined(__riscv) && __riscv_xlen == 64))
#if __has_include("bwt/archive_h23.cpp") && __has_include("../third_party/libsais/src/libsais.c") && __has_include(<libsais.h>)
#define AX_BWT 1
#define AX_BWT_EMBED 1
// every external name of third_party/libsais/src/libsais.c (nm -g of its object), so the embedded copy links beside any other
#define libsais                  ax_libsais
#define libsais_bwt              ax_libsais_bwt
#define libsais_bwt_aux          ax_libsais_bwt_aux
#define libsais_bwt_aux_ctx      ax_libsais_bwt_aux_ctx
#define libsais_bwt_ctx          ax_libsais_bwt_ctx
#define libsais_bwt_cyclic       ax_libsais_bwt_cyclic
#define libsais_bwt_cyclic_ctx   ax_libsais_bwt_cyclic_ctx
#define libsais_create_ctx       ax_libsais_create_ctx
#define libsais_ctx              ax_libsais_ctx
#define libsais_free_ctx         ax_libsais_free_ctx
#define libsais_gsa              ax_libsais_gsa
#define libsais_gsa_ctx          ax_libsais_gsa_ctx
#define libsais_int              ax_libsais_int
#define libsais_lcp              ax_libsais_lcp
#define libsais_plcp             ax_libsais_plcp
#define libsais_plcp_gsa         ax_libsais_plcp_gsa
#define libsais_plcp_int         ax_libsais_plcp_int
#define libsais_unbwt            ax_libsais_unbwt
#define libsais_unbwt_aux        ax_libsais_unbwt_aux
#define libsais_unbwt_aux_ctx    ax_libsais_unbwt_aux_ctx
#define libsais_unbwt_create_ctx ax_libsais_unbwt_create_ctx
#define libsais_unbwt_ctx        ax_libsais_unbwt_ctx
#define libsais_unbwt_cyclic     ax_libsais_unbwt_cyclic
#define libsais_unbwt_cyclic_ctx ax_libsais_unbwt_cyclic_ctx
#define libsais_unbwt_free_ctx   ax_libsais_unbwt_free_ctx
#endif
#endif
