# Vendored librapidarchive subset

This directory contains the subset of <https://github.com/mxmlnkn/librapidarchive> needed by
lzbench's `indexed_bzip2` codec. The sources are copied, not included as a Git submodule; lzbench
does not use submodules for codecs.

The tree mirrors the upstream `src/` layout:

```text
src/core
src/filereader
src/indexed_bzip2
src/external/bzip2
src/external/libsais
```

The current snapshot is librapidarchive `v2.1.0` at `7f3f2b905` (indexed_bzip2 2.1.0). The version in
the lzbench root `README.md` and `bench/lzbench.h` is the authoritative one.

`src/external/bzip2_version/bz_version.h` is copied from upstream and used by the vendored bzip2
build through its include directory. The vendored `bzlib.h` includes
`src/external/bzip2/bzip2_prefix.h`, and the libsais build includes
`src/external/libsais_prefix.h`; both are copied from upstream and prefix the symbols so lzbench's
stock bzip2 and libbsc codecs can be linked into the same binary.

`tools/sync-indexed-bzip2.py` updates this subset from a librapidarchive tag or commit and reports
files that need a `mk/indexed_bzip2.mk` update.
