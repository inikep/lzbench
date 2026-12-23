# krapfli: a Rust crate, built into the Rust codecs' library (see "Rust codecs"
# in the Makefile) and called through its C ABI (krapfli-ffi). It writes Brotli
# streams, which the Brotli library decompresses.
CODECS += KRAPFLI
KRAPFLI_NEEDS := BROTLI
KRAPFLI_UPSTREAM := git-tags https://github.com/ymeadows/krapfli

ifneq ($(DONT_BUILD_KRAPFLI),1)
    ifneq ($(HAVE_RUST),1)
        DONT_BUILD_KRAPFLI := 1
    else ifneq ($(call cargo_at_least,1.95.0),1)
        $(info Cargo $(CARGO_VERSION) is older than 1.95 – skipping krapfli build)
        DONT_BUILD_KRAPFLI := 1
    else
        RUST_FEATURES += krapfli
        RUST_DEPS += $(shell find $(addprefix $(SRC)lz+entropy/krapfli/,Cargo.toml crates) -type f)
    endif
endif
