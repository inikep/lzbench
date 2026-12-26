# ultrazip (Turbo / cl): a Rust crate, built into the Rust codecs' library
# (see "Rust codecs" in the Makefile) and called through its C ABI (ultrazip-ffi).
CODECS += ULTRAZIP
ULTRAZIP_UPSTREAM := git-tags https://gitlab.com/ultrazip/ultrazip desc=uz_turbo

ifneq ($(DONT_BUILD_ULTRAZIP),1)
    ifneq ($(HAVE_RUST),1)
        DONT_BUILD_ULTRAZIP := 1
    else ifneq ($(call cargo_at_least,1.95.0),1)
        $(info Cargo $(CARGO_VERSION) is older than 1.95 – skipping ultrazip build)
        DONT_BUILD_ULTRAZIP := 1
    else
        RUST_FEATURES += ultrazip
        RUST_DEPS += $(shell find $(addprefix $(SRC)lz+entropy/ultrazip/,Cargo.toml crates) -type f)
    endif
endif
