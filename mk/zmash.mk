# zmash: a Rust crate, built into the Rust codecs' library (see "Rust codecs"
# in the Makefile) and called through a small C ABI of lzbench's own (zmash-ffi)
CODECS += ZMASH
ZMASH_UPSTREAM := git-tags https://github.com/ptweezy/zmash

ifneq ($(DONT_BUILD_ZMASH),1)
    ifneq ($(HAVE_RUST),1)
        DONT_BUILD_ZMASH := 1
    else ifneq ($(call cargo_at_least,1.100.0),1)
        $(info Cargo $(CARGO_VERSION) is older than 1.100 – skipping zmash build)
        DONT_BUILD_ZMASH := 1
    else
        RUST_FEATURES += zmash
        RUST_DEPS += $(shell find $(addprefix $(SRC)lz+entropy/zmash/,Cargo.toml src zmash-ffi) -type f)
    endif
endif
