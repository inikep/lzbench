# Third-party notices

## Google Brotli C encoder (v1.2.1)

- Location: `crates/krapfli-cref/vendor/brotli/` (optional, isolated crate `krapfli-cref`)
- Upstream: https://github.com/google/brotli, tag v1.2.1, commit db24a98aed38a16de78cc05ca15cdd8dc2a0d92d
- Contents: unmodified `c/common`, `c/enc`, and four public headers from `c/include/brotli`. The decoder is not included. See `crates/krapfli-cref/VENDORED.md` for the file list and SHA-256 hashes.
- Purpose: produces the baseline encoding that krapfli output is compared against. It is not part of the krapfli encoder itself.
- License: MIT

```
Copyright (c) 2009, 2010, 2013-2016 by the Brotli Authors.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```


## mbrotli encoder adopted into `crates/krapfli-seed` (0.5.23)

- Location: `crates/krapfli-seed/` (the quality 10 and 11 encoder used for krapfli's seed streams)
- Upstream: https://github.com/M-Compressors/mbrotli, version 0.5.23, commit f0ba888cc15fbbc234359fa713606072f10a6c30
- Contents: the quality 10 and 11 encoder pipeline and its unit tests, modified (see `crates/krapfli-seed/PROVENANCE.md` for the file mapping and every change). mbrotli is itself a port of the Google Brotli reference encoder; its static dictionary and lookup tables, prefix-code and context tables, and encoder algorithms are derived from google/brotli and remain under the Brotli Authors' license above.
- License: mbrotli is dual-licensed MIT OR Apache-2.0; krapfli uses it under MIT. Full text: `crates/krapfli-seed/LICENSE-MIT`.

```
MIT License

Copyright (c) 2026 mbrotli contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Google Brotli data and code ported into `crates/krapfli` (v1.2.1)

- Upstream: https://github.com/google/brotli, tag v1.2.1, commit db24a98aed38a16de78cc05ca15cdd8dc2a0d92d
- License: MIT (the license text above applies to every item below)
- Copied data:
  - `crates/krapfli/data/dictionary.bin`: the RFC 7932 static dictionary, copied unmodified from `c/common/dictionary.bin` (122,784 bytes).
  - `tests/conformance/google-brotli/`: the decoder test vectors from `tests/testdata`, copied unmodified with their `LICENSE` file (see `SOURCE.txt` there).
- Ported to Rust (translated, not copied verbatim):
  - `crates/krapfli/src/transform.rs`: the 121-entry transform table and the uppercase routine of `c/common/transform.c`.
  - `crates/krapfli/src/context.rs`: the UTF-8 and signed context lookup tables of `c/common/context.c`.
  - `crates/krapfli/src/dictionary.rs`: the word size and offset tables of `c/common/dictionary.c`.
  - `crates/krapfli/src/prefix/write.rs`: the code-length run-length encoding of `BrotliWriteHuffmanTree` and helpers in `c/enc/entropy_encode.c`.
  - `crates/krapfli/src/prefix/smooth.rs`: `BrotliOptimizeHuffmanCountsForRle` from `c/enc/entropy_encode.c`.
  - `crates/krapfli/src/encode/context_map.rs`: the context map run-length and move-to-front scheme of `EncodeContextMap` in `c/enc/brotli_bit_stream.c`.
- The decoder in `crates/krapfli/src/parse/` and `crates/krapfli/src/interpret/` is written from RFC 7932; `c/dec/decode.c` was consulted to match its acceptance rules exactly (padding checks, distance cache rules, the empty transformed word quirk).
