# CSC and CSArc 3.4

CSC is a lossless LZ77 compressor with a range coder. CSArc adds file names,
directories, parallel workers, and a compressed index with per-fragment Adler-32
checksums.

CSC 3.4 writes version 2 archives and raw streams. Keep the 3.3 executable
to unpack files created with 3.3. Run any of the three tools with `--version`
to check the software version.

## Build and check

Use a C++17 compiler and Make. The checks also use a POSIX shell, Python 3
and clang-format.

```sh
cd src
make -j4
make test
make lint
make format  # rewrite C++ sources and headers
```

The build produces `csarc`, `libcsc.a`, `csc` and the standalone decoder `decomp`.
Run the examples below from `src`.

## Archive files

```sh
./csarc a -r -m2 -d32m -t2 project.csa archiver libcsc
./csarc l -v project.csa
./csarc t -t2 project.csa
./csarc x -o restored project.csa 'archiver/*.cpp'
```

Place options before the archive name. Quote selection patterns so the shell
passes them to CSArc. Extraction overwrites existing output files.

| Option | Effect |
| --- | --- |
| `-m1` … `-m5` | Fastest through strongest compression. Default is `-m2`. |
| `-d32k` … `-d1024m` | Per-worker dictionary. The suffixes use powers of 1024. |
| `-r` | Recurse into directories. Symbolic links are skipped. |
| `-f` | Allow overwriting an existing archive. |
| `-t1` … `-t8` | Set the number of codec workers. Each has its own buffers and I/O threads. |
| `-p1` … `-p255` | Split a single file into up to this many independent parts. Use with `-t` for more parallelism at the cost of shared history. |
| `-o DIR` | Extract under DIR. |
| `-v` | Include fragment IDs and checksums when listing. |

## Raw streams

```sh
./csc c -m2 -d32m input data.csc
./csc d data.csc output
./decomp data.csc another-copy
```

The encoder accepts `-fdelta0`, `-fexe0` and `-ftxt0` to disable individual
filters. See [csc_enc.h](src/libcsc/csc_enc.h) and
[csc_dec.h](src/libcsc/csc_dec.h) for the stream API.

## Codec notes

- The analyzer classifies 8 KiB chunks. Adjacent chunks of the same type share
  a coding pass. Filters handle text, x86 calls and jumps, and interleaved
  numeric data. Stored blocks bypass the bit coder after byte alignment.
- Short matches use 3- and 4-byte hashes. A 7-byte hash selects a candidate
  bucket at levels 1–4 or a binary tree at level 5. Levels 1–2 use lazy
  parsing. Levels 3–5 price alternative paths using the current model.
- The last three token types predict literal, match and repeat flags.
  Match lengths and distance slots are range-coded. The literal model
  uses the preceding byte and three high bits of the byte before it.
  With a window below 4 MiB, it uses just the preceding byte, adapts
  faster and learns the low two distance bits. Other distance suffix
  bits go to a separate bit stream.
- CSArc groups related files into tasks. Each worker exchanges buffers with
  a reader and a writer. An index at the end maps file fragments to blocks.

The text filter uses the original 122 nonempty entries in their original
order. Probability models start from equal odds for each stream.

The design draws on LZMA and the original archiver drew on ZPAQ. The E89
filter came from Shelwien, the text dictionary from Sami Runsas, and the
Adler-32 implementation from Mark Adler's zlib code.

See the [enwik8 benchmark](benchmarks/RESULTS.md) and the
[public corpus comparison](benchmarks/CORPORA.md) for timings, archive sizes
and reproduction steps.
