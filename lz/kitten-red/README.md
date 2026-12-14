# Kitten Red

A byte-aligned, SIMD-friendly LZSS lossless data compression library in C99 with **compression ratios close to
zlib -9** and **decompression speeds close to LZ4**. For example, on the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia),
level 9 output is about 1.5% smaller than zlib -9 and decompresses at 5.1 GB/s, which is about 10 times faster
than zlib and slightly faster than LZ4. Results vary by data type (see the "Benchmarks" section for more details).

The compressor itself is very slow. On the Silesia corpus, it runs at about 3 MB/s at level 1,
0.29 MB/s at level 9, 0.1 MB/s at level 15 and 0.06 MB/s at level 22.
This makes Kitten Red suitable for "compress once, decompress many times" scenarios.

Kitten Red is **little-endian only**.

Currently, Kitten Red decompressors are **x86-only**. The library has hand-optimized decoders for **AVX2**-,
**AVX**-, **SSSE3**- and **SSE2**-capable CPUs. The decoders can be called directly, or the library can select
the fastest one at runtime (`KittenRed_Decompress()`).

Kitten Red has 22 compression levels (1-22). Levels 9-15 are recommended because they usually provide a
good balance between compression ratio and decompression speed.

The compressed data and file formats are described in [FORMAT.md](FORMAT.md).

Kitten Red is licensed under the BSD 2-Clause license.

## Benchmarks

Kitten Red was tested using the [fork](https://github.com/FedNazar/lzbench) of [lzbench](https://github.com/inikep/lzbench) 2.4.2
with Kitten Red support on a system with an AMD Ryzen 7 5800H CPU, 16 GB of RAM and
64-bit Debian Linux 13, using one CPU core. lzbench was compiled with GCC 14.2.0.

[Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia):

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **3.22 MB/s** |  **5613 MB/s** | **75280578** | **35.52** | silesia.tar|
| **kitten-red 1.0.0 -2**     |  **1.72 MB/s** |  **5661 MB/s** | **71680893** | **33.82** | silesia.tar|
| **kitten-red 1.0.0 -5**     |  **0.59 MB/s** |  **5201 MB/s** | **68199868** | **32.18** | silesia.tar|
| **kitten-red 1.0.0 -9**     |  **0.29 MB/s** |  **5151 MB/s** | **66650550** | **31.45** | silesia.tar|
| **kitten-red 1.0.0 -15**    |  **0.10 MB/s** |  **4755 MB/s** | **65329360** | **30.82** | silesia.tar|
| **kitten-red 1.0.0 -22**    |  **0.06 MB/s** |  **4108 MB/s** | **64812473** | **30.58** | silesia.tar|
| lz4 1.11.0              |   823 MB/s |  4978 MB/s |   100297489 | 47.32 | silesia.tar|
| lz4hc 1.11.0 -12        |  16.1 MB/s |  4984 MB/s |    77265864 | 36.46 | silesia.tar|
| zxc 1.0.0 -7            |  10.3 MB/s |  3837 MB/s |    70136956 | 33.09 | silesia.tar|
| zlib 1.4 -9             |  15.1 MB/s |   487 MB/s |    67643840 | 31.92 | silesia.tar|

[enwik8 dataset](https://mattmahoney.net/dc/textdata.html):

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **4.96 MB/s** |  **4568 MB/s** |    **39013964** | **39.01** | enwik8|
| **kitten-red 1.0.0 -2**     |  **2.42 MB/s** |  **4796 MB/s** |    **36455826** | **36.46** | enwik8|
| **kitten-red 1.0.0 -5**     |  **0.56 MB/s** |  **4437 MB/s** |    **33684677** | **33.68** | enwik8|
| **kitten-red 1.0.0 -9**     |  **0.22 MB/s** |  **4521 MB/s** |    **32293518** | **32.29** | enwik8|
| **kitten-red 1.0.0 -15**    |  **0.04 MB/s** |  **3816 MB/s** |    **30760944** | **30.76** | enwik8|
| **kitten-red 1.0.0 -22**    |  **0.02 MB/s** |  **2498 MB/s** |    **29871890** | **29.87** | enwik8|
| lz4 1.11.0              |   606 MB/s |  4471 MB/s |    56979928 | 56.98 | enwik8|
| lz4hc 1.11.0 -12        |  25.9 MB/s |  3948 MB/s |    41914265 | 41.91 | enwik8|
| zxc 1.0.0 -7            |  17.3 MB/s |  3506 MB/s |    36881740 | 36.88 | enwik8|
| zlib 1.4 -9             |  22.3 MB/s |   382 MB/s |    36475792 | 36.48 | enwik8|

### Individual Silesia files

Kitten Red's effectiveness varies with the type of data.

dickens:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **3.68 MB/s** |  **4712 MB/s** |     **4028715** | **39.53** | silesia/dickens|
| **kitten-red 1.0.0 -2**     |  **1.61 MB/s** |  **5112 MB/s** |     **3703401** | **36.33** | silesia/dickens|
| **kitten-red 1.0.0 -5**     |  **0.38 MB/s** |  **5410 MB/s** |     **3440575** | **33.76** | silesia/dickens|
| **kitten-red 1.0.0 -9**     |  **0.16 MB/s** |  **5621 MB/s** |     **3338945** | **32.76** | silesia/dickens|
| **kitten-red 1.0.0 -15**    |  **0.05 MB/s** |  **5760 MB/s** |     **3282212** | **32.20** | silesia/dickens|
| **kitten-red 1.0.0 -22**    |  **0.03 MB/s** |  **5789 MB/s** |     **3274191** | **32.12** | silesia/dickens|
| lz4 1.11.0              |   528 MB/s |  4237 MB/s |     6403052 | 62.82 | silesia/dickens|
| lz4hc 1.11.0 -12        |  20.1 MB/s |  3719 MB/s |     4376109 | 42.93 | silesia/dickens|
| zxc 1.0.0 -7            |  15.1 MB/s |  3951 MB/s |     3745486 | 36.75 | silesia/dickens|
| zlib 1.4 -9             |  14.4 MB/s |   398 MB/s |     3854735 | 37.82 | silesia/dickens|

mozilla:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **4.50 MB/s** |  **4972 MB/s** |    **21941958** | **42.84** | silesia/mozilla|
| **kitten-red 1.0.0 -2**     |  **2.87 MB/s** |  **4989 MB/s** |    **21224299** | **41.44** | silesia/mozilla|
| **kitten-red 1.0.0 -5**     |  **1.06 MB/s** |  **4839 MB/s** |    **20320403** | **39.67** | silesia/mozilla|
| **kitten-red 1.0.0 -9**     |  **0.57 MB/s** |  **4866 MB/s** |    **19963024** | **38.97** | silesia/mozilla|
| **kitten-red 1.0.0 -15**    |  **0.24 MB/s** |  **4045 MB/s** |    **19583539** | **38.23** | silesia/mozilla|
| **kitten-red 1.0.0 -22**    |  **0.13 MB/s** |  **3582 MB/s** |    **19423875** | **37.92** | silesia/mozilla|
| lz4 1.11.0              |   868 MB/s |  4506 MB/s |    26374675 | 51.49 | silesia/mozilla|
| lz4hc 1.11.0 -12        |  8.86 MB/s |  5030 MB/s |    22015047 | 42.98 | silesia/mozilla|
| zxc 1.0.0 -7            |  12.8 MB/s |  3372 MB/s |    21073491 | 41.14 | silesia/mozilla|
| zlib 1.4 -9             |  9.21 MB/s |   430 MB/s |    19044396 | 37.18 | silesia/mozilla|

mr:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **2.29 MB/s** |  **4866 MB/s** |     **4240467** | **42.53** | silesia/mr|
| **kitten-red 1.0.0 -2**     |  **1.47 MB/s** |  **4848 MB/s** |     **4081685** | **40.94** | silesia/mr|
| **kitten-red 1.0.0 -5**     |  **0.52 MB/s** |  **4518 MB/s** |     **3929500** | **39.41** | silesia/mr|
| **kitten-red 1.0.0 -9**     |  **0.29 MB/s** |  **4508 MB/s** |     **3859489** | **38.71** | silesia/mr|
| **kitten-red 1.0.0 -15**    |  **0.16 MB/s** |  **4557 MB/s** |     **3812643** | **38.24** | silesia/mr|
| **kitten-red 1.0.0 -22**    |  **0.11 MB/s** |  **4574 MB/s** |     **3805366** | **38.17** | silesia/mr|
| lz4 1.11.0              |   849 MB/s |  5119 MB/s |     5425551 | 54.42 | silesia/mr|
| lz4hc 1.11.0 -12        |  12.1 MB/s |  4770 MB/s |     4189274 | 42.02 | silesia/mr|
| zxc 1.0.0 -7            |  16.0 MB/s |  3577 MB/s |     3514706 | 35.25 | silesia/mr|
| zlib 1.4 -9             |  9.17 MB/s |   448 MB/s |     3660794 | 36.72 | silesia/mr|

nci:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **2.04 MB/s** |  **8919 MB/s** |     **3439188** | **10.25** | silesia/nci|
| **kitten-red 1.0.0 -2**     |  **1.15 MB/s** |  **9156 MB/s** |     **3143746** |  **9.37** | silesia/nci|
| **kitten-red 1.0.0 -5**     |  **0.43 MB/s** |  **8288 MB/s** |     **2780224** |  **8.29** | silesia/nci|
| **kitten-red 1.0.0 -9**     |  **0.24 MB/s** |  **7901 MB/s** |     **2601424** |  **7.75** | silesia/nci|
| **kitten-red 1.0.0 -15**    |  **0.11 MB/s** |  **8289 MB/s** |     **2443628** |  **7.28** | silesia/nci|
| **kitten-red 1.0.0 -22**    |  **0.07 MB/s** |  **7025 MB/s** |     **2373702** |  **7.07** | silesia/nci|
| lz4 1.11.0              |  1433 MB/s |  6945 MB/s |     5427457 | 16.18 | silesia/nci|
| lz4hc 1.11.0 -12        |  25.4 MB/s |  8101 MB/s |     3617489 | 10.78 | silesia/nci|
| zxc 1.0.0 -7            |  5.47 MB/s |  6559 MB/s |     3058258 |  9.11 | silesia/nci|
| zlib 1.4 -9             |  21.1 MB/s |  1148 MB/s |     2988001 |  8.91 | silesia/nci|

ooffice:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **7.72 MB/s** |  **3665 MB/s** |     **3608424** | **58.65** | silesia/ooffice|
| **kitten-red 1.0.0 -2**     |  **4.58 MB/s** |  **3687 MB/s** |     **3487215** | **56.68** | silesia/ooffice|
| **kitten-red 1.0.0 -5**     |  **1.40 MB/s** |  **3699 MB/s** |     **3362256** | **54.65** | silesia/ooffice|
| **kitten-red 1.0.0 -9**     |  **0.69 MB/s** |  **3717 MB/s** |     **3326720** | **54.07** | silesia/ooffice|
| **kitten-red 1.0.0 -15**    |  **0.56 MB/s** |  **3722 MB/s** |     **3320649** | **53.98** | silesia/ooffice|
| **kitten-red 1.0.0 -22**    |  **0.48 MB/s** |  **3722 MB/s** |     **3320142** | **53.97** | silesia/ooffice|
| lz4 1.11.0              |   750 MB/s |  4678 MB/s |     4338588 | 70.52 | silesia/ooffice|
| lz4hc 1.11.0 -12        |  23.6 MB/s |  4055 MB/s |     3535561 | 57.47 | silesia/ooffice|
| zxc 1.0.0 -7            |  22.5 MB/s |  2943 MB/s |     3399469 | 55.26 | silesia/ooffice|
| zlib 1.4 -9             |  15.1 MB/s |   301 MB/s |     3092926 | 50.27 | silesia/ooffice|

osdb:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **6.62 MB/s** |  **8418 MB/s** |     **3995171** | **39.61** | silesia/osdb|
| **kitten-red 1.0.0 -2**     |  **3.47 MB/s** |  **8392 MB/s** |     **3867272** | **38.34** | silesia/osdb|
| **kitten-red 1.0.0 -5**     |  **0.75 MB/s** |  **7697 MB/s** |     **3737590** | **37.06** | silesia/osdb|
| **kitten-red 1.0.0 -9**     |  **0.31 MB/s** |  **7672 MB/s** |     **3696735** | **36.65** | silesia/osdb|
| **kitten-red 1.0.0 -15**    |  **0.15 MB/s** |  **7997 MB/s** |     **3675656** | **36.44** | silesia/osdb|
| **kitten-red 1.0.0 -22**    |  **0.12 MB/s** |  **8000 MB/s** |     **3674917** | **36.44** | silesia/osdb|
| lz4 1.11.0              |   818 MB/s |  4959 MB/s |     5241663 | 51.97 | silesia/osdb|
| lz4hc 1.11.0 -12        |  42.5 MB/s |  5814 MB/s |     3946276 | 39.13 | silesia/osdb|
| zxc 1.0.0 -7            |  21.7 MB/s |  4140 MB/s |     3572641 | 35.42 | silesia/osdb|
| zlib 1.4 -9             |  30.8 MB/s |   509 MB/s |     3673177 | 36.42 | silesia/osdb|

reymont:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **2.26 MB/s** |  **5895 MB/s** |     **1918598** | **28.95** | silesia/reymont|
| **kitten-red 1.0.0 -2**     |  **1.00 MB/s** |  **6447 MB/s** |     **1784317** | **26.92** | silesia/reymont|
| **kitten-red 1.0.0 -5**     |  **0.27 MB/s** |  **7003 MB/s** |     **1674992** | **25.27** | silesia/reymont|
| **kitten-red 1.0.0 -9**     |  **0.13 MB/s** |  **7129 MB/s** |     **1634818** | **24.67** | silesia/reymont|
| **kitten-red 1.0.0 -15**    |  **0.08 MB/s** |  **7222 MB/s** |     **1618950** | **24.43** | silesia/reymont|
| **kitten-red 1.0.0 -22**    |  **0.05 MB/s** |  **7444 MB/s** |     **1613314** | **24.34** | silesia/reymont|
| lz4 1.11.0              |   510 MB/s |  3684 MB/s |     3157660 | 47.65 | silesia/reymont|
| lz4hc 1.11.0 -12        |  13.5 MB/s |  4658 MB/s |     2063053 | 31.13 | silesia/reymont|
| zxc 1.0.0 -7            |  7.49 MB/s |  4531 MB/s |     1837822 | 27.73 | silesia/reymont|
| zlib 1.4 -9             |  7.99 MB/s |   474 MB/s |     1823196 | 27.51 | silesia/reymont|

samba:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **3.39 MB/s** |  **6861 MB/s** |     **5627612** | **26.05** | silesia/samba|
| **kitten-red 1.0.0 -2**     |  **1.98 MB/s** |  **7074 MB/s** |     **5371597** | **24.86** | silesia/samba|
| **kitten-red 1.0.0 -5**     |  **0.72 MB/s** |  **6924 MB/s** |     **5056972** | **23.40** | silesia/samba|
| **kitten-red 1.0.0 -9**     |  **0.41 MB/s** |  **6543 MB/s** |     **4858747** | **22.49** | silesia/samba|
| **kitten-red 1.0.0 -15**    |  **0.20 MB/s** |  **7123 MB/s** |     **4750544** | **21.99** | silesia/samba|
| **kitten-red 1.0.0 -22**    |  **0.11 MB/s** |  **7078 MB/s** |     **4727597** | **21.88** | silesia/samba|
| lz4 1.11.0              |   903 MB/s |  5372 MB/s |     7631657 | 35.32 | silesia/samba|
| lz4hc 1.11.0 -12        |  17.4 MB/s |  5545 MB/s |     6096015 | 28.21 | silesia/samba|
| zxc 1.0.0 -7            |  11.7 MB/s |  4567 MB/s |     5616680 | 26.00 | silesia/samba|
| zlib 1.4 -9             |  28.0 MB/s |   598 MB/s |     5402710 | 25.01 | silesia/samba|

sao:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **8.84 MB/s** |  **6141 MB/s** |     **5689666** | **78.46** | silesia/sao|
| **kitten-red 1.0.0 -2**     |  **4.06 MB/s** |  **6228 MB/s** |     **5597051** | **77.18** | silesia/sao|
| **kitten-red 1.0.0 -5**     |  **1.03 MB/s** |  **5896 MB/s** |     **5559002** | **76.66** | silesia/sao|
| **kitten-red 1.0.0 -9**     |  **0.53 MB/s** |  **5710 MB/s** |     **5542276** | **76.42** | silesia/sao|
| **kitten-red 1.0.0 -15**    |  **0.24 MB/s** |  **5666 MB/s** |     **5534349** | **76.32** | silesia/sao|
| **kitten-red 1.0.0 -22**    |  **0.19 MB/s** |  **5790 MB/s** |     **5533903** | **76.31** | silesia/sao|
| lz4 1.11.0              |   820 MB/s |  6786 MB/s |     6790191 | 93.63 | silesia/sao|
| lz4hc 1.11.0 -12        |  27.0 MB/s |  4514 MB/s |     5670690 | 78.20 | silesia/sao|
| zxc 1.0.0 -7            |  28.5 MB/s |  3064 MB/s |     5587790 | 77.05 | silesia/sao|
| zlib 1.4 -9             |  18.6 MB/s |   357 MB/s |     5325920 | 73.44 | silesia/sao|

webster:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **3.24 MB/s** |  **5611 MB/s** |    **12795584** | **30.86** | silesia/webster|
| **kitten-red 1.0.0 -2**     |  **1.49 MB/s** |  **5861 MB/s** |    **11836421** | **28.55** | silesia/webster|
| **kitten-red 1.0.0 -5**     |  **0.41 MB/s** |  **5268 MB/s** |    **10903549** | **26.30** | silesia/webster|
| **kitten-red 1.0.0 -9**     |  **0.19 MB/s** |  **5333 MB/s** |    **10460703** | **25.23** | silesia/webster|
| **kitten-red 1.0.0 -15**    |  **0.05 MB/s** |  **4602 MB/s** |     **9998962** | **24.12** | silesia/webster|
| **kitten-red 1.0.0 -22**    |  **0.02 MB/s** |  **3385 MB/s** |     **9783299** | **23.60** | silesia/webster|
| lz4 1.11.0              |   617 MB/s |  4424 MB/s |    19952826 | 48.13 | silesia/webster|
| lz4hc 1.11.0 -12        |  23.0 MB/s |  4284 MB/s |    13823194 | 33.34 | silesia/webster|
| zxc 1.0.0 -7            |  9.45 MB/s |  3842 MB/s |    11906168 | 28.72 | silesia/webster|
| zlib 1.4 -9             |  20.5 MB/s |   453 MB/s |    12073475 | 29.12 | silesia/webster|

xml:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **2.33 MB/s** |  **9068 MB/s** |      **727694** | **13.61** | silesia/xml|
| **kitten-red 1.0.0 -2**     |  **1.30 MB/s** |  **9780 MB/s** |      **632596** | **11.83** | silesia/xml|
| **kitten-red 1.0.0 -5**     |  **0.61 MB/s** | **10540 MB/s** |      **597499** | **11.18** | silesia/xml|
| **kitten-red 1.0.0 -9**     |  **0.40 MB/s** | **10540 MB/s** |      **594523** | **11.12** | silesia/xml|
| **kitten-red 1.0.0 -15**    |  **0.28 MB/s** | **10640 MB/s** |      **591824** | **11.07** | silesia/xml|
| **kitten-red 1.0.0 -22**    |  **0.22 MB/s** | **10652 MB/s** |      **591738** | **11.07** | silesia/xml|
| lz4 1.11.0              |  1156 MB/s |  5868 MB/s |     1176288 | 22.01 | silesia/xml|
| lz4hc 1.11.0 -12        |  37.9 MB/s |  7925 MB/s |      759867 | 14.22 | silesia/xml|
| zxc 1.0.0 -7            |  8.42 MB/s |  6265 MB/s |      668824 | 12.51 | silesia/xml|
| zlib 1.4 -9             |  37.3 MB/s |   905 MB/s |      658905 | 12.33 | silesia/xml|

x-ray:

| Compressor name         | Compression| Decompress.| Compr. size | Ratio | Filename |
| ---------------         | -----------| -----------| ----------- | ----- | -------- |
| **kitten-red 1.0.0 -1**     |  **27.2 MB/s** |  **3545 MB/s** |     **7268375** | **85.77** | silesia/x-ray|
| **kitten-red 1.0.0 -2**     |  **19.3 MB/s** |  **3055 MB/s** |     **6952250** | **82.04** | silesia/x-ray|
| **kitten-red 1.0.0 -5**     |  **6.36 MB/s** |  **2397 MB/s** |     **6839786** | **80.71** | silesia/x-ray|
| **kitten-red 1.0.0 -9**     |  **3.41 MB/s** |  **2331 MB/s** |     **6777239** | **79.97** | silesia/x-ray|
| **kitten-red 1.0.0 -15**    |  **2.23 MB/s** |  **2329 MB/s** |     **6728691** | **79.40** | silesia/x-ray|
| **kitten-red 1.0.0 -22**    |  **2.24 MB/s** |  **2328 MB/s** |     **6728691** | **79.40** | silesia/x-ray|
| lz4 1.11.0              |  2287 MB/s | 15958 MB/s |     8377118 | 98.85 | silesia/x-ray|
| lz4hc 1.11.0 -12        |  43.5 MB/s |  3855 MB/s |     7172973 | 84.64 | silesia/x-ray|
| zxc 1.0.0 -7            |  32.5 MB/s |  2311 MB/s |     6130348 | 72.34 | silesia/x-ray|
| zlib 1.4 -9             |  34.1 MB/s |   281 MB/s |     6045038 | 71.33 | silesia/x-ray|

## Library usage examples in C

The library is located in the `lib` directory of this repository: public headers are in `lib/include/KittenRed`,
source code is in `lib/src`. To use it, add `lib/include` to the include path and compile every file in `lib/src`.

The decompressor detects supported instruction sets at runtime and uses the fastest decoder available
(AVX2, AVX, SSSE3 or SSE2). The decoders can also be called directly
(for example, `KittenRed_Decompress_AVX2()`, declared in the `KittenRed/decompressor_avx2.h` header).
The compressor uses AVX2 if it's compiled with AVX2 support (e.g. `-mavx2`).

All functions return a status code (`KITTEN_RED_SUCCESS` or an error code from `KittenRed/errors.h`)
and return sizes through output parameters.

Compress data from an input buffer and write it to an output buffer:

```c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "KittenRed/compressor.h"

int main()
{
	uint64_t inDataSize = 100000; // Example size
	unsigned char* inBuffer = (unsigned char*)malloc(KittenRed_BufferSize(inDataSize));
	
	if (inBuffer == NULL) return -1;
	
	// Code to put your data into the buffer goes here
	
	unsigned char* outBuffer = (unsigned char*)malloc(KittenRed_BufferSize(inDataSize));
	
	if (outBuffer == NULL)
	{
		free(inBuffer);
		return -1;
	}
	
	uint64_t outDataSize;
	int status = KittenRed_Compress(inBuffer, outBuffer, inDataSize, 
		9, // Compression level (1-22) or custom max. offset (8192-16777215)
		NULL, // Default settings
		&outDataSize);
	
	free(inBuffer);
	
	// Handle errors
	
	switch (status)
	{
		case KITTEN_RED_PARAMETER_ERROR:
			printf("Wrong parameters!\n");
			free(outBuffer);
			return -1;
		case KITTEN_RED_MEMORY_ERROR:
			printf("Failed to allocate memory!\n");
			free(outBuffer);
			return -1;
		case KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR:
			printf("Compressed data doesn't fit into the output buffer!\n");
			free(outBuffer);
			return -1;
	}
	
	// outBuffer now contains outDataSize bytes of compressed data
	
	free(outBuffer);
	
	return 0;
}
```

Decompress data from an input buffer and write it to an output buffer:

```c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "KittenRed/common.h"
#include "KittenRed/errors.h"
#include "KittenRed/decompressor.h"

int main()
{
	// Example sizes (the decompressed data size must be exact)
	uint64_t inDataSize = 50000;
	uint64_t outDataSize = 100000;
	
	unsigned char* inBuffer = (unsigned char*)malloc(KittenRed_BufferSize(inDataSize));
	
	if (inBuffer == NULL) return -1;
	
	// Code to load your compressed data into the buffer goes here
	
	unsigned char* outBuffer = (unsigned char*)malloc(KittenRed_BufferSize(outDataSize));
	
	if (outBuffer == NULL)
	{
		free(inBuffer);
		return -1;
	}
	
	int status = KittenRed_Decompress(inBuffer, outBuffer, 
		inDataSize, outDataSize);
		
	free(inBuffer);
		
	if (status == KITTEN_RED_DECOMPRESSION_ERROR)
	{
		printf("Decompression error!\n");
		free(outBuffer);
		return -1;
	}
	
	free(outBuffer);
	
	return 0;
}
```

Compress a file with additional settings and show the compression progress:

```c
#include <stdio.h>
#include <stdint.h>

#include "KittenRed/compressor.h"

// Called at the start of every 256 KB block of input data
void ProgressCallback(uint64_t inputDataPos, uint64_t outputDataPos, void* userData)
{
	printf("\rCompressed %llu bytes to %llu bytes", 
		(unsigned long long)inputDataPos, (unsigned long long)outputDataPos);
	fflush(stdout);
}

int main()
{
	KittenRed_CompressorSettings settings;
	KittenRed_InitCompressorSettings(&settings); // Fill in the default values first
	
	settings.memoryUsageLevel = 4; // (0-4; default - 3)
	settings.minMatchLength = 6; // (4-254; default - 4)
	settings.hashTableChainLimit = 128; // (1-16777215; default - 0, selected by the compression level)
	settings.progressCallback = ProgressCallback; // (default - NULL)
	settings.progressUserData = NULL; // Passed to the callback (default - NULL)
	
	// See KittenRed/compressor.h for the other settings
	
	uint64_t compressedSize;
	int status = KittenRed_CompressFile("input_file", "output_file.kit",
		9, // Compression level (1-22) or custom max. offset (8192-16777215)
		&settings, // Pass NULL to use the default settings
		&compressedSize); // Must not be NULL
	
	printf("\n");
		
	// Handle errors
	
	switch (status)
	{
		case KITTEN_RED_PARAMETER_ERROR:
			printf("Wrong parameters!\n");
			return -1;
		case KITTEN_RED_MEMORY_ERROR:
			printf("Failed to allocate memory!\n");
			return -1;
		case KITTEN_RED_FILE_READ_ERROR:
			printf("Failed to read the input file!\n");
			return -1;
		case KITTEN_RED_FILE_WRITE_ERROR:
			printf("Failed to write to the output file!\n");
			return -1;
		case KITTEN_RED_INCOMPRESSIBLE_DATA_ERROR:
			printf("Compressed data doesn't fit into the output buffer!\n");
			return -1;
	}
	
	printf("Compressed to %llu bytes\n", (unsigned long long)compressedSize);

	return 0;
}
```

Decompress a file:

```c
#include <stdio.h>
#include <stdint.h>

#include "KittenRed/errors.h"
#include "KittenRed/decompressor.h"

int main()
{
	uint64_t decompressedSize;
	int status = KittenRed_DecompressFile("input_file.kit", "output_file", 
		&decompressedSize);
	
	// Handle errors
	
	switch (status)
	{
		case KITTEN_RED_MEMORY_ERROR:
			printf("Failed to allocate memory!\n");
			return -1;
		case KITTEN_RED_FILE_READ_ERROR:
			printf("Failed to read the input file!\n");
			return -1;
		case KITTEN_RED_SIGNATURE_ERROR:
			printf("This file is not a Kitten Red-compressed file!\n");
			return -1;
		case KITTEN_RED_FILE_WRITE_ERROR:
			printf("Failed to write to the output file!\n");
			return -1;
		case KITTEN_RED_DECOMPRESSION_ERROR:
			printf("Decompression error!\n");
			return -1;
	}

	return 0;
}
```

Decompress a file into memory (to a buffer):

```c
#include <stdio.h>
#include <stdint.h>

#include "KittenRed/common.h"
#include "KittenRed/errors.h"
#include "KittenRed/decompressor.h"

int main()
{
	unsigned char* decompressedData;
	uint64_t decompressedSize;
	
	// This function will allocate decompressed data buffer 
	// internally and store a pointer to it in decompressedData
	int status = KittenRed_DecompressFileToMemory("input_file.kit", 
		&decompressedData, &decompressedSize);
		
	// Handle errors
	
	switch (status)
	{
		case KITTEN_RED_MEMORY_ERROR:
			printf("Failed to allocate memory!\n");
			return -1;
		case KITTEN_RED_FILE_READ_ERROR:
			printf("Failed to read the input file!\n");
			return -1;
		case KITTEN_RED_SIGNATURE_ERROR:
			printf("This file is not a Kitten Red-compressed file!\n");
			return -1;
		case KITTEN_RED_DECOMPRESSION_ERROR:
			printf("Decompression error!\n");
			return -1;
	}
	
	// decompressedData now contains decompressedSize bytes of data

	KittenRed_Deallocate(decompressedData); // You can use free() too
	
	return 0;
}
```

## Command-Line Utility

This repository contains the source code for the Kitten Red Command-Line Utility (`tools/cli`),
which compresses and decompresses files.

You can either build this tool yourself or download the binaries from the "Releases" section.
To get usage information, run it without arguments (`./kitten-red-cli`) or with `--help` (`./kitten-red-cli --help`).

Examples:

```
kitten-red-cli -9 input              # Compress with level 9 (1-22) to input.kit
kitten-red-cli -22 input -o out.kit  # Compress with level 22 to out.kit
kitten-red-cli -c20000 input         # Compress with custom max. offset (8192-16777215)
kitten-red-cli -4 input -m 4 -l 6    # Compress with level 4, memory usage level 4 and min. match length 6
kitten-red-cli -d input.kit          # Decompress to input
kitten-red-cli -d input.kit -o out   # Decompress to out
```

To build this tool, change your directory to `tools/cli` and run `make`. It requires a C++20 compiler.
GCC is used by default. To use Clang instead, run:

```
make CC=clang CXX=clang++
```

The compressor is built for CPUs with AVX2 support by default (the decompressor selects its decoder at
runtime regardless). To change the instruction set, set the `ISA_FLAGS` variable:

```
make ISA_FLAGS=-msse2
make ISA_FLAGS=-march=native
```

## AI usage

This project is AI-assisted:

- Gemini 3.8 Flash rewrote my original hand-written lazy matching compressor that was used
throughout the development of Kitten Red into the optimal parsing compressor (the original
one was evolved from my greedy matcher in my original [Kitten project](https://github.com/FedNazar/Kitten));
- Claude Opus 5.5 implemented uncompressed data blocks in the bytestream, made some bugfixes and
some additional optimizations, helped to clean up the final code and proof-read the docs.

## License

Kitten Red Library and Kitten Red CLI utility are licensed under the BSD 2-Clause license.
See the LICENSE file for more details.\
(C) 2025-2026 [Nazar Fedorenko](https://github.com/FedNazar/).
