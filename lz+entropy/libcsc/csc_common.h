#ifndef _CSC_COMMON_H_
#define _CSC_COMMON_H_

#include <stdint.h>

#include <Types.h>

#define CSC_VERSION "3.4"

// The top bit of the dictionary size distinguishes the new stream format.
#define CSC_V2 0x80
#define CSC_PROP_SIZE (4 + 3 + 3)

#define MEMORY_ERROR (-95)
#define DECODE_ERROR (-96)
#define WRITE_ERROR (-97)
#define READ_ERROR (-98)

const size_t CSC_WRITE_ABORT = (size_t)-1;

typedef struct _CSCProps {
    // LZ77 dictionary size, 32 KB to 1GB, real size is 8KB less
    size_t dict_size;

    // compressed stream block size, leaving it as default is good
    uint32_t csc_blocksize; // must be < 16M

    // uncompressed block size, it determines how much data
    // can be tried to process in one comp/decom call back.
    // default 2 * MB
    uint32_t raw_blocksize; // must be < 16M

    // Encoder settings. A zero width or tree size disables that match finder.
    uint8_t hash_bits;
    uint8_t hash_width;
    uint8_t bt_hash_bits;
    uint32_t bt_size;
    uint32_t bt_cyc;
    uint8_t good_len;
    uint8_t lz_mode; // 1 greedy, 2 lazy, 3 minimum cost

    uint8_t DLTFilter;
    uint8_t TXTFilter;
    uint8_t EXEFilter;
} CSCProps;

#endif
