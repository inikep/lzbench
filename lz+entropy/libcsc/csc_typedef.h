#ifndef _CSC_TYPEDEF_H_
#define _CSC_TYPEDEF_H_

#include <stdint.h>
#include <csc_common.h>

struct DistanceTree {
    uint32_t offset;
    uint32_t bits;
};

constexpr DistanceTree distanceTrees[] = {{0, 3},  {8, 4},   {24, 4}, {40, 5},
                                          {72, 5}, {104, 5}, {136, 5}};

inline DistanceTree distanceTree(uint32_t len) {
    return distanceTrees[len < 6 ? len : 6];
}

struct CodingMode {
    uint32_t contexts;
    uint32_t literalShift;
    bool modelAlignment;
};

inline CodingMode codingMode(uint32_t dictSize) {
    // Short histories benefit from faster updates and fewer literal contexts.
    if (dictSize < 4 * 1024 * 1024)
        return {256, 4, true};
    return {8 * 256, 5, false};
}

// Use the previous byte and the top three bits of its predecessor.
inline uint32_t literalContext(const uint8_t *window, uint32_t pos) {
    return pos >= 2 ? window[pos - 1] + ((window[pos - 2] >> 5) << 8) : 0;
}

const uint32_t KB = 1024;
const uint32_t MB = 1048576;
const uint32_t MinBlockSize = 8 * KB;

const uint32_t MaxDictSize = 1024 * MB;
const uint32_t MinDictSize = 32 * KB;

inline bool validBlockSizes(const CSCProps &p) {
    return p.dict_size >= MinDictSize && p.dict_size <= MaxDictSize && p.csc_blocksize >= 5 &&
           p.csc_blocksize < 16 * MB && p.raw_blocksize > 0 && p.raw_blocksize < 16 * MB;
}

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

const uint32_t DT_NONE = 0x00;
const uint32_t DT_NORMAL = 0x01;
const uint32_t DT_ENGTXT = 0x02;
const uint32_t DT_EXE = 0x03;

const uint32_t DT_NO_LZ = 0x05;

const uint32_t DT_ENTROPY = 0x07;
const uint32_t DT_BAD = 0x08;
const uint32_t SIG_EOF = 0x09;
const uint32_t DT_DLT = 0x10;
const uint32_t DLT_CHANNEL_MAX = 5;
const uint32_t DltIndex[DLT_CHANNEL_MAX] = {1, 2, 3, 4, 8};

// DT_SKIP means same with last one
const uint32_t DT_SKIP = 0x1E;

#endif
