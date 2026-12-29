#include <algorithm>
#include <new>
#include <csc_enc.h>
#include <csc_memio.h>
#include <csc_typedef.h>
#include <csc_encoder_main.h>
#include <csc_default_alloc.h>
#include <stdlib.h>

struct CSCEncInstance {
    CSCEncoder encoder;
    MemIO io;
    ISzAlloc *alloc;
    uint32_t raw_blocksize;
};

void CSCEncProps_Init(CSCProps *p, uint32_t dict_size, int level) {
    // Keep room for the input block at the head of the sliding window.
    dict_size = std::clamp(std::min(dict_size, MaxDictSize) + 10 * KB, MinDictSize, MaxDictSize);
    p->dict_size = dict_size;
    level = std::clamp(level, 1, 5);
    p->DLTFilter = 1;
    p->TXTFilter = 1;
    p->EXEFilter = 1;
    p->csc_blocksize = 64 * KB;
    p->raw_blocksize = 2 * MB;

    // Double the number of buckets for each fourfold increase in dictionary size.
    uint32_t hbits = 20;
    for (uint32_t threshold = MB; threshold < dict_size; threshold *= 4)
        ++hbits;
    while ((1u << hbits) > dict_size)
        --hbits;

    p->lz_mode = level <= 2 ? 2 : 3;
    p->bt_size = p->bt_cyc = 0;
    p->bt_hash_bits = 0;
    p->hash_bits = hbits;
    switch (level) {
    case 1:
        p->hash_width = 1;
        p->hash_bits++;
        p->good_len = 32;
        break;
    case 2:
    case 4:
        p->hash_width = 8;
        p->hash_bits--;
        p->good_len = 24;
        break;
    case 3:
        p->hash_width = 2;
        p->hash_bits++;
        p->good_len = 16;
        break;
    case 5:
        p->hash_width = 0;
        p->good_len = 48;
        p->bt_cyc = 32;
        p->bt_hash_bits = hbits + 2;
        if (dict_size <= 16 * MB)
            p->bt_size = dict_size;
        else if (dict_size <= 64 * MB)
            p->bt_size = (dict_size - 16 * MB) / 2 + 16 * MB;
        else if (dict_size <= 256 * MB)
            p->bt_size = (dict_size - 64 * MB) / 4 + 40 * MB;
        else
            p->bt_size = (dict_size - 256 * MB) / 8 + 88 * MB;
        break;
    }
}

uint64_t CSCEnc_EstMemUsage(const CSCProps *p) {
    uint64_t ret = 0;
    ret += p->dict_size;
    ret += p->csc_blocksize * 2;
    if (p->bt_size)
        ret += ((1 << p->bt_hash_bits) + 2 * p->bt_size) * sizeof(uint32_t);
    if (p->hash_width)
        ret += (p->hash_width * (1 << p->hash_bits)) * sizeof(uint32_t);
    ret += 80 * KB * sizeof(uint32_t);
    ret += codingMode(p->dict_size).contexts * 256 * sizeof(uint16_t);
    ret += 256 * 256 * sizeof(uint32_t);
    ret += p->raw_blocksize;
    return ret;
}

CSCEncHandle CSCEnc_Create(const CSCProps *props, ISeqOutStream *outstream, ISzAlloc *alloc) {
    if (!validBlockSizes(*props))
        return nullptr;
    if (!alloc)
        alloc = default_alloc;
    void *memory = alloc->Alloc(alloc, sizeof(CSCEncInstance));
    if (!memory)
        return nullptr;
    auto *csc = new (memory) CSCEncInstance{};
    csc->alloc = alloc;
    csc->raw_blocksize = props->raw_blocksize;
    csc->io.Init(outstream, props->csc_blocksize, alloc);
    if (csc->encoder.Init(props, &csc->io, alloc) < 0) {
        csc->~CSCEncInstance();
        alloc->Free(alloc, csc);
        return nullptr;
    }
    return csc;
}

void CSCEnc_Destroy(CSCEncHandle p) {
    auto *csc = static_cast<CSCEncInstance *>(p);
    ISzAlloc *alloc = csc->alloc;
    csc->encoder.Destroy();
    csc->io.Destroy();
    csc->~CSCEncInstance();
    alloc->Free(alloc, csc);
}

void CSCEnc_WriteProperties(const CSCProps *props, uint8_t *s, int full) {
    (void)full;
    s[0] = CSC_V2 | (props->dict_size >> 24);
    s[1] = ((props->dict_size >> 16) & 0xff);
    s[2] = ((props->dict_size >> 8) & 0xff);
    s[3] = ((props->dict_size) & 0xff);
    s[4] = ((props->csc_blocksize >> 16) & 0xff);
    s[5] = ((props->csc_blocksize >> 8) & 0xff);
    s[6] = ((props->csc_blocksize) & 0xff);
    s[7] = ((props->raw_blocksize >> 16) & 0xff);
    s[8] = ((props->raw_blocksize >> 8) & 0xff);
    s[9] = ((props->raw_blocksize) & 0xff);
}

int CSCEnc_Encode(CSCEncHandle p, ISeqInStream *is, ICompressProgress *progress) {
    int ret = 0;
    CSCEncInstance *csc = (CSCEncInstance *)p;
    uint8_t *buf = (uint8_t *)csc->alloc->Alloc(csc->alloc, csc->raw_blocksize);
    if (!buf)
        return MEMORY_ERROR;
    uint64_t insize = 0;

    for (;;) {
        size_t size = csc->raw_blocksize;
        ret = is->Read(is, buf, &size);
        if (ret == 0 && size) {
            insize += size;
            ret = 0;
            try {
                csc->encoder.Compress(buf, size);
            } catch (int errcode) {
                ret = errcode;
            }
            if (progress)
                progress->Progress(progress, insize, csc->encoder.GetCompressedSize());
        } else if (ret != 0) {
            ret = READ_ERROR;
        }

        if (ret < 0 || size == 0)
            break;
    }
    csc->alloc->Free(csc->alloc, buf);
    return ret;
}

int CSCEnc_Encode_Flush(CSCEncHandle p) {
    CSCEncInstance *csc = (CSCEncInstance *)p;
    try {
        csc->encoder.WriteEOF();
        csc->encoder.Flush();
    } catch (int errcode) {
        return errcode;
    }
    return 0;
}
