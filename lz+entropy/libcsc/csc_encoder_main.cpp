#include <stdlib.h>
#include <csc_encoder_main.h>
#include <csc_common.h>

int CSCEncoder::Init(const CSCProps *p, MemIO *io, ISzAlloc *alloc) {
    alloc_ = alloc;

    rawblock_limit_ = p->raw_blocksize;

    analyzer_.Init();
    filters_.Init(alloc_);
    if (coder_.Init(io, alloc_) < 0)
        return -1;

    if (model_.Init(&coder_, p->dict_size, alloc_) < 0) {
        coder_.Destroy();
        return -1;
    }

    p_ = *p;
    if (lz_.Init(p, &model_, alloc_) < 0) {
        filters_.Destroy();
        coder_.Destroy();
        model_.Destroy();
        return -1;
    }

    use_filters_ = p->DLTFilter || p->EXEFilter || p->TXTFilter;
    return 0;
}

void CSCEncoder::compress_block(uint8_t *src, uint32_t size, uint32_t type) {
    if (size == 0)
        return;

    uint8_t cur_lz_mode = p_.lz_mode;

    if (type == DT_NORMAL) {
        model_.EncodeInt(type);
        lz_.EncodeNormal(src, size, cur_lz_mode);
    } else if (type == DT_EXE) {
        model_.EncodeInt(type);
        filters_.Forward_E89(src, size);
        lz_.EncodeNormal(src, size, cur_lz_mode);
    } else if (type == DT_ENGTXT) {
        if (uint32_t packed = filters_.Forward_Dict(src, size)) {
            model_.EncodeInt(type);
            model_.EncodeInt(size);
            size = packed;
        } else
            model_.EncodeInt(DT_NORMAL);
        lz_.EncodeNormal(src, size, cur_lz_mode);
    } else if (type == DT_BAD) {
        model_.EncodeInt(type);
        lz_.EncodeNormal(src, size, 5);
        model_.CompressBad(src, size);
    } else if (type == DT_ENTROPY) {
        model_.EncodeInt(type);
        lz_.EncodeNormal(src, size, 5);
        model_.CompressLiterals(src, size);
    } else if (type >= DT_DLT && type < DT_DLT + DLT_CHANNEL_MAX) {
        uint32_t chnNum = DltIndex[type - DT_DLT];
        model_.EncodeInt(type);
        lz_.EncodeNormal(src, size, 5);
        filters_.Forward_Delta(src, size, chnNum);
        model_.CompressRLE(src, size);

    } else {
        throw DECODE_ERROR;
    }
}

void CSCEncoder::Compress(uint8_t *src, uint32_t size) {
    uint32_t last_type, this_type;
    uint32_t last_begin, last_size;
    uint32_t cur_block_size;
    uint32_t bpb = 0;

    last_begin = last_size = 0;
    last_type = DT_NORMAL;

    for (uint32_t i = 0; i < size;) {
        cur_block_size = MIN(MinBlockSize, size - i);

        this_type = use_filters_ ? analyzer_.Analyze(src + i, cur_block_size, &bpb) : DT_NORMAL;

        if (this_type == DT_SKIP)
            this_type = last_type;

        if (this_type != DT_NORMAL) {
            if (this_type == DT_EXE && p_.EXEFilter == 0)
                this_type = DT_NORMAL;
            else if (this_type == DT_ENGTXT && p_.TXTFilter == 0)
                this_type = DT_NORMAL;
            else if (this_type >= DT_DLT && p_.DLTFilter == 0)
                this_type = DT_NORMAL;
        }

        if (this_type >= DT_DLT &&
            analyzer_.GetDltBpb(src + i, cur_block_size, DltIndex[this_type - DT_DLT]) >=
                bpb * 0.95) {
            this_type = DT_NORMAL;
        }

        if (this_type >= DT_NO_LZ) {
            if (lz_.IsDuplicateBlock(src + i, cur_block_size))
                this_type = DT_NORMAL;
        }

        if (last_type != this_type || last_size + cur_block_size > rawblock_limit_) {
            if (last_size) {
                compress_block(src + last_begin, last_size, last_type);
                model_.EncodeInt(0);
            }
            last_begin = i;
            last_size = 0;
        }

        last_type = this_type;
        last_size += cur_block_size;
        i += cur_block_size;
    }
    if (last_size) {
        compress_block(src + last_begin, last_size, last_type);
        model_.EncodeInt(1);
        coder_.Flush();
    }
}

void CSCEncoder::Flush() {
    coder_.Flush();
}

void CSCEncoder::WriteEOF() {
    model_.EncodeInt(SIG_EOF);
}

void CSCEncoder::Destroy() {
    coder_.Destroy();
    lz_.Destroy();
    model_.Destroy();
    filters_.Destroy();
}

int64_t CSCEncoder::GetCompressedSize() {
    return coder_.GetCodedLength();
}
