#include <new>
#include <iterator>
#include <algorithm>
#include <csc_dec.h>
#include <csc_memio.h>
#include <csc_filters.h>
#include <csc_typedef.h>
#include <csc_default_alloc.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#if defined(__GNUC__)
#define CSC_INLINE inline __attribute__((always_inline))
#define CSC_COLD __attribute__((cold))
#else
#define CSC_INLINE inline
#define CSC_COLD
#endif

class CSCDecoder {
    static unsigned split(uint32_t &range, uint32_t &code, uint32_t prob) {
        uint32_t bound = (range >> 12) * prob;
        bool bit = code < bound;
        range = bit ? bound : range - bound;
        code = bit ? code : code - bound;
        return bit;
    }

    static uint32_t adapt(uint32_t prob, unsigned bit, unsigned shift) {
        return prob - (prob >> shift) + (bit ? (4095u >> shift) : 0);
    }

    CSC_COLD void refillRange() {
        outsize_ += rc_size_;
        if (io_->ReadRCData(rc_buf_, rc_bufsize_) < 0)
            throw (int)READ_ERROR;
        rc_size_ = 0;
    }

    template <class T> unsigned decodeBit(T &prob, unsigned shift = 5) {
        if (rc_range_ < (1u << 24)) {
            if (rc_size_ == rc_bufsize_)
                refillRange();
            rc_range_ <<= 8;
            rc_code_ = (rc_code_ << 8) | rc_buf_[rc_size_++];
        }
        unsigned bit = split(rc_range_, rc_code_, prob);
        prob = adapt(prob, bit, shift);
        return bit;
    }

    template <class T> CSC_COLD unsigned treeTail(T *probs, unsigned bits, unsigned shift) {
        unsigned node = 1;
        for (unsigned i = 0; i < bits; ++i)
            node = node * 2 + decodeBit(probs[node], shift);
        return node - (1u << bits);
    }

    template <unsigned Bits, class T> CSC_INLINE unsigned decodeTree(T *probs, unsigned shift = 5) {
        // Each bit consumes at most one byte. Only the tail can cross a block.
        if (rc_bufsize_ - rc_size_ < Bits)
            return treeTail(probs, Bits, shift);

        unsigned node = 1;
        uint32_t range = rc_range_, code = rc_code_;
        // Volatile reads keep Clang from delaying the byte and child loads
        // until it knows which one the current bit needs.
        const volatile uint8_t *next = rc_buf_ + rc_size_;
        unsigned prob = probs[1];
        for (unsigned i = 0; i < Bits; ++i) {
            unsigned byte = *next;
            bool normalize = range < (1u << 24);
            range = normalize ? range << 8 : range;
            code = normalize ? (code << 8) | byte : code;
            next += normalize;

            unsigned bit = split(range, code, prob);
            probs[node] = adapt(prob, bit, shift);
            if (i + 1 < Bits) {
                const volatile T *children = probs + node * 2;
                unsigned left = children[0], right = children[1];
                prob = bit ? right : left;
            }
            node = node * 2 + bit;
        }
        rc_range_ = range;
        rc_code_ = code;
        rc_size_ = next - rc_buf_;
        return node - (1u << Bits);
    }

    bool startBlock() {
        if (io_->ReadRCData(rc_buf_, rc_bufsize_) < 5 || io_->ReadBCData(bc_buf_, bc_bufsize_) < 1)
            return false;
        rc_range_ = UINT32_MAX;
        rc_code_ =
            (uint32_t(rc_buf_[1]) << 24) | (rc_buf_[2] << 16) | (rc_buf_[3] << 8) | rc_buf_[4];
        rc_size_ = 5;
        bc_size_ = bc_curbits_ = bc_curval_ = 0;
        return true;
    }

    uint32_t directBits(uint32_t len) {
        if (bc_curbits_ < len) {
            if (bc_bufsize_ - bc_size_ < 4) {
                fillBits(len);
            } else {
                // Peek at a word but consume only the bytes needed before a raw block.
                const uint8_t *p = bc_buf_ + bc_size_;
                uint32_t word = (uint32_t(p[0]) << 24) | (p[1] << 16) | (p[2] << 8) | p[3];
                unsigned bits = (len - bc_curbits_ + 7) & ~7u;
                bc_curval_ = (bc_curval_ << bits) | (word >> (32 - bits));
                bc_curbits_ += bits;
                bc_size_ += bits / 8;
            }
        }
        bc_curbits_ -= len;
        return (bc_curval_ >> bc_curbits_) & ((1u << len) - 1);
    }

    CSC_COLD void fillBits(uint32_t len) {
        while (bc_curbits_ < len) {
            if (bc_size_ == bc_bufsize_) {
                outsize_ += bc_size_;
                if (io_->ReadBCData(bc_buf_, bc_bufsize_) < 0)
                    throw (int)READ_ERROR;
                bc_size_ = 0;
            }
            bc_curval_ = (bc_curval_ << 8) | bc_buf_[bc_size_++];
            bc_curbits_ += 8;
        }
    }

    uint32_t decode_int() {
        uint32_t slot = directBits(5);
        return slot ? (1u << slot) + directBits(slot) : directBits(1);
    }

    int decode_bad(uint8_t *dst, uint32_t *size, uint32_t max_bsize) {
        *size = decode_int();
        if (*size > max_bsize) {
            return -1;
        }

        bc_curbits_ = 0;
        for (uint32_t i = 0; i < *size;) {
            if (bc_size_ == bc_bufsize_) {
                outsize_ += bc_size_;
                if (io_->ReadBCData(bc_buf_, bc_bufsize_) < 0)
                    return READ_ERROR;
                bc_size_ = 0;
            }
            uint32_t n = std::min(*size - i, bc_bufsize_ - bc_size_);
            memcpy(dst + i, bc_buf_ + bc_size_, n);
            bc_size_ += n;
            i += n;
        }
        return 0;
    }

    int decode_rle(uint8_t *dst, uint32_t *size, uint32_t max_bsize) {
        uint32_t sCtx = 0;

        if (p_delta_ == NULL) {
            p_delta_ = (uint32_t *)alloc_->Alloc(alloc_, 256 * 256 * sizeof(uint32_t));
            if (!p_delta_)
                return MEMORY_ERROR;
            for (uint32_t i = 0; i < 256 * 256; i++)
                p_delta_[i] = 2048;
        }

        *size = decode_int();
        if (*size > max_bsize) {
            return -1;
        }

        for (uint32_t i = 0; i < *size;) {
            if (!decodeBit(p_rle_flag_)) {
                sCtx = decodeTree<8>(p_delta_ + sCtx * 256);
                dst[i++] = sCtx;
            } else {
                uint32_t len = decodeMatchLength() + 11;
                if (i == 0) {
                    // invalid compression stream
                    return -1;
                }

                while (len-- > 0 && i < *size) {
                    dst[i] = dst[i - 1];
                    i++;
                }
                sCtx = dst[i - 1];
            }
        }
        return 0;
    }

    CSC_INLINE uint32_t decodeLiteral() {
        unsigned ctx = literalContext(wnd_, wnd_curpos_) & (mode_.contexts - 1);
        ctx_ = decodeTree<8>(p_lit_ + ctx * 256, mode_.literalShift);
        state_ = (state_ * 4) & 0x3F;

        return ctx_;
    }

    int decodeLiterals(uint8_t *dst, uint32_t *size, uint32_t max_bsize) {
        *size = decode_int();
        if (*size > max_bsize) {
            return -1;
        }

        for (uint32_t i = 0; i < *size; i++) {
            ctx_ = decodeTree<8>(p_lit_ + ctx_ * 256, mode_.literalShift);
            dst[i] = ctx_;
        }
        return 0;
    }

    CSC_INLINE uint32_t decodeLength() {
        if (!decodeBit(p_matchlen_slot_[0]))
            return decodeTree<3>(p_matchlen_extra1_);
        if (!decodeBit(p_matchlen_slot_[1]))
            return 8 + decodeTree<3>(p_matchlen_extra2_);
        return 16 + decodeTree<7>(p_matchlen_extra3_);
    }

    uint32_t decodeLongLength() {
        uint32_t len = 143;
        while (!decodeBit(p_longlen_)) {
            if (len > (1u << 24))
                throw (int)DECODE_ERROR;
            len += 143;
        }
        return len + decodeLength();
    }

    CSC_INLINE uint32_t decodeMatchLength() {
        uint32_t len = decodeLength();
        return len == 143 ? decodeLongLength() : len;
    }

    CSC_INLINE void decodeMatch(uint32_t &dist, uint32_t &len) {
        len = decodeMatchLength();
        auto [pdist_pos, sbits] = distanceTree(len);
        uint32_t *p = p_dist_ + pdist_pos;
        uint32_t slot;
        if (sbits == 5)
            slot = decodeTree<5>(p);
        else if (sbits == 4)
            slot = decodeTree<4>(p);
        else
            slot = decodeTree<3>(p);
        if (slot <= 2)
            dist = slot;
        else {
            uint32_t ebits = slot - 2;
            dist = (1u << ebits) + 1;
            if (mode_.modelAlignment) {
                unsigned low = decodeBit(p_align_[1]);
                dist += low;
                if (ebits > 1)
                    dist += decodeBit(p_align_[2 + low]) << 1;
                if (ebits > 2)
                    dist += directBits(ebits - 2) << 2;
            } else {
                dist += directBits(ebits);
            }
        }
        state_ = (state_ * 4 + 1) & 0x3F;

        return;
    }

    void set_lit_ctx(uint32_t c) { ctx_ = c; }

    CSC_INLINE void decodeRepeat(uint32_t &rep_idx, uint32_t &match_len) {
        auto *p = p_repdist_ + state_ * 3;
        unsigned high = decodeBit(p[0]);
        rep_idx = 2 * high + decodeBit(p[1 + high]);
        match_len = decodeMatchLength();
        state_ = (state_ * 4 + 3) & 0x3F;
    }

    int lz_decode(uint8_t *dst, uint32_t *size, uint32_t limit);
    void lz_copy2dict(uint8_t *src, uint32_t size);

  public:
    int Init(MemIO *io, uint32_t dict_size, uint32_t csc_blocksize, ISzAlloc *alloc) {
        io_ = io;
        alloc_ = alloc;

        outsize_ = 0;

        filters_.Init(alloc_);
        rc_buf_ = (uint8_t *)alloc_->Alloc(alloc_, csc_blocksize);
        bc_buf_ = (uint8_t *)alloc_->Alloc(alloc_, csc_blocksize);
        if (!rc_buf_ || !bc_buf_ || !startBlock())
            return -1;

        // model
        mode_ = codingMode(dict_size);
        p_lit_ = (uint16_t *)alloc_->Alloc(alloc_, mode_.contexts * 256 * sizeof(uint16_t));
        if (!p_lit_)
            return -1;

        std::fill_n(p_align_, std::size(p_align_), 2048);
        std::fill_n(p_state_, std::size(p_state_), 2048);
        std::fill_n(p_lit_, mode_.contexts * 256, 2048);
        std::fill_n(p_repdist_, std::size(p_repdist_), 2048);
        std::fill_n(p_dist_, std::size(p_dist_), 2048);
        std::fill_n(p_rle_len_, std::size(p_rle_len_), 2048);

        std::fill_n(p_matchlen_slot_, std::size(p_matchlen_slot_), 2048);
        std::fill_n(p_matchlen_extra1_, std::size(p_matchlen_extra1_), 2048);
        std::fill_n(p_matchlen_extra2_, std::size(p_matchlen_extra2_), 2048);
        std::fill_n(p_matchlen_extra3_, std::size(p_matchlen_extra3_), 2048);

        p_longlen_ = 2048;
        p_rle_flag_ = 2048;
        state_ = 0;
        ctx_ = 0;

        // LZ engine
        wnd_size_ = dict_size;
        wnd_ = (uint8_t *)alloc_->Alloc(alloc_, wnd_size_ + 8);
        if (!wnd_)
            return -1;

        wnd_curpos_ = 0;
        rep_dist_[0] = rep_dist_[1] = rep_dist_[2] = rep_dist_[3] = 0;
        return 0;
    }

    void Destroy() {
        alloc_->Free(alloc_, p_lit_);
        alloc_->Free(alloc_, p_delta_);
        alloc_->Free(alloc_, wnd_);
        alloc_->Free(alloc_, rc_buf_);
        alloc_->Free(alloc_, bc_buf_);
        filters_.Destroy();
    }

    int Decompress(uint8_t *dst, uint32_t *size, uint32_t max_bsize);
    uint64_t GetCompressedSize() { return outsize_ + rc_size_ + bc_size_; }

  private:
    ISzAlloc *alloc_;
    MemIO *io_;
    Filters filters_;

    // For entropy coder
    uint8_t *rc_buf_;
    uint8_t *bc_buf_;

    // indicates the full size of buffer range/bit coder
    uint32_t rc_bufsize_;
    uint32_t bc_bufsize_;

    uint32_t rc_range_, rc_code_;

    // for bit coder
    uint32_t bc_curbits_;
    uint64_t bc_curval_;

    // byte counts of output bytes by range coder and bit coder
    uint32_t bc_size_;
    uint32_t rc_size_;
    int64_t outsize_;

    // For model
    uint32_t p_rle_flag_;
    uint32_t p_rle_len_[16];

    CodingMode mode_;
    uint32_t p_align_[4];
    uint16_t *p_lit_;
    uint32_t *p_delta_;

    uint32_t p_repdist_[64 * 3];
    uint32_t p_dist_[8 + 16 * 2 + 32 * 4]; // len 0 , < 64

    uint32_t p_matchlen_slot_[2];
    uint32_t p_matchlen_extra1_[8];
    uint32_t p_matchlen_extra2_[8];
    uint32_t p_matchlen_extra3_[128];

    uint32_t p_longlen_;
    uint32_t ctx_;
    uint32_t p_state_[64 * 2];
    uint32_t state_;

    // For LZ Engine
    uint32_t rep_dist_[4];
    uint32_t wnd_size_;
    uint8_t *wnd_;
    uint32_t wnd_curpos_;
    bool wrapped_ = false;
};

int CSCDecoder::lz_decode(uint8_t *dst, uint32_t *size, uint32_t limit) {
    uint32_t start = wnd_curpos_;
    uint32_t written = 0;
    uint32_t i = 0;
    for (;;) {
        uint32_t *flags = p_state_ + state_ * 2;
        if (!decodeBit(flags[0])) {
            if (i == limit)
                throw (int)DECODE_ERROR;
            wnd_[wnd_curpos_++] = decodeLiteral();
            ++i;
        } else {
            uint32_t dist, len;
            if (decodeBit(flags[1])) {
                decodeMatch(dist, len);
                if (!len && dist == 64)
                    break;
                ++dist;
                len += 2;
                rep_dist_[3] = rep_dist_[2];
                rep_dist_[2] = rep_dist_[1];
                rep_dist_[1] = rep_dist_[0];
                rep_dist_[0] = dist;
            } else {
                uint32_t index;
                decodeRepeat(index, len);
                len += 2;
                dist = rep_dist_[index];
                for (uint32_t j = index; j > 0; --j)
                    rep_dist_[j] = rep_dist_[j - 1];
                rep_dist_[0] = dist;
            }

            uint32_t pos =
                wnd_curpos_ >= dist ? wnd_curpos_ - dist : wnd_curpos_ + wnd_size_ - dist;
            if (!dist || dist > (wrapped_ ? wnd_size_ : wnd_curpos_) || len > limit - i ||
                len > wnd_size_ - pos || len > wnd_size_ - wnd_curpos_)
                throw (int)DECODE_ERROR;

            uint8_t *to = wnd_ + wnd_curpos_;
            const uint8_t *from = wnd_ + pos;
            if (dist >= len) {
                memmove(to, from, len);
            } else {
                // Short distances repeat the bytes we just copied.
                for (uint32_t j = 0; j < len; ++j)
                    to[j] = from[j];
            }
            i += len;
            wnd_curpos_ += len;
            set_lit_ctx(to[len - 1]);
        }

        if (wnd_curpos_ == wnd_size_) {
            memcpy(dst + written, wnd_ + start, i - written);
            wrapped_ = true;
            start = wnd_curpos_ = 0;
            written = i;
        }
    }
    *size = i;
    memcpy(dst + written, wnd_ + start, i - written);
    return 0;
}

void CSCDecoder::lz_copy2dict(uint8_t *src, uint32_t size) {
    for (uint32_t i = 0; i < size;) {
        uint32_t cur_block;
        cur_block = MIN(wnd_size_ - wnd_curpos_, size - i);
        memcpy(wnd_ + wnd_curpos_, src + i, cur_block);
        wnd_curpos_ += cur_block;
        if (wnd_curpos_ == wnd_size_) {
            wrapped_ = true;
            wnd_curpos_ = 0;
        }
        i += cur_block;
    }
}

int CSCDecoder::Decompress(uint8_t *dst, uint32_t *size, uint32_t max_bsize) {
    int ret = 0;
    uint32_t type = decode_int();
    switch (type) {
    case DT_NORMAL:
        ret = lz_decode(dst, size, max_bsize);
        if (ret < 0)
            return ret;
        break;
    case DT_EXE:
        ret = lz_decode(dst, size, max_bsize);
        if (ret < 0)
            return ret;
        filters_.Inverse_E89(dst, *size);
        break;
    case DT_ENGTXT: {
        uint32_t raw = decode_int();
        if (!raw || raw > max_bsize || lz_decode(dst, size, raw) < 0 ||
            !filters_.Inverse_Dict(dst, *size, raw))
            return DECODE_ERROR;
        *size = raw;
        break;
    }
    case DT_BAD:
        ret = decode_bad(dst, size, max_bsize);
        if (ret < 0) {
            return ret;
        }
        lz_copy2dict(dst, *size);
        break;
    case DT_ENTROPY:
        ret = decodeLiterals(dst, size, max_bsize);
        if (ret < 0) {
            return ret;
        }
        lz_copy2dict(dst, *size);
        break;
    case SIG_EOF:
        *size = 0;
        return 0;
    default:
        if (type >= DT_DLT && type < DT_DLT + DLT_CHANNEL_MAX) {
            uint32_t chnNum = DltIndex[type - DT_DLT];
            ret = decode_rle(dst, size, max_bsize);
            if (ret < 0) {
                return ret;
            }
            filters_.Inverse_Delta(dst, *size, chnNum);
            lz_copy2dict(dst, *size);
        } else {
            throw (int)DECODE_ERROR;
        }
        break;
    }
    if (!*size)
        return DECODE_ERROR;
    if (decode_int() == 1) {
        // The encoder normalizes after the last bit, the decoder before the next one.
        if (rc_range_ < (1u << 24) && rc_size_ == rc_bufsize_) {
            if (io_->ReadRCData(rc_buf_, rc_bufsize_) != 1)
                return READ_ERROR;
        }
        outsize_ += bc_size_ + rc_size_;
        if (!startBlock())
            return READ_ERROR;
    }
    return ret;
}

struct CSCDecInstance {
    CSCDecoder decoder;
    MemIO io;
    ISzAlloc *alloc;
    uint32_t raw_blocksize;
};

CSCDecHandle CSCDec_Create(const CSCProps *props, ISeqInStream *instream, ISzAlloc *alloc) {
    if (!validBlockSizes(*props))
        return nullptr;
    if (!alloc)
        alloc = default_alloc;
    void *memory = alloc->Alloc(alloc, sizeof(CSCDecInstance));
    if (!memory)
        return nullptr;
    auto *csc = new (memory) CSCDecInstance{};
    csc->alloc = alloc;
    csc->raw_blocksize = props->raw_blocksize;
    csc->io.Init(instream, props->csc_blocksize, alloc);
    if (csc->decoder.Init(&csc->io, props->dict_size, props->csc_blocksize, alloc) < 0) {
        CSCDec_Destroy(csc);
        return nullptr;
    }
    return csc;
}

void CSCDec_Destroy(CSCDecHandle p) {
    auto *csc = static_cast<CSCDecInstance *>(p);
    ISzAlloc *alloc = csc->alloc;
    csc->decoder.Destroy();
    csc->io.Destroy();
    csc->~CSCDecInstance();
    alloc->Free(alloc, csc);
}

void CSCDec_ReadProperties(CSCProps *props, uint8_t *s) {
    props->dict_size = (uint32_t(s[0] & ~CSC_V2) << 24) | (s[1] << 16) | (s[2] << 8) | s[3];
    if (!(s[0] & CSC_V2))
        props->dict_size = 0;
    props->csc_blocksize = ((uint32_t)s[4] << 16) + (s[5] << 8) + s[6];
    props->raw_blocksize = ((uint32_t)s[7] << 16) + (s[8] << 8) + s[9];
}

int CSCDec_Decode(CSCDecHandle p, ISeqOutStream *os, ICompressProgress *progress) {
    int ret = 0;
    CSCDecInstance *csc = (CSCDecInstance *)p;
    uint8_t *buf = (uint8_t *)csc->alloc->Alloc(csc->alloc, csc->raw_blocksize);
    if (!buf)
        return MEMORY_ERROR;
    uint64_t outsize = 0;

    for (;;) {
        uint32_t size = 0;
        try {
            ret = csc->decoder.Decompress(buf, &size, csc->raw_blocksize);
        } catch (int errcode) {
            ret = errcode;
        }
        if (ret == 0)
            outsize += size;

        if (progress)
            progress->Progress(progress, csc->decoder.GetCompressedSize(), outsize);

        if (size == 0 || ret < 0)
            break;

        size_t wrote = os->Write(os, buf, size);
        if (wrote == CSC_WRITE_ABORT)
            break;
        else if (wrote < size) {
            ret = WRITE_ERROR;
            break;
        }
    }
    csc->alloc->Free(csc->alloc, buf);
    return ret;
}
