#include <iterator>
#include <algorithm>
#include <csc_model.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <csc_profiler.h>

// Slot s >= 3 starts at 2^(s-2) + 1.
static inline uint32_t distanceSlot(uint32_t dist) {
    if (dist <= 2)
        return dist;
#ifdef __GNUC__
    return 33 - __builtin_clz(dist - 1);
#else
    uint32_t slot = 2;
    for (--dist; dist >>= 1;)
        ++slot;
    return slot;
#endif
}

int Model::Init(Coder *coder, uint32_t dictSize, ISzAlloc *alloc) {
    coder_ = coder;
    alloc_ = alloc;
    for (int i = 0; i < (4096 >> 3); i++)
        p_2_bits_[i] = (uint32_t)(128 * log((float)(i * 8 + 4) / 4096) / log(0.5));

    p_delta_ = NULL;
    mode_ = codingMode(dictSize);
    p_lit_ = (uint16_t *)alloc_->Alloc(alloc_, mode_.contexts * 256 * sizeof(uint16_t));
    if (!p_lit_)
        return -1;

    return 0;
}

void Model::Destroy() {
    alloc_->Free(alloc_, p_lit_);
    alloc_->Free(alloc_, p_delta_);
    PWriteLog();
}

void Model::Reset(void) {
    alloc_->Free(alloc_, p_delta_);
    p_delta_ = NULL;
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
    lp_rebuild_int_ = 0;
}

void Model::encode_matchlen_1(uint32_t len) {
    /* 0 - 7, 8 - 15, 16 - 143,  if 143 denoting more than 143 */
    uint32_t *p;
    if (len < 16) {
        if (len < 8) {
            coder_->encodeBit(0, p_matchlen_slot_[0]);
            p = p_matchlen_extra1_;
        } else {
            coder_->encodeBit(1, p_matchlen_slot_[0]);
            coder_->encodeBit(0, p_matchlen_slot_[1]);
            len -= 8;
            p = p_matchlen_extra2_;
        }

        uint32_t c = len | 0x08;
        do {
            coder_->encodeBit((c >> 2) & 1, p[c >> 3]);
            c <<= 1;
        } while (c < 0x40);
    } else {
        coder_->encodeBit(1, p_matchlen_slot_[0]);
        coder_->encodeBit(1, p_matchlen_slot_[1]);
        len -= 16;

        p = p_matchlen_extra3_;
        uint32_t c = len | 0x80;
        do {
            coder_->encodeBit((c >> 6) & 1, p[c >> 7]);
            c <<= 1;
        } while (c < 0x4000);
    }
}

void Model::encode_matchlen_2(uint32_t len) {
    if (len >= 143) {
        encode_matchlen_1(143);
        len -= 143;
        while (len >= 143) {
            len -= 143;
            coder_->encodeBit(0, p_longlen_);
        }
        coder_->encodeBit(1, p_longlen_);
    }
    encode_matchlen_1(len);
}

void Model::EncodeLiteral(uint32_t ctx, uint32_t c) {
    PEncodeLiteral(c);

    coder_->encodeBit(0, p_state_[state_ * 2 + 0]);

    state_ = (state_ * 4) & 0x3F;
    auto *p = &p_lit_[(ctx & (mode_.contexts - 1)) * 256];
    ctx_ = c;
    c = c | 0x100;
    do {
        coder_->encodeBit((c >> 7) & 1, p[c >> 8], mode_.literalShift);
        c <<= 1;
    } while (c < 0x10000);
}

uint32_t Model::GetLiteralPrice(uint32_t fstate, uint32_t fctx, uint32_t c) {
    uint32_t ret = 0;
    ret += bitPrice(0, p_state_[fstate * 2 + 0]);
    auto *p = &p_lit_[(fctx & (mode_.contexts - 1)) * 256];
    c = c | 0x100;
    do {
        ret += bitPrice((c >> 7) & 1, p[c >> 8]);
        c <<= 1;
    } while (c < 0x10000);
    return ret;
}

void Model::EncodeRepDistMatch(uint32_t rep_idx, uint32_t match_len) {
    PEncodeRepMatch(match_len, rep_idx);

    coder_->encodeBit(1, p_state_[state_ * 2 + 0]);
    coder_->encodeBit(0, p_state_[state_ * 2 + 1]);

    uint32_t i = 1, j;
    j = (rep_idx >> 1) & 1;
    coder_->encodeBit(j, p_repdist_[state_ * 3 + i - 1]);
    i += i + j;
    j = rep_idx & 1;
    coder_->encodeBit(j, p_repdist_[state_ * 3 + i - 1]);

    encode_matchlen_2(match_len);
    state_ = (state_ * 4 + 3) & 0x3F;
}

void Model::len_price_rebuild() {
    for (int i = 0; i < 64; ++i) {
        uint32_t ret = 0, len = i;
        uint32_t *p;
        if (len < 16) {
            if (len < 8) {
                ret += bitPrice(0, p_matchlen_slot_[0]);
                p = p_matchlen_extra1_;
            } else {
                ret += bitPrice(1, p_matchlen_slot_[0]);
                ret += bitPrice(0, p_matchlen_slot_[1]);
                len -= 8;
                p = p_matchlen_extra2_;
            }

            uint32_t c = len | 0x08;
            do {
                ret += bitPrice((c >> 2) & 1, p[c >> 3]);
                c <<= 1;
            } while (c < 0x40);
        } else {
            ret += bitPrice(1, p_matchlen_slot_[0]);
            ret += bitPrice(1, p_matchlen_slot_[1]);
            len -= 16;

            p = p_matchlen_extra3_;
            uint32_t c = len | 0x80;
            do {
                ret += bitPrice((c >> 6) & 1, p[c >> 7]);
                c <<= 1;
            } while (c < 0x4000);
        }
        len_price_[i] = ret;
    }
    for (unsigned len = 0; len < 7; ++len) {
        auto [offset, bits] = distanceTrees[len];
        const auto *p = p_dist_ + offset;
        for (unsigned slot = 0; slot < (1u << bits); ++slot) {
            uint32_t price = slot > 2 ? (slot - 2) * 128 : 0;
            uint32_t c = slot | (1u << bits);
            while (c > 1) {
                price += bitPrice(c & 1, p[c >> 1]);
                c >>= 1;
            }
            slot_price_[len][slot] = price;
        }
    }
    lp_rebuild_int_ = 4096;
}

uint32_t Model::GetRepDistPrice(uint32_t fstate, uint32_t rep_idx) {
    uint32_t ret = 0;
    ret += bitPrice(1, p_state_[fstate * 2 + 0]);
    ret += bitPrice(0, p_state_[fstate * 2 + 1]);

    uint32_t i = 1, j;
    j = (rep_idx >> 1) & 1;
    ret += bitPrice(j, p_repdist_[fstate * 3 + i - 1]);
    i += i + j;
    j = rep_idx & 1;
    ret += bitPrice(j, p_repdist_[fstate * 3 + i - 1]);
    return ret;
}

void Model::EncodeMatch(uint32_t dist, uint32_t len) {

    PEncodeMatch(len, dist);
    coder_->encodeBit(1, p_state_[state_ * 2 + 0]);
    coder_->encodeBit(1, p_state_[state_ * 2 + 1]);
    encode_matchlen_2(len);
    auto [pdist_pos, sbits] = distanceTree(len);

    uint32_t slot = distanceSlot(dist);

    uint32_t c = slot | (1 << sbits);
    uint32_t extra_len = 0, extra_bits = slot > 2 ? slot - 2 : 0;
    uint32_t *p = p_dist_ + pdist_pos;
    do {
        coder_->encodeBit((c >> (sbits - 1)) & 1, p[c >> sbits]);
        c <<= 1;
    } while (c < (1u << (sbits * 2)));

    if (extra_bits) {
        extra_len = dist - (1 << extra_bits) - 1;
        // In the compact model, learn whether matches tend to be word-aligned.
        if (mode_.modelAlignment) {
            unsigned low = extra_len & 1;
            coder_->encodeBit(low, p_align_[1]);
            if (extra_bits > 1)
                coder_->encodeBit((extra_len >> 1) & 1, p_align_[2 + low]);
            if (extra_bits > 2)
                coder_->encodeDirect(extra_len >> 2, extra_bits - 2);
        } else {
            coder_->encodeDirect(extra_len, extra_bits);
        }
    }

    state_ = (state_ * 4 + 1) & 0x3F;
}

uint32_t Model::GetMatchDistPrice(uint32_t fstate, uint32_t dist, uint32_t &slot) {
    uint32_t ret = 0;
    ret += bitPrice(1, p_state_[fstate * 2 + 0]);
    ret += bitPrice(1, p_state_[fstate * 2 + 1]);

    slot = distanceSlot(dist);
    return ret;
}

void Model::EncodeInt(uint32_t num) {
    /* slot, extra_bits, range_end_close
       0 - 1  1
       1 - 1  3
       2 - 2  7
       3 - 3  15
       ...
       31 - 31 2^32 - 1
    */

    uint32_t tmp = num;
    uint32_t slot = 0;
    while (tmp) {
        tmp >>= 1;
        slot++;
    }
    if (slot)
        slot--;

    coder_->encodeDirect(slot, 5);
    if (slot == 0)
        coder_->encodeDirect(num, 1);
    else
        coder_->encodeDirect(num - (1 << slot), slot);
}

void Model::CompressLiterals(uint8_t *src, uint32_t size) {
    EncodeInt(size);
    for (uint32_t i = 0; i < size; i++) {
        uint32_t c = src[i];
        auto *p = &p_lit_[ctx_ * 256];
        ctx_ = c;
        c = c | 0x100;
        do {
            coder_->encodeBit((c >> 7) & 1, p[c >> 8], mode_.literalShift);
            c <<= 1;
        } while (c < 0x10000);
    }
}

void Model::CompressBad(uint8_t *src, uint32_t size) {
    EncodeInt(size);
    coder_->writeBytes(src, size);
}

void Model::CompressRLE(uint8_t *src, uint32_t size) {
    uint32_t i, j, c, len;
    uint32_t sCtx = 0;
    uint32_t *p = NULL;

    EncodeInt(size);
    if (p_delta_ == NULL) {
        p_delta_ = (uint32_t *)alloc_->Alloc(alloc_, 256 * 256 * sizeof(uint32_t));
        if (!p_delta_)
            throw MEMORY_ERROR;
        for (i = 0; i < 256 * 256; i++)
            p_delta_[i] = 2048;
    }

    for (i = 0; i < size;) {
        if (i > 0 && size - i > 3 && src[i - 1] == src[i] && src[i] == src[i + 1] &&
            src[i] == src[i + 2]) {
            j = i + 3;
            len = 3;
            while (j < size && src[j] == src[j - 1]) {
                len++;
                j++;
            }

            if (len > 10) {
                sCtx = src[j - 1];
                len -= 11;
                coder_->encodeBit(1, p_rle_flag_);
                encode_matchlen_2(len);
                i = j;
                continue;
            }
        }
        coder_->encodeBit(0, p_rle_flag_);
        p = &p_delta_[sCtx * 256];
        c = src[i] | 0x100;
        do {
            coder_->encodeBit((c >> 7) & 1, p[c >> 8]);
            c <<= 1;
        } while (c < 0x10000);
        sCtx = src[i];
        i++;
    }
    return;
}
