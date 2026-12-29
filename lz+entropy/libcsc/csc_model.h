#ifndef _CSC_MODEL_H_
#define _CSC_MODEL_H_
#include <csc_typedef.h>
#include <csc_coder.h>

// The last three token types form the six-bit state used for token flags.
// Each token takes two bits: literal, new distance or repeated distance.
class Model {
    void encode_matchlen_1(uint32_t len);
    void encode_matchlen_2(uint32_t len);

    uint32_t len_price_[64];
    uint32_t slot_price_[7][32];
    void len_price_rebuild();
    uint32_t lp_rebuild_int_;

  public:
    Coder *coder_;

    void Reset(void);
    int Init(Coder *coder, uint32_t dictSize, ISzAlloc *alloc);
    void Destroy();

    void EncodeLiteral(uint32_t ctx, uint32_t c);
    void SetLiteralCtx(uint32_t c) { ctx_ = c; }

    void EncodeMatch(uint32_t matchDist, uint32_t matchLen);

    void EncodeRepDistMatch(uint32_t repIndex, uint32_t matchLen);

    void CompressLiterals(uint8_t *src, uint32_t size);
    void CompressBad(uint8_t *src, uint32_t size);

    void CompressRLE(uint8_t *src, uint32_t size);

    void EncodeInt(uint32_t num);

    uint32_t p_state_[64 * 2];
    // public for advanced parser
    uint32_t state_;

    // Prices are measured in 1/128 bits.
    uint32_t GetLiteralPrice(uint32_t fstate, uint32_t fctx, uint32_t c);
    uint32_t GetRepDistPrice(uint32_t fstate, uint32_t repIndex);
    uint32_t GetMatchDistPrice(uint32_t fstate, uint32_t matchDist, uint32_t &slot);
    uint32_t GetMatchLenPrice(uint32_t len, bool normal, uint32_t slot) {
        if (!lp_rebuild_int_--)
            len_price_rebuild();
        uint32_t price = len_price_[len < 64 ? len : 63];
        return normal ? price + slot_price_[len < 6 ? len : 6][slot] : price;
    }

  private:
    ISzAlloc *alloc_;

    uint32_t p_rle_flag_;
    uint32_t p_rle_len_[16];

    CodingMode mode_;
    uint32_t p_align_[4];
    uint16_t *p_lit_;
    uint32_t ctx_;
    uint32_t *p_delta_;

    uint32_t p_repdist_[64 * 3];
    // len 0 use 8 slots
    // len 1 - 2 use 16 slots
    // len 3, 4, 5, >= 6  use 32 slots
    uint32_t p_dist_[8 + 16 * 2 + 32 * 4]; // len 0 , < 64

    uint32_t p_longlen_;

    uint32_t bitPrice(bool bit, uint32_t prob) const {
        return p_2_bits_[(bit ? prob : 4096 - prob) >> 3];
    }
    uint32_t p_2_bits_[4096 >> 3];

    uint32_t p_matchlen_slot_[2];
    uint32_t p_matchlen_extra1_[8];
    uint32_t p_matchlen_extra2_[8];
    uint32_t p_matchlen_extra3_[128];
};

#endif
