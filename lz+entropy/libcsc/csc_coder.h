#pragma once

#include <csc_memio.h>
#include <csc_typedef.h>

class Coder {
  public:
    int Init(MemIO *io, ISzAlloc *alloc);
    void Destroy();
    void Flush();
    int64_t GetCodedLength() const { return outsize_ + rc_size_ + bc_size_; }

    template <class T> void encodeBit(bool bit, T &prob, unsigned shift = 5) {
        uint32_t bound = (rc_range_ >> 12) * prob;
        rc_range_ = bit ? bound : rc_range_ - bound;
        rc_low_ += bit ? 0 : bound;
        prob = prob - (prob >> shift) + (bit ? (4095u >> shift) : 0);
        if (rc_range_ < (1u << 24)) {
            rc_range_ <<= 8;
            RC_ShiftLow();
        }
    }

    void writeBytes(const uint8_t *src, uint32_t size);
    void encodeDirect(uint32_t value, uint32_t bits) {
        if (bits > 16) {
            EncDirect16(value >> 16, bits - 16);
            value &= 0xffff;
            bits = 16;
        }
        EncDirect16(value, bits);
    }

  private:
    void flushDirect();
    void EncDirect16(uint32_t val, uint32_t len);
    void RC_ShiftLow();

    MemIO *io_;
    ISzAlloc *alloc_;
    uint8_t *rc_buf_, *bc_buf_;
    uint32_t rc_bufsize_, bc_bufsize_;
    uint64_t rc_low_, rc_cachesize_;
    uint32_t rc_range_;
    uint8_t rc_cache_;
    uint32_t bc_curbits_, bc_curval_;
    uint8_t *prc_, *pbc_;
    uint32_t bc_size_, rc_size_;
    int64_t outsize_;
};
