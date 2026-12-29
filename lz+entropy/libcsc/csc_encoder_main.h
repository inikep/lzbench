#ifndef _CCSC_H
#define _CCSC_H

#include <csc_model.h>
#include <csc_filters.h>
#include <csc_analyzer.h>
#include <csc_lz.h>
#include <csc_coder.h>

class MemIO;

class CSCEncoder {
  public:
    int Init(const CSCProps *p, MemIO *io, ISzAlloc *alloc);
    void WriteEOF();
    void Flush();
    void Destroy();
    void Compress(uint8_t *src, uint32_t size);
    int64_t GetCompressedSize();

  private:
    ISzAlloc *alloc_;
    CSCProps p_;
    Filters filters_;
    Coder coder_;
    Model model_;
    LZ lz_;
    Analyzer analyzer_;
    uint32_t rawblock_limit_;
    bool use_filters_;
    void compress_block(uint8_t *src, uint32_t size, uint32_t type);
};

#endif
