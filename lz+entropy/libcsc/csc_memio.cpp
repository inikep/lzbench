#include <csc_memio.h>
#include <cstring>
#include <new>

int MemIO::ReadBlock(uint8_t *buffer, uint32_t &size, int stream) {
    auto &queue = pending_[stream];
    if (auto *block = queue.head) {
        size = block->size;
        memcpy(buffer, block + 1, size);
        queue.head = block->next;
        if (!queue.head)
            queue.tail = nullptr;
        alloc_->Free(alloc_, block);
        return size;
    }

    auto read = [&](void *dst, size_t bytes) {
        size_t n = bytes;
        auto *in = static_cast<ISeqInStream *>(io_);
        return in->Read(in, dst, &n) == 0 && n == bytes;
    };
    for (;;) {
        uint8_t header;
        if (!read(&header, 1))
            return -1;
        size = bsize_;
        if (!(header & 0x40)) {
            uint8_t bytes[3];
            if (!read(bytes, sizeof(bytes)))
                return -1;
            size = (bytes[0] << 16) | (bytes[1] << 8) | bytes[2];
            if (!size || size > bsize_)
                return -1;
        }
        int type = header >> 7;
        if (type == stream)
            return read(buffer, size) ? int(size) : -1;

        // The two streams are interleaved. Save blocks until their decoder needs them.
        void *memory = alloc_->Alloc(alloc_, sizeof(DataBlock) + size);
        if (!memory)
            return -1;
        auto *block = new (memory) DataBlock{nullptr, size};
        if (!read(block + 1, size)) {
            alloc_->Free(alloc_, block);
            return -1;
        }
        auto &other = pending_[type];
        if (other.tail)
            other.tail->next = block;
        else
            other.head = block;
        other.tail = block;
    }
}

int MemIO::WriteBlock(uint8_t *buffer, uint32_t size, int stream) {
    auto *out = static_cast<ISeqOutStream *>(io_);
    uint8_t header[] = {uint8_t((stream << 7) | (size == bsize_ ? 0x40 : 0)), uint8_t(size >> 16),
                        uint8_t(size >> 8), uint8_t(size)};
    size_t n = size == bsize_ ? 1 : sizeof(header);
    if (out->Write(out, header, n) != n || out->Write(out, buffer, size) != size)
        return -1;
    return size;
}

void MemIO::Init(void *io, uint32_t bsize, ISzAlloc *alloc) {
    io_ = io;
    bsize_ = bsize;
    alloc_ = alloc;
}

void MemIO::Destroy() {
    for (auto &queue : pending_) {
        while (auto *block = queue.head) {
            queue.head = block->next;
            alloc_->Free(alloc_, block);
        }
        queue.tail = nullptr;
    }
}
