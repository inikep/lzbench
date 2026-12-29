#include <stdlib.h>
#include <string.h>
#include <csc_filters.h>
#include <stdio.h>

constexpr uint8_t firstToken = 0x82;
constexpr uint8_t escape = 254;

static const uint8_t wordList[][5] = {
    "",     "ac",   "ad",   "ai",  "al",  "am",  "an",  "ar",   "as",   "at",   "ea",   "ec",
    "ed",   "ee",   "el",   "en",  "er",  "es",  "et",  "id",   "ie",   "ig",   "il",   "in",
    "io",   "is",   "it",   "of",  "ol",  "on",  "oo",  "or",   "os",   "ou",   "ow",   "ul",
    "un",   "ur",   "us",   "ba",  "be",  "ca",  "ce",  "co",   "ch",   "de",   "di",   "ge",
    "gh",   "ha",   "he",   "hi",  "ho",  "ra",  "re",  "ri",   "ro",   "rs",   "la",   "le",
    "li",   "lo",   "ld",   "ll",  "ly",  "se",  "si",  "so",   "sh",   "ss",   "st",   "ma",
    "me",   "mi",   "ne",   "nc",  "nd",  "ng",  "nt",  "pa",   "pe",   "ta",   "te",   "ti",
    "to",   "th",   "tr",   "wa",  "ve",  "all", "and", "but",  "dow",  "for",  "had",  "hav",
    "her",  "him",  "his",  "man", "mor", "not", "now", "one",  "out",  "she",  "the",  "was",
    "wer",  "whi",  "whe",  "wit", "you", "any", "are", "that", "said", "with", "have", "this",
    "from", "were", "tion",
};

void Filters::MakeWordTree() {
    memset(wordTree, 0, sizeof(wordTree));
    memset(expansion, 0, sizeof(expansion));
    for (unsigned c = 0; c < 256; ++c) {
        expansion[c][0] = c;
        length[c] = 1;
    }

    uint32_t nodes = 1;
    uint8_t symbol = firstToken;
    for (const auto &word : wordList) {
        if (!word[0])
            continue;
        unsigned pos = 0;
        unsigned n = 0;
        while (word[n]) {
            auto &next = wordTree[pos].next[word[n++] - 'a'];
            if (!next)
                next = nodes++;
            pos = next;
        }
        length[symbol] = n;
        memcpy(expansion[symbol], word, 4);
        wordTree[pos].symbol = symbol++;
    }
}

void Filters::Init(ISzAlloc *alloc) {
    alloc_ = alloc;
    m_fltSwapBuf = nullptr;
    m_fltSwapSize = 0;
    MakeWordTree();
}

void Filters::Destroy() {
    alloc_->Free(alloc_, m_fltSwapBuf);
    m_fltSwapBuf = nullptr;
    m_fltSwapSize = 0;
}

uint8_t *Filters::scratch(uint32_t size) {
    if (size > m_fltSwapSize) {
        Destroy();
        m_fltSwapBuf = (uint8_t *)alloc_->Alloc(alloc_, size);
        if (!m_fltSwapBuf)
            throw MEMORY_ERROR;
        m_fltSwapSize = size;
    }
    return m_fltSwapBuf;
}

void Filters::Forward_Delta(uint8_t *src, uint32_t size, uint32_t channels) {
    if (size < 512)
        return;
    auto *buf = scratch(size);
    memcpy(buf, src, size);
    uint8_t prev = 0;
    uint32_t pos = 0;
    for (uint32_t ch = 0; ch < channels; ++ch) {
        for (uint32_t j = ch; j < size; j += channels) {
            src[pos++] = buf[j] - prev;
            prev = buf[j];
        }
    }
}

void Filters::Inverse_Delta(uint8_t *src, uint32_t size, uint32_t channels) {
    if (size < 512)
        return;
    auto *buf = scratch(size);
    memcpy(buf, src, size);
    uint8_t prev = 0;
    uint32_t pos = 0;
    for (uint32_t ch = 0; ch < channels; ++ch) {
        for (uint32_t j = ch; j < size; j += channels) {
            src[j] = buf[pos++] + prev;
            prev = src[j];
        }
    }
}

uint32_t Filters::Forward_Dict(uint8_t *src, uint32_t size) {
    if (size < 16384)
        return 0;

    auto *dst = scratch(size);
    uint32_t out = 0;
    for (uint32_t pos = 0; pos < size;) {
        if (out + 2 > size)
            return 0;
        uint8_t symbol = 0;
        uint32_t node = 0;
        for (uint32_t j = pos; j < size; ++j) {
            unsigned index = src[j] - 'a';
            if (index >= 26)
                break;
            node = wordTree[node].next[index];
            if (!node)
                break;
            if (wordTree[node].symbol)
                symbol = wordTree[node].symbol;
        }
        if (symbol) {
            dst[out++] = symbol;
            pos += length[symbol];
        } else {
            if (src[pos] >= firstToken)
                dst[out++] = escape;
            dst[out++] = src[pos++];
        }
    }
    if (out > size * 0.82)
        return 0;
    memcpy(src, dst, out);
    return out;
}

bool Filters::Inverse_Dict(uint8_t *src, uint32_t packed, uint32_t size) {
    auto *dst = scratch(size + 4);
    uint32_t out = 0;
    for (uint32_t i = 0; i < packed; ++i) {
        if (out >= size)
            return false;
        uint8_t c = src[i];
        if (c == escape) {
            if (++i == packed)
                return false;
            dst[out++] = src[i];
        } else {
            // Write the longest possible token and advance by its actual length.
            memcpy(dst + out, expansion[c], 4);
            out += length[c];
        }
    }
    if (out != size)
        return false;
    memcpy(src, dst, size);
    return true;
}

void Filters::E89init(void) {
    cs = 0xFF;
    x0 = x1 = 0;
    i = 0;
    k = 5;
}

int32_t Filters::E89cache_byte(int32_t c) {
    int32_t d = cs & 0x80 ? -1 : (uint8_t)(x1);
    x1 >>= 8;
    x1 |= (x0 << 24);
    x0 >>= 8;
    x0 |= (uint32_t(c) << 24);
    cs <<= 1;
    i++;
    return d;
}

uint32_t Filters::E89xswap(uint32_t x) {
    x <<= 7;
    return (x >> 24) | ((uint8_t)(x >> 16) << 8) | ((uint8_t)(x >> 8) << 16) |
           ((uint8_t)(x) << (24 - 7));
}

uint32_t Filters::E89yswap(uint32_t x) {
    x = ((uint8_t)(x >> 24) << 7) | ((uint8_t)(x >> 16) << 8) | ((uint8_t)(x >> 8) << 16) |
        (x << 24);
    return x >> 7;
}

int32_t Filters::E89forward(int32_t c) {
    uint32_t x;
    if (i >= k) {
        if ((x1 & 0xFE000000) == 0xE8000000) {
            k = i + 4;
            x = x0 - 0xFF000000;
            if (x < 0x02000000) {
                x = (x + i) & 0x01FFFFFF;
                x = E89xswap(x);
                x0 = x + 0xFF000000;
            }
        }
    }
    return E89cache_byte(c);
}

int32_t Filters::E89inverse(int32_t c) {
    uint32_t x;
    if (i >= k) {
        if ((x1 & 0xFE000000) == 0xE8000000) {
            k = i + 4;
            x = x0 - 0xFF000000;
            if (x < 0x02000000) {
                x = E89yswap(x);
                x = (x - i) & 0x01FFFFFF;
                x0 = x + 0xFF000000;
            }
        }
    }
    return E89cache_byte(c);
}

int32_t Filters::E89flush() {
    int32_t d;
    if (cs != 0xFF) {
        while (cs & 0x80)
            E89cache_byte(0), ++cs;
        d = E89cache_byte(0);
        ++cs;
        return d;
    } else {
        E89init();
        return -1;
    }
}

void Filters::Forward_E89(uint8_t *src, uint32_t size) {
    uint32_t i, j;
    int32_t c;
    E89init();
    for (i = 0, j = 0; i < size; i++) {
        c = E89forward(src[i]);
        if (c >= 0)
            src[j++] = c;
    }
    while ((c = E89flush()) >= 0)
        src[j++] = c;
}

void Filters::Inverse_E89(uint8_t *src, uint32_t size) {
    uint32_t i, j;
    int32_t c;
    E89init();
    for (i = 0, j = 0; i < size; i++) {
        c = E89inverse(src[i]);
        if (c >= 0)
            src[j++] = c;
    }
    while ((c = E89flush()) >= 0)
        src[j++] = c;
}
