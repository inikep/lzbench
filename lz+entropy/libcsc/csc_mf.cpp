#include <csc_mf.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <csc_model.h>

#if defined(__amd64__) || defined(_M_AMD64) || defined(__i386__) || defined(_M_IX86)
#include <emmintrin.h>
#define PREFETCH_T0(addr) _mm_prefetch(((char *)(addr)), _MM_HINT_T0)
#elif defined(__GNUC__) && ((__GNUC__ > 3) || ((__GNUC__ == 3) && (__GNUC_MINOR__ >= 2)))
#define PREFETCH_T0(addr) __builtin_prefetch(addr)
#else
#define PREFETCH_T0(addr)
#endif

static inline uint32_t matchLength(const uint8_t *a, const uint8_t *b, uint32_t limit) {
    uint32_t n = 0;
#if defined(__GNUC__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    while (limit - n >= 8) {
        uint64_t x, y;
        memcpy(&x, a + n, 8);
        memcpy(&y, b + n, 8);
        if (x != y)
            return n + __builtin_ctzll(x ^ y) / 8;
        n += 8;
    }
#endif
    while (n < limit && a[n] == b[n])
        ++n;
    return n;
}

inline uint32_t hash3(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return ((v & 0xffffff) * 2654435761u) >> 18;
}

inline uint32_t hash4(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return (v * 2654435761u) >> 16;
}

static inline uint32_t hash7(const uint8_t *p, uint32_t bits) {
    uint64_t v;
    memcpy(&v, p, 8);
    return ((v << 8) * 0x9e3779b97f4a7c15ULL) >> (64 - bits);
}

int MatchFinder::Init(uint8_t *wnd, uint32_t wnd_size, uint32_t bt_size, uint32_t bt_bits,
                      uint32_t ht_width, uint32_t ht_bits, ISzAlloc *alloc) {
    wnd_ = wnd;
    wnd_size_ = wnd_size;
    vld_rge_ = wnd_size_ - MinBlockSize - 4;
    pos_ = vld_rge_;
    bt_pos_ = 0;

    ht_bits_ = ht_bits;
    ht_width_ = ht_width;
    bt_bits_ = bt_bits;
    bt_size_ = bt_size;
    alloc_ = alloc;

    if (!bt_bits_ || !bt_size_)
        bt_bits_ = bt_size_ = 0;
    if (!ht_bits_ || !ht_width_)
        ht_bits_ = ht_width_ = 0;

    size_ = HT3_SIZE_ + HT4_SIZE_ + (1 << ht_bits_) * ht_width_;
    if (bt_bits_) {
        size_ += (1 << (uint64_t)bt_bits_);
        size_ += (uint64_t)bt_size_ * 2;
    }

    mfbuf_raw_ = (uint32_t *)alloc_->Alloc(alloc_, sizeof(uint32_t) * size_ + 128);
    if (!mfbuf_raw_)
        return -1;
    mfbuf_ = (uint32_t *)((uint8_t *)mfbuf_raw_ + (64 - ((uint64_t)(mfbuf_raw_) & 0x3F)));
    memset(mfbuf_, 0, size_ * sizeof(uint32_t));

    uint64_t cpos = 0;
    ht3_ = mfbuf_ + cpos;
    cpos += HT3_SIZE_;
    ht4_ = mfbuf_ + cpos;
    cpos += HT4_SIZE_;

    if (ht_bits_ && ht_width_) {
        ht7_ = mfbuf_ + cpos;
        cpos += ht_width_ * (1 << ht_bits_);
    } else {
        ht7_ = NULL;
    }

    if (bt_bits_) {
        bt_head_ = mfbuf_ + cpos;
        cpos += (1 << (uint64_t)bt_bits_);
        bt_nodes_ = mfbuf_ + cpos;
    } else {
        bt_head_ = NULL;
    }

    return 0;
}

void MatchFinder::normalize() {
    uint32_t diff = pos_ - vld_rge_;
    for (uint32_t i = 0; i < size_; i++)
        mfbuf_[i] = mfbuf_[i] > diff ? mfbuf_[i] - diff : 0;
    pos_ -= diff;
}

void MatchFinder::Destroy() {
    alloc_->Free(alloc_, mfbuf_raw_);
}

void MatchFinder::SetArg(int bt_cyc, int good_len) {
    bt_cyc_ = bt_cyc;
    good_len_ = good_len;
}

void MatchFinder::SlidePos(uint32_t wnd_pos, uint32_t len, uint32_t limit) {
    uint32_t h3, h4, hbt, h7, lasth7 = 0;
    for (uint32_t i = 1; i < len;) {
        uint32_t wpos = wnd_pos + i;
        if (pos_ >= 0xFFFFFFF0)
            normalize();
        h3 = hash3(wnd_ + wpos);
        h4 = hash4(wnd_ + wpos);
        ht3_[h3] = pos_;
        ht4_[h4] = pos_;

        if (i + 128 < len) {
            i += 4;
            pos_ += 4;
            bt_pos_ += 4;
            if (bt_pos_ >= bt_size_)
                bt_pos_ -= bt_size_;
            continue;
        }

        if (ht_width_) {
            h7 = hash7(wnd_ + wpos, ht_bits_);
            uint32_t *ht7 = ht7_ + h7 * ht_width_;
            if (h7 != lasth7) {
                uint32_t cands = ht_width_;
                for (uint32_t j = cands - 1; j > 0; j--)
                    ht7[j] = ht7[j - 1];
            }
            ht7[0] = pos_;
            lasth7 = h7;
        }

        if (!bt_head_) {
            pos_++;
            i++;
            continue;
        }
        hbt = hash7(wnd_ + wpos, bt_bits_);
        if (bt_pos_ >= bt_size_)
            bt_pos_ -= bt_size_;
        uint32_t dist = pos_ - bt_head_[hbt];
        uint32_t *l = &bt_nodes_[bt_pos_ * 2], *r = &bt_nodes_[bt_pos_ * 2 + 1];
        uint32_t lenl = 0, lenr = 0;

        for (uint32_t cyc = 0;; cyc++) {
            if (cyc >= bt_cyc_ || dist >= bt_size_ || dist >= vld_rge_) {
                *l = *r = 0;
                break;
            }
            uint32_t cmp_pos = wpos >= dist ? wpos - dist : wpos + wnd_size_ - dist;
            uint32_t clen = MIN(lenl, lenr);
            uint32_t climit = MIN(limit - i, wnd_size_ - cmp_pos);
            if (clen >= climit) {
                *l = *r = 0;
                break;
            }

            uint32_t bt_npos = bt_pos_ >= dist ? bt_pos_ - dist : bt_pos_ + bt_size_ - dist;
            uint32_t *tlast = &bt_nodes_[bt_npos * 2];
            PREFETCH_T0(tlast);
            uint8_t *pcur = wnd_ + wpos, *pmatch = wnd_ + cmp_pos;
            if (pcur[clen] == pmatch[clen]) {
                uint32_t climit2 = MIN(good_len_, climit);
                clen += matchLength(pcur + clen, pmatch + clen, climit2 - clen);

                if (clen >= good_len_) {
                    *l = tlast[0];
                    *r = tlast[1];
                    break;
                } else if (clen >= climit) {
                    *l = *r = 0;
                    break;
                }
            }

            if (pmatch[clen] < pcur[clen]) {
                *l = pos_ - dist;
                dist = pos_ - *(l = &tlast[1]);
                lenl = clen;
            } else {
                *r = pos_ - dist;
                dist = pos_ - *(r = &tlast[0]);
                lenr = clen;
            }
        }
        bt_head_[hbt] = pos_;

        if (++bt_pos_ >= bt_size_)
            bt_pos_ -= bt_size_;
        pos_++;
        i++;
    }
}

void MatchFinder::SlidePosFast(uint32_t wnd_pos, uint32_t len) {
    uint32_t h;
    for (uint32_t i = 0; i < len;) {
        uint32_t wpos = wnd_pos + i;
        if (pos_ >= 0xFFFFFFF0)
            normalize();
        h = hash3(wnd_ + wpos);
        if (h % 16) {
            // Sample high-entropy blocks at the same positions as TestFind.
            i++;
            pos_++;
            if (++bt_pos_ >= bt_size_)
                bt_pos_ -= bt_size_;
            continue;
        }

        if (ht_width_) {
            h = hash7(wnd_ + wpos, ht_bits_);
            uint32_t *ht7 = ht7_ + h * ht_width_;
            for (uint32_t i = ht_width_ - 1; i > 0; i--)
                ht7[i] = ht7[i - 1];
            ht7[0] = pos_;
        }

        if (bt_head_) {
            h = hash7(wnd_ + wpos, bt_bits_);
            bt_nodes_[bt_pos_ * 2] = bt_nodes_[bt_pos_ * 2 + 1] = 0;
            bt_head_[h] = pos_;
            if (++bt_pos_ >= bt_size_)
                bt_pos_ -= bt_size_;
        }

        i++;
        pos_++;
    }
}

// Each additional matched byte can pay for four more distance bits.
static constexpr uint32_t distanceLimit[] = {0, 0, 64, 1024, 16 * KB, 256 * KB, 4 * MB};

uint32_t MatchFinder::find_match(MFUnit *ret, uint32_t *rep_dist, uint32_t wpos, uint32_t limit) {
    uint32_t h3 = hash3(wnd_ + wpos);
    uint32_t h4 = hash4(wnd_ + wpos);
    uint32_t h7 = 0;
    uint32_t hbt = 0;
    uint32_t minlen = 1, cnt = 0, dist = 0;
    if (ht_width_) {
        h7 = hash7(wnd_ + wpos, ht_bits_);
        PREFETCH_T0(ht7_ + h7 * ht_width_);
        if (limit > 1)
            PREFETCH_T0(ht7_ + hash7(wnd_ + wpos + 1, ht_bits_) * ht_width_);
    }

    if (bt_head_) {
        hbt = hash7(wnd_ + wpos, bt_bits_);
        PREFETCH_T0(bt_head_ + hbt);
        // Hide the next tree lookup behind the current match search.
        if (limit > 1) {
            uint32_t next = bt_head_[hash7(wnd_ + wpos + 1, bt_bits_)];
            uint32_t d = pos_ + 1 - next;
            if (d < bt_size_) {
                uint32_t pos = bt_pos_ + 1;
                uint32_t node = pos >= d ? pos - d : pos + bt_size_ - d;
                PREFETCH_T0(bt_nodes_ + node * 2);
                PREFETCH_T0(wnd_ + (wpos + 1 >= d ? wpos + 1 - d : wpos + 1 + wnd_size_ - d));
            }
        }
    }

    PREFETCH_T0(ht3_ + h3);
    PREFETCH_T0(ht4_ + h4);

    for (uint32_t i = 0; i < 4; i++) {
        if (rep_dist[i] >= vld_rge_)
            continue;
        uint32_t cmp_pos =
            wpos >= rep_dist[i] ? wpos - rep_dist[i] : wpos + wnd_size_ - rep_dist[i];
        uint32_t climit = MIN(limit, wnd_size_ - cmp_pos);
        uint8_t *pcur = wnd_ + wpos, *pmatch = wnd_ + cmp_pos;
        if (minlen >= climit || pmatch[minlen] != pcur[minlen])
            continue;
        uint32_t match_len = matchLength(pcur, pmatch, climit);
        if (match_len > minlen) {
            minlen = match_len;
            ret[cnt].len = match_len;
            ret[cnt].dist = 1 + i;
            if (cnt + 2 < MF_CAND_LIMIT)
                cnt++;
            if (match_len >= good_len_) {
                dist = 0xFFFFFFFF;
                break;
            }
        }
    }

    auto probe = [&](uint32_t &head) {
        uint32_t d = pos_ - head;
        head = pos_;
        if (d <= dist || d >= vld_rge_)
            return;
        dist = d;
        uint32_t pos = wpos >= d ? wpos - d : wpos + wnd_size_ - d;
        uint32_t maxLen = MIN(limit, wnd_size_ - pos);
        const uint8_t *cur = wnd_ + wpos, *match = wnd_ + pos;
        if (minlen >= maxLen || match[minlen] != cur[minlen])
            return;
        uint32_t len = matchLength(cur, match, maxLen);
        if (len <= minlen || (len <= 6 && d >= distanceLimit[len]))
            return;
        minlen = len;
        ret[cnt].len = len;
        ret[cnt++].dist = d + 4;
        if (len >= good_len_)
            dist = UINT32_MAX;
    };
    probe(ht3_[h3]);
    probe(ht4_[h4]);

    if (bt_head_) {
        dist = pos_ - bt_head_[hbt];
        uint32_t *l = &bt_nodes_[bt_pos_ * 2], *r = &bt_nodes_[bt_pos_ * 2 + 1];

        // The bucket head can reach beyond the smaller tree window.
        if (dist >= bt_size_ && dist < vld_rge_) {
            uint32_t pos = wpos >= dist ? wpos - dist : wpos + wnd_size_ - dist;
            uint32_t maxLen = MIN(limit, wnd_size_ - pos);
            if (minlen < maxLen && wnd_[pos + minlen] == wnd_[wpos + minlen]) {
                uint32_t len = matchLength(wnd_ + wpos, wnd_ + pos, maxLen);
                if (len > minlen && (len > 6 || dist < distanceLimit[len]))
                    ret[cnt++] = {{len}, 4 + dist};
            }
        }

        uint32_t lenl = 0, lenr = 0;
        for (uint32_t cyc = 0;; cyc++) {
            if (cyc >= bt_cyc_ || dist >= bt_size_ || dist >= vld_rge_) {
                *l = *r = 0;
                break;
            }
            uint32_t cmp_pos = wpos >= dist ? wpos - dist : wpos + wnd_size_ - dist;
            uint32_t clen = MIN(lenl, lenr);
            uint32_t climit = MIN(limit, wnd_size_ - cmp_pos);
            if (clen >= climit) {
                *l = *r = 0;
                break;
            }

            uint32_t bt_npos = bt_pos_ >= dist ? bt_pos_ - dist : bt_pos_ + bt_size_ - dist;
            uint32_t *tlast = &bt_nodes_[bt_npos * 2];
            PREFETCH_T0(tlast);
            uint8_t *pcur = wnd_ + wpos, *pmatch = wnd_ + cmp_pos;
            if (pcur[clen] == pmatch[clen]) {
                clen += matchLength(pcur + clen, pmatch + clen, climit - clen);

                if (clen > minlen) {
                    minlen = clen;
                    if (clen > 6 || dist < distanceLimit[clen]) {
                        ret[cnt].len = clen;
                        ret[cnt].dist = 4 + dist;
                        if (cnt + 2 < MF_CAND_LIMIT)
                            cnt++;
                    }
                }

                if (clen >= good_len_) {
                    *l = tlast[0];
                    *r = tlast[1];
                    dist = 0xFFFFFFFF;
                    break;
                } else if (clen >= climit) {
                    *l = *r = 0;
                    break;
                }
            }

            if (pmatch[clen] < pcur[clen]) {
                *l = pos_ - dist;
                dist = pos_ - *(l = &tlast[1]);
                lenl = clen;
            } else {
                *r = pos_ - dist;
                dist = pos_ - *(r = &tlast[0]);
                lenr = clen;
            }
        }
        bt_head_[hbt] = pos_;
        if (++bt_pos_ >= bt_size_)
            bt_pos_ -= bt_size_;
    }

    uint32_t *ht7 = ht_width_ ? ht7_ + h7 * ht_width_ : nullptr;
    uint32_t cands = ht_width_;
    for (uint32_t i = 0; i < cands; i++) {
        if (pos_ - ht7[i] <= dist)
            continue;
        dist = pos_ - ht7[i];
        if (dist >= vld_rge_)
            break;
        uint32_t cmp_pos = wpos >= dist ? wpos - dist : wpos + wnd_size_ - dist;
        uint32_t climit = MIN(limit, wnd_size_ - cmp_pos);
        uint8_t *pcur = wnd_ + wpos, *pmatch = wnd_ + cmp_pos;
        if (minlen >= climit || pmatch[minlen] != pcur[minlen])
            continue;
        uint32_t match_len = matchLength(pcur, pmatch, climit);
        if (match_len > minlen) {
            minlen = match_len;
            if (match_len <= 6 && dist >= distanceLimit[match_len])
                continue;
            ret[cnt].len = match_len;
            ret[cnt].dist = 4 + dist;
            if (cnt + 2 < MF_CAND_LIMIT)
                cnt++;
            if (match_len >= good_len_) {
                dist = 0xFFFFFFFF;
                break;
            }
        }
    }

    if (ht_width_) {
        for (uint32_t i = cands - 1; i > 0; i--)
            ht7[i] = ht7[i - 1];
        ht7[0] = pos_;
    }

    if (++pos_ >= 0xFFFFFFF0)
        normalize();
    return cnt;
}

MFUnit MatchFinder::FindMatch(uint32_t *rep_dist, uint32_t wnd_pos, uint32_t limit) {
    uint32_t n = find_match(mfcand_ + 1, rep_dist, wnd_pos, limit);
    if (!n)
        return {{1}, 0};
    MFUnit best = mfcand_[1];
    for (uint32_t i = 2; i <= n; ++i)
        if (SecondMatchBetter(best, mfcand_[i]))
            best = mfcand_[i];
    return best;
}

bool MatchFinder::TestFind(uint32_t wpos, uint8_t *src, uint32_t limit) {
    // Probe a sample of positions in high-entropy blocks.
    const uint32_t minMatch = 19;
    if (limit < minMatch || hash3(src) % 16)
        return false;

    auto matches = [&](uint32_t pos) {
        uint32_t dist = pos_ - pos;
        if (dist >= vld_rge_)
            return false;
        uint32_t start = wpos >= dist ? wpos - dist : wpos + wnd_size_ - dist;
        return start <= wnd_size_ - minMatch && memcmp(src, wnd_ + start, minMatch) == 0;
    };

    if (ht_width_) {
        const uint32_t *bucket = ht7_ + hash7(src, ht_bits_) * ht_width_;
        for (uint32_t i = 0; i < ht_width_; ++i)
            if (matches(bucket[i]))
                return true;
    }
    return bt_head_ && matches(bt_head_[hash7(src, bt_bits_)]);
}

bool MatchFinder::SecondMatchBetter(MFUnit u1, MFUnit u2) {
    // Each extra matched byte roughly offsets four more distance bits.
    return (u2.len > 1 && ((u2.len > u1.len + 3) || (u2.len > u1.len && u2.dist <= 4) ||
                           (u2.len + 2 > u1.len && u2.dist <= 4 && u1.dist > 4) ||
                           (u2.len >= u1.len && (u2.dist >> (4 * (u2.len - u1.len))) <= u1.dist) ||
                           (u2.len < u1.len && u2.len + 2 >= u1.len && u1.dist > 4 &&
                            (u1.dist >> (4 * (u1.len - u2.len))) > u2.dist)));
}

void MatchFinder::FindMatchWithPrice(Model *model, uint32_t state, MFUnit *ret, uint32_t *rep_dist,
                                     uint32_t wnd_pos, uint32_t limit) {
    mfcand_[0].len = 1;
    mfcand_[0].dist = 0;

    // ret[0] is the longest match
    // ret[2..n] holds the price for each match length.
    uint32_t n = find_match(mfcand_ + 1, rep_dist, wnd_pos, limit);
    ret[0] = mfcand_[n];

    if (ret[0].len >= good_len_)
        return;

    uint32_t lpos = 1;
    for (uint32_t i = 1; i <= n; i++) {
        uint32_t distprice = 0;
        uint32_t rdist = 0, slot = 0;
        if (mfcand_[i].dist <= 4) {
            distprice = model->GetRepDistPrice(state, mfcand_[i].dist - 1);
            rdist = 0;
        } else {
            distprice = model->GetMatchDistPrice(state, mfcand_[i].dist - 5, slot);
            rdist = mfcand_[i].dist - 4;
        }

        while (lpos < mfcand_[i].len) {
            lpos++;
            if (lpos <= 6 && rdist >= distanceLimit[lpos]) {
                ret[lpos].dist = 0;
                continue;
            }
            ret[lpos].dist = mfcand_[i].dist;
            ret[lpos].price = distprice + model->GetMatchLenPrice(lpos - 2, rdist != 0, slot);
        }
    }
}
