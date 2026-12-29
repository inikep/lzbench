#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <csc_common.h>
#include <csc_coder.h>
#include <csc_model.h>
#include <csc_lz.h>

int LZ::Init(const CSCProps *p, Model *model, ISzAlloc *alloc) {
    model_ = model;
    alloc_ = alloc;

    wnd_size_ = p->dict_size;

    if (wnd_size_ < MinDictSize)
        wnd_size_ = MinDictSize;
    if (wnd_size_ > MaxDictSize)
        wnd_size_ = MaxDictSize;

    wnd_ = (uint8_t *)alloc_->Alloc(alloc_, wnd_size_ + 8);
    if (!wnd_)
        goto FREE_ON_ERROR;

    if (mf_.Init(wnd_, wnd_size_, p->bt_size, p->bt_hash_bits, p->hash_width, p->hash_bits, alloc_))
        goto FREE_ON_ERROR;

    good_len_ = p->good_len;
    mf_.SetArg(p->bt_cyc, good_len_);
    appt_ = (MFUnit *)alloc_->Alloc(alloc_, sizeof(MFUnit) * (good_len_ + 1));

    if (!appt_) {
        mf_.Destroy();
        goto FREE_ON_ERROR;
    }
    Reset();
    return 0;

FREE_ON_ERROR:
    alloc_->Free(alloc_, wnd_);
    return -1;
}

void LZ::Reset(void) {
    wnd_curpos_ = 0;
    rep_dist_[0] = rep_dist_[1] = rep_dist_[2] = rep_dist_[3] = wnd_size_;
    memset(wnd_, 0, wnd_size_ + 8);
    model_->Reset();
}

void LZ::Destroy(void) {
    mf_.Destroy();
    alloc_->Free(alloc_, wnd_);
    alloc_->Free(alloc_, appt_);
}

void LZ::EncodeNormal(uint8_t *src, uint32_t size, uint32_t lz_mode) {
    for (uint32_t i = 0; i < size;) {
        uint32_t cur_block_size;
        cur_block_size = MIN(wnd_size_ - wnd_curpos_, size - i);
        cur_block_size = MIN(cur_block_size, MinBlockSize);
        memcpy(wnd_ + wnd_curpos_, src + i, cur_block_size);
        if (lz_mode == 1) // fast, with no lazy parser
            compress_normal(cur_block_size, false);
        else if (lz_mode == 2)
            compress_normal(cur_block_size, true);
        else if (lz_mode == 3)
            compress_advanced(cur_block_size);
        else if (lz_mode == 5) {
            compress_mf_skip(cur_block_size);
        } else {
            throw (int)WRITE_ERROR;
        }

        if (wnd_curpos_ >= wnd_size_)
            wnd_curpos_ = 0;
        i += cur_block_size;
    }
    if (lz_mode != 5) {
        // Reserve the first unused two-byte distance as the block terminator.
        model_->EncodeMatch(64, 0);
    }
    return;
}

bool LZ::IsDuplicateBlock(uint8_t *src, uint32_t size) {
    for (uint32_t i = 0; i < size; ++i)
        if (mf_.TestFind(wnd_curpos_, src + i, size - i))
            return true;
    return false;
}

static inline void moveToFront(uint32_t *distances, uint32_t index) {
    uint32_t dist = distances[index];
    for (uint32_t i = index; i > 0; --i)
        distances[i] = distances[i - 1];
    distances[0] = dist;
}

void LZ::encode_nonlit(MFUnit u) {
    if (u.dist <= 4) {
        model_->EncodeRepDistMatch(u.dist - 1, u.len - 2);
        moveToFront(rep_dist_, u.dist - 1);
    } else {
        model_->EncodeMatch(u.dist - 5, u.len - 2);
        rep_dist_[3] = rep_dist_[2];
        rep_dist_[2] = rep_dist_[1];
        rep_dist_[1] = rep_dist_[0];
        rep_dist_[0] = u.dist - 4;
    }
}

void LZ::compress_normal(uint32_t size, bool lazy) {
    MFUnit u1, u2;
    bool got_u1 = false;
    for (uint32_t i = 0; i < size;) {
        if (!got_u1)
            u1 = mf_.FindMatch(rep_dist_, wnd_curpos_, size - i);

        if (u1.len == 1 || !lazy || u1.len >= good_len_) {
            if (u1.dist == 0)
                model_->EncodeLiteral(literalContext(wnd_, wnd_curpos_), wnd_[wnd_curpos_]);
            else
                encode_nonlit(u1);
            mf_.SlidePos(wnd_curpos_, u1.len, size - i);
            i += u1.len;
            wnd_curpos_ += u1.len;
            if (u1.dist) {
                model_->SetLiteralCtx(wnd_[wnd_curpos_ - 1]);
            }
            got_u1 = false;
            continue;
        }

        u2 = mf_.FindMatch(rep_dist_, wnd_curpos_ + 1, size - i - 1);
        if (mf_.SecondMatchBetter(u1, u2)) {
            // choose literal output
            model_->EncodeLiteral(literalContext(wnd_, wnd_curpos_), wnd_[wnd_curpos_]);
            mf_.SlidePos(wnd_curpos_, 1, size - i - 1);
            i++;
            wnd_curpos_++;
            u1 = u2;
            got_u1 = true;
        } else {
            encode_nonlit(u1);
            mf_.SlidePos(wnd_curpos_ + 1, u1.len - 1, size - i - 1);
            i += u1.len;
            wnd_curpos_ += u1.len;
            model_->SetLiteralCtx(wnd_[wnd_curpos_ - 1]);

            got_u1 = false;
        }
    }
    return;
}

void LZ::compress_mf_skip(uint32_t size) {
    mf_.SlidePosFast(wnd_curpos_, size);
    wnd_curpos_ += size;
}

void LZ::compress_advanced(uint32_t size) {
    uint32_t apend = 0, apcur = 0;

    for (uint32_t i = 0; i < size;) {
        mf_.FindMatchWithPrice(model_, model_->state_, appt_, rep_dist_, wnd_curpos_, size - i);
        if (appt_[0].dist == 0) {
            model_->EncodeLiteral(literalContext(wnd_, wnd_curpos_), wnd_[wnd_curpos_]);
            mf_.SlidePos(wnd_curpos_, 1, size - i);
            i++;
            wnd_curpos_++;
        } else {
            apcur = 0;
            apend = 1;
            apunits_[0].price = 0;
            apunits_[0].back_pos = 0;
            apunits_[0].rep_dist[0] = rep_dist_[0];
            apunits_[0].rep_dist[1] = rep_dist_[1];
            apunits_[0].rep_dist[2] = rep_dist_[2];
            apunits_[0].rep_dist[3] = rep_dist_[3];
            apunits_[0].state = model_->state_;
            uint32_t aplimit = MIN(AP_LIMIT, size - i);
            for (;;) {
                apunits_[apcur].lit = wnd_[wnd_curpos_];
                // Follow the cheapest path to this position.
                if (apcur) {
                    int l = apunits_[apcur].back_pos;
                    apunits_[apcur].rep_dist[0] = apunits_[l].rep_dist[0];
                    apunits_[apcur].rep_dist[1] = apunits_[l].rep_dist[1];
                    apunits_[apcur].rep_dist[2] = apunits_[l].rep_dist[2];
                    apunits_[apcur].rep_dist[3] = apunits_[l].rep_dist[3];
                    if (apunits_[apcur].dist == 0) {
                        apunits_[apcur].state = (apunits_[l].state * 4) & 0x3F;
                    } else if (apunits_[apcur].dist <= 4) {
                        apunits_[apcur].state = (apunits_[l].state * 4 + 3) & 0x3F;
                        moveToFront(apunits_[apcur].rep_dist, apunits_[apcur].dist - 1);
                    } else {
                        apunits_[apcur].state = (apunits_[l].state * 4 + 1) & 0x3F;
                        apunits_[apcur].rep_dist[0] = apunits_[apcur].dist - 4;
                        apunits_[apcur].rep_dist[1] = apunits_[l].rep_dist[0];
                        apunits_[apcur].rep_dist[2] = apunits_[l].rep_dist[1];
                        apunits_[apcur].rep_dist[3] = apunits_[l].rep_dist[2];
                    }

                    if (apcur < aplimit)
                        mf_.FindMatchWithPrice(model_, apunits_[apcur].state, appt_,
                                               apunits_[apcur].rep_dist, wnd_curpos_,
                                               size - i - apcur);
                }

                if (apcur == aplimit) {
                    ap_backward(apcur);
                    i += apcur;
                    break;
                }

                if (appt_[0].len == 1 && apcur + 1 == apend) {
                    ap_backward(apcur);
                    model_->EncodeLiteral(literalContext(wnd_, wnd_curpos_), apunits_[apcur].lit);
                    i += apcur;
                    mf_.SlidePos(wnd_curpos_, 1, size - i);
                    wnd_curpos_++;
                    i++;
                    break;
                }

                if (apcur + 1 >= apend)
                    apunits_[apend++].price = 0xFFFFFFFF;

                if (appt_[0].len >= good_len_ ||
                    (appt_[0].len > 1 && appt_[0].len + apcur >= aplimit)) {
                    ap_backward(apcur);
                    i += apcur;
                    encode_nonlit(appt_[0]);
                    mf_.SlidePos(wnd_curpos_, appt_[0].len, size - i);
                    i += appt_[0].len;
                    wnd_curpos_ += appt_[0].len;
                    model_->SetLiteralCtx(wnd_[wnd_curpos_ - 1]);
                    break;
                }

                uint32_t lit_ctx = literalContext(wnd_, wnd_curpos_);
                uint32_t cprice =
                    model_->GetLiteralPrice(apunits_[apcur].state, lit_ctx, wnd_[wnd_curpos_]);
                if (cprice + apunits_[apcur].price < apunits_[apcur + 1].price) {
                    apunits_[apcur + 1].dist = 0;
                    apunits_[apcur + 1].back_pos = apcur;
                    apunits_[apcur + 1].price = cprice + apunits_[apcur].price;
                }

                uint32_t len = appt_[0].len;
                while (apcur + len >= apend)
                    apunits_[apend++].price = 0xFFFFFFFF;

                while (len > 1) {
                    if (appt_[len].dist &&
                        appt_[len].price + apunits_[apcur].price < apunits_[apcur + len].price) {
                        apunits_[apcur + len].dist = appt_[len].dist;
                        apunits_[apcur + len].back_pos = apcur;
                        apunits_[apcur + len].price = appt_[len].price + apunits_[apcur].price;
                    }
                    len--;
                }
                apcur++;
                mf_.SlidePos(wnd_curpos_, 1, size - i - apcur);
                wnd_curpos_++;
            }
        }
    }
}

void LZ::ap_backward(int end) {
    for (int i = end; i;) {
        apunits_[apunits_[i].back_pos].next_pos = i;
        i = apunits_[i].back_pos;
    }

    for (int i = 0; i != end;) {
        uint32_t next = apunits_[i].next_pos;
        if (apunits_[next].dist == 0) {
            model_->EncodeLiteral(literalContext(wnd_, wnd_curpos_ - end + i), apunits_[i].lit);
        } else if (apunits_[next].dist <= 4) {
            model_->EncodeRepDistMatch(apunits_[next].dist - 1, next - i - 2);
            model_->SetLiteralCtx(apunits_[next - 1].lit);
        } else {
            model_->EncodeMatch(apunits_[next].dist - 5, next - i - 2);
            model_->SetLiteralCtx(apunits_[next - 1].lit);
        }
        i = next;
    }
    rep_dist_[0] = apunits_[end].rep_dist[0];
    rep_dist_[1] = apunits_[end].rep_dist[1];
    rep_dist_[2] = apunits_[end].rep_dist[2];
    rep_dist_[3] = apunits_[end].rep_dist[3];
}
