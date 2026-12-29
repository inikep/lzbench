// ax_cm_model_v2.h - CM model 2 of ACEAPEX (docs/CM-1.md 2a, src/ax_cm.h kModels): ONE snapshot of the xqbpb CM core + its
// contract section. Added for 2.8.0 (word of Yakiv 04.12.2026: model v2 = core0 rev 53, level 21 writes v2, v1 stays readable).
//
// Snapshot = model v2: xqbpb (github.com/yasha1971-coder/xqbpb, private) tag model-v2-r53 -> commit
// ad36d05da1, fast/evolve_fast.cpp, sha256 a94d7e37b8b5da6cfd8af2e705b5878c81898193efcf61af1fc6d39a40bbef54 (= the author's
// cm1/v2_r53/model_v2_source_sha256.txt), built there with g++ -O2 -w; reference archives: 21 pieces, x86-64 = aarch64
// (cm1/v2_r53/REPORT.md). Below, between the BEGIN / END lines, that file verbatim (its own `main` renamed by a macro,
// everything in namespace axcm_snap_v2). MIT License, Copyright (c) 2026 yasha1971-coder (xqbpb fast/LICENSE); ACEAPEX is MIT,
// same owner. Built in ACEAPEX only through src/ax_cm.h, after src/ax_cm_model.h (model 1). Not for MSVC (__builtin_*).
//
// Macros: the snapshot defines its tuning switches with #define at file level; 15 of them have the same names as in model 1's
// file, which is included first - the checks below stop the build if a value differs (all 15 are equal at model-v1-r31.2 /
// model-v2-r53); the 20 names only model 2 defines are removed after the contract section.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#if defined(CASEE) && (CASEE != 1)
#error "ax_cm_model_v2.h: CASEE already defined with another value (model v1 file)"
#endif
#if defined(CASEX) && (CASEX != 1)
#error "ax_cm_model_v2.h: CASEX already defined with another value (model v1 file)"
#endif
#if defined(CRLF) && (CRLF != 1)
#error "ax_cm_model_v2.h: CRLF already defined with another value (model v1 file)"
#endif
#if defined(DL2) && (DL2 != 1)
#error "ax_cm_model_v2.h: DL2 already defined with another value (model v1 file)"
#endif
#if defined(DORD) && (DORD != 2)
#error "ax_cm_model_v2.h: DORD already defined with another value (model v1 file)"
#endif
#if defined(DX_DMAX) && (DX_DMAX != 8192)
#error "ax_cm_model_v2.h: DX_DMAX already defined with another value (model v1 file)"
#endif
#if defined(DX_HYB) && (DX_HYB != 1)
#error "ax_cm_model_v2.h: DX_HYB already defined with another value (model v1 file)"
#endif
#if defined(DX_SCHEME) && (DX_SCHEME != 3)
#error "ax_cm_model_v2.h: DX_SCHEME already defined with another value (model v1 file)"
#endif
#if defined(DX_THR) && (DX_THR != 16)
#error "ax_cm_model_v2.h: DX_THR already defined with another value (model v1 file)"
#endif
#if defined(HFC) && (HFC != 1)
#error "ax_cm_model_v2.h: HFC already defined with another value (model v1 file)"
#endif
#if defined(JCC) && (JCC != 1)
#error "ax_cm_model_v2.h: JCC already defined with another value (model v1 file)"
#endif
#if defined(MXC) && (MXC != 1)
#error "ax_cm_model_v2.h: MXC already defined with another value (model v1 file)"
#endif
#if defined(REC) && (REC != 1)
#error "ax_cm_model_v2.h: REC already defined with another value (model v1 file)"
#endif
#if defined(RIP) && (RIP != 1)
#error "ax_cm_model_v2.h: RIP already defined with another value (model v1 file)"
#endif
#if defined(S2) && (S2 != 0)
#error "ax_cm_model_v2.h: S2 already defined with another value (model v1 file)"
#endif
namespace axcm_snap_v2 {
#pragma push_macro("main")
#undef main
#define main axcm_snapshot_v2_main
// ==== BEGIN xqbpb fast/evolve_fast.cpp @ model-v2-r53 (verbatim) ====
// (03.12: EVF_TRACE=1 prints the dictionary path taken to stderr — encoder: trial t, freed codes k, escape dictionary; decoder: escape
// byte, escaped literals, word codes. Diagnostics only: archives and decoded bytes unchanged.)
// (EVF_TRACE also reports the re-wrap: encoder width / chosen, decoder breaks restored and no-break escapes.)
// evolve-fast core0 rev 53 = rev 52 + indentation transform (key IND, default 1: leading spaces = previous indent / +step / -step
// -> one code; encoder trial; flag bit 59; the transformed block starts with S U D E u). IND=0 = rev 52.
// rev 52 = rev 51 + XML closing-tag transform (key XCL, default 1: "</NAME>" equal to the innermost open tag -> one
// byte C; encoder trial; flag bit 60 of the length field; the transformed block starts with C). XCL=0 = rev 51.
// rev 51 = rev 49 + slot 7 replaced in re-wrapped text blocks (key RC, default 2: 1 order-6 hash, 2 hash(previous
// word, current word); encoder trial; flag bit 61 of the length field). RC=0 = rev 49.
// rev 49 = rev 48 + exact re-wrap of hard-wrapped text (key WRP, default 1; encoder trial per dictionary transform;
// flag, width and no-break byte in the high bits of the coded length m). WRP=0 = rev 48.
// rev 48 = rev 43 + rare bytes freed as dictionary codes (key DRF, default 1: encoder trial k in {0, 32, 96} rarest
// non-letter values join the code set, literal ones escaped by E; header L2 byte 0 = "E, then L2"). DRF=0 = rev 43.
// rev 43 = rev 42 + prefetch of the next bit's two weight rows (key PW, default 1); bytes identical. PW=0 = rev 42.
// (PO1: order-1 block prefetch at byte end, default 0 — measured −0.2 %, dropped.)
// rev 42 = rev 39 + cheap second mixer (default M2V=1) (key M2V; weight set (previous byte, bit position), 2,048 rows,
// its 8 rows of the byte prefetched; learns also in W1 mode). M2V=1: shared update — one dot over w1 + w2, one error, the same delta
// added to both rows, w2 starts at 0. M2V=2: rev 41's second mixer (own error, p = squash((d1 + d2) / 2)) over orders 1-3, match,
// bias only. M2V=0 = rev 39.
// rev 42b (key PB, default 1, bytes identical): match-table slot of all 8 possible bytes prefetched at bit 5 when no match runs; match check
// 8 bytes at a time. PB=0 = rev 42.
// rev 39 = rev 38 + SSE-row prefetch at the start of each bit (PF default 1; 2 = both next partial bytes one bit
// ahead); no computation changes. PF=0 = rev 38.
// rev 38 = rev 33 + match model with two candidates per slot (MC2, default 1; pairs in one cache line) and 8 check bits per entry (blocks < 2^24 bytes): a candidate whose check
// bits differ has a different 5-byte context and is skipped without reading the history; decisions and archives = rev 36 MC2.
// rev 36b (probe build) = rev 36 MC2 with both positions of a hash slot in one cache line (mtab[2h], mtab[2h+1]);
// archives identical to rev 36 MC2.
// rev 36 (probe build) = rev 33 + match-model keys MC2 (second candidate per hash slot, longer verified match wins)
// and ML4 (hash of the last 4 bytes, minimum match 4). Defaults = rev 33.
// rev 33 = rev 32 + mixer error multiplier 16 (LRM, was 8) and match-model update 1/64 (MPR 6, was 5); chosen by the
// DEV-2 sum from a fixed grid. Other rate keys at rev 32 values: SSR (SSE update shift, 13), MPR, SMLO / SMHI
// (state-map shift for orders 1-2 / the other orders, 8); with LRM (8). Defaults = rev 32.
// rev 32 = rev 31.2 + SSE interpolation between the two nearest points (SI), final p = (mixer + 3 SSE) / 4 (SW), mixer error
// multiplier 8 (LRM). Defaults SI=1, SW=1, LRM=8; SI=0, SW=0, LRM=6 = rev 31.2. Probe keys kept: SI, SW (final p = (mixer +
// 3 SSE) / 4), LRM (mixer error multiplier, rev 31.2: 6). SI=0, SW=0, LRM=6 = rev 31.2.
// rev 31.2 (model v2 base) = rev 31.1 + [ACEAPEX] item 13 and decoder input checks: the lead-byte divisor is a
// parameter (no global), header varints are read with an end bound, dictionary words longer than 32 bytes are rejected.
// Decoder also: header lengths bounded (0 <= n <= 2^34, m <= 2n + 2^20), W1 weight table bounded, model freed on every return.
// Encoder output unchanged (model v1 archives identical).
// rev 31.1 = rev 31 + bounded encoder output ([ACEAPEX] item 12): Coder carries oend; the encoder stops writing at
// oend and flags overflow; the pass is then repeated with the guaranteed bound 12 m + 64 (p is clamped to [1, 4095] / 4096, so at most
// 12 bits per bit); a W1 pass that overflows is not chosen. Archives are unchanged whenever the first buffer suffices.
// rev 31 = rev 28 + dictionary split and order chosen by the encoder (defaults DL2=1, DORD=2, HFC=1; all 0 = rev 28; DL2: L2 in {free/8, /4, /2}
// by trial; DORD: 1 by count, 2 alphabetical within each code-length group; HFC: front-coded header words). Decoder loop unchanged.
// rev 28 = rev 27 + fixed-length record context (key REC, default 1, 0 = rev 27): the encoder finds record regions (stride 8/16/24/32,
// 4 KiB windows) and sends them; inside them the 8th order takes hash(stride, field, byte i-s, byte i-2s). x86 blocks carry the list;
// other blocks use mode bits 4+5 (record mode).
// rev 27 = rev 26 + case transform with an escape byte when no non-letter byte is free (key CASEE, default 1, 0 = rev 26):
// E 0 literal E, E 1 capital-first, E 2 all-capitals; stream header "E E 0".
// rev 26 = rev 25 + CRLF -> LF for blocks whose every line break is CRLF (key CRLF, default 1, 0 = rev 25; mode bit 7;
// coded length written as for the dictionary; the decoder re-inserts CR before every LF at the end).
// rev 25 = rev 22 + mixer weight set also chosen by the previous byte's class (key MXC, default 1; 4,096 rows). Key S2
// (second SSE stage, 65,536 rows x 33) stays 0: it gained 0.01 % alone and cost x1.29 -> x1.06 with MXC (probe/judge 30.11). MXC=0, S2=0 = rev 22.
// rev 22 = rev 21 + case transform before the word dictionary (key CASEX, default 1, 0 = rev 21; transform 4, mode bits 2 + 6):
// marker M (a byte absent from the block, written first); Xxxx -> M xxxx, XXXX (>= 2 letters) -> M M xxxx; the encoder keeps it only if smaller.
// rev 21 = rev 20 + RIP-relative disp32 filter (key RIP, default 1; 0 = rev 20): fields found by the own x86-64 length decoder,
// v -> v + position (mod 2^32); applied after E8/E9+Jcc, undone before it.
// rev 20 = rev 18 + Jcc branch filter (key JCC, default 1; 0 = rev 18): 0F 80-8F rel32 converted to absolute like E8/E9 (base i + 1).
// rev 18 = rev 17a + SQLite record context (mode bit 5): the 8th order of the x86 loop takes the state of an own SQLite
// page/record tracker instead of the x86 context, on the untransformed block; the encoder sets the flag only if it gains >= 1 %.
// rev 17a = rev 16c + slower state-map rate: p += (t - p) >> 8 (was >> 5) in all map updates of both bit loops.
// rev 16c = rev 16b + noinline on rev 15's bit loop (keeps its machine code as in rev 15). rev 16b = rev 15 (Model and bit loop unchanged) + x86 context (8th order) in separate functions, only on blocks
// with mode bit 4, which the encoder sets only if it gains >= 1 % over the E8/E9 variant.
// rev 15 = rev 14 + context -8 (match-expected byte, next expected byte, match length) as a 7th order.
// rev 14 = rev 13 + escape codes for the dictionary (probe 1 winner v055: scheme 3, <= 8192 words, count >= 16,
// free-byte codes where >= 2 byte values are free). Base: core0 rev 13 = rev 12 + word-dictionary transform before coding (mode bit 2; per-block dictionary in-band, or
// with -DDICT_FIXED a fixed list built from old-DEV text). rev 12 = rev 10 + column context (column in the line, byte above in the previous line) as a 6th order
// (built from rev 11 with only the 6th context changed).
// rev 10 = rev 9 + sparse order -2 (bytes 2-3, byte 1 skipped) as a 5th order. rev 9 = rev 8 + x86 E8/E9 filter as a per-block option (mode bit 1). rev 8 = rev 7 + W1 as a per-block mode: the encoder codes the block with the adaptive mixer (mode 0) and with mixer
// weights fixed for the block (mode 1, weights in the header, no weight update in the decoder) and writes the smaller.
// base: core0 (rev 7: only the order-1 SSE; mixer dot in registers; one byte per call with all hot state in locals,
// in-memory I/O; rev 7: SSE nearest point; 28.11.2026) — MIT licence (fast/LICENSE). Own code; design ideas only (no code) from the TPAQ family:
// bit-history byte states with a transition table, slot address = context base once per byte + c0, one integer mixer on N inputs,
// one SSE stage (order 1), hot tables sized for L3. Tables reused from our own evolve2 (squash / stretch integer tables, bit-history
// state generator, arithmetic coder). Integer arithmetic only: the output is identical on every platform.
// Usage: evolve_fast c|d <in> <out>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
typedef uint32_t U32; typedef uint16_t U16; typedef uint8_t U8;

// ---- squash / stretch (integer only; from evolve2) ----
static short squash_t[4095];
static inline int squash(int d) { return d > 2047 ? 4095 : d < -2047 ? 1 : squash_t[d + 2047]; }
static short stretch_t[4096];
static inline int stretch(int p) { return stretch_t[p]; }
// ---- bit-history states (evolve2's own generator): (n0, n1), the y-count grows (cap 30), the other one is halved + 1 above 2 ----
static const int CAP = 30;
static int NS = 0;
static U8 nex_t[256][2];
static int n0_t[256], n1_t[256];
static void build_states() {
  std::map<std::pair<int, int>, int> id; std::vector<std::pair<int, int>> st;
  auto get = [&](std::pair<int, int> s) { auto it = id.find(s); if (it != id.end()) return it->second; int k = (int)st.size(); id[s] = k; st.push_back(s); return k; };
  get({0, 0});
  for (size_t k = 0; k < st.size(); ++k) {
    int a = st[k].first, b = st[k].second;
    int i0 = get({a + 1 > CAP ? CAP : a + 1, b > 2 ? b / 2 + 1 : b}), i1 = get({a > 2 ? a / 2 + 1 : a, b + 1 > CAP ? CAP : b + 1});
    nex_t[k][0] = (U8)i0; nex_t[k][1] = (U8)i1;
  }
  NS = (int)st.size();
  for (int k = 0; k < NS; ++k) n0_t[k] = st[k].first, n1_t[k] = st[k].second;
}
static void init_tables() {
  const unsigned long long ONE = 1ull << 32, K = 4278222805ull; unsigned long long q = ONE;
  for (int k = 0; k <= 2047; ++k) {
    unsigned long long den = ONE + q;
    long long hi = (long long)(((4096ull << 32) + den / 2) / den), lo = (long long)((4096ull * q + den / 2) / den);
    squash_t[2047 + k] = (short)(hi < 1 ? 1 : hi > 4095 ? 4095 : hi); squash_t[2047 - k] = (short)(lo < 1 ? 1 : lo > 4095 ? 4095 : lo);
    q = (q * K) >> 32;
  }
  for (int p = 0; p < 4096; ++p) { int lo = -2047, hi = 2048; while (lo < hi) { int mid = lo + (hi - lo) / 2; if (squash(mid) >= p) hi = mid; else lo = mid + 1; } stretch_t[p] = (short)(lo > 2047 ? 2047 : lo); }
  build_states();
}

// ---- state -> probability: per context an adaptive 12-bit map, update by shift (no division) ----
struct SMap {
  U16 p[256];
  SMap() { for (int k = 0; k < 256; ++k) { int a = k < NS ? n0_t[k] : 0, b = k < NS ? n1_t[k] : 0; p[k] = (U16)((65536u * (2 * b + 1)) / (2 * (a + b) + 2)); } }
  int pr(int s) const { return p[s] >> 4; }
  void update(int s, int y) { int t = y ? 65535 : 0; p[s] += (t - (int)p[s]) >> 5; }
};
static const int NIN = 16;                // mixer row stride; lanes 0-3 orders 1-4, 4 match, 5 bias, 6 sparse -2, 7 column, 8 context -8 (9-15 unused)
// ---- SSE table: 33-point interpolation in the stretch domain ----
struct APM {
  std::vector<U16> t;
  explicit APM(int n) : t((size_t)n * 33) { for (int i = 0; i < n; ++i) for (int j = 0; j < 33; ++j) t[(size_t)i * 33 + j] = (U16)(squash((j - 16) * 128) * 16); }
};

// ---- x86-64 instruction context (own simplified length decoder; byte level, only on blocks with mode bit 4) ----
// Role of the NEXT byte: 0 opcode/prefix, 1 second opcode byte after 0F, 2 third byte after 0F 38 / 0F 3A, 3 ModRM, 4 SIB,
// 5 displacement, 6 immediate. Data that is not code only makes the context less useful; it never affects correctness.
struct X86 {
  U8 role = 0, op = 0, map = 0, modrm = 0, rem = 0, pos = 0, pdisp = 0, pimm = 0, opsz = 0, rexw = 0, len = 0, prevop = 0;
  static U8 tab1_modrm(U8 o) { if (o < 0x40) return (o & 7) < 4; return o == 0x62 || o == 0x63 || o == 0x69 || o == 0x6B || (o >= 0x80 && o <= 0x8F) ||
      o == 0xC0 || o == 0xC1 || (o >= 0xC4 && o <= 0xC7) || (o >= 0xD0 && o <= 0xD3) || (o >= 0xD8 && o <= 0xDF) || o == 0xF6 || o == 0xF7 || o == 0xFE || o == 0xFF; }
  U8 tab1_imm(U8 o) const { const U8 z = opsz ? 2 : 4;
    if (o < 0x40) return (o & 7) == 4 ? 1 : (o & 7) == 5 ? z : 0;
    if (o == 0x68 || o == 0x69 || o == 0x81 || o == 0xA9 || o == 0xC7) return z;
    if (o == 0x6A || o == 0x6B || (o >= 0x70 && o <= 0x7F) || o == 0x80 || o == 0x82 || o == 0x83 || o == 0xA8 || (o >= 0xB0 && o <= 0xB7) ||
        o == 0xC0 || o == 0xC1 || o == 0xC6 || o == 0xCD || o == 0xD4 || o == 0xD5 || (o >= 0xE0 && o <= 0xE7) || o == 0xEB) return 1;
    if (o >= 0xB8 && o <= 0xBF) return rexw ? 8 : z;
    if (o == 0xC2 || o == 0xCA) return 2; if (o == 0xC8) return 3; if (o == 0xE8 || o == 0xE9) return 4; if (o >= 0xA0 && o <= 0xA3) return 8;
    return 0; }
  static U8 tab2_modrm(U8 o) { return !(o == 0x05 || o == 0x06 || o == 0x07 || o == 0x08 || o == 0x09 || o == 0x0B || o == 0x0E || (o >= 0x30 && o <= 0x37) ||
      o == 0x77 || (o >= 0x80 && o <= 0x8F) || o == 0xA0 || o == 0xA1 || o == 0xA2 || o == 0xA8 || o == 0xA9 || o == 0xAA || (o >= 0xC8 && o <= 0xCF)); }
  static U8 tab2_imm(U8 o) { if (o >= 0x80 && o <= 0x8F) return 4; return (o >= 0x70 && o <= 0x73) || o == 0xA4 || o == 0xAC || o == 0xBA || o == 0xC2 || (o >= 0xC4 && o <= 0xC6); }
  void end() { prevop = op; role = 0; map = 0; opsz = 0; rexw = 0; pimm = 0; pdisp = 0; len = 0; }
  void after_fields() { if (pdisp) { role = 5; rem = pdisp; pos = 0; pdisp = 0; } else if (pimm) { role = 6; rem = pimm; pos = 0; pimm = 0; } else end(); }
  void opcode(U8 c) { op = c; U8 mr, im;
    if (map == 0) { mr = tab1_modrm(c); im = tab1_imm(c); } else if (map == 1) { mr = tab2_modrm(c); im = tab2_imm(c); } else { mr = 1; im = map == 3; }
    pimm = im; if (mr) role = 3; else after_fields(); }
  void step(U8 c) {   // consume byte c
    if (++len > 15) { end(); return; }
    switch (role) {
      case 0: if (c == 0x66) { opsz = 1; return; } if (c == 0x67 || c == 0xF0 || c == 0xF2 || c == 0xF3 || c == 0x2E || c == 0x36 || c == 0x3E || c == 0x26 || c == 0x64 || c == 0x65) return;
              if ((c & 0xF0) == 0x40) { rexw = (c >> 3) & 1; return; } if (c == 0x0F) { role = 1; map = 1; return; } map = 0; opcode(c); return;
      case 1: if (c == 0x38 || c == 0x3A) { map = c == 0x38 ? 2 : 3; role = 2; return; } opcode(c); return;
      case 2: opcode(c); return;
      case 3: { modrm = c; const U8 mod = c >> 6, rm = c & 7;
        pdisp = mod == 1 ? 1 : mod == 2 ? 4 : (mod == 0 && rm == 5) ? 4 : 0;
        if (map == 0 && (op == 0xF6 || op == 0xF7)) pimm = ((c >> 3) & 7) < 2 ? (op == 0xF6 ? 1 : (opsz ? 2 : 4)) : 0;
        if (mod != 3 && rm == 4) { role = 4; return; } after_fields(); return; }
      case 4: if ((modrm >> 6) == 0 && (c & 7) == 5) pdisp = 4; after_fields(); return;
      case 5: ++pos; if (--rem == 0) { if (pimm) { role = 6; rem = pimm; pos = 0; pimm = 0; } else end(); } return;
      default: ++pos; if (--rem == 0) end(); return;
    }
  }
  U32 ctx() const { return role < 3 ? ((U32)role << 24 | (U32)map << 16 | (U32)prevop << 8 | (U32)(role ? op : 0))
                                    : ((U32)role << 24 | (U32)map << 22 | (U32)op << 14 | (U32)(role >= 5 ? modrm : 0) << 6 | (U32)pos << 3 | rem); }
};
// ---- rev 18: SQLite page/record tracker (byte level, only on blocks with mode bit 5). Uses only bytes already coded; data that is not
// an SQLite database (4096-byte pages, block offset 0 = file offset 0) only makes the context less useful, never affects correctness.
// Roles of the NEXT byte: 0 file/page header, 1 cell pointer array, 2 gap before the cell content, 3 payload-length varint, 4 rowid varint,
// 5 record-header-size varint, 6 serial types, 7 column body, 8 lost (until the next page).
struct SQL {
  static const int MC = 32;
  U32 q = 0, pg = 0, hl = 8, cs = 65536, nce = 0, acc = 0, hrem = 0, vlen = 0, k = 0;
  U8 role = 0, vk = 0, j = 0, nc = 0, last = 0, h[12] = {0};
  U32 st[MC] = {0}, pst[MC] = {0}; U8 cur[MC][8] = {{0}}, prv[MC][8] = {{0}};
  static U32 slen(U32 t) { static const U8 L[12] = {0, 1, 2, 3, 4, 6, 8, 8, 0, 0, 0, 0}; return t < 12 ? L[t] : (t - 12) >> 1; }
  static U32 scls(U32 t) { return t >= 1 && t <= 6 ? 0 : t == 7 ? 1 : t < 12 ? 2 : !(t & 1) ? 3 : t < 13 + 32 ? 4 : 5; }
  U32 hoff() const { return pg == 0 ? 100 : 0; }
  void body_from(U8 c0) { j = c0; while (j < nc && slen(st[j]) == 0) ++j;
    if (j >= nc) { for (int i = 0; i < nc && i < MC; ++i) { pst[i] = st[i]; memcpy(prv[i], cur[i], 8); } role = 3; vk = 0; acc = 0; }
    else { role = 7; vlen = slen(st[j]); k = 0; } }
  void place() {   // role for offset q when no cell is being parsed
    const U32 o = hoff();
    if (q < o + hl) role = 0; else if (q < o + hl + 2 * nce) role = 1; else if (q < cs) role = 2;
    else if (h[0] == 13) { role = 3; vk = 0; acc = 0; } else role = 8; }
  void step(U8 c) {   // consume byte c at page offset q
    const U32 o = hoff();
    if (q >= o && q < o + 12) { const U32 i = q - o; h[i] = c; if (i == 0) hl = (c == 2 || c == 5) ? 12 : 8;
      if (i == 4) nce = (U32)h[3] << 8 | c; if (i == 6) { cs = (U32)h[5] << 8 | c; if (cs == 0) cs = 65536; } }
    switch (role) {
      case 3: case 4: if (c < 0x80 || vk == 8) { role = role + 1; vk = 0; acc = 0; } else ++vk; break;
      case 5: acc = acc << 7 | (c & 0x7F); if (c < 0x80 || vk == 8) { if (acc < (U32)(vk + 2) || acc > 512) { role = 8; break; } hrem = acc - (vk + 1); j = 0; nc = 0; acc = 0; vk = 0;
                if (hrem == 0) body_from(0); else role = 6; } else ++vk; break;
      case 6: acc = acc << 7 | (c & 0x7F); --hrem; if (c < 0x80 || vk == 8) { if (j < MC) st[j] = acc; ++j; acc = 0; vk = 0; } else ++vk;
                if (hrem == 0) { nc = j < MC ? j : MC; body_from(0); } else if (hrem > 0x7FFFFFFF) role = 8; break;
      case 7: if (k < 8 && j < MC) cur[j][k] = c; ++k; if (--vlen == 0) body_from(j + 1); break;
      default: break;
    }
    last = c;
    if (++q == 4096) { q = 0; ++pg; role = 0; hl = 8; nce = 0; cs = 65536; h[0] = 0; return; }
    if (role <= 2 || role == 8) { if (role != 8) place(); }
    else if (q < cs) place();   // a cell cannot start before the content area
  }
  U32 ctx() const {
    switch (role) {
      case 0: return q;
      case 1: return 1u << 28 | ((q - hoff()) & 1) << 8 | ((q - hoff()) & 1 ? last : 0);
      case 2: return 2u << 28;
      case 3: case 4: case 5: return (U32)role << 28 | (U32)vk << 8 | (vk ? last : 0);
      case 6: return 6u << 28 | (U32)(j < MC ? j : MC) << 20 | (U32)(vk < 3 ? vk : 3) << 18 | (j < MC ? pst[j] & 0xFFFF : 0);
      case 7: { const U32 t = st[j]; const U32 cl = scls(t); const U32 kk = k < 15 ? k : 15;
        return 7u << 28 | (U32)j << 23 | cl << 20 | kk << 16 | (U32)(k < 8 ? prv[j][k] : 0) << 8 | (cl >= 4 ? last : 0); }
      default: return 8u << 28 | (q & 0xFF);
    }
  }
};
// ---- the model: storage + byte-level work; the bit path is in code_bytes() ----
static const int HB = 22;                 // hashed tables of 2^22 states (4 MiB each), 256-state block per context
#ifndef MXC
#define MXC 1
#endif
#ifndef S2
#define S2 0
#endif
#ifndef SI
#define SI 1
#endif
#ifndef SW
#define SW 1
#endif
#ifndef LRM
#define LRM 16
#endif
#ifndef SSR
#define SSR 13
#endif
#ifndef MPR
#define MPR 6
#endif
#ifndef SMLO
#define SMLO 8
#endif
#ifndef SMHI
#define SMHI 8
#endif
static const int NROWS_ALL = 256 * 4 * (MXC ? 4 : 1);
static U8 ccls_t[256]; static struct CclsInit { CclsInit() { for (int c = 0; c < 256; ++c) ccls_t[c] = (U8)(((c | 32) >= 'a' && (c | 32) <= 'z') ? 1 : (c == ' ' || c == '\n' || c == '\r' || c == '\t') ? 2 : (c > 32 && c < 127) ? 3 : 0); } } ccls_init;
#ifndef MC2
#define MC2 1
#endif
#ifndef PF
#define PF 1
#endif
#ifndef M2V
#define M2V 1
#endif
#define M2 (M2V != 0)
#ifndef DRF
#define DRF 1
#endif
#ifndef IND
#define IND 1
#endif
#ifndef XCL
#define XCL 1
#endif
#ifndef RC
#define RC 2
#endif
static int g_s7 = 0;   // rev 51: slot-7 replacement for the next Model constructed
#ifndef WRP
#define WRP 1
#endif
#ifndef PW
#define PW 1
#endif
#ifndef PO1
#define PO1 0
#endif
#ifndef PB
#define PB 1
#endif
#ifndef ML4
#define ML4 0
#endif
struct Model {
  std::vector<U8> t1, t2, t3, t4, t5, t6, t7; // order 1 direct, orders 2-4 hashed, t5: sparse -2, t6: column, t7: context -8 (match)
  U32 b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;   // bases (aligned to 256), set once per byte
  SMap sm[7]; std::vector<int> w, w2; APM a1, a2;
  bool pk = false;   // rev 38: packed entries (24-bit position + 8 check bits), set by init_len for blocks < 2^24
  void init_len(long long m) { buf.reserve(m + 8); pk = MC2 && m + 8 < (1LL << 24); }
  std::vector<U32> mtab, mtab2 /* rev 36: previous holder of each slot (MC2) */; std::vector<U8> buf; U32 ptr = 0, len = 0; U16 mp[64];
  U32 ls = 0, pls = 0;                    // start of the current line / of the previous line (positions in buf)
  U32 c4 = 0;
  U8 s7 = 0; U32 wh = 0, pw = 0;   // rev 51: slot-7 replacement on; word hashes (RC=2)
  Model() : t1(1 << 16, 0), t2(1u << HB, 0), t3(1u << HB, 0), t4(1u << HB, 0), t5(1u << HB, 0), t6(1u << HB, 0), t7(1u << HB, 0), w((size_t)NROWS_ALL * NIN, 1 << 14), w2(M2 ? (size_t)2048 * NIN : 1, M2V == 1 ? 0 : 1 << 14), a1(65536), a2(S2 ? 65536 : 1), mtab(MC2 ? 1 << 21 : 1 << 20, 0), mtab2(1, 0) {
    s7 = (U8)g_s7; for (int i = 0; i < 64; ++i) mp[i] = 32768; set_bases();
  }
  static U32 mlen(const U8* b, U32 cand, U32 n) {   // backward match length at cand vs n, cap 32, not below position 0
    U32 l = 0;
    if (PB) for (; l < 32 && cand >= l + 8; l += 8) { unsigned long long u, v; memcpy(&u, b + cand - 8 - l, 8); memcpy(&v, b + n - 8 - l, 8); const unsigned long long z = u ^ v; if (z) return l + (U32)(__builtin_clzll(z) >> 3); }
    while (l < 32 && cand > l && b[cand - 1 - l] == b[n - 1 - l]) ++l;
    return l;
  }
  static U32 h32(U32 x, U32 k) { x = (x ^ k) * 0x9E3779B1u; x ^= x >> 15; x *= 0x85EBCA77u; x ^= x >> 13; return x; }
  void set_bases() {
    const U32 m = (1u << HB) - 1;
    b2 = (h32(c4 & 0xFFFF, 0x2222u) << 8) & m; b3 = (h32(c4 & 0xFFFFFF, 0x3333u) << 8) & m; b4 = (h32(c4, 0x4444u) << 8) & m;
    b5 = (h32((c4 >> 8) & 0xFFFF, 0x5252u) << 8) & m;
    { const U32 n = (U32)buf.size(), col = n - ls; const U32 above = pls + col < ls ? buf[pls + col] : 0;
      b6 = (h32((col < 255 ? col : 255) << 8 | above, 0x5A5Au) << 8) & m; }
    if (RC && s7) { const size_t nn = buf.size(); const U32 hi = nn >= 6 ? (U32)buf[nn - 6] << 8 | buf[nn - 5] : 0;
      b6 = ((RC == 1 ? h32(h32(c4, 0x6161u) ^ hi, 0x6767u) : h32(h32(wh, 0x77A1u) ^ pw, 0x5757u)) << 8) & m; }
    { const U32 n = (U32)buf.size(); const U32 e0 = len > 0 ? buf[ptr] : 0, e1 = len > 0 && ptr + 1 < n ? buf[ptr + 1] : 0;
      b7 = (h32(len > 0 ? (1u << 24 | e0 << 16 | e1 << 8 | (len < 15 ? len : 15)) : 0, 0x8888u) << 8) & m; }
    for (int l = 0; l < 4; ++l) { __builtin_prefetch(&t2[b2 + 64 * l]); __builtin_prefetch(&t3[b3 + 64 * l]); __builtin_prefetch(&t4[b4 + 64 * l]); __builtin_prefetch(&t5[b5 + 64 * l]); __builtin_prefetch(&t6[b6 + 64 * l]); __builtin_prefetch(&t7[b7 + 64 * l]); }
    if (PO1) for (int l = 0; l < 4; ++l) __builtin_prefetch(&t1[((c4 & 0xFFu) << 8) + 64 * l]);
  }
  void byte_end(U8 c) {
    buf.push_back(c); c4 = (c4 << 8) | c;
    if (RC == 2 && s7) { if ((U32)((c | 32) - 'a') < 26u || (U32)(c - '0') < 10u || c == '_' || c >= 0x80) wh = (wh + c + 1) * 0x2F0B3A49u; else if (wh) { pw = wh; wh = 0; } }
    U32 n = (U32)buf.size();
    if (c == '\n') { pls = ls; ls = n; }
    if (len > 0) { if (buf[ptr] == c) { ++len; ++ptr; } else len = 0; }
    if (n >= (ML4 ? 4u : 5u)) {
      const U32 hraw = ML4 ? h32(c4, 0x5544u) : h32(c4 ^ ((U32)buf[n - 5] << 24 >> 24) * 0x01000193u, 0x5555u); const U32 hm = hraw >> 12;
      const U32 chk = (hraw & 0xFFu) << 24, pmask = pk ? 0xFFFFFFu : 0xFFFFFFFFu;   // rev 38: check bits (bits 0-7) independent of the slot index (bits 12-31)
      if (len == 0) {
        const U32 minl = ML4 ? 4 : 5;
        U32* const slot = &mtab[MC2 ? 2 * (size_t)hm : hm];
        const U32 e1 = slot[0]; U32 cand = e1 & pmask; if (cand > 0 && cand < n && (!pk || (e1 & 0xFF000000u) == chk)) { const U32 l = mlen(buf.data(), cand, n); if (l >= minl) { len = l; ptr = cand; } }
        if (MC2) { const U32 e2 = slot[1]; const U32 c2 = e2 & pmask; if (c2 > 0 && c2 < n && (!pk || (e2 & 0xFF000000u) == chk)) { const U32 l = mlen(buf.data(), c2, n); if (l >= minl && l > len) { len = l; ptr = c2; } } }
      }
      if (MC2) { U32* const sl = &mtab[2 * (size_t)hm]; sl[1] = sl[0]; sl[0] = pk ? (n | chk) : n; } else mtab[hm] = n;
    }
    set_bases();
  }
};

// ---- the bit path: one byte per iteration, every hot value a local (no member reloads after stores through U8*) ----
struct Coder { U32 x1 = 0, x2 = 0xffffffff, x = 0; const U8* ip; const U8* iend; U8* op; U8* oend = nullptr; bool ovf = false; };   // oend: encoder output limit (rev 31.1)
static const int NROWS = NROWS_ALL;          // mixer rows: c0 | match-length class << 8
// ADAPT: adaptive mixer (rev 7). ACC: also accumulate, per row, the weights at each use (acc[row*9 + 0..7]) and the uses ([8]).
static const int NW = 9;                  // mixer lanes used: 7 orders, match, bias
template <bool DEC, bool ADAPT, bool ACC>
__attribute__((noinline)) static void code_bytes(Model& m, Coder& cd, const U8* src, U8* dst, long long n, long long* acc) {
  U8* const T1 = m.t1.data(); U8* const T2 = m.t2.data(); U8* const T3 = m.t3.data(); U8* const T4 = m.t4.data();
  U16* const P0 = m.sm[0].p; U16* const P1 = m.sm[1].p; U16* const P2 = m.sm[2].p; U16* const P3 = m.sm[3].p; U16* const P4 = m.sm[4].p; U8* const T5 = m.t5.data(); U16* const P5 = m.sm[5].p; U8* const T6 = m.t6.data(); U16* const P6 = m.sm[6].p; U8* const T7 = m.t7.data();
  int* const W = m.w.data(); int* const W2 = m.w2.data(); U16* const A = m.a1.t.data(); U16* const A2 = m.a2.t.data(); U16* const MP = m.mp;
  U32 x1 = cd.x1, x2 = cd.x2, x = cd.x; const U8* ip = cd.ip; const U8* const iend = cd.iend; U8* op = cd.op; U8* const oend = cd.oend; bool ovf = false;
  for (long long k = 0; k < n; ++k) {
    const U32 c1 = m.c4 & 0xFF;
    U8* const s1 = T1 + (c1 << 8); U8* const s2 = T2 + m.b2; U8* const s3 = T3 + m.b3; U8* const s4 = T4 + m.b4; U8* const s5 = T5 + m.b5; U8* const s6 = T6 + m.b6; U8* const s7 = T7 + m.b7;
    U16* const arow = A + (size_t)(c1 << 8) * 33;
    int* const wq = W2 + (M2 ? (size_t)(c1 << 3) * NIN : 0); if (M2) for (int r = 0; r < 8; ++r) __builtin_prefetch(wq + r * NIN);
    const int rcl = MXC ? (int)ccls_t[c1] << 10 : 0; const U32 h2 = S2 ? Model::h32(m.c4 & 0xFFFFFF, 0xA2A2u) >> 16 : 0;
    U32 len = m.len; const int exb = len > 0 ? m.buf[m.ptr] + 256 : 0;
    const size_t nb0 = PB ? m.buf.size() : 0; const U32 kb = PB && nb0 >= 4 ? (U32)m.buf[nb0 - 4] * 0x01000193u : 0; U32* const MT = m.mtab.data();
    const int cin = DEC ? 0 : src[k];
    int c0 = 1;
    if (PF == 2) { __builtin_prefetch(arow + 33); __builtin_prefetch(arow + 33 + 32); }
    for (int bp = 0; bp < 8; ++bp) {
      if (PF == 1) { __builtin_prefetch(arow + (size_t)c0 * 33); __builtin_prefetch(arow + (size_t)c0 * 33 + 32); }
      if (PB && !ML4 && bp == 5 && len == 0 && nb0 >= 4) { const U32 hb = m.c4 << 8 | (U32)(c0 & 31) << 3; for (U32 j = 0; j < 8; ++j) { const U32 hm = Model::h32((hb | j) ^ kb, 0x5555u) >> 12; __builtin_prefetch(MT + (MC2 ? 2 * (size_t)hm : hm)); } }
      int mb = 0, xmt = 0, mctx = -1;
      if (len > 0) {
        if ((exb >> (8 - bp)) == c0) { int eb = (exb >> (7 - bp)) & 1; mctx = (len < 31 ? (int)len : 31) * 2 + eb; xmt = stretch(MP[mctx] >> 4); mb = len < 16 ? 1 : len < 32 ? 2 : 3; }
        else len = 0;
      }
      const int row = c0 | mb << 8 | rcl; int* const wp = W + (size_t)row * NIN;
      if (PW && bp < 7) { int* const wn = W + (size_t)((c0 << 1) | mb << 8 | rcl) * NIN; __builtin_prefetch(wn); __builtin_prefetch(wn + NIN); }
      if (ACC) { long long* a = acc + (size_t)row * 10; for (int i = 0; i < NW; ++i) a[i] += wp[i]; ++a[9]; }
      const int st0 = s1[c0], st1 = s2[c0], st2 = s3[c0], st3 = s4[c0], st4 = s5[c0], st5 = s6[c0], st6 = s7[c0];
      const int v0 = stretch(P0[st0] >> 4), v1 = stretch(P1[st1] >> 4), v2 = stretch(P2[st2] >> 4), v3 = stretch(P3[st3] >> 4), v4 = stretch(P4[st4] >> 4), v5 = stretch(P5[st5] >> 4), v6 = stretch(P6[st6] >> 4);
      const long long d = (long long)v0 * wp[0] + (long long)v1 * wp[1] + (long long)v2 * wp[2] + (long long)v3 * wp[3] + (long long)xmt * wp[4] + 256LL * wp[5] + (long long)v4 * wp[6] + (long long)v5 * wp[7] + (long long)v6 * wp[8];
      int* const wq2 = wq + (M2 ? bp * NIN : 0); long long d2 = 0;
      if (M2V == 1) d2 = (long long)v0 * wq2[0] + (long long)v1 * wq2[1] + (long long)v2 * wq2[2] + (long long)v3 * wq2[3] + (long long)xmt * wq2[4] + 256LL * wq2[5] + (long long)v4 * wq2[6] + (long long)v5 * wq2[7] + (long long)v6 * wq2[8];
      if (M2V == 2) d2 = (long long)v0 * wq2[0] + (long long)v1 * wq2[1] + (long long)v2 * wq2[2] + (long long)xmt * wq2[4] + 256LL * wq2[5];
      const int p1 = M2V == 1 ? squash((int)((d + d2) >> 16)) : squash((int)(d >> 16)); const int p2 = M2V == 2 ? squash((int)(d2 >> 16)) : 0; const int p = M2V == 2 ? squash((int)((d + d2) >> 17)) : p1;
      const int sv = stretch(p) + 2048; const int sa = SI ? sv : sv + 64; U16* const ap = arow + (size_t)c0 * 33 + (sa >> 7);   // nearest of the 33 points (SI: left of two)
      const int sw = SI ? (sv & 127) : 0; const int q1 = SI ? (int)(((U32)ap[0] * (U32)(128 - sw) + (U32)ap[1] * (U32)sw) >> 11) : ap[0] >> 4;
      U16* const ap2 = S2 ? A2 + (size_t)((h2 ^ (U32)(c0 * 0x2F)) & 0xFFFF) * 33 + (sa >> 7) : nullptr;
      int pf = S2 ? (p + q1 + 2 * (ap2[0] >> 4)) >> 2 : SW ? (p + 3 * q1) >> 2 : (p + q1) >> 1; pf = pf < 1 ? 1 : pf > 4095 ? 4095 : pf;
      const U32 xm = x1 + (U32)(((unsigned long long)(x2 - x1) * pf) >> 12);
      int y;
      if (DEC) y = x <= xm; else y = (cin >> (7 - bp)) & 1;
      if (y) x2 = xm; else x1 = xm + 1;
      const int t = y ? 65535 : 0;
      P0[st0] += (t - (int)P0[st0]) >> SMLO; P1[st1] += (t - (int)P1[st1]) >> SMLO; P2[st2] += (t - (int)P2[st2]) >> SMHI; P3[st3] += (t - (int)P3[st3]) >> SMHI; P4[st4] += (t - (int)P4[st4]) >> SMHI; P5[st5] += (t - (int)P5[st5]) >> SMHI; P6[st6] += (t - (int)P6[st6]) >> SMHI;
      s1[c0] = nex_t[st0][y]; s2[c0] = nex_t[st1][y]; s3[c0] = nex_t[st2][y]; s4[c0] = nex_t[st3][y]; s5[c0] = nex_t[st4][y]; s6[c0] = nex_t[st5][y]; s7[c0] = nex_t[st6][y];
      if (mctx >= 0) MP[mctx] += (t - (int)MP[mctx]) >> MPR;
      if (ADAPT || M2V == 1) {
        const int err = ((y << 12) - p1) * LRM;
        const int g0 = (v0 * err + 0x8000) >> 16, g1 = (v1 * err + 0x8000) >> 16, g2 = (v2 * err + 0x8000) >> 16, g3 = (v3 * err + 0x8000) >> 16, g4 = (xmt * err + 0x8000) >> 16;
        const int g5 = (256 * err + 0x8000) >> 16, g6 = (v4 * err + 0x8000) >> 16, g7 = (v5 * err + 0x8000) >> 16, g8 = (v6 * err + 0x8000) >> 16;
        if (ADAPT) { wp[0] += g0; wp[1] += g1; wp[2] += g2; wp[3] += g3; wp[4] += g4; wp[5] += g5; wp[6] += g6; wp[7] += g7; wp[8] += g8; }
        if (M2V == 1) { wq2[0] += g0; wq2[1] += g1; wq2[2] += g2; wq2[3] += g3; wq2[4] += g4; wq2[5] += g5; wq2[6] += g6; wq2[7] += g7; wq2[8] += g8; }
      }
      if (M2V == 2) { const int e2 = ((y << 12) - p2) * LRM;
        wq2[0] += (v0 * e2 + 0x8000) >> 16; wq2[1] += (v1 * e2 + 0x8000) >> 16; wq2[2] += (v2 * e2 + 0x8000) >> 16; wq2[4] += (xmt * e2 + 0x8000) >> 16; wq2[5] += (256 * e2 + 0x8000) >> 16; }
      if (SI) { ap[0] += ((t - (int)ap[0]) * (128 - sw)) >> SSR; ap[1] += ((t - (int)ap[1]) * sw) >> SSR; } else ap[0] += (t - (int)ap[0]) >> 6; if (S2) ap2[0] += (t - (int)ap2[0]) >> 6;
      if (PF == 2 && bp < 7) { U16* const nr = arow + (size_t)(c0 << 1) * 33; __builtin_prefetch(nr); __builtin_prefetch(nr + 32); __builtin_prefetch(nr + 33); __builtin_prefetch(nr + 65); }
      c0 = (c0 << 1) | y;
      if (DEC) { while ((x1 >> 24) == (x2 >> 24)) { x1 <<= 8; x2 = x2 << 8 | 0xffu; x = x << 8 | (U32)(ip < iend ? *ip++ : 0xff); } }
      else { for (U32 top = x1 >> 24; top == (x2 >> 24); top = x1 >> 24) { if (op < oend) *op++ = (U8)top; else ovf = true; x1 <<= 8; x2 = x2 << 8 | 0xffu; } }
    }
    if (DEC) dst[k] = (U8)c0;
    m.len = len; m.byte_end((U8)c0);
  }
  cd.x1 = x1; cd.x2 = x2; cd.x = x; cd.ip = ip; cd.op = op; if (!DEC) cd.ovf = cd.ovf || ovf; (void)oend;
}

// ---- rev 16b: x86 context as an 8th order, in its own model and bit loop; Model and code_bytes above are rev 15, unchanged ----
struct ModelX : Model {
  std::vector<U8> t8; U32 b8 = 0; SMap p8; X86 xs;   // b8 starts at 0 (as rev 16: its first base was set before the flag was on)
#ifndef REC
#define REC 1
#endif
  U8 wk = 0; SQL sq;                                   // rev 18: wk 1 = SQLite context in the 8th order; rev 28: wk 3 = record mode (constant outside regions)
  struct Reg { U32 s, l, st; }; std::vector<Reg> regs; size_t ri = 0;   // rev 28: record regions (positions in the coded stream)
  ModelX() : Model(), t8(1u << HB, 0) {}
  void byte_end_x(U8 c) { U32 cx; if (wk == 1) { sq.step(c); cx = sq.ctx(); } else if (wk == 0) { xs.step(c); cx = xs.ctx(); } else cx = 0x3C3C3C3Cu; byte_end(c);
    if (REC && !regs.empty()) { const U32 n = (U32)buf.size(); while (ri < regs.size() && n >= regs[ri].s + regs[ri].l) ++ri;
      if (ri < regs.size() && n >= regs[ri].s) { const U32 st = regs[ri].st, f = (n - regs[ri].s) % st, b1 = n >= st ? buf[n - st] : 0, b2 = n >= 2 * st ? buf[n - 2 * st] : 0;
        cx = h32(f | st << 8 | b1 << 16 | b2 << 24, 0x5EC0u + st); } } const U32 m = (1u << HB) - 1; b8 = (h32(cx, 0x8686u) << 8) & m; for (int l = 0; l < 4; ++l) __builtin_prefetch(&t8[b8 + 64 * l]); }
};
template <bool DEC, bool ADAPT, bool ACC>
__attribute__((noinline)) static void code_bytes_x86(ModelX& m, Coder& cd, const U8* src, U8* dst, long long n, long long* acc) {
  U8* const T1 = m.t1.data(); U8* const T2 = m.t2.data(); U8* const T3 = m.t3.data(); U8* const T4 = m.t4.data();
  U16* const P0 = m.sm[0].p; U16* const P1 = m.sm[1].p; U16* const P2 = m.sm[2].p; U16* const P3 = m.sm[3].p; U16* const P4 = m.sm[4].p; U8* const T5 = m.t5.data(); U16* const P5 = m.sm[5].p; U8* const T6 = m.t6.data(); U16* const P6 = m.sm[6].p; U8* const T7 = m.t7.data(); U16* const P7 = m.p8.p; U8* const T8 = m.t8.data();
  int* const W = m.w.data(); int* const W2 = m.w2.data(); U16* const A = m.a1.t.data(); U16* const A2 = m.a2.t.data(); U16* const MP = m.mp;
  U32 x1 = cd.x1, x2 = cd.x2, x = cd.x; const U8* ip = cd.ip; const U8* const iend = cd.iend; U8* op = cd.op; U8* const oend = cd.oend; bool ovf = false;
  for (long long k = 0; k < n; ++k) {
    const U32 c1 = m.c4 & 0xFF;
    U8* const s1 = T1 + (c1 << 8); U8* const s2 = T2 + m.b2; U8* const s3 = T3 + m.b3; U8* const s4 = T4 + m.b4; U8* const s5 = T5 + m.b5; U8* const s6 = T6 + m.b6; U8* const s7 = T7 + m.b7; U8* const s8 = T8 + m.b8;
    U16* const arow = A + (size_t)(c1 << 8) * 33;
    int* const wq = W2 + (M2 ? (size_t)(c1 << 3) * NIN : 0); if (M2) for (int r = 0; r < 8; ++r) __builtin_prefetch(wq + r * NIN);
    const int rcl = MXC ? (int)ccls_t[c1] << 10 : 0; const U32 h2 = S2 ? Model::h32(m.c4 & 0xFFFFFF, 0xA2A2u) >> 16 : 0;
    U32 len = m.len; const int exb = len > 0 ? m.buf[m.ptr] + 256 : 0;
    const size_t nb0 = PB ? m.buf.size() : 0; const U32 kb = PB && nb0 >= 4 ? (U32)m.buf[nb0 - 4] * 0x01000193u : 0; U32* const MT = m.mtab.data();
    const int cin = DEC ? 0 : src[k];
    int c0 = 1;
    if (PF == 2) { __builtin_prefetch(arow + 33); __builtin_prefetch(arow + 33 + 32); }
    for (int bp = 0; bp < 8; ++bp) {
      if (PF == 1) { __builtin_prefetch(arow + (size_t)c0 * 33); __builtin_prefetch(arow + (size_t)c0 * 33 + 32); }
      if (PB && !ML4 && bp == 5 && len == 0 && nb0 >= 4) { const U32 hb = m.c4 << 8 | (U32)(c0 & 31) << 3; for (U32 j = 0; j < 8; ++j) { const U32 hm = Model::h32((hb | j) ^ kb, 0x5555u) >> 12; __builtin_prefetch(MT + (MC2 ? 2 * (size_t)hm : hm)); } }
      int mb = 0, xmt = 0, mctx = -1;
      if (len > 0) {
        if ((exb >> (8 - bp)) == c0) { int eb = (exb >> (7 - bp)) & 1; mctx = (len < 31 ? (int)len : 31) * 2 + eb; xmt = stretch(MP[mctx] >> 4); mb = len < 16 ? 1 : len < 32 ? 2 : 3; }
        else len = 0;
      }
      const int row = c0 | mb << 8 | rcl; int* const wp = W + (size_t)row * NIN;
      if (PW && bp < 7) { int* const wn = W + (size_t)((c0 << 1) | mb << 8 | rcl) * NIN; __builtin_prefetch(wn); __builtin_prefetch(wn + NIN); }
      if (ACC) { long long* a = acc + (size_t)row * 11; for (int i = 0; i < NW + (true ? 1 : 0); ++i) a[i] += wp[i]; ++a[10]; }
      const int st0 = s1[c0], st1 = s2[c0], st2 = s3[c0], st3 = s4[c0], st4 = s5[c0], st5 = s6[c0], st6 = s7[c0], st7 = true ? s8[c0] : 0;
      const int v0 = stretch(P0[st0] >> 4), v1 = stretch(P1[st1] >> 4), v2 = stretch(P2[st2] >> 4), v3 = stretch(P3[st3] >> 4), v4 = stretch(P4[st4] >> 4), v5 = stretch(P5[st5] >> 4), v6 = stretch(P6[st6] >> 4), v7 = true ? stretch(P7[st7] >> 4) : 0;
      const long long d = (long long)v0 * wp[0] + (long long)v1 * wp[1] + (long long)v2 * wp[2] + (long long)v3 * wp[3] + (long long)xmt * wp[4] + 256LL * wp[5] + (long long)v4 * wp[6] + (long long)v5 * wp[7] + (long long)v6 * wp[8] + (true ? (long long)v7 * wp[9] : 0LL);
      int* const wq2 = wq + (M2 ? bp * NIN : 0); long long d2 = 0;
      if (M2V == 1) d2 = (long long)v0 * wq2[0] + (long long)v1 * wq2[1] + (long long)v2 * wq2[2] + (long long)v3 * wq2[3] + (long long)xmt * wq2[4] + 256LL * wq2[5] + (long long)v4 * wq2[6] + (long long)v5 * wq2[7] + (long long)v6 * wq2[8] + (long long)v7 * wq2[9];
      if (M2V == 2) d2 = (long long)v0 * wq2[0] + (long long)v1 * wq2[1] + (long long)v2 * wq2[2] + (long long)xmt * wq2[4] + 256LL * wq2[5];
      const int p1 = M2V == 1 ? squash((int)((d + d2) >> 16)) : squash((int)(d >> 16)); const int p2 = M2V == 2 ? squash((int)(d2 >> 16)) : 0; const int p = M2V == 2 ? squash((int)((d + d2) >> 17)) : p1;
      const int sv = stretch(p) + 2048; const int sa = SI ? sv : sv + 64; U16* const ap = arow + (size_t)c0 * 33 + (sa >> 7);   // nearest of the 33 points (SI: left of two)
      const int sw = SI ? (sv & 127) : 0; const int q1 = SI ? (int)(((U32)ap[0] * (U32)(128 - sw) + (U32)ap[1] * (U32)sw) >> 11) : ap[0] >> 4;
      U16* const ap2 = S2 ? A2 + (size_t)((h2 ^ (U32)(c0 * 0x2F)) & 0xFFFF) * 33 + (sa >> 7) : nullptr;
      int pf = S2 ? (p + q1 + 2 * (ap2[0] >> 4)) >> 2 : SW ? (p + 3 * q1) >> 2 : (p + q1) >> 1; pf = pf < 1 ? 1 : pf > 4095 ? 4095 : pf;
      const U32 xm = x1 + (U32)(((unsigned long long)(x2 - x1) * pf) >> 12);
      int y;
      if (DEC) y = x <= xm; else y = (cin >> (7 - bp)) & 1;
      if (y) x2 = xm; else x1 = xm + 1;
      const int t = y ? 65535 : 0;
      P0[st0] += (t - (int)P0[st0]) >> SMLO; P1[st1] += (t - (int)P1[st1]) >> SMLO; P2[st2] += (t - (int)P2[st2]) >> SMHI; P3[st3] += (t - (int)P3[st3]) >> SMHI; P4[st4] += (t - (int)P4[st4]) >> SMHI; P5[st5] += (t - (int)P5[st5]) >> SMHI; P6[st6] += (t - (int)P6[st6]) >> SMHI; if (true) P7[st7] += (t - (int)P7[st7]) >> SMHI;
      s1[c0] = nex_t[st0][y]; s2[c0] = nex_t[st1][y]; s3[c0] = nex_t[st2][y]; s4[c0] = nex_t[st3][y]; s5[c0] = nex_t[st4][y]; s6[c0] = nex_t[st5][y]; s7[c0] = nex_t[st6][y]; if (true) s8[c0] = nex_t[st7][y];
      if (mctx >= 0) MP[mctx] += (t - (int)MP[mctx]) >> MPR;
      if (ADAPT || M2V == 1) {
        const int err = ((y << 12) - p1) * LRM;
        const int g0 = (v0 * err + 0x8000) >> 16, g1 = (v1 * err + 0x8000) >> 16, g2 = (v2 * err + 0x8000) >> 16, g3 = (v3 * err + 0x8000) >> 16, g4 = (xmt * err + 0x8000) >> 16;
        const int g5 = (256 * err + 0x8000) >> 16, g6 = (v4 * err + 0x8000) >> 16, g7 = (v5 * err + 0x8000) >> 16, g8 = (v6 * err + 0x8000) >> 16, g9 = (v7 * err + 0x8000) >> 16;
        if (ADAPT) { wp[0] += g0; wp[1] += g1; wp[2] += g2; wp[3] += g3; wp[4] += g4; wp[5] += g5; wp[6] += g6; wp[7] += g7; wp[8] += g8; wp[9] += g9; }
        if (M2V == 1) { wq2[0] += g0; wq2[1] += g1; wq2[2] += g2; wq2[3] += g3; wq2[4] += g4; wq2[5] += g5; wq2[6] += g6; wq2[7] += g7; wq2[8] += g8; wq2[9] += g9; }
      }
      if (M2V == 2) { const int e2 = ((y << 12) - p2) * LRM;
        wq2[0] += (v0 * e2 + 0x8000) >> 16; wq2[1] += (v1 * e2 + 0x8000) >> 16; wq2[2] += (v2 * e2 + 0x8000) >> 16; wq2[4] += (xmt * e2 + 0x8000) >> 16; wq2[5] += (256 * e2 + 0x8000) >> 16; }
      if (SI) { ap[0] += ((t - (int)ap[0]) * (128 - sw)) >> SSR; ap[1] += ((t - (int)ap[1]) * sw) >> SSR; } else ap[0] += (t - (int)ap[0]) >> 6; if (S2) ap2[0] += (t - (int)ap2[0]) >> 6;
      if (PF == 2 && bp < 7) { U16* const nr = arow + (size_t)(c0 << 1) * 33; __builtin_prefetch(nr); __builtin_prefetch(nr + 32); __builtin_prefetch(nr + 33); __builtin_prefetch(nr + 65); }
      c0 = (c0 << 1) | y;
      if (DEC) { while ((x1 >> 24) == (x2 >> 24)) { x1 <<= 8; x2 = x2 << 8 | 0xffu; x = x << 8 | (U32)(ip < iend ? *ip++ : 0xff); } }
      else { for (U32 top = x1 >> 24; top == (x2 >> 24); top = x1 >> 24) { if (op < oend) *op++ = (U8)top; else ovf = true; x1 <<= 8; x2 = x2 << 8 | 0xffu; } }
    }
    if (DEC) dst[k] = (U8)c0;
    m.len = len; m.byte_end_x((U8)c0);
  }
  cd.x1 = x1; cd.x2 = x2; cd.x = x; cd.ip = ip; cd.op = op; if (!DEC) cd.ovf = cd.ovf || ovf; (void)oend;
}

// x86 E8/E9 filter: after a byte E8/E9 the next 4 bytes (LE) are a relative displacement; if it is in the signed 25-bit range it becomes
// (displacement + position) wrapped to that range (inverse: minus position). Values outside the range are left alone, so it is bijective.
#ifndef JCC
#define JCC 1
#endif
static void e8e9(U8* b, size_t n, bool fwd) {
  for (size_t i = 0; i + 5 <= n;) {
#if JCC
    if (b[i] == 0x0F && i + 6 <= n && (b[i + 1] & 0xF0) == 0x80) {   // rev 20: near Jcc rel32 at i+2..i+5
      U32 v = (U32)b[i + 2] | (U32)b[i + 3] << 8 | (U32)b[i + 4] << 16 | (U32)b[i + 5] << 24;
      const U32 top = v >> 24;
      if (top == 0 || top == 0xFF) {
        v = (fwd ? v + (U32)(i + 1) : v - (U32)(i + 1)) & 0x1FFFFFFu; if (v & 0x1000000u) v |= 0xFE000000u;
        b[i + 2] = (U8)v; b[i + 3] = (U8)(v >> 8); b[i + 4] = (U8)(v >> 16); b[i + 5] = (U8)(v >> 24);
      }
      i += 6; continue;
    }
#endif
    if ((b[i] & 0xFE) != 0xE8) { ++i; continue; }
    U32 v = (U32)b[i + 1] | (U32)b[i + 2] << 8 | (U32)b[i + 3] << 16 | (U32)b[i + 4] << 24;
    const U32 top = v >> 24;
    if (top == 0 || top == 0xFF) {
      v = (fwd ? v + (U32)i : v - (U32)i) & 0x1FFFFFFu; if (v & 0x1000000u) v |= 0xFE000000u;
      b[i + 1] = (U8)v; b[i + 2] = (U8)(v >> 8); b[i + 3] = (U8)(v >> 16); b[i + 4] = (U8)(v >> 24);
    }
    i += 5;
  }
}
#ifndef RIP
#define RIP 1
#endif
// rev 21: RIP-relative disp32 (ModRM mod=00 rm=101) -> absolute. The decoder's path never depends on displacement / immediate values,
// so the inverse (restore the field, then feed it) retraces the same path on any data.
static void rip_filter(U8* b, size_t n, bool fwd) {
  X86 x;
  for (size_t i = 0; i < n;) {
    x.step(b[i]); ++i;
    if (x.role == 5 && x.rem == 4 && x.pos == 0 && (x.modrm & 0xC7) == 0x05 && i + 4 <= n) {
      U32 v = (U32)b[i] | (U32)b[i + 1] << 8 | (U32)b[i + 2] << 16 | (U32)b[i + 3] << 24;
      if (fwd) for (int k = 0; k < 4; ++k) x.step(b[i + k]);   // the decoder sees the untransformed field
      v = fwd ? v + (U32)i : v - (U32)i;
      b[i] = (U8)v; b[i + 1] = (U8)(v >> 8); b[i + 2] = (U8)(v >> 16); b[i + 3] = (U8)(v >> 24);
      if (!fwd) for (int k = 0; k < 4; ++k) x.step(b[i + k]);
      i += 4;
    }
  }
}

// ---- word-dictionary transform (own code; byte level, outside the bit loop) ----
// Codes are byte values absent from the block (set U): the |U|-L2 smallest are 1-byte codes, the L2 largest lead 2-byte codes.
// Words = maximal runs of ASCII letters, length 2..32, case kept. B: dictionary from the block, in-band header. F: fixed list.
static inline bool is_letter(U8 c) { return (U8)((c | 32) - 'a') < 26; }
struct WordDict { std::vector<U8> U; int L2 = 0; std::vector<std::string> w1, w2; };
#ifndef DL2
#define DL2 1
#endif
#ifndef DORD
#define DORD 2
#endif
#ifndef HFC
#define HFC 1
#endif
static void dict_codes(const U8* b, size_t n, WordDict& d, int l2div = 4, int kfree = 0, int* esc = nullptr) {   // U and L2 for this block; L2 = free / l2div (rev 31: encoder trial)
  bool seen[256] = {false}; for (size_t i = 0; i < n; ++i) seen[b[i]] = true;
  if (kfree > 0 && esc) {   // rev 48: the kfree rarest present non-letter values (not '\n') join U; the next rarest is the escape byte
    size_t f[256] = {0}; for (size_t i = 0; i < n; ++i) ++f[b[i]];
    std::vector<int> c; for (int v = 0; v < 256; ++v) if (seen[v] && !is_letter((U8)v) && v != '\n') c.push_back(v);
    std::sort(c.begin(), c.end(), [&](int x, int y) { return f[x] != f[y] ? f[x] < f[y] : x < y; });
    if ((int)c.size() > kfree) { for (int k = 0; k < kfree; ++k) seen[c[k]] = false; *esc = c[kfree]; }
  }
  d.U.clear(); for (int c = 0; c < 256; ++c) if (!seen[c]) d.U.push_back((U8)c);
  d.L2 = d.U.size() >= 2 ? (int)std::min<size_t>(d.U.size() - 1, std::max<size_t>(1, d.U.size() / (size_t)l2div)) : 0;
}
template <class F> static void for_runs(const U8* b, size_t n, F f) {   // f(start, len) for every maximal letter run
  for (size_t i = 0; i < n;) { if (!is_letter(b[i])) { ++i; continue; } size_t j = i; while (j < n && is_letter(b[j])) ++j; f(i, j - i); i = j; }
}
static void rank_words(const U8* b, size_t n, size_t n1, size_t n2, std::vector<std::string>& w1, std::vector<std::string>& w2) {
  std::map<std::string, long long> cnt;
  for_runs(b, n, [&](size_t s, size_t l) { if (l >= 2 && l <= 32) ++cnt[std::string((const char*)b + s, l)]; });
  std::vector<std::pair<long long, std::string>> c1, c2;
  for (auto& kv : cnt) if (kv.second >= 4) c1.push_back({-(kv.second * (long long)(kv.first.size() - 1)), kv.first});
  std::sort(c1.begin(), c1.end());
  w1.clear(); w2.clear(); std::set<std::string> used;
  for (auto& e : c1) { if (w1.size() >= n1) break; w1.push_back(e.second); used.insert(e.second); }
  for (auto& kv : cnt) if (kv.second >= 4 && kv.first.size() >= 3 && !used.count(kv.first)) c2.push_back({-(kv.second * (long long)(kv.first.size() - 2)), kv.first});
  std::sort(c2.begin(), c2.end());
  for (auto& e : c2) { if (w2.size() >= n2) break; w2.push_back(e.second); }
  if (DORD == 1) { auto by = [&](const std::string& a, const std::string& b2) { const long long x = cnt[a], y = cnt[b2]; return x != y ? x > y : a < b2; };
                   std::sort(w1.begin(), w1.end(), by); std::sort(w2.begin(), w2.end(), by); }
  if (DORD == 2) { std::sort(w1.begin(), w1.end()); std::sort(w2.begin(), w2.end()); }
}
#ifdef DICT_FIXED
#include "dict_fixed.inc"   // FIXED_WORDS: '\n'-separated list, ranked by the same rule on old-DEV text_8m (not DEV-2)
static void fixed_words(size_t n1, size_t n2, std::vector<std::string>& w1, std::vector<std::string>& w2) {
  w1.clear(); w2.clear(); std::string s; for (const char* p = FIXED_WORDS; *p; ++p) {
    if (*p != '\n') { s += *p; continue; }
    if (w1.size() < n1) w1.push_back(s); else if (s.size() >= 3 && w2.size() < n2) w2.push_back(s);
    s.clear(); }
}
#endif
static void put_varint(std::vector<U8>& o, size_t v) { while (v >= 128) { o.push_back((U8)(v | 128)); v >>= 7; } o.push_back((U8)v); }
// rev 31.2: bounded read for archive headers (false on overrun or more than 9 groups)
static bool get_varint_b(const U8*& p, const U8* end, size_t& v) { v = 0; for (int s = 0; s < 63; s += 7) { if (p >= end) return false; const U8 c = *p++; v |= (size_t)(c & 127) << s; if (!(c & 128)) return true; } return false; }
static size_t get_varint(const U8*& p) { size_t v = 0; int s = 0; while (*p & 128) { v |= (size_t)(*p++ & 127) << s; s += 7; } v |= (size_t)*p++ << s; return v; }
// returns false if not applicable
static bool dict_encode(const std::vector<U8>& in, std::vector<U8>& out, int l2div = 4, int kfree = 0) {
  int E = -1; WordDict d; dict_codes(in.data(), in.size(), d, l2div, kfree, &E); if (d.L2 == 0) return false; if (kfree > 0 && E < 0) return false;
  bool inU[256] = {false}; for (U8 c : d.U) inU[c] = true; if (E >= 0) inU[E] = true;
  const size_t n1 = d.U.size() - d.L2, n2 = (size_t)d.L2 * 256;
#ifdef DICT_FIXED
  fixed_words(n1, n2, d.w1, d.w2);
#else
  rank_words(in.data(), in.size(), n1, n2, d.w1, d.w2);
#endif
  std::unordered_map<std::string, std::pair<U8, int>> code;   // word -> (first byte, second byte or -1)
  for (size_t k = 0; k < d.w1.size(); ++k) code[d.w1[k]] = {d.U[k], -1};
  for (size_t k = 0; k < d.w2.size(); ++k) code[d.w2[k]] = {d.U[n1 + k / 256], (int)(k % 256)};
  out.clear(); out.resize(32, 0); for (U8 c : d.U) out[c >> 3] |= (U8)(1 << (c & 7));
  if (E >= 0) { out.push_back(0); out.push_back((U8)E); }   // rev 48: L2 byte 0 = escape byte follows, then L2
  out.push_back((U8)d.L2);
#ifndef DICT_FIXED
  const bool fc = HFC && DORD == 2;
  put_varint(out, HFC ? (d.w1.size() << 1 | (size_t)fc) : d.w1.size()); put_varint(out, d.w2.size());
  for (const std::vector<std::string>* L : {&d.w1, &d.w2}) { std::string pv;
    for (auto& w : *L) { size_t k = 0; if (fc) { while (k < 255 && k < w.size() && k < pv.size() && w[k] == pv[k]) ++k; out.push_back((U8)k); }
      out.insert(out.end(), w.begin() + k, w.end()); out.push_back('\n'); pv = w; } }
#endif
  auto lit = [&](size_t a, size_t b2) { for (size_t q = a; q < b2; ++q) { if (E >= 0 && inU[in[q]]) out.push_back((U8)E); out.push_back(in[q]); } };
  size_t last = 0;
  for_runs(in.data(), in.size(), [&](size_t s, size_t l) {
    lit(last, s); last = s + l;
    auto it = l >= 2 && l <= 32 ? code.find(std::string((const char*)in.data() + s, l)) : code.end();
    if (it == code.end()) out.insert(out.end(), in.begin() + s, in.begin() + s + l);
    else { out.push_back(it->second.first); if (it->second.second >= 0) out.push_back((U8)it->second.second); }
  });
  lit(last, in.size());
  return true;
}
#ifndef CASEX
#define CASEX 1
#endif
// rev 22: case transform. Letter runs as in the dictionary (maximal ASCII letter runs); mixed-case runs stay as they are.
#ifndef CASEE
#define CASEE 1
#endif
static bool cap_encode_esc(const std::vector<U8>& in, std::vector<U8>& out) {   // rev 27: no free byte -> escape byte E
  size_t cnt[256] = {0}; for (U8 c : in) ++cnt[c];
  int E = -1; for (int c = 1; c < 256; ++c) if (!is_letter((U8)c) && (E < 0 || cnt[c] < cnt[E])) E = c;
  if (E < 0) return false;
  out.clear(); out.reserve(in.size() + in.size() / 8 + 3); out.push_back((U8)E); out.push_back((U8)E); out.push_back(0);
  size_t last = 0;
  auto lit = [&](size_t a, size_t b) { for (size_t i = a; i < b; ++i) { out.push_back(in[i]); if (in[i] == E) out.push_back(0); } };
  for_runs(in.data(), in.size(), [&](size_t s, size_t l) {
    lit(last, s); last = s + l;
    const U8* w = in.data() + s; bool allup = l >= 2, restlow = true;
    for (size_t k = 0; k < l; ++k) if (w[k] >= 'a') { allup = false; break; }
    for (size_t k = 1; k < l; ++k) if (w[k] < 'a') { restlow = false; break; }
    if (allup) { out.push_back((U8)E); out.push_back(2); for (size_t k = 0; k < l; ++k) out.push_back((U8)(w[k] | 32)); }
    else if (w[0] < 'a' && restlow) { out.push_back((U8)E); out.push_back(1); out.push_back((U8)(w[0] | 32)); out.insert(out.end(), w + 1, w + l); }
    else out.insert(out.end(), w, w + l);
  });
  lit(last, in.size());
  return true;
}
// ---- rev 49: re-wrap. Decoder rule at width W: at a space, if column + 1 + next word length > W (characters = UTF-8 lead bytes), write
// '\n'. Encoder: a '\n' where the rule breaks becomes ' '; a space where the rule would break becomes X ' ' (X absent from the block). ----
static inline size_t wr_len(const U8* b, size_t i, size_t n, int X) { size_t w = 0; while (i < n && b[i] != ' ' && b[i] != '\n' && (int)b[i] != X) { w += (b[i] & 0xC0) != 0x80; ++i; } return w; }
static bool wrap_choose(const std::vector<U8>& in, int& W, int& X, long long* gain = nullptr) {
  bool seen[256] = {false}; for (U8 c : in) seen[c] = true; X = -1; for (int c = 255; c >= 1; --c) if (!seen[c]) { X = c; break; } if (X < 0) return false;
  std::vector<long long> nl(256, 0), sp(256, 0); size_t col = 0; const size_t n = in.size();
  for (size_t i = 0; i < n; ++i) { const U8 c = in[i];
    if (c == ' ' || c == '\n') { const size_t s = std::min<size_t>(255, col + 1 + wr_len(in.data(), i + 1, n, -1)); (c == '\n' ? nl : sp)[s]++; col = c == '\n' ? 0 : col + 1; }
    else col += (c & 0xC0) != 0x80; }
  long long best = 0; W = 0;
  for (int w = 56; w <= 90; ++w) { long long rm = 0, es = 0; for (int s = w + 1; s < 256; ++s) { rm += nl[s]; es += sp[s]; } if (rm - 2 * es > best) { best = rm - 2 * es; W = w; } }
  if (gain) *gain = best; return W > 0;
}
static void wrap_encode(const std::vector<U8>& in, std::vector<U8>& out, int W, int X) {
  out.clear(); out.reserve(in.size() + in.size() / 64); size_t col = 0; const size_t n = in.size();
  for (size_t i = 0; i < n; ++i) { const U8 c = in[i];
    if (c == ' ' || c == '\n') { const bool brk = col + 1 + wr_len(in.data(), i + 1, n, -1) > (size_t)W;
      if (c == ' ') { if (brk) out.push_back((U8)X); out.push_back(' '); col += 1; } else { out.push_back(brk ? ' ' : '\n'); col = 0; } }
    else { out.push_back(c); col += (c & 0xC0) != 0x80; } }
}
static bool wrap_decode(const std::vector<U8>& in, std::vector<U8>& out, int W, int X) {
  out.clear(); out.reserve(in.size()); size_t col = 0, nbrk = 0, nesc = 0; const size_t n = in.size();
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace wrap_decode enter width %d nobreak %d\n", W, X);
  for (size_t i = 0; i < n; ++i) { const U8 c = in[i];
    if ((int)c == X) { if (i + 1 >= n || in[i + 1] != ' ') return false; out.push_back(' '); col += 1; ++i; ++nesc; }
    else if (c == ' ') { if (col + 1 + wr_len(in.data(), i + 1, n, X) > (size_t)W) { out.push_back('\n'); col = 0; ++nbrk; } else { out.push_back(' '); col += 1; } }
    else if (c == '\n') { out.push_back('\n'); col = 0; }
    else { out.push_back(c); col += (c & 0xC0) != 0x80; } }
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace wrap_decode breaks %zu nobreak_escapes %zu\n", nbrk, nesc);
  return true;
}
// ---- rev 52: XML closing tags. A streaming tag stack over the original text (same on both sides). ----
struct XTag {
  std::vector<std::string> st; std::string cur; bool in = false;
  static bool nc(U8 c, bool first) { return (U32)((c | 32) - 'a') < 26u || c == '_' || (!first && ((U32)(c - '0') < 10u || c == '.' || c == ':' || c == '-')); }
  void feed(U8 c) {
    if (c == '<') { in = true; cur.clear(); return; }
    if (!in) return;
    if (c == '>') { in = false; tag(); return; }
    if (cur.size() >= 256) { in = false; return; }
    cur.push_back((char)c);
  }
  void tag() {
    if (cur.empty() || cur[0] == '!' || cur[0] == '?') return;
    const bool cl = cur[0] == '/'; const size_t i = cl ? 1 : 0; size_t j = i; while (j < cur.size() && nc((U8)cur[j], j == i)) ++j; if (j == i) return;
    const std::string name = cur.substr(i, j - i);
    if (cl) { if (!st.empty() && st.back() == name) st.pop_back(); else for (size_t k = st.size(); k-- > 0;) if (st[k] == name) { st.resize(k); break; } return; }
    if (cur.back() == '/') return;
    st.push_back(name); if (st.size() > 256) st.erase(st.begin());
  }
};
static size_t xcl_encode(const std::vector<U8>& in, std::vector<U8>& out) {   // returns the number of closes replaced (0: no free byte)
  bool seen[256] = {false}; for (U8 c : in) seen[c] = true; int C = -1; for (int c = 255; c >= 1; --c) if (!seen[c]) { C = c; break; }
  out.clear(); if (C < 0) return 0; out.reserve(in.size() + 1); out.push_back((U8)C); XTag t; size_t nm = 0; const size_t n = in.size();
  for (size_t i = 0; i < n; ++i) {
    if (in[i] == '<' && i + 1 < n && in[i + 1] == '/' && !t.st.empty()) { const std::string& top = t.st.back(); const size_t L = top.size() + 3;
      if (i + L <= n && in[i + L - 1] == '>' && memcmp(in.data() + i + 2, top.data(), top.size()) == 0) { out.push_back((U8)C); for (size_t k = 0; k < L; ++k) t.feed(in[i + k]); i += L - 1; ++nm; continue; } }
    out.push_back(in[i]); t.feed(in[i]); }
  return nm;
}
static bool xcl_decode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (in.empty()) return false; const U8 C = in[0]; out.clear(); out.reserve(in.size() + in.size() / 4); XTag t; size_t nm = 0;
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace xcl_decode enter\n");
  for (size_t i = 1; i < in.size(); ++i) {
    if (in[i] == C) { if (t.st.empty()) return false; const std::string s = "</" + t.st.back() + ">"; for (char ch : s) { out.push_back((U8)ch); t.feed((U8)ch); } ++nm; }
    else { out.push_back(in[i]); t.feed(in[i]); } }
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace xcl_decode closes %zu\n", nm);
  return true;
}
// ---- rev 53: indentation. At a line start, the run of leading spaces k becomes S (k = previous non-blank indent), U (prev + u) or
// D (prev - u); otherwise the spaces stay. S, U, D, E = the four rarest non-alphanumeric, non-whitespace values; literal ones -> E + byte. ----
static size_t ind_encode(const std::vector<U8>& in, std::vector<U8>& out) {   // returns the number of coded lines
  size_t f[256] = {0}; for (U8 c : in) ++f[c]; std::vector<int> cd;
  for (int v = 0; v < 256; ++v) if (!(is_letter((U8)v) || (U32)(v - '0') < 10u || v == ' ' || v == '\t' || v == '\n')) cd.push_back(v);
  std::sort(cd.begin(), cd.end(), [&](int a, int b) { return f[a] != f[b] ? f[a] < f[b] : a < b; }); out.clear(); if (cd.size() < 4) return 0;
  const U8 S = (U8)cd[0], U = (U8)cd[1], D = (U8)cd[2], E = (U8)cd[3]; const size_t n = in.size();
  size_t hist[17] = {0}, pv = 0;
  for (size_t i = 0; i < n;) { size_t k = 0; while (i + k < n && in[i + k] == ' ') ++k; const bool blank = k == 0 && (i + k >= n || in[i + k] == '\n');
    if (!blank) { if (k > pv && k - pv <= 16) ++hist[k - pv]; pv = k; } while (i < n && in[i] != '\n') ++i; ++i; }
  int u = 4; for (int d = 1; d <= 16; ++d) if (hist[d] > hist[u]) u = d;
  out.reserve(n + 8); out.push_back(S); out.push_back(U); out.push_back(D); out.push_back(E); out.push_back((U8)u);
  size_t prev = 0, nc = 0; bool bol = true;
  for (size_t i = 0; i < n;) {
    if (bol) { bol = false; size_t k = 0; while (i + k < n && in[i + k] == ' ') ++k; const bool blank = k == 0 && (i + k >= n || in[i + k] == '\n');
      if (k > 0 && k <= 4096 && k == prev) { out.push_back(S); ++nc; } else if (k > 0 && k <= 4096 && k == prev + (size_t)u) { out.push_back(U); ++nc; }
      else if (k > 0 && prev >= (size_t)u && k == prev - (size_t)u) { out.push_back(D); ++nc; } else out.insert(out.end(), k, (U8)' ');
      i += k; if (!blank) prev = k; continue; }
    const U8 c = in[i++]; if (c == S || c == U || c == D || c == E) out.push_back(E); out.push_back(c); if (c == '\n') bol = true; }
  return nc;
}
static bool ind_decode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (in.size() < 5) return false; const U8 S = in[0], U = in[1], D = in[2], E = in[3]; const size_t u = in[4];
  if (u < 1 || u > 16 || S == U || S == D || S == E || U == D || U == E || D == E) return false;
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace ind_decode enter step %zu\n", u);
  out.clear(); out.reserve(in.size() + in.size() / 8); size_t prev = 0, nc = 0; bool bol = true; const size_t n = in.size();
  for (size_t i = 5; i < n;) {
    if (bol) { bol = false; size_t k = 0;
      if (in[i] == S || in[i] == U || in[i] == D) { if (in[i] == D && prev < u) return false; k = in[i] == S ? prev : in[i] == U ? prev + u : prev - u; if (k == 0 || k > 4096) return false; out.insert(out.end(), k, (U8)' '); ++i; ++nc; }
      else while (i < n && in[i] == ' ') { out.push_back(' '); ++k; ++i; }
      const bool blank = k == 0 && (i >= n || in[i] == '\n'); if (!blank) prev = k; continue; }
    U8 c = in[i++]; if (c == E) { if (i >= n) return false; c = in[i++]; if (c != S && c != U && c != D && c != E) return false; out.push_back(c); continue; }
    if (c == S || c == U || c == D) return false; out.push_back(c); if (c == '\n') bol = true; }
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace ind_decode lines %zu\n", nc);
  return true;
}
static bool cap_encode(const std::vector<U8>& in, std::vector<U8>& out) {
  bool seen[256] = {false}; for (U8 c : in) seen[c] = true;
  int M = -1; for (int c = 1; c < 256 && M < 0; ++c) if (!seen[c] && !is_letter((U8)c)) M = c;
  if (M < 0) return CASEE ? cap_encode_esc(in, out) : false;
  out.clear(); out.reserve(in.size() + in.size() / 8 + 1); out.push_back((U8)M);
  size_t last = 0;
  for_runs(in.data(), in.size(), [&](size_t s, size_t l) {
    out.insert(out.end(), in.begin() + last, in.begin() + s); last = s + l;
    const U8* w = in.data() + s; bool allup = l >= 2, restlow = true;
    for (size_t k = 0; k < l; ++k) if (w[k] >= 'a') { allup = false; break; }
    for (size_t k = 1; k < l; ++k) if (w[k] < 'a') { restlow = false; break; }
    if (allup) { out.push_back((U8)M); out.push_back((U8)M); for (size_t k = 0; k < l; ++k) out.push_back((U8)(w[k] | 32)); }
    else if (w[0] < 'a' && restlow) { out.push_back((U8)M); out.push_back((U8)(w[0] | 32)); out.insert(out.end(), w + 1, w + l); }
    else out.insert(out.end(), w, w + l);
  });
  out.insert(out.end(), in.begin() + last, in.end());
  return true;
}
static bool cap_decode_esc(const std::vector<U8>& in, std::vector<U8>& out) {
  const U8 E = in[0]; const size_t n = in.size(); out.clear(); out.reserve(n);
  for (size_t i = 3; i < n;) {
    if (in[i] != E) { out.push_back(in[i++]); continue; }
    if (i + 1 >= n) return false; const U8 k = in[i + 1]; i += 2;
    if (k == 0) { out.push_back(E); continue; }
    if (i >= n || !is_letter(in[i])) return false;
    if (k == 1) out.push_back((U8)(in[i++] & 0xDF));
    else if (k == 2) { while (i < n && is_letter(in[i])) out.push_back((U8)(in[i++] & 0xDF)); }
    else return false;
  }
  return true;
}
static bool cap_decode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (in.empty()) return false;
  if (in.size() >= 3 && in[1] == in[0] && in[2] == 0) return cap_decode_esc(in, out);
  const U8 M = in[0]; const size_t n = in.size(); out.clear(); out.reserve(n);
  for (size_t i = 1; i < n;) {
    if (in[i] != M) { out.push_back(in[i++]); continue; }
    if (i + 1 < n && in[i + 1] == M) { i += 2; if (i >= n || !is_letter(in[i])) return false; while (i < n && is_letter(in[i])) out.push_back((U8)(in[i++] & 0xDF)); }
    else { ++i; if (i >= n || !is_letter(in[i])) return false; out.push_back((U8)(in[i++] & 0xDF)); }
  }
  return true;
}
#ifndef CRLF
#define CRLF 1
#endif
// rev 26: true if every LF is preceded by CR, every CR is followed by LF, and there is at least one CRLF
static bool pure_crlf(const std::vector<U8>& b) {
  size_t k = 0; for (size_t i = 0; i < b.size(); ++i) { if (b[i] == '\r') { if (i + 1 >= b.size() || b[i + 1] != '\n') return false; ++k; } else if (b[i] == '\n' && (i == 0 || b[i - 1] != '\r')) return false; }
  return k > 0;
}
static bool dict_decode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (in.size() < 33) return false;
  WordDict d; for (int c = 0; c < 256; ++c) if (in[c >> 3] >> (c & 7) & 1) d.U.push_back((U8)c);
  d.L2 = in[32]; const U8* p = in.data() + 33; const U8* end = in.data() + in.size(); int E = -1;
  if (d.L2 == 0) { if (in.size() < 35) return false; E = in[33]; d.L2 = in[34]; p += 2; if (in[E >> 3] >> (E & 7) & 1) return false; }   // rev 48: escape byte
  if (d.L2 < 1 || (size_t)d.L2 > d.U.size()) return false;
  const size_t n1 = d.U.size() - d.L2, n2 = (size_t)d.L2 * 256;
#ifdef DICT_FIXED
  fixed_words(n1, n2, d.w1, d.w2);
#else
  size_t k1v = 0, k2 = 0; if (!get_varint_b(p, end, k1v) || !get_varint_b(p, end, k2)) return false;
  const bool fc = HFC && (k1v & 1); const size_t k1 = HFC ? k1v >> 1 : k1v; if (k1 > n1 || k2 > n2) return false;
  auto rd = [&](std::vector<std::string>& v, size_t k) { std::string pv; for (size_t i = 0; i < k; ++i) { size_t pre = 0; if (fc) { if (p >= end) return false; pre = *p++; if (pre > pv.size()) pre = pv.size(); }
      const U8* s = p; while (p < end && *p != '\n') ++p; if (p >= end) return false; if (pre + (size_t)(p - s) > 32) return false;   // words are 2..32 bytes
      std::string w = pv.substr(0, pre) + std::string((const char*)s, p - s); v.push_back(w); pv = w; ++p; } return true; };
  if (!rd(d.w1, k1) || !rd(d.w2, k2)) return false;
#endif
  int idx[256]; for (int c = 0; c < 256; ++c) idx[c] = -1; for (size_t k = 0; k < d.U.size(); ++k) idx[d.U[k]] = (int)k;
  size_t nesc = 0, ncode = 0;
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace dict_decode enter escape %d\n", E);
  out.clear();
  while (p < end) {
    const U8 c = *p++;
    if ((int)c == E) { if (p >= end) return false; out.push_back(*p++); ++nesc; continue; }
    const int k = idx[c];
    if (k < 0) { out.push_back(c); continue; }
    const std::string* w;
    if ((size_t)k < n1) { if ((size_t)k >= d.w1.size()) return false; w = &d.w1[k]; }
    else { if (p >= end) return false; const size_t j = (size_t)(k - n1) * 256 + *p++; if (j >= d.w2.size()) return false; w = &d.w2[j]; }
    out.insert(out.end(), w->begin(), w->end()); ++ncode;
  }
  if (getenv("EVF_TRACE")) fprintf(stderr, "trace dict_decode escape %d literals %zu codes %zu\n", E, nesc, ncode);
  return true;
}


// ---- probe 1: escape codes for the dictionary (work when no byte value is free). Compile keys:
// DX_SCHEME 0 = absent-byte codes only (= rev 13); 1 = escape + 1 index byte (<= 255 words); 2 = escape + 2 index bytes (<= 65,280);
//           3 = escape + mixed (index byte < 224: 1 byte, 224..254: + 1 more byte; <= 8,160 words). Index byte 255 = literal escape byte.
// DX_DMAX = dictionary size cap; DX_THR = minimum count of a word; DX_HYB 1 = absent-byte codes when >= 2 values are free, escape
// codes otherwise; 0 = escape codes always.
#ifndef DX_SCHEME
#define DX_SCHEME 3
#endif
#ifndef DX_DMAX
#define DX_DMAX 8192
#endif
#ifndef DX_THR
#define DX_THR 16
#endif
#ifndef DX_HYB
#define DX_HYB 1
#endif
static bool esc_encode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (DX_SCHEME == 0) return false;
  size_t freq[256] = {0}; for (U8 c : in) ++freq[c];
  int e = 0; for (int c = 1; c < 256; ++c) if (freq[c] < freq[e]) e = c;
  const size_t cap = DX_SCHEME == 1 ? 255 : DX_SCHEME == 2 ? 65280 : 8160, n = std::min<size_t>(cap, DX_DMAX), n1 = DX_SCHEME == 3 ? std::min<size_t>(224, n) : 0;
  std::map<std::string, long long> cnt;
  for_runs(in.data(), in.size(), [&](size_t st, size_t l) { if (l >= 2 && l <= 32) ++cnt[std::string((const char*)in.data() + st, l)]; });
  std::vector<std::pair<long long, std::string>> c1, c2;
  for (auto& kv : cnt) if (kv.second >= DX_THR) {
    const long long l = (long long)kv.first.size();
    if (kv.second * (l - 2) > 0) c1.push_back({-(kv.second * (l - 2)), kv.first});
    if (kv.second * (l - 3) > 0) c2.push_back({-(kv.second * (l - 3)), kv.first});
  }
  std::sort(c1.begin(), c1.end()); std::sort(c2.begin(), c2.end());
  std::vector<std::string> w; std::set<std::string> used;
  if (DX_SCHEME == 1) { for (auto& x : c1) { if (w.size() >= n) break; w.push_back(x.second); } }
  else if (DX_SCHEME == 2) { for (auto& x : c2) { if (w.size() >= n) break; w.push_back(x.second); } }
  else { for (auto& x : c1) { if (w.size() >= n1) break; w.push_back(x.second); used.insert(x.second); }
         for (auto& x : c2) { if (w.size() >= n) break; if (!used.count(x.second)) w.push_back(x.second); } }
  if (w.empty()) return false;
  std::unordered_map<std::string, size_t> idx; for (size_t k = 0; k < w.size(); ++k) idx[w[k]] = k;
  out.clear(); out.push_back((U8)DX_SCHEME); out.push_back((U8)e); put_varint(out, w.size());
  for (auto& x : w) { out.insert(out.end(), x.begin(), x.end()); out.push_back('\n'); }
  auto raw = [&](U8 c) { out.push_back(c); if (c == e) out.push_back(255); };
  auto code = [&](size_t k) {
    out.push_back((U8)e);
    if (DX_SCHEME == 1) out.push_back((U8)k);
    else if (DX_SCHEME == 2) { out.push_back((U8)(k >> 8)); out.push_back((U8)k); }
    else if (k < 224) out.push_back((U8)k); else { out.push_back((U8)(224 + (k - 224) / 256)); out.push_back((U8)((k - 224) % 256)); } };
  size_t last = 0;
  for_runs(in.data(), in.size(), [&](size_t st, size_t l) {
    for (size_t i = last; i < st; ++i) raw(in[i]); last = st + l;
    auto it = l >= 2 && l <= 32 ? idx.find(std::string((const char*)in.data() + st, l)) : idx.end();
    if (it == idx.end()) { for (size_t i = st; i < st + l; ++i) raw(in[i]); } else code(it->second); });
  for (size_t i = last; i < in.size(); ++i) raw(in[i]);
  return true;
}
static bool esc_decode(const std::vector<U8>& in, std::vector<U8>& out) {
  if (in.size() < 3) return false;
  const int sch = in[0], e = in[1]; const U8* p = in.data() + 2; const U8* end = in.data() + in.size();
  if (sch < 1 || sch > 3) return false;
  size_t k = 0; if (!get_varint_b(p, end, k) || k > (size_t)(end - p)) return false; std::vector<std::string> w;
  for (size_t i = 0; i < k; ++i) { const U8* st = p; while (p < end && *p != '\n') ++p; if (p >= end || p - st > 32) return false; w.emplace_back((const char*)st, p - st); ++p; }
  out.clear();
  while (p < end) {
    const U8 c = *p++; if (c != e) { out.push_back(c); continue; }
    if (p >= end) return false; const U8 b = *p++;
    if (b == 255) { out.push_back((U8)e); continue; }
    size_t j;
    if (sch == 1) j = b;
    else if (sch == 2) { if (p >= end) return false; j = (size_t)b * 256 + *p++; }
    else if (b < 224) j = b; else { if (p >= end) return false; j = 224 + (size_t)(b - 224) * 256 + *p++; }
    if (j >= w.size()) return false; out.insert(out.end(), w[j].begin(), w[j].end());
  }
  return true;
}

// rev 28: record regions: 4 KiB windows whose dominant stride s (share of bytes equal to the byte s earlier) is >= 30 % and >= 8 points
// above every stride that does not divide s; adjacent windows with the same stride merge.
static void find_regions(const std::vector<U8>& d, std::vector<ModelX::Reg>& out) {
  out.clear(); const size_t W = 4096, n = d.size(); static const U32 S[4] = {8, 16, 24, 32};
  for (size_t w0 = W; w0 + W <= n; w0 += W) {
    U32 eq[4]; for (int k = 0; k < 4; ++k) { U32 e = 0; const U32 st = S[k]; for (size_t i = w0; i < w0 + W; ++i) e += d[i] == d[i - st]; eq[k] = e; }
    int b = 0; for (int k = 1; k < 4; ++k) if (eq[k] > eq[b]) b = k;
    U32 oth = 0; for (int k = 0; k < 4; ++k) if (k != b && S[b] % S[k] != 0 && eq[k] > oth) oth = eq[k];
    if (eq[b] * 100 < 30 * W || (eq[b] - oth) * 100 < 8 * W || eq[b] < oth) continue;
    if (!out.empty() && out.back().st == S[b] && out.back().s + out.back().l == w0) out.back().l += (U32)W; else out.push_back({(U32)w0, (U32)W, S[b]});
  }
}
static void put_regions(std::vector<U8>& o, const std::vector<ModelX::Reg>& r) { put_varint(o, r.size()); U32 last = 0; for (auto& x : r) { put_varint(o, x.s - last); put_varint(o, x.l); put_varint(o, x.st); last = x.s + x.l; } }
static std::vector<U8> read_all(const char* fn) {
  std::vector<U8> v; FILE* f = fopen(fn, "rb"); if (!f) return v;
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); v.resize(sz > 0 ? (size_t)sz : 0);
  if (sz > 0 && fread(v.data(), 1, v.size(), f) != v.size()) v.clear();
  fclose(f); return v;
}
int main(int argc, char** argv) {
  init_tables();
  if (argc != 4 || (argv[1][0] != 'c' && argv[1][0] != 'd')) { fprintf(stderr, "usage: evolve_fast c|d <in> <out>\n"); return 1; }
  std::vector<U8> in = read_all(argv[2]); FILE* out = fopen(argv[3], "wb"); if (!out) return 2;
  // format: n (8 B) | mode (1 B: bit 0 W1, bit 1 E8/E9, bit 2 dictionary, bit 3 escape dictionary, bit 4 x86 context) | bit 2: coded
  //         length m (8 B) | mode bit 0: 128-byte map of used rows + 9 (10 with bit 4) int16 (weight / 16, LE) per used row | coded data
  if (argv[1][0] == 'c') {
    const long long n = (long long)in.size();
    bool crlf = false;
    if (CRLF && pure_crlf(in)) { std::vector<U8> s2; s2.reserve(in.size()); for (U8 c : in) if (c != '\r') s2.push_back(c); in.swap(s2); crlf = true; }
    const char* force = getenv("EVF_MODE");        // test switch: "0" / "1" forces the mixer mode
    const char* forcet = getenv("EVF_TRANSFORM");  // test switch: "0" plain, "1" E8/E9, "2" dictionary, "3" E8/E9 + x86 context
    auto adaptive = [&](const std::vector<U8>& src, std::vector<long long>& acc, int xc, const std::vector<ModelX::Reg>* rg = nullptr) {   // xc: 0 none, 1 x86 context, 2 SQLite context, 3 record mode; regions in arg rg
      const long long m = (long long)src.size();
      for (int pass = 0; ; ++pass) {   // rev 31.1: second pass only if the first buffer overflowed
      const size_t cap = pass == 0 ? (size_t)m + (size_t)m / 4 + 64 : (size_t)m * 12 + 64;
      std::vector<U8> o(cap); Coder c0; c0.op = o.data(); c0.oend = o.data() + cap - 8;
      if (xc) { ModelX* m0 = new ModelX(); m0->wk = xc == 2 ? 1 : xc == 3 ? 3 : 0; if (rg) m0->regs = *rg; m0->init_len(m); acc.assign((size_t)NROWS * 11, 0); code_bytes_x86<false, true, true>(*m0, c0, src.data(), nullptr, m, acc.data()); delete m0; }
      else { Model* m0 = new Model(); m0->init_len(m); acc.assign((size_t)NROWS * 10, 0); code_bytes<false, true, true>(*m0, c0, src.data(), nullptr, m, acc.data()); delete m0; }
      if (c0.ovf && pass == 0) continue;
      *c0.op++ = (U8)(c0.x1 >> 24); *c0.op++ = 255; *c0.op++ = 255; *c0.op++ = 255; o.resize((size_t)(c0.op - o.data())); return o; } };
    int wW = 0, wX = -1; long long wgain = 0; std::vector<U8> wrin; const bool wok = WRP && wrap_choose(in, wW, wX, &wgain); if (wok) wrap_encode(in, wrin, wW, wX); bool wflag[5] = {false, false, false, false, false}, xflag[5] = {false, false, false, false, false}, iflag[5] = {false, false, false, false, false};   // rev 49
    if (getenv("EVF_TRACE") && WRP) fprintf(stderr, "trace wrap width %d nobreak %d gain %lld\n", wok ? wW : 0, wX, wgain);
    std::vector<U8> best_src, best_o; std::vector<long long> best_acc; int best_t = -1; size_t sz[5] = {0, 0, 0, 0, 0}; int esc_kind = 0, best_esc = 0; bool e8_changed = false;
    for (int t = 0; t < (CASEX ? 5 : 4); ++t) {
      if (forcet && forcet[0] - '0' != t) continue;
      std::vector<U8> src;
      if (t == 0) src = in;
      else if (t == 1 || t == 3) { src = in; e8e9(src.data(), src.size(), true); if (RIP) rip_filter(src.data(), src.size(), true); if (t == 1) e8_changed = src != in; else if (!e8_changed && !forcet) continue; }   // x86 context only where E8/E9 found calls
      else if (t == 2 || t == 4) { bool ok = false, use_esc = false; esc_kind = 0; std::vector<U8> cin; if (t == 4 && !cap_encode(in, cin)) continue; const std::vector<U8>& din = t == 4 ? cin : in;
        if (DL2 && DX_HYB) {   // rev 31: try three lead-byte shares, keep the smallest coded size
          size_t bsz = 0; std::vector<U8> bsrc; int bdiv = 4, bkf = 0;
          for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(din, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
            if (bsrc.empty() || z < bsz) { bsz = z; bsrc.swap(s2); bdiv = dv; bkf = kf; } } }
          if (DRF && !bsrc.empty() && bkf > 0) { std::vector<U8> s3; std::vector<long long> a3; if (esc_encode(din, s3) && adaptive(s3, a3, 0).size() < bsz) { bsrc.clear(); use_esc = true; } }   // rev 48: freed codes vs escape dictionary
          if (WRP && wok && !bsrc.empty()) {   // rev 49: the same dictionary search on the re-wrapped block; kept if smaller
            std::vector<U8> cw; const std::vector<U8>* dw = &wrin; if (t == 4) dw = cap_encode(wrin, cw) ? &cw : nullptr;
            if (dw) for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(*dw, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
              if (z < bsz) { bsz = z; bsrc.swap(s2); bdiv = dv; bkf = kf; wflag[t] = true; } } }
            if (getenv("EVF_TRACE")) fprintf(stderr, "trace wrap t %d chosen %d\n", t, (int)wflag[t]);
          }
          if (XCL && !bsrc.empty()) {   // rev 52: closing-tag transform on the chosen base, the same dictionary search, kept if smaller
            std::vector<U8> xin; const size_t nm = xcl_encode(wflag[t] ? wrin : in, xin); const char* forcex = getenv("EVF_XCL");   // test switch: "1" forces
            if (nm >= 100 || (forcex && forcex[0] == '1' && nm > 0)) { std::vector<U8> cx; const std::vector<U8>* dx = &xin; if (t == 4) dx = cap_encode(xin, cx) ? &cx : nullptr;
              if (dx) for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(*dx, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
                if (z < bsz || (forcex && forcex[0] == '1' && !xflag[t])) { bsz = z; bsrc.swap(s2); bdiv = dv; bkf = kf; xflag[t] = true; } } } }
            if (getenv("EVF_TRACE")) fprintf(stderr, "trace xcl t %d closes %zu chosen %d\n", t, nm, (int)xflag[t]);
          }
          if (IND && !bsrc.empty()) {   // rev 53: indentation transform on the chosen base, the same dictionary search, kept if smaller
            std::vector<U8> b1; if (xflag[t]) xcl_encode(wflag[t] ? wrin : in, b1); else b1 = wflag[t] ? wrin : in;
            std::vector<U8> iin; const size_t nc = ind_encode(b1, iin); const char* forcei = getenv("EVF_IND");   // test switch: "1" forces
            if (nc >= 1000 || (forcei && forcei[0] == '1' && nc > 0)) { std::vector<U8> ci; const std::vector<U8>* di = &iin; if (t == 4) di = cap_encode(iin, ci) ? &ci : nullptr;
              if (di) for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(*di, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
                if (z < bsz || (forcei && forcei[0] == '1' && !iflag[t])) { bsz = z; bsrc.swap(s2); bdiv = dv; bkf = kf; iflag[t] = true; } } } }
            if (getenv("EVF_TRACE")) fprintf(stderr, "trace ind t %d lines %zu chosen %d\n", t, nc, (int)iflag[t]);
          }
          if (getenv("EVF_TRACE")) fprintf(stderr, "trace dict_encode t %d freed %d %s\n", t, bsrc.empty() ? -1 : bkf, use_esc ? "escape-dictionary-smaller" : bsrc.empty() ? "no-absent-byte-dictionary" : "absent-byte-dictionary");
          if (!bsrc.empty()) { src.swap(bsrc); ok = true; (void)bdiv; }
        }
        if (ok) ; else if (DX_HYB && !use_esc && dict_encode(din, src)) ok = true; else if (esc_encode(din, src)) { ok = true; esc_kind = 1; } else if (!DX_HYB && DX_SCHEME == 0 && dict_encode(din, src)) ok = true;
        if (!ok) continue; }
      std::vector<long long> acc; std::vector<U8> o = adaptive(src, acc, t == 3); sz[t] = o.size() + 9 + (t == 2 || t == 4 ? 8 : 0);
      if (t == 3 && !forcet && !(sz[1] > 0 && sz[3] * 100 <= sz[1] * 99)) continue;   // x86 flag only if >= 1 % smaller than the E8/E9 variant
      if (best_t < 0 || sz[t] < sz[best_t]) { best_t = t; best_src.swap(src); best_o.swap(o); best_acc.swap(acc); best_esc = (t == 2 || t == 4) ? esc_kind : 0; }
    }
    if (best_t < 0) return 4;
    // rev 18: SQLite context on the untransformed block, kept only if >= 1 % smaller than the best variant (EVF_SQL "1" forces, "0" forbids)
    const char* forceq = getenv("EVF_SQL"); bool qc = false; size_t szq = 0;
    if (!(forceq && forceq[0] == '0') && !(forcet && !(forceq && forceq[0] == '1'))) {
      std::vector<long long> acc; std::vector<U8> o = adaptive(in, acc, 2); szq = o.size() + 9;
      if ((forceq && forceq[0] == '1') || szq * 100 <= sz[best_t] * 99) { qc = true; best_t = 0; best_esc = 0; best_src = in; best_o.swap(o); best_acc.swap(acc); }
    }
    // rev 28: record regions on the coded stream; x86 blocks keep them if smaller, other blocks switch to record mode if >= 1 % smaller
    std::vector<ModelX::Reg> regs; bool rc = false; const char* forcer = getenv("EVF_REC");
    if (REC && !qc && !(forcer && forcer[0] == '0')) {
      find_regions(best_src, regs);
      if (!regs.empty()) {
        std::vector<long long> acc; std::vector<U8> o = adaptive(best_src, acc, best_t == 3 ? 1 : 3, &regs);
        const size_t szr = o.size() + 9 + (best_t == 2 || best_t == 4 || crlf ? 8 : 0);
        const bool keep = (forcer && forcer[0] == '1') || (best_t == 3 ? szr < sz[best_t] : szr * 100 <= sz[best_t] * 99);
        if (keep) { best_o.swap(o); best_acc.swap(acc); rc = best_t != 3; } else regs.clear();
      }
    }
    bool s7m = false;   // rev 51: re-wrapped dictionary block — slot 7 replaced, kept if smaller
    const char* forces7 = getenv("EVF_SLOT7");   // test switch: "1" forces, "0" forbids
    if (RC && (best_t == 2 || best_t == 4) && wflag[best_t] && !qc && !rc && !(forces7 && forces7[0] == '0')) { g_s7 = 1; std::vector<long long> acc; std::vector<U8> o = adaptive(best_src, acc, 0); g_s7 = 0;
      if ((forces7 && forces7[0] == '1') || o.size() < best_o.size()) { s7m = true; best_o.swap(o); best_acc.swap(acc); }
      if (getenv("EVF_TRACE")) fprintf(stderr, "trace slot7 chosen %d\n", (int)s7m); }
    std::vector<U8> rgh; if (REC && (best_t == 3 || rc)) put_regions(rgh, regs);
    const long long m = (long long)best_src.size(); const bool xc = best_t == 3 || qc || rc; const int nw = NW + (xc ? 1 : 0);
    std::vector<U8> o1;
    if (!force || force[0] == '1') {
      g_s7 = s7m; Model* mm = xc ? new ModelX() : new Model(); g_s7 = 0; Coder cd; mm->init_len(m); const int as = xc ? 11 : 10; if (qc) static_cast<ModelX*>(mm)->wk = 1; if (rc) static_cast<ModelX*>(mm)->wk = 3; if (xc && !qc) static_cast<ModelX*>(mm)->regs = regs;
      o1.assign(NROWS / 8, 0);
      for (int r = 0; r < NROWS; ++r) {
        const long long* a = &best_acc[(size_t)r * as]; if (a[as - 1] == 0) continue;
        o1[r >> 3] |= (U8)(1 << (r & 7));
        for (int i = 0; i < nw; ++i) {
          const long long u = a[as - 1]; long long mean = a[i] >= 0 ? (a[i] + u / 2) / u : -((-a[i] + u / 2) / u);
          long long q = mean >= 0 ? (mean + 8) / 16 : -((-mean + 8) / 16); q = q > 32767 ? 32767 : q < -32768 ? -32768 : q;
          const int16_t qs = (int16_t)q; o1.push_back((U8)(qs & 0xff)); o1.push_back((U8)((qs >> 8) & 0xff));
          mm->w[(size_t)r * NIN + i] = (int)qs * 16;
        }
      }
      const size_t h = o1.size(); o1.resize(h + (size_t)m + (size_t)m / 4 + 64); cd.op = o1.data() + h; cd.oend = o1.data() + o1.size() - 8;
      if (xc) code_bytes_x86<false, false, false>(*static_cast<ModelX*>(mm), cd, best_src.data(), nullptr, m, nullptr); else code_bytes<false, false, false>(*mm, cd, best_src.data(), nullptr, m, nullptr);
      *cd.op++ = (U8)(cd.x1 >> 24); *cd.op++ = 255; *cd.op++ = 255; *cd.op++ = 255; o1.resize((size_t)(cd.op - o1.data())); if (xc) delete static_cast<ModelX*>(mm); else delete mm;
      if (cd.ovf) { if (force && force[0] == '1') return 6; o1.clear(); }   // rev 31.1: an overflowing W1 pass is not chosen
    }
    const int mode = force ? force[0] - '0' : (!o1.empty() && o1.size() < best_o.size() ? 1 : 0);
    const std::vector<U8>& o = mode ? o1 : best_o; const U8 mb = (U8)(mode | (best_t == 1 || best_t == 3) << 1 | (best_t == 2 || best_t == 4) << 2 | best_esc << 3 | (int)(best_t == 3 || rc) << 4 | (int)(qc || rc) << 5 | (int)(best_t == 4) << 6 | (int)crlf << 7);
    fwrite(&n, 8, 1, out); fwrite(&mb, 1, 1, out); const long long mw = m | ((best_t == 2 || best_t == 4) && wflag[best_t] ? (1LL << 62) | (long long)wW << 48 | (long long)wX << 40 | (s7m ? 1LL << 61 : 0LL) : 0LL) | ((best_t == 2 || best_t == 4) && xflag[best_t] ? 1LL << 60 : 0LL) | ((best_t == 2 || best_t == 4) && iflag[best_t] ? 1LL << 59 : 0LL); if (best_t == 2 || best_t == 4 || crlf) fwrite(&mw, 8, 1, out); if (!rgh.empty()) fwrite(rgh.data(), 1, rgh.size(), out); fwrite(o.data(), 1, o.size(), out);
    fprintf(stderr, "transform %d mode %d sql %d (%zu)  plain %zu  e8e9 %zu  dict %zu  e8e9+x86 %zu  case+dict %zu  (dict-transformed length %lld of %lld)  fixed-weights %zu\n", best_t, mode, (int)qc, szq, sz[0], sz[1], sz[2], sz[3], sz[4],
            (best_t == 2 || best_t == 4) ? m : -1LL, n, o1.empty() ? (size_t)0 : o1.size() + 9 + ((best_t == 2 || best_t == 4) ? 8 : 0));
  } else {
    long long n = 0; if (in.size() < 9) return 3; memcpy(&n, in.data(), 8); const int mode = in[8] & 1, filt = in[8] >> 1 & 1, dict = in[8] >> 2 & 1, escd = in[8] >> 3 & 1, xc = in[8] >> 4 & 1;
    const int crlfd = in[8] >> 7 & 1; const int recd = (in[8] >> 4 & 1) && (in[8] >> 5 & 1); if (((in[8] >> 5) & 1 && !recd && (in[8] & 0x5E)) || ((in[8] >> 6) & 1 && !((in[8] >> 2) & 1))) return 3; const int capd = in[8] >> 6 & 1; const int qcd = (in[8] >> 5 & 1) && !recd; const int nw = NW + (xc | qcd);
    long long m = n; const U8* q = in.data() + 9;
    if (n < 0 || n > (1LL << 34)) return 3;   // rev 31.2: declared length bound (callers embedding the codec should cap it further)
    int wrd = 0, wW = 0, wX = 0, xcd = 0, icd = 0;
    if (dict || crlfd) { if (in.size() < 17) return 3; memcpy(&m, q, 8); q += 8; if (m >> 60 & 1) { if (!dict) return 3; xcd = 1; m &= ~(1LL << 60); } if (m >> 59 & 1) { if (!dict) return 3; icd = 1; m &= ~(1LL << 59); } if (m >> 62 & 1) { if (!dict) return 3; wrd = 1; g_s7 = RC ? (int)(m >> 61 & 1) : 0; wW = (int)(m >> 48 & 0xFF); wX = (int)(m >> 40 & 0xFF); m &= (1LL << 40) - 1; } if (m < 0 || m > 2 * n + (1LL << 20)) return 3; }   // rev 49: re-wrap flag
    std::vector<ModelX::Reg> regs;
    if (REC && xc && !qcd) { const U8* qe = in.data() + in.size(); size_t k = 0; if (!get_varint_b(q, qe, k) || k > (size_t)m / 4096 + 1) return 3; U32 last = 0;
      for (size_t i = 0; i < k; ++i) { size_t dv = 0, lv = 0, sv = 0; if (!get_varint_b(q, qe, dv) || !get_varint_b(q, qe, lv) || !get_varint_b(q, qe, sv) || dv > 0xFFFFFFFFu || lv > 0xFFFFFFFFu) return 3;
        const U32 d = (U32)dv, l = (U32)lv, st = (U32)sv;
        if (st == 0 || st > 64 || l == 0 || (long long)last + d + l > m) return 3; regs.push_back({last + d, l, st}); last += d + l; } }
    if (g_s7 && getenv("EVF_TRACE")) fprintf(stderr, "trace slot7 decode 1\n");
    Model* mm = (xc | qcd) ? new ModelX() : new Model(); g_s7 = 0;
    struct MFree { Model* p; bool x; ~MFree() { if (x) delete static_cast<ModelX*>(p); else delete p; } } mfree{mm, (bool)(xc | qcd)};   // rev 31.2
    Coder cd; mm->init_len(m); if (qcd) static_cast<ModelX*>(mm)->wk = 1; if (recd) static_cast<ModelX*>(mm)->wk = 3; if (xc && !qcd) static_cast<ModelX*>(mm)->regs = regs;
    if (mode == 1) {
      if ((size_t)(in.data() + in.size() - q) < (size_t)(NROWS / 8)) return 3;
      const U8* h = q; q += NROWS / 8; size_t used = 0; for (int r = 0; r < NROWS; ++r) used += h[r >> 3] >> (r & 7) & 1;
      if ((size_t)(in.data() + in.size() - q) < used * (size_t)nw * 2) return 3;   // rev 31.2: weight table inside the input
      for (int r = 0; r < NROWS; ++r) if (h[r >> 3] >> (r & 7) & 1)
        for (int i = 0; i < nw; ++i, q += 2) mm->w[(size_t)r * NIN + i] = (int)(int16_t)(q[0] | q[1] << 8) * 16;
    }
    cd.ip = q; cd.iend = in.data() + in.size();
    for (int i = 0; i < 4; ++i) cd.x = (cd.x << 8) | (U32)(cd.ip < cd.iend ? *cd.ip++ : 0xff);
    std::vector<U8> o((size_t)m);
    if (xc | qcd) { ModelX& mx = *static_cast<ModelX*>(mm); if (mode == 1) code_bytes_x86<true, false, false>(mx, cd, nullptr, o.data(), m, nullptr); else code_bytes_x86<true, true, false>(mx, cd, nullptr, o.data(), m, nullptr); }
    else { if (mode == 1) code_bytes<true, false, false>(*mm, cd, nullptr, o.data(), m, nullptr); else code_bytes<true, true, false>(*mm, cd, nullptr, o.data(), m, nullptr); }
    if (filt) { if (RIP) rip_filter(o.data(), o.size(), false); e8e9(o.data(), o.size(), false); }
    if (dict) { std::vector<U8> r; if (!(escd ? esc_decode(o, r) : dict_decode(o, r))) return 5; if (capd) { std::vector<U8> r2; if (!cap_decode(r, r2)) return 5; r.swap(r2); } o.swap(r); }
    if (icd) { std::vector<U8> r; if (!ind_decode(o, r)) return 5; o.swap(r); }   // rev 53
    if (xcd) { std::vector<U8> r; if (!xcl_decode(o, r)) return 5; o.swap(r); }   // rev 52
    if (wrd) { std::vector<U8> r; if (!wrap_decode(o, r, wW, wX)) return 5; o.swap(r); }   // rev 49
    if (crlfd) { std::vector<U8> r; r.reserve(o.size() + o.size() / 16); for (U8 c : o) { if (c == '\n') r.push_back('\r'); r.push_back(c); } o.swap(r); }
    if ((long long)o.size() != n) return 5;
    fwrite(o.data(), 1, o.size(), out);
  }
  fclose(out); return 0;
}
// ==== END xqbpb fast/evolve_fast.cpp @ model-v2-r53 (verbatim) ====
#undef main
#pragma pop_macro("main")
}   // namespace axcm_snap_v2

// ---- contract section (docs/CM-1.md 2a) for model v2 = xqbpb core0 rev 53 (tag model-v2-r53) -----------------------------
// Written in ACEAPEX from rev 53's own main() (the c and d paths) on memory buffers, as model 1's section: the coded bytes
// are rev 53's (axcm_encode_block writes what rev 53 writes after its 8-byte n; axcm_decode_block reads what it reads), and
// a second layer of bounds over rev 53's own decoder checks: every read against the block, every write against n, m against
// axcm_m_bound(n), the record regions and the W1 weights against the bytes left, header words against 32 bytes, varints
// against the block end and 2^32, unknown bits of the length word refused, and every inverse transform (dictionary with
// rev 48's escape byte, escape dictionary, case, rev 53 indentation, rev 52 closing tags, rev 49 re-wrap) re-written here
// with the same logic and an output limit - rev 53's indentation and closing-tag decoders grow a block up to 4096x / 259x.
// No test switch (EVF_*) and no trace is read here.
// Slot 7 (rev 51): rev 53 passes the flag to the Model constructor through the mutable global g_s7. This section never
// writes g_s7 (blocks code on several threads): a Model is constructed with g_s7 = 0 and then gets s7 = 1 and set_bases(),
// which is what the constructor does with g_s7 = 1 (set_bases reads only the model's own state).
// Block of model 2 (FORMAT_CM 4, model_version 2): mode byte (rev 53's) | with the dictionary or CRLF bits: rev 53's 8-byte
// length word, little-endian (bits 0..39 m; with the dictionary: 59 indentation, 60 closing tags, 62 re-wrap with 61 slot 7,
// 48..55 width W, 40..47 no-break byte X) | record regions | W1 table | coded bytes.
namespace axcm_v2 {
using namespace axcm_snap_v2;

constexpr const char* AXCM_SNAPSHOT = "xqbpb core0 rev 53 (model-v2-r53, ad36d05)";
// model state of one block decoder: heap of new ModelX after init_tables (mallinfo2, g++ -O2) + sizeof(ModelX), measured 04.12
constexpr size_t AXCM_V2_MODEL_HEAP = 42579392u;   // mallinfo2 around new ModelX, g++ 11.4 -O2, ace-core 04.12 (model 1, same method: 38 213 136)
// 2.8.1 (ACEAPEX-281-1): the header's model_mem_kib is a constant of the model on every host - the heap plus sizeof(ModelX) on
// x86-64 (5 528 B), as models 3 and 4 since #93. With sizeof here a 32-bit host computed 42 584 716 B (armv7, ModelX 5 324 B):
// the same 41 587 KiB by rounding only. Every host whose ModelX is 4 673..5 528 B wrote 41 587 KiB in 2.8.0, so no archive changes.
constexpr size_t AXCM_V2_MODELX_BYTES_X64 = 5528;
static_assert(sizeof(ModelX) <= AXCM_V2_MODELX_BYTES_X64, "ModelX larger than on x86-64: model_mem_kib would understate the model");
constexpr size_t AXCM_MODEL_BYTES = AXCM_V2_MODEL_HEAP + AXCM_V2_MODELX_BYTES_X64;
constexpr unsigned AXCM_HB = HB;

// Owner of a Model or a ModelX (Model has no virtual destructor: a ModelX is deleted as a ModelX); s7 as above
struct MPtr { Model* p = nullptr; bool x = false;
    MPtr(bool ex, bool s7) : p(ex ? static_cast<Model*>(new ModelX()) : new Model()), x(ex) { if (s7) { p->s7 = 1; p->set_bases(); } }
    ~MPtr() { reset(); }
    void reset() { if (x) delete static_cast<ModelX*>(p); else delete p; p = nullptr; }
    Model* get() const { return p; } Model* operator->() const { return p; } Model& operator*() const { return *p; }
    MPtr(const MPtr&) = delete; MPtr& operator=(const MPtr&) = delete; };
enum : unsigned { M_W1 = 1, M_E8 = 2, M_DICT = 4, M_ESC = 8, M_X86 = 16, M_SQL = 32, M_CASE = 64, M_CRLF = 128 };

inline void axcm_init() { static const bool once = (init_tables(), true); (void)once; }

// m for an n-byte block: rev 53's decoder bound (2 n + 2^20)
inline size_t axcm_m_bound(size_t n) { return 2 * n + ((size_t)1 << 20); }

inline bool mode_ok(unsigned md) { const bool recd = (md & M_X86) && (md & M_SQL);
    return !((md & M_SQL) && !recd && (md & 0x5E)) && !((md & M_CASE) && !(md & M_DICT)); }

inline bool varint(const uint8_t*& p, const uint8_t* end, size_t& v) {
    v = 0; for (int s = 0; s < 35; s += 7) { if (p >= end) return false; const uint8_t b = *p++; v |= (size_t)(b & 127) << s;
        if (!(b & 128)) return v <= 0xFFFFFFFFu; }
    return false;
}

struct BlkHdr { unsigned mode = 0; size_t m = 0; size_t hdr = 0; bool wrd = false, s7 = false, xcd = false, icd = false; int wW = 0, wX = 0;
                std::vector<ModelX::Reg> regs; };
inline bool parse_hdr(const uint8_t* blk, size_t len, size_t n, BlkHdr& h) {
    if (len < 1) return false; h.mode = blk[0]; if (!mode_ok(h.mode)) return false;
    h.m = n; h.hdr = 1; h.regs.clear(); h.wrd = h.s7 = h.xcd = h.icd = false; h.wW = h.wX = 0;
    const bool dict = h.mode & M_DICT;
    if (h.mode & (M_DICT | M_CRLF)) { if (len < 9) return false;
        uint64_t w = 0; for (int i = 0; i < 8; ++i) w |= (uint64_t)blk[1 + i] << (8 * i); h.hdr = 9;
        if (w >> 60 & 1) { if (!dict) return false; h.xcd = true; }
        if (w >> 59 & 1) { if (!dict) return false; h.icd = true; }
        if (w >> 62 & 1) { if (!dict) return false; h.wrd = true; h.s7 = RC && (w >> 61 & 1); h.wW = (int)(w >> 48 & 0xFF); h.wX = (int)(w >> 40 & 0xFF);
            if (w >> 56 & 0x07) return false; }                             // second layer: bits 56..58 are never written
        else if ((w >> 40 & 0x7FFFF) || (w >> 61 & 1)) return false;       // W, X (40..55), 56..58 and slot 7 (61) only with the re-wrap
        if (w >> 63) return false;
        h.m = (size_t)(w & (((uint64_t)1 << 40) - 1)); }
    if (h.m > axcm_m_bound(n)) return false;
    if (!(h.mode & (M_DICT | M_CRLF)) && h.m != n) return false;
    if ((h.mode & M_CRLF) && !dict && h.m > n) return false;
    const bool recd = (h.mode & M_X86) && (h.mode & M_SQL), xc = h.mode & M_X86, qcd = (h.mode & M_SQL) && !recd;
    if (REC && xc && !qcd) {
        const uint8_t* q = blk + h.hdr; const uint8_t* qe = blk + len; size_t k;
        if (!varint(q, qe, k) || k > h.m / 4096 + 1) return false;
        uint64_t last = 0; h.regs.reserve(k);
        for (size_t i = 0; i < k; ++i) { size_t d, l, st; if (!varint(q, qe, d) || !varint(q, qe, l) || !varint(q, qe, st)) return false;
            if (st == 0 || st > 64 || l == 0 || last + d + l > h.m) return false;
            h.regs.push_back({(U32)(last + d), (U32)l, (U32)st}); last += d + l; }
        h.hdr = (size_t)(q - blk);
    }
    return true;
}

// Block buffers of this decoder, in two stages (as model 1, docs/CM-1.md 3):
//   stage 1 (the model is live): the model's history (m + 8), its output m unless it writes the block itself, the regions
//   stage 2 (the model is freed): each inverse transform holds its input and its output, the input freed after it:
//            the largest (input + output) of the chain dictionary -> case -> indentation -> closing tags -> re-wrap
// The encoder writes the exact max(stage 1, stage 2) of each block; the decoder checks stage 1 from the header before
// allocating and keeps each transform's output inside budget - input as it decodes.
inline size_t stage1_of(const BlkHdr& h) {
    const bool direct = !(h.mode & (M_DICT | M_CRLF));
    return (h.m + 8) + (direct ? 0 : h.m) + 2 * h.regs.size() * sizeof(ModelX::Reg);
}

inline bool read_words(const U8*& p, const U8* end, size_t k, bool fc, std::vector<std::string>& v) {
    std::string pv;
    for (size_t i = 0; i < k; ++i) { size_t pre = 0; if (fc) { if (p >= end) return false; pre = *p++; if (pre > pv.size()) pre = pv.size(); }
        const U8* s = p; while (p < end && *p != '\n') ++p; if (p >= end) return false;
        if (pre + (size_t)(p - s) > 32) return false;
        std::string w = pv.substr(0, pre) + std::string((const char*)s, p - s); v.push_back(w); pv.swap(w); ++p; }
    return true;
}
// rev 53 dict_decode (rev 48: L2 = 0 -> escape byte E, then L2; E + byte = that byte) with bounds (output <= lim)
inline bool dict_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 33) return false;
    std::vector<U8> U; for (int c = 0; c < 256; ++c) if (in[c >> 3] >> (c & 7) & 1) U.push_back((U8)c);
    int L2 = in[32]; const U8* p = in.data() + 33; const U8* end = in.data() + in.size(); int E = -1;
    if (L2 == 0) { if (in.size() < 35) return false; E = in[33]; L2 = in[34]; p += 2; if (in[E >> 3] >> (E & 7) & 1) return false; }
    if (L2 < 1 || (size_t)L2 > U.size()) return false;
    const size_t n1 = U.size() - L2, n2 = (size_t)L2 * 256;
    size_t k1v, k2; if (!varint(p, end, k1v) || !varint(p, end, k2)) return false;
    const bool fc = HFC && (k1v & 1); const size_t k1 = HFC ? k1v >> 1 : k1v; if (k1 > n1 || k2 > n2) return false;
    std::vector<std::string> w1, w2; if (!read_words(p, end, k1, fc, w1) || !read_words(p, end, k2, fc, w2)) return false;
    int idx[256]; for (int c = 0; c < 256; ++c) idx[c] = -1; for (size_t k = 0; k < U.size(); ++k) idx[U[k]] = (int)k;
    out.clear(); out.reserve(std::min(lim, (size_t)32 * in.size()));
    while (p < end) {
        const U8 c = *p++;
        if ((int)c == E) { if (p >= end || out.size() >= lim) return false; out.push_back(*p++); continue; }
        const int k = idx[c];
        if (k < 0) { if (out.size() >= lim) return false; out.push_back(c); continue; }
        const std::string* w;
        if ((size_t)k < n1) { if ((size_t)k >= w1.size()) return false; w = &w1[k]; }
        else { if (p >= end) return false; const size_t j = (size_t)(k - n1) * 256 + *p++; if (j >= w2.size()) return false; w = &w2[j]; }
        if (w->size() > lim - out.size()) return false;
        out.insert(out.end(), w->begin(), w->end());
    }
    return true;
}
// rev 53 esc_decode (= rev 31.1) with bounds
inline bool esc_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 3) return false;
    const int sch = in[0], e = in[1]; const U8* p = in.data() + 2; const U8* end = in.data() + in.size();
    if (sch < 1 || sch > 3) return false;
    size_t k; if (!varint(p, end, k) || k > 65280) return false;
    std::vector<std::string> w; if (!read_words(p, end, k, false, w)) return false;
    out.clear(); out.reserve(std::min(lim, (size_t)32 * in.size()));
    while (p < end) {
        const U8 c = *p++; if (c != e) { if (out.size() >= lim) return false; out.push_back(c); continue; }
        if (p >= end) return false; const U8 b = *p++;
        if (b == 255) { if (out.size() >= lim) return false; out.push_back((U8)e); continue; }
        size_t j;
        if (sch == 1) j = b;
        else if (sch == 2) { if (p >= end) return false; j = (size_t)b * 256 + *p++; }
        else if (b < 224) j = b; else { if (p >= end) return false; j = 224 + (size_t)(b - 224) * 256 + *p++; }
        if (j >= w.size() || w[j].size() > lim - out.size()) return false;
        out.insert(out.end(), w[j].begin(), w[j].end());
    }
    return true;
}
// rev 53 cap_decode (= rev 31.1, with rev 27's escape form "E E 0") with bounds
inline bool cap_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.empty()) return false; const size_t n = in.size(); out.clear(); out.reserve(std::min(n, lim));
    if (n >= 3 && in[1] == in[0] && in[2] == 0) {
        const U8 E = in[0];
        for (size_t i = 3; i < n;) {
            if (out.size() >= lim) return false;
            if (in[i] != E) { out.push_back(in[i++]); continue; }
            if (i + 1 >= n) return false; const U8 k = in[i + 1]; i += 2;
            if (k == 0) { out.push_back(E); continue; }
            if (i >= n || !is_letter(in[i])) return false;
            if (k == 1) out.push_back((U8)(in[i++] & 0xDF));
            else if (k == 2) { while (i < n && is_letter(in[i])) { if (out.size() >= lim) return false; out.push_back((U8)(in[i++] & 0xDF)); } }
            else return false;
        }
        return true;
    }
    const U8 M = in[0];
    for (size_t i = 1; i < n;) {
        if (out.size() >= lim) return false;
        if (in[i] != M) { out.push_back(in[i++]); continue; }
        if (i + 1 < n && in[i + 1] == M) { i += 2; if (i >= n || !is_letter(in[i])) return false;
            while (i < n && is_letter(in[i])) { if (out.size() >= lim) return false; out.push_back((U8)(in[i++] & 0xDF)); } }
        else { ++i; if (i >= n || !is_letter(in[i])) return false; out.push_back((U8)(in[i++] & 0xDF)); }
    }
    return true;
}
// rev 53 ind_decode with bounds
inline bool ind_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.size() < 5) return false; const U8 S = in[0], U = in[1], D = in[2], E = in[3]; const size_t u = in[4];
    if (u < 1 || u > 16 || S == U || S == D || S == E || U == D || U == E || D == E) return false;
    out.clear(); out.reserve(std::min(lim, in.size() + in.size() / 8)); size_t prev = 0; bool bol = true; const size_t n = in.size();
    for (size_t i = 5; i < n;) {
        if (bol) { bol = false; size_t k = 0;
            if (in[i] == S || in[i] == U || in[i] == D) { if (in[i] == D && prev < u) return false; k = in[i] == S ? prev : in[i] == U ? prev + u : prev - u;
                if (k == 0 || k > 4096 || k > lim - out.size()) return false; out.insert(out.end(), k, (U8)' '); ++i; }
            else while (i < n && in[i] == ' ') { if (out.size() >= lim) return false; out.push_back(' '); ++k; ++i; }
            const bool blank = k == 0 && (i >= n || in[i] == '\n'); if (!blank) prev = k; continue; }
        U8 c = in[i++]; if (c == E) { if (i >= n) return false; c = in[i++]; if (c != S && c != U && c != D && c != E) return false;
            if (out.size() >= lim) return false; out.push_back(c); continue; }
        if (c == S || c == U || c == D) return false; if (out.size() >= lim) return false; out.push_back(c); if (c == '\n') bol = true; }
    return true;
}
// rev 53 xcl_decode with bounds
inline bool xcl_decode_b(const std::vector<U8>& in, std::vector<U8>& out, size_t lim) {
    if (in.empty()) return false; const U8 C = in[0]; out.clear(); out.reserve(std::min(lim, in.size() + in.size() / 4)); XTag t;
    for (size_t i = 1; i < in.size(); ++i) {
        if (in[i] == C) { if (t.st.empty()) return false; const std::string s = "</" + t.st.back() + ">"; if (s.size() > lim - out.size()) return false;
            for (char ch : s) { out.push_back((U8)ch); t.feed((U8)ch); } }
        else { if (out.size() >= lim) return false; out.push_back(in[i]); t.feed(in[i]); } }
    return true;
}
// rev 53 wrap_decode with bounds (never longer than its input)
inline bool wrap_decode_b(const std::vector<U8>& in, std::vector<U8>& out, int W, int X, size_t lim) {
    out.clear(); out.reserve(std::min(lim, in.size())); size_t col = 0; const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) { const U8 c = in[i]; if (out.size() >= lim) return false;
        if ((int)c == X) { if (i + 1 >= n || in[i + 1] != ' ') return false; out.push_back(' '); col += 1; ++i; }
        else if (c == ' ') { if (col + 1 + wr_len(in.data(), i + 1, n, X) > (size_t)W) { out.push_back('\n'); col = 0; } else { out.push_back(' '); col += 1; } }
        else if (c == '\n') { out.push_back('\n'); col = 0; }
        else { out.push_back(c); col += (c & 0xC0) != 0x80; } }
    return true;
}
inline void release(std::vector<U8>& v) { std::vector<U8>().swap(v); }

// decode one block to exactly n bytes into dst, the block buffers within budget bytes: 0 on success; -2 malformed or over
// the budget; -3 allocation failed
inline int axcm_decode_block(const uint8_t* blk, size_t len, uint8_t* dst, size_t n, size_t budget) {
    axcm_init();
    try {
        BlkHdr h; if (!parse_hdr(blk, len, n, h)) return -2;
        if (stage1_of(h) > budget) return -2;
        const unsigned md = h.mode; const int w1 = md & M_W1, filt = md >> 1 & 1, dict = md >> 2 & 1, escd = md >> 3 & 1, xc = md >> 4 & 1;
        const int crlfd = md >> 7 & 1, recd = xc && (md >> 5 & 1), capd = md >> 6 & 1, qcd = (md >> 5 & 1) && !recd; const int nw = NW + (xc | qcd);
        const U8* q = blk + h.hdr; const U8* end = blk + len; const size_t m = h.m;
        MPtr mm((xc | qcd) != 0, h.s7); Coder cd; mm->init_len((long long)m);
        if (qcd) static_cast<ModelX*>(mm.get())->wk = 1;
        if (recd) static_cast<ModelX*>(mm.get())->wk = 3;
        if (xc && !qcd) static_cast<ModelX*>(mm.get())->regs = h.regs;
        if (w1) {
            if ((size_t)(end - q) < (size_t)(NROWS / 8)) return -2;
            const U8* hm = q; q += NROWS / 8; size_t used = 0;
            for (int r = 0; r < NROWS; ++r) used += hm[r >> 3] >> (r & 7) & 1;
            if ((size_t)(end - q) / 2 / (size_t)nw < used) return -2;
            for (int r = 0; r < NROWS; ++r) if (hm[r >> 3] >> (r & 7) & 1)
                for (int i = 0; i < nw; ++i, q += 2) mm->w[(size_t)r * NIN + i] = (int)(int16_t)(q[0] | q[1] << 8) * 16;
        }
        cd.ip = q; cd.iend = end;
        for (int i = 0; i < 4; ++i) cd.x = (cd.x << 8) | (U32)(cd.ip < cd.iend ? *cd.ip++ : 0xff);
        const bool direct = !dict && !crlfd;
        std::vector<U8> o; U8* op = dst; if (!direct) { o.resize(m); op = o.data(); }
        const long long mm_n = (long long)m;
        if (xc | qcd) { ModelX& mx = *static_cast<ModelX*>(mm.get());
            if (w1) code_bytes_x86<true, false, false>(mx, cd, nullptr, op, mm_n, nullptr); else code_bytes_x86<true, true, false>(mx, cd, nullptr, op, mm_n, nullptr); }
        else { if (w1) code_bytes<true, false, false>(*mm, cd, nullptr, op, mm_n, nullptr); else code_bytes<true, true, false>(*mm, cd, nullptr, op, mm_n, nullptr); }
        mm.reset();
        if (filt) { if (RIP) rip_filter(op, m, false); e8e9(op, m, false); }
        if (direct) return 0;
        // stage 2: each step's output inside budget - its input, and inside the format's own bound (<= m_bound(n), final n)
        auto lim_of = [&](size_t in) { return in > budget ? (size_t)0 : std::min(budget - in, axcm_m_bound(n)); };
        if (dict) {
            std::vector<U8> r; if (!(escd ? esc_decode_b(o, r, lim_of(o.size())) : dict_decode_b(o, r, lim_of(o.size())))) return -2;
            o.swap(r); release(r);
            if (capd) { std::vector<U8> r2; if (!cap_decode_b(o, r2, lim_of(o.size()))) return -2; o.swap(r2); release(r2); }
        }
        if (h.icd) { std::vector<U8> r; if (!ind_decode_b(o, r, lim_of(o.size()))) return -2; o.swap(r); release(r); }
        if (h.xcd) { std::vector<U8> r; if (!xcl_decode_b(o, r, lim_of(o.size()))) return -2; o.swap(r); release(r); }
        if (h.wrd) { std::vector<U8> r; if (!wrap_decode_b(o, r, h.wW, h.wX, lim_of(o.size()))) return -2; o.swap(r); release(r); }
        if (crlfd) {
            size_t lf = 0; for (U8 c : o) lf += c == '\n';
            if (o.size() > n || lf != n - o.size()) return -2;
            size_t k = 0; for (U8 c : o) { if (c == '\n') dst[k++] = '\r'; dst[k++] = c; }
            return 0;
        }
        if (o.size() != n) return -2;
        memcpy(dst, o.data(), n); return 0;
    } catch (const std::bad_alloc&) { return -3; }
}

// encode n >= 1 bytes into blk: rev 53's c path (every candidate, the smallest kept, no test switch); need = the block
// buffers its decode takes (max of the two stages above). Returns the block size, 0 = failed; std::bad_alloc goes to the
// caller (ACEAPEX_ERR_MEMORY)
inline size_t axcm_encode_block(const uint8_t* src, size_t n, std::vector<uint8_t>& blk, size_t& need) {
    axcm_init();
    std::vector<U8> in(src, src + n);
    bool crlf = false;
    if (CRLF && pure_crlf(in)) { std::vector<U8> s2; s2.reserve(in.size()); for (U8 c : in) if (c != '\r') s2.push_back(c); in.swap(s2); crlf = true; }
    auto adaptive = [&](const std::vector<U8>& s, std::vector<long long>& acc, int xc, const std::vector<ModelX::Reg>* rg = nullptr, bool s7 = false) {
        const long long m = (long long)s.size();
        for (int pass = 0; ; ++pass) {   // rev 31.1: second pass only if the first buffer overflowed
            const size_t cap = pass == 0 ? (size_t)m + (size_t)m / 4 + 64 : (size_t)m * 12 + 64;
            std::vector<U8> o(cap); Coder c0; c0.op = o.data(); c0.oend = o.data() + cap - 8;
            if (xc) { MPtr m0(true, false); ModelX& mx = *static_cast<ModelX*>(m0.get()); mx.wk = xc == 2 ? 1 : xc == 3 ? 3 : 0; if (rg) mx.regs = *rg; mx.init_len(m);
                      acc.assign((size_t)NROWS * 11, 0); code_bytes_x86<false, true, true>(mx, c0, s.data(), nullptr, m, acc.data()); }
            else { MPtr m0(false, s7); m0->init_len(m); acc.assign((size_t)NROWS * 10, 0); code_bytes<false, true, true>(*m0, c0, s.data(), nullptr, m, acc.data()); }
            if (c0.ovf && pass == 0) continue;
            *c0.op++ = (U8)(c0.x1 >> 24); *c0.op++ = 255; *c0.op++ = 255; *c0.op++ = 255; o.resize((size_t)(c0.op - o.data())); return o; } };
    int wW = 0, wX = -1; std::vector<U8> wrin; const bool wok = WRP && wrap_choose(in, wW, wX); if (wok) wrap_encode(in, wrin, wW, wX);
    bool wflag[5] = {false, false, false, false, false}, xflag[5] = {false, false, false, false, false}, iflag[5] = {false, false, false, false, false};
    std::vector<U8> best_src, best_o; std::vector<long long> best_acc; int best_t = -1; size_t sz[5] = {0, 0, 0, 0, 0}; int esc_kind = 0, best_esc = 0; bool e8_changed = false;
    auto dsearch = [&](const std::vector<U8>& base, size_t& bsz, std::vector<U8>& bsrc, bool& flag) {   // rev 49/52/53: the dictionary search on a transformed base, kept if smaller
        for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(base, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
            if (z < bsz) { bsz = z; bsrc.swap(s2); flag = true; } } } };
    for (int t = 0; t < (CASEX ? 5 : 4); ++t) {
        std::vector<U8> s;
        if (t == 0) s = in;
        else if (t == 1 || t == 3) { s = in; e8e9(s.data(), s.size(), true); if (RIP) rip_filter(s.data(), s.size(), true); if (t == 1) e8_changed = s != in; else if (!e8_changed) continue; }
        else if (t == 2 || t == 4) { bool ok = false, use_esc = false; esc_kind = 0; std::vector<U8> cin; if (t == 4 && !cap_encode(in, cin)) continue; const std::vector<U8>& din = t == 4 ? cin : in;
            if (DL2 && DX_HYB) {   // rev 31: three lead-byte shares (rev 48: and freed codes), the smallest coded size kept
                size_t bsz = 0; std::vector<U8> bsrc; int bkf = 0;
                for (int kf : {0, 32, 96}) { if (!DRF && kf) break; for (int dv : {8, 4, 2}) { std::vector<U8> s2; if (!dict_encode(din, s2, dv, kf)) continue; std::vector<long long> a2; const size_t z = adaptive(s2, a2, 0).size();
                    if (bsrc.empty() || z < bsz) { bsz = z; bsrc.swap(s2); bkf = kf; } } }
                if (DRF && !bsrc.empty() && bkf > 0) { std::vector<U8> s3; std::vector<long long> a3; if (esc_encode(din, s3) && adaptive(s3, a3, 0).size() < bsz) { bsrc.clear(); use_esc = true; } }
                if (WRP && wok && !bsrc.empty()) { std::vector<U8> cw; const std::vector<U8>* dw = &wrin; if (t == 4) dw = cap_encode(wrin, cw) ? &cw : nullptr;
                    if (dw) dsearch(*dw, bsz, bsrc, wflag[t]); }
                if (XCL && !bsrc.empty()) { std::vector<U8> xin; const size_t nm = xcl_encode(wflag[t] ? wrin : in, xin);
                    if (nm >= 100) { std::vector<U8> cx; const std::vector<U8>* dx = &xin; if (t == 4) dx = cap_encode(xin, cx) ? &cx : nullptr; if (dx) dsearch(*dx, bsz, bsrc, xflag[t]); } }
                if (IND && !bsrc.empty()) { std::vector<U8> b1; if (xflag[t]) xcl_encode(wflag[t] ? wrin : in, b1); else b1 = wflag[t] ? wrin : in;
                    std::vector<U8> iin; const size_t nc = ind_encode(b1, iin);
                    if (nc >= 1000) { std::vector<U8> ci; const std::vector<U8>* di = &iin; if (t == 4) di = cap_encode(iin, ci) ? &ci : nullptr; if (di) dsearch(*di, bsz, bsrc, iflag[t]); } }
                if (!bsrc.empty()) { s.swap(bsrc); ok = true; }
            }
            if (ok) ; else if (DX_HYB && !use_esc && dict_encode(din, s)) ok = true; else if (esc_encode(din, s)) { ok = true; esc_kind = 1; } else if (!DX_HYB && DX_SCHEME == 0 && dict_encode(din, s)) ok = true;
            if (!ok) continue; }
        std::vector<long long> acc; std::vector<U8> o = adaptive(s, acc, t == 3); sz[t] = o.size() + 9 + (t == 2 || t == 4 ? 8 : 0);
        if (t == 3 && !(sz[1] > 0 && sz[3] * 100 <= sz[1] * 99)) continue;
        if (best_t < 0 || sz[t] < sz[best_t]) { best_t = t; best_src.swap(s); best_o.swap(o); best_acc.swap(acc); best_esc = (t == 2 || t == 4) ? esc_kind : 0; }
    }
    if (best_t < 0) return 0;
    bool qc = false;
    { std::vector<long long> acc; std::vector<U8> o = adaptive(in, acc, 2); const size_t szq = o.size() + 9;
      if (szq * 100 <= sz[best_t] * 99) { qc = true; best_t = 0; best_esc = 0; best_src = in; best_o.swap(o); best_acc.swap(acc); } }
    std::vector<ModelX::Reg> regs; bool rc = false;
    if (REC && !qc) {
        find_regions(best_src, regs);
        if (!regs.empty()) {
            std::vector<long long> acc; std::vector<U8> o = adaptive(best_src, acc, best_t == 3 ? 1 : 3, &regs);
            const size_t szr = o.size() + 9 + (best_t == 2 || best_t == 4 || crlf ? 8 : 0);
            const bool keep = best_t == 3 ? szr < sz[best_t] : szr * 100 <= sz[best_t] * 99;
            if (keep) { best_o.swap(o); best_acc.swap(acc); rc = best_t != 3; } else regs.clear();
        }
    }
    const bool dictb = best_t == 2 || best_t == 4;
    bool s7m = false;   // rev 51: re-wrapped dictionary block - slot 7 replaced, kept if smaller
    if (RC && dictb && wflag[best_t] && !qc && !rc) { std::vector<long long> acc; std::vector<U8> o = adaptive(best_src, acc, 0, nullptr, true);
        if (o.size() < best_o.size()) { s7m = true; best_o.swap(o); best_acc.swap(acc); } }
    std::vector<U8> rgh; if (REC && (best_t == 3 || rc)) put_regions(rgh, regs);
    const long long m = (long long)best_src.size(); const bool xc = best_t == 3 || qc || rc; const int nw = NW + (xc ? 1 : 0);
    std::vector<U8> o1;
    {
        MPtr mm(xc, s7m && !xc); Coder cd; mm->init_len(m); const int as = xc ? 11 : 10;
        if (qc) static_cast<ModelX*>(mm.get())->wk = 1; if (rc) static_cast<ModelX*>(mm.get())->wk = 3; if (xc && !qc) static_cast<ModelX*>(mm.get())->regs = regs;
        o1.assign(NROWS / 8, 0);
        for (int r = 0; r < NROWS; ++r) {
            const long long* a = &best_acc[(size_t)r * as]; if (a[as - 1] == 0) continue;
            o1[r >> 3] |= (U8)(1 << (r & 7));
            for (int i = 0; i < nw; ++i) {
                const long long u = a[as - 1]; long long mean = a[i] >= 0 ? (a[i] + u / 2) / u : -((-a[i] + u / 2) / u);
                long long qv = mean >= 0 ? (mean + 8) / 16 : -((-mean + 8) / 16); qv = qv > 32767 ? 32767 : qv < -32768 ? -32768 : qv;
                const int16_t qs = (int16_t)qv; o1.push_back((U8)(qs & 0xff)); o1.push_back((U8)((qs >> 8) & 0xff));
                mm->w[(size_t)r * NIN + i] = (int)qs * 16;
            }
        }
        const size_t hsz = o1.size(); o1.resize(hsz + (size_t)m + (size_t)m / 4 + 64); cd.op = o1.data() + hsz; cd.oend = o1.data() + o1.size() - 8;
        if (xc) code_bytes_x86<false, false, false>(*static_cast<ModelX*>(mm.get()), cd, best_src.data(), nullptr, m, nullptr); else code_bytes<false, false, false>(*mm, cd, best_src.data(), nullptr, m, nullptr);
        *cd.op++ = (U8)(cd.x1 >> 24); *cd.op++ = 255; *cd.op++ = 255; *cd.op++ = 255; o1.resize((size_t)(cd.op - o1.data()));
        if (cd.ovf) o1.clear();   // rev 31.1: an overflowing W1 pass is not chosen
    }
    const int mode = !o1.empty() && o1.size() < best_o.size() ? 1 : 0;
    const std::vector<U8>& o = mode ? o1 : best_o;
    const U8 mb = (U8)(mode | (best_t == 1 || best_t == 3) << 1 | (int)dictb << 2 | best_esc << 3 | (int)(best_t == 3 || rc) << 4 | (int)(qc || rc) << 5 | (int)(best_t == 4) << 6 | (int)crlf << 7);
    const bool wf = dictb && wflag[best_t], xf = dictb && xflag[best_t], inf = dictb && iflag[best_t];
    const unsigned long long mw = (unsigned long long)m | (wf ? (1ULL << 62) | (unsigned long long)wW << 48 | (unsigned long long)(unsigned)wX << 40 | (s7m ? 1ULL << 61 : 0ULL) : 0ULL)
                                  | (xf ? 1ULL << 60 : 0ULL) | (inf ? 1ULL << 59 : 0ULL);
    blk.clear(); blk.push_back(mb);
    if (dictb || crlf) { if ((unsigned long long)m >= (1ULL << 40)) return 0; for (int i = 0; i < 8; ++i) blk.push_back((U8)(mw >> (8 * i))); }
    blk.insert(blk.end(), rgh.begin(), rgh.end());
    blk.insert(blk.end(), o.begin(), o.end());
    // the decoder's buffers (stage 1 and stage 2 above), exact for this block: the chain's sizes rebuilt from the flags
    const bool direct = !dictb && !crlf; const size_t mu = (size_t)m;
    const size_t st1 = (mu + 8) + (direct ? 0 : mu) + 2 * regs.size() * sizeof(ModelX::Reg);
    size_t st2 = 0;
    if (dictb) {
        std::vector<U8> b1 = wf ? wrin : in, b2, b3;            // the encoder's chain: in -> re-wrap -> closing tags -> indentation -> case -> dictionary
        if (xf) xcl_encode(b1, b2); else b2 = b1;
        if (inf) ind_encode(b2, b3); else b3 = b2;
        size_t din = b3.size();
        if (best_t == 4) { std::vector<U8> b4; if (!cap_encode(b3, b4)) return 0; din = b4.size(); }
        st2 = std::max(st2, mu + din);                                  // dictionary: m -> din
        if (best_t == 4) st2 = std::max(st2, din + b3.size());          // case: din -> b3
        if (inf) st2 = std::max(st2, b3.size() + b2.size());            // indentation: b3 -> b2
        if (xf) st2 = std::max(st2, b2.size() + b1.size());             // closing tags: b2 -> b1
        if (wf) st2 = std::max(st2, b1.size() + in.size());             // re-wrap: b1 -> in
    }
    need = std::max(st1, st2);
    return blk.size();
}
}   // namespace axcm_v2

// the switches only model 2 defines
#undef DRF
#undef IND
#undef LRM
#undef M2
#undef M2V
#undef MC2
#undef ML4
#undef MPR
#undef PB
#undef PF
#undef PO1
#undef PW
#undef RC
#undef SI
#undef SMHI
#undef SMLO
#undef SSR
#undef SW
#undef WRP
#undef XCL
