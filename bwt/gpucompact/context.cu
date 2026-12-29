/*
 * GPUCompact
 * Copyright (C) 2026 UDPSendToFailed
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Affero General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Affero General Public License for more details.
 *
 * You should have received a copy of the GNU Affero General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
#include "context.cuh"
#include "kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
struct MaxOp {
  __device__ __forceinline__ int operator()(const int &a, const int &b) const {
    return (a > b) ? a : b;
  }
};
} // namespace

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      std::string msg = std::string("CUDA Error: ") + cudaGetErrorString(err)  \
                        + " at " + __FILE__ + ":" + std::to_string(__LINE__); \
      std::cerr << msg << std::endl;                                           \
      throw std::runtime_error(msg);                                          \
    }                                                                          \
  } while (0)

CompressionContext::CompressionContext(int macro_bytes, int mini_bytes,
                                       int state_L) {
  macro_size = macro_bytes;
  mini_size = mini_bytes;
  L = state_L;

  max_chunks = (macro_size + mini_size - 1) / mini_size;
  max_words = (int)(mini_size * 1.5 / 8) + 80;

  size_t payload_alloc_size =
      macro_size + (size_t)max_chunks * max_words * sizeof(uint64_t) + 65536;

  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  CUDA_CHECK(cudaMallocHost(&host_in, macro_size));
  CUDA_CHECK(cudaMallocHost(&host_out, payload_alloc_size));
  CUDA_CHECK(cudaMallocHost(&host_last_rank, sizeof(int)));

  CUDA_CHECK(cudaMalloc(&d_data, macro_size));
  CUDA_CHECK(cudaMalloc(&d_rank, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_sa, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_sa_alt, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_keys, macro_size * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_alt, macro_size * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_diff, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_unique_ranks, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_active_pos, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_active_pos_alt, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_active_sa, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_active_sa_alt, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_bwt, macro_size));
  CUDA_CHECK(cudaMalloc(&d_primary_idx, sizeof(int)));

  CUDA_CHECK(
      cudaMalloc(&d_out_symbols, (macro_size + 65536) * sizeof(uint16_t)));
  CUDA_CHECK(cudaMalloc(&d_chunk_sym_lens, max_chunks * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_hist, 257 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_p, 257 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_prefix_p, 257 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_max_x, 257 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_symbol_spread, L * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_enc_table, L * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_dec_table, L * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_dec_symbol, L * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_next_state, 257 * sizeof(int)));
  CUDA_CHECK(
      cudaMalloc(&d_out_words, max_chunks * max_words * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_chunk_bit_lens, max_chunks * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_chunk_word_lens, max_chunks * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_word_offsets, (max_chunks + 1) * sizeof(uint32_t)));
  CUDA_CHECK(
      cudaMalloc(&d_dense_words, max_chunks * max_words * sizeof(uint64_t)));

  CUDA_CHECK(cudaMalloc(&d_payload, payload_alloc_size));
  CUDA_CHECK(cudaMalloc(&d_overflow_flag, sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocHost(&host_overflow_flag, sizeof(uint32_t)));

  size_t sort_bytes = 0, scan_bytes = 0, max_scan_bytes = 0, select_bytes = 0;
  cub::DoubleBuffer<uint64_t> d_keys_db(d_keys, d_keys_alt);
  cub::DoubleBuffer<int> d_sa_db(d_sa, d_sa_alt);
  cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_keys_db, d_sa_db,
                                  macro_size, 0, 64, stream);
  cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, d_diff, d_unique_ranks,
                                macro_size, stream);
  cub::DeviceScan::InclusiveScan(nullptr, max_scan_bytes, d_diff,
                                 d_unique_ranks, MaxOp(), macro_size, stream);
  cub::DeviceSelect::Flagged(nullptr, select_bytes,
                             thrust::counting_iterator<int>(0), d_bwt,
                             d_active_pos, d_primary_idx, macro_size, stream);

  temp_storage_bytes =
      std::max({sort_bytes, scan_bytes, max_scan_bytes, select_bytes}) + 65536;
  CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));

  CUDA_CHECK(cudaEventCreate(&e_start));
  CUDA_CHECK(cudaEventCreate(&e_end));
}

CompressionContext::~CompressionContext() {
  if (stream)
    cudaStreamSynchronize(stream);

  cudaFreeHost(host_in);
  cudaFreeHost(host_out);
  cudaFreeHost(host_last_rank);

  cudaFree(d_data);
  cudaFree(d_rank);
  cudaFree(d_sa);
  cudaFree(d_sa_alt);
  cudaFree(d_keys);
  cudaFree(d_keys_alt);
  cudaFree(d_diff);
  cudaFree(d_unique_ranks);
  cudaFree(d_active_pos);
  cudaFree(d_active_pos_alt);
  cudaFree(d_active_sa);
  cudaFree(d_active_sa_alt);
  cudaFree(d_bwt);
  cudaFree(d_primary_idx);
  cudaFree(d_out_symbols);
  cudaFree(d_chunk_sym_lens);
  cudaFree(d_hist);
  cudaFree(d_p);
  cudaFree(d_prefix_p);
  cudaFree(d_max_x);
  cudaFree(d_symbol_spread);
  cudaFree(d_enc_table);
  cudaFree(d_dec_table);
  cudaFree(d_dec_symbol);
  cudaFree(d_next_state);
  cudaFree(d_out_words);
  cudaFree(d_chunk_bit_lens);
  cudaFree(d_chunk_word_lens);
  cudaFree(d_word_offsets);
  cudaFree(d_dense_words);
  cudaFree(d_payload);
  cudaFree(d_overflow_flag);
  cudaFreeHost(host_overflow_flag);
  cudaFree(d_temp_storage);

  cudaEventDestroy(e_start);
  cudaEventDestroy(e_end);
  if (stream)
    cudaStreamDestroy(stream);
}

void CompressionContext::compress_chunk(int threads_comp, int mini_chunk_size) {
  int n = bytes_read;
  if (n <= 1) {
    is_raw = 1;
    comp_size = n;
    std::memcpy(host_out, host_in, n);
    return;
  }

  if (std::memcmp(host_in, host_in + 1, n - 1) == 0) {
    is_raw = 2;
    comp_size = 1;
    host_out[0] = host_in[0];
    return;
  }

  CUDA_CHECK(cudaEventRecord(e_start, stream));
  CUDA_CHECK(
      cudaMemcpyAsync(d_data, host_in, n, cudaMemcpyHostToDevice, stream));

  int blocks = (n + 255) / 256;
  int rank_bits = (int)std::ceil(std::log2((double)n));
  int key_bits = std::min(64, rank_bits * 2);

  cub::DoubleBuffer<uint64_t> d_keys_db(d_keys, d_keys_alt);
  cub::DoubleBuffer<int> d_sa_db(d_sa, d_sa_alt);

  // PASS 0: 8-Byte Coarse Jumpstart (64-bit single-pass sort)
  sa_8byte_keys_kernel<<<blocks, 256, 0, stream>>>(
      d_data, d_keys_db.Current(), d_sa_db.Current(), n);

  size_t t_bytes = temp_storage_bytes;
  cub::DeviceRadixSort::SortPairs(d_temp_storage, t_bytes, d_keys_db,
                                  d_sa_db, n, 0, 64, stream);

  int *d_sa_final = d_sa_db.Current();

  sa_pass0_bucket_kernel<<<blocks, 256, 0, stream>>>(
      d_keys_db.Current(), d_diff, d_bwt, n);

  t_bytes = temp_storage_bytes;
  cub::DeviceScan::InclusiveScan(d_temp_storage, t_bytes, d_diff,
                                 d_unique_ranks, MaxOp(), n, stream);

  sa_set_rank_kernel<<<blocks, 256, 0, stream>>>(d_unique_ranks, d_sa_final,
                                                 d_rank, n);

  t_bytes = temp_storage_bytes;
  cub::DeviceSelect::Flagged(d_temp_storage, t_bytes,
                             thrust::counting_iterator<int>(0), d_bwt,
                             d_active_pos, d_primary_idx, n, stream);

  CUDA_CHECK(cudaMemcpyAsync(host_last_rank, d_primary_idx, sizeof(int),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  int m_active = *host_last_rank;
  bool sorted = (m_active == 0);

  // Active-set doubling from k = 8 over only the remaining tied suffixes
  if (!sorted) {
    int *curr_pos = d_active_pos;
    int *next_pos = d_active_pos_alt;

    int k = 8;
    while (k < n) {
      int active_blocks = (m_active + 255) / 256;

      sa_active_key_kernel<<<active_blocks, 256, 0, stream>>>(
          d_rank, curr_pos, d_sa_final, d_keys_db.Current(), d_active_sa, n,
          m_active, k % n, rank_bits);

      cub::DoubleBuffer<int> active_sa_db(d_active_sa, d_active_sa_alt);
      t_bytes = temp_storage_bytes;
      cub::DeviceRadixSort::SortPairs(d_temp_storage, t_bytes, d_keys_db,
                                      active_sa_db, m_active, 0, key_bits,
                                      stream);

      sa_active_bucket_kernel<<<active_blocks, 256, 0, stream>>>(
          d_keys_db.Current(), curr_pos, active_sa_db.Current(), d_sa_final,
          d_diff, d_bwt, m_active);

      t_bytes = temp_storage_bytes;
      cub::DeviceScan::InclusiveScan(d_temp_storage, t_bytes, d_diff,
                                     d_unique_ranks, MaxOp(), m_active,
                                     stream);

      sa_set_rank_kernel<<<active_blocks, 256, 0, stream>>>(
          d_unique_ranks, active_sa_db.Current(), d_rank, m_active);

      t_bytes = temp_storage_bytes;
      cub::DeviceSelect::Flagged(d_temp_storage, t_bytes, curr_pos, d_bwt,
                                 next_pos, d_primary_idx, m_active, stream);

      CUDA_CHECK(cudaMemcpyAsync(host_last_rank, d_primary_idx, sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      m_active = *host_last_rank;
      std::swap(curr_pos, next_pos);

      if (m_active == 0) {
        sorted = true;
        break;
      }

      k *= 2;
    }
  }

  if (!sorted) {
    // Input is strictly periodic (period P < n), so suffix ranks cannot be
    // unique. Inverse BWT pointer jumping requires a single cycle of length n,
    // so fall back to raw mode.

    is_raw = 1;
    comp_size = n;
    std::memcpy(host_out, host_in, n);
    CUDA_CHECK(cudaEventRecord(e_end, stream));
    cudaStreamSynchronize(stream);
    return;
  }

  extract_bwt_kernel<<<blocks, 256, 0, stream>>>(d_sa_final, d_data,
                                                 d_bwt, d_primary_idx, n);
  CUDA_CHECK(cudaMemcpyAsync(&primary_idx, d_primary_idx, sizeof(int),
                             cudaMemcpyDeviceToHost, stream));

  num_chunks = (n + mini_chunk_size - 1) / mini_chunk_size;
  int z_blocks = (num_chunks + threads_comp - 1) / threads_comp;

  CUDA_CHECK(cudaMemsetAsync(d_hist, 0, 257 * sizeof(uint32_t), stream));

  size_t zrle_smem = (size_t)threads_comp * 260;
  zrle_encode_kernel<<<z_blocks, threads_comp, zrle_smem, stream>>>(
      d_bwt, d_out_symbols, d_chunk_sym_lens, d_hist, n, mini_chunk_size,
      threads_comp);
  build_tans_all_kernel<<<1, 257, 0, stream>>>(
      d_hist, d_p, d_prefix_p, d_max_x, d_symbol_spread, d_enc_table,
      d_dec_table, d_dec_symbol, d_next_state, L, 257);
  CUDA_CHECK(cudaMemsetAsync(d_overflow_flag, 0, sizeof(uint32_t), stream));
  CUDA_CHECK(cudaMemsetAsync(d_chunk_bit_lens, 0, num_chunks * sizeof(uint32_t), stream));
  tabled_encode_kernel<<<z_blocks, threads_comp, (L + 771) * sizeof(int),
                         stream>>>(d_out_symbols, d_chunk_sym_lens, d_out_words,
                                   d_chunk_bit_lens, d_p, d_prefix_p, d_max_x,
                                   d_enc_table, num_chunks, mini_chunk_size,
                                   max_words, L, d_overflow_flag);
  CUDA_CHECK(cudaMemcpyAsync(host_overflow_flag, d_overflow_flag,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));

  int c_blocks = (num_chunks + 255) / 256;
  bit_to_word_kernel<<<c_blocks, 256, 0, stream>>>(
      d_chunk_bit_lens, d_chunk_word_lens, num_chunks);

  CUDA_CHECK(cudaMemsetAsync(d_word_offsets, 0, sizeof(uint32_t), stream));
  t_bytes = temp_storage_bytes;
  cub::DeviceScan::InclusiveSum(d_temp_storage, t_bytes, d_chunk_word_lens,
                                d_word_offsets + 1, num_chunks, stream);

  uint32_t total_w = 0;
  CUDA_CHECK(cudaMemcpyAsync(&total_w, d_word_offsets + num_chunks,
                             sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  total_words = (int)total_w;

  uint32_t b_len_bits = num_chunks * 4;
  uint32_t b_len_dec = L * 4;
  uint32_t b_len_words = total_words * 8;
  uint32_t header_total = 4 + b_len_bits + (b_len_dec * 2) + b_len_words;

  if (*host_overflow_flag != 0 || header_total >= (uint32_t)n) {
    // Bitstream overflow or expansion detected -> Fallback to Raw Mode!
    is_raw = 1;
    comp_size = n;
    std::memcpy(host_out, host_in, n);
    CUDA_CHECK(cudaEventRecord(e_end, stream));
    cudaStreamSynchronize(stream);
    return;
  }

  if (num_chunks > 0) {
    dense_pack_kernel<<<z_blocks, threads_comp, 0, stream>>>(
        d_out_words, d_word_offsets, d_chunk_word_lens, d_dense_words,
        num_chunks, max_words);
  }

  is_raw = 0;

  uint32_t n_chunks_val = num_chunks;
  CUDA_CHECK(cudaMemcpyAsync(d_payload, &n_chunks_val, 4,
                             cudaMemcpyHostToDevice, stream));
  int offset = 4;

  if (b_len_bits > 0) {
    CUDA_CHECK(cudaMemcpyAsync(d_payload + offset, d_chunk_bit_lens, b_len_bits,
                               cudaMemcpyDeviceToDevice, stream));
    offset += b_len_bits;
  }
  CUDA_CHECK(cudaMemcpyAsync(d_payload + offset, d_dec_table, b_len_dec,
                             cudaMemcpyDeviceToDevice, stream));
  offset += b_len_dec;
  CUDA_CHECK(cudaMemcpyAsync(d_payload + offset, d_dec_symbol, b_len_dec,
                             cudaMemcpyDeviceToDevice, stream));
  offset += b_len_dec;

  if (b_len_words > 0) {
    CUDA_CHECK(cudaMemcpyAsync(d_payload + offset, d_dense_words, b_len_words,
                               cudaMemcpyDeviceToDevice, stream));
    offset += b_len_words;
  }

  comp_size = offset;

  CUDA_CHECK(cudaMemcpyAsync(host_out, d_payload, comp_size,
                             cudaMemcpyDeviceToHost, stream));

  CUDA_CHECK(cudaEventRecord(e_end, stream));
  cudaStreamSynchronize(stream);
}

DecompressionContext::DecompressionContext(int macro_bytes, int mini_bytes,
                                           int state_L) {
  macro_size = macro_bytes;
  mini_size = mini_bytes;
  L = state_L;

  max_chunks = (macro_size + mini_size - 1) / mini_size;
  max_words = (int)(mini_size * 1.5 / 8) + 80;

  size_t payload_alloc_size =
      macro_size + (size_t)max_chunks * max_words * sizeof(uint64_t) + 65536;

  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  CUDA_CHECK(cudaMallocHost(&host_in, payload_alloc_size));
  CUDA_CHECK(cudaMallocHost(&host_out, macro_size));

  // Pinned host scalars for async copy safety
  CUDA_CHECK(cudaMallocHost(&host_uncomp_size, sizeof(int)));
  CUDA_CHECK(cudaMallocHost(&host_primary_idx, sizeof(int)));

  CUDA_CHECK(cudaMalloc(&d_data, macro_size));
  CUDA_CHECK(cudaMalloc(&d_bwt, macro_size));
  CUDA_CHECK(cudaMalloc(&d_keys, macro_size * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_keys_alt, macro_size * sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_primary_idx, sizeof(int)));

  CUDA_CHECK(cudaMalloc(&d_global_LF, macro_size * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_JD_in, macro_size * sizeof(int2)));
  CUDA_CHECK(cudaMalloc(&d_JD_out, macro_size * sizeof(int2)));

  CUDA_CHECK(cudaMalloc(&d_chunk_bit_lengths, max_chunks * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_chunk_word_lens, max_chunks * sizeof(uint32_t)));

  size_t dec_bytes = L * sizeof(int) * 2;
  CUDA_CHECK(cudaMalloc(&d_decoding_table, dec_bytes));
  d_decoding_symbol = d_decoding_table + L;

  CUDA_CHECK(cudaMalloc(&d_word_offsets, (max_chunks + 1) * sizeof(uint32_t)));
  CUDA_CHECK(
      cudaMalloc(&d_dense_words, max_chunks * max_words * sizeof(uint64_t)));

  CUDA_CHECK(cudaMalloc(&d_offsets, sizeof(uint64_t)));
  CUDA_CHECK(cudaMemsetAsync(d_offsets, 0, sizeof(uint64_t), stream));
  CUDA_CHECK(cudaMalloc(&d_sizes, sizeof(int)));

  CUDA_CHECK(cudaMalloc(&d_payload, payload_alloc_size));

  size_t sort_bytes = 0, scan_bytes = 0;
  cub::DoubleBuffer<uint64_t> d_keys_db(d_keys, d_keys_alt);
  cub::DoubleBuffer<int> d_sa_db(reinterpret_cast<int *>(d_JD_in),
                                 reinterpret_cast<int *>(d_JD_out));
  cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_keys_db, d_sa_db,
                                  macro_size, 0, 64, stream);
  cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, d_chunk_word_lens,
                                d_word_offsets, max_chunks, stream);

  temp_storage_bytes = std::max(sort_bytes, scan_bytes) + 65536;
  CUDA_CHECK(cudaMalloc(&d_temp_storage, temp_storage_bytes));

#if CUDART_VERSION >= 11000
  if (cudaDeviceGetLimit(&orig_l2_limit, cudaLimitPersistingL2CacheSize) ==
          cudaSuccess &&
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, dec_bytes) ==
          cudaSuccess) {
    l2_modified = true;
    cudaStreamAttrValue attr;
    std::memset(&attr, 0, sizeof(attr));
    attr.accessPolicyWindow.base_ptr = (void *)d_decoding_table;
    attr.accessPolicyWindow.num_bytes = dec_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f; // 100% L2 Persistence Preference
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow,
                               &attr) != cudaSuccess) {
      cudaGetLastError();
    }
  } else {
    cudaGetLastError();
  }
#endif

  // -------------------------------------------------------------------------
  // PRE-CAPTURE: Inverse BWT CUDA Graph for full-size macro chunks
  // Eliminates ~30 kernel launch overheads per decompression (~150-300us)
  // -------------------------------------------------------------------------
  CUDA_CHECK(cudaStreamSynchronize(stream));
  {
    *host_uncomp_size = macro_size;
    *host_primary_idx = 0;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));

    CUDA_CHECK(cudaMemcpyAsync(d_sizes, host_uncomp_size, sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_primary_idx, host_primary_idx, sizeof(int),
                               cudaMemcpyHostToDevice, stream));

    int hist_blocks = (macro_size + 4095) / 4096;
    uint32_t *d_block_hist = reinterpret_cast<uint32_t *>(d_keys);
    uint32_t *d_block_offsets = reinterpret_cast<uint32_t *>(d_keys_alt);

    bwt_block_hist_kernel<<<hist_blocks, 256, 0, stream>>>(
        d_bwt, d_block_hist, macro_size, hist_blocks);

    size_t t_bytes = temp_storage_bytes;
    cub::DeviceScan::ExclusiveSum(d_temp_storage, t_bytes, d_block_hist,
                                  d_block_offsets, 256 * hist_blocks, stream);

    bwt_scatter_lf_kernel<<<hist_blocks, 256, 0, stream>>>(
        d_bwt, d_block_offsets, d_global_LF, macro_size, hist_blocks);

    int num_anchors = (macro_size + 127) / 128;
    int total_anchors = num_anchors + 1;
    int anchor_blocks = (total_anchors + 255) / 256;
    int anchor_steps = (total_anchors > 1)
                           ? (int)std::ceil(std::log2((double)total_anchors))
                           : 0;

    anchor_init_kernel<<<anchor_blocks, 256, 0, stream>>>(
        d_global_LF, d_primary_idx, d_JD_in, macro_size, num_anchors);

    int2 *curr_JD = d_JD_in;
    int2 *next_JD = d_JD_out;
    for (int s = 0; s < anchor_steps; s++) {
      anchor_jump_step_kernel<<<anchor_blocks, 256, 0, stream>>>(
          curr_JD, next_JD, total_anchors);
      std::swap(curr_JD, next_JD);
    }

    anchor_scatter_kernel<<<anchor_blocks, 256, 0, stream>>>(
        curr_JD, d_global_LF, d_bwt, d_data, d_primary_idx, macro_size,
        num_anchors);

    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 11040
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
#else
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
  }

  CUDA_CHECK(cudaEventCreate(&e_start));
  CUDA_CHECK(cudaEventCreate(&e_end));
}

DecompressionContext::~DecompressionContext() {
  if (stream) {
    cudaStreamSynchronize(stream);
  }

#if CUDART_VERSION >= 11000
  if (l2_modified) {
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, orig_l2_limit);
    cudaGetLastError();
  }
#endif

  if (graph_exec) {
    cudaGraphExecDestroy(graph_exec);
    graph_exec = nullptr;
  }
  if (graph) {
    cudaGraphDestroy(graph);
    graph = nullptr;
  }
  if (stream) {
    cudaStreamDestroy(stream);
  }

  cudaFreeHost(host_in);
  cudaFreeHost(host_out);
  cudaFreeHost(host_uncomp_size);
  cudaFreeHost(host_primary_idx);

  cudaFree(d_data);
  cudaFree(d_bwt);
  cudaFree(d_keys);
  cudaFree(d_keys_alt);
  cudaFree(d_primary_idx);
  cudaFree(d_global_LF);
  cudaFree(d_JD_in);
  cudaFree(d_JD_out);
  cudaFree(d_chunk_bit_lengths);
  cudaFree(d_chunk_word_lens);
  cudaFree(d_decoding_table);
  cudaFree(d_word_offsets);
  cudaFree(d_dense_words);
  cudaFree(d_offsets);
  cudaFree(d_sizes);
  cudaFree(d_payload);
  cudaFree(d_temp_storage);

  cudaEventDestroy(e_start);
  cudaEventDestroy(e_end);
}

bool DecompressionContext::decompress_chunk(int threads_decomp,
                                            int mini_chunk_size) {
  if (comp_size <= 0 || uncomp_size <= 0 || uncomp_size > macro_size) {
    return false;
  }
  CUDA_CHECK(cudaEventRecord(e_start, stream));

  CUDA_CHECK(cudaMemcpyAsync(d_payload, host_in, comp_size,
                             cudaMemcpyHostToDevice, stream));

  if (is_raw == 1) {
    CUDA_CHECK(cudaMemcpyAsync(d_data, d_payload, comp_size,
                               cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_out, d_data, uncomp_size,
                               cudaMemcpyDeviceToHost, stream));
  } else if (is_raw == 2) {
    CUDA_CHECK(cudaMemsetAsync(d_data, host_in[0], uncomp_size, stream));
    CUDA_CHECK(cudaMemcpyAsync(host_out, d_data, uncomp_size,
                               cudaMemcpyDeviceToHost, stream));
  } else {
    num_chunks = (uncomp_size + mini_chunk_size - 1) / mini_chunk_size;

    int offset = 4;
    int b_len_bits = num_chunks * 4;
    if (b_len_bits > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_chunk_bit_lengths, d_payload + offset,
                                 b_len_bits, cudaMemcpyDeviceToDevice, stream));
    }
    offset += b_len_bits;

    int b_len_dec = L * 4;
    CUDA_CHECK(cudaMemcpyAsync(d_decoding_table, d_payload + offset, b_len_dec,
                               cudaMemcpyDeviceToDevice, stream));
    offset += b_len_dec;

    CUDA_CHECK(cudaMemcpyAsync(d_decoding_symbol, d_payload + offset, b_len_dec,
                               cudaMemcpyDeviceToDevice, stream));
    offset += b_len_dec;

    if (num_chunks > 0) {
      int c_blocks = (num_chunks + 255) / 256;
      bit_to_word_kernel<<<c_blocks, 256, 0, stream>>>(
          d_chunk_bit_lengths, d_chunk_word_lens, num_chunks);

      CUDA_CHECK(cudaMemsetAsync(d_word_offsets, 0, sizeof(uint32_t), stream));
      size_t t_bytes = temp_storage_bytes;
      cub::DeviceScan::InclusiveSum(d_temp_storage, t_bytes, d_chunk_word_lens,
                                    d_word_offsets + 1, num_chunks, stream);

      int header_bytes = 4 + b_len_bits + (2 * b_len_dec);
      int b_len_words =
          (comp_size > header_bytes) ? (comp_size - header_bytes) : 0;
      if (b_len_words > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_dense_words, d_payload + offset,
                                   b_len_words, cudaMemcpyDeviceToDevice,
                                   stream));
      }

      int blocks = (num_chunks + threads_decomp - 1) / threads_decomp;
      size_t smem_size = (2 * L * sizeof(int)) + (size_t)threads_decomp * 260;

      if (smem_size > 49152) {
        CUDA_CHECK(cudaFuncSetAttribute(
            (const void *)tabled_decode_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_size));
      }

      tabled_decode_kernel<<<blocks, threads_decomp, smem_size, stream>>>(
          d_dense_words, d_word_offsets, d_chunk_bit_lengths, d_bwt,
          d_decoding_table, d_decoding_symbol, uncomp_size, mini_chunk_size, L);
    }

    *host_uncomp_size = uncomp_size;
    *host_primary_idx = primary_idx;

    if (uncomp_size == macro_size && graph_exec) {
      CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(d_sizes, host_uncomp_size, sizeof(int),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_primary_idx, host_primary_idx, sizeof(int),
                                 cudaMemcpyHostToDevice, stream));

      int hist_blocks = (uncomp_size + 4095) / 4096;
      uint32_t *d_block_hist = reinterpret_cast<uint32_t *>(d_keys);
      uint32_t *d_block_offsets = reinterpret_cast<uint32_t *>(d_keys_alt);

      bwt_block_hist_kernel<<<hist_blocks, 256, 0, stream>>>(
          d_bwt, d_block_hist, uncomp_size, hist_blocks);

      size_t t_bytes = temp_storage_bytes;
      cub::DeviceScan::ExclusiveSum(d_temp_storage, t_bytes, d_block_hist,
                                    d_block_offsets, 256 * hist_blocks, stream);

      bwt_scatter_lf_kernel<<<hist_blocks, 256, 0, stream>>>(
          d_bwt, d_block_offsets, d_global_LF, uncomp_size, hist_blocks);

      int num_anchors = (uncomp_size + 127) / 128;
      int total_anchors = num_anchors + 1;
      int anchor_blocks = (total_anchors + 255) / 256;
      int anchor_steps = (total_anchors > 1)
                             ? (int)std::ceil(std::log2((double)total_anchors))
                             : 0;

      anchor_init_kernel<<<anchor_blocks, 256, 0, stream>>>(
          d_global_LF, d_primary_idx, d_JD_in, uncomp_size, num_anchors);

      int2 *curr_JD = d_JD_in;
      int2 *next_JD = d_JD_out;
      for (int s = 0; s < anchor_steps; s++) {
        anchor_jump_step_kernel<<<anchor_blocks, 256, 0, stream>>>(
            curr_JD, next_JD, total_anchors);
        std::swap(curr_JD, next_JD);
      }

      anchor_scatter_kernel<<<anchor_blocks, 256, 0, stream>>>(
          curr_JD, d_global_LF, d_bwt, d_data, d_primary_idx, uncomp_size,
          num_anchors);
    }

    CUDA_CHECK(cudaMemcpyAsync(host_out, d_data, uncomp_size,
                               cudaMemcpyDeviceToHost, stream));
  }

  CUDA_CHECK(cudaEventRecord(e_end, stream));
  return true;
}