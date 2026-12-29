/**
 * Copyright (C) 2023-2026, Advanced Micro Devices. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

 /** @file threads.c
 *
 *  @brief Multi-threaded compression and decompression support via SMP threads
 *
 *  This file contains the functions to setup, partition and destroy the compression
 *  decompression methods.
 *
 *  @author S. Biplab Raut
 */

#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <assert.h>
#include "api/types.h"
#include "api/aocl_compression.h"
#include "threads.h"
#include "utils/utils.h"

#ifdef AOCL_UNIT_TEST
static int aocl_get_max_threads_int(void) { return (int)aocl_get_max_threads(); }
int(*test_omp_get_max_threads_fp)(void) = aocl_get_max_threads_int;
#endif

/* The user-set max-thread cap is per application thread: two threads must be
 * able to hold independent caps (see api_gtest set_max_threads_common_4/5).
 * Under OpenMP this is expressed with threadprivate; under any other backend
 * (e.g. TBB, where _OPENMP is not defined) we fall back to a thread-local
 * storage qualifier so the same per-thread semantics hold. Without this, the
 * cap would become a shared global and concurrent setters would race. */
#if defined(_OPENMP)
static AOCL_INT32 aocl_user_max_threads_mt = 0;
#pragma omp threadprivate(aocl_user_max_threads_mt)
#elif defined(_MSC_VER)
static __declspec(thread) AOCL_INT32 aocl_user_max_threads_mt = 0;
#else
static __thread AOCL_INT32 aocl_user_max_threads_mt = 0;
#endif

AOCL_INT32 aocl_set_max_threads_mt(AOCL_INT32 max_threads)
{
    if (max_threads <= 0)
    {
        LOG_UNFORMATTED(ERR, logCtx, "Invalid input");
        return ERR_INVALID_INPUT;
    }

    aocl_user_max_threads_mt = max_threads;
    return 0;
}

AOCL_UINT32 aocl_get_max_threads_mt(void)
{
#ifndef AOCL_UNIT_TEST
    AOCL_UINT32 max_threads = aocl_get_max_threads();
#else
    AOCL_UINT32 max_threads = test_omp_max_threads_get();
#endif

    if (aocl_user_max_threads_mt > 0 && ((AOCL_UINT32)aocl_user_max_threads_mt < max_threads))
        return (AOCL_UINT32)aocl_user_max_threads_mt;

    return max_threads;
}

AOCL_INT32 aocl_setup_partition_internal(aocl_thread_group_t *thread_grp, 
                                      AOCL_CHAR *src, AOCL_CHAR *dst, AOCL_UINTP in_size,
                                      AOCL_UINTP out_size, AOCL_INT32 window_len,
                                      AOCL_INT32 window_factor)
{
    assert(thread_grp != NULL);
    if (window_len <= 0 || window_factor <= 0) 
    {
        LOG_UNFORMATTED(ERR, logCtx, "Invalid input");
        return ERR_INVALID_INPUT;
    }

    AOCL_UINT32 max_threads = aocl_get_max_threads_mt();
    AOCL_UINTP chunk_size =  (AOCL_UINTP)window_len * window_factor;

    thread_grp->src = src;
    thread_grp->dst = dst;
    thread_grp->src_size = in_size;
    thread_grp->dst_size = out_size;
    thread_grp->search_window_length = window_len;
    thread_grp->threads_info_list = NULL;
    thread_grp->rap_num_partitions = 0;
    thread_grp->rap_metadata_len = 0;

    if (thread_grp->src_size < chunk_size)
    {
        LOG_UNFORMATTED(DEBUG, logCtx, "Src size is small. Running on single thread.");
        //Single threaded execution for very small stream (< window_len * window_factor)
        thread_grp->num_threads = 1;
        thread_grp->common_part_src_size = thread_grp->src_size;
        thread_grp->leftover_part_src_bytes = 0;
    }
    else
    {
        //Find number of partitions in the src stream
        AOCL_UINTP num_parallel_partitions = thread_grp->src_size / chunk_size;
        AOCL_UINTP leftover_size = thread_grp->src_size % chunk_size;
        
        //Sufficiently large leftover bytes adds another thread for processing
        if (leftover_size >= chunk_size >> 1)
            num_parallel_partitions++;

        //Find number of threads to process the number of parallel partitions
        if (max_threads >= num_parallel_partitions)
            //Use only upto num_parallel_partitions threads
            thread_grp->num_threads = num_parallel_partitions;
        else
            //Use all the available threads
            thread_grp->num_threads = max_threads;
        LOG_FORMATTED(INFO, logCtx, "Number of threads set to %u", thread_grp->num_threads);

        //Tentative partitioning. Actual partitioning is done at thread level
        thread_grp->common_part_src_size = thread_grp->src_size /
                                                thread_grp->num_threads;
        thread_grp->leftover_part_src_bytes = thread_grp->src_size %
                                                thread_grp->num_threads;
    }
    return 0;
}

#ifdef AOCL_UNIT_TEST
/* Test hook: force aocl_setup_parallel_compress_mt() to fail, to exercise codec
 * error propagation for setup failures that cannot otherwise be triggered. */
static volatile AOCL_INT32 test_setup_parallel_compress_mt_fail = 0;
void test_setup_parallel_compress_mt_fail_set(AOCL_INT32 fail)
{
    test_setup_parallel_compress_mt_fail = fail;
}
#endif

AOCL_INT32 aocl_setup_parallel_compress_mt(aocl_thread_group_t *thread_grp, 
                                      AOCL_CHAR *src, AOCL_CHAR *dst, AOCL_UINTP in_size,
                                      AOCL_UINTP out_size, AOCL_INT32 window_len,
                                      AOCL_INT32 window_factor)
{
    if (dst == NULL) 
    {
        LOG_UNFORMATTED(ERR, logCtx, "Invalid input");
        return ERR_INVALID_INPUT;
    }

#ifdef AOCL_UNIT_TEST
    if (test_setup_parallel_compress_mt_fail)
    {
        thread_grp->threads_info_list = NULL;
        return ERR_MEMORY_ALLOC;
    }
#endif

    AOCL_INT32 res = aocl_setup_partition_internal(thread_grp, src, dst, in_size, out_size, window_len, window_factor);
    if (res != 0)
        return res;

#ifdef AOCL_THREADS_LOG
    printf("Input stream size: [%td], common_part_src_size: [%ld], leftover_part_src_bytes: [%ld]\n",
        thread_grp->src_size, thread_grp->common_part_src_size, thread_grp->leftover_part_src_bytes);
    printf("Number of max threads: [%u], Number of threads set for execution: [%d]\n",
        aocl_get_max_threads(), thread_grp->num_threads);
#endif

    AOCL_INT32 rap_frame_len = 0;
    if (thread_grp->num_threads == 1)
        return rap_frame_len;

    /* The RAP frame (header written below plus the per-partition entries that
     * the codec writes after compression) is placed at the start of dst.
     * Ensure dst can hold it before any write, and before allocating so that
     * nothing leaks on this error path. */
    rap_frame_len = RAP_FRAME_LEN_WITH_DECOMP_LENGTH(thread_grp->num_threads, 0);
    if (thread_grp->dst_size < (AOCL_UINTP)rap_frame_len)
    {
        LOG_UNFORMATTED(ERR, logCtx, "Destination buffer too small for RAP frame");
        return ERR_COMPRESSION_INVALID_OUTPUT;
    }

    //Allocate threads list to hold references to threads_info
    thread_grp->threads_info_list = (aocl_thread_info_t*)malloc(
                    sizeof(aocl_thread_info_t) * thread_grp->num_threads);
                    
    if (thread_grp->threads_info_list == NULL) {
        LOG_UNFORMATTED(ERR, logCtx, "Memory allocation failed");
        return ERR_MEMORY_ALLOC;
    }
    
    memset(thread_grp->threads_info_list, 0, 
                    sizeof(aocl_thread_info_t) * thread_grp->num_threads);
    for (AOCL_UINT32 thread_id = 0; thread_id < thread_grp->num_threads; ++thread_id)
    {
        /* Set to 1 by default.
         * Reset to 0 when thread gets spawned and completes its task successfully.*/
        thread_grp->threads_info_list[thread_id].is_error = 1;
    }

    /* dst is caller provided and may be unaligned: write fields with memcpy. */
    AOCL_INT64 magic_word = (AOCL_INT64)RAP_MAGIC_WORD;
    AOCL_UINT32 rap_metadata_len = (AOCL_UINT32)rap_frame_len;
    AOCL_UINT32 num_threads = thread_grp->num_threads;
    memcpy(dst, &magic_word, RAP_MAGIC_WORD_BYTES); //For storing the magic word
    dst += RAP_MAGIC_WORD_BYTES;
    memcpy(dst, &rap_metadata_len, RAP_METADATA_LEN_BYTES); //For storing the total RAP frame length
    dst += RAP_METADATA_LEN_BYTES;
    memcpy(dst, &num_threads, sizeof(num_threads)); //For storing the no. of main (2 bytes) and child (2 bytes, 0) threads

    return rap_frame_len;
}

AOCL_INT32 aocl_do_partition_compress_mt(aocl_thread_group_t *thread_grp,
                                   aocl_thread_info_t *cur_thread_info,
                                   AOCL_UINTP cmpr_bound_pad, AOCL_UINT32 thread_id)
{
    assert(thread_grp != NULL);
    assert(cur_thread_info != NULL);
    cur_thread_info->partition_src = thread_grp->src + 
                                (thread_grp->common_part_src_size * thread_id);
    cur_thread_info->thread_id = thread_id;

    if (thread_id != (thread_grp->num_threads - 1))
        cur_thread_info->partition_src_size = thread_grp->common_part_src_size;
    else
        cur_thread_info->partition_src_size = thread_grp->common_part_src_size +
                                        thread_grp->leftover_part_src_bytes;
    
    cur_thread_info->dst_trap_size = cur_thread_info->partition_src_size +
                                        cmpr_bound_pad;

    cur_thread_info->dst_trap = (AOCL_CHAR *)malloc(cur_thread_info->dst_trap_size);

#ifdef AOCL_THREADS_LOG
    printf("aocl_do_partition_compress_mt(): thread id: [%d] dest_trap_size [%td]\n",
        cur_thread_info->thread_id, cur_thread_info->dst_trap_size);
#endif

    if (cur_thread_info->dst_trap == NULL) 
    {
        LOG_UNFORMATTED(ERR, logCtx, "Memory allocation failed");
        return ERR_MEMORY_ALLOC;
    }

    cur_thread_info->next = NULL;//Unused as of now

    return 0;
}

void aocl_destroy_parallel_compress_mt(aocl_thread_group_t *thread_grp)
{
    assert(thread_grp != NULL);
    if (thread_grp->threads_info_list)
    {
        AOCL_UINT32 thread_cnt;
        for (thread_cnt = 0; thread_cnt < thread_grp->num_threads; thread_cnt++)
        {
            if (thread_grp->threads_info_list[thread_cnt].dst_trap)
            {
                free(thread_grp->threads_info_list[thread_cnt].dst_trap);
                thread_grp->threads_info_list[thread_cnt].dst_trap = NULL;
            }
        }
        free(thread_grp->threads_info_list);
        thread_grp->threads_info_list = NULL;
    }
}

/* RAP header field readers. The source buffer is caller provided and may be
 * arbitrarily aligned, so fields are read with memcpy rather than through
 * casted pointer dereferences (unaligned access / strict aliasing UB). */
static inline AOCL_INT32 aocl_has_rap_magic_word(AOCL_CHAR const *src)
{
    AOCL_INT64 magic_word;
    memcpy(&magic_word, src, sizeof(magic_word));
    return (magic_word == (AOCL_INT64)RAP_MAGIC_WORD);
}

static inline AOCL_UINT32 aocl_read_rap_field_u32(AOCL_CHAR const *src)
{
    AOCL_UINT32 val;
    memcpy(&val, src, sizeof(val));
    return val;
}

/* Validates the RAP frame header fields after the magic word and size guards pass.
 * Precondition: src_size >= RAP_START_OF_PARTITIONS and src[0..7] == RAP_MAGIC_WORD.
 * On success, sets *rap_metadata_len_out and *num_main_threads_out; returns 0.
 * Returns -1 on any validation failure. */
static AOCL_INT32 aocl_validate_rap_header(AOCL_CHAR const *src, AOCL_UINTP src_size,
                                            AOCL_UINT32 *rap_metadata_len_out,
                                            AOCL_UINT32 *num_main_threads_out)
{
    AOCL_CHAR const *src_ptr = src + RAP_MAGIC_WORD_BYTES;
    AOCL_UINT32 rap_metadata_len = aocl_read_rap_field_u32(src_ptr);
    if (rap_metadata_len > src_size) {
        LOG_UNFORMATTED(ERR, logCtx, "RAP metadata length exceeds source buffer size");
        return -1;
    }
    /* The RAP frame length is returned to callers as AOCL_INT32. Reject values
     * that would wrap to a negative length or alias an error code. */
    if (rap_metadata_len > (AOCL_UINT32)INT_MAX) {
        LOG_UNFORMATTED(ERR, logCtx, "RAP metadata length exceeds supported range");
        return -1;
    }
    AOCL_UINT32 num_main_threads = aocl_read_rap_field_u32(src_ptr + RAP_METADATA_LEN_BYTES);
    if (num_main_threads == 0) {
        LOG_UNFORMATTED(ERR, logCtx, "Invalid main thread count value in RAP frame");
        return -1;
    }
    if (num_main_threads > (src_size - RAP_START_OF_PARTITIONS) / RAP_DATA_BYTES_WITH_DECOMP_LEN) {
        LOG_UNFORMATTED(ERR, logCtx, "RAP frame partition entries exceed source buffer size");
        return -1;
    }
    AOCL_UINTP expected_frame_len = (AOCL_UINTP)RAP_START_OF_PARTITIONS +
        ((AOCL_UINTP)num_main_threads * RAP_DATA_BYTES_WITH_DECOMP_LEN);
    if (rap_metadata_len < expected_frame_len) {
        LOG_UNFORMATTED(ERR, logCtx, "RAP metadata length inconsistent with partition count");
        return -1;
    }
    *rap_metadata_len_out = rap_metadata_len;
    *num_main_threads_out = num_main_threads;
    return 0;
}

AOCL_INT32 aocl_setup_parallel_decompress_mt(aocl_thread_group_t* thread_grp,
                                        AOCL_CHAR* src, AOCL_CHAR* dst, AOCL_UINTP in_size,
                                        AOCL_UINTP out_size, AOCL_INT32 use_ST_decompressor)
{
    assert(thread_grp != NULL);
    if (src == NULL)
    {
        LOG_UNFORMATTED(ERR, logCtx, "Invalid input");
        return ERR_INVALID_INPUT;
    }

    AOCL_CHAR* src_base;
    AOCL_UINT32 rap_metadata_len;
    AOCL_UINT32 max_threads = aocl_get_max_threads_mt();

    thread_grp->src = src;
    thread_grp->dst = dst;
    thread_grp->src_size = in_size;
    thread_grp->dst_size = out_size;
    thread_grp->threads_info_list = NULL;
    /* No RAP partitions until a RAP header is validated below. */
    thread_grp->rap_num_partitions = 0;
    thread_grp->rap_metadata_len = 0;

    src_base = thread_grp->src;

    if ((thread_grp->src_size < RAP_START_OF_PARTITIONS) ||
        !aocl_has_rap_magic_word(src_base))
    {
        //Stream is very small or not in multi-threaded RAP format
        //Decompress in single threaded mode
        thread_grp->num_threads = 1;
        rap_metadata_len = 0;
    }
    else
    {
        AOCL_UINT32 num_main_threads;
        if (aocl_validate_rap_header(src_base, in_size, &rap_metadata_len, &num_main_threads) != 0)
            return -1;

        /* Retain the validated partition table bounds. aocl_do_partition_decompress_mt
         * checks partition ids against these before reading any partition entry. */
        thread_grp->rap_num_partitions = num_main_threads;
        thread_grp->rap_metadata_len = rap_metadata_len;

        if (use_ST_decompressor == 1)
            return rap_metadata_len;
        
        //Find number of threads to process the number of parallel partitions
        AOCL_UINT32 part_per_thread = 1;
        AOCL_UINT32 part_per_thread_rem = 0;
        if (max_threads >= num_main_threads)
            //Use exactly num_main_threads threads
            thread_grp->num_threads = num_main_threads;
        else
        {
            //When max_threads is lesser than num_main_threads, multi partitions are 
            //assigned to each thread as a linked list using next pointer
            thread_grp->num_threads = max_threads;
            part_per_thread = num_main_threads / max_threads;
            part_per_thread_rem = num_main_threads % max_threads;
        }
            
        LOG_FORMATTED(INFO, logCtx, "Number of threads set to %u", thread_grp->num_threads);

        if (thread_grp->num_threads == 1) //process in a single thread
            return rap_metadata_len;

        //Tentative partitioning. Actual partitioning is done at thread level
        assert(part_per_thread >= 1);
        thread_grp->common_part_src_size = thread_grp->dst_size /
            num_main_threads;
        thread_grp->leftover_part_src_bytes = thread_grp->dst_size %
            num_main_threads;

        //Allocate threads list to hold references to threads_info
        thread_grp->threads_info_list = (aocl_thread_info_t*)malloc(
            sizeof(aocl_thread_info_t) * num_main_threads);
        
        if (thread_grp->threads_info_list == NULL) 
            {
                LOG_UNFORMATTED(ERR, logCtx, "Memory allocation failed");
                return ERR_MEMORY_ALLOC;
            }
        
        memset(thread_grp->threads_info_list, 0, //needed to ensure pointer related checks behave as expected
            sizeof(aocl_thread_info_t) * num_main_threads);

        if (part_per_thread == 1 && part_per_thread_rem == 0) 
        { //max_threads >= num_main_threads
            for (AOCL_UINT32 thread_id = 0; thread_id < thread_grp->num_threads; ++thread_id) 
            {
                thread_grp->threads_info_list[thread_id].thread_id = thread_id;
                /* Set to 1 by default.
                * Reset to 0 when thread gets spawned and completes its task successfully.*/
                thread_grp->threads_info_list[thread_id].is_error = 1;
            }
        }
        else
        { //max_threads < num_main_threads 
            /*  
             * num_main_threads     : Threads used during compression
             * max_threads          : Threads available now for decompression
             * part_per_thread      : These many partitions must be evenly distributed among threads
             * part_per_thread_rem  : Assign 1 each to first 'part_per_thread_rem' threads
             * 
             * Example with num_main_threads = 6, max_threads (thread_grp->num_threads) = 2:
             * cpr partitions : P0, P01, P02, P1, P11, P12
             * dpr threads    : T0, T1
             * T0 needs to process : P0, P01, P02
             * T1 needs to process : P1, P11, P12
             * 
             * Data for each partition is stored in thread_grp->threads_info_list in this order:
             * | P0 | P1 | P01 | P02 | P11 | P12 | 
             * 
             * Assignment of partitions to threads (serial_thread_id):
             * dpr threads          : |  T0 |  T1 |  T0 |  T0 |  T1 |  T1 |
             * threads_info_list    : |  P0 |  P1 | P01 | P02 | P11 | P12 |
             * pointer to next node : | P01 | P11 | P02 |   - | P12 |   - |
             * serial_thread_id     : |   0 |   3 |   1 |   2 |   4 |   5 |
             * 
             * As partitions are assigned based on serial_thread_id in aocl_do_partition_decompress_mt(),
             * dpr threads will process consecutive partitions:
             * T0 : 0, 1, 2
             * T1 : 3, 4, 5
            */

            //First thread_grp->num_threads slots hold data for first set of partitions to be processed by each thread 
            aocl_thread_info_t* ti_ptr = thread_grp->threads_info_list + thread_grp->num_threads;
            //Subsequent slots are linked to members of thread_grp->threads_info_list
            AOCL_UINT32 part_rem = part_per_thread_rem;
            AOCL_UINT32 serial_thread_id = 0;
            for (AOCL_UINT32 thread_id = 0; thread_id < thread_grp->num_threads; ++thread_id) 
            {
                AOCL_UINT32 part_cur = part_per_thread - 1; //1 partition for head node, assign rest to linked list
                aocl_thread_info_t* ti_cur = &thread_grp->threads_info_list[thread_id];
                ti_cur->thread_id = serial_thread_id++;
                ti_cur->is_error = 1;
                while (part_cur--) 
                { //link consecutive partitions to linked list 
                    ti_cur->next = ti_ptr;
                    ti_cur = ti_cur->next;
                    ti_cur->thread_id = serial_thread_id++;
                    ti_cur->is_error = 1;
                    ti_ptr++;
                }
                if (part_rem) 
                { //link 1 additional partition
                    ti_cur->next = ti_ptr;
                    ti_cur = ti_cur->next;
                    ti_cur->thread_id = serial_thread_id++;
                    ti_cur->is_error = 1;
                    ti_ptr++;
                    part_rem--;
                }
                ti_cur->next = NULL;
            }
            assert(ti_ptr == (thread_grp->threads_info_list + num_main_threads));
        }

    }
    return rap_metadata_len;
}

// Returns the destination buffer offset for a thread by summing the decompressed sizes of previous threads
// Precondition: entries [0, thread_id) lie within the validated RAP frame.
static AOCL_UINTP aocl_calculate_dst_offset_internal(AOCL_CHAR const *source, AOCL_INT32 thread_id)
{
   source = source + RAP_START_OF_PARTITIONS;
   /* Accumulate in 64-bit to detect overflow before truncating to AOCL_UINTP.
    * Each per-partition decomp_len is untrusted (UINT32); summing even two
    * maximum-value fields overflows a 32-bit accumulator on ILP32 targets. */
   AOCL_UINT64 len = 0;
   for(AOCL_INT32 i = 0; i < thread_id; i++)
   {
      len += aocl_read_rap_field_u32(source + RAP_DATA_BYTES);
      source += RAP_DATA_BYTES_WITH_DECOMP_LEN;
   }
   /* Reject if the sum cannot be represented in a pointer-sized offset. */
   if (len > (AOCL_UINT64)SIZE_MAX)
      return (AOCL_UINTP)SIZE_MAX; /* sentinel: callers' dst_size check will reject */
   return (AOCL_UINTP)len;
}

/*
 * aocl_do_partition_decompress_mt() — API contract
 *
 * Sets up cur_thread_info for one decompression thread by reading partition
 * metadata from the RAP frame embedded in thread_grp->src.
 *
 * dst_size contract (thread_grp->dst_size):
 *   The caller always supplies the destination buffer size (0 means a
 *   zero-length buffer). This function validates that (dst_offset +
 *   dst_trap_size) fits within dst_size and returns INSUFFICIENT_DST_SPACE if
 *   the partition would overflow the destination buffer. The check is
 *   unconditional and fail-closed: there is no "skip the bounds check" mode, so
 *   no dst_size value can disable the per-partition write bound.
 *
 * Return values:
 *   AOCL_MT_DECOMP_PARTITION_SUCCESS          (0)  — dst_trap and all fields valid.
 *   AOCL_MT_DECOMP_PARTITION_EMPTY_SRC        (1)  — partition_src_size == 0; dst_trap is NULL.
 *   AOCL_MT_DECOMP_PARTITION_ERR_INSUFFICIENT_DST_SPACE (-1)
 *       The partition cannot be written safely: it would overflow the
 *       destination buffer (dst_offset + dst_trap_size > dst_size), the
 *       cumulative offset overflowed (dst_offset == SIZE_MAX sentinel), or the
 *       destination is NULL. dst_trap is NOT set (left NULL); all checks run
 *       before the dst_trap pointer is formed.
 *   AOCL_MT_DECOMP_PARTITION_ERR_INVALID_RAP_FRAME (-2)
 *       RAP partition metadata is inconsistent with the source buffer.
 *       dst_trap is NOT set (NULL). Callers must not dereference dst_trap.
 */
AOCL_INT32 aocl_do_partition_decompress_mt(const aocl_thread_group_t* thread_grp,
                                      aocl_thread_info_t* cur_thread_info, AOCL_UINT32 thread_id)
{
    assert(thread_grp != NULL);
    assert(cur_thread_info != NULL);
    memset(cur_thread_info, 0, sizeof(aocl_thread_info_t)); //needed to ensure pointer related checks behave as expected

    /* Validate the partition id against the RAP frame validated at setup before
     * computing its entry offset or reading any partition metadata.
     * thread_id < rap_num_partitions <= (src_size - RAP_START_OF_PARTITIONS) /
     * RAP_DATA_BYTES_WITH_DECOMP_LEN, so the entry-end computation cannot overflow. */
    if (thread_grp->src == NULL ||
        thread_id >= thread_grp->rap_num_partitions ||
        thread_grp->rap_metadata_len > thread_grp->src_size ||
        /* end of entry thread_id; argument parenthesized (the macro does not) */
        (AOCL_UINTP)RAP_FRAME_LEN_WITH_DECOMP_LENGTH(((AOCL_UINTP)thread_id + 1), 0) >
            (AOCL_UINTP)thread_grp->rap_metadata_len) {
        LOG_FORMATTED(ERR, logCtx, "Thread %u: Partition id out of range of RAP frame", thread_id);
        return AOCL_MT_DECOMP_PARTITION_ERR_INVALID_RAP_FRAME;
    }

    AOCL_UINTP cur_rap_pos = (AOCL_UINTP)RAP_START_OF_PARTITIONS +
                            ((AOCL_UINTP)thread_id * RAP_DATA_BYTES_WITH_DECOMP_LEN);

    AOCL_UINT32 partition_offset = aocl_read_rap_field_u32(thread_grp->src + cur_rap_pos);
    AOCL_UINT32 partition_size = aocl_read_rap_field_u32(thread_grp->src +
                                            cur_rap_pos + RAP_OFFSET_BYTES);

    if (partition_offset > thread_grp->src_size ||
        partition_size > thread_grp->src_size - partition_offset) {
        LOG_FORMATTED(ERR, logCtx, "Thread %u: Partition data exceeds source buffer", thread_id);
        return AOCL_MT_DECOMP_PARTITION_ERR_INVALID_RAP_FRAME;
    }

    cur_thread_info->partition_src = thread_grp->src + partition_offset;
    cur_thread_info->partition_src_size = partition_size;
    cur_thread_info->thread_id = thread_id;

    if (cur_thread_info->partition_src_size == 0)
    {
        LOG_FORMATTED(DEBUG, logCtx, "Partition size 0 for thread %u", thread_id);
        cur_thread_info->dst_trap = NULL;
        return AOCL_MT_DECOMP_PARTITION_EMPTY_SRC;
    }

    cur_thread_info->dst_trap_size = aocl_read_rap_field_u32(thread_grp->src +
                                        cur_rap_pos + RAP_DATA_BYTES);
    AOCL_UINTP dst_offset = aocl_calculate_dst_offset_internal(thread_grp->src, thread_id);

    /* Validate bounds (subtraction-safe) before forming dst_trap. Reject the
     * SIZE_MAX overflow sentinel from aocl_calculate_dst_offset_internal
     * explicitly (it is ambiguous with a real dst_size == SIZE_MAX). On failure
     * dst_trap stays NULL (cur_thread_info was memset at entry). */
    if (dst_offset == (AOCL_UINTP)SIZE_MAX ||
        dst_offset > thread_grp->dst_size ||
        cur_thread_info->dst_trap_size > thread_grp->dst_size - dst_offset) {
        LOG_FORMATTED(ERR, logCtx, "Thread %u: Decompression failed, destination buffer too small.", thread_id);
        return AOCL_MT_DECOMP_PARTITION_ERR_INSUFFICIENT_DST_SPACE;
    }

    /* Reject a NULL destination before the pointer arithmetic (NULL + offset is
     * undefined). A non-empty partition has already been established above
     * (partition_src_size != 0), so it cannot write into a NULL buffer. */
    if (thread_grp->dst == NULL) {
        return AOCL_MT_DECOMP_PARTITION_ERR_INSUFFICIENT_DST_SPACE;
    }

    /* Bounds valid and dst non-NULL: dst_offset <= dst_size, so in-object. */
    cur_thread_info->dst_trap = thread_grp->dst + dst_offset;

#ifdef AOCL_THREADS_LOG
    printf("aocl_do_partition_decompress_mt(): thread id: [%d]\n",
        cur_thread_info->thread_id);
#endif

    return AOCL_MT_DECOMP_PARTITION_SUCCESS;
}

void aocl_destroy_parallel_decompress_mt(aocl_thread_group_t* thread_grp)
{
    assert(thread_grp != NULL);

    if (thread_grp->threads_info_list)
    {
        free(thread_grp->threads_info_list);
        thread_grp->threads_info_list = NULL;
    }
}

AOCL_INT32 aocl_get_rap_frame_bound_mt(void) {
    AOCL_UINT32 max_threads = aocl_get_max_threads_mt();
    return RAP_FRAME_LEN_WITH_DECOMP_LENGTH(max_threads, 0); // upper bound of rap frame length in bytes based on max threads possible
}

AOCL_INT32 aocl_skip_rap_frame_mt(AOCL_CHAR* src, AOCL_UINTP src_size)
{
    if (src == NULL)
        return ERR_INVALID_INPUT;

    if ((src_size < RAP_START_OF_PARTITIONS) ||
        !aocl_has_rap_magic_word(src))
    {
        return 0; //Stream is very small or not in multi-threaded RAP format
    }
    else
    {
        AOCL_UINT32 rap_metadata_len, num_main_threads;
        if (aocl_validate_rap_header(src, src_size, &rap_metadata_len, &num_main_threads) != 0)
            return -1;
        return rap_metadata_len;
    }
}

AOCL_INT32 aocl_set_partition_stats_mt(aocl_thread_group_t *thread_grp,
                                    AOCL_UINTP in_size, AOCL_INT32 window_len, AOCL_INT32 window_factor)
{
    return aocl_setup_partition_internal(thread_grp, NULL /* src */, NULL /* dst */, in_size, 0 /* out_size */, window_len, window_factor);
}

#ifdef AOCL_UNIT_TEST
/* Functions to override omp_get_max_threads() for unit testing */
static int test_omp_max_threads = 1;
#if !defined(AOCL_ENABLE_THREADS) || defined(AOCL_USE_TBB)
static atomic_flag setup_test_omp_max_threads = ATOMIC_FLAG_INIT;
#endif
int omp_get_max_threads_manual(void) 
{
    return test_omp_max_threads;
}

int test_omp_max_threads_set(int max_threads) 
{
    int max_limit = (int)aocl_get_max_threads();
    if (max_threads > max_limit) 
    {
        return 0;
    }
    else 
    {
        AOCL_ENTER_CRITICAL(setup_test_omp_max_threads)
        test_omp_max_threads = max_threads;
        test_omp_get_max_threads_fp = omp_get_max_threads_manual;
        AOCL_EXIT_CRITICAL(setup_test_omp_max_threads)
        return 1;
    }
}

int test_omp_max_threads_get(void)
{
    int max_threads = 0;
    AOCL_ENTER_CRITICAL(setup_test_omp_max_threads)
    max_threads = test_omp_get_max_threads_fp();
    AOCL_EXIT_CRITICAL(setup_test_omp_max_threads)
    return max_threads;
}

void test_omp_max_threads_reset(void) 
{
    AOCL_ENTER_CRITICAL(setup_test_omp_max_threads)
    test_omp_max_threads = 1;
    test_omp_get_max_threads_fp = aocl_get_max_threads_int;
    AOCL_EXIT_CRITICAL(setup_test_omp_max_threads)
}
#endif
