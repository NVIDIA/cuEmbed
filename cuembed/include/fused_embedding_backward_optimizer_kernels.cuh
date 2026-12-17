/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! \file
#ifndef CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_KERNELS_CUH_
#define CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_KERNELS_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "cuembed/include/fused_embedding_backward_optimizer_ops.cuh"

namespace cuembed {

/**
 * fused_reduce_step -- main reduce + in-slice apply.
 *
 * One CTA owns a contiguous nnz-slice of size kSliceSize.  Walks
 * it accumulating grad_output rows by their sorted source-row id (t_rows),
 * and on segment end either applies the optimizer to the full row or
 * atomicAdds the partial sum into border_grad (for rows whose segment
 * straddles a slice boundary; apply_border picks those up after the grid
 * drains).
 *
 * Padding-row contract is compile-time-gated by PaddingPolicy::kSkipRow0:
 *   - SkipRow0 (SparseAdam): row 0 is skipped.
 *   - ApplyRow0 (Apex Adam): row 0 is processed like any other row
 *     (nn.Embedding(padding_idx=0) zeroes row-0 gradients in this mode).
 */
template <int kSliceSize,
          int kElemsPerLoad,
          typename IndexT,
          typename Optimizer,
          typename PaddingPolicy,
          typename GradT,
          typename StateT,
          typename GradOutputT = GradT>
__launch_bounds__(256, Optimizer::kMinBlocksPerSm) __global__
    void fused_reduce_step(GradT* __restrict__ weights,
                           StatePtrs<StateT, Optimizer::K> states,
                           const GradOutputT* __restrict__ grad_output,
                           const IndexT* __restrict__ t_rows,
                           const IndexT* __restrict__ t_cols,
                           const IndexT* __restrict__ remapped,
                           float* __restrict__ border_grad,
                           const int nnz,
                           const int embed_width,
                           typename Optimizer::HyperT h) {
  static_assert(kElemsPerLoad == 8, "v1 only supports kElemsPerLoad == 8.");
  constexpr bool kSkipRow0 = PaddingPolicy::kSkipRow0;

  // Slice bounds in 64-bit: threads of the last CTA past the end, and the end
  // of the last slice, can pass INT_MAX when nnz is near it.
  const int64_t slice_id =
      static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int64_t slc_start64 = slice_id * kSliceSize;
  if (slc_start64 >= nnz) return;
  const int slc_start = static_cast<int>(slc_start64);
  const int slc_end = static_cast<int>(
      min(slc_start64 + kSliceSize, static_cast<int64_t>(nnz)));

  const int tid = threadIdx.x;
  const int base = tid * kElemsPerLoad;

  const IndexT first_row = __ldg(&t_rows[slc_start]);
  const bool first_is_partial =
      (slc_start > 0) && (__ldg(&t_rows[slc_start - 1]) == first_row);

  Acc8 acc = ZeroAcc8();
  bool seg_is_first_in_slice = true;

  for (int i = slc_start; i < slc_end; ++i) {
    const IndexT col_i = __ldg(&t_cols[i]);
    const IndexT row_i = __ldg(&t_rows[i]);

    const int64_t g_off =
        static_cast<int64_t>(col_i) * static_cast<int64_t>(embed_width) + base;
    Acc8AddVec8<GradOutputT>(acc, grad_output + g_off);

    const bool is_last_in_slice = (i == slc_end - 1);
    const bool natural_row_change =
        !is_last_in_slice && (__ldg(&t_rows[i + 1]) != row_i);
    const bool segment_ends_here = natural_row_change || is_last_in_slice;
    if (!segment_ends_here) continue;

    bool partial_write;
    if (seg_is_first_in_slice && first_is_partial) {
      partial_write = true;
    } else if (is_last_in_slice && !natural_row_change) {
      const bool crosses_next =
          (slc_end < nnz) && (__ldg(&t_rows[slc_end]) == row_i);
      partial_write = crosses_next;
    } else {
      partial_write = false;
    }

    // 2-arm apply branch (partial-write vs. full Optimizer apply), wrapped
    // in a compile-time row-0 guard for SparseAdam.  A 3-arm shape leaves
    // an extra live predicate that forces the accumulator to spill under
    // __launch_bounds__.
    bool apply_segment = true;
    if constexpr (kSkipRow0) {
      apply_segment = (row_i != 0);
    }
    if (apply_segment) {
      if (partial_write) {
        const IndexT cr = __ldg(&remapped[i]);
        const int64_t bg_base =
            static_cast<int64_t>(cr) * static_cast<int64_t>(embed_width) + base;
        Acc8AtomicAddBorder(border_grad + bg_base, acc);
      } else {
        const int64_t w_base =
            static_cast<int64_t>(row_i) * static_cast<int64_t>(embed_width) +
            base;
        StateT* s_at[StateSlots(Optimizer::K)];
        _Pragma("unroll")
        for (int k = 0; k < Optimizer::K; ++k) {
          s_at[k] = states.p[k] + w_base;
        }
        Optimizer::step(weights + w_base, s_at, acc, h);
      }
    }

    acc = ZeroAcc8();
    seg_is_first_in_slice = false;
  }
}

/**
 * apply_border -- one CTA per slice boundary at p = (b+1) * slice_size.
 * Applies the optimizer to the row whose segment straddles this boundary,
 * using the fp32 partial gradient previously deposited in border_grad by
 * fused_reduce_step.  Only the first boundary for a straddling row applies
 * (its border_grad slot already holds the full reduced gradient); later
 * boundaries for the same row bail.  After the apply, the border_grad slot
 * is zeroed back out, restoring the all-zero invariant.
 */
template <int kSliceSize,
          int kElemsPerLoad,
          typename IndexT,
          typename Optimizer,
          typename PaddingPolicy,
          typename GradT,
          typename StateT>
__launch_bounds__(256, Optimizer::kMinBlocksPerSm) __global__
    void apply_border(GradT* __restrict__ weights,
                      StatePtrs<StateT, Optimizer::K> states,
                      const IndexT* __restrict__ t_rows,
                      const IndexT* __restrict__ remapped,
                      float* __restrict__ border_grad,
                      const int nnz,
                      const int embed_width,
                      typename Optimizer::HyperT h) {
  static_assert(kElemsPerLoad == 8, "v1 only supports kElemsPerLoad == 8.");
  constexpr bool kSkipRow0 = PaddingPolicy::kSkipRow0;

  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  const int64_t p64 = (b + 1) * kSliceSize;
  if (p64 >= nnz) return;
  const int p = static_cast<int>(p64);

  const IndexT row = __ldg(&t_rows[p]);
  if constexpr (kSkipRow0) {
    if (row == 0) return;
  }
  // Only proceed if a segment is actually straddling this boundary.
  if (__ldg(&t_rows[p - 1]) != row) return;

  // Earlier boundary for the same row already applied -- bail.
  if (p - kSliceSize - 1 >= 0 && __ldg(&t_rows[p - kSliceSize - 1]) == row) {
    return;
  }

  const IndexT cr = __ldg(&remapped[p]);
  const int tid = threadIdx.x;
  const int base = tid * kElemsPerLoad;
  const int64_t w_base =
      static_cast<int64_t>(row) * static_cast<int64_t>(embed_width) + base;
  const int64_t bg_base =
      static_cast<int64_t>(cr) * static_cast<int64_t>(embed_width) + base;

  Acc8 acc = Acc8LoadAndZeroBorder(border_grad + bg_base);

  StateT* s_at[StateSlots(Optimizer::K)];
  _Pragma("unroll")
  for (int k = 0; k < Optimizer::K; ++k) {
    s_at[k] = states.p[k] + w_base;
  }
  Optimizer::step(weights + w_base, s_at, acc, h);
}

}  // namespace cuembed

#endif  // CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_KERNELS_CUH_
