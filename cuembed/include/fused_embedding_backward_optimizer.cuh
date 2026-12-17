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
#ifndef CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_CUH_
#define CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <type_traits>

#include "cuembed/include/fused_embedding_backward_optimizer_kernels.cuh"
#include "cuembed/include/fused_embedding_backward_optimizer_ops.cuh"

namespace cuembed {

namespace detail {

template <int kSliceSize,
          typename OptimizerPolicy,
          typename MathPolicy,
          typename PaddingPolicy,
          typename GradT,
          typename StateT,
          typename IndexT,
          typename GradOutputT = GradT>
void LaunchFusedOptimizer(
    GradT* weights,
    StatePtrs<StateT, OptimizerPolicy::kStateCount> states,
    const GradOutputT* grad_output,
    const IndexT* t_rows,
    const IndexT* t_cols,
    const IndexT* remapped,
    float* border_grad,
    int nnz,
    int embed_width,
    typename OptimizerPolicy::HyperT hyper,
    cudaStream_t stream = 0) {
  static_assert(kSliceSize > 0 && (kSliceSize & (kSliceSize - 1)) == 0,
                "slice size must be a positive power of two");
  constexpr int kElemsPerLoad = 8;

  using Optimizer = ::cuembed::Optimizer<OptimizerPolicy,
                                         MathPolicy,
                                         PaddingPolicy,
                                         GradT,
                                         StateT,
                                         kElemsPerLoad>;

  const int threads_per_row = embed_width / kElemsPerLoad;
  const int nz_blocks_per_cta = SelectNzBlocksPerCta(embed_width);
  // 64-bit: nnz up to INT_MAX must not overflow the rounding below.
  const int64_t nz_per_cta =
      static_cast<int64_t>(kSliceSize) * nz_blocks_per_cta;

  dim3 block(threads_per_row, nz_blocks_per_cta);
  dim3 grid(static_cast<unsigned int>(
      (static_cast<int64_t>(nnz) + nz_per_cta - 1) / nz_per_cta));

  fused_reduce_step<kSliceSize,
                    kElemsPerLoad,
                    IndexT,
                    Optimizer,
                    PaddingPolicy,
                    GradT,
                    StateT,
                    GradOutputT><<<grid, block, 0, stream>>>(weights,
                                                             states,
                                                             grad_output,
                                                             t_rows,
                                                             t_cols,
                                                             remapped,
                                                             border_grad,
                                                             nnz,
                                                             embed_width,
                                                             hyper);

  const int64_t num_slices =
      (static_cast<int64_t>(nnz) + kSliceSize - 1) / kSliceSize;
  const int64_t num_boundaries = num_slices - 1;
  if (num_boundaries > 0) {
    dim3 block_b(threads_per_row, nz_blocks_per_cta);
    dim3 grid_b(static_cast<unsigned int>(
        (num_boundaries + nz_blocks_per_cta - 1) / nz_blocks_per_cta));
    apply_border<kSliceSize,
                 kElemsPerLoad,
                 IndexT,
                 Optimizer,
                 PaddingPolicy,
                 GradT,
                 StateT><<<grid_b, block_b, 0, stream>>>(weights,
                                                         states,
                                                         t_rows,
                                                         remapped,
                                                         border_grad,
                                                         nnz,
                                                         embed_width,
                                                         hyper);
  }
}

}  // namespace detail

/*!
 * \brief Fused embedding-backward + optimizer step (generic).
 *
 * Reduces grad_output by embedding row using cuEmbed's sorted/transposed
 * index buffers (produced by TransposeUnweighted +
 * ComputeCompressedGradIndices) and applies an in-place optimizer update to
 * weights and the K state tensors carried in `states`.
 *
 * The boundary-gradient scratch (`border_grad`) must be a fp32 buffer of
 * size GetFusedAdamBorderGradScratchSize(nnz, embed_width) and ALL ZERO before
 * the first call: the caller zeroes it once (e.g. cudaMemset); the kernels
 * leave it zero after every call.  The first
 * kernel writes partial sums for rows that straddle a slice boundary; the
 * second kernel consumes them and zeros the buffer back out, restoring the
 * all-zero invariant.
 *
 * \tparam OptimizerPolicy  e.g. AdamPolicy.  Defines kStateCount, HyperT,
 *                          and the per-lane update.
 * \tparam MathPolicy       StrictMath or FastMath -- sqrt/div intrinsics.
 * \tparam PaddingPolicy    ApplyRow0 or SkipRow0 -- whether row 0 is touched.
 * \tparam GradT            Weight dtype (__half or __nv_bfloat16).
 * \tparam StateT           Optimizer state dtype (float or __nv_bfloat16).
 * \tparam IndexT           Index dtype (int32_t or int64_t).
 * \tparam GradOutputT      grad_output dtype: GradT (default) or float.
 *
 * embed_width must be a multiple of 8 in [8, 2048]; other values abort.
 *
 * The slice size (sorted lookups one thread row walks serially) is the
 * policy's kFixedSliceSize (Adam: 256) or, when that is 0 (SGD), is chosen from
 * nnz by SelectSliceSize.
 */
template <typename OptimizerPolicy,
          typename MathPolicy,
          typename PaddingPolicy,
          typename GradT,
          typename StateT,
          typename IndexT,
          typename GradOutputT = GradT>
void EmbeddingBackwardFusedOptimizer(
    GradT* weights,
    StatePtrs<StateT, OptimizerPolicy::kStateCount> states,
    const GradOutputT* grad_output,
    const IndexT* t_rows,
    const IndexT* t_cols,
    const IndexT* remapped,
    float* border_grad,
    int nnz,
    int embed_width,
    typename OptimizerPolicy::HyperT hyper,
    cudaStream_t stream = 0) {
  // Each thread owns 8 elements of a row and a CTA has 256 threads, so a row is
  // 8..2048 elements, a multiple of 8. Anything else would leave part of a row
  // untouched (or divide by zero in the launch heuristic).
  if (embed_width < 8 || embed_width > 2048 || embed_width % 8 != 0) {
    std::cerr << "EmbeddingBackwardFusedOptimizer: embed_width must be a "
                 "multiple of 8 in [8, 2048], got "
              << embed_width << std::endl;
    std::abort();
  }
  if (nnz <= 0) return;
#define CUEMBED_FUSED_LAUNCH(SLICE)                      \
  detail::LaunchFusedOptimizer<SLICE,                    \
                               OptimizerPolicy,          \
                               MathPolicy,               \
                               PaddingPolicy,            \
                               GradT,                    \
                               StateT,                   \
                               IndexT,                   \
                               GradOutputT>(weights,     \
                                            states,      \
                                            grad_output, \
                                            t_rows,      \
                                            t_cols,      \
                                            remapped,    \
                                            border_grad, \
                                            nnz,         \
                                            embed_width, \
                                            hyper,       \
                                            stream)
#ifdef FUSED_ADAM_SLICE_SIZE
  CUEMBED_FUSED_LAUNCH(FUSED_ADAM_SLICE_SIZE);
#else
  if constexpr (OptimizerPolicy::kFixedSliceSize > 0) {
    CUEMBED_FUSED_LAUNCH(OptimizerPolicy::kFixedSliceSize);
  } else {
    switch (SelectSliceSize(nnz)) {
      case 32:
        CUEMBED_FUSED_LAUNCH(32);
        break;
      case 64:
        CUEMBED_FUSED_LAUNCH(64);
        break;
      default:
        CUEMBED_FUSED_LAUNCH(128);
        break;
    }
  }
#endif
#undef CUEMBED_FUSED_LAUNCH
}

}  // namespace cuembed

#endif  // CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_CUH_
