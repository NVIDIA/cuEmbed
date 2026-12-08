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

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <thrust/device_vector.h>

#include <cstdint>

#include "cuembed/include/fused_embedding_backward_optimizer.cuh"
#include "utils/include/embedding_utils.h"

namespace cuembed {
namespace utils {

// num_sms / sm_major are accepted for ABI parity with the pre-refactor
// signature (callers and the gtest fixture still pass them).  The slice-size
// heuristic is gone, so they're unused here.
template <typename WeightT, typename StateT, typename IndexT, typename OffsetT>
void RunBackwardFusedAdam(
    const thrust::device_vector<WeightT>& grad_y,
    const thrust::device_vector<IndexT>& transpose_indices,
    const thrust::device_vector<IndexT>& transpose_remapped_indices,
    const thrust::device_vector<IndexT>& transpose_sample_ids,
    thrust::device_vector<WeightT>* weights,
    thrust::device_vector<StateT>* m_state,
    thrust::device_vector<StateT>* v_state,
    thrust::device_vector<float>* border_grad_scratch,
    AdamMode adam_mode,
    int embed_width,
    OffsetT nnz,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float bc1,
    float bc2,
    int num_sms,
    int sm_major) {
  (void)num_sms;
  (void)sm_major;

  const auto hyper = AdamPolicy::make_hyper(lr, beta1, beta2, eps, bc1, bc2);

  StatePtrs<StateT, AdamPolicy::kStateCount> states;
  states.p[0] = m_state->data().get();
  states.p[1] = v_state->data().get();

  WeightT* weights_ptr = weights->data().get();
  const WeightT* grad_y_ptr = grad_y.data().get();
  const IndexT* t_rows = transpose_indices.data().get();
  const IndexT* t_cols = transpose_sample_ids.data().get();
  const IndexT* remapped = transpose_remapped_indices.data().get();
  float* border_grad = border_grad_scratch->data().get();
  const int nnz_i = static_cast<int>(nnz);

  // The three modes differ only in the math and padding policies.
  auto run = [&](auto math, auto padding) {
    cuembed::EmbeddingBackwardFusedOptimizer<AdamPolicy,
                                             decltype(math),
                                             decltype(padding),
                                             WeightT,
                                             StateT,
                                             IndexT>(weights_ptr,
                                                     states,
                                                     grad_y_ptr,
                                                     t_rows,
                                                     t_cols,
                                                     remapped,
                                                     border_grad,
                                                     nnz_i,
                                                     embed_width,
                                                     hyper,
                                                     /*stream=*/0);
  };
  switch (adam_mode) {
    case AdamMode::kAdamFast:
      run(FastMath{}, ApplyRow0{});
      break;
    case AdamMode::kSparseAdamFast:
      run(FastMath{}, SkipRow0{});
      break;
    case AdamMode::kSparseAdamStrict:
      run(StrictMath{}, SkipRow0{});
      break;
  }
}

template <typename WeightT, typename IndexT, typename OffsetT>
void RunBackwardFusedSgd(
    const thrust::device_vector<WeightT>& grad_y,
    const thrust::device_vector<IndexT>& transpose_indices,
    const thrust::device_vector<IndexT>& transpose_remapped_indices,
    const thrust::device_vector<IndexT>& transpose_sample_ids,
    thrust::device_vector<WeightT>* weights,
    thrust::device_vector<float>* border_grad_scratch,
    int embed_width,
    OffsetT nnz,
    float lr) {
  cuembed::EmbeddingBackwardFusedOptimizer<SgdPolicy,
                                           FastMath,
                                           ApplyRow0,
                                           WeightT,
                                           float,
                                           IndexT>(
      weights->data().get(),
      StatePtrs<float, SgdPolicy::kStateCount>{},
      grad_y.data().get(),
      transpose_indices.data().get(),
      transpose_sample_ids.data().get(),
      transpose_remapped_indices.data().get(),
      border_grad_scratch->data().get(),
      static_cast<int>(nnz),
      embed_width,
      SgdPolicy::make_hyper(lr),
      /*stream=*/0);
}

#define RUN_BACKWARD_FUSED_SGD_TEMPLATE(WeightT, IndexT)   \
  template void RunBackwardFusedSgd<WeightT, IndexT, int>( \
      const thrust::device_vector<WeightT>&,               \
      const thrust::device_vector<IndexT>&,                \
      const thrust::device_vector<IndexT>&,                \
      const thrust::device_vector<IndexT>&,                \
      thrust::device_vector<WeightT>*,                     \
      thrust::device_vector<float>*,                       \
      int,                                                 \
      int,                                                 \
      float);

RUN_BACKWARD_FUSED_SGD_TEMPLATE(__half, int32_t);
RUN_BACKWARD_FUSED_SGD_TEMPLATE(__half, int64_t);
RUN_BACKWARD_FUSED_SGD_TEMPLATE(__nv_bfloat16, int32_t);
RUN_BACKWARD_FUSED_SGD_TEMPLATE(__nv_bfloat16, int64_t);

#undef RUN_BACKWARD_FUSED_SGD_TEMPLATE

#define RUN_BACKWARD_FUSED_ADAM_TEMPLATE(WeightT, StateT, IndexT, OffsetT) \
  template void RunBackwardFusedAdam<WeightT, StateT, IndexT, OffsetT>(    \
      const thrust::device_vector<WeightT>& grad_y,                        \
      const thrust::device_vector<IndexT>& transpose_indices,              \
      const thrust::device_vector<IndexT>& transpose_remapped_indices,     \
      const thrust::device_vector<IndexT>& transpose_sample_ids,           \
      thrust::device_vector<WeightT>* weights,                             \
      thrust::device_vector<StateT>* m_state,                              \
      thrust::device_vector<StateT>* v_state,                              \
      thrust::device_vector<float>* border_grad_scratch,                   \
      AdamMode adam_mode,                                                  \
      int embed_width,                                                     \
      OffsetT nnz,                                                         \
      float lr,                                                            \
      float beta1,                                                         \
      float beta2,                                                         \
      float eps,                                                           \
      float bc1,                                                           \
      float bc2,                                                           \
      int num_sms,                                                         \
      int sm_major);

// Pre-instantiate the four (WeightT, StateT) combos that match the public
// PyTorch contract.  Each is implicitly 3 EmbeddingBackwardFusedOptimizer
// instantiations (one per AdamMode branch above).
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__half, float, int32_t, int);
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__half, __nv_bfloat16, int32_t, int);
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__nv_bfloat16, float, int32_t, int);
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__nv_bfloat16, __nv_bfloat16, int32_t, int);
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__half, float, int64_t, int);
RUN_BACKWARD_FUSED_ADAM_TEMPLATE(__nv_bfloat16, __nv_bfloat16, int64_t, int);

#undef RUN_BACKWARD_FUSED_ADAM_TEMPLATE

}  // namespace utils
}  // namespace cuembed
