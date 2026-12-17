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
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/logical.h>
#include <thrust/sequence.h>
#include <thrust/tabulate.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "absl/log/check.h"
#include "cuembed/include/fused_embedding_backward_optimizer.cuh"
#include "cuembed/include/index_transforms.cuh"
#include "gtest/gtest.h"
#include "utils/include/embedding_utils.h"

namespace cuembed {

namespace {

// Helpers for converting between fp32 and the storage dtypes used by the
// kernel.  Mirrors the per-lane decode/encode in AdamStep8Wide.
template <typename T>
__host__ __device__ inline float ToFloat(T x);

template <>
__host__ __device__ inline float ToFloat<float>(float x) {
  return x;
}

template <>
__host__ __device__ inline float ToFloat<__half>(__half x) {
  return __half2float(x);
}

template <>
__host__ __device__ inline float ToFloat<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <typename T>
__host__ __device__ inline T FromFloat(float x);

template <>
__host__ __device__ inline float FromFloat<float>(float x) {
  return x;
}

template <>
__host__ __device__ inline __half FromFloat<__half>(float x) {
  return __float2half(x);
}

template <>
__host__ __device__ inline __nv_bfloat16 FromFloat<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

// Per-row-and-state-dtype tolerances chosen to match
// _assert_close_to_reference in the Python tests.
template <typename StateT>
constexpr float StateTolerance() {
  if constexpr (std::is_same_v<StateT, float>) {
    return 5e-4f;
  } else {
    return 5e-2f;
  }
}

constexpr float kWeightTolerance = 2.5e-2f;

// Cache the device's SM count and SM major once for the test fixture.
struct DeviceInfo {
  int num_sms = 0;
  int sm_major = 0;
};

inline DeviceInfo QueryDeviceInfo() {
  static DeviceInfo info = []() {
    DeviceInfo i;
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaDeviceGetAttribute(
        &i.num_sms, cudaDevAttrMultiProcessorCount, dev));
    CHECK_CUDA(cudaDeviceGetAttribute(
        &i.sm_major, cudaDevAttrComputeCapabilityMajor, dev));
    return i;
  }();
  return info;
}

// CPU reference: SparseAdam (eps OUTSIDE sqrt; row 0 skipped).
// Mirrors _run_sparse_adam_reference in
// tests/test_fused_embedding_backward_adam.py.
template <typename WeightT, typename StateT>
void RunSparseAdamReferenceCpu(
    std::vector<WeightT>& weight,  // NOLINT(runtime/references)
    const std::vector<WeightT>& grad_output,
    const std::vector<int32_t>& indices,
    std::vector<StateT>& m_state,  // NOLINT(runtime/references)
    std::vector<StateT>& v_state,  // NOLINT(runtime/references)
    int num_emb,
    int dim,
    int step,
    float lr,
    float beta1,
    float beta2,
    float eps) {
  std::vector<float> dense_grad(static_cast<size_t>(num_emb) * dim, 0.f);
  for (size_t i = 0; i < indices.size(); ++i) {
    const int row = indices[i];
    for (int c = 0; c < dim; ++c) {
      dense_grad[static_cast<size_t>(row) * dim + c] +=
          ToFloat(grad_output[i * dim + c]);
    }
  }

  std::vector<bool> touched(num_emb, false);
  for (int idx : indices) touched[idx] = true;
  touched[0] = false;  // SparseAdam skips padding row 0.

  const float bc1 = 1.f - std::pow(beta1, static_cast<float>(step));
  const float bc2 = 1.f - std::pow(beta2, static_cast<float>(step));
  const float step_scale = lr * std::sqrt(bc2) / bc1;

  for (int row = 0; row < num_emb; ++row) {
    if (!touched[row]) continue;
    for (int c = 0; c < dim; ++c) {
      const size_t off = static_cast<size_t>(row) * dim + c;
      const float g = dense_grad[off];
      const float m_old = ToFloat(m_state[off]);
      const float v_old = ToFloat(v_state[off]);
      const float m_new = beta1 * m_old + (1.f - beta1) * g;
      const float v_new = beta2 * v_old + (1.f - beta2) * g * g;
      const float w_old = ToFloat(weight[off]);
      const float w_new = w_old - step_scale * m_new / (std::sqrt(v_new) + eps);
      weight[off] = FromFloat<WeightT>(w_new);
      m_state[off] = FromFloat<StateT>(m_new);
      v_state[off] = FromFloat<StateT>(v_new);
    }
  }
}

// CPU reference: adam_fast (eps INSIDE sqrt; row 0 NOT skipped).
// Mirrors _run_adam_fast_reference.
template <typename WeightT, typename StateT>
void RunAdamFastReferenceCpu(
    std::vector<WeightT>& weight,  // NOLINT(runtime/references)
    const std::vector<WeightT>& grad_output,
    const std::vector<int32_t>& indices,
    std::vector<StateT>& m_state,  // NOLINT(runtime/references)
    std::vector<StateT>& v_state,  // NOLINT(runtime/references)
    int num_emb,
    int dim,
    int step,
    float lr,
    float beta1,
    float beta2,
    float eps) {
  std::vector<float> dense_grad(static_cast<size_t>(num_emb) * dim, 0.f);
  for (size_t i = 0; i < indices.size(); ++i) {
    const int row = indices[i];
    for (int c = 0; c < dim; ++c) {
      dense_grad[static_cast<size_t>(row) * dim + c] +=
          ToFloat(grad_output[i * dim + c]);
    }
  }

  std::vector<bool> touched(num_emb, false);
  for (int idx : indices) touched[idx] = true;

  const float bc1 = 1.f - std::pow(beta1, static_cast<float>(step));
  const float bc2 = 1.f - std::pow(beta2, static_cast<float>(step));

  for (int row = 0; row < num_emb; ++row) {
    if (!touched[row]) continue;
    for (int c = 0; c < dim; ++c) {
      const size_t off = static_cast<size_t>(row) * dim + c;
      const float g = dense_grad[off];
      const float m_old = ToFloat(m_state[off]);
      const float v_old = ToFloat(v_state[off]);
      const float m_new = beta1 * m_old + (1.f - beta1) * g;
      const float v_new = beta2 * v_old + (1.f - beta2) * g * g;
      const float w_old = ToFloat(weight[off]);
      const float rsqrt = 1.f / std::sqrt(v_new / bc2 + eps);
      const float w_new = w_old - (lr / bc1) * m_new * rsqrt;
      weight[off] = FromFloat<WeightT>(w_new);
      m_state[off] = FromFloat<StateT>(m_new);
      v_state[off] = FromFloat<StateT>(v_new);
    }
  }
}

template <typename WeightT, typename StateT>
void RunReferenceCpu(
    AdamMode mode,
    std::vector<WeightT>& weight,  // NOLINT(runtime/references)
    const std::vector<WeightT>& grad_output,
    const std::vector<int32_t>& indices,
    std::vector<StateT>& m_state,  // NOLINT(runtime/references)
    std::vector<StateT>& v_state,  // NOLINT(runtime/references)
    int num_emb,
    int dim,
    int step,
    float lr,
    float beta1,
    float beta2,
    float eps) {
  if (mode == AdamMode::kAdamFast) {
    RunAdamFastReferenceCpu(weight,
                            grad_output,
                            indices,
                            m_state,
                            v_state,
                            num_emb,
                            dim,
                            step,
                            lr,
                            beta1,
                            beta2,
                            eps);
  } else {
    RunSparseAdamReferenceCpu(weight,
                              grad_output,
                              indices,
                              m_state,
                              v_state,
                              num_emb,
                              dim,
                              step,
                              lr,
                              beta1,
                              beta2,
                              eps);
  }
}

// Sorted/compressed index buffers consumed by the fused kernels.
template <typename IndexT>
struct SortedIndices {
  thrust::device_vector<IndexT> t_rows, t_cols, remapped;

  explicit SortedIndices(const std::vector<int32_t>& indices)
      : t_rows(indices.size()),
        t_cols(indices.size()),
        remapped(indices.size()) {
    const int nnz = static_cast<int>(indices.size());
    thrust::device_vector<IndexT> d_indices(indices.begin(), indices.end());
    thrust::device_vector<IndexT> d_iota(nnz);
    thrust::sequence(d_iota.begin(), d_iota.end(), 0);

    size_t trans_ws_bytes = 0;
    cuembed::TransposeUnweighted<IndexT>(
        nullptr, nullptr, nnz, nullptr, nullptr, nullptr, &trans_ws_bytes, 0);
    thrust::device_vector<char> trans_ws(trans_ws_bytes);
    size_t scan_ws_bytes = 0;
    cuembed::ComputeCompressedGradIndices<IndexT>(
        nullptr, nnz, nullptr, nullptr, &scan_ws_bytes, 0);
    thrust::device_vector<char> scan_ws(scan_ws_bytes);

    cuembed::TransposeUnweighted<IndexT>(d_iota.data().get(),
                                         d_indices.data().get(),
                                         nnz,
                                         t_rows.data().get(),
                                         t_cols.data().get(),
                                         trans_ws.data().get(),
                                         &trans_ws_bytes,
                                         0);
    cuembed::ComputeCompressedGradIndices<IndexT>(t_rows.data().get(),
                                                  nnz,
                                                  remapped.data().get(),
                                                  scan_ws.data().get(),
                                                  &scan_ws_bytes,
                                                  0);
  }
};

// Drives the full pipeline (transpose -> compress -> fused kernel) given
// host-side inputs.  Equivalent to the Python shim's path, expressed in
// terms of cuEmbed primitives directly.
template <typename WeightT, typename StateT, typename IndexT>
void RunFusedKernel(AdamMode mode,
                    std::vector<WeightT>& weight,  // NOLINT(runtime/references)
                    const std::vector<WeightT>& grad_output,
                    const std::vector<int32_t>& indices,
                    std::vector<StateT>& m_state,  // NOLINT(runtime/references)
                    std::vector<StateT>& v_state,  // NOLINT(runtime/references)
                    int num_emb,
                    int dim,
                    int step,
                    float lr,
                    float beta1,
                    float beta2,
                    float eps) {
  const int nnz = static_cast<int>(indices.size());
  thrust::device_vector<WeightT> d_weight(weight.begin(), weight.end());
  thrust::device_vector<WeightT> d_grad(grad_output.begin(), grad_output.end());
  thrust::device_vector<StateT> d_m(m_state.begin(), m_state.end());
  thrust::device_vector<StateT> d_v(v_state.begin(), v_state.end());

  // nnz == 0 goes through the public API too (it must be a no-op on empty index
  // buffers).
  thrust::device_vector<IndexT> t_rows, t_cols, remapped;
  if (nnz > 0) {
    SortedIndices<IndexT> si(indices);
    t_rows = std::move(si.t_rows);
    t_cols = std::move(si.t_cols);
    remapped = std::move(si.remapped);
  }

  thrust::device_vector<float> d_border_grad(
      static_cast<size_t>(nnz) * static_cast<size_t>(dim), 0.f);

  float bc1 = 0.f, bc2 = 0.f;
  AdamBiasCorrection(step, beta1, beta2, &bc1, &bc2);

  const auto info = QueryDeviceInfo();
  utils::RunBackwardFusedAdam<WeightT, StateT, IndexT, int>(d_grad,
                                                            t_rows,
                                                            remapped,
                                                            t_cols,
                                                            &d_weight,
                                                            &d_m,
                                                            &d_v,
                                                            &d_border_grad,
                                                            mode,
                                                            dim,
                                                            nnz,
                                                            lr,
                                                            beta1,
                                                            beta2,
                                                            eps,
                                                            bc1,
                                                            bc2,
                                                            info.num_sms,
                                                            info.sm_major);

  CHECK_CUDA(cudaDeviceSynchronize());

  weight.assign(d_weight.begin(), d_weight.end());
  m_state.assign(d_m.begin(), d_m.end());
  v_state.assign(d_v.begin(), d_v.end());
}

// CPU reference: SGD, w -= lr * (sum of grads for that row).
template <typename WeightT, typename GradT>
void RunSgdReferenceCpu(
    std::vector<WeightT>& weight,  // NOLINT(runtime/references)
    const std::vector<GradT>& grad,
    const std::vector<int32_t>& indices,
    int dim,
    float lr) {
  std::vector<float> acc(weight.size(), 0.f);
  for (size_t i = 0; i < indices.size(); ++i) {
    for (int d = 0; d < dim; ++d) {
      acc[static_cast<size_t>(indices[i]) * dim + d] +=
          ToFloat(grad[i * dim + d]);
    }
  }
  for (size_t i = 0; i < weight.size(); ++i) {
    weight[i] = FromFloat<WeightT>(ToFloat(weight[i]) - lr * acc[i]);
  }
}

// Fused SGD `reps` times on one border scratch (which the kernels must leave
// all zero). kSlice pins the slice size through the launcher; 0 uses the public
// automatic dispatch. nnz == 0 also calls the public API (a no-op).
template <typename WeightT, typename IndexT, int kSlice = 0>
void RunFusedSgd(std::vector<WeightT>& weight,  // NOLINT(runtime/references)
                 const std::vector<WeightT>& grad,
                 const std::vector<int32_t>& indices,
                 int dim,
                 float lr,
                 int reps = 1) {
  const int nnz = static_cast<int>(indices.size());
  thrust::device_vector<WeightT> d_weight(weight.begin(), weight.end());
  thrust::device_vector<WeightT> d_grad(grad.begin(), grad.end());
  thrust::device_vector<IndexT> t_rows, t_cols, remapped;
  if (nnz > 0) {
    SortedIndices<IndexT> si(indices);
    t_rows = std::move(si.t_rows);
    t_cols = std::move(si.t_cols);
    remapped = std::move(si.remapped);
  }
  thrust::device_vector<float> d_border(
      static_cast<size_t>(nnz) * static_cast<size_t>(dim), 0.f);
  for (int rep = 0; rep < reps; ++rep) {
    if constexpr (kSlice == 0) {
      utils::RunBackwardFusedSgd<WeightT, IndexT, int>(
          d_grad, t_rows, remapped, t_cols, &d_weight, &d_border, dim, nnz, lr);
    } else {
      detail::LaunchFusedOptimizer<kSlice,
                                   SgdPolicy,
                                   FastMath,
                                   ApplyRow0,
                                   WeightT,
                                   float,
                                   IndexT>(
          d_weight.data().get(),
          StatePtrs<float, SgdPolicy::kStateCount>{},
          d_grad.data().get(),
          t_rows.data().get(),
          t_cols.data().get(),
          remapped.data().get(),
          d_border.data().get(),
          nnz,
          dim,
          SgdPolicy::make_hyper(lr));
    }
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  EXPECT_TRUE(thrust::all_of(
      d_border.begin(), d_border.end(), thrust::placeholders::_1 == 0.f))
      << "border scratch not restored to zero";
  weight.assign(d_weight.begin(), d_weight.end());
}

// Compares two host-side fp32-equivalent buffers element-wise.
template <typename T>
void ExpectClose(const std::vector<T>& a,
                 const std::vector<T>& b,
                 float tol,
                 const char* label) {
  ASSERT_EQ(a.size(), b.size()) << label;
  float max_diff = 0.f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float diff = std::fabs(ToFloat(a[i]) - ToFloat(b[i]));
    ASSERT_FALSE(std::isnan(diff))
        << label << ": NaN difference at element " << i;
    if (diff > max_diff) max_diff = diff;
  }
  EXPECT_LE(max_diff, tol) << label << ": max diff " << max_diff;
}

template <typename WeightT, typename StateT>
void GenerateInputs(int num_emb,
                    int dim,
                    int nnz,
                    int seed,
                    std::vector<WeightT>* weight,
                    std::vector<WeightT>* grad,
                    std::vector<StateT>* m,
                    std::vector<StateT>* v,
                    std::vector<int32_t>* indices) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::uniform_int_distribution<int> ui(0, num_emb - 1);

  weight->resize(static_cast<size_t>(num_emb) * dim);
  m->resize(weight->size());
  v->resize(weight->size());
  for (size_t i = 0; i < weight->size(); ++i) {
    (*weight)[i] = FromFloat<WeightT>(n01(rng));
    (*m)[i] = FromFloat<StateT>(0.01f * n01(rng));
    const float vv = n01(rng);
    (*v)[i] = FromFloat<StateT>(0.001f * vv * vv);
  }

  indices->resize(nnz);
  for (int i = 0; i < nnz; ++i) (*indices)[i] = ui(rng);

  grad->resize(static_cast<size_t>(nnz) * dim);
  for (size_t i = 0; i < grad->size(); ++i) {
    (*grad)[i] = FromFloat<WeightT>(0.01f * n01(rng));
  }
}

}  // namespace

template <typename T>
class FusedAdamRefTest : public ::testing::Test {
 public:
  using WeightT = typename T::WeightType;
  using StateT = typename T::StateType;
  using IndexT = typename T::IndexType;

  void DoMatchesReference(AdamMode mode,
                          int num_emb,
                          int dim,
                          int nnz,
                          int seed,
                          float lr = 0.01f,
                          float beta1 = 0.9f,
                          float beta2 = 0.999f,
                          float eps = 1e-8f,
                          int step = 7) {
    std::vector<WeightT> weight, grad;
    std::vector<StateT> m, v;
    std::vector<int32_t> indices;
    GenerateInputs<WeightT, StateT>(
        num_emb, dim, nnz, seed, &weight, &grad, &m, &v, &indices);

    auto weight_ref = weight;
    auto m_ref = m;
    auto v_ref = v;
    auto weight_kernel = weight;
    auto m_kernel = m;
    auto v_kernel = v;

    RunReferenceCpu(mode,
                    weight_ref,
                    grad,
                    indices,
                    m_ref,
                    v_ref,
                    num_emb,
                    dim,
                    step,
                    lr,
                    beta1,
                    beta2,
                    eps);
    RunFusedKernel<WeightT, StateT, IndexT>(mode,
                                            weight_kernel,
                                            grad,
                                            indices,
                                            m_kernel,
                                            v_kernel,
                                            num_emb,
                                            dim,
                                            step,
                                            lr,
                                            beta1,
                                            beta2,
                                            eps);

    ExpectClose(weight_ref, weight_kernel, kWeightTolerance, "weight");
    ExpectClose(m_ref, m_kernel, StateTolerance<StateT>(), "m_state");
    ExpectClose(v_ref, v_kernel, StateTolerance<StateT>(), "v_state");
  }
};

TYPED_TEST_SUITE_P(FusedAdamRefTest);

TYPED_TEST_P(FusedAdamRefTest, DtypeMatrixAdamFast) {
  this->DoMatchesReference(AdamMode::kAdamFast,
                           /*num_emb=*/800,
                           /*dim=*/64,
                           /*nnz=*/1200,
                           /*seed=*/1010);
}

TYPED_TEST_P(FusedAdamRefTest, DtypeMatrixSparseAdamFast) {
  this->DoMatchesReference(AdamMode::kSparseAdamFast,
                           /*num_emb=*/800,
                           /*dim=*/64,
                           /*nnz=*/1200,
                           /*seed=*/1011);
}

TYPED_TEST_P(FusedAdamRefTest, DtypeMatrixSparseAdamStrict) {
  this->DoMatchesReference(AdamMode::kSparseAdamStrict,
                           /*num_emb=*/800,
                           /*dim=*/64,
                           /*nnz=*/1200,
                           /*seed=*/1012);
}

TYPED_TEST_P(FusedAdamRefTest, DimSweepAdamFast) {
  for (int dim : {8, 16, 32, 64, 128, 256, 512}) {
    this->DoMatchesReference(AdamMode::kAdamFast,
                             /*num_emb=*/256,
                             dim,
                             /*nnz=*/512,
                             /*seed=*/2000 + dim);
  }
}

TYPED_TEST_P(FusedAdamRefTest, DimSweepSparseAdamFast) {
  for (int dim : {8, 16, 32, 64, 128, 256, 512}) {
    this->DoMatchesReference(AdamMode::kSparseAdamFast,
                             /*num_emb=*/256,
                             dim,
                             /*nnz=*/512,
                             /*seed=*/3000 + dim);
  }
}

TYPED_TEST_P(FusedAdamRefTest, EmptyNnzIsNoop) {
  using WeightT = typename TestFixture::WeightT;
  using StateT = typename TestFixture::StateT;
  using IndexT = typename TestFixture::IndexT;

  const int num_emb = 100, dim = 64;
  std::vector<WeightT> weight(static_cast<size_t>(num_emb) * dim), grad;
  std::vector<StateT> m(weight.size()), v(weight.size());
  std::vector<int32_t> indices;
  for (size_t i = 0; i < weight.size(); ++i) {
    weight[i] = FromFloat<WeightT>(0.5f);
    m[i] = FromFloat<StateT>(0.25f);
    v[i] = FromFloat<StateT>(0.125f);
  }
  auto weight_before = weight;
  auto m_before = m;
  auto v_before = v;
  RunFusedKernel<WeightT, StateT, IndexT>(AdamMode::kAdamFast,
                                          weight,
                                          grad,
                                          indices,
                                          m,
                                          v,
                                          num_emb,
                                          dim,
                                          /*step=*/1,
                                          0.01f,
                                          0.9f,
                                          0.999f,
                                          1e-8f);
  ExpectClose(weight_before, weight, 0.f, "weight");
  ExpectClose(m_before, m, 0.f, "m_state");
  ExpectClose(v_before, v, 0.f, "v_state");
}

TYPED_TEST_P(FusedAdamRefTest, AdamFastRow0InvariantWithZeroGrad) {
  using WeightT = typename TestFixture::WeightT;
  using StateT = typename TestFixture::StateT;
  using IndexT = typename TestFixture::IndexT;

  // Production padding-row contract: nn.Embedding(padding_idx=0) zeros
  // grad_output rows whose index is 0.  The kernel processes row 0 like
  // any other; the math leaves it unchanged.
  const int num_emb = 32, dim = 64, nnz = 16;
  std::vector<WeightT> weight, grad;
  std::vector<StateT> m, v;
  std::vector<int32_t> indices;
  GenerateInputs<WeightT, StateT>(
      num_emb, dim, nnz, /*seed=*/77, &weight, &grad, &m, &v, &indices);

  // Force a fraction of indices to map to row 0 with zero gradient.
  for (int i = 0; i < nnz; i += 4) {
    indices[i] = 0;
    for (int c = 0; c < dim; ++c) {
      grad[i * dim + c] = FromFloat<WeightT>(0.f);
    }
  }
  // Production padding contract: row 0's m and v start at zero, so all
  // updates the kernel computes for it are identically zero.
  for (int c = 0; c < dim; ++c) {
    m[c] = FromFloat<StateT>(0.f);
    v[c] = FromFloat<StateT>(0.f);
  }

  // Capture row-0 weight / state before the call.
  std::vector<WeightT> row0_w_before(weight.begin(), weight.begin() + dim);
  std::vector<StateT> row0_m_before(m.begin(), m.begin() + dim);
  std::vector<StateT> row0_v_before(v.begin(), v.begin() + dim);

  RunFusedKernel<WeightT, StateT, IndexT>(AdamMode::kAdamFast,
                                          weight,
                                          grad,
                                          indices,
                                          m,
                                          v,
                                          num_emb,
                                          dim,
                                          /*step=*/3,
                                          0.01f,
                                          0.9f,
                                          0.999f,
                                          1e-8f);

  std::vector<WeightT> row0_w_after(weight.begin(), weight.begin() + dim);
  std::vector<StateT> row0_m_after(m.begin(), m.begin() + dim);
  std::vector<StateT> row0_v_after(v.begin(), v.begin() + dim);

  ExpectClose(row0_w_before, row0_w_after, 1e-3f, "row0 weight");
  ExpectClose(row0_m_before, row0_m_after, 1e-3f, "row0 m");
  ExpectClose(row0_v_before, row0_v_after, 1e-3f, "row0 v");
}

// Known nonzero update, checked tighter than the update itself. Weights start
// at 0, m at 0 and v at 1; gradients are 1/16, 2/16 or 3/16. Row 1 has 700
// lookups, spanning three 256-lookup slices (the border path); row 2 has 5
// lookups inside one slice (the direct path); rows 0 and 3 are untouched.
// Starting v at 1 makes the update grow with the gradient sum, so a dropped
// slice moves row 1's weights, not only its m and v.
TYPED_TEST_P(FusedAdamRefTest, KnownUpdateDetectsSkippedUpdateOrDroppedSlice) {
  using WeightT = typename TestFixture::WeightT;
  using StateT = typename TestFixture::StateT;
  using IndexT = typename TestFixture::IndexT;
  constexpr int kNumEmb = 4, kSlice = 256, kLong = 700, kShort = 5;
  constexpr int kNnz = kLong + kShort, kStep = 10;
  constexpr float kLr = 1.f, kBeta1 = 0.9f, kBeta2 = 0.999f, kEps = 1e-8f;
  // Updates are >= 8.6e-3 (row 2); a dropped slice moves row 1 by >= 2.1e-2.
  // Row 1 moves by ~0.46, where a bf16 ulp is ~2e-3: allow two ulps there.
  constexpr float kTol = std::is_same_v<WeightT, __nv_bfloat16> ? 4e-3f : 1e-3f;
  constexpr float kMinMove = 5e-3f;
  static_assert(kTol < kMinMove, "a skipped update must exceed kTol");
  static_assert(kLong > 2 * kSlice, "row 1 must span three slices");
  for (AdamMode mode : {AdamMode::kAdamFast,
                        AdamMode::kSparseAdamFast,
                        AdamMode::kSparseAdamStrict}) {
    for (int dim : {8, 64, 512}) {
      const std::string name = "mode " +
                               std::to_string(static_cast<int>(mode)) +
                               " dim " + std::to_string(dim);
      std::vector<int32_t> indices(kNnz);
      for (int i = 0; i < kNnz; ++i) {
        indices[i] = i < kLong ? 1 : 2;
      }
      std::vector<WeightT> grad(static_cast<size_t>(kNnz) * dim);
      for (int i = 0; i < kNnz; ++i) {
        for (int d = 0; d < dim; ++d) {
          grad[static_cast<size_t>(i) * dim + d] =
              FromFloat<WeightT>((1 + (i + d) % 3) * 0.0625f);
        }
      }
      const size_t n = static_cast<size_t>(kNumEmb) * dim;
      const std::vector<WeightT> w0(n, FromFloat<WeightT>(0.f));
      const std::vector<StateT> m0(n, FromFloat<StateT>(0.f));
      const std::vector<StateT> v0(n, FromFloat<StateT>(1.f));

      auto reference = [&](const std::vector<int32_t>& idx,
                           const std::vector<WeightT>& g,
                           std::vector<WeightT>* w,
                           std::vector<StateT>* m,
                           std::vector<StateT>* v) {
        *w = w0;
        *m = m0;
        *v = v0;
        RunReferenceCpu(mode,
                        *w,
                        g,
                        idx,
                        *m,
                        *v,
                        kNumEmb,
                        dim,
                        kStep,
                        kLr,
                        kBeta1,
                        kBeta2,
                        kEps);
      };
      std::vector<WeightT> w_ref, w_drop;
      std::vector<StateT> m_ref, v_ref, m_drop, v_drop;
      reference(indices, grad, &w_ref, &m_ref, &v_ref);
      // The same step with one slice of row 1's lookups missing.
      const std::vector<int32_t> idx_drop(indices.begin() + kSlice,
                                          indices.end());
      const std::vector<WeightT> grad_drop(
          grad.begin() + static_cast<size_t>(kSlice) * dim, grad.end());
      reference(idx_drop, grad_drop, &w_drop, &m_drop, &v_drop);

      // The check must be able to fail: skipping either row's update, or
      // dropping a slice of row 1, moves a weight by more than kMinMove.
      float skipped = 1e30f, dropped = 1e30f;
      for (int r : {1, 2}) {
        for (int d = 0; d < dim; ++d) {
          const size_t i = static_cast<size_t>(r) * dim + d;
          skipped =
              std::min(skipped, std::fabs(ToFloat(w_ref[i]) - ToFloat(w0[i])));
          if (r == 1) {
            dropped = std::min(
                dropped, std::fabs(ToFloat(w_ref[i]) - ToFloat(w_drop[i])));
          }
        }
      }
      EXPECT_GE(skipped, kMinMove) << name;
      EXPECT_GE(dropped, kMinMove) << name;

      std::vector<WeightT> w = w0;
      std::vector<StateT> m = m0, v = v0;
      RunFusedKernel<WeightT, StateT, IndexT>(mode,
                                              w,
                                              grad,
                                              indices,
                                              m,
                                              v,
                                              kNumEmb,
                                              dim,
                                              kStep,
                                              kLr,
                                              kBeta1,
                                              kBeta2,
                                              kEps);
      ExpectClose(w_ref, w, kTol, ("weight, " + name).c_str());
      ExpectClose(
          m_ref, m, StateTolerance<StateT>(), ("m_state, " + name).c_str());
      ExpectClose(
          v_ref, v, StateTolerance<StateT>(), ("v_state, " + name).c_str());
    }
  }
}

REGISTER_TYPED_TEST_SUITE_P(FusedAdamRefTest,
                            DtypeMatrixAdamFast,
                            DtypeMatrixSparseAdamFast,
                            DtypeMatrixSparseAdamStrict,
                            DimSweepAdamFast,
                            DimSweepSparseAdamFast,
                            EmptyNnzIsNoop,
                            AdamFastRow0InvariantWithZeroGrad,
                            KnownUpdateDetectsSkippedUpdateOrDroppedSlice);

template <typename WeightT_, typename StateT_, typename IndexT_>
struct FusedAdamTypeCombo {
  using WeightType = WeightT_;
  using StateType = StateT_;
  using IndexType = IndexT_;
};

// Currently the public kernel accepts int32_t indices only; the Python
// shim casts int64 down via cast_i64_to_i32_and_iota before calling.
typedef ::testing::Types<
    FusedAdamTypeCombo<__half, float, int32_t>,
    FusedAdamTypeCombo<__half, __nv_bfloat16, int32_t>,
    FusedAdamTypeCombo<__nv_bfloat16, float, int32_t>,
    FusedAdamTypeCombo<__nv_bfloat16, __nv_bfloat16, int32_t>,
    FusedAdamTypeCombo<__half, float, int64_t>,
    FusedAdamTypeCombo<__nv_bfloat16, __nv_bfloat16, int64_t>>
    FusedAdamTypes;

class FusedAdamRefTestNames {
 public:
  template <typename T>
  static std::string GetName(int i) {
    using W = typename T::WeightType;
    using S = typename T::StateType;
    std::string name;
    if constexpr (std::is_same_v<W, __half>)
      name += "WeightHalf_";
    else
      name += "WeightBFloat16_";
    if constexpr (std::is_same_v<S, float>)
      name += "StateFloat_";
    else
      name += "StateBFloat16_";
    name += std::to_string(i);
    return name;
  }
};

INSTANTIATE_TYPED_TEST_SUITE_P(FusedAdam,
                               FusedAdamRefTest,
                               FusedAdamTypes,
                               FusedAdamRefTestNames);

template <typename WeightT_, typename IndexT_>
struct FusedSgdTypeCombo {
  using WeightType = WeightT_;
  using IndexType = IndexT_;
};

template <typename T>
class FusedSgdRefTest : public ::testing::Test {
 public:
  using WeightT = typename T::WeightType;
  using IndexT = typename T::IndexType;

  // Runs `steps` SGD steps on kernel and CPU reference and compares weights.
  void DoMatchesReference(
      int num_emb, int dim, int nnz, int steps = 1, float lr = 0.05f) {
    std::vector<WeightT> weight, grad, w_ref;
    for (int step = 0; step < steps; ++step) {
      std::vector<float> m, v;
      std::vector<int32_t> indices;
      std::vector<WeightT> w0;
      GenerateInputs<WeightT, float>(
          num_emb, dim, nnz, 100 + step, &w0, &grad, &m, &v, &indices);
      if (step == 0) {
        weight = w0;
        w_ref = w0;
      }
      RunSgdReferenceCpu(w_ref, grad, indices, dim, lr);
      RunFusedSgd<WeightT, IndexT>(weight, grad, indices, dim, lr);
    }
    ExpectClose(w_ref, weight, kWeightTolerance, "weight");
  }
};

TYPED_TEST_SUITE_P(FusedSgdRefTest);

TYPED_TEST_P(FusedSgdRefTest, DtypeMatrix) {
  this->DoMatchesReference(/*num_emb=*/1000, /*dim=*/64, /*nnz=*/4096);
}

TYPED_TEST_P(FusedSgdRefTest, DimSweep) {
  for (int dim : {8, 64, 128, 256}) {
    this->DoMatchesReference(/*num_emb=*/500, dim, /*nnz=*/2048);
  }
}

// Few rows, many lookups: long segments straddle slice boundaries.
TYPED_TEST_P(FusedSgdRefTest, DuplicateHeavyStraddlesSlices) {
  this->DoMatchesReference(/*num_emb=*/3, /*dim=*/64, /*nnz=*/2000);
}

TYPED_TEST_P(FusedSgdRefTest, MultiStep) {
  this->DoMatchesReference(/*num_emb=*/200,
                           /*dim=*/64,
                           /*nnz=*/1024,
                           /*steps=*/4);
}

TYPED_TEST_P(FusedSgdRefTest, EmptyNnzIsNoop) {
  using WeightT = typename TestFixture::WeightT;
  using IndexT = typename TestFixture::IndexT;
  std::vector<WeightT> weight(100 * 64, FromFloat<WeightT>(0.5f)), grad;
  const auto before = weight;
  RunFusedSgd<WeightT, IndexT>(weight, grad, {}, 64, 0.1f);
  ExpectClose(before, weight, 0.f, "weight");
}

// Every slice size against the CPU reference, on index patterns built around
// its slice boundaries: segments that end exactly on a boundary, one spanning
// several boundaries, a partial final slice, all lookups on one row, and the
// same scratch reused across calls.
template <typename WeightT, typename IndexT, int kSlice>
void ExpectSliceMatchesReference(int dim) {
  const int S = kSlice;
  std::vector<std::pair<const char*, std::vector<int32_t>>> patterns;
  std::vector<int32_t> p;
  for (int r = 0; r < 8; ++r)
    p.insert(p.end(), S, r);  // runs of exactly S: segments end on boundaries
  patterns.emplace_back("aligned", p);
  p.assign(S * 7 / 2,
           0);  // one segment spans several boundaries, then short ones
  for (int r = 1; r < 40; ++r) p.insert(p.end(), 1 + r % 3, r);
  patterns.emplace_back("spanning", p);
  p.clear();  // partial final slice, many short segments
  for (int i = 0; i < 5 * S + 7; ++i) p.push_back((i * 7919) % 97);
  patterns.emplace_back("partial", p);
  patterns.emplace_back("one_row", std::vector<int32_t>(3 * S + 1, 5));
  patterns.emplace_back("single", std::vector<int32_t>(1, 3));
  for (auto& [name, idx] : patterns) {
    constexpr int kNumEmb = 100;
    std::vector<WeightT> w0, grad;
    std::vector<float> m, v;
    std::vector<int32_t> unused;
    GenerateInputs<WeightT, float>(kNumEmb,
                                   dim,
                                   static_cast<int>(idx.size()),
                                   5,
                                   &w0,
                                   &grad,
                                   &m,
                                   &v,
                                   &unused);
    constexpr int kReps = 3;
    std::vector<WeightT> w_ref = w0, w = w0;
    for (int rep = 0; rep < kReps; ++rep)
      RunSgdReferenceCpu(w_ref, grad, idx, dim, 0.05f);
    RunFusedSgd<WeightT, IndexT, kSlice>(w, grad, idx, dim, 0.05f, kReps);
    ExpectClose(w_ref, w, kWeightTolerance, name);
  }
}

TYPED_TEST_P(FusedSgdRefTest, EachSlice) {
  using WeightT = typename TestFixture::WeightT;
  using IndexT = typename TestFixture::IndexT;
  for (int dim : {8, 64, 128}) {
    ExpectSliceMatchesReference<WeightT, IndexT, 32>(dim);
    ExpectSliceMatchesReference<WeightT, IndexT, 64>(dim);
    ExpectSliceMatchesReference<WeightT, IndexT, 128>(dim);
  }
}

// The automatic choice flips at 2^20 and 2^22 lookups; run the public dispatch
// on both sides of each.
TYPED_TEST_P(FusedSgdRefTest, AutomaticSliceDispatch) {
  EXPECT_EQ(SelectSliceSize((1 << 20) - 1), 32);
  EXPECT_EQ(SelectSliceSize(1 << 20), 64);
  EXPECT_EQ(SelectSliceSize((1 << 22) - 1), 64);
  EXPECT_EQ(SelectSliceSize(1 << 22), 128);
  for (int nnz : {(1 << 20) - 1, 1 << 20, (1 << 22) - 1, 1 << 22}) {
    this->DoMatchesReference(/*num_emb=*/1024, /*dim=*/8, nnz);
  }
}

// Every value and sum below is exactly representable in fp16 and bf16, so the
// result must match the reference bit for bit. Weights start at 0, so a kernel
// that skips an update leaves 0 and fails (checked via the distance between the
// expected and the initial weights). Rows 0..2 have 65 lookups each (their
// segments cross slice boundaries: the border path); row 3 has 5 lookups that
// sit wholly inside the last slice (the direct path). Widths 8 and 2048 are the
// ends of the supported range.
TYPED_TEST_P(FusedSgdRefTest, ExactUpdateDetectsSkippedUpdate) {
  using WeightT = typename TestFixture::WeightT;
  using IndexT = typename TestFixture::IndexT;
  constexpr int kNnz = 200, kRows = 4, kTailLookups = 5;
  for (int dim : {8, 64, 2048}) {
    std::vector<int32_t> indices(kNnz);
    for (int i = 0; i < kNnz; ++i)
      indices[i] = i < kNnz - kTailLookups ? i % 3 : 3;
    std::vector<WeightT> weight(kRows * dim, FromFloat<WeightT>(0.f));
    std::vector<WeightT> grad(static_cast<size_t>(kNnz) * dim);
    for (int i = 0; i < kNnz; ++i)
      for (int d = 0; d < dim;
           ++d)  // 1/16, 2/16 or 3/16: distinct across a row
        grad[static_cast<size_t>(i) * dim + d] =
            FromFloat<WeightT>((1 + (i + d) % 3) * 0.0625f);
    std::vector<WeightT> w_ref = weight, w = weight;
    RunSgdReferenceCpu(w_ref, grad, indices, dim, 0.5f);
    RunFusedSgd<WeightT, IndexT>(w, grad, indices, dim, 0.5f);
    float skipped_distance = 1e30f;
    for (size_t i = 0; i < w_ref.size(); ++i)
      skipped_distance = std::min(
          skipped_distance, std::fabs(ToFloat(w_ref[i]) - ToFloat(weight[i])));
    EXPECT_GE(skipped_distance, 0.125f)
        << "a skipped update must be detectable";
    ExpectClose(w_ref, w, 0.f, "weight");
  }
}

REGISTER_TYPED_TEST_SUITE_P(FusedSgdRefTest,
                            ExactUpdateDetectsSkippedUpdate,
                            DtypeMatrix,
                            DimSweep,
                            DuplicateHeavyStraddlesSlices,
                            MultiStep,
                            EmptyNnzIsNoop,
                            EachSlice,
                            AutomaticSliceDispatch);

// Widths outside 8..2048 or not a multiple of 8 abort before any launch.
TEST(FusedSgdWidthDeathTest, UnsupportedWidthAborts) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  for (int width : {0, 4, 10, 2056, 4096}) {
    EXPECT_DEATH((EmbeddingBackwardFusedOptimizer<SgdPolicy,
                                                  FastMath,
                                                  ApplyRow0,
                                                  __half,
                                                  float,
                                                  int32_t>(
                     nullptr,
                     StatePtrs<float, SgdPolicy::kStateCount>{},
                     static_cast<const __half*>(nullptr),
                     nullptr,
                     nullptr,
                     nullptr,
                     nullptr,
                     /*nnz=*/1,
                     width,
                     SgdPolicy::make_hyper(0.1f))),
                 "embed_width");
  }
}

namespace {
// Sorted lookups for the INT_MAX test: row = i / 1000 (also its dense index),
// gradient row = i % 4.
__global__ void FillSortedLookups(int32_t* rows,
                                  int32_t* cols,
                                  int32_t* remapped,
                                  int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += stride) {
    rows[i] = remapped[i] = static_cast<int32_t>(i / 1000);
    cols[i] = static_cast<int32_t>(i % 4);
  }
}
}  // namespace

// nnz = INT_MAX: the slice and grid arithmetic must stay in range, including
// the threads of the last CTA past the end. Segments of 1000 lookups straddle
// slice boundaries; weights start at 0, gradients are 1, lr is 1/1024, so each
// row ends at exactly -count / 1024 in fp16. Needs ~26 GiB.
TEST(FusedSgdLargeNnz, IntMaxLookups) {
  constexpr int kDim = 8, kSeg = 1000, kGradRows = 4;
  constexpr int kNnz = std::numeric_limits<int>::max();
  const int num_rows =
      static_cast<int>((static_cast<int64_t>(kNnz) + kSeg - 1) / kSeg);
  size_t free_bytes = 0, total = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total));
  const size_t index_bytes = static_cast<size_t>(kNnz) * sizeof(int32_t);
  if (free_bytes < 3 * index_bytes + (size_t{2} << 30))
    GTEST_SKIP() << "needs ~26 GiB";
  const size_t weight_elems = static_cast<size_t>(num_rows) * kDim;
  thrust::device_vector<int32_t> t_rows(kNnz), t_cols(kNnz), remapped(kNnz);
  thrust::device_vector<__half> weights(weight_elems, __float2half(0.f));
  thrust::device_vector<__half> grad(kGradRows * kDim, __float2half(1.f));
  // Only remapped values (< num_rows) index the scratch, so it needs far less
  // than nnz rows here.
  thrust::device_vector<float> border(weight_elems, 0.f);
  FillSortedLookups<<<4096, 256>>>(
      t_rows.data().get(), t_cols.data().get(), remapped.data().get(), kNnz);
  CHECK_CUDA(cudaGetLastError());
  EmbeddingBackwardFusedOptimizer<SgdPolicy,
                                  FastMath,
                                  ApplyRow0,
                                  __half,
                                  float,
                                  int32_t>(
      weights.data().get(),
      StatePtrs<float, SgdPolicy::kStateCount>{},
      grad.data().get(),
      t_rows.data().get(),
      t_cols.data().get(),
      remapped.data().get(),
      border.data().get(),
      kNnz,
      kDim,
      SgdPolicy::make_hyper(1.f / 1024.f));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaDeviceSynchronize());
  const thrust::host_vector<__half> h_weights = weights;
  const int last_count = kNnz - kSeg * (num_rows - 1);
  int bad = 0;
  for (int r = 0; r < num_rows; ++r) {
    const float want =
        -static_cast<float>(r == num_rows - 1 ? last_count : kSeg) / 1024.f;
    for (int e = 0; e < kDim; ++e)
      if (__half2float(h_weights[static_cast<size_t>(r) * kDim + e]) != want)
        ++bad;
  }
  EXPECT_EQ(bad, 0) << "elements with a wrong weight";
  EXPECT_TRUE(thrust::all_of(
      border.begin(), border.end(), thrust::placeholders::_1 == 0.f))
      << "border scratch not restored to zero";
}

typedef ::testing::Types<FusedSgdTypeCombo<__half, int32_t>,
                         FusedSgdTypeCombo<__half, int64_t>,
                         FusedSgdTypeCombo<__nv_bfloat16, int32_t>,
                         FusedSgdTypeCombo<__nv_bfloat16, int64_t>>
    FusedSgdTypes;
INSTANTIATE_TYPED_TEST_SUITE_P(FusedSgd, FusedSgdRefTest, FusedSgdTypes);

// fp32 grad_output with fp16 / bf16 weights (GradOutputT = float): the kernel
// reads fp32 grads directly, without rounding them to the weight dtype.
template <typename WeightT>
std::vector<WeightT> RunFusedSgdFp32Grad(const std::vector<WeightT>& w0,
                                         const std::vector<float>& grad,
                                         const std::vector<int32_t>& indices,
                                         int dim,
                                         float lr) {
  using IndexT = int32_t;
  const int nnz = static_cast<int>(indices.size());
  thrust::device_vector<WeightT> d_weight(w0.begin(), w0.end());
  thrust::device_vector<float> d_grad(grad.begin(), grad.end());
  thrust::device_vector<float> d_border(static_cast<size_t>(nnz) * dim, 0.f);
  SortedIndices<IndexT> si(indices);
  EmbeddingBackwardFusedOptimizer<SgdPolicy,
                                  FastMath,
                                  ApplyRow0,
                                  WeightT,
                                  float,
                                  IndexT,
                                  float>(
      d_weight.data().get(),
      StatePtrs<float, SgdPolicy::kStateCount>{},
      d_grad.data().get(),
      si.t_rows.data().get(),
      si.t_cols.data().get(),
      si.remapped.data().get(),
      d_border.data().get(),
      nnz,
      dim,
      SgdPolicy::make_hyper(lr));
  CHECK_CUDA(cudaDeviceSynchronize());
  return std::vector<WeightT>(d_weight.begin(), d_weight.end());
}

// Random fp32 grads (not representable in the weight dtype) vs the fp32 CPU
// reference.
template <typename WeightT>
void Fp32GradMatchesReference() {
  const int num_emb = 1000, dim = 64, nnz = 4096;
  const float lr = 0.05f;
  std::vector<WeightT> w0, unused_grad;
  std::vector<float> m, v;
  std::vector<int32_t> indices;
  GenerateInputs<WeightT, float>(
      num_emb, dim, nnz, 7, &w0, &unused_grad, &m, &v, &indices);
  std::mt19937 rng(11);
  std::normal_distribution<float> n01(0.f, 1.f);
  std::vector<float> grad(static_cast<size_t>(nnz) * dim);
  for (auto& g : grad) g = 0.01f * n01(rng);
  auto w_ref = w0;
  RunSgdReferenceCpu(w_ref, grad, indices, dim, lr);
  ExpectClose(w_ref,
              RunFusedSgdFp32Grad(w0, grad, indices, dim, lr),
              kWeightTolerance,
              "weight");
}

// Each row gets c + 2^-14 and -c (c in [0.5, 1)): 2^-14 in fp32, but 0 if the
// grads were rounded to fp16 / bf16 first. Zero weights and lr 1 make the
// exact result -2^-14, which both dtypes represent.
template <typename WeightT>
void Fp32GradKeepsPrecision() {
  const int num_emb = 300, dim = 64;
  const float delta = 1.f / 16384.f;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(0.5f, 1.f);
  std::vector<int32_t> indices;
  std::vector<float> grad;
  for (int r = 0; r < num_emb; ++r) {
    indices.insert(indices.end(), {r, r});
    std::vector<float> c(dim);
    for (auto& x : c) x = ToFloat(FromFloat<WeightT>(u(rng)));
    for (float x : c) {
      // Rounded to the weight dtype, c + 2^-14 is c: the pair would sum to 0.
      ASSERT_EQ(ToFloat(FromFloat<WeightT>(x + delta)), x);
      grad.push_back(x + delta);
    }
    for (float x : c) grad.push_back(-x);
  }
  const std::vector<WeightT> w0(static_cast<size_t>(num_emb) * dim,
                                FromFloat<WeightT>(0.f));
  const auto w = RunFusedSgdFp32Grad(w0, grad, indices, dim, 1.f);
  for (size_t i = 0; i < w.size(); ++i) {
    ASSERT_EQ(ToFloat(w[i]), -delta) << "element " << i;
  }
}

TEST(FusedSgdFp32Grad, Half) { Fp32GradMatchesReference<__half>(); }
TEST(FusedSgdFp32Grad, Bf16) { Fp32GradMatchesReference<__nv_bfloat16>(); }
TEST(FusedSgdFp32Grad, HalfKeepsPrecision) { Fp32GradKeepsPrecision<__half>(); }
TEST(FusedSgdFp32Grad, Bf16KeepsPrecision) {
  Fp32GradKeepsPrecision<__nv_bfloat16>();
}

}  // namespace cuembed
