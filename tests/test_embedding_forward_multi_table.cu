// clang-format off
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
// clang-format on

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <thrust/universal_vector.h>

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "absl/log/check.h"
#include "cuembed/include/embedding_lookup.cuh"
#include "gtest/gtest.h"
#include "utils/include/embedding_utils.h"

namespace cuembed {

// Multi-table forward vs the single-table EmbeddingForward run once per table.
// Tables have different row counts (one has a single row); (table, sample)
// pairs are table-major and include empty ones (CSR). The sums are exact, so
// results must match bit for bit.
template <typename EmbedT, typename IndexT>
void CheckMultiTableForward(const int embed_width,
                            const bool csr,
                            const int hotness,
                            const bool weighted,
                            const CombineMode mode) {
  constexpr int kBatch = 6;
  const std::vector<int64_t> rows = {5, 1, 7};
  const int num_tables = static_cast<int>(rows.size());
  std::vector<int64_t> start(1, 0);
  for (int64_t r : rows) start.push_back(start.back() + r);
  std::mt19937 rng(7);
  thrust::universal_vector<EmbedT> params(start.back() * embed_width);
  for (auto& p : params) {
    p = static_cast<EmbedT>(static_cast<float>(rng() % 16) * 0.25f);
  }
  std::vector<int> offsets(1, 0);
  std::vector<IndexT> indices;
  for (int table_sample_id = 0; table_sample_id < num_tables * kBatch;
       ++table_sample_id) {
    const int len = csr ? static_cast<int>(rng() % 13) : hotness;
    for (int j = 0; j < len; ++j) {
      indices.push_back(
          static_cast<IndexT>(rng() % rows[table_sample_id / kBatch]));
    }
    offsets.push_back(offsets.back() + len);
  }
  thrust::universal_vector<IndexT> d_indices(indices.begin(), indices.end());
  thrust::universal_vector<int> d_offsets(offsets.begin(), offsets.end());
  thrust::universal_vector<EmbedT> d_weights(indices.size());
  for (size_t i = 0; i < d_weights.size(); ++i) {
    d_weights[i] = static_cast<EmbedT>((i % 2) ? 0.5f : 1.0f);
  }
  thrust::universal_vector<int64_t> d_start(start.begin(), start.end());
  const EmbedT* weights = weighted ? d_weights.data().get() : nullptr;

  thrust::universal_vector<EmbedT> got(kBatch * num_tables * embed_width);
  EmbeddingForwardMultiTable<EmbedT, EmbedT, IndexT, int>(
      params.data().get(),
      embed_width,
      d_indices.data().get(),
      csr ? d_offsets.data().get() : nullptr,
      weights,
      kBatch,
      num_tables,
      d_start.data().get(),
      csr ? 0 : hotness,
      mode,
      got.data().get());
  CHECK_CUDA(cudaDeviceSynchronize());

  for (int t = 0; t < num_tables; ++t) {
    const int first = csr ? offsets[t * kBatch] : t * kBatch * hotness;
    std::vector<int> rebased(kBatch + 1);
    for (int s = 0; s <= kBatch; ++s) {
      rebased[s] = csr ? offsets[t * kBatch + s] - first : 0;
    }
    thrust::universal_vector<int> d_rebased(rebased.begin(), rebased.end());
    thrust::universal_vector<EmbedT> want(kBatch * embed_width);
    EmbeddingForward<EmbedT, EmbedT, IndexT, int>(
        params.data().get() + start[t] * embed_width,
        embed_width,
        d_indices.data().get() + first,
        csr ? d_rebased.data().get() : nullptr,
        weighted ? weights + first : nullptr,
        kBatch,
        csr ? 0 : hotness,
        mode,
        want.data().get());
    CHECK_CUDA(cudaDeviceSynchronize());
    for (int s = 0; s < kBatch; ++s) {
      for (int e = 0; e < embed_width; ++e) {
        EXPECT_EQ(
            static_cast<float>(got[(s * num_tables + t) * embed_width + e]),
            static_cast<float>(want[s * embed_width + e]))
            << "table " << t << " sample " << s << " elem " << e << " width "
            << embed_width << " csr " << csr << " hotness " << hotness
            << " weighted " << weighted;
      }
    }
  }
}

template <typename EmbedT, typename IndexT>
void CheckMultiTableForwardAll() {
  for (const int width : {4, 8, 64}) {
    for (const bool csr : {true, false}) {
      for (const int hotness :
           csr ? std::vector<int>{0} : std::vector<int>{2, 9}) {
        for (const bool weighted : {true, false}) {
          for (const auto mode : {CombineMode::kSum, CombineMode::kMean}) {
            CheckMultiTableForward<EmbedT, IndexT>(
                width, csr, hotness, weighted, mode);
          }
        }
      }
    }
  }
}

namespace {
template <typename T>
thrust::universal_vector<T> MakeUv(const std::vector<T>& v) {
  return thrust::universal_vector<T>(v.begin(), v.end());
}
}  // namespace

// Weighted mean: the weighted sum divided by the sum of the weights.
TEST(EmbeddingForwardMultiTable, WeightedMeanFixedHotnessMatchesHandComputed) {
  constexpr int kBatch = 2, kHots = 2, kWidth = 8;
  thrust::universal_vector<float> params(2 * 4 * kWidth);  // two tables
  for (size_t i = 0; i < params.size(); ++i) {
    params[i] = static_cast<float>(i / kWidth);  // row r holds the value r
  }
  auto idx = MakeUv<int32_t>({0, 1, 2, 3, 0, 3, 1, 2});
  auto w = MakeUv<float>({1.f, 3.f, 1.f, 1.f, 2.f, 2.f, 1.f, 3.f});
  auto start = MakeUv<int64_t>({0, 4, 8});
  thrust::universal_vector<float> out(kBatch * 2 * kWidth);
  EmbeddingForwardMultiTable<float, float, int32_t, int>(params.data().get(),
                                                         kWidth,
                                                         idx.data().get(),
                                                         nullptr,
                                                         w.data().get(),
                                                         kBatch,
                                                         2,
                                                         start.data().get(),
                                                         kHots,
                                                         CombineMode::kMean,
                                                         out.data().get());
  CHECK_CUDA(cudaDeviceSynchronize());
  // table 0: sample 0 = (0*1+1*3)/4, sample 1 = (2*1+3*1)/2;
  // table 1 (rows 4..7): sample 0 = (4*2+7*2)/4, sample 1 = (5*1+6*3)/4.
  const float want[kBatch][2] = {{0.75f, 5.5f}, {2.5f, 5.75f}};
  for (int s = 0; s < kBatch; ++s) {
    for (int t = 0; t < 2; ++t) {
      for (int e = 0; e < kWidth; ++e) {
        EXPECT_EQ(out[(s * 2 + t) * kWidth + e], want[s][t])
            << "sample " << s << " table " << t;
      }
    }
  }
}

// An empty batch or zero tables is a no-op, not an invalid launch.
TEST(EmbeddingForwardMultiTable, EmptyBatchOrNoTablesIsNoop) {
  constexpr int kWidth = 8;
  thrust::universal_vector<float> params(16 * kWidth), out(kWidth);
  thrust::universal_vector<int32_t> idx(8);
  auto start = MakeUv<int64_t>({0, 16});
  for (const auto [batch, tables] : {std::pair{0, 1}, std::pair{4, 0}}) {
    EmbeddingForwardMultiTable<float, float, int32_t, int>(params.data().get(),
                                                           kWidth,
                                                           idx.data().get(),
                                                           nullptr,
                                                           nullptr,
                                                           batch,
                                                           tables,
                                                           start.data().get(),
                                                           2,
                                                           CombineMode::kSum,
                                                           out.data().get());
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
}

namespace {
// The wide-offset tests need multi-GiB buffers; skip on smaller devices.
bool HaveFreeBytes(size_t bytes) {
  size_t free_bytes = 0, total = 0;
  if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) return false;
  return free_bytes > bytes + (size_t{1} << 30);
}
}  // namespace

// CSR bags that start beyond 2^31 entries of the index buffer (int64 offsets):
// the start offset must stay 64-bit all the way into the pointer arithmetic.
// Through the single-table and the multi-table entry (same loader).
TEST(EmbeddingForwardWideOffsets, CsrBagsBeyond32BitsReadCorrectRows) {
  constexpr int64_t kStart = int64_t{1} << 31;
  constexpr int kWidth = 8, kRows = 100;
  const size_t n = static_cast<size_t>(kStart) + 2;
  if (!HaveFreeBytes(n * sizeof(int32_t))) GTEST_SKIP() << "needs ~8 GiB";
  int32_t* d_idx = nullptr;
  CHECK_CUDA(cudaMalloc(&d_idx, n * sizeof(int32_t)));
  CHECK_CUDA(cudaMemset(d_idx, 0, n * sizeof(int32_t)));
  const int32_t last[2] = {91, 7};
  CHECK_CUDA(
      cudaMemcpy(d_idx + kStart,
                 last,
                 sizeof(last),
                 cudaMemcpyHostToDevice));  // bags: idx[2^31], idx[2^31+1]
  thrust::universal_vector<float> params(kRows * kWidth);
  for (size_t i = 0; i < params.size(); ++i) {
    params[i] = static_cast<float>(i / kWidth) + 0.25f * (i % kWidth);
  }
  auto offsets = MakeUv<int64_t>({kStart, kStart + 1, kStart + 2});
  auto table_start = MakeUv<int64_t>({0, kRows});
  thrust::universal_vector<float> single(2 * kWidth), multi(2 * kWidth);
  EmbeddingForward<float, float, int32_t, int64_t>(params.data().get(),
                                                   kWidth,
                                                   d_idx,
                                                   offsets.data().get(),
                                                   nullptr,
                                                   2,
                                                   0,
                                                   CombineMode::kSum,
                                                   single.data().get());
  EmbeddingForwardMultiTable<float, float, int32_t, int64_t>(
      params.data().get(),
      kWidth,
      d_idx,
      offsets.data().get(),
      nullptr,
      /*batch_size=*/2,
      /*num_tables=*/1,
      table_start.data().get(),
      0,
      CombineMode::kSum,
      multi.data().get());
  CHECK_CUDA(cudaDeviceSynchronize());
  for (int e = 0; e < kWidth; ++e) {
    EXPECT_EQ(single[e], params[91 * kWidth + e]) << "single bag 0 elem " << e;
    EXPECT_EQ(single[kWidth + e], params[7 * kWidth + e]) << "single bag 1";
    EXPECT_EQ(multi[e], params[91 * kWidth + e]) << "multi bag 0 elem " << e;
    EXPECT_EQ(multi[kWidth + e], params[7 * kWidth + e]) << "multi bag 1";
  }
  CHECK_CUDA(cudaFree(d_idx));
}

// One CSR bag longer than INT_MAX lookups is rejected (the device traps before
// reading any index) instead of being narrowed to a negative length.
namespace {
void ForwardWithOversizedCsrBag() {
  thrust::universal_vector<float> params(16 * 8), out(8);
  thrust::universal_vector<int32_t> idx(16);
  auto offsets = MakeUv<int64_t>({0, int64_t{1} << 31});
  EmbeddingForward<float, float, int32_t, int64_t>(params.data().get(),
                                                   8,
                                                   idx.data().get(),
                                                   offsets.data().get(),
                                                   nullptr,
                                                   1,
                                                   0,
                                                   CombineMode::kSum,
                                                   out.data().get());
  CHECK_CUDA(cudaDeviceSynchronize());
}
}  // namespace

TEST(EmbeddingForwardWideOffsets, OversizedCsrBagIsRejected) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  // The trap surfaces as a CUDA error at the sync, not some other crash.
  EXPECT_DEATH(ForwardWithOversizedCsrBag(), "Failed: Cuda error");
}

// Fixed hotness with more than 2^31 flattened index positions: the last sample
// reads positions 2^31 and 2^31 + 1.
TEST(EmbeddingForwardWideOffsets, FixedHotnessBeyond32BitsReadCorrectRows) {
  constexpr int kWidth = 8, kRows = 16, kHots = 2;
  constexpr int64_t kBatch = (int64_t{1} << 30) + 1;
  const size_t n_idx = static_cast<size_t>(kBatch) * kHots;
  const size_t out_elems = static_cast<size_t>(kBatch) * kWidth;
  if (!HaveFreeBytes(n_idx * sizeof(int32_t) + out_elems * sizeof(__half))) {
    GTEST_SKIP() << "needs ~25 GiB";
  }
  int32_t* d_idx = nullptr;
  __half* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_idx, n_idx * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_out, out_elems * sizeof(__half)));
  CHECK_CUDA(cudaMemset(d_idx, 0, n_idx * sizeof(int32_t)));
  CHECK_CUDA(cudaMemset(d_out, 0, out_elems * sizeof(__half)));
  const int32_t last[2] = {5, 7};
  CHECK_CUDA(cudaMemcpy(
      d_idx + n_idx - 2, last, sizeof(last), cudaMemcpyHostToDevice));
  thrust::universal_vector<__half> params(kRows * kWidth);
  for (size_t i = 0; i < params.size(); ++i) {
    params[i] = static_cast<__half>(static_cast<float>(i / kWidth) +
                                    0.25f * (i % kWidth));
  }
  auto table_start = MakeUv<int64_t>({0, kRows});
  EmbeddingForwardMultiTable<__half, __half, int32_t, int>(
      params.data().get(),
      kWidth,
      d_idx,
      nullptr,
      nullptr,
      static_cast<int>(kBatch),
      /*num_tables=*/1,
      table_start.data().get(),
      kHots,
      CombineMode::kSum,
      d_out);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<__half> first(kWidth), tail(kWidth);
  CHECK_CUDA(cudaMemcpy(
      first.data(), d_out, kWidth * sizeof(__half), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(tail.data(),
                        d_out + (kBatch - 1) * kWidth,
                        kWidth * sizeof(__half),
                        cudaMemcpyDeviceToHost));
  for (int e = 0; e < kWidth; ++e) {
    EXPECT_EQ(static_cast<float>(first[e]), 2.f * static_cast<float>(params[e]))
        << "sample 0 elem " << e;
    EXPECT_EQ(static_cast<float>(tail[e]),
              static_cast<float>(params[5 * kWidth + e]) +
                  static_cast<float>(params[7 * kWidth + e]))
        << "last sample elem " << e;
  }
  CHECK_CUDA(cudaFree(d_idx));
  CHECK_CUDA(cudaFree(d_out));
}

TEST(EmbeddingForwardMultiTable, MatchesPerTableCalls) {
  CheckMultiTableForwardAll<float, int32_t>();
  CheckMultiTableForwardAll<float, int64_t>();
  CheckMultiTableForwardAll<__half, int32_t>();
  CheckMultiTableForwardAll<__half, int64_t>();
  CheckMultiTableForwardAll<__nv_bfloat16, int32_t>();
  CheckMultiTableForwardAll<__nv_bfloat16, int64_t>();
}

}  // namespace cuembed
