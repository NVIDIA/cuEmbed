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

#include <cuda_fp16.h>
#include <thrust/device_ptr.h>
#include <thrust/equal.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sequence.h>
#include <thrust/universal_vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>

#include "absl/log/check.h"
#include "absl/strings/str_format.h"
#include "cuembed/include/index_transforms.cuh"
#include "gtest/gtest.h"
#include "utils/include/embedding_allocation.h"
#include "utils/include/embedding_utils.h"

// CPU reference implementations
#include "utils/include/index_transforms_cpu.hpp"

namespace cuembed {

enum class DeviceType { kGPU, kCPU };

template <typename T>
class TransposeRefTest : public ::testing::Test {
 public:
  void LaunchTest(const DeviceType device, const bool is_weighted) {
    this->CreateResult();
    this->LaunchKernel(device, is_weighted);
    this->CheckResult(is_weighted);
  }

  typedef typename T::EmbedType EmbedType;
  typedef typename T::IndexType IndexType;

 private:
  void CreateResult() {
    transpose_indices_.reset(new thrust::universal_vector<IndexType>(nnz_));
    transpose_sample_ids_.reset(new thrust::universal_vector<IndexType>(nnz_));
    transpose_weights_.reset(new thrust::universal_vector<EmbedType>(nnz_));
  }
  void LaunchKernel(const DeviceType device, const bool is_weighted) {
    EmbedType* weights = (!is_weighted) ? nullptr : weights_.data().get();
    EmbedType* transpose_weights =
        (!is_weighted) ? nullptr : transpose_weights_->data().get();
    if (device == DeviceType::kCPU) {
      TransposeCpu<IndexType, EmbedType>(sample_ids_.data().get(),
                                         indices_.data().get(),
                                         weights,
                                         nnz_,
                                         transpose_indices_->data().get(),
                                         transpose_sample_ids_->data().get(),
                                         transpose_weights);
    } else if (device == DeviceType::kGPU) {
      size_t lwork;
      Transpose<IndexType, EmbedType>(sample_ids_.data().get(),
                                      indices_.data().get(),
                                      weights,
                                      nnz_,
                                      transpose_indices_->data().get(),
                                      transpose_sample_ids_->data().get(),
                                      transpose_weights,
                                      nullptr,
                                      &lwork);

      thrust::device_vector<char> t_work(lwork);

      Transpose<IndexType, EmbedType>(sample_ids_.data().get(),
                                      indices_.data().get(),
                                      weights,
                                      nnz_,
                                      transpose_indices_->data().get(),
                                      transpose_sample_ids_->data().get(),
                                      transpose_weights,
                                      t_work.data().get(),
                                      &lwork);
      CHECK_CUDA(cudaDeviceSynchronize());
    } else {
      CHECK(false) << "not supported device";
    }
  }
  void CheckResult(const bool is_weighted) {
    for (int64_t i = 0; i < nnz_; ++i) {
      EXPECT_EQ(transpose_indices_->data()[i],
                ref_transpose_indices_.data()[i]);

      // No repeated indices so exact match is ensured for weights and
      // sample_ids
      EXPECT_EQ(transpose_sample_ids_->data()[i],
                ref_transpose_sample_ids_.data()[i]);
      if (is_weighted) {
        EXPECT_EQ(transpose_weights_->data()[i],
                  ref_transpose_weights_.data()[i]);
      }
    }
  }

 private:
  const int nnz_{4};
  thrust::universal_vector<IndexType> indices_{1, 3, 0, 4};
  thrust::universal_vector<IndexType> sample_ids_{0, 0, 1, 1};
  thrust::universal_vector<EmbedType> weights_{1.f, 0.5f, 1.f, 0.5f};
  const thrust::universal_vector<IndexType> ref_transpose_indices_{0, 1, 3, 4};
  const thrust::universal_vector<IndexType> ref_transpose_sample_ids_{
      1, 0, 0, 1};
  const thrust::universal_vector<IndexType> ref_transpose_sample_ids_concat_{
      2, 0, 1, 3};
  const thrust::universal_vector<EmbedType> ref_transpose_weights_{
      1.f, 1.f, 0.5f, 0.5f};

  std::unique_ptr<thrust::universal_vector<IndexType>> transpose_indices_;
  std::unique_ptr<thrust::universal_vector<IndexType>> transpose_sample_ids_;
  std::unique_ptr<thrust::universal_vector<EmbedType>> transpose_weights_;
};

TYPED_TEST_SUITE_P(TransposeRefTest);

TYPED_TEST_P(TransposeRefTest, TestAgainstRefCpu) {
  for (const auto weighted : {true, false}) {
    this->LaunchTest(DeviceType::kCPU, weighted);
  }
}

TYPED_TEST_P(TransposeRefTest, TestAgainstRefGpu) {
  for (const auto weighted : {true, false}) {
    this->LaunchTest(DeviceType::kGPU, weighted);
  }
}

REGISTER_TYPED_TEST_SUITE_P(TransposeRefTest,
                            TestAgainstRefCpu,
                            TestAgainstRefGpu);

template <typename EmbedT, typename IndexT>
struct EmbedTestTypeCombo {
  typedef EmbedT EmbedType;
  typedef IndexT IndexType;
};

typedef ::testing::Types<EmbedTestTypeCombo<float, int32_t>,
                         EmbedTestTypeCombo<float, int64_t>,
                         EmbedTestTypeCombo<__half, int32_t>,
                         EmbedTestTypeCombo<__half, int64_t>>
    EmbedTestTypes;

char TransposeRefTestNameGlobal[] = "TransposeRefTest_";
INSTANTIATE_TYPED_TEST_SUITE_P(
    Transpose,
    TransposeRefTest,
    EmbedTestTypes,
    utils::EmbeddingRefTestNames<TransposeRefTestNameGlobal>);

// Sorting only the bits a row id needs gives the same result as sorting the
// full key. Keys use the whole [0, 2^bits) range (including its top value),
// offset by `base` to put them at the top of the key width.
template <typename IndexT>
void ExpectEndBitMatchesFullSort(int bits, IndexT base) {
  constexpr int kNnz = 100000;
  std::mt19937_64 rng(7 + bits);
  std::vector<IndexT> h(kNnz);
  for (auto& x : h) {
    x = base + static_cast<IndexT>(rng() & ((uint64_t{1} << bits) - 1));
  }
  h[0] = base;
  h[1] = base + static_cast<IndexT>((uint64_t{1} << bits) - 1);
  thrust::device_vector<IndexT> idx(h.begin(), h.end());
  thrust::device_vector<IndexT> iota(kNnz);
  thrust::sequence(iota.begin(), iota.end());
  thrust::device_vector<IndexT> rows_full(kNnz), cols_full(kNnz),
      rows_bits(kNnz), cols_bits(kNnz);
  size_t lwork = 0;
  TransposeUnweighted<IndexT>(iota.data().get(),
                              idx.data().get(),
                              kNnz,
                              nullptr,
                              nullptr,
                              nullptr,
                              &lwork);
  thrust::device_vector<char> work(lwork);
  TransposeUnweighted<IndexT>(iota.data().get(),
                              idx.data().get(),
                              kNnz,
                              rows_full.data().get(),
                              cols_full.data().get(),
                              work.data().get(),
                              &lwork);
  // The bits above `bits` are the same in every key (base is a multiple of
  // 2^bits).
  const int end_bit = bits;
  TransposeUnweighted<IndexT>(iota.data().get(),
                              idx.data().get(),
                              kNnz,
                              rows_bits.data().get(),
                              cols_bits.data().get(),
                              work.data().get(),
                              &lwork,
                              0,
                              end_bit);
  EXPECT_TRUE(
      thrust::equal(rows_full.begin(), rows_full.end(), rows_bits.begin()))
      << bits << " bits";
  EXPECT_TRUE(
      thrust::equal(cols_full.begin(), cols_full.end(), cols_bits.begin()))
      << bits << " bits";
}

// Same for the weighted transpose: rows, cols and weights all match.
template <typename IndexT>
void ExpectWeightedEndBitMatchesFullSort(int bits) {
  constexpr int kNnz = 100000;
  std::mt19937_64 rng(11 + bits);
  std::vector<IndexT> h(kNnz);
  std::vector<float> hw(kNnz);
  for (int i = 0; i < kNnz; ++i) {
    h[i] = static_cast<IndexT>(rng() & ((uint64_t{1} << bits) - 1));
    hw[i] = static_cast<float>(i);
  }
  thrust::device_vector<IndexT> idx(h.begin(), h.end());
  thrust::device_vector<float> w(hw.begin(), hw.end());
  thrust::device_vector<IndexT> iota(kNnz);
  thrust::sequence(iota.begin(), iota.end());
  thrust::device_vector<IndexT> rows_full(kNnz), cols_full(kNnz),
      rows_bits(kNnz), cols_bits(kNnz);
  thrust::device_vector<float> w_full(kNnz), w_bits(kNnz);
  size_t lwork = 0;
  Transpose<IndexT, float>(iota.data().get(),
                           idx.data().get(),
                           w.data().get(),
                           kNnz,
                           nullptr,
                           nullptr,
                           nullptr,
                           nullptr,
                           &lwork);
  thrust::device_vector<char> work(lwork);
  Transpose<IndexT, float>(iota.data().get(),
                           idx.data().get(),
                           w.data().get(),
                           kNnz,
                           rows_full.data().get(),
                           cols_full.data().get(),
                           w_full.data().get(),
                           work.data().get(),
                           &lwork);
  Transpose<IndexT, float>(iota.data().get(),
                           idx.data().get(),
                           w.data().get(),
                           kNnz,
                           rows_bits.data().get(),
                           cols_bits.data().get(),
                           w_bits.data().get(),
                           work.data().get(),
                           &lwork,
                           0,
                           bits);
  EXPECT_TRUE(
      thrust::equal(rows_full.begin(), rows_full.end(), rows_bits.begin()))
      << bits << " bits";
  EXPECT_TRUE(
      thrust::equal(cols_full.begin(), cols_full.end(), cols_bits.begin()))
      << bits << " bits";
  EXPECT_TRUE(thrust::equal(w_full.begin(), w_full.end(), w_bits.begin()))
      << bits << " bits";
}

TEST(TransposeEndBit, MatchesFullWidthSort) {
  for (int bits : {1, 7, 8, 9, 10, 16, 23, 24, 30}) {
    ExpectEndBitMatchesFullSort<int32_t>(bits, 0);
  }
  for (int bits : {1, 8, 10, 17, 24, 33, 40}) {
    ExpectEndBitMatchesFullSort<int64_t>(bits, 0);
  }
}

TEST(TransposeEndBit, WeightedMatchesFullWidthSort) {
  for (int bits : {1, 9, 17, 30}) {
    ExpectWeightedEndBitMatchesFullSort<int32_t>(bits);
  }
  for (int bits : {10, 33}) {
    ExpectWeightedEndBitMatchesFullSort<int64_t>(bits);
  }
}

// Keys whose bits above end_bit are all equal (a high constant): sorting only
// the low bits is still exact.
TEST(TransposeEndBit, HighConstantKeysMatchFullWidthSort) {
  ExpectEndBitMatchesFullSort<int64_t>(10, int64_t{1} << 40);
  ExpectEndBitMatchesFullSort<int64_t>(20, int64_t{3} << 40);
  ExpectEndBitMatchesFullSort<int32_t>(10, int32_t{1} << 20);
}

// Samples of every size, including empty ones and ones much longer than a warp.
TEST(ExtractRowIds, MatchesCpuExpansion) {
  const std::vector<int> lens = {
      0, 1, 5, 31, 32, 33, 64, 0, 0, 200, 4096, 7, 0, 1};
  std::vector<int64_t> offsets(1, 0);
  for (int rep = 0; rep < 300; ++rep) {
    for (int l : lens) {
      offsets.push_back(offsets.back() +
                        ((l == 4096) ? (rep % 7 == 0 ? 4096 : 3) : l));
    }
  }
  const int num_samples = static_cast<int>(offsets.size()) - 1;
  const int64_t nnz = offsets.back();
  std::vector<int64_t> expect(nnz);
  for (int b = 0; b < num_samples; ++b) {
    for (int64_t i = offsets[b]; i < offsets[b + 1]; ++i) expect[i] = b;
  }
  thrust::device_vector<int64_t> d_off(offsets.begin(), offsets.end());
  thrust::device_vector<int64_t> d_ids(nnz, -1);
  ExtractRowIdsFromCSR<int64_t, int64_t>(
      d_off.data().get(), num_samples, d_ids.data().get());
  thrust::host_vector<int64_t> got = d_ids;
  EXPECT_TRUE(std::equal(got.begin(), got.end(), expect.begin()));
}

// Multi-table input with unequal row counts (a 1-row table among them): ids
// come out flat and each lookup points at its (table, sample)'s gradient row.
TEST(ExtractMultiTableRowIds, MatchesCpu) {
  constexpr int kBatch = 17;
  const std::vector<int64_t> rows = {1000, 1, 37, 5000};
  const int num_tables = static_cast<int>(rows.size());
  std::vector<int64_t> table_start(1, 0);
  for (int64_t r : rows) table_start.push_back(table_start.back() + r);
  std::mt19937 rng(11);
  std::vector<int64_t> offsets(1, 0), local;
  for (int table_sample_id = 0; table_sample_id < num_tables * kBatch;
       ++table_sample_id) {
    const int len = rng() % 40;  // includes empty ones
    for (int j = 0; j < len; ++j) {
      local.push_back(rng() % rows[table_sample_id / kBatch]);
    }
    offsets.push_back(offsets.back() + len);
  }
  // Make the last id of each table appear (first sample of the table, if its
  // (table, sample) is non-empty).
  for (int t = 0; t < num_tables; ++t) {
    const int table_sample_id = t * kBatch;
    if (offsets[table_sample_id + 1] > offsets[table_sample_id]) {
      local[offsets[table_sample_id]] = rows[t] - 1;
    }
  }
  const int nnz = static_cast<int>(local.size());
  std::vector<int32_t> expect_ids(nnz), expect_samples(nnz);
  for (int table_sample_id = 0; table_sample_id < num_tables * kBatch;
       ++table_sample_id) {
    for (int64_t i = offsets[table_sample_id]; i < offsets[table_sample_id + 1];
         ++i) {
      expect_ids[i] = static_cast<int32_t>(
          local[i] + table_start[table_sample_id / kBatch]);
      expect_samples[i] =
          (table_sample_id % kBatch) * num_tables + table_sample_id / kBatch;
    }
  }
  thrust::device_vector<int64_t> d_local(local.begin(), local.end()),
      d_off(offsets.begin(), offsets.end());
  thrust::device_vector<int64_t> d_start(table_start.begin(),
                                         table_start.end());
  thrust::device_vector<int32_t> d_ids(nnz), d_samples(nnz);
  ExtractMultiTableRowIds<int64_t, int64_t, int32_t>(d_local.data().get(),
                                                     d_off.data().get(),
                                                     kBatch,
                                                     num_tables,
                                                     d_start.data().get(),
                                                     d_ids.data().get(),
                                                     d_samples.data().get());
  thrust::host_vector<int32_t> got_ids = d_ids, got_samples = d_samples;
  EXPECT_TRUE(std::equal(got_ids.begin(), got_ids.end(), expect_ids.begin()));
  EXPECT_TRUE(std::equal(
      got_samples.begin(), got_samples.end(), expect_samples.begin()));
}

// CSR offset width must not limit the row address: int32 offsets, int64 keys,
// table starts above 2^31.
TEST(ExtractMultiTableRowIds, Int32OffsetsKeepWideRowAddress) {
  constexpr int kTables = 3, kBatch = 1;
  const int64_t k = int64_t{1} << 30;
  thrust::device_vector<int64_t> d_local(1, 7);
  thrust::device_vector<int32_t> d_off(std::vector<int32_t>{0, 0, 0, 1});
  thrust::device_vector<int64_t> d_start(
      std::vector<int64_t>{0, k, 2 * k, 3 * k});
  thrust::device_vector<int64_t> d_ids(1, -1), d_samples(1, -1);
  ExtractMultiTableRowIds<int64_t, int32_t, int64_t>(d_local.data().get(),
                                                     d_off.data().get(),
                                                     kBatch,
                                                     kTables,
                                                     d_start.data().get(),
                                                     d_ids.data().get(),
                                                     d_samples.data().get());
  thrust::host_vector<int64_t> ids = d_ids, samples = d_samples;
  EXPECT_EQ(ids[0], 2147483655);
  EXPECT_EQ(samples[0], 2);
}

namespace {
struct BagOfLookup {
  __host__ __device__ int operator()(int64_t i) const {
    return static_cast<int>(i / 2048);
  }
};
}  // namespace

// int32 offsets that reach INT_MAX: 2^31 - 1 lookups in bags of at most 2048.
// The lane loop must not wrap past INT_MAX. Needs ~8 GiB.
TEST(ExtractRowIds, Int32OffsetsNearIntMaxDoNotWrap) {
  constexpr int64_t kLookups = std::numeric_limits<int32_t>::max();
  constexpr int kBagLen = 2048;
  const int num_bags = static_cast<int>((kLookups + kBagLen - 1) / kBagLen);
  size_t free_bytes = 0, total = 0;
  CHECK_CUDA(cudaMemGetInfo(&free_bytes, &total));
  if (free_bytes < kLookups * sizeof(int32_t) + (size_t{1} << 30)) {
    GTEST_SKIP() << "needs ~8 GiB";
  }
  std::vector<int32_t> h_offsets(num_bags + 1);
  for (int b = 0; b <= num_bags; ++b) {
    h_offsets[b] = static_cast<int32_t>(
        std::min<int64_t>(static_cast<int64_t>(b) * kBagLen, kLookups));
  }
  thrust::device_vector<int32_t> offsets(h_offsets.begin(), h_offsets.end());
  int32_t* d_rows = nullptr;
  CHECK_CUDA(cudaMalloc(&d_rows, kLookups * sizeof(int32_t)));
  CHECK_CUDA(cudaMemset(d_rows, 0xff, kLookups * sizeof(int32_t)));
  ExtractRowIdsFromCSR(offsets.data().get(), num_bags, d_rows);
  CHECK_CUDA(cudaDeviceSynchronize());
  thrust::device_ptr<int32_t> rows(d_rows);
  EXPECT_TRUE(thrust::equal(
      rows,
      rows + kLookups,
      thrust::make_transform_iterator(
          thrust::make_counting_iterator<int64_t>(0), BagOfLookup())));
  CHECK_CUDA(cudaFree(d_rows));
}

// An empty batch (or zero tables) launches nothing.
TEST(ExtractRowIds, EmptyBatchIsNoop) {
  thrust::device_vector<int32_t> offsets(2, 0), rows(4), samples(4), ids(4);
  thrust::device_vector<int64_t> table_start(3, 0);
  ExtractRowIdsFromCSR(offsets.data().get(), 0, rows.data().get());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  ExtractMultiTableRowIds(ids.data().get(),
                          offsets.data().get(),
                          /*batch_size=*/0,
                          /*num_tables=*/2,
                          table_start.data().get(),
                          rows.data().get(),
                          samples.data().get());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  ExtractMultiTableRowIds(ids.data().get(),
                          offsets.data().get(),
                          /*batch_size=*/4,
                          /*num_tables=*/0,
                          table_start.data().get(),
                          rows.data().get(),
                          samples.data().get());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
}

// Zero lookups or zero bags launch nothing, and leave outputs alone; the
// gradient is still zeroed.
TEST(EmptyInputs, AreNoops) {
  thrust::universal_vector<int64_t> ids(4, 7), ids2(4, 7), ids3(4, 7);
  thrust::universal_vector<float> w(4, 1.f), w2(4, 1.f), grad(8, 1.f);
  ExtractRowIdsFromFixed(0, 4, ids.data().get());
  ExtractRowIdsForConcat(0, ids.data().get());
  size_t lwork = 0;
  Transpose(ids.data().get(),
            ids.data().get(),
            w.data().get(),
            0,
            ids2.data().get(),
            ids3.data().get(),
            w2.data().get(),
            nullptr,
            &lwork);
  size_t lscan = 0;
  ComputeCompressedGradIndices(
      ids.data().get(), 0, ids2.data().get(), nullptr, &lscan);
  thrust::universal_vector<char> work(std::max(lwork, lscan) + 1);
  Transpose(ids.data().get(),
            ids.data().get(),
            w.data().get(),
            0,
            ids2.data().get(),
            ids3.data().get(),
            w2.data().get(),
            work.data().get(),
            &lwork);
  ComputeCompressedGradIndices(
      ids.data().get(), 0, ids2.data().get(), work.data().get(), &lscan);
  for (int64_t* remap : {static_cast<int64_t*>(nullptr), ids2.data().get()}) {
    EmbeddingBackward(w.data().get(),
                      4,
                      2,
                      0,
                      ids.data().get(),
                      ids.data().get(),
                      remap,
                      w.data().get(),
                      /*skip_grad_init=*/false,
                      grad.data().get(),
                      ids3.data().get());
  }
  EmbeddingForward<float, float, int64_t, int64_t>(w.data().get(),
                                                   4,
                                                   ids.data().get(),
                                                   ids.data().get(),
                                                   nullptr,
                                                   /*batch_size=*/0,
                                                   0,
                                                   CombineMode::kSum,
                                                   w2.data().get());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(ids[i], 7);
    EXPECT_EQ(ids2[i], 7);
    EXPECT_EQ(ids3[i], 7);
    EXPECT_EQ(w2[i], 1.f);
  }
  for (float g : grad) EXPECT_EQ(g, 0.f);
}

TEST(EmbeddingBackward, Fp16SumsInFp32) {
  // 2048 + 127 * 1 for one row: an fp16 running sum stalls at 2048.
  const int nnz = 128, width = 8;
  thrust::universal_vector<__half> grad_y(nnz * width, __float2half(1.f));
  for (int j = 0; j < width; ++j) grad_y[j] = __float2half(2048.f);
  thrust::universal_vector<int64_t> rows(nnz, 0), samples(nnz), inv(nnz);
  thrust::sequence(samples.begin(), samples.end());
  thrust::universal_vector<__half> grad(width);
  EmbeddingBackward<__half, int64_t>(grad_y.data().get(),
                                     width,
                                     1,
                                     nnz,
                                     rows.data().get(),
                                     samples.data().get(),
                                     nullptr,
                                     nullptr,
                                     false,
                                     grad.data().get(),
                                     inv.data().get());
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  for (int j = 0; j < width; ++j) EXPECT_NEAR(__half2float(grad[j]), 2175, 1);
}

}  // namespace cuembed
