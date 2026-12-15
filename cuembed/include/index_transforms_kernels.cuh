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
#ifndef CUEMBED_INCLUDE_INDEX_TRANSFORMS_KERNELS_CUH_
#define CUEMBED_INCLUDE_INDEX_TRANSFORMS_KERNELS_CUH_

//! cuEmbed main namespace
namespace cuembed {

// Create expanded COO Offsets from CSR Offsets. One warp per sample: samples
// are short (tens of entries), so a CTA per sample leaves most of its threads
// idle.
template <typename OffsetT, typename IndexT>
__global__ void ExtractRowIdsFromCSRKernel(const OffsetT* offsets,
                                           IndexT* row_ids,
                                           const int batch_size) {
  const int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (b >= batch_size) return;
  // 64-bit counter: start + lane or the stride can pass INT_MAX with int32
  // offsets.
  const int64_t start = offsets[b];
  const int64_t end = offsets[b + 1];
  for (int64_t i = start + (threadIdx.x & 31); i < end; i += 32) {
    row_ids[i] = static_cast<IndexT>(b);
  }
}

// Multi-table CSR input (num_tables x batch (table, sample) pairs, table-major,
// table-local ids): add each table's start row (table_row_offsets, cumulative)
// to get one flat id, and give each lookup the row of the [batch, tables * D]
// gradient its (table, sample) reads. One warp per (table, sample).
template <typename IdT, typename OffsetT, typename KeyT>
__global__ void ExtractMultiTableRowIdsKernel(const IdT* local_ids,
                                              const OffsetT* offsets,
                                              const int batch_size,
                                              const int num_tables,
                                              const int64_t* table_row_offsets,
                                              KeyT* flat_ids,
                                              KeyT* grad_rows) {
  // int64: padding warps of the last CTA can pass INT_MAX. Past the check the
  // id is below num_tables * batch_size <= INT_MAX, so it fits int.
  const int64_t id64 =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (id64 >= static_cast<int64_t>(num_tables) * batch_size) return;
  const int table_sample_id = static_cast<int>(id64);
  const int table = table_sample_id / batch_size;
  const int64_t table_start = table_row_offsets[table];
  const KeyT grad_row =
      static_cast<KeyT>((table_sample_id % batch_size) * num_tables + table);
  const int64_t end = offsets[table_sample_id + 1];
  for (int64_t i =
           static_cast<int64_t>(offsets[table_sample_id]) + (threadIdx.x & 31);
       i < end;
       i += 32) {
    // Row address in int64 whatever OffsetT is; the caller guarantees it fits
    // KeyT.
    flat_ids[i] =
        static_cast<KeyT>(static_cast<int64_t>(local_ids[i]) + table_start);
    grad_rows[i] = grad_row;
  }
}

// Create offsets from sequence
template <typename IndexT>
__global__ void ExtractSequenceKernel(const int nnz,
                                      const int int_div,
                                      IndexT* row_ids) {
  const uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < static_cast<uint32_t>(nnz)) {
    row_ids[tid] = static_cast<IndexT>(tid / int_div);
  }
}

template <typename IndexT, typename WeightT>
struct WeightTuple {
  IndexT idx;
  WeightT weight;
};

template <typename IndexT, typename WeightT>
__global__ void PackToTuple(const IndexT* __restrict__ indices,
                            const WeightT* __restrict__ weights,
                            const int nnz,
                            WeightTuple<IndexT, WeightT>* __restrict__ vals) {
  const uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < static_cast<uint32_t>(nnz)) {
    WeightTuple<IndexT, WeightT> t;
    t.idx = indices[tid];
    t.weight = weights[tid];
    vals[tid] = t;
  }
}

template <typename IndexT, typename WeightT>
__global__ void ExtractFromTuple(
    const WeightTuple<IndexT, WeightT>* __restrict__ vals,
    const int nnz,
    IndexT* __restrict__ indices,
    WeightT* __restrict__ weights) {
  const uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < static_cast<uint32_t>(nnz)) {
    indices[tid] = vals[tid].idx;
    weights[tid] = vals[tid].weight;
  }
}

}  // namespace cuembed

#endif  // CUEMBED_INCLUDE_INDEX_TRANSFORMS_KERNELS_CUH_
