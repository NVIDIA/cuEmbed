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
//! Register-level building blocks for the fused optimizer: state/weight
//! load and store and the fp32 gradient accumulator. No optimizer math here.
#ifndef CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_TYPES_CUH_
#define CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_TYPES_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <type_traits>

#include "cuembed/include/embedding_lookup_types.cuh"

namespace cuembed {

// Array extent for K state tensors; K == 0 (stateless, e.g. SGD) stays
// well-formed.
__host__ __device__ constexpr int StateSlots(int k) { return k > 0 ? k : 1; }

/**
 * StatePtrs<StateT, K> -- the kernel-arg bundle of K state-tensor base
 * pointers.  Passed by value (POD).  v1 has K = 2 (Adam: m, v).
 */
template <typename StateT, int K>
struct StatePtrs {
  StateT* p[StateSlots(K)];
};

/**
 * Per-lane state load/store helpers.  Specialized over StateT for 8-wide.
 * Loaded once at gather, mutated through apply, stored once at store --
 * register-resident across the 8-lane unroll.  Byte-level identical to
 * today's adam_step_8wide load/encode sequence: an fp32 state is read as
 * two float4s; a bf16 state is read as a uint4 and decoded per lane.
 */
template <typename StateT, int N>
struct StateLane;

template <>
struct StateLane<float, 8> {
  __device__ __forceinline__ static void Load(const float* __restrict__ p,
                                              float (&out)[8]) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = lo.z;
    out[3] = lo.w;
    out[4] = hi.x;
    out[5] = hi.y;
    out[6] = hi.z;
    out[7] = hi.w;
  }

  __device__ __forceinline__ static void Store(float* __restrict__ p,
                                               const float (&in)[8]) {
    float4 lo, hi;
    lo.x = in[0];
    lo.y = in[1];
    lo.z = in[2];
    lo.w = in[3];
    hi.x = in[4];
    hi.y = in[5];
    hi.z = in[6];
    hi.w = in[7];
    *reinterpret_cast<float4*>(p) = lo;
    *reinterpret_cast<float4*>(p + 4) = hi;
  }
};

template <>
struct StateLane<__nv_bfloat16, 8> {
  __device__ __forceinline__ static void Load(
      const __nv_bfloat16* __restrict__ p, float (&out)[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    out[0] = __bfloat162float(b2[0].x);
    out[1] = __bfloat162float(b2[0].y);
    out[2] = __bfloat162float(b2[1].x);
    out[3] = __bfloat162float(b2[1].y);
    out[4] = __bfloat162float(b2[2].x);
    out[5] = __bfloat162float(b2[2].y);
    out[6] = __bfloat162float(b2[3].x);
    out[7] = __bfloat162float(b2[3].y);
  }

  __device__ __forceinline__ static void Store(__nv_bfloat16* __restrict__ p,
                                               const float (&in)[8]) {
    uint4 raw;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&raw);
    b2[0] = __floats2bfloat162_rn(in[0], in[1]);
    b2[1] = __floats2bfloat162_rn(in[2], in[3]);
    b2[2] = __floats2bfloat162_rn(in[4], in[5]);
    b2[3] = __floats2bfloat162_rn(in[6], in[7]);
    *reinterpret_cast<uint4*>(p) = raw;
  }
};

/**
 * StateBundle<StateT, K, N> -- K state tensors x N lanes, register-resident
 * as fp32.  Loaded from K base pointers; stored back to the same set.
 *
 * The K pointers are passed as a C array that decays to `StateT**` -- the
 * array bound is template-parameter K, so no array-reference is needed.
 */
template <typename StateT, int K, int N>
struct StateBundle {
  float v[StateSlots(K)][N];

  __device__ __forceinline__ static StateBundle Load(StateT* const* ptrs) {
    StateBundle sb;
    _Pragma("unroll")
    for (int k = 0; k < K; ++k) {
      StateLane<StateT, N>::Load(ptrs[k], sb.v[k]);
    }
    return sb;
  }

  __device__ __forceinline__ void Store(StateT* const* ptrs) const {
    _Pragma("unroll")
    for (int k = 0; k < K; ++k) {
      StateLane<StateT, N>::Store(ptrs[k], v[k]);
    }
  }
};

/**
 * Weight pack/unpack helpers, parameterized on GradT.  Stored register-
 * resident as one uint4 (4 regs) -- byte-equivalent to half8 / bfloat16_8.
 * We do NOT take the address of an individual half-pair lane (that spills
 * under __launch_bounds__); the per-lane decode/encode is inlined.
 *
 * Encoding via half2 / __nv_bfloat162 (vs scalar __half / __nv_bfloat16)
 * matters for nothing here -- we always write one lane at a time -- but
 * the half2 alias is what aligns with today's adam_step_8wide layout.
 */
template <typename GradT>
struct WeightPack;

template <>
struct WeightPack<__half> {
  using Raw = uint4;
  using PairT = __half2;

  __device__ __forceinline__ static Raw Load(const __half* __restrict__ p) {
    return *reinterpret_cast<const Raw*>(p);
  }

  __device__ __forceinline__ static void Store(__half* __restrict__ p,
                                               const Raw& raw) {
    *reinterpret_cast<Raw*>(p) = raw;
  }
};

template <>
struct WeightPack<__nv_bfloat16> {
  using Raw = uint4;
  using PairT = __nv_bfloat162;

  __device__ __forceinline__ static Raw Load(
      const __nv_bfloat16* __restrict__ p) {
    return *reinterpret_cast<const Raw*>(p);
  }

  __device__ __forceinline__ static void Store(__nv_bfloat16* __restrict__ p,
                                               const Raw& raw) {
    *reinterpret_cast<Raw*>(p) = raw;
  }
};

// 8-element fp32 accumulator -- matches today's float4 acc_lo / float4 acc_hi
// pair byte-for-byte; renamed for clarity and indexed lane-linearly.  Kept
// as a POD (no constructor) so it lives in registers under __launch_bounds__.
struct Acc8 {
  float v[8];
};

__device__ __forceinline__ Acc8 ZeroAcc8() {
  Acc8 a;
  _Pragma("unroll")
  for (int i = 0; i < 8; ++i) a.v[i] = 0.f;
  return a;
}

// Add 8 contiguous fp32, fp16 or bf16 values into an Acc8.  Used by the
// kernel's gradient accumulator -- same byte ops as today's
// load_vec8_as_float4 + per-lane fp32 += sequence.
template <typename GradT>
__device__ __forceinline__ void Acc8AddVec8(
    Acc8& acc,  // NOLINT(runtime/references)
    const GradT* __restrict__ p) {
  if constexpr (std::is_same_v<GradT, float>) {
    const float4 lo = *reinterpret_cast<const float4*>(p);
    const float4 hi = *reinterpret_cast<const float4*>(p + 4);
    acc.v[0] += lo.x;
    acc.v[1] += lo.y;
    acc.v[2] += lo.z;
    acc.v[3] += lo.w;
    acc.v[4] += hi.x;
    acc.v[5] += hi.y;
    acc.v[6] += hi.z;
    acc.v[7] += hi.w;
  } else if constexpr (std::is_same_v<GradT, __half>) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    acc.v[0] += __half2float(h2[0].x);
    acc.v[1] += __half2float(h2[0].y);
    acc.v[2] += __half2float(h2[1].x);
    acc.v[3] += __half2float(h2[1].y);
    acc.v[4] += __half2float(h2[2].x);
    acc.v[5] += __half2float(h2[2].y);
    acc.v[6] += __half2float(h2[3].x);
    acc.v[7] += __half2float(h2[3].y);
  } else {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    acc.v[0] += __bfloat162float(b2[0].x);
    acc.v[1] += __bfloat162float(b2[0].y);
    acc.v[2] += __bfloat162float(b2[1].x);
    acc.v[3] += __bfloat162float(b2[1].y);
    acc.v[4] += __bfloat162float(b2[2].x);
    acc.v[5] += __bfloat162float(b2[2].y);
    acc.v[6] += __bfloat162float(b2[3].x);
    acc.v[7] += __bfloat162float(b2[3].y);
  }
}

// Eight atomic adds (one per lane) into border_grad; preserves today's
// atomic granularity (single-lane atomics, no vector atomicAdd).
__device__ __forceinline__ void Acc8AtomicAddBorder(
    float* __restrict__ border_grad_at, const Acc8& acc) {
  atomicAdd(border_grad_at + 0, acc.v[0]);
  atomicAdd(border_grad_at + 1, acc.v[1]);
  atomicAdd(border_grad_at + 2, acc.v[2]);
  atomicAdd(border_grad_at + 3, acc.v[3]);
  atomicAdd(border_grad_at + 4, acc.v[4]);
  atomicAdd(border_grad_at + 5, acc.v[5]);
  atomicAdd(border_grad_at + 6, acc.v[6]);
  atomicAdd(border_grad_at + 7, acc.v[7]);
}

// Load an 8-wide fp32 accumulator from border_grad and zero the slot back
// out, restoring the all-zero invariant.  Two 16-byte transfers.
__device__ __forceinline__ Acc8
Acc8LoadAndZeroBorder(float* __restrict__ border_grad_at) {
  Acc8 acc;
  float4 lo = *reinterpret_cast<float4*>(border_grad_at);
  float4 hi = *reinterpret_cast<float4*>(border_grad_at + 4);
  acc.v[0] = lo.x;
  acc.v[1] = lo.y;
  acc.v[2] = lo.z;
  acc.v[3] = lo.w;
  acc.v[4] = hi.x;
  acc.v[5] = hi.y;
  acc.v[6] = hi.z;
  acc.v[7] = hi.w;
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  *reinterpret_cast<float4*>(border_grad_at) = zero4;
  *reinterpret_cast<float4*>(border_grad_at + 4) = zero4;
  return acc;
}

}  // namespace cuembed

#endif  // CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_TYPES_CUH_
