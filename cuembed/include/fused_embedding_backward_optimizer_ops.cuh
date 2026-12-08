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
#ifndef CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_OPS_CUH_
#define CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_OPS_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "cuembed/include/embedding_lookup_types.cuh"
#include "cuembed/include/fused_embedding_backward_optimizer_types.cuh"

namespace cuembed {

/**
 * AdamMode -- preserved for callers (utils wrapper, PyTorch shim).  The
 * kernels no longer dispatch on this; the caller translates AdamMode into
 * the (MathPolicy, PaddingPolicy) pair used by the new generic kernels.
 *
 *   kSparseAdamStrict : torch.optim.SparseAdam contract (eps OUTSIDE sqrt)
 *                       with __fsqrt_rn / __fdiv_rn intrinsics; padding row 0
 *                       skipped.
 *   kSparseAdamFast   : Same SparseAdam contract but plain sqrtf / `/` so
 *                       --use_fast_math rewrites them; padding row 0 skipped.
 *   kAdamFast         : Apex/FBGEMM Adam contract (eps INSIDE sqrt):
 *                         w -= (lr/bc1) * m * rsqrt(v/bc2 + eps)
 *                       Padding row 0 processed normally.
 */
enum class AdamMode : int {
  kSparseAdamStrict = 0,
  kSparseAdamFast = 1,
  kAdamFast = 2,
};

/**
 * Slice size: the number of sorted lookups one thread row walks serially.
 * Short slices put more rows in flight on small calls; long slices cost fewer
 * border rows on big ones. Measured on B200 (see the study README): 32 below
 * 1M lookups, 64 below 4M, 128 above (tuned for SGD; an optimizer with
 * kFixedSliceSize > 0 ignores it).
 * `-DFUSED_ADAM_SLICE_SIZE=N` pins it for every optimizer.
 */
inline int SelectSliceSize(int nnz) {
  return nnz < (1 << 20) ? 32 : nnz < (1 << 22) ? 64 : 128;
}

/**
 * Adam bias-correction factors.  Preserved verbatim -- callers still compute
 * bc1 / bc2 from `step` via this helper and then pass them into
 * AdamPolicy::make_hyper.
 */
inline void AdamBiasCorrection(
    int step, float beta1, float beta2, float* bc1, float* bc2) {
  *bc1 = 1.0f - powf(beta1, static_cast<float>(step));
  *bc2 = 1.0f - powf(beta2, static_cast<float>(step));
}

// Conservative byte-size for the boundary-gradient scratch buffer.  Sized
// to hold one fp32 row per nnz position (every nnz position could in
// principle be a unique remapped row).
inline std::size_t GetFusedAdamBorderGradScratchSize(int nnz, int embed_width) {
  return static_cast<std::size_t>(nnz) * static_cast<std::size_t>(embed_width) *
         sizeof(float);
}

// Block-y dimension that owns one nnz-slice per thread row.  Matches today's
// launch shape (256 threads / threads_per_row).
inline int SelectNzBlocksPerCta(int embed_width) {
  const int threads_per_row = embed_width / 8;
  const int blocks = 256 / threads_per_row;
  return blocks > 1 ? blocks : 1;
}

/**
 * MathPolicy -- selects sqrt/div precision.  Orthogonal to OptimizerPolicy.
 */
struct StrictMath {
  __device__ __forceinline__ static float Sqrt(float x) {
    return __fsqrt_rn(x);
  }
  __device__ __forceinline__ static float Div(float a, float b) {
    return __fdiv_rn(a, b);
  }
};

struct FastMath {
  __device__ __forceinline__ static float Sqrt(float x) { return ::sqrtf(x); }
  __device__ __forceinline__ static float Div(float a, float b) {
    return a / b;
  }
};

/**
 * PaddingPolicy -- whether row 0 is skipped (the SparseAdam contract) or
 * applied (the Apex Adam contract).  Read by the kernel; also read by
 * AdamPolicy::apply_lane to select eps-inside-sqrt (ApplyRow0) vs
 * eps-outside-sqrt (SkipRow0) math.  The coupling is intentional and
 * follows the design-doc table:
 *     adam_fast        : FastMath  + ApplyRow0  (eps inside)
 *     sparseadam_fast  : FastMath  + SkipRow0   (eps outside)
 *     sparseadam_strict: StrictMath + SkipRow0  (eps outside)
 */
struct ApplyRow0 {
  static constexpr bool kSkipRow0 = false;
};
struct SkipRow0 {
  static constexpr bool kSkipRow0 = true;
};

/**
 * AdamPolicy -- the only OptimizerPolicy that ships in v1.
 *
 * kStateCount = 2  (m, v).
 * HyperT bundles (lr, beta1, beta2, ob1=1-beta1, ob2=1-beta2, eps, bc1, bc2)
 * and is passed by value to the kernel.
 *
 * RowConsts holds per-row intermediates hoisted out of the lane unroll.
 * For SparseAdam:   step_scale = MathPolicy::Div(lr * Sqrt(bc2), bc1)
 * For Apex Adam:    unused (zeroed).
 */
struct AdamPolicy {
  static constexpr int kStateCount = 2;
  // Launch bound (CTAs per SM). The two state tensors need more registers than
  // SGD, so Adam keeps the original 5.
  static constexpr int kMinBlocksPerSm = 5;
  // Lookups per slice. Adam keeps the original fixed 256; the per-call
  // SelectSliceSize heuristic was tuned for SGD only.
  static constexpr int kFixedSliceSize = 256;

  struct HyperT {
    float lr, beta1, beta2;
    float ob1, ob2;
    float eps;
    float bc1, bc2;
  };

  struct RowConsts {
    float step_scale;
  };

  // Caller computes bc1, bc2 via cuembed::AdamBiasCorrection(step, ...).
  __host__ static HyperT make_hyper(
      float lr, float beta1, float beta2, float eps, float bc1, float bc2) {
    HyperT h;
    h.lr = lr;
    h.beta1 = beta1;
    h.beta2 = beta2;
    h.ob1 = 1.0f - beta1;
    h.ob2 = 1.0f - beta2;
    h.eps = eps;
    h.bc1 = bc1;
    h.bc2 = bc2;
    return h;
  }

  template <typename MathPolicy, typename PaddingPolicy>
  __device__ __forceinline__ static RowConsts row_precompute(const HyperT& h) {
    RowConsts c;
    if constexpr (PaddingPolicy::kSkipRow0) {
      // SparseAdam: hoist `lr * sqrt(bc2) / bc1` out of the 8-lane unroll.
      // Matches today's adam_step_8wide's pre-loop step_scale exactly.
      const float sqrt_bc2 = MathPolicy::Sqrt(h.bc2);
      c.step_scale = MathPolicy::Div(h.lr * sqrt_bc2, h.bc1);
    } else {
      c.step_scale = 0.f;  // unused for Apex Adam (eps-inside) path.
    }
    return c;
  }

  // Per-lane fp32 update.  Identical math to today's ADAM_LANE macro pair.
  //   ApplyRow0 (Apex Adam, eps inside sqrt):
  //     w -= lr * (m/bc1) * rsqrt(v/bc2 + eps)
  //   SkipRow0  (SparseAdam, eps outside sqrt; MathPolicy picks intrinsics):
  //     w -= step_scale * m / (sqrt(v) + eps)
  template <typename MathPolicy, typename PaddingPolicy>
  __device__ __forceinline__ static void apply_lane(
      float& w_f,  // NOLINT(runtime/references)
      float (&s)[kStateCount],
      float g_f,
      const HyperT& h,
      const RowConsts& c) {
    s[0] = h.beta1 * s[0] + h.ob1 * g_f;
    s[1] = h.beta2 * s[1] + h.ob2 * g_f * g_f;
    if constexpr (!PaddingPolicy::kSkipRow0) {
      // Apex/FBGEMM Adam: eps INSIDE sqrt; one MUFU.RSQ on the critical path.
      const float step_sz =
          h.lr * (s[0] / h.bc1) * rsqrtf(s[1] / h.bc2 + h.eps);
      w_f -= step_sz;
    } else {
      // PyTorch SparseAdam: eps OUTSIDE sqrt; Strict vs Fast picks intrinsics.
      const float step_sz =
          MathPolicy::Div(c.step_scale * s[0], MathPolicy::Sqrt(s[1]) + h.eps);
      w_f -= step_sz;
    }
  }
};

/**
 * SgdPolicy -- w -= lr * g.  Stateless (K = 0): no state loads or stores.
 */
struct SgdPolicy {
  static constexpr int kStateCount = 0;
  static constexpr int kMinBlocksPerSm = 8;
  static constexpr int kFixedSliceSize =
      0;  // 0: choose per call with SelectSliceSize

  struct HyperT {
    float lr;
  };

  struct RowConsts {};

  __host__ static HyperT make_hyper(float lr) { return {lr}; }

  template <typename MathPolicy, typename PaddingPolicy>
  __device__ __forceinline__ static RowConsts row_precompute(const HyperT&) {
    return {};
  }

  template <typename MathPolicy, typename PaddingPolicy>
  __device__ __forceinline__ static void apply_lane(
      float& w_f,  // NOLINT(runtime/references)
      float (&)[StateSlots(kStateCount)],
      float g_f,
      const HyperT& h,
      const RowConsts&) {
    w_f -= h.lr * g_f;
  }
};

/**
 * Optimizer<OptimizerPolicy, MathPolicy, PaddingPolicy, GradT, StateT, N>
 * -- per-row update harness.  Holds K = OptimizerPolicy::kStateCount.
 *
 * gather  : load 8 weights + K x 8 state lanes into registers
 * apply   : 8-lane unroll calling OptimizerPolicy::apply_lane
 * store   : write 8 weights + K x 8 state lanes back to memory
 * step    : gather + apply + store
 *
 * The three-method split is exposed so future work can interleave the
 * state load with the tail of the gradient reduction.
 */
template <typename OptimizerPolicy_,
          typename MathPolicy_,
          typename PaddingPolicy_,
          typename GradT_,
          typename StateT_,
          int kElemsPerLoad_>
struct Optimizer {
  using OptimizerPolicy = OptimizerPolicy_;
  using MathPolicy = MathPolicy_;
  using PaddingPolicy = PaddingPolicy_;
  using GradT = GradT_;
  using StateT = StateT_;
  static constexpr int kElemsPerLoad = kElemsPerLoad_;
  static constexpr int K = OptimizerPolicy::kStateCount;
  static constexpr int kMinBlocksPerSm = OptimizerPolicy::kMinBlocksPerSm;

  using HyperT = typename OptimizerPolicy::HyperT;
  using RowConsts = typename OptimizerPolicy::RowConsts;
  using WPack = WeightPack<GradT>;
  using WRaw = typename WPack::Raw;
  using WPairT = typename WPack::PairT;
  using SBundle = StateBundle<StateT, K, kElemsPerLoad>;

  static_assert(kElemsPerLoad == 8, "v1 only supports kElemsPerLoad == 8.");

  __device__ __forceinline__ static void gather(
      GradT* __restrict__ w_at,
      StateT* const* s_at,
      WRaw& w_packed,  // NOLINT(runtime/references)
      SBundle& sb) {   // NOLINT(runtime/references)
    w_packed = WPack::Load(w_at);
    sb = SBundle::Load(s_at);
  }

  __device__ __forceinline__ static void apply(
      WRaw& w_packed,  // NOLINT(runtime/references)
      SBundle& sb,     // NOLINT(runtime/references)
      const Acc8& acc,
      const HyperT& h) {
    const RowConsts c =
        OptimizerPolicy::template row_precompute<MathPolicy, PaddingPolicy>(h);
    WPairT* hw = reinterpret_cast<WPairT*>(&w_packed);

    // 8-lane unroll.  Each iteration:
    //   1. decode weight lane fp16/bf16 -> fp32
    //   2. read s[K] = { sb.v[0][lane], sb.v[1][lane], ... }
    //   3. call OptimizerPolicy::apply_lane (updates w_f, s[K] in place)
    //   4. encode weight lane fp32 -> fp16/bf16
    //   5. write s[K] back into sb.v[*][lane]
    //
    // The pair-indexed decode/encode (hw[lane>>1].x / .y) matches today's
    // ADAM_LANE expansion byte-for-byte; nvcc keeps everything register-
    // resident under __launch_bounds__(256, 5).
    ApplyOne<0>(hw, sb, acc, h, c);
    ApplyOne<1>(hw, sb, acc, h, c);
    ApplyOne<2>(hw, sb, acc, h, c);
    ApplyOne<3>(hw, sb, acc, h, c);
    ApplyOne<4>(hw, sb, acc, h, c);
    ApplyOne<5>(hw, sb, acc, h, c);
    ApplyOne<6>(hw, sb, acc, h, c);
    ApplyOne<7>(hw, sb, acc, h, c);
  }

  __device__ __forceinline__ static void store(GradT* __restrict__ w_at,
                                               StateT* const* s_at,
                                               const WRaw& w_packed,
                                               const SBundle& sb) {
    WPack::Store(w_at, w_packed);
    sb.Store(s_at);
  }

  __device__ __forceinline__ static void step(GradT* __restrict__ w_at,
                                              StateT* const* s_at,
                                              const Acc8& acc,
                                              const HyperT& h) {
    WRaw w_packed;
    SBundle sb;
    gather(w_at, s_at, w_packed, sb);
    apply(w_packed, sb, acc, h);
    store(w_at, s_at, w_packed, sb);
  }

 private:
  // Per-lane core.  Templated on Lane so the pair indexing is compile-time
  // constant -- prevents nvcc from taking the address of a half-pair lane.
  template <int Lane>
  __device__ __forceinline__ static void ApplyOne(
      WPairT* hw,
      SBundle& sb,  // NOLINT(runtime/references)
      const Acc8& acc,
      const HyperT& h,
      const RowConsts& c) {
    static_assert(Lane >= 0 && Lane < 8, "Lane out of range.");
    constexpr int kPair = Lane >> 1;
    constexpr bool kLanePairLo = ((Lane & 1) == 0);

    // Decode weight lane fp16/bf16 -> fp32.  if constexpr on the pair-lane
    // index avoids the compiler having to dead-strip the unused branch.
    float w_f;
    if constexpr (std::is_same_v<GradT, __half>) {
      if constexpr (kLanePairLo)
        w_f = __half2float(hw[kPair].x);
      else
        w_f = __half2float(hw[kPair].y);
    } else {
      if constexpr (kLanePairLo)
        w_f = __bfloat162float(hw[kPair].x);
      else
        w_f = __bfloat162float(hw[kPair].y);
    }

    // Materialize fp32 state lane vector.
    float s[StateSlots(K)];
    _Pragma("unroll")
    for (int k = 0; k < K; ++k) s[k] = sb.v[k][Lane];

    // Per-lane Adam (math identical to today's ADAM_LANE).
    OptimizerPolicy::template apply_lane<MathPolicy, PaddingPolicy>(
        w_f, s, acc.v[Lane], h, c);

    // Write the updated state lanes back.
    _Pragma("unroll")
    for (int k = 0; k < K; ++k) sb.v[k][Lane] = s[k];

    // Encode weight lane fp32 -> fp16/bf16.
    if constexpr (std::is_same_v<GradT, __half>) {
      const __half hv = __float2half(w_f);
      if constexpr (kLanePairLo)
        hw[kPair].x = hv;
      else
        hw[kPair].y = hv;
    } else {
      const __nv_bfloat16 bv = __float2bfloat16_rn(w_f);
      if constexpr (kLanePairLo)
        hw[kPair].x = bv;
      else
        hw[kPair].y = bv;
    }
  }
};

}  // namespace cuembed

#endif  // CUEMBED_INCLUDE_FUSED_EMBEDDING_BACKWARD_OPTIMIZER_OPS_CUH_
