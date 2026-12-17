// Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "cuembed/include/embedding_lookup.cuh"
#include "cuembed/include/fused_embedding_backward_optimizer.cuh"
#include "cuembed/include/index_transforms.cuh"

// PyTorch op implementations; registered as cuembed_pyt::cuembed_* below.
namespace cuembed_torch {

// The kernels use vector loads of up to 16 bytes.
void CheckAligned(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
              name,
              " must be 16-byte aligned");
}

// The kernels read a row with up to 1024 threads of 4-, 8- or 16-byte loads.
void CheckParams(const torch::Tensor& t, const char* name = "params") {
  TORCH_CHECK(t.dim() == 2 && t.is_contiguous(), name, " must be 2-D");
  const int64_t bytes = t.size(1) * t.element_size();
  const int64_t load = (bytes % 16 == 0 && bytes > 64) ? 16 : bytes % 8 ? 4 : 8;
  TORCH_CHECK(bytes > 0 && bytes % 4 == 0 && bytes / load <= 1024,
              "unsupported embedding width ",
              t.size(1));
  CheckAligned(t, name);
}

// Checks of id and offset values cost extra GPU work, so they are off unless
// CUEMBED_CHECK_INPUTS=1. Without them, bad ids or offsets read or write out of
// bounds. They do not sync: a failed check is a device-side assert, reported at
// a later CUDA call, after which the CUDA context is unusable.
bool CheckValues() {
  static const bool on = [] {
    const char* v = std::getenv("CUEMBED_CHECK_INPUTS");
    return v != nullptr && std::string(v) == "1";
  }();
  return on;
}

// One warp per bag: checks the bag's offsets and that its ids are below its
// table's rows (table b / batch with table_row_offsets, else rows); no id
// check if indices is null. Thread 0 also checks the ends of offsets and
// table_row_offsets. Sets *bad on failure. IdxT: int32_t or int64_t.
template <typename IdxT>
__global__ void CheckCsrKernel(const IdxT* indices,
                               const IdxT* offsets,
                               const int64_t nnz,
                               const int64_t num_bags,
                               const int64_t rows,
                               const int64_t* table_row_offsets,
                               const int64_t num_tables,
                               const int64_t batch,
                               int* bad) {
  const int64_t bag =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  const int64_t* tro = table_row_offsets;
  if (bag == 0 && lane == 0) {
    bool b = offsets[0] != 0 || offsets[num_bags] != nnz;
    if (tro != nullptr) {
      b = b || tro[0] != 0 || tro[num_tables] != rows;
      for (int64_t t = 0; t < num_tables; ++t) b = b || tro[t + 1] < tro[t];
    }
    if (b) *bad = 1;
  }
  if (bag >= num_bags) return;
  const int64_t start = offsets[bag];
  const int64_t end = offsets[bag + 1];
  if (start < 0 || start > end || end > nnz) {
    if (lane == 0) *bad = 1;
    return;
  }
  if (indices == nullptr) return;
  const int64_t limit =
      tro != nullptr ? tro[bag / batch + 1] - tro[bag / batch] : rows;
  for (int64_t i = start + lane; i < end; i += 32) {
    const int64_t id = indices[i];
    if (id < 0 || id >= limit) {
      *bad = 1;
      return;
    }
  }
}

// Sets *bad unless every a[i] is in [0, a_end) and b[i] in [0, b_end).
__global__ void CheckRangesKernel(const int64_t* a,
                                  const int64_t a_end,
                                  const int64_t* b,
                                  const int64_t b_end,
                                  const int64_t n,
                                  int* bad) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (a[i] < 0 || a[i] >= a_end || b[i] < 0 || b[i] >= b_end) {
      *bad = 1;
      return;
    }
  }
}

// Launches CheckCsrKernel; indices may be null (offsets only).
template <typename IdxT>
void LaunchCheckCsr(const IdxT* indices,
                    const int64_t nnz,
                    const torch::Tensor& offsets,
                    const int64_t rows,
                    const torch::Tensor& tro,
                    const char* msg) {
  const int64_t num_bags = offsets.numel() - 1;
  const int64_t num_tables = tro.defined() ? tro.numel() - 1 : 1;
  auto bad = torch::zeros({1}, offsets.options().dtype(torch::kInt));
  constexpr int kThreads = 256;
  const int64_t blocks =
      std::max<int64_t>(1, (num_bags * 32 + kThreads - 1) / kThreads);
  CheckCsrKernel<IdxT>
      <<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          indices,
          offsets.data_ptr<IdxT>(),
          nnz,
          num_bags,
          rows,
          tro.defined() ? tro.data_ptr<int64_t>() : nullptr,
          num_tables,
          num_bags / num_tables,
          bad.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  at::_assert_async(bad.eq(0), msg);
}

// Calls f(int32_t{}) or f(int64_t{}) for the indices' dtype; indices and
// offsets must both be int32 or both int64. int32 halves index traffic and the
// backward sort's bytes.
template <typename F>
void DispatchIndexType(const torch::Tensor& indices,
                       const torch::Tensor& offsets,
                       F&& f) {
  const auto t = indices.scalar_type();
  TORCH_CHECK(
      (t == torch::kInt || t == torch::kLong) && offsets.scalar_type() == t,
      "indices and offsets must both be int32 or both int64");
  if (t == torch::kInt) {
    f(int32_t{});
  } else {
    f(int64_t{});
  }
}

// Bad offsets or ids make the kernels read or write out of bounds.
// With table_row_offsets, bag b is in table b / batch and its ids are local.
// Call under a guard for the inputs' device.
void CheckCsr(const torch::Tensor& indices,
              const torch::Tensor& offsets,
              const int64_t rows,
              const torch::Tensor& table_row_offsets = {}) {
  TORCH_CHECK(indices.dim() == 1 && offsets.dim() == 1 && offsets.numel() >= 1,
              "indices and offsets must be 1-D");
  const auto& tro = table_row_offsets;
  TORCH_CHECK(!tro.defined() || tro.numel() >= 2,
              "table_row_offsets needs at least one table");
  if (!CheckValues()) return;
  DispatchIndexType(indices, offsets, [&](auto tag) {
    using IdxT = decltype(tag);
    LaunchCheckCsr(indices.data_ptr<IdxT>(),
                   indices.numel(),
                   offsets,
                   rows,
                   tro,
                   "offsets must start at 0, never decrease and end at nnz; "
                   "ids must be in range (table_row_offsets: start at 0, end "
                   "at rows)");
  });
}

// Output dtype: the params dtype (default) or fp32. Sums accumulate in fp32 and
// the kernel stores them in the output dtype, so fp32 output costs no extra
// pass.
at::ScalarType OutputType(const torch::Tensor& params,
                          std::optional<at::ScalarType> output_dtype) {
  const auto out = output_dtype.value_or(params.scalar_type());
  TORCH_CHECK(out == params.scalar_type() || out == torch::kFloat,
              "output_dtype must be the params dtype or float32");
  return out;
}

// T is float, __half or __nv_bfloat16; per-sample weights have the params
// dtype; OutT is T or float.
template <typename T, typename OutT, typename IndexType>
void Forward(const torch::Tensor& params,
             const torch::Tensor& indices,
             const torch::Tensor& offsets,
             const torch::Tensor& weights,
             const torch::Tensor& outputs) {
  cuembed::EmbeddingForward<T, OutT, IndexType, IndexType>(
      reinterpret_cast<const T*>(params.data_ptr()),
      params.size(1),
      indices.data_ptr<IndexType>(),
      offsets.data_ptr<IndexType>(),
      weights.defined() ? reinterpret_cast<const T*>(weights.data_ptr())
                        : nullptr,
      offsets.numel() - 1,
      /*num_hots=*/0,
      cuembed::CombineMode::kSum,
      reinterpret_cast<OutT*>(outputs.mutable_data_ptr()),
      at::cuda::getCurrentCUDAStream());
}

torch::Tensor EmbeddingForward(const torch::Tensor params,
                               const torch::Tensor indices,
                               const torch::Tensor offsets,
                               const torch::Tensor weights,
                               const std::string mode,
                               std::optional<at::ScalarType> output_dtype) {
  TORCH_CHECK(params.is_cuda());
  for (const auto& t : {indices, offsets, weights}) {
    TORCH_CHECK(!t.defined() || t.device() == params.device(),
                "inputs must be on params' device");
  }
  if (weights.defined()) {
    TORCH_CHECK(weights.scalar_type() == params.scalar_type() &&
                    weights.dim() == 1 && weights.numel() == indices.numel(),
                "weights must match params dtype and indices length");
  }
  TORCH_CHECK(mode == "sum");
  const c10::cuda::CUDAGuard device_guard(params.device());

  int embed_width = params.size(1);
  int batch_size = offsets.numel() - 1;
  const auto out_type = OutputType(params, output_dtype);
  const bool fp32_out = out_type == torch::kFloat;
  auto outputs =
      torch::empty({batch_size, embed_width}, params.options().dtype(out_type));

  auto params_c = params.contiguous();
  auto indices_c = indices.contiguous();
  auto offsets_c = offsets.contiguous();
  auto weights_c = weights.defined() ? weights.contiguous() : weights;
  CheckParams(params_c);
  CheckCsr(indices_c, offsets_c, params.size(0));
  DispatchIndexType(indices_c, offsets_c, [&](auto tag) {
    using I = decltype(tag);
    switch (params.scalar_type()) {
      case torch::kFloat:
        Forward<float, float, I>(
            params_c, indices_c, offsets_c, weights_c, outputs);
        break;
      case torch::kHalf:
        if (fp32_out)
          Forward<__half, float, I>(
              params_c, indices_c, offsets_c, weights_c, outputs);
        else
          Forward<__half, __half, I>(
              params_c, indices_c, offsets_c, weights_c, outputs);
        break;
      case torch::kBFloat16:
        if (fp32_out)
          Forward<__nv_bfloat16, float, I>(
              params_c, indices_c, offsets_c, weights_c, outputs);
        else
          Forward<__nv_bfloat16, __nv_bfloat16, I>(
              params_c, indices_c, offsets_c, weights_c, outputs);
        break;
      default:
        TORCH_CHECK(false, "params must be fp32, fp16 or bf16");
    }
  });
  return outputs;
}

// Several tables of one width, concatenated in params; table t starts at row
// table_row_offsets[t] (int64, num_tables + 1 entries). Bags are table-major
// (bag t * batch + s is sample s of table t) with table-local indices. Returns
// [batch, num_tables * D] in the output dtype (see OutputType): sample s, table
// t at columns t * D. Sum pooling, fp32 accumulate.
template <typename T, typename OutT, typename IdxT>
void ForwardMultiTable(const torch::Tensor& params,
                       const torch::Tensor& indices,
                       const torch::Tensor& offsets,
                       const torch::Tensor& table_row_offsets,
                       const torch::Tensor& outputs) {
  const int num_tables = table_row_offsets.numel() - 1;
  cuembed::EmbeddingForwardMultiTable<T, OutT, IdxT, IdxT>(
      reinterpret_cast<const T*>(params.data_ptr()),
      params.size(1),
      indices.data_ptr<IdxT>(),
      offsets.data_ptr<IdxT>(),
      /*weights=*/nullptr,
      (offsets.numel() - 1) / num_tables,
      num_tables,
      table_row_offsets.data_ptr<int64_t>(),
      /*num_hots=*/0,
      cuembed::CombineMode::kSum,
      reinterpret_cast<OutT*>(outputs.mutable_data_ptr()),
      at::cuda::getCurrentCUDAStream());
}

torch::Tensor EmbeddingForwardMultiTable(
    const torch::Tensor params,
    const torch::Tensor indices,
    const torch::Tensor offsets,
    const torch::Tensor table_row_offsets,
    std::optional<at::ScalarType> output_dtype) {
  TORCH_CHECK(params.is_cuda() && params.dim() == 2);
  for (const auto& t : {indices, offsets, table_row_offsets}) {
    TORCH_CHECK(t.device() == params.device(),
                "inputs must be on params' device");
  }
  TORCH_CHECK(table_row_offsets.scalar_type() == torch::kLong,
              "table_row_offsets must be int64");
  const int64_t num_tables = table_row_offsets.numel() - 1;
  TORCH_CHECK(num_tables >= 1, "need at least one table");
  TORCH_CHECK((offsets.numel() - 1) % num_tables == 0,
              "number of bags must be a multiple of the number of tables");
  const int64_t batch_size = (offsets.numel() - 1) / num_tables;
  const c10::cuda::CUDAGuard device_guard(params.device());
  const auto out_type = OutputType(params, output_dtype);
  const bool fp32_out = out_type == torch::kFloat;
  auto outputs = torch::empty({batch_size, num_tables * params.size(1)},
                              params.options().dtype(out_type));
  auto params_c = params.contiguous();
  auto indices_c = indices.contiguous();
  auto offsets_c = offsets.contiguous();
  auto tro_c = table_row_offsets.contiguous();
  CheckParams(params_c);
  CheckCsr(indices_c, offsets_c, params.size(0), tro_c);
  DispatchIndexType(indices_c, offsets_c, [&](auto tag) {
    using I = decltype(tag);
    switch (params.scalar_type()) {
      case torch::kFloat:
        ForwardMultiTable<float, float, I>(
            params_c, indices_c, offsets_c, tro_c, outputs);
        break;
      case torch::kHalf:
        if (fp32_out)
          ForwardMultiTable<__half, float, I>(
              params_c, indices_c, offsets_c, tro_c, outputs);
        else
          ForwardMultiTable<__half, __half, I>(
              params_c, indices_c, offsets_c, tro_c, outputs);
        break;
      case torch::kBFloat16:
        if (fp32_out)
          ForwardMultiTable<__nv_bfloat16, float, I>(
              params_c, indices_c, offsets_c, tro_c, outputs);
        else
          ForwardMultiTable<__nv_bfloat16, __nv_bfloat16, I>(
              params_c, indices_c, offsets_c, tro_c, outputs);
        break;
      default:
        TORCH_CHECK(false, "params must be fp32, fp16 or bf16");
    }
  });
  return outputs;
}

// offsets: all batch + 1 CSR offsets.
torch::Tensor ExtractRowIdsFromCsr(const torch::Tensor offsets,
                                   const int64_t nnz) {
  TORCH_CHECK(offsets.is_cuda() && offsets.dim() == 1 && offsets.numel() >= 1);
  TORCH_CHECK(offsets.scalar_type() == torch::ScalarType::Long);
  const c10::cuda::CUDAGuard device_guard(offsets.device());
  using IndexType = int64_t;

  int batch_size = offsets.size(0) - 1;
  auto row_ids = torch::empty(nnz, offsets.options());
  auto offsets_c = offsets.contiguous();
  if (CheckValues()) {
    LaunchCheckCsr<int64_t>(
        nullptr,
        nnz,
        offsets_c,
        0,
        {},
        "offsets must start at 0, never decrease and end at nnz");
  }
  cuembed::ExtractRowIdsFromCSR(offsets_c.data_ptr<IndexType>(),
                                batch_size,
                                row_ids.mutable_data_ptr<IndexType>(),
                                at::cuda::getCurrentCUDAStream());
  return row_ids;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> Transpose(
    const torch::Tensor rows,
    const torch::Tensor cols,
    const torch::Tensor weights) {
  TORCH_CHECK(rows.is_cuda());
  TORCH_CHECK(cols.is_cuda());
  TORCH_CHECK(rows.scalar_type() == torch::ScalarType::Long);
  TORCH_CHECK(cols.scalar_type() == torch::ScalarType::Long);
  TORCH_CHECK(rows.dim() == 1 && cols.sizes() == rows.sizes(),
              "rows and cols must be 1-D of one length");
  for (const auto& t : {cols, weights}) {
    TORCH_CHECK(!t.defined() || t.device() == rows.device(),
                "inputs must be on rows' device");
  }
  if (weights.defined()) {
    TORCH_CHECK(weights.scalar_type() == torch::ScalarType::Float &&
                weights.sizes() == rows.sizes());
  }
  const c10::cuda::CUDAGuard device_guard(rows.device());

  int nnz = rows.size(0);
  using IndexType = int64_t;
  auto rows_c = rows.contiguous();
  auto cols_c = cols.contiguous();
  auto weights_c = weights.defined() ? weights.contiguous() : weights;
  auto transpose_rows = torch::empty(nnz, rows.options());
  auto transpose_cols = torch::empty(nnz, cols.options());

  // TODO(niskos): Propely return a None tensor if there are no weights
  auto transpose_weights_size = weights.defined() ? nnz : 0;
  auto transpose_weights = torch::empty(
      transpose_weights_size, at::device(rows.device()).dtype(at::kFloat));

  size_t lwork = 0;
  cuembed::Transpose<IndexType, float>(
      rows_c.data_ptr<IndexType>(),
      cols_c.data_ptr<IndexType>(),
      weights_c.defined() ? weights_c.data_ptr<float>() : nullptr,
      nnz,
      transpose_rows.mutable_data_ptr<IndexType>(),
      transpose_cols.mutable_data_ptr<IndexType>(),
      transpose_weights.mutable_data_ptr<float>(),
      /*work=*/nullptr,
      &lwork,
      at::cuda::getCurrentCUDAStream());
  auto work = torch::empty(lwork, at::device(rows.device()).dtype(at::kByte));
  cuembed::Transpose<IndexType, float>(
      rows_c.data_ptr<IndexType>(),
      cols_c.data_ptr<IndexType>(),
      weights_c.defined() ? weights_c.data_ptr<float>() : nullptr,
      nnz,
      transpose_rows.mutable_data_ptr<IndexType>(),
      transpose_cols.mutable_data_ptr<IndexType>(),
      transpose_weights.mutable_data_ptr<float>(),
      reinterpret_cast<char*>(work.mutable_data_ptr<uint8_t>()),
      &lwork,
      at::cuda::getCurrentCUDAStream());
  return {transpose_rows, transpose_cols, transpose_weights};
}

torch::Tensor EmbeddingBackward(const torch::Tensor y_grad,
                                const int64_t num_categories,
                                const torch::Tensor transpose_indices,
                                const torch::Tensor transpose_sample_ids,
                                const torch::Tensor transpose_weights) {
  TORCH_CHECK(transpose_indices.is_cuda());
  TORCH_CHECK(transpose_sample_ids.is_cuda());
  TORCH_CHECK(y_grad.is_cuda());

  TORCH_CHECK(transpose_indices.scalar_type() == torch::ScalarType::Long);
  TORCH_CHECK(transpose_sample_ids.scalar_type() == torch::ScalarType::Long);
  TORCH_CHECK(y_grad.scalar_type() == torch::ScalarType::Float);
  TORCH_CHECK(y_grad.dim() == 2 && transpose_indices.dim() == 1 &&
                  transpose_sample_ids.sizes() == transpose_indices.sizes() &&
                  (!transpose_weights.defined() ||
                   transpose_weights.sizes() == transpose_indices.sizes()),
              "y_grad must be 2-D; ids, sample ids and weights one length");
  for (const auto& t :
       {transpose_indices, transpose_sample_ids, transpose_weights}) {
    TORCH_CHECK(!t.defined() || t.device() == y_grad.device(),
                "inputs must be on y_grad's device");
  }
  const c10::cuda::CUDAGuard device_guard(y_grad.device());
  using IndexType = int64_t;

  // Allocate grad_embedding
  int embed_width = y_grad.size(1);
  int nnz = transpose_indices.size(0);
  auto grad_embedding =
      torch::zeros(num_categories * embed_width, y_grad.options());

  auto y_grad_c = y_grad.contiguous();
  CheckParams(y_grad_c, "y_grad");
  auto transpose_indices_c = transpose_indices.contiguous();
  auto transpose_sample_ids_c = transpose_sample_ids.contiguous();
  auto transpose_weights_c = transpose_weights.defined()
                                 ? transpose_weights.contiguous()
                                 : transpose_weights;
  if (CheckValues() && nnz > 0) {
    auto bad = torch::zeros({1}, y_grad.options().dtype(torch::kInt));
    constexpr int kThreads = 256;
    const int64_t blocks =
        std::min<int64_t>((static_cast<int64_t>(nnz) + kThreads - 1) / kThreads,
                          int64_t{1} << 16);
    CheckRangesKernel<<<blocks,
                        kThreads,
                        0,
                        at::cuda::getCurrentCUDAStream()>>>(
        transpose_indices_c.data_ptr<IndexType>(),
        num_categories,
        transpose_sample_ids_c.data_ptr<IndexType>(),
        y_grad.size(0),
        nnz,
        bad.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    at::_assert_async(bad.eq(0), "ids or sample ids out of range");
  }

  // Call backward
  cuembed::EmbeddingBackward<float, IndexType>(
      y_grad_c.data_ptr<float>(),
      embed_width,
      num_categories,
      nnz,
      transpose_indices_c.data_ptr<IndexType>(),
      transpose_sample_ids_c.data_ptr<IndexType>(),
      /*transpose_remapped_indices=*/nullptr,
      transpose_weights_c.defined() ? transpose_weights_c.data_ptr<float>()
                                    : nullptr,
      /*skip_grad_init=*/true,
      grad_embedding.mutable_data_ptr<float>(),
      /*inverse_mapping=*/nullptr,
      at::cuda::getCurrentCUDAStream());

  return grad_embedding.reshape({num_categories, embed_width});
}

// Fused embedding backward + optimizer step for a sum-pooled, unweighted
// EmbeddingBag (CSR offsets, include_last_offset=True). Updates weight (fp16 or
// bf16) and the optimizer states (fp32 or bf16) in place; no dense grad.
//   optimizer "sgd":         w -= lr * g                          (no states)
//   optimizer "sparse_adam": torch.optim.SparseAdam math, 2 states (m, v);
//                            row 0 is padding and is never updated.
//   optimizer "adam":        Apex/FBGEMM Adam (eps inside sqrt), 2 states.
// border is an fp32 scratch of >= nnz * D elements that must be all zero; the
// kernels leave it zero. step is the 1-based Adam step (bias correction).
// GradT: weight dtype; GradOutputT: grad dtype (GradT or float); IndexT:
// int32_t or int64_t.
template <typename GradT,
          typename StateT,
          typename GradOutputT,
          typename IndexT>
void FusedStep(const torch::Tensor& weight,
               const std::vector<torch::Tensor>& states,
               const torch::Tensor& grad,
               const torch::Tensor& t_rows,
               const torch::Tensor& t_cols,
               const torch::Tensor& remapped,
               const torch::Tensor& border,
               const std::string& optimizer,
               double lr,
               double beta1,
               double beta2,
               double eps,
               int64_t step) {
  const int nnz = t_rows.numel();
  const int embed_width = weight.size(1);
  auto w = reinterpret_cast<GradT*>(weight.data_ptr());
  auto g = reinterpret_cast<const GradOutputT*>(grad.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto run =
      [&](auto policy, auto math, auto padding, auto states_p, auto hyper) {
        cuembed::EmbeddingBackwardFusedOptimizer<decltype(policy),
                                                 decltype(math),
                                                 decltype(padding),
                                                 GradT,
                                                 StateT,
                                                 IndexT,
                                                 GradOutputT>(
            w,
            states_p,
            g,
            t_rows.data_ptr<IndexT>(),
            t_cols.data_ptr<IndexT>(),
            remapped.data_ptr<IndexT>(),
            border.data_ptr<float>(),
            nnz,
            embed_width,
            hyper,
            stream);
      };
  if (optimizer == "sgd") {
    TORCH_CHECK(states.empty(), "sgd takes no states");
    run(cuembed::SgdPolicy{},
        cuembed::FastMath{},
        cuembed::ApplyRow0{},
        cuembed::StatePtrs<StateT, cuembed::SgdPolicy::kStateCount>{},
        cuembed::SgdPolicy::make_hyper(lr));
    return;
  }
  TORCH_CHECK(states.size() == 2, optimizer, " takes 2 states (m, v)");
  cuembed::StatePtrs<StateT, cuembed::AdamPolicy::kStateCount> sp;
  for (int k = 0; k < 2; ++k) {
    sp.p[k] = reinterpret_cast<StateT*>(states[k].data_ptr());
  }
  float bc1 = 0.f, bc2 = 0.f;
  cuembed::AdamBiasCorrection(step, beta1, beta2, &bc1, &bc2);
  const auto hyper =
      cuembed::AdamPolicy::make_hyper(lr, beta1, beta2, eps, bc1, bc2);
  if (optimizer == "sparse_adam") {
    run(cuembed::AdamPolicy{},
        cuembed::StrictMath{},
        cuembed::SkipRow0{},
        sp,
        hyper);
  } else if (optimizer == "adam") {
    run(cuembed::AdamPolicy{},
        cuembed::FastMath{},
        cuembed::ApplyRow0{},
        sp,
        hyper);
  } else {
    TORCH_CHECK(false, "unknown optimizer ", optimizer);
  }
}

void FusedBackwardOptimizer(
    torch::Tensor weight,
    std::vector<torch::Tensor> states,
    const torch::Tensor grad,
    const torch::Tensor indices,
    const torch::Tensor offsets,
    torch::Tensor border,
    const std::string optimizer,
    double lr,
    double beta1,
    double beta2,
    double eps,
    int64_t step,
    const std::optional<torch::Tensor> table_row_offsets) {
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.dim() == 2);
  const auto device = weight.device();
  for (const auto& t : {grad, indices, offsets, border}) {
    TORCH_CHECK(t.device() == device, "inputs must be on weight's device");
  }
  const bool multi_table = table_row_offsets.has_value();
  if (multi_table) {
    TORCH_CHECK(table_row_offsets->device() == device &&
                    table_row_offsets->scalar_type() == torch::kLong &&
                    table_row_offsets->numel() >= 2,
                "table_row_offsets must be int64 with num_tables + 1 entries "
                "on weight's device");
  }
  TORCH_CHECK(grad.scalar_type() == weight.scalar_type() ||
                  grad.scalar_type() == torch::kFloat,
              "grad must be float32 or match weight dtype");
  const bool fp32_grad = grad.scalar_type() == torch::kFloat;
  TORCH_CHECK(border.scalar_type() == torch::kFloat && border.is_contiguous());
  const int64_t nnz = indices.numel();
  const int64_t batch_size = offsets.numel() - 1;
  const int64_t embed_width = weight.size(1);
  TORCH_CHECK(
      embed_width % 8 == 0 && embed_width >= 8 && embed_width <= 2048,
      "fused optimizer needs embedding_dim a multiple of 8 in [8, 2048]");
  // Multi-table: offsets has num_tables * batch bags (table-major) and grad is
  // [batch, num_tables * D]; single table: grad is [bags, D].
  const int64_t num_tables =
      multi_table ? table_row_offsets->numel() - 1 : int64_t{1};
  TORCH_CHECK(batch_size % num_tables == 0,
              "number of bags must be a multiple of the number of tables");
  TORCH_CHECK(grad.dim() == 2 && grad.size(0) == batch_size / num_tables &&
                  grad.size(1) == num_tables * embed_width,
              "grad shape does not match the bags");
  TORCH_CHECK(border.numel() >= nnz * embed_width, "border too small");
  TORCH_CHECK(nnz <= std::numeric_limits<int>::max());
  for (const auto& s : states) {
    TORCH_CHECK(s.device() == device && s.is_contiguous() &&
                s.sizes() == weight.sizes() &&
                s.scalar_type() == states[0].scalar_type());
  }
  if (nnz == 0) return;
  // int32 ids: sort keys are rows of the whole weight, so they must fit too.
  TORCH_CHECK(indices.scalar_type() != torch::kInt ||
                  weight.size(0) <= std::numeric_limits<int32_t>::max(),
              "int32 indices need weight rows to fit in int32");
  DispatchIndexType(indices, offsets, [&](auto tag) {
    using IndexT = decltype(tag);
    const c10::cuda::CUDAGuard device_guard(device);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto grad_c = grad.contiguous();
    auto indices_c = indices.contiguous();
    auto offsets_c = offsets.contiguous();
    auto opts = indices.options();
    CheckAligned(weight, "weight");
    CheckAligned(grad_c, "grad");
    for (const auto& s : states) CheckAligned(s, "state");
    CheckCsr(indices_c,
             offsets_c,
             weight.size(0),
             multi_table ? table_row_offsets->contiguous() : torch::Tensor());

    // grad row and weight row of each lookup, then sort lookups by weight row.
    // Single table: the grad row is the bag id and the weight row the index.
    auto grad_rows = torch::empty(nnz, opts);
    auto weight_rows = multi_table ? torch::empty(nnz, opts) : indices_c;
    if (multi_table) {
      TORCH_CHECK(batch_size / num_tables <= std::numeric_limits<int>::max());
      cuembed::ExtractMultiTableRowIds<IndexT, IndexT, IndexT>(
          indices_c.data_ptr<IndexT>(),
          offsets_c.data_ptr<IndexT>(),
          static_cast<int>(batch_size / num_tables),
          static_cast<int>(num_tables),
          table_row_offsets->contiguous().data_ptr<int64_t>(),
          weight_rows.mutable_data_ptr<IndexT>(),
          grad_rows.mutable_data_ptr<IndexT>(),
          stream);
    } else {
      cuembed::ExtractRowIdsFromCSR(offsets_c.data_ptr<IndexT>(),
                                    batch_size,
                                    grad_rows.mutable_data_ptr<IndexT>(),
                                    stream);
    }
    auto t_rows = torch::empty(nnz, opts);
    auto t_cols = torch::empty(nnz, opts);
    auto remapped = torch::empty(nnz, opts);
    int end_bit = 1;
    while (end_bit < 63 && (int64_t{1} << end_bit) < weight.size(0)) ++end_bit;
    size_t lsort = 0, lscan = 0;
    cuembed::TransposeUnweighted<IndexT>(/*rows=*/nullptr,
                                         /*cols=*/nullptr,
                                         nnz,
                                         /*transpose_rows=*/nullptr,
                                         /*transpose_cols=*/nullptr,
                                         /*work=*/nullptr,
                                         &lsort,
                                         stream,
                                         end_bit);
    cuembed::ComputeCompressedGradIndices<IndexT>(
        /*indices=*/nullptr,
        nnz,
        /*remapped_indices=*/nullptr,
        /*work=*/nullptr,
        &lscan,
        stream);
    auto work = torch::empty(std::max(lsort, lscan),
                             indices.options().dtype(torch::kByte));
    auto work_p = reinterpret_cast<char*>(work.mutable_data_ptr<uint8_t>());
    cuembed::TransposeUnweighted<IndexT>(grad_rows.data_ptr<IndexT>(),
                                         weight_rows.data_ptr<IndexT>(),
                                         nnz,
                                         t_rows.mutable_data_ptr<IndexT>(),
                                         t_cols.mutable_data_ptr<IndexT>(),
                                         work_p,
                                         &lsort,
                                         stream,
                                         end_bit);
    cuembed::ComputeCompressedGradIndices<IndexT>(
        t_rows.data_ptr<IndexT>(),
        nnz,
        remapped.mutable_data_ptr<IndexT>(),
        work_p,
        &lscan,
        stream);

    const bool bf16_state =
        !states.empty() && states[0].scalar_type() == torch::kBFloat16;
    TORCH_CHECK(states.empty() || bf16_state ||
                states[0].scalar_type() == torch::kFloat);
#define CUEMBED_FUSED_STEP_G(G, S, OG)   \
  FusedStep<G, S, OG, IndexT>(weight,    \
                              states,    \
                              grad_c,    \
                              t_rows,    \
                              t_cols,    \
                              remapped,  \
                              border,    \
                              optimizer, \
                              lr,        \
                              beta1,     \
                              beta2,     \
                              eps,       \
                              step)
#define CUEMBED_FUSED_STEP(G, S)         \
  do {                                   \
    if (fp32_grad)                       \
      CUEMBED_FUSED_STEP_G(G, S, float); \
    else                                 \
      CUEMBED_FUSED_STEP_G(G, S, G);     \
  } while (0)
    if (weight.scalar_type() == torch::kHalf) {
      if (bf16_state)
        CUEMBED_FUSED_STEP(__half, __nv_bfloat16);
      else
        CUEMBED_FUSED_STEP(__half, float);
    } else if (weight.scalar_type() == torch::kBFloat16) {
      if (bf16_state)
        CUEMBED_FUSED_STEP(__nv_bfloat16, __nv_bfloat16);
      else
        CUEMBED_FUSED_STEP(__nv_bfloat16, float);
    } else {
      TORCH_CHECK(false, "weight must be fp16 or bf16");
    }
#undef CUEMBED_FUSED_STEP
#undef CUEMBED_FUSED_STEP_G
  });
}

}  // namespace cuembed_torch

TORCH_LIBRARY(cuembed_pyt, m) {
  m.def(
      "cuembed_extract_row_ids_from_csr(Tensor offsets, int nnz)"
      " ->Tensor");
  m.def(
      "cuembed_transpose(Tensor rows, Tensor cols, Tensor weights) ->"
      " (Tensor, Tensor, Tensor)");
  m.def(
      "cuembed_embedding_forward(Tensor params, Tensor indices,"
      " Tensor offsets, Tensor weights, str mode,"
      " ScalarType? output_dtype=None) -> Tensor");
  m.def(
      "cuembed_embedding_backward(Tensor y_grad, int num_categories,"
      " Tensor transpose_indices, Tensor transpose_sample_ids, Tensor "
      "transpose_weights) -> Tensor");
  m.def(
      "cuembed_fused_backward_optimizer(Tensor(a!) weight, Tensor(b!)[] "
      "states, Tensor grad, Tensor indices, Tensor offsets, Tensor(c!) border,"
      " str optimizer, float lr, float beta1, float beta2, float eps, int step,"
      " Tensor? table_row_offsets=None) -> ()");
  m.def(
      "cuembed_embedding_forward_multi_table(Tensor params, Tensor indices,"
      " Tensor offsets, Tensor table_row_offsets,"
      " ScalarType? output_dtype=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(cuembed_pyt, CUDA, m) {
  m.impl("cuembed_extract_row_ids_from_csr",
         &cuembed_torch::ExtractRowIdsFromCsr);
  m.impl("cuembed_transpose", &cuembed_torch::Transpose);
  m.impl("cuembed_embedding_forward", &cuembed_torch::EmbeddingForward);
  m.impl("cuembed_embedding_backward", &cuembed_torch::EmbeddingBackward);
  m.impl("cuembed_fused_backward_optimizer",
         &cuembed_torch::FusedBackwardOptimizer);
  m.impl("cuembed_embedding_forward_multi_table",
         &cuembed_torch::EmbeddingForwardMultiTable);
}
