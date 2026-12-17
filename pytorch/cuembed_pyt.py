"""PyTorch integration for cuEmbed: embedding-bag ops and FusedEmbeddingBag.

Loads libcuembed_pyt.so from $CUEMBED_PYT_LIB, else from build/pytorch/ in the
repo (cmake -B build -DBUILD_PYTORCH=ON). Put this directory on PYTHONPATH.
"""
import os

import torch

_LIB = os.environ.get("CUEMBED_PYT_LIB") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "build", "pytorch",
    "libcuembed_pyt.so")
torch.ops.load_library(_LIB)

cuembed_extract_row_ids_from_csr = (
    torch.ops.cuembed_pyt.cuembed_extract_row_ids_from_csr
)
cuembed_transpose = torch.ops.cuembed_pyt.cuembed_transpose
cuembed_embedding_forward = torch.ops.cuembed_pyt.cuembed_embedding_forward
cuembed_embedding_backward = torch.ops.cuembed_pyt.cuembed_embedding_backward
cuembed_fused_backward_optimizer = (
    torch.ops.cuembed_pyt.cuembed_fused_backward_optimizer
)
cuembed_embedding_forward_multi_table = (
    torch.ops.cuembed_pyt.cuembed_embedding_forward_multi_table
)

def cuembed_forward(params, idx, offsets, weights, output_dtype=None):
  return cuembed_embedding_forward(params, idx, offsets, weights, mode="sum",
                                   output_dtype=output_dtype)

def cuembed_backward(ctx, out_grad):
  idx = ctx.saved_tensors[0]
  offsets = ctx.saved_tensors[1]
  weights = ctx.saved_tensors[2]
  num_categories = ctx.num_categories
  nnz = idx.size(0)
  # The unfused backward ops take int64 only.
  idx, offsets = idx.long(), offsets.long()

  # Assuming equivalent of nn.EmbeddingBag's `include_last_offset=True`
  sample_ids = cuembed_extract_row_ids_from_csr(offsets, nnz)
  transpose_indices, transpose_sample_ids, transpose_weights = \
    cuembed_transpose(sample_ids, idx, weights)

  # This means weights = None during forward
  if(transpose_weights.numel() == 0):
      transpose_weights = None

  grad_embedding = cuembed_embedding_backward(
      out_grad, num_categories, transpose_indices, transpose_sample_ids, transpose_weights)

  # no grad for indices, offsets, or weights
  return grad_embedding, None, None, None

class _CuEmbEmbedding(torch.autograd.Function):
  @staticmethod
  def forward(ctx, params, idx, offsets, weights=None):
    ctx.save_for_backward(idx, offsets, weights)
    ctx.num_categories = params.size(0)
    return cuembed_forward(params, idx, offsets, weights)

  @staticmethod
  def backward(ctx, out_grad):
    return cuembed_backward(ctx, out_grad)

def embedding_bag(params, idx, offsets, weights=None):
  """F.embedding_bag(params, idx, offsets, mode="sum", include_last_offset=True,
  per_sample_weights=weights) on cuEmbed's kernels."""
  if not torch.is_grad_enabled():
    return cuembed_forward(params, idx, offsets, weights)
  if weights is not None and weights.requires_grad:
    raise ValueError("no gradient for per-sample weights")
  if not params.requires_grad:
    return cuembed_forward(params, idx, offsets, weights)
  # The unfused backward is fp32 only; train fp16/bf16 with FusedEmbeddingBag.
  if params.dtype != torch.float32:
    raise ValueError("autograd path needs fp32 params")
  return _CuEmbEmbedding.apply(params, idx, offsets, weights)

cuemb_embedding = embedding_bag  # old name

class _FusedEmbeddingBagFn(torch.autograd.Function):
  # anchor: an empty tensor that requires grad, so autograd calls backward.
  @staticmethod
  def forward(ctx, anchor, module, idx, offsets):
    ctx.module = module
    ctx.save_for_backward(idx, offsets)
    return module.lookup(idx, offsets)

  @staticmethod
  def backward(ctx, out_grad):
    idx, offsets = ctx.saved_tensors
    ctx.module.apply_grad(out_grad, idx, offsets)
    return None, None, None, None

class FusedEmbeddingBag(torch.nn.Module):
  """Sum-pooled EmbeddingBag (include_last_offset=True) trained by cuEmbed's
  fused backward + optimizer: backward updates weight and optimizer state in
  place; no .grad is made, so keep it out of dense optimizers.

  optimizer: "sgd", "sparse_adam" (torch.optim.SparseAdam math; row 0 is
  padding and never updated) or "adam" (eps inside sqrt). weight is fp16 or
  bf16; Adam states (buffers exp_avg, exp_avg_sq) are fp32 or bf16, so do not
  call .half() on the module. embedding_dim must be a multiple of 8 in
  [8, 2048]. weight starts N(0, 1), as in nn.EmbeddingBag. Forward returns
  output_dtype: float32 (default, as in FBGEMM TBE) or the weight dtype; sums
  accumulate in fp32 and the kernel writes output_dtype directly. Backward
  takes the output grad in either dtype. state_dict() holds weight, the Adam states and the step count, so
  training resumes exactly. CUDA only.
  """

  def __init__(self, num_embeddings, embedding_dim, optimizer="sparse_adam",
               lr=1e-3, betas=(0.9, 0.999), eps=1e-8, dtype=torch.float16,
               state_dtype=torch.float32, device="cuda",
               output_dtype=torch.float32):
    super().__init__()
    if torch.device(device).type != "cuda":
      raise ValueError("cuEmbed ops are CUDA-only")
    if embedding_dim % 8 or not 8 <= embedding_dim <= 2048:
      raise ValueError("embedding_dim must be a multiple of 8 in [8, 2048]")
    if output_dtype not in (torch.float32, dtype):
      raise ValueError("output_dtype must be float32 or the weight dtype")
    self.output_dtype = output_dtype
    self.optimizer, self.lr, self.betas, self.eps = optimizer, lr, betas, eps
    shape = (num_embeddings, embedding_dim)
    self.register_buffer("weight", torch.empty(shape, dtype=dtype, device=device))
    self.state_names = [] if optimizer == "sgd" else ["exp_avg", "exp_avg_sq"]
    for name in self.state_names:
      self.register_buffer(
          name, torch.zeros(shape, dtype=state_dtype, device=device))
    # Set by FusedEmbeddingBagCollection; None means a single table.
    self.register_buffer("table_row_offsets", None, persistent=False)
    self.border = None  # all-zero kernel scratch, (re)made on weight's device
    self.anchor = torch.empty(0, requires_grad=True)  # device-free
    self.reset_parameters()

  @torch.no_grad()
  def reset_parameters(self):
    torch.nn.init.normal_(self.weight)
    for state in self.states:
      state.zero_()
    self.step = 0

  @property
  def states(self):
    return [getattr(self, name) for name in self.state_names]

  def get_extra_state(self):
    return {"step": self.step}

  def set_extra_state(self, state):
    self.step = state["step"]

  def lookup(self, idx, offsets):
    if self.table_row_offsets is None:
      return cuembed_forward(self.weight, idx, offsets, None,
                             self.output_dtype)
    return cuembed_embedding_forward_multi_table(
        self.weight, idx, offsets, self.table_row_offsets,
        output_dtype=self.output_dtype)

  def forward(self, idx, offsets):
    if not torch.is_grad_enabled():
      return self.lookup(idx, offsets)
    return _FusedEmbeddingBagFn.apply(self.anchor, self, idx, offsets)

  @torch.no_grad()
  def apply_grad(self, out_grad, idx, offsets):
    need = idx.numel() * self.weight.size(1)
    b = self.border
    if b is None or b.numel() < need or b.device != self.weight.device:
      self.border = torch.zeros(need, device=self.weight.device)
    if out_grad.dtype not in (torch.float32, self.weight.dtype):
      out_grad = out_grad.float()  # the op reads fp32 or weight-dtype grads
    cuembed_fused_backward_optimizer(
        self.weight, self.states, out_grad, idx, offsets,
        self.border, self.optimizer, self.lr, self.betas[0], self.betas[1],
        self.eps, self.step + 1, self.table_row_offsets)
    self.step += 1  # only once the op accepted the call


class FusedEmbeddingBagCollection(FusedEmbeddingBag):
  """Several tables of one width trained like FusedEmbeddingBag, with one
  forward and one backward launch for all of them. The tables are stored as one
  weight: table t starts at row table_row_offsets[t]. Bags are table-major (bag
  t * batch + s is sample s of table t) with table-local ids; forward returns
  [batch, tables * embedding_dim], table t at columns t * embedding_dim.
  "sparse_adam" skips only row 0 of table 0.
  """

  def __init__(self, table_rows, embedding_dim, *args, **kwargs):
    super().__init__(sum(table_rows), embedding_dim, *args, **kwargs)
    starts = [0]
    for rows in table_rows:
      starts.append(starts[-1] + rows)
    self.table_row_offsets = torch.tensor(starts, device=self.weight.device)

# Fake registrations let torch.compile run shape propagation for the custom
# torch.ops calls without executing the CUDA kernels.
@torch.library.register_fake("cuembed_pyt::cuembed_extract_row_ids_from_csr")
def _(offsets, nnz):
  return torch.empty((nnz,), device=offsets.device, dtype=offsets.dtype)

@torch.library.register_fake("cuembed_pyt::cuembed_transpose")
def _(rows, cols, weights=None):
  transpose_rows = torch.empty_like(rows)
  transpose_cols = torch.empty_like(cols)
  transpose_weights_size = 0 if weights is None else cols.shape[0]
  transpose_weights = torch.empty(
      (transpose_weights_size,), device=rows.device, dtype=torch.float32)
  return transpose_rows, transpose_cols, transpose_weights

@torch.library.register_fake("cuembed_pyt::cuembed_embedding_forward")
def _(params, idx, offsets, weights=None, mode="sum", output_dtype=None):
  batch_size = offsets.shape[0] - 1
  embedding_dim = params.shape[1]
  return torch.empty((batch_size, embedding_dim), device=params.device,
                     dtype=output_dtype or params.dtype)

@torch.library.register_fake("cuembed_pyt::cuembed_embedding_backward")
def _(y_grad, num_categories, transpose_indices, transpose_sample_ids, transpose_weights=None):
  embed_width = y_grad.shape[1]
  return torch.empty((num_categories, embed_width), device=y_grad.device, dtype=y_grad.dtype)

@torch.library.register_fake("cuembed_pyt::cuembed_fused_backward_optimizer")
def _(weight, states, grad, indices, offsets, border, optimizer, lr, beta1,
      beta2, eps, step, table_row_offsets=None):
  return None

@torch.library.register_fake("cuembed_pyt::cuembed_embedding_forward_multi_table")
def _(params, indices, offsets, table_row_offsets, output_dtype=None):
  num_tables = table_row_offsets.shape[0] - 1
  batch_size = (offsets.shape[0] - 1) // num_tables
  return params.new_empty((batch_size, num_tables * params.shape[1]),
                          dtype=output_dtype or params.dtype)
