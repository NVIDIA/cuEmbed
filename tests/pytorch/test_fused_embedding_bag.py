# Fused backward + optimizer vs nn.EmbeddingBag + torch.optim (or, for "adam",
# a lazy Adam reference with eps inside the sqrt), step by step.
# Each step both sides start from the same weights; the fused result must be
# the fp32 reference rounded to the weight dtype, to within one ulp.
import os
import subprocess
import sys

import torch
import torch.nn.functional as F
os.environ["CUEMBED_CHECK_INPUTS"] = "1"  # test the id/offset checks
from cuembed_pyt import (FusedEmbeddingBag, FusedEmbeddingBagCollection,
                         cuembed_forward, embedding_bag)

torch.manual_seed(0)
ULP = {torch.float16: 2.0**-10, torch.bfloat16: 2.0**-7}


def random_batch(num_rows, batch, max_hot):
  lengths = torch.randint(0, max_hot + 1, (batch,), device="cuda")
  offsets = F.pad(lengths.cumsum(0), (1, 0))
  # Skewed ids: many duplicate rows, row 0 (padding) included.
  u = torch.rand(int(offsets[-1]), device="cuda")
  idx = (u.pow(3) * num_rows).long()
  return idx, offsets


class LazyAdam:
  """Reference for optimizer "adam": Adam on the rows in the sparse grad only,
  eps inside the sqrt, row 0 updated like any other row."""

  def __init__(self, w, lr, b1=0.9, b2=0.999, eps=1e-8):
    self.w, self.lr, self.b1, self.b2, self.eps = w, lr, b1, b2, eps
    self.m, self.v = torch.zeros_like(w), torch.zeros_like(w)
    self.t = 0

  @torch.no_grad()
  def step(self):
    self.t += 1
    g = self.w.grad.coalesce()
    rows, g = g.indices()[0], g.values()
    m = self.m[rows] = self.b1 * self.m[rows] + (1 - self.b1) * g
    v = self.v[rows] = self.b2 * self.v[rows] + (1 - self.b2) * g * g
    bc1, bc2 = 1 - self.b1**self.t, 1 - self.b2**self.t
    self.w[rows] -= self.lr * (m / bc1) * torch.rsqrt(v / bc2 + self.eps)

  def zero_grad(self):
    self.w.grad = None


def check(optimizer, dtype, out_dtype, num_rows=10000, dim=64, batch=2048,
          steps=3):
  lr = 0.05 if optimizer == "sgd" else 1e-2
  fused = FusedEmbeddingBag(num_rows, dim, optimizer, lr=lr, dtype=dtype,
                            output_dtype=out_dtype)
  fused.weight.copy_(torch.randn(num_rows, dim, device="cuda"))
  ref_w = fused.weight.float().requires_grad_()
  padding = 0 if optimizer == "sparse_adam" else None
  opt = {"sgd": lambda: torch.optim.SGD([ref_w], lr=lr),
         "sparse_adam": lambda: torch.optim.SparseAdam([ref_w], lr=lr),
         "adam": lambda: LazyAdam(ref_w, lr)}[optimizer]()
  ok = True
  for step in range(1, steps + 1):
    idx, offsets = random_batch(num_rows, batch, 20)
    before = fused.weight.clone()
    out = fused(idx, offsets)
    ref_out = F.embedding_bag(idx, ref_w, offsets, mode="sum",
                              include_last_offset=True, sparse=True,
                              padding_idx=padding)
    # fp32 accumulate; fp16/bf16 output is rounded once: allow one weight ulp.
    with torch.no_grad():
      fwd_ref = F.embedding_bag(idx, ref_w, offsets, mode="sum",
                                include_last_offset=True)
    fwd_ok = out.dtype == out_dtype and bool(
        ((out.float() - fwd_ref).abs() <= fwd_ref.abs() * ULP[dtype] + 1e-6).all())
    # In out_dtype, so both grad dtypes reach the op, but with values of the
    # weight dtype: their fp32 row sums then barely depend on summation order,
    # which the states tolerance below assumes.
    grad = torch.randn_like(out).to(dtype).to(out_dtype)
    out.backward(grad)
    ref_out.backward(grad.float())
    opt.step()
    opt.zero_grad()

    got, want = fused.weight.float(), ref_w.detach().to(dtype).float()
    diff = (got - want).abs()
    # One ulp of the result, or of the old weight: when w - lr * g nearly
    # cancels, fp32 summation order moves the small result by more than its
    # own ulp. A wrong update is off by about |lr * g|, far above this.
    tol = (want.abs() + before.float().abs()) * ULP[dtype] + 1e-7
    w_ok = bool((diff <= tol).all())
    if not w_ok:
      i = (diff - tol).argmax()
      print(f"  worst: before {before.flatten()[i].item():.6g} want "
            f"{want.flatten()[i].item():.6g} got {got.flatten()[i].item():.6g}")
    exact = (diff == 0).float().mean().item()
    touched = torch.zeros(num_rows, dtype=torch.bool, device="cuda")
    touched[idx] = True
    if padding is not None:
      touched[0] = False
    untouched_ok = torch.equal(fused.weight[~touched], before[~touched])
    states_ok = True
    if optimizer != "sgd":
      st = (opt.m, opt.v) if optimizer == "adam" else (
          opt.state[ref_w]["exp_avg"], opt.state[ref_w]["exp_avg_sq"])
      # atol: a row's grads summed in another fp32 order can leave a
      # near-zero moment off by ~1e-7 of the summed grads; bugs are far larger.
      for mine, theirs in zip(fused.states, st):
        close = torch.allclose(mine, theirs, rtol=1e-4, atol=1e-6)
        if not close:
          d = (mine - theirs).abs()
          i = d.argmax()
          print(f"  worst state: want {theirs.flatten()[i].item():.6g} got "
                f"{mine.flatten()[i].item():.6g}")
        states_ok &= close
    step_ok = fwd_ok and w_ok and untouched_ok and states_ok
    ok &= step_ok
    print(f"{optimizer:11s} {str(dtype):14s} out {str(out_dtype):14s} "
          f"step {step}: fwd {fwd_ok} "
          f"weights<=1ulp {w_ok} (exact {exact:.4f}, max diff "
          f"{diff.max().item():.2e}) untouched {untouched_ok} "
          f"states {states_ok}")
    with torch.no_grad():  # resync so rounding does not compound
      ref_w.copy_(fused.weight.float())
  return ok


def raises(exc, fn):
  try:
    fn()
  except exc:
    return True
  return False


def asserts(code):
  """True if code hits a device-side assert. Runs in a child process: the
  assert leaves the CUDA context unusable."""
  r = subprocess.run(
      [sys.executable, "-c",
       "import torch\nfrom cuembed_pyt import *\n" + code +
       "\ntorch.cuda.synchronize()"],
      env=dict(os.environ, CUEMBED_CHECK_INPUTS="1"),
      capture_output=True, text=True)
  return r.returncode != 0 and "device-side assert" in r.stderr


def check_errors():
  """Bad inputs must raise, not crash: inputs on another device than the
  weight, and widths the fused kernel does not support. Bad id/offset values
  must assert on the device. A new table must start initialized, not with
  torch.empty garbage."""
  table = FusedEmbeddingBag(100, 8, "sgd")
  w = table.weight.float()
  ok = bool(torch.isfinite(w).all()) and 0.5 < w.std().item() < 2
  idx, offsets = random_batch(100, 4, 3)
  grad = torch.ones(4, 8, dtype=table.weight.dtype, device="cuda")
  ok &= raises(RuntimeError, lambda: table.apply_grad(grad, idx.cpu(), offsets))
  ok &= raises(RuntimeError, lambda: table.apply_grad(grad, idx, offsets.cpu()))
  ok &= table.step == 0  # rejected calls must not advance the step
  # Bad id/offset values (CUEMBED_CHECK_INPUTS=1) assert on the device.
  step = ("t = FusedEmbeddingBag(100, 8, 'sgd')\n"
          "o = torch.tensor({1}, device='cuda')\n"
          "t.apply_grad(torch.ones(o.numel() - 1, 8, dtype=t.weight.dtype, "
          "device='cuda'), torch.tensor({0}, device='cuda'), o)")
  ok &= not asserts(step.format([5], [0, 1]))  # valid input passes
  for bad_idx, bad_off in (([5], [0, 2]), ([5, 6], [0, -1, 2]),
                           ([5, 6], [0, 2, 1, 2]), ([100], [0, 1]),
                           ([-1], [0, 1])):
    ok &= asserts(step.format(bad_idx, bad_off))
  ok &= raises(ValueError, lambda: FusedEmbeddingBag(100, 6))
  # Output is fp32 or the weight dtype.
  ok &= raises(ValueError, lambda: FusedEmbeddingBag(
      100, 8, output_dtype=torch.bfloat16))
  ok &= raises(RuntimeError, lambda: cuembed_forward(
      table.weight, idx, offsets, None, torch.bfloat16))
  ok &= cuembed_forward(table.weight, idx, offsets, None).dtype == torch.float16
  table.weight = torch.zeros(100, 6, dtype=table.weight.dtype, device="cuda")
  ok &= raises(RuntimeError, lambda: table.apply_grad(grad[:, :6], idx, offsets))
  # A table-local id past its table must not reach the next table's rows.
  ok &= asserts("FusedEmbeddingBagCollection([10, 20], 8)("
                "torch.tensor([15], device='cuda'), "
                "torch.tensor([0, 1, 1], device='cuda'))")
  return ok


def check_resume():
  """state_dict() resumes Adam exactly, and the module survives .cpu().cuda()."""
  a = FusedEmbeddingBag(1000, 16, "adam", lr=1e-2)
  a.weight.copy_(torch.randn(1000, 16, device="cuda"))
  batches = [random_batch(1000, 64, 8) for _ in range(3)]
  grads = [torch.randn(64, 16, device="cuda") for _ in range(3)]
  for (idx, offsets), g in zip(batches[:2], grads[:2]):
    a.apply_grad(g, idx, offsets)
  b = FusedEmbeddingBag(1000, 16, "adam", lr=1e-2)
  b.load_state_dict(a.state_dict())
  b = b.cpu().cuda()
  for t in (a, b):
    t.apply_grad(grads[2], *batches[2])
  # Within an ulp: rows split across slices may sum in a different order. A
  # lost moment or a restarted step changes the update by far more.
  close = lambda x, y: bool(((x.float() - y.float()).abs()
                             <= y.float().abs() * ULP[torch.float16] + 1e-7).all())
  return b.step == 3 and all(close(x, y) for x, y in zip(
      [a.weight] + a.states, [b.weight] + b.states))


def check_collection(optimizer, dtype, out_dtype, rows=(3000, 1, 5000, 2000),
                     dim=32, batch=512, steps=3):
  """FusedEmbeddingBagCollection (table-local ids, one launch for all tables)
  vs FusedEmbeddingBag on the same concatenated weight with global ids."""
  multi = FusedEmbeddingBagCollection(list(rows), dim, optimizer, lr=1e-2,
                                      dtype=dtype, output_dtype=out_dtype)
  single = FusedEmbeddingBag(sum(rows), dim, optimizer, lr=1e-2, dtype=dtype,
                             output_dtype=out_dtype)
  multi.weight.copy_(torch.randn(sum(rows), dim, device="cuda"))
  single.weight.copy_(multi.weight)
  num_tables, starts = len(rows), multi.table_row_offsets
  ok = True
  for _ in range(steps):
    parts = [random_batch(r, batch, 8) for r in rows]  # table-major bags
    idx = torch.cat([i for i, _ in parts])
    offsets = F.pad(torch.cat([o.diff() for _, o in parts]).cumsum(0), (1, 0))
    table = torch.repeat_interleave(
        torch.arange(num_tables, device="cuda"),
        torch.tensor([i.numel() for i, _ in parts], device="cuda"))
    # Resync so last step's rounding differences do not compound.
    for x, y in zip([single.weight] + single.states,
                    [multi.weight] + multi.states):
      x.copy_(y)
    before = [t.clone() for t in [single.weight] + single.states]
    out = multi(idx, offsets)  # [batch, tables * dim]
    ref = single(idx + starts[table], offsets)  # [tables * batch, dim]
    to_multi = lambda x: x.view(num_tables, batch, dim).transpose(0, 1).reshape(
        batch, num_tables * dim)
    ok &= torch.equal(out, to_multi(ref))
    grad = torch.randn(batch, num_tables * dim, device="cuda").to(out_dtype)
    out.backward(grad)
    ref.backward(grad.view(batch, num_tables, dim).transpose(0, 1).reshape(
        num_tables * batch, dim))
    # One ulp of the result or of the old value (see check()): the two calls
    # sum a row's grads in different orders.
    for x, y, b in zip([multi.weight] + multi.states,
                       [single.weight] + single.states, before):
      tol = (y.float().abs() + b.float().abs()) * ULP[dtype] + 1e-7
      ok &= bool(((x.float() - y.float()).abs() <= tol).all())
  print(f"collection {optimizer:11s} {str(dtype):14s} out {str(out_dtype):14s}:"
        f" {ok}")
  return ok


def check_fp32_grad_precision(optimizer, dtype, rows=300, dim=32):
  """fp32 output grads must reach the update unrounded. Two one-id bags per
  row get grads c + 2^-14 and -c (c in [0.5, 1)): their fp32 sum is 2^-14, but
  0 once rounded to fp16 / bf16. Weight and states must match the fp32
  reference, which a fused update on rounded grads would miss by far."""
  lr = 1.0 if optimizer == "sgd" else 1e-2
  ids = torch.arange(1, rows, device="cuda").repeat_interleave(2)
  offsets = torch.arange(ids.numel() + 1, device="cuda")
  c = (0.5 + 0.5 * torch.rand(rows - 1, dim, device="cuda")).to(dtype).float()
  grad = torch.stack([c + 2.0**-14, -c], 1).reshape(-1, dim)
  ok = torch.equal((c + 2.0**-14).to(dtype).float(), c)  # case is sensitive

  def reference(g):
    w = torch.zeros(rows, dim, device="cuda", requires_grad=True)
    opt = {"sgd": lambda: torch.optim.SGD([w], lr=lr),
           "sparse_adam": lambda: torch.optim.SparseAdam([w], lr=lr),
           "adam": lambda: LazyAdam(w, lr)}[optimizer]()
    F.embedding_bag(ids, w, offsets, mode="sum", include_last_offset=True,
                    sparse=True).backward(g)
    opt.step()
    st = [] if optimizer == "sgd" else (opt.m, opt.v) if optimizer == "adam" \
        else (opt.state[w]["exp_avg"], opt.state[w]["exp_avg_sq"])
    return w.detach().to(dtype).float(), list(st)

  fused = FusedEmbeddingBag(rows, dim, optimizer, lr=lr, dtype=dtype)
  fused.weight.zero_()
  fused(ids, offsets).backward(grad)
  want_w, want_st = reference(grad)
  rounded_w, _ = reference(grad.to(dtype).float())
  near = lambda a, b: bool(
      ((a - b).abs() <= b.abs() * ULP[dtype] + 1e-7).all())
  ok &= near(fused.weight.float(), want_w) and not near(rounded_w, want_w)
  for mine, theirs in zip(fused.states, want_st):
    ok &= torch.allclose(mine, theirs, rtol=1e-4, atol=0)
  print(f"fp32 grad precision {optimizer:11s} {str(dtype):14s}: {ok}")
  return ok


def check_index_dtype(rows=(3000, 1, 5000), dim=32, batch=512):
  """int32 ids and offsets (32-bit sort keys) give the int64 results: the
  forward exactly, the fused update within an ulp (atomic summation order).
  Mixed dtypes raise; the unfused autograd path takes int32 too."""
  num_tables = len(rows)
  a = FusedEmbeddingBagCollection(list(rows), dim, "adam", lr=1e-2)
  b = FusedEmbeddingBagCollection(list(rows), dim, "adam", lr=1e-2)
  b.load_state_dict(a.state_dict())
  ok = True
  for _ in range(2):
    parts = [random_batch(r, batch, 8) for r in rows]
    idx = torch.cat([i for i, _ in parts])
    offsets = F.pad(torch.cat([o.diff() for _, o in parts]).cumsum(0), (1, 0))
    out64, out32 = a(idx, offsets), b(idx.int(), offsets.int())
    ok &= torch.equal(out64, out32)
    grad = torch.randn(batch, num_tables * dim, device="cuda")
    out64.backward(grad)
    out32.backward(grad)
    for x, y in zip([a.weight] + a.states, [b.weight] + b.states):
      tol = y.float().abs() * ULP[torch.float16] + 1e-6
      ok &= bool(((x.float() - y.float()).abs() <= tol).all())
  ok &= raises(RuntimeError, lambda: a(idx, offsets.int()))
  w = torch.randn(100, 8, device="cuda", requires_grad=True)
  i, o = random_batch(100, 16, 4)
  y64 = embedding_bag(w, i, o)
  g64, = torch.autograd.grad(y64.sum(), w)
  y32 = embedding_bag(w, i.int(), o.int())
  g32, = torch.autograd.grad(y32.sum(), w)
  ok &= torch.equal(y64, y32) and torch.allclose(g64, g32)
  print(f"index dtype int32 vs int64: {ok}")
  return ok


err_ok = check_errors() and check_resume() and check_index_dtype() and all(
    [check_collection(o, d, od) for o in ("sgd", "sparse_adam", "adam")
     for d in (torch.float16, torch.bfloat16) for od in (torch.float32, d)]
    + [check_fp32_grad_precision(o, d) for o in ("sgd", "sparse_adam", "adam")
       for d in (torch.float16, torch.bfloat16)])
print("fused error / resume / collection check pass =", err_ok)
ok = err_ok and all([check(o, d, od) for o in ("sgd", "sparse_adam", "adam")
          for d in (torch.float16, torch.bfloat16)
          for od in (torch.float32, d)])
print("fused one-step test pass =", ok)
sys.exit(0 if ok else 1)
