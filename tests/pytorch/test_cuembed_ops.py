import sys

import torch
from torch import nn
from cuembed_pyt import embedding_bag

torch.manual_seed(0)
failed = []

def check(name, ok):
    ok = bool(ok)
    print(name, 'pass =', ok)
    if not ok:
        failed.append(name)

class CuEmbedModule(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, indices, offsets):
        return embedding_bag(self.weight, indices, offsets)

def test_cuembed(ref_bag, indices, offsets, weights):
    if(weights != None):
        res = embedding_bag(ref_bag.weight, indices, offsets, weights)
        ref = ref_bag(indices, offsets, weights)
    else:
        res = embedding_bag(ref_bag.weight, indices, offsets)
        ref = ref_bag(indices, offsets)

    check('fprop', (res == ref).all())

    ref_bag.weight.grad = None
    torch.mean(res).backward()
    grad_res = ref_bag.weight.grad.clone()

    ref_bag.weight.grad = None
    torch.mean(ref).backward()
    grad_ref = ref_bag.weight.grad.clone()

    # might not be exactly equal because cuEmbed uses atomics in back pass
    check('bprop', torch.allclose(grad_res, grad_ref))

def test_cuembed_inference(ref_bag, indices, offsets):
    # Exercises the no-autograd fast path added with the autograd.Function
    # interface: embedding_bag skips _CuEmbEmbedding.apply when grad is
    # disabled or the params don't require grad, calling the op directly.
    ref = ref_bag(indices, offsets)

    with torch.no_grad():
        res_nograd = embedding_bag(ref_bag.weight, indices, offsets)
    # frozen weights: grad still enabled, but params.requires_grad is False
    res_frozen = embedding_bag(ref_bag.weight.detach(), indices, offsets)

    check('inference no_grad', torch.allclose(res_nograd, ref))
    check('inference frozen-weight', torch.allclose(res_frozen, ref))
    # fast path must not build an autograd graph
    check('inference no-grad-graph', not res_nograd.requires_grad)

def test_cuembed_noncontiguous(ref_bag, indices, offsets):
    # non-contiguous inputs exercise the .contiguous() handling in fwd/bwd
    weight = ref_bag.weight
    d = weight.shape[1]
    w_nc = torch.cat([weight, weight], dim=1).detach()[:, :d]
    idx_nc = torch.stack([indices, indices], dim=1).reshape(-1)[::2]
    assert not w_nc.is_contiguous() and not idx_nc.is_contiguous()

    ref = ref_bag(indices, offsets)
    with torch.no_grad():
        res = embedding_bag(w_nc, idx_nc, offsets)
    check('non-contiguous fprop', torch.allclose(res, ref))

    grad_mask = torch.ones(ref.shape[0], 2 * d, device=ref.device)[:, ::2]
    assert not grad_mask.is_contiguous()
    weight.grad = None
    (embedding_bag(weight, idx_nc, offsets) * grad_mask).sum().backward()
    grad_res = weight.grad.clone()
    weight.grad = None
    (ref_bag(indices, offsets) * grad_mask).sum().backward()
    grad_ref = weight.grad.clone()
    check('non-contiguous bprop', torch.allclose(grad_res, grad_ref))

def test_cuembed_compile():
    # Create a simple embedding bag
    k = 15  # num_embeddings
    d = 2   # embedding_dim
    batch_size = 256

    # Create indices and offsets
    indices = torch.randint(0, k, (batch_size,), device='cuda', dtype=torch.long)
    offsets = torch.arange(0, batch_size + 1, device='cuda', dtype=torch.long)

    # Create embedding bag
    ref_bag = nn.EmbeddingBag(
        num_embeddings=k,
        embedding_dim=d,
        mode='sum',
        include_last_offset=True,
        padding_idx=None,
        dtype=torch.float32
    ).to(device='cuda')

    # Create and compile the module
    cuembed_module = CuEmbedModule(ref_bag.weight)
    compiled_module = torch.compile(cuembed_module)

    # Test forward pass with no_grad
    with torch.no_grad():
        res = compiled_module(indices, offsets)
        ref = ref_bag(indices, offsets)

    # Verify shapes and values
    check('compile shape', res.shape == ref.shape)
    check('compile value', torch.allclose(res, ref))

def test_cuembed_compile_backward():
    k, d, n = 958, 16, 4096
    eb = nn.EmbeddingBag(k, d, mode='sum', include_last_offset=True,
                         dtype=torch.float32).to('cuda')
    indices = torch.randint(0, k, (n,), device='cuda', dtype=torch.long)
    offsets = torch.arange(0, n + 1, device='cuda', dtype=torch.long)

    def run(weight):
        return embedding_bag(weight, indices, offsets)

    w_ref = eb.weight.detach().clone().requires_grad_(True)
    run(w_ref).sum().backward()
    g_ref = w_ref.grad.clone()

    w_c = eb.weight.detach().clone().requires_grad_(True)
    torch.compile(run)(w_c).sum().backward()
    g_c = w_c.grad.clone()

    check('compile backward grad', torch.allclose(g_ref, g_c, atol=1e-4))

def test_cuembed_forward_fp16_bf16():
    # fp16/bf16 forward (fp32 accumulate) vs torch, over widths that use 8-,
    # 4- and 2-wide loads, with and without per-sample weights. Rows must be a
    # multiple of 4 bytes, so 16-bit widths are even.
    ok = True
    for dtype in (torch.float16, torch.bfloat16):
        ulp = 2.0**-10 if dtype == torch.float16 else 2.0**-7
        for d in (2, 4, 6, 8, 64, 130):
            w = torch.randn(1000, d, device='cuda').to(dtype)
            lengths = torch.randint(0, 30, (512,), device='cuda')
            offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
            idx = torch.randint(0, 1000, (int(offsets[-1]),), device='cuda')
            psw = torch.rand(idx.numel(), device='cuda').to(dtype)
            for weights in (None, psw):
                with torch.no_grad():
                    res = embedding_bag(w, idx, offsets, weights)
                ref = torch.nn.functional.embedding_bag(
                    idx, w.float(), offsets, mode='sum', include_last_offset=True,
                    per_sample_weights=None if weights is None else weights.float())
                ok &= res.dtype == dtype and bool(
                    ((res.float() - ref).abs() <= ref.abs() * ulp + 1e-3).all())
    check('fp16/bf16 fprop', ok)

# test cases
k = 958
ref_bag = nn.EmbeddingBag(
                num_embeddings=k,
                embedding_dim=128,
                mode='sum',
                include_last_offset=True,  # type: ignore Argument of type "bool | None" cannot be assigned ...
                padding_idx=None,
                dtype=torch.float32
            ).to(device='cuda')

n = 2880000
indices = k * torch.rand([n], device='cuda')
indices = indices.to(dtype=torch.long)

offsets = torch.tensor([ i for i in range(n)]+[n],device='cuda')
weights = torch.rand([n], device='cuda', dtype=torch.float32)

test_cuembed(ref_bag, indices, offsets, weights)
test_cuembed(ref_bag, indices, offsets, None)

k = 2048
ref_bag = nn.EmbeddingBag(
                num_embeddings=k,
                embedding_dim=64,
                mode='sum',
                include_last_offset=True,  # type: ignore Argument of type "bool | None" cannot be assigned ...
                padding_idx=None,
                dtype=torch.float32
            ).to(device='cuda')

n = 104217
indices = k * torch.rand([n], device='cuda')
indices = indices.to(dtype=torch.long)

offsets = torch.tensor([ i for i in range(n)]+[n],device='cuda', dtype=torch.long)
weights = torch.rand([n], device='cuda', dtype=torch.float32)

test_cuembed(ref_bag, indices, offsets, weights)
test_cuembed(ref_bag, indices, offsets, None)

# Run inference fast-path test
test_cuembed_inference(ref_bag, indices, offsets)

# Run non-contiguous input test
test_cuembed_noncontiguous(ref_bag, indices, offsets)

# Run compile tests
test_cuembed_compile()
test_cuembed_compile_backward()
test_cuembed_forward_fp16_bf16()

print('FAILED:', failed if failed else 'none')
sys.exit(1 if failed else 0)
