# cuEmbed from PyTorch in a few lines. Build and run from the repo root:
#   cmake -B build -DBUILD_PYTORCH=ON \
#     -DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
#   cmake --build build -j
#   PYTHONPATH=pytorch python examples/pytorch/quickstart.py
import torch
import torch.nn.functional as F
from cuembed_pyt import FusedEmbeddingBag, embedding_bag

torch.manual_seed(0)

# Bags in CSR form (include_last_offset=True): bag i is idx[offsets[i]:offsets[i+1]].
idx = torch.tensor([1, 3, 0, 4, 4], device="cuda")
offsets = torch.tensor([0, 2, 5], device="cuda")

# 1. Sum-pooled lookup with autograd, like F.embedding_bag.
weight = torch.randn(10, 16, device="cuda", requires_grad=True)
out = embedding_bag(weight, idx, offsets)  # [2 bags, 16]
ref = F.embedding_bag(idx, weight, offsets, mode="sum", include_last_offset=True)
print("lookup matches torch:", torch.allclose(out, ref))
out.sum().backward()  # weight.grad as with nn.EmbeddingBag

# 2. Training with the optimizer fused into backward: backward updates the fp16
# table and its Adam state in place, so there is no .grad and no optimizer.step().
table = FusedEmbeddingBag(10, 16, optimizer="adam", lr=1e-2)
target = torch.randn(2, 16, device="cuda")
for step in range(3):
  loss = (table(idx, offsets) - target).pow(2).mean()
  loss.backward()
  print(f"step {step}: loss {loss.item():.4f}")
