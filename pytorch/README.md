# cuEmbed PyTorch integration

PyTorch custom ops over cuEmbed's kernels (`libcuembed_pyt.so`) and a Python API (`cuembed_pyt.py`).

## Build
```bash
cmake -B build -DBUILD_PYTORCH=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
cmake --build build -j
```
`cuembed_pyt` loads `build/pytorch/libcuembed_pyt.so`, or `$CUEMBED_PYT_LIB` if set. Put this directory on `PYTHONPATH`.

## API
- `embedding_bag(weight, idx, offsets, weights=None)`: sum-pooled embedding bag in CSR form
  (`include_last_offset=True`), fp32/fp16/bf16 forward (fp32 accumulate), fp32 autograd backward.
  Works under `torch.compile`.
- `FusedEmbeddingBag(num_embeddings, embedding_dim, optimizer, lr, ...)`: fp16/bf16 table trained by a fused
  backward + optimizer (`"sgd"`, `"sparse_adam"` = `torch.optim.SparseAdam` math, `"adam"` = eps inside sqrt).
  Backward updates weight and optimizer state in place; no `.grad`, no `optimizer.step()`.
- `FusedEmbeddingBagCollection(table_rows, embedding_dim, ...)`: several tables in one launch, table-local ids,
  output `[batch, num_tables * embedding_dim]`.

## Tests and examples
- `ctest --test-dir build` runs [tests/pytorch](../tests/pytorch) (with `BUILD_TESTS=ON`).
- [examples/pytorch/quickstart.py](../examples/pytorch/quickstart.py): lookup and a fused training step.
- [examples/pytorch/train_movielens.py](../examples/pytorch/train_movielens.py): 3-table MovieLens-1M model.
