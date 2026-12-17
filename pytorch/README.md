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
  `output_dtype`: `torch.float32` (default, as in FBGEMM TBE) or the weight dtype; the forward kernel writes it
  directly (fp32 accumulate), and backward reads the output grad in either dtype.
- `FusedEmbeddingBagCollection(table_rows, embedding_dim, ...)`: several tables in one launch, table-local ids,
  output `[batch, num_tables * embedding_dim]`.
- Ids and offsets are int64 or int32 (both the same). int32 is faster, chiefly the fused backward's sort (32-bit
  keys); it needs the total weight rows and the number of lookups to fit in int32.

## Limitations
- Id and offset values are not checked by default; out-of-range ids or malformed offsets read or write out of
  bounds. With `CUEMBED_CHECK_INPUTS=1` they are checked on the GPU without a sync: a bad value triggers a
  device-side assert, reported at a later CUDA call, after which the CUDA context is unusable.
- Fused training is not bitwise deterministic: repeated ids are summed with atomics, so results vary in the last bits
  between runs.
- A fused table used more than once in one step takes one optimizer step per use, not one step on the summed gradient.
- `"sparse_adam"` never updates row 0 (row 0 of table 0 in a collection), but unlike `padding_idx=0` the row starts
  random and is pooled; zero it (`weight[0] = 0`) for `padding_idx` behavior.

## Tests and examples
- `ctest --test-dir build` runs [tests/pytorch](../tests/pytorch) (with `BUILD_TESTS=ON`).
- [examples/pytorch/quickstart.py](../examples/pytorch/quickstart.py): lookup and a fused training step.
- [examples/pytorch/train_movielens.py](../examples/pytorch/train_movielens.py): 3-table MovieLens-1M model.
