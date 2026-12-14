# MovieLens-1M rating regression: cuEmbed fused backward + "sparse_adam" and
# "adam" (fp16) vs nn.EmbeddingBag + torch.optim.SparseAdam (fp32). Three
# tables (user, movie, genre); each sample is one sum-pooled bag per table, the
# genre bag multi-hot. The fused model is a FusedEmbeddingBagCollection (one
# launch for all tables, table-local ids); the baseline one nn.EmbeddingBag
# over the same concatenated rows. Fails unless each fused run converges and
# lands near the baseline's test RMSE.
# Run from the repo root after building with -DBUILD_PYTORCH=ON:
#   PYTHONPATH=pytorch python examples/pytorch/train_movielens.py
import argparse
import io
import os
import sys
import urllib.request
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F
from cuembed_pyt import FusedEmbeddingBagCollection

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"


def read(root, name):
  path = os.path.join(root, "ml-1m", name)
  if not os.path.exists(path):
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read())).extractall(root)
  with open(path, encoding="latin-1") as f:
    return [line.rstrip("\n").split("::") for line in f]


def load(root):
  """Per rating: table-local ids [user, movie, genre x6] (-1 = none), rating,
  and the row count of each table. User and movie ids are 1-based, so row 0 of
  those tables is never looked up (it keeps "sparse_adam"'s row 0 unused)."""
  movies = read(root, "movies.dat")
  genres = sorted({g for m in movies for g in m[2].split("|")})
  n_user, n_movie = 6040, max(int(m[0]) for m in movies)
  movie_genres = torch.full((n_movie + 1, 6), -1)
  for m in movies:
    ids = [genres.index(g) for g in m[2].split("|")]
    movie_genres[int(m[0]), :len(ids)] = torch.tensor(ids)
  r = torch.tensor([[int(x) for x in r[:3]] for r in read(root, "ratings.dat")])
  rows = torch.cat([r[:, :2], movie_genres[r[:, 1]]], 1)
  return rows, r[:, 2].float(), [n_user + 1, n_movie + 1, len(genres)]


def bags(rows):
  """[B, 8] ids -> table-major CSR (idx, offsets): B user bags, then B movie
  bags, then B genre bags; plus the table of each lookup."""
  genre = rows[:, 2:] >= 0
  idx = torch.cat([rows[:, 0], rows[:, 1], rows[:, 2:][genre]])
  ones = torch.ones_like(rows[:, 0])
  lengths = torch.cat([ones, ones, genre.sum(1)])
  table = torch.repeat_interleave(
      torch.arange(3, device=rows.device).repeat_interleave(len(rows)), lengths)
  return idx, F.pad(lengths.cumsum(0), (1, 0)), table


class Model(nn.Module):
  def __init__(self, table, table_rows, dim):
    super().__init__()
    self.table, self.dim = table, dim
    starts = F.pad(torch.tensor(table_rows).cumsum(0), (1, 0))
    self.register_buffer("starts", starts)
    self.mlp = nn.Sequential(nn.Linear(3 * dim, 128), nn.ReLU(),
                             nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

  def forward(self, rows):
    idx, offsets, table = bags(rows)
    if isinstance(self.table, FusedEmbeddingBagCollection):
      e = self.table(idx, offsets).view(-1, 3, self.dim)
    else:  # one table over the concatenated rows: global ids
      e = self.table(idx + self.starts[table], offsets)
      e = e.view(3, -1, self.dim).transpose(0, 1)
    return self.mlp(e.flatten(1)).squeeze(1) + (e[:, 0] * e[:, 1]).sum(1) + 3.5


def train(fused, data, args, init):
  """fused: None for the torch baseline, else the fused optimizer name."""
  rows, ratings, table_rows = data
  if fused:
    table = FusedEmbeddingBagCollection(table_rows, args.dim, fused, lr=args.lr)
    table.weight.copy_(init)
  else:
    table = nn.EmbeddingBag(sum(table_rows), args.dim, mode="sum", sparse=True,
                            include_last_offset=True, padding_idx=0).cuda()
    table.weight.data.copy_(init)
  torch.manual_seed(args.seed)  # same MLP init and batch order for both runs
  model = Model(table, table_rows, args.dim).cuda()
  opts = [torch.optim.Adam(model.mlp.parameters(), lr=args.lr)]
  if not fused:
    opts.append(torch.optim.SparseAdam(table.parameters(), lr=args.lr))
  perm = torch.randperm(len(ratings), generator=torch.Generator().manual_seed(0))
  n_test = len(ratings) // 10
  test, tr = perm[:n_test].cuda(), perm[n_test:].cuda()
  rmses = []
  for epoch in range(args.epochs):
    model.train()
    for b in tr[torch.randperm(len(tr), device="cuda")].split(args.batch):
      loss = F.mse_loss(model(rows[b]), ratings[b])
      loss.backward()  # fused: also updates the table in place
      for o in opts:
        o.step()
        o.zero_grad()
    model.eval()
    with torch.no_grad():
      sq = sum(F.mse_loss(model(rows[b]), ratings[b], reduction="sum")
               for b in test.split(65536))
    rmses.append((sq / n_test).sqrt().item())
    print(f"{fused or 'torch'} epoch {epoch}: test RMSE "
          f"{rmses[-1]:.4f} train loss {loss.item():.4f}", flush=True)
  return rmses


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--data", default=os.path.expanduser("~/.cache/movielens"))
  p.add_argument("--epochs", type=int, default=5)
  p.add_argument("--batch", type=int, default=1024)
  p.add_argument("--dim", type=int, default=32)
  p.add_argument("--lr", type=float, default=1e-3)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--optimizers", nargs="+", default=["sparse_adam", "adam"],
                 choices=["sparse_adam", "adam"])
  p.add_argument("--max-rmse", type=float, default=0.90)
  p.add_argument("--max-gap", type=float, default=0.01)
  args = p.parse_args()
  rows, ratings, table_rows = load(args.data)
  data = (rows.cuda(), ratings.cuda(), table_rows)
  print(f"{len(ratings)} ratings, table rows {table_rows}, dim {args.dim}")
  init = torch.randn(sum(table_rows), args.dim,
                     generator=torch.Generator().manual_seed(1))
  init = (0.01 * init).half().cuda()  # same fp16-representable start for both
  base = min(train(None, data, args, init))
  ok = True
  for name in args.optimizers:
    best = min(train(name, data, args, init))
    ok &= best < args.max_rmse and abs(best - base) < args.max_gap
    print(f"best test RMSE fused {name} {best:.4f} torch {base:.4f} "
          f"(mean-predictor ~1.12)")
  print(f"train test pass = {ok}")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
