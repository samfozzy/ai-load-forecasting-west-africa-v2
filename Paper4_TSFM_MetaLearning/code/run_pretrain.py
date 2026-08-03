"""
Two source-corpus training runs, sharing the identical PatchTransformer
architecture (Section 4 of the manuscript), producing two different sets
of pretrained weights:

  1. tsfm_pretrained.pt: standard multi-task pretraining, pooling all 16
     source grids into one training set and minimizing average forecast
     loss across all of them jointly, the standard time-series foundation
     model pretraining recipe (Ansari et al., 2024; Das et al., 2024).

  2. reptile_pretrained.pt: Reptile meta-learning (Nichol et al., 2018;
     applied here in the spirit of recent Reptile-based few-shot renewable
     and load forecasting work), which does NOT minimize average loss
     directly; instead, at each meta-iteration it samples one source grid,
     takes several ordinary SGD steps on that grid alone starting from the
     current meta-parameters, then moves the meta-parameters a small step
     toward the resulting adapted parameters. This explicitly optimizes
     for how quickly and well the model can ADAPT to a new grid from a
     small amount of that grid's own data, rather than for standing
     zero-shot accuracy across all grids at once.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import time

from windowing4 import build_source_dataset, chronological_split
from models4 import PatchTransformer, train_model

SEED = 5
torch.manual_seed(SEED)
np.random.seed(SEED)

print("Loading source corpus...")
source = pd.read_csv("source_corpus.csv", parse_dates=["timestamp"])
Xh, Xf, Y, gid = build_source_dataset(source)
print("Source windows:", Xh.shape, "grids:", len(np.unique(gid)))

n = len(Y)
idx_train, idx_val, idx_test = chronological_split(n)
Xh_t = torch.tensor(Xh, dtype=torch.float32)
Xf_t = torch.tensor(Xf, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)
gid_arr = gid

from torch.utils.data import TensorDataset, DataLoader

# ============== 1. Standard multi-task pretraining ==============
print("\n[1/2] Standard multi-task pretraining (pooled across all 16 grids)...")
train_ds = TensorDataset(Xh_t[idx_train], Xf_t[idx_train], Y_t[idx_train])
val_ds = TensorDataset(Xh_t[idx_val], Xf_t[idx_val], Y_t[idx_val])
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

tsfm = PatchTransformer()
t0 = time.time()
tsfm, vloss = train_model(tsfm, train_loader, val_loader, epochs=25, patience=4, lr=1e-3)
print(f"  pretraining done in {time.time()-t0:.1f}s, val_mse={vloss:.5f}")
torch.save(tsfm.state_dict(), "tsfm_pretrained.pt")

# ============== 2. Reptile meta-training ==============
print("\n[2/2] Reptile meta-training...")
reptile_model = PatchTransformer()
mse = nn.MSELoss()
meta_lr = 0.3
inner_lr = 0.01
inner_steps = 5
inner_batch = 32
n_meta_iters = 600

train_gid = gid_arr[idx_train]
unique_grids = np.unique(train_gid)
grid_indices = {g: idx_train[train_gid == g] for g in unique_grids}

t0 = time.time()
tmp_model = PatchTransformer()
for meta_it in range(n_meta_iters):
    g = np.random.choice(unique_grids)
    g_idx = grid_indices[g]
    if len(g_idx) < inner_batch:
        continue

    tmp_model.load_state_dict(reptile_model.state_dict())
    inner_opt = torch.optim.SGD(tmp_model.parameters(), lr=inner_lr)

    for _ in range(inner_steps):
        batch_idx = np.random.choice(g_idx, inner_batch, replace=False)
        xh_b = Xh_t[batch_idx]; xf_b = Xf_t[batch_idx]; y_b = Y_t[batch_idx]
        inner_opt.zero_grad()
        pred = tmp_model(xh_b, xf_b)
        loss = mse(pred, y_b)
        loss.backward()
        inner_opt.step()

    meta_state = reptile_model.state_dict()
    adapted_state = tmp_model.state_dict()
    new_state = {k: meta_state[k] + meta_lr * (adapted_state[k] - meta_state[k]) for k in meta_state}
    reptile_model.load_state_dict(new_state)

    if (meta_it + 1) % 100 == 0:
        print(f"    meta-iter {meta_it+1}/{n_meta_iters}  ({time.time()-t0:.1f}s elapsed)")

print(f"  Reptile meta-training done in {time.time()-t0:.1f}s")
torch.save(reptile_model.state_dict(), "reptile_pretrained.pt")

print("\nBoth pretrained models saved.")
