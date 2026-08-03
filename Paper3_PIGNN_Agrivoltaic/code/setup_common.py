import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from windowing3 import build_graph_windows, chronological_split, build_normalized_adjacency, TARGET

SEED = 11
torch.manual_seed(SEED)
np.random.seed(SEED)

df = pd.read_csv("niger_agrivoltaic_dataset.csv", parse_dates=["timestamp"])
edge_df = pd.read_csv("niger_zone_graph_edges.csv")
adj_norm = torch.tensor(build_normalized_adjacency(edge_df), dtype=torch.float32)

X_hist, X_fut, Y, timestamps = build_graph_windows(df)
n_samples = len(Y)
idx_train, idx_val, idx_test = chronological_split(n_samples)

hist_mean = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).mean(axis=0)
hist_std = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).std(axis=0) + 1e-6
y_mean = Y[idx_train].mean()
y_std = Y[idx_train].std()

X_hist_n = ((X_hist - hist_mean) / hist_std).astype(np.float32)
Y_n = ((Y - y_mean) / y_std).astype(np.float32)


def denorm_y(a):
    return a * y_std + y_mean


full_index = timestamps
n_days_total = len(full_index) // 24
day_start_positions = np.arange(0, n_days_total * 24, 24)
valid_starts = [d for d in day_start_positions if d - 168 >= 0 and d + 24 <= len(full_index)]

train_period_end = full_index[valid_starts[idx_train[-1]]] + pd.Timedelta(hours=24)
df_train_period = df[df["timestamp"] < train_period_end]

clim_arr = np.full((20, 13, 24), df_train_period[TARGET].mean())
g = df_train_period.groupby(["zone", "month", "hour"])[TARGET].mean()
for (z, m, h), v in g.items():
    clim_arr[z, m, h] = v

month_pivot = df.pivot(index="timestamp", columns="zone", values="month").values
hour_pivot = df.pivot(index="timestamp", columns="zone", values="hour").values


def physics_reference_for_batch(idxs):
    out = np.zeros((len(idxs), 24, 20), dtype=np.float32)
    for bi, i in enumerate(idxs):
        d_start = valid_starts[i]
        m_block = month_pivot[d_start:d_start + 24].astype(int)
        h_block = hour_pivot[d_start:d_start + 24].astype(int)
        z_block = np.broadcast_to(np.arange(20), m_block.shape)
        out[bi] = clim_arr[z_block, m_block, h_block]
    return out


def make_loader(idxs, phys_ref_n=None, batch_size=96, shuffle=False):
    tensors = [torch.tensor(X_hist_n[idxs]), torch.tensor(X_fut[idxs]), torch.tensor(Y_n[idxs])]
    if phys_ref_n is not None:
        tensors.append(torch.tensor(phys_ref_n))
    ds = TensorDataset(*tensors)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_model(model, train_loader, val_loader, is_gnn=False, use_physics=False, lambda_phys=0.3,
                 epochs=15, patience=3, lr=1e-3):
    import torch.nn as nn
    import time
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    best_val, best_state, bad_epochs = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        for batch in train_loader:
            if use_physics:
                xh, xf, y, pref = batch
            else:
                xh, xf, y = batch[0], batch[1], batch[2]
            opt.zero_grad()
            pred = model(xh, xf, adj_norm) if is_gnn else model(xh, xf)
            loss = mse(pred, y)
            if use_physics:
                loss = loss + lambda_phys * mse(pred, pref)
            loss.backward()
            opt.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                xh, xf, y = batch[0], batch[1], batch[2]
                pred = model(xh, xf, adj_norm) if is_gnn else model(xh, xf)
                val_losses.append(mse(pred, y).item())
        val_loss = float(np.mean(val_losses))
        print(f"    epoch {ep+1:2d}  val_mse={val_loss:.4f}  ({time.time()-t0:.1f}s)")
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("    early stopping.")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val


idx_train_g, idx_val_g, idx_test_g = idx_train, idx_val, idx_test
y_test_actual = Y[idx_test]
