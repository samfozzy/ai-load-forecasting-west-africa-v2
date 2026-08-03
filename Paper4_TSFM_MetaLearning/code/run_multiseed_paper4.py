"""
Multi-seed robustness check for Paper 4's central finding: TSFM-zeroshot
dramatically outperforms Reptile-zeroshot (182 MW vs 865 MW RMSE at the
original seed 5). Retrains both pretraining strategies and evaluates
zero-shot on the Ghana target under 3 additional independent seeds.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import sys, os, time
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, "/home/claude/paper4")
from windowing4 import build_source_dataset, build_target_dataset, chronological_split
from models4 import PatchTransformer, train_model

if len(sys.argv) > 1:
    SEEDS = [int(s) for s in sys.argv[1:]]
else:
    SEEDS = [5, 17, 88]
print("Running seeds:", SEEDS)

os.chdir("/home/claude/paper4")
source = pd.read_csv("source_corpus.csv", parse_dates=["timestamp"])
Xh, Xf, Y, gid = build_source_dataset(source)
n = len(Y)
idx_train, idx_val, idx_test_src = chronological_split(n)
Xh_t = torch.tensor(Xh, dtype=torch.float32)
Xf_t = torch.tensor(Xf, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)

target = pd.read_csv("ghana_target.csv", parse_dates=["timestamp"])
GHANA_PEAK_MW = 3952.0
Xht, Xft, Yt = build_target_dataset(target, peak_mw=GHANA_PEAK_MW)
nt = len(Yt)
N_TEST = 200
idx_test_ghana = np.arange(nt - N_TEST, nt)
Xht_test = torch.tensor(Xht[idx_test_ghana], dtype=torch.float32)
Xft_test = torch.tensor(Xft[idx_test_ghana], dtype=torch.float32)
y_ghana_test = Yt[idx_test_ghana]


def metrics_mw(pred_norm, y_norm, peak):
    pred = pred_norm * peak; y = y_norm * peak
    rmse = np.sqrt(np.mean((pred - y) ** 2))
    mape = np.mean(np.abs(pred - y) / np.maximum(np.abs(y), 0.02 * peak)) * 100
    return rmse, mape


results_tsfm = []
results_reptile = []

for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed); np.random.seed(seed)

    train_ds = TensorDataset(Xh_t[idx_train], Xf_t[idx_train], Y_t[idx_train])
    val_ds = TensorDataset(Xh_t[idx_val], Xf_t[idx_val], Y_t[idx_val])
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    t0 = time.time()
    tsfm = PatchTransformer()
    tsfm, _ = train_model(tsfm, train_loader, val_loader, epochs=25, patience=4, lr=1e-3)
    tsfm.eval()
    with torch.no_grad():
        pred = tsfm(Xht_test, Xft_test).numpy()
    rmse, mape = metrics_mw(pred, y_ghana_test, GHANA_PEAK_MW)
    print(f"  TSFM-zeroshot: RMSE={rmse:.1f} MAPE={mape:.2f}%  ({time.time()-t0:.1f}s)")
    results_tsfm.append(rmse)

    t0 = time.time()
    reptile_model = PatchTransformer()
    mse = nn.MSELoss()
    meta_lr, inner_lr, inner_steps, inner_batch, n_meta_iters = 0.3, 0.01, 5, 32, 600
    train_gid = gid[idx_train]
    unique_grids = np.unique(train_gid)
    grid_indices = {g: idx_train[train_gid == g] for g in unique_grids}
    tmp_model = PatchTransformer()
    for meta_it in range(n_meta_iters):
        g = np.random.choice(unique_grids)
        g_idx = grid_indices[g]
        if len(g_idx) < inner_batch:
            continue
        tmp_model.load_state_dict(reptile_model.state_dict())
        inner_opt = torch.optim.SGD(tmp_model.parameters(), lr=inner_lr)
        for _ in range(inner_steps):
            b = np.random.choice(g_idx, inner_batch, replace=False)
            xh_b, xf_b, y_b = Xh_t[b], Xf_t[b], Y_t[b]
            inner_opt.zero_grad()
            loss = mse(tmp_model(xh_b, xf_b), y_b)
            loss.backward()
            inner_opt.step()
        ms = reptile_model.state_dict(); ads = tmp_model.state_dict()
        reptile_model.load_state_dict({k: ms[k] + meta_lr * (ads[k] - ms[k]) for k in ms})
    reptile_model.eval()
    with torch.no_grad():
        pred = reptile_model(Xht_test, Xft_test).numpy()
    rmse_r, mape_r = metrics_mw(pred, y_ghana_test, GHANA_PEAK_MW)
    print(f"  Reptile-zeroshot: RMSE={rmse_r:.1f} MAPE={mape_r:.2f}%  ({time.time()-t0:.1f}s)")
    results_reptile.append(rmse_r)

results_tsfm_arr = np.array(results_tsfm)
results_reptile_arr = np.array(results_reptile)

out_path = "/home/claude/paper4_multiseed_results.npz"
if os.path.exists(out_path):
    prev = np.load(out_path)
    all_seeds = np.concatenate([prev["seeds"], np.array(SEEDS)])
    all_tsfm = np.concatenate([prev["rmse_tsfm"], results_tsfm_arr])
    all_reptile = np.concatenate([prev["rmse_reptile"], results_reptile_arr])
else:
    all_seeds, all_tsfm, all_reptile = np.array(SEEDS), results_tsfm_arr, results_reptile_arr
_, uidx = np.unique(all_seeds, return_index=True)
all_seeds, all_tsfm, all_reptile = all_seeds[uidx], all_tsfm[uidx], all_reptile[uidx]

print(f"\n=== Cumulative summary ({len(all_seeds)} seeds: {list(all_seeds)}) ===")
print(f"TSFM-zeroshot RMSE:    {all_tsfm.mean():.1f}" + (f" +/- {all_tsfm.std(ddof=1):.1f}" if len(all_seeds)>1 else ""))
print(f"Reptile-zeroshot RMSE: {all_reptile.mean():.1f}" + (f" +/- {all_reptile.std(ddof=1):.1f}" if len(all_seeds)>1 else ""))
wins = (all_tsfm < all_reptile).sum()
print(f"TSFM beats Reptile (zero-shot) in {wins}/{len(all_seeds)} seeds")

np.savez(out_path, seeds=all_seeds, rmse_tsfm=all_tsfm, rmse_reptile=all_reptile)
print("Saved.")
