"""
Multi-seed robustness check for Paper 2's central finding: that CNN-GRU-
Quantile achieves the best average pinball loss while TFT-lite achieves
the best downstream sizing reliability, i.e. that the accuracy-best model
and the decision-best model diverge. This script retrains both models
under 3 additional independent seeds (plus the original seed 42) and
reports whether the pinball-loss ranking between these two specific
models is stable.
"""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import sys, os, pickle, time
import warnings
warnings.filterwarnings("ignore")

from windowing import build_sequence_windows, chronological_split, HORIZON
from models import TFTLite, train_torch_model
from models2 import CNNGRUQuantile, train_quantile_torch_model

if len(sys.argv) > 1:
    SEEDS = [int(s) for s in sys.argv[1:]]
else:
    SEEDS = [42, 7, 123, 2024]
print("Running seeds:", SEEDS)
QUANTILES = (0.1, 0.5, 0.9)

cache_path = "/home/claude/paper2/paper2_cached_windows.pkl"
if os.path.exists(cache_path):
    print("Loading cached windows...")
    with open(cache_path, "rb") as f:
        X_hist, X_fcal, Y = pickle.load(f)
else:
    print("Building windows (one-time cost)...")
    df = pd.read_csv("pwalugu_synthetic_dataset.csv", parse_dates=["timestamp"])
    X_hist, X_fcal, Y, day_start_idx = build_sequence_windows(df)
    with open(cache_path, "wb") as f:
        pickle.dump((X_hist, X_fcal, Y), f)

n_samples = len(Y)
idx_train, idx_val, idx_test = chronological_split(n_samples)


def pinball_loss(y_true, y_pred_q, q):
    err = y_true - y_pred_q
    return np.mean(np.maximum(q * err, (q - 1) * err))


results_tft = []
results_cnngru = []

for seed in SEEDS:
    print(f"\n=== Seed {seed} ===")
    torch.manual_seed(seed)
    np.random.seed(seed)

    hist_mean = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).mean(axis=0)
    hist_std = X_hist[idx_train].reshape(-1, X_hist.shape[-1]).std(axis=0) + 1e-6
    y_mean = Y[idx_train].mean()
    y_std = Y[idx_train].std()
    X_hist_n = ((X_hist - hist_mean) / hist_std).astype(np.float32)
    Y_n = ((Y - y_mean) / y_std).astype(np.float32)

    def make_loader(idxs, batch_size=32, shuffle=False):
        ds = TensorDataset(torch.tensor(X_hist_n[idxs]), torch.tensor(X_fcal[idxs]), torch.tensor(Y_n[idxs]))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(idx_train, shuffle=True)
    val_loader = make_loader(idx_val)
    n_hist_f = X_hist.shape[-1]
    n_cal_f = X_fcal.shape[-1]
    y_test_actual = Y[idx_test]
    xh = torch.tensor(X_hist_n[idx_test]); xf = torch.tensor(X_fcal[idx_test])

    t0 = time.time()
    tft = TFTLite(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, n_heads=4)
    tft, _ = train_torch_model(tft, train_loader, val_loader, epochs=40, is_tft=True, quantiles=QUANTILES)
    tft.eval()
    with torch.no_grad():
        out, _, _ = tft(xh, xf, return_interpretability=True)
    out_np = out.numpy() * y_std + y_mean
    p10, p50, p90 = np.sort(out_np, axis=-1)[..., 0], np.sort(out_np, axis=-1)[..., 1], np.sort(out_np, axis=-1)[..., 2]
    avg_pb_tft = np.mean([pinball_loss(y_test_actual, p10, 0.1), pinball_loss(y_test_actual, p50, 0.5), pinball_loss(y_test_actual, p90, 0.9)])
    print(f"  TFT-lite avg pinball: {avg_pb_tft:.4f}  ({time.time()-t0:.1f}s)")
    results_tft.append(avg_pb_tft)

    t0 = time.time()
    cnngru = CNNGRUQuantile(n_hist_f, n_cal_f, horizon=HORIZON, hidden_size=48, conv_channels=32, quantiles=QUANTILES)
    cnngru, _ = train_quantile_torch_model(cnngru, train_loader, val_loader, epochs=40, quantiles=QUANTILES)
    cnngru.eval()
    with torch.no_grad():
        out = cnngru(xh, xf)
    out_np = out.numpy() * y_std + y_mean
    p10, p50, p90 = np.sort(out_np, axis=-1)[..., 0], np.sort(out_np, axis=-1)[..., 1], np.sort(out_np, axis=-1)[..., 2]
    avg_pb_cnngru = np.mean([pinball_loss(y_test_actual, p10, 0.1), pinball_loss(y_test_actual, p50, 0.5), pinball_loss(y_test_actual, p90, 0.9)])
    print(f"  CNN-GRU-Quantile avg pinball: {avg_pb_cnngru:.4f}  ({time.time()-t0:.1f}s)")
    results_cnngru.append(avg_pb_cnngru)

results_tft = np.array(results_tft)
results_cnngru = np.array(results_cnngru)

out_path = "/home/claude/paper2_multiseed_results.npz"
if os.path.exists(out_path):
    prev = np.load(out_path)
    all_seeds = np.concatenate([prev["seeds"], np.array(SEEDS)])
    all_tft = np.concatenate([prev["pb_tft"], results_tft])
    all_cnngru = np.concatenate([prev["pb_cnngru"], results_cnngru])
else:
    all_seeds, all_tft, all_cnngru = np.array(SEEDS), results_tft, results_cnngru

_, unique_idx = np.unique(all_seeds, return_index=True)
all_seeds, all_tft, all_cnngru = all_seeds[unique_idx], all_tft[unique_idx], all_cnngru[unique_idx]

print(f"\n=== Cumulative summary ({len(all_seeds)} seeds: {list(all_seeds)}) ===")
print(f"TFT-lite avg pinball:         {all_tft.mean():.4f}")
print(f"CNN-GRU-Quantile avg pinball: {all_cnngru.mean():.4f}")
wins_cnngru = (all_cnngru < all_tft).sum()
print(f"CNN-GRU-Quantile beats TFT-lite on pinball loss in {wins_cnngru}/{len(all_seeds)} seeds")

np.savez(out_path, seeds=all_seeds, pb_tft=all_tft, pb_cnngru=all_cnngru)
print("Saved.")
